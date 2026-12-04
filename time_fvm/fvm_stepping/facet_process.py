from typing import TYPE_CHECKING
from cprint import c_print
import torch

from time_fvm.mesh_utils.mesh_store import Facet
from time_fvm.utils.sparse import interleave_sparse_rows, to_sparse, SPM
from time_fvm.fvm_stepping.facet_boundary import BoundarySetter
from time_fvm.fvm_stepping.limiter import SlopeLimiter
from time_fvm.utils.reconstruction_kernel import limit_face_projection
from time_fvm.utils.face_gradient_kernel import compute_face_gradients
if TYPE_CHECKING:
    from time_fvm.fvm_equation import FluidConstitution
    from time_fvm.mesh_utils.fvm_mesh import FVMMesh
    from time_fvm.config_fvm import ConfigFVM


class MeshCache:
    """ Stores unchanging device-tensor mesh geometry, separated from FacetFlux.

        Access CPU-side attributes (centroids, cells, vertices, facets,
        midpoints, volumes, etc.) via mesh.fvm_mesh.xxx for consumers like saving.py.
    """
    device: str
    fvm_mesh: FVMMesh

    # Dimensions
    dim: int
    n_neigh: int        # Numer of facets around each cell
    n_facets: int
    n_cells: int
    n_facets_bc: int

    # General tensors
    normals: torch.Tensor               # (n_facets, dim)
    facet_size: torch.Tensor            # (n_facets, 1)
    normals_hat: torch.Tensor           # (n_facets, dim, 1)
    tangential_disp: torch.Tensor       # (n_facets, dim)
    face_samples: torch.Tensor          # (n_facets, 2), indices into [cells; boundary values]
    cell_facet_signs: torch.Tensor      # (3 * n_cells)  flattened
    cell_to_facet: torch.Tensor         # (3 * n_cells)  flattened
    cent_to_facet_disp: torch.Tensor    # (n_cells, 3, dim, 1)
    neigh_combine: torch.Tensor     # (n_cells, 2)

    # BC attributes
    bc_facet_mask: torch.Tensor     # (n_facets)
    bc_locations: torch.Tensor      # (n_facets_bc)
    bc_facet_side: torch.Tensor     # (n_facets_bc)
    facet_to_cell_bc: torch.Tensor  # (n_facets_bc)
    facet_dists_bc: torch.Tensor    # (n_facets_bc, n_comp)

    # Calculations
    G_mats: SPM                     # sparse SPM (dim*n_cells, n_cells + n_facets_bc)
    inv_normal_distance: torch.Tensor   # (n_facets, n_comp), zero for prescribed derivatives
    normal_grad_bc: torch.Tensor        # (n_facets, n_comp)
    flux_mat: SPM                   # (n_cells, n_facets)

    def __init__(self, mesh_setup: FVMMesh, n_comp: int, device: str):
        self.fvm_mesh = mesh_setup
        self.device = device

        self.dim = mesh_setup.dim
        self.n_neigh = self.dim + 1
        self.n_facets = mesh_setup.n_facets
        self.n_cells = mesh_setup.n_cells
        self.n_facets_bc = int(mesh_setup.bc_facet_mask.sum().item())

        # --- Copy tensors to device ---
        self.cent_to_facet_disp = mesh_setup.cent_to_facet_disp.to(device).unsqueeze(-1)
        self.cell_facet_signs = (-mesh_setup.cell_facet_signs + 1 / 2).to(torch.int32).view(self.n_neigh * self.n_cells).to(device)    # From {-1, 1} to {0, 1}
        self.cell_to_facet = mesh_setup.cell_to_facet.view(self.n_neigh * self.n_cells).int().to(device)
        self.facet_to_cell_bc = mesh_setup.facet_to_cell_bc.to(device)
        self.bc_facet_mask = mesh_setup.bc_facet_mask.to(device)

        # Least squares gradient compute
        (_, facet_dists_bc, G_mats, neigh_combine) = mesh_setup.cell_grad_stuff
        self.facet_dists_bc = facet_dists_bc.to(device).unsqueeze(-1).expand(-1, n_comp)
        G_mats = interleave_sparse_rows(G_mats) # Want output to be easily reshaped.
        # G_mats rows sum to zero (least-squares gradient): use the DIFF form so
        # constants are annihilated exactly rather than by cancellation.
        self.G_mats = to_sparse(G_mats, device, ref_div=self.dim)
        self.neigh_combine = neigh_combine.to(device).int()

        self.normals = mesh_setup.normals.to(device)
        self.facet_size = torch.norm(self.normals, dim=1, keepdim=True).to(device)
        normal_hat = self.normals / self.facet_size
        self.normals_hat = normal_hat.unsqueeze(-1)

        # Interior differences span cell centres. Boundary differences end at the face.
        bc = self.bc_facet_mask
        self.face_samples = torch.empty((self.n_facets, 2), dtype=torch.int32, device=device)
        self.face_samples[~bc] = mesh_setup.facet_to_cell_main.to(device=device, dtype=torch.int32)
        self.face_samples[bc, 0] = self.facet_to_cell_bc.int()
        self.face_samples[bc, 1] = self.n_cells + torch.arange(self.n_facets_bc, device=device, dtype=torch.int32)

        points = torch.cat((mesh_setup.centroids, mesh_setup.midpoints[mesh_setup.bc_facet_mask])).to(device)
        left, right = self.face_samples.unbind(dim=1)
        disp = points[right] - points[left]
        normal_distance = (disp * normal_hat).sum(dim=1, keepdim=True)
        self.tangential_disp = disp - normal_distance * normal_hat
        self.inv_normal_distance = normal_distance.reciprocal().expand(-1, n_comp).contiguous()

        # Positive signed distance puts the boundary value on the right side of the oriented face.
        self.bc_facet_side = (normal_distance[bc, 0] > 0).int()
        self.bc_locations = torch.where(self.bc_facet_mask)[0].int()

        # Flux matrix
        self.flux_mat = self._build_flux_mat()

    def clear_temp(self):
        """ Release device tensors that are no longer needed after initialisation. """
        del self.facet_dists_bc
        del self.bc_facet_mask, self.flux_mat
        torch.cuda.empty_cache()
        c_print(f'Deleted Mesh temp variables', color="magenta")

    def set_gradient_bcs(self, dirich_mask, neumann_mask, neumann_val):
        # Only interior and Dirichlet components use a difference quotient.
        self.inv_normal_distance[self.bc_locations] *= dirich_mask
        prescribed = torch.zeros_like(dirich_mask, dtype=self.normals.dtype)
        prescribed[neumann_mask] = neumann_val
        self.normal_grad_bc = torch.zeros_like(self.inv_normal_distance)
        self.normal_grad_bc[self.bc_locations] = prescribed

    def _build_flux_mat(self, dtype=torch.float32):
        """
        Build the incidence matrix T of shape (n_tri, n_facets).
        For each cell i and local facet j, we set:
            T[i, cell_to_facet[i, j]] = cell_facet_sign[i, j].
        """
        c_print("Constricting flux matrix", color="bright_magenta")
        n_cell = self.n_cells  # typically, n_local == 3

        # Create row indices: each cell i contributes n_neigh entries.
        row_indices = torch.arange(n_cell).unsqueeze(1).expand(n_cell, self.n_neigh).reshape(-1)

        # Flatten the edge indices from cell_to_facet for column indices.
        col_indices = self.cell_to_facet.reshape(-1).cpu()
        # Flatten the sign values from tri_edge_sign.
        values = self.cell_facet_signs.reshape(-1).cpu().to(dtype) * 2 - 1
        # Compute the inverse volumes (V_inv is diagonal) and scale the nonzero values.
        volumes_inv = (1.0 / self.fvm_mesh.volumes.cpu()).to(dtype)
        D_values = values * volumes_inv[row_indices]
        # Stack row and column indices for the sparse tensor.
        D_indices = torch.stack([row_indices, col_indices])

        D_shape = [n_cell, self.n_facets]
        flux_mat = torch.sparse_coo_tensor(D_indices, D_values, size=D_shape, device="cpu", dtype=dtype).coalesce()
        # flux_mat = to_csr(flux_mat, self.device)
        flux_mat = to_sparse(flux_mat, device=self.device)
        return flux_mat


class FacetCalc:
    device: str
    dim: int
    n_local: int
    n_facets: int
    n_cells: int
    n_comp: int
    n_facets_bc: int  # cached directly for frequent access
    slope_limiter: SlopeLimiter

    mesh: MeshCache                      # All unchanging device-tensor geometry

    # Boundary condition (BC-specific, not mesh geometry)
    dirich_mask: torch.Tensor       # (n_facets_bc, n_comp)
    neumann_mask: torch.Tensor      # (n_facets_bc, n_comp)
    dirich_val: torch.Tensor
    neumann_val: torch.Tensor
    boundary_setter: BoundarySetter
    bc_type_str: list[str]          # For saving mesh.

    # Temporary / computed variables (set by precompute_shared)
    grad_V: torch.Tensor            # shape = (n_facets, dim, dim)
    Vs_facet: torch.Tensor          # shape = (n_facets, 2, dim)
    rho_facet: torch.Tensor         # shape = (n_facets, 2, 1)
    T_facet: torch.Tensor           # shape = (n_facets, 2, 1)
    grad_T_n: torch.Tensor          # shape = (n_facets)
    mom_facet: torch.Tensor         # shape = (n_facets, 2, dim)
    Q_facet: torch.Tensor           # shape = (n_facets, 2, 1)
    phi: torch.Tensor
    cell_grads: torch.Tensor = None
    U_face_all: torch.Tensor = None     # Pre-allocated cache

    def __init__(self, phy_setup: FluidConstitution, cfg: ConfigFVM, mesh_setup: FVMMesh,
                 n_comp: int, bc_tags: dict[int, Facet], device: str = "cpu"):
        self.device = device
        self.cfg = cfg
        self.phy_setup = phy_setup
        self.n_comp = n_comp

        # --- Build device-side mesh ---
        mesh = MeshCache(mesh_setup, n_comp, device)
        self.mesh = mesh
        self.dim, self.n_local = mesh.dim, mesh.n_neigh
        self.n_facets, self.n_facets_bc = mesh.n_facets, mesh.n_facets_bc
        self.n_cells = mesh.n_cells

        self.slope_limiter = SlopeLimiter(mesh_setup.volumes.to(device), cfg)

        # --- Boundary conditions ---
        self._init_bc(bc_tags)
        c_print('_init_bc done', color="magenta")

        mesh.set_gradient_bcs(self.dirich_mask, self.neumann_mask, self.neumann_val)

        c_print('Complete init FVMEdgeInfo', color="magenta")

    def clear_temp(self):
        self.mesh.clear_temp()
        del self.dirich_val, self.neumann_val
        del self.dirich_mask, self.neumann_mask
        torch.cuda.empty_cache()
        c_print('Deleted temp variables', color="magenta")

    def _init_bc(self, bc_tags: dict[int, Facet]):
        mesh = self.mesh

        bc_type_str = []
        dirich_mask, neumann_mask = [], []
        dirich_val, neumann_val = [], []
        farfield_mask, inlet_mask = [], []
        for bc_idx, e_type in bc_tags.items():
            dirich_mask.append(e_type.dirichlet())
            neumann_mask.append(e_type.neumann())
            dirich_val.append(e_type.U)
            neumann_val.append(e_type.dUdn)

            farfield_mask.append(e_type.farfield())
            inlet_mask.append(e_type.inlet())

            bc_type_str.append(e_type.tag)

        self.bc_type_str = bc_type_str
        self.dirich_mask, self.neumann_mask = torch.tensor(dirich_mask, device=self.device), torch.tensor(neumann_mask, device=self.device)
        dirich_val, neumann_val = torch.tensor(dirich_val, dtype=torch.float32, device=self.device), torch.tensor(neumann_val, dtype=torch.float32, device=self.device)
        self.dirich_val = dirich_val[self.dirich_mask]
        self.neumann_val = neumann_val[self.neumann_mask]

        # Farfield and inlet boundary conditions
        self.farfield_mask = torch.tensor(farfield_mask, device=self.device)     # shape = (n_facets_bc)
        self.inlet_mask = torch.tensor(inlet_mask, device=self.device)     # shape = (n_facets_bc)

        assert self.dirich_mask.shape[0] == mesh.bc_facet_mask.sum(), f'Wrong mask shape'
        assert self.neumann_mask.shape[0] == mesh.bc_facet_mask.sum(), f'Wrong mask shape'
        assert self.farfield_mask.shape[0] == mesh.bc_facet_mask.sum(), f'Wrong mask shape'
        assert self.inlet_mask.shape[0] == mesh.bc_facet_mask.sum(), f'Wrong mask shape'

        self.boundary_setter = BoundarySetter(self, self.phy_setup)

    def compute_facet(self, Us):
        """ Precompute shared values that are used multiple times later.
            Us.shape = [n_cells, n_component] """
        mesh = self.mesh
        dim = self.dim

        U_facet_bc = self.boundary_setter.set_face_values(Us, self.cell_grads)      # shape = [n_facets_bc, n_comp]
        Us_cell_facet = torch.cat([Us, U_facet_bc])         # shape = [n_cells + n_facets_bc, n_comp]
        cell_grads = self._cell_grads(Us_cell_facet)        # shape = [n_cells, 2, n_comp]

        # Get values by facet, scatter left and right face values
        U_face_all = torch.empty((self.n_facets, 2, self.n_comp), device=self.device)  # shape = [n_facets, 2, n_comp+6]
        U_face_all[mesh.bc_locations, mesh.bc_facet_side] = U_facet_bc
        # Save the limited gradients for the next boundary update. Keep the raw fit for the Dirichlet offset.
        self.cell_grads = self._limit_face_projection(Us, Us_cell_facet, cell_grads, U_face_all)

        # Decompose components back
        self.Vs_facet = U_face_all[:, :, :dim]                   # shape = [n_facets, facets=2, n_comp=dim]
        self.rho_facet = U_face_all[:, :, dim].unsqueeze(-1)     # shape = [n_facets, facets=2, dims=1]
        self.T_facet = U_face_all[:, :, dim+1].unsqueeze(-1)     # shape = [n_facets, facets=2, dims=1]
        # Conserved quantities
        self.mom_facet, _, self.Q_facet = self.phy_setup.primatives_to_state(self.Vs_facet, self.rho_facet, self.T_facet)
        self.phi = (self.Vs_facet * mesh.normals.unsqueeze(1)).sum(dim=-1) # shape = [n_facets, facets=2, ]

        # Compute gradients of velocity and temperature on each face, with non-orthogonal correction.
        self.grad_V, self.grad_T_n = self._compute_face_gradients(Us_cell_facet, self.cell_grads, cell_grads)

    def _compute_face_gradients(self, samples, limited_grads, raw_grads):
        """Correct the normal derivative while retaining the reconstructed tangential gradient."""
        mesh = self.mesh
        if samples.is_cuda:
            return compute_face_gradients(mesh, samples, limited_grads, raw_grads)

        left, right = mesh.face_samples.unbind(dim=1)
        # Boundary samples have a prescribed or reconstructed value and share the adjacent cell's gradient.
        right_cell = torch.where(right < self.n_cells, right, left)
        face_grad = 0.5 * (limited_grads[left] + limited_grads[right_cell])

        # For displacement d = d_n * normal + d_t, du/dn = (delta_u - grad_u · d_t) / d_n.
        # At a Dirichlet face the raw cell fit recovers the tangential variation of a linear field.
        skew = (face_grad * mesh.tangential_disp.unsqueeze(-1)).sum(dim=1)
        bc = mesh.bc_locations
        bc_grad = raw_grads[mesh.facet_to_cell_bc]
        skew[bc] = (bc_grad * mesh.tangential_disp[bc].unsqueeze(-1)).sum(dim=1)
        delta = samples[right] - samples[left]
        inv_dist = mesh.inv_normal_distance
        dn = torch.where(inv_dist != 0., (delta - skew) * inv_dist, mesh.normal_grad_bc)

        # Replace the normal component of each velocity gradient, preserving its tangential part.
        normal = mesh.normals_hat
        grad_v = face_grad[:, :, :self.dim]
        grad_v = grad_v + (dn[:, :self.dim] - (grad_v * normal).sum(dim=1)).unsqueeze(1) * normal
        return grad_v, dn[:, -1]

    def _limit_face_vals(self, Us, Us_cell_facet, cell_grads):
        """ Limited B-J scheme for cell to facet interpolation.
        """
        mesh = self.mesh
        U_cent = Us.unsqueeze(1)        # shape = [n_cells, 1, n_comp]
        Us_neigh = Us_cell_facet[mesh.neigh_combine]  # shape = [n_cells, neigh, n_comp]

        # Uncorrected update
        grads = cell_grads.unsqueeze(1)     # shape = [n_cells, 1, dim, n_comp]
        dU = (grads * mesh.cent_to_facet_disp).sum(dim=2)  # shape = [n_cells, neigh, n_comp]

        # Select limiting neighbor values and compute gradient limiter
        U_cent_neigh = torch.cat([U_cent, Us_neigh], dim=1)             # shape = [n_cells, 4, n_comp]
        U_min, U_max = torch.aminmax(U_cent_neigh, dim=1, keepdim=True) # shape = [n_cells, neigh, n_comp]
        numerator = torch.where(dU > 0, U_max, U_min) - U_cent

        phi_lim = self.slope_limiter.limit(numerator, dU)               # shape = [n_cells, neigh, n_comp]
        Us_face = torch.addcmul(U_cent, dU, phi_lim)                    # shape = [n_cells, neigh, n_comp]
        cell_grads = cell_grads * phi_lim

        return Us_face, cell_grads

    def _limit_face_projection(self, Us, Us_cell_facet, cell_grads, U_face_all):
        """ Compute limited cell gradients and scatter cell-side face values. """
        mesh = self.mesh
        # Fused CUDA path for the P4 limiter; other cases use PyTorch.
        if (Us.is_cuda and self.slope_limiter.lim_p == 4
                and Us_cell_facet.dtype == cell_grads.dtype == U_face_all.dtype == torch.float32
                and U_face_all.is_contiguous()):
            return limit_face_projection(
                Us_cell_facet, cell_grads, mesh.neigh_combine, mesh.cent_to_facet_disp,
                self.slope_limiter.eps_p, mesh.cell_to_facet, mesh.cell_facet_signs, U_face_all)

        Us_face, cell_grads = self._limit_face_vals(Us, Us_cell_facet, cell_grads)   # shape = [n_cells, n_local, n_comp], [n_cells, dim, n_comp]
        Us_face = Us_face.view(self.n_local * self.n_cells, self.n_comp)
        U_face_all[mesh.cell_to_facet, mesh.cell_facet_signs] = Us_face
        return cell_grads   # Save for boundary conditions

    def _cell_grads(self, Us_cell_face):
        """ Vectorised gradient computation
            Gradient = G @ (u_neigh - u_cell)
            Us_cell_face.shape = (n_cells+n_facets_bc, N_component)
            Returns: Gradient matrix of shape (n_cells, 2, N_component)
        """
        # combined_grad = torch.mm(self.mesh.G_mats, Us_cell_face)  # combined_grad.shape == [n_cells*dim, N_component]
        combined_grad = self.mesh.G_mats.spMM(Us_cell_face)  # combined_grad.shape == [n_cells*dim, N_component]
        cell_grads = combined_grad.view(self.n_cells, self.dim, self.n_comp)    # shape = [n_cells, dim, N_component]
        return cell_grads
