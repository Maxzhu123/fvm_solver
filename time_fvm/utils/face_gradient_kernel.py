""" Fused normal face gradients, averaging and non-orthogonal correction. """

import triton
import triton.language as tl


@triton.autotune(configs=[
    triton.Config({'BLOCK': 64}, num_warps=2),
    triton.Config({'BLOCK': 128}, num_warps=4),
    triton.Config({'BLOCK': 256}, num_warps=4),
    triton.Config({'BLOCK': 512}, num_warps=8),
], key=['NF', 'C', 'D'])
@triton.jit
def gradient_kernel(U, G, RawG, Samples, InvDist, Prescribed, Tangent, NHat, GV, GT,
                    NC: tl.constexpr, NF: tl.constexpr, C: tl.constexpr, D: tl.constexpr,
                    BLOCK: tl.constexpr):
    """Reconstruct velocity gradients and the normal temperature derivative on each face."""
    # One lane per (facet, primitive component). G and RawG use [cell, derivative direction, component].
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    facet, comp = i // C, i % C
    mask = (i < NF * C) & (comp != D)  # Skip density.
    left = tl.load(Samples + 2 * facet, mask=mask, other=0)
    right = tl.load(Samples + 2 * facet + 1, mask=mask, other=0)
    # U holds cell values followed by boundary values. Only cells have gradient entries.
    boundary = right >= NC
    right_cell = tl.where(boundary, left, right)
    delta = (tl.load(U + right * C + comp, mask=mask, other=0.) -
             tl.load(U + left * C + comp, mask=mask, other=0.))
    inv_dist = tl.load(InvDist + i, mask=mask, other=0.)

    averages, normals = (), ()
    skew, dot_n = tl.zeros((BLOCK,), tl.float32), tl.zeros((BLOCK,), tl.float32)
    for d in tl.static_range(D):
        gl = tl.load(G + left * D * C + d * C + comp, mask=mask, other=0.)
        gr = tl.load(G + right_cell * D * C + d * C + comp, mask=mask, other=0.)
        average = .5 * (gl + gr)
        # Use the adjacent cell's linear fit for the Dirichlet offset.
        raw = tl.load(RawG + left * D * C + d * C + comp, mask=mask & boundary, other=0.)
        tangent = tl.load(Tangent + facet * D + d, mask=mask, other=0.)
        n = tl.load(NHat + facet * D + d, mask=mask, other=0.)
        averages += (average,)
        normals += (n,)
        skew += tl.where(boundary, raw, average) * tangent
        dot_n += average * n   # grad_F_lstsq . normals_hat

    # A zero inverse distance selects the boundary derivative for this component of the face.
    prescribed = tl.load(Prescribed + i, mask=mask & (inv_dist == 0.), other=0.)
    dn = tl.where(inv_dist != 0., (delta - skew) * inv_dist, prescribed)
    # grad_face = grad_avg + (dn - grad_avg · normal) * normal
    for d in tl.static_range(D):
        value = averages[d] + (dn - dot_n) * normals[d]
        tl.store(GV + facet * D * D + d * D + comp, value, mask=mask & (comp < D))
    # Heat conduction uses only the normal temperature derivative.
    tl.store(GT + facet, dn, mask=mask & (comp == D + 1))


def compute_face_gradients(mesh, samples, limited_grads, raw_grads):
    """Fused CUDA counterpart of FacetCalc._compute_face_gradients."""
    n_cells, dim, n_comp = limited_grads.shape
    n_facets = mesh.n_facets
    grad_V = samples.new_empty((n_facets, dim, dim))
    grad_T_n = samples.new_empty((n_facets,))
    grid = lambda meta: (triton.cdiv(n_facets * n_comp, meta['BLOCK']),)
    gradient_kernel[grid](
        samples, limited_grads, raw_grads, mesh.face_samples, mesh.inv_normal_distance,
        mesh.normal_grad_bc, mesh.tangential_disp, mesh.normals_hat, grad_V, grad_T_n,
        n_cells, n_facets, n_comp, dim)
    return grad_V, grad_T_n
