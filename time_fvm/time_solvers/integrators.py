from typing import TYPE_CHECKING
import torch

from time_fvm.time_solvers.t_solvers import TSolver, FVMCells
if TYPE_CHECKING:
    from time_fvm.fvm_equation import FVMEquation
    from time_fvm.config_fvm import ConfigFVM


def get_solver(equation: FVMEquation, cfg: ConfigFVM) -> TSolver:
    cells: FVMCells = equation.cells

    name = cfg.solver_name
    extra_str = cfg.solver_extra
    if name == "RK3_SSP4":
        return RK3_SSP4(cells, equation, cfg)
    elif name == "Adams3_PC":
        return Adams3PC(cells, equation, cfg)
    elif name == "Adams4_PC":
        return Adams4PC(cells, equation, cfg)
    elif name == "Butcher_adapt":
        return ButcherAdapt(cells, equation, extra_str, cfg)
    elif name == "Butcher":
        return Butcher(cells, equation, extra_str, cfg)
    elif name == "Euler":
        return Euler(cells, equation, cfg)
    else:
        raise NotImplementedError("Invalid solver.")


class Adaptive:
    dt: torch.Tensor

    def _adapt_init(self, order: int, rtol, atol, mtol, alphas, dt_min=None, dt_max=None, device="cuda"):
        self.order = order
        self.rtol = rtol
        self.atol = atol
        self.mtol = mtol
        self.alphas = torch.tensor(alphas, device=device)

        self.dt_min = dt_min
        self.dt_max = dt_max

    def update_stepsize(self, dU_high, dU_low, Us):
        """ Update the time step size based on the difference between two solutions.
            U.shape = [n_cells, n_comp]

            dU_high: High accuracy solver prediction
            dU_low: Low accuracy solver prediction
            Us: Sate. Used for scaling the error.
        """
        # Compute the difference between the two solutions
        diff = dU_high - dU_low

        # Compute a new time step size based on the difference
        E = torch.norm(diff, dim=0) / (self.atol + self.rtol * torch.norm(dU_high, dim=0) + self.mtol * torch.norm(Us, dim=0))
        E = E.mean()

        # If E<1, increase the time step size, otherwise decrease step size
        factor = 0.9 * E ** (-1 / self.order)
        alpha = torch.where(E > 1, self.alphas[0], self.alphas[1])

        scale_factor = torch.addcmul(alpha, 1-alpha, factor)
        self.dt.mul_(scale_factor)


class RK3_SSP4(TSolver, Adaptive):
    def __init__(self, cells: FVMCells, equation, cfg: ConfigFVM):
        super().__init__(cells, eq=equation, cfg=cfg)
        self.eq: FVMEquation = equation

        self._adapt_init(order=4, atol=2e-3, rtol=2e-3, mtol=1e-6, alphas=(0.8, 0.995), dt_min=self.dt*0.5, device=cfg.device)

    def _step(self, t):
        """ U_a = 1/2 * U_i + 1/2 * [U_i + dt * f(U_i)]
            U_b = 1/2 * U_a + 1/2 * [U_a + dt * f(U_a)]
            U_c = 2/3 * U_i + 1/6 * U_b + 1/6 * [U_b + dt * f(U_b)]
            U_{i+1} = 1/2 * U_c + 1/2 [U_c + dt * f(U_c)]
        """

        U_0 = self.cells.state
        # U_a = 1/2 * U_i + 1/2 * [U_i + dt * f(U_i)]
        U_a = 1/2 * (U_0 + self._euler_step(U_0))

        # U_b = 1/2 * U_a + 1/2 * [U_a + dt * f(U_a)]
        U_b = 1/2 * (U_a + self._euler_step(U_a))

        # U_c = 2/3 * U_i + 1/6 * U_b + 1/6 * [U_b + dt * f(U_b)]
        U_c = 2/3 * U_0 + 1/6 * (U_b + self._euler_step(U_b))

        # U_{i+1} = 1/2 * U_c + 1/2 [U_c + dt * f(U_c)]
        U_i_1 = 1/2 * (U_c + self._euler_step(U_c))

        self.update_stepsize((U_i_1 - U_0), (U_b - U_0), U_0)

        return U_i_1


class Adams3PC(TSolver, Adaptive):
    """Variable-step AB3 predictor / AM3 corrector for an autonomous residual.

    Two SSPRK3 startup steps build actual derivative history. At equal step
    sizes the predictor weights are (23, -16, 5)/12 and the corrector weights
    are (5, 8, -1)/12. The accepted step is not retried by this controller.
    """
    def __init__(self, cells: FVMCells, equation, cfg: ConfigFVM):
        super().__init__(cells, eq=equation, cfg=cfg)
        # The AM3/trapezoidal difference is O(h^3), hence exponent 1/3.
        self._adapt_init(order=3, atol=2e-3, rtol=2e-3, mtol=1e-7,
                         alphas=(0.9, 0.99), device=cfg.device)
        self._startup_steps = 0
        self._f_prev = self._f_prev2 = None
        self._h_prev = self._h_prev2 = None

    @staticmethod
    def _predictor_weights(h, h_prev, h_prev2):
        """Integrals of Lagrange bases on normalized nodes 0, -a, -b."""
        a = h_prev / h
        b = (h_prev + h_prev2) / h
        w0 = 1 + (a + b) / (2 * a * b) + 1 / (3 * a * b)
        w1 = -(1 / 3 + b / 2) / (a * (b - a))
        w2 = (1 / 3 + a / 2) / (b * (b - a))
        return w0, w1, w2

    @staticmethod
    def _corrector_weights(h, h_prev):
        """Integrals of Lagrange bases on normalized nodes 1, 0, -a."""
        a = h_prev / h
        return ((1 / 3 + a / 2) / (1 + a),
                0.5 + 1 / (6 * a),
                -1 / (6 * a * (1 + a)))

    def _step(self, t):
        U = self.cells.state
        # The controller mutates self.dt; history must retain the step used.
        h = self.dt.clone()
        f0 = self._forward_state(U)
        if self._startup_steps < 2:
            # SSPRK3 startup builds the two previous derivatives.
            f1 = self._forward_state(U + h * f0)
            f2 = self._forward_state(U + h * 0.25 * (f0 + f1))
            high = h * (f0 / 6 + f1 / 6 + (2 / 3) * f2)
            # Trapezoidal estimate from the first two startup stages.
            low = h * 0.5 * (f0 + f1)
            self._startup_steps += 1
        else:
            # AB3 predictor with weights for the actual step sizes.
            b0, b1, b2 = self._predictor_weights(h, self._h_prev, self._h_prev2)
            predicted = U + h * (b0 * f0 + b1 * self._f_prev + b2 * self._f_prev2)
            fp = self._forward_state(predicted)

            # AM3 corrector and trapezoidal estimate share the endpoint derivative.
            cp, c0, cm = self._corrector_weights(h, self._h_prev)
            high = h * (cp * fp + c0 * f0 + cm * self._f_prev)
            low = h * 0.5 * (fp + f0)

        # Shift the derivative and step-size history together.
        self._f_prev2, self._f_prev = self._f_prev, f0
        self._h_prev2, self._h_prev = self._h_prev, h
        self.update_stepsize(high, low, U)
        return U + high

    def update_stepsize(self, high, low, U):
        """Retain smoothed adaptation, with finite growth for zero error.

        Ratio bounds limit extrapolation of the multistep history; they do
        not supply a CFL condition, positivity guarantee, or step rejection.
        """
        # Compare increments using a separate scale for each conserved component.
        scale = (self.atol + self.rtol * torch.norm(high, dim=0)
                 + self.mtol * torch.norm(U, dim=0))
        error = (torch.norm(high - low, dim=0) / scale).mean()

        # Keep growth finite at zero error and bound the next step ratio.
        factor = 0.9 * error.clamp_min(torch.finfo(error.dtype).eps).pow(-1 / self.order)
        alpha = torch.where(error > 1, self.alphas[0], self.alphas[1])
        ratio = (alpha + (1 - alpha) * factor).clamp(min=0.2, max=1.5)
        self.dt.mul_(ratio)


class Adams4PC(Adams3PC):
    """Variable-step AB3 predictor / AM4 corrector, two RHS calls per PC step.

    Two RK4 startup steps build history at the supplied initial step size.
    Adaptation starts with the first PC step, using the AM4/AM3 difference
    without an extra RHS evaluation. No iterative correction is performed.
    """
    def __init__(self, cells: FVMCells, equation, cfg: ConfigFVM):
        super().__init__(cells, equation, cfg)
        self._adapt_init(order=4, atol=1e-3, rtol=1e-3, mtol=1e-6,
                         alphas=(0.9, 0.99), device=cfg.device)

    @staticmethod
    def _corrector_weights(h, h_prev, h_prev2):
        """Integrals of Lagrange bases on normalized nodes 1, 0, -a, -b."""
        a = h_prev / h
        b = (h_prev + h_prev2) / h
        cp = (0.25 + (a + b) / 3 + a * b / 2) / ((1 + a) * (1 + b))
        c0 = 0.5 + (a + b) / (6 * a * b) + 1 / (12 * a * b)
        c1 = -(1 / 12 + b / 6) / (a * (1 + a) * (b - a))
        c2 = (1 / 12 + a / 6) / (b * (1 + b) * (b - a))
        return cp, c0, c1, c2

    def _step(self, t):
        U = self.cells.state
        h = self.dt.clone()
        f0 = self._forward_state(U)
        starting = self._startup_steps < 2
        if starting:
            # RK4 startup uses the supplied step size for both steps.
            f1 = self._forward_state(U + 0.5 * h * f0)
            f2 = self._forward_state(U + 0.5 * h * f1)
            f3 = self._forward_state(U + h * f2)
            high = h * (f0 + 2 * f1 + 2 * f2 + f3) / 6
            self._startup_steps += 1
        else:
            # Predict the endpoint using the same AB3 weights as Adams3PC.
            b0, b1, b2 = self._predictor_weights(h, self._h_prev, self._h_prev2)
            predicted = U + h * (b0 * f0 + b1 * self._f_prev + b2 * self._f_prev2)
            fp = self._forward_state(predicted)

            # AM4 corrector includes the second stored derivative.
            cp, c0, c1, c2 = self._corrector_weights(h, self._h_prev, self._h_prev2)
            high = h * (cp * fp + c0 * f0 + c1 * self._f_prev + c2 * self._f_prev2)

            # AM3 supplies the lower-order estimate from the same evaluations.
            lp, l0, lm = Adams3PC._corrector_weights(h, self._h_prev)
            low = h * (lp * fp + l0 * f0 + lm * self._f_prev)

        # Save the step just used before choosing the next one.
        self._f_prev2, self._f_prev = self._f_prev, f0
        self._h_prev2, self._h_prev = self._h_prev, h
        if not starting:
            self.update_stepsize(high, low, U)
        return U + high


class Butcher_Tables:
    b2: torch.Tensor
    def __init__(self, name, device):
        if name == "RK4":
            A = torch.tensor([
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0]
            ], dtype=torch.float32)

            b = torch.tensor([1 / 6, 1 / 3, 1 / 3, 1 / 6], dtype=torch.float32)
            c = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
            b2 = torch.tensor([1 / 4, 1 / 4, 1 / 4, 1 / 4], dtype=torch.float32)

        elif name == "RK3_SSP4":
            A = torch.tensor([
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [1 / 6, 1 / 6, 1 / 6, 0.0]
            ], dtype=torch.float32)

            b = torch.tensor([1 / 6, 1 / 6, 1 / 6, 1 / 2], dtype=torch.float32)
            c = torch.tensor([0.0, 0.5, 1, 0.5], dtype=torch.float32)
            b2 = torch.tensor([1 / 4, 1 / 4, 1 / 4, 1 / 4], dtype=torch.float32)

        elif name == "RK3_SSP5":
            A = torch.tensor([
                [0.0, 0.0, 0.0, 0.0, 0],
                [0.37726891511710, 0.0, 0.0, 0.0, 0],
                [0.37726891511710, 0.37726891511710, 0.0, 0.0, 0],
                [0.16352294089771, 0.16352294089771, 0.16352294089771, 0.0, 0],
                [0.14904059394856, 0.14831273384724, 0.14831273384724, 0.34217696850008, 0],
            ], dtype=torch.float32)

            b = torch.tensor([0.19707596384481, 0.11780316509765, 0.11709725193772, 0.27015874934251, 0.29786487010104], dtype=torch.float32)
            c = torch.tensor([0, 0.37726891511710 , 0.75453783023419 , 0.49056882269314 , 0.78784303014311 ], dtype=torch.float32)
            b2 = torch.tensor([1/5, 1/5, 1/5, 1/5, 1/5], dtype=torch.float32)

        elif name == """RK3_SSP6""":
            A = torch.tensor([
                [0.0, 0.0, 0.0, 0.0, 0, 0],
                [0.28422, 0.0, 0.0, 0.0, 0, 0],
                [0.28422, 0.28422, 0.0, 0.0, 0, 0],
                [0.23071, 0.23071, 0.23071, 0.0, 0, 0],
                [0.13416, 0.13416, 0.13416, 0.16528, 0, 0],
                [0.13416, 0.13416, 0.13416, 0.16528, 0.28422, 0]
            ], dtype=torch.float32)

            b = torch.tensor([0.17016,  0.17016,  0.10198,  0.12563,  0.21604,  0.21604], dtype=torch.float32)
            c = torch.tensor([0, 0.28422, 0.56844 , 0.69213, 0.56776, 0.85198], dtype=torch.float32)
            b2 = torch.tensor([1/6, 1/6, 1/6, 1/6, 1/6, 1/6], dtype=torch.float32)

        elif name == """RK4_SSP5""":
            A = torch.tensor([
                [0.0, 0.0, 0.0, 0.0, 0],
                [0.39175222700392, 0.0, 0.0, 0.0, 0],
                [0.21766909633821, 0.36841059262959, 0.0, 0.0, 0],
                [0.08269208670950, 0.13995850206999,  0.25189177424738, 0.0, 0],
                [0.06796628370320, 0.11503469844438, 0.20703489864929, 0.54497475021237, 0],
            ], dtype=torch.float32)

            b = torch.tensor([0.14681187618661, 0.24848290924556, 0.10425883036650, 0.27443890091960, 0.22600748319395], dtype=torch.float32)
            c = torch.tensor([0., 0.39175222700392, 0.58607968896779 , 0.47454236302687, 0.93501063100924], dtype=torch.float32)
            b2 = torch.tensor([1 / 5, 1 / 5, 1 / 5, 1 / 5, 1 / 5], dtype=torch.float32)

        elif name == "RK4_SSP10":
            A = torch.tensor([
                [0]*10,
                [1/6] + [0]*9,
                [1/6]*2 + [0]*8,
                [1/6]*3 + [0]*7,
                [1/6]*4 + [0]*6,
                [1/15]*5 + [0]*5,
                [1 / 15] * 5 + [1/6] + [0]*4,
                [1 / 15] * 5 + [1/6]*2 + [0]*3,
                [1 / 15] * 5 + [1/6]*3 + [0]*2,
                [1 / 15] * 5 + [1/6]*4 + [0]*1,

            ], dtype=torch.float32)
            b = torch.tensor([1/10]*10, dtype=torch.float32)
            c = A.sum(dim=1)
            b2 = torch.tensor([1/5, 0, 0, 3/10, 0, 0, 1/5, 0, 3/10, 0], dtype=torch.float32)

        else:
            raise NotImplementedError("Unknown Butcher tableau")

        self.A, self.b, self.c = A.to(device), b.reshape(-1, 1, 1).to(device), c.to(device)
        self.b2 = b2.reshape(-1, 1, 1).to(device)


class ButcherAdapt(TSolver, Adaptive):
    def __init__(self, cells: FVMCells, equation, name, cfg: ConfigFVM):
        super().__init__(cells, eq=equation, cfg=cfg)
        """
        Initializes the solver with a Butcher tableau.
        """

        tables = Butcher_Tables(name, cells.device)

        self.A = tables.A.unsqueeze(-1).unsqueeze(-1)
        self.b = tables.b
        self.b2 = tables.b2
        self.c = tables.b
        self.stages = self.b.shape[0]

        self._adapt_init(order=4, atol=2e-3, rtol=2e-3, mtol=1e-6, alphas=(0.8, 0.995), dt_min=self.dt*0.5, device=cfg.device)

    def _step(self, t) -> torch.Tensor:
        """
        Take one step of the ODE solver.

        Returns:
            torch.Tensor: Updated state after one step.
        """

        state_0 = self.cells.state
        # Keep stages separate to avoid copying the stacked buffer on each update.
        k = [self.dt * self._forward_state(state_0)]

        for i in range(1, self.stages):
            increment = sum(self.A[i, j] * k[j] for j in range(i))
            k.append(self.dt * self._forward_state(state_0 + increment))

        # Combine stages to compute next state, using lower accuracy state as adaptive stepsize estimate
        dU_high = sum(self.b[j] * k[j] for j in range(self.stages))
        dU_low = sum(self.b2[j] * k[j] for j in range(self.stages))

        self.update_stepsize(dU_high, dU_low, state_0)
        U_next_high = state_0 + dU_high

        return U_next_high


class Butcher(TSolver):
    def __init__(self, cells: FVMCells, equation, name, cfg: ConfigFVM):
        super().__init__(cells, eq=equation, cfg=cfg)
        """
        Initializes the solver with a Butcher tableau.

        Args:
            A (torch.Tensor): 2D tensor of stage coefficients with shape (s, s),
                              where s is the number of stages.
            b (torch.Tensor): 1D tensor of weights for combining stages.
            c (torch.Tensor): 1D tensor of time coefficients for each stage.
        """

        tables = Butcher_Tables(name, cells.device)

        self.A = tables.A
        self.b = tables.b
        self.c = tables.b
        self.stages = self.b.shape[0]

    def _step(self, t) -> torch.Tensor:
        """
        Take one step of the ODE solver.

        Returns:
            torch.Tensor: Updated state after one step.
        """

        state_0 = self.cells.state
        primatives, _ = self.cells.get_values()

        k = torch.zeros((self.stages, *state_0.shape), dtype=state_0.dtype, device=state_0.device)  # shape = [stages, n_cells, n_comp]
        for i in range(self.stages):
            if i == 0:
                increment = 0
            else:
                # Compute the increment for y using previous stages
                increment = (self.A[i, :i].unsqueeze(-1).unsqueeze(-1) * k[:i]).sum(dim=0)
            # Evaluate the derivative at the stage time and state
            k_i = self.dt * self._forward_state(state_0 + increment)
            k[i] = k_i

        # Combine stages to compute next state
        U_next_high = state_0 + torch.sum(self.b * k, dim=0)
        return U_next_high


class Euler(TSolver):
    def __init__(self, cells: FVMCells, equation, cfg: ConfigFVM):
        super().__init__(cells, eq=equation, cfg=cfg)
        self.eq = equation

    def _step(self, t):
        """U^{i+1} = U^i + dt * f(U^i)"""

        dUdt = self.eq.forward(self.cells.get_values()[0])
        U_i_1 = self.cells.state + self.dt * dUdt

        return U_i_1
