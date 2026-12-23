"""Conservative finite-volume march of the equilibrium chromatography balance (Rhee, Aris and Amundson 1970, Eq 1.1).

The balance dc_i/dx + df_i/dtau = 0 with f_i = eps c_i + (1 - eps) n_i and the competitive Langmuir isotherm n_i = N K_i c_i / D,
D = 1 + sum K_j c_j (Eqs 1.1, 1.2, 2.1), marched explicitly in the conserved total concentration f. Space is the
marching direction of the physics (every speed 1/sigma is positive), tau plays the role of time. No wave theory enters.
"""
import numpy as np
from pymrm import (construct_convflux_upwind, construct_div, construct_grad,
                   interp_cntr_to_stagg_tvd, minmod)

EPS = 0.4          # bed void fraction (p. 438)
NCAP = 1.0         # N, mol per litre of adsorbent (p. 438)
K_EX = (5.0, 10.0, 15.0)   # K of Examples 2, 3 and 5 (L/mol)


def f_of_c(c, K, eps=EPS, ncap=NCAP):
    """Total concentration f_i = eps c_i + (1 - eps) N K_i c_i / D (Eqs 1.2, 2.1); ``c`` has the species on the last axis."""
    c = np.asarray(c, float)
    D = 1.0 + c @ np.asarray(K)
    return eps * c + (1.0 - eps) * ncap * np.asarray(K) * c / D[..., None]


def c_of_f(f, K, eps=EPS, ncap=NCAP, tol=1e-15, maxit=100, D0=None, return_D=False):
    """Exact inversion f -> c cell by cell.

    D is the root >= 1 of G(D) = D - 1 - sum_i K_i f_i D/(eps D + (1 - eps) N K_i); G(1) <= 0 and G is convex (each term
    D/(eps D + a) is concave), so Newton from any start decreases monotonically to the root once it is on its right side, and
    the first step from the left lands there. The default start is the upper bound 1 + sum K_i f_i/eps; ``D0`` is a warm start.
    """
    K = np.asarray(K, float)
    a = (1.0 - eps) * ncap * K
    Kf = f * K
    D = 1.0 + Kf.sum(-1) / eps if D0 is None else np.asarray(D0, float).copy()
    for _ in range(maxit):
        den = eps * D[..., None] + a
        r = Kf / den
        G = D - 1.0 - D * r.sum(-1)
        dG = 1.0 - (r * a / den).sum(-1)
        dD = G / dG
        D = D - dD
        if np.max(np.abs(dD) / D) < tol:
            break
    c = f * D[..., None] / (eps * D[..., None] + a)
    return (c, D) if return_D else c


def accumulation_jacobian(c, K, eps=EPS, ncap=NCAP):
    """df_i/dc_j per cell, shape (n, M, M): eps delta_ij + (1 - eps) N K_i (delta_ij/D - K_j c_i/D^2)."""
    K = np.asarray(K, float)
    D = 1.0 + c @ K
    M = len(K)
    J = -(1.0 - eps) * ncap * K[None, :, None] * c[:, :, None] * K[None, None, :] / D[:, None, None] ** 2
    idx = np.arange(M)
    J[:, idx, idx] += eps + (1.0 - eps) * ncap * K[None, :] / D[:, None]
    return J


class Chromatogram:
    """Explicit march of Eq 1.1 on a uniform grid with pymrm face values.

    Parameters
    ----------
    n, length : int, float
        Number of cells and column length (dimensionless x).
    K : sequence of float
        Langmuir constants K_i (L/mol).
    scheme : {"upwind", "minmod"}
        ``construct_convflux_upwind`` faces, or those plus the TVD correction of ``interp_cntr_to_stagg_tvd`` with minmod
        (SSP-RK2 in time).
    conservative : bool
        True marches the conserved f; False marches c with f'(c) dc/dtau (the non-conservative form, a defect).
    ncap : float
        N of the isotherm used by the march (a defect when it differs from the N that defines the test).
    extra_diffusion : float
        Coefficient a of an added diffusive flux D = a h^(1/2) (a defect; 0 for the model).
    ghost : bool
        True limits the first interior face with a ghost cell that holds the inlet value (the model); False uses the face
        values of ``interp_cntr_to_stagg_tvd`` on the grid as it stands (a defect of the break table).
    """

    def __init__(self, n, length, K=K_EX, scheme="upwind", conservative=True, ncap=NCAP, extra_diffusion=0.0, eps=EPS, ghost=True):
        self.n, self.length, self.K, self.eps, self.ncap = n, length, np.asarray(K, float), eps, ncap
        self.scheme, self.conservative, self.ghost = scheme, conservative, ghost
        self.m = len(self.K)
        self.h = length / n
        self.shape = (n, self.m)
        self.x_f = np.linspace(0.0, length, n + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        # convection flux = c (velocity 1 in x). Inlet face value cin(tau) enters through shapes_d (d = 1 is a
        # coefficient on the external vector); the outlet is first-order outflow.
        self.bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})   # c(0) = cin (left), outflow at x = length
        conv, bc_left, _ = construct_convflux_upwind(self.shape, self.x_f, self.x_c, self.bc, v=1.0,
                                                     shapes_d=((1, self.m), None))
        self.conv, self.bc_left = conv, bc_left
        self.x_f_ext = np.concatenate([[-self.h], self.x_f])      # one ghost cell [-h, 0] at the inlet
        self.x_c_ext = 0.5 * (self.x_f_ext[:-1] + self.x_f_ext[1:])
        self.div = construct_div(self.shape, self.x_f, nu=0)   # nu = 0: plane geometry
        self.dt = 0.9 * eps * self.h
        self.dcoef = extra_diffusion * np.sqrt(self.h)
        if self.dcoef:
            grad, grad_left, _ = construct_grad(self.shape, self.x_f, self.x_c, self.bc, shapes_d=((1, self.m), None))
            self.grad, self.grad_left = grad, grad_left

    def rate(self, c, cin):
        """-d(flux)/dx for the cell values c (n, M) and inlet value cin (M,)."""
        cflat = c.reshape(-1)
        flux = self.conv @ cflat + self.bc_left @ cin
        if self.scheme == "minmod" and not self.ghost:
            bc = ({"a": 0.0, "b": 1.0, "d": cin.reshape(1, -1)}, {"outflow": True})
            _, dc_f = interp_cntr_to_stagg_tvd(c, self.x_f, self.x_c, bc, 1.0, tvd_limiter=minmod)
            flux = flux + dc_f.reshape(-1)
        elif self.scheme == "minmod":
            # TVD correction on the grid extended by one ghost cell that holds the inlet value, so that the first
            # interior face is limited with a full cell spacing (the inlet face itself has no correction: its
            # upwind neighbour equals the ghost value).
            c_ext = np.vstack([cin.reshape(1, -1), c])
            bc = ({"a": 0.0, "b": 1.0, "d": cin.reshape(1, -1)}, {"outflow": True})
            _, dc_ext = interp_cntr_to_stagg_tvd(c_ext, self.x_f_ext, self.x_c_ext, bc, 1.0, tvd_limiter=minmod)
            flux = flux + dc_ext[1:].reshape(-1)
        if self.dcoef:
            flux = flux - self.dcoef * (self.grad @ cflat + self.grad_left @ cin)   # diffusive flux -D dc/dx
        return -(self.div @ flux).reshape(self.shape)

    def initial(self, c_init):
        """Total concentration f of the initial bed: ``c_init`` is one uniform state (M,) or a bed profile (n, M)."""
        c0 = np.asarray(c_init, float)
        if c0.shape == (self.m,):
            c0 = np.tile(c0, (self.n, 1))
        elif c0.shape != self.shape:
            raise ValueError(f"c_init must have shape ({self.m},) or {self.shape}, not {c0.shape}")
        return f_of_c(c0, self.K, self.eps, self.ncap)

    def _tendency(self, f, cin):
        """d f/d tau and the corresponding c, for the conservative or the non-conservative form."""
        c, self._D = c_of_f(f, self.K, self.eps, self.ncap, D0=getattr(self, "_D", None), return_D=True)
        r = self.rate(c, cin)
        return r, c

    def _step_conservative(self, f, tau, dt, cin):
        """One step of the conserved variable f; returns the new f, the inflow and outflow integrals of the step, the inversion residual."""
        a_in = np.asarray(cin(tau, +1), float)
        r1, c1 = self._tendency(f, a_in)
        f1 = f + dt * r1
        resid = float(np.max(np.abs(f_of_c(c1, self.K, self.eps, self.ncap) - f)) / max(np.max(f), 1e-300))
        if self.scheme == "upwind":
            return f1, dt * a_in, dt * c1[-1], resid
        b_in = np.asarray(cin(tau + dt, -1), float)
        r2, c2 = self._tendency(f1, b_in)
        return 0.5 * f + 0.5 * (f1 + dt * r2), 0.5 * dt * (a_in + b_in), 0.5 * dt * (c1[-1] + c2[-1]), resid

    def _step_nonconservative(self, f, tau, dt, cin):
        """The defect: c marched with f'(c) dc/dtau = rate, with no conserved variable."""
        a_in = np.asarray(cin(tau, +1), float)
        c = c_of_f(f, self.K, self.eps, self.ncap)
        J = accumulation_jacobian(c, self.K, self.eps, self.ncap)
        c1 = c + dt * np.linalg.solve(J, self.rate(c, a_in)[..., None])[..., 0]
        if self.scheme == "upwind":
            return f_of_c(c1, self.K, self.eps, self.ncap), dt * a_in, dt * c[-1], 0.0
        b_in = np.asarray(cin(tau + dt, -1), float)
        J1 = accumulation_jacobian(c1, self.K, self.eps, self.ncap)
        c2 = c1 + dt * np.linalg.solve(J1, self.rate(c1, b_in)[..., None])[..., 0]
        return f_of_c(0.5 * c + 0.5 * c2, self.K, self.eps, self.ncap), 0.5 * dt * (a_in + b_in), 0.5 * dt * (c[-1] + c1[-1]), 0.0

    def run(self, cin, c_init, snaps):
        """March to each snapshot time; ``cin(tau, side)`` is the inlet concentration vector (``side`` = +1 for a step that
        starts at ``tau``, -1 for a step that ends there, so that a switch on a step boundary is exact). ``c_init`` is one
        uniform state (M,) or a bed profile (n, M), such as the result of an earlier run; ``tau`` starts at 0 in every run.

        Returns ``{tau: c (n, M)}``. ``self.balance[tau]`` holds, per species, inventory change minus inflow integral plus outflow
        integral (both integrals accumulated with the stage weights of the scheme), and ``self.last["resid"]`` the inversion
        residual max |f(c(f)) - f| / max f.
        """
        step = self._step_conservative if self.conservative else self._step_nonconservative
        f = self.initial(c_init)
        self.balance, self.inv0 = {}, self.h * f.sum(axis=0)
        out, tau, resid = {}, 0.0, 0.0
        int_in, int_out = np.zeros(self.m), np.zeros(self.m)
        for tn in snaps:
            while tau < tn - 1e-12 * tn:
                dt = min(self.dt, tn - tau)
                f, d_in, d_out, r = step(f, tau, dt, cin)
                int_in, int_out, resid = int_in + d_in, int_out + d_out, max(resid, r)
                tau = tn if abs(tau + dt - tn) < 1e-12 * tn else tau + dt
            out[tn] = c_of_f(f, self.K, self.eps, self.ncap)
            self.balance[tn] = self.h * f.sum(axis=0) - self.inv0 - int_in + int_out   # inventory change minus (in - out): zero for a conservative scheme
        self.last = {"f": f, "int_in": int_in, "int_out": int_out, "resid": resid}
        return out

    def inventory(self, f=None):
        """Per-species total of f over the bed, h sum_j f_j."""
        f = self.last["f"] if f is None else f
        return self.h * f.sum(axis=0)
