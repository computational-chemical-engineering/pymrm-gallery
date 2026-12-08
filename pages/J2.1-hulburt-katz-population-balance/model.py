"""Finite-volume population balance of page J2.1 (Hulburt and Katz, 1964), cases D and L.

The balance in the size coordinate (Eq 3.18 with ``w = 0``, batch, constant ``g`` and ``b``) in the page's
dimensionless variables is ``df/dtau + d(G(rho) f)/d rho = 0`` on ``rho >= 1`` with the nucleation flux
``G(1) f(1) = 1`` entering at ``rho = 1`` (nuclei at ``r0``, Eq 3.2) and an empty start. Growth is
``G = 1/rho`` (case D, Eq 3.9) or ``G = 1 + kappa rho`` (case L, Eq 3.5). Growth is convection in the size
coordinate: ``construct_convflux_upwind`` with the face velocity ``G(rho_f)``, the inflow face value that carries
the nucleation flux, ``{"outflow": True}`` at ``rho_max`` and ``construct_div``.

Moments of the cell values are ``sum_i f_i int_cell rho^n d rho`` with exact cell integrals.
"""

import math

import numpy as np
from scipy.sparse import block_array, csc_array, eye_array
from scipy.sparse.linalg import expm_multiply

from pymrm import ConvFluxTVD, NewtonBreakdown, construct_convflux_upwind, construct_div, newton

RHO_MAX = {"D": 8.0, "L": 12.0}         # CHOSEN: beyond the moments carried past rho_max, see the page's V4


def growth(case, par):
    """Growth velocity ``G(rho)`` of the case: ``1/rho`` (D) or ``1 + kappa rho`` (L)."""
    if case == "D":
        return lambda r: 1.0 / r
    return lambda r: 1.0 + par["kappa"] * r


def nucleation_value(case, par):
    """Inflow face value ``f_in`` so that ``G(1) f_in = 1``: 1 for D, ``1/(1 + kappa)`` for L."""
    return 1.0 if case == "D" else 1.0 / (1.0 + par["kappa"])


class FVBalance:
    """Semi-discrete balance ``df/dtau = A f + s`` on uniform cells of ``[1, rho_max]``.

    Parameters
    ----------
    case : {"D", "L"}
        Growth law.
    cells_per_unit : int
        Cells per unit of ``rho``; ``h = 1/cells_per_unit``.
    par : dict
        The page's constants (``closed_form.PAR``); only ``kappa`` is used here.
    rho_max : float, optional
        Outer end of the domain (default ``RHO_MAX[case]``).
    vshift : float
        Defect: the face velocity is evaluated at ``rho_f + vshift``.
    nucleation_scale : float
        Defect: the inflow value, so the nucleation flux, is multiplied by it.
    """

    def __init__(self, case, cells_per_unit, par, rho_max=None, vshift=0.0, nucleation_scale=1.0):
        self.case, self.par = case, par
        self.rho_max = RHO_MAX[case] if rho_max is None else float(rho_max)
        self.n = int(round((self.rho_max - 1.0) * cells_per_unit))
        self.x_f = np.linspace(1.0, self.rho_max, self.n + 1)
        self.G = growth(case, par)
        self.v_f = self.G(self.x_f + vshift)[:, None]           # face velocity, shape (n + 1, 1)
        f_in = nucleation_scale * nucleation_value(case, par)
        # left face value f_in: a*dc/dn + b*c = d with a = 0, b = 1 gives c_face = d (inflow carries the nucleation);
        # right: first-order outflow, the face value is the adjacent cell value
        self.bc = ({"a": 0.0, "b": 1.0, "d": f_in}, {"outflow": True})
        self.div = construct_div((self.n, 1), self.x_f, nu=0)         # nu = 0: Cartesian in the size coordinate
        conv, conv_bc = construct_convflux_upwind((self.n, 1), self.x_f, bc=self.bc, v=self.v_f)
        self.A = -(self.div @ conv)
        self.s = -(self.div @ conv_bc).toarray()                      # shape (n, 1)

    def moment(self, f, n):
        """Moment ``m_n`` of cell values ``f``: ``sum_i f_i int_cell rho^n d rho``."""
        e = self.x_f
        w = np.log(e[1:] / e[:-1]) if n == -1 else (e[1:] ** (n + 1) - e[:-1] ** (n + 1)) / (n + 1)
        return float(np.sum(w * np.ravel(f)))

    def moments(self, f, ns=(-1, 0, 1, 2, 3, 4)):
        """Dictionary of moments ``m_n`` for ``ns``."""
        return {n: self.moment(f, n) for n in ns}

    def solve_exact_time(self, tau):
        """The cell values at ``tau``: ``expm_multiply`` of the constant operator, augmented for the source."""
        n = self.n
        M = block_array([[self.A, csc_array(self.s)], [None, csc_array((1, 1))]], format="csc")
        z0 = np.zeros(n + 1)
        z0[-1] = 1.0
        return expm_multiply(M * tau, z0)[:n]

    def solve_implicit(self, tau, n_steps, theta=1.0, tol=1e-12):
        """Implicit theta steps, ``n_steps`` equal steps, one ``pymrm.newton`` solve per step.

        ``theta = 1`` is backward Euler (the page's scheme); ``theta = 0.5`` is Crank-Nicolson (a defect row of
        the page). The system is linear, so Newton solves it in its first step and the second confirms.
        Returns the cell values at ``tau`` and the largest Newton iteration count of the steps. Every solve is
        checked: ``success`` must be true, a ``NewtonBreakdown`` propagates.
        """
        dt = tau / n_steps
        J = eye_array(self.n, format="csc") / dt - theta * self.A      # constant: assembled once
        f = np.zeros((self.n, 1))
        nit = 0

        def fun(x, f_old):
            rhs = theta * (self.A @ x) + (1.0 - theta) * (self.A @ f_old) + self.s
            return (x - f_old) / dt - rhs, J

        for _ in range(n_steps):
            res = newton(fun, f, args=(f,), tol=tol, maxfev=10)
            if not res.success:
                raise RuntimeError(f"newton did not converge: status {res.status}, {res.message}")
            nit = max(nit, res.nit)
            f = res.x
        return f, nit

    def solve_tvd(self, tau, limiter, cfl=0.5):
        """The same balance with ``ConvFluxTVD`` in place of upwind; time by the three-stage SSP Runge-Kutta scheme.

        The step is ``dt = cfl h / max G``. Used only for the defect row of the upper order window.
        """
        tvd = ConvFluxTVD((self.n, 1), self.x_f, bc=self.bc, tvd_limiter=limiter)
        h = self.x_f[1] - self.x_f[0]
        n_steps = int(math.ceil(tau * float(np.max(self.v_f)) / (cfl * h)))
        dt = tau / n_steps

        def L(y):
            flux, _ = tvd(y, self.v_f)
            return -(self.div @ flux)

        y = np.zeros((self.n, 1))
        for _ in range(n_steps):
            y1 = y + dt * L(y)
            y2 = 0.75 * y + 0.25 * (y1 + dt * L(y1))
            y = y / 3.0 + 2.0 / 3.0 * (y2 + dt * L(y2))
        if not np.all(np.isfinite(y)):
            raise RuntimeError("non-finite cell values in the Runge-Kutta march")
        return y


def moments_beyond(fb, f, rho_cut, ns=(-1, 0, 1, 2, 3, 4)):
    """Moments carried by the cells of ``fb`` at ``rho >= rho_cut`` (the tail past the page's ``rho_max``)."""
    e = fb.x_f
    keep = e[1:] > rho_cut + 1e-12
    out = {}
    for n in ns:
        w = np.log(e[1:] / e[:-1]) if n == -1 else (e[1:] ** (n + 1) - e[:-1] ** (n + 1)) / (n + 1)
        out[n] = float(np.sum((w * np.ravel(f))[keep]))
    return out
