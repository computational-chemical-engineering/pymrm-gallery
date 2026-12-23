"""One- and two-phase packed-bed heat models of Vortmeyer and Schaefer (1974).

Model code of gallery page D2.5. The page imports these; the data loading, the
studies, the plots and the claims stay in the notebook.

Everything is dimensionless (EQUATIONS.md E10 of the build notes): ``zeta = x/L``,
``tau = t w/L`` with ``w = mdot c/((1 - eps) rho_s c_s)`` the thermal front speed,
and the groups

``St = h a L/(mdot c)``, ``beta0 = (1 - eps) h/(mdot c)``, ``Pe0 = mdot c L/lambda_0``,
``1/Pe = 1/Pe0 + 1/St`` (the paper's Eq. 15).

Contents
--------
nu_eq18, nu_eq19, nu_eq19a, krupiczka, delta_eff
    The paper's correlations (Eqs. 18, 19, 19a, Krupiczka's relation of p. 489) and
    Eq. 17 solved for Yagi's delta.
bed_groups
    The dimensionless groups of a bed from Re, Pr, eps, L/d and lambda_s/lambda_f.
cumulant_rates, skewness
    Growth rates of the cumulants of the two-phase solid profile in an unbounded
    bed and the skewness they imply.
one_phase_exit_variance
    Closed-form variance of the one-phase exit response (Danckwerts conditions).
linear_upwind
    The linear second-order upwind face value as a limiter for ``ConvFluxTVD``.
TwoPhase, OnePhase
    The two models on pymrm operators, assembled once as one constant linear
    system ``M dx/dtau = A x + b`` in the layout ``(n, n_fields)``; each has a BDF2
    march, the steady exit-moment solves and the boundary reads.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.sparse import csc_array, diags_array, eye_array
from scipy.sparse.linalg import splu

from pymrm import (BlockLayout, ConvFluxTVD, compute_boundary_values,
                   construct_boundary_value_matrices, construct_div, construct_grad)

__all__ = ["nu_eq18", "nu_eq19", "nu_eq19a", "krupiczka", "delta_eff", "bed_groups",
           "cumulant_rates", "skewness", "one_phase_exit_variance", "linear_upwind",
           "TwoPhase", "OnePhase", "march_bdf2"]


# --------------------------------------------------------------------------- closed forms

def nu_eq18(Re, k):
    """Littman and Sliva's Nu = 0.89 Re^0.41 (Eq. 18), constants from the dictionary ``k``."""
    return k["nu18_c"] * np.asarray(Re, float) ** k["nu18_m"]


def nu_eq19(Re, Pr, k):
    """Nu = 1.75 Re^0.49 Pr^(1/3) (Eq. 19), constants from ``k``."""
    return k["nu19_c"] * np.asarray(Re, float) ** k["nu19_m"] * Pr ** k["pr_exp"]


def nu_eq19a(Re, Pr, k):
    """Nu = 1.03 Re^0.59 Pr^(1/3) (Eq. 19a), constants from ``k``."""
    return k["nu19a_c"] * np.asarray(Re, float) ** k["nu19a_m"] * Pr ** k["pr_exp"]


def krupiczka(lam_ratio, eps, k):
    """Stagnant conductivity lambda_0/lambda_f of Krupiczka's relation (p. 489).

    ``(ls/lf)^(0.280 - 0.757 log10 eps - 0.057 log10(ls/lf))``.
    """
    expo = k["krup_a"] - k["krup_b"] * math.log10(eps) - k["krup_c"] * math.log10(lam_ratio)
    return lam_ratio ** expo


def delta_eff(Re, Pr, eps, nu):
    """Yagi's delta implied by Eq. 17: delta = Re Pr/(6 (1 - eps) Nu)."""
    return np.asarray(Re, float) * Pr / (6.0 * (1.0 - eps) * nu)


def bed_groups(Re, Pr, eps, L_over_d, lam_ratio, k, nu=None, lam0_over_lamf=None,
               exchange_factor=1.0):
    """Dimensionless groups of a bed.

    Parameters
    ----------
    Re, Pr, eps, L_over_d : float
        Particle Reynolds and Prandtl numbers, void fraction, bed length over
        particle diameter.
    lam_ratio : float
        lambda_s/lambda_f, used in Krupiczka's relation.
    k : dict
        The printed constants.
    nu : float, optional
        Nusselt number; default Eq. 19 at ``Re``, which holds for 13 < Re < 180
        (a warning is issued outside that range when ``nu`` is not given).
    lam0_over_lamf : float, optional
        Stagnant conductivity ratio; default Krupiczka's relation.
    exchange_factor : float, optional
        Factor on the exchange term of Eq. 15 (1 in the model; other values
        exist for the break table).

    Returns
    -------
    dict
        ``Nu, St, beta0, lam0, Pe0, Pe, inv_St, exchange_share``.
    """
    if nu is None and not 13.0 < Re < 180.0:
        warnings.warn(f"Re = {Re:g} is outside 13 < Re < 180, the range of Eq. 19; pass nu=nu_eq18(Re, k) "
                      "(0.6 < Re < 13) or nu=nu_eq19a(Re, Pr, k) (Re > 180)", UserWarning, stacklevel=2)
    Nu = float(nu_eq19(Re, Pr, k)) if nu is None else float(nu)
    lam0 = krupiczka(lam_ratio, eps, k) if lam0_over_lamf is None else lam0_over_lamf
    RePr = Re * Pr
    St = 6.0 * (1.0 - eps) * Nu * L_over_d / RePr          # h a L/(mdot c), a = 6(1-eps)/d
    beta0 = (1.0 - eps) * Nu / RePr                         # (1-eps) h/(mdot c)
    Pe0 = RePr * L_over_d / lam0 if lam0 > 0 else math.inf  # mdot c L/lambda_0
    inv_Pe = 1.0 / Pe0 + exchange_factor / St               # Eq. 15 divided by mdot c L
    return dict(Nu=Nu, St=St, beta0=beta0, lam0=lam0, Pe0=Pe0, Pe=1.0 / inv_Pe,
                inv_St=1.0 / St, exchange_share=(exchange_factor / St) / inv_Pe)


def cumulant_rates(St, Pe0):
    """Rates d kappa_n/d tau of the two-phase solid profile in an unbounded bed.

    From the exact growth exponent ``g(q) = q/(1 - q/St) + q^2/Pe0`` of Eqs. 5-6:
    ``kappa_n' = n! [q^n] g``.

    Returns
    -------
    tuple of float
        ``(kappa1', kappa2', kappa3', kappa4')`` = ``(1, 2(1/Pe0 + 1/St), 6/St^2, 24/St^3)``.
    """
    return 1.0, 2.0 * (1.0 / Pe0 + 1.0 / St), 6.0 / St ** 2, 24.0 / St ** 3


def skewness(tau, St, Pe0):
    """Skewness kappa3/kappa2^1.5 of the unbounded two-phase solid profile at ``tau``."""
    _, k2, k3, _ = cumulant_rates(St, Pe0)
    return k3 * tau / (k2 * tau) ** 1.5


def one_phase_exit_variance(Pe):
    """Variance of the exit response of the one-phase model under Danckwerts' conditions.

    ``2/Pe - 2 (1 - exp(-Pe))/Pe^2`` (in units of the mean residence time squared).
    """
    return 2.0 / Pe - 2.0 * (-math.expm1(-Pe)) / Pe ** 2


# --------------------------------------------------------------------------- pymrm models

def linear_upwind(c_norm, x_norm_c, x_norm_d):
    """Linear second-order upwind face value, written as a ``ConvFluxTVD`` limiter.

    In normalised variables the face value of the straight line through the
    upwind point U and the cell C is ``c_norm x_norm_d/x_norm_c``, so the
    correction is ``c_norm (x_norm_d - x_norm_c)/x_norm_c``. The face value is
    linear in the cell values: the flux operator is a constant matrix.
    """
    return c_norm * (x_norm_d - x_norm_c) / x_norm_c


linear_upwind.derivative = lambda c_norm, x_norm_c, x_norm_d: (
    np.ones_like(c_norm) * (x_norm_d - x_norm_c) / x_norm_c)


def _linear_flux(tvd, n, rng_seed=12345, d=None):
    """Constant matrix and affine part of a linear TVD flux, with the linearity checked.

    The Jacobian is taken at a state with no two equal neighbours (where a TVD
    face falls back to upwind), and the flux at the zero state gives the
    boundary part. Raises when the flux is not affine (a nonlinear limiter).
    """
    rng = np.random.default_rng(rng_seed)
    probe = rng.random(n)
    if d is None:
        flux0 = tvd(np.zeros(n), 1.0)[0].ravel()
        flux_p, jac = tvd(probe, 1.0)
        extra = None
        gap = np.max(np.abs(flux_p.ravel() - (jac @ probe + flux0)))
    else:
        flux0 = np.zeros(n + 1)
        flux_p, jac, jac_l, _ = tvd(probe, 1.0, d=(d, None))
        extra = jac_l
        gap = np.max(np.abs(flux_p.ravel() - (jac @ probe + jac_l @ d)))
    if gap > 1e-10:
        raise ValueError(f"limiter is not linear: affine gap {gap:.2e}")
    return jac, flux0, extra


def march_bdf2(A, b, mass, x0, dt, n_steps, start_steps=1, at=None, order=2,
               permc_spec=None):  # codehealth: allow params -- solver knobs of one march
    """BDF2 march of ``mass * dx/dtau = A x + b`` with one LU per step size.

    Parameters
    ----------
    A : scipy.sparse.csc_array
        Constant system matrix.
    b : numpy.ndarray
        Constant source.
    mass : numpy.ndarray
        Diagonal of the mass matrix (0 on algebraic rows).
    x0 : numpy.ndarray
        Initial state.
    dt : float
        Step.
    n_steps : int
        Number of steps of size ``dt``.
    start_steps : int, optional
        The first step ``dt`` is taken as ``start_steps`` implicit-Euler steps of
        ``dt/start_steps``.
    at : iterable of int, optional
        Step numbers whose states are returned (0 is ``x0``); default every step.
    order : {1, 2}, optional
        2 for BDF2; 1 marches implicit Euler throughout (exists for the break table).
    permc_spec : str, optional
        Column ordering of ``splu`` (default SuperLU's); a second ordering
        measures the round-off of the march.

    Returns
    -------
    dict
        ``{k: x}`` at ``tau = k dt`` for the requested steps.
    """
    opts = {} if permc_spec is None else {"permc_spec": permc_spec}
    M = diags_array(mass, format="csc")
    h = dt / start_steps
    lu_e = splu(csc_array(M / h - A), **opts)
    wanted = set(range(n_steps + 1)) if at is None else {int(k) for k in at}
    out = {}

    def keep(k, x):
        if k in wanted:
            out[k] = x.copy()

    x = x0.copy()
    keep(0, x)
    for _ in range(start_steps):
        x = lu_e.solve(mass * x / h + b)
    keep(1, x)
    if order == 1:
        lu_1 = splu(csc_array(M / dt - A), **opts)
        for k in range(2, n_steps + 1):
            x = lu_1.solve(mass * x / dt + b)
            keep(k, x)
        return out
    lu = splu(csc_array(1.5 * M / dt - A), **opts)
    x_old = x0.copy()
    for k in range(2, n_steps + 1):
        x_new = lu.solve(mass * (2.0 * x - 0.5 * x_old) / dt + b)
        x_old, x = x, x_new
        keep(k, x)
    return out


def _rank_one(col, row):
    """Sparse outer product of two mostly-zero vectors (a boundary coupling)."""
    return csc_array(np.atleast_2d(col).T) @ csc_array(np.atleast_2d(row))


class TwoPhase:
    """Eqs. 5-6 with the boundary conditions 20, 21 and 24, on pymrm operators.

    Unknowns ``x`` in the layout ``(n, 2)``: field 0 the solid temperature
    theta, field 1 the gas temperature u. Gas rows are algebraic (no gas
    heat capacity):

    ``theta_tau = theta_zz/Pe0 + St (u - theta)``,  ``u_z = St (theta - u)``.

    Parameters
    ----------
    St, beta0, Pe0 : float
        Groups of EQUATIONS E10.
    n : int
        Cells on ``0 <= zeta <= 1``.
    limiter : callable, optional
        ``ConvFluxTVD`` limiter of the gas convection; default linear
        second-order upwind. Must give an affine flux.
    bc21_sign : float, optional
        Sign of the normal in Eq. 21 (+1 in the model; -1 exists for the break
        table).

    Attributes
    ----------
    A, b, mass : the constant system ``mass * dx/dtau = A x + b``.
    z_f, z_c : faces and cell centres.
    """

    n_fields = 2

    def __init__(self, St, beta0, Pe0, n=810, limiter=linear_upwind, bc21_sign=1.0):
        self.St, self.beta0, self.Pe0, self.n = St, beta0, Pe0, n
        self.z_f = np.linspace(0.0, 1.0, n + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        shape = (n, 1)                                   # one field per operator, never (n,)
        self.shape = shape
        D = 1.0 / Pe0
        # Solid, zeta = 0, Eq. 21: -(1/Pe0) dtheta/dzeta = beta0 (1 - theta). n = -zeta, so
        # (1/Pe0) dtheta/dn + beta0 theta = beta0  ->  a = 1/Pe0, b = beta0, d = 1 * [beta0]
        # Solid, zeta = 1, Eq. 24: beta0 (theta - u + theta_z/Pe0) + theta_z/Pe0 = 0. n = +zeta, so
        # ((1 + beta0)/Pe0) dtheta/dn + beta0 theta = beta0 u(1)  ->  d = 1 * [beta0 u(1)]
        # Both d are coefficients on external vectors (shapes_d): the right one carries the
        # gas exit value, an unknown of the same solve, so the operator stays constant.
        self.bc_s = ({"a": bc21_sign * D, "b": beta0, "d": 1.0},
                     {"a": (1.0 + beta0) * D, "b": beta0, "d": 1.0})
        grad, gbl, gbr = construct_grad(shape, self.z_f, self.z_c, self.bc_s,
                                        shapes_d=((1, 1), (1, 1)))
        div = construct_div(shape, self.z_f, nu=0)        # nu = 0: Cartesian bed
        self._grad, self._gbl, self._gbr = grad, gbl, gbr
        # Gas, zeta = 0, Eq. 20: u(0) = 1 - beta0 + beta0 theta(0): Dirichlet a = 0, b = 1,
        # d = 1 * [u_in], u_in an external value set by the solid face value.
        # Gas, zeta = 1: convection only, {"outflow": True} (face value = last cell).
        self.bc_g = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        tvd = ConvFluxTVD(shape, self.z_f, self.z_c, self.bc_g, tvd_limiter=limiter,
                          shapes_d=((1, 1), None))
        jac_g, _, jac_gl = _linear_flux(tvd, n, d=np.array([0.7]))
        self._jac_g = jac_g
        # gas exit face value as a row (the outflow face carries the last cell)
        self.r_out = jac_g[[n], :].toarray().ravel()
        # solid face value at zeta = 0 from the Robin condition, theta_f0 = B th + B_d [beta0]
        Bm, Bd = construct_boundary_value_matrices(shape, self.z_f, self.z_c, self.bc_s[0],
                                                   bound_id=0, shape_d=(1, 1))
        self.B0 = Bm.toarray().ravel()
        self.B0d = float(np.asarray(Bd.todense()).ravel()[0])
        I = eye_array(n, format="csc")
        dg_l = np.asarray((div @ gbl).todense()).ravel()       # times [beta0]
        dg_r = np.asarray((div @ gbr).todense()).ravel()       # times [beta0 u(1)]
        dj_l = np.asarray((div @ jac_gl).todense()).ravel()    # times [u_in]
        A_ss = D * (div @ grad) - St * I
        A_sg = St * I + _rank_one(D * beta0 * dg_r, self.r_out)   # Eq. 24's u(1) in the solid
        A_gs = St * I - _rank_one(beta0 * dj_l, self.B0)          # Eq. 20's theta(0) in the gas
        A_gg = -(div @ jac_g) - St * I
        lay = BlockLayout.from_fields(["theta", "u"], (n,))      # state (n, 2), fields last
        self.layout = lay
        self.A = csc_array(lay.place(A_ss, "theta", "theta") + lay.place(A_sg, "theta", "u")
                           + lay.place(A_gs, "u", "theta") + lay.place(A_gg, "u", "u"))
        b = np.zeros(lay.size)
        lay.put(b, "theta", D * dg_l * beta0)
        lay.put(b, "u", -dj_l * ((1.0 - beta0) + beta0 * self.B0d * beta0))
        self.b = b
        self.mass = np.zeros(lay.size)
        lay.put(self.mass, "theta", np.ones(n))                   # gas rows algebraic
        # exit gas temperature T+ = u(1) - theta_z(1)/Pe0 (Eqs. 22-23) as L x + l0
        g_last = grad[[n], :].toarray().ravel()
        gr_last = float(np.asarray(gbr.todense()).ravel()[n])
        L = np.zeros((n, 2))
        L[:, 1] = self.r_out - D * gr_last * beta0 * self.r_out
        L[:, 0] = -D * g_last
        self.L_exit = L.ravel()
        self.l0_exit = 0.0
        self._lu = None

    # ---- reads
    def split(self, x):
        """``(theta, u)`` cell values of a flat state."""
        return (self.layout.view(x, "theta").ravel().copy(),
                self.layout.view(x, "u").ravel().copy())

    def boundary(self, x):
        """Boundary reads by ``compute_boundary_values`` under the model's conditions.

        Returns
        -------
        dict
            ``theta0, dtheta0, theta1, dtheta1`` (solid, gradients along +zeta),
            ``u0, u1`` (gas) and ``T_exit = u1 - dtheta1/Pe0``.
        """
        th, u = self.split(x)
        # the gas exit first (outflow face), then the solid with the actual d values
        u1 = float(np.ravel(compute_boundary_values(u.reshape(self.shape), self.z_f, self.z_c,
                                                    self.bc_g)[2])[0])
        bc = ({**self.bc_s[0], "d": self.beta0}, {**self.bc_s[1], "d": self.beta0 * u1})
        t0, g0, t1, g1 = (float(np.ravel(v)[0]) for v in
                          compute_boundary_values(th.reshape(self.shape), self.z_f, self.z_c, bc))
        u0 = 1.0 - self.beta0 + self.beta0 * t0        # Eq. 20 with the solid face value
        u0_read = float(np.ravel(compute_boundary_values(
            u.reshape(self.shape), self.z_f, self.z_c,
            ({**self.bc_g[0], "d": u0}, self.bc_g[1]))[0])[0])
        if abs(u0_read - u0) > 1e-12:          # the Dirichlet face carries Eq. 20's value
            raise RuntimeError(f"gas inlet face {u0_read} differs from Eq. 20's {u0}")
        return dict(theta0=t0, dtheta0=g0, theta1=t1, dtheta1=g1, u0=u0, u1=u1,
                    T_exit=u1 - g1 / self.Pe0)

    def steady_residual(self):
        """Largest ``|A 1 + b|``: the uniform state at the inlet temperature is steady."""
        return float(np.max(np.abs(self.A @ np.ones(2 * self.n) + self.b)))

    # ---- solves
    def march(self, dt, n_steps, **kw):
        """BDF2 history from the cold bed (all zero), inlet gas at 1 for tau > 0.

        Keywords go to :func:`march_bdf2`.
        """
        return march_bdf2(self.A, self.b, self.mass, np.zeros(2 * self.n), dt, n_steps, **kw)

    def exit_moments(self, exit_row=None):
        """Mean and variance of the exit response from two steady solves.

        With the deficit ``y = 1 - x``, ``mass * y_tau = A y``; integrating over
        tau with weights 1 and tau gives ``A Y0 = -mass * y(0)`` and
        ``A Y1 = -mass * Y0``. The exit deficit is ``L y``, so ``m_k = L Y_k``,
        mean ``m0`` and variance ``2 m1 - m0^2``.

        Parameters
        ----------
        exit_row : numpy.ndarray, optional
            Linear exit functional; default ``T+`` (``L_exit``).
        """
        L = self.L_exit if exit_row is None else exit_row
        if self._lu is None:
            self._lu = splu(self.A)
        Y0 = self._lu.solve(-self.mass * np.ones(2 * self.n))
        Y1 = self._lu.solve(-self.mass * Y0)
        m0, m1 = float(L @ Y0), float(L @ Y1)
        return m0, 2.0 * m1 - m0 ** 2


class OnePhase:
    """Eq. 7 with Danckwerts' conditions 25 and 26, on pymrm operators.

    ``phi_tau = phi_zz/Pe - phi_z`` on ``0 <= zeta <= 1``, layout ``(n, 1)``.

    Parameters
    ----------
    Pe : float
        mdot c L/lambda_ax.
    n : int
        Cells.
    limiter : callable, optional
        ``ConvFluxTVD`` limiter; default linear second-order upwind.
    """

    n_fields = 1

    def __init__(self, Pe, n=810, limiter=linear_upwind):
        self.Pe, self.n = Pe, n
        self.z_f = np.linspace(0.0, 1.0, n + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        shape = (n, 1)
        self.shape = shape
        D = 1.0 / Pe
        # zeta = 0, Eq. 25: phi - (1/Pe) dphi/dzeta = 1. n = -zeta  ->  a = 1/Pe, b = 1, d = 1
        # zeta = 1, Eq. 26: dphi/dzeta = 0. n = +zeta  ->  a = 1, b = 0, d = 0
        self.bc = ({"a": D, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
        grad, gb = construct_grad(shape, self.z_f, self.z_c, self.bc)
        div = construct_div(shape, self.z_f, nu=0)        # nu = 0: Cartesian bed
        tvd = ConvFluxTVD(shape, self.z_f, self.z_c, self.bc, tvd_limiter=limiter)
        jac_c, flux0, _ = _linear_flux(tvd, n)
        self.A = csc_array(D * (div @ grad) - div @ jac_c)
        self.b = np.asarray(div @ (D * np.asarray(gb.todense()).ravel() - flux0)).ravel()
        self.mass = np.ones(n)
        Bm, Bd = construct_boundary_value_matrices(shape, self.z_f, self.z_c, self.bc[1],
                                                   bound_id=1)
        self.L_exit = Bm.toarray().ravel()                # exit value phi(1), Eq. 26 face
        self._lu = None

    def boundary(self, x):
        """``phi0, dphi0, phi1, dphi1`` from ``compute_boundary_values`` (gradients along +zeta)."""
        v = compute_boundary_values(x.reshape(self.shape), self.z_f, self.z_c, self.bc)
        p0, g0, p1, g1 = (float(np.ravel(w)[0]) for w in v)
        return dict(phi0=p0, dphi0=g0, phi1=p1, dphi1=g1)

    def steady_residual(self):
        """Largest ``|A 1 + b|``."""
        return float(np.max(np.abs(self.A @ np.ones(self.n) + self.b)))

    def march(self, dt, n_steps, **kw):
        """BDF2 history from the cold bed; keywords go to :func:`march_bdf2`."""
        return march_bdf2(self.A, self.b, self.mass, np.zeros(self.n), dt, n_steps, **kw)

    def exit_moments(self):
        """Mean and variance of the exit response (as :meth:`TwoPhase.exit_moments`)."""
        if self._lu is None:
            self._lu = splu(self.A)
        Y0 = self._lu.solve(-np.ones(self.n))
        Y1 = self._lu.solve(-Y0)
        m0, m1 = float(self.L_exit @ Y0), float(self.L_exit @ Y1)
        return m0, 2.0 * m1 - m0 ** 2


# --------------------------------------------------------------------------- profile reads

def cell_spline(z_c, cells, z_ends=(0.0, 1.0), ends=None):
    """Cubic spline through the cell values, with the face values at the ends if given.

    Its interpolation error is fourth order in the cell size, two orders above the
    discretisation error of the solves.
    """
    from scipy.interpolate import CubicSpline
    if ends is None:
        return CubicSpline(z_c, cells)
    return CubicSpline(np.r_[z_ends[0], z_c, z_ends[1]], np.r_[ends[0], cells, ends[1]])


def level_position(spline, level, lo=0.0, hi=1.0, n_scan=256):
    """The single zeta where a monotone profile crosses ``level`` (``find_roots``).

    Raises
    ------
    RuntimeError
        Unless exactly one crossing lies in ``[lo, hi]``.
    """
    from pymrm.checks import find_roots
    res = find_roots(lambda z: float(spline(z)) - level, lo, hi, n_scan=n_scan, xtol=1e-13)
    if len(res["roots"]) != 1:
        raise RuntimeError(f"level {level}: {res['message']}")
    return res["roots"][0]


def largest_difference(s1, s2, lo=0.0, hi=1.0, n_scan=4001):
    """Signed value of ``s1 - s2`` with the largest magnitude, and its position.

    A scan of the whole window, then a bounded minimisation of ``-|s1 - s2|`` on the
    two scan intervals around the scan's largest point. The window is the bed, so a
    largest point on an end is the boundary value itself and is returned as such.
    """
    from scipy.optimize import minimize_scalar
    z = np.linspace(lo, hi, n_scan)
    d = s1(z) - s2(z)
    k = int(np.argmax(np.abs(d)))
    if k in (0, n_scan - 1):                       # the face value at the bed end
        return float(d[k]), float(z[k])
    res = minimize_scalar(lambda x: -abs(float(s1(x) - s2(x))), bounds=(z[k - 1], z[k + 1]),
                          method="bounded", options={"xatol": 1e-12})
    return float(s1(res.x) - s2(res.x)), float(res.x)


def largest_positive_difference(s1, s2, lo=0.0, hi=1.0, n_scan=4001):
    """Largest value of ``s1 - s2`` (zero if it never is positive), refined from the scan.

    A scan of the window, then a bounded maximisation on the two scan intervals around
    the scan's largest point; a largest point on an end is returned as the end value.
    """
    from scipy.optimize import minimize_scalar
    z = np.linspace(lo, hi, n_scan)
    d = s1(z) - s2(z)
    k = int(np.argmax(d))
    if d[k] <= 0.0:
        return 0.0
    if k in (0, n_scan - 1):
        return float(d[k])
    res = minimize_scalar(lambda x: -float(s1(x) - s2(x)), bounds=(z[k - 1], z[k + 1]),
                          method="bounded", options={"xatol": 1e-12})
    return float(s1(res.x) - s2(res.x))


def second_derivative_gap(s_a, s_b, lo, hi, n=2001):
    """rms(s_a'' - s_b'') / rms(s_b'') over ``lo < zeta < hi`` on a fixed grid.

    The window and the grid do not depend on the solve, so the ratio converges with it.
    """
    z = np.linspace(lo, hi, n)
    a, b = s_a(z, 2), s_b(z, 2)
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))


def richardson(fine, coarse, ratio, order):
    """Richardson extrapolation of two levels with a known order."""
    return fine + (fine - coarse) / (ratio ** order - 1.0)
