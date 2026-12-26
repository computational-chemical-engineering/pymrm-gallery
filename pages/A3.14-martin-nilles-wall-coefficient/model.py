"""Standard model of a packed tube and the statistics of its two fitted parameters (page A3.14).

Martin and Nilles, Chem. Ing. Tech. 65(12), 1468-1477 (1993), Eqs. 1 to 4, 6 to 8, 10 and 11.
Dimensionless: x = r/R, zeta = z Lr/(rho cp u0 R^2), so zeta = 1/GZ at the profile height L, and
theta = (T - Tein) Lr/(qw R). BI_D = aw D/Lr = 2 BI.

Two routes give theta: ``RadialMarch`` (pymrm operators in r, SDIRK2 in z) and ``theta_series`` (the
Bessel series). Every study takes a :class:`Config`, so a defect of the break table is a changed field.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import eye_array
from scipy.sparse.linalg import splu
from scipy.special import j0, j1, jn_zeros

from pymrm import (compute_boundary_values, construct_convflux_upwind, construct_div,
                   construct_grad)
from pymrm.checks import find_roots, observed_orders

R_MM = 23.3                       # tube radius, mm: D = 46.6 mm (pp. 1469, 1472)
NU_T = jn_zeros(0, 1)[0] ** 2     # core limit at constant wall temperature, printed 5.78 (Eq. 3)
NU_Q = 8.0                        # core limit at constant wall flux, printed 8.00 (Eq. 4)
B_N = jn_zeros(1, 80)             # zeros of J1
J_N = j0(B_N)
PANELS = ("9a", "9b", "10a", "10b")
SCORED = ("9a", "9b", "10a")      # the panels the claims are scored on

# Boxes of Abb. 9 (p. 1471) and Abb. 10 (p. 1472): Pe, D/d, GZ, BI_D, relative sigmas and the sums of
# squares in K2 (fit; GZ + sigma; BI - sigma; both). Tw is the drawn dash-dot line, DIGITISED, in deg C.
BOX = {
    "9a": dict(Pe=1.73, Dd=23.3, GZ=0.258, BD=26.0, sG=0.066, sB=0.32,
               FQS=(0.105, 0.164, 0.167, 0.341), Tw=58.913),
    "9b": dict(Pe=407.0, Dd=9.3, GZ=4.93, BD=8.1, sG=0.036, sB=0.059,
               FQS=(23.2, 33.1, 31.9, 55.0), Tw=91.254),
    "10a": dict(Pe=376.0, Dd=2.33, GZ=1.71, BD=5.6, sG=0.19, sB=0.32,
                FQS=(370.0, 694.0, 691.0, 1660.0), Tw=108.6),
    "10b": dict(Pe=6171.0, Dd=1.16, GZ=0.547, BD=0.440, sG=1.35, sB=0.82,
                FQS=(507.0, 2930.0, 2620.0, 6200.0), Tw=95.0),
}


@dataclass(frozen=True)
class Config:
    """Everything a study depends on; each break row changes one field.

    Attributes
    ----------
    n : int
        Radial cells (and axial steps) of the pymrm route in the fits.
    route : {'pymrm', 'series'}
        Route of theta in the fits.
    scheme : {'sdirk2', 'euler'}
        Axial integrator.
    wall_read : {'face', 'cell'}
        T(R) from the flux condition, or the last cell value.
    wall_flux : float
        Dimensionless wall flux of the pymrm route, 1 by definition.
    dtype : str
        Arithmetic of the march.
    wall : {'flux', 'temperature'}
        Boundary condition of the profile compared with the figures.
    bi_factor : float
        BI_D = bi_factor * printed value.
    divide_dof : bool
        Residual variance FQS/(N - 2), or FQS itself.
    correlated : bool
        Keep the covariance of GZ and BI in sigma(aw).
    exchange : bool
        Take the slope for aw and the intercept for Lr.
    radii : {'nilles', 'even_r'}
        Sensor radii of the uncertainty statements.
    gz_cross : tuple of float
        GZ at which the crossing is located.
    shift_reading : {'A', 'B', 'C'}
        Held fixed in the shifted rows: Tein and Tw, or qw and Tw. C is A with BI (1 - sigma).
    nu_q, nu_T : float
        Core constants of Eqs. 4 and 3.
    b0, b1 : float
        The 1.3 and the 5 of Eq. 11, Nuw0 = (b0 + b1 d/D) lbed/lf. Every function that uses them
        reads them here.
    dd_dependent : bool
        Use the CHOSEN form of f(D/d) in Eq. 8, or f = 1.
    share_kind : {'flux', 'temperature'}
        Reading of the curves of Abb. 8.
    e_minus, e_plus : float
        Relative errors of a given Lr (p. 1475).
    inlet : {'total', 'fixed'}
        Inlet of Eq. 1 with axial conduction: no conductive loss, or Eq. 1a.
    central : bool
        Central or upwind convection in the 2-D solve.
    lz_ratio : float
        Lz/Lr, CHOSEN.
    fqs_columns : tuple of int
        Which printed sums are taken as (GZ + sigma, BI - sigma, both).
    gz_test : float
        Factor on GZ in the test of what the inferred inlet temperature absorbs.
    Pr : float
        Prandtl number, CHOSEN for air.
    held : {'inlet', 'flux'}
        What the sensitivities take as known besides Tw: Tein, or the wall flux qw.
    sum_window : float
        Relative distance from the printed sum of squares in the test of what the sums say on BI_D.
    power : float
        Exponent of the free parabola a + b r^power.
    sigma_scale : float
        Factor on the printed standard deviations in the shifted sums.
    sw : float
        Standard error of the wall temperature in units of the noise of one sensor, in the
        rule with an uncertain wall temperature.
    gz_line : float
        GZ of the exact profile that is read as a straight line in :func:`line_misread`.
    """

    n: int = 80
    route: str = "pymrm"
    scheme: str = "sdirk2"
    wall_read: str = "face"
    wall_flux: float = 1.0
    dtype: str = "float64"
    wall: str = "flux"
    bi_factor: float = 1.0
    divide_dof: bool = True
    correlated: bool = True
    exchange: bool = False
    radii: str = "nilles"
    gz_cross: tuple = (1.0, 5.0)
    shift_reading: str = "A"
    nu_q: float = NU_Q
    nu_T: float = NU_T
    b0: float = 1.3
    b1: float = 5.0
    dd_dependent: bool = True
    share_kind: str = "flux"
    e_minus: float = -0.090
    e_plus: float = 0.092
    inlet: str = "total"
    central: bool = True
    lz_ratio: float = 1.0
    fqs_columns: tuple = (1, 2, 3)
    gz_test: float = 4.0
    Pr: float = 0.7
    held: str = "inlet"
    sum_window: float = 0.10
    power: float = 2.0
    sigma_scale: float = 1.0
    sw: float = 1.0
    gz_line: float = 10.0


C0 = Config()


# --- the standard model: two routes -------------------------------------------------------------
def theta_series(x, GZ):
    """Bessel series of theta at zeta = 1/GZ for a constant wall flux and plug flow."""
    x = np.atleast_1d(np.asarray(x, float))
    decay = np.exp(-B_N**2 / GZ) / (B_N**2 * J_N)
    return 2 / GZ + x**2 / 2 - 0.25 - 2 * j0(np.outer(x, B_N)) @ decay


class RadialMarch:
    """Finite-volume standard model at constant wall flux, marched in zeta.

    Parameters
    ----------
    n : int
        Uniform radial cells; the march takes as many equal steps.
    cfg : Config
        Uses ``scheme``, ``wall_read``, ``wall_flux`` and ``dtype``.
    """

    def __init__(self, n, cfg=C0):
        self.n, self.cfg = n, cfg
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # outward normal: d theta/dx = 0 on the axis; d theta/dx = 1 at the wall (heat enters, d = +1)
        self.bc = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": cfg.wall_flux})
        grad, grad_bc = construct_grad((n,), self.x_f, self.x_c, self.bc)
        div = construct_div((n,), self.x_f, nu=1)                       # nu = 1: cylindrical
        self.lap = (div @ grad).astype(cfg.dtype)
        self.src = np.asarray((div @ grad_bc).todense()).ravel().astype(cfg.dtype)

    def solve(self, GZ):
        """Cell values of theta at zeta = 1/GZ, from theta = 0 at the inlet."""
        h = 1.0 / float(GZ) / self.n
        sdirk = self.cfg.scheme == "sdirk2"
        g = float(1.0 - 1.0 / np.sqrt(2.0)) if sdirk else 1.0                 # L-stable SDIRK2, or Euler
        eye = eye_array(self.n, format="csc", dtype=self.cfg.dtype)
        lu = splu((eye - g * h * self.lap).astype(self.cfg.dtype))
        u = np.zeros(self.n, dtype=self.cfg.dtype)
        for _ in range(self.n):
            k1 = lu.solve(self.lap @ u + self.src)
            if sdirk:
                k2 = lu.solve(self.lap @ (u + (1 - g) * h * k1) + self.src)
                u = (u + h * ((1 - g) * k1 + g * k2)).astype(self.cfg.dtype)
            else:
                u = u + h * k1
        return u

    def read(self, u):
        """Cubic spline through the cells, their mirror images and the wall value."""
        wall = compute_boundary_values(u, self.x_f, self.x_c, self.bc)[2].item()
        if self.cfg.wall_read == "cell":
            wall = u[self.n - 1]
        xx = np.r_[-self.x_c[1], -self.x_c[0], self.x_c, 1.0]
        return CubicSpline(xx, np.r_[u[1], u[0], u, wall])


@lru_cache(maxsize=None)
def _profile(GZ, n, cfg):
    march = RadialMarch(n, cfg)
    return march.read(march.solve(GZ))


def theta(x, GZ, cfg=C0):
    """theta(x) at zeta = 1/GZ by the route ``cfg.route``."""
    if cfg.route == "series":
        return theta_series(x, GZ)
    key = Config(scheme=cfg.scheme, wall_read=cfg.wall_read, wall_flux=cfg.wall_flux, dtype=cfg.dtype)
    return _profile(float(GZ), cfg.n, key)(np.atleast_1d(np.asarray(x, float)))


# --- constant wall temperature (series) ---------------------------------------------------------
def eigenvalues(BI, n=40):
    """First ``n`` roots of s J1(s) = BI J0(s), one between each zero of J1 and the next of J0."""
    lo = np.r_[1e-12, jn_zeros(1, max(n - 1, 1))][:n]
    hi = jn_zeros(0, n)
    f = lambda s: s * j1(s) - BI * j0(s)                               # noqa: E731
    for _ in range(80):                                               # bisection, all roots at once
        mid = 0.5 * (lo + hi)
        left = np.sign(f(mid)) == np.sign(f(lo))
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return 0.5 * (lo + hi)


def y_wall_temperature(x, GZ, BD):
    """(T - Tein)/(Tw - Tein) at constant wall temperature."""
    BI, s = BD / 2, eigenvalues(BD / 2)
    amp = 2 * BI / ((s**2 + BI**2) * j0(s)) * np.exp(-s**2 / GZ)
    return 1 - j0(np.outer(np.atleast_1d(x), s)) @ amp


def nu_developed_T(BD):
    """Developed alpha D/Lr at constant wall temperature (the first eigenvalue squared)."""
    return float(eigenvalues(BD / 2, 1)[0] ** 2)


def ratio_y(x, GZ, BD, cfg=C0):
    """Y = (T - Tein)/(Tw - Tein), the profile compared with the figures."""
    if cfg.wall == "temperature":
        return y_wall_temperature(x, GZ, BD)
    return theta(x, GZ, cfg) / (theta(1.0, GZ, cfg)[0] + 2 / BD)


# --- correlations of the paper ------------------------------------------------------------------
def bi_d0(Dd, cfg=C0):
    """BI_D at Pe -> 0 from Eqs. 7, 8 and 11: b0 D/d + b1 (lbed cancels), b0 and b1 from ``cfg``."""
    return cfg.b0 * Dd + cfg.b1


def f_dd(Dd, dependent=True):
    """CHOSEN form of the unprinted f(D/d) of Eq. 8."""
    return 2 - (1 - 2 / Dd) ** 2 if dependent else 1.0


def lam_ratio(Pe, K, lb=10.0):
    """Lr/lf, Eq. 8, with K = Kinf f(D/d)."""
    return lb + Pe / K


# codehealth: allow params -- the groups of one bed (Eqs. 7, 8, 10, 11)
def bi_d(Pe, Dd, K, lb=10.0, cfg=C0):
    """BI_D from Eqs. 7, 8, 10 and 11."""
    nu_w = (cfg.b0 + cfg.b1 / Dd) * lb + 0.19 * Pe**0.75 * cfg.Pr**-0.42
    return nu_w * Dd / lam_ratio(Pe, K, lb)


# codehealth: allow params -- the groups of one bed (Eq. 6)
def graetz(Pe, Dd, K, lb=10.0, LD=3.0):
    """GZ, Eq. 6."""
    return Pe * Dd / (LD * 4 * lam_ratio(Pe, K, lb))


def wall_share(Pe, Dd, K, cfg=C0):
    """alpha/aw at L/D = 3: local at constant flux, or log mean at constant wall temperature."""
    BD, G = bi_d(Pe, Dd, K, cfg=cfg), graetz(Pe, Dd, K)
    if cfg.share_kind == "flux":
        jump = 2 / BD
        return jump / (jump + theta_series(1.0, G)[0] - 2 / G)
    BI, s = BD / 2, eigenvalues(BD / 2)
    mean = (4 * BI**2 / (s**2 * (s**2 + BI**2)) * np.exp(-s**2 / G)).sum()
    return -np.log(mean) * G / BD


# --- extremes and roots -------------------------------------------------------------------------
# codehealth: allow params -- a function, its interval and two scan switches
def one_root(f, lo, hi, log=True, n_scan=64):
    """The single root of ``f`` on [lo, hi]; raises unless the scan finds exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} roots on [{lo}, {hi}]")
    return r[0]


# codehealth: allow params -- a function, its interval and two scan switches
def one_minimum(f, lo, hi, n_scan=61, xatol=1e-10):
    """Interior minimum: a scan must turn exactly once, then a bounded search refines it."""
    t = np.linspace(lo, hi, n_scan)
    d = np.sign(np.diff([f(v) for v in t]))
    turn = np.flatnonzero(d[1:] != d[:-1])
    if len(turn) != 1 or d[0] > 0:
        raise RuntimeError("the scan does not show one interior minimum")
    k = turn[0]
    return minimize_scalar(f, bounds=(t[k], t[k + 2]), method="bounded", options=dict(xatol=xatol))


def largest(f, lo, hi):
    """Place of the largest value on [lo, hi]: refined when interior, else the end of a monotone scan."""
    v = np.diff([f(t) for t in np.linspace(lo, hi, 61)])
    if np.all(v > 0) or np.all(v < 0):
        return hi if v[0] > 0 else lo
    return float(one_minimum(lambda t: -f(t), lo, hi).x)


# --- the data and the statistics of a fit -------------------------------------------------------
def panels(points):
    """Digitised points as {panel: (x, T)} with x = |r|/R."""
    return {k: (np.abs(q.r_mm.to_numpy(float)) / R_MM, q.T_C.to_numpy(float))
            for k, q in points.groupby("panel")}


def h_of(x):
    """h = (1 - x^2)/2, the coordinate in which a developed profile is a straight line."""
    return (1 - np.asarray(x, float) ** 2) / 2


def rms_h(x):
    """Root mean square of h over the sensors."""
    return float(np.sqrt(np.mean(h_of(x) ** 2)))


def ss_h(x):
    """S = sum of (h - mean h)^2 over the sensors."""
    h = h_of(x)
    return float(((h - h.mean()) ** 2).sum())


def tw_star(x, sw=1.0):
    """BI_D at which sigma(aw) = sigma(Lr) of a straight line when Tw is known to sw noise units.

    The wall temperature error enters every ordinate Tw - T alike, so it adds to the variance of
    the intercept alone: sigma(aw)/sigma(Lr) = sqrt(rms(h)^2 + S sw^2) BI_D/2.
    """
    return 2 / np.sqrt(rms_h(x) ** 2 + ss_h(x) * sw**2)


def tw_ratio_cov(x, BD, sw=1.0):
    """sigma(aw)/sigma(Lr) of the line from its covariance matrix, with a common error of Tw.

    Slope 1 and intercept 2/BD (units of q R/Lr); the noise of one sensor is 1 and the error of
    Tw is a shift of all ordinates with standard error sw: the covariance matrix of the
    straight-line fit under the noise covariance I + sw^2 (all ones).
    """
    h = h_of(x)
    A = np.c_[h, np.ones_like(h)]
    G = np.linalg.inv(A.T @ A)
    V = G @ A.T @ (np.eye(len(h)) + sw**2 * np.ones((len(h), len(h)))) @ A @ G
    return float(np.sqrt(V[1, 1] / V[0, 0]) * BD / 2)


def sensor_radii(x, cfg=C0):
    """The figure's sensor radii, or as many radii spread evenly in r (a break row)."""
    return x if cfg.radii == "nilles" else (np.arange(len(x)) + 0.5) / len(x)


def fit_inlet(x, T, Tw, y):
    """Inlet temperature by linear least squares at fixed Y and Tw; returns (Tein, FQS)."""
    u = 1 - y
    d = (u @ (Tw - T)) / (u @ u)
    return Tw - d, float(((T - (Tw - d * u)) ** 2).sum())


def fit_both(T, y):
    """Tein and Tw by linear least squares at fixed Y; returns (Tein, Tw, FQS)."""
    A = np.c_[1 - y, y]
    c = np.linalg.lstsq(A, T, rcond=None)[0]
    return c[0], c[1], float(((A @ c - T) ** 2).sum())


# codehealth: allow params -- sensor radii, the two groups and the step
def log_sensitivities(x, GZ, BD, cfg=C0, e=1e-4):
    """dY/dln GZ and dY/dln BI_D at the sensors (central differences), one column each."""
    up, dn = np.exp(e), np.exp(-e)
    if cfg.held == "flux":            # Tw - T = q0 (GZ'/GZ) (theta(1) + 2/BI_D - theta)
        t = lambda G, B: -G / GZ * (theta(1.0, G, cfg)[0] + 2 / B - theta(x, G, cfg))  # noqa: E731
        return np.c_[t(GZ * up, BD) - t(GZ * dn, BD), t(GZ, BD * up) - t(GZ, BD * dn)] / (2 * e)
    return np.c_[ratio_y(x, GZ * up, BD, cfg) - ratio_y(x, GZ * dn, BD, cfg),
                 ratio_y(x, GZ, BD * up, cfg) - ratio_y(x, GZ, BD * dn, cfg)] / (2 * e)


def spread(V, cfg=C0):
    """Relative sigmas from the covariance of (ln GZ, ln BI): GZ, BI, correlation, aw, aw/Lr.

    rho cp u0, D and L are taken as exact (CHOSEN), so ln Lr = c - ln GZ and
    ln aw = c' + ln BI - ln GZ.
    """
    sG, sB = np.sqrt(np.diag(V))
    rho = V[0, 1] / (sG * sB)
    sa = np.sqrt(sG**2 + sB**2 - 2 * (rho if cfg.correlated else 0.0) * sG * sB)
    return dict(sG=sG, sB=sB, rho=rho, sa=sa, ratio=sG / sa if cfg.exchange else sa / sG)


# codehealth: allow params -- one panel: its points and inlet temperature
def shifted_sums(k, x, T, Tein, cfg=C0):
    """FQS with GZ (1 + sigma), BI/(1 + sigma) and both, by reading A, B or C."""
    b = BOX[k]
    G0, B0 = b["GZ"], b["BD"]
    q0 = (b["Tw"] - Tein) / (theta(1.0, G0, cfg)[0] + 2 / B0)          # qw R/Lr at the fit
    sG, sB = cfg.sigma_scale * b["sG"], cfg.sigma_scale * b["sB"]
    low = B0 * (1 - sB) if cfg.shift_reading == "C" else B0 / (1 + sB)
    out = []
    for G, B in ((G0 * (1 + sG), B0), (G0, low), (G0 * (1 + sG), low)):
        deficit = theta(1.0, G, cfg)[0] + 2 / B
        # A, C: Tein and Tw stay, so qw follows; B: qw and Tw stay, and Lr goes as 1/GZ
        q = q0 * G / G0 if cfg.shift_reading == "B" else (b["Tw"] - Tein) / deficit
        out.append(float(((T - b["Tw"] + q * (deficit - theta(x, G, cfg))) ** 2).sum()))
    return out


# codehealth: allow params -- one panel: its points, two temperatures and the start values
def refit(x, T, Tein, Tw, start, cfg=C0):
    """Least-squares GZ and BI_D at fixed Tein and Tw; returns (GZ, BI_D, FQS)."""
    f = lambda q: Tein + (Tw - Tein) * ratio_y(x, *np.exp(q), cfg) - T   # noqa: E731
    r = least_squares(f, np.log(start), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    if not r.success:
        raise RuntimeError(r.message)
    return float(np.exp(r.x[0])), float(np.exp(r.x[1])), 2 * float(r.cost)


def panel_fit(k, x, T, cfg=C0):
    """Everything the page states about one panel at the printed GZ and BI_D."""
    b = BOX[k]
    BD = b["BD"] * cfg.bi_factor
    y = ratio_y(x, b["GZ"], BD, cfg)
    Tein, fqs = fit_inlet(x, T, b["Tw"], y)
    Te2, Tw2, fqs2 = fit_both(T, y)
    S = log_sensitivities(x, b["GZ"], BD, cfg)
    N = np.linalg.inv(S.T @ S) / (len(T) - 2 if cfg.divide_dof else 1)
    v = spread(N * fqs / (b["Tw"] - Tein) ** 2, cfg)
    w = spread(N * fqs2 / (Tw2 - Te2) ** 2, cfg)
    line = rms_h(x) * BD / 2
    e1, e2, e3 = (b["FQS"][i] / b["FQS"][0] - 1 for i in cfg.fqs_columns)
    pr = np.diag([b["sG"], b["sB"]])
    printed = spread(pr @ np.array([[1, v["rho"]], [v["rho"], 1]]) @ pr, cfg)
    rho_p = (e3 - e1 - e2) / 2 / np.sqrt(e1 * e2)
    sums = shifted_sums(k, x, T, Tein, cfg)
    o1, o2, o3 = (s / fqs - 1 for s in sums)          # the same linear reading of the page's own sums
    return dict(Tein=Tein, fqs=fqs, fqs_rel=fqs / b["FQS"][0], **v,
                sG_rel=v["sG"] / b["sG"], sB_rel=v["sB"] / b["sB"],
                line=1 / line if cfg.exchange else line, printed=printed["ratio"],
                rho_print=rho_p, rho_linear=(o3 - o1 - o2) / 2 / np.sqrt(o1 * o2),
                Tein_free=Te2, Tw_free=Tw2, fqs_free=fqs2, sG_free=w["sG"], sB_free=w["sB"],
                shifted=sums)


def ratio_cov(x, GZ, BD, cfg=C0):
    """sigma(aw)/sigma(Lr) from the two-parameter covariance; free of noise, Tein and Tw."""
    S = log_sensitivities(x, GZ, BD, cfg)
    return spread(np.linalg.inv(S.T @ S), cfg)["ratio"]


def crossing(x, GZ, cfg=C0):
    """BI_D at which sigma(aw) = sigma(Lr)."""
    return one_root(lambda BD: ratio_cov(x, GZ, BD, cfg) - 1, 1.0, 400.0)


# codehealth: allow params -- the sampling plan of one Monte Carlo
def noise_ratio(x, BD, draws, rng, noise=0.002):
    """sigma(aw)/sigma(Lr) by brute force: straight lines through noisy developed profiles.

    Tw - T = slope h + intercept with slope = qw R/Lr = 1 and intercept = qw/aw = 2/BI_D.
    """
    h = h_of(x)
    T = 2 / BD + h + noise * rng.standard_normal((draws, len(h)))
    A = np.c_[h, np.ones_like(h)]
    slope, icpt = np.linalg.lstsq(A, T.T, rcond=None)[0]
    return float((icpt.std() / icpt.mean()) / (slope.std() / slope.mean()))


# --- axial conduction ---------------------------------------------------------------------------
def bed_9a(lb, Kinf, lz_ratio=1.0):
    """L/D, Pe_L = rho cp u0 L/Lz and eps at Abb. 9a for a given lbed/lf and Lz/Lr."""
    b = BOX["9a"]
    LD = b["Pe"] * b["Dd"] / (4 * b["GZ"] * lam_ratio(b["Pe"], Kinf * f_dd(b["Dd"]), lb))
    PeL = 4 * b["GZ"] * LD**2 / lz_ratio
    return dict(LD=LD, PeL=PeL, eps=1 / (b["GZ"] * PeL), change=1 / (1 + 1 / PeL) - 1)


class AxialBed:
    """Eq. 1 with axial conduction on 0 < zeta < 1.5/GZ, one sparse solve.

    d theta/d zeta = (1/x) d/dx(x d theta/dx) + eps d2 theta/d zeta2; field axes (zeta, x).
    """

    # codehealth: allow params -- the two groups of Eq. 1 and the grid
    def __init__(self, GZ, eps, cfg=C0, n_r=40, n_z=240):
        self.GZ, self.eps, shape = GZ, eps, (n_z, n_r)
        self.z_f, self.x_f = np.linspace(0, 1.5 / GZ, n_z + 1), np.linspace(0, 1, n_r + 1)
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.bc_x = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": cfg.wall_flux})
        # inlet, outward normal -zeta: theta - eps d theta/d zeta = 0 (no conductive loss), or theta = 0
        inlet = {"a": eps if cfg.inlet == "total" else 0, "b": 1, "d": 0}
        bc_z = (inlet, {"a": 1, "b": 0, "d": 2})                      # outlet: developed slope 2
        grad_z, gz = construct_grad(shape, self.z_f, self.z_c, bc_z, axis=0)
        grad_x, gx = construct_grad(shape, self.x_f, self.x_c, self.bc_x, axis=1)
        div_z = construct_div(shape, self.z_f, nu=0, axis=0)           # nu = 0: Cartesian in z
        div_x = construct_div(shape, self.x_f, nu=1, axis=1)           # nu = 1: cylindrical in r
        conv, cb = construct_convflux_upwind(shape, self.z_f, self.z_c, bc_z, v=1.0, axis=0)
        if cfg.central:                                               # (v = +1 minus v = -1)/2
            back, bb = construct_convflux_upwind(shape, self.z_f, self.z_c, bc_z, v=-1.0, axis=0)
            conv, cb = (conv - back) / 2, (cb - bb) / 2
        A = div_z @ (conv - eps * grad_z) - div_x @ grad_x
        rhs = div_x @ gx - div_z @ (cb - eps * gz)
        self.theta = splu(A).solve(np.asarray(rhs.todense()).ravel()).reshape(shape)

    def at_height(self):
        """Cell values, their area mean and a spline of theta at zeta = 1/GZ."""
        u = CubicSpline(self.z_c, self.theta, axis=0)(1 / self.GZ)
        wall = compute_boundary_values(u, self.x_f, self.x_c, self.bc_x)[2].item()
        xx = np.r_[-self.x_c[1], -self.x_c[0], self.x_c, 1.0]
        mean = float(u @ np.diff(self.x_f**2))
        return mean, CubicSpline(xx, np.r_[u[1], u[0], u, wall])


# --- the studies --------------------------------------------------------------------------------
X_TEST = np.array([0, 8, 14, 19, 22, 23.3]) / R_MM
LADDER = (20, 40, 80)


def study_model(cfg, data):
    """C1: pymrm against the series at GZ 4.93."""
    GZ = 4.93
    exact = theta_series(X_TEST, GZ)
    at = lambda n: theta(X_TEST, GZ, Config(**{**cfg.__dict__, "n": n, "route": "pymrm"}))  # noqa: E731
    err = [float(np.abs(at(n) - exact).max()) for n in LADDER]
    study = observed_orders(at, LADDER)
    # round-off: the problem is linear, so a third of the wall flux must give a third of theta
    third = Config(**{**cfg.__dict__, "wall_flux": cfg.wall_flux / 3, "route": "pymrm"})
    noise = float(np.abs(3 * theta(X_TEST, GZ, third) - at(LADDER[-1])).max())
    orders = np.log2(np.array(err[:-1]) / err[1:])
    return dict(c1_err=err, c1_order_min=orders.min(), c1_order_max=orders.max(), c1_gap=err[-1],
                c1_self_order=float(np.ravel(study["orders"])[-1]), c1_noise=noise,
                c1_limit_gap=float(np.abs(np.asarray(study["extrapolated"]) - exact).max()),
                c1_error_over_noise=err[-1] / max(noise, 1e-17))


def study_limits(cfg, data):
    """C10: the additive rule of Eq. 2 at both wall conditions."""
    BDs = np.array([1.0, 8.1, 26.0])
    zeta = 10.0                                                       # developed: exp(-14.7 zeta) = 0
    nu = 2 / (2 / BDs + theta_series(1.0, 1 / zeta)[0] - 2 * zeta)
    gap = lambda BD: 1 - 1 / (1 / BD + 1 / cfg.nu_T) / nu_developed_T(BD)   # noqa: E731
    top = largest(lambda t: abs(gap(np.exp(t))), 0.0, 5.0)              # BI_D from 1 to e^5 = 148
    return dict(c10_q=float(np.abs(1 / (1 / BDs + 1 / cfg.nu_q) / nu - 1).max()),
                c10_T=gap(np.exp(top)), c10_T_at=float(np.exp(top)))


def _gz_absorbed(cfg, data, fits):
    """FQS with GZ multiplied by ``cfg.gz_test`` over the FQS of the fit."""
    out = {}
    for k in SCORED:
        x, T = data["panels"][k]
        b = BOX[k]
        y = ratio_y(x, cfg.gz_test * b["GZ"], b["BD"] * cfg.bi_factor, cfg)
        out[f"gz_test_{k}"] = fit_inlet(x, T, b["Tw"], y)[1] / fits[f"fqs_{k}"]
    return out


def _drawn_curve(cfg, data):
    """BI_D of the drawn line of Abb. 10a, 4 rise/jump for a developed profile."""
    centre, wall = data["drawn"]
    b = BOX["10a"]
    bd = lambda e: 4 * (wall + e - centre) / (b["Tw"] - wall - e)       # noqa: E731
    return dict(drawn_BD=bd(0.0), drawn_rel=bd(0.0) / (b["BD"] * cfg.bi_factor),
                drawn_lo=bd(-0.5), drawn_hi=bd(0.5))                    # wall read 0.5 K lower, higher


def study_fits(cfg, data):
    """C2, C3, C4: the printed fits of Abb. 9 and 10 at the printed parameters."""
    out = {}
    for k in PANELS:
        for name, v in panel_fit(k, *data["panels"][k], cfg).items():
            if name == "shifted":
                out.update({f"shift{i}_{k}": q for i, q in enumerate(v, 1)})
            else:
                out[f"{name}_{k}"] = v
    for k in SCORED:
        b = BOX[k]
        out[f"ratio_qw_{k}"] = ratio_cov(data["panels"][k][0], b["GZ"], b["BD"] * cfg.bi_factor,
                                         replace(cfg, held="flux"))
    out.update(_gz_absorbed(cfg, data, out))
    out.update(_drawn_curve(cfg, data))
    return out


def study_routes(cfg, data):
    """Largest relative gap between the fit quantities by pymrm and by the series."""
    keys = ("fqs", "sG", "sB", "rho", "sa", "ratio")
    ser = Config(route="series")
    gaps = []
    for k in SCORED:
        a, b = (panel_fit(k, *data["panels"][k], c) for c in (cfg, ser))
        gaps += [abs(a[q] / b[q] - 1) for q in keys]
    return dict(route_gap=max(gaps))


def study_crossing(cfg, data):
    """C5: BI_D at which the two uncertainties are equal, and its scope in GZ."""
    x9 = data["panels"]["9b"][0]
    star = 2 / rms_h(x9)
    x = sensor_radii(x9, cfg)
    cr = [crossing(x, G, cfg) for G in cfg.gz_cross]
    b = BOX["10a"]
    flip = crossing(sensor_radii(data["panels"]["10a"][0], cfg), b["GZ"], cfg)
    tw_cov = one_root(lambda BD: tw_ratio_cov(x, BD, cfg.sw) - 1, 0.1, 400.0)
    return dict(c4_flip_10a=flip, c5_star=2 / rms_h(x), c5_star_share=8 / (8 + 2 / rms_h(x)),
                c5_star_tw=tw_star(x, cfg.sw), c5_star_tw_cov=tw_cov, c5_S=ss_h(x),
                **{f"c5_cross_{t}": c for t, c in zip("ab", cr)},
                **{f"c5_dev_{t}": c / star - 1 for t, c in zip("ab", cr)})


def study_scope(cfg, data):
    """The crossing scanned over GZ, and at GZ 10 and 20."""
    x = sensor_radii(data["panels"]["9b"][0], cfg)
    GZs = np.geomspace(0.1, 5.0, 21)
    cr = np.array([crossing(x, G, cfg) for G in GZs])
    low = one_minimum(lambda t: crossing(x, np.exp(t), cfg), np.log(0.1), np.log(5.0), n_scan=21, xatol=1e-6)
    qw = replace(cfg, held="flux")
    crq = np.array([crossing(x, G, qw) for G in GZs])
    b9 = BOX["9b"]
    Lr_line, aw_line, r2_line = line_misread(x, cfg.gz_line, b9["BD"])
    Lr_9b, aw_9b, _ = line_misread(x, b9["GZ"], b9["BD"])
    return dict(c5_line_Lr=Lr_line, c5_line_aw=aw_line, line_r2=r2_line, line_Lr_9b=Lr_9b, line_aw_9b=aw_9b,
                c5_qw_low=crq.min(), c5_qw_high=crq.max(), c5_qw_10=crossing(x, 10.0, qw),
                c5_qw_20=crossing(x, 20.0, qw), scope=(GZs, cr), c5_low=float(low.fun), c5_low_at=float(np.exp(low.x)), c5_high=cr.max(),
                c5_cross_10=crossing(x, 10.0, cfg), c5_cross_20=crossing(x, 20.0, cfg))


def line_misread(x, GZ, BD):
    """Relative errors of Lr and aw read from a straight line through an exact profile.

    The exact constant-flux profile (series, no noise) Tw - T in units of qw R/Lr is read as
    A + B h with h = (1 - x^2)/2; a developed profile has B = 1 and A = 2/BD, so Lr is read as
    1/B and aw as (2/BD)/A.

    Returns
    -------
    tuple of float
        (Lr read / Lr - 1, aw read / aw - 1, R2 of the line).
    """
    h = h_of(x)
    d = theta_series(1.0, GZ)[0] + 2 / BD - theta_series(x, GZ)
    A_ = np.c_[h, np.ones_like(h)]
    B, A = np.linalg.lstsq(A_, d, rcond=None)[0]
    r2 = 1 - ((d - A_ @ [B, A]) ** 2).sum() / ((d - d.mean()) ** 2).sum()
    return float(1 / B - 1), float((2 / BD) / A - 1), float(r2)


def study_noise(cfg, data, draws=20000, seed=314):
    """Monte Carlo of the message, against rms(h) BI_D/2 at Nilles' radii."""
    rng = np.random.default_rng(seed)
    x9 = data["panels"]["9a"][0]
    x = sensor_radii(x9, cfg)
    BDs = (3.0, 6.9, 26.0)
    r = np.array([noise_ratio(x, B, draws, rng) for B in BDs])
    rule = rms_h(x9) * np.array(BDs) / 2
    return dict(mc=list(zip(BDs, r, rule)), mc_gap=float(np.abs(r / rule - 1).max()))


def study_share(cfg, data):
    """C6: wall share of the resistance at Pe -> 0, developed."""
    s = {Dd: cfg.nu_q / (cfg.nu_q + bi_d0(Dd, cfg)) for Dd in (3, 10, 30)}
    sT = {Dd: nu_developed_T(bi_d0(Dd, cfg)) / bi_d0(Dd, cfg) for Dd in (3, 10)}
    return dict(c6_Dd3=s[3], c6_Dd10=s[10], c6_Dd30=s[30], c6_T_Dd3=sT[3], c6_T_Dd10=sT[10],
                c6_Dd_10pct=(9 * cfg.nu_q - cfg.b1) / cfg.b0)


def curve_rms(curve, Dd, K, cfg=C0):
    """rms of the computed wall share minus one digitised curve of Abb. 8."""
    Pe, s = curve
    return float(np.sqrt(np.mean([(wall_share(P, Dd, K, cfg) - q) ** 2 for P, q in zip(Pe, s)])))


def study_abb8(cfg, data):
    """C7: the curves of Abb. 8 with one fitted constant, each with its own, and the jumps."""
    C = data["curves"]
    n = {Dd: len(C[Dd][0]) for Dd in C}
    K = lambda c, Dd: c * f_dd(Dd, cfg.dd_dependent)                  # noqa: E731
    joint = lambda c: np.sqrt(sum(n[Dd] * curve_rms(C[Dd], Dd, K(c, Dd), cfg) ** 2 for Dd in C)  # noqa: E731
                              / sum(n.values()))
    m = one_minimum(joint, 4.0, 40.0, n_scan=37, xatol=1e-9)
    out = dict(c7_K=float(m.x), c7_joint=float(m.fun), c7_n=sum(n.values()))
    for Dd in C:
        o = one_minimum(lambda c: curve_rms(C[Dd], Dd, c, cfg), 4.0, 40.0, n_scan=37, xatol=1e-9)
        out[f"c7_K_Dd{Dd}"], out[f"c7_rms_Dd{Dd}"] = float(o.x), float(o.fun)
    out["abb6"] = wall_share(1.0, 51.0, K(m.x, 51.0), cfg)
    out["abb7"] = wall_share(3878.0, 2.55, K(m.x, 2.55), cfg)
    out["abb6_ratio"], out["abb7_ratio"] = 0.44 / 2.2 / out["abb6"], 57.5 / 66.1 / out["abb7"]
    return out


def study_pe_cross(cfg, data):
    """Pe at which the uncertainties cross with the inputs of Abb. 8 (L/D 3, lbed/lf 10)."""
    x = data["panels"]["9b"][0]
    Kinf = study_abb8(cfg, data)["c7_K"]
    out = {}
    for Dd in (3, 10):
        k = Kinf * f_dd(Dd, cfg.dd_dependent)
        for name, c in (("", cfg), ("qw_", replace(cfg, held="flux"))):
            out[f"c4_Pe_{name}Dd{Dd}"] = one_root(
                lambda P: ratio_cov(x, graetz(P, Dd, k), bi_d(P, Dd, k, cfg=c), c) - 1, 1.0, 1e4, n_scan=40)
        out[f"c4_GZ_Dd{Dd}"] = graetz(out[f"c4_Pe_Dd{Dd}"], Dd, k)
    return out


def alpha_w_error(Dd, e, cfg=C0, wall="flux"):
    """Relative error of aw from an exact alpha and Lr (1 + e), at Pe -> 0, developed.

    Parameters
    ----------
    Dd : float
        D/d of the bed; BI_D at Pe -> 0 follows from Eq. 11 with b0 and b1 of ``cfg``.
    e : float
        Relative error of Lr.
    cfg : Config
        Configuration.
    wall : {'flux', 'temperature'}
        Developed profile at constant wall flux (default) or constant wall temperature.

    Returns
    -------
    float
        Relative error of aw.

    Raises
    ------
    ValueError
        At constant flux, when no wall coefficient fits the overall coefficient with that Lr.
    """
    B0 = bi_d0(Dd, cfg)
    if wall == "flux":
        alpha = 1 / (1 / B0 + 1 / cfg.nu_q)
        gap = 1 / alpha - 1 / (cfg.nu_q * (1 + e))
        if gap <= 0:
            raise ValueError(f"no wall coefficient fits: a conductivity error of {e:+.3f} at D/d = {Dd:g} "
                             "is larger than the wall share of the resistance allows")
        return 1 / gap / B0 - 1
    need = nu_developed_T(B0) / (1 + e)
    return (1 + e) * one_root(lambda B: nu_developed_T(B) - need, 1e-3, 1e5) / B0 - 1     # BI_D there holds the given Lr


def study_overall(cfg, data):
    """C8: the wall coefficient from an overall coefficient with a given conductivity."""
    out = {}
    for t, Dd in (("10", 10.0), ("33", 32.9)):
        for s, e in (("p", cfg.e_plus), ("m", cfg.e_minus)):
            out[f"c8_q_{t}{s}"] = alpha_w_error(Dd, e, cfg)
            if (t, s) != ("33", "m"):
                out[f"c8_T_{t}{s}"] = alpha_w_error(Dd, e, cfg, "temperature")
    nu = nu_developed_T(bi_d0(32.9, cfg))
    out["c8_needed"] = nu / (1 + cfg.e_minus)
    out["c8_flip"] = 1 - nu / cfg.nu_T
    BD = one_root(lambda B: nu_developed_T(B) / (1 + cfg.e_minus) - cfg.nu_T, 1.0, 1e4)
    out["c8_Dd_flip"] = (BD - cfg.b1) / cfg.b0
    return out


def study_hennecke(cfg, data):
    """C8 with the deviations counted relative to the calculated Lr, and the Pe that restores a solution."""
    Dd = 32.9
    nu = nu_developed_T(bi_d0(Dd, cfg))
    rel_lo, rel_hi = 1 / (1 + cfg.e_plus) - 1, 1 / (1 + cfg.e_minus) - 1
    flip = {e: one_root(lambda B: nu_developed_T(B) / (1 + e) - cfg.nu_T, 1.0, 1e4)
            for e in (cfg.e_minus, rel_lo)}
    K = data["Kinf"] * f_dd(Dd, cfg.dd_dependent)

    def pe_back(e):
        """Smallest Pe at which BI_D has dropped to the limit; 0 when Pe -> 0 already has a solution."""
        if bi_d0(Dd, cfg) <= flip[e]:
            return 0.0
        return find_roots(lambda P: bi_d(P, Dd, K, cfg=cfg) - flip[e], 0.1, 1e3, n_scan=60, log=True)["roots"][0]

    return dict(c8_rel_lo=rel_lo, c8_rel_hi=rel_hi, c8_needed_rel=nu / (1 + rel_lo),
                c8_Dd_flip_rel=(flip[rel_lo] - cfg.b1) / cfg.b0,
                c8_Pe_back=pe_back(cfg.e_minus), c8_Pe_back_rel=pe_back(rel_lo))


def study_weak(cfg, data):
    """What the printed sum of squares says on BI_D, a free parabola, and the fit with qw free."""
    out = {}
    for k in SCORED:
        (x, T), b = data["panels"][k], BOX[k]
        inlet = lambda BD: fit_inlet(x, T, b["Tw"], ratio_y(x, b["GZ"], BD, cfg))     # noqa: E731
        r = find_roots(lambda BD: abs(inlet(BD)[1] / b["FQS"][0] - 1) - cfg.sum_window,
                       1.0, 300.0, n_scan=60, log=True)["roots"]
        if len(r) != 2:
            raise RuntimeError(f"{len(r)} ends of the BI_D range in {k}")
        out[f"bd_lo_{k}"], out[f"bd_hi_{k}"] = r
        A = np.c_[np.ones_like(x), x**cfg.power]
        out[f"parabola_{k}"] = float(((A @ np.linalg.lstsq(A, T, rcond=None)[0] - T) ** 2).sum()) / b["FQS"][0]
        # third parameter Tein, qw free: columns d T/d(ln GZ, ln BI_D, Tein)
        BD = b["BD"] * cfg.bi_factor
        y, Tein = ratio_y(x, b["GZ"], BD, cfg), inlet(BD)[0]
        S = np.c_[(b["Tw"] - Tein) * log_sensitivities(x, b["GZ"], BD, cfg), 1 - y]
        if k == "9a":       # developed: the GZ column is a multiple of the inlet column
            g, u = S[:, 0], S[:, 2]
            out["free3_residual_9a"] = float(np.linalg.norm(g - (g @ u) / (u @ u) * u) / np.linalg.norm(g))
        else:
            out[f"ratio_free3_{k}"] = spread(np.linalg.inv(S.T @ S)[:2, :2], cfg)["ratio"]
    return out


def study_readings(cfg, data):
    """rms of ln(computed/printed) over the shifted sums of the scored panels, per reading."""
    out, every = {}, {q: [] for q in "ABC"}
    for k in SCORED:
        (x, T), b = data["panels"][k], BOX[k]
        Tein = fit_inlet(x, T, b["Tw"], ratio_y(x, b["GZ"], b["BD"] * cfg.bi_factor, cfg))[0]
        printed = [b["FQS"][i] for i in cfg.fqs_columns]
        for q in "ABC":
            s = shifted_sums(k, x, T, Tein, replace(cfg, shift_reading=q))
            logs = np.log(np.array(s) / printed)
            every[q] += list(logs)
            if k == "9a":
                out[f"rms9a_read{q}"] = float(np.sqrt(np.mean(logs**2)))
            if k == "9b" and q == "C":
                out["shift2C_9b"] = s[1]
    out.update({f"rms_read{q}": float(np.sqrt(np.mean(np.square(v)))) for q, v in every.items()})
    return out


def study_axial(cfg, data):
    """C9: Eq. 1 with axial conduction at Abb. 9a, Lz = Lr (CHOSEN)."""
    b, Kinf = BOX["9a"], data["Kinf"]
    beds = {t: bed_9a(q * 17 / 1.8, Kinf, cfg.lz_ratio) for t, q in (("mid", 1.0), ("lo", 0.7), ("hi", 1.3))}
    eps = beds["mid"]["eps"]
    mean, prof = AxialBed(b["GZ"], eps, cfg).at_height()
    x = data["panels"]["9a"][0]
    y = prof(x) / (prof(1.0) + 2 / b["BD"])
    G, B, _ = refit(x, y, 0.0, 1.0, (b["GZ"], b["BD"]), Config(route="series"))
    fixed = AxialBed(b["GZ"], eps, Config(**{**cfg.__dict__, "inlet": "fixed"})).at_height()[0]
    return dict(beds=beds, c9_eps=eps, c9_fixed_shift=fixed - 2 / b["GZ"], c9_shift=mean - 2 / b["GZ"], c9_gap=mean - 2 / b["GZ"] - 2 * eps,
                c9_GZ_change=G / b["GZ"] - 1, c9_BD_change=B / b["BD"] - 1,
                c9_closed=beds["mid"]["change"], c9_closed_lo=beds["lo"]["change"],
                c9_closed_hi=beds["hi"]["change"])


STUDIES = dict(model=study_model, limits=study_limits, fits=study_fits, routes=study_routes,
               crossing=study_crossing, scope=study_scope, noise=study_noise, share=study_share,
               abb8=study_abb8, pe_cross=study_pe_cross, overall=study_overall, axial=study_axial,
               hennecke=study_hennecke, weak=study_weak, readings=study_readings)


def run(cfg, only, data):
    """Results of the named studies at one configuration."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


# --- the check table ----------------------------------------------------------------------------
def _rows_shares(R, S6):
    f10 = lambda Dd: 8 / (8 + bi_d0(Dd))                              # noqa: E731
    out = {f"share_q_Pe0_Dd{Dd:g}": f10(Dd) for Dd in (3, 10, 30, 32.9, 51)}
    out.update({f"share_T_Pe0_Dd{Dd:g}": nu_developed_T(bi_d0(Dd)) / bi_d0(Dd) for Dd in (3, 10, 32.9)})
    out.update({"Dd_at_share_10pct_q": S6["c6_Dd_10pct"], "share_abb6_printed": 0.44 / 2.2,
                "share_abb7_printed": 57.5 / 66.1, "Kinf_abb8_joint": R["c7_K"],
                "rms_abb8_joint": R["c7_joint"], "share_corr_abb7": R["abb7"], "share_corr_abb6": R["abb6"]})
    for Dd in (3, 10, 30):
        out[f"K_abb8_Dd{Dd}"], out[f"rms_abb8_Dd{Dd}"] = R[f"c7_K_Dd{Dd}"], R[f"c7_rms_Dd{Dd}"]
    return out


def _rows_panel(k, x, T, data):
    ser, b = Config(route="series"), BOX[k]
    p = panel_fit(k, x, T, ser)
    G, B, F = refit(x, T, p["Tein"], b["Tw"], (b["GZ"], b["BD"]), ser)
    out = {f"Tin_{k}": p["Tein"], f"FQS_{k}": p["fqs"], f"FQS_{k}_over_printed": p["fqs_rel"],
           f"sGZ_{k}": p["sG"], f"sBI_{k}": p["sB"], f"rho_{k}": p["rho"], f"refit_BID_{k}": B,
           f"refit_GZ_{k}": G, f"FQS_refit_{k}": F, f"s_alphaw_{k}": p["sa"],
           f"ratio_alphaw_Lr_{k}": p["ratio"], f"ratio_line_{k}": p["line"],
           f"ratio_printed_sigmas_{k}": p["printed"], f"rho_from_printed_FQS_{k}": p["rho_print"]}
    alt = Config(route="series", wall="temperature")
    out[f"FQS_Tw_const_{k}"] = fit_inlet(x, T, b["Tw"], ratio_y(x, b["GZ"], b["BD"], alt))[1]
    out[f"FQS_BI_read_as_radius_{k}"] = fit_inlet(x, T, b["Tw"], ratio_y(x, b["GZ"], 2 * b["BD"], ser))[1]
    if k in ("9a", "9b"):
        r = rms_h(x)
        out.update({f"rms_h_{k}": r, f"BID_star_{k}": 2 / r, f"share_star_{k}": 8 / (8 + 2 / r)})
    # seeded as the check script draws it: the spread of FQS from the reading error of T
    rng, y = np.random.default_rng(314), ratio_y(x, b["GZ"], b["BD"], ser)
    e = 0.005 if k == "9a" else 0.1
    q = [fit_inlet(x, T + e * rng.standard_normal(len(T)), b["Tw"], y)[1] for _ in range(400)]
    out[f"FQS_{k}_reading_sd"] = np.std(q) / p["fqs"]
    return out


def line_fit(x, T, Tw):
    """Slope and intercept of Tw - T against h: BI_D and sigma(aw)/sigma(Lr) of the line."""
    h = h_of(x)
    A = np.c_[h, np.ones_like(h)]
    c = np.linalg.lstsq(A, Tw - T, rcond=None)[0]
    V = np.linalg.inv(A.T @ A)
    return 2 * c[0] / c[1], np.sqrt(V[1, 1] / V[0, 0]) * c[0] / c[1]


def _rows_uncertainty(data, Kinf):
    ser, x9 = Config(route="series"), data["panels"]["9b"][0]
    star = 2 / rms_h(x9)
    r = lambda Pe, Dd: ratio_cov(x9, graetz(Pe, Dd, Kinf * f_dd(Dd)), bi_d(Pe, Dd, Kinf * f_dd(Dd)), ser)  # noqa: E731
    out = {f"BID_cross_GZ{G}": crossing(x9, G, ser) for G in (1, 5, 10, 20)}
    pc = study_pe_cross(ser, data)
    plane = np.array([8, 11, 14, 16, 18, 19, 21, 22]) / R_MM
    out.update({"Pe_cross_Dd3": pc["c4_Pe_Dd3"], "Pe_cross_Dd10": pc["c4_Pe_Dd10"],
                "ratio_cov_Pe1000_Dd30": r(1000, 30), "ratio_cov_Pe20_Dd10": r(20, 10),
                "BID_star_plane0": 2 / rms_h(np.r_[0, plane]), "BID_star_plane90": 2 / rms_h(plane),
                "BID_star_even_in_r": 4 / np.sqrt(8 / 15), "BID_star_even_in_area": 4 * np.sqrt(3),
                "share_star_even_in_area": 8 / (8 + 4 * np.sqrt(3)),
                "ratio_line_Pe0_Dd10": bi_d0(10) / star, "ratio_line_Pe0_Dd30": bi_d0(30) / star})
    for k in ("9a", "10a"):
        out[f"BID_line_{k}"], out[f"ratio_line_fit_{k}"] = line_fit(*data["panels"][k], BOX[k]["Tw"])
    return out


def check_rows(data):
    """The page's value for every row of ``data/check_values.csv`` (series route)."""
    lim, R, S6, R5 = (STUDIES[s](C0, data) for s in ("limits", "abb8", "share", "overall"))
    y = lambda x, GZ, BD: ratio_y(x, GZ, BD, Config(route="series"))[0]   # noqa: E731
    out = {"NU_core_Tw_const": NU_T, "NU_core_qw_const": NU_Q, "additive_Tw_max_gap": lim["c10_T"],
           "additive_Tw_max_gap_at_BID": lim["c10_T_at"], "y_centre_9b": y(0.0, 4.93, 8.1),
           "theta_wall_minus_centre_9b": float(np.diff(theta_series([0.0, 1.0], 4.93))[0]),
           "y_wallside_9b": y(1.0, 4.93, 8.1), "y_centre_9a": y(0.0, 0.258, 26.0),
           "yT_centre_9b": y_wall_temperature(0.0, 4.93, 8.1)[0]}
    out.update(_rows_shares(R, S6))
    alt = Config(share_kind="temperature")
    for Dd in (3, 10, 30):
        o = one_minimum(lambda c: curve_rms(data["curves"][Dd], Dd, c, alt), 4.0, 40.0, n_scan=37, xatol=1e-9)
        out[f"rms_abb8_Tw_Dd{Dd}"] = float(o.fun)
    for k in PANELS:
        out.update(_rows_panel(k, *data["panels"][k], data))
    out.update(_rows_uncertainty(data, R["c7_K"]))
    for t, Dd in (("10", "10"), ("33", "32.9")):
        for s in "pm":
            out[f"alphaw_err_q_Dd{Dd}_{s}"] = R5[f"c8_q_{t}{s}"]
            if (t, s) != ("33", "m"):
                out[f"alphaw_err_T_Dd{Dd}_{s}"] = R5[f"c8_T_{t}{s}"]
    out["NU_needed_T_Dd32.9_m"], out["Lr_deficit_no_solution_Dd32.9"] = R5["c8_needed"], R5["c8_flip"]
    for t, q in (("mid", 1.0), ("lo", 0.7), ("hi", 1.3)):
        b = bed_9a(q * 17 / 1.8, R["c7_K"])
        out[f"LD_9a_{t}"], out[f"PeL_9a_{t}"], out[f"GZapp_change_9a_{t}"] = b["LD"], b["PeL"], b["change"]
    return out
