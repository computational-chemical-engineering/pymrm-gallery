"""Model code for page J3.48: the multi-species, multi-reaction (MSMR) isotherm of Verbrugge et al. (2017)
and potential steps on a sphere with one constant lithium-vacancy diffusion coefficient.

Dimensionless potential ``u = F U / (R T)``; time ``tau = D0 t / R_p**2``; radius in units of ``R_p``.
No plotting and no data loading: the parameter table and the digitised figures are passed in.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import erfc, expit

from pymrm import construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

F = 96485.33212      # C/mol, CODATA 2018 (not printed in the paper)
R = 8.314462618      # J/(mol K), CODATA 2018 (not printed in the paper)
GL_Z, GL_W = np.polynomial.legendre.leggauss(200)
_CACHE = {}          # solves of this process, keyed by every argument that enters them


# ---------------------------------------------------------------------------------------------- isotherm
class Isotherm:
    """Sum of galleries, Eqs. 9 to 12, with the mobility law that goes with a constant coefficient.

    Parameters
    ----------
    par : array_like, shape (J, 3)
        Rows ``U0_j`` (V), ``X_j``, ``omega_j``.
    T : float
        Temperature, K. It enters through ``F / (R T)`` only, at fixed ``U0_j`` and ``omega_j``.
    power : int
        1 for omega as in Eq. 3 and Table I, -1 for its reciprocal (Fig. 1).
    law : {'vacancy', 'component', 'gallery'}
        What is held constant: the mobility ``m`` is ``x (1 - x)``, ``x`` or ``sum X_j p_j (1 - p_j)``.
    """

    def __init__(self, par, T=298.0, power=1, law="vacancy"):
        par = np.atleast_2d(np.asarray(par, float))
        self.f = F / (R * T)
        self.u0, self.X, self.w = par[:, 0] * self.f, par[:, 1], par[:, 2] ** power
        self.law = law
        self.key = (tuple(par.ravel()), T, power, law)

    def _pq(self, u):
        a = (np.asarray(u, float)[..., None] - self.u0) / self.w
        return expit(-a), expit(a)

    def x(self, u):
        """Occupancy, Eq. 11."""
        return (self.X * self._pq(u)[0]).sum(-1)

    def state(self, u):
        """Return ``x``, ``g = -dx/du``, the mobility ``m`` and ``dm/du``."""
        p, q = self._pq(u)
        s = self.X * p * q
        x, g = (self.X * p).sum(-1), (s / self.w).sum(-1)
        if self.law == "vacancy":
            return x, g, x * (1 - x), -(1 - 2 * x) * g
        if self.law == "component":
            return x, g, x, -g
        return x, g, s.sum(-1), -(s * (q - p) / self.w).sum(-1)

    def chi(self, u):
        """Fick diffusivity over the constant coefficient, ``m / g``."""
        _, g, m, _ = self.state(u)
        return m / g

    def dlnchi(self, u):
        """Analytic d ln(chi)/du; its sign changes are the extremes of chi."""
        p, q = self._pq(u)
        _, g, m, dm = self.state(u)
        return dm / m + (self.X * p * q * (q - p) / self.w ** 2).sum(-1) / g

    def slope(self, U):
        """-dx/dU in 1/V at the potential ``U`` in V (Eq. 12)."""
        return self.f * self.state(np.asarray(U) * self.f)[1]

    def potential(self, x):
        """Potential in V at occupancy ``x`` (x(U) is strictly monotone)."""
        lo, hi = self.u0.min() - 60 * self.w.max(), self.u0.max() + 60 * self.w.max()
        return brentq(lambda u: self.x(u) - x, lo, hi, xtol=1e-14, rtol=1e-14) / self.f

    def extremes(self, lo, hi, n_scan=1500):
        """All interior extremes ``(U, x, chi)`` of chi on ``[lo, hi]`` V, as roots of the analytic derivative."""
        roots = find_roots(lambda v: float(self.dlnchi(v * self.f)), lo, hi, n_scan=n_scan)["roots"]
        return [(v, float(self.x(v * self.f)), float(self.chi(v * self.f))) for v in roots]

    def chi_range(self, lo, hi):
        """Smallest and largest chi on ``[lo, hi]`` V, ends included, with their potentials."""
        c = [(e[2], e[0]) for e in self.extremes(lo, hi)] + [(float(self.chi(v * self.f)), v) for v in (lo, hi)]
        return min(c), max(c)


class LinearIsotherm:
    """A straight ``x(u)`` with a constant mobility: Fick's law with a constant diffusivity (break rows)."""

    def __init__(self, f, slope=0.05):
        self.f, self.s, self.key = f, slope, ("linear", f, slope)

    def x(self, u):
        return 0.5 - self.s * (np.asarray(u, float) - 0.15 * self.f)

    def state(self, u):
        o = np.ones_like(np.asarray(u, float))
        return self.x(u), self.s * o, self.s * o, 0 * o


# ------------------------------------------------------------------------------- readings of one step
def fourier(q):
    """Fourier number at which a sphere with constant diffusivity has fractional uptake ``q``."""
    n = np.arange(1, 60)
    k = np.arange(1, 8)

    def uptake(t):
        if t < 0.05:
            s = np.sqrt(t)
            ierfc = np.exp(-(k / s) ** 2) / np.sqrt(np.pi) - k / s * erfc(k / s)
            return 6 * s * (1 / np.sqrt(np.pi) + 2 * ierfc.sum()) - 3 * t
        return 1 - 6 / np.pi**2 * (np.exp(-(n * np.pi) ** 2 * t) / n**2).sum()
    return brentq(lambda t: uptake(t) - q, 1e-14, 3, xtol=1e-17, rtol=1e-14)


def _over_step(iso, A, B):
    """Gauss nodes of the steps ``A -> B`` (V): distance from the start in x, mobility, weights, |dx|."""
    ua, ub = np.atleast_1d(A) * iso.f, np.atleast_1d(B) * iso.f
    u = (ua + ub) / 2 + np.multiply.outer(GL_Z, (ub - ua) / 2)
    x, _, m, _ = iso.state(u)
    xa, xb = iso.x(ua), iso.x(ub)
    return (x - xa) / (xb - xa), m, GL_W[:, None] * np.abs(ub - ua) / 2, np.abs(xb - xa)


def chi_mean(iso, A, B, e=0.0):
    """Mean of chi over the step, weighted with ``s**e``, ``s`` the distance from the starting composition.

    ``e = 0`` is the plain mean, ``e = 1`` the weight used for a reading at half uptake. Only ``x(U)`` enters,
    because ``chi dx = m |du|``.
    """
    s, m, w, dx = _over_step(iso, A, B)
    return (e + 1) * (w * m * np.clip(s, 0, 1) ** e).sum(0) / dx


def chi_secant(iso, A, B):
    """``x_m (1 - x_m) |du| / |dx|`` with the mean occupancy: the step and its charge only."""
    ua, ub = np.atleast_1d(A) * iso.f, np.atleast_1d(B) * iso.f
    xa, xb = iso.x(ua), iso.x(ub)
    xm = (xa + xb) / 2
    return xm * (1 - xm) * np.abs(ub - ua) / np.abs(xb - xa)


# ------------------------------------------------------------------------------- the particle (pymrm)
class SphereSteps:
    """Potential steps on a sphere, one column per step, all columns in one Newton system.

    ``d x(u)/d tau = -(1/r^2) d(r^2 n)/dr`` with ``n = m(u) du/dr``; ``du/dr = 0`` at ``r = 0`` and
    ``u = u_end`` at ``r = 1`` (surface at equilibrium). Second-order finite volumes on faces
    ``r = xi (2 - xi)`` and a two-stage, stiffly accurate SDIRK2 on times ``t_k ~ k**2``.

    Parameters
    ----------
    iso : Isotherm
    A, B : array_like
        Start and end potential of every step, V.
    n, nt : int
        Cells and time steps.
    nu : int
        Geometry of ``construct_div``; 2 is the sphere (1 is a defect: the volumes stay spherical).
    euler, inner : bool
        Defects: backward Euler; mobility of the inner cell instead of the face.
    """

    T_END = 1.5

    def __init__(self, iso, A, B, n=60, nt=120, nu=2, euler=False, inner=False):
        self.iso, self.n, self.nt = iso, n, nt
        ua, ub = np.atleast_1d(A) * iso.f, np.atleast_1d(B) * iso.f
        self.ua, self.nc = ua, ua.size
        self.xa, self.xb = iso.x(ua), iso.x(ub)
        law = getattr(iso, "law", "")
        self.scale = chi_secant(iso, A, B) if law == "vacancy" else chi_mean(iso, A, B)   # time scale only
        self.gamma = 1.0 if euler else 1 - 1 / np.sqrt(2)
        xi = np.linspace(0, 1, n + 1)
        r_f = xi * (2 - xi)
        r_c = 0.5 * (r_f[1:] + r_f[:-1])
        shape = (n, self.nc)
        bc = ({"a": 1, "b": 0, "d": 0},                     # r = 0: du/dr = 0 (symmetry)
              {"a": 0, "b": 1, "d": ub[None, :]})           # r = 1: u = u_end (equilibrium at the surface)
        self.grad, grad_bc = construct_grad(shape, r_f, r_c, bc)
        self.grad_bc = grad_bc.toarray().ravel()
        scale = construct_coefficient_matrix(1 / self.scale[None, :], shape)
        self.div = scale @ construct_div(shape, r_f, nu=nu)              # nu = 2: sphere
        # potential on the faces: linear between cells, the wall value at r = 1, the first cell at r = 0 (no flux)
        w = np.zeros(n + 1)
        w[1:n] = 0.0 if inner else (r_f[1:n] - r_c[:-1]) / (r_c[1:] - r_c[:-1])
        line = sp.diags_array([np.r_[1.0, w[1:n]], np.r_[1 - w[1:n], 0.0]], offsets=[0, -1], shape=(n + 1, n), format="csc")
        self.face = sp.csc_array(sp.kron(line, sp.eye_array(self.nc, format="csc"), format="csc"))
        face_bc = np.zeros((n + 1, self.nc))
        face_bc[-1] = ub
        self.face_bc = face_bc.ravel()
        self.vol = np.diff(r_f**3)[:, None]                 # exact cell volumes, their sum is 1

    def rate(self, u):
        """``dx/dt`` in the cells, its Jacobian with respect to ``u`` and the surface flux ``-3 n(1)``."""
        _, _, m, dm = self.iso.state(self.face @ u + self.face_bc)
        du = self.grad @ u + self.grad_bc
        G, P = self.grad.copy(), self.face.copy()
        G.data = G.data * m[G.indices]
        P.data = P.data * (dm * du)[P.indices]
        return -(self.div @ (m * du)), -(self.div @ (G + P)), -3 * (m * du)[-self.nc:] / self.scale

    def residual(self, u, rhs, gh):
        """Stage equation ``x(u) - rhs - gh K(u) = 0`` and its exact Jacobian."""
        x, g, _, _ = self.iso.state(u)
        K, J, _ = self.rate(u)
        return x - rhs - gh * K, construct_coefficient_matrix(-g) - gh * J

    def _stage(self, rhs, gh, u):
        sol = newton(lambda v: self.residual(v.ravel(), rhs, gh), u, tol=1e-9, maxfev=40)
        self.failed += not sol.success
        return sol.x.ravel()

    def run(self):
        """March to ``T_END``; returns the uptake history and the largest gap of the surface balance."""
        t = self.T_END * (np.arange(self.nt + 1) / self.nt) ** 2
        u = np.broadcast_to(self.ua, (self.n, self.nc)).copy().ravel()
        x = self.iso.x(u)
        ga, self.failed = self.gamma, 0
        up, through = np.zeros((self.nt + 1, self.nc)), np.zeros((self.nt + 1, self.nc))
        for k in range(self.nt):
            h = t[k + 1] - t[k]
            u1 = self._stage(x, ga * h, u)
            f1 = self.rate(u1)[2]
            if ga == 1.0:
                u, step = u1, f1
            else:
                K1 = (self.iso.x(u1) - x) / (ga * h)
                u = self._stage(x + (1 - ga) * h * K1, ga * h, u1)
                step = (1 - ga) * f1 + ga * self.rate(u)[2]
            x = self.iso.x(u)
            up[k + 1] = ((self.vol * x.reshape(self.n, self.nc)).sum(0) - self.xa) / (self.xb - self.xa)
            through[k + 1] = through[k] + h * step / (self.xb - self.xa)
        self.t, self.up, self.balance = t, up, float(np.abs(up - through).max())
        return self

    def apparent(self, qs):
        """Apparent Fick diffusivity over D0 at the uptakes ``qs``: ``theta(q) / tau(q)``, shape (steps, qs)."""
        s = np.sqrt(self.t)
        out = np.empty((self.nc, len(qs)))
        for j in range(self.nc):
            curve = CubicSpline(s, self.up[:, j])
            for i, q in enumerate(qs):
                k = np.flatnonzero((self.up[:-1, j] < q) & (self.up[1:, j] >= q))
                if k.size != 1:
                    raise RuntimeError(f"uptake {q} is crossed {k.size} times")
                root = brentq(lambda z: curve(z) - q, s[k[0]], s[k[0] + 1], xtol=1e-15, rtol=1e-14)
                out[j, i] = fourier(q) / root**2 * self.scale[j]
        return out


QS = (0.1, 0.5, 0.9)


def solve(iso, A, B, n=60, nt=120, nu=2, euler=False, inner=False):
    """``D_app / D0`` at uptakes 0.1, 0.5, 0.9 (columns) for the steps ``A -> B``; solves are kept in memory."""
    A, B = np.atleast_1d(A), np.atleast_1d(B)
    key = (iso.key, tuple(A), tuple(B), n, nt, nu, euler, inner)
    if key not in _CACHE:
        s = SphereSteps(iso, A, B, n, nt, nu, euler, inner).run()
        _CACHE[key] = (s.apparent(QS), s.failed, s.balance)
    return _CACHE[key][0]


def solver_record():
    """Number of runs, failed Newton solves and the largest gap between uptake and surface flux integral."""
    return len(_CACHE), sum(v[1] for v in _CACHE.values()), max(v[2] for v in _CACHE.values())


def halfspace(iso, A, B):
    """Apparent diffusivity for uptake to zero: similarity solution on a half space, by shooting.

    With ``eta = y / sqrt(tau)`` and ``phi = m du/d eta``: ``phi' = -(eta/2) g phi / m``; then
    ``D_app = pi (phi(0) / dx)**2``.
    """
    ua, ub = A * iso.f, B * iso.f
    dx = abs(iso.x(ua) - iso.x(ub))
    c = float(chi_mean(iso, A, B)[0])
    ref = np.sign(ua - ub) * dx * np.sqrt(c / np.pi)

    def end(a):
        def rhs(z, y):
            _, g, m, _ = iso.state(y[0])
            return [y[1] / m, -0.5 * z * g * y[1] / m]
        sol = solve_ivp(rhs, (0, 14 * np.sqrt(c)), [ub, a * ref], method="DOP853", rtol=1e-11, atol=1e-14)
        return float(sol.y[0, -1] - ua)
    roots = find_roots(end, 0.5, 2.0, n_scan=8, xtol=1e-12)["roots"]
    if len(roots) != 1:
        raise RuntimeError("half-space shooting: one root expected")
    return float(np.pi * (roots[0] * ref / dx) ** 2)


def interface_only(iso, A, B, route="gauss", area=3.0, power=0.0):
    """Reading ``theta(1/2) / tau(1/2)`` of a sphere of uniform composition behind a surface reaction.

    ``(1/3) dx/dtau = k |u - u_end|`` with ``k = (x (1 - x))**power``: only ratios between steps are used. The half time is
    ``int g / (3 k |u - u_end|) du`` from the start to the potential of half uptake, a quadrature. ``area`` is the
    surface over volume of the sphere, used by the Gauss route only when a break row changes it.
    """
    out = []
    for a, b in zip(np.atleast_1d(A) * iso.f, np.atleast_1d(B) * iso.f):
        xh = (iso.x(a) + iso.x(b)) / 2
        uh = brentq(lambda v: iso.x(v) - xh, min(a, b), max(a, b), xtol=1e-14, rtol=1e-14)
        if route == "gauss":                                # d ln|u - u_end| as the variable
            l0, l1 = np.log(abs(uh - b)), np.log(abs(a - b))
            d = np.exp((l0 + l1) / 2 + GL_Z * (l1 - l0) / 2)
            x, g = iso.state(b + np.sign(a - b) * d)[:2]
            t = (GL_W * g / (x * (1 - x))**power).sum() * (l1 - l0) / (2 * area)
        else:
            def rate(v):
                x, g = iso.state(v)[:2]
                return float(g / (x * (1 - x))**power) / (3 * abs(v - b))
            t = abs(quad(rate, a, uh, epsabs=1e-13, epsrel=1e-10, limit=400)[0])
        out.append(fourier(0.5) / t)
    return np.array(out)


# ------------------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class Config:
    """Everything a study needs; the break rows change one entry each."""

    table: dict = field(repr=False)          # Table I: material -> rows (U0_j, X_j, omega_j)
    T: float = 298.0                         # K, printed inside Fig. 1 only
    power: int = 1                           # omega as in Eq. 3 and Table I
    fig1_power: int = -1                     # the reading of Fig. 1 that is reported as its convention
    x0_nmc: float = 0.1325                   # printed, Table I
    lo: float = 0.05                         # V, axis of the Fig. 3 inset
    hi: float = 0.25
    offsets: tuple = (0.0, 2.5, 5.0, 7.5)    # mV, CHOSEN
    spare: tuple = (1.25, 6.25)              # mV, not used to choose the weight
    step: float = 10.0                       # mV, CHOSEN
    q: int = 1                               # index in QS of the main reading, 0.5
    weight: float = 1.0                      # exponent of the weight in the one-step correction, CHOSEN
    plain_at_mid: bool = False               # defect: chi at mid-potential for the plain mean
    end_chi: bool = False                    # defect: chi at the end of the step in the small-step limit
    back_shift: float = 0.0                  # defect, mV: the steps back are not the same steps
    fig3_curve: str = "exp_mdxdU_per_V"      # curve of the Fig. 3 inset that is compared with Table I
    nu: int = 2
    euler: bool = False
    inner: bool = False
    stairs_model: str = "table"              # 'table' or 'one' (one ideal gallery)
    rival: str = "table"                     # 'table' or 'linear'
    rival_area: float = 3.0                  # defect in the Gauss route of the interface-only case
    rival_k: float = 0.5                     # second rate coefficient of the surface reaction, (x (1 - x))**rival_k
    shift_mV: float = 1.0                    # error of x(U) along the potential axis, both signs, CHOSEN
    level_dx: float = 0.03                   # error of the occupancy at 0.175 V in the measured-slope study, both signs, CHOSEN
    solver_law: str = "vacancy"              # law of the solver when the correction keeps 'vacancy'
    richardson: bool = True

    def iso(self, name="graphite", **k):
        """Isotherm of one material of Table I at the configuration's temperature."""
        return Isotherm(self.table[name], k.pop("T", self.T), k.pop("power", self.power), **k)


def with_entry(c, name, j, column, factor=None, value=None):
    """Copy of ``c`` with one entry of Table I changed (``column`` 0 U0, 1 X, 2 omega)."""
    par = np.array(c.table[name], float)
    par[j, column] = par[j, column] * factor if value is None else value
    return replace(c, table={**c.table, name: par})


ONE = [[0.15, 1.0, 1.0]]                     # one ideal gallery on the staircase range (break rows)


# ------------------------------------------------------------------------------------------- studies
def study_isotherm(c, data):
    """R2 and the closed forms: chi of graphite, the three laws, sensitivities, other materials."""
    m, f = c.iso(), F / (R * c.T)
    o = {"RT_F_mV": 1e3 / f, "sum_X": float(m.X.sum()), "X5_X6": float(m.X[4] + m.X[5])}
    u = 0.100 * m.f
    o.update(x_100=float(m.x(u)), slope_100=float(m.slope(0.100)), chi_100=float(m.chi(u)))
    o["ext"] = m.extremes(c.lo, 0.6)
    (lo, ulo), (hi, uhi) = m.chi_range(c.lo, c.hi)
    o.update(chi_min=lo, chi_max=hi, chi_span=hi / lo, U_min=ulo, U_max=uhi)
    (l6, _), (h6, _) = m.chi_range(0.0, 0.6)
    o["chi_span_wide"] = h6 / l6
    o["chi_x0"] = float(m.chi(9.0 * m.f))                       # x to 0
    for T in (288.0, 308.0):
        (a, _), (b, _) = c.iso(T=c.T + T - 298.0).chi_range(c.lo, c.hi)
        o[f"chi_min_{T:.0f}"], o[f"chi_max_{T:.0f}"], o[f"chi_span_{T:.0f}"] = a, b, b / a
    for law in ("component", "gallery"):
        L = c.iso(law=law)
        (a, _), (b, _) = L.chi_range(c.lo, c.hi)
        o[f"{law}_min"], o[f"{law}_max"], o[f"{law}_span"] = a, b, b / a
    L = c.iso(law="component")
    for lo_, hi_, tag in ((0.06, 0.25, "60"), (0.07, 0.25, "70"), (0.08, 0.23, "80_230")):
        (a, _), (b, _) = L.chi_range(lo_, hi_)
        o[f"component_span_{tag}"] = b / a
    o["omega1_spans"] = {}
    for k in (0.8, 0.9, 1.1, 1.25):
        (a, _), (b, _) = with_entry(c, "graphite", 0, 2, k).iso().chi_range(c.lo, c.hi)
        o["omega1_spans"][k] = b / a
        o[f"span_omega1_{k:g}"] = b / a
    (a, _), (b, _) = c.iso(power=-c.power).chi_range(c.lo, c.hi)
    o["span_reciprocal"] = b / a
    one = Isotherm([[0.1, 1.0, c.table["graphite"][0][2]]], c.T)
    o["id_one_gallery"] = float(np.abs(one.chi(np.linspace(0.08, 0.12, 41) * one.f) / one.w[0] - 1).max())
    o["width1_mV"] = 1e3 * m.w[0] / f
    o["delta_10mV"] = 0.010 * f / m.w[0]
    # total chemical potential by Eq. 26 against Eq. 29 at 0.100 V, with mu_Hj^0 = 0
    p, q = m._pq(u)
    dx, ddx = -m.X * p * q / m.w, m.X * p * q * (q - p) / m.w**2
    y = dx / dx.sum()
    dy = ddx / dx.sum() - dx * ddx.sum() / dx.sum() ** 2
    mu = -m.u0 + m.w * np.log(m.X * p)
    o["eq26_ratio"] = float(((-q * y).sum() + (mu * dy).sum()) / -(1 - m.x(u)))
    for name, a, b in (("lfp", 3.38, 3.48), ("lmo3", 3.8, 4.25), ("lmo2", 3.8, 4.25), ("nmc", 3.5, 4.3)):
        (v0, _), (v1, _) = c.iso(name).chi_range(a, b)
        o[f"{name}_chi_min"], o[f"{name}_chi_max"] = v0, v1
    return o


def study_rounding(c, data):
    """Half a unit of the last printed digit in each graphite entry, all moves of the span added up."""
    def span(cfg):
        (a, _), (b, _) = cfg.iso().chi_range(c.lo, c.hi)
        return b / a
    s0, move, par = span(c), 0.0, np.array(c.table["graphite"], float)
    for j in range(par.shape[0]):
        for k in range(3):
            move += max(abs(span(with_entry(c, "graphite", j, k, value=par[j, k] + s * 5e-6)) - s0) for s in (-1, 1))
    return {"span_rounding": move}


def study_printed(c, data):
    """R1, printed statements against Table I: iron phosphate, NMC622, the two spinel sets."""
    o, lfp, nmc = {}, c.iso("lfp"), c.iso("nmc")
    o["lfp_plateau_mV"] = 1e3 * (lfp.potential(0.1) - lfp.potential(0.9))
    o["nmc_omega1"] = float(nmc.w[0])
    o["nmc_omega_below1"] = int((nmc.w < 1).sum())
    o["nmc_x_43"], o["nmc_U_x0"] = float(nmc.x(4.3 * nmc.f)), nmc.potential(c.x0_nmc)
    r = find_roots(lambda v: float((nmc.X * np.prod(nmc._pq(v * nmc.f), axis=0)
                                    * (nmc._pq(v * nmc.f)[1] - nmc._pq(v * nmc.f)[0]) / nmc.w**2).sum()), 3.5, 4.3, n_scan=400)
    o["nmc_peak"] = max(float(nmc.slope(v)) for v in r["roots"])
    o["nmc_peak_accessible"] = o["nmc_peak"] / (1 - c.x0_nmc)
    a, b = c.iso("lmo3"), c.iso("lmo2")

    def diff(x):
        return 1e3 * (a.potential(x) - b.potential(x))       # J = 3 minus J = 2

    def ratio(x):
        return float(a.chi(a.potential(x) * a.f) / b.chi(b.potential(x) * b.f))

    def ddiff(x):
        return float(1 / a.state(a.potential(x) * a.f)[1] - 1 / b.state(b.potential(x) * b.f)[1])

    def dratio(x):
        ua, ub = a.potential(x) * a.f, b.potential(x) * b.f
        return float(a.dlnchi(ua) / a.state(ua)[1] - b.dlnchi(ub) / b.state(ub)[1])
    for tag, val, der in (("dU", diff, ddiff), ("ratio", ratio, dratio)):
        v = [val(x) for x in find_roots(der, 0.02, 0.98, n_scan=300)["roots"] + [0.02, 0.98]]
        o[f"lmo_{tag}_min"], o[f"lmo_{tag}_max"] = min(v), max(v)
    return o


def study_figures(c, data):
    """R1 and R3: scores on the digitised Figs. 1, 3 and 10."""
    o, f = {}, F / (R * c.T)
    d1 = data["fig1"].dropna(subset=["U_V"])
    dev = {}
    for tag, pw in (("own", c.fig1_power), ("other", -c.fig1_power)):
        w = d1.panel_omega.to_numpy() ** pw
        dev[tag] = 1e3 * (d1.U_V - (0.4 + w / f * np.log((1 - d1.x) / d1.x))).to_numpy()
    o["n_fig1"] = len(d1)
    o["fig1_reciprocal_mV"], o["fig1_eq3_mV"] = np.abs(dev["own"]).max(), np.abs(dev["other"]).max()
    ideal = d1.panel_omega.to_numpy() == 1
    o["fig1_ideal_mV"] = np.abs(dev["own"][ideal]).max()
    d3 = data["fig3"]
    line = d3.dropna(subset=["drawn_model_mdxdU_per_V"])

    def rms(T, power=c.power):
        e = line.drawn_model_mdxdU_per_V - c.iso(T=T, power=power).slope(line.U_V.to_numpy())
        return float(np.sqrt((e**2).mean()))
    o["n_line"], o["line_rms"] = len(line), rms(c.T)
    o["line_rms_reciprocal"] = rms(c.T, -c.power)
    o["line_rms_T"] = {T: rms(float(T)) for T in range(283, 314, 5)}
    ex = d3.dropna(subset=[c.fig3_curve])
    rat = (ex[c.fig3_curve] / c.iso().slope(ex.U_V.to_numpy())).to_numpy()
    o["windows"] = []
    for tag, a, b in (("low", 0.0675, 0.075), ("valley", 0.1025, 0.115), ("shoulder", 0.145, 0.205), ("high", 0.225, 0.245)):
        k = (ex.U_V.to_numpy() > a - 1e-6) & (ex.U_V.to_numpy() < b + 1e-6)
        if not k.any():
            continue
        o["windows"].append((tag, a, b, int(k.sum()), rat[k].min(), rat[k].max()))
        o[f"dxdU_{tag}_min"], o[f"dxdU_{tag}_max"] = rat[k].min(), rat[k].max()
    pk, m = data["peaks"], c.iso()
    r = find_roots(lambda v: float((m.X * np.prod(m._pq(v * m.f), axis=0) * (m._pq(v * m.f)[1] - m._pq(v * m.f)[0])
                                    / m.w**2).sum()), 0.08, 0.23, n_scan=600)["roots"]
    top = sorted(((float(m.slope(v)), v) for v in r), reverse=True)[:3]
    o["peaks"] = [(v, s, float(pk.peak_mdxdU_per_V.iloc[i])) for i, (s, v) in enumerate(top)]
    o["peak_ratio_min"] = min(e / s for _, s, e in o["peaks"])
    o["peak_ratio_max"] = max(e / s for _, s, e in o["peaks"])
    d10, lfp = data["fig10"], c.iso("lfp")
    o["fig10_dev_mV"] = max(abs(1e3 * (U - lfp.potential(x))) for x, U in zip(d10.x, d10.U_model_and_average_V))
    v = {k: 1e3 * (d10[k].iloc[0] - d10[k].iloc[-1]) for k in ("U_oxidation_V", "U_reduction_V", "U_model_and_average_V")}
    o["fig10_variation"], o["fig10_least_mV"] = v, min(v.values())
    o["lfp_least_mV"] = min(o["fig10_least_mV"], 1e3 * (lfp.potential(0.1) - lfp.potential(0.9)))
    return o


CENTRE = 0.08843                             # V, U0_1 of graphite: the ladder steps are centred here


def study_ladder(c, data):
    """C8 and C9: one gallery against Fick's law, and the grid ladder on the main plateau."""
    o, kw = {}, dict(nu=c.nu, euler=c.euler, inner=c.inner)
    w1 = c.table["graphite"][0][2]
    one = Isotherm([[0.1, 1.0, w1]], c.T)
    d = 2 * w1 / one.f                       # a step of 4 omega RT/F, centred on U0
    v = [solve(one, [0.1 + d, 0.1 - d], [0.1 - d, 0.1 + d], n, 2 * n, **kw) / w1 for n in (30, 60, 120)]
    rich = (4 * v[2] - v[1]) / 3
    o["one_gap"] = float(np.abs(rich[:, 1:] - 1).max())
    o["one_exact_orders"] = np.log2(np.abs((v[1] - 1) / (v[2] - 1)))[:, 1:]
    o["one_self_orders"] = np.log2(np.abs((v[0] - v[1]) / (v[1] - v[2])))[:, 1:]
    o["one_order_min"], o["one_order_max"] = o["one_exact_orders"].min(), o["one_exact_orders"].max()
    g = c.iso()
    A = CENTRE + np.array([0.5, 5.0, -5.0]) * 1e-3
    B = 2 * CENTRE - A
    s = observed_orders(lambda n: solve(g, A, B, n, 2 * n, **kw), (30, 60, 120))
    v = s["values"]
    o["ladder"] = (4 * v[2] - v[1]) / 3
    o["orders"] = np.log2(np.abs((v[0] - v[1]) / (v[1] - v[2])))
    o["order_min"], o["order_max"] = o["orders"][:, 1:].min(), o["orders"][:, 1:].max()
    ref = np.array([[data["check"][f"plateau_{s_}_F{q}"] for q in QS] for s_ in ("1mV_lith", "10mV_lith", "10mV_deli")])
    o["ladder_gap"] = float(np.abs(o["ladder"] / ref - 1).max())
    o["ladder_gap_main"] = float(np.abs(o["ladder"] / ref - 1)[:, 1:].max())
    o["ladder_exact_orders"] = np.log2(np.abs((v[0] - ref) / (v[1] - ref)))
    return o


def study_half(c, data):
    """The 10 mV steps on the main plateau at uptake zero: the similarity solution on a half space."""
    a, b = CENTRE + 5e-3, CENTRE - 5e-3
    v = halfspace(c.iso(), a, b), halfspace(c.iso(), b, a)
    return {"half": v, "half_down": v[0], "half_back": v[1]}


def study_small(c, data):
    """C10: the small-step limit, a symmetry of any smooth chi (a solver check)."""
    g, dm = c.iso(), np.array([1.0, 2.0, 4.0]) * 1e-3
    A, B = CENTRE + dm / 2, CENTRE - dm / 2
    d = c.back_shift * 1e-3
    v = [solve(g, np.r_[A, B + d], np.r_[B, A + d], n, 2 * n)[:, 1] for n in (60, 120)]
    D = (4 * v[1] - v[0]) / 3
    I = g.chi(B * g.f) if c.end_chi else chi_mean(g, A, B)
    lith, deli = D[:3] / I, D[3:] / I
    odd, even = deli - lith, (lith + deli) / 2 - 1
    o = {"odd": odd, "even": even, "odd_orders": np.log2(odd[1:] / odd[:-1]),
         "even_orders": np.log2(np.abs(even[1:] / even[:-1]))}
    for k in ("odd", "even"):
        o[f"{k}_order_min"], o[f"{k}_order_max"] = o[f"{k}_orders"].min(), o[f"{k}_orders"].max()
    return o


def edges(c, step, off):
    """Start and end potentials (V) of the steps down from ``hi - off`` while they stay above ``lo``."""
    n = int(np.floor((c.hi - c.lo - off * 1e-3) * 1e3 / step + 1e-9))
    A = c.hi - off * 1e-3 - step * 1e-3 * np.arange(n)
    return A, A - step * 1e-3


def staircase(c, step=None, off=0.0, T=None, law=None):
    """One staircase: the readings down and back of every step and the means of chi over it."""
    step, T = step or c.step, T or c.T
    law = law or c.solver_law
    par = c.table["graphite"] if c.stairs_model == "table" else ONE
    iso, ref = Isotherm(par, T, 1, law), Isotherm(par, T, 1, "vacancy" if law == c.solver_law else law)
    A, B = edges(c, step, off)
    n = len(A)
    D = solve(iso, np.r_[A, B], np.r_[B, A])
    if c.richardson and off == 0 and step == 10.0 and T == 298.0 and law == "vacancy":
        D = (4 * solve(iso, np.r_[A, B], np.r_[B, A], 120, 240) - D) / 3
    w = c.weight
    plain = ref.chi((A + B) / 2 * ref.f) if c.plain_at_mid else chi_mean(ref, A, B)
    s = dict(A=A, B=B, all_down=D[:n], all_back=D[n:], plain=plain, iso=ref,
             wdown=chi_mean(ref, A, B, w), wback=chi_mean(ref, B, A, w), secant=chi_secant(ref, A, B))
    return at_uptake(s, c.q)


def at_uptake(s, q):
    """Add to a staircase the scores at the uptake ``QS[q]``."""
    s = dict(s)
    d, b = s["all_down"][:, q], s["all_back"][:, q]
    s.update(down=d, back=b, span_down=d.max() / d.min(), span_back=b.max() / b.min(), ratio=np.maximum(d / b, b / d),
             average=(d + b) / 2 / s["plain"], one=np.r_[d / s["wdown"], b / s["wback"]],
             one_plain=np.r_[d, b] / np.r_[s["plain"], s["plain"]])
    return s


def weight_scan(stairs, q, grid=np.round(np.arange(0.0, 2.51, 0.1), 1)):
    """Largest |ln(reading / weighted mean)| over the staircases against the exponent of the weight."""
    worst = []
    for e in grid:
        r = [np.log(np.r_[s["all_down"][:, q] / chi_mean(s["iso"], s["A"], s["B"], e),
                          s["all_back"][:, q] / chi_mean(s["iso"], s["B"], s["A"], e)]) for s in stairs]
        worst.append(np.abs(np.concatenate(r)).max())
    return float(grid[int(np.argmin(worst))]), np.array(worst)


def _pool(o, tag, stairs, key):
    v = np.concatenate([s[key] for s in stairs])
    o[f"{tag}_min"], o[f"{tag}_max"] = float(v.min()), float(v.max())


def study_stairs(c, data):
    """C11 to C14 at 10 mV on the four offsets."""
    st = [staircase(c, off=v) for v in c.offsets]
    o = {"stairs": st}
    spans = [v for s in st for v in (s["span_down"], s["span_back"])]
    o["raw_span_min"], o["raw_span_max"] = min(spans), max(spans)
    o["ratio_least"], o["ratio_most"] = min(s["ratio"].max() for s in st), max(s["ratio"].max() for s in st)
    _pool(o, "average", st, "average")
    _pool(o, "one", st, "one")
    _pool(o, "one_plain", st, "one_plain")
    o["n_readings"] = sum(2 * len(s["A"]) for s in st)
    v = np.concatenate([s["one"] for s in st])
    o["one_inside"], o["one_inside_margin"] = int((np.abs(v - 1) <= 0.05).sum()), float(np.abs(np.abs(v - 1) - 0.05).min())
    k = max(range(len(st)), key=lambda i: st[i]["ratio"].max())
    i = int(st[k]["ratio"].argmax())
    o["ratio_most_step"] = (st[k]["A"][i], st[k]["B"][i])
    o["one_plain_outside"] = int(sum(((s["one_plain"] < 0.8) | (s["one_plain"] > 1.25)).sum() for s in st))
    s0 = st[0]
    coarse = solve(s0["iso"], np.r_[s0["A"], s0["B"]], np.r_[s0["B"], s0["A"]])[:, c.q]
    o["grid_gap"] = float(np.abs(coarse / np.r_[s0["down"], s0["back"]] - 1).max())
    m = s0["average"] * s0["plain"] / s0["secant"]
    o["secant_min"], o["secant_max"] = m.min(), m.max()
    # long-time slope of ln(current): chi at the END composition (linearised about the end state)
    ea, eb = s0["iso"].chi(s0["A"] * s0["iso"].f), s0["iso"].chi(s0["B"] * s0["iso"].f)
    o["slope_ratio_max"] = float(np.maximum(ea / eb, eb / ea).max())
    av = (ea + eb) / 2 / s0["plain"]
    o["slope_average_min"], o["slope_average_max"] = av.min(), av.max()
    return o


def study_uptakes(c, data):
    """The same readings at uptakes 0.1 and 0.9, and the best exponent of the weight at each uptake."""
    o, st = {}, [staircase(c, off=v) for v in c.offsets]
    for i, q in enumerate(QS):
        s = [at_uptake(v, i) for v in st]
        o[f"best_e_q{q}"], o[f"scan_q{q}"] = weight_scan(st, i)
        for key in ("average", "one"):
            _pool(o, f"{key}_q{q}", s, key)
    return o


def study_range(c, data):
    """Other temperatures, step sizes and the offsets that were not used to choose the weight."""
    o = {}
    for tag, ss in (("spare", [staircase(c, off=v) for v in c.spare]),
                    ("T", [staircase(c, T=c.T - 10.0), staircase(c, T=c.T + 10.0)]),
                    ("5mV", [staircase(c, step=5.0)]), ("20mV", [staircase(c, step=20.0)])):
        _pool(o, f"average_{tag}", ss, "average")
        _pool(o, f"one_{tag}", ss, "one")
        o[f"span_{tag}_min"] = min(min(s["span_down"], s["span_back"]) for s in ss)
        o[f"ratio_{tag}"] = min(s["ratio"].max() for s in ss)
        o[f"stairs_{tag}"] = ss
    return o


def study_laws(c, data):
    """The same staircase with the two other laws, solver and correction on the same law; and on different laws."""
    o = {}
    for law in ("component", "gallery"):
        s = staircase(c, law=law)
        o[f"{law}_one_min"], o[f"{law}_one_max"] = s["one"].min(), s["one"].max()
        o[f"{law}_average_min"], o[f"{law}_average_max"] = s["average"].min(), s["average"].max()
        o[f"{law}_raw_span"] = min(s["span_down"], s["span_back"])
        vac = c.iso().chi((s["A"] + s["B"]) / 2 * s["iso"].f) if c.plain_at_mid else chi_mean(c.iso(), s["A"], s["B"])
        o[f"{law}_mismatch_max"] = float(((s["down"] + s["back"]) / 2 / vac).max())
    return o


def study_interface(c, data):
    """C15: surface reaction only, no diffusion resistance and no equation in space."""
    iso = c.iso() if c.rival == "table" else LinearIsotherm(F / (R * c.T))
    o, spans, ratios, varies, wvar, gap = {"rival": []}, [], [], [], [], 0.0
    kspans, kvar, kratio = [], [], []
    for v in c.offsets:
        A, B = edges(c, c.step, v)
        d, b = interface_only(iso, A, B, area=c.rival_area), interface_only(iso, B, A, area=c.rival_area)
        gap = max(gap, np.abs(interface_only(iso, A[::4], B[::4], "quad") / d[::4] - 1).max())
        av = (d + b) / 2 / chi_mean(iso, A, B)
        one = np.r_[d / chi_mean(iso, A, B, c.weight), b / chi_mean(iso, B, A, c.weight)]
        r = np.maximum(d / b, b / d)
        spans += [d.max() / d.min(), b.max() / b.min()]
        ratios.append(r.max())
        varies.append(av.max() / av.min())
        wvar.append(one.max() / one.min())
        o["rival"].append(dict(A=A, B=B, down=d, back=b, average=av, one=one, ratio=r))
        dk, bk = (interface_only(iso, P, Q, area=c.rival_area, power=c.rival_k) for P, Q in ((A, B), (B, A)))
        kspans += [dk.max() / dk.min(), bk.max() / bk.min()]
        kratio.append(np.maximum(dk / bk, bk / dk).max())
        onek = np.r_[dk / chi_mean(iso, A, B, c.weight), bk / chi_mean(iso, B, A, c.weight)]
        kvar.append(onek.max() / onek.min())
    o.update(rival_span_min=min(spans), rival_span_max=max(spans), rival_ratio_least=min(ratios), rival_ratio_most=max(ratios),
             rival_varies_least=min(varies), rival_varies_most=max(varies), rival_one_varies_least=min(wvar),
             rival_one_varies_most=max(wvar), rival_quad_gap=float(gap),
             rivalk_span_min=min(kspans), rivalk_span_max=max(kspans), rivalk_varies_least=min(kvar), rivalk_varies_most=max(kvar),
             rivalk_ratio_least=min(kratio), rivalk_ratio_most=max(kratio))
    return o


def study_shift(c, data):
    """One-step correction with an x(U) that is shifted along the potential axis, offset 0, both signs.

    ``one``: the weighted mean of the shifted curve. ``charge``: the same integral over the charge of the step
    taken from the unshifted curve, which stands for a measured charge.
    """
    s, one, charge = staircase(c), [], []
    iso = s["iso"]
    for sign in (1, -1):
        h = sign * c.shift_mV * 1e-3
        for A, B, D in ((s["A"], s["B"], s["down"]), (s["B"], s["A"], s["back"])):
            w = chi_mean(iso, A + h, B + h, c.weight)
            ratio = np.abs(iso.x((B + h) * iso.f) - iso.x((A + h) * iso.f)) / np.abs(iso.x(B * iso.f) - iso.x(A * iso.f))
            one.append(D / w)
            charge.append(D / (w * ratio))
    one, charge = np.concatenate(one), np.concatenate(charge)
    return dict(shift_one_min=float(one.min()), shift_one_max=float(one.max()),
                shift_charge_min=float(charge.min()), shift_charge_max=float(charge.max()))


def chi_mean_measured(U_s, slope, A, B, x_ref, U_ref, f, n=4001):
    """Linearly weighted mean of chi over one step ``A -> B`` (V) and its ``|dx|``, from a measured slope.

    Parameters
    ----------
    U_s, slope : array_like
        Potentials (V, increasing) and measured ``-dx/dU`` (1/V), taken linear between the points.
    x_ref, U_ref : float
        Occupancy at one potential (V), which a slope alone does not give.
    f : float
        ``F / (R T)``, 1/V.
    """
    U = np.linspace(A, B, n)
    V = np.linspace(U_s[0], U_s[-1], 20 * n)
    charge = np.r_[0, np.cumsum(np.diff(V) * (np.interp(V, U_s, slope)[1:] + np.interp(V, U_s, slope)[:-1]) / 2)]
    x = x_ref - np.interp(U, V, charge) + np.interp(U_ref, V, charge)
    dx = abs(x[-1] - x[0])
    y = x * (1 - x) * np.abs(x - x[0]) / dx
    return 2 * f * abs(B - A) / (n - 1) * (y.sum() - (y[0] + y[-1]) / 2) / dx, dx


def study_slope(c, data):
    """Weighted mean with the measured slope of the Fig. 3 inset over that of Table I, 10 mV steps, 0.145 to 0.205 V.

    ``slope_one``: the ratio itself. ``slope_charge``: the ratio left after ``chi_mean`` of Table I is multiplied by
    ``dx`` of the isotherm over ``dx`` of the measured curve. The occupancy at 0.175 V is that of Table I;
    ``slope_level``: the same as ``slope_charge`` with that occupancy ``level_dx`` higher and lower.
    ``slope_shift``: change of ``chi_mean`` when both potentials move by ``shift_mV``, larger of the two signs.
    """
    iso, d = c.iso(), data["fig3"].dropna(subset=[c.fig3_curve])
    d = d[(d.U_V > 0.145 - 1e-6) & (d.U_V < 0.205 + 1e-6)]
    top = 0.205 - 0.01 * np.arange(6)
    A, B = np.r_[top, top - 0.01], np.r_[top - 0.01, top]
    h, w = c.shift_mV * 1e-3, chi_mean(iso, A, B, c.weight)

    def ratios(level):
        m, dx = np.array([chi_mean_measured(d.U_V.to_numpy(), d[c.fig3_curve].to_numpy(), a, b,
                                            float(iso.x(0.175 * iso.f)) + level, 0.175, iso.f) for a, b in zip(A, B)]).T
        return m / w, m / w * dx / np.abs(iso.x(A * iso.f) - iso.x(B * iso.f))
    one, rest = ratios(0.0)
    level = np.concatenate([ratios(v)[1] for v in (c.level_dx, -c.level_dx)])
    move = np.max([np.abs(chi_mean(iso, A + s, B + s, c.weight) / w - 1) for s in (h, -h)], axis=0)
    return dict(slope_steps=list(zip(A, B, move, one, rest)), slope_one_min=float(one.min()), slope_one_max=float(one.max()),
                slope_charge_min=float(rest.min()), slope_charge_max=float(rest.max()),
                slope_level_min=float(level.min()), slope_level_max=float(level.max()),
                slope_shift_below3=int((move < 0.03).sum()), slope_shift_margin=float(np.abs(move - 0.03).min()))


STUDIES = dict(rounding=study_rounding, shift=study_shift, isotherm=study_isotherm, printed=study_printed, figures=study_figures, ladder=study_ladder,
               half=study_half,                small=study_small, stairs=study_stairs, uptakes=study_uptakes, range=study_range, laws=study_laws,
               interface=study_interface, slope=study_slope)


def run(c, names, data):
    """Results of the named studies in one dictionary."""
    out = {}
    for n in names:
        out.update(STUDIES[n](c, data))
    return out


def check_rows(c, B):
    """The rows of ``data/check_values.csv`` computed with the page's functions."""
    r = {"RT_over_F_mV_298K": B["RT_F_mV"], "g_x_U0p100": B["x_100"], "g_mdxdU_U0p100_perV": B["slope_100"],
         "g_chi_U0p100": B["chi_100"], "g_sum_X": B["sum_X"], "g_X5_plus_X6": B["X5_X6"],
         "g_chi_span_inset": B["chi_span"], "g_chi_limit_x0": B["chi_x0"]}
    for i, (U, x, chi) in enumerate(B["ext"]):
        r.update({f"g_ext{i}_U": U, f"g_ext{i}_x": x, f"g_ext{i}_chi": chi})
    for T in ("288", "308"):
        r[f"g_chi_min_{T}K"], r[f"g_chi_max_{T}K"] = B[f"chi_min_{T}"], B[f"chi_max_{T}"]
    for n in ("lfp", "lmo3", "lmo2", "nmc"):
        r[f"{n}_chi_min"], r[f"{n}_chi_max"] = B[f"{n}_chi_min"], B[f"{n}_chi_max"]
    r.update(lfp_dU_x0p1_x0p9_mV=B["lfp_plateau_mV"], nmc_x_at_4p3V=B["nmc_x_43"], nmc_U_at_x0=B["nmc_U_x0"],
             nmc_peak_mdxdU_perV=B["nmc_peak"], nmc_peak_accessible_perV=B["nmc_peak_accessible"],
             lmo_dU_min_mV=B["lmo_dU_min"], lmo_dU_max_mV=B["lmo_dU_max"], lmo_chi_ratio_min=B["lmo_ratio_min"],
             lmo_chi_ratio_max=B["lmo_ratio_max"])
    w1 = c.table["graphite"][0][2]
    one = Isotherm([[0.1, 1.0, w1]], c.T)
    h = 2 * w1 / one.f
    r["single_gallery_sec_over_omega_delta4"] = float(chi_secant(one, 0.1 + h, 0.1 - h)[0]) / w1
    for q in QS:
        r[f"theta_F{q}"] = fourier(q)
    for i, s in enumerate(("1mV_lith", "10mV_lith", "10mV_deli")):
        for k, q in enumerate(QS):
            r[f"plateau_{s}_F{q}"] = B["ladder"][i, k]
    r["plateau_10mV_lith_halfspace"], r["plateau_10mV_deli_halfspace"] = B["half"]
    A = CENTRE + np.array([-0.5]) * 1e-3
    v = [solve(c.iso(), A, 2 * CENTRE - A, n, 2 * n)[0] for n in (60, 120)]
    for k, q in enumerate(QS):
        r[f"plateau_1mV_deli_F{q}"] = (4 * v[1][k] - v[0][k]) / 3
    s = B["stairs"][0]
    for i in range(len(s["A"])):
        r.update({f"st10_{i:02d}_lith": s["down"][i], f"st10_{i:02d}_deli": s["back"][i],
                  f"st10_{i:02d}_sec": s["secant"][i], f"st10_{i:02d}_int": s["plain"][i]})
    both, mean = np.r_[s["down"], s["back"]], (s["down"] + s["back"]) / 2
    sec = np.r_[s["secant"], s["secant"]]
    r.update(st10_span_lith=s["span_down"], st10_span_deli=s["span_back"], st10_one_over_sec_min=(both / sec).min(),
             st10_one_over_sec_max=(both / sec).max(), st10_mean_over_sec_min=(mean / s["secant"]).min(),
             st10_mean_over_sec_max=(mean / s["secant"]).max(), st10_mean_over_int_min=s["average"].min(),
             st10_mean_over_int_max=s["average"].max(), st10_dir_ratio_max=s["ratio"].max())
    return r
