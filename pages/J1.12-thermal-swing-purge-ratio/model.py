"""Ruthven's two-bed thermal-swing model (1984, section 11.2): two solution routes and the closed forms.

Variables (book p. 348): phi = c/c0, psi = q/q0a in both steps, xi = distance scaled with the feed step,
tau = k (t - z/v), R = vd/va. One bed stands for two: the second bed is the same bed half a cycle later.

Feed step:   dphi/dxi = -(psi* - psi),    dpsi/dtau = psi* - psi,  psi* = phi/(1 - lam + lam phi),  phi_in = 1
Purge step:  R dphi/dxi' = -(psi* - psi), dpsi/dtau = psi* - psi,
             psi* = gam phi/(1 - gam lam + gam lam phi),  phi_in = 0, xi' measured from the product end.
"""

from dataclasses import dataclass, replace

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from pymrm import BlockLayout, construct_convflux_upwind, construct_div, newton

CRIT = 0.01        # CHOSEN: phi at the product end when the feed step stops


def affinity_ratio(lam, gam):
    """B = b(Td)/b(Ta) of a Langmuir isotherm with one qs, from b c0 = lambda/(1 - lambda) at each temperature."""
    return gam * (1 - lam) / (1 - gam * lam)


# ------------------------------------------------------------------------------------------------ route 1: pymrm
OUT = {"outflow": True}     # convection-only outlet: the face value is the value of the last cell


class PeriodicCycle:
    """Both steps at all times as one periodic problem on (position, tau) cells, solved for phi, psi and ln R.

    Position runs from the feed end in both steps. The last tau cell of each step is the start of the other
    step, so no cycling is needed. First order in both directions (upwind along position and along tau).

    Parameters
    ----------
    n, nt : int
        Cells along the bed and along tau, per step.
    xi, tauc, lam, gam : float
        Bed length, duration of each step, lambda_a and gamma = lambda_d/lambda_a.
    crit : float
        Outlet phi at the end of the feed step that fixes R.
    kd : float
        Rate constant of the purge step over that of the feed step (the book: 1).
    phi_purge : float
        phi of the purge gas (the book: 0).
    """

    def __init__(self, n, nt, xi, tauc, lam, gam, crit=CRIT, kd=1.0, phi_purge=0.0):
        self.n, self.nt, self.N = n, nt, n * nt
        self.lam, self.gam, self.crit = lam, gam, crit
        self.kd, self.phi_purge = kd, phi_purge
        shape, N = (n, nt), self.N
        x_f, t_f = np.linspace(0.0, xi, n + 1), np.linspace(0.0, tauc, nt + 1)
        div_x = construct_div(shape, x_f, nu=0, axis=0)     # nu = 0: a bed of constant cross-section
        div_t = construct_div(shape, t_f, nu=0, axis=1)
        # feed enters at x = 0: phi = 1; purge enters at x = xi: phi = phi_purge
        conv, conv_bc = construct_convflux_upwind(shape, x_f, None, ({"a": 0, "b": 1, "d": 1.0}, OUT), v=1.0, axis=0)
        self.feed, self.feed_bc = div_x @ conv, (div_x @ conv_bc).toarray().ravel()
        conv, conv_bc = construct_convflux_upwind(shape, x_f, None, (OUT, {"a": 0, "b": 1, "d": phi_purge}), v=-1.0, axis=0)
        self.purge, self.purge_bc = div_x @ conv, (div_x @ conv_bc).toarray().ravel()
        # d(psi)/d(tau) is transport along tau; the value entering at tau = 0 is the end of the other step
        conv, _ = construct_convflux_upwind(shape, t_f, None, ({"a": 0, "b": 1, "d": 0.0}, OUT), v=1.0, axis=1)
        march = div_t @ conv
        corner = sp.diags_array([-nt / tauc], offsets=nt - 1, shape=(nt, nt), format="csc")   # last tau cell to first
        link = sp.kron(sp.eye_array(n, format="csc"), corner, format="csc")
        eye = sp.eye_array(N, format="csc")
        self.layout = BlockLayout({**{name: shape for name in ("phi_a", "psi_a", "phi_d", "psi_d")}, "ln_R": (1,)}, axis=None)
        # the constant blocks are assembled once
        self.fixed = self.layout.assemble([
            (self.feed, "phi_a", "phi_a"), (-eye, "phi_a", "psi_a"),
            (march + eye, "psi_a", "psi_a"), (link, "psi_a", "psi_d"),
            (-kd * eye, "phi_d", "psi_d"),
            (link, "psi_d", "psi_a"), (march + kd * eye, "psi_d", "psi_d")])

    def residual(self, u):
        """Residual and exact Jacobian; the last row is ln(phi_out(tau_c)/crit) = 0, the last unknown ln R."""
        N, lam, gl = self.N, self.lam, self.gam * self.lam
        x, R = u[:-1], np.exp(u[-1])
        pa, pd = x[:N], x[2 * N:3 * N]
        star_a, slope_a = pa / (1 - lam + lam * pa), (1 - lam) / (1 - lam + lam * pa) ** 2
        g = self.kd * self.gam
        star_d, slope_d = g * pd / (1 - gl + gl * pd), g * (1 - gl) / (1 - gl + gl * pd) ** 2
        flow = self.purge @ pd + self.purge_bc
        f = self.fixed @ u
        f[:N] += self.feed_bc + star_a
        f[N:2 * N] -= star_a
        f[2 * N:3 * N] += R * flow + star_d
        f[3 * N:-1] -= star_d
        f[-1] = np.log(pa[-1] / self.crit)
        d_a, d_d = (sp.diags_array(v, format="csc") for v in (slope_a, slope_d))
        last = np.zeros((1, N))
        last[0, -1] = 1.0 / pa[-1]
        jac = self.fixed + self.layout.assemble([
            (d_a, "phi_a", "phi_a"), (-d_a, "psi_a", "phi_a"),
            (R * self.purge + d_d, "phi_d", "phi_d"), (-d_d, "psi_d", "phi_d"),
            (sp.csc_array((R * flow)[:, None]), "phi_d", "ln_R"), (sp.csc_array(last), "ln_R", "phi_a")])
        return f, jac

    def start(self):
        """Uniform start 0.3 and twice the floor for R."""
        return np.append(np.full(4 * self.N, 0.3), np.log(2 * affinity_ratio(self.lam, self.gam)))

    def solve(self):
        """One Newton solve. The bounds keep phi off the pole of the Langmuir isotherm at negative phi."""
        lo, hi = np.zeros(4 * self.N + 1), np.full(4 * self.N + 1, np.inf)
        lo[-1], hi[-1] = -12.0, 12.0
        r = newton(self.residual, self.start(), tol=1e-9, maxfev=80, bounds=(lo, hi))
        if not r.success:
            raise RuntimeError(f"newton did not converge: {r.message}")
        phi_a, psi_a, phi_d, psi_d = r.x[:-1].reshape(4, self.n, self.nt)
        R = float(np.exp(r.x[-1]))
        if not (R < 10 and r.x[:-1].min() >= 0):
            raise RuntimeError(f"unusable root: R = {R}, smallest unknown {r.x[:-1].min()}")
        # under the outflow condition the outlet face carries the value of the adjacent cell
        leak = phi_a[-1].mean()
        return dict(R=R, leak=leak, nit=r.nit, psi_a=psi_a[:, -1], psi_d=psi_d[:, -1],
                    balance=1 - leak - R * (phi_d[0].mean() - self.phi_purge))


def richardson1(v):
    """Limit of a first-order scheme from grids n, 2n, 4n: removes the first and the second power of 1/n."""
    return (8 * v[2] - 6 * v[1] + v[0]) / 3


# ------------------------------------------------------------------------------- route 2: march and repeat cycles
@nb.njit(cache=False)
def _small_root(a, p, q):
    """Non-negative root of a x^2 + p x - q = 0 for q >= 0, without cancellation."""
    d = np.sqrt(p * p + 4 * a * q)
    return 2 * q / (p + d) if p >= 0 else (d - p) / (2 * a)


@nb.njit(cache=False)
def _step(psi0, phi_in, xi, tau, lam, G, theta, film, out):
    """March one step along the characteristics; psi* = G phi/(1 - lam + lam phi).

    theta = 0.5: trapezoidal box scheme (second order); theta = 1: backward Euler with upwind (first order).
    The implicit relation in each node is a quadratic. film: the rate is phi - phi*(psi) instead of psi* - psi.
    Writes phi at the outlet over tau in ``out`` and returns psi at the end of the step.
    """
    n, nt = len(psi0) - 1, len(out) - 1
    a, a0 = theta * tau / nt, (1 - theta) * tau / nt
    b, b0 = theta * xi / n, (1 - theta) * xi / n
    e = 1 - lam
    psi, phi, r = psi0.copy(), np.empty(n + 1), np.empty(n + 1)
    phi[0] = phi_in
    if film:
        r[0] = phi_in - e * psi[0] / (G - lam * psi[0])
    else:
        r[0] = G * phi_in / (e + lam * phi_in) - psi[0]
    for i in range(n):                                          # tau = 0: the front meets the start profile
        A = phi[i] - b0 * r[i]
        if film:
            back = e * psi[i + 1] / (G - lam * psi[i + 1])
            phi[i + 1] = (A + b * back) / (1 + b)
            r[i + 1] = phi[i + 1] - back
        else:
            A += b * psi[i + 1]
            x = _small_root(lam, e + b * G - lam * A, A * e)
            phi[i + 1], r[i + 1] = x, G * x / (e + lam * x) - psi[i + 1]
    out[0] = phi[n]
    c = b / (1 + a)
    for j in range(nt):
        A = psi[0] + a0 * r[0]                                  # inlet: phi = phi_in
        if film:
            Q = A / a + phi_in
            p = G / a + lam * Q + e
            psi[0] = 2 * G * Q / (p + np.sqrt(p * p - 4 * lam / a * G * Q))
            r[0] = phi_in - e * psi[0] / (G - lam * psi[0])
        else:
            s = G * phi_in / (e + lam * phi_in)
            psi[0] = (A + a * s) / (1 + a)
            r[0] = s - psi[0]
        for i in range(n):
            A = psi[i + 1] + a0 * r[i + 1]
            F = phi[i] - b0 * r[i]
            if film:
                K = (1 + b) / a
                Q = K * A + F
                p = K * G + lam * Q + e
                y = 2 * G * Q / (p + np.sqrt(p * p - 4 * K * lam * G * Q))
                r[i + 1] = (y - A) / a
                psi[i + 1] = y
                phi[i + 1] = F - b * r[i + 1]
            else:
                F += c * A
                x = _small_root(lam, e + c * G - lam * F, F * e)
                s = G * x / (e + lam * x)
                phi[i + 1] = x
                psi[i + 1] = (A + a * s) / (1 + a)
                r[i + 1] = s - psi[i + 1]
        out[j + 1] = phi[n]
    return psi


@nb.njit(cache=False)
def _repeat(psi, xa, ta, lam, xd, td, lamd, G, phi_purge, theta, film, tol, cap):
    """Repeat feed and purge until the profile returns; both profiles are stored from the feed end."""
    n = len(psi) - 1
    out_a, out_d = np.empty(n + 1), np.empty(n + 1)
    for k in range(cap):
        psi_a = _step(psi, 1.0, xa, ta, lam, 1.0, theta, film, out_a)
        new = _step(psi_a[::-1].copy(), phi_purge, xd, td, lamd, G, theta, film, out_d)[::-1].copy()
        d = np.abs(new - psi).max()
        psi = new
        if d < tol:
            return psi, psi_a, out_a, out_d, k + 1
    return psi, psi_a, out_a, out_d, -1


@dataclass(frozen=True)
class Bed:
    """One operating condition and rate law for the second route.

    kf multiplies k in both steps, kd in the purge step only. qs is q_s(Td)/q_s(Ta) (the book: 1); gam then stands
    for the affinity alone, so that B stays b(Td)/b(Ta). film replaces the linear driving force
    k (q* - q) by film control, k' (c - c*(q)). theta selects the scheme (see ``_step``).
    """

    xi: float
    tauc: float
    lam: float
    gam: float = 1.0
    kf: float = 1.0
    kd: float = 1.0
    qs: float = 1.0
    film: bool = False
    phi_purge: float = 0.0
    crit: float = CRIT
    theta: float = 0.5
    tol: float = 1e-10

    @property
    def B(self):
        return affinity_ratio(self.lam, self.gam)

    def cycle(self, R, n, psi=None):
        """Cyclic steady state at a given R on n intervals in position and in tau."""
        psi = np.zeros(n + 1) if psi is None else psi
        k, kd = self.kf, self.kf * self.kd
        psi_d, psi_a, out_a, out_d, count = _repeat(psi, k * self.xi, k * self.tauc, self.lam, kd * self.xi / R,
                                                    kd * self.tauc, self.gam * self.lam, self.qs * self.gam, self.phi_purge,
                                                    self.theta, self.film, self.tol, 20000)
        if count < 0:
            raise RuntimeError(f"no cyclic steady state: {self}, R = {R}")

        def mean(v):
            return float(np.trapezoid(v) / n)
        return dict(psi_d=psi_d, psi_a=psi_a, phi_end=float(out_a[-1]), leak=mean(out_a), effluent=mean(out_d),
                    mean_a=mean(psi_a), mean_d=mean(psi_d), cycles=count)

    def root(self, n, guess=None):
        """R at which phi_out(tau_c) = crit, with the cycle there. Bracketed from above: near R = B the cycle
        is nearly neutral and needs thousands of repeats."""
        state = {"psi": np.zeros(n + 1)}

        def f(log_r):
            q = self.cycle(np.exp(log_r), n, state["psi"])
            state["psi"], state["last"] = q["psi_d"], q
            return np.log(max(q["phi_end"], 1e-300) / self.crit)
        hi = np.log(1.7 * self.B if guess is None else 1.03 * guess)
        w = 0.15 if guess is None else 0.06
        if f(hi) > 0:
            while f(hi) > 0:
                hi += 2 * w
                if hi > np.log(60 * self.B):
                    raise RuntimeError(f"no purge ratio meets the criterion below 60 B: {self}")
            lo = hi - 2 * w
        else:
            lo = hi - w
            while f(lo) < 0:
                lo, hi = lo - w, lo
        x = brentq(f, lo, hi, xtol=1e-10, rtol=1e-13)
        f(x)
        return float(np.exp(x)), state["last"]

    def R(self, n=60, guess=None):
        """Purge ratio on n and 2n intervals, extrapolated with second order."""
        r1 = self.root(n, guess)[0]
        return (4 * self.root(2 * n, r1)[0] - r1) / 3


def best_length(bed, lo, hi, n=60, n_scan=7):
    """Bed length of the largest 1/(xi R), and that maximum.

    A scan over [lo, hi] must show exactly one sign change of the differences; the bounded search follows on n
    intervals and the value at the optimum is extrapolated from n and 2n.
    """
    memo = {}

    def cost(x):
        guess = memo[min(memo, key=lambda y: abs(y - x))] if memo else None
        memo[x] = replace(bed, xi=float(x)).root(n, guess)[0]
        return np.log(x * memo[x])
    grid = np.linspace(lo, hi, n_scan)
    v = np.array([cost(x) for x in grid])
    s = np.sign(np.diff(v))
    if not (s[0] < 0 < s[-1] and np.sum(np.diff(s) != 0) == 1):
        raise RuntimeError(f"no single maximum of 1/(xi R) in [{lo}, {hi}]")
    k = int(np.flatnonzero(s > 0)[0])
    m = minimize_scalar(cost, bounds=(grid[k - 1], grid[k + 1]), method="bounded", options=dict(xatol=1e-4))
    r = replace(bed, xi=float(m.x)).R(n, np.exp(m.fun) / m.x)
    return float(m.x), float(1 / (m.x * r))


# ------------------------------------------------------------------------- equilibrium limit (k to infinity)
def purge_equilibrium(xi, tauc, lam, slope_power=2):
    """R at gamma = 1 of a bed that is just full at the end of the feed step (closed form, this page).

    The feed end keeps psi_e with lam psi_e = sqrt(lam (1 - tauc/xi)) after the purge; that loading has just
    arrived there, so R tauc/xi = dpsi*/dphi = (1 - lam psi_e)^2/(1 - lam). R = 1 for beds beyond tauc/(1 - lam).
    """
    s = tauc / xi
    if s <= 1 - lam:
        return 1.0
    return (1 - np.sqrt(lam * (1 - s))) ** slope_power / (s * (1 - lam))


def removed_by_purge(V, lam, basis="b qs"):
    """Fraction of a saturated bed that a purge volume V removes: integral of the book's Eq. 8.15.

    V counts volumes that carry the bed capacity at c0. The book's xi/tau uses b qs, so xi/tau = 1/((1 - lam) V);
    ``basis="q0/c0"`` is the competing reading xi/tau = 1/V.
    """
    beta = 1 - lam                                              # beta of Eq. 8.15
    m = beta if basis == "b qs" else 1.0

    def c(v):
        return beta / (1 - beta) * (np.sqrt(1 / (m * v)) - 1)
    v1, v2 = beta ** 2 / m, 1 / m                               # xi/tau = 1/beta^2 (c = c0) and 1 (c = 0)
    top = min(V, v2)
    return min(V, v1) + (quad(c, v1, top, epsabs=1e-13, epsrel=1e-12)[0] if top > v1 else 0.0)


def optimum_equilibrium(tauc, lam, e=None):
    """Bed length, R, utilisation and 1/(xi R) at the maximum of 1/(xi R) in the equilibrium limit."""
    e = np.sqrt(1 - lam) if e is None else e
    xi = tauc * (1 + e) / (2 * e)
    return dict(xi=xi, R=(1 + e) / (2 * e), dpsi=2 * e / (1 + e), obj=4 * e ** 2 / (tauc * (1 + e) ** 2))


# ----------------------------------------------------------------------------- the digitised Figs. 11.7 and 11.8
THERMAL = ((0.8, 7.5, 0.8), (0.8, 7.5, 0.5), (0.2, 7.5, 0.5))                       # (lambda_a, tau_c, gamma)
ISOTHERMAL = ((0.8, 7.5, 1.0), (0.8, 3.75, 1.0), (0.2, 7.5, 1.0), (0.2, 15.0, 1.0))
# CHOSEN abscissae for comparisons between curves; they avoid the steep ends
SAMPLE = {(0.8, 7.5, 1.0): np.arange(10.5, 18.6, 1.0), (0.8, 3.75, 1.0): np.arange(6.5, 16.6, 1.0),
          (0.2, 7.5, 1.0): np.arange(20, 72.1, 6.5), (0.2, 15.0, 1.0): np.arange(30, 65.1, 5.0),
          (0.8, 7.5, 0.8): np.arange(11, 18.1, 1.0), (0.8, 7.5, 0.5): np.arange(11, 17.1, 1.0),
          (0.2, 7.5, 0.5): np.arange(20, 70.1, 5.0)}


class DrawnCurves:
    """Purge ratios read from Fig. 11.7, or implied by Fig. 11.8 through ordinate = va/(xi_a vd)."""

    def __init__(self, fig7, fig8, scale8=1.0, window=0.15):
        self.curve, self.window = {}, window
        for fig, table, col in ((7, fig7, "vd_over_va"), (8, fig8, "objective")):
            for key, part in table.groupby(["lambda_a", "tau_c", "gamma"]):
                part = part.sort_values("xi_a")
                self.curve[(fig, *map(float, key))] = (part.xi_a.to_numpy(float), part[col].to_numpy(float) * (scale8 if fig == 8 else 1.0))

    def ratio(self, fig, key, xi=None):
        """vd/va at the digitised points, or interpolated between them at xi (nan outside the curve)."""
        x, y = self.curve[(fig, *key)]
        if xi is not None:
            x, y = xi, np.interp(xi, x, y, left=np.nan, right=np.nan)
        return y if fig == 7 else 1 / (x * y)

    def lowest(self, fig, key, with_error=False):
        """Lowest vd/va among the digitised points; with_error: its upper end from the reading errors in the
        sidecars (0.02 in vd/va; 0.0006, or 0.01 on the upper scale, in the objective, and the xi_a error)."""
        x, y = self.curve[(fig, *key)]
        if fig == 7:
            return float(np.min(y) + (0.02 if with_error else 0.0))
        if with_error:
            x = x - (0.05 if key[0] == 0.8 else 0.3)
            y = y - (0.01 if key == (0.8, 7.5, 0.5) else 0.0006)
        return float(np.min(1 / (x * y)))

    def maximum(self, key):
        """Maximum of Fig. 11.8: parabola through the points within ``window`` (CHOSEN: 15 %) of the
        abscissa of the highest one. Returns its abscissa, its height and the highest digitised value."""
        x, y = self.curve[(8, *key)]
        x0 = x[np.flatnonzero(y == y.max())[0]]
        w = np.abs(x / x0 - 1) < self.window
        q = np.polyfit(x[w] - x0, y[w], 2)
        xm = -q[1] / (2 * q[0])
        return float(x0 + xm), float(np.polyval(q, xm)), float(y.max())

    def exponent(self, fig, key, ordinate=None):
        """Median of ln[R(gam)/R(1)]/ln B at equal xi. ordinate replaces the drawn curve by a function of R(1)."""
        x = SAMPLE[key]
        iso = self.ratio(fig, (key[0], key[1], 1.0), x)
        hot = self.ratio(fig, key, x) if ordinate is None else ordinate(iso, key)
        return float(np.nanmedian(np.log(hot / iso) / np.log(affinity_ratio(key[0], key[2]))))
