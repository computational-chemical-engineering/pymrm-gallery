"""Steric mass-action (SMA) ion exchange: the closed form of Brooks and Cramer (1992) and a column model.

Concentrations are in mM, volumes in mL. Component order: 0 salt, 1 alpha-chymotrypsinogen,
2 cytochrome-c, 3 displacer (40 kd DEAE-dextran). ``C`` is per volume of mobile phase, ``Q`` per
volume of stationary phase, ``r = Qbar_1/C_1`` the ratio of exchangeable bound salt to dissolved salt.
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import (compute_boundary_values, construct_convflux_upwind, construct_div, newton)
from pymrm.checks import find_roots
from scipy.special import expit

NAMES = ("chy", "cyt")


@dataclass(frozen=True)
class Config:
    """Printed parameters (paper, Figs. 4 and 6 captions), the one digitised input and the grid.

    The fields after ``grids`` are defects for the break table; their defaults switch them off.
    """

    nu: tuple = (4.8, 6.0, 64.0)              # characteristic charge, Fig. 4 caption
    sigma: tuple = (49.2, 53.6, 130.0)        # steric factor, Fig. 4 caption
    K: tuple = (9.22e-3, 1.06e-2, 5.45e44)    # equilibrium constant, Fig. 4 caption
    Lam: float = 567.0                        # bed capacity, mM, Fig. 4 caption
    C10: float = 75.0                         # carrier salt, mM, Fig. 6 caption
    Cd: float = 0.75                          # displacer feed, mM, Fig. 6 caption
    feed: tuple = (0.74, 0.88)                # protein feed, mM, Fig. 6 caption
    Vf: float = 0.9                           # feed volume, mL, Fig. 6 caption
    Vcol: float = np.pi / 4 * 0.5**2 * 10.0   # 100 x 5 mm ID, mL, Fig. 6 caption
    V0: float = 1.217                         # dead volume, mL, DIGITISED from Fig. 4 (V_salt_feed)
    beta: float | None = None                 # phase ratio; None: (Vcol - V0)/V0
    cfl: float = 0.5                          # CHOSEN
    grids: tuple = (100, 200, 400)            # cells
    # defects for the break table
    eq40_sigma: float = 1.0                   # route A only: factor on sigma_i/nu_i in Eq. 40
    frozen_salt: float | None = None          # salt of the frozen-salt comparison; None: C10
    col_sigma_chy: float | None = None        # column only: steric factor of alpha-chymotrypsinogen
    col_sigma_cyt: float | None = None        # column only: steric factor of cytochrome-c
    col_feed: float = 1.0                     # column only: factor on the feed volume
    whole_steps: bool = False                 # column only: feed window rounded to whole steps
    weak: float = 0.05                        # reuse case: factor on K of the weakly bound protein
    very_weak: float = 1e-5                   # reuse case: the same factor, binding close to none
    fig4_salt: float = 0.0                    # shift of the salt readings of Fig. 4, mM
    fig4_C: float = 0.0                       # shift of the protein and displacer readings of Fig. 4, mM
    fig4_front: float = 0.0                   # shift of the first protein front of Fig. 4, mL
    fig4_end: float = 0.0                     # shift of the displacer front of Fig. 4, mL
    fig6_salt: float = 0.0                    # shift of the salt readings of Fig. 6, mM
    fig6_C: float = 0.0                       # shift of the protein and displacer readings of Fig. 6, mM

    @property
    def phase_ratio(self):
        """Phase ratio beta = (1 - eps_T)/eps_T."""
        return (self.Vcol - self.V0) / self.V0 if self.beta is None else self.beta


# --- the closed form ---------------------------------------------------------------------------

# codehealth: allow params -- a root search needs its function, its range and a name for the message
def one_root(f, lo, hi, what, **kw):
    """The single root of ``f`` on ``[lo, hi]``; raises unless there is exactly one."""
    out = find_roots(f, lo, hi, **kw)
    if len(out["roots"]) != 1:
        raise ValueError(f"{what}: {len(out['roots'])} roots on [{lo:g}, {hi:g}]")
    return out["roots"][0]


def isotherm(C, salt, i, cfg):
    """Single-component SMA isotherm, Eq. 6, solved for ``Q`` at given ``C`` and salt.

    Parameters
    ----------
    C, salt : float
        Dissolved solute and salt, mM.
    i : int
        Solute: 0 alpha-chymotrypsinogen, 1 cytochrome-c, 2 displacer.
    cfg : Config

    Returns
    -------
    float
        Bound solute ``Q``, mM.
    """
    nu, sg, K = cfg.nu[i], cfg.sigma[i], cfg.K[i]
    # unknown s = ln(Qbar/salt): Q falls and Lambda - Qbar - (nu+sigma) Q changes sign once
    top = np.log(cfg.Lam / salt)

    def f(s):
        z = np.log(K * C) + nu * s                   # ln Q, Eq. 2
        return np.log1p(-np.exp(s - top)) + np.log(cfg.Lam / (nu + sg)) - z

    lo = min(top - 60.0, (np.log(cfg.Lam / (nu + sg)) - np.log(K * C)) / nu - 1.0)
    s = one_root(f, lo, top - 1e-14, "isotherm", xtol=1e-15)
    return cfg.Lam * -np.expm1(s - top) / (nu + sg)


def closed_form(cfg):
    """The isotachic train by the paper's explicit chain, Eqs. 30, 31, 33, 34 and 39 to 42 (route A).

    Returns
    -------
    dict
        ``delta``, ``Qd``, ``salt`` and ``C`` (the two protein zones), ``width`` (mL),
        ``salt_ahead`` (ahead of the train) and ``salt_feed`` (between feed and displacer fronts).
    """
    nu, sg, K = (np.array(v) for v in (cfg.nu, cfg.sigma, cfg.K))
    Qd = isotherm(cfg.Cd, cfg.C10, 2, cfg)                                 # Eq. 30
    delta = Qd / cfg.Cd                                                    # Eq. 31
    ahead = cfg.C10 + nu[2] * cfg.Cd                                       # Eq. 34
    g = (delta / K[:2])**(1 / nu[:2])
    s = delta * (1 + cfg.eq40_sigma * sg[:2] / nu[:2])
    salt = (cfg.Lam - ahead * s) / (g - s)                                 # Eq. 40
    C = (cfg.Lam - salt * g) / ((nu[:2] + sg[:2]) * delta)                 # Eq. 41
    return dict(delta=delta, Qd=Qd, salt=salt, C=C, width=cfg.Vf * np.array(cfg.feed) / C,   # Eq. 42
                salt_ahead=ahead, salt_feed=cfg.C10 + nu[:2] @ np.array(cfg.feed))           # Eq. 33


def frozen_salt(cfg, delta):
    """Crossings of the operating line with the protein isotherms at one fixed salt (Eq. 41)."""
    nu, sg, K = (np.array(v[:2]) for v in (cfg.nu, cfg.sigma, cfg.K))
    c1 = cfg.C10 if cfg.frozen_salt is None else cfg.frozen_salt
    return (cfg.Lam - c1 * (delta / K)**(1 / nu)) / ((nu + sg) * delta)


def route_b(cfg):
    """The same train from Eqs. 10, 11, 31 and 39 solved together by ``pymrm.newton`` (route B).

    Neither Eq. 40 nor Eq. 41 is used. Unknowns, each scaled to order one: the bound displacer, its
    exchangeable bound salt, and for each protein the plateau, the salt and the exchangeable bound salt.
    """
    nu, sg, lK = np.array(cfg.nu), np.array(cfg.sigma), np.log(cfg.K)
    ref = np.array([1.0, 10.0, 1.0, 100.0, 100.0, 1.0, 100.0, 100.0])

    def fun(y):
        x = y * ref
        g, J = np.zeros(8), np.zeros((8, 8))
        g[0] = (x[0] * (nu[2] + sg[2]) + x[1]) / cfg.Lam - 1               # Eq. 11, displacer zone
        J[0, 0], J[0, 1] = (nu[2] + sg[2]) / cfg.Lam, 1 / cfg.Lam
        g[1] = np.log(x[0] / cfg.Cd) - lK[2] - nu[2] * np.log(x[1] / cfg.C10)   # Eq. 10
        J[1, 0], J[1, 1] = 1 / x[0], -nu[2] / x[1]
        d = x[0] / cfg.Cd                                                  # Eq. 31
        for i in (0, 1):
            a = 2 + 3 * i
            C, c1, qb = x[a:a + 3]
            g[a] = (qb + (nu[i] + sg[i]) * d * C) / cfg.Lam - 1            # Eq. 11
            J[a, a + 2], J[a, a] = 1 / cfg.Lam, (nu[i] + sg[i]) * d / cfg.Lam
            J[a, 0] = (nu[i] + sg[i]) * C / cfg.Cd / cfg.Lam
            g[a + 1] = np.log(d) - lK[i] - nu[i] * np.log(qb / c1)         # Eq. 10
            J[a + 1, 0], J[a + 1, a + 2], J[a + 1, a + 1] = 1 / x[0], -nu[i] / qb, nu[i] / c1
            g[a + 2] = (cfg.C10 + nu[2] * cfg.Cd - nu[i] * C - c1) / 100   # Eq. 39
            J[a + 2, a], J[a + 2, a + 1] = -nu[i] / 100, -1 / 100
        return g, J * ref

    y0 = np.array([0.95 * cfg.Lam / (nu[2] + sg[2]), 0.05 * cfg.Lam] + [1.0, 100.0, 300.0] * 2) / ref
    res = newton(fun, y0, tol=1e-12, stagnation=True, bounds=(1e-12, np.inf))
    if not res.success:
        raise RuntimeError(f"route B: {res.message}")
    x = res.x * ref
    return dict(delta=x[0] / cfg.Cd, Qd=x[0], Qbar_d=x[1], C=x[[2, 5]], salt=x[[3, 6]], fun=fun, y0=y0)


def route_gaps(a, b):
    """Relative gaps between two trains, for the six quantities both routes give."""
    out = {k: abs(b[k] / a[k] - 1) for k in ("delta", "Qd")}
    for i, n in enumerate(NAMES):
        out["C_" + n] = abs(b["C"][i] / a["C"][i] - 1)
        out["salt_" + n] = abs(b["salt"][i] / a["salt"][i] - 1)
    return out


def order_numbers(cfg, delta):
    """Stability of the order alpha-chymotrypsinogen, cytochrome-c: both sides of Eq. 48, and Eq. 49."""
    (na, nb), (Ka, Kb) = cfg.nu[:2], cfg.K[:2]
    dab = np.exp((nb * np.log(Ka) - na * np.log(Kb)) / (nb - na))
    return (Ka / delta)**(1 / na), (Kb / delta)**(1 / nb), dab


def displaced(cfg, delta):
    """Whether each protein is bound strongly enough to be displaced.

    The linear slope of the isotherm (Eq. 7) at the salt ahead of the train must exceed ``delta``;
    otherwise the protein runs ahead of the train and has no zone in it. The sign of Eq. 41 is no
    substitute: for very weak binding it is positive again, with a negative salt in Eq. 40.
    """
    nu, K = np.array(cfg.nu[:2]), np.array(cfg.K[:2])
    return K * (cfg.Lam / (cfg.C10 + cfg.nu[2] * cfg.Cd))**nu > delta


# --- the column --------------------------------------------------------------------------------

class SMAColumn:
    """Local-equilibrium column with the multicomponent SMA isotherm.

    ``d(C + beta Q)/dtau + dC/dxi = 0`` on ``0 < xi < 1``, with ``tau`` the delivered volume in dead
    volumes. First-order upwind in space and explicit Euler in time on the total ``w = C + beta Q``;
    after each step the isotherm gives ``C`` back from ``w`` through one scalar equation per cell.

    Parameters
    ----------
    cfg : Config
    n : int
        Number of cells.
    """

    MAX_ITER = 60
    F_TOL = 1e-13      # residual of the salt balance, relative to the bed capacity

    def __init__(self, cfg, n):
        self.cfg, self.n, self.beta = cfg, n, cfg.phase_ratio
        sg = list(cfg.sigma)
        for i, s in enumerate((cfg.col_sigma_chy, cfg.col_sigma_cyt)):
            sg[i] = sg[i] if s is None else s
        self.nu, self.lK = np.array(cfg.nu), np.log(cfg.K)
        self.occ = self.nu + np.array(sg)
        self.x_f = np.linspace(0, 1, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # xi = 0: C = C_in, passed as an external vector (d = 1 is its coefficient); xi = 1: outflow
        self.bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        conv, conv_in, _ = construct_convflux_upwind((n, 4), self.x_f, self.x_c, self.bc, v=1.0,
                                                     shapes_d=((1, 4), None))
        div = construct_div((n, 4), self.x_f, nu=0)                        # Cartesian: constant area
        self.A, self.B = div @ conv, div @ conv_in
        self.iterations = 0

    def split(self, x, wp):
        """Bound solutes, exchangeable bound salt and bound fraction at ``x = ln(Qbar_1/C_1)``.

        The bound fraction ``K r^nu beta/(1 + K r^nu beta)`` is a logistic function of its logarithm,
        so ``K r^nu`` itself, which overflows for the displacer, is not formed.
        """
        u = expit(self.lK + self.nu * x[:, None] + np.log(self.beta))
        Q = wp * u / self.beta
        return Q, self.cfg.Lam - Q @ self.occ, u

    def equilibrate(self, w, x):
        """Dissolved concentrations from the totals ``w``, by a bracketed Newton iteration in ``x``.

        The salt balance ``Qbar_1/r + beta (Lambda - sum nu_i Q_i) = w_1`` falls monotonically with
        ``x = ln r`` wherever ``Qbar_1`` is positive, and is below ``w_1`` where it is not.
        """
        lo, hi = np.full(len(x), -30.0), np.full(len(x), 30.0)
        for it in range(1, self.MAX_ITER + 1):
            Q, qb, u = self.split(x, w[:, 1:])
            salt = qb * np.exp(-x)
            F = salt + self.beta * (self.cfg.Lam - Q @ self.nu) - w[:, 0]
            dQ = Q * (1 - u) * self.nu
            dF = -salt - (dQ @ self.occ) * np.exp(-x) - self.beta * (dQ @ self.nu)
            lo, hi = np.where(F > 0, x, lo), np.where(F < 0, x, hi)
            step = -F / dF
            done = np.abs(F) < self.F_TOL * self.cfg.Lam
            if done.all():
                break
            new = x + step
            new = np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
            x = np.where(done, x, new)
        else:
            raise RuntimeError("the per-cell isotherm solve did not converge")
        self.iterations = max(self.iterations, it)
        return np.column_stack([salt, w[:, 1:] * (1 - u)]), x

    def solve(self, V_end=None, stations=()):
        """March from a clean bed: feed, then displacer.

        Parameters
        ----------
        V_end : float, optional
            Delivered volume at the end, mL; default 0.25 dead volumes after the displacer front.
        stations : sequence of float
            Volumes (mL) at which the profile along the column is kept.

        Returns
        -------
        dict
            ``V`` (mL, middle of each step), ``out`` (outlet concentrations over each step), ``peak``
            (largest value over time in each cell), ``profiles`` and ``balance`` (relative gap of each protein).
        """
        c, n = self.cfg, self.n
        if V_end is None:
            V_end = c.Vf + c.V0 * (1.25 + self.beta * closed_form(c)["delta"])
        dt = c.cfl / n
        steps = int(np.ceil(V_end / c.V0 / dt))
        t_feed = c.Vf * c.col_feed / c.V0
        if c.whole_steps:
            t_feed = np.ceil(t_feed / dt) * dt
        c_feed = np.array([c.C10, *c.feed, 0.0])
        c_disp = np.array([c.C10, 0.0, 0.0, c.Cd])
        C = np.zeros((n, 4))
        C[:, 0] = c.C10
        w = C.copy()
        w[:, 0] += self.beta * c.Lam
        x = np.full(n, np.log(c.Lam / c.C10))
        out, peak = np.zeros((steps, 4)), C.copy()
        keep = {int(round(v / c.V0 / dt)): v for v in stations}
        profiles = {}
        for k in range(steps):
            # exact feed amount: the step that holds the switch gets a weighted inlet
            f = np.clip(t_feed / dt - k, 0.0, 1.0)
            c_in = f * c_feed + (1 - f) * c_disp
            out[k] = compute_boundary_values(C, self.x_f, self.x_c, self.bc[1], axis=0, bound_id=1)[0].ravel()
            w = w - dt * (self.A @ C.ravel() + self.B @ c_in).reshape(n, 4)
            C, x = self.equilibrate(w, x)
            peak = np.maximum(peak, C)
            if k + 1 in keep:
                profiles[keep[k + 1]] = C.copy()
        fed = c.Vf / c.V0 * np.array(c.feed)
        balance = (out[:, 1:3].sum(axis=0) * dt + w[:, 1:3].mean(axis=0)) / fed - 1
        return dict(V=(np.arange(steps) + 0.5) * dt * c.V0, out=out, peak=peak, profiles=profiles,
                    balance=balance, dV=dt * c.V0)


def read_train(res, cf):
    """The two protein zones at the outlet of a column run.

    A zone is the time during which the protein exceeds half its closed-form plateau. Its middle is
    the middle sample of that time; ``width`` is the eluted amount divided by the plateau, in mL.
    """
    q = {}
    for i, name in enumerate(NAMES):
        c = res["out"][:, i + 1]
        idx = np.flatnonzero(c > 0.5 * cf["C"][i])
        if not len(idx):
            raise ValueError(f"no {name} zone at the outlet")
        m = idx[len(idx) // 2]
        q[name] = dict(C=c[m], salt=res["out"][m, 0], V=res["V"][m], width=c.sum() * res["dV"] / cf["C"][i],
                       top=c.max() / cf["C"][i], over=(c > 1.01 * cf["C"][i]).sum() * res["dV"])
    return q


# --- studies (called by the page and, with one changed input, by the break table) ----------------

def salt_range(cfg):
    """Zone salts and frozen-salt excesses over the rounding corners of the printed parameters.

    Every isotherm parameter and the bed capacity of the Fig. 4 caption are moved by half a unit of the
    last printed digit; the carrier and the displacer feed are kept.

    Returns
    -------
    list
        Per protein ``((salt_min, salt_max), (excess_min, excess_max))``, salts in mM, excesses in %.
    """
    half = dict(nu=(0.05, 0.05, 0.5), sigma=(0.05, 0.05, 0.5), K=(5e-6, 5e-5, 5e41))
    out = []
    for i in (0, 1):
        vals, excess = [], []
        for k in range(2**7):
            s = [1 if k >> j & 1 else -1 for j in range(7)]
            c = cfg
            for m, f in enumerate(("nu", "sigma", "K")):
                v = list(getattr(cfg, f))
                v[i] += s[m] * half[f][i]
                v[2] += s[m + 3] * half[f][2]
                c = replace(c, **{f: tuple(v)})
            c = replace(c, Lam=cfg.Lam + 0.5 * s[6])
            cf = closed_form(c)
            vals.append(cf["salt"][i])
            excess.append(100 * (frozen_salt(c, cf["delta"])[i] / cf["C"][i] - 1))
        out.append(((min(vals), max(vals)), (min(excess), max(excess))))
    return out


def study_range(cfg, data=None):
    """Zone salts and frozen-salt excesses over the rounding of the printed parameters."""
    ((a, b), (e, f)), ((c, d), (g, h)) = salt_range(cfg)
    return dict(c1_low_chy=a, c1_high_chy=b, c1_low_cyt=c, c1_high_cyt=d,
                c3_low_chy=e, c3_high_chy=f, c3_low_cyt=g, c3_high_cyt=h)


def study_closed(cfg, data=None):
    """The closed form by both routes, the frozen-salt comparison and the order of the train."""
    a, b = closed_form(cfg), route_b(cfg)
    fz = frozen_salt(cfg, a["delta"])
    left, right, dab = order_numbers(cfg, a["delta"])
    return dict(c1_delta=a["delta"], c1_salt_chy=a["salt"][0], c1_salt_cyt=a["salt"][1],
                c1_salt_chy_round=round(a["salt"][0]), c1_salt_cyt_round=round(a["salt"][1]),
                c1_C_chy=a["C"][0], c1_C_cyt=a["C"][1], c2_route_gap=max(route_gaps(a, b).values()),
                c3_excess_chy=100 * (fz[0] / a["C"][0] - 1), c3_excess_cyt=100 * (fz[1] / a["C"][1] - 1),
                c3_first_crossing=fz.min(), c7_order_ratio=left / right, c7_delta_ab=dab,
                c7_reversal=a["delta"] / dab)


def study_fig4(cfg, data):
    """Levels and widths read from Fig. 4 against the closed form."""
    t = data["fig4"].set_index("name")
    v, e, cf = t["value"].copy(), t["error"], closed_form(cfg)
    v[v.index.str.startswith("salt")] += cfg.fig4_salt
    v[v.index.str.startswith("C_")] += cfg.fig4_C
    v["V_chy"] += cfg.fig4_front
    v["V_cyt_displacer"] += cfg.fig4_end
    model = dict(salt_carrier=cfg.C10, salt_ahead=cf["salt_ahead"], salt_chy=cf["salt"][0],
                 salt_cyt=cf["salt"][1], salt_behind=cfg.C10, C_chy=cf["C"][0], C_cyt=cf["C"][1],
                 C_displacer=cfg.Cd)
    score = {k: abs(v[k] - m) / e[k] for k, m in model.items()}
    w = np.array([v["V_chy_cyt"] - v["V_chy"], v["V_cyt_displacer"] - v["V_chy_cyt"]])
    ew = np.hypot(e["V_chy"], e["V_chy_cyt"])
    feed = w * cf["C"] / cfg.Vf                                            # Eq. 42 solved for the feed
    level = cfg.C10 + np.array(cfg.nu[:2]) @ feed                          # Eq. 33
    front = cfg.Vf + cfg.V0 * (1 + cfg.phase_ratio * cf["delta"])          # Eq. 19 after the feed
    v0 = v["V_salt_feed"]
    beta4 = ((v["V_cyt_displacer"] - cfg.Vf) / v0 - 1) / cf["delta"]
    return dict(fig4_model=model, fig4_score=score, c4_inside=sum(s <= 1 for s in score.values()),
                c4_worst=max(score.values()), c4_margin=min(abs(1 - s) for s in score.values()), c4_width_chy=w[0], c4_width_cyt=w[1],
                c4_width_gap_chy=(cf["width"][0] - w[0]) / ew, c4_width_gap_cyt=(cf["width"][1] - w[1]) / ew,
                c4_feed_chy=feed[0], c4_feed_cyt=feed[1], c4_feed_err_chy=ew * cf["C"][0] / cfg.Vf,
                c4_feed_err_cyt=ew * cf["C"][1] / cfg.Vf, c4_beta_col=cfg.phase_ratio, c4_level_onefeed=level, c4_level_fig6=cf["salt_feed"],
                c4_level_gap_onefeed=abs(level - v["salt_feed"]) / e["salt_feed"],
                c4_level_gap_fig6=abs(cf["salt_feed"] - v["salt_feed"]) / e["salt_feed"],
                c4_front=front, c4_front_gap=front - v["V_cyt_displacer"], c4_beta=beta4, fig4_ew=ew)


def study_fig6(cfg, data):
    """The measured fractions of Fig. 6 against the closed form."""
    t, cf = data["fig6"].copy(), closed_form(cfg)
    t["salt"] += cfg.fig6_salt
    t[["chy", "cyt", "displacer"]] += cfg.fig6_C
    mid = t.V_start + 0.05
    pick = {"salt_ahead": ("salt", 2.1, 3.2), "salt_chy": ("salt", 3.3, 3.9), "salt_cyt": ("salt", 4.0, 4.5),
            "salt_behind": ("salt", 4.6, 5.5), "C_chy": ("chy", 3.3, 3.9), "C_cyt": ("cyt", 4.0, 4.5),
            "C_displacer": ("displacer", 4.6, 5.5)}
    model = dict(salt_ahead=cf["salt_ahead"], salt_chy=cf["salt"][0], salt_cyt=cf["salt"][1],
                 salt_behind=cfg.C10, C_chy=cf["C"][0], C_cyt=cf["C"][1], C_displacer=cfg.Cd)
    out = {}
    for k, (col, a, b) in pick.items():
        q = t[col][(mid > a) & (mid < b)].dropna()
        out[k] = dict(mean=q.mean(), lo=q.min(), hi=q.max(), n=len(q), model=model[k],
                      gap=q.mean() - model[k], pct=100 * (q.mean() / model[k] - 1))
    # eluted amount (0.1 mL fractions) as a concentration in the feed volume
    feed = {k: t[k].sum() * 0.1 / cfg.Vf for k in NAMES}
    front = t.V_start[t.displacer > 0.5 * cfg.Cd].min()
    return dict(fig6=out, c5_front=front, c5_feed_chy=feed["chy"], c5_feed_cyt=feed["cyt"],
                c5_recovered_chy=100 * feed["chy"] / cfg.feed[0], c5_recovered_cyt=100 * feed["cyt"] / cfg.feed[1],
                **{f"c5_{k}": out[k]["gap" if k.startswith("salt") else "pct"] for k in out})


STATIONS = (1.5, 2.5, 3.5)     # mL, profiles kept for the figure, CHOSEN
SWEEP = (1.19, 1.208, 1.25, 1.29)   # mL, dead volumes tried beside the baseline, CHOSEN


def study_column(cfg, data=None):
    """The column on the grids of ``cfg``: middles of the zones, widths, balances and front heights."""
    cf, runs, trains, its = closed_form(cfg), {}, {}, 0
    for n in cfg.grids:
        col = SMAColumn(cfg, n)
        runs[n] = col.solve(stations=STATIONS)
        trains[n] = read_train(runs[n], cf)
        its = max(its, col.iterations)
    gap = {n: [abs(t[k]["C"] / cf["C"][i] - 1) for i, k in enumerate(NAMES)] for n, t in trains.items()}
    sgap = {n: [abs(t[k]["salt"] / cf["salt"][i] - 1) for i, k in enumerate(NAMES)] for n, t in trains.items()}
    f, g0 = cfg.grids[-1], cfg.grids[0]
    peak = [r["peak"][int(0.3 * n), 1] / cf["C"][0] for n, r in runs.items()]
    inside = [g / 1e-5 for g in gap[f]]
    return dict(c6_plateaus_inside=sum(q <= 1 for q in inside), c6_plateau_margin=min(abs(q - 1) for q in inside),
                c6_falls=sum(int(gap[f][i] < gap[g0][i]) for i in (0, 1)),
                c6_edge_top=trains[f]["cyt"]["top"], c6_edge_top_coarse=trains[g0]["cyt"]["top"],
                c6_edge_width_ratio=trains[g0]["cyt"]["over"] / trains[f]["cyt"]["over"],
                c6_peak_min=min(peak), c6_peak_rise=peak[-1] / peak[0], peaks=peak, runs=runs, trains=trains, gaps=gap, salt_gaps=sgap, iterations=its,
                c6_gap_fine=max(max(g) for n, g in gap.items() if n >= 200), c6_gap_coarse=max(gap[g0]),
                c6_gap_chy=gap[f][0], c6_gap_cyt=gap[f][1], c6_salt_gap_chy=sgap[f][0], c6_salt_gap_cyt=sgap[f][1],
                c6_width_gap=max(abs(trains[n][k]["width"] / cf["width"][i] - 1)
                                 for n in cfg.grids for i, k in enumerate(NAMES)),
                c6_balance=max(np.abs(r["balance"]).max() for r in runs.values()))


def study_step(cfg, data=None):
    """The column on 200 cells with a fifth of the time step."""
    cf = closed_form(cfg)
    t = read_train(SMAColumn(replace(cfg, cfl=0.2 * cfg.cfl), 200).solve(), cf)
    return dict(c6_gap_small_step=max(abs(t[k]["C"] / cf["C"][i] - 1) for i, k in enumerate(NAMES)))


def study_sweep(cfg, data):
    """The outlet for other dead volumes, for the phase ratio read from Fig. 4 and for the feed derived from it."""
    q = study_fig4(cfg, data)
    v0 = data["fig4"].set_index("name").loc["V_salt_feed", "value"]
    cases = [(f"dead volume {v:g} mL" + (" (other reading of the rise)" if v == 1.208 else ""), replace(cfg, V0=v))
             for v in SWEEP]
    cases += [("phase ratio from Fig. 4", replace(cfg, V0=v0, beta=q["c4_beta"])),
              ("feed derived from Fig. 4", replace(cfg, feed=(q["c4_feed_chy"], q["c4_feed_cyt"])))]
    rows, n = [], cfg.grids[-1]
    for label, c in cases:
        cf = closed_form(c)
        t = read_train(SMAColumn(c, n).solve(), cf)
        rows.append(dict(label=label, beta=c.phase_ratio, top=t["chy"]["top"],
                         gaps=[abs(t[k]["C"] / cf["C"][i] - 1) for i, k in enumerate(NAMES)],
                         salt=[abs(t[k]["salt"] / cf["salt"][i] - 1) for i, k in enumerate(NAMES)]))
    return dict(sweep=rows, c6_sweep_worst=max(max(r["gaps"] + r["salt"]) for r in rows),
                c6_sweep_top=max(r["top"] for r in rows))


REUSE = Config(nu=(4.0, 5.5, 40.0), sigma=(30.0, 45.0, 90.0), K=(0.03, 0.02, 1e30), Lam=600.0, C10=50.0,
               Cd=1.0, feed=(1.5, 1.2), Vf=1.0, V0=1.0, grids=(200,))    # made-up solutes, CHOSEN


def study_reuse(cfg, data=None, base=REUSE):
    """The closed form and the column on made-up solutes: a valid train and a protein that is not displaced.

    ``eq40_sigma`` and ``col_sigma_chy`` of ``cfg`` are passed on, so that a defect reaches this study too.
    """
    out = {}
    for tag, K0 in (("bound", base.K[0]), ("weak", cfg.weak * base.K[0])):
        c = replace(base, K=(K0, *base.K[1:]), eq40_sigma=cfg.eq40_sigma, col_sigma_chy=cfg.col_sigma_chy)
        cf = closed_form(c)
        left, right, _ = order_numbers(c, cf["delta"])
        res = SMAColumn(c, c.grids[0]).solve()
        moment = [(res["V"] @ res["out"][:, i]) / res["out"][:, i].sum() for i in (1, 2)]
        out[tag] = dict(cf=cf, displaced=displaced(c, cf["delta"]), first=left < right, res=res, mean_V=moment)
        if tag == "bound":
            t = read_train(res, cf)
            out["route_gap"] = max(route_gaps(cf, route_b(c)).values())
            out["col_gap"] = max(abs(t[k]["C"] / cf["C"][i] - 1) for i, k in enumerate(NAMES))
        else:
            # one feed volume ahead of the zone of the other protein
            front = c.V0 * (1 + c.phase_ratio * cf["delta"]) - cf["width"][1]
            o = res["out"][:, 1]
            out["ahead"] = o[res["V"] < front].sum() / o.sum()
    vw = closed_form(replace(base, K=(cfg.very_weak * base.K[0], *base.K[1:])))
    return dict(reuse=out, c8_very_weak_plateau=vw["C"][0], c8_very_weak_salt=vw["salt"][0], c8_route_gap=out["route_gap"], c8_col_gap=out["col_gap"],
                c8_weak_plateau=out["weak"]["cf"]["C"][0], c8_weak_ahead=out["ahead"])


STUDIES = {"closed": study_closed, "fig4": study_fig4, "fig6": study_fig6, "column": study_column,
           "step": study_step, "sweep": study_sweep, "range": study_range, "reuse": study_reuse}


def run(cfg, only, data):
    """Run the named studies and merge their results."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


def check_rows(cfg, mid):
    """The page's value for every row of ``data/check_values.csv``.

    ``mid`` is the 200-cell entry of ``study_column(...)["trains"]``. The last five rows are arithmetic
    at the planning widths 0.598 and 0.672 mL and guard the transcription of Eqs. 33 and 42 only.
    """
    a, b = closed_form(cfg), route_b(cfg)
    fz, g = frozen_salt(cfg, a["delta"]), route_gaps(a, b)
    feed = np.array([0.598, 0.672]) * a["C"] / cfg.Vf
    rows = dict(delta=a["delta"], Qd_star=a["Qd"], Qbar1_displacer_zone=cfg.Lam - (cfg.nu[2] + cfg.sigma[2]) * a["Qd"],
                Qmax_dex=cfg.Lam / (cfg.nu[2] + cfg.sigma[2]), dC1_feed=a["salt_feed"] - cfg.C10,
                dC1_displacer=a["salt_ahead"] - cfg.C10, delta_ab=order_numbers(cfg, a["delta"])[2],
                routeB_relgap_delta=g["delta"], routeB_relgap_Qd_star=g["Qd"],
                Cstar_chy_middle_of_zone_march=mid["chy"]["C"], C1star_chy_middle_of_zone_march=mid["chy"]["salt"],
                salt_level_feed_front_from_widths=cfg.C10 + np.array(cfg.nu[:2]) @ feed,
                salt_level_feed_front_fig6_feed=a["salt_feed"])
    for i, n in enumerate(NAMES):
        rows |= {f"C1star_{n}": a["salt"][i], f"Cstar_{n}": a["C"][i], f"Vstar_{n}": a["width"][i],
                 f"Cstar_fixedsalt_{n}": fz[i], f"ratio_fixedsalt_{n}": fz[i] / a["C"][i],
                 f"routeB_relgap_Cstar_{n}": g["C_" + n], f"routeB_relgap_C1star_{n}": g["salt_" + n],
                 f"feed_from_width_{n}": feed[i]}
    rows["beta_at_V0_1.208"] = replace(cfg, V0=1.208, beta=None).phase_ratio
    return rows
