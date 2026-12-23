"""Wakao and Smith (1962): the random-pore diffusivity, its test on 22 fluxes and its grain network.

Units of the paper: cm, s, atm, mol. A is nitrogen, B is helium, side 1 is the nitrogen side.
Everything that a defect or a competing reading can change sits in :class:`Config`; every study is a
function of one ``Config``, so that the page and its break table run the same code.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import label
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.linalg import cg

from pymrm import construct_convflux_upwind_int, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

M_N2, M_HE = 28.0134, 4.0026  # g/mol
READINGS = ("base", "alpha", "pellet D", "D_ki")


@dataclass(frozen=True)
class Config:
    """Printed inputs, choices of the page and the switches of the break table."""

    R: float = 82.0574  # cm3 atm/(mol K)
    T: float = 297.15  # K, 24 C (Table 2 footnote)
    S: float = 5.07  # cm2, end area of the pellets (Table 2 footnote)
    D0: float = 0.697  # atm cm2/s, P times D_AB of N2-He (p. 830)
    Dki: float = 0.0072  # cm2/s, micropore Knudsen diffusivity (Eq. 16, p. 830)
    alpha: float | None = None  # None: 1 + N_B/N_A of each run
    alpha_pair: float = 1 - (M_N2 / M_HE) ** 0.5  # 1 + N_B/N_A of helium-nitrogen counter-diffusion, compared with a reaction A -> B
    he_factor: float = 1.0  # multiplies the helium rates
    c1_total: float | None = None  # replaces the printed total of run C1
    d_eps_a: float = 0.185  # macroporosity of pellet D tried on its macro column
    b_runs: tuple = ("B2", "B3")  # printed rows tested for micro + series above 10 %
    aa_E: float | None = None  # Angstrom, replaces the macropore radius of pellet E
    series: float = 1.0  # multiplies the series term
    joint_faces: float = 2.0  # half grains in a joint of the enumerated route
    identity_planes: int = 2  # member of the plane family that equals the formula
    drop_in_group: bool = True  # divide the measured flux by the composition difference
    planes: tuple = (1, 3)  # plane family members that are scored
    m_noseries: float = 2.0  # power of eps_a in the formula without a series path
    m_macro_only: bool = False  # fit the power with the macropore term alone
    face: str = "mean"  # 1-D pellet: composition at a face, "mean" or "upstream"
    De: str = "local"  # 1-D pellet: "local" composition or its "mean" value
    n_1d: tuple = (20, 40, 80)
    n_mid: tuple = (160, 320)
    faces: str = "harmonic"  # joint conductance of the network and of the cubes
    lateral: float = 1.0  # multiplies the joints in y and z in every network
    lateral_test: float = 1e4  # the large factor that must return the formula
    N: int = 33  # grains per side of the network
    seeds: int = 4  # samples of the base reading
    seeds_alt: int = 2  # samples of the other readings
    readings_net: tuple = ("base", "alpha", "pellet D", "D_ki", "porosity up")
    N_cubes: int = 13  # grains per side of the resolved cubes
    seeds_cubes: tuple = (0, 1, 2, 3, 4, 5)
    seeds_corner: tuple = (0, 1, 2)
    cubes_eps_a: float | None = None  # macroporosity of the cubes of D1
    m_fem: tuple = (2, 4)
    m_fv: tuple = (1, 3, 5)
    seeds_fine: tuple = (0, 1)  # samples of D1 that also get the finest finite-volume mesh
    N_alt: int = 21  # grains per side of the network in the other readings
    other_runs: tuple = ("D2", "D3", "D4", "D5", "D6")  # runs of pellet D with an upper bound in one sample
    m_fine: tuple = (4, 6)  # elements per grain edge for the refinement in D1
    fine_dki: float = 1.6  # factor on D_ki of a better conducting powder in that refinement
    span_eps: tuple = ()  # (pellet, macroporosity) pairs that replace Table 1 in the spanning test


C0 = Config()


def mean_speed(cfg=C0):
    """Mean molecular speed of nitrogen, cm/s."""
    return 100 * np.sqrt(8 * 8.314462618 * cfg.T / (np.pi * M_N2 * 1e-3))


def knudsen(a, cfg=C0):
    """Eq. 3: Knudsen diffusivity (cm2/s) of a pore of radius ``a`` (Angstrom)."""
    return 2 * mean_speed(cfg) * np.asarray(a, dtype=float) * 1e-8 / 3


@dataclass(frozen=True)
class Runs:
    """The 22 runs of Table 2 with the pellet properties of Table 1, one array entry per run."""

    run: np.ndarray
    pellet: np.ndarray
    P: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    NA: np.ndarray
    NB: np.ndarray
    L: np.ndarray
    ea: np.ndarray
    ei: np.ndarray
    Dka: np.ndarray
    Dki: np.ndarray
    alpha: np.ndarray
    D0: float
    RT: float
    drop: bool = True

    @property
    def observed(self):
        """R T L N_A / ((y_A1 - y_A2) D0_AB), atm."""
        return self.RT * self.L * self.NA / ((self.y1 - self.y2 if self.drop else 1.0) * self.D0)

    @property
    def y_mean(self):
        """Mean composition of the two sides."""
        return (self.y1 + self.y2) / 2

    def diffusivities(self, y, P=None):
        """Eqs. 5 and 6: D_a and D_i (cm2/s) at composition ``y``."""
        g = (1 - self.alpha * y) * (self.P if P is None else P) / self.D0
        return 1 / (g + 1 / self.Dka), (self.ei / (1 - self.ea)) ** 2 / (g + 1 / self.Dki)


def make_runs(t1, t2, cfg=C0, reading="base"):
    """Runs from the two printed tables, under one reading of what the paper leaves open."""
    p = t1.set_index("pellet").loc[t2["pellet"]]
    pel = t2["pellet"].to_numpy()
    NA = t2["SNA_1e-4_mol_s"].to_numpy() * 1e-4 / cfg.S
    NB = t2["SNB_1e-4_mol_s"].to_numpy() * 1e-4 / cfg.S * cfg.he_factor
    ea, ei = p["eps_a"].to_numpy(dtype=float).copy(), p["eps_i"].to_numpy(dtype=float).copy()
    aa = p["a_a_A"].to_numpy(dtype=float).copy()
    if cfg.aa_E is not None:
        aa[pel == "E"] = cfg.aa_E
    alpha = 1 - NB / NA if cfg.alpha is None else np.full(len(pel), cfg.alpha)
    Dki = np.full(len(pel), cfg.Dki)
    if reading == "alpha":
        alpha = np.full(len(pel), 1 - 2.64)
    elif reading == "pellet D":
        ea[pel == "D"], ei[pel == "D"] = 0.19, 0.40
    elif reading == "D_ki":
        Dki = knudsen(p["a_i_A"].to_numpy(), cfg)
    elif reading == "porosity up":
        ea, ei = ea + 0.005, ei + 0.005
    elif reading != "base":
        raise ValueError(reading)
    return Runs(t2["run"].to_numpy(), pel, t2["P_atm"].to_numpy(dtype=float), 1 - t2["yHe_N2side"].to_numpy(),
                t2["yN2_Heside"].to_numpy(), NA, NB, p["L_mm"].to_numpy() / 10, ea, ei, knudsen(aa, cfg), Dki,
                alpha, cfg.D0, cfg.R * cfg.T, cfg.drop_in_group)


# --- the formula --------------------------------------------------------------------------------

def terms(r, form=7, P=None):
    """Macropore, micropore and series contributions to the group (atm), Eq. 7 or Eq. 9."""
    P = r.P if P is None else P
    dy, q, c = r.y1 - r.y2, ((1 - r.ea) / r.ei) ** 2, r.D0 / P

    def mean(s):
        """Mean of 1/(1 - alpha y + s) over the composition."""
        return np.log((1 - r.alpha * r.y2 + s) / (1 - r.alpha * r.y1 + s)) / (r.alpha * dy)

    macro, w = r.ea ** 2 * mean(c / r.Dka), 4 * r.ea * (1 - r.ea) / (1 + q)
    if form == 7:
        return macro, r.ei ** 2 * mean(c / r.Dki), w * mean(c / r.Dki * (q + r.Dki / r.Dka) / (1 + q))
    mid = 1 - r.alpha * r.y_mean
    return macro, r.ei ** 2 / (mid + c / r.Dki), w / (mid + c / r.Dki / (1 + 1 / q))


def joint(e, a, b, series=1.0):
    """The bracket of Eq. 4: e^2 D_a + (1-e)^2 D_i + 4 e (1-e) D_a D_i/(D_a + D_i)."""
    return e ** 2 * a + (1 - e) ** 2 * b + series * 4 * e * (1 - e) * a * b / (a + b)


def planes(n):
    """Composition uniform on every n-th plane of half grains: columns of n half grains, no exchange."""
    return lambda e, a, b: sum(comb(n, k) * e ** k * (1 - e) ** (n - k) * n / (k / a + (n - k) / b)
                               for k in range(n + 1))


def bruggeman(e, a, b):
    """Three-dimensional effective-medium (Bruggeman) mixing rule for spheres."""
    B = (3 * e - 1) * a + (2 - 3 * e) * b
    return (B + np.sqrt(B * B + 8 * a * b)) / 4


def group(r, F, order=8):
    """The group (atm) for a mixing rule ``F(eps_a, D_a, D_i)``: its Gauss mean over the composition."""
    x, w = np.polynomial.legendre.leggauss(order)
    return sum(wi / 2 * F(r.ea, *r.diffusivities(r.y_mean + (r.y1 - r.y2) / 2 * xi)) for xi, wi in zip(x, w)) * r.P / r.D0


def rms(x, axis=None):
    """Root mean square."""
    return np.sqrt(np.mean(np.square(x), axis=axis))


def scanned_min(f, lo, hi):
    """Bounded minimum of ``f``: a scan first, which must show one sign change of the differences."""
    x = np.linspace(lo, hi, 41)
    s = np.sign(np.diff([f(v) for v in x]))
    if not (s[0] < 0 < s[-1] and np.count_nonzero(np.diff(s)) == 1):
        raise RuntimeError("the scan does not show one interior minimum")
    i = int(np.flatnonzero(np.diff(s))[0]) + 1
    q = minimize_scalar(f, bounds=(x[i - 1], x[i + 1]), method="bounded", options={"xatol": 1e-9})
    return float(q.x), float(q.fun)


def best_exponent(r, mask=slice(None), cfg=C0):
    """Power of the macroporosity in the macropore term with the smallest rms, and that rms."""
    mac, mic, ser = terms(r)
    rest = 0.0 if cfg.m_macro_only else mic + cfg.series * ser
    return scanned_min(lambda m: rms(np.log((mac * r.ea ** (m - 2) + rest) / r.observed)[mask]), 0.8, 2.8)


def one_root(f, lo, hi):
    """The single root of ``f`` on [lo, hi]; raises for none or several."""
    q = find_roots(f, lo, hi, n_scan=111)
    if len(q["roots"]) != 1 or q["failed"]:
        raise RuntimeError(f"{len(q['roots'])} roots: {q['message']}")
    return float(q["roots"][0])


def one(r, name):
    """The run ``name`` as a Runs object with scalar entries."""
    i = list(r.run).index(name)
    return replace(r, **{k: v[i] for k, v in vars(r).items() if isinstance(v, np.ndarray)})


def cross_ten_percent(q, lo=1.0, hi=12.0):
    """Pressure (atm) at which micro + series are 10 % of the total, compositions of run ``q`` kept."""
    return one_root(lambda P: 1 - terms(q, P=P)[0] / sum(terms(q, P=P)) - 0.10, lo, hi)


def cross_series_ten_percent(q, lo=1.0, hi=12.0):
    """Pressure (atm) at which the series path alone is 10 % of the total, compositions of run ``q`` kept."""
    share = lambda P: terms(q, P=P)[2] / sum(terms(q, P=P))  # noqa: E731
    if max(share(P) for P in np.linspace(lo, hi, 111)) < 0.10:
        return float("nan")  # the share stays below 10 % on the whole range: no crossing
    return one_root(lambda P: share(P) - 0.10, lo, hi)


def cross_macro_series(q, lo=1.0, hi=12.0):
    """Pressure (atm) at which the macropore and series contributions are equal."""
    return one_root(lambda P: terms(q, P=P)[0] - terms(q, P=P)[2], lo, hi)


# --- studies on the tables (R1 to R4, R7) -------------------------------------------------------

def half_units(column):
    """Half a unit in the last printed place of a column read as strings."""
    return np.array([0.5 * 10.0 ** -len(s.split(".")[1]) for s in column])


def study_data(cfg, t):
    """R1 and R2: the measured group, the flux ratio and the printed predictions."""
    r, t2 = make_runs(t["t1"], t["t2"], cfg), t["t2"]
    ratio, n = r.NB / r.NA, len(t2)
    se = ratio.std(ddof=1) / np.sqrt(n)
    mac = terms(r, 9)[0] / t2["macro"].to_numpy()
    isD = r.pellet == "D"
    tried = terms(replace(r, ea=np.where(isD, cfg.d_eps_a, r.ea)), 9)[0] / t2["macro"].to_numpy()
    total = t2["calc"].to_numpy(dtype=float).copy()
    if cfg.c1_total is not None:
        total[list(r.run).index("C1")] = cfg.c1_total
    gap = np.abs(t2["macro"] + t2["micro"] + t2["series"] - total).to_numpy()
    allow = sum(half_units(t["t2s"][c]) for c in ("macro", "micro", "series", "calc"))
    share = ((t2["micro"] + t2["series"]) / t2["calc"]).to_numpy()
    h = {c: half_units(t["t2s"][c]) for c in ("micro", "series", "calc")}
    low = (t2["micro"] - h["micro"] + t2["series"] - h["series"]) / (t2["calc"] + h["calc"])
    pick = [list(r.run).index(k) for k in cfg.b_runs]
    col = {}
    for e1, e2 in ((0.18, 0.39), (0.18, 0.40), (0.19, 0.39), (0.19, 0.40)):
        q = terms(replace(r, ea=np.where(isD, e1, r.ea), ei=np.where(isD, e2, r.ei)), 9)
        col[e1, e2] = [np.exp(np.log(a[isD] / t2[c].to_numpy()[isD]).mean())
                       for a, c in zip(q + (sum(q),), ("macro", "micro", "series", "calc"))]
    nine, seven = sum(terms(r, 9)), sum(terms(r))
    return {
        "c1_obs_worst": np.abs(r.observed / t2["obs"].to_numpy() - 1).max(),
        "c18_ratio_mean": ratio.mean(), "ratio_se": se, "c18_upper": ratio.mean() + 2 * se,
        "ratio_below": int(np.sum(ratio < np.sqrt(M_N2 / M_HE))),
        "ratio_below_margin": np.abs(ratio / np.sqrt(M_N2 / M_HE) - 1).min(),
        "c2_macro_rms": rms(np.log(mac)[~isD]), "c2_macro_worst": np.abs(np.log(mac))[~isD].max(),
        "c3_macro_max": tried[isD].max(), "c4_rows": " ".join(r.run[gap > allow]),
        "c4_margin": np.abs(gap / allow - 1).min(), "c4_ratio": gap / allow, "pellet_D": col,
        "c8_share_low": low.to_numpy()[pick].min(), "printed_share": share,
        "eq9_gap": np.abs(nine / seven - 1).max(), "span": r.observed.max() / r.observed.min(),
        "c1_eq9": [q[list(r.run).index("C1")] for q in terms(r, 9)],
        "knudsen_share_min": (1 / (1 + r.Dki * (1 - r.alpha * r.y_mean) * r.P / r.D0)).min(),
        "b2_ratio": ratio[list(r.run).index("B2")],
    }


def variants(cfg):
    """The mixing rules that are scored."""
    a, b = cfg.planes
    return {
        "ws": lambda e, x, y: joint(e, x, y, cfg.series),
        "noseries": lambda e, x, y: e ** cfg.m_noseries * x + (1 - e) ** 2 * y,
        "planes1": planes(a), "planes3": planes(b), "macro": lambda e, x, y: e ** 2 * x, "emt": bruggeman,
    }


def rounding_range(r, F, pellet_groups):
    """Smallest and largest rms ln when Table 1, D_ki and D0_AB move by 0 or half a unit.

    Every combination of minus half a unit, zero and plus half a unit is taken, per pellet for eps_a,
    eps_i, a_a and L, and for D_ki and D0_AB together for all pellets.
    """
    half_aa = np.select([r.pellet == "A", np.isin(r.pellet, ["B", "C"])], [500.0, 50.0], 5.0)
    s = np.array(list(product((-1, 0, 1), repeat=4)))[:, :, None]
    lo, hi = [], []
    for i, j in product((-1, 0, 1), repeat=2):
        q = replace(r, ea=r.ea + 0.005 * s[:, 0], ei=r.ei + 0.005 * s[:, 1], Dka=r.Dka + knudsen(half_aa) * s[:, 2],
                    L=r.L + 0.005 * s[:, 3], Dki=r.Dki + 5e-5 * i, D0=r.D0 + 5e-4 * j)
        z = np.log(group(q, F) / q.observed) ** 2
        z = np.array([z[:, k].sum(1) for k in pellet_groups])
        lo.append(z.min(1).sum())
        hi.append(z.max(1).sum())
    return np.sqrt(min(lo) / len(r.run)), np.sqrt(max(hi) / len(r.run))


def study_score(cfg, t):
    """R3: scores of the mixing rules on the 22 fluxes, over readings and rounding."""
    out, V = {}, variants(cfg)
    R = {k: make_runs(t["t1"], t["t2"], cfg, k) for k in READINGS}
    r = R["base"]
    groups = [r.pellet == p for p in "ABCDE"]
    table = {(k, m): rms(np.log(group(q, F) / q.observed)) for k, q in R.items() for m, F in V.items()}
    ln = {m: np.log(group(r, F) / r.observed) for m, F in V.items()}
    for m in V:
        out[f"rms_{m}"] = table["base", m]
    for m in ("ws", "noseries", "planes1", "planes3"):
        lo, hi = rounding_range(r, V[m], groups)
        z = [table[k, m] for k in READINGS]
        out[f"range_{m}"] = (min(z + [lo]), max(z + [hi]))
    ws = np.exp(ln["ws"])
    out.update(table=table, ln=ln, ws_min=ws.min(), ws_max=ws.max(), c5_ws_max=out["range_ws"][1],
               c5_noseries_min=out["range_noseries"][0], c7_planes1_min=out["range_planes1"][0],
               c7_planes3_min=out["range_planes3"][0], c5_ws_min=out["range_ws"][0])
    for p, g in zip("ABCDE", groups):
        out[f"mean_ws_{p}"] = np.exp(ln["ws"][g].mean())
        out[f"mean_noseries_{p}"] = np.exp(ln["noseries"][g].mean())
    return out


def study_power(cfg, t):
    """R3: the best power of the macroporosity, over readings, rounding corners and pellets left out."""
    R = {k: make_runs(t["t1"], t["t2"], cfg, k) for k in READINGS}
    r, out = R["base"], {}
    groups = [r.pellet == p for p in "ABCDE"]
    out["best_m"], out["best_m_rms"] = best_exponent(r, cfg=cfg)
    m = [out["best_m"]] + [best_exponent(R[k], cfg=cfg)[0] for k in READINGS[1:]]
    out["m_readings"] = dict(zip(READINGS, m))
    out["m_without"] = {p: best_exponent(r, ~g, cfg)[0] for p, g in zip("ABCDE", groups)}
    corner = [best_exponent(replace(r, ea=r.ea + 0.005 * sum(s * g for s, g in zip(c, groups))), cfg=cfg)[0]
              for c in product((-1, 1), repeat=5)]
    out["m_corners"] = (min(corner), max(corner))
    m += list(out["m_without"].values()) + corner
    out["c6_min"], out["c6_max"], out["c6_n"] = min(m), max(m), len(m)
    return out


def micro_power(r, cfg):
    """Power of eps_i/(1 - eps_a) in D_i with the smallest rms without a series path, and that rms."""
    a, b, _ = terms(r)
    x = r.ei / (1 - r.ea)
    return scanned_min(lambda q: rms(np.log((a * r.ea ** (cfg.m_noseries - 2) + b * x ** (q - 2)) / r.observed)), 0.8, 2.8)


def free_fit(r, model, x0):
    """Smallest rms of ``model(terms, x0)`` when the micropore diffusivity is fitted with it.

    ``model(runs_terms, x)`` returns the group; the second unknown is the logarithm of the factor on D_ki.
    Returns (x, factor, rms).
    """
    def f(z):
        q = replace(r, Dki=np.exp(z[1]) * r.Dki)
        return rms(np.log(model(q, z[0]) / r.observed))
    o = minimize(f, (x0, 0.2), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=8000))
    if not o.success:
        raise RuntimeError(o.message)
    return float(o.x[0]), float(np.exp(o.x[1])), float(o.fun)


def study_series(cfg, t):
    """R3: the size of the series term, and what replaces it when it is left out."""
    R = {k: make_runs(t["t1"], t["t2"], cfg, k) for k in READINGS}
    r, out = R["base"], {}
    for key, k in (("", "base"), ("_D", "pellet D")):
        a, b, c = terms(R[k])
        out[f"mult{key}"], out[f"mult{key}_rms"] = scanned_min(
            lambda s: rms(np.log((a + b + s * cfg.series * c) / R[k].observed)), -0.9, 3.0)
        out[f"half{key}"] = rms(np.log((a + b + 0.5 * cfg.series * c) / R[k].observed))
        out[f"double{key}"] = rms(np.log((a + b + 2 * cfg.series * c) / R[k].observed))
    a, b, c = terms(r)
    out["noseries_fit_m"], out["noseries_fit_rms"] = scanned_min(
        lambda m: rms(np.log((a * r.ea ** (m - 2) + b) / r.observed)), 0.8, 2.8)
    k, out["noseries_Dki_rms"] = scanned_min(
        lambda u: rms(np.log(sum(terms(replace(r, Dki=np.exp(u) * r.Dki))[:2]) / r.observed)), -1.0, 1.5)
    out["noseries_Dki_factor"] = np.exp(k)
    out["noseries_micropower"], out["noseries_micropower_rms"] = micro_power(r, cfg)

    def powered(series):
        def model(q, m):
            a_, b_, c_ = terms(q)
            return a_ * q.ea ** (m - 2) + b_ + series * c_
        return model

    out["noseries_Dki_m"], out["noseries_Dki_m_factor"], out["noseries_Dki_m_rms"] = free_fit(r, powered(0.0), 2.0)
    out["series_Dki_m"], out["series_Dki_m_factor"], out["series_Dki_m_rms"] = free_fit(r, powered(cfg.series), 2.0)

    def weighted(q, s):
        a_, b_, c_ = terms(q)
        return a_ + b_ + s * cfg.series * c_

    out["mult_free"], out["mult_free_Dki"], out["mult_free_rms"] = free_fit(r, weighted, 0.5)
    return out


def study_routes(cfg, t):
    """Validation: Eq. 7 against the joints enumerated one by one, and the identity F_2 = F."""
    r, out = make_runs(t["t1"], t["t2"], cfg), {}
    joints = group(r, lambda e, x, y: sum(p * q * cfg.joint_faces / (1 / d1 + 1 / d2) for p, d1 in ((e, x), (1 - e, y))
                                          for q, d2 in ((e, x), (1 - e, y))), 20)
    out["closed_gap"] = np.abs(sum(terms(r)) / joints - 1).max()
    out["planes2_gap"] = np.abs(group(r, planes(cfg.identity_planes)) / group(r, joint) - 1).max()
    return out


def study_ten_percent(cfg, t):
    """R4: shares of the three paths, and the pressure where micro + series are 10 % in pellet B."""
    r = make_runs(t["t1"], t["t2"], cfg)
    b, tm = one(r, "B2"), terms(r)
    c = [cross_ten_percent(replace(b, ea=b.ea + 0.005 * i, ei=b.ei + 0.005 * j)) for i, j in product((-1, 1), repeat=2)]
    return {"c9_P": cross_ten_percent(b), "c9s_P": cross_series_ten_percent(b), "c9_low": min(c), "c9_high": max(c), "shares": np.array(tm) / sum(tm)}


def study_macro_series(cfg, t):
    """R4: the pressure where the macropore and series contributions of pellet E are equal."""
    r = make_runs(t["t1"], t["t2"], cfg)
    e = one(r, "E2")
    c = [cross_macro_series(replace(e, ea=e.ea + 0.005 * i, ei=e.ei + 0.005 * j, Dka=e.Dka + knudsen(5.0) * k))
         for i, j, k in product((-1, 1), repeat=3)]
    runs = [cross_macro_series(one(r, k)) for k in ("E1", "E2", "E3", "E4", "E5")]
    return {"c10_P": cross_macro_series(e), "c10_low": min(c), "c10_high": max(c), "c10_runs": (min(runs), max(runs))}


def study_reuse(cfg, t):
    """Reuse: D_e of Eq. 18 over ``joint`` in the 22 runs; ``joint`` at the alpha of helium-nitrogen over its value at alpha = 0."""
    r = make_runs(t["t1"], t["t2"], cfg)
    F = joint(r.ea, *r.diffusivities(r.y_mean))
    De = sum(terms(r)) / r.P * r.D0 * r.alpha * (r.y1 - r.y2) / np.log((1 - r.alpha * r.y2) / (1 - r.alpha * r.y1))
    ratio = []
    for p in "ABCDE":
        q = one(r, next(k for k in r.run if k[0] == p))
        for P in np.linspace(1.0, 12.0, 12):
            f = lambda al: joint(q.ea, *replace(q, alpha=al, P=P).diffusivities(0.5, P))  # noqa: E731
            ratio.append(f(cfg.alpha_pair) / f(0.0))
    return {"reuse_de_min": (De / F).min(), "reuse_de_max": (De / F).max(), "reuse_pair_min": min(ratio), "reuse_pair_max": max(ratio)}


def study_bulk(cfg, t):
    """R7: D_e/D_AB when no pore has a Knudsen resistance, and the tortuosity it implies."""
    p, out = t["t1"], {}
    for _, q in p.iterrows():
        F = joint(q.eps_a, 1.0, (q.eps_i / (1 - q.eps_a)) ** 2, cfg.series)
        out[f"bulk_{q.pellet}"], out[f"tau_{q.pellet}"] = F, q.eps_t / F
    return out


# --- the pellet profile with pymrm (R5) ---------------------------------------------------------

class Pellet:
    """Steady counter-diffusion through one pellet: d/dx[F(y) dy/dx] = 0, y(0) = y_A1, y(1) = y_A2.

    ``F`` is the bracket of Eq. 4 at the local composition; ``x`` is scaled with the thickness.
    """

    def __init__(self, q, n, cfg=C0):
        self.q, self.n, self.cfg = q, n, cfg
        self.x_f = np.linspace(0, 1, n + 1)
        self.x_c = (self.x_f[1:] + self.x_f[:-1]) / 2
        shape = (n, 1)
        bc = ({"a": 0, "b": 1, "d": q.y1}, {"a": 0, "b": 1, "d": q.y2})  # y = y_A1 at x = 0, y = y_A2 at x = 1
        self.grad, self.grad_bc = construct_grad(shape, self.x_f, self.x_c, bc)
        self.div = construct_div(shape, self.x_f, nu=0)  # Cartesian
        # composition at the faces: end values at the ends, the mean of the two cells (or the upstream cell) inside
        left = construct_convflux_upwind_int(shape, 1.0)  # value of the cell to the left of each inner face
        right = -construct_convflux_upwind_int(shape, -1.0)
        self.avg = 0.5 * (left + right) if cfg.face == "mean" else left
        self.avg_bc = np.zeros(n + 1)
        self.avg_bc[0], self.avg_bc[-1] = q.y1, q.y2

    def F(self, y):
        """The bracket of Eq. 4 and its derivative at composition ``y``."""
        q = self.q
        if self.cfg.De == "mean":
            y = np.full_like(y, q.y_mean)
        a, b = q.diffusivities(y)
        s = q.alpha * q.P / q.D0
        da, db = s * a ** 2, s * b ** 2 * ((1 - q.ea) / q.ei) ** 2
        dF = q.ea ** 2 * da + (1 - q.ea) ** 2 * db + 4 * q.ea * (1 - q.ea) * (da * b ** 2 + db * a ** 2) / (a + b) ** 2
        return joint(q.ea, a, b), dF * (self.cfg.De == "local")

    def flux(self, y):
        """Flux at the faces, -F dy/dx, and its Jacobian."""
        F, dF = self.F(self.avg @ y + self.avg_bc)
        g = self.grad @ y + self.grad_bc.toarray().ravel()
        return -F * g, -(sp.diags_array(F, format="csc") @ self.grad + sp.diags_array(dF * g, format="csc") @ self.avg)

    def residual(self, y):
        """Balance of every cell and its exact Jacobian."""
        N, J = self.flux(y.ravel())
        return self.div @ N, self.div @ J

    def solve(self):
        """Solve; sets ``y`` and returns the group (atm) from the flux at the nitrogen face."""
        q = self.q
        s = newton(self.residual, q.y1 + (q.y2 - q.y1) * self.x_c, tol=1e-10, stagnation=True)
        if not s.success:
            raise RuntimeError(s.message)
        self.y = s.x
        return float(self.flux(self.y)[0][0] * q.P / q.D0 / (q.y1 - q.y2))

    def y_mid(self):
        """Composition at x = 1/2, a face for even n."""
        return float((self.y[self.n // 2 - 1] + self.y[self.n // 2]) / 2)


def departure(q):
    """Largest departure of y_A from the straight line, and its place, from the integral of Eq. 4.

    The flux is constant, so x(y) is the integral of F from y to y_A1 over the whole integral, and
    the departure is largest where F(y) equals its mean.
    """
    whole = sum(terms(q))
    f = lambda y: joint(q.ea, *q.diffusivities(y)) * q.P / q.D0 - whole
    y = one_root(f, q.y2, q.y1)
    x = sum(terms(replace(q, y2=y))) * (q.y1 - y) / (whole * (q.y1 - q.y2))
    return abs(y - (q.y1 + (q.y2 - q.y1) * x)), x


def study_pellet(cfg, t):
    """R5: the profile of runs A4 and D1 against Eq. 7, on three grids."""
    r, out = make_runs(t["t1"], t["t2"], cfg), {}
    for name in ("A4", "D1"):
        q = one(r, name)
        s = observed_orders(lambda n: Pellet(q, n, cfg).solve(), cfg.n_1d)
        v, exact = np.array([s["values"][n] for n in cfg.n_1d] if isinstance(s["values"], dict) else s["values"]), sum(terms(q))
        err = np.abs(v / exact - 1)
        out[f"err_{name}"] = err
        out[f"orders_{name}"] = np.log2(err[:-1] / err[1:])
        out[f"self_{name}"] = float(s["orders"][-1])
        out[f"limit_gap_{name}"] = abs(float(s["extrapolated"]) / exact - 1)
        mid = []
        for n in cfg.n_mid:
            p = Pellet(q, n, cfg)
            p.solve()
            mid.append(p.y_mid())
        out[f"y_mid_{name}"] = (4 * mid[1] - mid[0]) / 3
        out[f"departure_{name}"], out[f"departure_x_{name}"] = departure(q)
        out[f"profile_{name}"] = (p.x_c, p.y)
        out[f"departure_grid_{name}"] = np.abs(p.y - (q.y1 + (q.y2 - q.y1) * p.x_c)).max()
    out["limit_gap"] = max(out["limit_gap_A4"], out["limit_gap_D1"])
    out.update(c11_order_min=out["orders_A4"].min(), c11_order_max=out["orders_A4"].max(), c11_gap=out["err_A4"][-1])
    return out


# --- random grains in three dimensions (R6, R8) -------------------------------------------------

def grains(n, eps, seed):
    """Boolean (n, n, n) array with round(eps n^3) macropore grains at random places."""
    mask = np.zeros(n ** 3, dtype=bool)
    mask[np.random.default_rng(seed).permutation(n ** 3)[:int(round(eps * n ** 3))]] = True
    return mask.reshape(n, n, n)


def refine(D, m, cut):
    """Repeat every grain ``m`` times per axis and cut ``cut`` cells off both ends of axis 0."""
    for ax in range(3):
        D = np.repeat(D, m, axis=ax)
    return D[cut:D.shape[0] - cut] if cut else D


class Box:
    """pymrm operators for div(D grad u) = 0 on unit cells, u = 1 and 0 on the first and last plane of cells."""

    def __init__(self, shape):
        self.shape, wall = shape, {"a": 1, "b": 0, "d": 0}  # du/dn = 0
        idx = np.arange(np.prod(shape)).reshape(shape)
        self.free, first = idx[1:-1].ravel(), idx[0].ravel()
        self.ops = []
        for ax in range(3):
            x_f = np.arange(shape[ax] + 1.0)
            grad = construct_grad(shape, x_f, bc=(wall, wall), axis=ax)[0]
            div = construct_div(shape, x_f, nu=0, axis=ax)  # Cartesian
            g0 = np.asarray(grad[:, first].sum(axis=1)).ravel()  # gradient of u = 1 on the first plane, 0 elsewhere
            self.ops.append((grad[:, self.free], div[self.free], g0))

    def faces(self, D, ax, mean):
        """Conductivity of the faces normal to axis ``ax``; the outer faces carry no flux."""
        D = np.moveaxis(D, ax, 0)
        a, b = D[:-1], D[1:]
        inner = 2 * a * b / (a + b) if mean == "harmonic" else (a + b) / 2
        return np.moveaxis(np.concatenate([D[:1], inner, D[-1:]]), 0, ax).ravel()

    def conductivity(self, D, lateral=1.0, mean="harmonic", field=False, rtol=1e-9):  # codehealth: allow params -- the relative residual differs between network and cubes
        """Flux times (planes - 1) per unit area and unit drop, from the dissipation of the solution."""
        K = [self.faces(D, ax, mean) * (lateral if ax else 1.0) for ax in range(3)]
        A = b = 0
        for k, (grad, div, g0) in zip(K, self.ops):
            A = A - div @ (sp.diags_array(k, format="csc") @ grad)
            b = b + div @ (k * g0)
        u = solve_spd(A, b, rtol)
        flux = sum((k * (grad @ u + g0) ** 2).sum() for k, (grad, _, g0) in zip(K, self.ops))
        k = float(flux / (self.shape[1] * self.shape[2]) * (self.shape[0] - 1))
        if not field:
            return k
        full = np.zeros(self.shape)
        full[0], full[1:-1] = 1.0, u.reshape(full[1:-1].shape)
        return k, full


def solve_spd(A, b, rtol=1e-9):
    """Conjugate gradients with diagonal scaling to a relative residual of ``rtol``."""
    x, info = cg(A, b, rtol=rtol, atol=0.0, M=sp.diags_array(1 / A.diagonal(), format="csc"), maxiter=50000)
    if info:
        raise RuntimeError(f"conjugate gradients stopped with info = {info}")
    return x


@lru_cache(maxsize=4)
def box(shape):
    """The operators of one grid, assembled once."""
    return Box(shape)


@lru_cache(maxsize=None)
def network(n, eps, seed, ratio, lateral=1.0, mean="harmonic"):  # codehealth: allow params -- one sample of the cache key
    """Network conductivity over D_a: one cell per grain, D_a = 1 and D_i = ``ratio``."""
    return box((n, n, n)).conductivity(np.where(grains(n, eps, seed), 1.0, ratio), lateral, mean)


def joint_mean(n, eps, seed, ratio):
    """Mean of the joint conductances along x: the network with uniform planes, over D_a."""
    D = np.where(grains(n, eps, seed), 1.0, ratio)
    return float((2 * D[:-1] * D[1:] / (D[:-1] + D[1:])).mean())


@lru_cache(maxsize=None)
def cubes_fv(n, eps, seed, ratio, m, mean="harmonic"):  # codehealth: allow params -- one sample of the cache key
    """Resolved cubes by finite volumes, ``m`` (odd) cells per grain edge: a lower bound with harmonic faces."""
    D = refine(np.where(grains(n, eps, seed), 1.0, ratio), m, (m - 1) // 2)
    return box(D.shape).conductivity(D, 1.0, mean, rtol=1e-6)


@lru_cache(maxsize=None)
def cubes_fem(n, eps, seed, ratio, m):  # codehealth: allow params -- one sample of the cache key
    """Resolved cubes by trilinear finite elements, ``m`` (even) per grain edge: an upper bound."""
    D = refine(np.where(grains(n, eps, seed), 1.0, ratio), m, m // 2)
    k1, m1 = np.array([[1.0, -1.0], [-1.0, 1.0]]), np.array([[2.0, 1.0], [1.0, 2.0]]) / 6
    Ke = sum(np.kron(np.kron(p, q), s) for p, q, s in ((k1, m1, m1), (m1, k1, m1), (m1, m1, k1)))
    shape = tuple(s + 1 for s in D.shape)
    nodes = np.arange(np.prod(shape)).reshape(shape)
    # one diagonal of the matrix per neighbour offset: node p of an element is coupled to node q
    corner, bands = list(product((0, 1), repeat=3)), {}
    for (i, p), (j, q) in product(enumerate(corner), repeat=2):
        band = bands.setdefault(int(nodes[q] - nodes[p]), np.zeros(shape))
        band[tuple(slice(c, n_c + c) for c, n_c in zip(p, D.shape))] += Ke[i, j] * D
    A = sp.diags_array([v.ravel()[max(-k, 0):nodes.size - max(k, 0)] for k, v in bands.items()], offsets=list(bands),
                       shape=(nodes.size,) * 2, format="csc")
    u, free = np.zeros(nodes.size), nodes[1:-1].ravel()
    u[nodes[0].ravel()] = 1.0
    Af = A[:, free]
    u[free] = solve_spd(Af[free], -(Af.T @ u), 1e-6)
    return float(u @ (A @ u) / (D.shape[1] * D.shape[2]) * D.shape[0])


def ratio_of(r):
    """D_i/D_a of every run at its mean composition."""
    a, b = r.diffusivities(r.y_mean)
    return b / a


def spans(mask):
    """True when macropore grains that share faces connect the two end planes."""
    q = label(mask)[0]
    return bool(np.intersect1d(q[0][q[0] > 0], q[-1][q[-1] > 0]).size)


def study_network(cfg, t):
    """R6: the grain network for the 22 runs, over the readings."""
    out, rows = {}, {}
    for reading in cfg.readings_net:
        r = make_runs(t["t1"], t["t2"], cfg, reading)
        rat, F, ln = ratio_of(r), sum(terms(r)), []
        w = joint(r.ea, 1.0, rat)
        n_s, N = (cfg.seeds, cfg.N) if reading == "base" else (cfg.seeds_alt, min(cfg.N, cfg.N_alt))
        k = np.array([[network(N, e, s, q, cfg.lateral, cfg.faces) for s in range(n_s)] for e, q in zip(r.ea, rat)])
        ub = np.array([[joint_mean(N, e, s, q) for s in range(n_s)] for e, q in zip(r.ea, rat)])
        ln = np.log(k.mean(1) / w * F / r.observed)
        rows[reading] = dict(rms=rms(ln), ratio=k.mean(1) / w, margin=(1 - k / ub).min(), over_obs=np.exp(ln),
                             sd=k.std(axis=1) / k.mean(1), n=k.size, worse=int(np.sum(np.abs(ln) > np.abs(np.log(F / r.observed)))),
                             worse_margin=np.abs(np.abs(ln) - np.abs(np.log(F / r.observed))).min())
    b = rows["base"]
    r = make_runs(t["t1"], t["t2"], cfg)
    emt = group(r, bruggeman) / sum(terms(r)) / (bruggeman(r.ea, 1.0, ratio_of(r)) / joint(r.ea, 1.0, ratio_of(r)))
    out.update(net=rows, net_rms=b["rms"], c13_rms_min=min(v["rms"] for v in rows.values()),
               c13_ratio_max=max(v["ratio"].max() for v in rows.values()), net_ratio_min=b["ratio"].min(),
               net_ratio_max=b["ratio"].max(), net_worse=b["worse"], net_worse_margin=b["worse_margin"], c12_margin=min(v["margin"] for v in rows.values()),
               net_solves=sum(v["n"] for v in rows.values()), mean_y_error=np.abs(emt - 1).max())
    return out


def study_lateral(cfg, t, factors=(0.0, 0.1, 1.0, 10.0, 100.0)):
    """R6: run D1 on 21 grains per side with the joints in y and z multiplied by a factor."""
    q = one(make_runs(t["t1"], t["t2"], cfg), "D1")
    rat, e = float(ratio_of(q)), float(q.ea)
    up, k = joint_mean(21, e, 0, rat), {}
    for lam in (*factors, cfg.lateral_test):
        k[lam] = network(21, e, 0, rat, lam)
    D = np.where(grains(21, e, 0), 1.0, rat)
    planes_ = 1 / np.mean(1 / (2 * D[:-1] * D[1:] / (D[:-1] + D[1:])).mean(axis=(1, 2)))
    return {"lateral": k, "lateral_planes": float(planes_), "lateral_planes_gap": float(planes_ / k[cfg.lateral_test] - 1), "lateral_mean": up, "lateral_formula": joint(e, 1.0, rat),
            "lateral_series": 1 / (e + (1 - e) / rat), "c14_gap": abs(k[cfg.lateral_test] / up - 1),
            "lateral_zero": k.get(0.0)}


def study_span(cfg, t):
    """R6: does a path of macropore grains cross the sample?"""
    hit = {}
    for _, q in t["t1"].iterrows():
        e = dict(cfg.span_eps).get(q.pellet, q.eps_a)
        hit[q.pellet] = sum(spans(grains(33, e, s)) for s in range(4))
    return {"spans": hit, "c17_dense": hit["D"] + hit["E"], "c17_open": hit["A"] + hit["B"] + hit["C"]}


def cube_case(cfg, t, name="table"):
    """Run D1 in one reading: macroporosity, D_i/D_a and the measured flux as a conductivity over D_a."""
    q = one(make_runs(t["t1"], t["t2"], cfg), "D1")
    if name == "rounding":  # everything half a unit towards a higher bound and a lower measured flux
        q = replace(q, ea=0.185, ei=0.395, Dka=knudsen(465.0, cfg), Dki=0.00725, L=q.L - 0.005)
    elif name == "reading":
        q = replace(q, ea=0.19, ei=0.40)
    if cfg.cubes_eps_a is not None:
        q = replace(q, ea=cfg.cubes_eps_a)
    rat = float(ratio_of(q))
    return float(q.ea), rat, float(joint(q.ea, 1.0, rat) * q.observed / sum(terms(q)))


def study_cubes(cfg, t):
    """R8: lower and upper bounds for resolved random cubes in run D1 against the measured flux."""
    out, n = {}, cfg.N_cubes
    e, rat, meas = cube_case(cfg, t)
    up = {m: np.array([cubes_fem(n, e, s, rat, m) for s in cfg.seeds_cubes]) for m in cfg.m_fem}
    top = up[max(cfg.m_fem)] / meas
    out.update(cubes_up=up, cubes_measured=meas, cubes_up_over=top, c15_mean=top.mean(), c15_largest=top.max(),
               c15_smallest=top.min(), c15_below=int(np.sum(top < 1)), c15_below_margin=np.abs(top - 1).min())
    other = {}
    for name in ("rounding", "reading"):
        if cfg.seeds_corner:
            e2, r2, m2 = cube_case(cfg, t, name)
            other[name] = np.array([cubes_fem(n, e2, s, r2, max(cfg.m_fem)) for s in cfg.seeds_corner]) / m2
    out["cubes_other"] = other
    out["c15_worst_mean"] = max([top.mean()] + [v.mean() for v in other.values()])
    out["c15_worst_sample"] = max([top.max()] + [v.max() for v in other.values()])
    if cfg.m_fv:
        finest = max(cfg.m_fv)
        lo = {m: np.array([cubes_fv(n, e, s, rat, m, cfg.faces) for s in cfg.seeds_cubes
                           if m < finest or s in cfg.seeds_fine]) for m in cfg.m_fv}
        upper = [up[m] for m in sorted(cfg.m_fem, reverse=True)]
        steps = []
        for i, s in enumerate(cfg.seeds_cubes):
            chain = [lo[m][cfg.seeds_fine.index(s) if m == finest else i] for m in sorted(cfg.m_fv)
                     if m < finest or s in cfg.seeds_fine] + [u[i] for u in upper]
            steps += [b / a - 1 for a, b in zip(chain[:-1], chain[1:])]
        if {1, 3} <= set(cfg.m_fv):
            k = min(len(lo[1]), len(lo[3]))
            out["low3_over_network"] = float((lo[3][:k] / lo[1][:k]).min())  # one cell per grain edge is the network
        out.update(cubes_low=lo, low_mean=(lo[finest] / meas).mean(), c16_gap=min(steps))
    return out


def study_cube_runs(cfg, t):
    """R8: the upper bound over the measured flux in one sample, for other runs of pellet D.

    The sample is the one of D1 with the highest bound.
    """
    e, rat, _ = cube_case(cfg, t)
    n, m = cfg.N_cubes, max(cfg.m_fem)
    seed = cfg.seeds_cubes[int(np.argmax([cubes_fem(n, e, s, rat, m) for s in cfg.seeds_cubes]))]
    r = make_runs(t["t1"], t["t2"], cfg)

    def over(name, factor=1.0, power=2.0):
        q = one(r, name)
        a, b = replace(q, Dki=q.Dki * factor).diffusivities(q.y_mean)
        meas = float(joint(q.ea, 1.0, float(ratio_of(q))) * q.observed / sum(terms(q)))
        return cubes_fem(n, float(q.ea), seed, float(b / a * (q.ei / (1 - q.ea)) ** (power - 2)), m) / meas

    out = {"cube_other": {k: over(k) for k in cfg.other_runs}, "cube_seed": seed}
    out.update({f"cube_{k}": v for k, v in out["cube_other"].items()})
    return out


def study_cube_fine(cfg, t):
    """R8: the upper bound over the measured flux of D1 on a coarse and a fine element grid.

    The sample is the one with the highest bound; ``D_ki`` is taken as printed and times ``cfg.fine_dki``.
    """
    e, rat, meas = cube_case(cfg, t)
    n = cfg.N_cubes
    seed = cfg.seeds_cubes[int(np.argmax([cubes_fem(n, e, s, rat, max(cfg.m_fem)) for s in cfg.seeds_cubes]))]
    q = one(make_runs(t["t1"], t["t2"], cfg), "D1")
    a, b = replace(q, Dki=q.Dki * cfg.fine_dki).diffusivities(q.y_mean)
    out = {}
    for key, ratio in (("base", rat), ("dki", float(b / a))):
        up = [cubes_fem(n, e, seed, ratio, m) / meas for m in cfg.m_fine]
        out[f"cube_coarse_{key}"], out[f"cube_fine_{key}"] = up[0], up[-1]
    return out


STUDIES = {"data": study_data, "score": study_score, "power": study_power, "series": study_series, "routes": study_routes, "ten percent": study_ten_percent, "macro series": study_macro_series, "reuse": study_reuse, "bulk": study_bulk,
           "pellet": study_pellet, "network": study_network, "lateral": study_lateral, "span": study_span,
           "cubes": study_cubes, "cube runs": study_cube_runs, "cube fine": study_cube_fine, "netcheck": lambda cfg, t: study_netcheck(cfg, t)}


def run(cfg, names, t):
    """Results of the named studies in one dictionary."""
    out = {}
    for k in names:
        out.update(STUDIES[k](cfg, t))
    return out


# --- the check table ----------------------------------------------------------------------------

def network_rows(cfg, t):
    """Network and joint mean on 17 grains per side, sample 0, for four runs."""
    r, out = make_runs(t["t1"], t["t2"], cfg), {}
    for k in ("D1", "C1", "E1", "A1"):
        q = one(r, k)
        e, rat = float(q.ea), float(ratio_of(q))
        out[f"{k}_network_n17_seed0"] = network(17, e, 0, rat, cfg.lateral, cfg.faces)
        out[f"{k}_bond_mean_n17_seed0"] = joint_mean(17, e, 0, rat)
    return out


def study_netcheck(cfg, t):
    """Four pymrm networks against the check table: an incidence matrix solved directly, not by pymrm."""
    ref, q = t["cv"].set_index("name")["value"], network_rows(cfg, t)
    return {"netcheck_gap": max(abs(v / ref[k] - 1) for k, v in q.items() if "network" in k)}


def check_rows(cfg, t, B):
    """Every row of ``check_values.csv`` from the page's functions."""
    r = make_runs(t["t1"], t["t2"], cfg)
    out = {"vbar_N2_cm_s": mean_speed(cfg), "Dk_23A_cm2_s": knudsen(23, cfg), "a_i_from_Eq16_A": cfg.Dki / knudsen(1, cfg),
           "Dki_Eq16_cm2_s": 0.0020 * cfg.D0 / 0.44 ** 2}
    for k in ("D1", "A1", "A4", "B3", "C1", "E1", "E5"):
        out[f"{k}_observed"], out[f"{k}_total_Eq7"] = one(r, k).observed, sum(terms(one(r, k)))
    q = one(r, "D1")
    a, b = q.diffusivities(q.y_mean)
    out.update({f"D1_{k}_Eq7": v for k, v in zip(("macro", "micro", "series"), terms(q))})
    out.update(D1_Da_mean_y=a, D1_Di_mean_y=b, D1_Di_over_Da=b / a, D1_WS_over_Da=joint(q.ea, a, b) / a)
    out.update({f"rms_ln_{k}": B[f"rms_{k}"] for k in ("ws", "noseries", "macro", "planes1", "planes3")})
    for p in "ABCDE":
        out[f"mean_ratio_ws_{p}"], out[f"mean_ratio_noseries_{p}"] = B[f"mean_ws_{p}"], B[f"mean_noseries_{p}"]
        out[f"best_exponent_without_{p}"] = B["m_without"][p]
        out[f"bulk_limit_De_over_DAB_{p}"] = B[f"bulk_{p}"]
    out.update(best_exponent=B["best_m"], ratio_NB_NA_mean=B["c18_ratio_mean"], E2_P_macro_equals_series_atm=B["c10_P"],
               B2_P_micro_plus_series_10pct_atm=B["c9_P"], A4_y_mid=B["y_mid_A4"], D1_y_mid=B["y_mid_D1"])
    out.update(network_rows(cfg, t))
    return {k: float(v) for k, v in out.items()}
