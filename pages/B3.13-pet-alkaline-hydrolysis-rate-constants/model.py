"""Alkaline hydrolysis of PET flakes: two printed rate constants on one count, and a settled heap of flakes.

W is Wan, Kao and Cheng (2001), K is Kumar and Guria (2005). Units: m, h, mol, kg unless a docstring says
otherwise. ``M`` is mol KOH charged per mol PET repeat unit, ``X`` the conversion of PET (0 to 1).
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.stats import t as student

import pymrm
from pymrm.checks import find_roots

GAS = 8.314e-3  # kJ/(mol K)


@dataclass(frozen=True)
class Config:
    """Printed constants of both papers, and the switches that the break table turns.

    Attributes
    ----------
    w_* : float or tuple
        W: flake thickness (cm), density (g/cm3), charge (g), liquid (L), temperatures (degC) and the
        constants of Table 5 (L/min/cm2).
    k_* : float or tuple
        K: density (kg/m3), intrinsic viscosity (dL/g), chain molar mass (kg/mol), repeat units charged (mol),
        mass charged (kg), liquid (m3), factor b, molar density (mol/m3), size used as r0 (m), temperatures (K)
        with k (m/h), charges with lambda.
    koh_per_unit : float
        mol KOH consumed per mol repeat unit (2).
    unit_molar_mass : float or None
        Molar mass of the repeat unit, kg/mol; None takes the mass over the moles that K charged.
    k_line_intercept : bool
        Straight lines for K have a free intercept.
    k_density_unit : bool
        Evaluate K's slopes with the density of repeat units instead of the printed one.
    chain_count_kept : bool
        Leave K's constant per chain in the comparison.
    swap_koh : bool
        In the fits of the rate laws, exchange the charges of the runs at 2 and 4 mol KOH per unit.
    k_E_over_R : float
        K: the fitted slope of ln k against 1/T printed on p. 249, K.
    k_fig3_mean : float
        K: the average of lambda k over the four sizes of Fig. 3, m/h (p. 246).
    k_thin : float
        Thickness (cm) assumed for K's pieces in the flat reading when W's `0.039 cm` is too thick; K print none.
    """

    w_thickness: float = 0.039
    w_density: float = 1.18
    w_mass: float = 15.0
    w_volume: float = 0.090
    w_T: tuple = (120.0, 140.0, 160.0)
    w_k: tuple = (3.32e-7, 8.31e-7, 22.4e-7)
    k_density: float = 1385.40
    k_viscosity: float = 0.8085
    k_chain: float = 26.468
    k_units: float = 5.2085e-3
    k_mass: float = 1.0e-3
    k_volume: float = 1.0e-5
    k_b: float = 0.5
    k_rho_molar: float = 52.3426
    k_size: float = 1.0e-3
    k_T: tuple = (408.0, 403.0, 393.0, 383.0)
    k_k: tuple = (1.66e-6, 1.30e-6, 1.12e-6, 9.10e-7)
    k_M: tuple = (6.0, 4.0, 2.0, 1.0)
    k_lambda: tuple = (1.005, 1.288, 2.798, 4.690)
    koh_per_unit: float = 2.0
    unit_molar_mass: float | None = None
    k_line_intercept: bool = True
    k_density_unit: bool = False
    chain_count_kept: bool = False
    swap_koh: bool = False
    k_E_over_R: float = 3537.7
    k_thin: float = 0.025
    k_fig3_mean: float = 1.68e-6

    @property
    def m_unit(self):
        """Molar mass of the repeat unit, kg/mol."""
        return self.unit_molar_mass or self.k_mass / self.k_units

    @property
    def rho_unit(self):
        """Repeat units per volume of K's solid, mol/m3."""
        return self.k_density / self.m_unit

    @property
    def factor(self):
        """Repeat units per mole counted in K's printed density, the density that goes with K's constant."""
        return self.rho_unit / self.k_rho_molar

    @property
    def chain_length(self):
        """Repeat units per chain, the ratio of two printed molar masses."""
        return self.k_chain / self.m_unit

    def k_of_T(self, T):
        """K's printed constant k at a printed temperature (K), m/h."""
        return dict(zip(self.k_T, self.k_k))[T]

    def lam(self, M):
        """K's printed coefficient lambda at a printed charge."""
        return dict(zip(self.k_M, self.k_lambda))[M]


# --------------------------------------------------------------------------------------------------------------
# closed forms and lines


def _check_conversion(X, M, koh_per_unit=2.0):
    X = np.asarray(X, float)
    if np.any(X < 0) or np.any(X >= 1) or np.any(koh_per_unit * X >= M):
        raise ValueError("conversion must lie in 0 <= X < 1 and stay below M/2, where the KOH is used up")
    return X


def kt_sphere(X, M):
    """K Eqs. 9 to 12: the product K t (-) at conversion X (-) for charge M (-), shrinking sphere, first order."""
    X = _check_conversion(X, M)
    z = np.cbrt(1 - X)
    if M == 2:
        return 0.75 * (z**-2 - 1)
    c = np.cbrt(abs(M - 2) / 2)
    sg = 1.0 if M > 2 else -1.0

    def lhs(q):
        return (np.log((c + sg * q) ** 3 / (c**3 + sg * q**3)) / (4 * c**2)
                + sg * np.sqrt(3) / (2 * c**2) * np.arctan((2 * q - sg * c) / (c * np.sqrt(3))))

    return lhs(1.0) - lhs(z)


def kt_flat(X, M, X0=0.0, koh_per_unit=2.0):
    """W Eq. 3 divided by 2: K t (-) from X0 to X (-) for charge M (-), constant area, first order."""
    X = _check_conversion(X, M, koh_per_unit)
    return np.log((M - koh_per_unit * X0) / (M - koh_per_unit * X)) / koh_per_unit


def line(t, y, intercept=True):
    """Least-squares line; returns slope (unit of y over unit of t) and R2 about the mean of y."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    A = np.column_stack([t, np.ones_like(t)]) if intercept else t[:, None]
    p = np.linalg.lstsq(A, y, rcond=None)[0]
    return p[0], 1 - np.sum((y - A @ p) ** 2) / np.sum((y - y.mean()) ** 2)


# --------------------------------------------------------------------------------------------------------------
# W: what Table 4 and Table 5 return


def wan_area(cfg=Config()):
    """W's area rule (p. 512): weight / density / thickness, cm2. It counts one face of each flake."""
    return cfg.w_mass / cfg.w_density / cfg.w_thickness


def wan_study(runs, cfg=Config()):
    """Slopes of W's Eq. 3 for Table 4 and the Arrhenius pair of Table 5.

    Parameters
    ----------
    runs : dict
        ``{M: (t in min, X)}`` with the printed first point at t = 0.

    Returns
    -------
    dict
        slope (1/min) per charge, their mean and standard deviation, the smallest R2, the slope that Table 5 and
        the area rule give, and activation energies (kJ/mol) with pre-factors (L/min/cm2).
    """
    nu = cfg.koh_per_unit
    fits = {M: line(t, nu * kt_flat(X, M, X[0], nu), intercept=False) for M, (t, X) in runs.items()}
    s = np.array([fits[M][0] for M in sorted(fits)])
    out = {"slopes": dict(zip(sorted(fits), s)), "mean": s.mean(), "sd": s.std(ddof=1),
           "R2_min": min(f[1] for f in fits.values()),
           "slope_table5": nu * cfg.w_k[0] * wan_area(cfg) / cfg.w_volume,
           "slope_order": 1 + line(np.log(sorted(fits)), np.log(s))[0]}
    T = np.array(cfg.w_T) + 273.15
    for tag, inv in (("exact", 1 / T), ("rounded", np.round(1 / T, 5))):
        p = np.polyfit(inv, np.log(cfg.w_k), 1)
        out["E_" + tag], out["A_" + tag] = -p[0] * GAS, np.exp(p[1])
    return out


# --------------------------------------------------------------------------------------------------------------
# K: what the figures return


def kumar_lambda_k(t, X, M, size, cfg=Config()):
    """lambda k (m/h) from a line through K's Eq. 9 or 12 against time (h), the point (0, 0) included, with Eq. 8."""
    t, X = np.r_[0.0, t], np.r_[0.0, X]
    K = line(t, kt_sphere(X, M), cfg.k_line_intercept)[0]
    rho = cfg.rho_unit if cfg.k_density_unit else cfg.k_rho_molar
    return K * rho * size * cfg.k_volume / (3 * cfg.k_b * cfg.k_units)


def kumar_study(fig3, fig5, fig6, cfg=Config()):
    """The constants that K's Figs. 3, 5 and 6 (digitised) return, m/h, and their ratios to the printed ones."""
    f5 = {M: kumar_lambda_k(t, X, M, cfg.k_size, cfg) for M, (t, X) in fig5.items()}
    f6 = {T: kumar_lambda_k(t, X, 4.0, cfg.k_size, cfg) / cfg.lam(4.0) for T, (t, X) in fig6.items()}
    f3 = {d: kumar_lambda_k(t, X, 4.0, d, cfg) for d, (t, X) in fig3.items()}
    dev = ([f5[M] / (cfg.lam(M) * cfg.k_of_T(403.0)) - 1 for M in f5] + [f6[T] / cfg.k_of_T(T) - 1 for T in f6])
    p = np.polyfit(1 / np.array(cfg.k_T), np.log(cfg.k_k), 1)
    K3 = [line(np.r_[0.0, t], kt_sphere(np.r_[0.0, X], 4.0))[0] for t, X in fig3.values()]
    ls, lk = np.log(list(fig3)), np.log(K3)
    slope = line(ls, lk)[0]
    resid = lk - (slope * ls + lk.mean() - slope * ls.mean())
    se = np.sqrt(resid @ resid / (len(ls) - 2) / np.sum((ls - ls.mean()) ** 2))
    flat = np.polyfit(ls, np.log(2 / (cfg.w_thickness * 1e-2) + 4 / np.array(list(fig3))), 1)[0]
    lamk = np.array(list(f3.values()))
    return {"fig5": f5, "fig6": f6, "fig3": f3, "dev": np.array(dev), "worst": np.abs(dev).max(),
            "size_exponent": slope, "size_exponent_ci": student.ppf(0.975, len(ls) - 2) * se, "flat_size_exponent": flat,
            "fig3_min": lamk.min(), "fig3_max": lamk.max(),
            "fig3_dev": np.abs(lamk / cfg.k_fig3_mean - 1).max(), "E_over_R": -p[0], "k0": np.exp(p[1])}


# --------------------------------------------------------------------------------------------------------------
# one count of moles


def wan_k_at(cfg, T):
    """W's constant (L/min/cm2) at K's nominal temperature T (K), taken as T - 273 degC, ln k linear in 1/T."""
    Tc = T - 273.0
    if abs(Tc - cfg.w_T[0]) < 1e-9:
        return cfg.w_k[0]
    inv = 1 / (np.array(cfg.w_T[:2]) + 273.15)
    p = np.polyfit(inv, np.log(cfg.w_k[:2]), 1)
    return float(np.exp(np.polyval(p, 1 / (Tc + 273.15))))


def count_study(flake_run, cfg=Config(), T=393.0):
    """Both constants at T (393 K = 120 degC) and 4 mol KOH per unit as mol repeat units / (m2 h) / (mol/m3), i.e. m/h.

    Parameters
    ----------
    flake_run : tuple
        ``(t in h, X)`` of K's run at T, for the reading of the pieces as flat flakes.
    T : float
        K's temperature, 393 or 403 K; W's constant is interpolated in 1/T for 403 K.
    """
    lam_k = cfg.lam(4.0) * cfg.k_of_T(T)
    one_face = wan_k_at(cfg, T) * 1e-3 * 1e4 * 60  # L -> m3, 1/cm2 -> 1/m2, 1/min -> 1/h
    w_whole = one_face / 2
    count = 1.0 if cfg.chain_count_kept else cfg.factor
    radius = cfg.k_b * lam_k * count
    t, X = flake_run
    K_flat = line(np.r_[0.0, t], kt_flat(np.r_[0.0, X], 4.0))[0]

    def flake_rate(thick):
        per_volume = 2 / thick + 4 / cfg.k_size
        return K_flat * cfg.rho_unit / per_volume / (cfg.k_units / cfg.k_volume) * count / cfg.factor

    flake, thin = flake_rate(cfg.w_thickness * 1e-2), flake_rate(cfg.k_thin * 1e-2)
    return {"one_face": one_face, "against_k": one_face / cfg.k_of_T(T), "printed": one_face / lam_k,
            "after_count": one_face / lam_k / count, "radius": w_whole / radius, "diameter": 2 * w_whole / radius,
            "flake": w_whole / flake, "flake_thin": w_whole / thin, "kA_radius": radius, "kA_flake": flake,
            "kA_wan": w_whole}


# --------------------------------------------------------------------------------------------------------------
# rate laws for whole sets of runs


def _march_law(rate, X0, t, sub=8):
    """Classical Runge-Kutta for dX/dt = rate(X), all runs at once; t (runs, points), time from t0 = 0."""
    out = np.empty_like(t)
    X, told = X0.copy(), np.zeros(len(X0))
    for j in range(t.shape[1]):
        h = (t[:, j] - told) / sub
        for _ in range(sub):
            a = rate(X)
            b = rate(X + h / 2 * a)
            c = rate(X + h / 2 * b)
            X = X + h / 6 * (a + 2 * b + 2 * c + rate(X + h * c))
        out[:, j], told = X, t[:, j]
    return out


def law_rate(kind, M, g):
    """dX/dt / K as a function f(X, q): 'power' (M - 2X)^q, 'saturating' C/(1 + q C), 'equal' (1 - 2X/M)."""
    def koh(X):
        return np.maximum(M - 2 * X, 1e-12)

    def solid(X, gg):
        return np.maximum(1 - X, 1e-12) ** gg

    return {"power": lambda X, q: koh(X) ** q[0] * solid(X, g),
            "free_area": lambda X, q: koh(X) ** q[0] * solid(X, q[1]),
            "saturating": lambda X, q: koh(X) / (1 + np.exp(q[0]) * koh(X)) * solid(X, g),
            "first": lambda X, q: koh(X) * solid(X, g),
            "zero": lambda X, q: solid(X, g),
            "equal": lambda X, q: koh(X) / M * solid(X, g)}[kind]


def fit_law(runs, kind="power", g=0.0, start0=False, swap=False):
    """One constant K and the exponents of one law for all runs, least squares in X.

    Parameters
    ----------
    runs : dict
        ``{M: (t, X)}``, every run with the same number of points.
    start0 : bool
        False: each run starts at its first point (W prints it). True: at X = 0 at t = 0 (K).

    Returns
    -------
    dict
        K (1/unit of t), q (exponents), rms (conversion, over all points used), res (runs, points).
    """
    Ms = sorted(runs)
    M = np.array([{2.0: 4.0, 4.0: 2.0}.get(m, m) if swap else m for m in Ms], float)
    t = np.array([runs[m][0] for m in Ms], float)
    X = np.array([runs[m][1] for m in Ms], float)
    X0 = np.zeros(len(Ms)) if start0 else X[:, 0]
    tt = t if start0 else t[:, 1:]
    XX = X if start0 else X[:, 1:]
    f = law_rate(kind, M, g)
    nq = {"power": 1, "free_area": 2, "saturating": 1}.get(kind, 0)

    def res(p):
        return (_march_law(lambda x: np.exp(p[0]) * f(x, p[1:]), X0, tt) - XX).ravel()

    slope = np.mean((XX[:, -1] - X0) / tt[:, -1])
    q0 = {1: [0.5], 2: [0.3, 0.3], 0: []}[nq]
    p0 = np.r_[np.log(slope / np.mean(f(X0, q0))), q0]
    top = np.full(len(p0), np.inf)
    if kind == "saturating":
        top[1] = 8.0  # exp(8) is a rate without KOH in it, exp(-8) a first-order one
    s = least_squares(res, p0, bounds=(-top, top), xtol=1e-10, ftol=1e-11, gtol=1e-11)
    if not s.success:
        raise RuntimeError(f"fit: {s.message}")
    return {"K": np.exp(s.x[0]), "q": s.x[1:], "rms": np.sqrt(np.mean(s.fun**2)), "res": s.fun.reshape(XX.shape)}


def own_constant_rms(runs, g=0.0, start0=False, M=None):
    """rms (conversion) of a first-order law with a constant of its own for every run (M: one charge for all)."""
    r = [fit_law({M or m: runs[m]}, "first", g, start0)["res"] for m in runs]
    return np.sqrt(np.mean(np.concatenate(r) ** 2))


def leave_one_out(runs, g, start0, swap=False):
    """Smallest and largest fitted power of KOH when one run at a time is left out."""
    n = [fit_law({m: runs[m] for m in runs if m != out}, "power", g, start0, swap)["q"][0] for out in runs]
    return min(n), max(n)


def step_time(t, X, lo, hi):
    """Time (unit of t) from conversion lo to hi, straight lines between the points (no model)."""
    t, X = np.asarray(t, float), np.asarray(X, float)
    if np.any(np.diff(X) <= 0) or lo < X[0] or hi > X[-1]:
        raise ValueError("the window lies outside the measured conversions of this run")
    return float(np.interp(hi, X, t) - np.interp(lo, X, t))


def step_ratio(runs, few, many, lo, hi, start0):
    """Factor by which more KOH (charge few -> many) shortens the step from lo to hi."""
    def one(M):
        t, X = runs[M]
        return step_time(np.r_[0.0, t], np.r_[0.0, X], lo, hi) if start0 else step_time(t, X, lo, hi)
    return one(few) / one(many)


def step_ratio_error(runs, few, many, lo, hi, start0, err):
    """Standard error of step_ratio for an independent error err (conversion) in every point used."""
    var = 0.0
    for M in (few, many):
        for i in range(len(runs[M][1])):
            v = []
            for sg in (1, -1):
                X = np.array(runs[M][1], float)
                X[i] += sg * err / 5
                v.append(step_ratio({**runs, M: (runs[M][0], X)}, few, many, lo, hi, start0))
            var += ((v[0] - v[1]) / 2 * 5) ** 2
    return np.sqrt(var)


def law_step_ratio(few, many, lo, hi, n=1.0, g=0.0, koh_per_unit=2.0):
    """The same factor for dX/dt = K (M - 2X)^n (1 - X)^g with one K, by quadrature."""
    x, w = np.polynomial.legendre.leggauss(40)
    X = lo + (hi - lo) * (x + 1) / 2
    I = [np.sum(w / ((M - koh_per_unit * X) ** n * (1 - X) ** g)) for M in (few, many)]
    return I[0] / I[1]


def mixed_conversion(kt, M):
    """X (-) at K t (-) from K's closed form (Eqs. 9 to 12)."""
    top = min(1.0, M / 2) * (1 - 1e-9)
    r = find_roots(lambda X: float(kt_sphere(X, M)) - kt, 0.0, top, n_scan=16, xtol=1e-14)["roots"]
    if len(r) != 1:
        raise RuntimeError("the closed form has no single root in range")
    return r[0]


# --------------------------------------------------------------------------------------------------------------
# a settled heap of flakes under clear, still liquid (the page's own model)


@dataclass(frozen=True)
class HeapCase:
    """A heap of flakes on the bottom of a round vessel, liquid above it, diffusion only.

    Attributes
    ----------
    M : float
        mol KOH per mol repeat unit at the start.
    D : float
        Diffusivity of KOH in the clear liquid, m2/s.
    vessel : float
        Inner diameter of the vessel, m.
    solid : float
        Volume fraction of solid in the heap at the start (-).
    n : float
        Power of the KOH concentration in the surface rate (-).
    kA : float
        Surface constant per repeat unit and per m2 of the whole surface of the pieces, mol units / (m2 h) / (mol/m3),
        i.e. m/h, for n = 1. For other n the constant is scaled so that the rate at ``c_ref`` is the same.
    a0 : float
        Radius of the sphere with the same area per volume as the pieces, 3 x volume / area, m (a thin flake: 1.5 times
        its thickness).
    mass, volume : float
        PET (kg) and liquid (m3).
    rho_kg, m_unit : float
        Density of the solid (kg/m3) and molar mass of the repeat unit (kg/mol).
    c_ref : float
        KOH concentration (mol/m3) at which the rates of all powers n are equal.
    koh_per_unit, face_mean, rate_in_jacobian : float, str, bool
        Switches of the break table: 2 mol KOH per unit, 'harmonic' face diffusivity, True.
    start : str
        'even': the KOH is spread evenly through all the liquid, also between the pieces; 'above': the same total
        KOH only in the clear liquid above the heap, so that it has to diffuse into the heap.
    tol : float
        Newton tolerance on the step (KOH in units of ``c_unit``, s in units of one); ten times it on the backward
        error.
    """

    M: float = 4.0
    D: float = 1e-8
    vessel: float = 0.025
    solid: float = 0.25
    n: float = 1.0
    kA: float = 1.154148735e-4
    a0: float = 1.0e-3
    mass: float = 1.0e-3
    volume: float = 1.0e-5
    rho_kg: float = 1385.40
    m_unit: float = 1.0 / 5.2085
    c_ref: float = 2083.4
    koh_per_unit: float = 2.0
    face_mean: str = "harmonic"
    rate_in_jacobian: bool = True
    start: str = "even"
    tol: float = 1e-9

    def __post_init__(self):
        if self.start not in ("even", "above"):
            raise ValueError("start is 'even' (KOH through all the liquid) or 'above' (KOH in the clear liquid only)")
        if not 0 < self.solid < 0.75:
            raise ValueError("solid is the volume fraction of solid in the heap: between 0 and 0.75")
        if not 1e-3 <= self.vessel <= 10:
            raise ValueError("vessel is the inner diameter in m")
        if not 0 < self.D <= 1:
            raise ValueError("D is the diffusivity in m2/s")
        if not 300 < self.rho_kg < 5000 or not 0.02 < self.m_unit < 2:
            raise ValueError("rho_kg is in kg/m3 and m_unit in kg/mol (PET repeat unit: 0.192)")
        if min(self.M, self.kA, self.a0, self.mass, self.volume) <= 0:
            raise ValueError("M, kA, a0, mass and volume must be positive")
        if self.depth <= self.height:
            raise ValueError("the liquid does not cover the heap")

    @property
    def area(self):
        """Cross-section of the vessel, m2."""
        return np.pi / 4 * self.vessel**2

    @property
    def height(self):
        """Height of the heap, m."""
        return self.mass / self.rho_kg / self.solid / self.area

    @property
    def depth(self):
        """Height of the liquid surface at the start, m."""
        return (self.volume + self.mass / self.rho_kg) / self.area

    @property
    def c_unit(self):
        """Repeat units charged per liquid volume, mol/m3; the KOH concentration is computed in this unit."""
        return self.mass / self.m_unit / self.volume

    @property
    def K(self):
        """Constant of dX/dt = K (M - 2X)^n (1 - X)^(2/3) of the mixed vessel, 1/h."""
        rho = self.rho_kg / self.m_unit
        return 3 * self.kA / (rho * self.a0) * self.c_ref ** (1 - self.n) * self.c_unit**self.n


class Heap:
    """Finite volumes in pymrm: fields (cells, 2) = KOH in units of ``c_unit`` and unreacted fraction s of the pieces.

    The heap surface is a cell face; the cells widen smoothly away from it. Backward Euler in time, one Newton
    solve per step for both fields.

    Parameters
    ----------
    case : HeapCase
    cells : int
        Cells, half of them in the heap.
    """

    def __init__(self, case, cells=40):
        self.case, self.n1 = case, cells // 2
        self.damping = "auto" if case.n >= 1 else "monotone"
        h, H = case.height, case.depth
        q = np.linspace(0, 1, self.n1 + 1)
        wide = (q + 1.5 * q**2) / 2.5
        self.x_f = np.r_[h * (1 - wide[::-1]), h + (H - h) * wide[1:]]
        self.dx = np.diff(self.x_f)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        n = len(self.dx)
        self.shape = (n, 2)
        self.heap = (self.x_c < h).astype(float)
        self.eps = 1 - case.solid * self.heap
        D = case.D * 3600 * self.eps**1.5  # m2/h; Bruggeman in the heap
        Df = np.zeros((n + 1, 2))  # the column of s stays zero: s does not move
        a, b = self.dx[:-1], self.dx[1:]
        Df[1:-1, 0] = ((a + b) / (a / D[:-1] + b / D[1:]) if case.face_mean == "harmonic"
                       else (a * D[:-1] + b * D[1:]) / (a + b))
        # dc/dx = 0 at the bottom (x = 0) and at the liquid surface (x = H); same dictionaries for s
        wall = {"a": 1, "b": 0, "d": 0}
        grad, _ = pymrm.construct_grad(self.shape, self.x_f, self.x_c, (wall, wall), axis=0)
        div = pymrm.construct_div(self.shape, self.x_f, nu=0, axis=0)
        self.A = -div @ pymrm.construct_coefficient_matrix(Df) @ grad
        store = np.column_stack([self.eps, np.ones(n)])
        self.store = store
        self.S = pymrm.construct_coefficient_matrix(store)
        self.numjac = pymrm.NumJac(self.shape)
        self.load = case.koh_per_unit * case.solid * case.rho_kg / case.m_unit / case.c_unit

    def rate(self, y):
        """Consumption of (KOH per volume of heap, s) per hour in every cell."""
        c, s = y[:, 0], np.maximum(y[:, 1], 1e-12)
        n = self.case.n
        cn = c if n == 1 else c * (c * c + 1e-8) ** ((n - 1) / 2)  # c^n, smooth through zero
        r = self.case.K * cn * np.cbrt(s) ** 2 * self.heap
        return np.stack([self.load * r, r], axis=1)

    def conversion(self, y):
        """Conversion of the whole heap (-)."""
        w = self.dx * self.heap
        return 1 - np.sum(w * y[:, 1]) / np.sum(w)

    def koh(self, y):
        """KOH in the liquid, mol per mol repeat unit charged (-)."""
        return np.sum(self.eps * self.dx * y[:, 0]) * self.case.area / self.case.volume

    def residual(self, v, old, dt):
        """Residual of one backward Euler step of ``dt`` hours from ``old``, and its Jacobian."""
        r, J = self.numjac(self.rate, v)
        g = self.store * (v - old) + dt * (self.A @ v.ravel()).reshape(self.shape) + dt * r
        return g, self.S + dt * (self.A + J if self.case.rate_in_jacobian else self.A)

    def march(self, t_end=8.0, steps=96, until=None, t_max=200.0, keep=()):
        """Backward Euler with ``steps`` equal steps over ``t_end`` (h).

        With ``until`` the march goes on, at the same step, to the first step past that conversion.

        Returns
        -------
        dict
            t (h), X (-), balance (largest gap of KOH + 2 X - M over all steps), iters (Newton iterations),
            states {t: y} for the times in ``keep``. A step that does not converge raises: nothing is restarted.
        """
        dt = t_end / steps
        c0 = np.full(self.shape[0], self.case.M)
        if self.case.start == "above":  # the same total KOH, all of it in the cells above the heap
            c0 = (1 - self.heap) * self.case.M * self.case.volume / (self.case.area * np.sum(self.dx * (1 - self.heap)))
        y = np.column_stack([c0, np.ones(self.shape[0])])
        t, X, gap, iters, states = [0.0], [0.0], 0.0, 0, {}
        while len(t) <= steps or (until is not None and X[-1] < until):
            if t[-1] > t_max:
                raise RuntimeError("the conversion is not reached within t_max")
            sol = pymrm.newton(self.residual, y, args=(y, dt), tol=self.case.tol, backward_tol=10 * self.case.tol,
                               maxfev=60, damping=self.damping)
            if not sol.success:
                raise RuntimeError(f"newton: {sol.message}")
            y, iters = sol.x, iters + sol.nit
            t.append(len(t) * dt)
            X.append(self.conversion(y))
            gap = max(gap, abs(self.koh(y) + 2 * X[-1] - self.case.M))
            for q in keep:
                if abs(q - t[-1]) < dt / 2:
                    states[q] = y
        return {"t": np.array(t), "X": np.array(X), "balance": gap, "iters": iters, "states": states, "y": y}


def crossing(t, X, level):
    """Time (unit of t) at which the cubic through the step values passes ``level``; exactly one root."""
    f = CubicSpline(t, X)
    r = find_roots(lambda q: float(f(q)) - level, t[0], t[-1], n_scan=len(t), xtol=1e-12)["roots"]
    if len(r) != 1:
        raise RuntimeError("the conversion is not passed exactly once")
    return r[0]


def heap_numbers(case, cells=40, steps=96, pair=(2.0, 4.0), lo=0.033, hi=0.20):
    """X(2 h) and X(8 h) at the higher charge, X(8 h) at the lower, and the time ratio of the step lo to hi."""
    out = {}
    for M in pair:
        r = Heap(replace(case, M=M), cells).march(8.0, steps, until=hi)
        i2 = steps // 4
        out[M] = (r["X"][i2], r["X"][steps], crossing(r["t"], r["X"], hi) - crossing(r["t"], r["X"], lo),
                  r["balance"])
    a, b = out[pair[0]], out[pair[1]]
    return np.array([b[0], b[1], a[1], a[2] / b[2]]), max(a[3], b[3])


def heap_limit(case, cells=40, steps=48, **kw):
    """heap_numbers extrapolated: order 2 in the cells (n, 2n), orders 1 and 2 in the step (m, 2m, 4m).

    Returns the four numbers of :func:`heap_numbers` (X after 2 h and after 8 h at the higher charge of ``pair``, X
    after 8 h at the lower, the time factor) and the largest KOH balance error.
    """
    q = {}
    bal = 0.0
    for c, s in ((cells, steps), (cells, 2 * steps), (cells, 4 * steps), (2 * cells, steps)):
        q[c, s], b = heap_numbers(case, c, s, **kw)
        bal = max(bal, b)
    t1, t2 = 2 * q[cells, 2 * steps] - q[cells, steps], 2 * q[cells, 4 * steps] - q[cells, 2 * steps]
    return (4 * t2 - t1) / 3 + 4 / 3 * (q[2 * cells, steps] - q[cells, steps]), bal


# --------------------------------------------------------------------------------------------------------------
# second route for the heap: spectral elements and an adaptive implicit integrator, no pymrm


def _gll(p):
    """Gauss-Lobatto-Legendre nodes, weights and differentiation matrix of degree p on [-1, 1]."""
    L = np.polynomial.legendre.Legendre.basis(p)
    x = np.r_[-1.0, np.sort(L.deriv().roots().real), 1.0]
    w = 2 / (p * (p + 1) * L(x) ** 2)
    c = np.array([np.prod(x[i] - np.delete(x, i)) for i in range(p + 1)])
    d = x[:, None] - x[None, :] + np.eye(p + 1)
    G = c[:, None] / c[None, :] / d
    np.fill_diagonal(G, 0.0)
    np.fill_diagonal(G, -G.sum(axis=1))
    return x, w, G


def _require_even_start(case):
    """Raise ``ValueError`` unless the heap starts with the KOH spread evenly (the only start of the second route)."""
    if case.start != "even":
        raise ValueError("the second route starts with the KOH spread evenly")


def heap_spectral(case, times=(2.0, 8.0), levels=(), degree=10, rtol=1e-9, t_max=200.0, koh_per_unit=None):
    """The heap by spectral elements (2 in the heap, 3 above) and scipy's BDF.

    Returns
    -------
    tuple
        conversions at ``times`` (h) and the times (h) at which the conversions ``levels`` are passed.

    Raises
    ------
    ValueError
        If ``case.start`` is not ``"even"``: this route starts with the KOH spread evenly.
    """
    _require_even_start(case)
    nu = case.koh_per_unit if koh_per_unit is None else koh_per_unit
    x, w, G = _gll(degree)
    h, H = case.height, case.depth
    ends = np.r_[0.0, 0.5 * h, h, h + (H - h) * np.array([0.15, 0.45, 1.0])]
    n = 5 * degree + 1
    nh = 2 * degree + 1
    mass, stiff, wh = np.zeros(n), np.zeros((n, n)), np.zeros(nh)
    for e in range(5):
        i, J = slice(e * degree, (e + 1) * degree + 1), (ends[e + 1] - ends[e]) / 2
        eps = 1 - case.solid if e < 2 else 1.0
        mass[i] += eps * w * J
        stiff[i, i] += case.D * 3600 * eps**1.5 / J * (G.T * w) @ G
        if e < 2:
            wh[i] += w * J
    rho = case.rho_kg / case.m_unit
    k3 = 3 * case.kA * case.c_ref ** (1 - case.n) / (rho * case.a0)
    cu = case.c_unit

    def parts(y):
        c, s = y[:n], np.maximum(y[n:], 1e-14)
        ch = c[:nh]
        cn = ch if case.n == 1 else np.maximum(ch, 0.0) ** case.n
        return c, k3 * cu**case.n * cn * np.cbrt(s) ** 2

    def rhs(t, y):
        c, r = parts(y)
        f = -stiff @ c
        f[:nh] -= nu * rho * case.solid / cu * wh * r
        return np.r_[f / mass, -r]

    def passed(level):
        def ev(t, y):
            return 1 - wh @ y[n:] / h - level
        return ev

    ev = [passed(v) for v in levels]
    y0 = np.r_[np.full(n, case.M), np.ones(nh)]
    tend = max(times)
    while True:
        sol = solve_ivp(rhs, (0, tend), y0, method="BDF", rtol=rtol, atol=rtol * 1e-2, t_eval=sorted(times),
                        events=ev or None)
        if sol.status < 0:
            raise RuntimeError(sol.message)
        if not ev or all(len(q) == 1 for q in sol.t_events):
            break
        tend *= 2
        if tend > t_max:
            raise RuntimeError("the conversion is not reached within t_max")
    X = 1 - wh @ sol.y[n:] / h
    return X, [q[0] for q in sol.t_events] if ev else []


def spectral_numbers(case, pair=(2.0, 4.0), lo=0.033, hi=0.20, koh_per_unit=None):
    """The four numbers of :func:`heap_numbers` by the second route."""
    a, ta = heap_spectral(replace(case, M=pair[0]), levels=(lo, hi), koh_per_unit=koh_per_unit)
    b, tb = heap_spectral(replace(case, M=pair[1]), levels=(lo, hi), koh_per_unit=koh_per_unit)
    return np.array([b[0], b[1], a[1], (ta[1] - ta[0]) / (tb[1] - tb[0])])


def heap_refit(runs, D, vessel=0.025, n=1.0, cells=20, steps=24):
    """Best surface constant for a heap with a power n, all runs at once (the diffusivity stays given).

    Parameters
    ----------
    runs : dict
        ``{M: (t in h, X)}``; the times must fall on the steps of 8 h / ``steps``. Each march is done with
        ``steps`` and twice as many steps and extrapolated (order 1).

    Returns
    -------
    tuple
        kA (m/h) and the rms of the conversions (-).
    """
    base = HeapCase(D=D, vessel=vessel, n=n)

    def model(kA):
        out = []
        for M, (t, X) in runs.items():
            heap = Heap(replace(base, M=M, kA=kA), cells)
            i = np.rint(np.asarray(t) * steps / 8).astype(int)
            out.append(2 * heap.march(8.0, 2 * steps)["X"][2 * i] - heap.march(8.0, steps)["X"][i] - np.asarray(X))
        return np.concatenate(out)

    s = least_squares(lambda p: model(base.kA * np.exp(p[0])), [0.2], diff_step=1e-4, xtol=1e-6, ftol=1e-8)
    if not s.success:
        raise RuntimeError(f"fit: {s.message}")
    return base.kA * np.exp(s.x[0]), np.sqrt(np.mean(s.fun**2))


# --------------------------------------------------------------------------------------------------------------
# rates at one KOH concentration, and all numbers of the two papers for one configuration


def rates_at(C, fit_w, fits_k, cfg=Config()):
    """Ratio W / K of the rates per whole surface at one KOH concentration C (mol/m3), 393 K, power laws.

    ``fit_w`` is the flat fit of Table 4, ``fits_k`` the fits of Fig. 5 {'flat', 'sphere'}, brought from 403 to
    393 K with K's printed constants. Returns the ratio for K's size as radius, as diameter, and as a flat flake.
    """
    cu_w, cu_k = koh_units(cfg)
    half = cfg.w_thickness * 1e-2 / 2
    w = fit_w["K"] * 60 * (C / cu_w) ** fit_w["q"][0] * cfg.w_density * 1e3 / cfg.m_unit * half
    cool = cfg.k_of_T(393.0) / cfg.k_of_T(403.0)
    out = {}
    for name, per_volume, g in (("radius", 3 / cfg.k_size, "sphere"), ("diameter", 6 / cfg.k_size, "sphere"),
                                ("flake", 1 / half + 4 / cfg.k_size, "flat")):
        f = fits_k[g]
        out[name] = w / (f["K"] * (C / cu_k) ** f["q"][0] * cfg.rho_unit / per_volume * cool)
    return out


def koh_units(cfg=Config()):
    """KOH concentration (mol/m3) per unit of M in W's and in K's vessel."""
    return cfg.w_mass * 1e-3 / cfg.m_unit / (cfg.w_volume * 1e-3), cfg.k_units / cfg.k_volume


def first_order_runs(runs, start0, speed=1.3):
    """The same times with conversions made by one first-order law on a constant area (for the break table).

    The constant is the best one for the runs times ``speed``, so that every window of the page is reached.
    """
    K = speed * fit_law(runs, "first", 0.0, start0)["K"]
    out = {}
    for M, (t, X) in runs.items():
        X0 = 0.0 if start0 else X[0]
        out[M] = t, M / 2 - (M / 2 - X0) * np.exp(-2 * K * np.asarray(t))
    return out


def paper_numbers(wan, fig3, fig5, fig6, cfg=Config()):
    """Every number of the page that needs no heap, for one configuration, as nested dicts.

    Parameters
    ----------
    wan, fig3, fig5, fig6 : dict
        Runs ``{label: (t, X)}``: Table 4 (min; label M), Figs. 3, 5 and 6 (h; label size in m, M, temperature in K).
    """
    out = {"wan": wan_study(wan, cfg), "kumar": kumar_study(fig3, fig5, fig6, cfg),
           "count": count_study(fig6[393.0], cfg), "fit": {}, "loo": {}, "own": {}, "inside": {}}
    swap = cfg.swap_koh
    for tag, runs, s0 in (("wan", wan, False), ("kumar", fig5, True)):
        for name, g in (("flat", 0.0), ("sphere", 2 / 3)):
            for kind in ("power", "first") + (("equal", "saturating") if s0 else ()):
                out["fit"][tag, kind, name] = fit_law(runs, kind, g, s0, swap)
            out["loo"][tag, name] = leave_one_out(runs, g, s0, swap)
            out["own"][tag, name] = own_constant_rms(runs, g, s0)
    out["fit"]["kumar", "free_area"] = fit_law(fig5, "free_area", 0.0, True, swap)
    out["inside"] = {(M, name): fit_law({M: wan[M]}, "power", g)["q"][0]
                     for M in wan for name, g in (("flat", 0.0), ("sphere", 2 / 3))}
    for f, runs in (("fig3", fig3), ("fig6", fig6)):
        for name, g in (("flat", 0.0), ("sphere", 2 / 3)):
            out["own"][f, name] = own_constant_rms(runs, g, True, 4.0)
    out["same_C"] = {C: rates_at(C, out["fit"]["wan", "power", "flat"],
                                 {g: out["fit"]["kumar", "power", g] for g in ("flat", "sphere")}, cfg)
                     for C in (870.0, 3100.0)}
    lam = np.array(cfg.k_lambda) * np.array(cfg.k_M)
    out["lambda_C"] = lam * koh_units(cfg)[1]
    out["lambda_power"] = line(np.log(cfg.k_M), np.log(lam))[0]
    return out


def with_start(run):
    """A run of K with its drawn point (0 h, 0) in front."""
    return np.r_[0.0, run[0]], np.r_[0.0, run[1]]


def light_claims(data, cfg=Config()):
    """The numbers of :func:`paper_claims` that need no fit of a rate law (a few milliseconds), by name.

    Temperature, counts and areas, sizes of Fig. 3, the density and the steps in conversion; ``data`` as in
    :func:`paper_claims`.
    """
    wan, fig3, fig5, fig6 = data
    c, c130, kq = count_study(fig6[393.0], cfg), count_study(fig6[403.0], cfg, 403.0), kumar_study(fig3, fig5, fig6, cfg)
    ratios = [c130["radius"], c130["diameter"], c130["flake"]]
    dens = cfg.k_density / (1e3 * cfg.w_density)
    out = {"size_exponent": kq["size_exponent"], "size_exponent_ci": kq["size_exponent_ci"],
           "flat_size_exponent": kq["flat_size_exponent"],
           "size_ci_reach": max(abs(kq["size_exponent"] + 1), abs(kq["size_exponent"] - kq["flat_size_exponent"]))
           / kq["size_exponent_ci"],
           "fig3_lamk_min_e6": kq["fig3_min"] * 1e6, "fig3_lamk_max_e6": kq["fig3_max"] * 1e6,
           "fig3_dev": kq["fig3_dev"], "wan_T_factor": cfg.w_k[1] / cfg.w_k[0],
           "kumar_T_points": cfg.k_of_T(403.0) / cfg.k_of_T(383.0),
           "kumar_T_fit": float(np.exp(cfg.k_E_over_R * (1 / 383.0 - 1 / 403.0))),
           "ratio130_printed": c130["printed"], "ratio130_min": min(ratios), "ratio130_max": max(ratios),
           "koh_conc_wan_4": 4 * koh_units(cfg)[0] / 1e3, "koh_conc_kumar_4": 4 * koh_units(cfg)[1] / 1e3,
           "lambda_max": max(cfg.k_lambda), "mw_chain_eq13": 3.61e1 * cfg.k_viscosity**1.46,
           "ratio_flake_thin": c["flake_thin"], "density_ratio": dens,
           "rho_chain_half_units": abs(cfg.k_density / (3.61e1 * cfg.k_viscosity**1.46) - cfg.k_rho_molar) / 0.5e-4}
    out |= {f"ratio_{n}_kd": c[n] * dens for n in ("radius", "diameter", "flake")}
    for lo, hi in ((3.3, 20), (5, 20), (3.3, 10), (10, 20)):
        out[f"step_wan_{lo:g}_{hi:g}"] = step_ratio(wan, 2.0, 4.0, lo / 100, hi / 100, False)
        out[f"step_kumar_{lo:g}_{hi:g}"] = step_ratio(fig5, 2.0, 4.0, lo / 100, hi / 100, True)
    try:
        out["step_kumar_20_50"] = step_ratio(fig5, 2.0, 4.0, 0.2, 0.5, True)
    except ValueError:  # a run of the break table that does not reach 50 %
        out["step_kumar_20_50"] = float("nan")
    return out


def paper_claims(data, cfg=Config()):
    """The numbers of :func:`paper_numbers` that the page states, by name (rms and conversions in points = %).

    ``data`` is the tuple (wan, fig3, fig5, fig6) of runs.
    """
    wan, fig3, fig5, fig6 = data
    q = paper_numbers(*data, cfg)
    w, c, fit = q["wan"], q["count"], q["fit"]
    out = {"wan_mean_e3": w["mean"] * 1e3, "wan_sd_e3": w["sd"] * 1e3, "wan_R2_min": w["R2_min"],
           "wan_slope_table5_e3": w["slope_table5"] * 1e3, "kumar_worst": q["kumar"]["worst"],
           "factor": cfg.factor, "chain_length": cfg.chain_length, "against_k": c["against_k"],
           "printed_ratio": c["printed"], "after_count": c["after_count"], "ratio_radius": c["radius"],
           "ratio_diameter": c["diameter"], "ratio_flake": c["flake"], "kA_wan_e4": c["kA_wan"] * 1e4,
           "rho_unit": cfg.rho_unit, "rho_unit_wan": cfg.w_density * 1e3 / cfg.m_unit}
    out |= {f"wan_slope_M{M:g}_e3": v * 1e3 for M, v in w["slopes"].items()}
    out |= {f"same_C_{C:g}_{n}": v for C, d in q["same_C"].items() for n, v in d.items()}
    for tag in ("wan", "kumar"):
        for g in ("flat", "sphere"):
            out[f"power_{tag}_{g}"] = fit[tag, "power", g]["q"][0]
            for kind in ("power", "first"):
                out[f"rms_{tag}_{kind}_{g}"] = 100 * fit[tag, kind, g]["rms"]
            out[f"rms_{tag}_own_{g}"] = 100 * q["own"][tag, g]
    for kind in ("equal", "saturating"):
        for g in ("flat", "sphere"):
            out[f"rms_kumar_{kind}_{g}"] = 100 * fit["kumar", kind, g]["rms"]
    free = fit["kumar", "free_area"]
    out |= {"free_power": free["q"][0], "free_area_exponent": free["q"][1], "rms_free": 100 * free["rms"]}
    loo = q["loo"]
    for tag in ("wan", "kumar"):
        out[f"power_{tag}_loo_min"] = min(loo[tag, g][0] for g in ("flat", "sphere"))
        out[f"power_{tag}_loo_max"] = max(loo[tag, g][1] for g in ("flat", "sphere"))
    two = [fit_law({m: fig5[m] for m in (2.0, 4.0)}, "power", g, True, cfg.swap_koh)["q"][0] for g in (0.0, 2 / 3)]
    out["power_kumar_two_min"], out["power_kumar_two_max"] = min(two), max(two)
    out["power_lambda"], out["size_exponent"] = q["lambda_power"], q["kumar"]["size_exponent"]
    out |= light_claims(data, cfg)
    out["kumar_power_max"] = max([loo["kumar", g][1] for g in ("flat", "sphere")]
                                 + [out["power_kumar_flat"], out["power_kumar_sphere"]])
    out["wan_power_min"] = min([loo["wan", g][0] for g in ("flat", "sphere")]
                               + [out["power_wan_flat"], out["power_wan_sphere"]])
    out["wan_inside_min"], out["wan_inside_max"] = min(q["inside"].values()), max(q["inside"].values())
    for lo, hi in ((3.3, 20), (5, 20), (3.3, 10), (10, 20)):
        a, b = lo / 100, hi / 100
        out[f"step_wan_{lo:g}_{hi:g}"] = step_ratio(wan, 2.0, 4.0, a, b, False)
        out[f"step_kumar_{lo:g}_{hi:g}"] = step_ratio(fig5, 2.0, 4.0, a, b, True)
    out["step_kumar_error"] = step_ratio_error(fig5, 2.0, 4.0, 0.033, 0.20, True, 0.005)
    out["step_copy_fig3"] = step_ratio({2.0: fig5[2.0], 4.0: fig3[1e-3]}, 2.0, 4.0, 0.033, 0.20, True)
    out["step_copy_fig6"] = step_ratio({2.0: fig5[2.0], 4.0: fig6[403.0]}, 2.0, 4.0, 0.033, 0.20, True)
    out["step_wan_min"] = min(out["step_wan_3.3_20"], out["step_wan_5_20"])
    out["step_kumar_max"] = max(out["step_kumar_3.3_20"], out["step_kumar_5_20"])
    out["step_first"] = law_step_ratio(2, 4, 0.033, 0.20, koh_per_unit=cfg.koh_per_unit)
    lam = dict(zip(cfg.k_M, cfg.k_lambda))
    out["step_lambda"] = law_step_ratio(2, 4, 0.033, 0.20, 1.0, 2 / 3) * lam[4.0] / lam[2.0]
    out["step_wan_low"] = step_ratio(wan, 1.0, 2.0, 0.037, 0.102, False)
    t, X = fig5[2.0]
    rate = 100 * np.diff(X) / np.diff(t)
    out["rate_inside_min"], out["rate_inside_max"] = rate.min(), rate.max()
    out["koh_left_inside"] = (2 - 2 * X[-1]) / (2 - 2 * X[0])
    out["hours_wan"] = step_time(*wan[4.0], 0.033, 0.20) / 60
    out["hours_kumar"] = step_time(*with_start(fig6[393.0]), 0.033, 0.20)
    out["hours_ratio"] = out["hours_kumar"] / out["hours_wan"]
    return out, q


# --------------------------------------------------------------------------------------------------------------
# functions to take away


def k_per_repeat_unit(k, rho_molar, rho_kg, m_unit):
    """A surface constant on the count of repeat units.

    Parameters
    ----------
    k : float
        Printed constant, any unit that is per area and proportional to moles of solid.
    rho_molar : float
        Molar density of the solid that the source used together with k, mol/m3. Refused when it counts neither one
        repeat unit nor a chain of 20 to 5000 units.
    rho_kg : float
        Density of the solid, kg/m3.
    m_unit : float
        Molar mass of the repeat unit, kg/mol.

    Returns
    -------
    float
        The constant with moles of repeat units in place of the moles of ``rho_molar``, in the unit of k.
        A factor such as b or lambda that the source writes beside k is not included.
    """
    if not 0.02 <= m_unit <= 1.0:
        raise ValueError("m_unit is the molar mass of the repeat unit in kg/mol (PET: 0.192)")
    if not 300 <= rho_kg <= 5000:
        raise ValueError("rho_kg is the density of the solid in kg/m3")
    if k <= 0 or rho_molar <= 0:
        raise ValueError("k and rho_molar must be positive")
    units = rho_kg / m_unit / rho_molar
    if not (abs(units - 1) < 0.05 or 20 <= units <= 5000):
        raise ValueError(f"rho_molar means {units:.3g} repeat units per mole counted: neither one unit nor a "
                         "chain of 20 to 5000. Is it in mol/m3, not kg/m3?")
    return k * units


def _top(runs, M):
    """Largest conversion measured at both neighbouring charges of M."""
    Ms = np.array(sorted(runs))
    near = {Ms[Ms <= M].max(), Ms[Ms >= M].min()}
    return min(max(runs[m][1]) for m in near)


def hours_wan(X, M, runs, X0=0.0, cfg=Config()):
    """Hours from conversion X0 to X in W's stirred vessel at 120 degC, 15 g of 0.39 mm flakes in 90 mL.

    Eq. 3 with the printed constant of Table 5. ``runs`` is Table 4, ``{M: (min, X)}``: the function raises for a
    charge outside its 1 to 4 mol KOH per unit and for a conversion above what was measured at the
    neighbouring charges.
    """
    if not min(runs) <= M <= max(runs):
        raise ValueError(f"W measured charges from {min(runs):g} to {max(runs):g} mol KOH per unit")
    if not 0 <= X0 < X <= _top(runs, M):
        raise ValueError(f"needs 0 <= X0 < X <= {_top(runs, M):.3f}, the measured range near this charge "
                         "(Table 4 ends there)")
    return float(kt_flat(X, M, X0)) / (cfg.w_k[0] * wan_area(cfg) / cfg.w_volume) / 60


def hours_kumar(X, M, T, runs, X0=0.0, cfg=Config(), g=2 / 3):
    """Hours from conversion X0 to X in K's vessel, 1 g of the 1.0 mm fraction in 10 mL.

    A power of the KOH concentration fitted to Fig. 5 (``runs``, ``{M: (h, X)}``), times k(T)/k(403 K) from the
    printed constants. The function raises outside the measured cases: any charge from 1 to 6 at T = 403 K, any
    T from 383 to 408 K at a charge of 4.
    """
    if not min(runs) <= M <= max(runs) or not min(cfg.k_T) <= T <= max(cfg.k_T):
        raise ValueError("K measured 1 to 6 mol KOH per unit and 383 to 408 K")
    if M != 4 and T != 403:
        raise ValueError("K changed the charge at 403 K only and the temperature at a charge of 4 only")
    if not 0 <= X0 < X <= _top(runs, M):
        raise ValueError(f"needs 0 <= X0 < X <= {_top(runs, M):.3f}, the measured range near this charge")
    fit = fit_law(runs, "power", g, True)
    o = np.argsort(cfg.k_T)
    lnk = np.interp(-1 / T, -1 / np.array(cfg.k_T)[o], np.log(cfg.k_k)[o])
    x, w = np.polynomial.legendre.leggauss(60)
    Y = X0 + (X - X0) * (x + 1) / 2
    kt = np.sum(w / ((M - 2 * Y) ** fit["q"][0] * (1 - Y) ** g)) * (X - X0) / 2
    return float(kt / fit["K"] / np.exp(lnk) * cfg.k_of_T(403.0))
