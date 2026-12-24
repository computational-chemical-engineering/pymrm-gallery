"""Feng and Stewart (1973): fluxes of a gas pair in a porous solid with lumped pore radii (page B1.10).

Units: cm, s, atm, mol, K, g; pore radii in Angstrom; permeability in g cm s-2 atm-1 (the paper's unit).
Order of the species: A (light, helium) at ``z = 0``, B (heavy, nitrogen) at ``z = L``. Plate fluxes are
``N L`` in mol cm-1 s-1, so the plate thickness, which the paper does not print, drops out.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_bvp
from scipy.optimize import linprog

from pymrm import NumJac, construct_boundary_value_matrices, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

RG = 82.057            # gas constant, cm3 atm mol-1 K-1
ATM = 1.01325e6        # g cm-1 s-2 per atm
A2 = 1e-16             # cm2 per Angstrom^2
# Molar mass (g/mol), sigma (A), eps/k (K): Bird, Stewart and Lightfoot (2002), Table E.1, p. 864
LJ = {"He": (4.003, 2.576, 10.2), "N2": (28.013, 3.667, 99.8), "H2": (2.016, 2.915, 38.0), "CO2": (44.010, 3.996, 190.0)}
FITS = ("one", "two", "pct")   # Eq. 13; Eq. 15 with m = 2; Eq. 15 with the radii of Eq. 16


@dataclass(frozen=True)
class Config:
    """Every choice of the page; a break row changes one field.

    Attributes
    ----------
    T, pair : temperature (K, CHOSEN) and gas pair (light, heavy).
    ends : mole fraction of the light gas at the two faces (CHOSEN: pure gases).
    geometry : factor in ``beta = geometry * sum W r^2`` (1/8 for a cylinder, Eq. 2).
    graham : exponent of the flux ratio ``(M_A/M_B)^graham`` in the closed form only.
    viscous : factor on the viscous term in the pymrm route only.
    face : "central" or "left", the face concentration of the pymrm route.
    window : (low, high) relative window of the bounds, or "own" (Table III) or "s" (standard error).
    r_factor : largest pore allowed, in units of the largest printed fitted radius of the sample.
    r_basis : "all", the largest radius of the three fits, or "two", the wider radius of Eq. 15.
    n_p, n_r : pressures and radii of the linear programme.
    reference : the printed fit whose computed flux the distributions must follow.
    dp : pressure difference over the plate, as a fraction of the pressure at ``z = L``.
    at : pressure of the plate, "mean" (geometric mean of the range) or "high".
    p_low : lowest pressures that replace printed ones, ((sample, atm), ...).
    regroup : whether ``p_low`` also changes the group of the sample.
    split : value of p_low/p* that divides the samples (CHOSEN).
    knudsen : coefficient of the paper's Eq. 4, cm2 s-1 A-1 (g/mol/K)^0.5.
    power : exponent of the radius in the implied permeability (2, Eq. 10).
    r_limit : largest pore allowed in the ranges, Angstrom, the same for every sample; None uses ``r_factor``.
    common_limit : the ``r_limit`` of the studies with one pore limit for all samples (CHOSEN).
    p_plate : pressure of the plate (atm) that replaces the one of ``at``; None keeps ``at``.
    band15 : factor on the Eq. 15 deviations in the difference that two printed fits are allowed.
    kappa_wide : factor kappa in the largest weight of the pores wider than the 97.7 % radius (1: straight pores
        along the flux).
    """

    T: float = 298.15
    pair: tuple = ("He", "N2")
    ends: tuple = (1.0, 0.0)
    geometry: float = 1 / 8
    graham: float = 0.5
    viscous: float = 1.0
    face: str = "central"
    window: object = (-0.02, 0.02)
    r_factor: float = 2.0
    r_basis: str = "all"
    n_p: int = 10
    n_r: int = 800
    reference: str = "two"
    dp: float = 0.05
    at: str = "mean"
    p_low: tuple = ()
    regroup: bool = False
    split: float = 1.1
    knudsen: float = 9.7e-5
    power: float = 2.0
    r_limit: float = None
    common_limit: float = 12000.0
    p_plate: float = None
    band15: float = 1.0
    kappa_wide: float = 1.0


C0 = Config()


# ---- the samples ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """One row of Tables I and III: the constants of three printed fits and the misfit of Eq. 15."""

    name: str
    fits: dict = field(hash=False)          # key of FITS: (W array, r array in A)
    beta: dict = field(hash=False)          # printed permeability of each fit, nan when none is printed
    Ds: dict = field(hash=False)            # printed effective surface diffusivity of nitrogen, cm2/s, 0 when none
    p: tuple = (1.0, 1.0)
    n: int = 0
    s: float = 0.0
    dev: tuple = (0.0, 0.0)
    flag: bool = False
    corners: dict = field(default_factory=dict, hash=False)   # key of FITS: half units (dW, dr)
    beta14: float = np.nan                  # printed permeability of the Eq. 14 fit, nan when none is printed
    dev13: tuple = (0.0, 0.0)               # largest deviations of Eq. 13 (min, max)
    void: float = np.nan                    # printed void fraction eps of the solid

    @property
    def r_wide(self):
        """Largest of the fitted radii r1, r2 of Eq. 15 (Angstrom)."""
        return float(self.fits["two"][1].max())

    @property
    def r_max(self):
        """Largest radius of the three printed fits (Angstrom)."""
        return float(max(r.max() for _, r in self.fits.values()))


def _half_unit(text):
    return 0.5 * 10.0 ** -len(text.partition(".")[2])


def samples(table1, table3):
    """Join Tables I and III (read as strings) on experimenter and solid; order of Table I."""
    key = lambda t: t.experimenter + " " + t.solid
    t3 = {key(t): t for t in table3.itertuples()}
    num = lambda s: float(s) if isinstance(s, str) and s.strip() else np.nan
    cols = {"one": (["eq13_epskappa"], ["eq13_r1_A"], "eq13"), "two": (["eq15_W1", "eq15_W2"], ["eq15_r1_A", "eq15_r2_A"], "eq15"),
            "pct": (["eq16_W1", "eq16_W2"], ["eq16_r1_A", "eq16_r2_A"], "eq16")}
    out = {}
    for t in table1.itertuples():
        m = t3[key(t)]
        arr = lambda names, f: np.array([f(getattr(t, c)) for c in names])
        out[key(t)] = Sample(
            key(t), {k: (arr(w, float), arr(r, float)) for k, (w, r, _) in cols.items()},
            {k: num(getattr(t, e + "_beta")) for k, (_, _, e) in cols.items()},
            {k: np.nan_to_num(num(getattr(t, e + "_DsN2_cm2_s"))) for k, (_, _, e) in cols.items()},
            (float(m.p_lo_atm), float(m.p_hi_atm)), int(m.N), float(m.s15),
            (float(m.dev15_min_pct) / 100, float(m.dev15_max_pct) / 100), m.s15_Ftest_flag == "1",
            {k: (arr(w, _half_unit), arr(r, _half_unit)) for k, (w, r, _) in cols.items()}, num(t.eq14_beta),
            (float(m.dev13_min_pct) / 100, float(m.dev13_max_pct) / 100),
            float(t.eps_inf))
    if len(out) != 18 or set(out) != set(t3):
        raise ValueError("Tables I and III do not hold the same 18 samples")
    return out


# ---- gas properties and the flux law -------------------------------------------------------------------------------
class Gas:
    """Transport properties of a gas pair (Chapman-Enskog, Bird et al. 2002) and the paper's Eq. 4."""

    def __init__(self, cfg=C0):
        self.T, self.cfg = cfg.T, cfg
        (self.MA, sa, ea), (self.MB, sb, eb) = (LJ[k] for k in cfg.pair)
        if self.MA > self.MB:
            raise ValueError(f"name the lighter gas first: {cfg.pair}")
        t = self.T / np.sqrt(ea * eb)                                                       # BSL Eq. E.2-2, p. 866
        om = 1.06036 / t**0.15610 + 0.19300 / np.exp(0.47635 * t) + 1.03587 / np.exp(1.52996 * t) + 1.76474 / np.exp(3.89411 * t)
        #: p D_AB, cm2 atm s-1 (BSL Eq. 17.3-12, p. 526)
        self.pD = 0.0018583 * np.sqrt(self.T**3 * (1 / self.MA + 1 / self.MB)) / ((0.5 * (sa + sb)) ** 2 * om)
        self.muA, self.muB = self._mu(self.MA, sa, ea), self._mu(self.MB, sb, eb)

    def _mu(self, M, s, e):
        t = self.T / e                                                                      # BSL Eqs. 1.4-14 and E.2-1
        om = 1.16145 / t**0.14874 + 0.52487 / np.exp(0.77320 * t) + 2.16178 / np.exp(2.43787 * t)
        return 2.6693e-5 * np.sqrt(M * self.T) / (s**2 * om)

    def mu(self, x):
        """Viscosity of the mixture, g cm-1 s-1, by Wilke's formula (BSL Eqs. 1.4-15 and 1.4-16, p. 27)."""
        phi = lambda m1, m2, M1, M2: (1 + np.sqrt(m1 / m2) * (M2 / M1) ** 0.25) ** 2 / np.sqrt(8 * (1 + M1 / M2))
        y = 1 - x
        return (x * self.muA / (x + y * phi(self.muA, self.muB, self.MA, self.MB))
                + y * self.muB / (y + x * phi(self.muB, self.muA, self.MB, self.MA)))

    def knudsen(self, r, M):
        """Knudsen diffusivity, cm2/s: the paper's Eq. 4, r in Angstrom."""
        return self.cfg.knudsen * np.asarray(r, float) * np.sqrt(self.T / M)

    def p_star(self, r):
        """Pressure (atm) at which a pore of radius r has D_AK = D_AB for the light gas A."""
        return self.pD / self.knudsen(r, self.MA)

    def unit_flux(self, r, p):
        """``N_A L/c`` (cm2/s) of a unit weight ``W`` of pores of radius r at equal pressure p.

        Closed form of Eq. 3 with ``dp/dl = 0``: then ``sum N_i/D_iK = 0``, so ``N_B/N_A`` is
        ``-sqrt(M_A/M_B)`` in every pore.
        """
        a = 1 - (self.MA / self.MB) ** self.cfg.graham
        D = self.pD / np.asarray(p, float)
        q = D / self.knudsen(r, self.MA)
        x0, xL = self.cfg.ends
        return D / a * np.log((1 + q - a * xL) / (1 + q - a * x0))

    def flux(self, fit, p):
        """``N_A L/c`` of a fit ``(W, r)`` at the equal pressures p."""
        return sum(w * self.unit_flux(r, p) for w, r in zip(*fit))

    def matrix(self, x, p, fit, beta, Ds):
        """Elements of A in ``N = -A dc/dz`` (cm2/s): Eq. 15 with ``dp/dz = R T d(c_A + c_B)/dz``."""
        y, i = 1 - x, p / self.pD
        v = beta * p / self.mu(x)
        a11, a12, a21, a22 = x * v, x * v, y * v, y * v + Ds
        for w, r in zip(*fit):
            f11, f12 = 1 / self.knudsen(r, self.MA) + y * i, -x * i                          # Eq. 7
            f21, f22 = -y * i, 1 / self.knudsen(r, self.MB) + x * i
            det = f11 * f22 - f12 * f21
            a11, a12, a21, a22 = a11 + w * f22 / det, a12 - w * f12 / det, a21 - w * f21 / det, a22 + w * f11 / det
        return a11, a12, a21, a22


def implied_beta(fit, cfg=C0):
    """Permeability of the fitted radii read as real pores: ``sum W r^2/8`` (Eqs. 10 and 11), g cm s-2 atm-1."""
    return float(np.sum(fit[0] * fit[1] ** cfg.power)) * cfg.geometry * A2 * ATM


# ---- range of the permeability that the diffusion fluxes allow --------------------------------------------------------
def beta_range(gas, reference, pressures, window, r_min, r_max, n_r=800, volume=None):
    """Smallest and largest permeability of all pore distributions that keep the flux in a window.

    Linear programme: weights ``W_j >= 0`` on a logarithmic grid of radii, with
    ``1 + low <= sum W_j g(r_j, p)/N_reference(p) <= 1 + high`` at every pressure. Each column is divided by its
    largest entry, because the fluxes and the costs span many decades. ``volume`` is ``(radius, weight)``: the
    pores wider than ``radius`` then hold at most ``weight`` in total.
    """
    r = np.geomspace(r_min, r_max, n_r)
    G = gas.unit_flux(r[None, :], pressures[:, None]) / gas.flux(reference, pressures)[:, None]
    scale = G.max(axis=0)
    cost = r**2 / 8 * A2 * ATM / scale
    A = np.vstack([G / scale, -G / scale])
    b = np.r_[np.full(len(pressures), 1 + window[1]), np.full(len(pressures), -(1 + window[0]))]
    if volume is not None:
        A = np.vstack([A, (r > volume[0]) / scale / volume[1]])
        b = np.r_[b, 1.0]
    out = []
    for sign in (1, -1):
        o = linprog(sign * cost / cost.max(), A_ub=A, b_ub=b, method="highs")
        if o.status != 0:
            raise RuntimeError(f"linear programme: {o.message}")
        out.append(sign * o.fun * cost.max())
    return tuple(out)


def low_pressure(s, cfg):
    """Lowest pressure of a sample: Table III, or the replacement in ``cfg.p_low``."""
    return dict(cfg.p_low).get(s.name, s.p[0])


_RANGES = {}   # results of the linear programmes, keyed on everything they read


def sample_range(s, cfg=C0, gas=None, volume=None):
    """:func:`beta_range` of one sample under a configuration (each distinct programme is solved once)."""
    gas = gas or Gas(cfg)
    window = {"own": s.dev, "s": (-s.s, s.s)}[cfg.window] if isinstance(cfg.window, str) else cfg.window
    p = np.geomspace(low_pressure(s, cfg), s.p[1], cfg.n_p)
    r_min = min(5.0, 0.5 * s.fits["two"][1].min())
    r_max = cfg.r_limit if cfg.r_limit is not None else cfg.r_factor * (s.r_max if cfg.r_basis == "all" else s.r_wide)
    W, r = s.fits[cfg.reference]
    c = gas.cfg
    key = (W.tobytes(), r.tobytes(), p.tobytes(), tuple(window), r_min, r_max, cfg.n_r, c.T, c.pair, c.knudsen, c.graham, c.ends, volume)
    if key not in _RANGES:
        _RANGES[key] = beta_range(gas, (W, r), p, window, r_min, r_max, cfg.n_r, volume)
    return _RANGES[key]


# ---- plate with a pressure difference ---------------------------------------------------------------------------------
class Plate:
    """Steady fluxes of A and B through a plate by finite volumes (pymrm).

    Unknowns: ``c_A`` and ``c_B`` in ``n`` cells, divided by the total concentration at ``z = 0``; shape ``(n, 2)``.
    Pure A (``cfg.ends``) at pressure ``p0`` at ``z = 0``, pure B at ``pL`` at ``z = 1``.
    """

    def __init__(self, n, gas, fit, beta, Ds, p0, pL):
        cfg = gas.cfg
        self.gas, self.law, self.shape, self.p = gas, (fit, beta * cfg.viscous, Ds), (n, 2), (p0, pL)
        z_f = np.linspace(0.0, 1.0, n + 1)
        self.z = 0.5 * (z_f[1:] + z_f[:-1])
        x0, xL = cfg.ends
        q = pL / p0
        # 0 * dc/dn + 1 * c = d at both faces: c_i = x_i p/(R T), scaled
        bc = ({"a": 0, "b": 1, "d": np.array([[x0, 1 - x0]])}, {"a": 0, "b": 1, "d": np.array([[xL * q, (1 - xL) * q]])})
        self.grad, g = construct_grad(self.shape, z_f, self.z, bc)
        self.div = construct_div(self.shape, z_f, nu=0)                       # nu = 0: flat plate
        left, dl = construct_boundary_value_matrices(self.shape, z_f, self.z, bc[0], bound_id=0)
        right, dr = construct_boundary_value_matrices(self.shape, z_f, self.z, bc[1], bound_id=1)
        lower = sps.eye_array(n - 1, n, format="csc")
        upper = sps.eye_array(n - 1, n, k=1, format="csc")
        mean = 0.5 * (lower + upper) if cfg.face == "central" else lower
        self.face = sps.vstack([left, sps.kron(mean, sps.eye_array(2), format="csc"), right], format="csc")
        self.grad_bc = g.toarray().reshape(-1, 1)
        self.face_bc = np.concatenate([dl.toarray().ravel(), np.zeros(2 * (n - 1)), dr.toarray().ravel()]).reshape(-1, 1)
        # the flux through a face reads both neighbouring cells and both species
        self.numjac = NumJac(self.shape, axes_diagonals=[0], axes_blocks=[-1])

    def fluxes(self, c):
        """Scaled fluxes ``N L/c_0`` on the ``n + 1`` faces, shape ``(n + 1, 2)``."""
        c = np.reshape(c, (-1, 1))
        cf = (self.face @ c + self.face_bc).reshape(-1, 2)
        g = (self.grad @ c + self.grad_bc).reshape(-1, 2)
        ct = cf.sum(axis=1)
        a11, a12, a21, a22 = self.gas.matrix(cf[:, 0] / ct, ct * self.p[0], *self.law)
        return -np.stack([a11 * g[:, 0] + a12 * g[:, 1], a21 * g[:, 0] + a22 * g[:, 1]], axis=1)

    def _residual(self, c):
        r, jac = self.numjac(lambda u: (self.div @ self.fluxes(u).reshape(-1, 1)).reshape(self.shape), c.reshape(self.shape))
        return r.reshape(-1, 1), jac

    def solve(self):
        """Newton solve; returns ``(N_A L, N_B L)`` in mol cm-1 s-1."""
        x0, xL = self.gas.cfg.ends
        x = x0 + (xL - x0) * self.z
        q = 1 + (self.p[1] / self.p[0] - 1) * self.z
        o = newton(self._residual, np.stack([x * q, (1 - x) * q], axis=1).reshape(-1, 1), tol=1e-10, maxfev=40, stagnation=True)
        if not o.success:
            raise RuntimeError(f"plate: newton stopped with status {o.status}")
        self.c = o.x.reshape(self.shape)
        N = self.fluxes(self.c)
        self.uneven = float(np.abs(N / N[0] - 1).max())                       # steady flux: the same on every face
        return N[0] * self.p[0] / (RG * self.gas.T)


def plate_fluxes(gas, fit, beta, Ds, p0, pL, n=160):
    """Fluxes extrapolated from ``n`` and ``2 n`` cells (second order, Richardson)."""
    a, b = (Plate(m, gas, fit, beta, Ds, p0, pL).solve() for m in (n, 2 * n))
    return b + (b - a) / 3


def plate_collocation(gas, fit, beta, Ds, p0, pL, tol=1e-10):
    """The same fluxes by collocation (``solve_bvp``), with the two fluxes as unknown parameters."""
    c0, q = p0 / (RG * gas.T), pL / p0
    x0, xL = gas.cfg.ends

    def slopes(c, N):
        ct = c[0] + c[1]
        a11, a12, a21, a22 = gas.matrix(c[0] / ct, ct * p0, fit, beta, Ds)
        det = a11 * a22 - a12 * a21
        return np.array([-(a22 * N[0] - a12 * N[1]) / det, -(a11 * N[1] - a21 * N[0]) / det])

    a = gas.matrix(0.5, 0.5 * (p0 + pL), fit, beta, Ds)
    N = np.array([a[0] - a[1] * q, a[2] - a[3] * q])
    s = np.abs(N).max()
    z = np.linspace(0, 1, 81)
    o = solve_bvp(lambda z, c, N: slopes(c, N * s),
                  lambda u, v, N: np.array([u[0] - x0, u[1] - (1 - x0), v[0] - xL * q, v[1] - (1 - xL) * q]),
                  z, np.array([1 - z, q * z]), p=N / s, tol=tol, max_nodes=50000)
    if o.status != 0:
        raise RuntimeError(f"solve_bvp: {o.message}")
    return np.array(o.p) * s * c0


# ---- the studies: functions of one configuration, used by the results and by the break rows ---------------------------
def groups(S, cfg=C0):
    """``p_low/p*`` of every sample and the names at or below the split."""
    gas = Gas(cfg)
    x = {n: (low_pressure(s, cfg) if cfg.regroup else s.p[0]) / gas.p_star(s.r_wide) for n, s in S.items()}
    return x, [n for n in S if x[n] < cfg.split]


def _split(values, low):
    return max(values[n] for n in low), min(v for n, v in values.items() if n not in low)


def study_implied(S, cfg=C0):
    """R1: implied permeabilities, their ratios, and the two groups."""
    x, low = groups(S, cfg)
    b = {n: {k: implied_beta(s.fits[k], cfg) for k in FITS} for n, s in S.items()}
    ratio = {n: v["two"] / v["one"] for n, v in b.items()}
    spread = {n: max(v.values()) / min(v.values()) for n, v in b.items()}
    big, small = _split(ratio, low)
    big3, small3 = _split(spread, low)
    high = [n for n in S if n not in low]
    noflag = [ratio[n] for n in high if not S[n].flag]
    H = S["Cadle Harshaw"]
    return dict(x=x, low=low, beta=b, ratio=ratio, spread=spread, k4_low_max=big, k4_high_min=small,
                ratio_min=min(ratio.values()), ratio_max=max(ratio.values()),
                spread_low_max=big3, spread_high_min=small3,
                n_ftest_high=sum(S[n].flag for n in high),
                ratio_noflag_min=min(noflag), ratio_noflag_max=max(noflag), n_noflag_high=len(noflag),
                k7_two=b[H.name]["two"] / H.beta["two"], k7_one=b[H.name]["one"] / H.beta["one"], k7_pct=b[H.name]["pct"] / H.beta["pct"])


def ratio_corners(s, cfg=C0):
    """Lowest and highest two-over-one ratio when every printed constant moves by half a unit."""
    def b(k, sign):
        (W, r), (dW, dr) = s.fits[k], s.corners[k]
        return implied_beta((W + sign * dW, r + sign * dr), cfg)
    return b("two", -1) / b("one", 1), b("two", 1) / b("one", -1)


def spread_corners(s, cfg=C0):
    """Lowest and highest largest-over-smallest implied permeability when every constant moves by half a unit."""
    def b(k, sign):
        (W, r), (dW, dr) = s.fits[k], s.corners[k]
        return implied_beta((W + sign * dW, r + sign * dr), cfg)
    pairs = [(a, c) for a in FITS for c in FITS if a != c]
    return max(b(a, -1) / b(c, 1) for a, c in pairs), max(b(a, 1) / b(c, -1) for a, c in pairs)


def flux_gaps(S, cfg=C0, n_p=200):
    """One-radius over two-radius flux at equal pressure against what the printed deviations of the two fits allow.

    Returns per sample the gap at the lowest pressure and whether it leaves the allowed band at some pressure of the
    range. ``S[n].dev`` is that of Eq. 15; ``DEV13`` holds Eq. 13.
    """
    gas = Gas(cfg)
    out = {}
    for n, s in S.items():
        p = np.geomspace(*s.p, n_p)
        gap = gas.flux(s.fits["one"], p) / gas.flux(s.fits["two"], p) - 1
        lo13, hi13 = s.dev13
        lo, hi = (1 + lo13) / (1 + cfg.band15 * s.dev[1]) - 1, (1 + hi13) / (1 + cfg.band15 * s.dev[0]) - 1
        out[n] = dict(first=float(gap[0]), outside=bool(np.any((gap < lo) | (gap > hi))), allowed=max(-lo, hi))
    return out


def study_gaps(S, cfg=C0):
    """The gaps of :func:`flux_gaps`.

    ``n_gap_outside`` leaves out Cadle's solids: for them Table I prints the constants of the Table II fits, not those
    behind Table III (note b).
    """
    g = flux_gaps(S, cfg)
    return dict(gap_g3b=-100 * g["Haynes G-3B(2R)"]["first"], gap_g35=-100 * g["Haynes G-35(3R)"]["first"],
                allow_g35=100 * g["Haynes G-35(3R)"]["allowed"],
                n_gap_outside=sum(v["outside"] for n, v in g.items() if not n.startswith("Cadle")))


def study_range(S, cfg=C0, only=None):
    """R2: the range of every sample and the split between the two groups."""
    gas = Gas(cfg)
    _, low = groups(S, cfg)
    rng = {n: sample_range(s, cfg, gas) for n, s in S.items()}
    span = {n: b / a for n, (a, b) in rng.items()}
    big, small = _split(span, low)
    return dict(range=rng, span=span, k5_low_max=big, k5_high_min=small, span_min=min(span.values()), span_max=max(span.values()),
                n_ten=sum(v >= 10 for v in span.values()))


HARSHAW_TABLE_II = (-0.064, 0.102)   # Table II (p. 145): largest helium deviations of Eq. 15, 52 data, flow runs included


def study_harshaw(S, cfg=C0, p_low=1.0, r_max=1e4, n_r=1500, window=None):
    """The Harshaw bounds with its own printed deviations and pores from 10 Angstrom up to ``r_max``."""
    s = S["Cadle Harshaw"]
    return beta_range(Gas(cfg), s.fits["two"], np.geomspace(p_low, s.p[1], 10), window or s.dev, 10.0, r_max, n_r)


def plate_ratio(s, cfg=C0, gas=None, route=plate_fluxes):
    """Helium flux of the two-radius fit with its own implied permeability over that with the one-radius one.

    Radii, weights and gas are the same in both; only the permeability changes. No surface diffusion.
    """
    gas = gas or Gas(cfg)
    p = cfg.p_plate or (np.sqrt(s.p[0] * s.p[1]) if cfg.at == "mean" else s.p[1])
    N = [route(gas, s.fits["two"], implied_beta(s.fits[k], cfg), 0.0, p * (1 + cfg.dp), p) for k in ("two", "one")]
    return float(N[0][0] / N[1][0])


def study_plate(S, cfg=C0):
    """R3: :func:`plate_ratio` of every sample and the split."""
    gas = Gas(cfg)
    _, low = groups(S, cfg)
    v = {n: plate_ratio(s, cfg, gas) for n, s in S.items()}
    big, small = _split(v, low)
    return dict(plate=v, k6_low_max=big, k6_high_min=small, plate_max=max(v.values()))


def study_cunningham(S, cfg=C0):
    """The pressure of Cunningham's plate and its factor with that plate at 5 atm."""
    s = S[CUNNINGHAM]
    p = cfg.p_plate or (np.sqrt(s.p[0] * s.p[1]) if cfg.at == "mean" else s.p[1])
    return dict(cun_plate_p=p, cun_plate_5=plate_ratio(s, replace(cfg, p_plate=5.0)))


def harshaw_plate(S, gas, p=10.0, dp=0.1, route=plate_fluxes):
    """Harshaw with all printed constants of Eq. 15 at ``p + dp`` (helium side) and ``p``."""
    s = S["Cadle Harshaw"]
    return route(gas, s.fits["two"], s.beta["two"], s.Ds["two"], p + dp, p)


def low_pressure_moment(gas, fit, f=1e-3):
    """Permeability read from the first pressure correction of the flux at ``f p*``, over the implied one.

    For ``p -> 0``: ``N_A L/c = sum W D_AK - (1 + sqrt(M_A/M_B)) p/(2 p D_AB) sum W D_AK^2 + ...`` (pure gases at the
    faces), and ``D_AK^2`` is proportional to ``r^2``, as the permeability is.
    """
    p = f * gas.p_star(fit[1].max())
    knudsen = float(np.sum(fit[0] * gas.knudsen(fit[1], gas.MA)))
    second = 2 * gas.pD / p * (knudsen - gas.flux(fit, p)) / (1 + np.sqrt(gas.MA / gas.MB))
    return second * fit[1][-1] ** 2 / gas.knudsen(fit[1][-1], gas.MA) ** 2 / 8 * A2 * ATM / implied_beta(fit)


def study_numerics(S, cfg=C0):
    """Validation: route gaps of the plate, the closed form at equal pressure, and the orders."""
    gas, exact = Gas(cfg), Gas(replace(cfg, viscous=1.0))       # the collocation route never sees a pymrm defect
    s = S["Cadle Harshaw"]
    gap = {p: np.abs(harshaw_plate(S, gas, p) / harshaw_plate(S, exact, p, route=plate_collocation) - 1) for p in (1.0, 10.0, 65.0)}
    plates, iso = [], []
    for t in S.values():
        p = np.sqrt(t.p[0] * t.p[1])
        for k in ("two", "one"):
            a = (t.fits["two"], implied_beta(t.fits[k]), 0.0, 1.05 * p, p)
            plates.append(np.abs(plate_fluxes(gas, *a) / plate_collocation(exact, *a) - 1).max())
        N = plate_fluxes(gas, t.fits["two"], implied_beta(t.fits["two"]), 0.0, p, p)[0]
        iso.append(abs(gas.flux(t.fits["two"], p) * p / (RG * gas.T) / N - 1))
    uneven = []

    def solve(n):
        q = Plate(n, gas, s.fits["two"], s.beta["two"], s.Ds["two"], 10.1, 10.0)
        N = q.solve()
        uneven.append(q.uneven)
        return N

    o = observed_orders(solve, (80, 160, 320, 640))
    v, ref = np.array(o["values"]), harshaw_plate(S, exact, route=plate_collocation)
    err = np.abs(v / ref - 1)
    orders, to_ref = np.array(o["orders"]), np.log2(err[:-1] / err[1:])
    return dict(k1_gap_he=gap[10.0][0], k1_gap_n2=gap[10.0][1], k1_gap_siblings=max(gap[1.0].max(), gap[65.0].max()),
                k1_gap_plates=max(plates), k2_gap=max(iso), k3_order_min=orders.min(), k3_order_max=orders.max(),
                k3_ref_min=to_ref.min(), k3_ref_max=to_ref.max(), k3_roundoff=max(uneven) / np.abs(v[-1] / v[-2] - 1).min())


def study_c46(S, cfg=C0, n=320):
    """Route gap of the C-46 plates of R3 on ``n`` and ``2 n`` cells, the largest of the two."""
    gas, exact = Gas(cfg), Gas(replace(cfg, viscous=1.0))
    t = S["Haynes C-46"]
    p = np.sqrt(t.p[0] * t.p[1])
    out = []
    for k in ("two", "one"):
        a = (t.fits["two"], implied_beta(t.fits[k]), 0.0, 1.05 * p, p)
        out.append(np.abs(plate_fluxes(gas, *a, n=n) / plate_collocation(exact, *a) - 1).max())
    return max(out)


WINDOWS = {"1 %": (-0.01, 0.01), "2 %": (-0.02, 0.02), "5 %": (-0.05, 0.05), "s": "s", "own": "own"}
R_FACTORS = (1.0, 2.0, 5.0)


def study_windows(S, cfg=C0):
    """The split of R2 for 15 combinations of flux window and largest pore."""
    t = {(w, f): study_range(S, replace(cfg, window=v, r_factor=f, n_r=400)) for w, v in WINDOWS.items() for f in R_FACTORS}
    return {k: (v["k5_low_max"], v["k5_high_min"]) for k, v in t.items()}


LIMITS = (12000.0, 20000.0, 65000.0, 100000.0)   # one pore limit for all samples, Angstrom
CUNNINGHAM = "Cunningham Solid 1"


def study_common(S, cfg=C0):
    """The ranges with one largest pore (``cfg.common_limit``) for all samples."""
    q = study_range(S, replace(cfg, r_limit=cfg.common_limit))
    _, low = groups(S, cfg)
    span = q["span"]
    wide = {n: v for n, v in span.items() if v >= 10}
    low_wide = [span[n] for n in low if n in wide]
    high = [v for n, v in span.items() if n not in low]
    return dict(common_cun=span[CUNNINGHAM], common_wide_min=min(wide.values()), common_low_max=max(span[n] for n in low),
                common_low_wide_min=min(low_wide) if low_wide else np.nan, common_high_min=min(high),
                common_high_max=max(high), n_common_wide=len(wide), n_common_low_wide=len(low_wide))


BEYOND = 0.023   # share of the pore volume wider than the second radius of Eq. 16 (1 - 0.977)


def volume_limit(s, cfg=C0):
    """``(radius, weight)``: the 97.7 % radius of Table I and the largest weight that the pores above it can hold."""
    return float(s.fits["pct"][1][1]), float(cfg.kappa_wide * BEYOND * s.void)


def over_volume(s, cfg=C0):
    """Weight of the printed two-radius fit above the 97.7 % radius over the largest weight of :func:`volume_limit`."""
    radius, weight = volume_limit(s, cfg)
    W, r = s.fits["two"]
    return float(W[r > radius].sum() / weight)


def study_volume(S, cfg=C0):
    """The ranges with one largest pore, when the pores above the 97.7 % radius also fit in the printed pore volume.

    Cunningham's Solid 1 is left out: its 97.7 % radius is larger than ``cfg.common_limit``.
    """
    gas, span = Gas(cfg), []
    for n, s in S.items():
        if n != CUNNINGHAM:
            lo, hi = sample_range(s, replace(cfg, r_limit=cfg.common_limit), gas, volume_limit(s, cfg))
            span.append(hi / lo)
    return dict(volume_min=min(span), volume_max=max(span))


def study_common_split(S, cfg=C0):
    """The split of R2 for every flux window and one pore limit for all samples."""
    t = {(w, lim): study_range(S, replace(cfg, window=v, r_limit=lim, n_r=400)) for w, v in WINDOWS.items() for lim in LIMITS}
    return {k: (v["k5_low_max"], v["k5_high_min"]) for k, v in t.items()}


#: a solid of three pore sizes (weights, radii in Angstrom) on which the reuse advice is tried
SYNTHETIC = (np.array([0.1, 0.02, 0.003]), np.array([100.0, 1000.0, 8000.0]))
#: a little weight at a radius (Angstrom) that the limit of the advice misses
MISSED = (2e-4, 4e4)


def study_advice(S, cfg=C0):
    """The advice tried: runs from p*/10 to p* of the widest pore, pores up to it, fluxes within ``cfg.window``.

    ``synth_*``: the solid ``SYNTHETIC``, its true flux as the reference. ``scan01_common_max``: all samples with one
    widest pore ``cfg.common_limit``, lowest pressure a tenth of its p*.
    """
    gas = Gas(cfg)
    W, r = SYNTHETIC
    p = gas.p_star(r.max())
    lo, hi = beta_range(gas, SYNTHETIC, np.geomspace(0.1 * p, p, cfg.n_p), cfg.window, 5.0, r.max(), cfg.n_r)
    true = implied_beta(SYNTHETIC, cfg)
    q = 0.1 * gas.p_star(cfg.common_limit)
    v = [sample_range(s, replace(cfg, r_limit=cfg.common_limit, p_low=((n, q),)), gas) for n, s in S.items()]
    # the same runs stopped at p* of the widest pore
    narrow = [sample_range(replace(s, p=(q, 10 * q)), replace(cfg, r_limit=cfg.common_limit, p_low=()), gas) for s in S.values()]
    # the synthetic solid with a little pore wider than the assumed limit
    wide = (np.r_[W, MISSED[0]], np.r_[r, MISSED[1]])
    a, z = beta_range(gas, wide, np.geomspace(0.1 * p, p, cfg.n_p), cfg.window, 5.0, r.max(), cfg.n_r)
    missed = implied_beta(wide, cfg)
    return dict(synth_span=hi / lo, synth_low=lo / true, synth_high=hi / true, scan01_common_max=max(b / a for a, b in v),
                narrow_max=max(b / a for a, b in narrow), missed_low=a / missed, missed_high=z / missed,
                p_tenth=q, p_widest=10 * q)


def scan_p_star(S, cfg=C0, f=1.0):
    """Range (largest over smallest permeability) of all samples when the lowest pressure is ``f p*`` of each."""
    gas = Gas(cfg)
    v = [sample_range(s, replace(cfg, p_low=((n, f * gas.p_star(s.r_wide)),)), gas) for n, s in S.items()]
    return np.array([b / a for a, b in v])


def study_scan(S, cfg=C0):
    """Smallest and largest range at ``p*`` and at ``p*/10``."""
    a, b = scan_p_star(S, cfg, 1.0), scan_p_star(S, cfg, 0.1)
    return dict(scan1_min=a.min(), scan1_max=a.max(), scan01_min=b.min(), scan01_max=b.max())


def study_change(S, cfg=C0):
    """One change at a time: another lowest pressure for two samples."""
    out = {}
    for key, name, ps in (("cun", "Cunningham Solid 1", (0.1, 0.3)), ("har", "Cadle Harshaw", (0.1, 0.01))):
        for p in ps:
            a, b = sample_range(S[name], replace(cfg, p_low=((name, p),)))
            out[f"{key}_{p:g}"] = b / a
    return out


def study_bounds(S, cfg=C0, p_low=None, widen=1.0):
    """Harshaw ranges in 1e-6 g cm s-2 atm-1.

    ``k8_*``: printed deviations of Table III, pores up to 1e4 Angstrom, lowest pressure 1, 0.1 and 0.01 atm. ``har_*``:
    the common window and largest pore of R2. ``har_wide_*``: the same pores with the helium deviations of Table II.
    ``p_low`` replaces the lowest pressures; ``widen`` multiplies the two printed windows.
    """
    s, out = S["Cadle Harshaw"], {}
    own, wide = ((widen * a, widen * b) for a, b in (s.dev, HARSHAW_TABLE_II))
    for t, p in (("", 1.0), ("_01", 0.1), ("_001", 0.01)):
        a, b = study_harshaw(S, cfg, p_low=p_low or p, r_max=1e4, n_r=4000 if t == "" else 1500, window=own)
        out["k8_min" + t], out["k8_max" + t] = 1e6 * a, 1e6 * b
    ends = replace(cfg, p_low=((s.name, p_low),) if p_low else ())
    for t, w in (("har", cfg.window), ("har_wide", wide)):
        a, b = sample_range(s, replace(ends, window=w))
        out[t + "_min"], out[t + "_max"] = 1e6 * a, 1e6 * b
    return out


def study_flips(S, cfg=C0):
    """Where a verdict changes: the temperature at which Foster Solid 2 starts at p*, and the pressure difference
    at which the smallest plate ratio of the fourteen samples reaches 1.04."""
    f2, g3 = S["Foster Solid 2"], S["Haynes G-3B(2R)"]
    T = find_roots(lambda T: f2.p[0] / Gas(replace(cfg, T=T)).p_star(f2.r_wide) - 1, 200.0, 600.0)["roots"]
    d = find_roots(lambda d: plate_ratio(g3, replace(cfg, dp=d)) - 1.04, 0.005, 0.1, n_scan=8, xtol=1e-9)["roots"]
    if len(T) != 1 or len(d) != 1:
        raise RuntimeError("expected exactly one crossing")
    at = study_plate(S, replace(cfg, dp=d[0]))
    cross = []
    for s in S.values():
        roots = find_roots(lambda t, s=s: s.p[0] / Gas(replace(cfg, T=t)).p_star(s.r_wide) - cfg.split, 100.0, 2000.0)["roots"]
        cross.extend(roots)
    T_lo, T_hi = max(t for t in cross if t < cfg.T), min(t for t in cross if t > cfg.T)
    return dict(flip_T=T[0], flip_dp=d[0], flip_smallest=at["k6_high_min"], flip_T_lo=T_lo, flip_T_hi=T_hi)


READINGS = {"273.15 K": dict(T=273.15), "323.15 K": dict(T=323.15), "faces 0.9 and 0.1 helium": dict(ends=(0.9, 0.1)),
            "flux of the one-radius fit": dict(reference="one"), "flux of the fit with Eq. 16 radii": dict(reference="pct"),
            "6 pressures": dict(n_p=6), "20 pressures": dict(n_p=20), "pores to 2 x r2 of Eq. 15": dict(r_basis="two")}
OTHER_GASES = {"H2 and N2, 298 K": dict(pair=("H2", "N2")), "N2 and CO2, 298 K": dict(pair=("N2", "CO2")),
               "He and N2, 773 K": dict(T=773.15), "H2 and N2, 773 K": dict(pair=("H2", "N2"), T=773.15),
               "N2 and CO2, 773 K": dict(pair=("N2", "CO2"), T=773.15)}


def run(S, cfg=C0, names=(), p_low=None, widen=1.0, f=1e-3):
    """Claim values of the named studies under one configuration (the baseline and every break row call this)."""
    v, gas = {}, Gas(cfg)
    if "implied" in names:
        q = study_implied(S, cfg)
        x_in, x_out = [q["x"][n] for n in q["low"]], [q["x"][n] for n in S if n not in q["low"]]
        corner = {n: ratio_corners(s, cfg) for n, s in S.items()}
        one = [n for n, s in S.items() if n not in q["low"] and s.p[0] / gas.p_star(s.fits["one"][1][0]) < cfg.split]
        v.update({k: q[k] for k in ("k4_low_max", "k4_high_min", "k7_two", "k7_one", "k7_pct", "ratio_min", "ratio_max", "spread_low_max", "spread_high_min",
                                     "n_ftest_high", "n_noflag_high", "ratio_noflag_min", "ratio_noflag_max")})
        three = {n: spread_corners(s, cfg) for n, s in S.items()}
        v.update(spread_corner_low_max=max(three[n][1] for n in q["low"]), spread_corner_high_min=min(three[n][0] for n in S if n not in q["low"]))
        v.update(study_gaps(S, cfg))
        v.update(ratio_low_max=q["k4_low_max"], ratio_high_min=q["k4_high_min"], n_low=len(q["low"]), n_high=18 - len(q["low"]), x_low_max=max(x_in), x_high_min=min(x_out),
                 corner_low_max=max(corner[n][1] for n in q["low"]), corner_high_min=min(corner[n][0] for n in S if n not in q["low"]),
                 pstar_r=gas.p_star(1.0), pstar_r_273=Gas(replace(cfg, T=cfg.T - 25)).p_star(1.0), pstar_r_323=Gas(replace(cfg, T=cfg.T + 25)).p_star(1.0),
                 n_one_radius=len(one), beta_har_two=1e6 * q["beta"]["Cadle Harshaw"]["two"], beta_har_one=1e6 * q["beta"]["Cadle Harshaw"]["one"],
                 beta_har_pct=1e6 * q["beta"]["Cadle Harshaw"]["pct"])
    if "range" in names:
        q = study_range(S, cfg)
        v.update({k: q[k] for k in ("k5_low_max", "k5_high_min", "span_min", "span_max", "n_ten")}, span_low_max=q["k5_low_max"], span_high_min=q["k5_high_min"],
                 n_one_outside=sum(not a <= implied_beta(S[n].fits["one"], cfg) <= b for n, (a, b) in q["range"].items()))
    if "plate" in names:
        q = study_plate(S, cfg)
        v.update(study_cunningham(S, cfg))
        v.update({k: q[k] for k in ("k6_low_max", "k6_high_min", "plate_max")}, plate_low_max=q["k6_low_max"], plate_high_min=q["k6_high_min"])
    if "windows" in names:
        q = study_windows(S, cfg)
        v.update(n_window_fail=sum(a >= b for a, b in q.values()), own1_low_max=q["own", 1.0][0], own1_high_min=q["own", 1.0][1],
                 s1_low_max=q["s", 1.0][0], s1_high_min=q["s", 1.0][1])
    if "readings" in names:
        q = [study_range(S, replace(cfg, **k)) for k in READINGS.values()]
        v.update(n_read_split=sum(t["k5_low_max"] < t["k5_high_min"] for t in q), read_ratio_min=min(t["k5_high_min"] / t["k5_low_max"] for t in q),
                 r2_low_max=q[-1]["k5_low_max"], r2_high_min=q[-1]["k5_high_min"])
    if "scan" in names:
        q = [scan_p_star(S, replace(cfg, **k), 0.1).max() for k in OTHER_GASES.values()]
        v.update(study_scan(S, cfg), other01_max=max(q), scan1_r2_max=scan_p_star(S, replace(cfg, r_basis="two"), 1.0).max())
    if "common" in names:
        v.update(study_common(S, cfg))
        v.update(study_volume(S, cfg))
        t = study_common_split(S, cfg)
        v.update(n_common_fail=sum(a >= b for a, b in t.values()))
    if "advice" in names:
        v.update(study_advice(S, cfg))
    if "c46" in names:
        v.update(k1_gap_c46_fine=study_c46(S, cfg))
    if "moment" in names:
        v["moment_gap"] = max(abs(low_pressure_moment(gas, s.fits["two"], f) - 1) for s in S.values())
    for name, study in (("numerics", study_numerics), ("change", study_change), ("flips", study_flips)):
        if name in names:
            v.update(study(S, cfg))
    if "bounds" in names:
        v.update(study_bounds(S, cfg, p_low, widen))
    return {k: (int(x) if isinstance(x, (int, np.integer)) else float(x)) for k, x in v.items()}


def tag(name):
    """Sample name as in the check table."""
    return "_".join("".join(ch if ch.isalnum() else " " for ch in name).split())


def check_rows(S, R1, R2, R3):
    """Every row of ``data/check_values.csv`` from the page's functions."""
    g, u = Gas(C0), 1e6
    H, Z, C = (S[k] for k in ("Cadle Harshaw", "Haynes Zn-0103T", "Haynes C-20"))
    v = dict(pD_HeN2_cm2atm_s=g.pD, mu_He_poise=g.muA, mu_N2_poise=g.muB, mu_mix_x05_poise=g.mu(0.5), DK_He_100A_cm2_s=g.knudsen(100.0, g.MA))
    for p in (1, 10, 65):
        v[f"harshaw_eq15_NHeL_over_c_{p}atm"] = g.flux(H.fits["two"], p)
        v[f"plate_harshaw_{p}atm_dp0.1_NHeL"], v[f"plate_harshaw_{p}atm_dp0.1_NN2L"] = harshaw_plate(S, g, p)
    for t, s in (("harshaw", H), ("zn0103t", Z), ("c20", C)):
        for e, k in (("13", "one"), ("15", "two"), ("16", "pct")):
            v[f"beta_{t}_eq{e}"] = u * R1["beta"][s.name][k]
    v.update(beta_ratio_two_over_one_min=R1["ratio_min"], beta_ratio_two_over_one_max=R1["ratio_max"], beta_ratio_two_over_one_zn=R1["ratio"][Z.name])
    v["bound_harshaw_min"] = u * study_harshaw(S, n_r=4000)[0]
    for rm in (2563, 10000, 100000):
        v[f"bound_harshaw_max_rmax_{rm}"] = u * study_harshaw(S, r_max=rm)[1]
    for lo in (0.1, 0.01):
        a, b = study_harshaw(S, p_low=lo)
        v[f"bound_harshaw_min_plo_{lo:g}"], v[f"bound_harshaw_max_plo_{lo:g}"] = u * a, u * b
    for n in S:
        t = tag(n)
        v.update({f"beta1_{t}": R1["beta"][n]["one"], f"beta2_{t}": R1["beta"][n]["two"], f"beta_ratio_{t}": R1["ratio"][n],
                  f"p_lo_over_pstar_{t}": R1["x"][n], f"lp_min_{t}": R2["range"][n][0], f"lp_max_{t}": R2["range"][n][1],
                  f"plate_ratio_He_{t}": R3["plate"][n]})
    return v
