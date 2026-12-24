"""CO2 absorption into aqueous piperazine: rate constants, CO2 properties and the reactive film (page C2.25).

BR is Bishnoi and Rochelle (2000), DK is Derks et al. (2006), JA is Jassim et al. (2007). Units: kmol, m3, Pa, K, s;
a second-order rate constant is in m3/(kmol s) in the code and quoted in m3/(mol s), a factor 1000 smaller.
The page's defects enter through :class:`Config`; the default is the page's reading of the two papers.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_div, construct_grad, newton)
from pymrm import checks

R_GAS = 8.314        # J/(mol K), the value printed by BR (p. 5538)
ATM = 101325.0       # Pa
T_REF = 298.15       # K


@dataclass(frozen=True)
class Config:
    """Every input that a break row changes; the defaults are the page's reading.

    Attributes
    ----------
    nu : float
        Moles of piperazine per mole of CO2 in DK Eq. 10.
    n2o_analogy : bool
        Convert the printed N2O solubility and diffusivity to CO2 (JA Eqs. 17 to 22).
    exchange : bool
        Give each rate constant the CO2 properties of the other paper.
    dpz, kl, k_eq : float
        Factors on the piperazine diffusivity, the liquid-side coefficient and the equilibrium constant.
    flux40 : float
        Factor on the measured fluxes at 40 C.
    r_power : float
        Exponent of D_PZ/D in the pymrm film only (0.5 in the model).
    stretch : float
        Grid stretching in units of the Hatta number; 0 gives a uniform grid.
    newton_tol : float
        Step tolerance of the pymrm film solve; the backward error must be below ten times this value.
    intercept : bool
        Let the lines of BR's Fig. 12 have an intercept.
    kg_move : float
        Relative change of BR's gas-film coefficient in the test of their 10 % bound.
    rule : float
        Factor of DK's run rule, E_inf > rule x E.
    kl_exp : float
        Exponent of D_water/D in the k_L of the water sets, in the variant where k_L follows the CO2 diffusivity.
    """

    nu: float = 2.0
    n2o_analogy: bool = True
    exchange: bool = False
    dpz: float = 1.0
    kl: float = 1.0
    k_eq: float = 1.0
    flux40: float = 1.0
    r_power: float = 0.5
    stretch: float = 6.0
    newton_tol: float = 1e-9
    intercept: bool = True
    kg_move: float = 0.1
    rule: float = 1.2
    kl_exp: float = 0.5


BASE = Config()


# ---------------------------------------------------------------- printed correlations
def water_properties(T):
    """CO2 in water as BR used it: diffusivity (m2/s, Eq. 4) and distribution coefficient (liquid over gas, Eq. 5)."""
    henry = 1.7107e7 * np.exp(-1886.1 / T) * ATM * 1e-3   # Pa m3/kmol, from atm cm3/mol
    return 0.0240e-4 * np.exp(-2122.0 / T), R_GAS * T * 1e3 / henry


def n2o_to_co2(T):
    """Ratios CO2 over N2O in water of the diffusivity and of the distribution coefficient (JA Eqs. 18, 19, 21, 22)."""
    diffusivity = 2.35e-6 * np.exp(-2119.0 / T) / (5.07e-6 * np.exp(-2371.0 / T))
    solubility = 8.55e6 * np.exp(-2284.0 / T) / (2.82e6 * np.exp(-2044.0 / T))
    return diffusivity, solubility


def k2_bishnoi(T, k25=5.37e4, activation=3.36e4):
    """BR Eq. 23, m3/(kmol s)."""
    return k25 * np.exp(-activation / R_GAS * (1.0 / T - 1.0 / T_REF))


def k2_derks(T):
    """DK abstract: 70 m3/(mol s) at 298.15 K with an activation temperature of 4.1e3 K; m3/(kmol s)."""
    return 7.0e4 * np.exp(-4.1e3 * (1.0 / T - 1.0 / T_REF))


def k_equilibrium(T, cfg=BASE):
    """[PZCOO-][PZH+]/([CO2][PZ]^2), m3/kmol: DK Table 2 at 25 and 40 C, van 't Hoff between and beyond (CHOSEN)."""
    slope = np.log(2.2e4 / 8.0e4) / (1.0 / 313.15 - 1.0 / 298.15)
    return cfg.k_eq * 8.0e4 * np.exp(slope * (1.0 / T - 1.0 / 298.15))


# ---------------------------------------------------------------- enhancement factors
def einf_irreversible(c, ci, r, nu=2.0):
    """DK Eq. 10 with r = sqrt(D_PZ/D): ceiling of the enhancement factor, irreversible reaction."""
    return 1.0 / r + r * c / (nu * ci)


def einf_reversible(c, ci, r, K):
    """DK Eq. B.6 with B.3 to B.5 for an unloaded bulk: the ceiling with the 2:1 equilibrium at the interface."""
    s = np.sqrt(K * ci)                       # C_i = s (c - 2 C_i)
    return 1.0 + r * s * c / (1.0 + 2.0 * s) / ci


def decoursey(Ha, einf):
    """DK Eq. 13, the explicit enhancement factor of DeCoursey (surface renewal)."""
    q = Ha**2 / (2.0 * (einf - 1.0))
    return -q + np.sqrt(q**2 + 2.0 * q * einf + 1.0)


def decoursey_hatta(E, einf):
    """Hatta number for which :func:`decoursey` gives ``E`` (closed form)."""
    return np.sqrt((E**2 - 1.0) * (einf - 1.0) / (einf - E))


def co2_equilibrium(z, ci, K):
    """Equilibrium CO2 over the interface concentration at ``z`` mole CO2 absorbed per mole of piperazine (2:1 reaction)."""
    return z**2 / ((1.0 - 2.0 * z) ** 2 * K * ci)


def one_line_hatta(E, c, ci, r, K=np.inf):
    """Hatta number from the one-line film formula E = Ha sqrt(1 - 2 z_i) (1 - y_s(z_i)), z_i = ci (E - 1)/(r c)."""
    z = ci * (E - 1.0) / (r * c)
    return E / (np.sqrt(1.0 - 2.0 * z) * (1.0 - co2_equilibrium(z, ci, K)))


def one_line_enhancement(Ha, c, ci, r, K=np.inf):
    """Enhancement factor of the one-line film formula (root between 1 and the film ceiling)."""
    top = (1.0 + r * c / (2.0 * ci)) if np.isinf(K) else einf_reversible(c, ci, r, K)
    return brentq(lambda e: np.log(one_line_hatta(e, c, ci, r, K) / Ha), 1.0 + 1e-9, 1.0 + (top - 1.0) * (1 - 1e-12), xtol=1e-12)


# ---------------------------------------------------------------- the film in pymrm
class ReactiveFilm:
    """Steady film with CO2 + 2 PZ = PZCOO- + PZH+, rate k2 [PZ] ([CO2] - [CO2]_eq), unloaded bulk.

    Fields (last axis): y = [CO2]/c_i and w = 2 z, with z the CO2 absorbed per mole of piperazine, so that the free
    piperazine is c (1 - w). x runs from the interface (0) to the bulk (1).

    Parameters
    ----------
    Ha : float
        Hatta number sqrt(k2 c D)/k_L.
    c, ci : float
        Total piperazine and interface CO2 concentration, kmol/m3.
    r : float
        Diffusivity ratio of piperazine and CO2 in the film (sqrt(D_PZ/D), see the page).
    K : float
        Equilibrium constant, m3/kmol; ``inf`` for the irreversible reaction.
    n : int
        Number of cells.
    cfg : Config
        ``stretch`` and ``newton_tol`` are read here.
    """

    def __init__(self, Ha, c, ci, r, K=np.inf, n=200, cfg=BASE):
        self.Ha, self.c, self.ci, self.r, self.K, self.cfg = Ha, c, ci, r, K, cfg
        s = np.linspace(0.0, 1.0, n + 1)
        b = np.arcsinh(cfg.stretch * Ha)
        self.x_f = np.sinh(b * s) / np.sinh(b) if b > 0 else s
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.shape = (n, 2)
        self.gain = ci / (r * c)                    # moles of z per unit of y
        self.per_ci = 0.0 if np.isinf(K) else 1.0 / (4.0 * K * ci)
        # x = 0: y = 1 (gas-liquid equilibrium), dw/dx = 0 (piperazine does not evaporate); x = 1: y = 0, w = 0
        self.bc = ({"a": np.array([[0.0, 1.0]]), "b": np.array([[1.0, 0.0]]), "d": np.array([[1.0, 0.0]])},
                   {"a": 0.0, "b": 1.0, "d": 0.0})
        grad, grad_bc = construct_grad(self.shape, self.x_f, self.x_c, self.bc, axis=0)
        div = construct_div(self.shape, self.x_f, nu=0, axis=0)    # nu = 0: flat film
        self.lap, self.lap_bc = div @ grad, div @ grad_bc

    def residual(self, u):
        """Residual and exact Jacobian; the balances are divided by Ha^2."""
        n, y, w = self.shape[0], u[..., 0], u[..., 1]
        phi, h2, a = 1.0 - w, self.Ha**2, 2.0 * self.gain
        rate = phi * y - self.per_ci * w**2 / phi                  # phi (y - y_eq)
        dw = -y - self.per_ci * (2.0 * w / phi + (w / phi) ** 2)
        g = (self.lap @ u.ravel() + self.lap_bc.toarray().ravel()) / h2
        g += np.stack([-rate, a * rate], axis=-1).ravel()
        block = np.stack([np.stack([-phi, -dw], -1), np.stack([a * phi, a * dw], -1)], -2)
        return g, self.lap / h2 + construct_coefficient_matrix(block, ((n, 2, 1), (n, 1, 2)))

    def initial_guess(self):
        """Exponential CO2 profile with the slope of the one-line formula, and the first integral for w."""
        E = one_line_enhancement(self.Ha, self.c, self.ci, self.r, self.K)
        y = np.exp(-E * self.x_c)
        return np.stack([y, np.clip(2.0 * self.gain * (E * (1.0 - self.x_c) - y), 0.0, 1.0 - 1e-9)], axis=-1)

    def solve(self, guess=None):
        """Solve with ``pymrm.newton``; sets ``u``, the enhancement factor ``E`` and ``z_i`` at the interface."""
        upper = np.broadcast_to(np.array([np.inf, 1.0]), self.shape)
        sol = newton(self.residual, self.initial_guess() if guess is None else guess, tol=self.cfg.newton_tol,
                     backward_tol=10.0 * self.cfg.newton_tol, bounds=(-np.inf, upper), maxfev=60)
        if not sol.success:
            raise RuntimeError(f"film solve: {sol.message}")
        self.u = sol.x
        value, slope, _, _ = compute_boundary_values(self.u, self.x_f, self.x_c, self.bc, axis=0)
        self.E, self.z_i = -float(np.ravel(slope)[0]), 0.5 * float(np.ravel(value)[1])
        return self


def film_enhancement(Ha, c, ci, r, K=np.inf, n=200, cfg=BASE):
    """Enhancement factor and interface loading: Richardson limit of the pymrm film on ``n`` and ``2 n`` cells."""
    a, b = (ReactiveFilm(Ha, c, ci, r ** (2.0 * cfg.r_power), K, m, cfg).solve() for m in (n, 2 * n))
    return (4.0 * b.E - a.E) / 3.0, (4.0 * b.z_i - a.z_i) / 3.0


def film_hatta(E, c, ci, r, K=np.inf, n=100, cfg=BASE):
    """Hatta number for which the pymrm film gives the measured enhancement factor (secant in ln Ha)."""
    x0 = np.log(one_line_hatta(E, c, ci, r, K))
    f0 = np.log(film_enhancement(np.exp(x0), c, ci, r, K, n, cfg)[0] / E)
    x1 = x0 - f0 if f0 != 0.0 else x0 + 1e-6
    for _ in range(12):
        f1 = np.log(film_enhancement(np.exp(x1), c, ci, r, K, n, cfg)[0] / E)
        if abs(f1) < 1e-9:
            return np.exp(x1)
        x0, f0, x1 = x1, f1, x1 - f1 * (x1 - x0) / (f1 - f0)
    raise RuntimeError("the film cannot reach this enhancement factor")


@lru_cache(maxsize=None)
def film_collocation(Ha, c, ci, r, K=np.inf, tol=1e-9):
    """Second route: the piperazine balance integrated by hand, one equation for y, collocation (scipy ``solve_bvp``).

    z = (ci/(r c)) (E (1 - x) - y) turns the film into one second-order equation with the unknown parameter E.
    Returns the enhancement factor and z at the interface.
    """
    g, b = ci / (r * c), np.arcsinh(6.0 * Ha)
    x_of = lambda s: np.sinh(b * s) / np.sinh(b)
    dx = lambda s: b * np.cosh(b * s) / np.sinh(b)
    E0 = one_line_enhancement(Ha, c, ci, r, K)

    def rhs(s, u, p):
        z = np.minimum(g * (p[0] * (1.0 - x_of(s)) - u[0]), 0.5 - 1e-12)
        source = (1.0 - 2.0 * z) * u[0] - (0.0 if np.isinf(K) else z**2 / ((1.0 - 2.0 * z) * K * ci))
        return np.vstack([u[1] * dx(s), Ha**2 * source * dx(s)])

    s = np.linspace(0.0, 1.0, 801)
    y = np.exp(-E0 * x_of(s))
    sol = solve_bvp(rhs, lambda a, e, p: np.array([a[0] - 1.0, a[1] + p[0], e[0]]), s, np.vstack([y, -E0 * y]),
                    p=[E0], tol=tol, max_nodes=200000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(sol.p[0]), float(g * (sol.p[0] - 1.0))


# ---------------------------------------------------------------- the runs of Derks et al.
class Series:
    """One flux series of DK: the runs, the printed parameters and the CO2 properties of the solution.

    Parameters
    ----------
    runs, row : pandas.DataFrame, pandas.Series
        The runs of DK Tables 3 to 5 at one temperature and concentration, and the row of Tables 6 to 9.
    cfg : Config
        The inputs a break row changes.
    """

    def __init__(self, runs, row, cfg=BASE):
        self.cfg, self.row = cfg, row
        self.T, self.c = float(row["T_C"]) + 273.15, float(row["PZ_kmol_m3"])
        self.name = f"{row['T_C']:.0f}C_{self.c:.1f}M"
        self.P = runs["P_CO2_mbar"].to_numpy(float) * 100.0
        self.J = runs["flux_mmol_m2_s"].to_numpy(float) * 1e-6 * (cfg.flux40 if self.T > 310.0 else 1.0)
        fd, fm = n2o_to_co2(self.T) if cfg.n2o_analogy else (1.0, 1.0)
        self.D, self.m = float(row["D_N2O_1e9_m2_s"]) * 1e-9 * fd, float(row["m_N2O"]) * fm
        self.D_pz = float(row["D_PZ_1e9_m2_s"]) * 1e-9 * cfg.dpz
        self.kL = float(row["kL_1e5_m_s"]) * 1e-5 * cfg.kl
        self.K = k_equilibrium(self.T, cfg)
        # the authors' run rule, E_inf > 1.2 E, always with the printed D_PZ and k_L, so that a variant keeps the runs
        r0 = np.sqrt(float(row["D_PZ_1e9_m2_s"]) * 1e-9 / self.D)
        E0 = self.J / (float(row["kL_1e5_m_s"]) * 1e-5 * self.interface(self.P))
        self.margin = einf_irreversible(self.c, self.interface(self.P), r0, cfg.nu) / (cfg.rule * E0) - 1.0
        self.used = self.margin > 0.0
        self.r = np.sqrt(self.D_pz / self.D)
        self.E = self.J / (self.kL * self.interface(self.P))
        self.margin_rev = einf_reversible(self.c, self.interface(self.P), self.r, self.K) / (cfg.rule * self.E) - 1.0

    def interface(self, P, m=None):
        """CO2 concentration in the liquid at the interface, kmol/m3."""
        return (self.m if m is None else m) * P / (R_GAS * self.T * 1e3)

    def k2(self, reversible=False):
        """k2 per run from the measured flux (DK Eqs. 7, 8, 13); ``reversible`` uses the ceiling of DK Eq. B.6."""
        ci = self.interface(self.P)
        top = einf_reversible(self.c, ci, self.r, self.K) if reversible else einf_irreversible(self.c, ci, self.r, self.cfg.nu)
        with np.errstate(invalid="ignore"):
            return np.where(top > self.E, (decoursey_hatta(self.E, top) * self.kL) ** 2 / (self.D * self.c), np.nan)

    def properties(self, water):
        """CO2 diffusivity and distribution coefficient: of water (BR) or of the solution (DK)."""
        return water_properties(self.T) if water != self.cfg.exchange else (self.D, self.m)

    def predicted(self, k2, water, P=None):
        """Flux (kmol/m2/s) from a rate constant and one of the two property sets, DeCoursey with DK Eq. 10."""
        D, m = self.properties(water)
        return absorption_flux(k2, D, m, self.kL, self.D_pz, self.P if P is None else P, self.T, self.c, self.cfg.nu)

    def film_flux(self, k2, water, runs, K=np.inf, n=100):
        """The same flux from the pymrm film for the runs selected by the mask ``runs``."""
        D, m = self.properties(water)
        Ha, r = np.sqrt(k2 * self.c * D) / self.kL, np.sqrt(self.D_pz / D)
        ci = self.interface(self.P[runs], m)
        return self.kL * ci * np.array([film_enhancement(Ha, self.c, a, r, K, n, self.cfg)[0] for a in ci])


def absorption_flux(k2, D, m, kL, D_pz, P, T, c, nu=2.0):
    """CO2 flux into unloaded aqueous piperazine, kmol/(m2 s).

    Parameters
    ----------
    k2 : float
        Second-order rate constant, m3/(kmol s).
    D, m : float
        Diffusivity (m2/s) and distribution coefficient (liquid over gas) of CO2, the pair ``k2`` was reduced with.
    kL, D_pz : float
        Liquid-side mass transfer coefficient, m/s, and diffusivity of piperazine, m2/s.
    P, T, c : float or numpy.ndarray
        CO2 pressure at the interface (Pa), temperature (K), total piperazine (kmol/m3).
    nu : float
        Moles of piperazine per mole of CO2.
    """
    ci = m * P / (R_GAS * T * 1e3)
    return kL * ci * decoursey(np.sqrt(k2 * c * D) / kL, einf_irreversible(c, ci, np.sqrt(D_pz / D), nu))


def convert_k2(k2, D, m, D_new, m_new):
    """Rate constant that gives the same pseudo-first-order flux with another pair of CO2 properties."""
    return k2 * D * m**2 / (D_new * m_new**2)


def load_series(runs, table, cfg=BASE):
    """The eight series of DK as ``{(T_C, c): Series}``, in the order of their tables."""
    return {(int(q["T_C"]), float(q["PZ_kmol_m3"])): Series(
        runs[(runs["T_C"] == q["T_C"]) & (runs["PZ_kmol_m3"] == q["PZ_kmol_m3"])], q, cfg) for _, q in table.iterrows()}


def geometric_mean(a):
    """Exponential of the mean logarithm."""
    return float(np.exp(np.mean(np.log(a))))


SETS = {"BRown": (k2_bishnoi, True), "DKown": (k2_derks, False),
        "BRk2_DKprops": (k2_bishnoi, False), "DKk2_water": (k2_derks, True)}


def flux_table(series, sets=SETS, runs="used"):
    """Predicted over measured flux, geometric mean per series: ``{set: array over the series}``.

    ``runs`` is "used" (the authors' rule), "all", or an upper limit of the pressure in Pa within the rule.
    """
    out = {}
    for name, (k2, water) in sets.items():
        row = []
        for s in series.values():
            ok = np.ones(s.P.size, bool) if runs == "all" else s.used if runs == "used" else s.used & (s.P < runs)
            row.append(geometric_mean((s.predicted(k2(s.T), water) / s.J)[ok]))
        out[name] = np.array(row)
    return out


def rms_log(ratios):
    """Root mean square of the logarithms, in percent."""
    return float(100.0 * np.sqrt(np.mean(np.log(ratios) ** 2)))


def reversibility(series, n=100):
    """Constant with over constant without reversibility, per run, for the film and for the authors' approximate route.

    ``route_error`` is E of the approximate route over E of the reversible film at the same Hatta number, minus 1, in %.
    Runs: E_inf,rev > 1.2 E, the authors' rule with the reversible ceiling.
    """
    ok = series.used & (series.margin_rev > 0.0)
    ci = series.interface(series.P[ok])
    with_eq, without = (np.array([film_hatta(e, series.c, a, series.r, K, n, series.cfg) for e, a in zip(series.E[ok], ci)])
                        for K in (series.K, np.inf))
    route = decoursey(with_eq, einf_reversible(series.c, ci, series.r, series.K)) / series.E[ok] - 1.0
    return {"runs": ok, "film": (with_eq / without) ** 2, "approximate": (series.k2(True) / series.k2())[ok],
            "one_line": one_line_factor(series, ok), "route_error": 100.0 * route}


def one_line_factor(series, ok):
    """The film factor by the one-line formula, 1/(1 - y_s(z_i))^2, at the measured enhancement factors."""
    ci = series.interface(series.P[ok])
    z = ci * (series.E[ok] - 1.0) / (series.r * series.c)
    return (1.0 - co2_equilibrium(z, ci, series.K)) ** -2


# ---------------------------------------------------------------- the reduction of Bishnoi and Rochelle
def _log_mean(a, b):
    return b if abs(a / b - 1.0) < 1e-12 else (a - b) / np.log(a / b)


def interface_pressure(run, kg_factor):
    """Interface pressure of one BR run if the gas-film coefficient were ``kg_factor`` times the printed one.

    CHOSEN reading: flux = k_g times the log-mean of P_in - P_I and P_out - P_I with P_I constant along the wall; P_in
    (not tabulated) follows from the printed row and is then kept.
    """
    drive = run["flux_1e7_kmol_m2_s"] * 1e-7 / (run["kg_1e9_kmol_m2_Pa_s"] * 1e-9)
    p_out, p_i = run["P_out_Pa"], run["P_interface_Pa"]
    if kg_factor == 1.0:
        return p_i
    rise = brentq(lambda d: _log_mean(p_out + d - p_i, p_out - p_i) - drive, -0.999 * (p_out - p_i), 100.0 * drive + 1e3)
    return brentq(lambda p: _log_mean(p_out + rise - p, p_out - p) - drive / kg_factor, -5.0 * p_out,
                  min(p_out, p_out + rise) - 1e-9)


def bishnoi_reduction(runs, kg_factor=1.0, intercept=True, groups="ABCD"):
    """BR's own route: a straight line of flux on P_I per group (Eq. 3, total piperazine, water properties), Eq. 23.

    Returns the four constants (m3/(kmol s)) and the fitted constant at 25 C and activation energy (J/mol).
    """
    k2, T = [], []
    for name, g in runs.groupby("group", sort=True):
        if name not in groups:
            continue
        p = np.array([interface_pressure(q, kg_factor) for _, q in g.iterrows()])
        J = g["flux_1e7_kmol_m2_s"].to_numpy(float) * 1e-7
        slope = np.polyfit(p, J, 1)[0] if intercept else (p @ J) / (p @ p)
        T.append(g["T_C"].mean() + 273.15)
        D, m = water_properties(T[-1])
        k2.append((slope * R_GAS * T[-1] * 1e3 / m) ** 2 / (D * g["PZ_kmol_m3"].iloc[0]))
    fit = np.polyfit(1.0 / np.array(T) - 1.0 / T_REF, np.log(k2), 1)
    return np.array(k2), float(np.exp(fit[1])), float(-fit[0] * R_GAS)


# ---------------------------------------------------------------- the studies behind the claims
FILM_POINTS = (((25, 0.6), 373.0, 550.0), ((25, 0.6), 373.0, 46300.0), ((40, 1.0), 491.0, 640.0), ((40, 1.0), 491.0, 4210.0))
WARM = (40, 1.0)


def _film_cases(series):
    for key, Ha, P in FILM_POINTS:
        s = series[key]
        for tag, K in (("irr", np.inf), ("rev", s.K)):
            yield f"{s.name}_{P:.0f}Pa_{tag}", Ha, s.c, s.interface(P), s.r, K


def study_routes(data, cfg=BASE):
    """pymrm film against collocation at eight points; the collocation keeps the model's diffusivity ratio."""
    out, gap = {}, []
    for name, Ha, c, ci, r, K in _film_cases(load_series(data["runs"], data["table"], cfg)):
        E, _ = film_enhancement(Ha, c, ci, r, K, cfg=cfg)
        reference, _ = film_collocation(Ha, c, ci, r, K)
        gap.append(abs(E / reference - 1.0))
        out[name] = (E, reference)
    return {"c1_route_gap": max(gap), "c1_E_irr": out["25C_0.6M_550Pa_irr"][0], "c1_E_rev": out["25C_0.6M_550Pa_rev"][0],
            "_routes": out}


def study_orders(data, cfg=BASE, ns=(100, 200, 400, 800)):
    """Orders of E at the eight points: from successive differences and against the collocation; round-off companion."""
    own, ref, table = [], [], {}
    floor = {True: [], False: []}
    start, diff = [], []                                           # diff: (ratio, grid difference over E) at 463 mbar
    for name, Ha, c, ci, r, K in _film_cases(load_series(data["runs"], data["table"], cfg)):
        E = [ReactiveFilm(Ha, c, ci, r, K, n, cfg).solve().E for n in ns]
        d = np.abs(np.diff(E))
        e = np.abs(np.array(E) - film_collocation(Ha, c, ci, r, K)[0])
        o1, o2 = np.log2(d[:-1] / d[1:]), np.log2(e[:-1] / e[1:])
        film = ReactiveFilm(Ha, c, ci, r, K, ns[-1], cfg)          # the finest solve again from another start
        guess = film.initial_guess() * np.array([1.05, 0.95])
        change = abs(film.solve(guess).E - E[-1])
        floor[ci > 0.01].append(change / d[-1])                    # above 0.01 kmol/m3: the 463 mbar point
        start.append(change / E[-1])
        if ci > 0.01:
            diff.append((change / d[-1], d[-1] / E[-1]))
        own += list(o1)
        ref += list(o2)
        table[name] = (E, o1, o2)
    return {"c2_order_min": min(own), "c2_order_max": max(own), "c2_ref_order_min": min(ref), "c2_ref_order_max": max(ref),
            "c2_roundoff": max(floor[False]), "c2_start_change": max(start), "_roundoff_463mbar": max(floor[True]),
            "_diff_463mbar": max(diff)[1], "_orders": table}


def study_tables(data, cfg=BASE):
    """The printed reductions rebuilt: DK Tables 6, 7 and 9 and BR Table 5."""
    kov, einf, ratio = [], [], []
    for s in load_series(data["runs"], data["table"], cfg).values():
        q = s.row
        slope = q["slope_mmol_m2_s_mbar"] * 1e-8                      # kmol/(m2 s Pa)
        kov.append((slope * R_GAS * s.T * 1e3 / s.m) ** 2 / s.D / (q["k_ov_table6_1e3_s"] * 1e3))
        einf.append(einf_irreversible(s.c, s.interface(q["P_CO2_table7_mbar"] * 100.0), s.r, cfg.nu) / q["Einf_table7"])
        ok = s.used & (s.margin_rev > 0.0)
        ratio.append((geometric_mean((s.k2(True) / s.k2())[ok]), q["k_ov_rev_table9_1e3_s"] / q["k_ov_DC_table8_1e3_s"]))
    kov, einf, ratio = np.array(kov), np.array(einf), np.array(ratio)
    k2, k25, activation = bishnoi_reduction(data["bishnoi"], 1.0, cfg.intercept)
    rms5 = float(np.sqrt(np.mean(np.log(k2 / (data["table5"]["k2_1e4_m3_kmol_s"].to_numpy(float) * 1e4)) ** 2)))
    return {"c3_table6_dev": 100.0 * np.abs(kov - 1.0).max(), "c3_table7_dev": 100.0 * np.abs(einf - 1.0).max(),
            "c3_table9_gap": np.abs(ratio[:, 0] - ratio[:, 1]).max(), "c3_table5_rms": 100.0 * rms5,
            "_tables": (kov, einf, ratio), "_table5": (k2, k25, activation)}


def study_flux(data, cfg=BASE):
    """The flux table (four sets, eight series) and its variants."""
    series = load_series(data["runs"], data["table"], cfg)
    F = {k: 100.0 * (v - 1.0) for k, v in flux_table(series).items()}
    rms = {k: rms_log(1.0 + v[:7] / 100.0) for k, v in F.items()}
    used = np.concatenate([s.used for s in series.values()])
    margin = np.concatenate([s.margin for s in series.values()])
    every = flux_table(series, runs="all")
    low = flux_table(load_series(data["runs"], data["table"], replace(cfg, dpz=0.8 * cfg.dpz)))
    moved = kg_rows(series, data["bishnoi"], cfg.kg_move)
    out = {"c4_max_dev": np.abs(F["BRown"][:7]).max(), "c4_n_runs": int(used.sum()), "_n_margin": float(np.abs(margin).min()),
           "c4_kg_shift": max(np.abs(v[:7] - F["BRown"][:7]).max() for v in moved.values()),
           "c4_kg_shift_06": max(np.abs(v[:7] - F["BRown"][:7]).max()
                                 for v in kg_rows(series, data["bishnoi"], cfg.kg_move, "BCD").values()),
           "c5_rms_BRmix_kg": rms_log(1.0 + kg_rows(series, data["bishnoi"], cfg.kg_move, water=False)[1.0 - cfg.kg_move][:7] / 100.0),
           "c5_rms_mix_dpz08": rms_log(low["DKk2_water"][:7]), "c5_rms_BR_dpz08": rms_log(low["BRown"][:7]),
           "c5_all_BR": rms_log(every["BRown"][:7]), "c5_all_DK": rms_log(every["DKown"][:7]),
           "c5_all_BRmix": rms_log(every["BRk2_DKprops"][:7]), "c5_all_DKmix": rms_log(every["DKk2_water"][:7]),
           "_flux": F, "_rms": rms, "_kg": moved, "_series": series}
    for k, tag in (("BRown", "BR"), ("DKown", "DK"), ("BRk2_DKprops", "BRmix"), ("DKk2_water", "DKmix")):
        group = "c5" if "mix" in tag else "c4"
        out |= {f"{group}_{tag}_low": F[k][:7].min(), f"{group}_{tag}_high": F[k][:7].max(), f"c5_rms_{tag}": rms[k],
                f"c6_{tag}": F[k][7]}
    out |= {"c5_BRmix_short_low": -out.pop("c5_BRmix_high"), "c5_BRmix_short_high": -out.pop("c5_BRmix_low")}   # shortfalls
    out |= ceiling_and_run_values(series)
    kg_mix = kg_rows(series, data["bishnoi"], cfg.kg_move, water=False)[1.0 - cfg.kg_move]
    out |= warm_values(series[WARM])
    out |= {"c5_mix_kg_short": -kg_mix[:7].max(),
            "c5_rms_BR_kg": rms_log(1.0 + moved[1.0 - cfg.kg_move][:7] / 100.0)}
    return out


def warm_values(s):
    """The 40 C series: the runs the rule keeps, those it leaves out, and all runs, for the matched sets."""
    mean = lambda a: geometric_mean(a) if a.size else np.nan   # noqa: E731
    Dw, mw = s.properties(True)
    D, m = s.properties(False)
    k2 = convert_k2(k2_bishnoi(s.T), Dw, mw, D, m)
    conv = absorption_flux(k2, D, m, s.kL, s.D_pz, s.P, s.T, s.c, s.cfg.nu) / s.J
    out = {"c6_Pmax": s.P[s.used].max() / 100.0, "c6_Pmin_out": s.P[~s.used].min(initial=np.inf) / 100.0,
           "c6_conv": 100.0 * (mean(conv[s.used]) - 1.0)}
    for key, tag in (("BRown", "BR"), ("DKown", "DK")):
        k2, water = SETS[key]
        ratio = s.predicted(k2(s.T), water) / s.J
        out[f"c6_out_{tag}_short"] = 100.0 * (1.0 - mean(ratio[~s.used]))
        out[f"c6_all_{tag}"] = 100.0 * (mean(ratio) - 1.0)
    return out


def run_ratios(series):
    """Predicted over measured flux, run by run, for each set: ``{set: [array per series]}``."""
    return {name: [s.predicted(k2(s.T), water) / s.J for s in series.values()] for name, (k2, water) in SETS.items()}


def ceiling_and_run_values(series):
    """The runs at 20 to 30 C (the seven series): outside the rule, and the rms taken run by run.

    Shortfalls are positive. ``c5_conv_*`` is the BR constant converted with each series' own CO2 properties.
    """
    seven = {k: v for k, v in series.items() if k != WARM}
    used = np.concatenate([s.used for s in seven.values()])
    pressure = np.concatenate([s.P for s in seven.values()]) / 100.0
    ratios = {k: np.concatenate(v) for k, v in run_ratios(seven).items()}
    mean = lambda a: geometric_mean(a) if a.size else np.nan   # noqa: E731  (a defect can leave no run outside)
    short = {k: 100.0 * (1.0 - mean(v[~used])) for k, v in ratios.items()}
    tags = (("BRown", "BR"), ("DKown", "DK"), ("BRk2_DKprops", "BRmix"), ("DKk2_water", "DKmix"))
    out = {f"c5_run_{t}": rms_log(ratios[k][used]) for k, t in tags}
    out |= {f"c5_run_all_{t}": rms_log(ratios[k]) for k, t in tags}
    mixed_outside = [100.0 * (1.0 - mean(r[~s.used])) for r, s in zip(run_ratios(seven)["DKk2_water"], seven.values())]
    conv = []
    for s in seven.values():
        Dw, mw = s.properties(True)
        D, m = s.properties(False)
        k2 = convert_k2(k2_bishnoi(s.T), Dw, mw, D, m)
        conv.append(absorption_flux(k2, D, m, s.kL, s.D_pz, s.P, s.T, s.c, s.cfg.nu) / s.J)
    inside = [abs(geometric_mean(r[s.used]) - 1.0) for r, s in zip(conv, seven.values())]
    for key, tag in (("BRown", ""), ("DKk2_water", "_DK")):     # k_L of the water sets follows D_water/D
        k2, water = SETS[key]
        scaled = []
        for s in seven.values():
            Dw, mw = s.properties(water)
            kL = s.kL * (Dw / s.properties(False)[0]) ** s.cfg.kl_exp
            scaled.append(absorption_flux(k2(s.T), Dw, mw, kL, s.D_pz, s.P, s.T, s.c, s.cfg.nu) / s.J)
        short[tag] = 100.0 * (1.0 - mean(np.concatenate(scaled)[~used]))
    return out | {
        "c5_ceiling_water": short["BRown"], "c5_ceiling_water_DK": short["DKk2_water"],
        "c5_ceiling_water_sqrtD": short[""], "c5_ceiling_water_DK_sqrtD": short["_DK"],
        "c5_ceiling_solution": short["DKown"], "c5_ceiling_solution_BR": short["BRk2_DKprops"],
        "c5_ceiling_n": int((~used).sum()), "c5_n_cold": int(used.size),
        "c5_ceiling_Pmax": pressure[used].max(), "c5_ceiling_Pmin": pressure[~used].min(initial=np.inf),
        "c5_DKmix_out_low": min(mixed_outside), "c5_DKmix_out_high": max(mixed_outside),
        "c5_conv_in_max": 100.0 * max(inside),
        "c5_conv_out": 100.0 * (1.0 - mean(np.concatenate(conv)[~used]))}


def kg_rows(series, bishnoi, move=0.1, groups="ABCD", water=True):
    """The BR row (percent; with the solution properties if ``water`` is False) with k2 refitted for a gas-film coefficient ``1 - move`` and ``1 + move`` times the printed one.

    Only the ratio of the two refits is used: it multiplies BR Eq. 23.
    """
    _, k0, e0 = bishnoi_reduction(bishnoi, 1.0, groups=groups)
    out = {}
    for f in (1.0 - move, 1.0 + move):
        _, k1, e1 = bishnoi_reduction(bishnoi, f, groups=groups)
        k2 = lambda T, k1=k1, e1=e1: k2_bishnoi(T) * k2_bishnoi(T, k1, e1) / k2_bishnoi(T, k0, e0)   # noqa: E731
        out[f] = 100.0 * (flux_table(series, {"BR": (k2, water)})["BR"] - 1.0)
    return out


def study_reversibility(data, cfg=BASE):
    """Reversibility at 40 C: the factor on the constant per run and the flux excess with the reversible film."""
    s = load_series(data["runs"], data["table"], cfg)[WARM]
    q = reversibility(s)
    n_margin = np.abs(np.minimum(s.margin, s.margin_rev)).min()
    irr = {k: 100.0 * (geometric_mean((s.film_flux(k2(s.T), w, s.used) / s.J[s.used])) - 1.0) for k, (k2, w) in SETS.items() if "own" in k}
    rev = {k: 100.0 * (geometric_mean((s.film_flux(k2(s.T), w, s.used, s.K) / s.J[s.used])) - 1.0) for k, (k2, w) in SETS.items() if "own" in k}
    share = [1.0 - np.log1p(rev[k] / 100.0) / np.log1p(irr[k] / 100.0) for k in irr]
    half = k_equilibrium(s.T, replace(cfg, k_eq=0.5 * cfg.k_eq))
    half_share = [1.0 - np.log(geometric_mean(s.film_flux(k2(s.T), w, s.used, half) / s.J[s.used])) / np.log1p(irr[k] / 100.0)
                  for k, (k2, w) in SETS.items() if "own" in k]
    ci, E = s.interface(640.0), film_enhancement(491.0, s.c, s.interface(640.0), s.r, s.K, cfg=cfg)
    return {"c7_film": geometric_mean(q["film"]), "c7_approximate": geometric_mean(q["approximate"]), "c7_n_runs": int(q["runs"].sum()),
            "c7_film_max": q["film"].max(), "c7_route_error_low": q["route_error"].min(), "c7_route_error_high": q["route_error"].max(),
            "c7_route_k2_gap": 100.0 * (geometric_mean(q["approximate"]) / geometric_mean(q["film"]) - 1.0), "c7_one_line_gap": np.abs(q["one_line"] / q["film"] - 1.0).max(),
            "c7_BR_reversible": rev["BRown"], "c7_DK_reversible": rev["DKown"], "c7_share": max(share),
            "c7_share_low_pct": 100.0 * min(share), "c7_share_high_pct": 100.0 * max(share),
            "c7_share_halfK_pct": 100.0 * max(half_share),
            "c7_interface_co2": 100.0 * co2_equilibrium(E[1], ci, s.K), "_n_margin": float(n_margin), "_rev": q, "_warm": s,
            "_irr40": irr}


def solution_at(table, T_C, c):
    """DK's printed solution properties, linear in the concentration between two rows (CHOSEN): D, m of CO2, k_L, D_PZ."""
    q = table[table["T_C"] == T_C].sort_values("PZ_kmol_m3")
    pick = lambda col: float(np.interp(c, q["PZ_kmol_m3"], q[col]))   # noqa: E731
    fd, fm = n2o_to_co2(T_C + 273.15)
    return pick("D_N2O_1e9_m2_s") * 1e-9 * fd, pick("m_N2O") * fm, pick("kL_1e5_m_s") * 1e-5, pick("D_PZ_1e9_m2_s") * 1e-9


def study_reuse(data, cfg=BASE, c=0.8, T_C=25):
    """The reuse advice at 0.8 M and 25 C: BR's constant with the water pair, and converted to the solution pair."""
    T = T_C + 273.15
    D, m, kL, D_pz = solution_at(data["table"], T_C, c)
    Dw, mw = water_properties(T)
    k2 = k2_bishnoi(T)
    k2_new = convert_k2(k2, Dw, mw, D, m) if not cfg.exchange else k2       # the defect: no conversion
    own = lambda P: absorption_flux(k2, Dw, mw, kL, D_pz, P, T, c, cfg.nu)          # noqa: E731
    new = lambda P: absorption_flux(k2_new, D, m, kL, D_pz, P, T, c, cfg.nu)        # noqa: E731
    film = lambda k, Di, mi, P: kL * mi * P / (R_GAS * T * 1e3) * film_enhancement(   # noqa: E731
        np.sqrt(k * c * Di) / kL, c, mi * P / (R_GAS * T * 1e3), np.sqrt(D_pz / Di), cfg=cfg)[0]
    top = checks.find_roots(lambda P: new(P) / own(P) - 1.05, 100.0, 5e4, log=True)["roots"]
    converted = {}
    for conc in (0.6, 1.0, 1.5):
        Ds, ms = solution_at(data["table"], T_C, conc)[:2]
        converted[f"c5_reuse_k2_{round(10 * conc):02d}"] = (convert_k2(k2, Dw, mw, Ds, ms) if not cfg.exchange else k2) / 1e3
    return converted | {"c5_reuse_k2": k2_new / 1e3, "c5_reuse_gap": 100.0 * (new(500.0) / own(500.0) - 1.0),
            "c5_reuse_film_gap": 100.0 * abs(new(500.0) / film(k2_new, D, m, 500.0) - 1.0),
            "c5_reuse_gap_high": 100.0 * (new(46300.0) / own(46300.0) - 1.0), "c5_reuse_P5_mbar": top[0] / 100.0 if top else -1.0,
            "_n_roots": len(top), "_reuse": (T, c, D, m, Dw, mw, kL, D_pz, k2, k2_new, own(500.0), film(k2, Dw, mw, 500.0))}


def study_hatta(data, cfg=BASE):
    """The one-line Hatta number against the film's, reversible and irreversible, at three runs of every series."""
    gap = []
    for s in load_series(data["runs"], data["table"], cfg).values():
        ok = np.where(s.used & (s.margin_rev > 0.0))[0]
        for i in ok[[0, len(ok) // 2, -1]]:
            ci = s.interface(s.P[i])
            for K in (s.K, np.inf):
                gap.append(one_line_hatta(s.E[i], s.c, ci, s.r, K) / film_hatta(s.E[i], s.c, ci, s.r, K, cfg=cfg) - 1.0)
    return {"c7_hatta_gap": 100.0 * np.abs(gap).max(), "c7_hatta_n": len(gap) // 2}


STUDIES = {"routes": study_routes, "orders": study_orders, "tables": study_tables, "flux": study_flux, "reuse": study_reuse,
           "reversibility": study_reversibility, "hatta": study_hatta}


def check_rows(data):
    """The page's value for every row of the check table."""
    out = {}
    series = load_series(data["runs"], data["table"])
    F = flux_table(series)
    for i, s in enumerate(series.values()):
        out["K_k2dc_" + s.name] = geometric_mean(s.k2()[s.used]) / 1e3
        out["D_n_" + s.name] = float(s.used.sum())
        out |= {f"F_{k}_{s.name}": F[k][i] for k in F}
        if s.name != "40C_1.0M":
            ok = s.used & (s.margin_rev > 0.0)
            out["D_hogfactor_" + s.name] = geometric_mean((s.k2(True) / s.k2())[ok])
    warm, test = series[WARM], series[(25, 0.6)]
    for k in ("DKown", "BRown"):
        k2, w = SETS[k]
        out["F40rev_" + k] = geometric_mean(warm.film_flux(k2(warm.T), w, warm.used, warm.K) / warm.J[warm.used])
    ci = warm.interface(640.0)
    out["REV_film_6.40mbar"] = (film_enhancement(491.0, warm.c, ci, warm.r)[0] / film_enhancement(491.0, warm.c, ci, warm.r, warm.K)[0]) ** 2
    ci, (Dw, mw) = test.interface(550.0), water_properties(test.T)
    out |= {"T_m_CO2": test.m, "T_D_CO2": test.D, "T_r": test.r, "T_ci": ci, "T_Dw_BR": Dw, "T_mw_BR": mw,
            "T_wfac": convert_k2(1.0, test.D, test.m, Dw, mw), "T_Einf_eq10": einf_irreversible(test.c, ci, test.r)}
    out["T_E_DeCoursey"] = decoursey(373.0, out["T_Einf_eq10"])
    for tag, K in (("irr", np.inf), ("rev", test.K)):
        out["T_E_" + tag], out["T_zi_" + tag] = film_enhancement(373.0, test.c, ci, test.r, K)
        out["HP_E_" + tag] = film_enhancement(373.0, test.c, test.interface(46300.0), test.r, K)[0]
    return out
