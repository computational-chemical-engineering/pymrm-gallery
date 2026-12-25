"""Packed-bed membrane reactor for autothermal reforming of methane (Tiemersma et al. 2006), page H1.11.

One dimension with axial dispersion: six weight fractions, the temperature and the total mass flux in every cell of a
finite-volume grid, solved as one system with pymrm. Beside it: the adiabatic equilibrium temperature of a feed (the
"level"), plug flow, a collocation route for the first millimetres, and the tube with oxygen fed in stages.

Species order: CH4, O2, H2O, CO, H2, CO2. Reactions: combustion, steam reforming, water-gas shift.
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import NewtonBreakdown, NumJac, construct_div, construct_grad, interp_cntr_to_stagg, newton
from pymrm.checks import check_jacobian, find_roots
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

KELVIN = 273.15
R = 8.314462618  # J/(mol K)
SPECIES = ("CH4", "O2", "H2O", "CO", "H2", "CO2")
CH4, O2, H2O, CO, H2, CO2 = range(6)
M = np.array([16.043, 31.998, 18.015, 28.010, 2.016, 44.010]) * 1e-3  # kg/mol
NU = np.array([[-1, -2, 2, 0, 0, 1], [-1, 0, -1, 1, 3, 0], [0, 0, -1, -1, 1, 1]], float)
ATOMS = np.array([[1, 0, 0, 1, 0, 1], [4, 0, 2, 0, 2, 0], [0, 2, 1, 1, 0, 2]], float)  # C, H, O

# Table 3 (p. 1606): mol, bar, kg catalyst, s; energies in J/mol
K1A, K1B, E1 = 8.11e5, 6.82e5, 86.0e3
K2, E2 = 2.62e5, 106.9e3
K3, E3 = 2.45e2, 54.5e3
KC, HC = 1.26e-1, -27.3e3
KO, HO = 7.87e-7, -92.8e3
# Table 4 (p. 1606)
Q_PD, E_PD, D_MEM = 1.7e-10, 6.17e3, 4.5e-6
# Table 7 (p. 1608)
T_FEED, P_OUT, PHI = 873.15, 1.013, 1e-5  # K, bar, kg/s
O2_CH4, H2O_CH4 = 0.379, 1.621
EPS, RHO_S, D_P, D_T, L_T = 0.43, 2000.0, 500e-6, 0.01, 0.6
P_DROP = 0.17  # bar, p. 1610
AREA = np.pi * D_T**2 / 4
T_LIMIT = 973.15  # K, 700 C


class Thermo:
    """Enthalpy, entropy and heat capacity of the ideal gases from NIST Shomate rows.

    Parameters
    ----------
    table : pandas.DataFrame
        Columns ``species, T_min_K, T_max_K, A..G``; every temperature range of the six species.
    """

    def __init__(self, table):
        rows = [table[table.species == s].sort_values("T_max_K") for s in SPECIES]
        k = max(map(len, rows))
        self.t_max = np.full((6, k), np.inf)
        self.coef = np.zeros((7, 6, k))
        for i, r in enumerate(rows):
            c = r[list("ABCDEFG")].to_numpy(float)
            for j in range(k):
                self.coef[:, i, j] = c[min(j, len(c) - 1)]
            self.t_max[i, : len(c) - 1] = r.T_max_K.to_numpy(float)[:-1]

    def __call__(self, T):
        """Return ``H`` (J/mol), ``S`` and ``cp`` (J/(mol K)), each with shape ``T.shape + (6,)``."""
        T = np.asarray(T, float)[..., None]
        j = (T[..., None] > self.t_max).sum(-1)
        a, b, c, d, e, f, g = self.coef[:, np.arange(6), j]
        t = T / 1000
        H = 1e3 * (t * (a + t * (b / 2 + t * (c / 3 + t * d / 4))) - e / t + f)
        S = a * np.log(t) + t * (b + t * (c / 2 + t * d / 3)) - e / (2 * t * t) + g
        return H, S, a + t * (b + t * (c + t * d)) + e / t**2

    def h(self, T):
        """Enthalpies in J/mol."""
        return self(T)[0]

    def reaction_enthalpy(self, T):
        """Enthalpies of the three reactions in J/mol."""
        return self.h(T) @ NU.T

    def equilibrium_constants(self, T):
        """``(K_reforming in bar^2, K_shift)``."""
        H, S, _ = self(T)
        T = np.asarray(T, float)
        g = (H - T[..., None] * S) @ NU.T / (R * T[..., None])
        return np.exp(-g[..., 1]), np.exp(-g[..., 2])


def xu_froment_constants(T):
    """The equilibrium correlations used on page C2.1: ``(K_reforming in bar^2, K_shift)``."""
    return np.exp(30.114 - 26830.0 / T), np.exp(4400.0 / T - 4.036)


def feed_moles(o2=O2_CH4, h2o=H2O_CH4):
    """Feed per mole of methane."""
    return np.array([1.0, o2, h2o, 0.0, 0.0, 0.0])


def rates(p, T, K, scale=(1.0, 1.0, 1.0), steam_exponent=1.596):
    """Table 3 in mol/(kg s); ``p`` in bar with the species last, ``K`` the two equilibrium constants."""
    RT = R * T
    q = 1 + KC * np.exp(-HC / RT) * p[..., CH4] + KO * np.exp(-HO / RT) * p[..., O2]
    steam = np.maximum(p[..., H2O], 1e-9)
    r1 = np.exp(-E1 / RT) * p[..., CH4] * p[..., O2] * (K1A / q**2 + K1B / q)
    r2 = K2 * np.exp(-E2 / RT) * (p[..., CH4] * steam - p[..., H2] ** 3 * p[..., CO] / K[0]) / steam**steam_exponent
    r3 = K3 * np.exp(-E3 / RT) * (p[..., CO] * steam - p[..., H2] * p[..., CO2] / K[1]) / steam
    return np.stack([scale[0] * r1, scale[1] * r2, scale[2] * r3], axis=-1)


def hydrogen_flux(p_h2, T, exponent=0.72):
    """Table 4 with the shell at vacuum, mol/(m2 s); ``p_h2`` in bar."""
    return Q_PD / D_MEM * np.exp(-E_PD / (R * T)) * (1e5 * np.maximum(p_h2, 1e-12)) ** exponent


# --------------------------------------------------------------------------------------------- the level
def equilibrium(thermo, T, P, n0, constants=None, shift=True):
    """Gas after all oxygen is used, with reforming and shift at equilibrium at ``T`` (K) and ``P`` (bar).

    The shift extent is the root of a quadratic, the reforming extent a bracketed root.
    """
    Ka, Kb = (constants or thermo.equilibrium_constants)(float(T))
    burnt = n0 + n0[O2] / 2 * NU[0]

    def gas(x):
        n = burnt + x * NU[1]
        if shift:
            # (H2 + y)(CO2 + y) = Kb (CO - y)(H2O - y)
            a, b = 1 - Kb, n[H2] + n[CO2] + Kb * (n[CO] + n[H2O])
            c = n[H2] * n[CO2] - Kb * n[CO] * n[H2O]
            n = n - 2 * c / (b + np.sqrt(b * b - 4 * a * c)) * NU[2]
        return n

    def gap(x):
        n = gas(x)
        p = P * n / n.sum()
        return p[CO] * p[H2] ** 3 - Ka * p[CH4] * p[H2O]

    top = min(burnt[CH4], burnt[H2O])
    return gas(brentq(gap, 1e-10, top * (1 - 1e-10), xtol=1e-15, rtol=1e-14))


def level(thermo, P, n0=None, T_in=T_FEED, constants=None, shift=True, loss=0.0, frozen=False):
    """Adiabatic equilibrium temperature of a feed in K: the temperature at which a bare adiabatic bed settles.

    Parameters
    ----------
    thermo : Thermo
    P : float
        Pressure in bar.
    n0 : array, optional
        Moles per mole of methane; the printed feed by default.
    T_in : float, optional
        Feed temperature in K.
    constants : callable, optional
        ``f(T) -> (K_reforming, K_shift)``; NIST by default.
    shift : bool, optional
        ``False`` leaves the shift out.
    loss : float, optional
        Heat taken from the feed, J per mole of methane.
    frozen : bool, optional
        Change for the break table: reaction enthalpies at 298.15 K and the heat capacity of the feed gas.
    """
    n0 = feed_moles() if n0 is None else np.asarray(n0, float)
    h_in = n0 @ thermo.h(T_in) - loss

    def surplus(T):
        n = equilibrium(thermo, T, P, n0, constants, shift)
        if frozen:
            return (n - n0) @ thermo.h(298.15) + n0 @ thermo.h(T) - h_in
        return n @ thermo.h(T) - h_in

    return one_root(surplus, 500.0, 1700.0, 1e-10)


def one_root(f, lo, hi, xtol=1e-12, n_scan=24):
    """The single root of ``f`` on ``[lo, hi]``; raises unless there is exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1:
        raise ValueError(f"{len(r['roots'])} roots on [{lo}, {hi}]")
    return float(r["roots"][0])


def carbon_activity(cracking, n, T, P):
    """Activity of graphite over the gas ``n`` by CH4 = C + 2 H2; above 1 carbon can form. ``cracking(T)`` in bar."""
    p = P * n / n.sum()
    return float(cracking(T) * p[CH4] / p[H2] ** 2)


LOSS_DROP = 20.0  # K, CHOSEN: heat lost to the surroundings, as the lowering of the level near 1 bar
HEAT_MARGIN = 20.0  # K, CHOSEN: the warning compares the feed with the end state 20 K below the level


def complete_reforming_state(o2, h2o):
    """Moles per mole of methane when all methane has reacted and all hydrogen is taken out, or ``None`` if it cannot.

    With ``W = h2o + 2 o2`` the oxygen atoms allow ``CO2 = min(1, W - 1)``, the rest of the carbon is CO and
    ``H2O = max(W - 2, 0)``; the hydrogen balance gives ``H2 = 2 + h2o - H2O``, the hydrogen that left through the
    membrane. For ``W < 1`` the methane cannot react completely and there is no such state.
    """
    W = h2o + 2 * o2
    if W < 1:
        return None
    end = np.zeros(6)
    end[CO2] = min(1.0, W - 1.0)
    end[CO] = 1.0 - end[CO2]
    end[H2O] = max(W - 2.0, 0.0)
    end[H2] = 2.0 + h2o - end[H2O]
    return end


def feed_brings_heat(thermo, T, o2, h2o, T_in):
    """True when the feed brings more enthalpy than the end state of complete reforming holds at ``T - HEAT_MARGIN`` K.

    ``T`` is the level of the feed. Not tested for ``h2o + 2 o2 < 1``, where no such end state exists.
    """
    end = complete_reforming_state(o2, h2o)
    return end is not None and bool(feed_moles(o2, h2o) @ thermo.h(T_in) > end @ thermo.h(T - HEAT_MARGIN))


def level_report(thermo, cracking, P, o2=O2_CH4, h2o=H2O_CH4, T_in=T_FEED):
    """The level of a feed with the warnings that go with it.

    The heat warning compares the enthalpy of the feed with that of the end state in which all methane has reacted and
    all hydrogen is taken out (:func:`complete_reforming_state`) at the level minus ``HEAT_MARGIN``. It is silent for
    ``h2o + 2 o2 < 1``, where the methane cannot react completely.

    Parameters
    ----------
    thermo : Thermo
    cracking : callable
        Equilibrium constant of CH4 = C + 2 H2 in bar as a function of T (K).
    P : float
        Pressure in bar.
    o2, h2o : float
        O2/CH4 and H2O/CH4 of the feed.
    T_in : float
        Feed temperature in K.

    Returns
    -------
    dict
        ``T`` (K), ``carbon`` (activity of graphite at the level) and ``warnings`` (list of strings).
    """
    n0 = feed_moles(o2, h2o)
    T = level(thermo, P, n0, T_in)
    a = carbon_activity(cracking, equilibrium(thermo, T, P, n0), T, P)
    w = []
    if feed_brings_heat(thermo, T, o2, h2o, T_in):
        w.append("the feed brings nearly as much heat as complete reforming takes up, or more: with a membrane the bed "
                 "can end hotter than the level")
    if T_in < 673.15:
        w.append("feed colder than 400 C: the bed may not light, and then it does not reach the level")
    if a > 1:
        w.append("carbon can form at the level: the gas is then not the one computed here")
    return dict(T=T, carbon=a, warnings=w)


def heat_warning_onset(thermo, P, T_in=T_FEED):
    """O2/CH4 at which the heat warning starts for a feed with H2O/CH4 = 2 - O2/CH4, at ``P`` bar and ``T_in`` K."""
    def gap(o):
        n0 = feed_moles(o, 2 - o)
        T = level(thermo, P, n0, T_in)
        end = complete_reforming_state(o, 2 - o)
        return end @ thermo.h(T - HEAT_MARGIN) - n0 @ thermo.h(T_in)
    return one_root(gap, 0.2, 0.6, 1e-10, 8)


# ---------------------------------------------------------------------------------------------- the bed
@dataclass(frozen=True)
class Case:
    """One bed. The defaults are the base case of Table 7 with the page's choices."""

    n: int = 160  # cells
    L: float = L_T  # m
    z0: float = 0.0  # position of the inlet of this bed in the tube, m
    p_out: float = P_OUT  # bar at the end of the tube
    dp: float = P_DROP  # bar over the tube
    L_dp: float = L_T  # tube length over which dp falls, m
    T_in: float = T_FEED
    o2: float = O2_CH4
    h2o: float = H2O_CH4
    flow: float = 1.0  # feed flow over the printed one
    membrane: bool = True
    bare: float = 0.0  # m without membrane at the inlet
    isothermal: bool = False
    lam0: float = 0.4  # W/(m K), bed conductivity without flow, CHOSEN
    Dm: float = 1.6e-4  # m2/s at 873.15 K and 1.013 bar, CHOSEN
    interstitial: bool = False  # velocity in D_z
    comb: float = 1.0  # factors on the three rates
    reform: float = 1.0
    shift: float = 1.0
    heat: str = "enthalpy"  # or "temperature": the form of Table 2
    faces: str = "linear"  # or "upwind"
    inlet: str = "flux"  # or "held": the feed state at the inlet face
    grid: str = "fine"  # or "equal"
    dispersion: float = 1.0  # factor on D_z and lambda_z
    steam_exponent: float = 1.596
    flux_exponent: float = 0.72
    permeance: float = 1.0  # factor on the permeance of Table 4
    permeate_heat: bool = True
    small: float = 1e-4  # scale of the O2 and H2 weight fractions


def fine_faces(n, L, d1=0.3e-3, d2=2e-3, c=12.0):
    """Faces of ``n`` cells with equal steps of ``s = 2 ln(1 + z/d1) + ln((L + d2)/(L - z + d2)) + c z/L``."""
    def s(z):
        return 2 * np.log1p(z / d1) - np.log1p(-z / (L + d2)) + c * z / L

    def ds(z):
        return 2 / (d1 + z) + 1 / (L + d2 - z) + c / L

    target = np.linspace(0, s(L), n + 1)
    lo, hi = np.zeros(n + 1), np.full(n + 1, L)
    z = np.linspace(0, L, n + 1)
    for _ in range(80):  # Newton kept inside a shrinking bracket
        f = s(z) - target
        lo, hi = np.where(f < 0, z, lo), np.where(f < 0, hi, z)
        new = z - f / ds(z)
        z = np.where((new > lo) & (new < hi), new, (lo + hi) / 2)
    z[0], z[-1] = 0.0, L
    return z


class Bed:
    """Steady adiabatic (or isothermal) bed with axial dispersion.

    Unknowns per cell, shape ``(n, 8)``: the six weight fractions (O2 and H2 over ``Case.small``, because
    they fall below 1e-8 where the oxygen is used or the hydrogen drained, and NumJac steps by 1e-6 in an unknown below 1), ``T / 1000`` and the total mass
    flux at the right face over that of the feed.

    Parameters
    ----------
    thermo : Thermo
    case : Case
    supply : tuple, optional
        ``(moles per second, enthalpy per second)`` entering the bed; the feed of ``case`` by default.
    """

    def __init__(self, thermo, case, supply=None):
        c = self.case = case
        self.th = thermo
        n = c.n
        self.z_f = fine_faces(n, c.L) if c.grid == "fine" else np.linspace(0, c.L, n + 1)
        self.z = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        self.dz = np.diff(self.z_f)
        self.p = c.p_out + c.dp * (1 - (c.z0 + self.z) / c.L_dp)  # bar, linear (CHOSEN)
        self.p_f = c.p_out + c.dp * (1 - (c.z0 + self.z_f) / c.L_dp)
        x = feed_moles(c.o2, c.h2o)
        self.F_CH4 = PHI * c.flow / (x @ M)  # mol/s of methane in the feed of the tube
        if supply is None:
            supply = x * self.F_CH4, x @ thermo.h(c.T_in) * self.F_CH4
        self.moles_in, self.heat_in = supply
        self.G0 = self.moles_in @ M / AREA
        self.w0 = self.moles_in * M / (self.moles_in @ M)
        self.on = np.clip((self.z_f[1:] - c.bare) / self.dz, 0, 1) * float(c.membrane)
        # Both ends: no diffusive flux through the operator, dy/dz = 0. At the inlet the total flux is imposed instead
        # (Table 2: convection plus dispersion equals the feed), at the outlet the gradients vanish.
        neumann = {"a": 1.0, "b": 0.0, "d": 0.0}
        self.grad, _ = construct_grad((n, 7), self.z_f, self.z, (neumann, neumann))
        self.div = construct_div((n, 8), self.z_f)
        self.numjac = NumJac((n, 8), axes_diagonals=[0])
        self.unit = np.array([1, c.small, 1, 1, c.small, 1, 1e3, 1.0])
        self.rows = self.G0 * np.array([1, 10 * c.small, 1, 1, 10 * c.small, 1, 1e6, 1.0])
        if c.isothermal:
            self.rows[6] = 1.0
        self.upwind = c.faces == "upwind"
        self.stretch = 1.0  # factor on the dispersion while a solve is approached from a smoother one

    # ---- fluxes and residual
    def _mix(self, T, G, cp_mass, rho, p):
        """Axial dispersion coefficient (m2/s) and conductivity (W/(m K)), Table 5."""
        c = self.case
        u = G / rho / (EPS if c.interstitial else 1.0)
        D = (1 - np.sqrt(1 - EPS)) * c.Dm * (T / T_FEED) ** 1.75 * P_OUT / p + u * D_P / 2
        lam = c.lam0 + G * cp_mass * 1.15 * D_P / 2
        f = c.dispersion * self.stretch
        return f * D, f * lam

    def fluxes(self, y):
        """Mass fluxes, enthalpy flux and sources of the state ``y``."""
        c, th = self.case, self.th
        s = y * self.unit
        w, T = s[:, :6], s[:, 6]
        G = np.concatenate([[1.0], y[:, 7]]) * self.G0
        x = w / M
        m = 1 / x.sum(1)
        H, S, cp = th(T)
        rt = R * T
        g = (H - T[:, None] * S) @ NU.T / rt[:, None]
        p = self.p[:, None] * x * m[:, None]
        r = rates(p, T, (np.exp(-g[:, 1]), np.exp(-g[:, 2])), (c.comb, c.reform, c.shift), c.steam_exponent)
        J = c.permeance * hydrogen_flux(p[:, H2], T, c.flux_exponent) * self.on * 4 / D_T  # mol/(m3 s)
        cpm = (x * cp).sum(1)
        face = interp_cntr_to_stagg(np.column_stack([s[:, :7], self.p * 1e5 * m / rt, cpm]), self.z_f, self.z)
        D, lam = self._mix(face[1:-1, 6], G[1:-1], face[1:-1, 8], face[1:-1, 7], self.p_f[1:-1])
        slope = (self.grad @ s[:, :7].ravel()).reshape(-1, 7)[1:-1]
        up = s[:-1, :7] if self.upwind else face[1:-1, :7]
        F = np.empty((len(T) + 1, 6))
        F[0] = self.G0 * self.w0
        F[1:-1] = G[1:-1, None] * up[:, :6] - (face[1:-1, 7] * D)[:, None] * slope[:, :6]
        F[-1] = G[-1] * w[-1]  # zero gradient: the outlet face carries the last cell value
        q = -lam * slope[:, 6]
        q_in = 0.0
        if c.inlet == "held":  # feed state at the face, half a cell from the first centre
            h1, T0 = self.dz[0] / 2, c.T_in
            rho0 = self.p_f[0] * 1e5 / (R * T0 * (self.w0 / M).sum())
            D0, lam0 = self._mix(T0, self.G0, (self.w0 / M) @ th(T0)[2], rho0, self.p_f[0])
            back = -rho0 * D0 * (w[0] - self.w0) / h1
            F[0] += back
            q_in = -lam0 * (T[0] - T0) / h1 + (back / M) @ th.h(T0)
        return dict(w=w, T=T, G=G, F=F, r=r, J=J, H=H, cpm=cpm, up=up, q=q, q_in=q_in)

    def residual(self, y):
        """Balances per volume over ``self.rows``, shape ``(n, 8)``; a temperature out of range makes newton shorten its step."""
        if not (np.isfinite(y).all() and 0.25 < y[:, 6].min() and y[:, 6].max() < 3.5 and np.abs(y[:, 7]).max() < 5):
            raise FloatingPointError("temperature or flux out of range")
        c, f = self.case, self.fluxes(y)
        w, T, G, F, J, H = (f[k] for k in ("w", "T", "G", "F", "J", "H"))
        cat = (1 - EPS) * RHO_S
        full = np.zeros((len(T) + 1, 8))
        full[:, :6] = F
        full[:, 7] = G
        src = np.zeros((len(T), 8))
        src[:, :6] = cat * (f["r"] @ NU) * M
        src[:, H2] -= J * M[H2]
        src[:, 7] = -J * M[H2]
        if c.heat == "enthalpy":
            full[0, 6] = self.heat_in / AREA + f["q_in"]
            full[1:-1, 6] = (F[1:-1] / M * self.th.h(f["up"][:, 6])).sum(1) + f["q"]
            full[-1, 6] = (F[-1] / M) @ H[-1]
            if c.permeate_heat:
                src[:, 6] = -J * H[:, H2]
        else:  # temperature form of the heat balance; combustion heats
            T_f = np.concatenate([[c.T_in], f["up"][:, 6], [T[-1]]])
            full[1:-1, 6] = f["q"]
            full[0, 6] = f["q_in"]
            conv = f["cpm"] * (G[1:] * (T_f[1:] - T) - G[:-1] * (T_f[:-1] - T)) / self.dz
            src[:, 6] = -conv - cat * (f["r"] * (H @ NU.T)).sum(1)
        out = (self.div @ full.ravel()).reshape(-1, 8) - src
        if c.isothermal:
            out[:, 6] = y[:, 6] - c.T_in / 1e3
        return out / self.rows

    def system(self, y):
        """Residual and its Jacobian by grouped differences."""
        return self.numjac(self.residual, y)

    # ---- solution
    def guess(self, settled=False):
        """Plug flow at the cell centres, with a fifth of the combustion rate or (``settled``) from the gas at its level."""
        c = self.case
        slow, n0 = replace(c, comb=0.2 * c.comb), self.moles_in
        if settled:
            one = n0 / n0[CH4]
            T = one_root(lambda T: equilibrium(self.th, T, self.p[0], one) @ self.th.h(T) - self.heat_in / n0[CH4], 500.0, 1700.0)
            n0 = equilibrium(self.th, T, self.p[0], one) * n0[CH4]
        n, T, _ = plug_flow(self.th, slow, self.z, supply=(n0, self.heat_in), method="BDF", rtol=1e-6)
        n = np.maximum(n, 1e-16)
        m = n * M
        y = np.column_stack([m / m.sum(1)[:, None], T, m.sum(1) / AREA / self.G0])
        return y / self.unit

    def solve(self, start=None):
        """Solve the bed with ``pymrm.newton``.

        ``start`` is another solved bed (its profile is the guess) or None for the plug-flow guess. If newton does not
        converge from there, it starts from the settled gas, directly or from stronger dispersion; ``restarts`` counts
        these detours.
        """
        y = self.guess() if start is None else np.column_stack(
            [np.interp(self.z, start.z, start.y[:, k]) for k in range(8)])
        self.restarts = 0
        sol = self._newton(y)
        for path in ((1.0,), (8.0, 4.0, 2.0, 1.0), (64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0)):
            if sol is not None:
                break
            self.restarts += 1
            y = self.guess(settled=True)
            for self.stretch in path:
                sol = self._newton(y)
                if sol is None:
                    break
                y = sol.x
        self.stretch = 1.0
        if sol is None:
            raise RuntimeError("newton did not converge from any start")
        self.y, self.iterations = sol.x, sol.nit
        self._read()
        return self

    def _newton(self, y):
        try:
            sol = newton(self.system, y, tol=1e-10, maxfev=60, damping="monotone", stagnation=True)
        except (ArithmeticError, NewtonBreakdown):
            return None
        return sol if sol.success and self._physical(sol.x) else None

    def _physical(self, y):
        w = y[:, :6] * self.unit[:6]
        return bool(np.all(np.isfinite(y)) and w.min() > -1e-7 and y[:, 6].min() > 0.3)

    def _read(self):
        f = self.f = self.fluxes(self.y)
        self.T, self.w = f["T"], f["w"]
        self.moles = self.w / M * f["G"][1:, None] * AREA / self.F_CH4  # per mole of methane fed
        self.moles_out = f["F"][-1] / M * AREA
        self.heat_out = self.moles_out @ self.th.h(self.T[-1])
        self.taken = np.cumsum(f["J"] * self.dz) * AREA / self.F_CH4
        n = self.moles_out / self.F_CH4
        self.removed = self.taken[-1]
        self.X = 1 - n[CH4]
        self.S_CO = n[CO] / (n[CO] + n[CO2])
        self.sep = self.removed / (self.removed + n[H2])
        self.T_exit = self.T[-1]  # zero gradient at the outlet: the face value is the last cell value

    # ---- reading the solution
    def at(self, field, z):
        """Cubic interpolation of a cell field at ``z`` (m)."""
        return CubicSpline(self.z, field)(z)

    def bare_length(self, T_lim=T_LIMIT):
        """Position (m) at which the bed falls through ``T_lim``; raises unless it does so exactly once."""
        s = CubicSpline(self.z, self.T - T_lim)
        k = np.flatnonzero((self.T[:-1] > T_lim) & (self.T[1:] <= T_lim))
        if len(k) != 1:
            raise ValueError(f"{len(k)} falling crossings of {T_lim} K")
        return one_root(s, self.z[k[0]], self.z[k[0] + 1], 1e-14, 4)

    def balances(self):
        """Relative closure of C, H, O and enthalpy over the bed."""
        out = self.moles_out.copy()
        gone = self.removed * self.F_CH4
        out[H2] += gone
        el = np.abs(ATOMS @ out / (ATOMS @ self.moles_in) - 1).max()
        heat = self.heat_out + AREA * (self.f["J"] * self.dz) @ self.f["H"][:, H2]
        return float(el), float(abs(heat - self.heat_in) / (self.F_CH4 * 802e3))


def plug_flow(thermo, case, z, supply=None, method="LSODA", rtol=1e-9, dense=False):
    """The bed without dispersion: moles per second and temperature at ``z`` (m), and the hydrogen removed."""
    c = case
    x = feed_moles(c.o2, c.h2o)
    F = PHI * c.flow / (x @ M)
    n0, T0 = x * F, c.T_in
    if supply is not None:
        n0, h_in = supply
        T0 = one_root(lambda T: n0 @ thermo.h(T) - h_in, 300.0, 1600.0)
    cat = (1 - EPS) * RHO_S * AREA
    sc = (c.comb, c.reform, c.shift)

    def rhs(zz, y):
        n, T = y[:6] * F, y[6]
        p = (c.p_out + c.dp * (1 - (c.z0 + zz) / c.L_dp)) * n / n.sum()
        H, _, cp = thermo(T)
        r = rates(p, T, thermo.equilibrium_constants(T), sc, c.steam_exponent)
        dn = cat * (r @ NU)
        J = c.permeance * hydrogen_flux(p[H2], T, c.flux_exponent) * np.pi * D_T if c.membrane and zz >= c.bare else 0.0
        dn[H2] -= J
        dT = 0.0 if c.isothermal else -cat * (r @ (NU @ H)) / (n @ cp)
        return np.concatenate([dn / F, [dT, J / F]])

    z = np.asarray(z, float)
    s = solve_ivp(rhs, (0, z[-1]), np.concatenate([n0 / F, [T0, 0.0]]), method=method, rtol=rtol,
                  atol=np.array([1e-11] * 6 + [1e-7, 1e-10]) * max(1.0, rtol / 1e-9), t_eval=None if dense else z, dense_output=dense)
    if not s.success:
        raise RuntimeError("plug flow: " + s.message)
    if dense:
        return s
    return s.y[:6].T * F, s.y[6], s.y[7]


def plug_bare_length(thermo, T_lim=T_LIMIT, case=None, method="Radau", rtol=1e-10):
    """Bare length (m) without dispersion, at the pressure of the outlet."""
    case = case or Case(membrane=False, dp=0.0)
    L = 0.05 * case.flow
    s = plug_flow(thermo, case, [0, L], method=method, rtol=rtol, dense=True)
    k = np.argmax(s.y[6])
    return one_root(lambda z: s.sol(z)[6] - T_lim, s.t[k], L, 1e-15, 200)


def collocation(bed, tol=1e-5):
    """The bare bed ``bed`` at constant pressure by ``scipy.integrate.solve_bvp`` (fourth-order collocation).

    Unknowns: six weight fractions, six mass fluxes over the feed flux, T/1000; the total enthalpy flux is constant.
    Returns the solution object with ``z`` over the length as abscissa.
    """
    c, th, G = bed.case, bed.th, bed.G0
    e = bed.heat_in / AREA
    cat = (1 - EPS) * RHO_S
    P = c.p_out

    def rhs(x, y):
        w, F, T = y[:6].T, y[6:12].T, 1e3 * y[12]
        xm = w / M
        m = 1 / xm.sum(1)
        H, _, cp = th(T)
        rho = P * 1e5 * m / (R * T)
        D, lam = Bed._mix(type("S", (), dict(case=c, stretch=1.0)), T, G, (xm * cp).sum(1), rho, P)
        r = rates(P * xm * m[:, None], T, th.equilibrium_constants(T), (c.comb, c.reform, c.shift))
        dw = G * (w - F) / (rho * D)[:, None]
        dF = cat * (r @ NU) * M / G
        dT = ((G * F / M * H).sum(1) - e) / lam / 1e3
        return c.L * np.vstack([dw.T, dF.T, dT])

    def ends(a, b):
        return np.concatenate([a[6:12] - bed.w0, b[:6] - b[6:12], [((G * b[6:12] / M) @ th.h(1e3 * b[12]) - e) / 1e6]])

    x = np.concatenate([[0], bed.z / c.L, [1]])
    w = np.vstack([bed.w[:1], bed.w, bed.w[-1:]]).T
    F = np.vstack([bed.w0[None], 0.5 * (bed.f["F"][1:] + bed.f["F"][:-1]) / G, bed.f["F"][-1:] / G]).T
    T = np.concatenate([bed.T[:1], bed.T, bed.T[-1:]]) / 1e3
    s = solve_bvp(rhs, ends, x, np.vstack([w, F, T]), tol=tol, max_nodes=40000)
    if not s.success:
        raise RuntimeError("solve_bvp: " + s.message)
    return s


def collocation_length(s, L, T_lim=T_LIMIT):
    """Bare length (m) read from a collocation solution."""
    k = np.argmax(s.y[12])
    return L * one_root(lambda q: 1e3 * s.sol(q)[12] - T_lim, s.x[k], 1.0, 1e-13, 400)


def staged(thermo, stages, n=160, T_ox=T_FEED, inlet="flux", first=None, later="dispersed", **kw):
    """The tube with its oxygen in ``stages`` equal parts, one bed per stage in series.

    The gas and heat leaving a stage, plus the next part of the oxygen at ``T_ox`` (K), enter the next one.

    Parameters
    ----------
    first : dict, optional
        Changes for the first stage only (its grid when the feed state is held at the inlet).
    later : str, optional
        ``"dispersed"`` solves every stage with axial dispersion, ``"plug"`` the stages behind the first in plug flow.
    kw : dict
        Fields of :class:`Case`; ``o2`` is the oxygen of the whole tube.

    Returns
    -------
    dict
        ``z`` (m), ``T`` (K), ``X``, the hydrogen removed per mole of methane and the restarts of newton.
    """
    base = replace(Case(n=n), **kw)
    x = feed_moles(base.o2, base.h2o)
    F = PHI * base.flow / (x @ M)
    part = base.o2 / stages * F
    n_in = x * F
    n_in[O2] = part
    h_in = n_in @ thermo.h(base.T_in)
    L = base.L / stages
    zs, Ts, Xs, removed, restarts = [], [], [], 0.0, 0
    for k in range(stages):
        c = replace(base, L=L, z0=k * L)
        if k == 0:
            c = replace(c, inlet=inlet, **(first or {}))
        if k and later == "plug":
            z = np.linspace(0, L, 121)[1:]
            m, T, q = plug_flow(thermo, c, z, supply=(n_in, h_in), rtol=1e-8)
            n_out, h_out, X, got = m[-1], m[-1] @ thermo.h(T[-1]), 1 - m[:, CH4] / F, q[-1]
        else:
            b = Bed(thermo, c, (n_in, h_in)).solve()
            z, T, n_out, h_out, X, got = b.z, b.T, b.moles_out, b.heat_out, 1 - b.moles[:, CH4], b.removed
            restarts += b.restarts
        zs.append(k * L + z)
        Ts.append(T)
        Xs.append(X)
        removed += got
        n_in = np.array(n_out)
        n_in[O2] += part
        h_in = h_out + part * thermo.h(T_ox)[O2]
    return dict(z=np.concatenate(zs), T=np.concatenate(Ts), X=np.concatenate(Xs), removed=removed, restarts=restarts)


# -------------------------------------------------------------------------------------------- the studies
FIG12_Z = {  # positions behind the spikes at which Figs. 12 and 13 are scored, m
    3: np.array([0.02, 0.05, 0.1, 0.15, 0.19, 0.23, 0.25, 0.3, 0.35, 0.39, 0.43, 0.45, 0.5, 0.55, 0.595]),
    10: np.concatenate([[0.01, 0.02, 0.03, 0.055], np.arange(0.09, 0.6, 0.06), np.arange(0.115, 0.6, 0.06)])}
EQUAL = dict(grid="equal", faces="upwind")  # the paper's cells: equal, here with first-order convection
HELD = dict(inlet="held", lam0=0.175, n=400, **EQUAL)  # the comparison run with the feed state at z = 0
ALL_CHANGES = dict(lam0=1.6, interstitial=True, Dm=4.8e-4, comb=0.63, reform=0.9)
BEHIND = 0.02  # m, "behind the spike" where a hottest temperature is compared with the level


def rms(e):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(e))))


class Lab:
    """All studies of the page as functions of keyword changes, so that a break row is the same call with a change.

    Solved beds are kept by their :class:`Case` during one run of the page.

    Parameters
    ----------
    thermo : Thermo
    data : dict
        Digitised figures: ``data["fig9"]["PB"] = (z, value)`` arrays.
    cracking : callable
        Equilibrium constant of CH4 = C + 2 H2 in bar.
    """

    def __init__(self, thermo, data, cracking):
        self.th, self.data, self.cracking = thermo, data, cracking
        self.beds, self.solves, self.restarts, self.reference = {}, 0, 0, None
        self.root = {k: Bed(thermo, Case(membrane=k)).solve() for k in (False, True)}

    def bed(self, start=None, **changes):
        """A solved bed; the profile of the base case is the first guess."""
        c = Case(**changes)
        if c not in self.beds:
            if start is None and not c.isothermal:
                start = self.root[c.membrane]
            self.beds[c] = Bed(self.th, c).solve(start)
            self.solves += 1
            self.restarts += self.beds[c].restarts
        return self.beds[c]

    def ladder(self, read, ns=(80, 160, 320), **changes):
        """``read(bed)`` on three grids: values, Richardson limit (order 2), its change, observed order."""
        v = np.array([read(self.bed(n=n, **changes)) for n in ns], float)
        lim, old = v[2] + (v[2] - v[1]) / 3, v[1] + (v[1] - v[0]) / 3
        d = np.abs(np.diff(v))
        return dict(values=v, limit=lim, error=abs(lim - old), order=float(np.log2(d[0] / d[1])) if d.min() > 0 else np.nan)

    # ---- comparison with the figures
    def fig7(self, **k):
        """Isothermal case: CH4 weight fraction at every drawn node, separation factor, conversion of Fig. 13."""
        out = {}
        for name, mem in (("bed", False), ("mem", True)):
            b = self.bed(isothermal=True, membrane=mem, **k)
            z, w = self.data["fig7"]["PB_CH4" if name == "bed" else "PBMR_CH4"]
            out[f"c1_fig7_rms_{name}"] = rms(b.at(b.w[:, CH4], z * L_T) - w)
        z, X = self.data["fig13"]["isothermal"]
        at = np.arange(0.05, 0.6, 0.05)
        out["c2_sep_iso"] = b.sep
        out["fig13_iso_rms"] = rms(b.at(1 - b.moles[:, CH4], at) - np.interp(at, z, X))
        return out

    def _gap9(self, curve, **k):
        b = self.bed(membrane=curve == "PBMR", **k)
        z, T = self.data["fig9"][curve]
        i = z >= 0.03
        return b, b.at(b.T, z[i] * L_T) - T[i]

    def curve_ends(self):
        """Last drawn node of the membrane curve of Fig. 9: position and temperature."""
        z, T = self.data["fig9"]["PBMR"]
        return float(z[-1]), float(T[-1])

    def fig9_flux(self, **k):
        """The page's bed against Fig. 9 behind the inlet (z/L >= 0.03)."""
        _, e = self._gap9("PB", **k)
        _, g = self._gap9("PBMR", **k)
        return dict(fig9_gap_bed_min=e.min(), fig9_gap_bed_max=e.max(), fig9_gap_mem_end=g[-1])

    def fig9_held(self, inlet="held", **k):
        """The run with the feed state held at z = 0 on 400 equal cells against Fig. 9."""
        k = {**HELD, "inlet": inlet, **k}
        a, e = self._gap9("PB", **k)
        b, g = self._gap9("PBMR", **k)
        return dict(c8b_max_bed=np.abs(e).max(), c8b_max_mem=np.abs(g).max(), held_X=b.X)

    def held_cells(self, inlet="held", ns=(200, 400, 800)):
        """Exit temperature of the bare bed with the held inlet on three grids."""
        T = [self.bed(membrane=False, **{**HELD, "inlet": inlet, "n": n}).T_exit for n in ns]
        return dict(held_exit_200=T[0], held_exit_400=T[1], held_exit_800=T[2], held_cells_spread=T[0] - T[2])

    def fig10(self, **k):
        """CO selectivity of the bare and the membrane bed against Fig. 10, z/L >= 0.02."""
        out = {}
        for name, mem in (("PB", False), ("PBMR", True)):
            b = self.bed(membrane=mem, **k)
            z, s = self.data["fig10"][name + "_SCO"]
            i = (z >= 0.02) & (z <= 1)
            S = b.w[:, CO] / M[CO] / (b.w[:, CO] / M[CO] + b.w[:, CO2] / M[CO2])
            out[f"fig10_rms_{name}"] = rms(b.at(S, z[i] * L_T) - s[i])
        return out

    def fig12(self, stages, **k):
        """Staged oxygen against Figs. 12 and 13 at ``FIG12_Z``: rms in T and X, end values, the run."""
        q = staged(self.th, stages, **k)
        self.solves += stages
        z = FIG12_Z[stages]
        (a, T), (b, X) = self.data["fig12"][f"{stages}_stages"], self.data["fig13"][f"{stages}_stages"]
        eT = np.interp(z, q["z"], q["T"]) - np.interp(z, a, T)
        eX = np.interp(z, q["z"], q["X"]) - np.interp(z, b, X)
        return dict(T=rms(eT), X=rms(eX), T_max=np.abs(eT).max(), X_max=np.abs(eX).max(), run=q)

    def staged_scores(self, **k):
        """C8a: both staged runs with the flux inlet, the hottest bed temperature (C) from ``BEHIND`` behind the last injection.

        ``staged_last_1`` is the bed with all oxygen at the inlet. ``staged_peak_3_j`` is the highest temperature of the
        three-stage tube behind injection ``j`` (2 or 3), and ``staged_rise_s_j`` that temperature minus the temperature
        entering stage ``j``, in K.
        """
        out = {}
        for s in (3, 10):
            q = self.fig12(s, **k)
            out[f"c8a_T_{s}"], out[f"c8a_X_{s}"] = q["T"], q["X"]
            run = q["run"]
            out[f"staged_removed_{s}"] = run["removed"]
            z, T, L = run["z"], run["T"], L_T / s
            out[f"staged_last_{s}"] = float(T[z >= (s - 1) * L + BEHIND].max()) - KELVIN
            for j in (2, 3):
                part = (z >= (j - 1) * L) & (z < j * L)
                entering = T[z < (j - 1) * L][-1]
                out[f"staged_peak_{s}_{j}"] = float(T[part].max()) - KELVIN
                out[f"staged_rise_{s}_{j}"] = float(T[part].max() - entering)
        out["staged_rise_3_min"] = min(out["staged_rise_3_2"], out["staged_rise_3_3"])
        out["staged_rise_10_max"] = max(out["staged_rise_10_2"], out["staged_rise_10_3"])
        b = self.bed(**k)
        out["staged_last_1"] = float(b.T[b.z >= BEHIND].max()) - KELVIN
        return out

    def staged_cold(self, T_ox=298.15, **k):
        """Hydrogen delivered by the staged tubes, % less than with all oxygen at the inlet, later oxygen entering at ``T_ox`` K."""
        ad = self.bed(**k).removed
        out = {}
        for s in (3, 10):
            out[f"staged_less_{s}_cold"] = 100 * (1 - staged(self.th, s, T_ox=T_ox, **k)["removed"] / ad)
            self.solves += s
        return out

    def feeds_hotter(self, P=1.1, **k):
        """End of the bed above its level (K) at ``P`` bar with a membrane from 6 mm on, for two feeds beyond the printed one.

        ``end_above_hot``: the printed feed entering at 700 C. ``end_above_steam3``: O2/CH4 0.40 with H2O/CH4 3 at 600 C.
        ``steam_lowers``: by how much H2O/CH4 3 instead of the printed 1.621 lowers the hottest temperature from ``BEHIND``
        on, for the printed O2/CH4 and 600 C. The pressure is reached in steps from 1.1 bar.
        """
        def hottest(**c):
            b = self.bed(p_out=P, dp=0.0, bare=0.006, **c, **k)
            return b.T[b.z >= BEHIND].max()

        out = dict(steam_lowers=float(hottest() - hottest(h2o=3.0)))
        for name, c in (("hot", dict(T_in=973.15)), ("steam3", dict(o2=0.40, h2o=3.0))):
            start = None
            for p in [q for q in (1.1, 1.6, 2.1, 2.7) if q < P] + [P]:
                start = self.bed(start, p_out=p, dp=0.0, bare=0.006, **c, **k)
            n0 = feed_moles(c.get("o2", O2_CH4), c.get("h2o", H2O_CH4))
            out[f"end_above_{name}"] = start.T_exit - level(self.th, P, n0, c.get("T_in", T_FEED))
        return out

    def perm_loss(self, half=0.5, double=2.0, bare=0.006, **k):
        """Hydrogen lost (%) by ``bare`` m without membrane when the permeance is ``half`` or ``double`` times the printed one."""
        out = {}
        for name, f in (("half", half), ("double", double)):
            r0 = self.bed(permeance=f, **k).removed
            out[f"loss_{name}_perm"] = 100 * (1 - self.bed(bare=bare, permeance=f, **k).removed / r0)
        out["sep_double_perm"] = self.bed(permeance=double, **k).sep
        return out

    def inset_gap(self, **k):
        """Largest height (K) of the bare run with the feed state held at z = 0 above the inset of Fig. 9, at its nodes behind z = 0."""
        b = self.bed(membrane=False, **{**HELD, **k})
        z, T = self.data["fig9"]["PB_inset"]
        i = z > 0
        return dict(held_inset_above=float((b.at(b.T, z[i] * L_T) - T[i]).max()))

    def lam_flux(self, lam0=HELD["lam0"], **k):
        """The page's bed (feed flux at the inlet) with the conductivity ``lam0`` against Fig. 9, and its bare length (mm)."""
        out = {f"{n}_lam": v for n, v in self.fig9_flux(lam0=lam0, **k).items()}
        out["length_lam"] = 1e3 * self.bed(membrane=False, lam0=lam0, **k).bare_length()
        return out

    def staged_held(self, stages=3, inlet="held", **k):
        """The staged tube with the feed state held at the inlet of the first stage (its cells of 0.4 or 0.2 mm)."""
        n = {3: 500, 10: 300}[stages]
        return self.fig12(stages, inlet=inlet, first=dict(n=n, lam0=HELD["lam0"], **EQUAL), **k)

    # ---- the spike
    def length(self, factor=1.0, **k):
        """Largest bare length to 700 C over the conductivities, mixing, velocities and effectiveness factors, mm."""
        best = []
        for lam in (0.1, 0.4, 1.6):
            for D in (0.8e-4, 1.6e-4, 4.8e-4):
                for inter in (False, True):
                    for c, r in ((1.0, 1.0), (0.63, 0.9)):
                        b = self.bed(membrane=False, lam0=lam, Dm=D, interstitial=inter, comb=c, reform=r * factor, **k)
                        best.append(1e3 * b.bare_length())
        return dict(c4_length_max=max(best), length_min=min(best), length_runs=len(best))

    def lengths(self, **k):
        """Bare length (mm) in single runs."""
        def z(T=T_LIMIT, **c):
            return 1e3 * self.bed(membrane=False, **{**k, **c}).bare_length(T)
        out = dict(length_base=z(), length_1000=z(1000.0), length_950=z(950.0), length_930=z(930.0), length_925=z(925.0),
                   length_reform_half=z(reform=0.5 * k.get("reform", 1.0)), length_reform_double=z(reform=2.0 * k.get("reform", 1.0)),
                   length_3bar=z(p_out=3.0 * k.get("p_out", P_OUT) / P_OUT, dp=0.0), length_interstitial=z(interstitial=True))
        for f in (2.0, 5.0, 10.0):
            start = self.bed(membrane=False, **{**k, "flow": k.get("flow", 1.0) * f / 2 if f == 2 else k.get("flow", 1.0) * {5.0: 2.0, 10.0: 5.0}[f]})
            out[f"length_flow{f:g}"] = 1e3 * self.bed(start, membrane=False, **{**k, "flow": k.get("flow", 1.0) * f}).bare_length()
        return out

    def loss(self, bare=0.006, **k):
        """Hydrogen lost (% of what the membrane removes over the whole tube) by a bare inlet; largest over the runs."""
        out = []
        for c in ({}, dict(lam0=0.1), dict(comb=0.63, reform=0.9), dict(reform=0.5), dict(reform=2.0), ALL_CHANGES):
            r0 = self.bed(**{**c, **k}).removed
            out.append(100 * (1 - self.bed(bare=bare, **{**c, **k}).removed / r0))
        return dict(c5_loss_max=max(out), loss_base=out[0], loss_min=min(out), loss_runs=len(out))

    def losses(self, bares=(0.006, 0.01, 0.05, 0.1), longer=1.0, **k):
        """Loss (%) and extra tube (mm) at the same pressure gradient; ``longer`` stretches every bare inlet (break table)."""
        r0 = self.bed(**k).removed
        out = {}
        for name in bares:
            z = name * longer
            b = self.bed(bare=z, **k)

            def gap(x):
                L = L_T + x
                return self.bed(b, bare=z, L=L, L_dp=L, dp=P_DROP * L / L_T, **k).removed / r0 - 1

            tag = f"{1e3 * name:g}"
            out[f"loss_{tag}mm"] = 100 * (1 - b.removed / r0)
            out[f"extra_{tag}mm"] = 1e3 * brentq(gap, 0.5 * z, 1.5 * z, xtol=1e-7)
        return out

    # ---- the level
    def levels(self, **k):
        """The level against pressure and feed (algebra only)."""
        th = self.th

        def lv(P, o2=O2_CH4, h2o=H2O_CH4, **c):
            return level(th, P, feed_moles(o2 * k.get("oxygen", 1.0), h2o), **{**{a: b for a, b in k.items() if a != "oxygen"}, **c})
        P700 = one_root(lambda P: lv(P) - T_LIMIT, 1.5, 12.0, 1e-10, 8)
        q20 = one_root(lambda q: lv(P_OUT + P_DROP) - lv(P_OUT + P_DROP, loss=q) - LOSS_DROP, 1e2, 3e5, 1e-8, 24)
        P_loss = one_root(lambda P: lv(P, loss=q20) - T_LIMIT, 1.5, 12.0, 1e-9, 8)
        steps = dict(level_new_feed=lv(10.0, 0.25, 3.0, T_in=823.15), level_warn_o2=lv(1.1, 0.45, 1.55),
                     level_warn_cold=lv(P_OUT, T_in=623.15), level_warn_carbon=lv(5.0, 0.20, 0.8))
        return dict(**steps, level_inlet=lv(P_OUT + P_DROP), level_outlet=lv(P_OUT), level_3bar=lv(3.0), level_10bar=lv(10.0),
                    c6_P700=P700, P700_loss=P_loss,
                    level_less_o2=lv(P_OUT + P_DROP, 0.30), level_more_steam=lv(P_OUT + P_DROP, h2o=3.0),
                    level_colder_feed=lv(P_OUT + P_DROP, T_in=T_FEED - 100),
                    level_third=lv(P_OUT + P_DROP, O2_CH4 / 3), level_tenth=lv(P_OUT + P_DROP, O2_CH4 / 10),
                    o2_700C_10bar=one_root(lambda o: lv(10.0, o, 2 - o) - T_LIMIT, 0.15, 0.379, 1e-11, 8))

    def level_gap(self, **k):
        """C3: bed end against the algebra at constant pressure, over scaled rates."""
        L = level(self.th, P_OUT)
        sets = (dict(), dict(comb=0.3), dict(comb=10.0), dict(reform=0.5), dict(reform=2.0), dict(shift=10.0))
        return dict(c3_level_gap=max(abs(self.bed(membrane=False, dp=0.0, **{**s, **k}).T_exit - L) for s in sets))

    def dip(self, **k):
        """C7: lowest temperature behind the spike below the level, constant pressure (bounded search on the spline)."""
        b = self.bed(membrane=False, dp=0.0, **k)
        s = CubicSpline(b.z, b.T)
        i = (b.z > 0.005) & (b.z < b.z[-2])
        j = int(np.argmin(np.where(i, b.T, np.inf)))
        z = one_root(s.derivative(), b.z[j - 2], b.z[j + 2], 1e-13, 4)
        return dict(c7_dip=level(self.th, P_OUT) - float(s(z)), dip_at=1e3 * z)

    def hottest(self, o2=(0.379, 0.40), pressures=(1.1, 5.0, 10.0)):
        """C11: hottest temperature from 20 mm on minus the level, membrane from 6 mm on, H2O/CH4 = 2 - O2/CH4."""
        rows, last = [], {}
        for o in o2:
            start = None
            for P in (1.1, 1.6, 2.1, 2.7, 3.5, 5.0, 7.0, 10.0):
                if P > max(pressures):
                    break
                if P in last and P not in pressures:
                    continue
                start = last[P] = self.bed(last.get(P, start), p_out=P, dp=0.0, o2=o, h2o=2 - o, bare=0.006)
                if P in pressures:
                    i = start.z >= BEHIND
                    L = level(self.th, P, feed_moles(o, 2 - o))
                    rows.append((P, o, L, start.T[i].max(), start.T_exit))
        rows = np.array(rows)
        return dict(c11_hotter=float((rows[:, 3] - rows[:, 2]).max()), hottest_rows=rows, hottest_end=rows[-1, 4], hottest_level=rows[-1, 2])

    def remedies(self, **k):
        """Hydrogen removed per mole of methane with less oxygen, more steam, colder feed and higher pressure."""
        out = {}
        for name, c in (("base", {}), ("less_o2", dict(o2=0.30)), ("more_steam", dict(h2o=3.0)), ("colder", dict(T_in=T_FEED - 100))):
            b = self.bed(**{**c, **k})
            out[f"removed_{name}"] = b.removed
        out["mem_X"], out["mem_SCO"], out["mem_T_exit"] = (getattr(self.bed(**k), a) for a in ("X", "S_CO", "T_exit"))
        b = self.bed(bare=0.006, **k)
        out["below_600C"] = 1e3 * b.bare_length(873.15)
        b = self.bed(self.bed(self.bed(p_out=2.0, dp=0.0, **k), p_out=2.5, dp=0.0, **k), p_out=3.0, dp=0.0, **k)
        out["removed_3bar"] = b.removed
        return out

    # ---- numerics
    def orders(self, **k):
        """C9: self-convergence orders of the bare length, the hydrogen removed and the exit temperature."""
        a = self.ladder(lambda b: 1e3 * b.bare_length(), membrane=False, **k)
        r = self.ladder(lambda b: b.removed, **k)
        T = self.ladder(lambda b: b.T_exit, **k)
        return dict(c9_order_length=a["order"], c9_order_removed=r["order"], c9_order_T=T["order"], ladders=(a, r, T))

    def short_bed(self, n, **k):
        """First 30 mm of the bare bed at constant pressure."""
        c = Case(n=n, membrane=False, dp=0.0, L=0.03, L_dp=0.03, **k)
        if c not in self.beds:
            self.beds[c] = Bed(self.th, c).solve()
        return self.beds[c]

    def second_route(self, **k):
        """C9: finite volumes (with the changes ``k``) against collocation, and the order against that reference."""
        fv = np.array([1e3 * self.short_bed(n, **k).bare_length() for n in (80, 160, 320)])
        s = self.reference = self.reference or collocation(self.short_bed(160))
        ref = 1e3 * collocation_length(s, 0.03)
        lim = fv[2] + (fv[2] - fv[1]) / 3
        e = np.abs(fv - ref)
        return dict(c9_route_gap=abs(lim / ref - 1), c9_order_exact=float(np.log2(e[1] / e[2])), colloc_mm=ref,
                    colloc_T=1e3 * s.y[12, -1], fv_mm=lim, fv_values=fv)

    def roundoff(self, **k):
        """Smallest finest-grid difference of the three ladders over the scatter between two starts of newton."""
        out = []
        for mem, read in ((False, lambda b: 1e3 * b.bare_length()), (True, lambda b: b.removed), (True, lambda b: b.T_exit)):
            if k:  # break row: a value that does not depend on the grid
                mem, read = False, lambda b: b.T_exit
            c = Case(n=320, membrane=mem, **k)
            a = self.bed(n=320, membrane=mem, **k)
            other = Bed(self.th, c).solve(self.bed(membrane=mem, lam0=0.8, **k))
            scatter = max(abs(read(a) - read(other)), np.finfo(float).eps * abs(read(a)))
            out.append(abs(read(a) - read(self.bed(n=160, membrane=mem, **k))) / scatter)
        return dict(c9_over_roundoff=min(out))

    def jacobian(self, small=1e-4):
        """Largest relative error of the grouped-difference Jacobian against central differences."""
        b = Bed(self.th, Case(small=small))
        y = self.root[True].y * self.root[True].unit / b.unit
        r = check_jacobian(b.system, y, rtol=1e-4)
        return dict(jacobian_error=r["max_rel_error"])

    def inset(self, T=T_LIMIT):
        """Position (mm) at which the drawn packed-bed curve in the inset of Fig. 9 crosses ``T``, straight between its nodes."""
        z, v = self.data["fig9"]["PB_inset"]
        k = int(np.flatnonzero((v[:-1] > T) & (v[1:] <= T))[0])
        return dict(inset_mm=1e3 * L_T * float(z[k] + (v[k] - T) / (v[k] - v[k + 1]) * (z[k + 1] - z[k])))

    def flip(self, P=1.1, **k):
        """O2/CH4 at which the bed behind 6 mm bare ends at its level (H2O/CH4 = 2 - O2/CH4)."""
        def gap(o):
            b = self.bed(p_out=P, dp=0.0, o2=o, h2o=2 - o, bare=0.006, **k)
            return b.T_exit - level(self.th, P, feed_moles(o, 2 - o))
        return dict(flip_o2=float(brentq(gap, 0.38, 0.43, xtol=1e-8)))

    def advice(self, **k):
        """End of bare beds at 10 bar against the level, for two feeds the paper does not have."""
        out = []
        for c in (dict(p_out=10.0), dict(p_out=10.0, o2=0.25, h2o=3.0, T_in=823.15)):
            b = self.bed(membrane=False, dp=0.0, **{**c, **k})
            L = level(self.th, 10.0, feed_moles(b.case.o2, b.case.h2o), b.case.T_in)
            out.append((L, b.T_exit))
        out = np.array(out)
        return dict(advice_gap=float(np.abs(out[:, 0] - out[:, 1]).max()))

    def warning_miss(self, P=10.0, o2=0.402, h2o=1.3, T_in=1023.15, **k):
        """End of the bed with a membrane from 6 mm on above its level (K), and the number of warnings of ``level_report``.

        The default feed (10 bar, O2/CH4 0.402, H2O/CH4 1.3, 750 C) is one at which the heat test gives no warning.
        """
        b = self.bed(p_out=P, dp=0.0, bare=0.006, o2=o2, h2o=h2o, T_in=T_in, **k)
        L = level(self.th, P, feed_moles(o2, h2o), T_in)
        n = len(level_report(self.th, self.cracking, P, o2, h2o, T_in)["warnings"])
        return dict(miss_excess=float(b.T_exit - L), miss_warnings=n)

    def carbon_along(self, o2=0.30, h2o=H2O_CH4, **k):
        """Largest activity of graphite (CH4 = C + 2 H2) along the membrane bed from ``BEHIND`` on, the place where it first
        exceeds 1 (mm, nan if never), the activity at the level of the feed and the number of warnings of ``level_report``.
        ``carbon_front_mm``: where the activity for the printed feed falls below 1 behind the inlet.

        The default feed has less oxygen than the printed one, at the printed pressures. ``carbon_printed`` is the largest
        activity for the printed feed. The feed has no hydrogen, so the activity is large in the first millimetres; they are left out of the largest values.
        """
        def along(o):
            b = self.bed(o2=o, h2o=h2o, **k)
            n, i = b.w / M, b.z >= BEHIND
            act = np.array([carbon_activity(self.cracking, n[j], b.T[j], b.p[j]) for j in range(len(b.z))])
            return b, i, act

        b, i, act = along(o2)
        above, act = b.z[i & (act > 1)], act[i]
        printed, behind, act_printed = along(O2_CH4)
        lv = level_report(self.th, self.cracking, b.p[0], o2, h2o)
        return dict(carbon_max=float(act.max()), carbon_from_mm=float(1e3 * above.min()) if above.size else float("nan"),
                    carbon_level=lv["carbon"], carbon_warnings=len(lv["warnings"]), carbon_printed=float(act_printed[behind].max()),
                    carbon_front_mm=float(1e3 * printed.z[np.argmax(act_printed < 1)]))

    def cold_feed(self, T_in=673.15, **k):
        """Bare length of a lit bed with a cold feed, and the place of the hottest point in plug flow, mm."""
        b = self.bed(self.bed(membrane=False, T_in=773.15, **k), membrane=False, T_in=T_in, **k)
        s = plug_flow(self.th, Case(membrane=False, T_in=T_in, **k), [0, L_T], dense=True)
        j = int(np.argmax(s.y[6]))
        zs = one_root(lambda z: s.sol(z + 1e-7)[6] - s.sol(z - 1e-7)[6], s.t[j - 2], s.t[j + 2], 1e-10, 12)
        unlit = Bed(self.th, Case(membrane=False, T_in=573.15, **k))
        n, T, _ = plug_flow(self.th, unlit.case, unlit.z, method="BDF", rtol=1e-6)
        m = np.maximum(n, 1e-16) * M
        sol = unlit._newton(np.column_stack([m / m.sum(1)[:, None], T, m.sum(1) / AREA / unlit.G0]) / unlit.unit)
        lit = self.bed(self.bed(b, membrane=False, T_in=623.15, **k), membrane=False, T_in=573.15, **k)
        return dict(cold_lit_mm=1e3 * b.bare_length(), cold_plug_peak_mm=1e3 * zs, cold300_lit=lit.T_exit,
                    cold300_unlit=float(1e3 * sol.x[-1, 6]))

    def later_plug(self, T_ox=T_FEED, stages=3):
        """Largest change of T at the scored positions when the stages behind the first are solved in plug flow."""
        z = FIG12_Z[stages]
        a, b = staged(self.th, stages), staged(self.th, stages, later="plug", T_ox=T_ox)
        self.solves += stages + 1
        return dict(later_plug_gap=float(np.abs(np.interp(z, a["z"], a["T"]) - np.interp(z, b["z"], b["T"])).max()))

    def closure(self, **k):
        """C10: C, H, O and enthalpy balances over the membrane bed."""
        e, h = self.bed(**k).balances()
        return dict(c10_elements=e, c10_heat=h)


def check_rows(lab):
    """Every row of ``data/check_values.csv`` from the functions of this module."""
    th, bed = lab.th, lab.bed
    out = {}
    H298, H873 = th.reaction_enthalpy(298.15) / 1e3, th.reaction_enthalpy(T_FEED) / 1e3
    for j, name in enumerate(("comb", "smr", "wgs")):
        out[f"dH298_{name}_kJ"], out[f"dH873_{name}_kJ"] = H298[j], H873[j]
    for tag, h in (("298", H298), ("873", H873)):
        out[f"O2_CH4_thermoneutral_{tag}"] = autothermal_ratio(h)
    out["H2_max_per_CH4"] = 4 - 2 * O2_CH4
    out["K_smr_873_bar2"], out["K_wgs_873"] = th.equilibrium_constants(T_FEED)
    n = np.array([0.7, 0.1, 1.5, 0.1, 0.6, 0.2])
    r = rates(1.1 * n / n.sum(), 950.0, th.equilibrium_constants(950.0))
    out.update({f"rate_r{j + 1}_state": r[j] for j in range(3)})
    out["flux_0.3bar_873K"] = hydrogen_flux(0.3, T_FEED)
    for P in (1, 2, 3):
        n = equilibrium(th, T_FEED, P, feed_moles())
        out[f"eq873_X_{P}bar"], out[f"eq873_H2_{P}bar"] = 1 - n[CH4], n[H2]
    for P in (1.013, 1.183, 2, 3, 5, 10):
        out[f"level_{P:g}bar"] = level(th, P)
    xf = xu_froment_constants
    out["level_xf_1.183bar"] = level(th, 1.183, constants=xf)
    out["level_noshift_1.013bar"], out["level_noshift_1.183bar"] = (level(th, P, shift=False) for P in (1.013, 1.183))
    out["level_O2_0.34_1.183bar"], out["level_O2_0.30_1.183bar"] = (level(th, 1.183, feed_moles(o)) for o in (0.34, 0.30))
    out["level_SC3_1.183bar"] = level(th, 1.183, feed_moles(h2o=3.0))
    out["level_Tin773_1.183bar"] = level(th, 1.183, T_in=773.15)
    out["P_level_700C_bar"] = one_root(lambda P: level(th, P) - T_LIMIT, 2, 6, 1e-11, 4)
    out["P_level_700C_xf_bar"] = one_root(lambda P: level(th, P, constants=xf) - T_LIMIT, 2, 6, 1e-11, 4)
    out["O2_level_700C_5bar"] = one_root(lambda o: level(th, 5.0, feed_moles(o)) - T_LIMIT, 0.2, 0.379, 1e-12, 4)
    n = equilibrium(th, 893.7, 1.013, feed_moles())
    out["surplus_fig9_exit_kJ"] = (feed_moles() @ th.h(T_FEED) - n @ th.h(893.7)) / 1e3
    out["eq_SCO_893.7K_1.013bar"] = n[CO] / (n[CO] + n[CO2])
    for T in (973.15, 950.0):
        out[f"plug_z_{T:g}K_mm"] = 1e3 * plug_bare_length(th, T)
    s = lab.second_route()
    out["collocation_30mm_z_700C_mm"], out["collocation_30mm_T_exit_K"] = s["colloc_mm"], s["colloc_T"]

    def lim(read, **k):
        return lab.ladder(read, **k)["limit"]

    def mm(b):
        return 1e3 * b.bare_length()

    def end(b):
        return b.T_exit

    def got(b):
        return b.removed

    B = dict(membrane=False)
    out["bare_level_const_P_K"] = lim(end, dp=0.0, **B)
    out["bare_T_exit_K"], out["bare_z_700C_mm"] = lim(end, **B), lim(mm, **B)
    out["bare_z_950K_mm"] = lim(lambda b: 1e3 * b.bare_length(950.0), **B)
    out["bare_z_700C_lam0.1_mm"] = lim(mm, lam0=0.1, **B)
    out["bare_z_700C_lam1.6_int_mm"] = lim(mm, lam0=1.6, interstitial=True, **B)
    out["bare_z_700C_reforming_x0.5_mm"], out["bare_z_700C_reforming_x2_mm"] = (lim(mm, reform=f, **B) for f in (0.5, 2.0))
    out["printed_form_T_exit_K"] = lim(end, heat="temperature", **B)
    out["mem_removed_per_CH4"], out["mem_T_exit_K"] = lim(got), lim(end)
    for tag, a in (("sep", "sep"), ("X", "X"), ("SCO", "S_CO")):
        out[f"mem_{tag}"] = lim(lambda b: getattr(b, a))
        out[f"O2_0.35_mem_{tag}"] = lim(lambda b: getattr(b, a), o2=0.35, h2o=1.65)
    out["O2_0.35_mem_T_exit_K"] = lim(end, o2=0.35, h2o=1.65)
    out["O2_0.35_bare_T_exit_K"] = lim(end, o2=0.35, h2o=1.65, **B)
    for z in (5, 10, 100):
        out[f"mem_removed_bare{z}mm"] = lim(got, bare=z / 1e3)
    out["mem_removed_O2_0.34"], out["mem_removed_SC3"] = lim(got, o2=0.34), lim(got, h2o=3.0)
    out["iso_sep"] = lim(lambda b: b.sep, isothermal=True)
    for x in (0.05, 0.1, 0.25, 0.5, 0.75):
        for tag, mem in (("mem", True), ("bed", False)):
            out[f"iso_wCH4_{tag}_{x:g}"] = lim(lambda b: float(b.at(b.w[:, CH4], x * L_T)), isothermal=True, membrane=mem)
    for k, zs in ((3, (0.02, 0.05, 0.1, 0.15)), (10, (0.01, 0.02, 0.03, 0.05))):
        x = feed_moles(O2_CH4 / k)
        c = dict(L=L_T / k, o2=O2_CH4 / k, flow=(x @ M) / (feed_moles() @ M))
        for z in zs:
            out[f"stage1of{k}_T_{1e3 * z:g}mm_K"] = lim(lambda b: float(b.at(b.T, z)), **c)
    return out


def autothermal_ratio(dH):
    """O2/CH4 at which combustion covers complete reforming and shift; ``dH`` the three reaction enthalpies."""
    a = dH[1] + dH[2]
    return 2 * a / (a - dH[0])
