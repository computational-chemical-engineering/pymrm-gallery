"""Plug-flow and dispersed-bed models for the CO2 hydrogenation kinetics of Riedel et al. (2001).

Units: pressure in MPa, rates in mol/(s g) of catalyst per carbon atom, modified residence time in
g s/cm3 with the gas volume at 0 degC and 0.1 MPa (Eq. 7), conversions, yields and selectivities in %.
Species order: CO2, CO, HC, H2, H2O, Ar. HC is C3H6, the C_nH_2n of the paper's Fig. 5 with n = 3;
Eq. 14 of the paper counts it as C3H8.
"""

from dataclasses import dataclass, replace
import itertools
import math
import warnings

import numpy as np
from scipy.integrate import ODEintWarning, odeint, solve_bvp, solve_ivp
from scipy.optimize import brentq, minimize, minimize_scalar, root

from pymrm import (NumJac, construct_convflux_upwind, construct_div, construct_grad, newton)
from pymrm.checks import find_roots, observed_orders

R_GAS = 8.314                          # J/(mol K), as printed (p. 1362); used in Eq. 15
R_MOLAR = 8.314462618                  # J/(mol K), for the molar volume at 0 degC and 0.1 MPa
SPECIES = ("CO2", "CO", "HC", "H2", "H2O", "Ar")
FEED = (0.241, 0.0, 0.0, 0.7176, 0.0, 0.0414)   # mole fractions, p. 1357
T300, T330, T360 = 573.15, 603.15, 633.15       # K
TAU_LONG = 21.4                        # g s/cm3, longest bed (p. 1357)
TAU_SHORT = 0.042                      # g s/cm3, shortest bed (p. 1357)

# Table 4 (p. 1361); columns: CO2 shift, Fischer-Tropsch, direct hydrogenation
TABLE4 = {"k0": (1.51e7, 2.58e8, 39.6), "E": (55e3, 72e3, 20e3),
          "a": (65.0, 33.0, 90.0), "b": (7.4, 2.7, 66.0)}
# Table K.18 of Iglesias Gonzalez (2015), p. 252, mol/(s kg Pa); k_DH at 330 degC is printed 19.7e-9
TABLE_K18 = {"k": {300: (1.34e-7, 2.04e-7, 1.64e-9),
                   330: (2.50e-7, 4.27e-7, 1.97e-9),
                   360: (3.96e-7, 8.50e-7, 2.45e-9)},
             "a": (65.0, 33.0, 60.0), "b": (7.5, 2.7, 66.0)}


@dataclass(frozen=True)
class Reading:
    """One way of reading the printed constants, with every variant and defect as an argument.

    Parameters
    ----------
    source : {"table4", "k18"}
        Table 4 of the paper, or Table K.18 of the later dissertation.
    unit : float
        Factor on the three constants of Table 4 (1 as printed, 1e-6 for micromol).
    mult, a_mult, b_mult : tuple of float
        Factors on k, a and b of (shift, Fischer-Tropsch, direct).
    keq_mult, keq_inverted
        Factor on, or inversion of, the equilibrium constant of the CO2 shift.
    h2_per_c : float
        H2 used per carbon atom in the Fischer-Tropsch reaction: 2 for C_nH_2n, 7/3 for propane.
    constant_flow : bool
        Partial pressures from the inlet total flow instead of the local one.
    feed : tuple of float
        Mole fractions of the feed.
    T_volume, p_volume : float
        Reference state of the gas volume in the residence time, K and MPa.
    E_FT : float or None
        Activation energy of the Fischer-Tropsch reaction, J/mol, at an unchanged value at 300 degC.
    pressure : float
        Total pressure, MPa.
    k18_unit : float
        Conversion of Table K.18 to mol/(s g MPa).
    """

    source: str = "table4"
    unit: float = 1e-6
    mult: tuple = (1.0, 1.0, 1.0)
    a_mult: tuple = (1.0, 1.0, 1.0)
    b_mult: tuple = (1.0, 1.0, 1.0)
    keq_mult: float = 1.0
    keq_inverted: bool = False
    h2_per_c: float = 2.0
    constant_flow: bool = False
    feed: tuple = FEED
    T_volume: float = 273.15
    p_volume: float = 0.1
    E_FT: float = None
    pressure: float = 1.0
    k18_unit: float = 1e3

    def times(self, k=(1.0, 1.0, 1.0), a=(1.0, 1.0, 1.0), b=(1.0, 1.0, 1.0), keq=1.0):
        """Return this reading with further factors on k, a, b and the equilibrium constant."""
        def prod(x, y):
            return tuple(u * v for u, v in zip(x, y))
        return replace(self, mult=prod(self.mult, k), a_mult=prod(self.a_mult, a),
                       b_mult=prod(self.b_mult, b), keq_mult=self.keq_mult * keq)

    def k(self, T):
        """Rate constants (shift, FT, direct) at temperature T (K), mol/(s g MPa) per carbon atom."""
        if self.source == "k18":
            base = [self.k18_unit * x for x in TABLE_K18["k"][round(T - 273.15)]]
        else:
            E = list(TABLE4["E"])
            k0 = list(TABLE4["k0"])
            if self.E_FT is not None:
                k0[1] *= math.exp((self.E_FT - E[1]) / (R_GAS * T300))
                E[1] = self.E_FT
            base = [self.unit * k0[j] * math.exp(-E[j] / (R_GAS * T)) for j in range(3)]
        return tuple(m * x for m, x in zip(self.mult, base))

    def ab(self):
        """Inhibition coefficients a (H2O) and b (CO2) of the three reactions."""
        t = TABLE_K18 if self.source == "k18" else TABLE4
        return (tuple(m * x for m, x in zip(self.a_mult, t["a"])),
                tuple(m * x for m, x in zip(self.b_mult, t["b"])))

    def keq(self, T):
        """Equilibrium constant of the CO2 shift, the inverse of K'eq of Eq. 5."""
        K = keq_shift(T) * self.keq_mult
        return 1.0 / K if self.keq_inverted else K

    def v_molar(self):
        """Molar gas volume at the reference state of the residence time, cm3/mol."""
        return R_MOLAR * self.T_volume / self.p_volume


MICROMOL = Reading()                                    # "micromol only"
FACTOR3 = Reading(mult=(1.0, 3.0, 3.0))                 # "micromol with the factor 3"
DISSERTATION = Reading(source="k18")                    # "dissertation constants"
PRINTED = Reading(unit=1.0)                             # the printed unit
FT_ONLY = Reading(mult=(1.0, 3.0, 1.0))                 # factor 3 on the Fischer-Tropsch constant only
AB_THIRD = Reading(a_mult=(1.0, 1 / 3, 1.0), b_mult=(1.0, 1 / 3, 1.0))
NO_DIRECT = (1.0, 1.0, 0.0)


def keq_shift(T):
    """Equilibrium constant of CO2 + H2 = CO + H2O: Keq = 1/K'eq with Eq. 5 (p. 1356)."""
    return 10.0 ** -(2073.0 / T - 2.029)


def stoichiometry(h2_per_c=2.0):
    """Coefficients (species, reaction) per carbon atom: shift, Fischer-Tropsch, direct."""
    h = h2_per_c
    return np.array([[-1.0, 0.0, -1.0],
                     [1.0, -1.0, 0.0],
                     [0.0, 1 / 3, 1 / 3],
                     [-1.0, -h, -h - 1.0],
                     [1.0, 1.0, 2.0],
                     [0.0, 0.0, 0.0]])


# codehealth: allow params -- the arguments of Table 2: pressures, k, a, b and Keq
def rate_laws(p, k, a, b, K):
    """The three rates of Table 2 (p. 1356) from partial pressures p = (CO2, CO, H2, H2O)."""
    A, C, H, W = p
    return (k[0] * (A * H - C * W / K) / (C + a[0] * W + b[0] * A),
            k[1] * C * H / (C + a[1] * W + b[1] * A),
            k[2] * A * H / (C + a[2] * W + b[2] * A))


def _flow_rhs(reading, T):
    """Right-hand side of the six flows (mol per mol of feed gas) in tau, as plain floats."""
    k, (a, b), K = reading.k(T), reading.ab(), reading.keq(T)
    VN, P, h, fixed = reading.v_molar(), reading.pressure, reading.h2_per_c, reading.constant_flow
    n_in = sum(reading.feed)

    def rhs(F):
        s = P / (n_in if fixed else F[0] + F[1] + F[2] + F[3] + F[4] + F[5])
        r1, r2, r3 = rate_laws((F[0] * s, F[1] * s, F[3] * s, F[4] * s), k, a, b, K)
        r1, r2, r3 = VN * r1, VN * r2, VN * r3
        return (-r1 - r3, r1 - r2, (r2 + r3) / 3, -r1 - h * r2 - (h + 1) * r3, r1 + r2 + 2 * r3, 0.0)
    return rhs


def _integrate(fun, y0, x, steps=100000):
    """LSODA march; raises when it does not reach the end."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ODEintWarning)       # the message is checked here
        y, info = odeint(fun, y0, x, rtol=1e-10, atol=1e-14, mxstep=steps, full_output=True)
    if info["message"] != "Integration successful.":
        raise RuntimeError(f"plug-flow march: {info['message']}")
    return y


def outputs(F, feed=FEED):
    """Conversion of CO2 and yields of CO and hydrocarbons (%) from flows with species last."""
    F = np.asarray(F)
    return np.stack([100 * (1 - F[..., 0] / feed[0]), 100 * F[..., 1] / feed[0],
                     300 * F[..., 2] / feed[0]], axis=-1)


def plug_flow_flows(reading, taus, T=T300):
    """The six flows (mol per mol of feed gas) at increasing residence times."""
    rhs = _flow_rhs(reading, T)
    return _integrate(lambda F, t: rhs(F.tolist()), reading.feed, np.concatenate([[0.0], taus]))[1:]


def plug_flow(reading, taus, T=T300):
    """March the six flows along the bed (LSODA).

    Returns an array (len(taus), 3): conversion, yield of CO, yield of hydrocarbons, in %.
    """
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    order = np.argsort(taus)
    out = np.empty((len(taus), 3))
    out[order] = outputs(plug_flow_flows(reading, taus[order], T), reading.feed)
    return out


def along_conversion(reading, X, T=T300):
    """March the flows with the conversion as the independent variable.

    Returns a dictionary with S_HC and S_CO (C %), tau (g s/cm3) and the flows at each X (%).
    """
    X = np.atleast_1d(np.asarray(X, dtype=float))
    order = np.argsort(X)
    rhs, f0 = _flow_rhs(reading, T), reading.feed[0]

    def dy(y, x):
        d = rhs(y.tolist())
        if d[0] >= 0:
            raise RuntimeError("no conversion left to march along")
        q = f0 / (-100 * d[0])                       # d tau / d X, X in %
        return (d[0] * q, d[1] * q, d[2] * q, d[3] * q, d[4] * q, 0.0, q)
    try:
        y = _integrate(dy, tuple(reading.feed) + (0.0,), np.concatenate([[0.0], X[order]]),
                       steps=5000)[1:]
    except RuntimeError:                 # shift at equilibrium: d tau/dX is not finite to working precision
        y = _along_residence_time(reading, X[order], T)
    F = np.empty((len(X), 7))
    F[order] = y
    o = outputs(F[:, :6], reading.feed)
    return {"S_CO": 100 * o[:, 1] / X, "S_HC": 100 * o[:, 2] / X, "tau": F[:, 6], "F": F[:, :6]}


def _along_residence_time(reading, X, T, tau_end=1e8):
    """Second route to ``along_conversion``: march in tau (Radau) and find where each X is reached."""
    rhs, f0 = _flow_rhs(reading, T), reading.feed[0]

    def reached(t, F):
        return 100 * (1 - F[0] / f0) - X[len(X) - 1] - 1e-6
    reached.terminal = True
    s = solve_ivp(lambda t, F: rhs(F.tolist()), (0, tau_end), reading.feed, method="Radau", rtol=1e-9,
                  atol=1e-13, dense_output=True, events=reached)
    if s.status != 1:
        raise RuntimeError("the conversion is not reached")
    end = float(s.t_events[0][0])
    out = np.empty((len(X), 7))
    for i, x in enumerate(X):
        t = brentq(lambda u: 100 * (1 - s.sol(u)[0] / f0) - x, 0.0, end, xtol=1e-12, rtol=1e-12)
        out[i, :6], out[i, 6] = s.sol(t), t
    return out


def plug_flow_extents(reading, tau, T=T300, h2_per_c=None):
    """Second route: three reaction extents instead of six flows, by Radau. Returns X, Y_CO, Y_HC."""
    nu = stoichiometry(reading.h2_per_c if h2_per_c is None else h2_per_c)
    feed, VN = np.array(reading.feed), reading.v_molar()
    k, (a, b), K = reading.k(T), reading.ab(), reading.keq(T)

    def dxi(_, xi):
        F = feed + nu @ xi
        p = reading.pressure * F / F.sum()
        return VN * np.array(rate_laws((p[0], p[1], p[3], p[4]), k, a, b, K))
    s = solve_ivp(dxi, (0, tau), np.zeros(3), method="Radau", rtol=1e-11, atol=1e-14)
    if s.status != 0:
        raise RuntimeError(s.message)
    return outputs(feed + nu @ s.y[:, s.t.size - 1], feed)


def initial_selectivity(reading, T=T300):
    """Hydrocarbon selectivity (C %) in the limit of zero conversion, closed form."""
    k, (_, b) = reading.k(T), reading.ab()
    return 100 * (k[2] / b[2]) / (k[0] / b[0] + k[2] / b[2])


# codehealth: allow params -- a function, its range and two choices of the scan
def single_root(f, lo, hi, n_scan=64, log=False):
    """The one root of f on [lo, hi]; raises unless the scan finds exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {r['message']}")
    return float(r["roots"][0])


def max_co_yield(reading, T=T300):
    """Largest yield of CO along the bed (%) and the conversion where it occurs."""
    rhs = _flow_rhs(reading, T)

    def net_co(X):
        return rhs(along_conversion(reading, X, T)["F"][0])[1]
    X = single_root(net_co, 1.0, 45.0, 32)
    return float(along_conversion(reading, X, T)["S_CO"][0]) * X / 100, X


def equal_selectivity(reading, T=T300):
    """Conversion (%) at which S_HC equals S_CO."""
    def gap(X):
        s = along_conversion(reading, X, T)
        return float(s["S_HC"][0] - s["S_CO"][0])
    return single_root(gap, 5.0, 45.0, 16)


def shift_equilibrium(T, ratio=3.0):
    """Conversion (%) at equilibrium of the CO2 shift alone, for H2/CO2 = ratio."""
    K = keq_shift(T)
    # x^2 = K (1 - x)(ratio - x)
    qa, qb, qc = 1 - K, K * (1 + ratio), -K * ratio
    return 100 * (-qb + math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa)


# --------------------------------------------------------------------------------------------------
# Scores on the paper's calculated curves (digitised)

CURVES = ("Fig. 7 X", "Fig. 3 X", "Fig. 3 Y_HC", "Fig. 3 Y_CO", "Fig. 4 S_HC", "Fig. 4 S_CO")


def drawn_curves(data):
    """Digitised nodes of the paper's calculated curves at 300 degC, {name: (abscissa, value)}.

    The residence times of the Fig. 7 points are not printed. The first point is at 0.042 (printed); a
    point with a measured conversion above 22 % takes the time of the run in Fig. 3 with the nearest
    measured conversion among those beyond 0.6 g s/cm3. The four points between are left out.

    Parameters
    ----------
    data : dict
        The tables "fig3", "fig4" and "fig7".
    """
    f3, f4, f7 = data["fig3"], data["fig4"], data["fig7"]
    d = {}
    runs = f3[(f3.kind == "measured") & (f3.quantity == "X_CO2") & (f3.tau_g_s_per_cm3 > 0.6)]
    tau_run, x_run = runs.tau_g_s_per_cm3.to_numpy(), runs.percent.to_numpy()
    s7 = f7[f7.T_C == 300]
    tau7, x7 = [TAU_SHORT], [s7.X_calculated_percent.to_numpy()[0]]
    for m, c in zip(s7.X_measured_percent.to_numpy(), s7.X_calculated_percent.to_numpy()):
        if m > 22:
            tau7.append(tau_run[int(np.abs(x_run - m).argsort()[0])])
            x7.append(c)
    d["Fig. 7 X"] = (np.array(tau7), np.array(x7))
    cur = f3[f3.kind == "model curve"]
    for q, name in (("X_CO2", "Fig. 3 X"), ("Y_HC", "Fig. 3 Y_HC"), ("Y_CO", "Fig. 3 Y_CO")):
        s = cur[cur.quantity == q]
        d[name] = (s.tau_g_s_per_cm3.to_numpy(), s.percent.to_numpy())
    cur = f4[f4.kind == "model curve"]
    for q in ("S_HC", "S_CO"):
        s = cur[cur.quantity == q]
        d["Fig. 4 " + q] = (s.X_CO2_percent.to_numpy(), s.selectivity_C_percent.to_numpy())
    return d


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def score(reading, curves, shift=0.0, tau_shift=0.0):
    """Root mean square distance (percentage points) of a reading to each drawn curve.

    "worst" is the largest of the six; "all" is the root of the mean of the six squared distances, so
    that each curve has the same weight. shift and tau_shift move every digitised value and time by a
    reading error (not the printed time 0.042).
    """
    names = CURVES[:4]
    taus = np.concatenate([curves[n][0] for n in names]) + tau_shift
    taus[0] = curves[names[0]][0][0]
    y = plug_flow(reading, taus)
    s = along_conversion(reading, np.concatenate([curves[n][0] for n in CURVES[4:]]))
    out, i, n4 = {}, 0, len(curves[CURVES[4]][0])
    for name, col in zip(names, (0, 0, 2, 1)):
        n = len(curves[name][0])
        out[name] = _rms(y[i:i + n, col] - curves[name][1] - shift)
        i += n
    out[CURVES[4]] = _rms(s["S_HC"][:n4] - curves[CURVES[4]][1] - shift)
    out[CURVES[5]] = _rms(s["S_CO"][n4:] - curves[CURVES[5]][1] - shift)
    six = [out[c] for c in CURVES]
    out["worst"], out["least"], out["all"] = max(six), min(six), _rms(np.array(six))
    return out


MULTIPLIERS = {                       # the ten constants, and the three k together, each as keywords of Reading.times
    "all three k": lambda m: dict(k=(m, m, m)),
    "k shift": lambda m: dict(k=(m, 1, 1)), "k FT": lambda m: dict(k=(1, m, 1)),
    "k direct": lambda m: dict(k=(1, 1, m)),
    "a shift": lambda m: dict(a=(m, 1, 1)), "a FT": lambda m: dict(a=(1, m, 1)),
    "a direct": lambda m: dict(a=(1, 1, m)),
    "b shift": lambda m: dict(b=(m, 1, 1)), "b FT": lambda m: dict(b=(1, m, 1)),
    "b direct": lambda m: dict(b=(1, 1, m)), "Keq": lambda m: dict(keq=m)}


def refit_one(base, curves, name):
    """Best multiplier (0.01 to 100) of one constant on the six curves; returns multiplier and scores."""
    def f(lm):
        return score(base.times(**MULTIPLIERS[name](10.0 ** lm)), curves)["all"]
    grid = np.linspace(-2, 2, 21)
    i = int(np.argsort([f(g) for g in grid])[0])
    r = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 20)]), method="bounded",
                        options={"xatol": 1e-5})
    m = 10.0 ** float(r.x)
    return m, score(base.times(**MULTIPLIERS[name](m)), curves)


def refit_unit_and_factor(curves, leave_out=None, base=MICROMOL):
    """Free refit of the unit (in 1e-6) and of the factor on k_FT and k_DH; returns both and the rms."""
    use = [c for c in CURVES if c != leave_out]

    def f(x):
        u, m = math.exp(x[0]), math.exp(x[0] + x[1])
        s = score(base.times(k=(u, m, m)), curves)
        return _rms(np.array([s[c] for c in use]))
    start = np.array([0.0, math.log(2.0)])
    r = minimize(f, start, method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-8,
                          "initial_simplex": start + np.array([[0, 0], [0.3, 0], [0, 0.3]])})
    if not r.success:
        raise RuntimeError(r.message)
    return math.exp(r.x[0]), math.exp(r.x[1]), float(r.fun)


# codehealth: allow params -- target, temperature, bed, and two variants of the reading
def ft_multiplier_for(X, T, tau=TAU_LONG, direct=1.0, base=MICROMOL):
    """Multiplier of k_FT (0.05 to 20) with which the bed reaches the conversion X (%)."""
    def f(m):
        return plug_flow(base.times(k=(1, m, direct)), tau, T)[0, 0] - X
    return single_root(f, 0.05, 20.0, 16, log=True)


def best_assignment(reading, T, drawn, settings):
    """Assign increasing residence times to drawn conversions; first and last settings are fixed.

    Returns the smallest root mean square distance over all increasing choices from ``settings`` and
    the times chosen.
    """
    X = plug_flow(reading, settings, T)[:, 0]
    n, m = len(drawn), len(settings)
    cost = (X[None, :] - np.asarray(drawn)[:, None]) ** 2
    best = np.full((n, m), np.inf)
    back = np.zeros((n, m), dtype=int)
    best[0, 0] = cost[0, 0]
    for i in range(1, n):
        for j in range(i, m):
            q = int(np.argsort(best[i - 1, :j], kind="stable")[0])
            best[i, j], back[i, j] = best[i - 1, q] + cost[i, j], q
    j, path = m - 1, []
    for i in range(n - 1, -1, -1):
        path.append(j)
        j = back[i, j]
    return math.sqrt(best[n - 1, m - 1] / n), [float(settings[j]) for j in path[::-1]]


# --------------------------------------------------------------------------------------------------
# The laboratory bed with axial dispersion (not in the paper)

D_TUBE = 0.9                          # cm, inner diameter (p. 1357)
D_PARTICLE = 0.0325                   # cm, middle of the printed 250 to 400 um (CHOSEN)
POROSITY = 0.4                        # CHOSEN


def diffusivity_h2_co2(T, p=1.0):
    """H2-CO2 diffusivity (cm2/s), Fuller, Schettler and Giddings (1966), Eq. 4; p in MPa."""
    return (1.00e-3 * T ** 1.75 * math.sqrt(1 / 2.016 + 1 / 44.01)
            / (p / 0.101325 * (7.07 ** (1 / 3) + 26.9 ** (1 / 3)) ** 2))


def dispersion(flow, T=T300, p=1.0, pe_particle=None):
    """Velocity and axial dispersion coefficient of the laboratory bed.

    Parameters
    ----------
    flow : float
        Gas flow in cm3/min at 0 degC and 0.1 MPa.
    pe_particle : float or None
        Given u d_p/D_L, instead of the correlation of Edwards and Richardson (1968), Eq. 17.

    Returns
    -------
    dict
        u (interstitial, cm/s), D_L (cm2/s) and pe = u d_p/D_L.
    """
    area = math.pi / 4 * D_TUBE ** 2
    u = flow / 60 * (T / 273.15) * (0.1 / p) / (area * POROSITY)
    x = u * D_PARTICLE
    if pe_particle is None:
        Dm = diffusivity_h2_co2(T, p)
        DL = 0.73 * Dm + 0.5 * x / (1 + 9.7 * Dm / x)
    else:
        DL = x / pe_particle
    return {"u": u, "D_L": DL, "pe": x / DL}


def bodenstein(flow, length, pe_particle=None):
    """Bodenstein number u L/D_L of the bed of the given length (cm)."""
    d = dispersion(flow, pe_particle=pe_particle)
    return d["u"] * length / d["D_L"]


def bed_length(mass_catalyst, bulk_density, dilution=10.0):
    """Length (cm) of a bed of catalyst with ``dilution`` times its mass of silica."""
    return mass_catalyst * (1 + dilution) / (bulk_density * math.pi / 4 * D_TUBE ** 2)


class DispersedBed:
    """Steady isothermal bed with axial dispersion, finite volumes in pymrm.

    The unknowns are the convective flows g_i = N_t y_i (mol per mol of feed gas), field shape
    (n, 6); y = g/sum(g). In s = x/L:

        d/ds [ g_i - (1/Bo) dy_i/ds ] = tau V_N sum_j nu_ij r_j(y)

    with the total flux equal to the feed at s = 0 (Danckwerts) and dy_i/ds = 0 at s = 1.

    Parameters
    ----------
    inlet : {"danckwerts", "dirichlet"}
        "dirichlet" sets y = feed at the inlet face instead, a defect for the break table.
    """

    # codehealth: allow params -- the reading, the grid, the bed and one defect switch
    def __init__(self, reading, n, tau, Bo, T=T300, inlet="danckwerts"):
        self.reading, self.n, self.shape, self.Bo = reading, n, (n, 6), Bo
        self.feed = np.array(reading.feed)
        self.x_f = np.linspace(0, 1, n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.k, (self.a, self.b), self.K = reading.k(T), reading.ab(), reading.keq(T)
        self.scale = tau * reading.v_molar()
        self.nu = stoichiometry(reading.h2_per_c)
        self.start = np.maximum(plug_flow_flows(reading, tau * self.x_c, T), 1e-9)
        feed = self.feed[None, :]
        # convection: g = feed at s = 0; at s = 1 the last cell value leaves
        bc_conv = ({"a": 0, "b": 1, "d": feed}, {"outflow": True})
        # dispersion: no dispersive flux at s = 0 (all of the feed is in g) and dy/ds = 0 at s = 1
        left = {"a": 1, "b": 0, "d": 0} if inlet == "danckwerts" else {"a": 0, "b": 1, "d": feed}
        bc_disp = (left, {"a": 1, "b": 0, "d": 0})
        # constant operators, assembled once; nu = 0: Cartesian, constant area
        div = construct_div(self.shape, self.x_f, nu=0)
        conv, conv_bc = construct_convflux_upwind(self.shape, self.x_f, self.x_c, bc=bc_conv, v=1.0)
        grad, grad_bc = construct_grad(self.shape, self.x_f, self.x_c, bc=bc_disp)
        self.A_g, self.A_y = div @ conv, div @ grad * (-1 / Bo)
        self.c0 = div @ (conv_bc - grad_bc / Bo)
        self.jac_y, self.jac_s = NumJac(self.shape), NumJac(self.shape)

    @staticmethod
    def fractions(g):
        """Mole fractions from the component flows."""
        return g / g.sum(axis=-1, keepdims=True)

    def source(self, g):
        """Production of the six species per unit of s, mol per mol of feed gas."""
        p = self.reading.pressure * self.fractions(g)
        r = rate_laws((p[..., 0], p[..., 1], p[..., 3], p[..., 4]), self.k, self.a, self.b, self.K)
        return self.scale * np.stack(r, axis=-1) @ self.nu.T

    def residual(self, g):
        """Residual and Jacobian for ``pymrm.newton``."""
        g = g.reshape(self.shape)
        y, Jy = self.jac_y(self.fractions, g)
        s, Js = self.jac_s(self.source, g)
        res = self.A_g @ g.reshape(-1, 1) + self.A_y @ y.reshape(-1, 1) + self.c0 - s.reshape(-1, 1)
        return res, self.A_g + self.A_y @ Jy - Js

    def solve(self):
        """Solve and return X, Y_CO, Y_HC (%) at the outlet."""
        sol = newton(self.residual, self.start, tol=1e-10, maxfev=50)
        if not sol.success:
            raise RuntimeError(f"dispersed bed: {sol.message}")
        self.g = sol.x.reshape(self.shape)
        # outflow: the outlet face carries the value of the last cell
        return outputs(self.g[self.n - 1], self.feed)


# codehealth: allow params -- the arguments of DispersedBed, passed through, and the grids
def dispersed_ladder(reading, Bo, tau=TAU_LONG, T=T300, ns=(100, 200, 400, 800), inlet="danckwerts"):
    """Outlet (X, Y_CO, Y_HC) on a ladder of grids; returns the values and the Richardson limit.

    First-order upwind: with the last two grids, limit = 2 q(2n) - q(n).
    """
    v = np.array([DispersedBed(reading, n, tau, Bo, T, inlet).solve() for n in ns])
    return v, 2 * v[len(ns) - 1] - v[len(ns) - 2]


def dispersed_bvp(reading, Bo, tau=TAU_LONG, T=T300):
    """Second route for the dispersed bed: three extents and six mole fractions by collocation.

    The species balance integrates to N_i = feed_i + sum_j nu_ij xi_j, so
        d xi_j/ds = tau V_N r_j(y),   dy_i/ds = Bo (N_t y_i - N_i),
        xi_j(0) = 0,                  dy_i/ds(1) = 0.
    """
    feed, nu, P = np.array(reading.feed), stoichiometry(reading.h2_per_c), reading.pressure
    k, (a, b), K = reading.k(T), reading.ab(), reading.keq(T)
    scale = tau * reading.v_molar()

    def rhs(s, u):
        N = feed[:, None] + nu @ u[:3]
        y = u[3:]
        r = rate_laws((P * y[0], P * y[1], P * y[3], P * y[4]), k, a, b, K)
        return np.vstack([scale * np.array(r), Bo * (N.sum(0) * y - N)])

    def bc(u0, u1):
        N = feed + nu @ u1[:3]
        return np.concatenate([u0[:3], N.sum() * u1[3:] - N])

    s = np.linspace(0, 1, 401)
    F = np.vstack([feed, plug_flow_flows(reading, tau * s[1:], T)])
    xi_shift = feed[0] - F[:, 0]                          # guess: no direct reaction
    guess = np.vstack([xi_shift, xi_shift - F[:, 1], 0 * s, (F / F.sum(1, keepdims=True)).T])
    sol = solve_bvp(rhs, bc, s, guess, tol=1e-9, max_nodes=100000)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return outputs(feed + nu @ sol.sol(1.0)[:3], feed)


# --------------------------------------------------------------------------------------------------
# Studies: each returns named results; a defect enters through an argument, so that the results and
# the break table run the same code

THRESHOLD = 2.5                       # points, CHOSEN: a reading "gives the curves" below it


def study_unit(unit=1.0):
    """R1: inlet rate over CO2 fed, and the conversion of the shortest bed, with a factor on the constants."""
    return {"unit_ratio": unit_check(unit)["ratio"],
            "X_printed_unit_short": plug_flow(replace(PRINTED, unit=unit), TAU_SHORT)[0, 0]}


def study_reading(reading, curves, tag, errors=(0.3, 0.05)):
    """R2, R3: scores on the six drawn curves, also with every point moved by its reading error."""
    s = score(reading, curves)
    moved = [score(reading, curves, i * errors[0], j * errors[1]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return {f"worst_{tag}": s["worst"], f"all_{tag}": s["all"], f"least_{tag}": s["least"],
            f"worst_{tag}_read_high": max(m["worst"] for m in moved),
            f"worst_{tag}_read_low": min(m["worst"] for m in moved)}


def study_longest(reading, tag, tau=TAU_LONG):
    """Conversion of the longest bed at the three temperatures."""
    return {f"X_{tag}_{t}": plug_flow(reading, tau, T)[0, 0]
            for t, T in ((300, T300), (330, T330), (360, T360))}


def study_single(base, curves):
    """R2: refit one constant at a time; table, number that pass, the Fischer-Tropsch multiplier."""
    rows = {n: refit_one(base, curves, n) for n in MULTIPLIERS}
    worst = {n: s["worst"] for n, (_, s) in rows.items()}
    return {"table": rows, "single_worst": list(worst.values()),
            "single_count": sum(w < THRESHOLD for w in worst.values()),
            "single_margin": min(abs(w / THRESHOLD - 1) for w in worst.values()),
            "single_ft": rows["k FT"][0], "single_next": min(w for n, w in worst.items() if n != "k FT")}


def study_free(curves, base=MICROMOL):
    """R2: free refit of unit and factor, with all six curves and with each left out in turn."""
    f, m, _ = refit_unit_and_factor(curves, None, base)
    out = {c: refit_unit_and_factor(curves, c, base) for c in CURVES}
    return {"free_unit": f, "free_factor": m, "without": out,
            "free_unit_min": min(v[0] for v in out.values()), "free_unit_max": max(v[0] for v in out.values()),
            "free_factor_min": min(v[1] for v in out.values()),
            "free_factor_max": max(v[1] for v in out.values())}


def study_k18(k18_unit=1e3):
    """R3: constants of Table K.18 over those of Table 4 in micromol, at three temperatures."""
    r = np.array([np.array(replace(DISSERTATION, k18_unit=k18_unit).k(T)) / np.array(MICROMOL.k(T))
                  for T in (T300, T330, T360)])
    return {"ratios": r, "k18_shift_min": r[:, 0].min(), "k18_shift_max": r[:, 0].max(),
            "k18_ft_min": r[:, 1].min(), "k18_ft_max": r[:, 1].max(),
            "k18_direct_min": r[:, 2].min(), "k18_direct_max": r[:, 2].max()}


def study_table_differences(k18=TABLE_K18, table4=TABLE4):
    """R3: the two values of the direct reaction in which Table K.18 differs from Table 4: its water
    constant a, and its rate constant at 330 degC (mol/(s kg Pa), as read here)."""
    return {"a_direct_thesis": k18["a"][2], "a_direct_paper": table4["a"][2],
            "k_direct_330_read": k18["k"][330][2]}


def study_bed(factor3=FACTOR3, dissertation=DISSERTATION, X=45.0):
    """R2: catalyst needed for the conversion X with micromol only, over that of the other readings."""
    t = [float(along_conversion(r, X)["tau"][0]) for r in (MICROMOL, factor3, dissertation)]
    return {"tau": t, "bed_ratio_factor3": t[0] / t[1], "bed_ratio_dissertation": t[0] / t[2]}


# codehealth: allow params -- the cases, and one argument per defect of the break table
def study_direct(factors=(2.73, 3.0, 3.43), dissertation=DISSERTATION, k_direct=1.0, X=3.35, micromol=MICROMOL):
    """R5: hydrocarbon selectivity at X without the direct reaction, and its limit at zero conversion."""
    rs = [MICROMOL.times(k=(1, m, 0)) for m in factors] + [dissertation.times(k=NO_DIRECT)]
    s = [float(along_conversion(r, X)["S_HC"][0]) for r in rs]
    return {"values": s, "direct_min": min(s), "direct_max": max(s),
            "S_no_direct_micromol": float(along_conversion(micromol.times(k=NO_DIRECT), X)["S_HC"][0]),
            "S_initial": initial_selectivity(FACTOR3.times(k=(1, 1, k_direct)))}


def study_drawn360(low=MICROMOL, high=FACTOR3, drawn=(56.8981, 59.1861), taus=(15.0, TAU_LONG)):
    """R4: distance of two readings to the two highest calculated conversions drawn at 360 degC."""
    a, b = (plug_flow(r, taus, T360)[:, 0] - np.array(drawn) for r in (low, high))
    return {"gap_low": a, "gap_high": b, "drawn360_micromol": float(np.abs(a).max()),
            "drawn360_factor3": float(b.min())}


def study_multiplier(targets, direct=1.0, base=MICROMOL):
    """R4: multiplier of k_FT that returns the target conversion of the longest bed, per temperature."""
    return {f"ft_mult_{t}": ft_multiplier_for(X, {300: T300, 330: T330, 360: T360}[t], direct=direct,
                                              base=base) for t, X in targets.items()}


NOMINAL_RATIO = FEED[3] / FEED[0]      # H2/CO2 of the printed feed
TABLE3_KFT = (64.8, 36.0, 288.0, 136.8, 0.396, 1432.8)    # k_FT of other authors, Table 3 (p. 1357), mol/(s g MPa)
PAIR_A_FT, PAIR_B_SHIFT = 0.258, 2.44  # the pair of constants other than k_FT that also passes the six curves


def feed_with_ratio(ratio, ar=FEED[5]):
    """Feed mole fractions (CO2, CO, HC, H2, H2O, Ar) with H2/CO2 = ratio and the printed share of Ar."""
    s = 1.0 - ar
    return (s / (1.0 + ratio), 0.0, 0.0, s * ratio / (1.0 + ratio), 0.0, ar)


def study_inlet_roots(drawn, base=FACTOR3, tau=TAU_LONG):
    """R4: H2/CO2 at the printed flow, and flow (times the printed) at the printed H2/CO2, that return
    the drawn conversion of the longest bed at 330 and 360 degC."""
    out = {}
    for t, T in ((330, T330), (360, T360)):
        def by_ratio(r, T=T, t=t):
            return plug_flow(replace(base, feed=feed_with_ratio(r)), tau, T)[0, 0] - drawn[t]

        def by_flow(f, T=T, t=t):
            return plug_flow(base, tau / f, T)[0, 0] - drawn[t]
        out[f"inlet_ratio_{t}"] = single_root(by_ratio, 1.0, 8.0, 16)
        out[f"inlet_flow_{t}"] = single_root(by_flow, 0.1, 20.0, 16, log=True)
    return out


def study_feed_spread(targets, spread=0.05, direct=1.0, base=MICROMOL):
    """R4: multiplier of k_FT that returns each target conversion of the longest bed when H2/CO2 is lower
    or higher than the printed one by the fraction ``spread``."""
    out = {}
    for tag, f in (("low", 1.0 - spread), ("high", 1.0 + spread)):
        b = replace(base, feed=feed_with_ratio(NOMINAL_RATIO * f))
        for t, X in targets.items():
            out[f"ft_mult_feed_{tag}_{t}"] = ft_multiplier_for(X, TEMPERATURES[t], direct=direct, base=b)
    return out


def scaled_curves(curves, s):
    """The drawn curves with every residence time multiplied by s (selectivities are against conversion)."""
    return {n: (c[0] * s if n in CURVES[:4] else c[0], c[1]) for n, c in curves.items()}


def study_inlet_refit(curves, base=MICROMOL):
    """R4: best fit of the six curves with the inlet H2/CO2 free, and with the residence time scale free as well."""
    def f(x):
        r = replace(base, feed=feed_with_ratio(math.exp(x[0])))
        try:
            return score(r, scaled_curves(curves, math.exp(x[1])))["all"]
        except RuntimeError:          # a conversion of the selectivity curves that the feed cannot reach
            return 1e3
    lr = np.linspace(math.log(1.5), math.log(8.0), 9)
    ls = np.linspace(math.log(0.2), math.log(8.0), 9)
    one = [f([x, 0.0]) for x in lr]
    i = int(np.argmin(one))
    r1 = minimize_scalar(lambda x: f([x, 0.0]), bounds=(lr[max(i - 1, 0)], lr[min(i + 1, len(lr) - 1)]),
                         method="bounded", options={"xatol": 1e-5})
    grid = [(f([x, y]), x, y) for x in lr for y in ls]
    start = np.array(min(grid)[1:])
    r2 = minimize(f, start, method="Nelder-Mead",
                  options={"xatol": 1e-5, "fatol": 1e-9, "initial_simplex": start + np.array([[0, 0], [0.2, 0], [0, 0.2]])})

    def scores(x, y):
        return score(replace(base, feed=feed_with_ratio(math.exp(x))), scaled_curves(curves, math.exp(y)))
    s1, s2 = scores(float(r1.x), 0.0), scores(*map(float, r2.x))
    return {"inlet_ratio": math.exp(float(r1.x)), "inlet_ratio_all": s1["all"], "inlet_ratio_worst": s1["worst"],
            "inlet_flow_ratio": math.exp(float(r2.x[0])), "inlet_flow_scale": math.exp(float(r2.x[1])),
            "inlet_flow_all": s2["all"], "inlet_flow_worst": s2["worst"]}


# codehealth: allow params -- reading, temperature, drawn values, assigned times, and whether the longest bed counts
def assignment_misfit(reading, T, drawn, path, last=True):
    """Root mean square distance (points) of the conversions at the assigned times from the drawn ones;
    ``last=False`` leaves out the longest bed."""
    d = plug_flow(reading, np.asarray(path), T)[:, 0] - np.sort(np.asarray(drawn))
    return _rms(d if last else d[:-1])


def study_gap330(drawn, high=FACTOR3, low=MICROMOL, tau=TAU_LONG):
    """R4: at 330 degC, how far the paper's value of the longest bed lies below the reading ``high`` and
    above the reading ``low``."""
    return {"gap_330_factor3": plug_flow(high, tau, T330)[0, 0] - drawn,
            "gap_330_micromol": drawn - plug_flow(low, tau, T330)[0, 0]}


def study_excess(measured, reading=FACTOR3, tau=TAU_LONG):
    """R4: conversion of the longest bed with ``reading`` above the measured one, at 300, 330 and 360 degC."""
    return {f"excess_factor3_{t}": plug_flow(reading, tau, T)[0, 0] - measured[t]
            for t, T in ((300, T300), (330, T330), (360, T360))}


def study_inlet_pairs(nodes, base=MICROMOL):
    """Per run: the pair (H2/CO2, residence time factor) with which ``base`` returns the drawn conversion
    and hydrocarbon yield at each node of the curves of Fig. 3.

    ``nodes`` maps a residence time (g s/cm3) to (conversion, yield of hydrocarbons) in %. Returns
    ``inlet_pair_ratio_<tau>`` and ``inlet_pair_scale_<tau>``; raises unless two starts agree.
    """
    out = {}
    for tau, (x, y) in nodes.items():
        def miss(v, tau=tau, x=x, y=y):
            r = plug_flow(replace(base, feed=feed_with_ratio(math.exp(v[0]))), tau * math.exp(v[1]))[0]
            return [r[0] - x, r[2] - y]
        sols = [root(miss, v0, tol=1e-10) for v0 in ((math.log(3.0), 0.0), (math.log(3.5), math.log(1.5)))]
        if not all(s.success and np.abs(s.fun).max() < 1e-6 for s in sols) or np.abs(sols[0].x - sols[1].x).max() > 1e-5:
            raise RuntimeError(f"no unique pair at {tau} g s/cm3")
        out[f"inlet_pair_ratio_{tau:g}"], out[f"inlet_pair_scale_{tau:g}"] = (math.exp(float(u)) for u in sols[0].x)
    return out


def study_pair(curves, a_ft=PAIR_A_FT, b_shift=PAIR_B_SHIFT):
    """R2: the pair of constants (a of Fischer-Tropsch, b of the shift) that also passes the six curves."""
    s = score(MICROMOL.times(a=(1, a_ft, 1), b=(b_shift, 1, 1)), curves)
    return {"pair_worst": s["worst"], "pair_all": s["all"]}


# codehealth: allow params -- the cases, and one argument per defect of the break table
def study_dispersion(lengths=(8.0, 15.0, 27.0, 30.0, 33.0), pe_particle=None, inlet="danckwerts",
                     extra_bo=(800.0,), base_length=30.0, ns=(100, 200, 400, 800), read_as=None,
                     tau=TAU_LONG):
    """R6: loss of conversion by axial dispersion at the lowest flow, with the grid study."""
    levels = ns if read_as is None else read_as          # resolutions as given to observed_orders
    plug = plug_flow(FACTOR3, tau)[0]
    cases = {L: bodenstein(7.0, L, pe_particle=pe_particle) for L in lengths}
    cases.update({f"Bo {b:g}": b for b in extra_bo})
    table, orders, gaps, finest = {}, [], [], []
    for name, Bo in cases.items():
        v, lim = dispersed_ladder(FACTOR3, Bo, tau, ns=ns, inlet=inlet)
        d = np.abs(np.diff(v, axis=0))
        o = np.array([observed_orders(dict(zip(levels, v[:, j])).get, levels)["orders"]
                      for j in range(3)]).T
        orders.append(o)
        finest.append(d[len(ns) - 2].min())
        gaps.append(np.abs(lim - dispersed_bvp(FACTOR3, Bo, tau)).max())
        table[name] = {"Bo": Bo, "outlet": lim, "loss": plug[0] - lim[0], "orders": o, "values": v}
    orders = np.array(orders)
    out = {"table": table, "disp_order_min": orders.min(), "disp_order_max": orders.max(),
           "disp_gap": max(gaps), "disp_finest": min(finest),
           "Bo_low_flow": max(bodenstein(7.0, L, pe_particle=pe_particle) for L in (8.0, 15.0, 32.0)),
           "Bo_high_flow": bodenstein(140.0, 32.0, pe_particle=pe_particle)}
    if base_length in table:
        out["loss_base"] = table[base_length]["loss"]
    return out


def study_routes(h2_other=None):
    """Validation: six flows (LSODA) against three extents (Radau), three readings and temperatures,
    and selectivity by conversion against the march in tau. ``h2_other`` changes the second route."""
    gap, sel = 0.0, 0.0
    for r in (MICROMOL, FACTOR3, DISSERTATION):
        for T in (T300, T330, T360):
            a = plug_flow(r, TAU_LONG, T)[0]
            gap = max(gap, float(np.abs(a / plug_flow_extents(r, TAU_LONG, T, h2_other) - 1).max()))
        other = r if h2_other is None else replace(r, h2_per_c=h2_other)
        X = np.array([3.35, 20.0, 45.0])
        a, b = along_conversion(r, X), _along_residence_time(other, X, T300)
        sel = max(sel, float(np.abs(a["S_HC"] / (outputs(b[:, :6])[:, 2] / X * 100) - 1).max()))
    return {"routes_gap": gap, "selectivity_gap": sel}


def study_carbon(carbon_atoms=3.0):
    """Identity: conversion minus the two yields, largest over the three readings, points."""
    g = 0.0
    for r in (MICROMOL, FACTOR3, DISSERTATION):
        X, co, hc = plug_flow(r, TAU_LONG)[0]
        g = max(g, abs(X - co - hc * carbon_atoms / 3))
    return {"carbon_gap": g}


# --------------------------------------------------------------------------------------------------
# For reuse

def _check_pressures(p, total_pressure):
    """Raise on partial pressures (CO2, CO, H2, H2O) that the rate laws cannot take."""
    if not all(math.isfinite(x) and x >= 0 for x in p):
        raise ValueError("partial pressures must be finite and not negative")
    if p[0] + p[1] + p[3] == 0:
        raise ValueError("the rate laws are undefined without CO2, CO and H2O")
    if sum(p) > total_pressure * (1 + 1e-6):
        raise ValueError("the partial pressures (MPa) add up to more than total_pressure")


def _check_range(T_C, ft_multiplier, total_pressure, inlet_h2_co2):
    """Raise outside the fitted temperatures, warn away from the fitted pressure and feed."""
    if not 300 <= T_C <= 360:
        raise ValueError("the constants were fitted at 300 to 360 degC")
    if not (math.isfinite(ft_multiplier) and ft_multiplier > 0):
        raise ValueError("ft_multiplier must be positive")
    if not (total_pressure > 0 and inlet_h2_co2 > 0):
        raise ValueError("total_pressure and inlet_h2_co2 must be positive")
    if abs(total_pressure - 1) > 0.05 or abs(inlet_h2_co2 - 3) > 0.15:
        warnings.warn("the constants were fitted at 1 MPa and H2/CO2 = 3 only", stacklevel=3)
    if ft_multiplier >= 2.5 and T_C > 310:
        warnings.warn("a multiplier of 3 returns the paper's curves at 300 degC only; at 330 and 360 degC "
                      "the longest bed would convert more than was measured", stacklevel=3)


# codehealth: allow params -- the full input of the rate laws and the two conditions that limit their use
def rates(p_CO2, p_CO, p_H2, p_H2O, T_C, ft_multiplier, *, total_pressure, inlet_h2_co2):
    """Rates of the CO2 shift, Fischer-Tropsch and direct reactions, in mol/(s g) per carbon atom.

    Table 4 of Riedel et al. (2001) in micromol instead of mol, with ``ft_multiplier`` on the two
    constants that form hydrocarbons. For a potassium-promoted iron catalyst (100/13/10/10
    Fe/Al2O3/Cu/K), 1 MPa and H2/CO2 = 3 at the inlet; the paper calls the kinetics "a formal
    description for the catalytic system investigated".

    Parameters
    ----------
    p_CO2, p_CO, p_H2, p_H2O : float
        Partial pressures, MPa.
    T_C : float
        Temperature, degC, 300 to 360 (raises outside).
    ft_multiplier : float
        Required, there is no safe default. It multiplies the Fischer-Tropsch and the direct constant
        alike. 3 gives the paper's calculated curves at 300 degC. It does
        not hold at 330 and 360 degC: the paper's calculated conversion of the longest bed asks for
        about 2.2 and 0.9 there. Check a value against the measured longest bed (21.4 g s/cm3;
        51.8 % at 330 and 55.9 % at 360 degC, Fig. 2) before use. A value of 2.5 or more above 310 degC warns.
    total_pressure : float
        MPa. A value other than 1 gives a warning; partial pressures that add up to more raise.
    inlet_h2_co2 : float
        H2/CO2 at the inlet. A value away from 3 gives a warning.

    Returns
    -------
    tuple of float
        r_shift, r_FT, r_direct. CO2 disappears at r_shift + r_direct, CO forms at r_shift - r_FT and
        carbon in hydrocarbons forms at r_FT + r_direct.
    """
    p = (p_CO2, p_CO, p_H2, p_H2O)
    _check_pressures(p, total_pressure)
    _check_range(T_C, ft_multiplier, total_pressure, inlet_h2_co2)
    r = MICROMOL.times(k=(1.0, ft_multiplier, ft_multiplier))
    T = T_C + 273.15
    a, b = r.ab()
    return rate_laws(p, r.k(T), a, b, r.keq(T))


# --------------------------------------------------------------------------------------------------
# Rows of the independent check table

def crossover_co_ratio(k_ft, k_dh, b_ft, b_dh):
    """p_CO/p_CO2 at which r_FT equals r_DH of the inlet gas (p. 1361)."""
    q = k_dh / (b_dh * k_ft)
    return b_ft * q / (1 - q)


def unit_check(unit=1.0):
    """The unit without a reactor model: CO2 fed against the rate at the inlet composition.

    Returns the CO2 fed per gram of catalyst at 0.042 g s/cm3, the mean measured rate (3.35 %
    conversion), the inlet rate of the shift with ``unit`` times the printed number, all in
    mol/(s g), and the ratio of the inlet rate to the feed.
    """
    fed = FEED[0] / (MICROMOL.v_molar() * TAU_SHORT)
    k = replace(PRINTED, unit=unit).k(T300)[0]
    rate = rate_laws((FEED[0], 0.0, FEED[3], 0.0), (k, 0, 0), (65, 33, 90), TABLE4["b"], 1.0)[0]
    return {"fed": fed, "measured": 0.0335 * fed, "inlet": rate, "ratio": rate / fed}


NAMED = {"A0": MICROMOL, "A1": FACTOR3, "A1n": FACTOR3.times(k=NO_DIRECT), "A2": FT_ONLY, "A3": AB_THIRD,
         "A4": DISSERTATION}         # the names used in the check table
TEMPERATURES = {300: T300, 330: T330, 360: T360}


def _rows_constants():
    c = {}
    for tc, T in TEMPERATURES.items():
        for tag, x, y in zip(("SH", "FT", "DH"), PRINTED.k(T), DISSERTATION.k(T)):
            c[f"k{tag}_{tc}_table4_number"] = x
            c[f"ratio_K18_over_table4_{tag}_{tc}"] = y / (1e-6 * x)
        c[f"Keq_{tc}"] = keq_shift(T)
    k300 = PRINTED.k(T300)
    c["kFT_over_kDH_300"], c["kFT_over_kDH_text"] = k300[1] / k300[2], 70.4 / 0.59
    for tc in (300, 450, 500):
        c[f"shift_equilibrium_X_{tc}"] = shift_equilibrium(tc + 273.15)
    c["pCO_over_pCO2_where_rFT_equals_rDH"] = crossover_co_ratio(k300[1], k300[2], 2.7, 66.0)
    corners = [crossover_co_ratio(70.4 + i * 0.05, 0.59 + j * 0.005, 2.7 + m * 0.05, 66.0 + n * 0.05)
               for i, j, m, n in itertools.product((-1, 1), repeat=4)]
    c["same_lowest_rounding_corner"], c["same_highest_rounding_corner"] = min(corners), max(corners)
    u = unit_check()
    c["feed_rate_CO2_at_0.042_mol_per_s_g"] = u["fed"]
    c["mean_rate_measured_at_0.042_mol_per_s_g"] = u["measured"]
    c["inlet_shift_rate_number"], c["inlet_rate_over_feed_rate_printed_unit"] = u["inlet"], u["ratio"]
    c["measured_mean_over_inlet_number"] = u["measured"] / u["inlet"]
    return c


def _rows_plug_flow():
    c = {"P_X_0.042": plug_flow(PRINTED, 0.042)[0, 0]}
    taus = (0.042, 1, 7.5, 12, 21.4)
    for tag, r in NAMED.items():
        for t, row in zip(taus, plug_flow(r, taus)):
            c.update({f"{tag}_{q}_{t}": v for q, v in zip(("X", "YCO", "YHC"), row)})
    for tag, tc in itertools.product(("A0", "A1", "A4"), (330, 360)):
        v = plug_flow(NAMED[tag], (0.042, 21.4), TEMPERATURES[tc])[:, 0]
        c[f"{tag}_{tc}C_X_0.042"], c[f"{tag}_{tc}C_X_21.4"] = v
    return c


def _rows_conversion():
    c = {}
    t0, t1 = (along_conversion(r, (30, 40, 45))["tau"] for r in (MICROMOL, FACTOR3))
    for X, u0, u1 in zip((30, 40, 45), t0, t1):
        c[f"tau_for_X{X}_A0"], c[f"tau_for_X{X}_A1"], c[f"tau_ratio_X{X}"] = u0, u1, u0 / u1
    c["tau_for_X45_A4"] = float(along_conversion(DISSERTATION, 45)["tau"][0])
    c["tau_ratio_X45_A0_over_A4"] = c["tau_for_X45_A0"] / c["tau_for_X45_A4"]
    c["A1_YCO_max"] = max_co_yield(FACTOR3)[0]
    for tag in ("A0", "A1", "A1n", "A4"):
        s = along_conversion(NAMED[tag], (1, 3.35, 10, 20))["S_HC"]
        c.update({f"{tag}_SHC_at_X{X}": v for X, v in zip((1, 3.35, 10, 20), s)})
        c[f"{tag}_X_where_SHC_equals_SCO"] = equal_selectivity(NAMED[tag])
    c["A1_SHC_at_X0"] = initial_selectivity(FACTOR3)
    return c


def _rows_dispersion():
    c = {"D_H2_CO2_cm2_per_s": diffusivity_h2_co2(T300)}
    for V in (7, 140):
        c.update({f"Bo_V{V}_L{L}": bodenstein(V, L) for L in (8, 15, 32)})
        c[f"Pe_particle_V{V}"] = dispersion(V)["pe"]
    c["tau_from_2.5g_7cm3min"], c["tau_from_0.1g_140cm3min"] = 2.5 * 60 / 7, 0.1 * 60 / 140
    beds = {"Bo5": 5.0, "Bo10": 10.0, "Bo800": 800.0, **{f"L{L}": bodenstein(7, L) for L in (8, 15, 32)}}
    plug = plug_flow(FACTOR3, TAU_LONG)[0, 0]
    for tag, Bo in beds.items():
        v = dispersed_bvp(FACTOR3, Bo)
        c.update({f"disp_{tag}_{q}_21.4": x for q, x in zip(("X", "YCO", "YHC"), v)})
        c[f"loss_of_X_{tag}"] = plug - v[0]
    c["dispersion_coefficient_for_Bo800_V7_L15"] = dispersion(7)["u"] * 15 / 800
    c["density_needed_27.5g_in_15cm"] = bed_length(2.5, 1.0) / 15
    return c


def check_rows(curves, refit):
    """This module's value of every row of data/check_values.csv.

    The rows of the dispersed bed come from ``dispersed_bvp``; the finite volumes of ``DispersedBed``
    are compared with it on the page. ``refit`` is the result of ``refit_unit_and_factor(curves)``.
    """
    c = {**_rows_constants(), **_rows_plug_flow(), **_rows_conversion(), **_rows_dispersion()}
    for tag in ("A0", "A1", "A2", "A3", "A4"):
        s = score(NAMED[tag], curves)
        c.update({f"rms_{tag}_{q}": s[name] for q, name in zip(("F7", "X3", "H3", "C3", "SH4", "SC4"), CURVES)})
        c[f"rms_{tag}_all"] = s["all"]
    c["refit_f_1e-6"], c["refit_factor"], c["refit_rms_all"] = refit
    return c
