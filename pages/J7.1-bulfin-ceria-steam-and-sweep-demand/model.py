"""Equilibrium of a two-step ceria cycle: steam and nitrogen demand, efficiency, and a bed of cells (page J7.1).

Bulfin et al. (2015), Energy & Fuels 29, 1001-1009, article (A) and Supporting Information (S).
Amounts are mol per mol CeO2, pressures bar, temperatures K, energies J. ``delta`` is the number of
oxygen vacancies per Ce, ``x`` is -log10 of the final oxygen pressure of the reduction in bar.

- `Config`: every constant and every defect or competing reading used by the break table;
- `steam_batch`, `steam_limit`, `sweep_batch`, `sweep_limit`: gas demand of any oxygen carrier from
  its own equilibrium function;
- `Cycle`: the printed equations of the paper;
- `Bed`: stirred cells in series, transient, with pymrm operators and `pymrm.newton`;
- the studies (functions ``study_*``) and `run`: claim values as a function of a `Config`;
- `check_rows`: the rows of ``data/check_values.csv``.
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sps
from numpy.polynomial import polynomial as poly
from pymrm import checks, construct_convflux_upwind, construct_div, newton
from scipy.optimize import minimize_scalar
from scipy.special import expit

R = 8.314462618          # J/(mol K)
SIGMA = 5.670374419e-8   # W/(m2 K4)
C2K = 273.15
T_AMB = 298.15           # K, CHOSEN (25 C)
AS_PRINTED = (0, 0, 0, 0)
AS_DRAWN = (0, 0, 0, 1)

# S Table 2, J/(mol K), ascending powers of T. CeO2: the last two exponents are printed as -6 and -10,
# used as -8 and -12 (with the printed ones the heat capacity at 1773 K is 22 kJ/(mol K)).
CP = {
    "N2": (28.12, 8.059e-4, 6.882e-6, -3.871e-9, 6.104e-13),
    "O2": (25.38, 1.458e-2, -6.210e-6, 1.012e-9, 0.0),
    "H2": (29.99, -3.818e-3, 5.335e-6, -1.161e-9, 0.0),
    "CeO2": (37.10, 0.113, -1.19e-4, 5.69e-8, -9.62e-12),
    "H2O": (31.43, 3.332e-3, 1.115e-5, -5.448e-9, 7.543e-13),
    "CO2": (20.99, 6.768e-2, -4.960e-5, 1.779e-8, -2.495e-12),
    "CO": (28.98, -3.412e-3, 1.480e-5, -8.959e-9, 1.655e-12),
}
CP_CEO2_PRINTED = (37.10, 0.113, -1.19e-4, 5.69e-6, -9.62e-10)
# S Table 1 at 298 K: fuel, enthalpy and free energy of H2O -> H2 + O2/2 and CO2 -> CO + O2/2, J/mol
SPLIT = {"H2O": ("H2", 241.82e3, 228.61e3), "CO2": ("CO", 283.00e3, 257.23e3)}
HHV = {"H2O": 285.83e3, "CO2": 283.00e3}   # J/mol fuel, CHOSEN (not printed)


@dataclass(frozen=True)
class Config:
    """Constants, competing readings and defects of the page (defaults: the page's own case)."""

    law: str = "eq5"               # ceria equilibrium: "eq5" (A Eq. 5) or "eq44" (Bulfin 2019, Eq. 44)
    exponent: float = 0.217        # pressure exponent of A Eq. 5
    feed: float = 1e-6             # oxygen fraction of the nitrogen (1 ppm)
    subtract: bool = True          # subtract the hydrogen of pure steam (S Eq. 24)
    exact_balance: bool = False    # oxygen balance per mole of steam fed instead of S Eq. 24
    heat_capacities: bool = True   # heat capacities in ln K (S Eqs. 3 to 5)
    printed: tuple = AS_PRINTED    # places of T_ox (0) and T_rd (1) in the exponent "as printed"
    drawn: tuple = AS_DRAWN        # the same for the form that the curves follow
    alpha: float = 0.95            # completed fraction of the oxidation
    eps_gas: float = 0.75          # heat recovered from the gases (A Table 1)
    latent: float = 40.65e3        # heat of evaporation of water at 100 C, J/mol, CHOSEN
    steam_heat: float = 1.0        # multiplies the heat of the oxidiser
    n2_price: float = 37500.0      # J heat per mol N2 (15 kJ electric at 40 %)
    n2_heated: bool = True         # nitrogen is heated to T_rd
    one_stage: bool = False        # "batch" replaced by one continuous stirred stage at the end state
    least_swing: float = 0.0       # score the 16 forms only for swings of at least this, K
    most_swing: float = 1e9        # and at most this, K
    pinch: bool = True             # counter-current limit of the 2019 case with its pinch
    gamma: float = 1 - np.sqrt(0.5)  # stage parameter of the time scheme (1 gives backward Euler)
    bed_steps: tuple = (100, 200, 400)
    bed_cells: tuple = (1, 2, 3, 5, 10, 20, 40, 80, 160, 320)
    even_start: bool = False       # steam starts on an even bed also in the uneven-bed study
    brend_feed: float = 1.0        # oxygen pressure of the sweep over the final one, in the test of Eq. 8
    bed_sides: tuple = ("N2", "steam")
    kappa_as_printed: bool = False  # Bulfin (2019), Eq. 42 as printed (kappa = 2 delta)


# ---------------------------------------------------------------------------- numerics
_GX, _GW = np.polynomial.legendre.leggauss(16)
_GRADE = np.r_[0.0, np.logspace(-13, 0, 53)]


def gauss(f, edges):
    """Integral of the vectorised ``f`` over panels with 16 Gauss-Legendre points each."""
    half, mid = np.diff(edges) / 2, (edges[1:] + edges[:-1]) / 2
    return float((half[:, None] * _GW * f(mid[:, None] + half[:, None] * _GX)).sum())


def maximise(f, lo, hi, n=201, turns=1, vectorised=True, xatol=1e-13):
    """Largest value of ``f`` on [lo, hi]: a scan, then a bounded search beside the best sample.

    Raises when the scan shows more than ``turns`` changes of direction, so a second extreme cannot
    pass unseen. A maximum on an end of the interval is returned as such.

    Returns
    -------
    (value, position)
    """
    s = np.linspace(lo, hi, n)
    v = np.asarray(f(s) if vectorised else [f(q) for q in s], float)
    up = np.sign(np.diff(v))
    up = up[up != 0]
    if np.count_nonzero(np.diff(up)) > turns:
        raise ValueError("more changes of direction than expected")
    i = int(v.argmax())
    r = minimize_scalar(lambda q: -float(f(q)), bounds=(s[max(i - 1, 0)], s[min(i + 1, n - 1)]),
                        method="bounded", options={"xatol": xatol})
    return (-float(r.fun), float(r.x)) if -r.fun > v[i] else (float(v[i]), float(s[i]))


# ---------------------------------------------------------------------------- gas demand of any carrier
def _ordered(end, start):
    if not 0 < end < start:
        raise ValueError(f"the carrier must lose vacancies: 0 < end < start, got end = {end}, start = {start}")


def steam_batch(y, start, end):
    """Steam that a batch of one composition needs to go from ``start`` down to ``end`` vacancies.

    Parameters
    ----------
    y : callable
        Net fuel per mole of oxidiser fed, in equilibrium with the carrier, ``y(delta)``, vectorised.
    start, end : float
        Vacancies per formula unit before and after the oxidation, ``end < start``.
    """
    _ordered(end, start)
    if not float(y(end)) > 0:
        raise ValueError("no net fuel at the end state: no finite amount of steam reaches it")
    return gauss(lambda d: 1 / y(d), end + (start - end) * _GRADE)


def steam_limit(y, start, end):
    """Least steam of ideal counter-current flow, max of (delta - end) / y(delta): (amount, pinch)."""
    _ordered(end, start)
    if not float(y(end)) > 0:
        raise ValueError("no net fuel at the end state: no finite amount of steam reaches it")
    span = start - end
    v, s = maximise(lambda s: span * s * s / y(end + span * s * s), 0.0, 1.0, turns=2)
    return v, end + span * s * s


def sweep_batch(ratio, start, end, feed=0.0):
    """Sweep gas that a batch of one composition needs to go from ``start`` up to ``end`` vacancies.

    ``ratio(delta)`` is the amount of oxygen per amount of sweep gas in equilibrium with the carrier,
    ``feed`` the same of the entering gas.
    """
    _ordered(start, end)
    if not float(ratio(end)) > feed:
        raise ValueError("the entering gas holds too much oxygen: the end state is out of reach")
    return gauss(lambda d: 0.5 / (ratio(d) - feed), np.linspace(start, end, 41))


def sweep_limit(ratio, start, end, feed=0.0):
    """Least sweep gas of ideal counter-current flow, max of (end - delta) / 2 (X - X_in): (amount, pinch)."""
    _ordered(start, end)
    if not float(ratio(end)) >= feed:
        raise ValueError("the entering gas holds too much oxygen: the end state is out of reach")
    return maximise(lambda d: 0.5 * (end - d) / (ratio(d) - feed), start * (1 + 1e-12), end * (1 - 1e-12))


# ---------------------------------------------------------------------------- the cycle
def heat(species, t0, t1):
    """Integral of the heat capacity from t0 to t1, J/mol."""
    c = poly.polyint(CP[species])
    return float(poly.polyval(t1, c) - poly.polyval(t0, c))


def pump_line(p):
    """Pump efficiency, electricity and motor included, 0.4 P^0.544 (A Eqs. 19 and 20)."""
    return 0.4 * p**0.544


class Cycle:
    """The printed equations of Bulfin et al. (2015) for one `Config`."""

    def __init__(self, cfg=Config()):
        self.cfg = cfg
        if cfg.law == "eq5":
            self.m, self.a, self.h = 1 / cfg.exponent, np.log(8700) / cfg.exponent, 195600 / cfg.exponent
        elif cfg.law == "eq44":
            self.m, self.a, self.h = 4.64, 2 * 165 / R, 2 * 430e3
        else:
            raise ValueError(f"unknown ceria law {cfg.law!r}")
        self._lnk, self._xo2 = {}, {}

    # -- ceria (A Eq. 5) and the splitting of the oxidiser (S Eqs. 2 to 6)
    def lnp(self, d, T):
        """ln of the oxygen pressure in equilibrium with ceria of composition d."""
        return self.m * np.log((0.35 - d) / d) + self.a - self.h / (R * T)

    def p(self, d, T):
        """Oxygen pressure in equilibrium with ceria of composition d, bar."""
        return np.exp(self.lnp(d, T))

    def dlnp(self, d):
        """Derivative of ``lnp`` with respect to d."""
        return -self.m * (1 / d + 1 / (0.35 - d))

    def delta(self, T, p):
        """Vacancies per Ce in equilibrium with the oxygen pressure p."""
        return float(0.35 * expit(-(np.log(p) - self.a + self.h / (R * T)) / self.m))

    def lnk(self, T, gas="H2O"):
        """ln K of the splitting of steam or CO2, the integrals of S Eqs. 3 to 5 in closed form."""
        if (T, gas) not in self._lnk:
            fuel, dh, dg = SPLIT[gas]
            c = np.array(CP[fuel]) + 0.5 * np.array(CP["O2"]) - np.array(CP[gas])
            c = c * self.cfg.heat_capacities
            k = np.arange(1, 6)
            h0 = dh - float((c / k * 298.0**k).sum())          # enthalpy = h0 + sum c T^k / k
            i = np.arange(1, 5)
            terms = c[1:] / (i + 1) * (T**i - 298.0**i) / i
            self._lnk[T, gas] = float(-dg / (R * 298) + (h0 * (1 / 298 - 1 / T) + c[0] * np.log(T / 298)
                                                         + terms.sum()) / R)
        return self._lnk[T, gas]

    def xo2(self, T, gas="H2O"):
        """Oxygen fraction of 1 bar of pure steam or CO2, S Eq. 6: K = 2 x^1.5 / (1 - 3 x)."""
        if (T, gas) not in self._xo2:
            k, x = np.exp(self.lnk(T, gas)), 0.0
            for _ in range(200):
                old, x = x, (k * (1 - 3 * x) / 2) ** (2 / 3)
                if abs(x - old) <= 1e-15 * x:
                    break
            else:
                raise RuntimeError("fixed point of S Eq. 6 not settled")
            self._xo2[T, gas] = float(x)
        return self._xo2[T, gas]

    def state(self, Trd, Tox, x, alpha=None, gas="H2O"):
        """(delta_ox, end of the oxidation, delta_rd) for the final oxygen pressure 10^-x bar (A Eq. 7)."""
        alpha = self.cfg.alpha if alpha is None else alpha
        ox, rd = self.delta(Tox, self.xo2(Tox, gas)), self.delta(Trd, 10.0**-x)
        return ox, rd - alpha * (rd - ox), rd

    # -- gas compositions
    def oxygen_ratio(self, T):
        """Function of d: mol O2 per mol N2 in equilibrium with ceria at T and 1 bar."""
        return lambda d: 1 / np.expm1(-self.lnp(d, T))

    @property
    def feed_ratio(self):
        """Oxygen per nitrogen of the entering gas."""
        return self.cfg.feed / (1 - self.cfg.feed)

    def net_fuel(self, Tox, Trd, form, gas="H2O"):
        """Function of d: net hydrogen (or CO) fraction, S Eqs. 22 to 24.

        ``form`` = (T1, T2, T3, T4), each 0 for T_ox or 1 for T_rd, in the exponent
        -[dG(T1) + R T2 ln P(d, T3) / 2] / (R T4). (0, 0, 0, 0) is S Eq. 22 as printed.
        """
        w = (Tox, Trd)
        t1, t2, t3, t4 = (w[i] for i in form)
        k, r = self.lnk(t1, gas) * t1 / t4, 0.5 * t2 / t4
        base = 2 * self.xo2(Tox, gas) if self.cfg.subtract else 0.0
        if self.cfg.exact_balance:
            def out(d):
                p = self.p(d, Tox)
                return expit(k - r * self.lnp(d, t3)) - 2 * p / (1 - p)
            return out
        return lambda d: expit(k - r * self.lnp(d, t3)) - base

    # -- demands
    def nitrogen(self, T, end, rd, contact="batch"):
        """Nitrogen for the reduction to ``rd`` (S Eqs. 9 to 14); oxygen above 1 bar leaves by itself."""
        lo, feed = max(end, self.delta(T, 1.0)), self.cfg.feed
        if contact == "limit" and rd > lo:
            return sweep_limit(self.oxygen_ratio(T), lo, rd, self.feed_ratio)[0]
        if rd <= lo:                                           # all oxygen leaves at 1 bar
            return 0.0
        if self.cfg.one_stage:
            return 0.5 * (rd - lo) / (float(self.oxygen_ratio(T)(rd)) - self.feed_ratio)
        n = gauss(lambda d: 0.5 / (self.p(d, T) - feed) - 0.5, np.linspace(lo, rd, 41))
        return n + (lo - end) * (0.5 / (1 - feed) - 0.5)

    def oxidiser(self, Trd, Tox, end, rd, how="printed", gas="H2O"):
        """Steam (or CO2) for the oxidation to ``end``; ``how`` is "printed", "drawn" or "limit"."""
        form = self.cfg.drawn if how == "drawn" else self.cfg.printed
        y = self.net_fuel(Tox, Trd, form, gas)
        if how == "limit":
            return steam_limit(y, rd, end)[0]
        if self.cfg.one_stage and how == "printed":
            return (rd - end) / float(y(end))
        return steam_batch(y, rd, end)

    # -- heat and efficiency (A Eqs. 8 to 23, S Eq. 27)
    def pump_heat(self, T, rd, line=pump_line):
        """Heat behind the pump work of one reduction, each portion pumped at its own equilibrium pressure.

        The integral starts at the composition at 1 bar, also when the oxidation ends above it (small swings).
        """
        return gauss(lambda d: -0.5 * R * 343.15 * self.lnp(d, T) / line(self.p(d, T)),
                     np.linspace(self.delta(T, 1.0), rd, 41))

    def nitrogen_heat(self, T):
        """Heat per mole of nitrogen, J: production and heating to T."""
        c = self.cfg
        return c.n2_price + (1 - c.eps_gas) * heat("N2", T_AMB, T) * c.n2_heated

    def heats(self, Trd, swing, x, how, steam="printed", sweep="batch", alpha=None, line=pump_line, gas="H2O"):
        """Heat terms per mole of ceria, J: (reduction, ceria, oxygen removal, oxidiser) and the fuel, mol."""
        c, Tox = self.cfg, Trd - swing
        _, end, rd = self.state(Trd, Tox, x, alpha)            # delta_ox in steam, also for CO2 (S Figs. 4, 5)
        if rd <= end:
            return None
        q_rd = 1e3 * float(np.diff(poly.polyval(np.array([end, rd]),
                                                poly.polyint((478, -1158, 1790, 23368, -64929))))[0])
        warm = heat("H2O", 373.15, Tox) + c.latent if gas == "H2O" else heat("CO2", T_AMB, Tox)
        q_ox = c.steam_heat * self.oxidiser(Trd, Tox, end, rd, steam, gas) * (1 - c.eps_gas) * warm
        q_out = (self.pump_heat(Trd, rd, line) if how == "pump"
                 else self.nitrogen(Trd, end, rd, sweep) * self.nitrogen_heat(Trd))
        return (q_rd, heat("CeO2", Tox, Trd), q_out, q_ox), rd - end

    def efficiency(self, Trd, swing, x, how, recovery=0.0, gas="H2O", **kw):
        """Solar-to-fuel efficiency, A Eqs. 16 to 18, with recovered heat as in A Eqs. 21 to 23."""
        out = self.heats(Trd, swing, x, how, gas=gas, **kw)
        if out is None:
            return 0.0
        (q_rd, q_c, q_out, q_ox), fuel = out
        fuel *= HHV[gas]
        total = q_rd + q_c + q_out + q_ox
        total -= min(recovery * (q_rd - fuel + q_c), q_out + q_ox)
        return 0.9 * (3e6 - SIGMA * (Trd**4 - T_AMB**4)) / 3e6 * fuel / total

    def best_pressure(self, Trd, swing, how, **kw):
        """Best efficiency over 1 <= x <= 5: (efficiency, x)."""
        return maximise(lambda x: self.efficiency(Trd, swing, x, how, **kw), 1.0, 5.0, n=9,
                        vectorised=False, xatol=1e-5)

    def best_swing(self, Trd, how, lo=380.0, hi=850.0, **kw):
        """Best efficiency over the temperature swing and the final oxygen pressure: (efficiency, swing)."""
        return maximise(lambda s: self.best_pressure(Trd, s, how, **kw)[0], lo, hi, n=6,
                        vectorised=False, xatol=0.05)

    def best_alpha(self, Trd, swing, how, lo=0.5, hi=0.999, **kw):
        """Best efficiency over the completed fraction and the final oxygen pressure: (efficiency, alpha)."""
        return maximise(lambda a: self.best_pressure(Trd, swing, how, alpha=a, **kw)[0], lo, hi, n=8,
                        vectorised=False, xatol=1e-4)


# ---------------------------------------------------------------------------- the bed
class Bed:
    """Ceria in N stirred cells in series, crossed by gas in equilibrium with each cell.

    ``d(delta_i)/dn = -N (F_i - F_{i-1})`` for ``sign = -1`` (steam gives oxygen to the ceria) and
    ``+N (F_i - F_{i-1})`` for ``sign = +1`` (nitrogen takes it), n in mol of gas per mol of ceria. N = 1 is
    the batch of the paper; N to infinity is plug flow without axial mixing. The convection of the
    transported quantity F(delta) is `construct_convflux_upwind` with unit velocity on the ceria
    coordinate, and `construct_div`; time is ln n, with a two-stage diagonally implicit scheme.

    Parameters
    ----------
    cells : int
        Number of cells N.
    flux : callable
        ``flux(delta) -> (F, dF/ddelta)``.
    feed : float
        F of the entering gas.
    sign : {-1, 1}
        Direction of the exchange.
    gamma : float
        Stage parameter; 1 - 1/sqrt(2) is second order, 1 gives backward Euler.
    """

    def __init__(self, cells, flux, feed, sign, gamma=1 - np.sqrt(0.5)):
        self.cells, self.flux, self.sign, self.gamma = cells, flux, sign, gamma
        shape, zf = (cells, 1), np.linspace(0, 1, cells + 1)
        # inlet face: F = feed; outlet face: the value of the last cell (a stirred volume)
        conv, conv_bc = construct_convflux_upwind(shape, zf, bc=({"a": 0, "b": 1, "d": feed}, {"outflow": True}),
                                                  v=1.0, axis=0)
        div = construct_div(shape, zf, nu=0, axis=0)           # Cartesian
        self.A = sign * (div @ conv)
        self.g = sign * (div @ conv_bc).toarray().ravel()
        self.eye = sps.eye_array(cells, format="csc")
        self.iterations = 0

    def rate(self, d):
        """d(delta)/dn for the bed state d."""
        return self.A @ self.flux(d)[0] + self.g

    def residual(self, known, hq):
        """Function of the state for `pymrm.newton`: residual and exact Jacobian of one implicit stage."""
        def fun(u):
            d = u.ravel()
            with np.errstate(invalid="ignore"):                # a trial outside 0 < delta < 0.35 gives nan: newton backs up
                f, df = self.flux(d)
            return ((d - known - hq * (self.A @ f + self.g)).reshape(u.shape),
                    self.eye - hq * self.A @ sps.diags_array(df, format="csc"))
        return fun

    def _stage(self, known, hq, guess):
        r = newton(self.residual(known, hq), guess.reshape(-1, 1), tol=1e-13, maxfev=60)
        if not r.success:
            raise RuntimeError(f"newton stopped: {r.message}")
        self.iterations = max(self.iterations, r.nit)
        return r.x.ravel()

    def demand(self, start, target, steps, most, span):
        """Gas needed to bring the mean of the bed from ``start`` to ``target``.

        ``steps`` equal steps in ln n over ``span`` up to ``most``; the crossing of the mean is a root of
        the cubic Hermite interpolant of the last step. Returns (demand, state of the bed at that demand).
        """
        d = np.full(self.cells, start) if np.isscalar(start) else np.array(start, float)
        t = np.linspace(np.log(most) - span, np.log(most), steps + 1)
        h, g = t[1] - t[0], self.gamma
        slope = np.exp(t[0]) * self.rate(d)
        for k in range(steps):
            q1, q2 = np.exp(t[k] + g * h), np.exp(t[k + 1])
            d1 = self._stage(d, g * h * q1, d)
            new = self._stage(d + (1 - g) * h * q1 * self.rate(d1), g * h * q2, d1)
            new_slope = q2 * self.rate(new)
            if self.sign * (new.mean() - target) > 0:
                def at(u):
                    return ((2 * u**3 - 3 * u**2 + 1) * d + (u**3 - 2 * u**2 + u) * h * slope
                            + (3 * u**2 - 2 * u**3) * new + (u**3 - u**2) * h * new_slope)
                roots = checks.find_roots(lambda u: at(u).mean() - target, 0.0, 1.0, n_scan=9, xtol=1e-15)["roots"]
                if len(roots) != 1:
                    raise RuntimeError("the mean must cross the target once in the last step")
                return float(np.exp(t[k] + h * roots[0])), at(roots[0])
            d, slope = new, new_slope
        raise RuntimeError("target not reached within the given amount of gas")


def richardson(coarse, fine):
    """Second-order extrapolation from two step sizes with ratio 2."""
    return (4 * fine - coarse) / 3


class TwoSteps:
    """Both steps of the cycle as beds of cells, at one state."""

    def __init__(self, cycle, Trd, Tox, x):
        self.c, self.Trd, self.Tox = cycle, Trd, Tox
        self.ox, self.end, self.rd = cycle.state(Trd, Tox, x)
        self.iterations = {"N2": 0, "steam": 0}

    def flux(self, step):
        """Transported quantity F(delta) and its derivative: twice the oxygen ratio, or the net hydrogen."""
        c = self.c
        if step == "N2":
            def f(d):
                p = c.p(d, self.Trd)
                return 2 * p / (1 - p), 2 * p * c.dlnp(d) / (1 - p) ** 2
            return f
        y = c.net_fuel(self.Tox, self.Trd, c.cfg.printed)
        k = c.lnk(self.Tox)

        def f(d):
            h = expit(k - 0.5 * c.lnp(d, self.Tox))
            return y(d), -0.5 * h * (1 - h) * c.dlnp(d)
        return f

    def bed(self, step, cells):
        """The `Bed` of one step."""
        feed, sign = (2 * self.c.feed_ratio, 1) if step == "N2" else (0.0, -1)
        return Bed(cells, self.flux(step), feed, sign, self.c.cfg.gamma)

    def run(self, step, cells, steps, start=None):
        """(demand, state at the demand) of one step with ``cells`` cells and ``steps`` time steps.

        Compare two numbers of steps: at a large swing and a low final pressure, few steps are inaccurate
        or make the function raise (`study_steps`).
        """
        c, b = self.c, self.bed(step, cells)
        if step == "N2":                                       # oxygen ratio is infinite at 1 bar exactly
            s0, target, span = c.delta(self.Trd, 1 - 1e-7), self.rd, np.log(1e10)
            batch = c.nitrogen(self.Trd, self.end, self.rd)
        else:
            s0, target, span = self.rd, self.end, np.log(1e6)
            batch = c.oxidiser(self.Trd, self.Tox, self.end, self.rd)
        out = b.demand(s0 if start is None else start, target, steps, 1.02 * batch, span)
        self.iterations[step] = max(self.iterations[step], b.iterations)
        return out

    def limit(self, step):
        """Counter-current amount of one step."""
        if step == "N2":
            return self.c.nitrogen(self.Trd, self.end, self.rd, "limit")
        return self.c.oxidiser(self.Trd, self.Tox, self.end, self.rd, "limit")


def many_cells(demand):
    """Value at infinitely many cells from 1 + (A + B ln N)/N through N = 80, 160, 320 (dict by N)."""
    ns = (80, 160, 320)
    return float(np.linalg.solve([[1, 1 / n, np.log(n) / n] for n in ns], [demand[n] for n in ns])[0])


# ---------------------------------------------------------------------------- studies
T15, T10 = 1500 + C2K, 1000 + C2K       # test state: 1500 and 1000 C, x = 3
SI_CURVES = (("Pf1e-5 alpha0.95", 5, 0.95), ("Pf1e-5 alpha1", 5, 1.0),
             ("Pf1e-3 alpha1", 3, 1.0), ("Pf1e-1 alpha1", 1, 1.0))
FIG_SETUP = {   # article figures: arguments of `Cycle.efficiency` for the curve label and the abscissa
    "6": lambda T, v, c: (T, 500.0, v, "sweep", {}),
    "7": lambda T, v, c: (T, v, {"Trd1600": 2.1, "Trd1500": 2.3, "Trd1400": 2.5}[c], "sweep", {}),
    "8": lambda T, v, c: (T, v, float(c[-1]), "pump", {"line": lambda p: 0.15}),
    "10": lambda T, v, c: (T, {"Trd1600": 600.0}.get(c, 500.0), v, "pump", {}),
    "11": lambda T, v, c: (T, {"Trd1400": 420.0, "Trd1500": 520.0, "Trd1600": 580.0}[c], v, "pump",
                           {"recovery": 0.6}),
}


def figure_value(c, fig, curve, x, steam):
    """Efficiency at one abscissa of one article figure."""
    T = (float(curve[3:]) if curve.startswith("Trd") else 1500.0) + C2K
    T, swing, x, how, kw = FIG_SETUP[fig](T, x, curve)
    return c.efficiency(T, swing, x, how, steam=steam, **kw)


def study_yields(c, data):
    """Mol of ceria per mol of fuel at 1500 and 1000 C (A p. 1003)."""
    out, hits = {}, 0
    for x, printed in ((4, 29), (5, 19), (6, 12)):
        ox, _, rd = c.state(T15, T10, x)
        out[f"c1_ceria_x{x}"] = 1 / (rd - ox)
        hits += round(1 / (rd - ox)) == printed
    out["c1_rounded"] = hits
    out["c1_margin"] = min(abs(out[f"c1_ceria_x{x}"] % 1 - 0.5) for x in (4, 5, 6))
    return out


def study_si12(c, data):
    """S Fig. 1 (oxygen in pure steam and CO2) and S Fig. 2 (mean oxygen of the off-gas, complete oxidation)."""
    si = data["si"]
    s1 = [abs(-np.log10(c.xo2(q.x + C2K, q.curve)) - q.y) for q in si[si.figure == "S1"].itertuples()]
    swing = {"dT500": 500, "dT200": 200, "dT100": 100, "dT0": 0}
    dev, lim = [], []
    for q in si[(si.figure == "S2") & si.curve.isin(swing)].itertuples():
        if not 0.02 <= q.x <= 5.6:
            continue
        ox, _, rd = c.state(T15, T15 - swing[q.curve], q.x, 1.0)
        if rd <= ox * (1 + 1e-9):
            continue
        o2 = 0.5 * (rd - ox)
        dev.append(abs(-np.log10(o2 / (c.nitrogen(T15, ox, rd) + o2)) - q.y))
        lo = max(ox, c.delta(T15, 1.0))
        f = lambda d: 0.5 * (rd - d) / (c.oxygen_ratio(T15)(d) - c.feed_ratio)   # noqa: E731
        first = f(lo) if ox > c.delta(T15, 1.0) else 0.0
        n = max(maximise(f, lo * (1 + 1e-12), rd * (1 - 1e-12))[0], first)
        lim.append(abs(-np.log10(o2 / (n + o2)) - q.y))
    return {"c2_fig1": max(s1), "c2_fig2": max(dev), "n_s1": len(s1), "n_s2": len(dev), "s2_limit": max(lim)}


def si_points(c, data):
    """Points of S Figs. 3 and 4 that have a positive yield: (figure, gas, curve, Tox, end, rd, -log10 mean)."""
    si, pts = data["si"], []
    for fig, gas in (("S3", "H2O"), ("S4", "CO2")):
        for curve, x, alpha in SI_CURVES:
            for q in si[(si.figure == fig) & (si.curve == curve)].itertuples():
                if q.x >= 1 and c.cfg.least_swing <= q.x <= c.cfg.most_swing:
                    _, end, rd = c.state(T15, T15 - q.x, x, alpha)
                    if rd > end:
                        pts.append((fig, gas, curve, T15 - q.x, end, rd, q.y))
    return pts


def score_form(c, form, pts):
    """Largest deviation per (figure, curve) in log10 and the points without positive net fuel at the end."""
    dev, none = {}, 0
    for fig, gas, curve, Tox, end, rd, y in pts:
        f = c.net_fuel(Tox, T15, form, gas)
        if not f(end) > 0:                                     # y rises with delta: no finite demand
            none += 1
            continue
        calc = np.log10(steam_batch(f, rd, end) / (rd - end))
        dev[fig, curve] = max(dev.get((fig, curve), 0.0), abs(calc - y))
    return dev, none


def study_forms(c, data):
    """The 16 ways to put T_ox and T_rd into the exponent, against S Figs. 3 and 4."""
    pts = si_points(c, data)
    table = {f: score_form(c, f, pts) for f in itertools.product((0, 1), repeat=4)}
    worst = {f: max(d.values()) for f, (d, n) in table.items() if n == 0}
    drawn = c.cfg.drawn
    out = {"c3_next_best": min(v for f, v in worst.items() if f != AS_DRAWN),
           "forms": table, "worst": worst, "n_forms": len(pts),
           "n_95": sum(q[2] == SI_CURVES[0][0] for q in pts), "c3_within": sum(v <= 0.003 for v in worst.values()),
           "c3_margin": min(abs(v / 0.003 - 1) for v in worst.values()),
           "c3_printed_95_steam": table[c.cfg.printed][0].get(("S3", SI_CURVES[0][0]), 0.0),
           "c3_printed_95_co2": table[c.cfg.printed][0].get(("S4", SI_CURVES[0][0]), 0.0),
           "c3_empty_least": min((n for d, n in table.values() if n), default=0)}
    if drawn != AS_PRINTED:       # at complete oxidation the printed form has no meaningful finite value
        out["c3_drawn_all"] = worst.get(drawn, np.nan)
    return out


def study_figures(c, data):
    """Relative deviations of the efficiency curves: S Fig. 5 (CO2) and article Figs. 6, 7, 8, 10, 11."""
    si, art, out = data["si"], data["art"], {}
    for how in ("drawn", "printed"):
        e = [c.efficiency(float(q.curve[3:]) + C2K, 500.0, q.x, "sweep", steam=how, gas="CO2") / q.y - 1
             for q in si[(si.figure == "S5") & (si.x > 0.02)].itertuples()]
        out[f"c4_s5_{how}"], out["n_s5"], out[f"bias_s5_{how}"] = max(map(abs, e)), len(e), float(np.mean(e))
        e = np.array([figure_value(c, str(q.figure), q.curve, q.x, how) / q.eta - 1 for q in art.itertuples()])
        for fig in FIG_SETUP:
            out[f"c4_fig{fig}_{how}"] = float(np.sqrt(np.mean(e[art.figure.astype(str) == fig] ** 2)))
        out[f"bias_{how}"] = [float(np.mean(e[art.figure.astype(str) == fig])) for fig in FIG_SETUP]
        out[f"c4_worst_{how}"] = float(abs(e).max())
        out[f"c4_rms_least_{how}"] = min(out[f"c4_fig{f}_{how}"] for f in FIG_SETUP)
        out[f"c4_rms_most_{how}"] = max(out[f"c4_fig{f}_{how}"] for f in FIG_SETUP)
    out["n_art"] = len(e)
    return out


def study_zero(c, data):
    """Net hydrogen over ceria at delta_ox, and the approach to complete oxidation, at the test state."""
    ox, _, rd = c.state(T15, T10, 3)
    exact = Cycle(replace(c.cfg, exact_balance=True))
    y = exact.net_fuel(T10, T15, c.cfg.printed)
    h = ox * 1e-4
    out = {"c5_drawn": float(c.net_fuel(T10, T15, c.cfg.drawn)(ox)),
           "c5_printed": float(c.net_fuel(T10, T15, c.cfg.printed)(ox)), "two_x2": 2 * c.xo2(T10) ** 2,
           "steam_drawn_complete": steam_batch(c.net_fuel(T10, T15, c.cfg.drawn), rd, ox)}
    if c.cfg.printed == AS_PRINTED and c.cfg.subtract:
        out["steam_per_e"] = float(2 * h / (y(ox + h) - y(ox - h)))
        for a in (0.99, 0.999, 0.9999):
            out[f"steam_alpha{a}"] = steam_batch(y, rd, rd - a * (rd - ox))
    return out


def demands(c, x, alpha=None, Trd=T15, Tox=T10):
    """Steam and nitrogen demand at one state, batch and limit."""
    _, end, rd = c.state(Trd, Tox, x, alpha)
    s = {h: c.oxidiser(Trd, Tox, end, rd, h) for h in ("printed", "drawn", "limit")}
    s["n2"], s["n2_limit"] = c.nitrogen(Trd, end, rd), c.nitrogen(Trd, end, rd, "limit")
    return s


def study_factor(c, data):
    """Steam of the printed over the drawn form, 41 values of x from 1 to 5, and contact ratios."""
    xs = np.linspace(1, 5, 41)
    q = [demands(c, x) for x in xs]
    f = np.array([s["printed"] / s["drawn"] for s in q])
    st = np.array([s["printed"] / s["limit"] for s in q])
    n2 = np.array([s["n2"] / s["n2_limit"] for s in q])
    low = np.array([s["drawn"] / s["limit"] for s in q])
    cold = xs > 2 - 1e-9
    return {"c6_least": float(f[-1]), "c6_most": float(f[0]), "c6_falls": int((np.diff(f) < 0).sum()),
            "c6_fall_margin": float(-np.diff(f).max()), "c10_steam_least": float(st.min()),
            "c10_steam_most": float(st.max()), "c10_n2_least": float(n2[cold].min()),
            "c10_n2_most": float(n2[cold].max()), "n2_ratio_x1": float(n2[0]), "saved_least": float(1 - 1 / st.min()), "xs": xs, "factor": f, "demand": q,
            "steam_ratio": st, "n2_ratio": n2, "drawn_ratio": low}


CASES = {"drawn": dict(steam="drawn"), "printed": dict(steam="printed"), "limit": dict(steam="limit", sweep="limit")}


def study_efficiency(c, data):
    """Best efficiencies at 1500 C: three cases, two swings, sweep and pump."""
    out = {}
    for how in ("sweep", "pump"):
        for case, kw in CASES.items():
            k = f"{how}_{case}"
            out[f"c7_{k}_500"], out[f"x_{k}"] = c.best_pressure(T15, 500.0, how, **kw)
            out[f"c7_{k}_best"], out[f"swing_{k}"] = c.best_swing(T15, how, **kw)
    return out


def study_alpha(c, data):
    """Best end of the oxidation at a swing of 500 C, printed equation, and its gain over 0.95."""
    out = {}
    for how in ("sweep", "pump"):
        e, a = c.best_alpha(T15, 500.0, how, steam="printed")
        out[f"c8_eta_{how}"], out[f"c8_alpha_{how}"] = e, a
        out[f"c8_gain_{how}"] = 100 * (e - c.best_pressure(T15, 500.0, how, steam="printed", alpha=0.95)[0])
    return out


def study_pump(c, data):
    """Pump against sweep: peak ratio in 18 pairs, and heat of the counter-current sweep over that of the pump."""
    ratio = []
    for t in (1400, 1500, 1600):
        for kw in CASES.values():
            ratio.append(c.best_pressure(t + C2K, 500.0, "pump", **kw)[0] / c.best_pressure(t + C2K, 500.0, "sweep", **kw)[0])
            ratio.append(c.best_swing(t + C2K, "pump", **kw)[0] / c.best_swing(t + C2K, "sweep", **kw)[0])
    least = {t: least_heat_ratio(c, t + C2K) for t in (1400, 1500, 1600)}
    return {"c9_peak_ratio": min(ratio), "n_pairs": len(ratio), "c9_heat_ratio": min(least.values()), "heat_ratio": least}


def least_heat_ratio(c, T, line=pump_line, turns=3, at=False):
    """Least ratio of the heat of a counter-current sweep to that of the pump, over 0.1 <= x <= 5; with ``at``, its x.

    A pump line through points has kinks: allow more ``turns`` there (the scan has 50 values).
    """
    def f(x):
        rd = c.delta(T, 10.0**-x)
        lo = c.delta(T, 1.0)
        return -c.nitrogen(T, lo * (1 + 1e-15), rd, "limit") * c.nitrogen_heat(T) / c.pump_heat(T, rd, line)
    top, x = maximise(f, 0.1, 5.0, n=50, turns=turns, vectorised=False, xatol=1e-9)
    return x if at else -top


def study_bed(c, data):
    """Demand of both steps against the number of cells, with orders in the time step."""
    b, out = TwoSteps(c, T15, T10, 3), {"bed_state": {}}
    clean = TwoSteps(Cycle(), T15, T10, 3)                      # yardstick: the page's own limit
    ref = data["check"]
    for step in c.cfg.bed_sides:
        val, orders, gap, fine = {}, {}, {}, []
        for n in c.cfg.bed_cells:
            runs = [b.run(step, n, k) for k in c.cfg.bed_steps]
            v = [r[0] for r in runs]
            val[n] = richardson(v[-2], v[-1])
            out["bed_state"][step, n] = runs[-1][1]
            ks = c.cfg.bed_steps
            orders[n] = (float(checks.observed_orders(dict(zip(ks, v)).get, ks)["orders"][-1])
                         if len(set(ks)) == len(ks) else np.nan)
            fine.append(abs(v[2] - v[1]) / v[2])
            gap[n] = val[n] / ref[f"cells_{step}_{n}"] - 1
        out[f"cells_{step}"], out[f"orders_{step}"] = val, orders
        out[f"c12_gap_{step}"] = max(map(abs, gap.values()))
        out[f"c12_order_least_{step}"], out[f"c12_order_most_{step}"] = min(orders.values()), max(orders.values())
        out[f"c12_resolved_{step}"] = min(fine) / (c.cfg.bed_steps[-1] * np.finfo(float).eps)
        out[f"batch_{step}"], out[f"limit_{step}"] = val.get(1, np.nan), b.limit(step)
        lim = clean.limit(step)
        if {80, 160, 320} <= set(val):
            out[f"c11_{step}"] = many_cells(val) / lim - 1
            out[f"excess320_{step}"] = val[320] / lim - 1
        one = ref[f"cells_{step}_1"]
        for n in (2, 10, 320):
            if n in val:
                out[f"saving_{step}_{n}"] = one / val[n]
    out["bed_iterations"] = dict(b.iterations)
    return out


def study_uneven(c, data):
    """Steam step of 40 cells on the uneven bed that 40 cells of nitrogen leave, against an even bed."""
    b = TwoSteps(c, T15, T10, 3)
    ks = (400, 800)
    left = richardson(*(b.run("N2", 40, k)[1] for k in ks))
    if c.cfg.even_start:
        left = np.full_like(left, left.mean())
    even = richardson(*(b.run("steam", 40, k)[0] for k in ks))
    same = richardson(*(b.run("steam", 40, k, left)[0] for k in ks))
    other = richardson(*(b.run("steam", 40, k, left[::-1])[0] for k in ks))
    return {"uneven_same": same / even - 1, "uneven_other": other / even - 1, "uneven_state": left}


def study_2019(c, data):
    """Fig. 9 of Bulfin (2019): most reduced ceria for one mole of sweep gas per mole of ceria, 1550 C."""
    k, T, feed = Cycle(replace(c.cfg, law="eq44")), 1550 + C2K, 1e-4
    gas = lambda gave: (feed + gave / 2) / (1 + gave / 2)      # noqa: E731  oxygen fraction after taking gave/2
    one = checks.find_roots(lambda d: k.p(d, T) - gas(d), 1e-3, 0.2)["roots"]
    if c.cfg.pinch:
        margin = lambda top: -maximise(lambda d: -(k.p(d, T) / gas(top - d) - 1), 1e-3, top, turns=2)[0]   # noqa: E731
        ct = checks.find_roots(margin, 0.0225, 0.0500, n_scan=12)["roots"]
    else:
        ct = [k.delta(T, feed)]
    if len(one) != 1 or len(ct) != 1:
        raise RuntimeError("one root expected")
    read = dict(zip(data["b19"].curve, (0.5 if c.cfg.kappa_as_printed else 2) * data["b19"].kappa_max))
    return {"d19_cocurrent": one[0], "d19_counter": ct[0], "c13_cocurrent": abs(one[0] / read["cocurrent"] - 1),
            "c13_counter": abs(ct[0] / read["countercurrent"] - 1)}


def study_least(c, data):
    """Steam of the batch in the drawn form over the counter-current amount of the printed equation."""
    f = lambda x: (lambda q: q["drawn"] / q["limit"])(demands(c, x))        # noqa: E731
    out = {f"c14_x{x}": f(x) for x in (1, 2, 3, 4, 5)}
    roots = checks.find_roots(lambda x: f(x) - 1, 1.0, 5.0, n_scan=41)["roots"]
    if len(roots) == 1:
        out["c14_cross"] = roots[0]
    return out


def pump_points(table):
    """Efficiency line through the digitised pump points of A Fig. 9, log-log, with 1 at 1 bar."""
    px, py = np.r_[0, table.minus_log10_P], np.r_[0, table.log10_eta_elec_to_pump]
    return lambda p: 0.4 * 10 ** np.interp(-np.log10(p), px, py)


def study_flips(c, data):
    """What it takes to make the counter-current sweep as cheap as the pump, at 1400, 1500 and 1600 C."""
    rd, ts = c.delta(T15, 1e-3), [t + C2K for t in (1400, 1500, 1600)]
    third, free = (Cycle(replace(c.cfg, n2_price=q)) for q in (c.cfg.n2_price / 3, 0.0))
    out = {"flip_price": c.pump_heat(T15, rd) / c.nitrogen(T15, 0.0, rd, "limit"),
           "flip_eta15": [least_heat_ratio(c, T, lambda p: 0.15) for T in ts], "flip_5kj": [least_heat_ratio(third, T) for T in ts],
           "flip_points": [least_heat_ratio(c, T, pump_points(data["pumps"]), turns=20) for T in ts],
           "flip_free": [least_heat_ratio(free, T) for T in ts]}
    return out | {"flip_eta15_least": min(out["flip_eta15"]), "flip_5kj_least": min(out["flip_5kj"]),
                  "flip_points_least": min(out["flip_points"]), "flip_free_most": max(out["flip_free"])}


def study_advice(c, data):
    """Best end of the oxidation at a swing of 500 C and best swing at 95 %, printed equation, 1400 to 1600 C.

    ``best_saved``: steam that plug flow saves against the batch at each of these best cycles.
    """
    out, saved = {"advice_alpha": {}, "advice_swing": {}}, []
    for t in (1400, 1500, 1600):
        for how in ("sweep", "pump"):
            T = t + C2K
            alpha, swing = c.best_alpha(T, 500.0, how)[1], c.best_swing(T, how)[1]
            out["advice_alpha"][t, how], out["advice_swing"][t, how] = alpha, swing
            for a, s in ((alpha, 500.0), (c.cfg.alpha, swing)):
                q = demands(c, c.best_pressure(T, s, how, alpha=a)[1], a, T, T - s)
                saved.append(1 - q["limit"] / q["printed"])
    return out | {"best_saved_least": min(saved), "best_saved_most": max(saved),
                  "advice_alpha_most": max(out["advice_alpha"].values()), "advice_swing_least": min(out["advice_swing"].values())}


def study_readings(c, data):
    """Steam factor, printed over drawn, at x = 1 (most) and 5 (least) under other readings and conditions."""
    best = round(Cycle().best_swing(T15, "sweep")[1])          # best swing with nitrogen, printed equation
    cases = {"exact": ({"exact_balance": True}, None, 1500, 500), "eq44": ({"law": "eq44"}, None, 1500, 500),
             "a80": ({}, 0.8, 1500, 500), "a90": ({}, 0.9, 1500, 500), "a98": ({}, 0.98, 1500, 500),
             "s400": ({}, None, 1500, 400), "sbest": ({}, None, 1500, best),
             "t1400": ({}, None, 1400, 500), "t1600": ({}, None, 1600, 500)}
    out = {"swing_sbest": best}
    for name, (kw, alpha, t, swing) in cases.items():
        k = Cycle(replace(c.cfg, **kw))
        q = [demands(k, x, alpha, t + C2K, t - swing + C2K) for x in (1.0, 5.0)]
        out[f"r_{name}_most"], out[f"r_{name}_least"] = (s["printed"] / s["drawn"] for s in q)
        out[f"saved_{name}"] = min(1 - s["limit"] / s["printed"] for s in q)
    return out


def study_text(c, data):
    """Values for statements in the text of the paper, and three changes of input (nothing here is a claim)."""
    rec, other = Cycle(replace(c.cfg, eps_gas=0.95)), Cycle(replace(c.cfg, law="eq44"))
    free = Cycle(replace(c.cfg, n2_price=0.0))
    wet, out = study_figures(Cycle(replace(c.cfg, latent=44e3)), data), {}
    for how in ("drawn", "printed"):
        out[f"eps95_{how}"] = rec.best_swing(T15, "sweep", steam=how)
        out[f"pump75_{how}"] = c.best_swing(T15, "pump", steam=how)[0]
        out[f"pump11_{how}"] = c.best_swing(T15, "pump", steam=how, recovery=0.6)[0]
        out[f"pump16_{how}"] = maximise(lambda x: maximise(
            lambda s: c.efficiency(T15, s, x, "pump", steam=how, recovery=0.6, line=lambda p: 0.4 * p**0.27),
            380.0, 850.0, n=12, vectorised=False, xatol=1.0)[0], 4.5, 6.0, n=10, vectorised=False, xatol=0.01)[0]
        out[f"rms44_{how}"] = wet[f"c4_rms_least_{how}"], wet[f"c4_rms_most_{how}"]
    for how in ("sweep", "pump"):
        out[f"eq44_{how}"] = other.best_alpha(T15, 500.0, how)[1], other.best_swing(T15, how)[1]
    out["free_sweep"] = free.best_pressure(T15, 500.0, "sweep", **CASES["limit"])[0]
    out["heating_n2"] = free.nitrogen_heat(T15)
    out["free_p"] = [10 ** -least_heat_ratio(free, t + C2K, at=True) for t in (1400, 1500, 1600)]
    return out


def study_steps(c, data):
    """Steam step at 1500 C, a swing of 640 C and 1e-5 bar: demand over the limit against the number of steps."""
    b, out = TwoSteps(c, T15, T15 - 640.0, 5), {}
    for cells, steps in ((10, 100), (10, 400), (40, 200), (40, 400)):
        try:
            out[cells, steps] = b.run("steam", cells, steps)[0] / b.limit("steam")
        except RuntimeError:
            out[cells, steps] = None
    return {"steps": out}


def isothermal_co(c, gas):
    """Mean CO fraction of S p. 11 (1500 C, no swing, alpha 0.66, yield 0.01), delta_ox in ``gas``."""
    rd = c.delta(T15, c.xo2(T15, gas)) + 0.01 / 0.66
    return 0.01 / steam_batch(c.net_fuel(T15, T15, c.cfg.printed, "CO2"), rd, rd - 0.01)


def study_heat(c, data):
    """Heat terms at 1500 C, a swing of 500 C and 10^-2.3 bar, kJ per mol of ceria."""
    out = {}
    for case, kw in CASES.items():
        q, fuel = c.heats(T15, 500.0, 2.3, "sweep", **kw)
        out[f"heat_{case}"] = np.array(q) / 1e3
        out[f"steam_heat_{case}"], out[f"total_heat_{case}"] = q[3] / 1e3, sum(q) / 1e3
    return out


def study_eq8(c, data):
    """The nitrogen limit against Eq. 8 of Brendelberger et al. (2015) when the gas enters at the final pressure."""
    gaps, ends = [], []
    for x in (2, 3, 4):
        p, rd = 10.0**-x, c.delta(T15, 10.0**-x)
        eq8 = -0.5 / (p * c.dlnp(rd)) * (1 - p) ** 2
        pin = p * c.cfg.brend_feed
        ratio, feed = c.oxygen_ratio(T15), pin / (1 - pin)
        n, at = maximise(lambda d: 0.5 * (rd - d) / (ratio(d) - feed), c.delta(T15, 1.0) * (1 + 1e-12), rd * (1 - 1e-6))
        gaps.append(abs(n / eq8 - 1))
        ends.append(1 - at / rd)
    return {"eq8_gap": max(gaps), "eq8_pinch": max(ends)}


STUDIES = {"yields": study_yields, "si12": study_si12, "forms": study_forms, "figures": study_figures,
           "zero": study_zero, "factor": study_factor, "efficiency": study_efficiency, "alpha": study_alpha,
           "pump": study_pump, "bed": study_bed, "uneven": study_uneven, "2019": study_2019, "least": study_least,
           "heat": study_heat, "eq8": study_eq8, "flips": study_flips, "advice": study_advice, "readings": study_readings, "text": study_text, "steps": study_steps}


def run(cfg, names, data):
    """Results of the named studies for one configuration, as one dictionary."""
    c, out = Cycle(cfg), {}
    for n in names:
        out.update(STUDIES[n](c, data))
    return out


# ---------------------------------------------------------------------------- the check table
def _check_states(c, v):
    exact = Cycle(replace(c.cfg, exact_balance=True))
    for x in (1.0, 2.0, 2.3, 3.0, 3.6, 4.0, 5.0):
        q, t = demands(c, x), f"_x{x}"
        e = demands(exact, x)
        v.update({"N2_batch" + t: q["n2"], "N2_ct" + t: q["n2_limit"], "N2_batch_over_ct" + t: q["n2"] / q["n2_limit"],
                  "steam_printed" + t: q["printed"], "steam_drawn" + t: q["drawn"], "steam_ct" + t: q["limit"],
                  "steam_printed_over_drawn" + t: q["printed"] / q["drawn"],
                  "steam_batch_over_ct" + t: q["printed"] / q["limit"], "steam_drawn_over_ct" + t: q["drawn"] / q["limit"],
                  "steam_printed_exact_O_balance" + t: e["printed"],
                  "steam_drawn_over_ct_exact_O_balance" + t: q["drawn"] / e["limit"]})
    for x in (1.0, 5.0):
        for a in (0.8, 0.9, 0.98):
            q = demands(c, x, a)
            v[f"steam_printed_over_drawn_x{x}_alpha{a}"] = q["printed"] / q["drawn"]


def _check_efficiency(c, v):
    names = {"drawn": "drawn", "printed": "printed", "limit": "ct_both"}
    ratios = []
    for t in (1400, 1500, 1600):
        for how, kw, tag in (("sweep", {}, "sweep"), ("pump", {}, "pump"), ("pump", {"recovery": 0.6}, "pump_rec60")):
            if t != 1500 and tag == "pump_rec60":
                continue
            for case, ck in CASES.items():
                n = f"{t}_{tag}_{names[case]}"
                v[f"eta_{n}_dT500"], x = c.best_pressure(t + C2K, 500.0, how, **ck, **kw)
                if t == 1500:
                    v[f"x_{n}_dT500"] = x
                v[f"eta_{n}_best"], v[f"dT_{n}_best"] = c.best_swing(t + C2K, how, **ck, **kw)
        for case in names.values():
            ratios += [v[f"eta_{t}_pump_{case}_{e}"] / v[f"eta_{t}_sweep_{case}_{e}"] for e in ("dT500", "best")]
    v["pump_over_sweep_peak_least"] = min(ratios)
    free = Cycle(replace(c.cfg, n2_price=0.0, n2_heated=False))
    v["eta_1500_sweep_free_unheated_N2_dT500"] = free.best_pressure(T15, 500.0, "sweep", steam="limit")[0]
    dry, wet, rec = (Cycle(replace(c.cfg, **k)) for k in ({"steam_heat": 0.0}, {"latent": 44e3}, {"eps_gas": 0.95}))
    for how in ("sweep", "pump"):
        v[f"eta_1500_{how}_no_steam_heat_dT500"] = dry.best_pressure(T15, 500.0, how)[0]
        v[f"eta_1500_{how}_printed_best_L44"] = wet.best_swing(T15, how)[0]
        for case in ("drawn", "printed"):
            v[f"eta_1500_{how}_{case}_best_eps95"] = rec.best_swing(T15, how, steam=case)[0]
        for case, ck in CASES.items():
            n = f"1500_{how}_{names[case]}_dT500_best"
            v[f"eta_{n}_alpha"], v[f"alpha_{n}"] = c.best_alpha(T15, 500.0, how, **ck)
        v[f"eta_1500_{how}_printed_best_dT_and_alpha"] = maximise(
            lambda a: c.best_swing(T15, how, alpha=a)[0], 0.75, 0.99, n=4, vectorised=False, xatol=1e-3)[0]
    v["eta_1500_sweep_only_N2_ct_best"] = c.best_swing(T15, "sweep", sweep="limit")[0]
    v["eta_1500_sweep_only_steam_ct_best"] = c.best_swing(T15, "sweep", steam="limit")[0]
    for case in ("drawn", "printed"):
        v[f"eta_1500_pump_rec60_exponent0.27_x5_dT520_{case}"] = c.efficiency(
            T15, 520.0, 5.0, "pump", steam=case, recovery=0.6, line=lambda p: 0.4 * p**0.27)
    q = c.heats(T15, 500.0, 2.3, "sweep")[0]
    v.update(zip(("Q_reduction_x2.3", "Q_ceria_x2.3", "Q_nitrogen_x2.3", "Q_steam_printed_x2.3"), q))
    v["Q_steam_drawn_x2.3"] = c.heats(T15, 500.0, 2.3, "sweep", steam="drawn")[0][3]


def _check_pump(c, v, data):
    rd = c.delta(T15, 1e-3)
    v["Q_pump_x3.0"] = c.pump_heat(T15, rd)
    v["N2_heat_price_of_equal_cost_x3.0"] = v["Q_pump_x3.0"] / v["N2_ct_x3.0"]
    free, cheap = Cycle(replace(c.cfg, n2_price=0.0)), Cycle(replace(c.cfg, n2_price=12500.0))
    for t in (1400, 1500, 1600):
        n, T = f"Q_sweep_ct_over_pump_least_{t}", t + C2K
        v[n], v[n + "_free_N2_heated"] = least_heat_ratio(c, T), least_heat_ratio(free, T)
        v[n + "_eta_pump0.15"], v[n + "_N2_5kJ"] = least_heat_ratio(c, T, lambda p: 0.15), least_heat_ratio(cheap, T)
        v[f"dig_Q_sweep_ct_over_pump_points_least_{t}"] = least_heat_ratio(c, T, pump_points(data["pumps"]), turns=20)
    v["dig_fig9_points"] = len(data["pumps"])


def _check_curves(c, v, data, B):
    clean = run(replace(c.cfg, feed=0.0), ("si12",), data)
    pts = si_points(c, data)
    v.update({"S1_points": B["n_s1"], "S1_max_dev": B["c2_fig1"], "S2_points": B["n_s2"], "S2_max_dev": B["c2_fig2"],
              "S2_max_dev_oxygen_free_N2": clean["c2_fig2"], "S2_max_dev_ct": B["s2_limit"],
              "S3_points": sum(q[0] == "S3" for q in pts), "S4_points": sum(q[0] == "S4" for q in pts),
              "forms_within_0.003": B["c3_within"], "forms_with_a_value_at_every_point": len(B["worst"]),
              "S3_printed_max_dev_alpha0.95": B["c3_printed_95_steam"], "S4_printed_max_dev_alpha0.95": B["c3_printed_95_co2"],
              "forms_max_dev_next_best": B["c3_next_best"], "forms_max_dev_RT_changed_under_dG_only": B["worst"][0, 1, 0, 1],
              "forms_least_points_without_value_of_the_other_eight": B["c3_empty_least"],
              "S5_points": B["n_s5"], "dig_points": B["n_art"], "dig_max_dev_drawn": B["c4_worst_drawn"]})
    for f in ("S3", "S4"):
        v[f"{f}_drawn_max_dev"] = max(d for k, d in B["forms"][AS_DRAWN][0].items() if k[0] == f)
    for how in ("drawn", "printed"):
        v[f"S5_max_rel_dev_{how}"] = B[f"c4_s5_{how}"]
        for f in FIG_SETUP:
            v[f"dig_fig{f}_{how}_rms"] = B[f"c4_fig{f}_{how}"]
    r1, r95 = [], []
    for fig, gas, curve, Tox, end, rd, y in pts:
        if fig == "S3":
            (r95 if curve == SI_CURVES[0][0] else r1).append(10**y * (rd - end) / c.oxidiser(T15, Tox, end, rd, "limit"))
    v["S3_alpha1_points"], v["S3_alpha1_points_below_ct"] = len(r1), sum(r < 1 for r in r1)
    v["S3_alpha0.95_least_drawn_over_ct"] = min(r95)


def check_rows(cfg, B, data, dirty):
    """Every row of data/check_values.csv: ``B`` holds the results of the studies, ``dirty`` those of the bed
    study with 100 ppm of oxygen in the nitrogen."""
    c, v = Cycle(cfg), {}
    v.update({"lnKws_1000C": c.lnk(T10), "lnKco2_1000C": c.lnk(T10, "CO2"), "xO2_steam_1000C": c.xo2(T10),
              "xO2_CO2_1000C": c.xo2(T10, "CO2"), "cp_CeO2_300K": poly.polyval(300.0, CP["CeO2"]),
              "cp_CeO2_1773K": poly.polyval(T15, CP["CeO2"]), "cp_CeO2_1773K_as_printed": poly.polyval(T15, CP_CEO2_PRINTED)})
    for x in (4, 5, 6):
        v[f"mol_ceria_per_mol_fuel_1e-0{x}"] = B[f"c1_ceria_x{x}"]
    ox, end, rd = c.state(T15, T10, 3)
    v.update({"delta_ox": ox, "delta_rd": rd, "delta_ox_alpha": end, "delta_1bar_1500C": c.delta(T15, 1.0)})
    _check_states(c, v)
    lo, x_rd, y = c.delta(T15, 1.0), c.oxygen_ratio(T15), c.net_fuel(T10, T15, cfg.printed)
    v["pinch_delta_N2_x3.0"], v["pinch_delta_steam_x3.0"] = sweep_limit(x_rd, lo, rd, c.feed_ratio)[1], steam_limit(y, rd, end)[1]
    v["one_stage_N2_over_ct_x3.0"] = 0.5 * (rd - lo) / (x_rd(rd) - c.feed_ratio) / v["N2_ct_x3.0"]
    v["one_stage_steam_over_ct_x3.0"] = (rd - end) / y(end) / v["steam_ct_x3.0"]
    v.update({"x_where_drawn_steam_equals_ct": B["c14_cross"], "net_H2_at_delta_ox_drawn": B["c5_drawn"],
              "net_H2_at_delta_ox_printed": B["c5_printed"], "steam_drawn_alpha1": B["steam_drawn_complete"],
              "steam_growth_per_e_fold": B["steam_per_e"]})
    for a in (0.99, 0.999, 0.9999):
        v[f"steam_printed_exact_O_balance_alpha{a}"] = B[f"steam_alpha{a}"]
    _check_efficiency(c, v)
    _check_pump(c, v, data)
    _check_curves(c, v, data, B)
    for step in ("N2", "steam"):
        for n, q in B[f"cells_{step}"].items():
            v[f"cells_{step}_{n}"] = q
        v[f"cells_{step}_limit_fit_over_ct"] = 1 + B[f"c11_{step}"]
        v[f"cells_{step}_320_over_ct"] = 1 + B[f"excess320_{step}"]
    v["cells_N2_limit_fit_over_ct_100ppm_feed"] = 1 + dirty["c11_N2"]
    v["steam_40_cells_uneven_bed_over_even_same_end"] = 1 + B["uneven_same"]
    v["steam_40_cells_uneven_bed_over_even_other_end"] = 1 + B["uneven_other"]
    v.update({"B2019_fig9_delta_max_cocurrent": B["d19_cocurrent"], "B2019_fig9_delta_max_ct": B["d19_counter"]})
    k = Cycle(replace(cfg, law="eq44"))
    v["B2019_fig9_delta_max_endless_sweep"] = k.delta(1550 + C2K, 1e-4)
    for x in (1.0, 2.0, 3.0, 5.0):
        q = demands(k, x)
        v[f"eq44_N2_batch_over_ct_x{x}"] = q["n2"] / q["n2_limit"]
        v[f"eq44_steam_printed_over_drawn_x{x}"] = q["printed"] / q["drawn"]
        v[f"eq44_steam_batch_over_ct_x{x}"] = q["printed"] / q["limit"]
    for how in ("sweep", "pump"):
        for case, name in (("drawn", "drawn"), ("printed", "printed"), ("limit", "ct_both")):
            v[f"eq44_eta_1500_{how}_{name}_best"] = k.best_swing(T15, how, **CASES[case])[0]
    return {n: float(q) for n, q in v.items()}
