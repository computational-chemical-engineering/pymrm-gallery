"""Model functions for page D3.8: the printed outlets of De Groote and Froment (1996).

Everything here works on numbers handed in by the page (no data loading, no
plotting). Sections:

* thermochemistry: NIST-JANAF through the Shomate rows (route A), the JANAF
  tables themselves through not-a-knot splines (route B) and the Smith-Van
  Ness-Abbott heat capacities (a data band), ``Thermo``;
* the printed tables: half units, rounding corners, the outlet composition of a
  printed column (E2), its equilibrium quotients (E3), its enthalpy surplus,
  the temperature that would close it and the three single-number repairs (E5);
* the adiabatic equilibrium of a feed (E6): one monolithic pymrm ``newton``
  and a nested bracketed route that checks it;
* the plug-flow model (E8) with the energy balance as an algebraic enthalpy
  row: first-order upwind finite volumes on a stretched axial grid, marched
  cell by cell with pymrm ``newton`` (the upwind system is block lower
  triangular), and the same equations integrated by scipy's Radau.

Equation labels (E1-E8, N1-N5) are those of the page.
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from pymrm import NumJac, construct_convflux_upwind, construct_div, newton
from pymrm.solve import NewtonBreakdown
from pymrm.checks import find_roots

R = 8.314462618          # J/(mol K), CHOSEN (enters only the JANAF K's through dG/RT)
T_REF = 298.15           # K
NM3 = 22.414             # Nm3 per kmol, CHOSEN (normal conditions are not stated)
SPECIES = ("CH4", "O2", "CO", "CO2", "H2", "H2O")
NU = {"SMR": {"CH4": -1, "H2O": -1, "CO": 1, "H2": 3},
      "WGS": {"CO": -1, "H2O": -1, "CO2": 1, "H2": 1},
      "COMB": {"CH4": -1, "O2": -2, "CO2": 1, "H2O": 2}}
QTY = ("x_CH4", "x_O2", "x_CO", "x_CO2", "H2_CO", "T_out", "p_t_out")
CAPS = (None, (0.0, 100.0), None, None, None, None, None)   # "100" % O2 conversion read as [99.5, 100]


# ----------------------------------------------------------------- printed numbers
def half(s):
    """Half a unit of the last printed digit of the string ``s``."""
    s = str(s).strip().lstrip("-")
    return 0.5 * 10.0 ** (-(len(s.split(".")[1]) if "." in s else 0))


def corners(fun, centres, halves, caps=None):
    """``(min, max)`` of ``fun`` over the 2^n corners of the half-unit box.

    ``caps`` clips an input to a physical range per position (``None`` for no clip).
    """
    vals = []
    for sg in itertools.product((-1.0, 1.0), repeat=len(centres)):
        args = []
        for k, (c, s, h) in enumerate(zip(centres, sg, halves)):
            v = c + s * h
            if caps and caps[k] is not None:
                v = min(max(v, caps[k][0]), caps[k][1])
            args.append(v)
        vals.append(fun(*args))
    return min(vals), max(vals)


# ----------------------------------------------------------------- thermochemistry
class Thermo:
    """Molar enthalpy, entropy and equilibrium constants from NIST-JANAF.

    Parameters
    ----------
    shomate : DataFrame
        NIST WebBook Shomate rows (columns ``species, T_min_K, T_max_K, A..H``),
        every range; a temperature takes the first row whose ``T_max_K`` is not
        below it (the last row above all ranges, the first row below all).
    janaf : DataFrame
        JANAF table rows (``species, T_K, H_minus_HTr, dfH, dfG``), route B.
    svna : DataFrame, optional
        Smith-Van Ness-Abbott ``cp/R = A + B T + C T^2 + D/T^2`` with
        ``dHf298_J_mol``; species without a row (O2) fall back to route A.
    cp_factor : float, optional
        Multiplies every sensible enthalpy ``h(T) - h(298.15)`` of route A (a
        break-row knob; 1 for the data).
    """

    def __init__(self, shomate, janaf, svna=None, cp_factor=1.0):
        self.rows = {}
        for r in shomate.itertuples():
            self.rows.setdefault(r.species, []).append(
                tuple(float(getattr(r, k)) for k in ("T_min_K", "T_max_K", "A", "B", "C", "D", "E", "F", "G")))
        self.spl = {}
        self.jt = {}
        for sp, grp in janaf.groupby("species"):
            rs = sorted(set(zip(grp.T_K.astype(float), grp.H_minus_HTr.astype(float),
                                grp.dfH.astype(float), grp.dfG.astype(float))))
            self.jt[sp] = rs
            if len(rs) >= 4:
                T_, dH_, fH_, fG_ = (np.array(v) for v in zip(*rs))
                self.spl[sp] = (CubicSpline(T_, dH_), fH_[0], CubicSpline(T_, fG_))
        self.svna = {}
        if svna is not None:
            for r in svna.itertuples():
                self.svna[r.species] = (float(r.A), float(r.B), float(r.C), float(r.D), float(r.dHf298_J_mol))
        self.cp_factor = float(cp_factor)
        self._h298 = {sp: self._hA_raw(sp, T_REF) for sp in self.rows}

    def scaled(self, cp_factor):
        """A copy whose route-A sensible enthalpies are multiplied by ``cp_factor``."""
        new = object.__new__(Thermo)
        new.__dict__.update(self.__dict__)
        new.cp_factor = float(cp_factor)
        return new

    def _row(self, sp, T):
        for r in self.rows[sp]:
            if T <= r[1]:
                return r
        return self.rows[sp][-1]

    def _hA_raw(self, sp, T):
        _, _, A, B, C, D, E, F, _ = self._row(sp, T)
        t = T / 1000.0
        return 1e3 * (A * t + B * t * t / 2 + C * t ** 3 / 3 + D * t ** 4 / 4 - E / t + F)

    def hA(self, sp, T):
        """Route A molar enthalpy with formation (J/mol)."""
        h = self._hA_raw(sp, T)
        if self.cp_factor != 1.0:
            h = self._h298[sp] + self.cp_factor * (h - self._h298[sp])
        return h

    def sA(self, sp, T):
        """Route A absolute entropy at 1 bar (J/(mol K))."""
        _, _, A, B, C, D, E, _, G = self._row(sp, T)
        t = T / 1000.0
        return A * np.log(t) + B * t + C * t * t / 2 + D * t ** 3 / 3 - E / (2 * t * t) + G

    def cpA(self, sp, T):
        """Route A heat capacity of the row that holds ``T`` (J/(mol K))."""
        _, _, A, B, C, D, E, _, _ = self._row(sp, T)
        t = T / 1000.0
        return A + B * t + C * t * t + D * t ** 3 + E / (t * t)

    def hB(self, sp, T):
        """Route B: JANAF dfH(298.15) plus the spline of H - H(298.15) (J/mol)."""
        sp_, fH298, _ = self.spl[sp]
        return 1e3 * (fH298 + float(sp_(T)))

    def hSV(self, sp, T):
        """SVNA enthalpy with formation (J/mol); O2 from route A (no SVNA row)."""
        if sp not in self.svna:
            return self.hA(sp, T)
        A, B, C, D, Hf = self.svna[sp]
        T0 = T_REF
        return Hf + R * (A * (T - T0) + B / 2 * (T * T - T0 * T0) + C / 3 * (T ** 3 - T0 ** 3) - D * (1 / T - 1 / T0))

    def graphite_dH(self, T):
        """JANAF C-002 H - H(298.15) of graphite (kJ/mol)."""
        return float(self.spl["C_graphite"][0](T))

    def h(self, route):
        """The enthalpy function of a route: ``'A'``, ``'B'`` or ``'SVNA'``."""
        return {"A": self.hA, "B": self.hB, "SVNA": self.hSV}[route]

    def H(self, n, T, route="A"):
        """Enthalpy of the mixture ``n`` (dict of moles) at ``T`` (J)."""
        h = self.h(route)
        return sum(v * h(s, T) for s, v in n.items() if v)

    def lnK_A(self, rx, T):
        return -sum(v * (self.hA(s, T) - T * self.sA(s, T)) for s, v in NU[rx].items()) / (R * T)

    def lnK_B(self, rx, T):
        return -sum(v * 1e3 * float(self.spl[s][2](T)) for s, v in NU[rx].items()) / (R * T)

    def K_janaf(self, T):
        """``(K_SMR [bar^2], K_WGS)`` from route A."""
        return np.exp(self.lnK_A("SMR", T)), np.exp(self.lnK_A("WGS", T))

    def K_routeB(self, T):
        return np.exp(self.lnK_B("SMR", T)), np.exp(self.lnK_B("WGS", T))

    def dH298(self, rx, route="A"):
        """Standard reaction enthalpy at 298.15 K (kJ/mol)."""
        if route == "A":
            return sum(v * self.hA(s, T_REF) for s, v in NU[rx].items()) / 1e3
        return sum(v * self.jt[s][0][2] for s, v in NU[rx].items())


def K_xf(T, a1=26830.0, b1=30.114, a2=4400.0, b2=-4.036):
    """The equilibrium correlation quoted with the Xu-Froment kinetics (page C2.1).

    ``(K1 [bar^2], K2)``; ``b2`` is the knob the page fits.
    """
    return np.exp(-a1 / T + b1), np.exp(a2 / T + b2)


# ----------------------------------------------------------------- printed tables (R1-R3)
class Printed:
    """The printed tables as strings, keyed by ``(table, column, quantity)``."""

    COLS = (("T3", "1", "VDR_f1"), ("T3", "2", "VDR_f2"), ("T3", "3", "VDR_f3"), ("T3", "4", "VDR_f4"),
            ("T4", "1", "BV_f1"), ("T4", "2", "BV_f2"), ("T4", "3", "BV_f3"), ("T4", "4", "BV_f4"),
            ("T6", "5", "VDR_f5"))

    def __init__(self, table):
        self.v = {(r.table, str(r.column), r.quantity): str(r.value) for r in table.itertuples()}

    def s(self, t, c, q):
        return self.v[(t, c, q)]

    def f(self, t, c, q):
        return float(self.v[(t, c, q)])

    def feed_ratios(self, feed):
        """``y0_A / y0_CH4`` of a Table 5 feed."""
        y = {k: self.f("T5", feed, "y_" + k) for k in ("O2", "CH4", "H2", "CO2", "H2O")}
        return {k: y[k] / y["CH4"] for k in y}

    def feed_moles(self, feed):
        r = self.feed_ratios(feed)
        return {"CH4": 1.0, "O2": r["O2"], "H2": r["H2"], "CO2": r["CO2"], "H2O": r["H2O"], "CO": 0.0}

    def F_CH4(self, feed):
        """Methane fed (Nm3/h) = F_t0 y0_CH4."""
        return self.f("T5", feed, "F_t0") * self.f("T5", feed, "y_CH4")

    def column(self, t, c):
        """The seven inputs of a column as floats, their half units and strings."""
        s = [self.s(t, c, q) for q in QTY]
        return [float(x) for x in s], [half(x) for x in s], s


def outlet(r, xCH4, xO2, xCO, xCO2, rH2CO):
    """E2: outlet moles per mol CH4 fed from a printed column.

    ``r`` are the feed ratios; conversions in %, ``x_CO2`` net of the CO2 fed.
    H2O closes the hydrogen balance (coke carries no hydrogen). Returns the
    moles, the carbon deficit (coke) and the oxygen residual O_out - O_in.
    """
    n = {"CH4": 1 - xCH4 / 100, "CO": xCO / 100, "CO2": r["CO2"] + xCO2 / 100, "O2": r["O2"] * (1 - xO2 / 100)}
    n["H2"] = rH2CO * n["CO"]
    n["H2O"] = (4 + 2 * r["H2"] + 2 * r["H2O"] - 4 * n["CH4"] - 2 * n["H2"]) / 2
    coke = 1 + r["CO2"] - (n["CH4"] + n["CO"] + n["CO2"])
    dO = n["CO"] + 2 * n["CO2"] + n["H2O"] + 2 * n["O2"] - (2 * r["O2"] + 2 * r["CO2"] + r["H2O"])
    return n, coke, dO


def quotients(n, p):
    """E3: ``(Q_SMR [bar^2], Q_WGS, y)`` of the moles ``n`` at ``p`` (bar)."""
    N = sum(n.values())
    y = {k: v / N for k, v in n.items()}
    return y["CO"] * y["H2"] ** 3 * p ** 2 / (y["CH4"] * y["H2O"]), y["CO2"] * y["H2"] / (y["CO"] * y["H2O"]), y


def q_ratio(th, r, which, xCH4, xO2, xCO, xCO2, rr, T, p, T_shift=0.0, b2=-4.036):
    """R2: a quotient of a printed outlet over a constant at its printed T, p.

    ``which``: ``smr_janaf``, ``wgs_janaf``, ``smr_xf``, ``wgs_xf`` or ``b2``
    (the WGS intercept ``ln Q_WGS - 4400/T`` that would fit). ``T_shift`` (K) and
    ``b2`` are break-row knobs.
    """
    n, _, _ = outlet(r, xCH4, xO2, xCO, xCO2, rr)
    qs, qw, _ = quotients(n, p)
    T = T + T_shift
    if which == "smr_janaf":
        return qs / th.K_janaf(T)[0]
    if which == "wgs_janaf":
        return qw / th.K_janaf(T)[1]
    if which == "smr_xf":
        return qs / K_xf(T, b2=b2)[0]
    if which == "wgs_xf":
        return qw / K_xf(T, b2=b2)[1]
    if which == "b2":
        return np.log(qw) - 4400.0 / T
    raise ValueError(which)


def surplus(th, n0, r, xCH4, xO2, xCO, xCO2, rr, T, T0, route="A"):
    """E5: H(feed, T0) - H(outlet, T) in kJ per mol CH4 fed."""
    n, _, _ = outlet(r, xCH4, xO2, xCO, xCO2, rr)
    return (th.H(n0, T0, route) - th.H(n, T, route)) / 1e3


def one_root(f, lo, hi):
    """The single root of ``f`` on ``[lo, hi]`` (pymrm.checks.find_roots; raises otherwise)."""
    res = find_roots(f, lo, hi)
    if len(res["roots"]) != 1:
        raise ValueError(f"expected one root on [{lo}, {hi}], found {res['roots']} ({res['message']})")
    return res["roots"][0]


def T_H(th, n0, r, xCH4, xO2, xCO, xCO2, rr, T0, route="A"):
    """E5: the outlet temperature at which the printed outlet carries the feed's enthalpy."""
    n, _, _ = outlet(r, xCH4, xO2, xCO, xCO2, rr)
    Hin = th.H(n0, T0, route)
    return one_root(lambda T: th.H(n, T, route) - Hin, 900.0, 3000.0)


def repairs(th, n0, r, xCH4, xO2, xCO, xCO2, rr, T, p, T0):
    """E5: the three single numbers that would each close one column.

    Returns ``(T0*, phi, f1, short298)``: the feed temperature with H(feed, T0*)
    = H(outlet, T) (nan when even 298.15 K is too hot, then ``short298`` > 0 is
    the shortfall in kJ), the factor on every sensible enthalpy, and the fraction
    of the standard combustion heat of the burned methane that would close it.
    """
    n, _, _ = outlet(r, xCH4, xO2, xCO, xCO2, rr)
    Hout = th.H(n, T)
    short298 = (th.H(n0, T_REF) - Hout) / 1e3
    T0s = one_root(lambda Tf: th.H(n0, Tf) - Hout, T_REF, 2000.0) if short298 < 0 else np.nan
    form = sum(v * th.hA(s, T_REF) for s, v in n.items() if v) - sum(v * th.hA(s, T_REF) for s, v in n0.items() if v)

    def sens(m, TT):
        return sum(v * (th.hA(s, TT) - th.hA(s, T_REF)) for s, v in m.items() if v)

    phi = form / (sens(n0, T0) - sens(n, T))
    xi1 = r["O2"] * xO2 / 100 / 2
    f1 = 1 - (th.H(n0, T0) - Hout) / (xi1 * -th.dH298("COMB") * 1e3)
    return T0s, phi, f1, short298


# ----------------------------------------------------------------- adiabatic equilibrium (R4)
def element_totals(n0, coke=0.0):
    """C, H, O per mol CH4 fed; ``coke`` withdraws carbon as cracked methane (CH4 -> C + 2 H2)."""
    C = n0["CH4"] + n0.get("CO", 0.0) + n0.get("CO2", 0.0) - coke
    Hh = 4 * n0["CH4"] + 2 * n0.get("H2", 0.0) + 2 * n0.get("H2O", 0.0)
    O = n0.get("CO", 0.0) + 2 * n0.get("CO2", 0.0) + n0.get("H2O", 0.0) + 2 * n0.get("O2", 0.0)
    return C, Hh, O


def eq_state_nested(n0, T, p, Kfun, coke=0.0):
    """Isothermal SMR + WGS equilibrium with the oxygen burned (second route).

    Nested brackets: the CO2 amount ``b`` from the WGS quotient at a given
    CH4 amount ``a``, then ``a`` from the SMR quotient. O2 is absent at
    equilibrium (its equilibrium pressure against H2/H2O is negligible). With
    less oxygen than carbon the CO amount is at most ``O``, so ``a`` is at least
    ``C - O``. Raises ``ValueError`` when no equilibrium with all five species
    is bracketed.
    """
    C, Hh, O = element_totals(n0, coke)
    amin = max(0.0, C - O)                   # the oxygen left can hold no more carbon than O
    a0 = amin + 1e-9 * C if O <= C else 0.0  # O <= C: the CO2 window has zero width at amin itself
    K1, K2 = Kfun(T)

    def comp(a, b):
        c = C - a - b
        w = O - c - 2 * b
        return c, w, (Hh - 4 * a - 2 * w) / 2

    def window(a):
        return max(0.0, O - C + 3 * a - Hh / 2), min(C - a, O - C + a)

    def b_of_a(a):
        bl, bh = window(a)
        e = 1e-10 * (bh - bl) + 1e-15

        def fw(b):
            c, w, g = comp(a, b)
            return np.log(b * g) - np.log(K2 * c * w)
        return brentq(fw, bl + e, bh - e, xtol=1e-16, rtol=1e-15)   # monotone in b on the window

    def fs(a):
        b = b_of_a(a)
        c, w, g = comp(a, b)
        N = a + b + c + w + g
        return np.log(c * g ** 3 * p ** 2) - np.log(K1 * a * w * N ** 2)

    try:
        amax = (brentq(lambda a: window(a)[1] - window(a)[0], a0, C, xtol=1e-16)
                if window(C)[1] <= window(C)[0] else C)
        a = brentq(fs, max(a0, 1e-12 * C), amin + (amax - amin) * (1 - 1e-3), xtol=1e-17, rtol=1e-15)
        b = b_of_a(a)
    except ValueError as e:
        raise ValueError(f"no equilibrium of CH4, CO, CO2, H2 and H2O bracketed at {T:g} K and {p:g} bar for "
                         f"C : H : O = {C:g} : {Hh:g} : {O:g} (moles); the feed is too rich or too lean in "
                         f"oxygen for this function ({e})") from e
    c, w, g = comp(a, b)
    return {"CH4": a, "CO2": b, "CO": c, "H2O": w, "H2": g}


def T_ad_eq_nested(th, n0, p, Kfun, T0=808.0, coke=0.0, route="A"):
    """Second route for E6: brentq in T around the nested isothermal equilibrium."""
    Hin = th.H(n0, T0, route)
    return brentq(lambda T: th.H(eq_state_nested(n0, T, p, Kfun, coke), T, route) - Hin,
                  900.0, 2500.0, xtol=1e-11, rtol=1e-14)


def carbon_activity(th, n, T, p):
    """Activity of graphite by methane cracking, CH4 = C + 2 H2, of the gas ``n`` (moles); above 1 carbon can form."""
    N = sum(n.values())
    return np.exp(1e3 * float(th.spl["CH4"][2](T)) / (R * T)) * n["CH4"] / N * p / (n["H2"] / N * p) ** 2


EQ_SPECIES = ("CH4", "CO", "CO2", "H2", "H2O")


def adiabatic_equilibrium(th, n0, p, Kfun, T0=808.0, coke=0.0, route="A", T_guess=1300.0, tol=1e-12, dH=0.0):
    """E6 by one monolithic pymrm ``newton`` (N1).

    Unknowns ``(ln n_CH4, ln n_CO, ln n_CO2, ln n_H2, ln n_H2O, T/1000)``; rows:
    the C, H and O balances, ``ln Q_SMR = ln K1(T)``, ``ln Q_WGS = ln K2(T)``
    and ``H(n, T) = H(feed, T0)``. ``coke`` withdraws that carbon as cracked
    methane while the feed enthalpy is kept (the graphite's enthalpy is left
    out). The guess is the isothermal equilibrium at ``T_guess``.

    Returns ``(T, moles, result)``. A species in ``n0`` other than
    ``SPECIES`` raises ``ValueError``: the products hold no inert, so its
    enthalpy would enter the feed only. A feed for which the guess finds no
    equilibrium raises ``ValueError``, a ``newton`` that does not converge
    ``RuntimeError``. Solid carbon is left out; check the carbon activity.
    """
    unknown = sorted(set(n0) - set(SPECIES))
    if unknown:
        raise ValueError(f"adiabatic_equilibrium: unsupported feed species {unknown}; supported: {SPECIES}")
    C, Hh, O = element_totals(n0, coke)
    H0 = th.H(n0, T0, route) + dH
    h = th.h(route)
    g0 = eq_state_nested(n0, T_guess, p, Kfun, coke)
    x0 = np.array([[np.log(g0[s]) for s in EQ_SPECIES] + [T_guess / 1000.0]])
    jac = NumJac((1, 6), eps_jac=1e-8)

    def rows(x):
        ln = x[0, :5]
        T = 1000.0 * x[0, 5]
        a, c, b, g, w = np.exp(ln)
        N = a + c + b + g + w
        K1, K2 = Kfun(T)
        Hn = a * h("CH4", T) + c * h("CO", T) + b * h("CO2", T) + g * h("H2", T) + w * h("H2O", T)
        out = np.array([(a + c + b - C) / C, (4 * a + 2 * g + 2 * w - Hh) / Hh, (c + 2 * b + w - O) / O,
                        ln[1] + 3 * ln[3] + 2 * np.log(p) - ln[0] - ln[4] - 2 * np.log(N) - np.log(K1),
                        ln[2] + ln[3] - ln[1] - ln[4] - np.log(K2), (Hn - H0) / 1e5])
        return out.reshape(1, 6)

    res = _cell_newton(lambda x: jac(rows, x), x0, tol, 60)      # a breakdown counts as no convergence
    if not res.success:
        raise RuntimeError(f"adiabatic equilibrium: newton did not converge for the feed {n0} at {p:g} bar, "
                           f"T0 = {T0:g} K, from T_guess = {T_guess:g} K: {res.message}")
    x = res.x.reshape(1, 6)
    n = dict(zip(EQ_SPECIES, np.exp(x[0, :5])))
    res.fun_value = rows(x)
    return 1000.0 * x[0, 5], n, res


# ----------------------------------------------------------------- the plug-flow model (R5)
@dataclass(frozen=True)
class PlugFlow:
    """E8: the paper's adiabatic plug flow, reforming throttled by ``x_O2^n``.

    Every constant is a field so a break row is one ``replace``. Rates in
    kmol/(kg_cat s); ``xf`` maps a Xu-Froment symbol to ``(A, E [kJ/mol])``
    (page C2.1's parameter file); K1, K2 and K3 = K1 K2 from route A.
    """

    th: Thermo
    xf: dict
    r: dict                      # feed ratios y0_A / y0_CH4
    n0: dict                     # feed moles per mol CH4
    F_CH4: float                 # kmol/s methane fed
    A1: float = 1.0              # kmol/(kg_cat s (mol-%)^2), CHOSEN
    E1: float = 90.0e3           # J/mol, CHOSEN
    scale: float = 1.0           # combustion-rate factor of the sweep
    n_red: int = 12              # reduction exponent (12 VDR, 0 BV)
    L: float = 3.0               # m
    p: float = 25.331            # bar, constant (CHOSEN)
    T0: float = 808.0            # K
    rho_b: float = 1177.6        # kg/m3, CHOSEN
    d_r: float = 1.20            # m
    eta: tuple = (0.05, 0.07, 0.06, 0.70)   # eta1..eta4, printed p. 251

    @property
    def g(self):
        return self.rho_b * np.pi * self.d_r ** 2 / 4 / self.F_CH4

    @property
    def H0(self):
        return self.th.H(self.n0, self.T0)

    def moles(self, xO2, xCO, xCO2):
        r = self.r
        xi1 = r["O2"] * xO2 / 2
        return {"CH4": 1 - xCO - xCO2, "O2": r["O2"] * (1 - xO2), "CO": xCO, "CO2": r["CO2"] + xCO2,
                "H2": r["H2"] + 3 * xCO + 4 * (xCO2 - xi1), "H2O": r["H2O"] + 2 * xi1 - xCO - 2 * (xCO2 - xi1)}

    def T_of(self, s, xCO, xCO2):
        """T from the algebraic enthalpy row H(n, T) = H0 (H strictly increasing in T)."""
        n = self.moles(-np.expm1(s), xCO, xCO2)
        H0 = self.H0
        return brentq(lambda T: self.th.H(n, T) - H0, 500.0, 3500.0, xtol=1e-12, rtol=1e-15)

    def rates(self, s, xCO, xCO2, T):
        """``(a1, r1, r2, r3, r4, f_red)`` with ``a1 = r1/(1 - x_O2)``; DGF numbering."""
        xO2 = -np.expm1(s)
        n = self.moles(xO2, xCO, xCO2)
        N = sum(n.values())
        pCH4, pH2, pCO, pCO2, pH2O = (n[k] / N * self.p for k in ("CH4", "H2", "CO", "CO2", "H2O"))
        RT = R * T
        k = {sym: A * np.exp(-E * 1e3 / RT) for sym, (A, E) in self.xf.items()}
        K1, K2 = self.th.K_janaf(T)
        K3 = K1 * K2
        den = (1 + k["K_CO"] * pCO + k["K_H2"] * pH2 + k["K_CH4"] * pCH4 + k["K_H2O"] * pH2O / pH2) ** 2
        r2 = k["k1"] / pH2 ** 2.5 * (pCH4 * pH2O - pH2 ** 3 * pCO / K1) / den / 3600.0
        r4 = k["k2"] / pH2 * (pCO * pH2O - pH2 * pCO2 / K2) / den / 3600.0
        r3 = k["k3"] / pH2 ** 3.5 * (pCH4 * pH2O ** 2 - pH2 ** 4 * pCO2 / K3) / den / 3600.0
        a1 = self.scale * self.A1 * np.exp(-self.E1 / RT) * (100 * n["CH4"] / N) * (100 * self.r["O2"] / N)
        return a1, a1 * (1 - xO2), r2, r3, r4, xO2 ** self.n_red

    def source(self, s, xCO, xCO2, T):
        """``d(s, x_CO, x_CO2)/dz`` (1/m)."""
        a1, r1, r2, r3, r4, red = self.rates(s, xCO, xCO2, T)
        e1, e2, e3, e4 = self.eta
        g = self.g
        return (-2 * g * e1 * a1 / self.r["O2"], g * red * (e2 * r2 - e4 * r4),
                g * (e1 * r1 + red * (e3 * r3 + e4 * r4)))

    def heat(self, s, xCO, xCO2, T):
        """Heat release per kg catalyst (kmol/(kg s) times kJ/mol, so 1e6 W/kg); its sign is that of dT/dz."""
        a1, r1, r2, r3, r4, red = self.rates(s, xCO, xCO2, T)
        hh = {sp: self.th.hA(sp, T) / 1e3 for sp in SPECIES}
        dH1 = hh["CO2"] + 2 * hh["H2O"] - hh["CH4"] - 2 * hh["O2"]
        dH2 = hh["CO"] + 3 * hh["H2"] - hh["CH4"] - hh["H2O"]
        dH3 = hh["CO2"] + 4 * hh["H2"] - hh["CH4"] - 2 * hh["H2O"]
        dH4 = hh["CO2"] + hh["H2"] - hh["CO"] - hh["H2O"]
        e1, e2, e3, e4 = self.eta
        return -(e1 * r1 * dH1 + red * (e2 * r2 * dH2 + e3 * r3 * dH3 + e4 * r4 * dH4))

    def dTdz(self, s, xCO, xCO2, T):
        """The printed T-form energy balance: heat release over the flow heat capacity (K/m)."""
        n = self.moles(-np.expm1(s), xCO, xCO2)
        cpn = sum(n[sp] * self.th.cpA(sp, T) for sp in SPECIES) * 1e3 * self.F_CH4   # W/K
        return self.rho_b * np.pi * self.d_r ** 2 / 4 * self.heat(s, xCO, xCO2, T) * 1e6 / cpn


# ---- second route: Radau (N5)
@dataclass
class RadauRun:
    sol: object
    model: PlugFlow
    form: str

    def T(self, z):
        u = self.sol.sol(z)
        return self.model.T_of(*u[:3]) if self.form == "H" else 1000.0 * u[3]

    def peak(self):
        """First interior maximum (heat release crossing zero downwards above 1000 K) or None."""
        ev = self.sol.t_events[0]
        if len(ev) and ev[0] < self.model.L * (1 - 1e-9):
            return ev[0], self.T(ev[0])
        return None


def radau(m, form="H", rtol=1e-10, atol=1e-13):
    """E8 integrated by scipy Radau in the enthalpy form (T from the algebraic row) or the T-form."""
    def temp(u):
        return m.T_of(*u[:3]) if form == "H" else 1000.0 * u[3]

    def rhs(z, u):
        T = temp(u)
        d = list(m.source(u[0], u[1], u[2], T))
        if form == "T":
            d.append(m.dTdz(u[0], u[1], u[2], T) / 1000.0)
        return d

    def event(z, u):
        T = temp(u)
        return 1.0 if T < 1000.0 else m.heat(u[0], u[1], u[2], T)
    event.direction = -1
    y0 = [0.0, 0.0, 0.0] + ([] if form == "H" else [m.T0 / 1000.0])
    with np.errstate(all="ignore"):
        sol = solve_ivp(rhs, (0.0, m.L), y0, method="Radau", rtol=rtol, atol=atol, events=event,
                        dense_output=True)
    if sol.status != 0:
        raise RuntimeError(f"Radau: {sol.message}")
    return RadauRun(sol, m, form)


# ---- the page's route: finite volumes marched with pymrm newton (N2-N4)
def faces(L, N, beta=10.0):
    """Stretched faces z = L (e^(beta xi) - 1)/(e^beta - 1) on uniform xi (nested under xi halving)."""
    xi = np.linspace(0.0, 1.0, N + 1)
    return L * np.expm1(beta * xi) / np.expm1(beta)


@dataclass
class March:
    """A finite-volume solution: cell values, faces and the per-cell enthalpy residuals."""
    m: PlugFlow
    z_f: np.ndarray
    u: np.ndarray            # (N, 4): s, x_CO, x_CO2, T/1000
    nit: np.ndarray
    form: str
    quadrature: str

    @property
    def z_c(self):
        return 0.5 * (self.z_f[1:] + self.z_f[:-1])

    @property
    def T(self):
        return 1000.0 * self.u[:, 3]

    def H_residual(self):
        """max_i |H(n_i, T_i) - H0| / |H0| (the algebraic row; V3)."""
        m = self.m
        H0 = m.H0
        return max(abs(m.th.H(m.moles(-np.expm1(s), a, b), 1000.0 * th) - H0) for s, a, b, th in self.u) / abs(H0)

    def outlet(self):
        """Outlet face values (``{"outflow": True}``: the face carries the last cell's value)."""
        return self.u[-1].copy()


class _Failed:
    success, nit, message = False, 0, "newton breakdown"


def _cell_newton(fun, x0, tol, maxfev):
    """pymrm ``newton`` on one cell; a breakdown (non-finite step) counts as no convergence."""
    try:
        return newton(fun, x0, tol=tol, maxfev=maxfev)
    except NewtonBreakdown as e:
        f = _Failed()
        f.message = str(e)
        return f


def march(m, N, beta=10.0, form="H", quadrature="upwind", eps_jac=1e-9, tol=1e-12):
    """E8 as first-order upwind finite volumes, solved cell by cell with pymrm ``newton``.

    Per cell the three species rows ``(y_i - y_{i-1})/dz_i = S(u_i)`` (upwind:
    the inflow face carries the upstream cell's value; ``quadrature='trapezoid'``
    averages the source over the two cells, a break-row knob of second order) and
    the algebraic row ``H(n_i, T_i) = H0``. ``form='T'`` replaces the algebraic
    row by the printed T-form ``(T_i - T_{i-1})/dz_i = dT/dz(u_i)`` (a break-row
    knob). The upwind system is block lower triangular, so the march solves it
    exactly; ``newton`` per cell is seeded with the upstream cell.
    """
    z_f = faces(m.L, N, beta)
    dz = np.diff(z_f)
    H0 = m.H0
    jac = NumJac((1, 4), eps_jac=eps_jac)
    u = np.empty((N, 4))
    nit = np.empty(N, dtype=int)
    prev = np.array([0.0, 0.0, 0.0, m.T0 / 1000.0])

    def src(v):
        T = 1000.0 * v[3]
        sv = m.source(v[0], v[1], v[2], T)
        if form == "T":
            return np.array([*sv, m.dTdz(v[0], v[1], v[2], T) / 1000.0])
        return np.array(sv)

    with np.errstate(all="ignore"):
        for i in range(N):
            S_prev = src(prev) if quadrature == "trapezoid" else None

            def rows(x, prev=prev, d=dz[i], S_prev=S_prev):
                v = x[0]
                S = src(v)
                if S_prev is not None:
                    S = 0.5 * (S + S_prev)
                if form == "T":
                    out = (v - prev) / d - S
                else:
                    T = 1000.0 * v[3]
                    out = np.empty(4)
                    out[:3] = (v[:3] - prev[:3]) / d - S
                    out[3] = (m.th.H(m.moles(-np.expm1(v[0]), v[1], v[2]), T) - H0) / 1e5
                return out.reshape(1, 4)

            res = _cell_newton(lambda x: jac(rows, x), prev.reshape(1, 4), tol, 80)
            n_it = res.nit
            if not res.success:
                # continuation in the cell length from the upstream state (lam = 0) to the
                # cell (lam = 1): it follows the branch connected to the upstream cell
                lam, step, x = 0.0, 0.125, prev.reshape(1, 4)
                while lam < 1.0:
                    lt = min(1.0, lam + step)
                    rc = _cell_newton(lambda x_, d_=dz[i] * lt: jac(lambda y: rows(y, d=d_), x_), x, tol, 40)
                    n_it += rc.nit
                    if rc.success:
                        lam, x, step = lt, rc.x, min(2 * step, 0.5)
                    else:
                        step *= 0.5
                        if step < 1e-6:
                            raise RuntimeError(f"march cell {i} of {N}: {rc.message}")
                res = rc
            u[i] = res.x.reshape(4)
            nit[i] = n_it
            prev = u[i]
    return March(m, z_f, u, nit, form, quadrature)


def operator_residual(mr):
    """The marched cells in the assembled pymrm form: max |div(upwind flux) - source| over max |source|, per field.

    The species rows with ``construct_convflux_upwind`` (inlet value fixed,
    ``{"outflow": True}`` outlet) and ``construct_div`` (``nu = 0``, a plug-flow
    axis), evaluated on the marched state; a check that the march solved the
    finite-volume system, not a second route.
    """
    m, N = mr.m, len(mr.u)
    y = mr.u[:, :3]
    # inlet a dy/dn + b y = d with a = 0, b = 1: y(0) = 0 (no conversion); outlet: outflow
    conv, conv_bc = construct_convflux_upwind((N, 3), mr.z_f, mr.z_c, bc=({"a": 0, "b": 1, "d": 0.0},
                                                                         {"outflow": True}), v=1.0)
    div = construct_div((N, 3), mr.z_f, nu=0)          # nu = 0: Cartesian (plug-flow) axis
    flux = conv @ y.reshape(-1, 1) + conv_bc
    lhs = (div @ flux).reshape(N, 3)
    with np.errstate(all="ignore"):
        S = np.array([m.source(s, a, b, 1000.0 * th) for s, a, b, th in mr.u])
    return float(np.max(np.max(np.abs(lhs - S), axis=0) / np.max(np.abs(S), axis=0)))


def spline_peak(z, T, L, edge=3):
    """N4: the maximum of the not-a-knot spline through ``(z, T)``.

    The root of the spline's derivative (pymrm.checks.find_roots) in the bracket
    of the discrete maximum plus and minus ``edge`` cells, raising unless there
    is exactly one. Returns ``(z_max, T_max)`` or None when the discrete maximum
    sits within ``edge`` cells of either end (no interior peak).
    """
    k = int(np.argmax(T))           # only brackets the root search
    if k < edge or k > len(T) - 1 - edge:
        return None
    sp = CubicSpline(z, T)
    zr = one_root(lambda x: float(sp(x, 1)), z[k - edge], z[k + edge])
    return zr, float(sp(zr))
