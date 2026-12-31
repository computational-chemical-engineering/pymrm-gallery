"""Surface mechanism of methanol synthesis on copper in one well-mixed reactor.

The 49 elementary steps, 22 adsorbed species and 8 gases of Grabow and Mavrikakis (2011), ACS Catal. 1, 365-384, with
two rules for the barriers: the one of 2011 and the one of Rangarajan, Maravelias and Mavrikakis (2017), J. Phys.
Chem. C 121, 25847-25863. `Mechanism` turns energies into rate constants, `Reactors` solves many steady reactors in one
`pymrm.newton` call, `refit` holds a share and fits the energies again. No plotting and no data loading.

Units: K, bar, kJ/mol, J/(mol K), rates in mol per mol of surface sites and second (1/s).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
import scipy.sparse as sps
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from pymrm import NewtonBreakdown, NumJac, newton

__all__ = ["GAS", "SURFACE", "FREE", "STEPS_CO2", "STEPS_CH3O2", "Energies", "Mechanism", "Reactors", "Solution", "table_s2_energies",
           "stored_energies", "graaf_rates", "reactor_flow", "graaf_conditions", "feed6_conditions", "INDUSTRIAL",
           "TEST", "estimated_rise", "clusters", "refit", "shares_at"]

KB, H_PLANCK, N_A = 1.380649e-23, 6.62607015e-34, 6.02214076e23      # SI
R = KB * N_A                                                         # J/(mol K)
EV = 96.48533                                                        # kJ/mol per eV
T0 = 298.15                                                          # K
A_SITE = 3.66e-10 ** 2 * np.sqrt(3.0) / 4.0                          # m2 per site (CHOSEN; Cu lattice 3.66 A)
SITES = 0.3                                                          # mol sites per kg catalyst (2011, p. 374)

# atoms (C, H, O) of every species; the order below is the order of the unknowns
GAS = {"H2": (0, 2, 0), "CO": (1, 0, 1), "CO2": (1, 0, 2), "H2O": (0, 2, 1), "CH2O": (1, 2, 1), "HCOOH": (1, 2, 2),
       "CH3OH": (1, 4, 1), "HCOOCH3": (2, 4, 2)}
SURFACE = {"H*": (0, 1, 0), "O*": (0, 0, 1), "OH*": (0, 1, 1), "H2O*": (0, 2, 1), "CO*": (1, 0, 1), "CO2*": (1, 0, 2),
           "CO3*": (1, 0, 3), "HCO3*": (1, 1, 3), "HCO*": (1, 1, 1), "COH*": (1, 1, 1), "HCOH*": (1, 2, 1),
           "HCOO*": (1, 1, 2), "H2CO2*": (1, 2, 2), "COOH*": (1, 1, 2), "HCOOH*": (1, 2, 2), "CH2O*": (1, 2, 1),
           "CH3O*": (1, 3, 1), "CH2OH*": (1, 3, 1), "CH3O2*": (1, 3, 2), "CH3OH*": (1, 4, 1), "HCOOCH3*": (2, 4, 2),
           "H2COOCH3*": (2, 5, 2)}
FREE = "*"
MASS = {"C": 12.011, "H": 1.008, "O": 15.999}                        # g/mol
NG, NS = len(GAS), len(SURFACE)
NX = NG + NS + 1                                                     # 31 unknowns per reactor
_G, _S = list(GAS), list(SURFACE)
_ALL = _G + _S + [FREE]
_IX = {s: i for i, s in enumerate(_ALL)}
GAS_CORRECTION = {"CO": -0.6 * EV, "HCOOH": 0.2 * EV}                # kJ/mol (2011 SI p. S1), gas only

# steps by which carbon leaves formate or formic acid towards methanol, products CH2O*, CH2OH*, HCO*, HCOH*
STEPS_CO2 = (22, 23, 36, 28, 34, 35)
STEPS_CH3O2 = (23, 36)                                               # CH3O2* to CH2O* and to CH2OH*
NO_TS = (12, 22, 23, 39, 44)                                         # factor 1e13 1/s, no transition state in the SI

# where each carbon atom goes: step -> pairs (reactant, product); a methyl formate has a formyl (a) and a methoxy (b) C
_CARBON = {9: [("CO*", "CO2*")], 10: [("CO*", "COOH*")], 11: [("COOH*", "CO2*")], 12: [("COOH*", "CO2*")],
           13: [("COOH*", "HCOOH*")], 17: [("CO2*", "HCOO*")], 18: [("HCOO*", "H2CO2*")], 19: [("HCOO*", "HCOOH*")],
           20: [("HCOOH*", "CH3O2*")], 21: [("H2CO2*", "CH3O2*")], 22: [("H2CO2*", "CH2O*")],
           23: [("CH3O2*", "CH2O*")], 24: [("CH2O*", "CH3O*")], 25: [("CH3O*", "CH3OH*")], 26: [("CO*", "HCO*")],
           27: [("CO*", "COH*")], 28: [("HCOO*", "HCO*")], 29: [("HCO*", "HCOH*")], 30: [("HCO*", "CH2O*")],
           31: [("CH2O*", "CH2OH*")], 32: [("HCOH*", "CH2OH*")], 33: [("CH2OH*", "CH3OH*")], 34: [("HCOOH*", "HCO*")],
           35: [("HCOOH*", "HCOH*")], 36: [("CH3O2*", "CH2OH*")], 37: [("CO2*", "CO3*")], 38: [("CO3*", "HCO3*")],
           39: [("HCO*", "CO*")], 40: [("HCO*", "CO*")], 41: [("HCOO*", "HCOOH*"), ("HCO*", "CO*")],
           42: [("HCOO*", "H2CO2*"), ("HCO*", "CO*")], 43: [("HCOOH*", "CH3O2*"), ("HCO*", "CO*")],
           44: [("CH2O*", "CH3O*"), ("HCO*", "CO*")], 45: [("CH3O*", "CH3OH*"), ("HCO*", "CO*")],
           46: [("HCOO*", "HCOOCH3*a"), ("CH3O*", "HCOOCH3*b")], 47: [("CH2O*", "H2COOCH3*a"), ("CH3O*", "H2COOCH3*b")],
           48: [("HCOOCH3*a", "H2COOCH3*a"), ("HCOOCH3*b", "H2COOCH3*b")],
           49: [("CH2O*", "HCOOCH3*a"), ("CH2O*", "HCOOCH3*b")]}

_CARBON_FLOWS = [(k, way, *pair) for k, pairs in _CARBON.items() for u, v in pairs
                 for way, pair in (("f", (u, v)), ("r", (v, u)))]     # step, direction, from, to


def _side(text):
    """``{species: count}`` of one side of a printed step, for example ``"2CH2O*"`` or ``"H2 + 2*"``."""
    out = {}
    for term in text.split(" + "):
        n, name = 1, term.strip()
        if name[0] == "2":
            n, name = 2, name[1:]
        if name not in _IX:
            raise ValueError(f"unknown species {name!r} in {text!r}")
        out[name] = out.get(name, 0) + n
    return out


def _shomate_h(c, t):
    """Shomate enthalpy without its constant, kJ/mol; ``c (n, 7)`` = A..E, F, G and ``t`` = T/1000 of shape (m,)."""
    t = np.asarray(t, float)[..., None]
    return c[:, 0] * t + c[:, 1] * t ** 2 / 2 + c[:, 2] * t ** 3 / 3 + c[:, 3] * t ** 4 / 4 - c[:, 4] / t


def _shomate_s(c, t):
    """Shomate entropy, J/(mol K)."""
    t = np.asarray(t, float)[..., None]
    return (c[:, 0] * np.log(t) + c[:, 1] * t + c[:, 2] * t ** 2 / 2 + c[:, 3] * t ** 3 / 3 - c[:, 4] / (2 * t ** 2)
            + c[:, 6])


@dataclass(frozen=True)
class Energies:
    """One set of energies.

    Parameters
    ----------
    binding : array (22,)
        Shift of the enthalpy of each adsorbed species from its quantum-chemistry value, kJ/mol, order ``SURFACE``.
    barrier : array (49,), optional
        Deviation of each barrier from the printed quantum-chemistry barrier, kJ/mol (rule ``"2017"``). ``None`` selects
        the rule of 2011, in which a barrier follows the enthalpy change of its step with a slope omega.
    rule : str
        ``"2017"``: electronic barrier of Table 2 plus ``barrier``. ``"2011"``: transition state minus reactants, both
        with zero-point and thermal terms, plus omega times the shift of the enthalpy change. Two competing readings:
        ``"2011-electronic"`` (electronic barrier and reaction energy in the rule of 2011) and ``"2017-thermal"``
        (zero-point and thermal terms in the barrier of 2017).
    """

    binding: np.ndarray
    barrier: np.ndarray | None = None
    rule: str = "2017"


class Mechanism:
    """Thermodynamics and rate constants of the 49 steps.

    Parameters
    ----------
    steps, species : pandas.DataFrame
        ``grabow-2011-steps.csv`` and ``grabow-2011-si-species.csv``.
    """

    def __init__(self, steps, species):
        if list(steps.step) != list(range(1, 50)):
            raise ValueError("steps must be numbered 1 to 49")
        row = species.set_index("species")
        cols = list("ABCDEFG")
        sp = row.loc[_G + _S]
        self.H0, self.shomate = sp.dH0_kJ_mol.to_numpy(float), sp[cols].to_numpy(float)
        self.H0 = self.H0 + np.array([GAS_CORRECTION.get(s, 0.0) for s in _G + _S])
        self.order_f, self.order_r = np.zeros((49, NX)), np.zeros((49, NX))
        for k, (a, b) in enumerate(zip(steps.reactants, steps.products)):
            for side, m in ((a, self.order_f), (b, self.order_r)):
                for s, n in _side(side).items():
                    m[k, _IX[s]] = n
        self.nu = self.order_r - self.order_f                        # (49, 31)
        self.atoms = np.array([GAS[s] for s in _G] + [SURFACE[s] for s in _S] + [(0, 0, 0)], float)
        if np.abs(self.nu @ self.atoms).max() > 0:
            raise ValueError("a step does not conserve C, H and O")
        if np.abs(self.nu[:, NG:].sum(axis=1)).max() > 0:
            raise ValueError("a step does not conserve surface sites")
        self.Ea_el = steps.Ea_eV.to_numpy(float) * EV                # nan for the 8 adsorption steps
        self.dE_el = steps.dE_eV.to_numpy(float) * EV
        self.factor = steps.factor_per_s.to_numpy(float)
        self.omega = steps.omega_fit.fillna(steps.omega_DFT).to_numpy(float)
        self.ts_H0, self.ts_shomate = steps.dH0_kJ_mol.to_numpy(float), steps[cols].to_numpy(float)
        self.no_ts = np.isnan(self.ts_H0)                            # adsorption, R12, R15, R22, R23, R39, R44
        # made by the surface steps: every gas through its adsorbed form, hydrogen as half of H*
        self.gas_nu = np.zeros((NG, 49))
        for g, s in enumerate(_G):
            star, w = ("H*", 0.5) if s == "H2" else (s + "*", 1.0)
            self.gas_nu[g, 8:] = w * self.nu[8:, _IX[star]]
        self.mass = np.array([sum(n * MASS[e] for e, n in zip("CHO", GAS[s])) for s in _G]) * 1e-3 / N_A

    def enthalpy_entropy(self, T, binding=None):
        """``H`` (kJ/mol) and ``S`` (J/(mol K)), shape (m, 30), at ``T (m,)`` with the shifts ``binding``."""
        t = np.asarray(T, float) / 1000.0
        H = self.H0 + _shomate_h(self.shomate, t) - _shomate_h(self.shomate, np.array(T0 / 1000.0))
        S = _shomate_s(self.shomate, t)
        if binding is not None:
            H = H + np.concatenate([np.zeros(NG), binding])
        return H, S

    def _ts(self, T):
        t = np.asarray(T, float) / 1000.0
        return (self.ts_H0 + _shomate_h(self.ts_shomate, t) - _shomate_h(self.ts_shomate, np.array(T0 / 1000.0)),
                _shomate_s(self.ts_shomate, t))

    def barriers(self, T, en):
        """Forward barriers (m, 49) in kJ/mol with the two floors, and the enthalpy changes; adsorption steps 0."""
        T = np.atleast_1d(np.asarray(T, float))
        nu, reac = self.nu[:, :-1], self.order_f[:, :-1]
        dH = self.enthalpy_entropy(T, en.binding)[0] @ nu.T
        dH_dft = self.enthalpy_entropy(T)[0]
        H_ts = self._ts(T)[0]
        thermal = np.where(self.no_ts, self.Ea_el, H_ts - dH_dft @ reac.T)
        if en.rule == "2011":
            Ea = thermal + self.omega * (dH - dH_dft @ nu.T)
        elif en.rule == "2011-electronic":
            Ea = self.Ea_el + self.omega * (dH - self.dE_el)
        elif en.rule == "2017":
            Ea = self.Ea_el + en.barrier
        elif en.rule == "2017-thermal":
            Ea = thermal + en.barrier
        else:
            raise ValueError(f"unknown rule {en.rule!r}")
        Ea = np.broadcast_to(Ea, dH.shape).copy()
        if en.rule.startswith("2011"):                               # spontaneous steps, one way or the other
            for k in (12, 39, 44):
                Ea[:, k - 1] = 0.0
            for k in (22, 23):
                Ea[:, k - 1] = dH[:, k - 1]
        Ea = np.maximum(Ea, np.maximum(dH, 0.0))
        Ea[:, :8] = 0.0
        return Ea, dH

    def log_factors(self, T, rule="2017"):
        """``ln`` of the pre-exponential factors (m, 49): 1/s for the surface steps, 1/(bar s) for adsorption."""
        T = np.atleast_1d(np.asarray(T, float))
        Tref = T if rule.startswith("2011") else np.full_like(T, T0)
        S = self.enthalpy_entropy(Tref)[1]
        S_ts = self._ts(Tref)[1]
        with np.errstate(invalid="ignore"):
            lnA = np.log(KB * T / H_PLANCK)[:, None] + (S_ts - S @ self.order_f[:, :-1].T) * 1.0 / R
        lnA[:, [k - 1 for k in NO_TS]] = np.log(1e13)
        lnA[:, 14] = np.log(self.factor[14])
        gas = np.argmax(self.order_f[:8, :NG], axis=1)
        lnA[:, :8] = np.log(1e5 * A_SITE / np.sqrt(2 * np.pi * self.mass[gas] * KB * T[:, None]))
        return lnA

    def log_constants(self, T, en):
        """``ln kf`` and ``ln kr``, each (m, 49), with pressures in bar and 1 bar as the reference state."""
        T = np.atleast_1d(np.asarray(T, float))
        Ea, dH = self.barriers(T, en)
        dS = self.enthalpy_entropy(T)[1] @ self.nu[:, :-1].T
        RT = R * T[:, None] / 1000.0
        lnkf = self.log_factors(T, en.rule) - Ea / RT
        return lnkf, lnkf - dS / R + dH / RT


# codehealth: allow params -- one table, its column and the two readings
def table_s2_energies(mech, table, column, reference="set_259", reading="transition state"):
    """Energies of one printed column of Table S2 of 2017.

    Parameters
    ----------
    table : pandas.DataFrame
        ``rangarajan-2017-table-s2.csv``.
    column : str
        For example ``"set_45"``.
    reading : str
        ``"transition state"``: the difference between a column and the reference column in a barrier row is taken as a
        difference of transition state energy, so the binding energies of the reactants move the barrier.
        ``"barrier"``: the rows are added to the quantum-chemistry barriers directly.
    """
    be = table[table.kind == "binding energy"].set_index("row_as_printed")
    names = {"HCO2": "HCOO*", "CH2OOCH3": "H2COOCH3*"}
    lookup = {names.get(r, r + "*"): r for r in be.index}
    if set(lookup) != set(_S):
        raise ValueError("Table S2 does not name the 22 adsorbed species")
    binding = np.array([be.loc[lookup[s], column] for s in _S], float)
    barrier = np.zeros(49)
    rows = table[table.kind == "barrier"]
    k = rows.step_2011.astype(int).to_numpy() - 1
    if sorted(k) != list(range(8, 49)):
        raise ValueError("Table S2 does not hold the 41 surface steps")
    barrier[k] = rows[column].to_numpy(float)
    if reading == "transition state":
        ref = np.array([be.loc[lookup[s], reference] for s in _S], float)
        barrier[8:] += mech.order_f[8:, NG:-1] @ (ref - binding)
    elif reading != "barrier":
        raise ValueError(f"unknown reading {reading!r}")
    return Energies(binding, barrier)


def stored_energies(row, prefix=""):
    """Energies of one row of ``c18-profile-sets.csv`` (or, with ``prefix="free_"``, the free fit of a synthetic run)."""
    barrier = np.zeros(49)
    barrier[8:] = [row[f"{prefix}Ea_R{k}"] for k in range(9, 50)]
    return Energies(np.array([row[f"{prefix}BE_{s}"] for s in _S], float), barrier)


# codehealth: allow params -- the options of newton
def _block_newton(fun, x0, what, tol=1e-10, maxfev=60, damping="auto"):
    """``pymrm.newton`` for many independent blocks: ``fun(x) -> (g (m, n), J (m, n, n))``; raises on failure."""
    m, n = x0.shape
    indptr = np.arange(0, m * n * n + 1, n)
    indices = (np.arange(m)[:, None, None] * n + np.arange(n)[None, None, :] + np.zeros((1, n, 1), int)).ravel()

    def g(x):
        res, jac = fun(x.reshape(m, n))
        return res, sps.csc_array((jac.transpose(0, 2, 1).ravel(), indices, indptr), shape=(m * n, m * n))

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = newton(g, x0, tol=tol, maxfev=maxfev, damping=damping)
    except (NewtonBreakdown, RuntimeError, ValueError) as e:
        raise RuntimeError(f"{what}: {e}") from e
    if not out.success:
        raise RuntimeError(f"{what}: newton did not converge: {out.message}")
    return out.x.reshape(m, n), out.nit


@dataclass
class Solution:
    """Steady states of all reactors with one set of energies.

    Attributes
    ----------
    x : array (m, 31)
        ``ln`` of the pressures (bar) of the 8 gases, of the 22 coverages and of the share of free sites.
    forward, reverse : arrays (m, 49)
        One-way rates of the steps, 1/s.
    made : array (m, 8)
        Net production of each gas by the surface steps, 1/s.
    """

    reactors: "Reactors"
    x: np.ndarray
    forward: np.ndarray
    reverse: np.ndarray
    made: np.ndarray
    lnk: tuple

    @property
    def net(self):
        return self.forward - self.reverse

    @property
    def methanol(self):
        return self.made[:, _IX["CH3OH"]]

    @property
    def water(self):
        return self.made[:, _IX["H2O"]]

    @property
    def route(self):
        """Share of the methanol that passes through formate or formic acid (the CO2 route), net rates."""
        return self.net[:, [k - 1 for k in STEPS_CO2]].sum(axis=1) / self.methanol

    @property
    def net_co2(self):
        """CO2 used per methanol, net."""
        return -self.made[:, _IX["CO2"]] / self.methanol

    def route_via(self, steps):
        """Share of the methanol that the net rates of the given steps (1 to 49) carry."""
        return self.net[:, [k - 1 for k in steps]].sum(axis=1) / self.methanol

    @property
    def route_ch3o2(self):
        """Share of the methanol that leaves CH3O2*: net rates of steps 23 and 36, the path named on p. 25852 of 2017."""
        return self.route_via(STEPS_CH3O2)

    def _label_pools(self, fixed=()):
        """Label (0 to 1) of every carbon pool when only the CO2 of the feed is labelled.

        The pools are the adsorbed carbon species and the gases CO and CO2. A pool takes the label of the carbon that
        enters it, weighted by the one-way rates of the steps and, for a gas, by the feed. ``fixed`` names pools forced to
        the label 1 (a defect for the break table: CO2 made from CO counted as labelled).
        """
        flows = list(_CARBON_FLOWS) + [(1, "f", "gCO2", "CO2*"), (1, "r", "CO2*", "gCO2"),
                                       (3, "f", "gCO", "CO*"), (3, "r", "CO*", "gCO")]
        ix = {s: i for i, s in enumerate(sorted({s for *_, u, v in flows for s in (u, v)}))}
        m, n = len(self.x), len(ix)
        A, b = np.zeros((m, n, n)), np.zeros((m, n))
        one_way = {"f": self.forward, "r": self.reverse}
        for k, way, source, into in flows:                           # carbon that enters `into` from `source`
            i, rate = ix[into], one_way[way][:, k - 1]
            A[:, i, i] += rate
            A[:, i, ix[source]] -= rate
        r = self.reactors
        for gas, label_in in (("CO", 0.0), ("CO2", 1.0)):            # the feed enters the gas pool with its own label
            i, fed = ix["g" + gas], r.q * r.y_in[:, _IX[gas]]
            A[:, i, i] += fed
            b[:, i] += label_in * fed
        for s in fixed:
            A[:, ix[s], :], b[:, ix[s]] = 0.0, 1.0
            A[:, ix[s], ix[s]] = 1.0
        scale = A[:, np.arange(n), np.arange(n)]
        z = np.linalg.solve(A / scale[:, :, None], (b / scale)[..., None])[..., 0]
        return {s: z[:, i] for s, i in ix.items()}

    @property
    def label(self):
        """Share of the carbon of the methanol that comes from the CO2 of the feed (what a run with labelled CO2 measures)."""
        return self.label_with()

    def label_with(self, fixed=()):
        """The label of the methanol with the pools ``fixed`` forced to the label 1 (a defect for the break table)."""
        return self._label_pools(fixed)["CH3OH*"]

    def label_balance_gap(self, fixed=()):
        """Relative gap between the label that enters with the feed and the label that leaves in all carbon gases."""
        z, r = self._label_pools(fixed), self.reactors
        n = 1.0 + self.made.sum(axis=1) / r.q
        y = np.exp(self.x[:, :NG]) / r.P[:, None]
        out = r.q * n * (y[:, _IX["CO"]] * z["gCO"] + y[:, _IX["CO2"]] * z["gCO2"])
        for gas, pool in (("CH3OH", "CH3OH*"), ("HCOOH", "HCOOH*"), ("CH2O", "CH2O*")):
            out = out + self.made[:, _IX[gas]] * z[pool]
        out = out + self.made[:, _IX["HCOOCH3"]] * (z["HCOOCH3*a"] + z["HCOOCH3*b"])
        label_in = r.q * r.y_in[:, _IX["CO2"]]
        return out / label_in - 1.0

    @property
    def label_of_adsorbed_co2(self):
        """Label of the methanol when adsorbed CO2 counts as fully labelled and adsorbed CO as unlabelled.

        This is the quantity held in the search that made the rows of ``c18-profile-sets.csv`` with a label held; it
        is not what a run with labelled CO2 measures, because CO2 that the shift reaction makes from CO counts as labelled.
        """
        ix = {s: i for i, s in enumerate(sorted({s for *_, u, v in _CARBON_FLOWS for s in (u, v)} - {"CO*", "CO2*"}))}
        m, n = len(self.x), len(ix)
        A, b = np.zeros((m, n, n)), np.zeros((m, n))
        one_way = {"f": self.forward, "r": self.reverse}
        for k, way, source, into in _CARBON_FLOWS:                   # carbon that enters `into` from `source`
            if into not in ix:                                       # CO* carries no label, CO2* all of it
                continue
            i, rate = ix[into], one_way[way][:, k - 1]
            A[:, i, i] += rate
            if source in ix:
                A[:, i, ix[source]] -= rate
            elif source == "CO2*":
                b[:, i] += rate
        scale = A[:, np.arange(n), np.arange(n)]
        z = np.linalg.solve(A / scale[:, :, None], (b / scale)[..., None])[..., 0]
        return z[:, ix["CH3OH*"]]

    def coverage(self, species):
        """Share of the sites that ``species`` holds; ``"*"`` for the free sites."""
        return np.exp(self.x[:, _IX[species]])

    def fraction(self, gas):
        """Mole fraction of ``gas`` at the outlet."""
        return np.exp(self.x[:, _IX[gas]]) / self.reactors.P

    def rate(self, k):
        """Net rate of step ``k`` (1 to 49), 1/s."""
        return self.net[:, k - 1]

    def carbon_gap(self, leave_out=()):
        """Carbon in minus carbon out over carbon in; ``leave_out`` names gases forgotten in the balance."""
        c = np.array([0.0 if s in leave_out else GAS[s][0] for s in _G])
        r = self.reactors
        y = np.exp(self.x[:, :NG]) / r.P[:, None]
        n = 1.0 + self.made.sum(axis=1) / r.q
        return 1.0 - n * (y @ c) / (r.y_in @ c)

    def control(self, k, gas="CH3OH"):
        """Degree of rate control of step ``k`` on the net production of ``gas``: d ln|R| / d ln k at a fixed K."""
        r = self.reactors
        dr = np.zeros((len(self.x), 49, 1))
        dr[:, k - 1, 0] = self.net[:, k - 1]
        i = _IX[gas]
        return r.sensitivity(self, dr)[1][:, i, 0] / self.made[:, i]


class Reactors:
    """Well-mixed reactors in steady state, one per condition, all solved together.

    Unknowns per reactor (31): ``ln p`` of 8 gases, ``ln`` of 22 coverages and of the share of free sites.
    Equations: 8 gas balances ``q (y_in - n y) + R = 0``, 22 surface balances, one site balance.

    Parameters
    ----------
    mech : Mechanism
    y_in : array (m, 8)
        Feed mole fractions, order ``GAS``.
    T, P, q : arrays (m,)
        K, bar, and mol of feed per mol of sites and second.
    mole_change : bool
        ``False`` leaves out the change of the number of moles (a defect for the break table).
    """

    # codehealth: allow params -- the conditions of a reactor
    def __init__(self, mech, y_in, T, P, q, mole_change=True):
        self.mech = mech
        self.y_in = np.atleast_2d(np.asarray(y_in, float))
        m = len(self.y_in)
        self.T, self.P, self.q = (np.broadcast_to(np.asarray(v, float), (m,)).copy() for v in (T, P, q))
        self.mole_change = mole_change
        self.newton_iterations, self.restarts, self.rungs = 0, 0, 0
        self._lambda = None

    def subset(self, index):
        """The reactors ``index`` only."""
        return Reactors(self.mech, self.y_in[index], self.T[index], self.P[index], self.q[index], self.mole_change)

    def _rates(self, x, lnk):
        me = self.mech
        return np.exp(lnk[0] + x @ me.order_f.T), np.exp(lnk[1] + x @ me.order_r.T)

    def _equations(self, x, lnk, q, scale=None):
        """Residual, Jacobian (rows scaled by their gross rates) and the scale."""
        me = self.mech
        f, r = self._rates(x, lnk)
        d_rate = f[:, :, None] * me.order_f - r[:, :, None] * me.order_r          # d r_k / d ln x_j
        net = f - r
        y = np.exp(x[:, :NG]) / self.P[:, None]
        made = net @ me.gas_nu.T
        d_made = np.matmul(me.gas_nu, d_rate)
        n = 1.0 + made.sum(axis=1) / q * self.mole_change
        g, J = np.zeros_like(x), np.zeros(x.shape + (NX,))
        g[:, :NG] = q[:, None] * (self.y_in - n[:, None] * y) + made
        J[:, :NG] = d_made - y[:, :, None] * d_made.sum(axis=1)[:, None, :] * self.mole_change
        i = np.arange(NG)
        J[:, i, i] -= (q * n)[:, None] * y
        nu_s = me.nu[:, NG:-1].T
        g[:, NG:-1] = net @ nu_s.T
        J[:, NG:-1] = np.matmul(nu_s, d_rate)
        theta = np.exp(x[:, NG:])
        g[:, -1] = theta.sum(axis=1) - 1.0
        J[:, -1, NG:] = theta
        if scale is None:
            scale = np.ones_like(x)
            scale[:, :NG] = q[:, None] * (self.y_in + np.abs(n)[:, None] * y) + (f + r) @ np.abs(me.gas_nu).T
            scale[:, NG:-1] = (f + r) @ np.abs(nu_s).T
        return g / scale, J / scale[:, :, None], scale

    def _element_potentials(self):
        """Gas equilibrium at the feed's C, H and O: the three element potentials of every reactor."""
        if self._lambda is not None:
            return self._lambda
        a = self.mech.atoms[:NG]
        H, S = self.mech.enthalpy_entropy(self.T)
        mu = (H * 1000.0 / (R * self.T[:, None]) - S / R)[:, :NG]
        i_h2, i_co, i_co2 = (_IX[s] for s in ("H2", "CO", "CO2"))
        # lambda = B (ln p + mu) of the basis H2, CO, CO2 in the order C, H, O
        B = np.array([[0.0, 2.0, -1.0], [0.5, 0.0, 0.0], [0.0, -1.0, 1.0]])
        dlnp = a @ B                                                 # (8, 3)
        basis = [i_h2, i_co, i_co2]
        lnp0 = mu[:, basis] @ dlnp.T - mu                            # ln p of all gases at ln p = 0 of the basis
        b = self.y_in @ a

        def fun(v):
            y = np.exp(lnp0 + v[:, :3] @ dlnp.T) / self.P[:, None]
            n = np.exp(v[:, 3])[:, None]
            g = np.concatenate([n * (y @ a) / b - 1.0, y.sum(axis=1, keepdims=True) - 1.0], axis=1)
            J = np.zeros((len(v), 4, 4))
            J[:, :3, :3] = np.einsum("mg,ge,gj->mej", y, a, dlnp) * (n / b)[:, :, None]
            J[:, :3, 3] = n * (y @ a) / b
            J[:, 3, :3] = y @ dlnp
            return g, J

        v0 = np.log(np.maximum(self.y_in[:, basis], 0.02) * self.P[:, None])
        v, _ = _block_newton(fun, np.column_stack([v0, np.zeros(len(v0))]), "gas equilibrium", damping="monotone")
        self._lambda = (v[:, :3] + mu[:, basis]) @ B.T
        return self._lambda

    def equilibrium(self, en):
        """Gas and surface in chemical equilibrium at the feed's C, H and O (the state at zero flow)."""
        H, S = self.mech.enthalpy_entropy(self.T, en.binding)
        mu = H * 1000.0 / (R * self.T[:, None]) - S / R
        w = self._element_potentials() @ self.mech.atoms[:-1].T - mu
        x = np.zeros((len(self.T), NX))
        x[:, :-1] = w
        top = np.maximum(w[:, NG:].max(axis=1), 0.0)
        x[:, -1] = -top - np.log(np.exp(-top) + np.exp(w[:, NG:] - top[:, None]).sum(axis=1))
        x[:, NG:-1] += x[:, -1:]
        return x

    def _newton(self, x, lnk, q, what):
        x, nit = _block_newton(lambda v: self._equations(v, lnk, q)[:2], x, what)
        self.newton_iterations += nit
        return x

    def _first_rung(self, x0, lnk, s):
        """Solution at ``s`` times the flow from equilibrium, with ``s`` raised tenfold until Newton converges."""
        while True:
            try:
                return self._newton(x0, lnk, self.q * s, f"first rung, flow x {s:.1e}"), s
            except RuntimeError:
                self.restarts += 1
                s *= 10.0
                if s > 1.0:
                    raise

    def solve(self, en, start=None, factor=3.0, begin=1e-6):
        """Steady states for the energies ``en``.

        Parameters
        ----------
        start : Solution or array, optional
            A nearby solution to start from (one Newton call). Without it the solve starts from chemical equilibrium
            and raises the flow from ``begin`` times its value by ``factor`` per rung. A rung that fails is tried again
            with the root of ``factor`` (the first one with a ten times higher flow) and counted in ``restarts``.

        Returns
        -------
        Solution
        """
        lnk = self.mech.log_constants(self.T, en)
        if start is not None:
            x = self._newton(np.array(getattr(start, "x", start)), lnk, self.q, "warm start")
        else:
            x, s = self._first_rung(self.equilibrium(en), lnk, begin)
            f = factor
            while s < 1.0:
                s_new = min(1.0, s * f)
                try:
                    x = self._newton(x, lnk, self.q * s_new, f"flow x {s_new:.1e}")
                    s = s_new
                    self.rungs += 1
                except RuntimeError:
                    self.restarts += 1
                    f = np.sqrt(f)
                    if f < 1.05:
                        raise
        fwd, rev = self._rates(x, lnk)
        return Solution(self, x, fwd, rev, (fwd - rev) @ self.mech.gas_nu.T, lnk)

    def path(self, en0, sol0, en1, steps=4):
        """Steady states for ``en1`` along the straight line of energies from ``en0`` with its solution ``sol0``."""
        x = sol0
        for w in np.linspace(0.0, 1.0, steps + 1)[1:]:
            mid = replace(en1, binding=en0.binding + w * (en1.binding - en0.binding),
                          barrier=en0.barrier + w * (en1.barrier - en0.barrier))
            x = self.solve(mid, start=x)
        return x

    def sensitivity(self, sol, d_net):
        """Change of the state and of the gas production for a change of the net rates at a fixed state.

        Parameters
        ----------
        d_net : array (m, 49, p)
            Derivative of the 49 net rates with respect to ``p`` parameters at fixed pressures and coverages.

        Returns
        -------
        dx : array (m, 31, p)
        d_made : array (m, 8, p)
        d_all : array (m, 49, p)
            Total derivative of the net rates.
        """
        me = self.mech
        _, J, scale = self._equations(sol.x, sol.lnk, self.q)
        y = np.exp(sol.x[:, :NG]) / self.P[:, None]
        made = np.matmul(me.gas_nu, d_net)
        rhs = np.zeros((len(sol.x), NX, d_net.shape[2]))
        rhs[:, :NG] = made - y[:, :, None] * made.sum(axis=1)[:, None, :] * self.mole_change
        rhs[:, NG:-1] = np.matmul(me.nu[:, NG:-1].T, d_net)
        dx = -np.linalg.solve(J, rhs / scale[:, :, None])
        d_rate = sol.forward[:, :, None] * me.order_f - sol.reverse[:, :, None] * me.order_r
        d_all = d_net + np.matmul(d_rate, dx)
        return dx, np.matmul(me.gas_nu, d_all), d_all


# ---------------------------------------------------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------------------------------------------------

def reactor_flow(phi):
    """Mol of feed per mol of sites and second from a flow ``phi`` in m3/(s kg) at 25 C and 1.013 bar."""
    return np.asarray(phi, float) * 1.013e5 / (R * T0) / SITES


def feed(**fractions):
    """Feed mole fractions in the order ``GAS``: ``feed(CO=0.1, CO2=0.1, H2=0.8)``."""
    unknown = set(fractions) - set(GAS)
    if unknown:
        raise ValueError(f"unknown gas {sorted(unknown)}")
    return np.array([fractions.get(s, 0.0) for s in _G], float)


ATM = 1.01325                                                        # bar
Q_RUNS = (0.04, 0.9)                                                 # flow of the 108 conditions, mol feed/(mol sites s), rounded outwards
INDUSTRIAL = dict(y_in=feed(CO=0.1, CO2=0.1, H2=0.8), T=528.0, P=75 * ATM, q=5.0)              # 2017 p. 25852
TEST = dict(y_in=feed(CO=0.053, CO2=0.047, H2=0.90), T=499.3, P=29.9 * ATM, q=0.19)            # 2011 p. 375, q CHOSEN


def stack(*conditions):
    """Join condition dictionaries (one or many reactors each) into the arguments of `Reactors`."""
    ys = [np.atleast_2d(c["y_in"]) for c in conditions]
    out = {"y_in": np.concatenate(ys)}
    for k in ("T", "P", "q"):
        out[k] = np.concatenate([np.broadcast_to(np.asarray(c[k], float), (len(y),)) for c, y in zip(conditions, ys)])
    return out


def graaf_conditions(table5, flows=(1e-3, 6e-3)):
    """The 90 CHOSEN conditions: feeds 1 to 5 of Table 5 of Graaf et al. (1988), 3 pressures, 3 temperatures, 2 flows.

    ``table5`` is ``graaf-1988-table5.csv`` of page C2.4.
    """
    rows = [(feed(CO=float(row.y_CO), CO2=row.y_CO2, H2=row.y_H2), float(t), float(p), f)
            for row in table5[table5.feed <= 5].itertuples()
            for p, t, f in product(row.p_bar.split(","), row.T_K.split(","), flows)]
    y, T, P, phi = zip(*rows)
    return dict(y_in=np.array(y), T=np.array(T), P=np.array(P), q=reactor_flow(phi))


def feed6_conditions(table5, runs):
    """Conditions of the 18 runs with feed 6 (no CO); ``runs`` is ``graaf-1988-fig4-feed6.csv`` of page C2.21."""
    row = table5[table5.feed == 6].iloc[0]
    return dict(y_in=np.tile(feed(CO=float(row.y_CO), CO2=row.y_CO2, H2=row.y_H2), (len(runs), 1)),
                T=np.full(len(runs), float(row.T_K)), P=runs.p_bar.to_numpy(float),
                q=reactor_flow(runs["flow_1e-3_m3_per_s_kg"].to_numpy(float) * 1e-3))


# ---------------------------------------------------------------------------------------------------------------------
# Graaf's rate law in the same reactor
# ---------------------------------------------------------------------------------------------------------------------

_LAW_SPECIES = ("CO", "CO2", "H2", "CH3OH", "H2O")
_LAW_NU = np.array([[-1, 1, 0], [0, -1, -1], [-2, -1, -3], [1, 0, 1], [0, 1, 1]], float)       # reactions A, B, C


def graaf_rates(printed, cond):
    """Methanol and water made by the rate law of Graaf et al. (1988), 1/s per site, in the same reactors.

    Parameters
    ----------
    printed : pandas.DataFrame
        ``graaf-1988-printed.csv`` of page C2.4 (Eqs. 46 to 51).
    cond : dict
        ``y_in, T, P, q``.

    Returns
    -------
    methanol, water : arrays (m,)
    """
    v = {r.item: float(r.printed) for r in printed.itertuples() if str(r.pm_printed) != "nan"}
    T, P, q = cond["T"], cond["P"], cond["q"]
    c = [v[a] * np.exp(v[e] / (8.314 * T)) for a, e in (
        ("A_kps_A3", "E_kps_A3"), ("A_kps_B2", "E_kps_B2"), ("A_kps_C3", "E_kps_C3"), ("A_K_CO", "dH_K_CO"),
        ("A_K_CO2", "dH_K_CO2"), ("A_K_H2O_over_sqrtK_H2", "dH_K_H2O_over_sqrtK_H2"))]
    k3 = 10.0 ** (3066.0 / T - 10.592)                               # bar^-2, correlation quoted on page C2.4
    k2 = 10.0 ** (-2073.0 / T + 2.029)
    y_in = cond["y_in"][:, [_IX[s] for s in _LAW_SPECIES]]

    def reactions(y):
        co, co2, h2, m, w = (y[:, i] * P for i in range(5))
        s = np.sqrt(h2)
        den = (1.0 + c[3] * co + c[4] * co2) * (s + c[5] * w) * SITES
        return np.stack([c[0] * c[3] * (co * h2 * s - m * k2 / (s * k3)) / den,
                         c[1] * c[4] * (co2 * h2 - w * co / k2) / den,
                         c[2] * c[4] * (co2 * h2 * s - m * w / (h2 * s * k3)) / den], axis=1)

    def fun(z):                                                      # z: mol reacted per mol of feed
        y = (y_in + z @ _LAW_NU.T) / (1.0 + (z @ _LAW_NU.T).sum(axis=1, keepdims=True))
        return z - reactions(y) / q[:, None]

    jac = NumJac(y_in[:, :3].shape)
    out = newton(lambda z: jac(fun, z), np.full((len(T), 3), 1e-4), tol=1e-12, damping="monotone")
    if not out.success:
        raise RuntimeError(f"rate law: {out.message}")
    made = out.x @ _LAW_NU.T * q[:, None]
    return made[:, 3], made[:, 4]


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------

SSR_PRIMARY = 0.29e-4                                                # (1/s)^2, 2017 p. 25852: 0.29 in (1e-2 1/s)^2
N_RUNS = 75                                                          # runs of the fit of 2017


# codehealth: allow params -- two rates, two references, one switch
def sum_of_squares(methanol, water, ref_methanol, ref_water, logs=False):
    """Sum of squared differences of the two rates, plain or of their logarithms."""
    if logs:
        methanol, water, ref_methanol, ref_water = map(np.log, (methanol, water, ref_methanol, ref_water))
    return float(np.sum((methanol - ref_methanol) ** 2) + np.sum((water - ref_water) ** 2))


def estimated_rise(methanol, water, ref_methanol, ref_water):
    """Estimated rise of the misfit of 2017, as a fraction of the printed sum of squares of its best set.

    The sum of squared differences from the rates of the best set, scaled from the number of conditions to 75 runs and
    divided by the printed 0.29 (1e-2 1/s)^2. It takes the best set as a minimum of the authors' score, so that the
    first-order term vanishes, and the conditions as standing for the 75 runs.
    """
    return sum_of_squares(methanol, water, ref_methanol, ref_water) * N_RUNS / len(methanol) / SSR_PRIMARY


def as_vector(mech, en):
    """The 63 numbers that the authors varied: 41 transition state energies and 22 binding energies, deviations from
    quantum chemistry in kJ/mol. A transition state shift is the barrier deviation plus the shifts of the reactants."""
    return np.concatenate([en.barrier[8:] + mech.order_f[8:, NG:-1] @ en.binding, en.binding])


def from_vector(mech, u):
    """Inverse of `as_vector`."""
    barrier = np.zeros(49)
    barrier[8:] = u[:41] - mech.order_f[8:, NG:-1] @ u[41:]
    return Energies(np.array(u[41:], float), barrier)


def outside_box(vectors, box):
    """Largest distance (kJ/mol) of any entry of ``vectors`` outside ``box = (low, high)``; 0 when all are inside."""
    v = np.atleast_2d(vectors)
    return float(max(np.max(box[0] - v), np.max(v - box[1]), 0.0))


def clusters(vectors, cut):
    """Labels of the clusters with complete linkage; ``cut`` is the distance over the root of the number of entries
    (2017 pp. 25854, 25855: mean difference between two decision variables)."""
    d = pdist(vectors) / np.sqrt(vectors.shape[1])
    return fcluster(linkage(d, "complete"), cut, criterion="distance")


# ---------------------------------------------------------------------------------------------------------------------
# Hold a share and fit the energies again
# ---------------------------------------------------------------------------------------------------------------------

def _d_net(mech, sol, en):
    """Derivative of the 49 net rates with respect to the 63 numbers at a fixed state, (m, 49, 63)."""
    T = sol.reactors.T
    Ea, dH = mech.barriers(T, en)
    nu, reac = mech.nu[:, NG:-1], mech.order_f[:, NG:-1]
    free = Ea > np.maximum(dH, 0.0)                                  # neither floor acts
    at_dH = ~free & (dH > 0.0)
    d_ts = np.zeros((49, 63))
    d_ts[np.arange(8, 49), np.arange(41)] = 1.0
    d_ts[8:, 41:] = -reac[8:]
    d_dH = np.zeros((49, 63))
    d_dH[:, 41:] = nu
    dEa = free[:, :, None] * d_ts + at_dH[:, :, None] * d_dH
    dEa[:, :8] = 0.0
    beta = 1000.0 / (R * T[:, None, None])
    return beta * (-sol.net[:, :, None] * dEa - sol.reverse[:, :, None] * d_dH)


@dataclass
class Refit:
    """Result of `refit`: the energies, the rise (fraction), the route share reached, the evaluations and the path."""

    energies: Energies
    rise: float
    share: float
    evaluations: int
    message: str
    history: list = field(default_factory=list)
    capped: bool = False


# codehealth: allow params -- the search and its limits, each used by a claim
def refit(mech, start, box, runs, held, share, weight=100.0, max_nfev=200, target=None, inset=0.01):
    """Hold the route share at one condition and fit the 63 energies again.

    Least squares on the plain differences of methanol and water from the rates ``target`` (default: those of the set
    ``start``), with the share held by one more residual ``weight (route - share)``, inside ``box``.

    Parameters
    ----------
    start : Energies
        Start of the search.
    box : (low, high)
        Limits of the 63 numbers.
    runs, held : dict
        Conditions of the runs, and the one condition at which the share is held.
    share : float
    target : (methanol, water), optional
        Rates to stay close to, or measured rates.
    inset : float
        The start is moved this fraction of each range away from the ends of ``box``.

    Raises
    ------
    ValueError
        For a share outside -0.5 to 2 (a percentage given in place of a fraction).

    Returns
    -------
    Refit
        One start can stop in a poor valley: its rise is an upper value.
    """
    if not -0.5 <= share <= 2.0:
        raise ValueError(f"share = {share}: give a fraction (0.6 for 60 %), not a percentage")
    cond = Reactors(mech, **stack(runs, held))
    m = len(cond.T) - 1
    state = {"sol": cond.solve(start), "u": as_vector(mech, start)}
    if target is None:
        target = state["sol"].methanol[:m], state["sol"].water[:m]
    w = np.sqrt(N_RUNS / m / SSR_PRIMARY)
    i_m, i_w = _IX["CH3OH"], _IX["H2O"]
    history = []

    def solve(u):
        if not np.array_equal(u, state["u"]):
            try:
                sol = cond.solve(from_vector(mech, u), start=state["sol"])
            except RuntimeError:                                     # too far for one Newton call
                sol = cond.solve(from_vector(mech, u))
            state.update(sol=sol, u=u.copy())
        return state["sol"]

    def residual(u):
        sol = solve(u)
        r = np.concatenate([w * (sol.methanol[:m] - target[0]), w * (sol.water[:m] - target[1]),
                            [weight * (sol.route[m] - share)]])
        history.append((float(sol.route[m]), float(np.sum(r[:-1] ** 2))))
        return r

    def jacobian(u):
        sol = solve(u)
        _, made, every = cond.sensitivity(sol, _d_net(mech, sol, from_vector(mech, u)))
        d_share = (every[m, [k - 1 for k in STEPS_CO2]].sum(axis=0) - sol.route[m] * made[m, i_m]) / sol.methanol[m]
        return np.concatenate([w * made[:m, i_m], w * made[:m, i_w], weight * d_share[None]])

    low, high = np.asarray(box[0], float), np.asarray(box[1], float)
    u0 = np.clip(state["u"], low + inset * (high - low), high - inset * (high - low))
    out = least_squares(residual, u0, jac=jacobian, bounds=(low, high), x_scale="jac", max_nfev=max_nfev, ftol=1e-5,
                        xtol=1e-7, gtol=1e-10)
    sol = solve(out.x)
    return Refit(from_vector(mech, out.x), estimated_rise(sol.methanol[:m], sol.water[:m], *target),
                 float(sol.route[m]), out.nfev, out.message, history, out.status == 0)


def synthetic_runs(methanol, water, seed, misfit):
    """Rates of a set times (1 + a relative error of one size), with a known answer.

    The errors are standard normal numbers scaled so that the sum of squared differences from the given rates equals
    ``misfit`` (1/s)^2. Returns the two arrays of rates and the size of the relative error.
    """
    a, b = np.random.default_rng(seed).standard_normal((2, len(methanol)))
    size = float(np.sqrt(misfit / (np.sum((methanol * a) ** 2) + np.sum((water * b) ** 2))))
    return methanol * (1 + size * a), water * (1 + size * b), size


# ---------------------------------------------------------------------------------------------------------------------
# For reuse
# ---------------------------------------------------------------------------------------------------------------------

# codehealth: allow params -- one operating condition
def shares_at(mech, en, y_in, T, P, q):
    """Rates, the three shares and the coverages of one set of energies at one operating condition.

    Parameters
    ----------
    en : Energies
    y_in : dict
        Feed mole fractions, for example ``{"CO": 0.05, "CO2": 0.05, "H2": 0.9}``; they must add to 1.
    T, P, q : float
        K, bar, mol of feed per mol of sites and second.

    Returns
    -------
    dict
        ``methanol``, ``water`` (1/s), ``route``, ``net_co2``, ``label``, ``coverage`` (dict).

    Raises
    ------
    ValueError
        For a composition that is negative or does not add to 1, a non-positive pressure or flow, a feed without
        hydrogen or without carbon oxides, a feed with neither CO2 nor water, or a temperature outside 483 to 528 K.

    Warns
    -----
    UserWarning
        Outside the conditions of the 108 runs of the page, including their flow ``Q_RUNS``.
    """
    y = feed(**y_in)
    if np.any(y < 0) or not abs(y.sum() - 1.0) <= 1e-6:
        raise ValueError(f"feed mole fractions must be >= 0 and add to 1, not {y.sum():.6g}")
    if y[_IX["H2"]] <= 0 or y[_IX["CO"]] + y[_IX["CO2"]] <= 0:
        raise ValueError("the feed needs hydrogen and CO or CO2")
    if not (np.isfinite(P) and np.isfinite(q) and P > 0 and q > 0):
        raise ValueError("pressure and flow must be positive")
    if not 483.0 <= T <= 528.0:
        raise ValueError(f"T = {T} K is outside 483 to 528 K")
    if y[_IX["CO2"]] + y[_IX["H2O"]] <= 0:
        raise ValueError("the feed has neither CO2 nor water: no oxygen to make them, their pressures would be zero")
    if not (483.5 <= T <= 516.7 and 15.0 <= P <= 50.0 and Q_RUNS[0] <= q <= Q_RUNS[1]):
        warnings.warn(f"outside the conditions of the runs (483.5 to 516.7 K, 15 to 50 bar, {Q_RUNS[0]} to {Q_RUNS[1]} mol "
                      "of feed per mol of sites and second): an extrapolation", stacklevel=2)
    sol = Reactors(mech, y, T, P, q).solve(en)
    return dict(methanol=float(sol.methanol[0]), water=float(sol.water[0]), route=float(sol.route[0]),
                net_co2=float(sol.net_co2[0]), label=float(sol.label[0]),
                coverage={s: float(sol.coverage(s)[0]) for s in _S + [FREE]})


# ---------------------------------------------------------------------------------------------------------------------
# Studies of the page (each takes its defect as an argument, so that the break table runs the same code)
# ---------------------------------------------------------------------------------------------------------------------

def gas_equilibria(mech, T=500.0):
    """``log10 K`` of CO + 2 H2 = CH3OH, CO + H2O = CO2 + H2 and CO2 + 3 H2 = CH3OH + H2O at ``T``, 1 bar reference."""
    H, S = mech.enthalpy_entropy(np.array([T]))
    g = dict(zip(_G, (H * 1000.0 / (R * T) - S / R)[0, :NG]))
    return tuple(-sum(n * g[s] for s, n in reaction.items()) / np.log(10.0) for reaction in (
        {"CH3OH": 1, "CO": -1, "H2": -2}, {"CO2": 1, "H2": 1, "CO": -1, "H2O": -1},
        {"CH3OH": 1, "H2O": 1, "CO2": -1, "H2": -3}))


def published_shifts(shifts, rule="2011"):
    """The published set of 2011 (`grabow-2011-enthalpy-shifts.csv`)."""
    v = shifts.set_index("species").dH_fit_eV
    return Energies(np.array([v.get(s, 0.0) for s in _S]) * EV, None, rule)


# the first run printed on pp. S3 and S4 of the SI of 2017: feed flows (1/s per site), 483.5 K, 15.09992598 bar
PRINTED_FLOWS = feed(CO=0.012193449, CO2=0.048961389, H2=0.126436689)
PRINTED_OUTFLOWS = {"CH3OH": 0.000825403, "H2O": 0.000994235}


def printed_run(mech, en, flow_factor=1.0):
    """Solution at the run whose flows the SI of 2017 prints, and ``ln(model / printed)`` of methanol and water."""
    q = PRINTED_FLOWS.sum()
    s = Reactors(mech, PRINTED_FLOWS / q, 483.5, 15.09992598, q * flow_factor).solve(en)
    return s, np.log(s.methanol[0] / PRINTED_OUTFLOWS["CH3OH"]), np.log(s.water[0] / PRINTED_OUTFLOWS["H2O"])


def printed_primary(mech, en, table):
    """Model against the values that the 2017 article prints for its best set at the industrial condition.

    ``table`` is ``rangarajan-2017-tables-1-2.csv``. Returns ``rows``, a list of (name, model, printed), the root mean
    square of the relative deviations over ``used`` of them, and the list of names used.
    """
    s = Reactors(mech, **INDUSTRIAL).solve(en)
    names = {"HCO2*": "HCOO*", "* (free sites)": FREE}
    rows = []
    for r in table.itertuples():
        if r.quantity.startswith("flux"):
            k = int(r.step_2011)
            rows.append((f"flux R{k}, 1/s", float(s.rate(k)[0]), r.value))
            rows.append((f"rate control R{k}", float(s.control(k)[0]), r.degree_of_rate_control))
        elif r.quantity.startswith("coverage"):
            sp = r.quantity.removeprefix("coverage ")
            sp = names.get(sp, sp)
            rows.append((f"coverage {sp}", float(s.coverage(sp)[0]), r.value))
        else:
            rows.append(("methanol, 1/s", float(s.methanol[0]), r.value))
    used = ["methanol, 1/s", "flux R20, 1/s", "flux R17, 1/s", "flux R26, 1/s", "coverage CO*", "coverage HCOO*",
            "coverage H*", "coverage *"]
    dev = [a / b - 1.0 for n, a, b in rows if n in used]
    if len(dev) != len(used):
        raise ValueError("a printed value is missing")
    return s, rows, float(np.sqrt(np.mean(np.square(dev)))), used


def table6_rms(mech, en, table6):
    """Root mean square difference from the 35 printed degrees of rate control of 2011 (Table 6), and the values."""
    s = Reactors(mech, **TEST).solve(en)
    ours = np.array([[s.control(int(k[1:]), g)[0] for g in ("CH3OH", "H2", "CO", "CO2", "H2O")] for k in table6.step])
    return float(np.sqrt(np.mean((ours - table6.iloc[:, 1:].to_numpy(float)) ** 2))), ours


def rise_limits(shares, rises, limit):
    """Lowest and highest share at which the rise passes ``limit``: straight lines between neighbouring points.

    The points must hold one minimum below the limit and pass the limit once on each side, else a ValueError.
    """
    i = np.argsort(shares)
    s, d = np.asarray(shares, float)[i], np.asarray(rises, float)[i] - limit
    j = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))
    if len(j) != 2 or d[0] < 0 or d[-1] < 0:
        raise ValueError(f"the rise passes {limit} {len(j)} times")
    return tuple(float(s[k] - d[k] * (s[k + 1] - s[k]) / (d[k + 1] - d[k])) for k in j)


# codehealth: allow params -- the tables the check rows need
def check_quantities(mech, shifts, table_s2, profile, printed, table5, mole_change=True):
    """Every quantity of ``check_values.csv`` by the page's own functions, ``{name: value}``.

    ``mole_change=False`` leaves the change of the number of moles out of the reactor (a defect for the break table).
    """
    en11 = published_shifts(shifts)
    out = {}
    T = np.array([499.3])
    Ea, lnkf = mech.barriers(T, en11)[0][0] / EV, mech.log_constants(T, en11)[0][0]
    for k in (10, 14, 20, 23, 25, 30):
        out[f"kf_R{k}_499.3K"], out[f"Ef_eV_R{k}_499.3K"] = np.exp(lnkf[k - 1]), Ea[k - 1]
    T = np.array([528.0])
    out["kf_R25_528K"] = np.exp(mech.log_constants(T, en11)[0][0, 24])
    out["Ef_eV_R25_528K_electronic"] = mech.barriers(T, published_shifts(shifts, "2011-electronic"))[0][0, 24] / EV
    for n, v in zip(("CO", "shift", "CO2"), gas_equilibria(mech)):
        out[f"log10K_{n}_500K"] = v
    # the published set of 2011
    x_co2 = (0.05, 0.50, 0.95)
    fig = [dict(y_in=feed(CO=0.2 * (1 - x), CO2=0.2 * x, H2=0.8), T=528.0, P=75 * ATM, q=4.0) for x in x_co2]
    grid = graaf_conditions(table5)
    pick = {k: v[[8, 53]] for k, v in grid.items()}                  # the two conditions of the check table
    s = Reactors(mech, **stack(TEST, *fig, pick), mole_change=mole_change).solve(en11)
    for sp in ("H*", "CH3O*", "HCOO*", "OH*", "*", "CO*", "HCOOH*", "HCO*", "CH2O*"):
        out[f"TC_theta_{sp}"] = s.coverage(sp)[0]
    out |= {"TC_M": s.methanol[0], "TC_W": s.water[0], "TC_share_CO2": s.route[0]}
    oh = np.array([-s.rate(14)[0], s.rate(10)[0], s.rate(12)[0]])    # the three steps that take up OH*
    out |= {"TC_OH_by_R14": oh[0] / oh.sum(), "TC_OH_by_R10": oh[1] / oh.sum(),
            "TC_shift_over_M": s.rate(10)[0] / s.methanol[0], "TC_CO_by_shift": -s.rate(10)[0] / s.made[0, _IX["CO"]]}
    for g in ("CH3OH", "H2O", "CH2O", "HCOOH"):
        out[f"TC_y_{g}"] = s.fraction(g)[0]
    for k in (20, 30, 25):
        out[f"TC_control_R{k}_on_M"] = s.control(k)[0]
    out["TC_control_R10_on_CO"] = s.control(10, "CO")[0]
    for i, x in enumerate(x_co2, 1):
        n = f"Fig_20_80_x{x:.2f}_"
        out |= {n + "M": s.methanol[i], n + "share": s.route[i], n + "r25f": s.forward[i, 24],
                n + "r20f": s.forward[i, 19], n + "theta_CH3O": s.coverage("CH3O*")[i],
                n + "theta_H": s.coverage("H*")[i]}
    law = graaf_rates(printed, pick)
    for i in (0, 1):
        out |= {f"set_{i}_M": s.methanol[4 + i], f"set_{i}_W": s.water[4 + i], f"law_{i}_M": law[0][i],
                f"law_{i}_W": law[1][i]}
    # the printed sets of 2017 and the stored sets
    cond = Reactors(mech, **stack(INDUSTRIAL, TEST), mole_change=mole_change)

    def put(name, en):
        s = cond.solve(en)
        out.update({name + "_ind_share": s.route[0], name + "_ind_M": s.methanol[0], name + "_ind_W": s.water[0],
                    name + "_TC_share": s.route[1], name + "_ind_r34_over_M": s.rate(34)[0] / s.methanol[0]})
        out.update({f"{name}_ind_theta_{sp}": s.coverage(sp)[0] for sp in _S + [FREE]})
        out.update({f"{name}_ind_r{k}": s.rate(k)[0] for k in (20, 25, 26)})

    for c in (259, 45, 248, 270, 483):
        put(f"S17_{c}", table_s2_energies(mech, table_s2, f"set_{c}"))
    for kind, where, held in (("label", "industrial", 0.45), ("label", "industrial", 0.90), ("route", "industrial", 0.60),
                              ("route", "industrial", 0.90), ("route", "industrial", 1.05), ("route", "test", 0.35),
                              ("route", "test", 0.75)):
        put(f"S17_{kind}_{'ind' if where == 'industrial' else 'TC'}_{held:.2f}",
            stored_energies(stored_row(profile, kind, where, held)))
    s = printed_run(mech, table_s2_energies(mech, table_s2, "set_259"))[0]
    out |= {"S17_259_printed_run_M": s.methanol[0], "S17_259_printed_run_W": s.water[0]}
    return out


def stored_row(profile, kind, where, held):
    """The one row of ``c18-profile-sets.csv`` with this held quantity, condition and value."""
    r = profile[(profile.held_quantity == kind) & (profile.held_condition == where) & (profile.held_value == held)]
    if len(r) != 1:
        raise ValueError(f"{len(r)} stored sets for {kind} {where} {held}")
    return r.iloc[0]
