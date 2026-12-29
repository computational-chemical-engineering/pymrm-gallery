"""CO2, bicarbonate, carbonate and hydroxide at a thin gas-fed cathode (Burdyny and Smith 2019, ESI Eqs. S7 to S12).

Four dissolved species diffuse and react in a catalyst layer filled with liquid (``0 <= x <= layer``, gas at
``x = 0``) and in a layer of still liquid behind it (up to ``layer + delta``, where the bulk electrolyte begins).
The CO2 at ``x = 0`` is in equilibrium with the gas and follows the local ions (Sechenov's equation).

Units everywhere in this module: lengths in m, concentrations in mol/m3 (equal to mM), current densities in
mA/cm2 of geometric area, diffusion coefficients in m2/s, potentials in mV. No plotting and no data loading here.

Contents: `Case` (one set of inputs), `Layer` (pymrm finite volumes), `sweep` (states against current),
`bvp_route` (a second route without pymrm), `saturation_rule` and `layer_loss` (closed forms), `feed_depth`
(the depth that CO2 reaches in a thicker layer), the scores against the drawn curves, and the studies of the page
(`run`), which take defects as arguments for the break table.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import least_squares
from scipy.sparse import diags_array, eye_array, kron
from pymrm import construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

FARADAY = 96485.33212    # C/mol
LN10 = np.log(10.0)
# Diffusion coefficients of CO2, HCO3-, CO3(2-) and OH-, m2/s: Weng et al. (2018), Table 1
DIFF = (1.910e-9, 1.185e-9, 0.923e-9, 5.293e-9)
K1F = 2.23               # CO2 + OH-, m3/(mol s): Weng et al. (2018), Table 1, k3
K2F = 1e5                # HCO3- + OH-, m3/(mol s): Gupta et al. (2006), Table 1, "(assumed)"
K1, K2 = 4.44e4, 4.66    # equilibrium constants, m3/mol: Gupta et al. (2006), Eqs. 3b and 4
C_GAS = 34.2             # CO2 in pure water at 101.3 kPa and 25 C, mol/m3: Gupta et al. (2006), Table 4
EPS = 0.6                # porosity of the catalyst layer: ESI p. 3
# Salting-out coefficients in L/mol, base 10, attributed to Weisenberger and Schumpe (1996).
# TO BE READ IN THAT PAPER BEFORE PUBLICATION: the values below were typed from memory.
SALTING = {"K": 0.0922, "Cl": 0.0318, "HCO3": 0.0967, "CO3": 0.1423, "OH": 0.0839, "CO2": -0.0172}
# A trial set in the van Krevelen form, log10(H/H0) = h I, L/mol: HCO3-, CO3(2-) and CO2 are printed in
# Hoff (2003), p. 204, after Browning and Weiland (1994); K+, Cl- and OH- are typed from memory (Danckwerts) and
# were not read in a source, so the set is not an independent source.
SALTING_HOFF = {"K": 0.074, "Cl": 0.021, "HCO3": 0.073, "CO3": 0.021, "OH": 0.066, "CO2": -0.019}
CHARGE = np.array([0.0, 1.0, 2.0, 1.0])           # number of negative charges
SCALE = np.array([10.0, 100.0, 1000.0, 100.0])    # typical sizes, mol/m3
SALTS = ("KHCO3", "KCl", "KOH")
CURRENTS = (0.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0)


@dataclass(frozen=True)
class Case:
    """One set of inputs. Lengths in m, concentrations in mol/m3.

    Attributes
    ----------
    salt : str
        Bulk electrolyte: "KHCO3", "KCl" (both saturated with CO2) or "KOH" (free of CO2).
    conc : float
        Concentration of the salt in the bulk, mol/m3 (100 is 0.1 M).
    delta, layer : float
        Thickness of the still liquid and of the catalyst layer, m.
    migration : bool
        Add the electric migration of the ions and the charge balance. False is the paper's set of equations.
    solubility : str
        "local": the ions at the gas side set the saturation. "bulk": held at the value of the bulk electrolyte.
    salting : tuple of pairs
        Salting-out coefficients, L/mol; see `SALTING`.
    law : str
        "sechenov" (a sum over the ions) or "krevelen" (a sum over the potassium salts, with their ionic strength).
    salting_factor : float
        Factor on all salting-out coefficients.
    pore : float
        Diffusion coefficients in the catalyst layer over those of the free liquid.
    source : float
        OH- made per electron, and with it the CO2 used, relative to one OH- per electron over the layer.
    fe : float
        Share of the current that makes CO (two electrons each).
    activity : bool
        Let CO2 diffuse and react by its activity instead of its concentration.
    diff, k1f, k2f, k1, k2, c_gas
        Constants in the units of this module; see the module constants.
    n_cat, n_liq : int
        Cells in the catalyst layer (uniform) and in the liquid (growing).
    k_local : bool
        Only with the paper's equations, in KHCO3: K+ in the sum of the solubility from the charge balance instead of
        its bulk value (a competing reading, see the page).
    gas_cell : float
        1.0; a factor on the distance between the gas and the first cell centre, a defect for the break table.
    """

    salt: str = "KHCO3"
    conc: float = 100.0
    delta: float = 200e-6
    layer: float = 100e-9
    migration: bool = True
    solubility: str = "local"
    salting: tuple = tuple(SALTING.items())
    law: str = "sechenov"
    salting_factor: float = 1.0
    pore: float = 1.0
    source: float = 1.0
    fe: float = 0.9
    activity: bool = False
    diff: tuple = DIFF
    k1f: float = K1F
    k2f: float = K2F
    k1: float = K1
    k2: float = K2
    c_gas: float = C_GAS
    n_cat: int = 12
    n_liq: int = 120
    gas_cell: float = 1.0
    k_local: bool = False

    def __post_init__(self):
        if self.salt not in SALTS:
            raise ValueError(f"salt must be one of {SALTS}, not {self.salt!r}")
        if self.solubility not in ("local", "bulk") or self.law not in ("sechenov", "krevelen"):
            raise ValueError("solubility is 'local' or 'bulk'; law is 'sechenov' or 'krevelen'")
        if not 10.0 <= self.conc <= 5000.0:
            raise ValueError(f"conc = {self.conc:g} mol/m3 is outside 10 to 5000: give mol/m3, not mol/L")
        if self.k_local and (self.migration or self.salt != "KHCO3"):
            raise ValueError("k_local is for the paper's equations (migration=False) in KHCO3")
        for name in ("delta", "layer"):
            if not 0.0 < getattr(self, name) <= 5e-3:
                raise ValueError(f"{name} = {getattr(self, name):g} m is outside 0 to 5e-3: give metres, not um")
        if not 0.0 < self.fe <= 1.0:
            raise ValueError("fe is a share, above 0 and at most 1")
        if not 0.0 < self.pore <= 1.0:
            raise ValueError("pore is a share of the diffusion coefficients, above 0 and at most 1")


def check_current(current):
    """Raise unless `current` (mA/cm2) is a finite number that is not negative."""
    if not (np.isfinite(current) and current >= 0):
        raise ValueError(f"current = {current} mA/cm2: give the size of the cathodic current, not negative")


def weights(case):
    """Weights of K+, Cl-, HCO3-, CO3(2-) and OH- in ``log10(c_gas/c_sat)``, m3/mol."""
    h = dict(case.salting)
    if case.law == "sechenov":
        w = [h[i] + h["CO2"] for i in ("K", "Cl", "HCO3", "CO3", "OH")]
    else:      # each potassium salt with its own ionic strength: 1 per KX, 3 per K2CO3
        w = [0.0] + [n * (h["K"] + h[i] + h["CO2"]) for i, n in (("Cl", 1), ("HCO3", 1), ("CO3", 3), ("OH", 1))]
    return case.salting_factor * np.array(w) / 1e3


def bulk_state(case):
    """Bulk electrolyte: dict of K, Cl and the array (CO2, HCO3-, CO3(2-), OH-), mol/m3.

    KHCO3 and KCl are saturated with CO2; the salt takes its nominal ions in the solubility. In KCl the few
    H+ are left out of the charge balance; KOH holds no CO2 and no carbonate.
    """
    m, w = case.conc, weights(case)
    if case.salt == "KOH":
        return {"K": m, "Cl": 0.0, "c": np.array([0.0, 0.0, 0.0, m])}
    if case.salt == "KCl":
        co2 = case.c_gas * 10 ** -((w[0] + w[1]) * m)
        b = np.sqrt(case.k1 * co2 * 1e-8)            # HCO3- = H+, with H+ OH- = 1e-8 (mol/m3)^2
        oh = 1e-8 / b
        return {"K": m, "Cl": m - b - oh, "c": np.array([co2, b, 0.0, oh])}
    co2 = case.c_gas * 10 ** -((w[0] + w[2]) * m)
    # K+ = HCO3- + 2 CO3(2-) + OH-, HCO3- = p OH-, CO3(2-) = p k2 OH-^2
    p = case.k1 * co2
    oh = 2 * m / ((1 + p) + np.sqrt((1 + p) ** 2 + 8 * p * case.k2 * m))
    return {"K": m, "Cl": 0.0, "c": np.array([co2, p * oh, case.k2 * p * oh * oh, oh])}


def mesh_faces(case):
    """Faces: uniform cells in the catalyst layer, then cells that grow geometrically towards the bulk."""
    h0 = case.layer / case.n_cat
    if h0 * case.n_liq >= case.delta:
        liquid = np.linspace(0, case.delta, case.n_liq + 1)[1:]
    else:
        def excess(g):                               # g = ln(growth factor)
            return np.log(h0 * np.expm1(case.n_liq * g) / np.expm1(g) / case.delta)
        # the last cell alone exceeds delta at the upper end, so the root lies below it
        top = np.log(case.delta / h0) / (case.n_liq - 1)
        g = find_roots(excess, 1e-8, top, n_scan=40)["roots"]
        if len(g) != 1:
            raise RuntimeError("mesh growth not found")
        liquid = h0 * np.expm1(np.arange(1, case.n_liq + 1) * g[0]) / np.expm1(g[0])
        liquid[-1] = case.delta
    return np.concatenate([np.linspace(0, case.layer, case.n_cat + 1), case.layer + liquid])


class Layer:
    """Finite volumes for the four species, in the catalyst layer and the liquid behind it.

    The unknowns have shape ``(n, 4)``, species last, divided by `SCALE`. With `Case.activity` the first field is
    the activity of CO2, expressed as the concentration in pure water with the same activity. The operators are
    assembled once; the gas-side CO2 depends on the state and enters through ``shapes_d``.

    Parameters
    ----------
    case : Case
        Inputs, SI lengths and mol/m3.
    """

    def __init__(self, case):
        self.case = case
        self.w = weights(case)
        self.bulk = bulk_state(case)
        self.x_f = mesh_faces(case)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.dx = np.diff(self.x_f)
        self.n = len(self.x_c)
        self.shape = (self.n, 4)
        self.halved = 0
        self.ksp = self.bulk["K"] * self.bulk["Cl"]                 # K+ Cl- is constant without flux of either
        # x = 0, gas: CO2 = c_sat (value), d(ion)/dx = 0 (no flux). x = layer + delta: bulk values.
        one = np.ones((1, 4))
        bc = ({"a": np.array([[0.0, 1.0, 1.0, 1.0]]), "b": np.array([[1.0, 0.0, 0.0, 0.0]]), "d": one},
              {"a": 0.0, "b": 1.0, "d": one})
        self.grad, self.grad_gas, self.grad_bulk = construct_grad(
            self.shape, self.x_f, self.x_c, bc, shapes_d=((1, 4), (1, 4)))
        if case.gas_cell != 1.0:                                   # defect: wrong distance at the gas side
            f = np.ones((self.n + 1, 4))
            f[0] = 1 / case.gas_cell
            cut = diags_array(f.ravel(), format="csc")
            self.grad, self.grad_gas = cut @ self.grad, cut @ self.grad_gas
        self.div = construct_div(self.shape, self.x_f, nu=0)       # Cartesian
        self.d_face = np.outer(self._pore_faces(), case.diff)
        w = (self.x_f[1:-1] - self.x_c[:-1]) / np.diff(self.x_c)
        left, right = np.append(1 - w, 0.0), np.append(1.0, w)     # face i from cells i - 1 and i
        self.to_face = kron(diags_array([left, right], offsets=(-1, 0), shape=(self.n + 1, self.n)),
                            eye_array(4), format="csc")
        self.scale_col = diags_array(np.tile(SCALE, self.n), format="csc")
        self.scale_row = diags_array(np.tile(1 / SCALE, self.n), format="csc")
        self.at_bulk = self.bulk["c"].copy()
        if case.activity:
            ions = np.array([self.bulk["K"], self.bulk["Cl"], *self.bulk["c"][1:]])
            self.at_bulk[0] *= 10 ** (self.w @ ions)

    def _pore_faces(self):
        """Factor on D at the faces: `Case.pore` in the catalyst layer, the two half cells in series at its end."""
        p, k = self.case.pore, self.case.n_cat
        f = np.where(np.arange(self.n + 1) < k, p, 1.0)
        f[k] = (self.dx[k - 1] + self.dx[k]) / (self.dx[k - 1] / p + self.dx[k])
        return f

    def cation(self, charge):
        """K+, Cl- and their sum for the negative charge `charge` of the carbon species and OH-, mol/m3."""
        if not self.case.migration:
            return self.bulk["K"] + 0 * charge, self.bulk["Cl"] + 0 * charge, np.inf + 0 * charge
        r = np.sqrt(charge**2 + 4 * self.ksp)
        k = 0.5 * (charge + r)
        return k, self.ksp / k, r

    def salting(self, c):
        """``S = log10(c_gas/c_sat)`` for rows of concentrations, and its derivatives to the four species."""
        q = c[:, 1:] @ CHARGE[1:]
        if self.case.k_local:           # K+ = negative charge of the carbon species and OH-, in the sum only
            ds = np.zeros_like(c)
            ds[:, 1:] = self.w[2:] + self.w[0] * CHARGE[1:]
            return self.w[0] * q + c[:, 1:] @ self.w[2:], ds
        k, cl, r = self.cation(q)
        s = self.w[0] * k + self.w[1] * cl + c[:, 1:] @ self.w[2:]
        ds = np.zeros_like(c)
        ds[:, 1:] = self.w[2:] + ((self.w[0] * k - self.w[1] * cl) / r)[:, None] * CHARGE[1:]
        return s, ds

    def gas_side(self, c):
        """Value of the first field at the gas side and its derivatives to the first cell."""
        if self.case.activity:
            return self.case.c_gas, np.zeros(4)
        if self.case.solubility == "bulk":
            w, b = self.w, self.bulk
            i = {"KHCO3": 2, "KCl": 1, "KOH": 4}[self.case.salt]
            return self.case.c_gas * 10 ** -((w[0] + w[i]) * b["K"]), np.zeros(4)
        s, ds = self.salting(c[:1])
        value = self.case.c_gas * 10 ** -s[0]
        return value, -LN10 * value * ds[0]

    def reaction(self, c):
        """Rates of formation, mol/(m3 s), and their exact Jacobian blocks."""
        p = self.case
        co2, b, k, h = c.T
        r1 = p.k1f * (co2 * h - b / p.k1)
        r2 = p.k2f * (b * h - k / p.k2)
        zero = np.zeros_like(h)
        d1 = np.stack([p.k1f * h, zero - p.k1f / p.k1, zero, p.k1f * co2], axis=1)
        d2 = np.stack([zero, p.k2f * h, zero - p.k2f / p.k2, p.k2f * b], axis=1)
        jac = np.stack([-d1, d1 - d2, d2, -d1 - d2], axis=1)
        return (np.stack([-r1, r1 - r2, r2, -r1 - r2], axis=1),
                construct_coefficient_matrix(jac, ((self.n, 4, 1), (self.n, 1, 4))))

    def source(self, current):
        """Uniform sink of CO2 and source of OH- in the catalyst layer, mol/(m3 s)."""
        rate = np.zeros(self.shape)
        made = self.case.source * current * 10 / FARADAY / self.case.layer
        rate[: self.case.n_cat] = [-made * self.case.fe / 2, 0.0, 0.0, made]
        return rate

    def flux(self, c):
        """Fluxes at the faces, mol/(m2 s) towards the bulk, and their Jacobian."""
        gas, d_gas = self.gas_side(c)
        left = np.array([gas, 0.0, 0.0, 0.0])
        g = (self.grad @ c.ravel() + self.grad_gas @ left + self.grad_bulk @ self.at_bulk).reshape(-1, 4)
        first = np.zeros((1, 4, 4))
        first[0, 0] = d_gas
        slope = construct_coefficient_matrix(first, ((1, 4, 1), (1, 1, 4)))
        jg = self.grad + self.grad_gas @ slope @ eye_array(4, 4 * self.n, format="csc")
        shape = (self.n + 1, 4)
        if not (self.case.migration or self.case.activity):
            return -self.d_face * g, construct_coefficient_matrix(-self.d_face, shape) @ jg
        f = (self.to_face @ c.ravel()).reshape(-1, 4)
        f[-1] = self.at_bulk
        inner = np.ones(shape)
        inner[-1] = 0.0                                            # the bulk value does not depend on the cells
        jf = construct_coefficient_matrix(inner, shape) @ self.to_face
        full = ((self.n + 1, 4, 1), (self.n + 1, 1, 4))
        coef, jac = -self.d_face, 0.0
        if self.case.activity:
            s, ds = self.salting(f)
            coef = coef.copy()
            coef[:, 0] *= 10 ** -s
            block = np.zeros((self.n + 1, 4, 4))
            block[:, 0, :] = (-LN10 * coef[:, 0] * g[:, 0])[:, None] * ds
            jac = construct_coefficient_matrix(block, full) @ jf
        flux = coef * g
        jac = jac + construct_coefficient_matrix(coef, shape) @ jg
        if self.case.migration:                                    # -D |z| c K'/K with K'/K = q'/(K + Cl)
            q, dq = f @ CHARGE, g @ CHARGE
            r = self.cation(q)[2]
            pre = -self.d_face * CHARGE
            flux = flux + pre * f * (dq / r)[:, None]
            jac = jac + construct_coefficient_matrix(pre * (dq / r)[:, None], shape) @ jf
            jac = jac + construct_coefficient_matrix((pre * f / r[:, None])[:, :, None] * CHARGE, full) @ jg
            jac = jac - construct_coefficient_matrix(
                (pre * f * (dq * q / r**3)[:, None])[:, :, None] * CHARGE, full) @ jf
        return flux, jac

    def residual(self, u, current):
        """Steady balances ``div(N) - rates = 0`` over `SCALE`, with the exact Jacobian."""
        c = u * SCALE
        flux, jac = self.flux(c)
        rate, jac_r = self.reaction(c)
        res = (self.div @ flux.ravel()).reshape(self.shape) - rate - self.source(current)
        return res / SCALE, self.scale_row @ (self.div @ jac - jac_r) @ self.scale_col

    def solve(self, u, current, tol=1e-9):
        """One Newton solve from `u`; returns the state and whether it converged."""
        low = np.tile([-np.inf, 0.0, 0.0, 0.0], (self.n, 1))
        sol = newton(self.residual, u, args=(current,), tol=tol, maxfev=40, bounds=(low, np.inf), stagnation=True)
        return sol.x, bool(sol.success)

    def march(self, currents, u=None, start=0.0):
        """States at increasing `currents` by continuation; a step that fails is halved and counted."""
        if u is None:
            u, ok = self.solve(np.tile(self.at_bulk / SCALE, (self.n, 1)), 0.0)
            if not ok:
                raise RuntimeError(f"no state at zero current for {self.case}")
            start = 0.0
        out = []
        for target in currents:
            step = target - start
            while start < target:
                goal = min(start + step, target)
                new, ok = self.solve(u, goal)
                if ok:
                    u, start = new, goal
                    continue
                step /= 2
                self.halved += 1
                if step < 1e-3:
                    raise RuntimeError(f"no steady state found near {goal:g} mA/cm2 for {self.case}")
            out.append(self.describe(u, target))
        return out

    def describe(self, u, current):
        """Results at one current: dict of means over the catalyst layer and values at its ends.

        ``sat`` is the CO2 at the gas side, ``co2`` the mean and ``end`` the value at the far end of the catalyst
        layer (mM), ``loss`` the relative loss of activity ``1 - co2/sat``, ``uptake`` the CO2 that dissolves
        (mA/cm2 of two electrons each), ``balance`` the alkalinity that leaves into the bulk over that of the
        current, minus 1.
        """
        c = u * SCALE
        n = self.case.n_cat
        if self.case.activity:
            sat = self.case.c_gas * 10 ** -self.salting(c[:1])[0][0]
            share = c[:n, 0].mean() / self.case.c_gas
            c[:, 0] *= 10 ** -self.salting(c)[0]
        else:
            sat = self.gas_side(c)[0]
            share = c[:n, 0].mean() / sat
        flux = self.flux(u * SCALE)[0]
        mean = c[:n].mean(axis=0)
        p = np.array([self.case.pore / self.dx[n - 1], 1 / self.dx[n]])
        k, cl, _ = self.cation(c[:n] @ CHARGE)
        made = current * 10 / FARADAY
        return {"current": current, "sat": sat, "co2": mean[0], "end": p @ c[n - 1:n + 1, 0] / p.sum(),
                "activity": share, "loss": 1 - share, "hco3": mean[1], "co3": mean[2], "oh": mean[3],
                "pH": 11 + np.log10(mean[3]), "k": k.mean(), "cl": cl.mean(),
                "uptake": flux[0, 0] * 2 * FARADAY / 10,
                "balance": (flux[-1] @ CHARGE - flux[0] @ CHARGE) / made - 1 if made else 0.0,
                "u": u}

    def profile(self, u):
        """Cell centres (m) and concentrations (mol/m3) of a state."""
        return self.x_c, u * SCALE


HALVED = {"solves": 0, "halved": 0}


@lru_cache(maxsize=4096)
def sweep(case, currents=CURRENTS):
    """States of `case` at the increasing `currents` (mA/cm2) as a tuple of dicts (`Layer.describe`)."""
    for j in currents:
        check_current(j)
    layer = Layer(case)
    out = tuple(layer.march(currents))
    HALVED["solves"] += len(currents)
    HALVED["halved"] += layer.halved
    return out


def state(case, current=200.0):
    """State of `case` at one `current` (mA/cm2), by continuation from zero."""
    check_current(current)
    steps = tuple(j for j in CURRENTS if j < current) + (current,)
    out = sweep(case, steps)[-1]
    if out["end"] < 0:
        raise ValueError("CO2 falls below zero at the far end of the catalyst layer: this layer cannot carry an "
                         "evenly spread current of that size; see feed_depth")
    return out


def fall(case, current=200.0):
    """Fall of the mean CO2 from zero to `current` (mA/cm2), mM, and the share of it that lost solubility takes."""
    zero, here = state(case, 0.0), state(case, current)
    total = zero["co2"] - here["co2"]
    return total, (zero["sat"] - here["sat"]) / total


# ---------------------------------------------------------------- closed forms


def rule_constant(migration=True, case=None):
    """``Lambda`` in A/m of `saturation_rule` (times 1e5 for (mA/cm2) um)."""
    case = Case() if case is None else case
    w, d = weights(case), case.diff[2]
    if migration:       # K2CO3 with potassium at rest: carbonate flux 3 D c'
        return 6 * FARADAY * d / (LN10 * (w[3] + 2 * w[0]))
    return 2 * FARADAY * d / (LN10 * w[3])


def saturation_rule(case, current):
    """CO2 at the gas side, mM, when all OH- leaves as carbonate: ``c_sat(0) exp(-j delta/Lambda)``.

    `current` in mA/cm2. For KHCO3 and KCl only; raises for KOH, whose liquid holds carbonate at zero current.
    Tested at 1 atm of CO2; it is too low for a poorer gas.
    """
    check_current(current)
    if case.salt == "KOH":
        raise ValueError("the rule does not hold in KOH: solve the layer (sweep) instead")
    return bulk_state(case)["c"][0] * np.exp(-current * 10 * case.delta / rule_constant(case.migration, case))


def layer_loss(case, current, uptake=None):
    """Fall of CO2 from the gas side to its mean in the catalyst layer, mM, from the balances alone.

    ``layer/D (N/3 + Nc/2)``: N the CO2 reduced, Nc the CO2 passed on as carbonate. `uptake` in mA/cm2 of two
    electrons each; the default takes the largest Nc, half a CO2 per OH-. `current` in mA/cm2. The CO2 that reacts
    inside the layer is left out, so the layer must be thin against the reaction depth of CO2. In KOH the bulk
    brings more OH- than the current makes, so `uptake` must be given there.
    """
    check_current(current)
    if case.salt == "KOH" and uptake is None:
        raise ValueError("give the uptake of CO2 in KOH (sweep): the bulk brings OH- as well")
    n = current * 10 * case.fe / 2 / FARADAY
    nc = current * 10 / 2 / FARADAY if uptake is None else uptake * 10 / 2 / FARADAY - n
    return case.layer / case.diff[0] / case.pore * (n / 3 + nc / 2)


# ---------------------------------------------------------------- second route


def bvp_route(case, current, tol=1e-7):
    """The same layer by ``scipy.integrate.solve_bvp``, without pymrm: dict with sat, co2, end, pH, loss, uptake.

    HCO3- and CO3(2-) are at equilibrium with OH-, and the fluxes of negative charge and of carbon are known from
    the balances, so four first-order equations remain (CO2, its flux, OH-, negative charge q) with the CO2 uptake
    as unknown constant. `current` in mA/cm2. No `activity`, no `gas_cell`. Meant for KHCO3: with KCl or KOH in the
    bulk ``solve_bvp`` can run out of mesh nodes, and the function then raises.
    """
    check_current(current)
    d, cb, w = np.array(case.diff), bulk_state(case), weights(case)
    ksp, q_b = cb["K"] * cb["Cl"], cb["c"] @ CHARGE
    held = Layer(replace(case, n_cat=2, n_liq=4)).gas_side(np.zeros((1, 4)))[0] if case.solubility == "bulk" else None
    size = np.array([10.0, 1e-3, max(cb["c"][3], 30.0), max(q_b, 100.0)])

    def ions(h, q):
        den = 1 + 2 * case.k2 * h
        b = (q - h) / den
        return b, case.k2 * b * h, (-1 - 2 * case.k2 * b) / den, 1 / den

    def slopes(y, length, inside, n_q, n_c):
        c, nc, h, q = y * size[:, None]
        b, k, b_h, b_q = ions(h, q)
        k_h, k_q = case.k2 * (b + h * b_h), case.k2 * h * b_q
        m = 1 / np.sqrt(q**2 + 4 * ksp) if case.migration else 0.0
        f = case.pore if inside else 1.0
        # N_q = -(D_b b' + 2 D_k k' + D_h h') - (D_b b + 4 D_k k + D_h h) q'/r; carbon: N_c - N_CO2 likewise
        a11 = d[1] * b_h + 2 * d[2] * k_h + d[3]
        a12 = d[1] * b_q + 2 * d[2] * k_q + m * (d[1] * b + 4 * d[2] * k + d[3] * h)
        a21 = d[1] * b_h + d[2] * k_h
        a22 = d[1] * b_q + d[2] * k_q + m * (d[1] * b + 2 * d[2] * k)
        r1, r2 = -n_q / f, -(n_c - nc) / f
        det = a11 * a22 - a12 * a21
        rate = case.k1f * (c * h - b / case.k1)
        sink = (made * case.fe / 2 / case.layer) if inside else 0.0
        dy = np.array([-nc / d[0] / f, -sink - rate, (r1 * a22 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det])
        return dy * length / size[:, None]

    def saturation(y):
        h, q = y[2] * size[2], y[3] * size[3]
        b, k, *_ = ions(h, q)
        pot = 0.5 * (q + np.sqrt(q**2 + 4 * ksp)) if case.migration else cb["K"]
        cl = ksp / pot if case.migration else cb["Cl"]
        return case.c_gas * 10 ** -(w @ np.array([pot, cl, b, k, h])) if held is None else held

    grow = 6.0
    t = np.linspace(0, 1, 401)
    end = np.array([cb["c"][0], 0.0, cb["c"][3], q_b]) / size
    y, p = np.tile(np.r_[end, end], (t.size, 1)).T, np.array([0.01])
    y[0] += (case.c_gas / 3 / size[0]) * (case.salt == "KOH")
    y[4] += (case.c_gas / 3 / size[0]) * (1 - t) * (case.salt == "KOH")
    steps = [j for j in (0.01, 0.1, 0.5, 2, 6, 12, 20, 30, 40, 50, 60, 75, 90, 105, 120, 140, 160, 180, 200, 230, 260) if j < current] + [current]
    for j in steps:
        made = case.source * j * 10 / FARADAY
        use = made * case.fe / 2

        def fun(s, y, p):
            up = p[0] * size[1]
            stretch = case.delta * (0.3 + 0.7 * grow * np.exp(grow * s) / np.expm1(grow))
            return np.vstack([slopes(y[:4], case.layer, True, made * s, up - use * s),
                              slopes(y[4:], stretch, False, made + 0 * s, up - use + 0 * s)])

        def ends(ya, yb, p):
            return np.array([ya[0] - saturation(ya[:4]) / size[0], ya[1] - p[0], *(yb[:4] - ya[4:]),
                             yb[4] - end[0], yb[6] - end[2], yb[7] - end[3]])

        r = solve_bvp(fun, ends, t, y, p=p, tol=tol if j == current else 1e-4, max_nodes=60000)
        if r.status:
            raise RuntimeError(f"second route at {j:g} mA/cm2: {r.message}")
        t, y, p = r.x, r.y, r.p
    node, weight = np.polynomial.legendre.leggauss(6)
    half, mid = np.diff(r.x) / 2, (r.x[1:] + r.x[:-1]) / 2
    points, w8 = (mid[:, None] + half[:, None] * node).ravel(), (half[:, None] * weight).ravel()
    inside = r.sol(points)[:4] * size[:, None]
    sat, co2 = r.sol(0.0)[0] * size[0], w8 @ inside[0]
    return {"sat": sat, "co2": co2, "end": r.sol(1.0)[0] * size[0], "pH": 11 + np.log10(w8 @ inside[2]),
            "loss": 1 - co2 / sat, "uptake": p[0] * size[1] * 2 * FARADAY / 10}


# ---------------------------------------------------------------- depth


def feed_depth(case, current=200.0, far_end=0.02, loss=None, span=(3e-7, 6e-5), n_cat=60):
    """Thickness of a liquid-filled catalyst layer that CO2 can feed, in m.

    A layer of this thickness, with the reaction spread evenly and all other inputs of `case` kept, has at its far
    end `far_end` times the CO2 of the gas side. With `loss` given, the criterion is instead a relative loss
    `loss` of the mean activity. `current` in mA/cm2; `case.layer` is ignored; the layer gets `n_cat` cells.
    The thinnest such layer within `span` (m) is returned; without one the function raises.
    """
    check_current(current)
    if current == 0:
        raise ValueError("no depth at zero current")
    if span[1] > 5e-3:
        raise ValueError("span in metres, not um")
    if not 0 < (far_end if loss is None else loss) < 1:
        raise ValueError("the criterion is a share between 0 and 1")
    kept = {}                                     # ln(thickness): state

    def reach(log_l, halvings=5):
        """State at a thickness, from the nearest one solved, by way of thicknesses in between when needed."""
        layer = Layer(replace(case, layer=float(np.exp(log_l)), n_cat=n_cat))
        if kept:
            near = min(kept, key=lambda x: abs(x - log_l))
            u, ok = layer.solve(kept[near], current)
            if not ok and halvings:
                reach(0.5 * (near + log_l), halvings - 1)
                return reach(log_l, halvings - 1)
            if ok:
                kept[log_l] = u
                return layer.describe(u, current)
        o = layer.march([j for j in CURRENTS if 0 < j < current] + [current])[-1]
        kept[log_l] = o["u"]
        return o

    def gap(log_l):
        o = reach(log_l)
        return o["end"] / o["sat"] - far_end if loss is None else o["loss"] - loss

    # upwards from the thinnest layer to the first change of sign: far beyond the depth the CO2 is negative
    points = np.linspace(*np.log(span), 9)
    first = gap(points[0])
    for low, high in zip(points[:-1], points[1:]):
        if first * gap(high) <= 0:
            break
    else:
        raise RuntimeError(f"no depth found in span = {span} m: at a low current the depth is larger than the default "
                           "span, or the CO2 of the bulk electrolyte keeps the far end above the criterion at every "
                           "thickness")
    r = find_roots(gap, low, high, n_scan=2, xtol=1e-7)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{len(r['roots'])} depths between {np.exp(low):.2g} and {np.exp(high):.2g} m")
    return float(np.exp(r["roots"][0]))


# ---------------------------------------------------------------- the drawn curves

ELECTROLYTES = {"0.1 M KHCO3": ("KHCO3", 100.0), "1 M KHCO3": ("KHCO3", 1000.0),
                "1 M KCl": ("KCl", 1000.0), "1 M KOH": ("KOH", 1000.0)}
PANELS = {50: ("S1", "a", "b"), 100: ("S1", "c", "d"), 200: ("3", "c", "d")}     # liquid layer in um: CO2, pH
PANELS_S1E = {**PANELS, 200: ("S1", "e", "f")}   # Fig. S1e and f, also labelled 200 um, in place of Fig. 3c and d
SCORED = (20.0, 50.0, 100.0, 150.0, 190.0)


def electrolyte(name, **kw):
    """`Case` for a legend entry of the figures; `kw` as in `Case`."""
    salt, conc = ELECTROLYTES[name]
    return Case(salt=salt, conc=conc, **kw)


def curve(data, delta_um, name, quantity="co2_mM", panels=PANELS):
    """Digitised current (mA/cm2) and value of one drawn curve; `data` is ``{"3": table, "S1": table}``."""
    fig, co2, ph = panels[delta_um]
    d = data[fig]
    d = d[(d.panel == (co2 if quantity == "co2_mM" else ph)) & (d.electrolyte == name)]
    return d.current_mA_cm2.to_numpy(float), d.value.to_numpy(float)


def drawn_constants(data, names=("0.1 M KHCO3", "1 M KCl"), least=100.0, label=None, panels=PANELS):
    """``j delta/ln(CO2(0)/CO2)`` in (mA/cm2) um per curve: mean over the points at `least` mA/cm2 and more.

    `label` replaces the thickness of a panel (a defect for the break table).
    """
    out = {}
    for name in names:
        for d in PANELS:
            j, c = curve(data, d, name, panels=panels)
            use = j >= least
            out[name, d] = np.mean(j[use] * (label or {}).get(d, d) / np.log(c[0] / c[use]))
    return out


def drawn_rise(data, name="1 M KHCO3"):
    """Per liquid layer (um): CO2 at zero current, its largest value (mM) and the current of the latter."""
    out = {}
    for d in PANELS:
        j, c = curve(data, d, name)
        i = int(np.argmax(c))
        out[d] = (c[0], c[i], j[i])
    return out


def drawn_start(data, d, name, panels=PANELS):
    """Drawn CO2 (mM) at zero current. Where the curve's start is hidden (it begins above zero current: 1 M KHCO3
    at 50 um) it is the mean of the starts of the other two panels."""
    j, c = curve(data, d, name, panels=panels)
    if j[0] == 0:
        return c[0]
    return float(np.mean([curve(data, e, name, panels=panels)[1][0] for e in PANELS if e != d]))


def ratio_errors(data, names=tuple(ELECTROLYTES), currents=SCORED, quantity="co2_mM", mM=False, panels=PANELS, layers=None, **kw):
    """Model minus figure: CO2 over its value at zero current, or the pH. Dict per (name, um) of arrays.

    Scored at the digitised points among `currents` (mA/cm2), or at all of them with ``currents=None``. The drawn
    CO2 is divided by its start (`drawn_start`). With `mM` the CO2 itself in mM is compared. `panels` names the
    panels read (`PANELS`, or `PANELS_S1E`); `layers` picks some of them, as ``{panel key: liquid layer of the model in um}``.
    `kw` as in `Case`.
    """
    out = {}
    for name in names:
        for d, thick in (layers or {k: k for k in PANELS}).items():
            j, drawn = curve(data, d, name, quantity, panels)
            use = (j > 0) if currents is None else np.isin(j, currents)
            o = sweep(electrolyte(name, delta=thick * 1e-6, **kw), (0.0, *map(float, j[use])))
            if quantity == "co2_mM" and mM:
                out[name, d] = np.array([s["co2"] for s in o[1:]]) - drawn[use]
            elif quantity == "co2_mM":
                out[name, d] = np.array([s["co2"] for s in o[1:]]) / o[0]["co2"] - drawn[use] / drawn_start(data, d, name, panels)
            else:
                out[name, d] = np.array([s["pH"] for s in o[1:]]) - drawn[use]
    return out


def rms(errors, names=None):
    """Root mean square over the curves of `ratio_errors`, all or those of `names`."""
    e = np.concatenate([v for (name, _), v in errors.items() if names is None or name in names])
    return float(np.sqrt(np.mean(e**2)))


RIVAL_BOUNDS = {"layer": (1e-7, 1e-5), "k1f": (0.2, 50.0), "source": (0.6, 1.7), "pore": (0.2, 1.0)}


def refit_constant_solubility(data, starts=((1.5e-6, 0.5, 0.7, 0.5),), max_nfev=5, panels=PANELS, **kw):
    """Best fit of the figures with the solubility held at its bulk value.

    The thickness of the catalyst layer, `k1f`, `source` and `pore` are free within `RIVAL_BOUNDS`; all four
    electrolytes and three panels (`panels`) are fitted (least squares on `ratio_errors`, 8 + 40 cells, from each start).
    Returns the parameters and the rms on the page's grid.
    """
    names = tuple(RIVAL_BOUNDS)
    low, high = np.log(np.array([RIVAL_BOUNDS[n] for n in names]).T)

    def case(v):
        return dict(zip(names, map(float, np.exp(v))), solubility="bulk", migration=False, **kw)

    def misfit(v):
        try:
            return np.concatenate(list(ratio_errors(data, n_cat=8, n_liq=40, panels=panels, **case(v)).values()))
        except RuntimeError:                          # no state: far from any fit
            return np.full(size, 1.0)

    best, size = None, len(misfit(np.log(starts[0])))
    for x0 in starts:
        r = least_squares(misfit, np.log(x0), bounds=(low - 1e-9, high + 1e-9), max_nfev=max_nfev, diff_step=1e-3)
        if best is None or r.cost < best.cost:
            best = r
    errors = ratio_errors(data, panels=panels, **case(best.x))
    return case(best.x), rms(errors), errors


# ---------------------------------------------------------------- studies of the page
# Each takes `mod`, a dict of `Case` fields that replaces the baseline everywhere in the study (a defect of the
# break table), and returns the values behind the claims.

CASES = (("p", False), ("m", True))               # paper's equations; with migration
WEAK = ("0.1 M KHCO3", "1 M KHCO3", "1 M KCl")    # the electrolytes other than KOH
LAYERS = tuple(PANELS)                            # liquid layers, um
HIGH = (50.0, 100.0, 200.0)                       # currents of the tables, mA/cm2
HOFF = {"law": "krevelen", "salting": tuple(SALTING_HOFF.items())}
GUPTA_DIFF = (1.91e-9, 9.23e-10, 1.19e-9, 5.27e-9)  # Gupta et al. (2006), Table 2, as printed (HCO3- and CO3-- the other way round than Weng)
ALTERNATIVES = {"gupta_d": {"diff": GUPTA_DIFF}, "h21": {"salting": tuple({**SALTING, "HCO3": 0.21}.items())}}


def study_figure(data, mod, label=None, rise_of="1 M KHCO3", fall_of="0.1 M KHCO3", start_of="1 M KCl", label_s1e=None):
    """The drawn curves alone: decay constants, and the rise of the CO2 in 1 M KHCO3.

    `label` replaces the thickness of a panel (also of Fig. S1e in place of 3c), `label_s1e` that of Fig. S1e only.
    """
    lam = drawn_constants(data, label=label)
    lam_e = drawn_constants(data, label={**(label or {}), **(label_s1e or {})}, panels=PANELS_S1E)
    e_names = ("0.1 M KHCO3", "1 M KCl")
    drops = [lam[n, 50] / lam_e[n, 200] for n in e_names]
    je, ce = curve(data, 200, fall_of, panels=PANELS_S1E)
    rise = drawn_rise(data, rise_of)
    start = np.mean([rise[100][0], rise[200][0]])       # the start at 50 um is hidden behind another curve
    place = [(label or {}).get(d, d) * v[2] for d, v in rise.items()]
    j, c = curve(data, 200, fall_of)
    near = np.isin(j, (190.0, 210.0))
    return {"lam": lam, "rise": rise, "rise_start": start, "lam_ratio": max(lam.values()) / min(lam.values()),
            "lam_min": min(lam.values()), "lam_max": max(lam.values()),
            "rise_least": min(v[1] for v in rise.values()) - start,
            "rise_place_min": min(place), "rise_place_max": max(place),
            "drawn_zero": c[0], "drawn_200": c[near].mean(),
            "lam_s1e_khco3": lam_e[e_names[0], 200], "lam_s1e_kcl": lam_e[e_names[1], 200],
            "lam_ratio_all": max(*lam.values(), *(lam_e[n, 200] for n in e_names)) / min(*lam.values(), *(lam_e[n, 200] for n in e_names)),
            "s1e_drop_min": min(drops), "s1e_drop_max": max(drops), "s1e_drawn_200": ce[np.isin(je, (190.0, 210.0))].mean(),
            "start_kcl_drawn": float(np.mean([drawn_start(data, d, start_of) for d in PANELS]))}


def study_scores(data, mod, rival=None, rival_s1e=None):
    """Scores of the model without migration on the drawn curves; `rival` is the rms of the refitted rival.

    Also the scores on Fig. S1e in place of Fig. 3c, with `rival_s1e` (Case fields) as the rival, and two single
    changes of the constants: the diffusion coefficients as printed in Table 2 of Gupta et al. (2006), and 0.21 L/mol
    for HCO3-."""
    kw = {"migration": False, **mod}
    e, full = ratio_errors(data, **kw), ratio_errors(data, currents=None, **kw)
    ph = ratio_errors(data, quantity="pH", currents=None, **kw)
    two = ("0.1 M KHCO3", "1 M KCl")
    worst = {n: max(np.abs(v).max() for (m, _), v in ph.items() if m == n) for n in ELECTROLYTES}
    peak = max(max(s["co2"] for s in sweep(electrolyte("1 M KHCO3", delta=d * 1e-6, **kw),
                                           (0.0, *map(float, curve(data, d, "1 M KHCO3")[0][1:])))) for d in LAYERS)
    out = {"score": {n: rms(e, (n,)) for n in ELECTROLYTES}, "score_two": rms(e, two), "score_all": rms(e),
           "score_full": rms(full), "n_scored": sum(map(len, e.values())), "n_full": sum(map(len, full.values())),
           "ph_worst": worst, "ph_others": max(worst[n] for n in worst if n != "1 M KHCO3"),
           "ph_k1": worst["1 M KHCO3"],
           "model_rise": peak - bulk_state(electrolyte("1 M KHCO3", **kw))["c"][0]}
    out["score_k1"] = out["score"]["1 M KHCO3"]
    if rival is not None:
        out["score_margin"] = rival - out["score_all"]
    out["s1e_score_p"] = rms(ratio_errors(data, panels=PANELS_S1E, **kw))
    out["s1e_score_m"] = rms(ratio_errors(data, panels=PANELS_S1E, **{**kw, "migration": True}))
    for um in (200, 500):       # Fig. S1e alone, scored as the printed thickness and as 500 um
        out[f"s1e_alone_{um}"] = rms(ratio_errors(data, panels=PANELS_S1E, layers={200: um}, **kw))
    if rival_s1e is not None:
        out["s1e_score_rival"] = rms(ratio_errors(data, panels=PANELS_S1E, **rival_s1e))
    acts = []
    for key, change in ALTERNATIVES.items():
        ka = {**change, **kw}
        e = ratio_errors(data, **ka)
        out[key + "_score"], out[key + "_start"] = rms(e), bulk_state(electrolyte("1 M KHCO3", **ka))["c"][0]
        acts += [100 * state(replace(Case(), **{**ka, "migration": m}))["activity"] for m in (False, True)]
    out["alt_act_min"], out["alt_act_max"] = min(acts), max(acts)
    return out


def study_offset(data, mod, rival_case=None):
    """What the scores on ratios hide: the CO2 in mM against the figures, the starts of the curves, the CO2 at zero
    current in 1 M KOH against the liquid thickness, and the decay constants of the rival `rival_case` (Case fields)."""
    kw = {"migration": False, **mod}
    out = {}
    mm = ratio_errors(data, mM=True, **kw)
    for key, n in (("k01", "0.1 M KHCO3"), ("k1", "1 M KHCO3"), ("kcl", "1 M KCl"), ("koh", "1 M KOH")):
        out["mm_" + key] = rms(mm, (n,))
    out["start_k1_model"] = bulk_state(electrolyte("1 M KHCO3", **kw))["c"][0]
    out["start_kcl_model"] = bulk_state(electrolyte("1 M KCl", **kw))["c"][0]
    zero = {d: sweep(electrolyte("1 M KOH", delta=d * 1e-6, **kw), (0.0,))[0]["co2"] for d in LAYERS}
    out["koh_zero"] = zero
    out["koh_trend_m"] = zero[50] - zero[200]
    if rival_case is not None:
        rv = {d: sweep(electrolyte("1 M KOH", delta=d * 1e-6, **{**rival_case, "n_cat": 12, "n_liq": 120}), (0.0,))[0]["co2"]
              for d in LAYERS}
        out["koh_zero_rival"], out["koh_trend_rival"] = rv, rv[50] - rv[200]
        grow = []
        for n in ("0.1 M KHCO3", "1 M KCl"):
            lam = {}
            for d in (50, 200):
                o = sweep(electrolyte(n, delta=d * 1e-6, **{**rival_case, "n_cat": 12, "n_liq": 120}), (0.0, 100.0, 150.0, 200.0))
                lam[d] = np.mean([jj * d / np.log(o[0]["co2"] / s["co2"]) for jj, s in zip((100.0, 150.0, 200.0), o[1:])])
            grow.append(lam[200] / lam[50])
        out["rival_growth"] = min(grow)
    return out


def study_test(data, mod, relative_to="gas"):
    """The test condition (0.1 M KHCO3, 200 um, 100 nm, 200 mA/cm2) and one change at a time."""
    out = {}
    for t, migration in CASES:
        c = replace(Case(migration=migration), **mod)
        zero, s = state(c, 0.0), state(c)
        out["fall_" + t], out["share_" + t] = fall(c)
        for k in ("sat", "co2", "loss", "co3", "k", "pH", "uptake"):
            out[f"{k}_{t}"] = s[k]
        out["zero_" + t], out["drop_" + t] = zero["co2"], s["sat"] - s["co2"]
        out["fall_sat_" + t] = zero["sat"] - s["sat"]
        out["ratio_" + t] = s["co2"] / zero["co2"]
        out["held_fall_" + t] = fall(replace(c, solubility="bulk"))[0]
        off = replace(c, k1f=1e-9)
        out["off_fall_" + t], out["off_pH_" + t] = fall(off)[0], state(off)["pH"]
        act = state(replace(c, activity=True))
        out["act_co2_" + t], out["act_loss_" + t] = act["co2"], act["loss"]
        gain = {}
        for word, new in (("liquid", replace(c, delta=c.delta / 2)), ("layer", replace(c, layer=c.layer / 2))):
            n = state(new)
            out[f"gain_{word}_{t}"] = n["co2"] - s["co2"]
            gain[word] = (n["activity"] - s["activity"] if relative_to == "gas"
                          else (n["co2"] - s["co2"]) / zero["co2"])
            out[f"gain_act_{word}_{t}"] = 100 * gain[word]
        out["gain_diff_" + t] = 100 * (gain["layer"] - gain["liquid"])
        out["mv_conc_" + t], out["mv_act_" + t] = -118 * np.log10(out["ratio_" + t]), -118 * np.log10(s["activity"])
    c = replace(Case(), **mod)
    low = state(replace(c, c_gas=0.1 * c.c_gas))
    out["lowp_activity"], out["lowp_co2"] = low["activity"], low["co2"]
    ratios = {}
    for name in WEAK:
        for d in LAYERS:
            e = replace(electrolyte(name, delta=d * 1e-6), **mod)
            for o in sweep(e, (0.0, *HIGH))[1:]:
                ratios[name, d, o["current"]] = layer_loss(e, o["current"]) / (o["sat"] - o["co2"])
    worst = max(ratios, key=ratios.get)
    out["layer_loss_min"], out["layer_loss_max"], out["layer_loss_where"] = min(ratios.values()), ratios[worst], worst
    c = replace(Case(migration=False), **mod)
    out["closed_fall"] = bulk_state(c)["c"][0] - saturation_rule(c, 200.0) + layer_loss(c, 200.0)
    out["co2_klocal"] = state(replace(c, k_local=True))["co2"]
    return out


def study_survey(data, mod):
    """Loss of activity and share of the solubility for four electrolytes, three liquid layers, 50 to 200 mA/cm2."""
    out, table = {}, {}
    for t, migration in CASES:
        for tag, pore in (("", 1.0), ("_pore", EPS**1.5)):
            for name in ELECTROLYTES:
                for d in LAYERS:
                    c = electrolyte(name, **{"delta": d * 1e-6, "migration": migration, "pore": pore, **mod})
                    zero = sweep(c)[0]
                    for s in sweep(c):
                        if s["current"] in HIGH:
                            share = (zero["sat"] - s["sat"]) / (zero["co2"] - s["co2"])
                            table[t + tag, name, d, s["current"]] = (zero["co2"], s["sat"], s["co2"], share,
                                                                     s["loss"], s["k"], s["co3"])
            for group, names in (("weak", WEAK), ("koh", ("1 M KOH",))):
                rows = [v for (a, n, _, _), v in table.items() if a == t + tag and n in names]
                out[f"loss_{group}_{t}{tag}"] = 100 * max(v[4] for v in rows)
                out[f"share_{group}_{t}{tag}"] = min(v[3] for v in rows)
    out["loss_weak"] = max(out["loss_weak_p"], out["loss_weak_m"])
    out["loss_koh"] = max(out["loss_koh_p"], out["loss_koh_m"])
    out["loss_koh_gupta"] = 100 * max(s["loss"] for _, m in CASES for d in LAYERS for s in sweep(
        electrolyte("1 M KOH", **{"delta": d * 1e-6, "migration": m, **mod, "k1f": 5.93})) if s["current"] in HIGH)
    salt = [table["m", n, 200, 200.0] for n in ELECTROLYTES]
    out["k_low"], out["k_high"] = min(v[5] for v in salt), max(v[5] for v in salt)
    out["co3_low"], out["co3_high"] = min(v[6] for v in salt), max(v[6] for v in salt)
    out["survey"] = table
    return out


def study_flip(data, mod):
    """Where lost solubility takes just half of the fall: factor on the salting coefficients, layer thickness."""
    out = {}
    for t, migration in CASES:
        c = replace(Case(migration=migration), **mod)

        def excess(x):
            return fall(replace(c, salting_factor=float(np.exp(x))))[1] - 0.5
        r = find_roots(excess, np.log(1e-3), 0.0, n_scan=8, xtol=1e-6)["roots"]
        out["flip_salting_" + t] = float(np.exp(r[0])) if len(r) == 1 else np.nan

    def by_layer(x):                              # with migration
        o = sweep(replace(c, layer=float(np.exp(x)), n_cat=60))
        return (o[0]["sat"] - o[-1]["sat"]) / (o[0]["co2"] - o[-1]["co2"]) - 0.5
    r = find_roots(by_layer, np.log(2e-7), np.log(5.5e-6), n_scan=6, xtol=1e-6)["roots"]
    out["flip_layer_m"] = 1e6 * float(np.exp(r[0])) if len(r) == 1 else np.nan
    out["flip_loss_m"] = 100 * sweep(replace(c, layer=out["flip_layer_m"] * 1e-6, n_cat=60))[-1]["loss"]
    return out


def study_depth(data, mod, rows=(("0.1 M KHCO3", 200),)):
    """Depths in um: far end at 2 % of the saturation, and 10 % loss of the mean activity."""
    out, table = {}, {}
    for t, migration in CASES:
        for name, d in rows:
            for pore in ((1.0, EPS**1.5) if (name, d) == rows[0] else (1.0,)):
                c = electrolyte(name, **{"delta": d * 1e-6, "migration": migration, "pore": pore, **mod})
                table[t, name, d, pore] = tuple(1e6 * feed_depth(replace(c, solubility=s))
                                                for s in (c.solubility, "bulk"))
        c = replace(Case(migration=migration), **mod)
        out["depth_" + t], out["depth_held_" + t] = table[(t, *rows[0], 1.0)]
        out["depth_ratio_" + t] = out["depth_" + t] / out["depth_held_" + t]
        out["ten_" + t], out["ten_held_" + t] = (
            1e6 * feed_depth(replace(c, solubility=s), loss=0.1, span=(1e-7, 1e-5)) for s in (c.solubility, "bulk"))
        end = sweep(replace(c, layer=out["depth_" + t] * 1e-6, n_cat=60))
        out["share_at_depth_" + t] = (end[0]["sat"] - end[-1]["sat"]) / (end[0]["co2"] - end[-1]["co2"])
    ratios = [a / b for a, b in table.values()]
    out["depth_ratio_min"], out["depth_ratio_max"] = min(ratios), max(ratios)
    out["depth_pore_m"] = table["m", *rows[0], EPS**1.5][0]
    out["depths"] = table
    return out


def study_depth_sens(data, mod):
    """Depth (um, with migration, test condition) for other coefficients, other D and 100 mA/cm2: rows of
    (local ions, solubility of the bulk), CHOSEN variations."""
    rows = {"salting x 0.5": ({"salting_factor": 0.5}, 200.0), "salting x 1.5": ({"salting_factor": 1.5}, 200.0),
            "second set": (HOFF, 200.0), "all D x 0.75": ({"diff": tuple(0.75 * x for x in DIFF)}, 200.0),
            "100 mA/cm2": ({}, 100.0)}
    out = {}
    for word, (kw, current) in rows.items():
        c = replace(Case(), **{**kw, **mod})
        out[word] = tuple(1e6 * feed_depth(replace(c, solubility=s), current) for s in ("local", "bulk"))
    return {"depth_sens": out}


DEPTH_ROWS = (("0.1 M KHCO3", 200), ("0.1 M KHCO3", 50), ("1 M KHCO3", 200), ("1 M KCl", 200), ("1 M KOH", 200))


def study_rule(data, mod, rule_diff=None):
    """Closed rule for the saturation against the solver, 25 to 200 mA/cm2 and 50 to 200 um, in per cent.

    `rule_diff` replaces the diffusion coefficient of carbonate in the rule only (a defect)."""
    out = {}
    for t, migration in CASES:
        err = {}
        for name in WEAK:
            for d in LAYERS:
                c = electrolyte(name, **{"delta": d * 1e-6, "migration": migration, **mod})
                used = c if rule_diff is None else replace(c, diff=(*DIFF[:2], rule_diff, DIFF[3]))
                for s in sweep(c):
                    if s["current"] >= 25:
                        err[name, d, s["current"]] = 100 * (saturation_rule(used, s["current"]) / s["sat"] - 1)
        out["rule_kcl_signed_" + t] = (min(v for k, v in err.items() if "KCl" in k[0]),
                                       max(v for k, v in err.items() if "KCl" in k[0]))
        out["rule_" + t] = max(map(abs, err.values()))
        out["rule_khco3_" + t] = max(abs(v) for k, v in err.items() if "KHCO3" in k[0])
        out["rule_kcl_" + t] = max(abs(v) for k, v in err.items() if "KCl" in k[0])
        c = Case() if rule_diff is None else Case(diff=(*DIFF[:2], rule_diff, DIFF[3]))
        out["lambda_" + t] = rule_constant(migration, replace(c, **mod)) * 1e5
    return out


def study_salting(data, mod):
    """The test condition with other salting-out coefficients."""
    out = {}
    for t, migration in CASES:
        for word, kw in (("half", {"salting_factor": 0.5}), ("more", {"salting_factor": 1.5})):
            c = replace(Case(migration=migration), **{**kw, **mod})
            out[f"{word}_share_{t}"], out[f"{word}_co2_{t}"] = fall(c)[1], state(c)["co2"]
            out[f"{word}_loss_{t}"] = 100 * state(c)["loss"]
    c = replace(Case(), **{**HOFF, **mod})
    out["hoff_share"], out["hoff_co2"], out["hoff_loss"] = fall(c)[1], state(c)["co2"], 100 * state(c)["loss"]
    out["half_share"] = min(out["half_share_p"], out["half_share_m"])
    return out


def study_grid(data, mod, route_k1f=1.0):
    """Ladder 8 + 60 cells times 1, 2, 4 and 8, against itself and against `bvp_route`.

    `route_k1f` multiplies the rate constant in the finite volumes only (a defect)."""
    out, orders, exact = {"ladder": {}}, [], []
    gap = 0.0
    for t, migration in CASES:
        c = replace(Case(migration=migration), **mod)
        fv = replace(c, k1f=c.k1f * route_k1f)
        r = observed_orders(lambda n: state(replace(fv, n_cat=8 * n, n_liq=60 * n))["co2"], (1, 2, 4, 8))
        ref = bvp_route(replace(c, gas_cell=1.0), 200.0)["co2"]
        err = np.abs(np.array(r["values"]) - ref)
        out["ladder"][t] = (list(r["values"]), list(r["orders"]), ref, list(np.log2(err[:-1] / err[1:])))
        orders += list(r["orders"])
        exact += list(np.log2(err[:-1] / err[1:]))
        gap = max(gap, abs(r["extrapolated"] / ref - 1))
    out.update(order_min=min(orders), order_max=max(orders), exact_min=min(exact), exact_max=max(exact), route_gap=gap)
    out["balance"] = max(abs(s["balance"]) for _, m in CASES for n in ELECTROLYTES
                         for s in sweep(electrolyte(n, **{"migration": m, **mod})) if s["current"] > 0)
    return out


CHECK_NAMES = {"K01": "0.1 M KHCO3", "K1": "1 M KHCO3", "KCl": "1 M KCl", "KOH": "1 M KOH"}


def check_row(name, n_cat=64, n_liq=480, **mod):
    """The page's value for one row of ``data/check_values.csv`` (names as in that file)."""
    p = name.split("_")
    if p[0] == "lambda":
        return rule_constant("no" not in p, Case(**mod))
    if p[0] == "bulk":
        b = bulk_state(electrolyte(CHECK_NAMES[p[2]], **mod))["c"]
        return b[0] if p[1] == "co2" else 11 + np.log10(b[3])
    c = electrolyte(CHECK_NAMES[p[0]], **{"delta": float(p[1][:-2]) * 1e-6, "migration": p[3] == "mig",
                                          "n_cat": n_cat, "n_liq": n_liq, **mod})
    current, what = float(p[2][:-2]), "_".join(p[4:])
    if what.startswith("depth"):
        return 1e6 * feed_depth(replace(c, solubility="bulk" if "held" in what else "local"), current, n_cat=120)
    s = state(c, current)
    return {"rule_over_sat": lambda: saturation_rule(c, current) / s["sat"], "share": lambda: fall(c, current)[1],
            "drop": lambda: s["sat"] - s["co2"], "drop_closed": lambda: layer_loss(c, current, s["uptake"]),
            "up": lambda: s["uptake"], "activity_loss": lambda: s["loss"]}.get(what, lambda: s[what])()


def study_check(data, mod):
    """The check table: rows within their tolerance on 64 + 480 cells, and the OH- error of the page's grid."""
    t = data["check"]
    dev = [abs(check_row(n, **mod) / v - 1) / tol for n, v, tol in zip(t.name, t.value, t.rtol)]
    out = {"check_count": sum(d <= 1 for d in dev), "check_worst": max(dev)}
    ref = dict(zip(t.name, t.value))
    for tag, word in (("p", "dif"), ("m", "mig")):
        n = f"K01_200um_200mA_{word}_oh"
        out["oh_grid_" + tag] = abs(check_row(n, 12, 120, **mod) / ref[n] - 1)
    return out


REUSE = {"conc": 500.0, "delta": 150e-6}
REUSE_CURRENT = 120.0


def study_reuse(data, mod, far_end=0.02, rule_diff=None):
    """The reuse functions at 0.5 M KHCO3, 150 um and 120 mA/cm2, beside the second route."""
    c = Case(**{**REUSE, **mod})
    used = c if rule_diff is None else replace(c, diff=(*DIFF[:2], rule_diff, DIFF[3]))
    far = Case(**{"conc": 2000.0, "delta": 300e-6, **mod})        # outside the range of the rule's table
    if rule_diff is not None:
        far = replace(far, diff=(*DIFF[:2], rule_diff, DIFF[3]))
    high = replace(Case(), **mod)
    if rule_diff is not None:
        high = replace(high, diff=(*DIFF[:2], rule_diff, DIFF[3]))
    sh = state(high, 500.0)
    poor = replace(high, c_gas=0.1 * high.c_gas)
    poor_sat = state(poor)["sat"]
    s, b = state(c, REUSE_CURRENT), bvp_route(c, REUSE_CURRENT)
    depth = feed_depth(c, REUSE_CURRENT, far_end=far_end)
    e = bvp_route(replace(c, layer=depth), REUSE_CURRENT)
    return {"reuse_high_rule": saturation_rule(high, 500.0), "reuse_high_sat": sh["sat"],
            "reuse_high": 100 * (saturation_rule(high, 500.0) / sh["sat"] - 1),
            "poor_rule": saturation_rule(poor, 200.0), "poor_sat": poor_sat,
            "poor_gap": 100 * (saturation_rule(poor, 200.0) / poor_sat - 1),
            "poor_depth": 1e6 * feed_depth(poor, 200.0, far_end=far_end),
            "reuse_rule": saturation_rule(used, REUSE_CURRENT), "reuse_sat": s["sat"], "reuse_sat_bvp": b["sat"],
            "reuse_far": 100 * (saturation_rule(far, 250.0) / state(far, 250.0)["sat"] - 1),
            "reuse_loss": s["sat"] - s["co2"], "reuse_loss_bvp": b["sat"] - b["co2"],
            "reuse_loss_closed": layer_loss(c, REUSE_CURRENT), "reuse_depth": 1e6 * depth,
            "reuse_end": e["end"] / e["sat"],
            "reuse_rule_gap": 100 * abs(saturation_rule(used, REUSE_CURRENT) / b["sat"] - 1),
            "reuse_depth_gap": abs(e["end"] / e["sat"] / 0.02 - 1)}


STUDIES = {"figure": study_figure, "scores": study_scores, "offset": study_offset, "test": study_test, "survey": study_survey,
           "flip": study_flip, "depth": study_depth, "rule": study_rule, "salting": study_salting,
           "depth_sens": study_depth_sens, "grid": study_grid, "check": study_check, "reuse": study_reuse}


def run(names, data, mod=None, **options):
    """Run the named studies with one set of defects; returns their values in one dict."""
    out = {}
    for name in names:
        out.update(STUDIES[name](data, mod or {}, **options))
    return out
