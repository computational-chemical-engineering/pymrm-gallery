"""Reaction schemes of biomass pyrolysis as data, their element balances and a heating-ramp march.

A scheme is a dictionary ``{number: Reaction}``. The march is Crank-Nicolson on steps that are uniform in
temperature; every step is one linear system, solved with :func:`pymrm.newton`. :func:`molar_route` solves the same
reactions in moles with LSODA and shares no assembly code with the march.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import expm
from scipy.sparse import block_diag, eye_array
from scipy.sparse.linalg import splu

from pymrm import BlockLayout, construct_coefficient_matrix, newton
from pymrm.checks import find_roots, observed_orders

ATOMIC_MASS = {"C": 12.011, "H": 1.008, "O": 15.999}
R_CAL = 1.987  # cal/(mol K), CHOSEN: Note I prints no value


# ---------------------------------------------------------------- schemes as data
@dataclass(frozen=True)
class Reaction:
    """One first-order reaction: ``reactant -> products`` with ``k = A T**n exp(-E/(R T))``.

    ``products`` maps a species to its coefficient in mol per mol of reactant; A in 1/s (1/(s K) when n = 1),
    E in cal/mol.
    """

    reactant: str
    products: dict = field(hash=False)
    A: float
    n: float
    E: float


def parse_formula(text):
    """Return ``{'C': c, 'H': h, 'O': o}`` of a formula such as ``C6H10O5``."""
    if not re.fullmatch(r"(?:[CHO]\d*)+", text):
        raise ValueError(f"cannot read the formula {text!r}: only C, H and O with whole numbers")
    out = {"C": 0.0, "H": 0.0, "O": 0.0}
    for atom, number in re.findall(r"([CHO])(\d*)", text):
        out[atom] += float(number or 1)
    return out


def parse_products(text):
    """Return ``{species: coefficient}`` of a product list such as ``0.4 HAA + H2O``."""
    out = {}
    for term in text.split(" + "):
        parts = term.split()
        if len(parts) not in (1, 2):
            raise ValueError(f"cannot read the product {term!r}: write 'coefficient species', separated by ' + '")
        number = 1.0 if len(parts) == 1 else float(parts[0])
        out[parts[-1]] = out.get(parts[-1], 0.0) + number
    return out


def scheme_from_table(table):
    """Scheme from a table with the columns reaction, reactant, products, A, n, E_cal_mol."""
    return {int(r.reaction): Reaction(r.reactant, parse_products(r.products), float(r.A), float(r.n), float(r.E_cal_mol))
            for r in table.itertuples()}


def molar_mass(atoms):
    """Molar mass in g/mol of an element dictionary."""
    return sum(ATOMIC_MASS[a] * n for a, n in atoms.items())


def with_products(scheme, added):
    """Copy of ``scheme`` with ``added`` = ((reaction, species, coefficient), ...) added to the product lists."""
    out = dict(scheme)
    for number, species, coefficient in added:
        products = dict(out[number].products)
        products[species] = products.get(species, 0.0) + coefficient
        out[number] = replace(out[number], products=products)
    return out


def element_balance(scheme, formulas, tol=1e-9):
    """Element balance of every reaction.

    Parameters
    ----------
    scheme : dict
        ``{number: Reaction}``.
    formulas : dict
        ``{species: {'C': c, 'H': h, 'O': o}}`` for every species of the scheme.
    tol : float
        Largest missing amount (mol of an element per mol of reactant) of a row that closes.

    Returns
    -------
    dict
        ``{number: {'C': c, 'H': h, 'O': o, 'mass_pct': m, 'closes': bool}}``: what the products lack, in mol per
        mol of reactant and in % of its mass (negative: the products hold too much).
    """
    unknown = {s for r in scheme.values() for s in (r.reactant, *r.products)} - set(formulas)
    if unknown:
        raise KeyError(f"no formula for {sorted(unknown)}: a balance needs the formula of every species")
    out = {}
    for number, r in scheme.items():
        lack = {a: formulas[r.reactant][a] - sum(v * formulas[s][a] for s, v in r.products.items()) for a in "CHO"}
        out[number] = {**lack, "mass_pct": 100 * molar_mass(lack) / molar_mass(formulas[r.reactant]),
                       "closes": max(abs(v) for v in lack.values()) <= tol}
    return out


def print_balance(scheme, formulas, tol=1e-9, only_open=False):
    """Print the balance of every reaction (or of the open ones) and return the numbers of the open ones."""
    rows = element_balance(scheme, formulas, tol)
    is_open = [k for k, b in rows.items() if not b["closes"]]
    print("reaction  reactant   missing C      H      O   % of mass")
    for k, b in rows.items():
        if only_open and b["closes"]:
            continue
        c, h, o, m = (round(b[q], 6) + 0.0 for q in ("C", "H", "O", "mass_pct"))
        print(f"{k:8d}  {scheme[k].reactant:9s} {c:9.3f} {h:6.3f} {o:6.3f} {m:9.2f}   {'closes' if b['closes'] else 'OPEN'}")
    print(f"{len(rows) - len(is_open)} of {len(rows)} reactions close")
    return is_open


# ---------------------------------------------------------------- what is run
@dataclass(frozen=True)
class Reading:
    """One way to read a scheme.

    ``added=None`` completes the 2017 table with the added terms of the page, ``()`` takes it as printed.
    ``rates`` = ((reaction, A, n, E), ...) replaces rate constants; ``edits`` = ((reaction, species, coefficient), ...)
    replaces a printed coefficient. ``R`` in cal/(mol K), ``T0`` in K, ``hold`` in s at the end temperature.
    """

    scheme: str = "2017"
    added: tuple | None = None
    rates: tuple = ()
    edits: tuple = ()
    R: float = R_CAL
    T0: float = 300.0
    hold: float = 0.0


@dataclass(frozen=True)
class Case:
    """A reading, a feed ((species, mass), ...), a heating rate in K/min and an end temperature in K."""

    reading: Reading
    feed: tuple
    beta: float
    TE: float


class Tables:
    """The typed tables: schemes, formulas, phases and the added terms."""

    def __init__(self, schemes, formulas, phase, added):
        self.schemes, self.formulas, self.phase, self.added = schemes, formulas, phase, tuple(added)
        self.mass = {s: molar_mass(f) for s, f in formulas.items()}

    def scheme(self, reading):
        """The scheme of a reading, with edits, rates and added terms applied."""
        out = dict(self.schemes[reading.scheme])
        for number, species, coefficient in reading.edits:
            if species not in out[number].products:
                raise KeyError(f"reaction {number} has no product {species}")
            out[number] = replace(out[number], products={**out[number].products, species: coefficient})
        for number, A, n, E in reading.rates:
            out[number] = replace(out[number], A=A, n=n, E=E)
        added = reading.added
        if added is None:
            added = self.added if reading.scheme == "2017" else ()
        return with_products(out, added)

    def is_residue(self, species):
        """True for what stays in the solid: solid species and trapped groups."""
        return self.phase[species] in ("solid", "trapped")


def reachable(scheme, feed):
    """Species that can form from the feed, in a fixed order, and the reactions that consume them."""
    species = [s for s, _ in feed]
    for s in species:
        for r in scheme.values():
            if r.reactant == s:
                species += [p for p in r.products if p not in species]
    return species, [k for k, r in scheme.items() if r.reactant in species]


def stoichiometry(tables, reactions, species):
    """Mass stoichiometry N of one case, shape (species, reactions): kg formed per kg of reactant, -1 for the reactant."""
    N = np.zeros((len(species), len(reactions)))
    for j, r in enumerate(reactions):
        N[species.index(r.reactant), j] = -1.0
        for s, v in r.products.items():
            N[species.index(s), j] += v * tables.mass[s] / tables.mass[r.reactant]
    return N


# ---------------------------------------------------------------- the pymrm march
class _StepLU:
    """LU of the step matrix, factorised once per step: newton asks for the same matrix again when it checks."""

    def __init__(self):
        self.key, self.lu = None, None

    def factorize(self, jac):
        if jac is not self.key:
            self.key, self.lu = jac, splu(jac)
        return self.lu


class RampMarch:
    """Crank-Nicolson march of many cases as one block-diagonal linear system.

    dm_i/dt = sum_r N_ir k_r(T) m_s(r), N_ir = nu_ir M_i / M_s(r), N_sr = -1, with T = T0 + beta t. Unknown: the masses
    of the species of every case, one block per case (``BlockLayout``). With N the mass stoichiometry and S the matrix that picks the
    reactant of every reaction, both constant, the Jacobian is I - theta dt N diag(k) S.
    """

    def __init__(self, tables, cases):
        self.tables, self.cases = tables, list(cases)
        nets = [(tables.scheme(c.reading), c) for c in self.cases]
        for scheme, c in nets:
            inert = [s for s, _ in c.feed if s not in {r.reactant for r in scheme.values()}]
            if inert:
                raise ValueError(f"no reaction of the {c.reading.scheme} scheme consumes {inert}: check the feed names")
            if not (c.beta > 0 and c.TE > c.reading.T0):
                raise ValueError("a case needs a positive heating rate and an end temperature above the start")
        lists = [reachable(s, c.feed) for s, c in nets]
        self.species = [sp for sp, _ in lists]
        self.layout = BlockLayout({str(i): (len(sp),) for i, sp in enumerate(self.species)}, axis=None)
        self.n = self.layout.size
        self.block = [self.layout.view(np.arange(self.n), str(i)) for i in range(len(self.cases))]
        self.y0 = np.concatenate([[dict(c.feed).get(s, 0.0) for s in sp] for c, sp in zip(self.cases, self.species)])
        used = [[scheme[k] for k in numbers] for (scheme, _), (_, numbers) in zip(nets, lists)]
        N = [stoichiometry(tables, r, sp) for r, sp in zip(used, self.species)]
        source = [np.array([[float(q.reactant == s) for s in sp] for q in r]) for r, sp in zip(used, self.species)]
        self.stoich, self.source = block_diag(N, format="csc"), block_diag(source, format="csc")
        self.eye = eye_array(self.n, format="csc")
        self.own = np.repeat(np.arange(len(used)), [len(r) for r in used])
        R = np.array([c.reading.R for c in self.cases])[self.own]
        self.A, self.nT, self.E = np.array([(q.A, q.n, q.E) for r in used for q in r]).T
        self.E = self.E / R
        self.beta = np.array([c.beta for c in self.cases]) / 60.0
        self.T0, self.TE = (np.array(v) for v in ([c.reading.T0 for c in self.cases], [c.TE for c in self.cases]))
        self.hold = np.array([c.reading.hold for c in self.cases])

    def rates(self, T):
        """k of every reaction (1/s) at the case temperatures T."""
        t = T[self.own]
        return self.A * t**self.nT * np.exp(-self.E / t)

    def slope(self, T, y):
        """dy/dt at the case temperatures T."""
        return self.stoich @ (self.rates(T) * (self.source @ y))

    def step(self, y_old, T_old, T_new, dt, theta):
        """One implicit step, solved by pymrm.newton (linear: the first iteration solves it)."""
        q = self.rates(T_new) * dt[self.own]
        jac = self.eye - self.stoich @ construct_coefficient_matrix(theta * q) @ self.source
        known = y_old + (1 - theta) * (self.stoich @ (self.rates(T_old) * dt[self.own] * (self.source @ y_old)))
        res = newton(lambda y: (jac @ y - known, jac), y_old, tol=1e-9, solver=_StepLU(), damping="none")
        if not res.success:
            raise RuntimeError(res.message)
        return res.x

    def march(self, N, theta=0.5):
        """Masses at the N + 1 temperatures of the ramp, shape (N + 1, n), and the masses after the hold."""
        dT = (self.TE - self.T0) / N
        Y = np.empty((N + 1, self.n))
        Y[0] = self.y0
        for i in range(N):
            Y[i + 1] = self.step(Y[i], self.T0 + i * dT, self.T0 + (i + 1) * dT, dT / self.beta, theta)
        end = Y[N]
        if self.hold.any():
            for _ in range(N):
                end = self.step(end, self.TE, self.TE, self.hold / N, theta)
        return Y, end


class Lab:
    """Solves cases in batches (Richardson from N and 2 N steps) and keeps the results of this run."""

    def __init__(self, tables, N=400):
        self.tables, self.N, self.done, self.solves = tables, N, {}, 0

    def need(self, cases):
        """Solve the cases that are not known yet."""
        new = [c for c in dict.fromkeys(cases) if c not in self.done]
        for group in ([c for c in new if not c.reading.hold], [c for c in new if c.reading.hold]):
            if not group:
                continue
            m = RampMarch(self.tables, group)
            (Y1, e1), (Y2, e2) = m.march(self.N), m.march(2 * self.N)
            self.solves += len(group)
            Y, end = (4 * Y2[::2] - Y1) / 3, (4 * e2 - e1) / 3
            nodes = np.linspace(0, 1, self.N + 1)
            slopes = np.array([m.slope(m.T0 + x * (m.TE - m.T0), y) for x, y in zip(nodes, Y)])
            for i, c in enumerate(group):
                b, sp = m.block[i], m.species[i]
                solid = [j for j, s in zip(b, sp) if self.tables.is_residue(s)]
                T = c.reading.T0 + nodes * (c.TE - c.reading.T0)
                total = sum(v for _, v in c.feed)
                tg = CubicHermiteSpline(T, Y[:, solid].sum(1) / total, slopes[:, solid].sum(1) / m.beta[i] / total)
                self.done[c] = (dict(zip(sp, end[b])), tg)

    def final(self, case):
        """Masses at the end, {species: mass}."""
        return self.done[case][0]

    def tg(self, case, T_C):
        """Residue fraction (solids and trapped groups over the feed) at temperatures in C, inside the ramp."""
        T = np.asarray(T_C, float) + 273.15
        if T.min() < case.reading.T0 or T.max() > case.TE:
            raise ValueError("temperature outside the ramp")
        return self.done[case][1](T)

    def residue(self, case):
        """Mass that stays in the solid at the end, without ash."""
        return sum(v for s, v in self.final(case).items() if self.tables.is_residue(s))

    def residue_elements(self, case):
        """C, H and O of the residue in % of its mass."""
        t, y = self.tables, self.final(case)
        m = self.residue(case)
        return {a: 100 * sum(v * t.formulas[s][a] * ATOMIC_MASS[a] / t.mass[s] for s, v in y.items() if t.is_residue(s)) / m
                for a in "CHO"}


def run_studies(lab, studies):
    """Run generator studies together: each yields lists of cases, is resumed when they are solved, returns a dict."""
    out, live = [None] * len(studies), list(enumerate(studies))
    while live:
        wanted, still = [], []
        for i, g in live:
            try:
                wanted += next(g)
                still.append((i, g))
            except StopIteration as stop:
                out[i] = stop.value
        lab.need(wanted)
        live = still
    return out


# ---------------------------------------------------------------- second route and closed forms
def molar_route(rows, formulas, feed, beta, TE, T0=300.0, R=R_CAL, rtol=1e-11):
    """The same reactions in moles with LSODA; reads the product text itself and shares no code with the march.

    Parameters
    ----------
    rows : iterable
        (reactant, product text, A, n, E) per reaction, coefficients in mol/mol.
    formulas : dict
        Formula text of every species.
    feed : dict
        Mass of every feed species.
    beta, TE, T0 : float
        Heating rate in K/min, end and start temperature in K.

    Returns
    -------
    dict
        Mass of every species at TE.
    """
    weights = {}
    for s, text in formulas.items():
        counts = {a: sum(int(k or 1) for k in re.findall(a + r"(?![a-z])(\d*)", text)) for a in "CHO"}
        weights[s] = 12.011 * counts["C"] + 1.008 * counts["H"] + 15.999 * counts["O"]
    network = [(a, [(m[1], float(m[0] or 1)) for m in re.findall(r"(?:(-?\d+\.?\d*)\s+)?([A-Z]\w*)", text)], A, n, E)
               for a, text, A, n, E in rows]
    names = sorted({s for a, prods, *_ in network for s in (a, *(p for p, _ in prods))} | set(feed))
    place = {s: i for i, s in enumerate(names)}
    start = np.array([feed.get(s, 0.0) / weights[s] for s in names])

    def rhs(t, x):
        T = T0 + beta / 60 * t
        dx = np.zeros(len(names))
        for a, prods, A, n, E in network:
            rate = A * (T if n else 1.0) * np.exp(-E / (R * T)) * x[place[a]]
            dx[place[a]] -= rate
            for p, nu in prods:
                dx[place[p]] += nu * rate
        return dx

    t_end = (TE - T0) * 60 / beta
    sol = solve_ivp(rhs, (0, t_end), start, method="LSODA", rtol=rtol, atol=1e-15, max_step=t_end / 100)
    if not sol.success:
        raise RuntimeError(sol.message)
    return {s: sol.y[i, -1] * weights[s] for s, i in place.items()}


def isothermal_batch(tables, reading, feed, T, t):
    """Masses of a batch held at T (K) for t (s), by the matrix exponential."""
    m = RampMarch(tables, [Case(reading, tuple(feed.items()), 1.0, T)])
    K = m.stoich.toarray() * m.rates(np.array([T])) @ m.source.toarray()
    return dict(zip(m.species[0], expm(K * t) @ m.y0))


def group_totals(tables, masses):
    """Sum of the masses per phase, in % of the total."""
    total = sum(masses.values())
    out = {"gas": 0.0, "liquid": 0.0, "solid": 0.0, "trapped": 0.0}
    for s, v in masses.items():
        out[tables.phase[s]] += 100 * v / total
    return out


def selectivity(T, k_wanted, k_other, R=R_CAL):
    """k_wanted/(k_wanted + k_other) at T, with each k given as (A, n, E)."""
    a, b = (A * T**n * np.exp(-E / R / T) for A, n, E in (k_wanted, k_other))
    return a / (a + b)


# ---------------------------------------------------------------- the studies of the page
TE_TABLE2 = 973.15  # K, 700 C (Table 2)
TE_FIG = {"7": 873.15, "8": 1073.15, "10": 1223.15, "12": 1173.15}  # K, right end of each drawn axis or line
HALF = 0.05  # half a unit of the last digit of Table 2


def ash_rates(tables, factor):
    """Rate constants of reactions 2, 4 and 8 with the ash factor AF of p. 2877."""
    s = tables.schemes["2017"]
    return tuple((k, s[k].A, s[k].n, s[k].E - slope * (factor - 0.5)) for k, slope in ((2, 600), (4, 1000), (8, 1000)))


def ash_factor(ash):
    """AF = tanh(ash/2) with the ash content in wt %."""
    return float(np.tanh(ash / 2))


class Page:
    """The data of the page and the studies made with them (all use one :class:`Lab`)."""

    def __init__(self, lab, table2, lignins, drawn, rates2015, products2015):
        self.lab, self.t = lab, lab.tables
        self.products = {s: (p, w) for s, (p, w) in table2.items()}
        self.lignins, self.drawn = lignins, drawn
        self.k15, self.row2_2015 = rates2015, products2015
        self.k23 = tuple(rates2015[k] for k in (2, 3))
        self.feeds = {
            # p. 2876 of Note I prints this composition for the same pine
            "pine_p2876": (("CELL", 41.9), ("GMSW", 14.0), ("LIGO", 26.2), ("LIGC", 6.6), ("TANN", 5.2), ("ACQUA", 5.2)),
            "pine": (("CELL", 41.7), ("GMSW", 13.9), ("LIGO", 0.8 * 32.6), ("LIGC", 0.2 * 32.6), ("TANN", 6.0), ("ACQUA", 5.2)),
            "straw": (("CELL", 37.3), ("XYHW", 23.0), ("LIGO", 16.4), ("LIGC", 2.5), ("TANN", 9.9), ("ACQUA", 9.0)),
            "grass": (("CELL", 37.3), ("XYGR", 23.0), ("LIGO", 16.4), ("LIGC", 2.5), ("TANN", 9.9), ("ACQUA", 9.0)),
            "cellulose": (("CELL", 1.0),), "xylan": (("XYHW", 1.0),), "glucomannan": (("GMSW", 1.0),)}
        self.ash = {"pine": 0.7, "straw": 1.9}

    # -- readings
    def without(self, *numbers):
        """The added terms without those of the given reactions."""
        return tuple(a for a in self.t.added if a[0] not in numbers)

    def row2_of_2015(self):
        """Edits and additions that give reaction 2 the products of the 2015 scheme."""
        printed = self.t.schemes["2017"][2].products
        extra = tuple((2, s, v - printed.get(s, 0.0)) for s, v in self.row2_2015.items())
        gone = tuple((2, s, -v) for s, v in printed.items() if s not in self.row2_2015)
        return self.without(2) + extra + gone

    # -- cases
    def biomass(self, reading, name, beta=80.0):
        """A biomass at the conditions of Table 2."""
        return Case(reading, self.feeds[name], beta, TE_TABLE2)

    def line_cases(self, reading, fig):
        """Cases whose residue curves are drawn in a figure."""
        d = self.drawn[fig]
        if fig == "7":
            return [Case(reading, self.feeds["cellulose"], float(b), TE_FIG["7"]) for b, *_ in d]
        if fig == "8":
            return [Case(reading, self.feeds[s], float(b), TE_FIG["8"]) for b, s, _ in d]
        if fig == "10":
            return [Case(reading, self.lignins[p], 20.0, TE_FIG["10"]) for p in self.lignins]
        return [Case(reading, self.feeds[b], 80.0, TE_FIG["12"]) for b in ("pine", "straw")]

    def line_gap(self, reading, fig):
        """(model, drawn) at the digitised points of a figure ('7', '8', '10', '12pine', '12straw')."""
        L, base = self.lab, fig[:2] if fig[:2] in ("10", "12") else fig
        cases, d = self.line_cases(reading, base), self.drawn[base]
        if fig == "7":
            return (np.array([L.tg(c, np.linspace(lo, hi, 21)).mean() for c, (_, lo, hi, _) in zip(cases, d)]),
                    np.array([v for *_, v in d]))
        if fig == "8":
            return np.array([L.tg(c, np.linspace(560, 640, 81)).mean() for c in cases]), np.array([v for *_, v in d])
        if fig == "10":
            m = [L.tg(c, [T for q, T, _ in d if q == p]) for c, p in zip(cases, self.lignins)]
            return np.concatenate(m), np.array([v for p in self.lignins for q, _, v in d if q == p])
        name = fig[2:]
        case, pts = cases[("pine", "straw").index(name)], [(T, v) for b, T, v in d if b == name]
        feed = sum(v for _, v in case.feed)
        return ((L.tg(case, [T for T, _ in pts]) * feed + self.ash[name]) / (feed + self.ash[name]),
                np.array([v for _, v in pts]))

    @staticmethod
    def score(pair):
        """Largest gap and rms of (model, drawn)."""
        g = pair[0] - pair[1]
        return float(np.abs(g).max()), float(np.sqrt((g**2).mean()))

    def cells(self, yields):
        """Distance of every cell of Table 2 (26 products, two columns) to the print, {(species, column): model - print}."""
        return {(s, i): yields[i].get(s, 0.0) - v[i] for s, v in self.products.items() for i in (0, 1)}

    # -- studies (generators: yield cases, return numbers)
    def loss(self, base, partial=(), pine="pine"):
        """What the open rows cost at the conditions of Table 2: base table against the same with `partial` added terms."""
        less = replace(base, added=partial)
        feeds = {"pine": pine, "straw": "straw"}
        cases = {(r, b): self.biomass(q, feeds[b]) for r, q in (("full", base), ("less", less)) for b in ("pine", "straw")}
        yield list(cases.values())
        out = {}
        for b in ("pine", "straw"):
            feed = sum(v for _, v in self.feeds[feeds[b]])
            out[f"feed_{b}"] = feed
            out[f"total_{b}"] = sum(self.lab.final(cases["less", b]).values())
            out[f"lost_{b}"] = feed - out[f"total_{b}"]
            out[f"residue_{b}"] = self.lab.residue(cases["full", b])
            out[f"residue_printed_{b}"] = self.lab.residue(cases["less", b])
            out[f"gap_{b}"] = out[f"residue_{b}"] - out[f"residue_printed_{b}"]
            out[f"elements_{b}"] = self.lab.residue_elements(cases["full", b])
            out[f"elements_printed_{b}"] = self.lab.residue_elements(cases["less", b])
            out[f"closure_{b}"] = abs(feed - sum(self.lab.final(cases["full", b]).values()))
        out["min_loss"] = min(out[f"{q}_{b}"] for q in ("lost", "gap") for b in ("pine", "straw"))
        return out

    def endings(self, base, table):
        """Residue, cells of Table 2 and Fig. 7 for other endings, {name: added terms of one reaction}."""
        rs = {k: replace(base, added=self.without(add[0][0]) + add) for k, add in table.items()}
        yield [self.biomass(r, b) for r in rs.values() for b in ("pine", "straw")] + [c for r in rs.values() for c in self.line_cases(r, "7")]
        out = {}
        for k, r in rs.items():
            y = [self.lab.final(self.biomass(r, b)) for b in ("pine", "straw")]
            out[k] = {"pine": self.lab.residue(self.biomass(r, "pine")), "straw": self.lab.residue(self.biomass(r, "straw")),
                      "cells": sum(abs(v) <= HALF for v in self.cells(y).values()), "H2": y[0]["H2"], "CH4": y[0]["CH4"],
                      "fig7": self.score(self.line_gap(r, "7"))}
        return out

    def lines(self, base, figs=("7", "8", "10", "12pine", "12straw")):
        """Largest gap and rms to the drawn lines of each figure."""
        yield [c for f in dict.fromkeys(f[:2] if f[:2] in ("10", "12") else f for f in figs) for c in self.line_cases(base, f)]
        return {f: self.score(self.line_gap(base, f)) for f in figs}

    def steep(self, base):
        """Temperature gaps (model - drawn) where the falling lines of Figs. 7 and 8 cross a residue fraction."""
        def case(f, s, b):
            return Case(base, self.feeds[s], float(b), TE_FIG[f])
        yield [case(f, s, b) for f, s, b, _, _ in self.drawn["steep"]]
        out = []
        for f, s, b, tg, T in self.drawn["steep"]:
            c = case(f, s, b)
            roots = find_roots(lambda x: float(self.lab.tg(c, x)) - tg, 100.0, c.TE - 273.15 - 1e-6, n_scan=48)["roots"]
            if len(roots) != 1:
                raise RuntimeError(f"Fig. {f}, {b} K/min: {len(roots)} crossings of {tg}")
            out.append(roots[0] - T)
        return np.array(out)

    def fit(self, fig, numbers, base, shifts=(0.0,)):
        """Least-squares CHAR coefficients of reactions `numbers` from the drawn lines (the residue is linear in them)."""
        added = self.t.added if base.added is None else base.added
        zero = tuple(a for a in added if not (a[0] in numbers and a[1] == "CHAR"))
        r0 = replace(base, added=zero)
        r1 = [replace(base, added=zero + ((k, "CHAR", 1.0),)) for k in numbers]
        yield [c for r in (r0, *r1) for c in self.line_cases(r, fig)]
        y0, d = self.line_gap(r0, fig)
        A = np.array([self.line_gap(r, fig)[0] - y0 for r in r1]).T
        return [np.linalg.lstsq(A, d + s - y0, rcond=None)[0] for s in shifts]

    def table2(self, reading, straw="straw", others=None, pine="pine"):
        """Yields of both biomasses, their cells against Table 2 and the residues; `others` is the reading of the straw."""
        cases = [self.biomass(reading, pine), self.biomass(others or reading, straw)]
        yield cases
        y = [self.lab.final(c) for c in cases]
        c = self.cells(y)
        return {"y": y, "cells": c, "inside": sum(abs(v) <= HALF for v in c.values()), "rms": float(np.sqrt(np.mean([v**2 for v in c.values()]))),
                "margin": min(abs(abs(v) - HALF) for v in c.values()), "residue": [self.lab.residue(q) for q in cases],
                "elements": [self.lab.residue_elements(q) for q in cases]}

    def branch(self, base, sets):
        """Levoglucosan and HMFU of pine and straw per reading in `sets` ({name: rates}) and the cells that return.

        Both products form from cellulose only in the 2017 table, so one cellulose run scales to both columns. A cell
        returns when it lies within HALF of the print, the rule of the whole table.
        """
        cs = {k: Case(replace(base, rates=base.rates + tuple(r)), self.feeds["cellulose"], 80.0, TE_TABLE2) for k, r in sets.items()}
        yield list(cs.values())
        out = {}
        for k, c in cs.items():
            y = self.lab.final(c)
            v = {(s, i): y[s] * self.feeds[b][0][1] for s in ("LVG", "HMFU") for i, b in enumerate(("pine", "straw"))}
            room = {q: HALF - abs(v[q] - self.products[q[0]][q[1]]) for q in v}
            out[k] = {"v": v, "inside": sum(r >= 0 for r in room.values()), "margin": min(abs(r) for r in room.values())}
        return out

    def coefficient_window(self, yields, species, used):
        """Range of the coefficient that returns both printed cells of a product whose yield is proportional to it."""
        lo = [used * (self.products[species][i] - HALF) / yields[i][species] for i in (0, 1)]
        hi = [used * (self.products[species][i] + HALF) / yields[i][species] for i in (0, 1)]
        return max(lo), min(hi)

    def fig14_rms(self, k3, k2, R):
        """Rms gap between the selectivity k3/(k2 + k3) and the line S2 drawn in Fig. 14."""
        return float(np.sqrt(np.mean([(selectivity(T, k3, k2, R) - v)**2 for T, c, v in self.drawn["14"] if c == "S2"])))

    def rate_scan(self, base, lo=0.1, hi=1000.0, n=41):
        """Largest levoglucosan per kg of cellulose over the heating rate (K/min): scan, then the root of the derivative."""
        def cases(x):
            return [Case(base, self.feeds["cellulose"], float(b), TE_TABLE2) for b in 10**np.asarray(x)]
        x = np.linspace(np.log10(lo), np.log10(hi), n)
        yield cases(x)
        y = np.array([self.lab.final(c)["LVG"] for c in cases(x)])
        turns = int((np.diff(np.sign(np.diff(y))) != 0).sum())
        if turns != 1:
            raise RuntimeError(f"{turns} turning points in the scan")
        i = int(np.flatnonzero(np.diff(np.sign(np.diff(y))))[0]) + 1
        z = 0.5 * (x[i - 1] + x[i + 1]) + 0.5 * (x[i + 1] - x[i - 1]) * np.polynomial.chebyshev.chebpts2(9)
        yield cases(z)
        p = np.polynomial.Chebyshev.fit(z, [self.lab.final(c)["LVG"] for c in cases(z)], 8)
        root = find_roots(p.deriv(), x[i - 1], x[i + 1])["roots"]
        if len(root) != 1:
            raise RuntimeError(f"{len(root)} extremes in the refined window")
        return {"beta": float(10**root[0]), "max": float(p(root[0])), "ends": (float(y[0]), float(y[-1]))}

    def window_k3(self, base, nodes=17, feed_half=0.0):
        """Factors on k3/k2 that return each of the four cells (levoglucosan, HMFU; pine, straw): (low, high) of all.

        `feed_half` widens the window by an uncertainty of the cellulose content (the check table uses its half unit).
        """
        g = 1.85 + 1.15 * np.polynomial.chebyshev.chebpts2(nodes)
        A3 = self.t.schemes["2017"][3]
        cs = [Case(replace(base, rates=base.rates + ((3, A3.A * q, A3.n, A3.E),)), self.feeds["cellulose"], 80.0, TE_TABLE2) for q in g]
        yield cs
        lo, hi = [], []
        for s in ("LVG", "HMFU"):
            p = np.polynomial.Chebyshev.fit(g, [self.lab.final(c)[s] for c in cs], nodes - 1)
            for i, b in enumerate(("pine", "straw")):
                v, c = self.products[s][i], self.feeds[b][0][1]
                r = []
                for want in ((v - HALF) / (c + feed_half), (v + HALF) / (c - feed_half)):
                    found = find_roots(lambda q: p(q) - want, 0.7, 3.0)["roots"]
                    if len(found) != 1:
                        raise RuntimeError("window of k3/k2 not found")
                    r.append(found[0])
                lo.append(min(r))
                hi.append(max(r))
        return max(lo), min(hi)

    def curve_change(self, base, rates, names=("cellulose", "pine"), betas=(5.0, 20.0, 80.0)):
        """Largest change of the residue curve (130 to 700 C) when `rates` replace the constants."""
        other = replace(base, rates=base.rates + tuple(rates))
        yield [self.biomass(r, n, b) for r in (base, other) for n in names for b in betas]
        T = np.linspace(130, 700, 2851)
        return {(n, b): float(np.abs(self.lab.tg(self.biomass(base, n, b), T) - self.lab.tg(self.biomass(other, n, b), T)).max())
                for n in names for b in betas}

    def orders(self, theta=0.5, species=("LVG", "HMFU", "XYLAN", "CO"), ns=(200, 400, 800)):
        """Observed order of each final yield of pine for both schemes (self-convergence, three levels)."""
        m = RampMarch(self.t, [self.biomass(Reading(scheme=s), "pine") for s in ("2017", "2018")])
        ends = {n: m.march(n, theta)[1] for n in ns}
        order, step = {}, {}
        for i, s in enumerate(("2017", "2018")):
            for q in species:
                j = m.block[i][m.species[i].index(q)]
                order[s, q] = float(observed_orders(lambda n: ends[n][j], ns)["orders"][-1])
                step[s, q] = float(abs(ends[ns[-1]][j] - ends[ns[-2]][j]) / abs(ends[ns[-1]][j]))
        return {"orders": order, "steps": step, "min": min(order.values()), "max": max(order.values()),
                "roundoff": np.finfo(float).eps * ns[-1] / min(step.values())}


def check_rows(page, ornl_feed, ornl_T, ornl_t):
    """The page's value of every row of data/check_values.csv (a generator study, see :func:`run_studies`)."""
    P, L, t = page, page.lab, page.t
    s17 = t.schemes["2017"]
    out = {}
    B = Reading()
    printed = replace(B, added=())
    for k, b in element_balance(s17, t.formulas).items():
        if not b["closes"]:
            out.update({f"tail_r{k}_{a}": b[a] for a in "CHO" if abs(b[a]) > 1e-9})
            out[f"tail_r{k}_masspct"] = b["mass_pct"]
    out["closed_2018"] = sum(b["closes"] for b in element_balance(t.schemes["2018"], t.formulas).values())
    k1234 = tuple(P.k15[k] for k in (1, 2, 3, 4))
    old = ((2, 1e9, 0, 30000), (3, 4.0, 1, 10000))
    without = P.without
    reads = {
        "r9_08": replace(B, added=without(9) + ((9, "CHAR", 0.9),)), "r9_CO2": replace(B, added=without(9) + ((9, "CHAR", 1.0), (9, "CO2", -0.1))),
        "r2_H2": replace(B, added=without(2) + ((2, "CHAR", 0.61), (2, "H2", 0.2))), "R2": replace(B, R=2.0), "T0_273": replace(B, T0=273.15),
        "hold600": replace(B, hold=600.0), "k23_2015": replace(B, rates=P.k23), "k23_2015_R2": replace(B, rates=P.k23, R=2.0),
        "k1234_2015": replace(B, rates=k1234), "row2k3_2015": replace(B, rates=P.k23, added=P.row2_of_2015()), "k23_2008": replace(B, rates=old),
        "s2018": Reading("2018")}
    ash = {"ash_own": [ash_factor(P.ash[b]) for b in ("pine", "straw")], "ash_AF0": [0.0, 0.0], "ash_AF1": [ash_factor(60.0)] * 2}
    sets = {"completed": B, "printed": printed, "R2": reads["R2"], "s2018": reads["s2018"], **{f"no{k}": replace(B, added=without(k)) for k in (2, 9, 10, 14, 17)},
            **{k: reads[k] for k in ("r9_08", "k23_2015", "row2k3_2015")}}
    touch = {"no2": ("7", "12"), "no9": ("8", "12"), "no10": ("10", "12"), "no14": ("10",), "no17": ("10", "12"), "r9_08": ("8", "12"), "k23_2015": ("7", "12"), "row2k3_2015": ("7", "12")}
    cell = {b: Case(B, P.feeds["cellulose"], float(b), TE_TABLE2) for b in (5, 20, 80)}
    cell.update(k23=Case(replace(B, rates=P.k23), P.feeds["cellulose"], 80.0, TE_TABLE2), k1234=Case(replace(B, rates=k1234), P.feeds["cellulose"], 80.0, TE_TABLE2),
                s2018=Case(Reading("2018"), P.feeds["cellulose"], 80.0, TE_TABLE2))
    grass = P.biomass(Reading("2018"), "grass")
    subs = {"base": P.table2(B), **{k: P.table2(r) for k, r in reads.items()},
            **{k: P.table2(replace(B, rates=ash_rates(t, a[0])), others=replace(B, rates=ash_rates(t, a[1]))) for k, a in ash.items()}}
    subs["loss"] = P.loss(B)
    for k, r in sets.items():
        subs["fig", k] = P.lines(r, [f for f in ("7", "8", "10", "12pine", "12straw") if (f[:2] if f[0] == "1" else f) in touch.get(k, ("7", "8", "10", "12"))])
    subs["window"] = P.window_k3(B, feed_half=HALF)
    subs["f2"], subs["f2k"] = P.fit("7", [2], B), P.fit("7", [2], replace(B, rates=P.k23))
    subs["f9"], subs["f10"], subs["f10R"] = P.fit("8", [9], B), P.fit("10", [10, 17], B, (0.0, -0.003, 0.003)), P.fit("10", [10, 17], replace(B, R=2.0))
    subs["change"] = P.curve_change(B, P.k23)
    live, got = dict(subs), {}
    first = list(cell.values()) + [grass]
    while live:
        wanted = first
        first = []
        for k in list(live):
            try:
                wanted = wanted + next(live[k])
            except StopIteration as stop:
                got[k] = stop.value
                del live[k]
        yield wanted
    base = got["base"]
    for i, b in enumerate(("pine", "straw")):
        out.update({f"{b}_{s}": base["y"][i].get(s) for s in P.products})
        out[f"{b}_residue"] = base["residue"][i]
        out.update({f"{b}_residue_{a}pct": base["elements"][i][a] for a in "CHO"})
        out[f"{b}_residue_printed"], out[f"{b}_lost_printed"] = got["loss"][f"residue_printed_{b}"], got["loss"][f"lost_{b}"]
    out["t2_cells_within_print"], out["t2_rms"] = base["inside"], base["rms"]
    for s, c in (("HMWL", 0.025), ("ACROL", 0.1)):
        out[f"coeff_{s}_lo"], out[f"coeff_{s}_hi"] = P.coefficient_window(base["y"], s, c)
    for k in (*reads, *ash):
        g = got[k]
        for i, b in enumerate(("pine", "straw")):
            out[f"read_{k}_LVG_{b}"], out[f"read_{k}_residue_{b}"] = g["y"][i]["LVG"], g["residue"][i]
            out.update({f"read_{k}_{s}_{b}": g["y"][i][s] for s in ("HMFU", "ALD3", "CH3CHO")})
        out[f"read_{k}_rms"], out[f"read_{k}_cells"] = g["rms"], g["inside"]
    out["read_s2018_LVG_straw_grass"], out["read_s2018_residue_straw_grass"] = L.final(grass)["LVG"], L.residue(grass)
    out["s2018_LVG_per_cellulose"] = L.final(cell["s2018"])["LVG"]
    k_hmfu = 0.25 * t.mass["HMFU"] / t.mass["CELL"]
    for b in (5, 20, 80):
        y = L.final(cell[b])
        out[f"cell_LVG_{b}"], out[f"cell_charpath_{b}"] = y["LVG"], 1 - y["LVG"] - y["HMFU"] / k_hmfu
    out["cell_LVG_80_k23_2015"], out["cell_LVG_80_k1234_2015"] = L.final(cell["k23"])["LVG"], L.final(cell["k1234"])["LVG"]
    out["k3k2_window_lo"], out["k3k2_window_hi"] = got["window"]
    k2, k3 = ((s17[k].A, s17[k].n, s17[k].E) for k in (2, 3))
    n2, n3 = (P.k15[k][1:] for k in (2, 3))
    out["k3k2_2015_over_2017"] = n3[0] / k3[0] * k2[0] / n2[0]
    for T in (600, 700, 800):
        out[f"S2_{T}"], out[f"S2_{T}_2015"] = selectivity(T, k3, k2), selectivity(T, n3, n2)
    out["T_S2_half"] = find_roots(lambda T: selectivity(T, k3, k2) - 0.5, 500, 900)["roots"][0]
    out["T_S2_half_2015"] = find_roots(lambda T: selectivity(T, n3, n2) - 0.5, 500, 900)["roots"][0]
    for k in sets:
        for f, (top, rms) in got["fig", k].items():
            out[f"fig{f}_{k}_max"], out[f"fig{f}_{k}_rms"] = top, rms
    for k in ("completed", "printed", "k23_2015"):
        out.update({f"fig7_{r[0]:g}_{k}": v for r, v in zip(P.drawn["7"], P.line_gap(sets[k], "7")[0])})
        if k != "k23_2015":
            out.update({f"fig8_{r[1]}_{r[0]:g}_{k}": v for r, v in zip(P.drawn["8"], P.line_gap(sets[k], "8")[0])})
            for p, c in zip(P.lignins, P.line_cases(sets[k], "10")):
                out[f"fig10_{p}_700_{k}"], out[f"fig10_{p}_900_{k}"] = L.tg(c, [700, 900])
    for k, (a, b, R) in {"completed": (k3, k2, R_CAL), "R2": (k3, k2, 2.0), "k23_2015": (n3, n2, R_CAL), "k23_2015_R2": (n3, n2, 2.0)}.items():
        out[f"fig14_{k}_rms"] = P.fig14_rms(a, b, R)
    out["fit_r2_CHAR"], out["fit_r2_CHAR_k23_2015"], out["fit_r9_CHAR"] = got["f2"][0][0], got["f2k"][0][0], got["f9"][0][0]
    for tag, x in zip(("", "_lo", "_hi", "_R2"), (*got["f10"], got["f10R"][0])):
        out[f"fit_r10_CHAR{tag}"], out[f"fit_r17_CHAR{tag}"] = x
    for tag, power in (("orig", 0), ("mod", 1)):
        slow = tuple((k, r.A * ornl_T**power, r.n, r.E) for k, r in t.schemes["2018"].items() if t.phase[r.reactant] == "trapped")
        g = group_totals(t, isothermal_batch(t, Reading("2018", rates=slow), ornl_feed, ornl_T, ornl_t))
        out.update({f"ornl_batch_{tag}_{a}": g[b] for a, b in (("gas", "gas"), ("liquid", "liquid"), ("solid", "solid"), ("meta", "trapped"))})
    for (n, b), v in got["change"].items():
        out[f"tg_{'cell' if n == 'cellulose' else n}_{b:g}_k23_2015"] = v
    return out


# ---------------------------------------------------------------- claim studies: numbers of the page, with the defect as argument
LIGNIN_PRODUCTS = ("HMWL", "ACROL", "PHENOL", "ANISOLE", "COUMARYL", "FE2MACR")
ENDINGS = {
    "0.61 CHAR + 0.2 G{H2} (this page)": ((2, "CHAR", 0.61), (2, "G_H2", 0.2)),
    "0.51 CHAR + 0.1 G{CH4}": ((2, "CHAR", 0.51), (2, "G_CH4", 0.1)),
    "0.41 CHAR + 0.1 G{C2H4}": ((2, "CHAR", 0.41), (2, "G_C2H4", 0.1)),
    "0.61 CHAR + 0.2 H2": ((2, "CHAR", 0.61), (2, "H2", 0.2)),
    "0.56 CHAR + 0.05 CH4 + 0.1 G{H2}": ((2, "CHAR", 0.56), (2, "CH4", 0.05), (2, "G_H2", 0.1)),
    "0.51 CHAR + 0.1 CH4": ((2, "CHAR", 0.51), (2, "CH4", 0.1))}
TRAPPED = tuple(ENDINGS)[:3]  # the endings whose hydrogen stays trapped


def study_balance(P, rows1415, edits17=(), edits18=(), edit15=None, added=None):
    """Element balances of the typed tables."""
    yield []
    f = P.t.formulas
    printed = element_balance(P.t.scheme(Reading(added=(), edits=edits17)), f)
    full = element_balance(P.t.scheme(Reading(added=added, edits=edits17)), f)
    later = element_balance(P.t.scheme(Reading("2018", edits=edits18)), f)
    old = [Reaction(r.reactant, {**r.products, **(edit15 or {}).get(k, {})}, r.A, r.n, r.E) for k, r in rows1415.items()]
    old = element_balance(dict(enumerate(old)), f)
    size = {k: max(abs(b[a]) for a in "CHO") for k, b in printed.items()}
    out = {"open_rows": ", ".join(str(k) for k, b in printed.items() if not b["closes"]),
           "closed_printed": sum(b["closes"] for b in printed.values()), "closed_completed": sum(b["closes"] for b in full.values()),
           "closed_2018": sum(b["closes"] for b in later.values()), "closed_1415": sum(b["closes"] for b in old.values()),
           "closed_residual_max": max([v for k, v in size.items() if k not in (2, 9, 10, 14, 17)] + [max(abs(b[a]) for a in "CHO") for b in later.values()]),
           "r9_oxygen_excess": -printed[9]["O"]}
    out.update({f"missing_pct_r{k}": printed[k]["mass_pct"] for k in (2, 9, 10, 14, 17)})
    own = {s: v for s, v in P.t.scheme(Reading(added=(), edits=edits17))[2].products.items() if v}
    out.update(row2_terms=len(own), row2_differ=sum(v != rows1415[2015, 2].products.get(s, 0.0) for s, v in own.items()),
               row2_differ_2014=sum(v != rows1415[2014, 2].products.get(s, 0.0) for s, v in own.items()))
    return out


def study_totals(rows):
    """Sum of the three group totals that Table 2 prints: `rows` = ((pine, straw), ...)."""
    yield []
    pine, straw = (float(sum(r[i] for r in rows)) for i in (0, 1))
    return {"table2_total_pine": pine, "table2_total_straw": straw, "table2_total_min": min(pine, straw)}


def study_loss(P, char, elements, base=Reading(), partial=()):
    """What the open rows cost at the conditions of Table 2.

    `char` = printed CHAR of pine and straw, `elements` = {C, H, O: its printed content in %, (pine, straw)}.
    """
    r = yield from P.loss(base, partial)
    out = {f"{q}_{b}": r[f"{q}_{b}"] for q in ("lost", "gap", "residue", "residue_printed") for b in ("pine", "straw")}
    out.update(loss_min=r["min_loss"], closure_max=max(r["closure_pine"], r["closure_straw"]))
    for i, b in enumerate(("pine", "straw")):
        out[f"char_diff_{b}"], out[f"char_diff_printed_{b}"] = r[f"residue_{b}"] - char[i], r[f"residue_printed_{b}"] - char[i]
        out.update({f"{n}_{a}_{b}": r[f"{q}_{b}"][a] for n, q in (("comp", "elements"), ("comp_printed", "elements_printed")) for a in "CHO"})
    # how much closer the completed scheme comes to each printed element content, in % of the residue
    out["closer"] = {(a, b): abs(out[f"comp_printed_{a}_{b}"] - elements[a][i]) - abs(out[f"comp_{a}_{b}"] - elements[a][i])
                     for a in "CHO" for i, b in enumerate(("pine", "straw"))}
    # a printed content can be off by HALF, so a smaller advantage than 2 HALF does not decide
    out["comp_closer"] = sum(v > 2 * HALF for v in out["closer"].values())
    out["comp_closer_margin"] = min(abs(v - 2 * HALF) for v in out["closer"].values())
    return out


def study_gas_constant(P, base=Reading(), R=2.0):
    """The loss and the missing residue of pine with another gas constant, and their largest change."""
    a = yield from P.loss(base)
    b = yield from P.loss(replace(base, R=R))
    return {"R2_lost_pine": b["lost_pine"], "R2_gap_pine": b["gap_pine"], "R2_change_max": max(abs(b[k] - a[k]) for k in ("lost_pine", "gap_pine"))}


def study_feed(P, base=Reading(), feed="pine_p2876"):
    """The pine composition of p. 2876 in place of that of Table 2."""
    r = yield from P.loss(base, pine=feed)
    y = yield from P.table2(replace(base, rates=base.rates + P.k23), pine=feed)
    return {"lost_p2876": r["lost_pine"], "lvg_k23_p2876": y["y"][0]["LVG"], "phenol_p2876": y["y"][0]["PHENOL"]}


def study_endings(P, base=Reading(), trapped=TRAPPED):
    """How the residue moves over other endings of reaction 2 that close the balance."""
    r = yield from P.endings(base, ENDINGS)
    p = yield from P.loss(base)
    ref = r[TRAPPED[0]]
    gaps = [v["pine"] - p["residue_printed_pine"] for v in r.values()]
    return {"end_trapped_max": max(abs(r[k][b] - ref[b]) for k in trapped for b in ("pine", "straw")),
            "end_gap_lo": min(gaps), "end_gap_hi": max(gaps), "table": r}


def study_lines(P, base=Reading(), printed=None):
    """Largest gaps to the drawn lines, completed and as printed."""
    a = yield from P.lines(base)
    b = yield from P.lines(printed or replace(base, added=()))
    s = yield from P.steep(base)
    u = yield from P.steep(printed or replace(base, added=()))
    names = {"7": "fig7", "8": "fig8", "10": "fig10", "12pine": "fig12_pine", "12straw": "fig12_straw"}
    out = {f"{n}_max": a[f][0] for f, n in names.items()}
    out.update({f"{n}_printed_max": b[f][0] for f, n in names.items()})
    out.update(lines_max=max(a[f][0] for f in ("7", "8", "10")), steep_max=float(np.abs(s).max()), steep_printed_max=float(np.abs(u).max()))
    return out


def error_needed(printed, mid, lo, error=0.003):
    """Smallest reading error at which every printed coefficient lies inside its range (the range is linear in the error)."""
    return max(abs(p - m) / (abs(m - low) / error) for p, m, low in zip(printed, mid, lo))


def study_fit(P, base=Reading(), R=2.0):
    """CHAR coefficients that the drawn lines ask for; those of reactions 10 and 17 also with a second gas constant `R`."""
    two = yield from P.fit("7", [2], base, (0.0, -0.003, 0.003))
    two_k23 = yield from P.fit("7", [2], replace(base, rates=base.rates + P.k23), (0.0, -0.003, 0.003))
    mid2, lo2 = yield from P.fit("10", [10, 17], replace(base, R=R), (0.0, -0.003))
    mid, lo, hi = yield from P.fit("10", [10, 17], base, (0.0, -0.003, 0.003))
    nine, = yield from P.fit("8", [9], base)
    return {"fit_r10": mid[0], "fit_r10_lo": lo[0], "fit_r10_hi": hi[0], "fit_r10_margin": min(5.735 - lo[0], hi[0] - 5.735),
            "fit_r17": mid[1], "fit_r17_lo": lo[1], "fit_r17_hi": hi[1], "fit_r17_margin": min(4.5 - lo[1], hi[1] - 4.5),
            "fit_r9": nine[0], "fit_r9_dev": abs(nine[0] - 1.0),
            "fit_error_needed": error_needed((5.735, 4.5), mid, lo), "fit_error_needed_R2": error_needed((5.735, 4.5), mid2, lo2),
            "fit_r10_R2": mid2[0], "fit_r17_R2": mid2[1],
            **{f"fit_r2{t}{e}": x[0] for t, f in (("", two), ("_k23", two_k23)) for e, x in zip(("", "_lo", "_hi"), f)}}


def study_products(P, base=Reading(), k23=None):
    """Table 2 cell by cell: the lignin and tannin products, and the counts of four readings."""
    k23 = P.k23 if k23 is None else k23
    a = yield from P.table2(base)
    b = yield from P.table2(replace(base, added=()))
    c = yield from P.table2(replace(base, rates=base.rates + k23))
    d = yield from P.table2(replace(base, rates=base.rates + k23, added=P.row2_of_2015()))
    lig = [HALF - abs(a["cells"][s, i]) for s in LIGNIN_PRODUCTS for i in (0, 1)]
    out = {"lignin_cells": sum(v >= 0 for v in lig), "lignin_margin": min(lig), "cells_completed": a["inside"], "cells_printed": b["inside"],
           "cells_k23": c["inside"], "cells_row2k3": d["inside"], "cells_margin": min(q["margin"] for q in (a, b, c, d))}
    for s, n in (("ACROL", "acrolein"), ("HMWL", "hmwl")):
        used = dict((q[1], q[2]) for q in P.t.added if q[0] == 14)[s]
        out[f"{n}_pine"], out[f"{n}_straw"] = a["y"][0][s], a["y"][1][s]
        out[f"{n}_coeff_lo"], out[f"{n}_coeff_hi"] = P.coefficient_window(a["y"], s, used)
    out["tables"] = {"completed": a, "printed": b, "k23": c, "row2k3": d}
    return out


def study_branch(P, base=Reading(), k23=None, k15=None, R=2.0):
    """Levoglucosan and HMFU against Table 2, with the constants of Table 1 and with those of 2015 (also with a second gas constant `R`)."""
    from itertools import combinations
    k15 = k15 or P.k15
    sets = {q: tuple(k15[k] for k in q) for n in range(5) for q in combinations((1, 2, 3, 4), n)}
    sets["k23"] = P.k23 if k23 is None else k23
    r = yield from P.branch(base, sets)
    r2 = yield from P.branch(replace(base, R=R), {"k23": sets["k23"]})
    lo, hi = yield from P.window_k3(base)
    own = [ash_factor(P.ash[b]) for b in ("pine", "straw")]
    h = yield from P.table2(replace(base, rates=base.rates + ash_rates(P.t, own[0])), others=replace(base, rates=base.rates + ash_rates(P.t, own[1])))
    v0, v = r[()]["v"], r["k23"]["v"]
    full = [q for q in sets if q != "k23" and r[q]["inside"] == 4]
    s = P.t.scheme(base)
    out = {"lvg_pine": v0["LVG", 0], "lvg_straw": v0["LVG", 1], "hmfu_pine": v0["HMFU", 0], "hmfu_straw": v0["HMFU", 1], "branch_inside_t1": r[()]["inside"], "branch_margin_t1": r[()]["margin"],
           "lvg_k23_pine": v["LVG", 0], "lvg_k23_straw": v["LVG", 1], "hmfu_k23_pine": v["HMFU", 0], "hmfu_k23_straw": v["HMFU", 1], "branch_inside_k23": r["k23"]["inside"], "branch_margin_k23": r["k23"]["margin"],
           "subsets_returning": len(full), "subset_margin": min(r[q]["margin"] for q in sets if q != "k23"), "k3k2_lo": lo, "k3k2_hi": hi, "k3k2_2015": k15[3][1] / s[3].A * s[2].A / k15[2][1],
           "lvg_ash_pine": h["y"][0]["LVG"], "lvg_ash_straw": h["y"][1]["LVG"], "lvg_k1234_pine": r[(1, 2, 3, 4)]["v"]["LVG", 0],
           "lvg_k23_R2_pine": r2["k23"]["v"]["LVG", 0], "lvg_k23_R2_straw": r2["k23"]["v"]["LVG", 1], "branch_inside_k23_R2": r2["k23"]["inside"], "branch_margin_k23_R2": r2["k23"]["margin"]}
    out["subsets"] = {q: r[q] for q in sets if q != "k23"}
    out["full"] = full
    return out


def study_single(P, base=Reading()):
    """Levoglucosan of pine over single choices that the article does not print, and over the heating rate."""
    alone = {"R = 2.0": replace(base, R=2.0), "start at 273.15 K": replace(base, T0=273.15), "hold of 600 s": replace(base, hold=600.0),
             "ash factor 0": replace(base, rates=ash_rates(P.t, 0.0) + base.rates), "ash factor of 0.7 % ash": replace(base, rates=ash_rates(P.t, ash_factor(0.7)) + base.rates),
             "ash factor 1": replace(base, rates=ash_rates(P.t, 1.0) + base.rates)}
    cs = {k: P.biomass(r, "pine") for k, r in alone.items()}
    yield list(cs.values())
    v = {k: P.lab.final(c)["LVG"] for k, c in cs.items()}
    scan = yield from P.rate_scan(base)
    v["best heating rate, 0.1 to 1000 K/min"] = 41.7 * scan["max"]
    return {"single_max": max(v.values()), "rate_max_per_cellulose": scan["max"], "values": v}


def study_later(P, rates=()):
    """Levoglucosan of the 2018 scheme at the conditions of Table 2."""
    late = Reading("2018", rates=tuple(rates))
    a = yield from P.table2(late)
    g = yield from P.table2(late, straw="grass")
    return {"lvg18_pine": a["y"][0]["LVG"], "lvg18_straw": a["y"][1]["LVG"], "lvg18_grass": g["y"][1]["LVG"]}


def study_weight(P, rates=None):
    """How much the residue curves of cellulose and pine change when two constants of cellulose are replaced."""
    r = yield from P.curve_change(Reading(), P.k23 if rates is None else rates)
    return {f"curve_{n}": max(v for (m, _), v in r.items() if m == n) for n in ("cellulose", "pine")}


def study_orders(P, theta=0.5):
    """Observed orders of the march."""
    yield []
    r = P.orders(theta)
    return {"order_min": r["min"], "order_max": r["max"], "order_roundoff": r["roundoff"]}


def study_routes(P, rows, texts, march=Reading()):
    """The march (with `march` changes, in the march only) against LSODA in moles: pine and straw, printed and completed."""
    rs = {"printed": replace(march, added=()), "completed": march}
    yield [P.biomass(r, b) for r in rs.values() for b in ("pine", "straw")]
    gap, own = 0.0, {}
    for k, r in rs.items():
        extra = {} if k == "printed" else {n: "".join(f" + {c:g} {s}" for q, s, c in P.t.added if q == n) for n in range(1, 30)}
        typed = [(a, p + extra.get(n, ""), A, m, E) for n, a, p, A, m, E in rows]
        for b in ("pine", "straw"):
            y = molar_route(typed, texts, dict(P.feeds[b]), 80.0, TE_TABLE2)
            z = P.lab.final(P.biomass(r, b))
            own[k, b] = {"total": sum(y.values()), "residue": sum(v for s, v in y.items() if P.t.is_residue(s)), "LVG": y["LVG"]}
            gap = max([gap] + [abs(z[s] / y[s] - 1) for s in P.products if y.get(s, 0) > 0] + [abs(P.lab.residue(P.biomass(r, b)) / own[k, b]["residue"] - 1)])
    return {"route_gap": gap, "own": own}


def study_ornl(P, feed, T, t, factor=1.0, big=100.0):
    """Total solids of the batch run of the ORNL report with its Table 9, and with the prefactor of reaction 17 times `big`."""
    yield []
    r = P.t.schemes["2018"][17]
    ga, gb = (group_totals(P.t, isothermal_batch(P.t, Reading("2018", rates=((17, r.A * x, r.n, r.E),)), feed, T, t)) for x in (factor, factor * big))
    return {"ornl_solids": ga["solid"] + ga["trapped"], "ornl_solids_100": gb["solid"] + gb["trapped"]}


def study_fig14(P, rates=None, R=(R_CAL, 2.0)):
    """Rms gap between the drawn selectivity to levoglucosan and the constants, for two values of the gas constant."""
    yield []
    s = P.t.schemes["2017"]
    k2, k3 = rates or ((s[2].A, s[2].n, s[2].E), (s[3].A, s[3].n, s[3].E))
    return {"fig14_rms": P.fig14_rms(k3, k2, R[0]), "fig14_rms_R2": P.fig14_rms(k3, k2, R[1])}
