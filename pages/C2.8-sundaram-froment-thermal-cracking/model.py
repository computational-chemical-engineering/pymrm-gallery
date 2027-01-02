"""Sundaram and Froment (1977): molecular schemes of thermal cracking and an isothermal plug flow.

Model code of gallery page C2.8. The table arithmetic (Arrhenius lines, two-point lines,
half-units of a printed digit) knows nothing about the reactor; the reactor takes any
molecular scheme built from printed reaction strings.

Contents
--------
R_KCAL, R_GAS, MOLAR_MASS, atoms
    Gas constants (kcal/(mol K), l atm/(mol K)), IUPAC atomic masses, the C and H content
    of a species name.
arrhenius, half_ulp, half_units, se_deviation, two_point_line, implied_k775,
apparent_energy, vant_hoff_energy
    Arithmetic on the printed tables.
parse_reaction, Scheme
    A molecular scheme from printed reaction strings: stoichiometry, rate constants and
    the rate laws (first order in the first reactant; second order for a dagger, units
    l/(mol s); a reversible step subtracts the products over K_c).
Feed
    Molar feed of hydrocarbons and steam at a temperature and pressure.
PlugFlow
    Isothermal, isobaric plug flow in the equivalent reactor volume V_e: first-order
    upwind on a unit coordinate ``V_e = L xi`` solved by ``pymrm.newton``.
march
    The same balances integrated by ``scipy.integrate.solve_ivp`` (Radau), the
    independent route.
closed_form_irreversible, quadrature_reversible, equilibrium_conversion
    Reaction 1 of ethane model III alone, in closed form.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.integrate import quad, solve_ivp

from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div,
                   newton)
from pymrm.checks import residual_check

R_KCAL = 8.314462618 / 4184.0          # kcal/(mol K), CODATA J/(mol K) over 4184 J/kcal
R_GAS = 8.314462618 / 101.325          # l atm/(mol K)
T_ZERO = 273.15                        # K at 0 degC
MOLAR_MASS = {"C": 12.011, "H": 1.008, "O": 15.999}   # g/mol, IUPAC abridged


def kelvin(t_c):
    """Temperature in K from degC."""
    return np.asarray(t_c, dtype=float) + T_ZERO


def atoms(species):
    """``(n_C, n_H)`` of a species name such as ``C2H6``, ``i-C4H10`` or ``C6+``.

    The C6 lump carries no hydrogen (part I p. 605: "The amount of hydrogen in the
    C6-compound is neglected"); water is ``H2O``.
    """
    if species == "H2O":
        return 0, 2
    core = re.sub(r"^[a-z0-9]+-", "", species).rstrip("+")
    m = re.fullmatch(r"(?:C(\d*))?(?:H(\d*))?", core)
    if m is None or not core:
        raise ValueError(f"cannot read the formula of {species!r}")
    n_c = 0 if m.group(1) is None else int(m.group(1) or 1)
    n_h = 0 if m.group(2) is None else int(m.group(2) or 1)
    return n_c, n_h


def molar_mass(species):
    """Molar mass (g/mol) from the formula."""
    if species == "H2O":
        return 2 * MOLAR_MASS["H"] + MOLAR_MASS["O"]
    n_c, n_h = atoms(species)
    return n_c * MOLAR_MASS["C"] + n_h * MOLAR_MASS["H"]


# -- table arithmetic -----------------------------------------------------------------

def arrhenius(A, E, t_c, R=R_KCAL):
    """``k = A exp(-E/(R T))`` with E in kcal/mol and t in degC."""
    return float(A) * np.exp(-float(E) / (R * kelvin(t_c)))


def half_ulp(s):
    """Half a unit in the last printed place of a number written as a string."""
    m, _, e = str(s).strip().lower().partition("e")
    dec = len(m.split(".")[1]) if "." in m else 0
    return 0.5 * 10.0 ** (-dec) * 10.0 ** (int(e) if e else 0)


def half_units(x, s):
    """``(x - printed)`` in half-units of the last printed digit of the string ``s``."""
    return (float(x) - float(s)) / half_ulp(s)


def se_deviation(A, E, t_c, k, t, R=R_KCAL):
    """Deviation of an Arrhenius line from an estimate, in standard errors ``SE = k/t``."""
    k, t = float(k), float(t)
    return (arrhenius(A, E, t_c, R) - k) / (k / t)


def two_point_line(k_a, t_a, k_b, t_b, R=R_KCAL):
    """``(E, A)`` of the Arrhenius line through two estimates."""
    inv_a, inv_b = 1.0 / kelvin(t_a), 1.0 / kelvin(t_b)
    E = R * np.log(float(k_b) / float(k_a)) / (inv_a - inv_b)
    return float(E), float(float(k_a) * np.exp(E * inv_a / R))


def implied_k775(A, E, k800, k825, R=R_KCAL, t_c=(775.0, 800.0, 825.0)):
    """The 775 degC estimate an unweighted least-squares line in ln k through 775, 800,
    825 degC must have had: its residuals sum to zero."""
    inv = 1.0 / kelvin(np.asarray(t_c, dtype=float))
    ln_k = 3 * np.log(float(A)) - float(E) / R * inv.sum() - np.log(float(k800)) - np.log(float(k825))
    return float(np.exp(ln_k))


def apparent_energy(ks, Es):
    """Apparent activation energy of a sum of parallel rates ``sum k_i E_i / sum k_i``."""
    ks, Es = np.asarray(ks, dtype=float), np.asarray(Es, dtype=float)
    return float((ks * Es).sum() / ks.sum())


def vant_hoff_energy(t_c, Kc, R=R_KCAL):
    """``dU = -R d ln K_c / d(1/T)`` by least squares over the tabulated temperatures."""
    slope = np.polyfit(1.0 / kelvin(t_c), np.log(np.asarray(Kc, dtype=float)), 1)[0]
    return float(-R * slope)


# -- molecular schemes ----------------------------------------------------------------

def parse_reaction(text):
    """``(reactants, products, reversible)`` of a printed reaction such as
    ``2C3H6 -> 0.5C6 + 3CH4`` or ``C2H6 = C2H4 + H2``; sides are lists of
    ``(coefficient, species)``."""
    reversible = "=" in text and "->" not in text
    left, right = re.split(r"\s*(?:->|=)\s*", text.strip())

    def side(s):
        out = []
        for term in re.split(r"\s+\+\s+", s.strip()):
            # a species may carry a name prefix (i-, n-, 1-, 2-): "1-C4H8" is not 1 x "-C4H8"
            m = re.fullmatch(r"(\d*\.?\d*)\s*((?:[a-z0-9]+-)?[A-Z]\S*)", term.strip())
            out.append((float(m.group(1)) if m.group(1) else 1.0, m.group(2)))
        return out

    return side(left), side(right), reversible


def _require_two_reactants(reaction, dagger, reactants):
    """Raise ValueError for a second-order (dagger) step without exactly two reactant terms."""
    if dagger and len(reactants) != 2:
        raise ValueError(f"second-order step {reaction!r} needs two reactant terms; write 2A as A + A")


class Scheme:
    """A molecular reaction scheme from printed reaction strings and Arrhenius parameters.

    Rate laws (part I Table 1 for ethane; for the others read from the units of A, as the
    papers print rate equations only for ethane and iso-butane): a step without a dagger
    is first order in its first reactant, ``r = k C_a``, also for ``2C3H6 -> ...``; a
    dagger step is ``r = k C_a C_b`` and needs exactly two reactant terms (write ``2A`` as
    ``A + A``, otherwise a ValueError is raised); a reversible step is
    ``r = k (C_a - prod C_p / K_c)`` with each product counted once whatever its coefficient.

    Parameters
    ----------
    reactions : sequence of str
        Printed reactions.
    A, E : sequence of float
        Frequency factors (1/s or l/(mol s)) and activation energies (kcal/mol).
    dagger : sequence of bool
        Second-order steps.
    Kc : dict, optional
        ``{reaction string: K_c (mol/l)}`` for the reversible steps; a reversible step
        missing here is treated as irreversible only if ``reverse=False``.
    reverse : bool or sequence of bool, optional
        Keep the reverse term of each reversible step.
    R : float, optional
        Gas constant in kcal/(mol K) of the Arrhenius law.
    """

    def __init__(self, reactions, A, E, dagger, Kc=None, reverse=True, R=R_KCAL):
        self.R = float(R)
        self.reactions = list(reactions)
        self.A = np.asarray(A, dtype=float)
        self.E = np.asarray(E, dtype=float)
        self.dagger = np.asarray(dagger, dtype=bool)
        parsed = [parse_reaction(r) for r in self.reactions]
        species = []
        for reac, prod, _ in parsed:
            for _, s in reac + prod:
                if s not in species:
                    species.append(s)
        self.species = species
        n_r, n_s = len(parsed), len(species)
        self.nu = np.zeros((n_r, n_s))
        self.first = []          # species index of the first-order (or both) reactant(s)
        self.prod_idx = []
        rev = np.broadcast_to(np.asarray(reverse, dtype=bool), (n_r,))
        self.inv_Kc = np.zeros(n_r)
        for i, (reac, prod, reversible) in enumerate(parsed):
            for c, s in reac:
                self.nu[i, species.index(s)] -= c
            for c, s in prod:
                self.nu[i, species.index(s)] += c
            _require_two_reactants(self.reactions[i], self.dagger[i], reac)
            idx = [species.index(s) for _, s in reac]
            self.first.append(idx[:2] if self.dagger[i] else idx[:1])
            self.prod_idx.append([species.index(s) for _, s in prod])
            if reversible and rev[i]:
                self.inv_Kc[i] = 1.0 / float(Kc[self.reactions[i]])
        self.atoms = np.array([atoms(s) for s in species], dtype=float).T   # (2, n_s)
        self.M = np.array([molar_mass(s) for s in species])

    def index(self, species):
        return self.species.index(species)

    def element_imbalance(self):
        """C and H gained per unit extent of each reaction, shape ``(n_r, 2)``."""
        return self.nu @ self.atoms.T

    def rate_constants(self, t_c):
        return self.A * np.exp(-self.E / (self.R * kelvin(t_c)))

    def rates(self, C, k):
        """Rates ``(..., n_r)`` in mol/(l s) from concentrations ``(..., n_s)`` in mol/l."""
        r = []
        for i in range(len(self.reactions)):
            fwd = np.prod([C[..., j] for j in self.first[i]], axis=0)
            if self.inv_Kc[i]:
                fwd = fwd - self.inv_Kc[i] * np.prod([C[..., j] for j in self.prod_idx[i]], axis=0)
            r.append(k[i] * fwd)
        return np.stack(r, axis=-1)


class Feed:
    """Hydrocarbon feed with steam dilution at an isothermal, isobaric condition.

    Parameters
    ----------
    scheme : Scheme
    mass : dict
        Hydrocarbon mass flow per species (any consistent unit per second, here kg/s or
        g/s; converted with the molar masses in g/mol).
    dilution : float
        kg steam per kg hydrocarbon.
    t_c, P : float
        Temperature (degC) and total pressure (atm).
    mass_unit : float, optional
        Grams per unit of ``mass`` (1 for g/s).
    """

    def __init__(self, scheme, mass, dilution, t_c, P, mass_unit=1.0):
        self.scheme, self.t_c, self.P = scheme, float(t_c), float(P)
        self.F0 = np.zeros(len(scheme.species))
        for s, m in mass.items():
            self.F0[scheme.index(s)] = m * mass_unit / molar_mass(s)
        self.m_hc = sum(mass.values()) * mass_unit                    # g/s
        self.steam = dilution * self.m_hc / molar_mass("H2O")         # mol/s
        self.Ft0 = self.F0.sum() + self.steam
        self.C_tot = self.P / (R_GAS * kelvin(t_c))                   # mol/l
        self.k = scheme.rate_constants(t_c)

    def concentrations(self, F):
        Ft = F.sum(axis=-1, keepdims=True) + self.steam
        return F / Ft * self.C_tot

    def rates(self, F):
        return self.scheme.rates(self.concentrations(F), self.k)

    def source(self, F):
        """``dF/dV_e = nu^T r`` (mol/(s l))."""
        return self.rates(F) @ self.scheme.nu

    def wt_pct(self, F, species):
        """Mass yield of a species in % of the hydrocarbon mass fed (steam excluded)."""
        j = self.scheme.index(species)
        return 100.0 * F[..., j] * self.scheme.M[j] / self.m_hc

    def conversion(self, F, species):
        j = self.scheme.index(species)
        return 1.0 - F[..., j] / self.F0[j]


class PlugFlow:
    """Isothermal, isobaric plug flow in the equivalent reactor volume.

    ``dF/dV_e = nu^T r(C)`` (part I eq. 19) on ``V_e = L xi``, ``xi`` in [0, 1], with the
    flows scaled by the total feed ``F_t0`` (unknowns of order one; pitfall P7) and one more
    field, the cumulative extent of reaction ``track``. State layout ``(n, n_s + 1)``:
    position first, fields last. First-order upwind convection, solved by ``pymrm.newton``.

    Parameters
    ----------
    feed : Feed
    n : int
        Number of cells.
    track : int, optional
        Reaction whose cumulative extent is carried as the last field.
    """

    def __init__(self, feed, n=2000, track=0):
        self.feed, self.track = feed, int(track)
        self.ns = len(feed.scheme.species)
        self.shape = (int(n), self.ns + 1)
        self.xi_f = np.linspace(0.0, 1.0, self.shape[0] + 1)
        self.xi_c = 0.5 * (self.xi_f[:-1] + self.xi_f[1:])
        u_in = np.append(feed.F0 / feed.Ft0, 0.0)
        # xi = 0, outward normal -xi: the feed enters, u = u_in   -> a = 0, b = 1, d = u_in
        # xi = 1, outward normal +xi: pure convective outlet, nothing imposed
        self.bc = ({"a": 0.0, "b": 1.0, "d": u_in}, {"outflow": True})
        self.u_in = u_in
        self._build_operators()
        self.u = np.tile(u_in, (self.shape[0], 1))
        self.L = None

    def _build_operators(self):
        # velocity 1 in the unit coordinate; nu = 0: Cartesian (the volume coordinate)
        conv_mat, conv_bc = construct_convflux_upwind(self.shape, self.xi_f, self.xi_c,
                                                      self.bc, v=1.0, axis=0)
        div_mat = construct_div(self.shape, self.xi_f, nu=0, axis=0)
        self.jac_const = div_mat @ conv_mat
        self.g_const = (div_mat @ conv_bc).toarray().reshape(-1, 1)
        # the source of a cell reads that cell's fields only: the default stencil
        # (last axis coupled in full) gives one (n_s + 1)^2 block per cell
        self.numjac = NumJac(self.shape)

    def reaction(self, u, L):
        """``L (nu^T r, r_track) / F_t0`` from the scaled state, shape ``(n, n_s + 1)``."""
        F = u[..., :self.ns] * self.feed.Ft0
        r = self.feed.rates(F)
        src = np.concatenate([r @ self.feed.scheme.nu, r[..., self.track:self.track + 1]], axis=-1)
        return L * src / self.feed.Ft0

    def residual(self, u, L):
        g_rxn, jac_rxn = self.numjac(lambda v: self.reaction(v, L), u.reshape(self.shape))
        g = self.g_const + self.jac_const @ u.reshape((-1, 1)) - g_rxn.reshape((-1, 1))
        return g, self.jac_const - jac_rxn

    def solve(self, L, maxfev=50):
        """Newton from the last state (a warm start).

        Raises RuntimeError when it does not converge or ends at negative flows, and pymrm's
        NewtonBreakdown for a singular Jacobian. After an error the state and ``L`` of the last
        converged call are kept. From the feed state this can happen at a high conversion:
        call it first at a thousandth of the volume, then double the volume."""
        res = newton(self.residual, self.u.copy(), args=(float(L),), maxfev=maxfev,
                     tol=1e-11, stagnation=True)
        if not res.success:
            raise RuntimeError(f"PlugFlow.solve at L = {L}: {res.message}")
        u = res.x.reshape(self.shape)
        if u[:, :self.ns].min() < -1e-6:      # flows in units of F_t0
            raise RuntimeError(f"PlugFlow.solve at L = {L}: converged to negative flows; "
                               "call solve at a small volume first and double the volume")
        self.u, self.L, self.result = u, float(L), res
        return self

    def backward_error(self):
        return residual_check(lambda v: self.residual(v, self.L), self.u.reshape(-1))["backward_error"]

    def outlet(self):
        """``(F (mol/s), extent of reaction track (mol/s))`` on the outlet face."""
        _, _, u_out, _ = compute_boundary_values(self.u, self.xi_f, self.xi_c, self.bc, axis=0)
        u_out = np.asarray(u_out, dtype=float).ravel() * self.feed.Ft0
        return u_out[:self.ns], u_out[self.ns]


def march(feed, V_end, track=0, rtol=1e-12, dense=False):
    """The plug-flow balances integrated in V_e by ``solve_ivp`` (Radau).

    Returns ``(F, extent)`` at ``V_end`` or, with ``dense=True``, the ``OdeResult``
    whose ``sol(V)`` gives the scaled state ``(F, extent) / F_t0``.
    """
    nu = feed.scheme.nu

    def rhs(_, u):
        r = feed.rates(u[:-1] * feed.Ft0)
        return np.append(r @ nu, r[track]) / feed.Ft0

    u0 = np.append(feed.F0 / feed.Ft0, 0.0)
    sol = solve_ivp(rhs, (0.0, float(V_end)), u0, method="Radau", rtol=rtol,
                    atol=rtol * 1e-2, dense_output=dense)
    if not sol.success:
        raise RuntimeError(f"march to V_e = {V_end}: {sol.message}")
    if dense:
        return sol
    u = sol.y[:, -1] * feed.Ft0
    return u[:-1], u[-1]


# -- reaction 1 alone ---------------------------------------------------------------------

def closed_form_irreversible(feed, k1, X, j_ethane=0, expansion=True):
    """``V_e(X)`` of ``C2H6 -> C2H4 + H2`` alone, irreversible, first order.

    ``expansion=False`` drops the change in mole number (``F_t`` held at ``F_t0``).
    """
    F10 = feed.F0[j_ethane]
    if not expansion:
        return float(feed.Ft0 * np.log(1.0 / (1.0 - X))) / (k1 * feed.C_tot)
    return float((feed.Ft0 + F10) * np.log(1.0 / (1.0 - X)) - F10 * X) / (k1 * feed.C_tot)


def quadrature_reversible(feed, k1, Kc1, X, j_ethane=0):
    """``V_e(X)`` of ``C2H6 = C2H4 + H2`` alone, by quadrature of the closed-form integrand."""
    F10 = feed.F0[j_ethane]
    s, c = feed.Ft0 / F10, feed.C_tot / Kc1
    val, _ = quad(lambda x: (s + x) ** 2 / (s + (1 - s) * x - (1 + c) * x ** 2), 0.0, X,
                  epsabs=0.0, epsrel=1e-13, limit=200)
    return float(F10 / (k1 * feed.C_tot) * val)


def equilibrium_conversion(feed, Kc1, j_ethane=0):
    """Equilibrium conversion of ``C2H6 = C2H4 + H2`` alone (positive root)."""
    F10 = feed.F0[j_ethane]
    s, c = feed.Ft0 / F10, feed.C_tot / Kc1
    return float(((1 - s) + np.sqrt((1 - s) ** 2 + 4 * (1 + c) * s)) / (2 * (1 + c)))
