"""Zhu, Kee, Janardhanan, Deutschmann and Goodwin (2005): solid-oxide fuel cell anode with elementary chemistry.

The anode is a one-dimensional porous layer between the fuel channel (y = 0) and the electrolyte (y = L_a): dusty-gas
transport (Eqs. 11-17), the 42-step nickel mechanism of Table I with steady coverages (Eqs. 8-10) and the cell-voltage
balance (Eqs. 23-27, 37-49). The channel is isothermal and isobaric plug flow (Eqs. 4-6).

Three routes share the constitutive laws of :class:`Cell` and :class:`SurfaceMechanism` and differ in discretisation:

* :class:`AnodeFV`: pymrm finite volumes, the page's model;
* :class:`AnodeCollocation`: Chebyshev collocation, the reference of the kinetic anode;
* :func:`limit_anode`: initial-value integration in y with constant element or species fluxes, for equilibrated
  reforming, equilibrated shift with frozen methane, and no reaction.

Units: cm, mol, s, V, A. Gas concentrations are scaled by c_t = 1 atm/(R T), so the unknowns ``u`` are partial
pressures in atm; molar fluxes ``N`` are divided by c_t and have the unit cm/s. y and all fluxes are positive from the
channel into the anode. Species order: H2, CH4, H2O, CO2, CO.
"""

import re

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse import csc_array, diags_array, eye_array, kron

from pymrm import BlockLayout, NewtonBreakdown, construct_coefficient_matrix, construct_div, construct_grad, newton

R, F = 8.314462618, 96485.33212         # J/(mol K), C/mol
ATM = 1.01325e6                         # dyn/cm2
RG = R * 1e7                            # erg/(mol K)
T0 = 1073.15                            # K, 800 C
GAMMA = 2.60e-9                         # mol/cm2, Table I, note c
SPECIES = ("H2", "CH4", "H2O", "CO2", "CO")
MOLAR_MASS = {"H2": 2.01588, "CH4": 16.04246, "H2O": 18.01528, "CO2": 44.0095, "CO": 28.0101, "O2": 31.9988}
W = np.array([MOLAR_MASS[s] for s in SPECIES])
NU_SMR = np.array([3.0, -1.0, -1.0, 0.0, 1.0])       # CH4 + H2O = 3 H2 + CO, Eq. 52
NU_WGS = np.array([1.0, 0.0, -1.0, 1.0, -1.0])       # CO + H2O = H2 + CO2, Eq. 53
NU_CELL = np.array([1.0, 0.0, -1.0, 0.0, 0.0])       # flux into the electrolyte face per i/2F, Eq. 18
ELEMENTS = np.array([[0, 1, 0, 1, 1], [2, 4, 2, 0, 0], [0, 0, 1, 2, 1.0]])   # C, H, O per molecule
N_EL = np.array([2.0, 8.0, 0.0, 0.0, 2.0])           # electrons released per molecule on full oxidation

# Table I (p. A2430): no., reaction, A, n, E and coverage energy in kJ/mol; "s" marks a sticking coefficient.
TABLE_I = """1 H2+2Ni>2H 1.000e-2 0 0.00 s
2 2H>2Ni+H2 5.593e19 0 88.12
3 O2+2Ni>2O 1.000e-2 0 0.00 s
4 2O>2Ni+O2 2.508e23 0 470.39
5 CH4+Ni>CH4s 8.000e-3 0 0.00 s
6 CH4s>Ni+CH4 5.302e15 0 33.15
7 H2O+Ni>H2Os 1.000e-1 0 0.00 s
8 H2Os>Ni+H2O 4.579e12 0 62.68
9 CO2+Ni>CO2s 1.000e-5 0 0.00 s
10 CO2s>Ni+CO2 9.334e7 0 28.80
11 CO+Ni>COs 5.000e-1 0 0.00 s
12 COs>Ni+CO 4.041e11 0 112.85 -50.0
13 O+H>OH+Ni 5.000e22 0 97.90
14 OH+Ni>O+H 2.005e21 0 37.19
15 OH+H>H2Os+Ni 3.000e20 0 42.70
16 H2Os+Ni>OH+H 2.175e21 0 91.36
17 2OH>O+H2Os 3.000e21 0 100.00
18 O+H2Os>2OH 5.423e23 0 209.37
19 O+C>COs+Ni 5.200e23 0 148.10
20 COs+Ni>O+C 1.418e22 -3 115.97 -50.0
21 O+COs>CO2s+Ni 2.000e19 0 123.60 -50.0
22 CO2s+Ni>O+COs 3.214e23 -1 86.50
23 HCO+Ni>COs+H 3.700e21 0 0.0 50.0
24 COs+H>HCO+Ni 2.338e20 -1 127.98
25 HCO+Ni>O+CH 3.700e24 -3 95.80
26 O+CH>HCO+Ni 7.914e20 0 114.22
27 CH4s+Ni>CH3+H 3.700e21 0 57.70
28 CH3+H>CH4s+Ni 4.438e21 0 58.83
29 CH3+Ni>CH2+H 3.700e24 0 100.00
30 CH2+H>CH3+Ni 9.513e22 0 52.58
31 CH2+Ni>CH+H 3.700e24 0 97.10
32 CH+H>CH2+Ni 3.008e24 0 76.43
33 CH+Ni>C+H 3.700e21 0 18.80
34 C+H>CH+Ni 4.400e22 0 160.49
35 O+CH4s>CH3+OH 1.700e24 0 88.30
36 CH3+OH>O+CH4s 8.178e22 0 28.72
37 O+CH3>CH2+OH 3.700e24 0 130.10
38 CH2+OH>O+CH3 3.815e21 0 21.97
39 O+CH2>CH+OH 3.700e24 0 126.80
40 CH+OH>O+CH2 1.206e23 0 45.42
41 O+CH>C+OH 3.700e21 0 48.10
42 C+OH>O+CH 1.764e21 0 129.08"""
SURFACE = ("Ni", "H", "O", "CH4s", "H2Os", "CO2s", "COs", "OH", "C", "HCO", "CH3", "CH2", "CH")
_CO = SURFACE.index("COs")

# Table II (p. A2435) and the electrochemical constants of p. A2434, in cm, V, A, J, K, atm
TABLE_II = dict(L_a=0.1220, phi=0.35, tau=3.50, r_p=0.50e-4, d_p=2.50e-4, A_s=1080.0, L_el=25e-4, E_el=8.0e4,
                sigma0=3.6e5, eta_max=0.055, i_max=8.0)
ELECTRO = dict(gamma0=0.01, A_des=5.593e19, E_des=88.12e3, i_h2=8.5, i_o2=2.8, A_o2=4.9e8, E_o2=200e3)
# Channel (pp. A2435-A2436): cm, cm2, cm/s, mole fractions
CHANNEL = dict(P_e=0.12, A_c=0.01, u0=30.0, length=5.0)
FEED = np.array([0.66, 0.12, 0.0, 0.0, 0.22])
# CHOSEN by the page: the paper prints neither
MU, P_O2 = 4e-4, 0.21                                 # g/(cm s), atm


# ------------------------------------------------------------------------------------------------ Table I
def _side(text):
    """Stoichiometry of one side of a Table I reaction, ``{species: coefficient}``."""
    out = {}
    for token in text.split("+"):
        number, name = re.match(r"^(\d?)([A-Z].*)$", token).groups()
        out[name] = out.get(name, 0) + int(number or 1)
    return out


def parse_table(text=TABLE_I):
    """Table I as a dictionary ``{number: reaction}`` with energies in J/mol."""
    reactions = {}
    for line in text.splitlines():
        p = line.split()
        left, right = p[1].split(">")
        reactions[int(p[0])] = dict(left=_side(left), right=_side(right), A=float(p[2]), n=float(p[3]),
                                    E=1e3 * float(p[4]), stick="s" in p[5:],
                                    eps=next((1e3 * float(x) for x in p[5:] if x != "s"), 0.0))
    return reactions


REACTIONS = parse_table()


def rate_constant(number, temp=T0, sticking="corrected", scale=None):
    """Rate constant of a Table I step in cm, mol, s at zero CO coverage.

    Parameters
    ----------
    number : int
        Reaction number of Table I.
    temp : float
        Temperature in K.
    sticking : {"corrected", "printed"}
        Sticking coefficient g used as g/(1 - g/2) or as printed.
    scale : dict, optional
        Factor per reaction number (sensitivities and break rows).
    """
    r = REACTIONS[number]
    factor = (scale or {}).get(number, 1.0)
    if not r["stick"]:
        return factor * r["A"] * temp**r["n"] * np.exp(-r["E"] / (R * temp))
    gas = next(s for s in r["left"] if s in MOLAR_MASS)
    sites = sum(v for s, v in r["left"].items() if s not in MOLAR_MASS)
    g = r["A"] / (1 - r["A"] / 2) if sticking == "corrected" else r["A"]
    return factor * g / GAMMA**sites * np.sqrt(RG * temp / (2 * np.pi * MOLAR_MASS[gas]))


def table_equilibrium(temp=T0, sticking="corrected", scale=None):
    """ln K of reforming (atm2), shift and H2 oxidation (atm^-1/2) implied by the pairs of Table I."""
    def pair(a):
        return np.log(rate_constant(a, temp, sticking, scale) / rate_constant(a + 1, temp, sticking, scale))
    ln_ct = np.log(ATM / (RG * temp))
    smr = (pair(5) + pair(27) + pair(29) + pair(31) + pair(33) + pair(19) + pair(7) - pair(15) - pair(13)
           - pair(11) - 3 * pair(1))
    wgs = pair(11) + pair(7) - pair(15) - pair(13) + pair(21) - pair(1) - pair(9)
    h2o = pair(1) + 0.5 * pair(3) + pair(13) + pair(15) - pair(7)
    return np.array([smr - 2 * ln_ct, wgs, h2o + 0.5 * ln_ct])


# net surface reaction zero: sum of ln K over the pairs of the loop must vanish
LOOPS = {"OH disproportionation": {17: 1, 13: 1, 15: -1}, "CH4(s) + O": {35: 1, 27: -1, 13: -1},
         "CH3 + O": {37: 1, 29: -1, 13: -1}, "CH2 + O": {39: 1, 31: -1, 13: -1},
         "CH + O": {41: 1, 33: -1, 13: -1}, "HCO": {25: 1, 33: 1, 19: 1, 23: -1}}


def loop_closures(temp=T0, scale=None):
    """ln of the product of K around each internal loop of Table I (0 for a consistent table)."""
    def pair(a):
        return np.log(rate_constant(a, temp, "printed", scale) / rate_constant(a + 1, temp, "printed", scale))
    return {name: sum(v * pair(a) for a, v in loop.items()) for name, loop in LOOPS.items()}


# ------------------------------------------------------------------------------------------------ thermochemistry
class Thermo:
    """Enthalpy, entropy and equilibrium constants from NIST WebBook Shomate rows (pressures in atm).

    Parameters
    ----------
    table : pandas.DataFrame
        The rows of ``pages/D3.8`` (``nist-webbook-shomate.csv``).
    """

    def __init__(self, table):
        self.rows = [tuple(row) for row in table.itertuples(index=False)]

    def h_s(self, species, temp):
        """Molar enthalpy (J/mol, elements at 298.15 K) and entropy at 1 bar (J/(mol K))."""
        row = [r for r in self.rows if r[0] == species and r[1] <= temp <= r[2]][-1]
        a, b, c, d, e, f, g = row[3:10]
        t = temp / 1000
        return (1e3 * (a * t + b * t**2 / 2 + c * t**3 / 3 + d * t**4 / 4 - e / t + f),
                a * np.log(t) + b * t + c * t**2 / 2 + d * t**3 / 3 - e / (2 * t**2) + g)

    def ln_k(self, temp=T0):
        """ln K of reforming (atm2), shift (-) and H2 oxidation (atm^-1/2)."""
        g = {}
        for s in MOLAR_MASS:
            h, entropy = self.h_s(s, temp)
            g[s] = h - temp * entropy
        q, ln_atm = -1 / (R * temp), np.log(ATM / 1e6)
        return np.array([q * (g["CO"] + 3 * g["H2"] - g["CH4"] - g["H2O"]) - 2 * ln_atm,
                         q * (g["CO2"] + g["H2"] - g["CO"] - g["H2O"]),
                         q * (g["H2O"] - g["H2"] - 0.5 * g["O2"]) + 0.5 * ln_atm])

    def heats(self, temp=T0):
        """Heat of full oxidation to H2O(g) and CO2 per mole of each species, J/mol."""
        h = {s: self.h_s(s, temp)[0] for s in MOLAR_MASS}
        return np.array([h["H2"] + 0.5 * h["O2"] - h["H2O"],
                         h["CH4"] + 2 * h["O2"] - h["CO2"] - 2 * h["H2O"], 0.0, 0.0,
                         h["CO"] + 0.5 * h["O2"] - h["CO2"]])

    def heats_25c(self):
        """The same heats from the formation enthalpies at 298.15 K (column H of the rows)."""
        h = {r[0]: 1e3 * r[10] for r in self.rows}
        return np.array([-h["H2O"], h["CH4"] - h["CO2"] - 2 * h["H2O"], 0.0, 0.0, h["CO"] - h["CO2"]])


def fuller_diffusivity(volumes, temp=T0):
    """Binary diffusivities at 1 atm in cm2/s, Fuller et al. (1966), with the diagonal at infinity.

    ``volumes`` maps the entries of ``pages/A4.5`` Table I to diffusion volumes; methane is C + 4 H.
    """
    v = np.array([volumes["H2"], volumes["C"] + 4 * volumes["H"], volumes["H2O"], volumes["CO2"], volumes["CO"]])
    d = 1e-3 * temp**1.75 * np.sqrt(1 / W[:, None] + 1 / W) / (v[:, None]**(1 / 3) + v**(1 / 3))**2
    np.fill_diagonal(d, np.inf)
    return d


def p_star_h2(temp=T0, molar_mass=MOLAR_MASS["H2"]):
    """p*_H2 of Eq. 41 in atm (the sticking probability enters as printed)."""
    e = ELECTRO
    return (e["A_des"] * GAMMA**2 * np.sqrt(2 * np.pi * RG * temp * molar_mass) / e["gamma0"]
            * np.exp(-e["E_des"] / (R * temp)) / ATM)


def hydrogen_coverage(p_h2, temp=T0, molar_mass=MOLAR_MASS["H2"]):
    """Coverage of Eq. 40 at the hydrogen pressure ``p_h2`` in atm."""
    s = np.sqrt(p_h2 / p_star_h2(temp, molar_mass))
    return s / (1 + s)


# ------------------------------------------------------------------------------------------------ mechanism
class SurfaceMechanism:
    """Steady coverages and gas production rates of Table I, without the O2 steps 3 and 4.

    ``mechanism(u)`` returns the production rates (mol/(cm2 s)) and their exact derivatives with respect to the
    partial pressures ``u`` (atm), shape ``(m, 5)`` and ``(m, 5, 5)``. The coverages are local unknowns solved by
    Newton in every cell; ``theta`` keeps them as the start of the next call and ``restarts`` counts the calls in
    which that start failed and the coverages were rebuilt from a bare surface.
    """

    def __init__(self, sticking="corrected", scale=None, temp=T0, newton_limit=25):
        self.newton_limit = newton_limit                           # iterations allowed from a warm start
        self.numbers = [n for n in REACTIONS if n not in (3, 4)]
        m = len(self.numbers)
        self.nu_gas, self.nu_surf = np.zeros((m, 5)), np.zeros((m, 13))
        self.gas = np.full(m, 5)                                   # index 5 and 13: no gas or second site, factor 1
        self.sites = np.full((m, 2), 13)
        k = np.empty(m)
        for j, number in enumerate(self.numbers):
            r = REACTIONS[number]
            sites = [s for s, v in r["left"].items() if s in SURFACE for _ in range(v)]
            self.sites[j, :len(sites)] = [SURFACE.index(s) for s in sites]
            for sign, side in ((-1, r["left"]), (1, r["right"])):
                for s, v in side.items():
                    if s in SPECIES:
                        self.nu_gas[j, SPECIES.index(s)] += sign * v
                        if sign < 0:
                            self.gas[j] = SPECIES.index(s)
                    else:
                        self.nu_surf[j, SURFACE.index(s)] += sign * v
            k[j] = rate_constant(number, temp, sticking, scale) * GAMMA**len(sites)
        k[self.gas < 5] *= ATM / (RG * temp)                       # rates per atm instead of per mol/cm3
        self.k = k
        self.eps = np.array([REACTIONS[n]["eps"] for n in self.numbers]) / (R * temp)
        eye = np.vstack([np.eye(13), np.zeros(13)])
        self.hot = eye[self.sites[:, 0]], eye[self.sites[:, 1]]
        self.hot_gas = np.vstack([np.eye(5), np.zeros(5)])[self.gas]
        self.theta, self.slope, self.u_last, self.restarts = None, None, None, 0

    def rates(self, u, theta):
        """Rates of the steps and their derivatives with respect to the coverages and the pressures."""
        ones = np.ones((len(u), 1))
        g = np.hstack([u, ones])[:, self.gas]
        th = np.hstack([theta, ones])
        t1, t2 = th[:, self.sites[:, 0]], th[:, self.sites[:, 1]]
        base = self.k * np.exp(-self.eps * theta[:, [_CO]])
        q = base * g * t1 * t2
        d_theta = (base * g * t2)[:, :, None] * self.hot[0] + (base * g * t1)[:, :, None] * self.hot[1]
        d_theta[:, :, _CO] -= q * self.eps
        return q, d_theta, (base * t1 * t2)[:, :, None] * self.hot_gas

    def _system(self, u, theta, inverse_dt=0.0, theta_old=None):
        """Residual and Jacobian of the coverages; the balance of free Ni is replaced by the site balance."""
        q, d_theta, d_gas = self.rates(u, theta)
        res = q @ self.nu_surf / GAMMA
        jac = self.nu_surf.T @ d_theta / GAMMA
        if inverse_dt:
            res = res - inverse_dt * (theta - theta_old)
            jac[:, range(13), range(13)] -= inverse_dt
        size = np.abs(jac).max(2)
        res, jac = res / size, jac / size[:, :, None]
        res[:, 0], jac[:, 0, :] = theta.sum(1) - 1, 1.0
        return res, jac, size, q, d_theta, d_gas

    def _newton(self, u, theta, maxit):
        """Coverages from a warm start, or None when the iteration does not settle."""
        for _ in range(maxit):
            res, jac = self._system(u, theta)[:2]
            step = -np.linalg.solve(jac, res[..., None])[..., 0]
            if not np.isfinite(step).all():
                return None
            down = step < 0
            lam = np.minimum(1, np.where(down, -0.9 * theta / np.where(down, step, -1.0), 1.0).min(1))
            theta = theta + lam[:, None] * step
            if lam.min() == 1 and (np.abs(step) / theta).max() < 1e-7:
                return theta                                       # the error after this step is its square
        return None

    def cold_start(self, u):
        """March the coverages in time from a bare surface (implicit Euler, growing step), then Newton.

        Raises ``RuntimeError`` when the march needs more than 2000 steps or Newton does not settle.
        """
        theta = np.full((len(u), 13), 1e-20)
        theta[:, 0] = 1.0
        dt = 1e-10
        for _ in range(2000):
            if dt >= 1e8:
                break
            old = theta
            res, jac = self._system(u, old, 1 / dt, old)[:2]
            step = -np.linalg.solve(jac, res[..., None])[..., 0]
            down = step < 0
            lam = np.minimum(1, np.where(down, -0.9 * old / np.where(down, step, -1.0), 1.0).min(1))
            theta = old + lam[:, None] * step
            dt *= 1.5 if lam.min() == 1 else 1.0
        else:
            raise RuntimeError("no steady coverages found")
        theta = self._newton(u, theta, 100)
        if theta is None:
            raise RuntimeError("no steady coverages found")
        return theta

    def coverages(self, u):
        """Steady coverages, shape ``(m, 13)``."""
        theta = None
        if self.theta is not None and len(self.theta) == len(u):
            guess = self.theta + (self.slope @ (u - self.u_last)[..., None])[..., 0]
            theta = self._newton(u, np.where(guess > 0.1 * self.theta, guess, 0.1 * self.theta),
                                 self.newton_limit)
            if theta is None:
                self.restarts += 1
        return self.cold_start(u) if theta is None else theta

    def __call__(self, u):
        u = np.maximum(u, 1e-25)
        theta = self.coverages(u)
        _, jac, size, q, d_theta, d_gas = self._system(u, theta)
        rhs = self.nu_surf.T @ d_gas / GAMMA / size[:, :, None]
        rhs[:, 0, :] = 0.0
        slope = -np.linalg.solve(jac, rhs)                         # d theta/d u, implicit function theorem
        self.theta, self.slope, self.u_last = theta, slope, u.copy()
        return q @ self.nu_gas, self.nu_gas.T @ (d_gas + d_theta @ slope)

    def rate_control(self, u, numbers, species=1):
        """d ln(production of a gas species)/d ln(k) with the constants of ``numbers`` scaled together."""
        theta = self.coverages(np.atleast_2d(u))
        _, jac, size, q, d_theta, _ = self._system(np.atleast_2d(u), theta)
        direct = np.where(np.isin(self.numbers, numbers), q[0], 0.0)
        rhs = self.nu_surf.T @ direct / GAMMA / size[0]
        rhs[0] = 0.0
        d_q = direct - d_theta[0] @ np.linalg.solve(jac[0], rhs)
        return (d_q @ self.nu_gas)[species] / (q[0] @ self.nu_gas)[species]


class GlobalReactions:
    """Eqs. 52 and 53 with one large rate constant ``k`` (mol/(cm2 s atm2)): the equilibrium case of the paper."""

    restarts, theta = 0, None

    def __init__(self, ln_k, k=0.1):
        self.k, self.kp = k, np.exp(ln_k[:2])

    def __call__(self, u):
        h2, ch4, h2o, co2, co = u.T
        k_s, k_w = self.kp
        zero = np.zeros_like(h2)
        r1, r2 = ch4 * h2o - co * h2**3 / k_s, co * h2o - co2 * h2 / k_w
        d1 = np.stack([-3 * co * h2**2 / k_s, h2o, ch4, zero, -h2**3 / k_s], 1)
        d2 = np.stack([-co2 / k_w, zero, co, -h2 / k_w, h2o], 1)
        return (self.k * (r1[:, None] * NU_SMR + r2[:, None] * NU_WGS),
                self.k * (NU_SMR[:, None] * d1[:, None, :] + NU_WGS[:, None] * d2[:, None, :]))


class NoReaction:
    """An anode without catalyst."""

    restarts, theta = 0, None

    def __call__(self, u):
        return np.zeros_like(u), np.zeros(u.shape + (5,))


# ------------------------------------------------------------------------------------------------ cell laws
class Cell:
    """Constitutive laws of the cell of Table II at 800 C.

    Parameters
    ----------
    thermo : Thermo
    volumes : dict
        Fuller diffusion volumes.
    d_scale, mu_scale, darcy, area_scale, i_h2_scale, i_o2_scale : float
        Factors on the binary diffusivities, the viscosity, the permeability, the catalyst area and the two exchange
        constants.
    leakage : bool
        Whether the leakage overpotential of Eq. 49 acts.
    equal_knudsen : str, optional
        Give every species the Knudsen coefficient of this one.
    """

    def __init__(self, thermo, volumes, d_scale=1.0, mu_scale=1.0, darcy=1.0, area_scale=1.0, i_h2_scale=1.0,
                 i_o2_scale=1.0, leakage=True, equal_knudsen=None):
        t, e, temp = TABLE_II, ELECTRO, T0
        self.thermo, self.temp, self.L = thermo, temp, t["L_a"]
        self.ct = ATM / (RG * temp)
        ratio = t["phi"] / t["tau"]
        self.inv_d = 1 / (ratio * d_scale * fuller_diffusivity(volumes, temp))
        self.d_kn = 4 / 3 * ratio * t["r_p"] * np.sqrt(8 * RG * temp / (np.pi * W))
        if equal_knudsen:
            self.d_kn = np.full(5, self.d_kn[SPECIES.index(equal_knudsen)])
        permeability = t["phi"]**3 * t["d_p"]**2 / (72 * t["tau"] * (1 - t["phi"])**2)
        self.kappa = darcy * permeability / (MU * mu_scale) * ATM  # B p/mu at 1 atm, cm2/s
        self.source = t["A_s"] * area_scale / self.ct              # 1/cm over mol/cm3
        self.flux_per_i = NU_CELL / (2 * F * self.ct)              # N at the electrolyte per A/cm2
        self.r_el = t["L_el"] / (t["sigma0"] / temp * np.exp(-t["E_el"] / (R * temp)))
        self.e0 = R * temp / (2 * F) * thermo.ln_k(temp)[2]
        self.p_star = p_star_h2(temp)
        self.p_star_o2 = e["A_o2"] * np.exp(-e["E_o2"] / (R * temp))
        s = np.sqrt(P_O2 / self.p_star_o2)
        self.i0_cathode = e["i_o2"] * i_o2_scale * np.sqrt(s) / (1 + s)
        self.i_h2 = e["i_h2"] * i_h2_scale
        self.leak = t["eta_max"] if leakage else 0.0
        self.i_max = t["i_max"]

    def h_matrix(self, u):
        """H of Eq. 17 for pressures ``u`` (atm) of shape ``(..., 5)``.

        Kinetic theory gives D_kl proportional to 1/p, so X_k/D_kl(p) = u_k/D_kl(1 atm).
        """
        h = -u[..., :, None] * self.inv_d
        h[..., range(5), range(5)] = 1 / self.d_kn + u @ self.inv_d
        return h

    def conductance(self, u):
        """The matrix A of N = -A du/dy, Eqs. 15 and 16."""
        drive = np.eye(5) + (self.kappa * u / self.d_kn)[..., :, None]
        return np.linalg.solve(self.h_matrix(u), drive)

    def flux(self, u, grad):
        """Dusty-gas fluxes and their exact derivatives with respect to ``u`` and ``grad``, for ``(m, 5)`` arrays."""
        slope = self.kappa * grad.sum(1)[:, None] / self.d_kn
        inverse = np.linalg.inv(self.h_matrix(u))
        n = -(inverse @ (grad + u * slope)[..., None])[..., 0]
        d_u = n[:, :, None] * self.inv_d                           # d(H N)/du at constant N
        d_u[:, range(5), range(5)] += slope - n @ self.inv_d
        drive = np.eye(5) + (self.kappa * u / self.d_kn)[:, :, None]
        return n, -inverse @ d_u, -inverse @ drive

    def reversible(self, u):
        """Reversible potential of Eq. 24 at pressures ``u`` (atm)."""
        u = np.asarray(u)
        return self.e0 + R * self.temp / (2 * F) * np.log(u[..., 0] / u[..., 2] * np.sqrt(P_O2))

    def voltage(self, i, u):
        """Cell voltage of Eq. 48 and its derivatives with respect to ``i`` and ``u`` (pressures at the electrolyte)."""
        u, i = np.asarray(u, float), np.asarray(i, float)
        v = 2 * R * self.temp / F
        p, w = u[..., 0], u[..., 2]
        s = np.sqrt(p / self.p_star)
        i0 = self.i_h2 * np.sqrt(s) * w**0.75 / (1 + s)            # Eq. 38
        a = i / i0
        z = np.maximum(1.0, np.abs(a)**(1 / 3))                    # exp(F eta/2RT): z^4 - a z - 1 = 0, from Eq. 37
        for _ in range(60):
            step = (z**4 - a * z - 1) / (4 * z**3 - a)
            z = z - step
            if np.max(np.abs(step) / z) < 1e-15:
                break
        d_a = v / (4 * z**3 - a)
        value = (self.reversible(u) - v * (np.log(z) + np.arcsinh(i / (2 * self.i0_cathode))) - i * self.r_el
                 - self.leak * (1 - i / self.i_max))
        d_i = (-d_a / i0 - v / np.sqrt(i**2 + 4 * self.i0_cathode**2) - self.r_el + self.leak / self.i_max)
        d_u = np.zeros_like(u)
        d_u[..., 0] = v / (4 * p) + d_a * a * (0.25 - 0.5 * s / (1 + s)) / p
        d_u[..., 2] = -v / (4 * w) + d_a * a * 0.75 / w
        return value, d_i, d_u


# ------------------------------------------------------------------------------------------------ anode, pymrm
class AnodeFV:
    """Anode by finite volumes with pymrm: one Newton system for the gas, the electrolyte face and the current.

    The unknowns are ``c`` (partial pressures in ``n`` cells, shape ``(n, 5)``), ``e`` (pressures at the electrolyte
    face, 5) and ``i`` (current density). The channel gas and ``e`` enter the gradient as external boundary values
    (``shapes_d``), so every operator is assembled once.

    Parameters
    ----------
    cell : Cell
    chemistry : callable
        ``chemistry(u) -> (rates, derivatives)``.
    n : int
        Number of uniform cells.
    electrode : {"face", "cell"}
        Where the cell voltage reads the composition: the electrolyte face, or (a defect for the break table) the
        last cell centre.
    wall_points : {3, 2}
        3: the wall gradient of ``construct_grad`` (wall value and two cells). 2: wall value and one cell, used only
        to trace the observed order.
    source_slope : float
        Factor on the derivative of the rates in the Jacobian (a defect for the break table when not 1).
    """

    def __init__(self, cell, chemistry, n=40, electrode="face", wall_points=3, source_slope=1.0):
        self.cell, self.chemistry, self.n, self.electrode = cell, chemistry, n, electrode
        self.y_f = np.linspace(0.0, cell.L, n + 1)
        self.y_c = 0.5 * (self.y_f[1:] + self.y_f[:-1])
        self.layout = BlockLayout({"c": (n, 5), "e": (5,), "i": (1,)}, axis=None)
        # u(0) = channel gas and u(L_a) = e, both external: a = 0, b = 1, d = 1 times the external vector
        dirichlet = {"a": 0, "b": 1, "d": 1}
        grad, grad_0, grad_e = construct_grad((n, 5), self.y_f, self.y_c, bc=(dirichlet, dirichlet), axis=0,
                                              shapes_d=((1, 5), (1, 5)))
        if wall_points == 2:
            grad, grad_0, grad_e = self._two_point_walls(grad, grad_0, grad_e)
        self.source_slope = source_slope
        self.div = construct_div((n, 5), self.y_f, nu=0, axis=0)   # nu = 0: plane layer
        faces = 5 * (n + 1)
        # composition at the faces: the mean of two cells inside (uniform grid), the external values at both walls
        unit, half = np.eye(n + 1), np.r_[0.0, np.full(n - 1, 0.5), 0.0]
        fields = eye_array(5)
        mean = csc_array(kron(diags_array([half[:n], half[1:]], offsets=[0, -1], shape=(n + 1, n)), fields))
        mean.eliminate_zeros()
        first, last = (csc_array(kron(unit[:, [k]], fields)) for k in (0, n))
        place = self.layout.place
        self.grad = place(grad, None, "c") + place(grad_e, None, "e")
        self.mean = place(mean, None, "c") + place(last, None, "e")
        self.grad_0, self.mean_0 = grad_0, first
        self.to_wall = csc_array(-cell.flux_per_i[:, None])
        self.wall_rows = np.arange(faces - 5, faces)
        self.z = None

    def _two_point_walls(self, grad, grad_0, grad_e):
        """The gradient operators with (wall - cell)/(h/2) at both walls."""
        w, n, k = 2 * self.n / self.cell.L, self.n, np.arange(5)
        grad, grad_0, grad_e = (a.tolil() for a in (grad, grad_0, grad_e))
        for wall in (k, 5 * n + k):
            for a in (grad, grad_0, grad_e):
                a[wall, :] = 0.0
        for j in k:
            grad[j, j], grad_0[j, j] = w, -w
            grad[5 * n + j, 5 * (n - 1) + j], grad_e[5 * n + j, j] = -w, w
        return csc_array(grad), csc_array(grad_0), csc_array(grad_e)

    def residual(self, z, u0, e_cell=None, i_set=None):
        """Residual and exact Jacobian for the channel gas ``u0`` at a given voltage or current."""
        cell, layout = self.cell, self.layout
        c, e, i = (layout.view(z, name) for name in ("c", "e", "i"))
        faces = (self.n + 1, 5)
        u_f = (self.mean @ z + self.mean_0 @ u0).reshape(faces)
        g_f = (self.grad @ z + self.grad_0 @ u0).reshape(faces)
        flux, d_u, d_g = cell.flux(u_f, g_f)
        block = ((self.n + 1, 5, 1), (self.n + 1, 1, 5))
        j_flux = construct_coefficient_matrix(d_u, block) @ self.mean + construct_coefficient_matrix(d_g, block) @ self.grad
        rate, d_rate = self.chemistry(c)
        balance = self.div @ flux.ravel() - cell.source * rate.ravel()
        wall = flux[-1] - i * cell.flux_per_i                      # Eq. 18
        tail = e if self.electrode == "face" else c[-1]
        last = np.zeros(layout.size)
        if e_cell is None:
            volt, last[-1] = i[0] - i_set, 1.0
        else:
            value, d_i, d_tail = cell.voltage(i[0], tail)
            volt, last[-1] = value - e_cell, d_i
            index = layout.index("e") if self.electrode == "face" else layout.index("c")[-1]
            last[index] = d_tail
        place = layout.place
        source = construct_coefficient_matrix(cell.source * self.source_slope * d_rate, ((self.n, 5, 1), (self.n, 1, 5)))
        jac = (place(self.div @ j_flux, "c", None) - place(source, "c", "c")
               + place(j_flux[self.wall_rows, :], "e", None) + place(self.to_wall, "e", "i")
               + place(csc_array(last[None, :]), "i", None))
        return np.concatenate([balance, wall, [volt]]), jac

    def _newton(self, z, u0, **mode):
        sol = newton(lambda x: self.residual(x, u0, **mode), z, tol=1e-9, maxfev=30, bounds=(self._lower, None))
        if not sol.success:
            raise RuntimeError(f"anode Newton stopped with status {sol.status}")
        return sol.x

    _lower = 0.0                                                   # pressures and current are not negative

    def solve(self, u0, e_cell=None, i_set=None):
        """Solve at the channel composition ``u0`` (atm); starts from the last solution, or ramps the current."""
        u0 = np.asarray(u0, float)
        if self.z is None:
            z = np.concatenate([np.tile(np.maximum(u0, 1e-3), self.n + 1), [0.05]])
            for current in ((0.3, 1.0, 2.0) if i_set is None and e_cell < 0.6 else (0.05, 0.3)):
                z = self._newton(z, u0, i_set=current)
            self.z = z
        self.z = self._newton(self.z, u0, e_cell=e_cell, i_set=i_set)
        return self.result(u0)

    def result(self, u0):
        """Current, wall composition, channel-face flux, pressure rise (kPa) and profiles of the last solution."""
        z, faces = self.z, (self.n + 1, 5)
        c, e, i = (self.layout.view(z, name).copy() for name in ("c", "e", "i"))
        flux = self.cell.flux((self.mean @ z + self.mean_0 @ u0).reshape(faces),
                              (self.grad @ z + self.grad_0 @ u0).reshape(faces))[0]
        return dict(i=i[0], e=e, c=c, y=self.y_c, flux=flux, n0=flux[0], dp=(e.sum() - u0.sum()) * ATM / 1e4,
                    theta=self.chemistry.theta)


# ------------------------------------------------------------------------------------------------ anode, collocation
def chebyshev(n):
    """Chebyshev-Lobatto points on [-1, 1], ascending, and the differentiation matrix."""
    k = np.arange(n + 1)
    x = -np.cos(np.pi * k / n)
    c = np.r_[2, np.ones(n - 1), 2] * (-1.0)**k
    d = np.outer(c, 1 / c) / (x[:, None] - x + np.eye(n + 1))
    return x, d - np.diag(d.sum(1))


class AnodeCollocation:
    """The same anode by Chebyshev collocation of ``order`` (own dense Newton): the reference of :class:`AnodeFV`."""

    def __init__(self, cell, chemistry, order=16):
        x, d = chebyshev(order)
        self.cell, self.chemistry, self.m = cell, chemistry, order + 1
        self.y, self.d = (x + 1) / 2 * cell.L, 2 * d / cell.L
        self.z = None

    def _step(self, z, u0, e_cell, i_set):
        m, cell = self.m, self.cell
        u, i, d = z[:-1].reshape(m, 5), z[-1], self.d
        flux, d_u, d_g = cell.flux(u, d @ u)
        rate, d_rate = self.chemistry(u)
        j_flux = d[:, None, :, None] * d_g[:, :, None, :]          # (node, species, node, species)
        a = np.arange(m)
        j_flux[a, :, a, :] += d_u
        jac = np.tensordot(d, j_flux, (1, 0))
        jac[a, :, a, :] -= cell.source * d_rate
        res = d @ flux - cell.source * rate
        res[0], jac[0] = u[0] - u0, 0.0
        jac[0, range(5), 0, range(5)] = 1.0
        res[-1], jac[-1] = flux[-1] - i * cell.flux_per_i, j_flux[-1]
        full, rhs = np.zeros((5 * m + 1, 5 * m + 1)), np.empty(5 * m + 1)
        full[:-1, :-1], rhs[:-1] = jac.reshape(5 * m, 5 * m), res.ravel()
        full[5 * m - 5:5 * m, -1] = -cell.flux_per_i
        if e_cell is None:
            rhs[-1], full[-1, -1] = i - i_set, 1.0
        else:
            value, full[-1, -1], full[-1, 5 * m - 5:5 * m] = cell.voltage(i, u[-1])
            rhs[-1] = value - e_cell
        size = np.abs(full).max(1)
        return -np.linalg.solve(full / size[:, None], rhs / size)

    def _newton(self, z, u0, e_cell=None, i_set=None, tol=1e-11):
        for _ in range(60):
            step = self._step(z, u0, e_cell, i_set)
            low = z + step < 0
            lam = max(0.05, min(1.0, (-0.9 * z[low] / step[low]).min())) if low.any() else 1.0
            if low.any() and np.abs(step[low]).max() < 1e-10:
                lam = 1.0                                          # round-off about a zero channel pressure
            z = z + lam * step
            if lam == 1 and np.abs(step).max() < tol:
                return z
        raise RuntimeError("collocation Newton did not converge")

    def solve(self, u0, e_cell=None, i_set=None):
        """As :meth:`AnodeFV.solve`."""
        u0 = np.asarray(u0, float)
        if self.z is None:
            z = np.r_[np.tile(np.maximum(u0, 1e-3), self.m), 0.05]
            for current in ((0.3, 1.0, 2.0) if i_set is None and e_cell < 0.6 else (0.05, 0.3)):
                z = self._newton(z, u0, i_set=current, tol=1e-6)
            self.z = z
        self.z = self._newton(self.z, u0, e_cell, i_set)
        u = self.z[:-1].reshape(self.m, 5)
        flux = self.cell.flux(u, self.d @ u)[0]
        return dict(i=self.z[-1], e=u[-1], c=u, y=self.y, flux=flux, n0=flux[0],
                    dp=(u[-1].sum() - u0.sum()) * ATM / 1e4, theta=self.chemistry.theta)


# ------------------------------------------------------------------------------------------------ limits
def equilibrate(b, ln_k):
    """Mole fractions at 1 atm and equilibrium of Eqs. 52-53 for element amounts ``b`` (C, H, O), shape ``(m, 3)``."""
    b = np.atleast_2d(b)
    ln_n = np.log(np.array([0.5, 0.05, 0.1, 0.1, 0.2]) * b.sum(1, keepdims=True) / 2.5)
    nu = np.array([NU_SMR, NU_WGS])
    for _ in range(300):
        n = np.exp(ln_n)
        total = n.sum(1, keepdims=True)
        ln_x, d_x = ln_n - np.log(total), np.eye(5) - (n / total)[:, None, :]
        jac = np.concatenate([ELEMENTS * n[:, None, :], nu @ d_x], 1)
        res = np.concatenate([n @ ELEMENTS.T - b, ln_x @ nu.T - ln_k[:2]], 1)
        step = -np.linalg.solve(jac, res[..., None])[..., 0]
        size = np.abs(step).max(1, keepdims=True)
        ln_n = ln_n + step * np.minimum(1.0, 1.0 / np.maximum(size, 1e-300))
        if size.max() < 1e-8:                                      # the error after this step is its square
            n = np.exp(ln_n)
            return n / n.sum(1, keepdims=True)
    raise RuntimeError("equilibrium did not converge")


def shift_equilibrate(b, ch4, ln_k):
    """The same with the amount ``ch4`` frozen: one quadratic in the CO2 amount."""
    b = np.atleast_2d(b)
    k, c, h = np.exp(ln_k[1]), b[:, 0] - ch4, b[:, 1] / 2 - 2 * ch4
    o = b[:, 2] - c
    p2, p1, p0 = k - 1, -(k * (c + o) + h - o), k * c * o
    co2 = 2 * p0 / (-p1 + np.sqrt(p1**2 - 4 * p2 * p0))
    n = np.stack([h - o + co2, np.full_like(co2, ch4), o - co2, co2, c - co2], 1)
    return n / n.sum(1, keepdims=True)


_DOP = solve_ivp.__globals__["METHODS"]["DOP853"]


def _limit_slope(cell, u, i, mode):
    """du/dy of an anode with constant species fluxes ("none") or element fluxes ("equilibrium", "shift")."""
    a = cell.conductance(u)
    if mode == "none":
        return -np.linalg.solve(a, (i[:, None] * cell.flux_per_i)[..., None])[..., 0]
    target = np.zeros_like(u)
    target[:, 2] = -i / (2 * F * cell.ct)                          # only oxygen crosses the anode: C 0, H 0, O -i/2F
    rows = np.empty(u.shape + (5,))
    rows[:, :3] = -ELEMENTS @ a
    rows[:, 3] = NU_SMR / u * u[:, [1]] if mode == "equilibrium" else -a[:, 1]
    rows[:, 4] = NU_WGS / u * u[:, [4]]
    size = np.abs(rows).max(2)
    return np.linalg.solve(rows / size[:, :, None], (target / size)[..., None])[..., 0]


def integrate_limit(cell, u0, i, mode, steps=16):
    """Pressures at the electrolyte for imposed currents ``i``; nan where a pressure reaches zero on the way.

    Fixed steps of the eighth-order Dormand-Prince formula in s, y = L_a s^2 (finer at the channel). Equilibrated
    methane falls by many decades towards the electrolyte and is integrated as its logarithm.
    """
    u, i = np.array(u0, float), np.asarray(i, float)
    log_ch4 = mode == "equilibrium"

    def pressures(v):
        if not log_ch4:
            return v
        v = v.copy()
        v[:, 1] = np.exp(np.minimum(v[:, 1], 1.0))
        return v
    if log_ch4:
        u[:, 1] = np.log(u[:, 1])
    alive = np.ones(len(u), bool)
    floor = -1e-12 if mode == "none" else 0.0                      # a species absent from the channel stays at zero
    s, h = 0.0, 1.0 / steps
    a, b, c, n = _DOP.A, _DOP.B, _DOP.C, _DOP.n_stages

    def slope(s, v):
        nonlocal alive
        v = pressures(v)
        alive &= (v > floor).all(1)
        safe = np.where(alive[:, None], v, u0)
        d = _limit_slope(cell, safe, i, mode)
        if log_ch4:
            d[:, 1] /= safe[:, 1]
        return 2 * s * cell.L * np.where(alive[:, None], d, 0.0)
    for _ in range(steps):
        k = np.zeros((n,) + u.shape)
        for j in range(n):
            k[j] = slope(s + c[j] * h, u + h * np.tensordot(a[j, :j], k[:j], 1))
        u = u + h * np.tensordot(b, k, 1)
        s += h
    u = pressures(u)
    alive &= (u > floor).all(1)
    return np.where(alive[:, None], u, np.nan)


def limit_anode(cell, u0, e_cell, mode, guess=None, steps=16):
    """Currents at the voltage ``e_cell`` for a batch of channel gases ``u0``, by safeguarded Newton.

    Returns the currents and the pressures at the electrolyte, shapes ``(m,)`` and ``(m, 5)``. The mode "none" needs H2
    in the gas and the other modes need all five species; another gas raises ``ValueError``. In the modes "equilibrium"
    and "shift" the gas must already be at that equilibrium (:func:`equilibrate`, :func:`shift_equilibrate`). This is
    not checked: another gas gives a wrong current.
    """
    u0 = np.atleast_2d(u0)
    if not (u0[:, 0] > 0).all() or (mode != "none" and not (u0 > 0).all()):
        raise ValueError(f'the "{mode}" limit needs {"H2" if mode == "none" else "all five species"} in the gas')
    low, high = np.zeros(len(u0)), np.full(len(u0), 20.0)
    i = np.full(len(u0), 0.5) if guess is None else np.array(guess, float)
    for _ in range(80):
        # voltage and its slope along the solution branch, by a difference in i of relative size 1e-5
        both = integrate_limit(cell, np.vstack([u0, u0]), np.r_[i, i * (1 - 1e-5)], mode, steps)
        with np.errstate(invalid="ignore"):
            v = cell.voltage(np.r_[i, i * (1 - 1e-5)], both)[0] - e_cell
        f, g = v[:len(i)], v[len(i):]
        too_high = ~(f > 0)
        high, low = np.where(too_high, i, high), np.where(too_high, low, i)
        with np.errstate(invalid="ignore", divide="ignore"):
            new = i - f * 1e-5 * i / (f - g)
        inside = np.isfinite(new) & (new > low) & (new < high)
        new = np.where(inside, new, np.where(low > 0, 0.5 * (low + high), 0.5 * high))
        done = np.abs(new - i) < 1e-12 * i + 1e-15
        close = np.isfinite(f) & (np.abs(f) < 1e-13)
        i = np.where(close, i, new)
        if (done | close).all():
            return i, integrate_limit(cell, u0, i, mode, steps)
    raise RuntimeError("limit anode did not converge")


# ------------------------------------------------------------------------------------------------ channel
class FuelStream:
    """The feed: molar flow, charge and heat of oxidation, and the channel geometry (Eqs. 4, 5 and 51)."""

    def __init__(self, cell, perimeter=CHANNEL["P_e"], u0=CHANNEL["u0"]):
        self.P_e = perimeter
        self.flow = u0 * CHANNEL["A_c"] * cell.ct                  # mol/s
        self.charge = F * self.flow * FEED @ N_EL                  # A, all fuel oxidised
        self.heat = self.flow * FEED @ cell.thermo.heats()         # W
        self.heat_25c = self.flow * FEED @ cell.thermo.heats_25c()

    def utilisation(self, q):
        """Share of the fuel charge used after a charge ``q`` in A/cm of perimeter."""
        return self.P_e * q / self.charge

    def efficiency(self, q, e_cell):
        """Eq. 51 with heats at 800 C."""
        return self.P_e * q * e_cell / self.heat


class KineticChannel:
    """Plug flow along the channel (Eqs. 4 and 5) with an anode solve at every station.

    The state is the molar flow of each species over the feed flow, and the charge q (A/cm). ``restarts`` is the
    number of failed warm starts of the coverages; a failed anode solve raises.
    """

    def __init__(self, anode, stream, e_cell=0.5, length=CHANNEL["length"], rtol=1e-6, method="RK45", max_step=0.5):
        self.anode, self.stream, self.e_cell, self.length = anode, stream, e_cell, length
        self.scale = stream.P_e * anode.cell.ct / stream.flow
        self.starts = []
        self.sol = solve_ivp(self._slope, (0, length), np.r_[FEED, 0.0], method=method, rtol=rtol, atol=rtol * 1e-3,
                             dense_output=True, max_step=max_step)
        if self.sol.status != 0:
            raise RuntimeError(f"channel march stopped at x = {self.sol.t[-1]:.3f} cm")
        self.evaluations = len(self.starts)
        self.restarts = anode.chemistry.restarts

    @staticmethod
    def gas(state):
        """Mole fractions of the channel gas."""
        flow = np.maximum(state[:5], 0.0)
        return flow / flow.sum()

    def _slope(self, x, state):
        a = self.anode.solve(self.gas(state), e_cell=self.e_cell)
        chem = self.anode.chemistry
        memory = (chem.theta, chem.slope, chem.u_last) if isinstance(chem, SurfaceMechanism) else None
        self.starts.append((x, self.anode.z, memory))
        return np.r_[-self.scale * a["n0"], a["i"]]

    def at(self, x):
        """Channel gas and anode solution at position ``x``."""
        _, self.anode.z, memory = min(self.starts, key=lambda s: abs(s[0] - x))
        if memory is not None:
            self.anode.chemistry.theta, self.anode.chemistry.slope, self.anode.chemistry.u_last = memory
        gas = self.gas(self.sol.sol(x))
        return gas, self.anode.solve(gas, e_cell=self.e_cell)

    def charge(self, x):
        """Charge passed up to ``x`` in A/cm."""
        return self.sol.sol(x)[5]

    def current(self, x):
        """Current density at ``x``."""
        return self.at(x)[1]["i"]


class LimitChannel:
    """The channel for equilibrated reforming, equilibrated shift or no reaction.

    The channel gas is then a function of the charge q alone, so dq/dx = i(q) and x is the integral of dq/i. The
    currents come from :func:`limit_anode` at Chebyshev points of geometrically graded panels in q. A feed without the
    species that the case needs raises ``ValueError``.
    """

    EDGES = np.r_[0, 0.02, 0.06, 0.12, 0.2, 0.32, 0.48, 0.64, 1 - 0.7 ** np.arange(4, 26)]

    def __init__(self, cell, stream, mode, e_cell=0.5, length=CHANNEL["length"], nodes=9, ln_k=None, steps=16,
                 guess=None):
        self.cell, self.stream, self.mode, self.e_cell, self.length = cell, stream, mode, e_cell, length
        self.ln_k = cell.thermo.ln_k() if ln_k is None else ln_k
        self.steps = steps
        if mode != "none" and not ELEMENTS[0] @ FEED > 0:
            raise ValueError(f'the "{mode}" limit needs carbon in the feed; use "none" for H2 and steam')
        if mode == "shift" and not (FEED[1] > 0 and FEED[3] + FEED[4] > 0):
            raise ValueError('the "shift" limit needs CH4, and CO or CO2, in the feed')
        if not self.gas(0.0)[0, 0] > 1e-12:
            raise ValueError(f'the "{mode}" limit needs H2 in the feed' + ', or CO with steam' * (mode == "shift"))
        # the charge at which the open-circuit voltage has fallen to the cell voltage
        def open_circuit(share):
            return cell.voltage(0.0, self.gas(share * stream.charge / stream.P_e)[0])[0] - e_cell
        n = FEED * N_EL                                            # electrons per mole of feed: H2, CH4 and CO
        top = {"equilibrium": 1.0, "shift": (n[0] + n[4]) / n.sum(), "none": n[0] / n.sum()}[mode]
        self.q_end = brentq(open_circuit, 0.2 * top, top * (1 - 1e-6), xtol=1e-15) * stream.charge / stream.P_e
        t = np.cos(np.pi * (np.arange(nodes) + 0.5) / nodes)[::-1]
        a, b = self.EDGES[:-1, None], self.EDGES[1:, None]
        q = (a + (b - a) * (t + 1) / 2) * self.q_end
        start = None if guess is None else guess.ravel()
        self.i_nodes = limit_anode(cell, self.gas(q.ravel()), e_cell, mode, start, steps)[0].reshape(q.shape)
        cheb = np.polynomial.chebyshev
        self.panels, x, x_nodes = [], 0.0, []
        for low, high, current in zip(self.EDGES[:-1], self.EDGES[1:], self.i_nodes):
            series = cheb.chebint(cheb.chebfit(t, (high - low) / 2 * self.q_end / current, nodes - 1), lbnd=-1)
            self.panels.append((low, high, x, series))
            x_nodes.append(x + cheb.chebval(t, series))
            x += cheb.chebval(1.0, series)
        if x < length:
            raise RuntimeError("the charge panels end before the channel does")
        self.i_of_x = CubicSpline(np.concatenate(x_nodes), self.i_nodes.ravel())
        self.q_of_x = CubicSpline(np.concatenate(x_nodes), q.ravel())

    def gas(self, q):
        """Mole fractions of the channel gas after a charge ``q`` (A/cm)."""
        oxygen = np.atleast_1d(q) * self.stream.P_e / (2 * F * self.stream.flow)      # O atoms per mole of feed
        if self.mode == "none":
            return FEED + oxygen[:, None] * -NU_CELL
        b = ELEMENTS @ FEED + oxygen[:, None] * np.array([0.0, 0.0, 1.0])
        return equilibrate(b, self.ln_k) if self.mode == "equilibrium" else shift_equilibrate(b, FEED[1], self.ln_k)

    def charge(self, x):
        """Charge passed up to ``x`` (scalar) in A/cm."""
        if x <= 0:
            return 0.0
        low, high, x0, series = [p for p in self.panels if p[2] <= x][-1]
        value = np.polynomial.chebyshev.chebval
        t = brentq(lambda t: x0 + value(t, series) - x, -1 - 1e-9, 1 + 1e-9, xtol=1e-15)
        return (low + (high - low) * (t + 1) / 2) * self.q_end

    def at(self, x):
        """Channel gas, current and electrolyte pressures at ``x``."""
        gas = self.gas(self.charge(x))
        i, e = limit_anode(self.cell, gas, self.e_cell, self.mode, steps=self.steps)
        return gas[0], dict(i=i[0], e=e[0], dp=(e[0].sum() - 1) * ATM / 1e4)

    def current(self, x):
        """Current density at ``x``."""
        return self.at(x)[1]["i"]


# ------------------------------------------------------------------------------------------------ studies
def profile(channel, x):
    """Channel gas, current, pressure rise (kPa) and reversible potentials of a kinetic channel at stations ``x``."""
    rows = [channel.at(v) for v in x]
    gas = np.array([g for g, _ in rows])
    wall = np.array([a["e"] for _, a in rows])
    cell = channel.anode.cell
    with np.errstate(divide="ignore"):
        e_channel = cell.reversible(gas)
    return dict(x=np.asarray(x), gas=gas, i=np.array([a["i"] for _, a in rows]), dp=np.array([a["dp"] for _, a in rows]),
                e_wall=cell.reversible(wall), e_channel=e_channel, q=np.array([channel.charge(v) for v in x]))


STATIONS = np.linspace(0.0, 5.0, 41)


def scores(prof, data):
    """Root-mean-square distance of a kinetic run from every digitised curve of Figs. 6 and 8."""
    out = {}

    def rms(x, drawn, model):
        return float(np.sqrt(np.mean((CubicSpline(prof["x"], model)(x) - drawn) ** 2)))
    f = data["current"]
    f = f[f.curve == "kinetic"]
    out["i"] = rms(f.x_cm, f.i_A_cm2, prof["i"])
    for curve, key in (("Erev_interface_V", "e_wall"), ("dp_kPa", "dp")):
        f = data["fig6"][data["fig6"].curve == curve]
        out[key] = rms(f.x_cm, f.value, prof[key])
    f = data["fig6"][data["fig6"].curve == "Erev_channel_V"]
    pressures = CubicSpline(prof["x"], prof["gas"])(f.x_cm)
    out["e_channel"] = float(np.sqrt(np.mean((data["cell"].reversible(pressures) - f.value) ** 2)))
    for k, s in enumerate(SPECIES):
        f = data["species"][data["species"].species == s]
        out[s] = rms(f.x_cm, f.mole_fraction, prof["gas"][:, k])
    out["species"] = max(out[s] for s in SPECIES)
    return out


def ratio_peak(limit, prof, scan=400):
    """Largest ratio of the charge of a limit channel to that of a kinetic run, over 0.05 cm to the exit.

    Between tabulated stations both runs are read from cubic splines. The extremum is the root of the derivative,
    i_limit q_kinetic = i_kinetic q_limit, where the scan shows exactly one sign change; without an interior extremum
    the larger end is returned.
    """
    i_k, q_k = CubicSpline(prof["x"], prof["i"]), CubicSpline(prof["x"], prof["q"])

    def slope(x):
        return limit.i_of_x(x) * q_k(x) - i_k(x) * limit.q_of_x(x)

    def ratio(x):
        return float(limit.q_of_x(x) / q_k(x))
    x = np.linspace(0.05, prof["x"][-1], scan)
    change = np.flatnonzero(np.diff(np.sign(slope(x))))
    if len(change) > 1:
        raise RuntimeError("more than one extremum of the charge ratio")
    if len(change) == 0:
        best = max((x[0], x[-1]), key=ratio)
    else:
        best = brentq(slope, x[change[0]], x[change[0] + 1], xtol=1e-12)
        if ratio(best) < max(ratio(x[0]), ratio(x[-1])):
            best = max((x[0], x[-1]), key=ratio)
    return ratio(best), float(best), ratio(x[-1])


def exact_peak(limit, kinetic, low=1.5, high=3.5):
    """The same maximum with an anode solve at every trial position."""
    def slope(x):
        return limit.current(x) * kinetic.charge(x) - kinetic.current(x) * limit.charge(x)
    x = brentq(slope, low, high, xtol=1e-9)
    return limit.charge(x) / kinetic.charge(x), x


def drawn_ratio(current, method="fit", dashed=1.0):
    """Cumulative current ratio of the two drawn curves of Fig. 8, and the charges.

    ``method="fit"`` integrates a Chebyshev series of degree 8 through the stations of each curve; ``"linear"`` joins
    the stations by straight lines and extends the first and last one to the channel ends. ``dashed`` multiplies the
    equilibrium curve (break row). Returns ``(ratio(x), q_kinetic(x))``.
    """
    q = {}
    for curve, factor in (("kinetic", 1.0), ("equilibrium", dashed)):
        f = current[current.curve == curve]
        x, i = f.x_cm.to_numpy(), factor * f.i_A_cm2.to_numpy()
        if method == "fit":
            series = np.polynomial.Chebyshev.fit(x, i, 8).integ()
            q[curve] = lambda s, g=series: g(s) - g(0.0)
        else:
            x = np.r_[0.0, x, 5.0]
            i = np.r_[i[0] - (i[3] - i[0]) / (x[4] - x[1]) * x[1], i, i[-1] + (i[-1] - i[-4]) / (x[-2] - x[-5]) * (5 - x[-2])]
            total = np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(x))]

            def primitive(s, x=x, i=i, total=total):
                k = np.clip(np.searchsorted(x, s, side="right") - 1, 0, len(x) - 2)
                h = s - x[k]
                return total[k] + h * i[k] + 0.5 * h**2 * (i[k + 1] - i[k]) / (x[k + 1] - x[k])
            q[curve] = primitive
    return (lambda s: q["equilibrium"](s) / q["kinetic"](s)), q["kinetic"]


def scanned_maximum(f, low, high, n=400):
    """Maximum of ``f`` on an interval: a scan, one sign change of its differences asserted, then a golden search."""
    from scipy.optimize import minimize_scalar
    x = np.linspace(low, high, n)
    d = np.sign(np.diff(np.array([f(v) for v in x])))
    change = np.flatnonzero(np.diff(d))
    if len(change) != 1 or d[0] <= 0:
        raise RuntimeError("the scan does not show a single interior maximum")
    k = change[0]
    best = minimize_scalar(lambda v: -f(v), bounds=(x[k], x[k + 2]), method="bounded", options=dict(xatol=1e-9))
    return float(-best.fun), float(best.x)


def refit_equilibrium(cell_for, stream, target, start=None, n_par=2, x=STATIONS):
    """Fit constants of the equilibrium case to a current profile ``target`` at ``x``.

    ``cell_for(a, b, ...)`` builds the cell with factors on i*_H2, i*_O2 and, for ``n_par=3``, the diffusivities.
    The search is bounded at factors of e^-6 and e^6. It starts from the logarithms ``start``, by default a large
    i*_H2 and, for ``n_par=3``, small diffusivities, and stops at a relative change of 1e-3 in the sum of squares.
    Returns the factors, the root-mean-square distances before and after (A/cm2) and the fitted channel.
    """
    from scipy.optimize import least_squares
    memory, last = [None], []

    def miss(p):
        run = LimitChannel(cell_for(*np.exp(p)), stream, "equilibrium", nodes=6, steps=6, guess=memory[0])
        memory[0] = run.i_nodes
        last[:] = [run]
        return run.i_of_x(x) - target
    unfitted = miss(np.zeros(n_par))
    if start is None:
        start = {2: [3.0, -0.5], 3: [3.0, -0.2, -0.6]}[n_par]
    best = least_squares(miss, start, diff_step=1e-2, max_nfev=15, ftol=1e-3, bounds=(-6, 6))
    if not best.success:
        raise RuntimeError("the refit did not converge")
    miss(best.x)
    return np.exp(best.x), float(np.sqrt(np.mean(unfitted**2))), float(np.sqrt(np.mean(best.fun**2))), last[0]


TEST_GAS = np.array([0.33, 0.09, 0.35, 0.11, 0.12])


def graphite_activity(g_f):
    """Activity of graphite over the feed from 2 H2 + C = CH4, with dfG of methane (J/mol) in ``g_f``."""
    return np.exp(g_f / (R * T0)) * FEED[1] / FEED[0]**2 / (ATM / 1e6)


def reference_runs(cell, stream):
    """The channels of the reference routes: collocation for the kinetic case, charge integrals for the limits."""
    def kinetic(sticking="corrected", **kw):
        return KineticChannel(AnodeCollocation(cell, SurfaceMechanism(sticking)), stream, method="DOP853", **kw)
    return dict(kinetic=kinetic(rtol=1e-9), plain=kinetic("printed", rtol=1e-9),
                kinetic_0p8=kinetic(rtol=1e-8, e_cell=0.8, length=25.0, max_step=2.0),
                **{mode: LimitChannel(cell, stream, mode) for mode in ("equilibrium", "shift", "none")})


def check_table(cell, stream, runs, make_cell, dfg_ch4):
    """Every row of ``check_values.csv`` from the functions of this module."""
    v, th, u = {}, cell.thermo, TEST_GAS
    ln_k = th.ln_k()
    for temp in (973.15, 1073.15, 1173.15):
        tag = f"{temp:.0f}"
        v[f"ph2_star_atm_{tag}"] = p_star_h2(temp)
        v[f"theta_h_1atm_{tag}"] = hydrogen_coverage(1.0, temp)
        for nm, k in (("nist", th.ln_k(temp)), ("table", table_equilibrium(temp, "printed")),
                      ("table_mw", table_equilibrium(temp))):
            for j, r in enumerate(("smr", "wgs", "h2o")):
                v[f"lnk_{r}_{nm}_{tag}"] = k[j]
        v[f"ln_hco_loop_{tag}"] = loop_closures(temp)["HCO"]
    v.update(r_el_ohm_cm2=cell.r_el, po2_star_atm=cell.p_star_o2, i0_cathode=cell.i0_cathode, e0_atm_v=cell.e0)
    for p in (98, 75, 50, 25):
        v[f"ocv_h2_{p}"] = cell.reversible([p / 100, 0, 1 - p / 100, 0, 0]) - TABLE_II["eta_max"]
    v["heat_oxidation_feed_800c_j_mol"] = FEED @ th.heats()
    v["full_burn_mean_current"] = stream.charge / (stream.P_e * 5.0)
    v["eff_cap_0p5"], v["eff_cap_0p8"] = (stream.charge * e / stream.heat for e in (0.5, 0.8))
    v["util_from_printed_39p2"] = 0.392 / v["eff_cap_0p5"]
    for s, x in zip(SPECIES, equilibrate(ELEMENTS @ [0, 0.6, 0.4, 0, 0], ln_k)[0]):
        v[f"feed_eq_{s.lower()}"] = x
    v["graphite_activity_feed"] = graphite_activity(dfg_ch4)
    mech = SurfaceMechanism()
    rate, slope = mech(u[None])
    for s in ("Ni", "H", "COs", "O", "C"):
        v[f"theta_{s.lower()}_test"] = mech.theta[0, SURFACE.index(s)]
    v["s_ch4_test_mol_cm2_s"], v["s_co2_test_mol_cm2_s"] = rate[0, 1], rate[0, 3]
    v["order_ch4_test"] = slope[0, 1, 1] * u[1] / rate[0, 1]
    v["rate_control_27_28_test"] = mech.rate_control(u, (27, 28))
    v["q_over_k_smr_test"], v["q_over_k_wgs_test"] = approach(u, ln_k)
    a = AnodeCollocation(cell, SurfaceMechanism(), 22).solve(u, 0.5)
    v.update(i_kin_test=a["i"], dp_kpa_kin_test=a["dp"], xh2_tpb_kin_test=a["e"][0] / a["e"].sum(),
             xh2o_tpb_kin_test=a["e"][2] / a["e"].sum())
    v["i_kin_plain_test"] = AnodeCollocation(cell, SurfaceMechanism("printed")).solve(u, 0.5)["i"]
    for tag, (mode, gas) in limit_gases(u, ln_k).items():
        i, e = limit_anode(cell, gas, 0.5, mode)
        v[f"i_{tag}_test"], v[f"dp_kpa_{tag}_test"] = i[0], (e.sum() - 1) * ATM / 1e4
    for x, e_cell, tag in ((0.25, 0.22, "220mv"), (0.50, 0.03, "30mv")):
        gas = np.array([[x, 0, 1 - x, 0, 0]])
        v[f"i_h2_{100 * x:.0f}_at_{tag}"] = limit_anode(cell, gas, e_cell, "none")[0][0]
        v[f"i_limit_h2_{100 * x:.0f}"] = limiting_current(cell, gas)
    v.update(inlet_pressures(lambda c, m: AnodeCollocation(c, m), make_cell))
    v["dp_kpa_knudsen_estimate"] = (cell.L * v.pop("i_inlet") / (2 * F * cell.ct) * (1 / cell.d_kn[2] - 1 / cell.d_kn[0])
                                    * ATM / 1e4)
    kin, eq, plain = runs["kinetic"], runs["equilibrium"], runs["plain"]
    v["util_kin"], v["util_eq"] = (stream.utilisation(r.charge(5.0)) for r in (kin, eq))
    v["eff_kin"], v["eff_eq"], v["eff_kin_plain"] = (stream.efficiency(r.charge(5.0), 0.5) for r in (kin, eq, plain))
    v["i_kin_0"], v["i_eq_0"] = kin.current(0.0), eq.current(0.0)
    v["erev_tpb_kin_0"] = cell.reversible(kin.at(0.0)[1]["e"])
    for x in (1, 3, 5):
        gas, a = kin.at(float(x))
        v[f"i_kin_{x}"], v[f"dp_kpa_kin_{x}"], v[f"x_ch4_kin_{x}"] = a["i"], a["dp"], gas[1]
        v[f"erev_tpb_kin_{x}"] = cell.reversible(a["e"])
        v[f"de_conc_kin_{x}"] = cell.reversible(gas) - cell.reversible(a["e"])
        v[f"i_eq_{x}"], v[f"charge_ratio_{x}"] = eq.current(float(x)), eq.charge(x) / kin.charge(x)
    v["charge_ratio_5_plain"] = eq.charge(5.0) / plain.charge(5.0)
    v["x_co_co2_crossing_kin_cm"], v["x_co_co2_crossing_plain_cm"] = crossing(kin), crossing(plain)
    v["charge_ratio_max"], v["charge_ratio_max_x_cm"] = exact_peak(eq, kin)
    v["util_kin_at_ratio_max"] = stream.utilisation(kin.charge(v["charge_ratio_max_x_cm"]))
    v["x_ch4_eq_below_1e-2_cm"] = brentq(lambda x: eq.gas(eq.charge(x))[0, 1] - 1e-2, 0.05, 1.0, xtol=1e-12)
    v["util_none"], v["util_shift"] = (stream.utilisation(runs[m].charge(5.0)) for m in ("none", "shift"))
    v["eff_kin_0p8_25cm"] = stream.efficiency(runs["kinetic_0p8"].charge(25.0), 0.8)
    return v


def approach(u, ln_k):
    """Q/K of reforming and shift for pressures ``u`` (atm), last axis the species."""
    u = np.asarray(u)
    return (u[..., 0]**3 * u[..., 4] / (u[..., 1] * u[..., 2]) / np.exp(ln_k[0]),
            u[..., 0] * u[..., 3] / (u[..., 4] * u[..., 2]) / np.exp(ln_k[1]))


def limit_gases(u, ln_k):
    """The three limiting cases at a test gas: mode and channel gas with the same element amounts."""
    b = u[None] @ ELEMENTS.T
    return {"none": ("none", u[None]), "equil": ("equilibrium", equilibrate(b, ln_k)),
            "shift": ("shift", shift_equilibrate(b, u[1], ln_k))}


def crossing(channel):
    """Position where the channel holds as much CO as CO2 (one root on 0.3 to 2 cm)."""
    from pymrm.checks import find_roots
    found = find_roots(lambda x: float(np.diff(channel.gas(channel.sol.sol(x))[3:])[0]), 0.3, 2.0)["roots"]
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} CO = CO2 crossings")
    return found[0]


def limiting_current(cell, gas):
    """Largest current an unreacted gas can carry: hydrogen reaches zero at the electrolyte (bisection)."""
    low, high = 1.0, 9.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        feasible = np.isfinite(integrate_limit(cell, gas, np.array([mid]), "none", 8)).all()
        low, high = (mid, high) if feasible else (low, mid)
    return low


def inlet_pressures(make_anode, make_cell):
    """Pressure rise (kPa) at the channel inlet at 0.5 V, and with one ingredient changed at the same current."""
    base = make_anode(make_cell(), SurfaceMechanism()).solve(FEED, 0.5)
    i, out = base["i"], {"dp_kpa_inlet": base["dp"], "i_inlet": base["i"]}
    for tag, kw in (("no_darcy", dict(darcy=0.0)), ("equal_dk_h2", dict(equal_knudsen="H2")),
                    ("equal_dk_h2o", dict(equal_knudsen="H2O"))):
        out[f"dp_kpa_inlet_{tag}"] = make_anode(make_cell(**kw), SurfaceMechanism()).solve(FEED, i_set=i)["dp"]
    out["dp_kpa_inlet_no_reaction"] = make_anode(make_cell(), NoReaction()).solve(FEED, i_set=i)["dp"]
    return out


def channel_case(make_cell, data, n=20, length=5.0, e_cell=0.5, perimeter=CHANNEL["P_e"], sticking="corrected",
                 scale=None, limit=None, u0=CHANNEL["u0"], **cell_kw):
    """One kinetic channel by finite volumes, compared with its own equilibrium case and the digitised curves.

    ``cell_kw`` goes to :class:`Cell`. ``limit`` is the equilibrium channel to compare with; when it belongs to other
    cell constants, pass None and give its node currents as ``data["guess"]`` to start from.
    """
    cell = make_cell(**cell_kw)
    stream = FuelStream(cell, perimeter, u0)
    run = KineticChannel(AnodeFV(cell, SurfaceMechanism(sticking, scale), n), stream, e_cell, length)
    prof = profile(run, STATIONS * length / 5.0)
    if limit is None:
        limit = LimitChannel(cell, stream, "equilibrium", e_cell, length, nodes=6, steps=8)
    peak, x_peak, end = ratio_peak(limit, prof)
    out = dict(run=run, prof=prof, limit=limit, stream=stream, peak=peak, x_peak=x_peak, exit=end,
               eff=100 * stream.efficiency(run.charge(length), e_cell), util=stream.utilisation(run.charge(length)),
               restarts=run.restarts)
    if length == 5.0 and e_cell == 0.5:
        out.update(scores(prof, data))
    return out


def near_half_share(anode, gas, e_cell=0.5):
    """Share of the methane consumed in the half of the anode next to the channel (finite volumes, even ``n``)."""
    flux = anode.solve(gas, e_cell)["flux"][:, 1]
    return (flux[0] - flux[anode.n // 2]) / (flux[0] - flux[-1])
