"""One-dimensional front model of a bed of bark that burns from the top down.

The frame moves with the front: ``x`` runs from the fresh fuel (``x = 0``, where
air and fuel enter) to the char side, so that solid and gas both flow towards
``+x``. The front speed ``V`` is an unknown, fixed by the extra equation
``Ts = 500 K`` at ``x = 0.05 m``. Kinetics and most properties are printed in
Tinaut et al. (2008), Fuel Process. Technol. 89, 1076; the inputs that the paper
does not print are the fields of :class:`Closures`.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import block_array, csc_array, diags_array
from pymrm import (NewtonBreakdown, NumJac, compute_boundary_values,
                   construct_convflux_upwind, construct_div,
                   construct_grad, newton)

R_GAS = 8.314            # J/mol/K
SIGMA = 5.67e-8          # W/m2/K4 (the paper prints 5.76e-8)
PRESSURE = 101325.0      # Pa
T_REF = 298.15           # K
T_AIR = 293.0            # K, inlet and room, CHOSEN
M_C, M_H, M_O = 0.012011, 1.008e-3, 15.999e-3   # kg/mol
M_GAS = {"N2": 0.0280134, "O2": 0.031998, "CO2": 0.044009,
         "H2O": 0.018015, "CO": 0.02801, "H2": 0.002016}   # kg/mol

# Bark, Table 8 (dry basis unless stated)
Y_CHAR = 0.2573 / 0.8909            # kg char (pure C) per kg dry fuel
MOISTURE, DRY = 0.1091, 0.8909      # of the wet fuel
A_C = (0.5549 - Y_CHAR) / M_C       # mol C in the volatiles of 1 kg dry fuel
A_H = 0.0556 / M_H                  # mol H
A_O = 0.3774 / M_O                  # mol O
O2_VOL = A_C + A_H / 4 - A_O / 2    # mol O2 to burn the volatiles of 1 kg
O2_FUEL = 0.5549 / M_C + A_H / 4 - A_O / 2   # mol O2 to burn 1 kg dry fuel
LHV_BARK, LHV_CHAR = 19967.86e3, 31300e3     # J/kg, Tables 8 and 6

C5_AIR = 0.1219                     # kg/m2/s, air flux of condition C5
RHO_BULK = {4: 217.5, 9: 193.0, 15: 194.0}   # kg/m3, from Fig. 7a over 7b
TUBE_DIAMETER = 0.05     # m, inner diameter of the tube; sets the wall area per bed volume
#: condition: particle size (mm), air flux (kg/m2/s)
CONDITIONS = {"C9": (4, 0.0621), "C2": (4, 0.1197), "C12": (4, 0.1825),
              "C10": (9, 0.0617), "C5": (9, 0.1219), "C11": (9, 0.1813),
              "C3": (15, 0.0596), "C6": (15, 0.1212), "C4": (15, 0.1833)}

# NIST Shomate coefficients: lower end of the range (K), A, B, C, D, E and the
# enthalpy of formation (kJ/mol).
SHOMATE = {
    "N2": [(500, 19.50583, 19.88705, -8.598535, 1.369784, .527601, 0.),
           (0, 28.98641, 1.853978, -9.647459, 16.63537, .000117, 0.)],
    "O2": [(700, 30.03235, 8.772972, -3.988133, .788313, -.741599, 0.),
           (0, 31.32234, -20.23531, 57.86644, -36.50624, -.007374, 0.)],
    "CO": [(1300, 35.15070, 1.300095, -.205921, .013550, -3.282780, -110.5271),
           (0, 25.56759, 6.096130, 4.054656, -2.671301, .131021, -110.5271)],
    "CO2": [(1200, 58.16639, 2.720074, -.492289, .038844, -6.447293, -393.5224),
            (0, 24.99735, 55.18696, -33.69137, 7.948387, -.136638, -393.5224)],
    "H2O": [(0, 30.092, 6.832514, 6.793435, -2.534480, .082139, -241.8264)],
    "H2": [(1000, 18.563083, 12.257357, -2.859786, .268238, 1.977990, 0.),
           (0, 33.066178, -11.363417, 11.432816, -2.772874, -.158558, 0.)]}


def _primitive(coef, t):
    """Integral of the Shomate heat capacity over t = T/1000, in kJ/mol."""
    a, b, c, d, e = coef
    return t * (a + t * (b / 2 + t * (c / 3 + t * d / 4))) - e / t


def _enthalpy_table():
    """Shomate ranges with the constant that makes the enthalpy continuous."""
    table = {}
    for name, ranges in SHOMATE.items():
        low = ranges[-1][1:6]
        shift = ranges[-1][6] - _primitive(low, T_REF / 1000)
        rows = [(0.0, low, shift)]
        if len(ranges) == 2:
            t_edge = ranges[0][0] / 1000
            high = ranges[0][1:6]
            rows.append((t_edge, high, _primitive(low, t_edge) + shift
                         - _primitive(high, t_edge)))
        table[name] = rows
    return table


_TABLE = _enthalpy_table()
#: the constants F of the NIST tables, low and high range, kJ/mol
_NIST_F = {"N2": (-8.671914, -4.935202), "O2": (-8.903471, -11.32468),
           "CO": (-118.0089, -127.8375), "CO2": (-403.6075, -425.9186),
           "H2O": (-250.8810,), "H2": (-9.980797, -1.147438)}


def enthalpy(name, temp, tabulated=False):
    """Molar enthalpy of a gas, formation included.

    Parameters
    ----------
    name : str
        ``"N2"``, ``"O2"``, ``"CO"``, ``"CO2"``, ``"H2O"`` or ``"H2"``.
    temp : array_like
        Temperature in K.
    tabulated : bool, optional
        Take the integration constants of the NIST tables, which leave steps
        of a few J/mol between two ranges; by default the enthalpy is made
        continuous, which the Newton solver needs.

    Returns
    -------
    ndarray
        Enthalpy in J/mol, the enthalpy of formation at 298.15 K.
    """
    t = np.asarray(temp, dtype=float) / 1000
    rows = _TABLE[name]
    if tabulated:
        rows = [(r[0], r[1], f) for r, f in zip(rows, _NIST_F[name])]
    out = _primitive(rows[0][1], t) + rows[0][2]
    if len(rows) == 2:
        out = np.where(t >= rows[1][0], _primitive(rows[1][1], t) + rows[1][2], out)
    return 1000 * out


_H_CO2, _H_H2O = float(enthalpy("CO2", T_REF)), float(enthalpy("H2O", T_REF))
H_CHAR0 = LHV_CHAR + _H_CO2 / M_C                       # J/kg
H_VOL0 = (LHV_BARK - Y_CHAR * LHV_CHAR) + A_C * _H_CO2 + A_H / 2 * _H_H2O
#: brings the heat of evaporation to 2.44 MJ/kg
D_EVAP = 2.44e6 - (_H_H2O + 285.8e3) / M_GAS["H2O"]


def h_moisture(temp):
    """Enthalpy of the liquid water in J/kg."""
    return -285.8e3 / M_GAS["H2O"] + 4180 * (temp - T_REF)


def h_char(temp):
    """Enthalpy of the char in J/kg (heat capacity 0.36 T + 1390, Table 6)."""
    return H_CHAR0 + 0.18 * (temp**2 - T_REF**2) + 1390 * (temp - T_REF)


def h_dry_fuel(temp):
    """Enthalpy of the dry fuel in J/kg (3.86 T + 103.1, constant above 900 K)."""
    cut = np.minimum(temp, 900.0)
    return (Y_CHAR * H_CHAR0 + H_VOL0 + 1.93 * (cut**2 - T_REF**2)
            + 103.1 * (cut - T_REF) + (3.86 * 900 + 103.1) * (temp - cut))


def h_volatiles(temp, heat_pyrolysis=0.0):
    """Enthalpy of the volatiles in J per kg of the dry fuel they came from."""
    return (H_VOL0 + heat_pyrolysis
            + (1 - Y_CHAR) * 2100 * (temp - T_REF))


def rate_gasification(temp):
    """Printed surface rate constant of C + CO2 in m/s (Table 5)."""
    return 3.42 * temp * np.exp(-129.7e3 / (R_GAS * temp))


def rate_char_oxygen(temp):
    """Printed surface rate constant of char with oxygen in m/s (Table 5)."""
    return 1.7 * temp * np.exp(-74.83e3 / (R_GAS * temp))


@dataclass(frozen=True)
class Closures:
    """Inputs that the paper does not print, and switches for the scans.

    Attributes
    ----------
    void : float
        Void fraction of the bed.
    ka_dp : float
        Absorption coefficient for radiation times the particle size.
    mixing : float
        Mixing length of the gas flame over the particle size.
    f_co2, f_steam : float
        Factors on the rates of char with CO2 and with steam.
    char_to_co : float
        1 when char burns to CO (as printed), 0 when it burns to CO2.
    f_char_oxygen : float
        Factor on the rate of char with oxygen.
    f_pyrolysis : float
        Factor on the printed pyrolysis rate.
    heat_pyrolysis : float
        Heat taken up by pyrolysis in J/kg dry fuel; the volatiles carry it.
    ks_const : float or None
        Constant solid conductivity in W/m/K; ``None`` for the printed one.
    gas_exchange : float
        1 gives the gas the enthalpy that the solid loses; another value is a
        defect used in a break row.
    """

    void: float = 0.5
    ka_dp: float = 0.63
    mixing: float = 0.5
    f_co2: float = 1.0
    f_steam: float = 1.0
    char_to_co: float = 1.0
    f_char_oxygen: float = 1.0
    f_pyrolysis: float = 1.0
    heat_pyrolysis: float = 0.0
    ks_const: float | None = None
    gas_exchange: float = 1.0


@dataclass(frozen=True)
class StoringTube:
    """A tube wall that takes up heat and passes some of it to the room.

    Attributes
    ----------
    outer : float
        Coefficient from the tube to the room in W/m2/K; a constant that
        :meth:`BarkFront.fit` can vary.
    capacity : float
        Heat capacity per area of tube in J/m2/K.
    conduction : float
        Conductivity times wall thickness in W/K.
    """

    outer: float
    capacity: float = 24e3
    conduction: float = 24e3 / 3.9e6 * 20


def make_tube(capacity, outer=6.0):
    """Tube of a heat capacity per area (J/m2/K); steel sets the conduction."""
    return StoringTube(outer, capacity, capacity / 3.9e6 * 20)


def make_faces(length=0.30, fine=1e-3, growth=1.06, coarsest=6e-3, fine_end=0.10):
    """Cell faces: equal cells to `fine_end`, then stretched up to `coarsest`."""
    faces = list(np.linspace(0, fine_end, round(fine_end / fine) + 1))
    step = fine
    while faces[-1] < length - 1e-9:
        step = min(step * growth, coarsest)
        faces.append(faces[-1] + step)
    faces = np.array(faces)
    tail = faces > fine_end + 1e-12
    faces[tail] = fine_end + ((faces[tail] - fine_end)
                              * (length - fine_end) / (faces[-1] - fine_end))
    return faces


# Field order. The same index names the balance that goes with the field.
TS, TG, WET, FUEL, CHAR, O2, CO2, H2O, CO, H2, VOL, IP, IM, TW = range(14)
SOLID = [TS, WET, FUEL, CHAR]
GAS = [TG, O2, CO2, H2O, CO, H2, VOL]
SCALE = np.array([1e3, 1e3, 100., 100., 100., 1., 1., 1., 1., 1., 1e-2, 1e5, 1e5, 1e3])
ROW = np.array([1e5, 1e5, 1e-2, 1e-2, 1e-2, 1., 1., 1., 1., 1., 1e-2, 1e5, 1e5, 1e4])
V_UNIT = 1e-2 / 60       # m/s, the scaled speed counts in 10 mm/min
X_FRONT, T_FRONT = 0.05, 500.0   # m, K: the front is where Ts = 500 K
SLACK = 1.0              # path only: 1000 K off at the front for 10 mm/min


class BarkFront:
    """Steady front in a bed of bark with the front speed as an unknown.

    Parameters
    ----------
    size_mm : int
        Particle size, 4, 9 or 15 mm.
    air : float
        Air flux in kg/m2/s.
    zeta : float
        Factor on the coefficient between gas and particles.
    wall : float
        Coefficient to the tube wall at the air flux of C5, gas and particles
        together, in W/m2/K.
    closures : Closures, optional
        Inputs that the paper does not print.
    tube : StoringTube or None, optional
        A tube that stores heat; ``None`` for a wall at room temperature.
    faces : ndarray, optional
        Cell faces in m.
    speed : float, optional
        Start value of the front speed in mm/min.
    """

    diameter = TUBE_DIAMETER

    def __init__(self, size_mm, air, zeta, wall=0.0, closures=None, tube=None,
                 faces=None, speed=13.0):
        if size_mm not in RHO_BULK:
            raise ValueError(f"no bulk density for particles of {size_mm} mm: add one to "
                             f"RHO_BULK (known: {sorted(RHO_BULK)} mm)")
        self.dp, self.air = size_mm * 1e-3, air
        self.closures = closures or Closures()
        self.tube = tube
        self.par = np.array([speed * 1e-3 / 60 / V_UNIT, zeta, wall / 10,
                             0.0 if tube is None else tube.outer / 10])
        self.x_f = make_faces() if faces is None else np.asarray(faces)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.n = self.x_c.size
        self.nf = 13 if tube is None else 14
        self.rho = RHO_BULK[size_mm]
        self.fuel0 = DRY * self.rho
        self.n_o2 = 0.2314 * air / M_GAS["O2"]
        self.n_n2 = 0.7686 * air / M_GAS["N2"]
        self.kelvin_wall = T_AIR
        self.converged = False
        self._build_operators()

    # ---- operators, assembled once ----
    def _inlet(self):
        """Fields of the fresh fuel and the air at x = 0."""
        y = np.zeros((1, self.nf))
        y[0, [TS, TG]] = T_AIR
        y[0, WET], y[0, FUEL] = MOISTURE * self.rho, self.fuel0
        y[0, O2] = self.n_o2
        y[0, [IP, IM]] = SIGMA * T_AIR**4
        if self.tube is not None:
            y[0, TW] = T_AIR
        return y / SCALE[:self.nf]

    def _build_operators(self):
        """Transport operators; every one acts on a pointwise function of y."""
        shape, nf = (self.n, self.nf), self.nf
        row = 1 / ROW[:nf]

        def pick(fields, weight=1.0):
            mask = np.zeros(shape)
            mask[:, fields] = weight * row[fields]
            return diags_array(mask.ravel(), format="csc")

        div = construct_div(shape, self.x_f, nu=0)       # nu = 0: flat bed
        out = {"outflow": True}
        # x = 0: the convected quantity has its inlet value; x = L: free outlet
        inlet = {"a": 0, "b": 1, "d": self.carried(self._inlet())}
        fwd, fwd_bc = construct_convflux_upwind(shape, self.x_f, self.x_c,
                                                (inlet, out), v=1.0)
        # I- runs towards -x and enters at x = L with the value sigma Ts^4 there
        enter = {"a": 0, "b": 1, "d": 1.0}
        bwd, bwd_bc = construct_convflux_upwind(shape, self.x_f, self.x_c,
                                                (out, enter), v=-1.0)
        fwd, fwd_bc = div @ fwd, np.asarray((div @ fwd_bc).todense()).ravel()
        bwd, bwd_bc = div @ bwd, np.asarray((div @ bwd_bc).todense()).ravel()
        gas, solid = pick(GAS + [IP]), pick(SOLID)
        self.adv_gas = gas @ fwd + pick([IM]) @ bwd
        self.adv_gas_bc = gas @ fwd_bc
        self.adv_sol, self.adv_sol_bc = solid @ fwd, solid @ fwd_bc
        # weight of sigma Ts^4 of the last cell in the balance of I-
        self.im_enter = bwd_bc.reshape(shape)[:, IM]
        # heat conduction acts on the integral of k dT: Ts = T_AIR at x = 0 for
        # the particles, no conduction through x = 0 for the gas, none at x = L
        fixed, closed = {"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0}
        grad_fix, _ = construct_grad(shape, self.x_f, self.x_c, (fixed, closed))
        grad_no, _ = construct_grad(shape, self.x_f, self.x_c, (closed, closed))
        self.cond = pick([TS]) @ (div @ grad_fix) + pick([TG]) @ (div @ grad_no)
        if self.tube is not None:
            tube = pick([TW], self.tube.capacity)
            self.adv_sol = self.adv_sol + tube @ fwd
            self.adv_sol_bc = self.adv_sol_bc + tube @ fwd_bc
            self.cond = self.cond + pick([TW]) @ (div @ grad_fix)
        self.numjac = NumJac(shape)      # pointwise: all fields of one cell
        store = np.zeros(shape)
        store[:, SOLID] = row[SOLID]
        store[:, GAS] = row[GAS]         # path to the steady state only
        if self.tube is not None:
            store[:, TW] = row[TW] * self.tube.capacity
        self.store = store.ravel()
        self.row_front = self._reader(X_FRONT)

    def _reader(self, x):
        """Weights that read a cell field at x by linear interpolation."""
        i = int(np.clip(np.searchsorted(self.x_c, x) - 1, 0, self.n - 2))
        w = (x - self.x_c[i]) / (self.x_c[i + 1] - self.x_c[i])
        return i, w

    # ---- pointwise functions ----
    def carried(self, y):
        """Quantities that the streams carry, one per balance."""
        u = y * SCALE[:self.nf]
        ts, tg = u[:, TS], u[:, TG]
        w = u.copy()
        w[:, TS] = (u[:, WET] * h_moisture(ts) + u[:, FUEL] * h_dry_fuel(ts)
                    + u[:, CHAR] * h_char(ts) + 2 * ts)
        w[:, TG] = (self.n_n2 * enthalpy("N2", tg)
                    + u[:, VOL] * h_volatiles(tg, self.closures.heat_pyrolysis))
        for name, k in (("O2", O2), ("CO2", CO2), ("H2O", H2O), ("CO", CO), ("H2", H2)):
            w[:, TG] += u[:, k] * enthalpy(name, tg)
        return w

    def conducted(self, y):
        """Integral of k dT from T_AIR, so that its gradient is the heat flux."""
        c = self.closures
        w = np.zeros_like(y)
        ts, tg = 1e3 * y[:, TS], 1e3 * y[:, TG]
        if c.ks_const is None:          # printed: 0.13 + 3e-4 (T - 273)
            w[:, TS] = (0.13 * (ts - T_AIR)
                        + 1.5e-4 * ((ts - 273)**2 - (T_AIR - 273)**2))
        else:
            w[:, TS] = c.ks_const * (ts - T_AIR)
        w[:, TG] = c.void * 25.77e-3 * tg
        if self.tube is not None:
            w[:, TW] = self.tube.conduction * (1e3 * y[:, TW] - T_AIR)
        return w

    def rates(self, u):
        """Local rates and transfer coefficients at the fields `u` (SI units).

        Returns
        -------
        dict
            Drying and pyrolysis in kg/m3/s, char reactions and burning of the
            volatiles, CO and H2 (as O2 used) in mol/m3/s, `heat` in W/m3/K.
        """
        c, dp = self.closures, self.dp
        ts, tg = u[:, TS], np.minimum(u[:, TG], 3000.0)
        rt = R_GAS * ts
        kd = 5.13e10 * np.exp(-88e3 / rt)
        kp = c.f_pyrolysis * (1.44e4 * np.exp(-88.6e3 / rt)
                              + 4.13e6 * np.exp(-112.7e3 / rt)
                              + 7.38e5 * np.exp(-106.5e3 / rt))
        area = 6 * (1 - c.void) / dp
        n_i = u[:, [O2, CO2, H2O, CO, H2]]
        total = self.n_n2 + n_i.sum(axis=1) + 30 * u[:, VOL]
        flux = (self.n_n2 * M_GAS["N2"] + (1 - Y_CHAR) * u[:, VOL]
                + n_i @ np.array([M_GAS[k] for k in ("O2", "CO2", "H2O", "CO", "H2")]))
        re = flux * dp / (1.85e-5 * (tg / 298)**0.7)
        re06 = np.maximum(re, 0)**0.6 * 0.7**(1 / 3)
        h_m = (2 + 0.6 * re06) * 2e-5 * (tg / 298)**1.75 / dp
        conc = PRESSURE / (R_GAS * tg) / total
        a_char = area * u[:, CHAR] / (u[:, CHAR] + 0.02 * self.fuel0)

        def surface(k, flow):
            return a_char * k * h_m / (k + h_m) * flow * conc

        kg1 = rate_gasification(ts)
        demand = [O2_VOL * u[:, VOL], u[:, CO] / 2, u[:, H2] / 2]
        mixed = (4 * u[:, O2] / (c.mixing * dp)
                 / (u[:, O2] + sum(demand) + 1e-3 * self.n_o2))
        return {"dry": kd / (1 + 0.02 * kd) * u[:, WET],
                "pyr": kp / (1 + 0.02 * kp) * u[:, FUEL],
                "c5": surface(c.f_char_oxygen * rate_char_oxygen(ts), u[:, O2]),
                "g1": surface(c.f_co2 * kg1, u[:, CO2]),
                "g3": surface(c.f_steam * 1.67 * kg1, u[:, H2O]),
                "vol": mixed * demand[0], "co": mixed * demand[1],
                "h2": mixed * demand[2],
                "heat": (2 + 1.1 * re06) * 25.77e-3 / dp * area}

    def wall_flux(self, u, wall=None):
        """Heat to the wall per bed volume, gas and particles apart, in W/m3."""
        wall = 10 * self.par[2] if wall is None else wall
        t_wall = self.kelvin_wall if self.tube is None else u[:, TW]
        per_area = 4 / self.diameter
        gas = 0.636 * wall * self.air / C5_AIR * per_area * (u[:, TG] - t_wall)
        solid = 0.364 * wall * per_area * (u[:, TS] - t_wall)
        return gas, solid

    def sources(self, y, par):
        """Source term of every balance, scaled as the rows of the residual."""
        c = self.closures
        u = y * SCALE[:self.nf]
        ts, tg = u[:, TS], u[:, TG]
        r = self.rates(u)
        burn, co = r["c5"], c.char_to_co
        s = np.zeros_like(y)
        s[:, WET] = -r["dry"]
        s[:, FUEL] = -r["pyr"]
        s[:, CHAR] = (Y_CHAR * r["pyr"]
                      - M_C * ((1 + co) * burn + r["g1"] + r["g3"]))
        s[:, O2] = -burn - r["vol"] - r["co"] - r["h2"]
        s[:, CO2] = (A_C / O2_VOL * r["vol"] + 2 * r["co"] - r["g1"]
                     + (1 - co) * burn)
        s[:, H2O] = (r["dry"] / M_GAS["H2O"] + A_H / 2 / O2_VOL * r["vol"]
                     + 2 * r["h2"] - r["g3"])
        s[:, CO] = 2 * co * burn + 2 * r["g1"] + r["g3"] - 2 * r["co"]
        s[:, H2] = r["g3"] - 2 * r["h2"]
        s[:, VOL] = r["pyr"] - r["vol"] / O2_VOL
        # enthalpy that changes phase: products leave at Ts, gas arrives at Tg
        change = (r["dry"] * enthalpy("H2O", ts) / M_GAS["H2O"]
                  + r["pyr"] * h_volatiles(ts, c.heat_pyrolysis)
                  + (2 * co * burn + 2 * r["g1"] + r["g3"]) * enthalpy("CO", ts)
                  + (1 - co) * burn * enthalpy("CO2", ts)
                  + r["g3"] * enthalpy("H2", ts) - burn * enthalpy("O2", tg)
                  - r["g1"] * enthalpy("CO2", tg) - r["g3"] * enthalpy("H2O", tg))
        heat = par[1] * r["heat"] * (ts - tg)
        wall_g, wall_s = self.wall_flux(u, 10 * par[2])
        ka, black = c.ka_dp / self.dp, SIGMA * ts**4
        s[:, TS] = (ka * (u[:, IP] + u[:, IM] - 2 * black) - heat - wall_s
                    - change - r["dry"] * D_EVAP)
        s[:, TG] = heat - wall_g + c.gas_exchange * change
        s[:, IP] = ka * (black - u[:, IP])
        s[:, IM] = ka * (black - u[:, IM]) - self.im_enter * black
        if self.tube is not None:
            s[:, TW] = ((wall_g + wall_s) * self.diameter / 4
                        - 10 * par[3] * (u[:, TW] - T_AIR))
        return s / ROW[:self.nf]

    # ---- residual and Jacobian ----
    def residual(self, z, free, target, old=None, dt=None, soft=None):
        """Residual and Jacobian of the balances and of the extra equations.

        Parameters
        ----------
        z : ndarray
            Scaled fields, flattened, followed by the free constants.
        free : list of int
            Which of front speed (0), zeta (1), wall coefficient (2) and
            coefficient from the tube to the room (3) are free.
        target : list of tuple
            One ``(x, temperature)`` for every free constant: Ts at x.
        old : ndarray, optional
            Carried quantities at the start of an implicit step of size `dt`.
        soft : float, optional
            Used on the path only: the front speed may differ from `soft`
            (scaled) by 10 mm/min for every 1000 K that Ts at the front is off.

        Returns
        -------
        tuple
            Residual vector and sparse Jacobian.
        """
        m = self.n * self.nf
        y, par = z[:m].reshape(self.n, self.nf), self.par.copy()
        par[free] = z[m:]
        speed = par[0] * V_UNIT
        w, jac_w = self.numjac(self.carried, y)
        k, jac_k = self.numjac(self.conducted, y)
        s, jac_s = self.numjac(lambda v: self.sources(v, par), y)
        adv = self.adv_gas + speed * self.adv_sol
        solid = self.adv_sol @ w.ravel() + self.adv_sol_bc
        g = (self.adv_gas @ w.ravel() + self.adv_gas_bc + speed * solid
             - self.cond @ k.ravel() - s.ravel())
        if dt is not None:
            g = g + self.store / dt * (w.ravel() - old)
            adv = adv + diags_array(self.store / dt, format="csc")
        jac = adv @ jac_w - self.cond @ jac_k - jac_s
        cols = []
        for p in free:
            if p == 0:
                cols.append(V_UNIT * solid)
            else:               # the sources are linear in the other constants
                bumped = par.copy()
                bumped[p] += 1.0
                cols.append((s - self.sources(y, bumped)).ravel())
        rows, extra = np.zeros((len(free), m)), np.zeros(len(free))
        for j, (x, temp) in enumerate(target):
            i, weight = self._reader(x)
            rows[j, i * self.nf + TS] = 1 - weight
            rows[j, (i + 1) * self.nf + TS] = weight
            extra[j] = rows[j] @ z[:m] - temp / 1e3
        corner = np.zeros((len(free), len(free)))
        if soft is not None:
            extra[0] -= SLACK * (z[m] - soft)
            corner[0, 0] = -SLACK
        jac = block_array([[jac, csc_array(np.array(cols).T)],
                           [csc_array(rows), csc_array(corner)]], format="csc")
        return np.concatenate([g, extra]), jac

    # ---- solution ----
    def initial_state(self):
        """A burnt bed behind a smooth front, 500 K at x = 0.05 m."""
        y = np.repeat(self._inlet() * SCALE[:self.nf], self.n, axis=0)
        s = 1 / (1 + np.exp(-(self.x_c - X_FRONT - 4e-3) / 3e-3))
        y[:, TS] = T_AIR + (T_FRONT - T_AIR) * np.exp(
            np.minimum(self.x_c - X_FRONT, 0) / 4e-3)
        hot = self.x_c > X_FRONT
        y[hot, TS] = T_FRONT + 600 * (1 - np.exp(-(self.x_c[hot] - X_FRONT) / 8e-3))
        y[:, TG] = y[:, TS] + 300 * s
        y[:, WET] *= 1 - s
        y[:, FUEL] *= 1 - s
        y[:, CHAR] = 0.8 * Y_CHAR * self.fuel0 * s
        y[:, O2] = self.n_o2 * (1 - s) + 1e-4
        y[:, CO2] = 0.6 * self.n_o2 * s
        y[:, H2O] = 0.6 * self.n_o2 * s
        y[:, CO] = 0.2 * self.n_o2 * s
        y[:, [IP, IM]] = SIGMA * y[:, [TS]]**4
        return y / SCALE[:self.nf]

    def _newton(self, z, free, target, old=None, dt=None, soft=None, maxfev=12,
                tol=1e-7):
        """One call of pymrm's Newton solver; returns the state or None."""
        low, high = np.full(z.size, -1e-6), np.full(z.size, np.inf)
        temps = [TS, TG] if self.tube is None else [TS, TG, TW]
        shape, m = (self.n, self.nf), self.n * self.nf
        low[:m].reshape(shape)[:, temps] = 0.25      # 250 K
        high[:m].reshape(shape)[:, temps] = 4.0      # 4000 K
        try:
            sol = newton(self.residual, z, args=(free, target, old, dt, soft),
                         maxfev=maxfev, tol=tol, bounds=(low, high))
        except (NewtonBreakdown, FloatingPointError):
            return None
        return sol.x if sol.success else None

    def march(self, y, dt=0.02, dt_end=5e4, grow=1.6):
        """Implicit steps that grow until the front is steady.

        Parameters
        ----------
        y : ndarray
            Scaled fields at the start.
        dt, dt_end, grow : float
            First step (s), step at which the state counts as steady, growth.

        Returns
        -------
        bool
            False when the front goes out or a step cannot be solved.
        """
        m = self.n * self.nf
        z, tries = np.append(y.ravel(), self.par[0]), 0
        target = [(X_FRONT, T_FRONT)]
        while dt < dt_end:
            old = self.carried(z[:m].reshape(self.n, self.nf)).ravel()
            new = self._newton(z, [0], target, old, dt, z[m], tol=1e-5)
            tries += 1
            if new is None:
                dt /= 4
                if dt < 1e-5 or tries > 300:
                    return False
                continue
            if new[m] < 0.02:            # slower than 0.2 mm/min: gone out
                return False
            z, dt = new, dt * grow
        return self._accept(self._newton(z, [0], target, maxfev=20), [0])

    def _accept(self, z, free):
        """Store a converged state; False for a failed solve."""
        if z is None:
            return False
        m = self.n * self.nf
        self.y = z[:m].reshape(self.n, self.nf)
        self.par[free] = z[m:]
        self.converged = True
        return True

    def solve(self, start=None):
        """Steady front with its speed as an unknown.

        Parameters
        ----------
        start : BarkFront, optional
            A solved neighbour; Newton starts from its fields, read by linear
            interpolation when the grids differ.

        Returns
        -------
        BarkFront
            This object; `converged` is False when the front goes out.
        """
        self.converged = False
        if start is not None and start.converged and start.nf == self.nf:
            self.par[0] = start.par[0]
            y = start.y
            if y.shape != (self.n, self.nf) or not np.array_equal(self.x_c, start.x_c):
                y = np.column_stack([np.interp(self.x_c, start.x_c, c) for c in y.T])
            z = np.append(y.ravel(), start.par[0])
            if self._accept(self._newton(z, [0], [(X_FRONT, T_FRONT)], maxfev=15), [0]):
                return self
            if self.march(y, dt=1.0):
                return self
        self.par[0] = max(self.par[0], 1.0)
        self.march(self.initial_state())
        return self

    def fit(self, speed, tail=None, vary=None):
        """Fit zeta to a front speed, and the heat loss to Ts behind the front.

        The constants are unknowns of the same Newton system, the speed is
        given. The targets move from the present solution to the wanted ones.

        Parameters
        ----------
        speed : float
            Front speed in mm/min.
        tail : tuple of float, optional
            Distance behind the front (m) and Ts there (K). It fixes the wall
            coefficient, or with a tube that stores heat the coefficient from
            the tube to the room.
        vary : list of int, optional
            Constants to fit, numbered as in :meth:`residual`.

        Returns
        -------
        BarkFront
            This object with the fitted constants.
        """
        if not self.converged:
            raise RuntimeError("solve the front before fitting it")
        if vary is None:
            loss = 2 if self.tube is None else 3
            vary = [1] if tail is None else [1, loss]
        free, m = list(vary), self.n * self.nf
        first = np.array([self.speed, 0 if tail is None else self.behind(tail[0])])
        last = np.array([speed, 0 if tail is None else tail[1]])
        done, step = 0.0, 1.0
        while done < 1:
            part = min(done + step, 1.0)
            now = first + part * (last - first)
            self.par[0] = now[0] * 1e-3 / 60 / V_UNIT
            target = [(X_FRONT, T_FRONT)]
            if tail is not None:
                target.append((X_FRONT + tail[0], now[1]))
            z = np.append(self.y.ravel(), self.par[free])
            if self._accept(self._newton(z, free, target, maxfev=15), free):
                done = part
            else:
                step /= 2
                if step < 1 / 128:
                    raise RuntimeError("the fit does not converge")
        return self

    # ---- readings ----
    @property
    def speed(self):
        """Front speed in mm/min."""
        return self.par[0] * V_UNIT * 6e4

    @property
    def zeta(self):
        """Factor on the coefficient between gas and particles."""
        return self.par[1]

    @property
    def wall(self):
        """Wall coefficient at the air flux of C5 in W/m2/K."""
        return 10 * self.par[2]

    @property
    def outer(self):
        """Coefficient from a tube that stores heat to the room in W/m2/K."""
        return 10 * self.par[3]

    @property
    def fields(self):
        """Fields in SI units, shape (cells, fields)."""
        return self.y * SCALE[:self.nf]

    def behind(self, distance, field=TS):
        """A field at a distance (m) behind the front, linear between cells."""
        return np.interp(X_FRONT + np.asarray(distance), self.x_c,
                         self.fields[:, field])

    def highest(self):
        """Highest particle temperature in the bed in K (cell value)."""
        return self.fields[:, TS].max()

    def wall_share(self, distance=0.060):
        """Heat to the wall up to a distance behind the front, over the heat
        that the oxygen in the air can release with this fuel."""
        gas, solid = self.wall_flux(self.fields)
        total = np.append(0, np.cumsum((gas + solid) * np.diff(self.x_f)))
        lost = np.interp(X_FRONT + distance, self.x_f, total)
        return lost / (LHV_BARK * self.n_o2 / O2_FUEL)

    def char_gone(self, distance=0.240):
        """Share of the char made by pyrolysis that is gone at a distance."""
        return 1 - self.behind(distance, CHAR) / (Y_CHAR * self.fuel0)

    def balances(self, count_moisture=True):
        """Relative gaps of the C, H, O and heat balances over the bed.

        `count_moisture=False` leaves the moisture of the fuel out of the
        element balances, a defect for the break table.
        """
        u, inlet = self.fields, self._inlet()
        v = self.par[0] * V_UNIT
        first, last = (inlet * SCALE[:self.nf])[0], u[-1]
        water = float(count_moisture) / M_GAS["H2O"]
        carbon = {FUEL: 0.5549 / M_C, CHAR: 1 / M_C}, {CO2: 1, CO: 1, VOL: A_C}
        hydrogen = ({FUEL: A_H, WET: 2 * water}, {H2O: 2, H2: 2, VOL: A_H})
        oxygen = ({FUEL: A_O, WET: water},
                  {O2: 2, CO2: 2, H2O: 1, CO: 1, VOL: A_O})
        gaps = {}
        for name, (sol, gas) in (("C", carbon), ("H", hydrogen), ("O", oxygen)):
            ins, outs = (v * sum(a * s[k] for k, a in sol.items())
                         + sum(a * s[k] for k, a in gas.items())
                         for s in (first, last))
            gaps[name] = abs(outs / ins - 1)
        e_in, e_out = (v * w[TS] + w[TG] for w in
                       (self.carried(inlet)[0], self.carried(self.y[-1:])[0]))
        rad_in = first[IP] - u[0, IM]
        rad_out = last[IP] - SIGMA * last[TS]**4
        fixed, closed = {"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0}
        cond_in = -compute_boundary_values(self.conducted(self.y)[:, TS], self.x_f,
                                           self.x_c, (fixed, closed))[1].item()
        gas, solid = self.wall_flux(u)
        lost = np.sum((gas + solid) * np.diff(self.x_f)) + v * first[WET] * D_EVAP
        released = LHV_BARK * self.n_o2 / O2_FUEL
        gaps["heat"] = abs(e_in + rad_in + cond_in - e_out - rad_out - lost) / released
        return gaps


def fit_without_wall(condition, speed, closures=None, start=None, faces=None):
    """Front without heat loss whose zeta is fitted to a speed (mm/min)."""
    zeta = start.zeta if start is not None else 0.106
    front = BarkFront(*CONDITIONS[condition], zeta, 0.0, closures, faces=faces)
    return front.solve(start).fit(speed)


def fit_to_tail(condition, speed, temp, closures=None, start=None, tube=None,
                wall=18.0, faces=None, distance=0.145):
    """Front fitted to a speed (mm/min) and to Ts (K) at a distance behind it.

    Fits zeta and the wall coefficient. With a tube that stores heat `wall`
    is the given coefficient between bed and tube, and the coefficient from
    the tube to the room is fitted instead.
    """
    zeta = start.zeta if start is not None else (0.29 if tube is None else 0.37)
    if start is not None and tube is None:
        wall = start.wall
    front = BarkFront(*CONDITIONS[condition], zeta, wall, closures, tube,
                      faces=faces)
    return front.solve(start).fit(speed, (distance, temp))


# ---- hand balances, no front model ----
def heat_left(air, fuel, temp):
    """Share of the heat that the air can release that is not in gas or solid.

    The oxygen burns as much dry bark as it can to CO2 and H2O; the products,
    the nitrogen, the steam from the moisture and the bark that is left (as
    char and volatiles) are all taken at one temperature.

    Parameters
    ----------
    air, fuel : float
        Air flux and wet fuel flux in kg/m2/s.
    temp : float
        Temperature of the bed in K.

    Returns
    -------
    float
        ``1 - heat held by gas and solid / heat released``.

    Raises
    ------
    ValueError
        Outside the range of the nine conditions of the paper: air 0.05 to
        0.2 kg/m2/s, fuel 0.02 to 0.07 kg/m2/s, 900 to 1300 K; or when the air
        can burn more than the fuel that arrives.
    """
    for name, x, low, high in (("air flux", air, 0.05, 0.2),
                               ("fuel flux", fuel, 0.02, 0.07),
                               ("temperature", temp, 900, 1300)):
        if not low <= x <= high:
            raise ValueError(f"{name} {x} is outside {low} to {high}")
    dry, water = DRY * fuel, MOISTURE * fuel
    burnt = 0.2314 * air / (O2_FUEL * M_GAS["O2"])
    if burnt > dry:
        raise ValueError("the air can burn more fuel than arrives")

    def above(name):
        return enthalpy(name, temp, tabulated=True) - 1000 * SHOMATE[name][0][-1]

    held = (0.7686 * air / M_GAS["N2"] * above("N2")
            + burnt * (0.5549 / M_C * above("CO2") + A_H / 2 * above("H2O"))
            + (dry - burnt) * (Y_CHAR * (h_char(temp) - H_CHAR0)
                               + (1 - Y_CHAR) * 2100 * (temp - T_REF))
            + water / M_GAS["H2O"] * (above("H2O") + 43.99e3))
    return 1 - held / (burnt * LHV_BARK)


def gasification_cooling(temp, front, share_co2=0.12, share_steam=0.12):
    """Upper estimate of the cooling of the bed by char gasification, in K/m.

    Printed rates on the full outer area of the particles, no film resistance;
    the heat is taken from gas and char together.

    Parameters
    ----------
    temp : float
        Bed temperature in K.
    front : BarkFront
        Gives particle size, air flux, bulk density and front speed.
    share_co2, share_steam : float
        Mole fractions of CO2 and steam in the gas.

    Returns
    -------
    float
        Fall of the bed temperature per metre in K/m.
    """
    area = 6 * (1 - front.closures.void) / front.dp
    conc = PRESSURE / (R_GAS * temp)
    carbon = h_char(temp) * M_C
    heat_co2 = 2 * enthalpy("CO", temp) - enthalpy("CO2", temp) - carbon
    heat_steam = (enthalpy("CO", temp) + enthalpy("H2", temp)
                  - enthalpy("H2O", temp) - carbon)
    sink = area * rate_gasification(temp) * conc * (
        share_co2 * heat_co2 + 1.67 * share_steam * heat_steam)
    v = front.speed / 6e4
    gas = front.air + v * (front.rho - Y_CHAR * front.fuel0)
    capacity = (front.air * 1150 + (gas - front.air) * 2100
                + v * 0.85 * Y_CHAR * front.fuel0 * (0.36 * temp + 1390))
    return sink / capacity


def profile_balance(co2, steam, h2, co, char, gas_temp, bed_temp,
                    fuel=3.12, water=0.47, oxygen=1.735):
    """Element and heat balance over a computed profile of the paper (Fig. 10).

    Parameters
    ----------
    co2, steam, h2, co, char : float
        Flows at one height in mmol/s; `char` in mmol C/s.
    gas_temp, bed_temp : float
        Temperatures there in K.
    fuel, water, oxygen : float
        Flows that enter in mmol/s: dry fuel (mol C), moisture, oxygen.

    Returns
    -------
    dict
        Out over in for C, O and H, the heat released and the heat that is in
        neither gas nor char, in W, and the share of the latter.
    """
    per_c = M_C / 0.5549                    # kg dry fuel per mol of its C
    dry = fuel * per_c                      # g/s
    carbon, hydrogen, oxide = 0.5549 / M_C, A_H, A_O
    flows = {"CO2": co2, "H2O": steam, "H2": h2, "CO": co,
             "N2": oxygen * 0.79 / 0.21}
    heat_in = (dry * (LHV_BARK + carbon * _H_CO2 + hydrogen / 2 * _H_H2O)
               - 285.8e3 * water) / 1e3
    heat_out = (sum(n * float(enthalpy(k, gas_temp, tabulated=True)) for k, n in flows.items())
                + char * M_C * h_char(bed_temp)) / 1e3
    released = (dry * LHV_BARK - 43.99e3 * water - co * 282.995e3
                - h2 * 241.826e3 - char * M_C * LHV_CHAR) / 1e3
    return {"C": (co2 + co + char) / fuel,
            "O": (2 * co2 + co + steam) / (2 * oxygen + dry * oxide + water),
            "H": (steam + h2) / (dry * hydrogen / 2 + water),
            "released": released, "left": heat_in - heat_out,
            "share": (heat_in - heat_out) / released}
