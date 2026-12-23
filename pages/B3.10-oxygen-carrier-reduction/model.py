"""Oxygen-carrier reduction (Abad et al., Energy & Fuels 21, 2007, 1843-1853): kinetics, inventories, particle.

Three groups of functions, all without plotting and data loading:

- the grain kinetics of Eqs. 5-13 and the fuel-reactor inventories of Eqs. 14-17, as closed forms and
  quadratures, with the half unit of the last digit of every printed input carried along;
- the resolved porous particle (the page's extension), a finite-volume model built with pymrm;
- the studies, functions of one :class:`Config`, so that a break-table row is the same study with one field
  of the configuration changed.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.integrate import quad, solve_ivp

from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

CARRIERS = ("Cu", "Fe", "Ni")
GASES = ("H2", "CO")
PAIRS = tuple((o, g) for o in CARRIERS for g in GASES)
COLUMN = {"Cu": "Cu10Al-I", "Fe": "Fe60Al-FG", "Ni": "Ni40Al-FG"}
RG, P_REF = 8.314, 101325.0         # J/(mol K) and Pa, Nomenclature (p. 1853)
T_REF = 1223.0                      # K, note a of Tables 3 and 4
PRESSURES = (1.0e5, 2.0e6)          # Pa, Tables 3 and 4
Y_REF, XR_REF = 0.2, 0.3            # note a of Table 3
M_O = 16.0                          # g/mol

# Numbers printed in the text, as strings so that the half unit of the last digit is known.
TEXT = {
    "phi_plate": "0.96", "phi_sphere": "2.3",           # p. 1851
    "xmax_H2": "0.993", "xmax_CO": "0.989",             # p. 1851
    "xmax_syngas": "0.988",                             # p. 1852
    "range_0.1": ("17", "41"), "range_2.0": ("14", "43"),   # p. 1851
    "ni_added": "36",                                   # p. 1852
    "ni_switch": "4",                                   # p. 1851, printed with "approximately equal"
}
# Hand read of Fig. 8a (p. 1852), nickel panel, 600 ppi render: the CO line leaves its inlet value of 45 % and the H2 line bends, at
# this mass of carrier in kg/MW, with the reading error (centre, half width).
FIG8A_SWITCH = (2.8, 0.3)
Y0 = {"H2": 0.30, "CO": 0.45}                           # pattern syngas (p. 1851)
TOTAL = {"H2": 0.30 + 0.15, "CO": 0.45 + 0.10}          # H2 + H2O and CO + CO2
DH_SYNGAS = 200.0                                       # kJ/mol, p. 1851
MOLAR_MASS = {"H2": 2.016e-3, "CO": 28.01e-3}           # kg/mol
LAWS = ((0.5, True), (0.8, True), (1.0, True), (0.6, False), (0.8, False))   # (order, spherical grains)


def half_unit(text):
    """Half a unit of the last digit of a printed number, for example 0.05e-4 for ``"5.9e-4"``."""
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 0.5 * 10.0 ** (int(exponent or 0) - decimals)


@dataclass(frozen=True)
class Config:
    """The page's reading of the paper; each other value of a field is one row of the break table.

    Attributes
    ----------
    use_q : bool
        Apply the pressure factor of Eq. 11.
    t_kinetics : float
        Temperature at which the reactivities of Table 3 are recomputed, K.
    eq10_factor : float
        The 3 of Eq. 10 (2 would be a cylinder).
    solids : str
        ``"mixed"`` (the paper) or ``"plug"``: residence times behind the characteristic reactivity.
    cbar_order : float or None
        One reaction order for every mean concentration; None takes the printed orders.
    two_d : float
        2 d, with d the moles of O2 per mole of fuel (1/2 by the definition on p. 1853).
    dh_h2, dh_co : float
        Heats of combustion in kJ/mol (CHOSEN; the paper prints neither).
    phi_sphere : float or None
        Characteristic reactivity of the spherical grains; None takes the printed 2.3.
    x_stated, x_alt : float
        Gas conversion of note a for copper and iron, and the competing one.
    x_text : float
        Gas conversion to which the ranges in the text are scaled.
    printed_cbar : bool
        Put the printed mean concentration into Eq. 14 (False: the one that belongs to ``x_stated``).
    dn : float
        Half width of the order in the sensitivity study.
    x_max : float or None
        Maximum conversion on nickel in the single-gas study; None takes the two printed values.
    eq_gases : tuple of str
        Gases that get an equilibrium term in the syngas study.
    cu_rule : str
        Mixture rule of copper: ``"sum"`` (the paper) or ``"max"``.
    k_wgs_power : float
        1, or -1 for the water-gas shift constant written upside down.
    march_phi : float
        Factor on the characteristic reactivity in the ODE march only.
    t_mix_cu : float
        Temperature of the copper mixture tests, K.
    swap_c1 : bool
        Exchange the H2 and CO contents of condition c1.
    nu : int
        Geometry of the particle's divergence (2 sphere, 0 slab).
    implicitness : float
        0.5 Crank-Nicolson, 1 backward Euler for the grain cores.
    x_target : float
        Solid conversion whose time is measured in the kinetic-limit check.
    phi2_orders : float
        phi2 of the refinement study.
    tortuosity : float
        Tortuosity factor at which the size effect is quoted.
    y_particle : float
        Fuel mole fraction at the particle surface.
    """

    use_q: bool = True
    t_kinetics: float = T_REF
    eq10_factor: float = 3.0
    solids: str = "mixed"
    cbar_order: float = None
    two_d: float = 1.0
    dh_h2: float = 241.8
    dh_co: float = 283.0
    phi_sphere: float = None
    x_stated: float = 0.995
    x_alt: float = 0.999
    x_text: float = 0.999
    printed_cbar: bool = True
    dn: float = 0.05
    x_max: float = None
    eq_gases: tuple = ("H2", "CO")
    cu_rule: str = "sum"
    k_wgs_power: float = 1.0
    march_phi: float = 1.0
    t_mix_cu: float = 1073.0
    swap_c1: bool = False
    nu: int = 2
    implicitness: float = 0.5
    x_target: float = 0.5
    phi2_orders: float = 1.0
    tortuosity: float = 3.0
    y_particle: float = 0.2


class Source:
    """The printed tables as numbers with their half units.

    Parameters
    ----------
    t1, t2, t3, t4 : pandas.DataFrame
        Tables 1 to 4 read as text (``dtype=str``).
    reference : dict, optional
        Independent values ``{check row name: value}`` for the particle (Chebyshev collocation).
    """

    def __init__(self, t1, t2, t3, t4, reference=None):
        self.reference = reference or {}
        p1, p3 = t1.set_index("property"), t3.set_index("parameter")
        self.carrier = {o: {k: float(p1.loc[k, COLUMN[o]]) for k in ("porosity", "S_BET", "solid_density", "R_OC")}
                        for o in CARRIERS}
        self.h_sbet = {o: half_unit(p1.loc["S_BET", COLUMN[o]]) for o in CARRIERS}
        self.h_roc = {o: half_unit(p1.loc["R_OC", COLUMN[o]]) for o in CARRIERS}
        self.kin, self.h_kin, self.react, self.h_react, self.react_text = {}, {}, {}, {}, {}
        for o, g in PAIRS:
            s = {k: p3.loc[r, f"{o}_{g}"] for k, r in
                 (("rho", "rho_m"), ("l", "r_g_or_L"), ("k0", "k0"), ("E", "E"), ("n", "n"), ("q", "q"))}
            self.kin[o, g] = {k: float(v) * (1e3 if k == "E" else 1.0) for k, v in s.items()}
            self.h_kin[o, g] = {k: half_unit(v) * (1e3 if k == "E" else 1.0) for k, v in s.items()}
            r = [p3.loc[f"dXr_dt_{p}MPa", f"{o}_{g}"] for p in ("0.1", "2.0")]
            self.react[o, g] = tuple(map(float, r))
            self.react_text[o, g] = tuple(r)
            self.h_react[o, g] = tuple(map(half_unit, r))
        self.cbar, self.inventory, self.syngas = {}, {}, {}
        for r in t4.itertuples(index=False):
            row = r._asdict()
            for o, v in zip(CARRIERS, r[4:]):
                if row["quantity"] == "mean_concentration":
                    self.cbar[o, row["gas"]] = v
                elif row["gas"] in GASES:
                    self.inventory[o, row["gas"], ("0.1", "2.0").index(row["P_MPa"])] = v
                else:
                    self.syngas[o, row["gas"] == "syngas_WGS"] = v
        self.mix = {(r.condition, float(r.T_K)): (float(r.H2) / 100, float(r.CO) / 100, 1e6 * float(r.P_MPa))
                    for r in t2.itertuples()}

    def order(self, o, g):
        """Printed reaction order."""
        return self.kin[o, g]["n"]


# --- grain kinetics -------------------------------------------------------------------------------------------

def shape_factor(o, xr=XR_REF):
    """tau dXr/dt of Eq. 9 (copper, platelike) or Eq. 8 (iron and nickel, spherical grains)."""
    return 1.0 if o == "Cu" else 3 * (1 - xr) ** (2 / 3)


def rate_from_constants(k, y, pressure, temp=T_REF, use_q=True):
    """1/tau in 1/s from the printed k0, E, n and q (Eqs. 5-7 and 11, no equilibrium term)."""
    c = y * pressure / RG / temp                                         # mol/m3
    kp = k["k0"] * ((pressure / P_REF) ** k["q"] if use_q else 1.0) * np.exp(-k["E"] / RG / temp)
    return kp * c ** k["n"] / (k["rho"] * k["l"])                        # b = 1


def rate_at_unity(react, o, n, ye=0.0):
    """1/tau in pure fuel from a printed reactivity (20 % fuel, Xr = 0.3) and the order n.

    With ``ye`` > 0 the printed reactivity is taken to contain the equilibrium term of Eq. 5, so it is scaled with
    ``y**n - ye**n`` instead of ``y**n``.
    """
    if ye > 0:
        return react / shape_factor(o) / (Y_REF**n - ye**n)
    return react / shape_factor(o) * (1 / Y_REF) ** n


def characteristic_reactivity(sphere, solids="mixed", dx=0.3):
    """Phi = dXr/theta for fully oxidised feed, theta the mean residence time over tau.

    Perfectly mixed solids: the exponential residence-time distribution applied to Eq. 5 or 6; plug flow:
    the conversion itself.
    """
    if solids == "plug":
        return dx / (1 - (1 - dx) ** (1 / 3)) if sphere else 1.0

    def mean_conversion(a):
        e = -np.expm1(-1 / a)
        return 3 * a - 6 * a**2 + 6 * a**3 * e if sphere else a * e
    return dx / one_root(lambda a: mean_conversion(a) - dx, 0.05, 1.0, xtol=1e-15)


def one_root(f, lo, hi, n_scan=16, xtol=1e-12):
    """The single root of f on [lo, hi]; raises unless the scan finds exactly one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


# --- fuel reactor, one gas ------------------------------------------------------------------------------------

def slip_integral(n, slip):
    """Integral of y^-n from ``slip`` = 1 - Xg to 1."""
    return -np.log(slip) if n == 1 else (1 - slip ** (1 - n)) / (1 - n)


def mean_fraction(n, slip):
    """Rate-averaged fuel mole fraction of a pure feed: Eq. 14 at this value is the integral of Eq. 16."""
    return ((1 - slip) / slip_integral(n, slip)) ** (1 / n)


def slip_of_mean(n, ybar):
    """Gas slip 1 - Xg whose mean fraction is ``ybar``."""
    return 10 ** one_root(lambda s: mean_fraction(n, 10**s) - ybar, -8, -0.5, xtol=1e-14)


def excess_power(ye, e, n):
    """(ye + e)^n - ye^n without cancellation."""
    return ye**n * np.expm1(n * np.log1p(e / ye)) if ye > 0 else e**n


_GX, _GW = np.polynomial.legendre.leggauss(48)


def _gauss(f, a, b, panels=4):
    """Panel Gauss-Legendre rule for a smooth vectorised f."""
    edges = np.linspace(a, b, panels + 1)
    h = 0.5 * np.diff(edges)
    x = (edges[:-1] + h)[:, None] + h[:, None] * _GX
    return float((h[:, None] * _GW * f(x)).sum())


def uptake_integral(n, ye, y_end, y_start):
    """Integral of dy/(y^n - ye^n) from y_end to y_start, in the variable ln(y - ye)."""
    if ye == 0:
        return y_start ** (1 - n) * slip_integral(n, y_end / y_start)
    return _gauss(lambda s: np.exp(s) / excess_power(ye, np.exp(s), n), np.log(y_end - ye), np.log(y_start - ye))


def inventory(a1, n, x_gas, roc, phi, dh, ye=0.0, two_d=1.0, shifted=False):
    """Carrier per MW of a pure fuel in kg/MW, Eq. 14 as the integral of Eq. 16.

    Parameters
    ----------
    a1 : float
        1/tau in pure fuel, 1/s.
    n, x_gas : float
        Reaction order and gas conversion.
    roc, phi, dh : float
        Oxygen capacity, characteristic reactivity and heat of combustion (kJ/mol).
    ye : float
        Equilibrium mole fraction of the fuel.
    shifted : bool
        Driving force (y - ye)^n instead of y^n - ye^n.
    """
    if shifted:
        uptake = uptake_integral(n, 0.0, 1 - x_gas - ye, 1 - ye)
    else:
        uptake = uptake_integral(n, ye, 1 - x_gas, 1.0)
    return two_d * M_O / dh / (roc * phi) * uptake / a1


# --- fuel reactor, syngas -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Syngas:
    """Numbers of one syngas case; ``a`` and ``n`` hold (H2, CO)."""

    a: tuple            # 1/tau at mole fraction 1, 1/s
    n: tuple
    ye: tuple           # equilibrium mole fractions
    phi: float
    roc: float
    x_gas: float
    k_wgs: float
    two_d: float = 1.0

    @property
    def factor(self):
        """d y/d m* over the rate 1/tau (Eq. 16), MW s/kg."""
        return DH_SYNGAS / (self.two_d * M_O) * self.phi * self.roc

    @property
    def f_end(self):
        """H2 + CO left at the required conversion (Eq. 17)."""
        return (Y0["H2"] + Y0["CO"]) * (1 - self.x_gas)

    def rate(self, i, y):
        """1/tau of gas i (0 H2, 1 CO) at mole fraction y."""
        return self.a[i] * excess_power(self.ye[i], np.maximum(y - self.ye[i], 0.0), self.n[i])

    def split(self, f):
        """H2 in the fuel f = yH2 + yCO at water-gas shift equilibrium (positive root of the quadratic)."""
        a = 1 - self.k_wgs
        b = TOTAL["CO"] - f + self.k_wgs * (f + TOTAL["H2"])
        c = self.k_wgs * f * TOTAL["H2"]
        return 2 * c / (b + np.sqrt(b * b + 4 * a * c))

    def fraction_at(self, i, m):
        """Mole fraction of gas i after m kg/MW when each gas reacts at its own rate."""
        y0, n, ye, r = (Y0["H2"], Y0["CO"])[i], self.n[i], self.ye[i], self.factor * self.a[i] * m
        if ye == 0:
            return y0 * np.exp(-r) if n == 1 else max(y0 ** (1 - n) - (1 - n) * r, 0.0) ** (1 / (1 - n))
        lo, hi = np.log(ye * 1e-10), np.log(y0 - ye)

        def gap(s):
            return _gauss(lambda v: np.exp(v) / excess_power(ye, np.exp(v), n), s, hi) - r
        return ye if gap(lo) <= 0 else ye + np.exp(one_root(gap, lo, hi, n_scan=8))

    def with_sum(self):
        """Inventory when the rates of the two gases add, no water-gas shift."""
        return one_root(lambda m: self.fraction_at(0, m) + self.fraction_at(1, m) - self.f_end, 1.0, 200.0, n_scan=8)

    def with_faster(self):
        """Inventory when only the faster gas reacts, no water-gas shift; returns (total, switch).

        H2 reacts alone until its rate has fallen to that of the untouched CO. From there both rates are
        equal, which gives yCO as an explicit function of yH2, and the total uptake is that common rate.
        """
        (ah, ac), (nh, nc), (yh, yc) = self.a, self.n, self.ye
        rc0 = self.rate(1, Y0["CO"])
        if not self.rate(0, Y0["H2"]) > rc0:
            raise RuntimeError("H2 is not the faster gas at the inlet")
        ys = (rc0 / ah + yh**nh) ** (1 / nh)
        switch = uptake_integral(nh, yh, ys, Y0["H2"]) / ah / self.factor

        def co(e):
            return (ah * excess_power(yh, e, nh) / ac + yc**nc) ** (1 / nc)
        e_end = np.exp(one_root(lambda s: yh + np.exp(s) + co(np.exp(s)) - self.f_end, np.log(1e-9), np.log(ys - yh)))

        def integrand(s):
            e = np.exp(s)
            r = ah * excess_power(yh, e, nh)
            slope = (r / ac + yc**nc) ** (1 / nc - 1) / nc * ah * nh * (yh + e) ** (nh - 1) / ac
            return (1 + slope) * e / r
        return switch + _gauss(integrand, np.log(e_end), np.log(ys - yh)) / self.factor, switch

    def with_shift(self, rule):
        """Inventory at water-gas shift equilibrium; ``rule`` is ``"sum"`` or ``"max"``."""
        def f(s):
            fuel = np.exp(s)
            h = self.split(fuel)
            r = self.rate(0, h), self.rate(1, fuel - h)
            return fuel / (r[0] + r[1] if rule == "sum" else max(r))
        return quad(f, np.log(self.f_end), np.log(Y0["H2"] + Y0["CO"]), epsabs=0, epsrel=1e-10, limit=400)[0] / self.factor

    def solve(self, rule, shift):
        """Inventory in kg/MW for one mixture rule, with or without the water-gas shift."""
        if shift:
            return self.with_shift(rule)
        return self.with_sum() if rule == "sum" else self.with_faster()[0]

    def march(self, rule, shift, phi_factor=1.0, smooth=1e-4):
        """The same inventory by integrating Eqs. 16a and 16b in m* up to the required conversion.

        The faster-gas choice is smoothed over ``smooth`` times the CO rate at the inlet, and the march
        is told nothing about the regime after the switch.
        """
        k = self.factor * phi_factor

        def rhs(_, y):
            if shift:
                h = self.split(y[0])
                r = self.rate(0, h), self.rate(1, y[0] - h)
                return [-k * (r[0] + r[1] if rule == "sum" else max(r))]
            r = self.rate(0, y[0]), self.rate(1, y[1])
            if rule == "sum":
                return [-k * r[0], -k * r[1]]
            z = 0.5 * (1 + np.tanh(0.5 * (r[0] - r[1]) / width))
            return [-k * z * r[0], -k * (1 - z) * r[1]]

        width = smooth * self.rate(1, Y0["CO"])
        stiff = rule == "max" and not shift

        def done(_, y):
            return sum(y) - self.f_end
        done.terminal = True
        y0 = [Y0["H2"] + Y0["CO"]] if shift else [Y0["H2"], Y0["CO"]]
        s = solve_ivp(rhs, (0, 300), y0, events=done, method="Radau" if stiff else "LSODA",
                      rtol=1e-8 if stiff else 1e-10, atol=1e-11 if stiff else 1e-13)
        if s.status != 1:
            raise RuntimeError("the march did not reach the required conversion")
        return s.t_events[0][0]


# --- the porous particle (pymrm) ------------------------------------------------------------------------------

class CarrierParticle:
    """Sphere of reacting grains with quasi-steady diffusion of the fuel in the pores.

    In x = r/R, c = C/C0, theta = t/tau(C0) and xi, the unreacted fraction of the grain radius (sphere) or of
    the layer thickness (plate)::

        (1/x^2) d/dx(x^2 dc/dx) = phi2 g(xi) c^n,   dc/dx(0) = 0,   c(1) = 1
        d xi/d theta = -c^n,                        xi = 1 at theta = 0

    with g = xi^2, X = 1 - xi^3 for spherical grains and g = 1, X = 1 - xi for plates (as long as xi > 0).
    phi2 = R^2 S0/(De C0), with S0 the fuel uptake per particle volume at t = 0 and C0.

    Parameters
    ----------
    n : float
        Reaction order.
    sphere : bool
        Spherical grains (Fe, Ni) or plates (Cu).
    cells : int
        Radial cells.
    nu : int
        Geometry of the divergence, 2 for the sphere.
    """

    def __init__(self, n, sphere, cells, nu=2, tol=1e-11):
        self.n, self.sphere, self.shape, self.tol = n, sphere, (cells, 1), tol
        x_f = np.linspace(0, 1, cells + 1)
        self.x_f, self.x_c = x_f, 0.5 * (x_f[1:] + x_f[:-1])
        self.weight = np.diff(x_f**3)                       # cell volumes over the particle volume
        # centre: dc/dx = 0; surface: c = 1 (no gas film, as the paper)
        self.bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})
        grad, grad_bc = construct_grad(self.shape, x_f, self.x_c, self.bc, axis=0)
        div = construct_div(self.shape, x_f, nu=nu, axis=0)
        self.lap, self.lap_bc = div @ grad, np.asarray((div @ grad_bc).todense()).ravel()
        self.numjac = NumJac(self.shape)

    def grain_surface(self, xi):
        """Reacting surface over its initial value."""
        return xi**2 if self.sphere else np.ones_like(xi)

    def conversion(self, xi):
        """Volume-averaged solid conversion."""
        return 1 - self.weight @ (xi[:, 0] ** 3 if self.sphere else xi[:, 0])

    def conversion_rate(self, xi, c):
        """d conversion/d theta."""
        cn = c**self.n
        return self.weight @ (3 * xi**2 * cn if self.sphere else cn)[:, 0]

    def gas(self, phi2, c, base, step):
        """Pore gas at the end of a step in which the cores move from ``base`` by ``step`` c^n."""
        def source(u):
            un = u**self.n
            return phi2 * self.grain_surface(base - step * un) * un

        def residual(u):
            f, jac = self.numjac(source, u)
            return self.lap @ u.ravel() + self.lap_bc - f.ravel(), self.lap - jac
        r = newton(residual, c, tol=self.tol, maxfev=30)
        if not r.success:
            raise RuntimeError(f"pore gas not converged: {r.message}")
        return r.x.reshape(self.shape)

    def march(self, phi2, steps, x_target=0.5, implicitness=0.5):
        """March the cores (Crank-Nicolson by default) until the conversion passes ``x_target``.

        Returns
        -------
        theta : float
            Time of ``x_target``: the root of the cubic Hermite interpolant of the conversion in the last step.
        c, xi : numpy.ndarray
            Pore gas and grain cores at the step end after that time.
        """
        dt = (1 - (1 - x_target) ** (1 / 3) if self.sphere else x_target) / steps
        xi = np.ones(self.shape)
        c = self.gas(phi2, np.ones(self.shape), xi, 0.0)
        for step in range(20 * steps):
            base = xi - (1 - implicitness) * dt * c**self.n
            c1 = self.gas(phi2, c, base, implicitness * dt)
            xi1 = base - implicitness * dt * c1**self.n
            x0, x1 = self.conversion(xi), self.conversion(xi1)
            if x1 >= x_target:
                d0, d1 = dt * self.conversion_rate(xi, c), dt * self.conversion_rate(xi1, c1)

                def hermite(s):
                    return ((1 + 2 * s) * (1 - s) ** 2 * x0 + s * (1 - s) ** 2 * d0 + s**2 * (3 - 2 * s) * x1
                            + s**2 * (s - 1) * d1 - x_target)
                s = 1.0 if hermite(1.0) == 0 else one_root(hermite, 0.0, 1.0, n_scan=4, xtol=1e-14)
                return (step + s) * dt, c1, xi1
            xi, c = xi1, c1
        raise RuntimeError("the conversion target was not reached")


@lru_cache(maxsize=None)
def _particle(n, sphere, cells, nu):
    return CarrierParticle(n, sphere, cells, nu)


@lru_cache(maxsize=None)
def t50(phi2, n, sphere, size, nu=2, implicitness=0.5, x_target=0.5):
    """Time to half conversion over tau(C0) with ``size`` cells and ``size`` steps to the kinetic half time."""
    return _particle(n, sphere, size, nu).march(phi2, size, x_target, implicitness)[0]


SIZES = (90e-6, 250e-6)             # m, p. 1847, read as diameters (CHOSEN)
SIZE_RATIO2 = (90 / 250) ** 2


def size_effect(phi2, n, sphere, size, nu=2, implicitness=0.5):
    """t50 of the 250 um particle over that of the 90 um one, minus 1; ``phi2`` is that of the 250 um one."""
    kw = dict(nu=nu, implicitness=implicitness)
    return t50(phi2, n, sphere, size, **kw) / t50(phi2 * SIZE_RATIO2, n, sphere, size, **kw) - 1


def richardson(coarse, fine):
    """Limit of a second-order sequence from two grids that differ by a factor 2."""
    return fine + (fine - coarse) / 3


@lru_cache(maxsize=None)
def phi2_star(n, sphere, nu=2, threshold=0.05):
    """phi2 of the 250 um particle at a size effect of ``threshold``: values on 20 and 40, and the limit."""
    hi = 4.0 if nu == 2 else 1.5        # the slab divergence uses up the outer grains before 4
    v = [one_root(lambda p: size_effect(p, n, sphere, s, nu) - threshold, 0.3, hi, n_scan=6, xtol=1e-9) for s in (20, 40)]
    return v[0], v[1], richardson(*v)


@lru_cache(maxsize=None)
def size_effect_limit(phi2, n, sphere, nu=2):
    """Size effect extrapolated from the grids 40 and 80."""
    return richardson(*(size_effect(phi2, n, sphere, s, nu) for s in (40, 80)))


# --- studies --------------------------------------------------------------------------------------------------

def overlap(window, text):
    """Overlap of a window with the half-unit interval of a printed number, in half units (negative: gap)."""
    p, h = float(text), half_unit(text)
    return (min(window[1], p + h) - max(window[0], p - h)) / h


def window_overlap(window, centre, half):
    """Overlap of a window with centre +- half, in units of half (negative: gap)."""
    return (min(window[1], centre + half) - max(window[0], centre - half)) / half


def corners(f, centre, half):
    """(min, max, number) of f over all corners centre +- half."""
    v = [f(*(c + s * h for c, s, h in zip(centre, signs, half))) for signs in product((-1, 1), repeat=len(centre))]
    return min(v), max(v), len(v)


def tally(overlaps):
    """Number of overlapping windows and the smallest distance to a change of verdict, in half units."""
    return int(sum(v >= 0 for v in overlaps)), float(min(abs(v) for v in overlaps))


def phi_of(cfg, o):
    """Printed characteristic reactivity and its half unit."""
    key = "phi_plate" if o == "Cu" else "phi_sphere"
    value = float(TEXT[key]) if o == "Cu" or cfg.phi_sphere is None else cfg.phi_sphere
    return value, half_unit(TEXT[key])


def study_kinetics(cfg, src):
    """R1: the twelve reactivities of Table 3, Eq. 10 and Phi."""
    r, rows, dev = {}, [], []
    for o, g in PAIRS:
        k, h = src.kin[o, g], src.h_kin[o, g]
        for i, p in enumerate(PRESSURES):
            def react(l, k0, e, q):
                kk = dict(k, l=l, k0=k0, E=e, q=q)
                return shape_factor(o) * rate_from_constants(kk, Y_REF, p, cfg.t_kinetics, cfg.use_q)
            keys = ("l", "k0", "E", "q")
            v = react(*(k[a] for a in keys))
            w = corners(react, [k[a] for a in keys], [h[a] for a in keys])
            printed = src.react[o, g][i]
            ov = (min(w[1], printed + src.h_react[o, g][i]) - max(w[0], printed - src.h_react[o, g][i])) / src.h_react[o, g][i]
            dev.append(v / printed - 1)
            rows.append(dict(o=o, g=g, p=p, value=v, lo=w[0], hi=w[1], printed=printed, text=src.react_text[o, g][i], overlap=ov,
                             n=w[2]))
    r["react_rows"] = rows
    r["c1_count"], r["c1_margin"] = tally([q["overlap"] for q in rows])
    r["c1_dev_max"], r["c1_dev_min"] = max(dev), min(dev)
    inside = 0
    for o in ("Fe", "Ni"):
        c = src.carrier[o]
        lo, hi = (cfg.eq10_factor / ((c["S_BET"] + s * src.h_sbet[o]) * 1e3 * c["solid_density"]) for s in (1, -1))
        r[f"c1_rg_{o}"] = cfg.eq10_factor / (c["S_BET"] * 1e3 * c["solid_density"])
        l, h = src.kin[o, "H2"]["l"], src.h_kin[o, "H2"]["l"]
        inside += lo <= l + h and l - h <= hi
    r["c1_rg_count"] = int(inside)
    r["c2_phi_plate"] = characteristic_reactivity(False, cfg.solids)
    r["c2_phi_sphere"] = characteristic_reactivity(True, cfg.solids)
    r["c2_rounds"] = int(round(r["c2_phi_plate"], 2) == float(TEXT["phi_plate"])) + int(
        round(r["c2_phi_sphere"], 1) == float(TEXT["phi_sphere"]))
    r["c2_dh_syngas"] = Y0["H2"] * cfg.dh_h2 + Y0["CO"] * cfg.dh_co
    return r


def order_needed(n, printed, half, slip):
    """Order nearest to ``n`` at which the mean at gas slip ``slip`` rounds to ``printed`` (fractions)."""
    value = mean_fraction(n, slip)
    edge = min(max(value, printed - half), printed + half)
    if edge == value:
        return n
    roots = find_roots(lambda m: mean_fraction(m, slip) - edge, 0.05, 4.0, n_scan=64, xtol=1e-12)["roots"]
    return float(min(roots, key=lambda m: abs(m - n))) if len(roots) else float("nan")


def study_mean(cfg, src):
    """R2: the gas slip that each printed mean concentration belongs to, and the ranges of the text."""
    r, rows = {}, []
    for o, g in PAIRS:
        n = cfg.cbar_order or src.order(o, g)
        t = src.cbar[o, g]
        v, h = float(t) / 100, half_unit(t) / 100
        rows.append(dict(o=o, g=g, n=n, printed=t, slip=slip_of_mean(n, v), lo=slip_of_mean(n, v - h),
                         hi=slip_of_mean(n, v + h), stated=100 * mean_fraction(n, 0.02 if o == "Ni" else 1 - cfg.x_stated),
                         alt=100 * mean_fraction(n, 0.001), edge=100 * min((v - h, v + h), key=lambda e: abs(mean_fraction(n, 0.001) - e)),
                         n_need=order_needed(n, v, h, 0.02 if o == "Ni" else 1 - cfg.x_stated)))
    r["mean_rows"] = rows
    r["c3_count"] = int(sum(q["lo"] <= 1e-3 <= q["hi"] for q in rows))
    r["c3_margin"] = min(min(1e-3 / q["lo"] - 1, q["hi"] / 1e-3 - 1) for q in rows)
    r["c3_slip_max"] = max(q["hi"] for q in rows)
    r["c3_common_lo"], r["c3_common_hi"] = max(q["lo"] for q in rows), min(q["hi"] for q in rows)
    r["c3_mean_stated_count"] = int(sum(f"{q['stated']:.1f}" == q["printed"] for q in rows))
    # the ranges of the text: Table 4 cells times the ratio of the slip integrals
    text, tr = [], []
    for i, key in enumerate(("range_0.1", "range_2.0")):
        cells = []
        for o, g in PAIRS[:4]:
            f = (slip_integral(src.order(o, g), 1 - cfg.x_text) / slip_integral(src.order(o, g), 1 - 0.995))
            c, h = float(src.inventory[o, g, i]), half_unit(src.inventory[o, g, i])
            cells.append((c * f, (c - h) * f, (c + h) * f, o, g))
        for end, cell in zip(TEXT[key], (min(cells), max(cells))):
            text.append(overlap(cell[1:3], end))
            tr.append(dict(end=end, value=cell[0], lo=cell[1], hi=cell[2], o=cell[3], g=cell[4], i=i))
    r["text_rows"] = tr
    r["c5_count"], r["c5_margin"] = tally(text)
    return r


def _single(cfg, src, o, g, i, x_gas, ye, shifted=False, react_eq=False):
    """Value and corner window of one single-gas inventory; ``ye`` is (value, half unit) of the equilibrium.

    ``react_eq`` puts the equilibrium term also into the reactivity of Table 3 (20 % fuel), not only into the bed.
    """
    dh, roc = {"H2": cfg.dh_h2, "CO": cfg.dh_co}[g], src.carrier[o]["R_OC"]
    n = src.order(o, g)
    phi, h_phi = phi_of(cfg, o)

    def m(react, p, y):
        return inventory(rate_at_unity(react, o, n, y if react_eq else 0.0), n, x_gas, roc, p, dh, y, cfg.two_d, shifted)
    c, h = (src.react[o, g][i], phi, ye[0]), (src.h_react[o, g][i], h_phi, ye[1])
    return m(*c), corners(m, c, h)


def study_single(cfg, src):
    """R3: the eight copper and iron inventories at the stated and at the competing conversion."""
    r, rows = {}, []
    for i in (0, 1):
        for o, g in PAIRS[:4]:
            text = src.inventory[o, g, i]
            v, w = _single(cfg, src, o, g, i, cfg.x_stated, (0.0, 0.0))
            va, wa = _single(cfg, src, o, g, i, cfg.x_alt, (0.0, 0.0))
            rows.append(dict(o=o, g=g, i=i, printed=text, value=v, lo=w[0], hi=w[1], n=w[2], overlap=overlap(w, text),
                             alt=va, alt_lo=wa[0], alt_hi=wa[1], alt_overlap=overlap(wa, text)))
            r[f"m_{o}_{g}_{('0.1', '2.0')[i]}"] = v
    dev = [q["value"] / float(q["printed"]) - 1 for q in rows]
    alt = [q["alt"] / float(q["printed"]) - 1 for q in rows]
    r["single_rows"] = rows
    r["c4_count"], r["c4_margin"] = tally([q["overlap"] for q in rows])
    r["c4_count_alt"], r["c4_margin_alt"] = tally([q["alt_overlap"] for q in rows])
    r["c4_absdev"], r["c4_dev_min"], r["c4_dev_max"] = max(map(abs, dev)), min(dev), max(dev)
    r["c4_alt_dev_min"], r["c4_alt_dev_max"] = min(alt), max(alt)
    # the cost of the last part of the conversion, and Eq. 14 with the printed mean concentration
    cost, eq14 = {}, {}
    for o, g in PAIRS[:4]:
        n = src.order(o, g)
        cost[o, g] = slip_integral(n, 1 - cfg.x_alt) / slip_integral(n, 1 - cfg.x_stated) - 1
        own = mean_fraction(n, 1 - cfg.x_stated)
        used = float(src.cbar[o, g]) / 100 if cfg.printed_cbar else own
        eq14[o, g] = (own / used) ** n
    r["cost"], r["eq14"] = cost, eq14
    r["c6_cost_min"], r["c6_cost_max"] = min(cost.values()), max(cost.values())
    r["c6_eq14_CuH2"], r["c6_eq14_FeCO"] = eq14["Cu", "H2"], eq14["Fe", "CO"]
    sens = []
    for o, g in PAIRS[:4]:
        base = src.order(o, g)
        def m(n):
            return slip_integral(n, 1 - cfg.x_stated) / rate_at_unity(1.0, o, n)
        sens.append(((o, g), m(base - cfg.dn) / m(base) - 1, m(base + cfg.dn) / m(base) - 1))
    r["order_rows"] = sens
    r["r3_order_min"], r["r3_order_max"] = min(q[1] for q in sens), max(q[2] for q in sens)
    return r


def _nickel_rows(cfg, src):
    """The nickel single-gas inventories under the three treatments of the equilibrium term."""
    rows = []
    for g in GASES:
        x = float(TEXT[f"xmax_{g}"]) if cfg.x_max is None else cfg.x_max
        ye = (1 - x, half_unit(TEXT[f"xmax_{g}"]) if cfg.x_max is None else 0.0)
        for i in (0, 1):
            text = src.inventory["Ni", g, i]
            for label, e, shifted, both in (("with", ye, False, False), ("without", (0.0, 0.0), False, False),
                                            ("with_pow", ye, True, False), ("both", ye, False, True)):
                v, w = _single(cfg, src, "Ni", g, i, 0.98, e, shifted, both)
                rows.append(dict(g=g, i=i, label=label, printed=text, value=v, lo=w[0], hi=w[1],
                                 dev=v / float(text) - 1, overlap=overlap(w, text)))
    return rows


def study_nickel(cfg, src):
    """R4: the four single-gas nickel entries with and without the equilibrium term."""
    rows = _nickel_rows(cfg, src)
    r = {"nickel_rows": rows}
    for g in GASES:
        for label in ("with", "without"):
            q = [s for s in rows if s["g"] == g and s["label"] == label]
            r[f"c7_{g}_{label}"], r[f"c7_{g}_{label}_margin"] = tally([s["overlap"] for s in q])
            r[f"c7_{g}_{label}_dev"] = max((s["dev"] for s in q), key=abs)
    r["c7_pow_count"], r["c7_pow_margin"] = tally([s["overlap"] for s in rows if s["label"] == "with_pow"])
    r["c7_both_count"], r["c7_both_margin"] = tally([s["overlap"] for s in rows if s["label"] == "both"])
    for s in rows:
        if s["label"] == "both":
            r[f"nib_{s['g']}_{('0.1', '2.0')[s['i']]}"] = s["value"]
    # the reactivity of Table 3 at 20 % fuel that the printed k0, E and n give, without and with the equilibrium term
    for g in GASES:
        k = src.kin["Ni", g]
        ye = 1 - (float(TEXT[f"xmax_{g}"]) if cfg.x_max is None else cfg.x_max)
        free = shape_factor("Ni") * rate_from_constants(k, Y_REF, PRESSURES[0], cfg.t_kinetics, cfg.use_q)
        r[f"c7_react_{g}_free"] = free
        r[f"c7_react_{g}_both"] = free * (1 - (ye / Y_REF) ** k["n"])
    return r


def syngas_case(cfg, src, o, react=None, phi=None, xmax=None, eq=None, react_eq=False):
    """The :class:`Syngas` numbers of a carrier at 2.0 MPa from the printed reactivities (or given ones)."""
    react = react or tuple(src.react[o, g][1] for g in GASES)
    xmax = xmax or tuple(float(TEXT[f"xmax_{g}"]) for g in GASES)
    eq = cfg.eq_gases if eq is None else eq
    n = tuple(src.order(o, g) for g in GASES)
    ye = tuple((1 - x) * TOTAL[g] if o == "Ni" and g in eq else 0.0 for g, x in zip(GASES, xmax))
    # CO + H2O = CO2 + H2, from the two maximum conversions on nickel
    k_wgs = (xmax[1] / (1 - xmax[1]) / (xmax[0] / (1 - xmax[0]))) ** cfg.k_wgs_power
    # the reactivities of Table 3 are for one gas, whose equilibrium fraction is 1 - xmax
    ye_single = tuple(1 - x for x in xmax)
    return Syngas(tuple(rate_at_unity(a, o, m, y if react_eq else 0.0) for a, m, y in zip(react, n, ye_single)), n, ye, phi or phi_of(cfg, o)[0],
                  src.carrier[o]["R_OC"], 0.98 if o == "Ni" else 0.995, k_wgs, cfg.two_d)


def syngas_window(cfg, src, o, rule, shift, eq=None, react_eq=False):
    """Corner window of a syngas inventory: two reactivities, Phi and the two maximum conversions."""
    centre = [src.react[o, g][1] for g in GASES] + [phi_of(cfg, o)[0]] + [float(TEXT[f"xmax_{g}"]) for g in GASES]
    half = [src.h_react[o, g][1] for g in GASES] + [phi_of(cfg, o)[1]] + [half_unit(TEXT[f"xmax_{g}"]) for g in GASES]

    def m(a, b, phi, xh, xc):
        return syngas_case(cfg, src, o, (a, b), phi, (xh, xc), eq, react_eq).solve(rule, shift)
    return corners(m, centre, half)


def syngas_entries(cfg, src):
    """(claim key, carrier, rule, shift, printed text) of the seven syngas numbers."""
    return (("Cu", "Cu", cfg.cu_rule, False, src.syngas["Cu", False]), ("Fe", "Fe", "sum", False, src.syngas["Fe", False]),
            ("Cu_wgs", "Cu", cfg.cu_rule, True, src.syngas["Cu", True]), ("Fe_wgs", "Fe", "sum", True, src.syngas["Fe", True]),
            ("Ni_wgs", "Ni", "max", True, src.syngas["Ni", True]), ("Ni_added", "Ni", "sum", False, TEXT["ni_added"]),
            ("Ni", "Ni", "max", False, src.syngas["Ni", False]))


def study_syngas(cfg, src):
    """R5: the syngas inventories at 2.0 MPa with their windows."""
    r, rows = {}, []
    for key, o, rule, shift, text in syngas_entries(cfg, src):
        v, w = syngas_case(cfg, src, o).solve(rule, shift), syngas_window(cfg, src, o, rule, shift)
        rows.append(dict(key=key, printed=text, value=v, lo=w[0], hi=w[1], n=w[2], overlap=overlap(w, text)))
        r[f"syn_{key}"] = v
    r["syngas_rows"] = rows
    r["c8_count"], r["c8_margin"] = tally([q["overlap"] for q in rows[:6]])
    r["c9_low"], r["c9_high"] = rows[6]["lo"], rows[6]["hi"]
    ni, cu = syngas_case(cfg, src, "Ni"), syngas_case(cfg, src, "Cu")
    r["syn_switch"] = ni.with_faster()[1]
    r["c10_xmax"] = 1 - sum(ni.ye) / (Y0["H2"] + Y0["CO"])
    r["c10_rounds"] = int(f"{r['c10_xmax']:.3f}" == TEXT["xmax_syngas"])
    r["k_wgs"] = ni.k_wgs
    r["syn_h2_at_10"] = cu.fraction_at(0, 10.0)
    return r


def _switch_window(cfg, src, eq, react_eq=False):
    """Corner window of the inventory from which H2 and CO react equally fast on nickel."""
    centre = [src.react["Ni", g][1] for g in GASES] + [phi_of(cfg, "Ni")[0]] + [float(TEXT[f"xmax_{g}"]) for g in GASES]
    half = [src.h_react["Ni", g][1] for g in GASES] + [phi_of(cfg, "Ni")[1]] + [half_unit(TEXT[f"xmax_{g}"]) for g in GASES]

    def m(a, b, phi, xh, xc):
        return syngas_case(cfg, src, "Ni", (a, b), phi, (xh, xc), eq, react_eq).with_faster()[1]
    return corners(m, centre, half)


def study_nickel_readings(cfg, src):
    """R5: the five printed nickel syngas numbers under five readings of the equilibrium term."""
    r, rows = {}, []
    for name, eq, both in (("both", GASES, False), ("CO only", ("CO",), False), ("H2 only", ("H2",), False), ("none", (), False),
                           ("both, also at 20 % fuel", GASES, True)):
        c = syngas_case(cfg, src, "Ni", eq=eq, react_eq=both)
        total, switch = c.with_faster()
        xmax = 1 - sum(c.ye) / (Y0["H2"] + Y0["CO"])
        w = [syngas_window(cfg, src, "Ni", rule, shift, eq, both) for rule, shift in (("max", False), ("sum", False), ("max", True))]
        texts = (src.syngas["Ni", False], TEXT["ni_added"], src.syngas["Ni", True])
        hits = sum(overlap(a, t) >= 0 for a, t in zip(w, texts)) + (f"{xmax:.3f}" == TEXT["xmax_syngas"])
        ws = _switch_window(cfg, src, eq, both)
        rows.append(dict(name=name, total=total, lo=w[0][0], hi=w[0][1], switch=switch, added=c.with_sum(), wgs=c.with_shift("max"), xmax=xmax,
                         wgs_lo=w[2][0], wgs_hi=w[2][1], added_lo=w[1][0], added_hi=w[1][1],
                         hits=int(hits), switch_lo=ws[0], switch_hi=ws[1], fig8a=window_overlap(ws, *FIG8A_SWITCH),
                         hits_switch=int(hits + (overlap(ws, TEXT["ni_switch"]) >= 0))))
    r["reading_rows"] = rows
    for q, key in zip(rows, ("both", "co", "h2", "none", "both20")):
        r[f"read_{key}_hits"] = q["hits"]
    r["fig8a_both"], r["fig8a_both_margin"] = tally([rows[0]["fig8a"]])
    r["fig8a_co"], r["fig8a_co_margin"] = tally([rows[1]["fig8a"]])
    q = rows[4]
    r["nib_syn_faster"], r["nib_syn_added"], r["nib_syn_wgs"] = q["total"], q["added"], q["wgs"]
    r["nib_syn_faster_lo"], r["nib_syn_faster_hi"] = q["lo"], q["hi"]
    r["nib_syn_wgs_lo"], r["nib_syn_wgs_hi"] = q["wgs_lo"], q["wgs_hi"]
    r["nib_syn_faster_ok"], r["nib_syn_faster_margin"] = tally([overlap((q["lo"], q["hi"]), src.syngas["Ni", False])])
    r["nib_syn_wgs_ok"], r["nib_syn_wgs_margin"] = tally([overlap((q["wgs_lo"], q["wgs_hi"]), src.syngas["Ni", True])])
    return r


def study_march(cfg, src):
    """R3 and R5 again, by integrating the reactor balance in m* (second route)."""
    r, gap = {}, []
    for o in CARRIERS:
        c = syngas_case(cfg, src, o)
        rules = (("sum", False), ("max", True)) if o == "Ni" else (("sum", False), ("sum", True))
        gap += [c.march(rule, shift, cfg.march_phi) / c.solve(rule, shift) - 1 for rule, shift in rules]
    r["march_gap"] = max(map(abs, gap))
    c = syngas_case(cfg, src, "Ni")
    r["march_gap_faster"] = abs(c.march("max", False, cfg.march_phi) / c.with_faster()[0] - 1)
    single = []
    for o, g in PAIRS[:4]:
        n, a1, phi = src.order(o, g), rate_at_unity(src.react[o, g][0], o, src.order(o, g)), phi_of(cfg, o)[0]
        dh, roc = {"H2": cfg.dh_h2, "CO": cfg.dh_co}[g], src.carrier[o]["R_OC"]
        k = dh / (cfg.two_d * M_O) * roc * phi * cfg.march_phi * a1

        def done(_, y):
            return y[0] - (1 - cfg.x_stated)
        done.terminal = True
        s = solve_ivp(lambda _, y: [-k * max(y[0], 0.0) ** n], (0, 300), [1.0], events=done, method="DOP853",
                      rtol=1e-11, atol=1e-14)
        if s.status != 1:
            raise RuntimeError("the march did not reach the required conversion")
        single.append(s.t_events[0][0] / inventory(a1, n, cfg.x_stated, roc, phi, dh, two_d=cfg.two_d) - 1)
    r["march_gap_single"] = max(map(abs, single))
    return r


def mixture_ratio(src, o, cond, temp, cfg=Config()):
    """Rate with H2 over the rate with CO at a condition of Table 2."""
    y_h, y_c, p = src.mix[cond, temp]
    if cfg.swap_c1 and cond == "c1":
        y_h, y_c = y_c, y_h
    t = cfg.t_mix_cu if o == "Cu" and cond != "c4" else temp
    f = [rate_from_constants(src.kin[o, g], y, p, t, cfg.use_q) for g, y in (("H2", y_h), ("CO", y_c))]
    return f[0] / f[1]


def study_mixtures(cfg, src):
    """R1: the rate order of the mixture tests of Table 2."""
    t = {(o, c): mixture_ratio(src, o, c, 1073.0 if c == "c4" or o == "Cu" else 1223.0, cfg)
         for o in CARRIERS for c in ("c1", "c2", "c3", "c4")}
    r = {"mix": t}
    r["c11_c1_min"] = min(t[o, "c1"] for o in CARRIERS)
    r["c11_c2_absdev"] = max(abs(t[o, "c2"] - 1) for o in CARRIERS)
    r["c11_c3_max"] = max(t[o, "c3"] for o in CARRIERS)
    for o in CARRIERS:
        r[f"c11_c4_{o}"] = t[o, "c4"]
    return r


def study_orders(cfg, src):
    """R6: grid and step refinement of t50 at phi2 = 1 for the five rate laws."""
    r, rows, finest = {}, [], []
    for n, sp in LAWS:
        q = observed_orders(lambda s: t50(cfg.phi2_orders, n, sp, s, cfg.nu, cfg.implicitness), (10, 20, 40, 80))
        rows.append(dict(n=n, sphere=sp, values=list(map(float, q["values"])), orders=list(map(float, q["orders"]))))
        v = rows[-1]["values"]
        ref = src.reference[f"t50_phi2_1_{law_tag(n, sp)}"]
        e = [abs(a - ref) for a in v]
        rows[-1]["reference_orders"] = [float(np.log2(a / b)) for a, b in zip(e, e[1:])]
        finest.append(abs(v[3] / v[2] - 1))
    r["order_table"] = rows
    r["c12_order_min"] = min(min(q["orders"]) for q in rows)
    r["c12_order_max"] = max(max(q["orders"]) for q in rows)
    r["c12_order_dev"] = max(abs(v - 2) for q in rows for v in q["orders"])
    r["c12_ref_order_min"] = min(min(q["reference_orders"]) for q in rows)
    r["c12_ref_order_max"] = max(max(q["reference_orders"]) for q in rows)
    r["c12_finest"] = min(finest)
    return r


def law_tag(n, sphere):
    """Name of a rate law in the check table."""
    return f"{'sph' if sphere else 'pl'}{n}"


def study_limits(cfg, src):
    """R6: t50 at phi2 = 1 in the grid limit, its small-phi2 slopes and the kinetic limit."""
    r, slope, kin = {}, [], []
    for n, sp in LAWS:
        v = [t50(1.0, n, sp, s, cfg.nu, cfg.implicitness) for s in (40, 80)]
        r[f"t50_{law_tag(n, sp)}"] = richardson(*v)
        s = [(t50(1e-3, n, sp, m, cfg.nu, cfg.implicitness) / t50(1e-12, n, sp, m, cfg.nu, cfg.implicitness) - 1) / 1e-3
             for m in (20, 40)]
        r[f"slope_{law_tag(n, sp)}"] = richardson(*s)
        slope.append(richardson(*s) / small_phi2_slope(n, sp) - 1)
        exact = 1 - 0.5 ** (1 / 3) if sp else 0.5
        kin.append(t50(1e-12, n, sp, 40, cfg.nu, cfg.implicitness, cfg.x_target) / exact - 1)
    r["c13_gap"] = max(abs(r[f"t50_{law_tag(*a)}"] / src.reference[f"t50_phi2_1_{law_tag(*a)}"] - 1) for a in LAWS)
    r["r6_slope_gap"], r["r6_kinetic_gap"] = max(map(abs, slope)), max(map(abs, kin))
    return r


def small_phi2_slope(n, sphere):
    """d ln t50/d phi2 at phi2 = 0 (derived): the mean of 1 - c^n is n phi2/15 at xi = 1."""
    return n / (90 * (1 - 0.5 ** (1 / 3))) if sphere else n / 15


def pore_numbers(src, o, g):
    """Pore radius (cylinders), Knudsen diffusivity and oxygen capacity per particle volume (CHOSEN readings)."""
    c = src.carrier[o]
    eps, area = c["porosity"], c["S_BET"] * 1e3 * (1 - c["porosity"]) * c["solid_density"]     # m2 per m3 particle
    r_pore = 2 * eps / area
    d_k = 2 / 3 * r_pore * np.sqrt(8 * RG * T_REF / np.pi / MOLAR_MASS[g])
    return r_pore, d_k, (1 - eps) * c["solid_density"] * c["R_OC"] / (M_O * 1e-3)


# binary diffusivities in N2 at 298 K and 0.1 MPa, m2/s, scaled with T^1.75 (CHOSEN round values, not from the paper)
D_MOLECULAR = {"H2": 7.8e-5, "CO": 2.0e-5}


def study_particle(cfg, src):
    """R6: critical phi2, critical diffusivity and tortuosity per carrier and gas, and the size effect."""
    r, rows = {}, []
    for n, sp in LAWS:
        r[f"phi2_{law_tag(n, sp)}"] = phi2_star(n, sp, cfg.nu)[2]
    r["c14_gap"] = max(abs(r[f"phi2_{law_tag(*a)}"] / src.reference[f"phi2_star_{law_tag(*a)}"] - 1) for a in LAWS)
    for o, g in PAIRS:
        n, sp = src.order(o, g), o != "Cu"
        r_pore, d_k, cap = pore_numbers(src, o, g)
        c0 = cfg.y_particle * PRESSURES[0] / RG / T_REF
        a = rate_at_unity(src.react[o, g][0], o, n) * cfg.y_particle**n              # 1/tau at the surface
        s0 = cap * (3 if sp else 1) * a                                               # mol/(m3 s)
        eps, r2 = src.carrier[o]["porosity"], (0.5 * SIZES[1]) ** 2
        phi2 = r2 * s0 / (eps * d_k / cfg.tortuosity * c0)
        d_star = r2 * s0 / (phi2_star(n, sp, cfg.nu)[2] * c0)
        t_star = eps * d_k / d_star
        d_m = D_MOLECULAR[g] * (T_REF / 298) ** 1.75
        series, dilute = 1 / (1 + d_k / d_m), (0.05 / Y_REF) ** (1 - n)
        grain = 1.0 if o == "Cu" else cap / ((1 - eps) * src.kin[o, g]["rho"])
        rows.append(dict(o=o, g=g, r_pore=r_pore, d_k=d_k, cap=cap, phi2=phi2, d_star=d_star, t_star=t_star,
                         effect=size_effect_limit(phi2, n, sp, cfg.nu), series=t_star * series, dilute=t_star * dilute,
                         grain=t_star * grain, lowest=t_star * series * dilute, storage=eps * c0 / cap))
        r[f"tstar_{o}_{g}"] = t_star
    r["particle_rows"] = rows
    t = {(q["o"], q["g"]): q["t_star"] for q in rows}
    small = (("Fe", "CO"), ("Cu", "CO"))
    r["c15_small_max"] = max(t[k] for k in small)
    r["c15_large_min"] = min(v for k, v in t.items() if k not in small)
    r["c16_effect_max"] = max(q["effect"] for q in rows)
    r["r6_series_FeCO"] = next(q["series"] for q in rows if (q["o"], q["g"]) == ("Fe", "CO"))
    r["r6_lowest"] = min(q["lowest"] for q in rows)
    # the critical tortuosity goes as 1/R_OC: the printed capacity rounded up by its half unit is the unfavourable end
    shrink = {o: 1 / (1 + src.h_roc[o] / src.carrier[o]["R_OC"]) for o in CARRIERS}
    r["r6_round_FeCO"] = t[("Fe", "CO")] * shrink["Fe"]
    r["r6_lowest_all"] = min(q["lowest"] * shrink[q["o"]] for q in rows)
    r["r6_storage"] = max(q["storage"] for q in rows)
    return r


STUDIES = {"kinetics": study_kinetics, "mean": study_mean, "single": study_single, "nickel": study_nickel,
           "syngas": study_syngas, "readings": study_nickel_readings, "march": study_march, "mixtures": study_mixtures,
           "orders": study_orders, "limits": study_limits, "particle": study_particle}


def run(cfg, src, only=tuple(STUDIES)):
    """Run the named studies at one configuration and merge their results."""
    r = {}
    for name in only:
        r.update(STUDIES[name](cfg, src))
    return r


# --- the rows of data/check_values.csv ------------------------------------------------------------------------

def _check_inventories(src):
    """Reactivities and single-gas inventories of the check table."""
    r, tags = {}, ("0.1", "2.0")
    cfg = Config()
    dh = {"H2": cfg.dh_h2, "CO": cfg.dh_co}
    for o, g in PAIRS:
        k, n = src.kin[o, g], src.order(o, g)
        roc, phi = src.carrier[o]["R_OC"], phi_of(cfg, o)[0]
        for i, p in enumerate(PRESSURES):
            f = rate_from_constants(k, Y_REF, p)
            r[f"tau_{o}_{g}_{tags[i]}"], r[f"react_{o}_{g}_{tags[i]}"] = 1 / f, shape_factor(o) * f
            for route, a1 in (("T3", rate_at_unity(src.react[o, g][i], o, n)), ("K", rate_from_constants(k, 1.0, p))):
                name = f"{route}_m_{o}_{g}_{tags[i]}"
                if o == "Ni":
                    r[name + "_eq"] = inventory(a1, n, 0.98, roc, phi, dh[g], 1 - float(TEXT[f"xmax_{g}"]))
                    r[name + "_noeq"] = inventory(a1, n, 0.98, roc, phi, dh[g])
                else:
                    r[name + "_ft"] = inventory(a1, n, 0.995, roc, phi, dh[g])
                    r[name + "_999"] = inventory(a1, n, 0.999, roc, phi, dh[g])
    return r


def _check_syngas(src):
    """Syngas inventories of the check table."""
    r, cfg = {}, Config()
    for route in ("T3", "K"):
        for o in CARRIERS:
            react = None if route == "T3" else tuple(
                rate_from_constants(src.kin[o, g], Y_REF, PRESSURES[1]) * shape_factor(o) for g in GASES)
            c = syngas_case(cfg, src, o, react)
            if o != "Ni":
                r[f"{route}_syn_{o}_b"], r[f"{route}_syn_{o}_c"] = c.solve("sum", False), c.solve("sum", True)
                continue
            r[f"{route}_syn_Ni_c"] = c.with_shift("max")
            for tag, eq in (("", GASES), ("_eqCO", ("CO",))):
                c = syngas_case(cfg, src, o, react, eq=eq)
                r[f"{route}_syn_Ni_b{tag}"], r[f"{route}_syn_Ni_switch{tag}"] = c.with_faster()
                r[f"{route}_syn_Ni_sum{tag}"] = c.with_sum()
    return r


def check_rows(src, b):
    """The page's value for every row of the check table (``b``: the baseline results)."""
    r = _check_inventories(src)
    r["react_dev_max"], r["react_dev_min"] = b["c1_dev_max"], b["c1_dev_min"]
    r["rg_eq10_Fe"], r["rg_eq10_Ni"] = b["c1_rg_Fe"], b["c1_rg_Ni"]
    r["phi_plate"], r["phi_sphere"] = b["c2_phi_plate"], b["c2_phi_sphere"]
    for n in (0.5, 0.6, 0.8, 1.0):
        for x in (0.98, 0.995, 0.999):
            r[f"cbar_n{n}_X{x}"] = 100 * mean_fraction(n, 1 - x)
        r[f"ratio_I999_I995_n{n}"] = slip_integral(n, 1e-3) / slip_integral(n, 5e-3)
    for q in b["mean_rows"]:
        for key, name in (("slip", "slip_from_cbar"), ("lo", "slip_lo"), ("hi", "slip_hi")):
            r[f"{name}_{q['o']}_{q['g']}"] = q[key]
    # the table's row for Fe CO is the ratio of the two concentrations, which equals the ratio of rates at order 1
    r["eq14_printed_cbar_over_ft_FeCO"], r["eq14_printed_cbar_over_ft_CuH2"] = b["c6_eq14_FeCO"], b["c6_eq14_CuH2"]
    r["K_wgs_from_xmax"], r["Xmax_syngas_Ni"] = b["k_wgs"], b["c10_xmax"]
    r.update(_check_syngas(src))
    for (o, c), v in b["mix"].items():
        r[f"rateratio_{o}_{c}"] = v
    for n, sp in LAWS:
        t = law_tag(n, sp)
        r[f"t50_phi2_1_{t}"], r[f"phi2_star_{t}"], r[f"slope_t50_{t}"] = b[f"t50_{t}"], b[f"phi2_{t}"], b[f"slope_{t}"]
    for q in b["particle_rows"]:
        o, g = q["o"], q["g"]
        r[f"rpore_{o}"], r[f"cap_{o}"], r[f"DK_{o}_{g}"] = q["r_pore"], q["cap"], q["d_k"]
        r[f"Dstar_{o}_{g}"], r[f"tort_star_{o}_{g}"] = q["d_star"], q["t_star"]
        r[f"phi2_250_tort3_{o}_{g}"], r[f"E_tort3_{o}_{g}"] = q["phi2"], q["effect"]
    return r
