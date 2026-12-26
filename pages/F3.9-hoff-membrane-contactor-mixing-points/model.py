"""Laminar membrane tubes with an absorbing wall, for gallery page F3.9 (Hoff et al. 2004, Hoff 2003).

All tubes of a batch are marched together along their length: implicit Euler in the axial coordinate, finite volumes
(pymrm) in the radius. Two models share the march:

- ``AmineTubes``: free CO2 and loading, the tube model of Hoff et al. with the constants of the thesis;
- ``WallLawTubes``: the loading alone, with a given uptake law at the wall. It is the reusable one.

SI units (mol, m, s, Pa, K) unless a name says otherwise. No plotting, no data loading: tables are passed in.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh
from scipy.special import jn_zeros
from pymrm import NumJac, construct_coefficient_matrix, construct_div, construct_grad, newton
from pymrm.checks import find_roots, observed_orders

RG = 8.314            # gas constant, J/(mol K)
P_ATM = 101325.0      # total gas pressure, Pa
M_MEA = 61.08e-3      # molar mass of MEA, kg/mol
M_MDEA = 119.16e-3    # molar mass of MDEA, kg/mol


@dataclass(frozen=True)
class Module:
    """The laboratory module (Hoff et al. 2004, Tables 2 and 3; thesis Table 5-2)."""

    radius: float = 1.5e-3        # inner radius of a tube, m
    wall: float = 240e-6          # membrane thickness, m
    length: float = 0.430         # active length, m
    tubes: int = 28
    porosity: float = 0.50
    tortuosity: float = 1.3
    liquid_flow: float = 0.2e-3 / 60   # base case 0.2 L/min, m3/s
    gas_flow: float = 3 / 3600         # base case 3 m3/h, m3/s

    @property
    def section(self):
        """Cross-section of all tubes, m2."""
        return self.tubes * np.pi * self.radius**2

    @property
    def area(self):
        """Inner membrane area, m2."""
        return self.tubes * 2 * np.pi * self.radius * self.length

    @property
    def velocity(self):
        """Mean liquid velocity of the base case, m/s."""
        return self.liquid_flow / self.section

    def gas_molar_flow(self, T):
        """Molar gas flow of the base case, mol/s."""
        return P_ATM * self.gas_flow / (RG * T)


@dataclass(frozen=True)
class Constants:
    """Constants of 30 wt% MEA at 40 C as printed (page numbers: thesis unless named), and the readings and defects of the page."""

    T: float = 313.15
    amine: float = 0.30 / M_MEA * 1e3          # total MEA, mol/m3, at 1000 kg/m3 (CHOSEN)
    k2_0: float = 4.4e8                        # Eq. 3.36, p. 35, m3/(mol s)
    k2_T: float = 5400.0
    dw_0: float = 2.35e-6                      # CO2 in water, Eq. 7.25, p. 136
    dw_T: float = 2119.0
    mu_water: float = 0.653e-3                 # Pa s at 40 C, CHOSEN (not printed)
    mu_exponent: float = 0.8                   # Eq. 7.28, p. 137
    dcb: tuple = (-22.64, -1000.0, -0.70)      # Table 7-3 (I), p. 144, for Eq. 7.47
    dcb_viscosity: float = None                # a constant viscosity in Eq. 7.47 (defect), Pa s
    salting: float = 0.055 + 0.043 - 0.019     # MEAH+, MEACOO-, CO2, p. 204, l/mol
    rate_law: str = "second-order"             # Eq. 6 of the paper, or "termolecular" (Aboudheir et al. 2003)
    f_k: float = 1.0                           # factor on the rate constant
    f_cb: float = 1.0                          # factor on the diffusivity of the amine and of the bound CO2
    f_co2: float = 1.0                         # factor on the diffusivity of free CO2
    f_km: float = 1.0                          # factor on the membrane coefficient


class Properties:
    """Property functions of the loading, built from ``Constants`` and two digitised curves.

    Parameters
    ----------
    const : Constants
    viscosity, equilibrium : pandas.DataFrame
        Thesis Fig. 7.3 (loading, viscosity) and Fig. 3 of the paper (loading, equilibrium pressure, free MEA).
    module : Module
    """

    Y_MAX = 0.60          # last loading of the equilibrium curve

    def __init__(self, const, viscosity, equilibrium, module=Module()):
        self.c, self.module = const, module
        self._curves = (viscosity, equilibrium)
        T = const.T
        self.k2 = const.k2_0 * np.exp(-const.k2_T / T)
        self._dw = const.dw_0 * np.exp(-const.dw_T / T)
        x = (0.30 / M_MEA) / (0.30 / M_MEA + 0.70 / 18.015e-3)               # mole fraction of MEA
        v_mol = (x * M_MEA + (1 - x) * 18.015e-3) / 1000.0                   # m3/mol of solution, 1000 kg/m3 (CHOSEN)
        h_w = np.exp(170.7126 - 8477.771 / T - 21.95743 * np.log(T) + 0.005781 * T)   # Eq. A1.20, Pa
        h_mea = np.exp(89.452 - 2934.6 / T - 11.592 * np.log(T) + 0.01644 * T)        # Eq. A1.21, Pa
        self.H0 = ((1 - x) * h_w + x * h_mea) * v_mol                        # Eq. A1.19, Pa m3/mol
        d_gas = 7.84e-8 * T**1.75 / (P_ATM / 1e3)                            # Eq. 7.23, P in kPa
        self.k_m = self.membrane(module.radius, module.wall, d_gas) * const.f_km
        y, mu = viscosity["loading"].to_numpy(), viscosity["viscosity_mPa_s"].to_numpy() * 1e-3
        self._mu = PchipInterpolator(y, np.log(mu))
        self._mu_end = (float(y[-1]), float(self._mu.derivative()(y[-1])))
        y, p = equilibrium["loading"].to_numpy(), equilibrium["p_CO2_eq_kPa"].to_numpy() * 1e3
        self._y, self._lnp = y, np.log(p)
        self._eq = PchipInterpolator(y, self._lnp)
        self._eq_end = float(self._eq.derivative()(y[-1]))
        self._free = PchipInterpolator(np.r_[0.0, y], np.r_[1.0, equilibrium["free_MEA_fraction"].to_numpy()])

    def membrane(self, radius, wall, d_gas=None):
        """Membrane coefficient on the inner area, mol/(m2 s Pa): thesis Eq. 6.12 over R T."""
        c, m = self.c, self.module
        d_gas = 7.84e-8 * c.T**1.75 / (P_ATM / 1e3) if d_gas is None else d_gas
        return d_gas * m.porosity / (m.tortuosity * radius * np.log((radius + wall) / radius)) / (RG * c.T)

    def with_(self, **changes):
        """The same curves with other constants."""
        return Properties(replace(self.c, **changes), *self._curves, module=self.module)

    def mu(self, y):
        """Viscosity, Pa s; the logarithm is continued linearly above the last loading of the curve."""
        y0, slope = self._mu_end
        return np.exp(self._mu(np.clip(y, 0, y0)) + slope * np.maximum(np.asarray(y) - y0, 0))

    def d_cb(self, y):
        """Diffusivity of the amine and of the bound CO2, Eq. 7.47, m2/s."""
        a, b, c = self.c.dcb
        mu = self.mu(y) if self.c.dcb_viscosity is None else self.c.dcb_viscosity + 0 * np.asarray(y)
        return self.c.f_cb * np.exp(a + b / self.c.T + c * np.log(mu))

    def d_co2(self, y):
        """Diffusivity of free CO2, Eqs. 7.25 and 7.28, m2/s."""
        return self.c.f_co2 * self._dw * (self.c.mu_water / self.mu(y)) ** self.c.mu_exponent

    def henry(self, y):
        """Henry coefficient with salting out, Eq. 4.73, Pa m3/mol; ionic strength = bound CO2 in mol/l."""
        return self.H0 * 10 ** (self.c.salting * self.c.amine / 1e3 * np.asarray(y))

    def p_eq(self, y):
        """Equilibrium CO2 pressure, Pa; below the first node proportional to y**2, above the last one log-linear."""
        y = np.asarray(y, dtype=float)
        lo = np.exp(self._lnp[0]) * (np.maximum(y, 0) / self._y[0]) ** 2
        hi = np.exp(self._eq(np.clip(y, self._y[0], self._y[-1])) + self._eq_end * np.maximum(y - self._y[-1], 0))
        return np.where(y < self._y[0], lo, hi)

    def free(self, y):
        """Free MEA over total MEA."""
        return self._free(np.clip(y, 0, self._y[-1]))

    def k_app(self, y):
        """First-order rate constant of free CO2, 1/s."""
        f = self.free(y)
        if self.c.rate_law == "second-order":
            return self.c.f_k * self.k2 * self.c.amine * f                    # Eq. 6 of the paper
        if self.c.rate_law == "termolecular":                                  # Aboudheir et al. (2003), Eq. 41, Table 4, 313 K
            am = self.c.amine / 1e3 * f                                        # mol/dm3
            return self.c.f_k * (3541.8 * am**2 + 129.7 * 38.0 * am)          # water 38.0 mol/dm3, as on page C2.24
        raise ValueError(f"unknown rate law {self.c.rate_law!r}")

    def conductance(self, y):
        """Uptake per Pa of a thin reaction layer, sqrt(k D)/H, mol/(m2 s Pa)."""
        return np.sqrt(self.k_app(y) * self.d_co2(y)) / self.henry(y)

    def wall_law(self, p, radius=None, wall=None):
        """The uptake law ``N(y_wall)`` for a CO2 pressure ``p`` (Pa): membrane and thin reaction layer in series."""
        r = self.module.radius if radius is None else radius
        w = self.module.wall if wall is None else wall
        km = self.membrane(r, w) * self.c.f_km
        return lambda y: (p - self.p_eq(y)) / (1 / km + 1 / self.conductance(y))


# ---------------------------------------------------------------- the march shared by both models
@dataclass(frozen=True)
class Grid:
    """Radial cells and axial steps, their refinement towards the wall and the inlet, and the Newton tolerance.

    ``stretch=0`` is a uniform radial grid, ``grading=1`` gives equal steps.
    """

    cells: int = 48
    steps: int = 40
    stretch: float = 9.0
    passes: int = 2
    grading: float = 3.0
    tol: float = 1e-9


class TubeMarch:
    """Batch of laminar tubes on the grid (tube, radius, field), radius s = r/R.

    ``2 (1 - s2) du/dt = (1/s) d/ds(s K du/ds) + S(u)`` for t = z/L from 0 to 1. ``K`` depends on the loading, so
    the operators cannot be assembled once: they are rebuilt from the last iterate, ``passes`` times per step.
    Subclasses give ``face_diffusivity``, ``wall_bc`` and ``source``.
    """

    fields = 1

    def __init__(self, n_tubes, grid):
        self.grid, n = grid, grid.cells
        x = np.linspace(0, 1, n + 1)
        self.s_f = x if grid.stretch == 0 else 1 - np.expm1(grid.stretch * (1 - x)) / np.expm1(grid.stretch)
        self.s_c = 0.5 * (self.s_f[1:] + self.s_f[:-1])
        self.volume = np.diff(self.s_f**2) / 2
        self.flow = 2 * np.diff(self.s_f**2 / 2 - self.s_f**4 / 4)            # integral of 2 (1 - s2) s ds per cell
        self.shape = (n_tubes, n, self.fields)
        # nu = 1: cylindrical divergence. Constant, so assembled once.
        self.div = construct_div(self.shape, self.s_f, nu=1, axis=1)
        self.numjac = NumJac(self.shape)                                       # couples the fields of one cell
        w = np.broadcast_to((self.flow / self.volume)[None, :, None], self.shape)
        self.inertia = sp.diags_array(w.ravel(), format="csc")

    def mean(self, y, weight="flow"):
        """Mean over the cross-section, weighted with the flow (what a mixing point gives) or the area."""
        w = self.flow if weight == "flow" else self.volume
        return (y * w).sum(-1) / w.sum()

    def operator(self, u):
        """Radial transport at the coefficients of ``u``: matrix and boundary vector."""
        k_c, k_w = self.face_diffusivity(u)
        m, n, f = self.shape
        k = np.empty((m, n + 1, f))
        k[:, 1:-1] = 2 * k_c[:, 1:] * k_c[:, :-1] / (k_c[:, 1:] + k_c[:, :-1])  # harmonic mean of two cells in series
        k[:, 0], k[:, -1] = k_c[:, 0], k_w
        grad, grad_bc = construct_grad(self.shape, self.s_f, self.s_c, bc=self.wall_bc(u), axis=1)
        flux = self.div @ construct_coefficient_matrix(k, (m, n + 1, f))
        return flux @ grad, np.asarray((flux @ grad_bc).todense()).ravel()

    def march(self, u, steps):
        """March the feed ``u`` over the length in ``steps`` steps, graded as (k/steps)**grading."""
        for dt in np.diff(np.linspace(0, 1, steps + 1) ** self.grid.grading):
            old = u.ravel().copy()
            for _ in range(self.grid.passes):
                a, b = self.operator(u)

                def residual(z):
                    src, jac = self.numjac(self.source, z.reshape(self.shape))
                    z = z.ravel()
                    return self.inertia @ (z - old) / dt - a @ z - b - src.ravel(), self.inertia / dt - a - jac

                out = newton(residual, u.ravel().copy(), tol=self.grid.tol, maxfev=40)
                if not out.success:
                    raise RuntimeError(f"tube march: {out.message}")
                u = out.x.reshape(self.shape)
        return u


class AmineTubes(TubeMarch):
    """Free CO2 (in units of p/H0) and loading, thesis Eq. 7.12 with the wall flux of the paper's Eq. 29.

    Parameters
    ----------
    props : Properties or list of Properties
        One set, or one per tube.
    p, v, length : array_like
        CO2 pressure (Pa), mean velocity (m/s) and length (m) of each tube.
    """

    fields = 2

    def __init__(self, props, p, v, length, grid=Grid()):
        p, v, length = np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (p, v, length)))
        super().__init__(len(p), grid)
        self.props = list(props) if isinstance(props, (list, tuple)) else [props] * len(p)
        groups = {}
        for i, q in enumerate(self.props):
            groups.setdefault(id(q), (q, []))[1].append(i)
        self._groups = [(q, np.array(i)) for q, i in groups.values()]
        self.R, self.H0, self.amine = (self.props[0].module.radius, self.props[0].H0, self.props[0].c.amine)
        self.tau, self.c_ref = length / v, p / self.H0
        self.k_m = np.array([q.k_m for q in self.props])

    def _each(self, name, y):
        out = np.empty_like(y)
        for q, i in self._groups:
            out[i] = getattr(q, name)(y[i])
        return out

    def feed(self, y0):
        """Uniform feed of loading ``y0`` with the free CO2 in equilibrium."""
        y = np.broadcast_to(np.asarray(y0, float), self.tau.shape)[:, None] * np.ones(self.shape[1])
        c = self._each("p_eq", y) / self._each("henry", y) / self.c_ref[:, None]
        return np.stack([c, y], -1)

    def face_diffusivity(self, u):
        y = u[..., 1]
        scale = self.tau[:, None, None] / self.R**2
        k = np.stack([self._each("d_co2", y), self._each("d_cb", y)], -1) * scale
        return k, k[:, -1]            # the last cell is 3e-8 m wide on the default grid: its loading is the wall loading

    def wall_bc(self, u):
        # s = 0: symmetry, dc/dn = 0.
        # s = 1, outward normal +r: D_CO2 dc/dr + k_m H c = k_m p for free CO2; dy/dr = 0, bound CO2 cannot leave
        yw = u[:, -1:, 1]
        one = np.ones(len(yw))
        a = np.stack([self._each("d_co2", yw)[:, 0] / self.R, one], -1)[:, None, :]
        b = np.stack([self.k_m * self._each("henry", yw)[:, 0], 0 * one], -1)[:, None, :]
        d = np.stack([self.k_m * self.H0, 0 * one], -1)[:, None, :]
        return {"a": 1, "b": 0, "d": 0}, {"a": a, "b": b, "d": d}

    def source(self, u):
        c, y = u[..., 0], u[..., 1]
        c_eq = self._each("p_eq", y) / self._each("henry", y) / self.c_ref[:, None]
        q = self.tau[:, None] * self._each("k_app", y) * (c - c_eq)
        return np.stack([-q, q * self.c_ref[:, None] / self.amine], -1)

    def rise(self, y0, weight="flow"):
        """Rise of the flow-mean loading (free CO2 included) over the tube, extrapolated in the step.

        Returns it with the rise that a mixing point hands to the next section: the same for ``weight="flow"``.
        """
        u0, k = self.feed(y0), self.grid.steps
        self.outlet, half = self.march(u0, k), self.march(u0, k // 2)
        d = 2 * self.outlet - half - u0
        d = d[..., 1] + d[..., 0] * self.c_ref[:, None] / self.amine
        return self.mean(d), self.mean(d, weight)


def uptake(props, p, y0, v, points=0, places=None, grid=Grid(), weight="flow", extrapolate=False, length=None):
    """Absorption rate of the module, mol/s, for a batch of cases.

    Parameters
    ----------
    props : Properties or list of Properties
    p, y0, v : array_like
        CO2 pressure (Pa), inlet loading, mean velocity (m/s).
    points : int or array_like
        Number of ideal mixing points of each tube: the liquid restarts from its mean. Evenly spaced unless ``places``
        gives them. All tubes run as one batch.
    places : sequence of float, optional
        Places of the mixing points as fractions of the length.
    weight : {"flow", "area"}
        The mean that a mixing point gives; "area" is a defect.
    extrapolate : bool
        Richardson over ``grid.cells`` and twice as many cells.
    length : float or array_like, optional
        Active length, m, where it is not that of the module.
    """
    if extrapolate:
        fine = replace(grid, cells=2 * grid.cells)
        a, b = (uptake(props, p, y0, v, points, places, g, weight, length=length) for g in (grid, fine))
        return (4 * b - a) / 3
    p, y0, v, points = np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (p, y0, v, points)))
    sets = list(props) if isinstance(props, (list, tuple)) else [props] * len(p)
    module, y, taken = sets[0].module, y0.copy(), np.zeros(len(p))
    total = np.broadcast_to(module.length if length is None else np.asarray(length, float), p.shape)
    if places is None:
        parts = [total / (points + 1)] * int(points.max() + 1)
    else:
        parts = [total * q for q in np.diff(np.r_[0.0, places, 1.0])]
        points = np.full(len(p), len(places))
    tube, k = None, None
    for i, part in enumerate(parts):
        old, k = k, points >= i                                                # tubes that still have a section to go
        if tube is None or places is not None or k.sum() != old.sum():
            j = np.flatnonzero(k)
            tube = AmineTubes([sets[n] for n in j], p[k], v[k], part[k], grid)
        up, step = tube.rise(y[k], weight)
        taken[k] += up
        y[k] += step
    return v * module.section * sets[0].c.amine * taken


# ---------------------------------------------------------------- one field with a wall law
class WallLawTubes(TubeMarch):
    """Loading alone, with the uptake ``law(y_wall)`` in mol/(m2 s) through the wall.

    Parameters
    ----------
    laws : list of callable
        One wall law per tube, a function of an array of loadings.
    diffusivity : list of (float or callable)
        Diffusivity of the amine and of the bound CO2 per tube, m2/s, constant or a function of the loading.
    amine, radius : float
    tau : float
        Residence time length/velocity of a section, s.
    """

    def __init__(self, laws, diffusivity, amine, radius, tau, grid=Grid()):
        super().__init__(len(laws), replace(grid, passes=grid.passes if any(map(callable, diffusivity)) else 1))
        self.laws, self.diffusivity, self.amine, self.R, self.tau = laws, diffusivity, amine, radius, tau

    def face_diffusivity(self, u):
        k = np.stack([d(y) if callable(d) else d * np.ones_like(y) for d, y in zip(self.diffusivity, u[..., 0])])
        k = k[..., None] * self.tau / self.R**2
        return k, k[:, -1]

    def wall_bc(self, u):
        # dy/dn = 0 at the axis and at the wall: the uptake enters the last cell as a source, so that its law may be
        # nonlinear; that cell is 3e-8 m wide per mm of radius or less
        return {"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 0}

    def source(self, u):
        s = np.zeros_like(u)
        flux = np.array([law(y) for law, y in zip(self.laws, u[:, -1:, 0])])
        s[:, -1:, 0] = flux * self.tau / (self.R * self.amine * self.volume[-1])
        return s

    def rise(self, y0):
        """Rise of the flow-mean loading over a section, extrapolated in the step."""
        u0 = np.broadcast_to(np.asarray(y0, float)[:, None, None], self.shape).copy()
        a, b = (self.mean((self.march(u0, k) - u0)[..., 0]) for k in (self.grid.steps // 2, self.grid.steps))
        return 2 * b - a


PROMISE = 0.02        # excess of the raised diffusivity over the gain of the points at a saturated wall, above which ``mixing_gain`` warns


def mixing_gain(radius, length, velocity, diffusivity, amine, wall_law, y0, points, grid=Grid(cells=64),
                y_range=(0.0, 0.5)):
    """Gain of evenly spaced ideal mixing points in a laminar tube, beside that of a raised diffusivity.

    Parameters
    ----------
    radius, length, velocity : float
        Tube radius (m), length (m) and mean liquid velocity (m/s).
    diffusivity : float or callable
        Diffusivity of the amine and of the bound CO2, m2/s, constant or a function of the loading.
    amine : float
        Total amine, mol/m3.
    wall_law : callable
        Uptake in mol/(m2 s) as a function of the loading at the wall (vectorised), at a fixed gas pressure.
    y0 : float
        Inlet loading.
    points : int
        Number of mixing points.
    y_range : tuple
        Inlet loadings for which ``wall_law`` and ``diffusivity`` hold; the default is that of the 30 wt% MEA curves.

    Returns
    -------
    dict
        ``gain`` (uptake with the points over uptake without), ``raised`` (the same for a diffusivity times
        sqrt(points + 1)), ``X`` = D L/(v R2) at the inlet loading, ``rise`` (loading taken up without points).

    Warns when, for a wall that is saturated from the inlet on and the same X and number of points, the raised
    diffusivity would promise more than 0.02 above the gain; ``gain`` is then the number to use.
    """
    if not (radius > 0 and length > 0 and velocity > 0 and amine > 0):
        raise ValueError("radius, length, velocity and amine must be positive")
    if points != int(points) or points < 1:
        raise ValueError("points must be a whole number of at least 1")
    if not y_range[0] <= y0 <= y_range[1]:
        raise ValueError(f"inlet loading {y0} lies outside {y_range}")
    d0 = float(diffusivity(np.array([y0]))[0]) if callable(diffusivity) else float(diffusivity)
    if not d0 > 0:
        raise ValueError("the diffusivity must be positive")
    if not float(np.ravel(wall_law(np.array([y0])))[0]) > 0:
        raise ValueError("the wall law gives no uptake at the inlet loading: the liquid would give off CO2")
    f = np.sqrt(points + 1)
    raised = (lambda y: f * diffusivity(y)) if callable(diffusivity) else f * diffusivity
    x = d0 * length / (velocity * radius**2)
    wall = ConstantWall()
    excess = wall.raised(x, f) - wall.gain(x, int(points))
    if excess > PROMISE:
        warnings.warn(f"D L/(v R2) = {x:.3g}: at a saturated wall the raised diffusivity promises {excess:.3f} more than "
                      f"{int(points)} points give, over {PROMISE}; use 'gain'", stacklevel=2)
    tau = length / velocity
    base, high = WallLawTubes([wall_law] * 2, [diffusivity, raised], amine, radius, tau, grid).rise([y0, y0])
    part = WallLawTubes([wall_law], [diffusivity], amine, radius, tau / (points + 1), grid)
    y = np.array([float(y0)])
    for _ in range(int(points) + 1):
        y = y + part.rise(y)
    return {"gain": float((y[0] - y0) / base), "raised": float(high / base), "X": x, "rise": float(base)}


# ---------------------------------------------------------------- constant wall loading: eigenfunction series
class ConstantWall:
    """Uptake of a tube whose wall loading is constant, as a fraction of the capacity, at X = D L/(v R2).

    Galerkin in Legendre polynomials for the parabolic profile (Graetz); Bessel zeros for plug flow (a defect).
    """

    def __init__(self, profile="parabolic", n=120):
        if profile == "plug":
            z = jn_zeros(0, 400)
            self.rate, self.weight = z**2, 4 / z**2
            return
        x, w = np.polynomial.legendre.leggauss(500)
        s, w = 0.5 * (x + 1), 0.5 * w
        k = np.arange(n + 1)
        norm = np.sqrt(2 * k + 1)
        p = np.polynomial.legendre.legvander(x, n)
        dp = np.stack([np.polynomial.legendre.legval(x, np.polynomial.legendre.legder(np.eye(n + 1)[i])) for i in k], 1) * 2
        b, db = (1 - s)[:, None] * p * norm, ((1 - s)[:, None] * dp - p) * norm    # basis that vanishes at the wall
        stiff = (db * (w * s)[:, None]).T @ db
        mass = (b * (w * 2 * s * (1 - s**2))[:, None]).T @ b
        lam, vec = eigh(stiff, mass)
        self.rate = lam
        self.weight = 2 * ((b * (w * 2 * s * (1 - s**2))[:, None]).sum(0) @ vec) ** 2

    def uptake(self, x):
        """Fraction of the capacity taken up at X; the terms left out have decayed at the X of the page."""
        return 1 - float((self.weight * np.exp(-self.rate * x)).sum())

    def gain(self, x, points=3):
        """Uptake with ``points`` mixing points over uptake without."""
        n = points + 1
        return (1 - (1 - self.uptake(x / n)) ** n) / self.uptake(x)

    def raised(self, x, factor=2.0):
        """Uptake at a raised diffusivity over uptake."""
        return self.uptake(factor * x) / self.uptake(x)

    def faster(self, x, factor=4.0):
        """Uptake at a raised velocity and the same feed over uptake."""
        return factor * self.uptake(x / factor) / self.uptake(x)


# ---------------------------------------------------------------- the measured runs
def slope(x, y):
    """Exponent of y in x from a straight line through the logarithms."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def velocity_rule(series, amine, module, v=0.0084, points=3, ratio=None):
    """Gain of ``points`` mixing points read from runs at other velocities.

    Each of the N+1 sections takes up what the module takes up at N+1 times the velocity, from its own loading, over
    N+1. ``series`` is a list of (loading, velocities, rates); the rates are power laws in v and linear in the loading.
    ``ratio`` replaces N+1 in the velocity (a defect).
    """
    ys = np.array([q[0] for q in series])
    fits = [np.polyfit(np.log(x), np.log(r), 1) for _, x, r in series]
    n = points + 1
    ratio = n if ratio is None else ratio

    def rate(u, y):
        r = np.array([np.exp(q[1]) * u ** q[0] for q in fits])
        i = int(np.clip(np.searchsorted(ys, y), 1, len(ys) - 1))
        return r[i - 1] + (r[i] - r[i - 1]) * (y - ys[i - 1]) / (ys[i] - ys[i - 1])

    out = []
    for y0 in ys:
        y, total = y0, 0.0
        for _ in range(n):
            q = rate(ratio * v, y) / n
            total += q
            y += q / (v * module.section * amine)
        out.append(total / rate(v, y0))
    return np.array(out)


def mean_pressure(rate, drive, y0, v, props):
    """Mean CO2 pressure (Pa) of a run from its log-mean driving force (Pa), Eqs. 5.5 and 5.6, gas and liquid countercurrent."""
    m = props.module
    dp = rate / m.gas_molar_flow(props.c.T) * P_ATM
    y1 = y0 + rate / (v * m.section * props.c.amine)

    def gap(p_in):
        a, b = p_in - float(props.p_eq(y1)), p_in - dp - float(props.p_eq(y0))
        return (a - b) / np.log(a / b) - drive

    roots = find_roots(gap, drive + 0.05 * dp, drive + dp + 2000.0)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} roots for the gas pressure of a run")
    return roots[0] - dp / 2


def inlet_case(props_list, p_in, y0, v, points=0, pressure="inlet", grid=Grid(), extrapolate=False, weight="flow"):
    """Uptakes with the gas pressure falling along the module: the liquid sees the mean of inlet and outlet pressure.

    The uptake is computed at 0.7, 0.85 and 1.0 times ``p_in``; the logarithms are interpolated by a parabola, and the
    gas balance gives the mean pressure. ``pressure="mean"`` keeps ``p_in`` as the mean (a competing reading).
    Returns the rates and the mean pressures, one per entry of ``props_list``.
    """
    n, k = len(props_list), props_list[0].module.gas_molar_flow(props_list[0].c.T)
    kw = dict(points=points, grid=grid, extrapolate=extrapolate, weight=weight)
    if pressure == "mean":
        return uptake(list(props_list), np.full(n, p_in), y0, v, **kw), np.full(n, float(p_in))
    f = np.array([0.7, 0.85, 1.0])
    r = uptake([q for q in props_list for _ in f], np.tile(f * p_in, n), y0, v, **kw).reshape(n, 3)
    rates, means = [], []
    for row in r:
        fit = np.polyfit(np.log(f), np.log(row), 2)
        rate = lambda x: np.exp(np.polyval(fit, np.log(x)))                     # noqa: B023,E731
        roots = find_roots(lambda x: 1 - 0.5 * rate(x) / k * P_ATM / p_in - x, 0.7, 1.0)["roots"]
        if len(roots) != 1:
            raise RuntimeError("the mean gas pressure lies outside 0.7 to 1.0 of the inlet pressure")
        rates.append(rate(roots[0]))
        means.append(roots[0] * p_in)
    return np.array(rates), np.array(means)


def refit(props, p, y0, v, measured, start=(1.4, 0.6), grid=Grid(cells=32, steps=20)):
    """Least squares on ln(rate) for a factor on the wall conductance (rate constant = its square) and one on D_cb.

    Gauss-Newton in the logarithms; the rate sets of an iteration run as one batch. ``start`` holds the first guesses; a factor given as None stays 1.
    Returns the two factors and the root-mean-square of ln(rate/measured).
    """
    q, n, h = np.log([1.0 if f is None else f for f in start]), len(p), 0.02
    use = [i for i, f in enumerate(start) if f is not None]
    for _ in range(15):
        trial = [q] + [q + h * np.eye(2)[i] for i in use]
        sets = [props.with_(f_k=np.exp(2 * a), f_cb=np.exp(b)) for a, b in trial]
        k = len(sets)
        r = uptake([s for s in sets for _ in range(n)], np.tile(p, k), np.tile(y0, k), np.tile(v, k), grid=grid)
        e = np.log(r.reshape(k, n) / measured)
        jac = (e[1:] - e[0]).T / h
        dq = np.linalg.lstsq(jac, -e[0], rcond=None)[0]
        q[use] += np.clip(dq, -0.5, 0.5)
        if np.max(np.abs(dq)) < 1e-3:
            return np.exp(q), float(np.sqrt(np.mean((e[0] + jac @ dq) ** 2)))
    raise RuntimeError("the refit did not converge")


# ---------------------------------------------------------------- velocity profile with viscosity and weight
def velocity_profile(tube, y, props, y0, v, r_over_R, gravity=0.0):
    """Developed velocity over the parabola of the same flow, at the radii ``r_over_R``.

    ``gravity`` = 0: the viscosity gradient alone. +1 (-1): the weight of the absorbed CO2 along an upright tube with
    the liquid flowing up (down), added at constant volume.
    """
    R = props.module.radius
    z = np.linspace(0, 1, 4001)
    loading = np.interp(z, np.r_[0, tube.s_c, 1], np.r_[y[0], y, y[-1]])
    cum = lambda q: cumulative_trapezoid(q, z, initial=0)                       # noqa: E731
    mu = props.mu(loading)

    def velocity(torque):                                                      # torque = integral of the body force, s ds
        shear = np.r_[0, torque[1:] / z[1:] / mu[1:]] * R**2
        k = cum(shear)
        return k[-1] - k

    drive = velocity(z**2 / 2)
    weight = velocity(cum(-gravity * 9.81 * 44.01e-3 * props.c.amine * (loading - y0) * z))
    flow = lambda k: 2 * cum(k * z)[-1]                                         # noqa: E731
    u = (v - flow(weight)) / flow(drive) * drive + weight
    s = np.asarray(r_over_R)
    return np.interp(s, z, u) / (2 * v * (1 - s**2))


# ---------------------------------------------------------------- the studies of the page
def rms(x):
    """Root of the mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def rule_table(props, p, y0, v, points=(1, 3, 9), doubled="f_cb", power=0.5, weight="flow", grid=Grid(),
               extrapolate=False, length=None):
    """Gains of ``points`` mixing points and factors of a diffusivity times (N+1)**power, same tubes and pressure.

    ``props`` is one set or one per case. ``doubled="f_co2"`` raises the diffusivity of free CO2 instead (a defect).
    Returns a dict of arrays: ``rate``, ``gain`` and ``raised`` (one row per entry of ``points``).
    """
    p, y0, v = np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (p, y0, v)))
    sets = list(props) if isinstance(props, (list, tuple)) else [props] * len(p)
    cache, all_sets = {}, []
    for f in [1.0] + [(n + 1) ** power for n in points]:
        for q in sets:
            key = (id(q), f)
            cache.setdefault(key, q.with_(**{doubled: f * getattr(q.c, doubled)}))
            all_sets.append(cache[key])
    k, m = len(points) + 1, len(points)
    length = None if length is None else np.tile(np.broadcast_to(length, p.shape), k + m)
    r = uptake(all_sets + sets * m, np.tile(p, k + m), np.tile(y0, k + m), np.tile(v, k + m),
               np.repeat([0] * k + list(points), len(p)), weight=weight, grid=grid, extrapolate=extrapolate,
               length=length).reshape(k + m, len(p))
    return {"rate": r[0], "gain": r[k:] / r[0], "raised": r[1:k] / r[0]}


class Runs:
    """The runs of the thesis figures: 7.16 and 7.17 (30 wt% MEA), 7.19 (15 wt% MEA) and 7.21 (23.5 wt% MDEA)."""

    AMINE = {"7.17": 0.30 / M_MEA * 1e3, "7.19": 0.15 / M_MEA * 1e3, "7.21": 0.235 / M_MDEA * 1e3}   # mol/m3
    LAST = "rate_measured_1e4_mol_s"

    def __init__(self, table, props):
        self.t = table.assign(figure=table["figure"].astype(str))
        self.props = props
        a, b = (self.t[self.t.figure == f] for f in ("7.16", "7.17"))
        self.mea = np.r_[a.index, b.index]
        t = self.t.loc[self.mea]
        self.velocity_runs = (t.figure == "7.17").to_numpy()
        self.y0 = t.loading.to_numpy()
        self.v = np.where(self.velocity_runs, t.x, props.module.velocity)
        self.measured = t.rate_measured_1e4_mol_s.to_numpy() * 1e-4
        self.simulated = t.rate_simulated_1e4_mol_s.to_numpy() * 1e-4
        self.drive = self.measured / (t.K_G_1e4_mol_m2_s_kPa.to_numpy() * 1e-7) / props.module.area      # Pa, Eq. 5.5
        self.p = np.where(self.velocity_runs, 0.0, t.x * 1e3)
        for i in np.flatnonzero(self.velocity_runs):
            self.p[i] = mean_pressure(self.measured[i], self.drive[i], self.y0[i], self.v[i], props)

    def loadings(self, figure):
        """Loadings of one figure."""
        return np.unique(self.t.loading[self.t.figure == figure])

    def series(self, figure, column=LAST):
        """List of (loading, abscissas, rates in mol/s) of one figure."""
        q = self.t[self.t.figure == figure]
        return [(y, g.x.to_numpy(), g[column].to_numpy() * 1e-4) for y, g in q.groupby("loading")]

    def exponents(self, rate):
        """Velocity exponents of the four series of Fig. 7.17 for rates of the 32 runs."""
        return np.array([slope(self.v[k], rate[k]) for k in
                         (self.velocity_runs & (self.y0 == y) for y in self.loadings("7.17"))])

    def pressure_slopes(self, rate):
        """dln(rate)/dln(p) between neighbouring pressures of Fig. 7.16, one row per loading."""
        out = []
        for y in self.loadings("7.16"):
            k = ~self.velocity_runs & (self.y0 == y)
            out.append(np.diff(np.log(rate[k])) / np.diff(np.log(self.p[k])))
        return np.array(out)

    def score(self, rate):
        """Root-mean-square of ln(rate/measured), its mean, and the number of runs within 15 %."""
        e = np.log(rate / self.measured)
        return {"rms": rms(e), "mean": float(e.mean()), "within": int((np.abs(np.exp(e) - 1) <= 0.15).sum())}

    def model(self, props, p_velocity=None, **kw):
        """Rates of the 32 runs; ``p_velocity`` replaces the pressures of the velocity runs (a defect)."""
        p = self.p if p_velocity is None else np.where(self.velocity_runs, p_velocity, self.p)
        return uptake(props, p, self.y0, self.v, **kw)


# ---------------------------------------------------------------- one function per group of claims
# Each takes its defect as an argument, so that the claims and the break table run the same code.
V_LOW = 0.0084                       # lowest measured velocity, m/s: four times it is measured too
RULE_CASES = [(p, y, v) for y in (0.0, 0.2, 0.4) for v in (V_LOW, Module().velocity)
              for p in (500.0, 1e3, 2e3, 5e3, 1e4)]
FEW_CASES = [(1e3, 0.0, Module().velocity), (5e3, 0.2, V_LOW)]
END_CASES = [(1e3, 0.0, Module().velocity), (1.1e3, 0.2, V_LOW), (5e3, 0.2, V_LOW)]
CUBE = 4 ** (1 / 3)                  # cube-root law, three points, no loading rise


def rule_claims(props, cases=FEW_CASES, **defect):
    """C1 and C2: mixing points against the raised diffusivity."""
    p, y, v = np.array(cases).T
    q = rule_table(props, p, y, v, **defect)
    gap, i = q["gain"] - q["raised"], cases.index((5e3, 0.2, V_LOW))
    out = {"c1_gap": np.abs(gap[1]).max(), "c1_gap_largest": np.abs(gap[1]).max(),
           "c1_gap_rel": (np.abs(gap[1]) / (q["gain"][1] - 1)).max(),
           "c2_gap1": abs(gap[0, i]), "c2_gap9": abs(gap[2, i]), "gain3_5kPa": q["gain"][1, i]}
    return out, q


def long_claims(props, stretch=(2.6, 5.0), **defect):
    """The rule in tubes longer than the module: largest shortfall of three points per length."""
    cases = [(1.1e3, 0.2), (5e3, 0.2), (5e3, 0.0)]
    p, y, f = np.array([(*c, s) for s in stretch for c in cases]).T
    length = f * props.module.length
    q = rule_table(props, p, y, V_LOW, points=(3,), length=length, **defect)
    x = props.d_cb(y) * length / (V_LOW * props.module.radius**2)
    gap = (q["gain"] - q["raised"])[0].reshape(len(stretch), -1)
    return {"long_gap_a": gap[0].min(), "long_gap_b": gap[1].min()}, x.reshape(gap.shape), gap


def free_claims(props, slow=1e-5, slower=1e-6, **defect):
    """The rule when the reaction is so slow that free CO2 leaves with the liquid (three points, 8.4 mm/s).

    Rate constant times ``slow`` and ``slower``, each at 90 kPa with fresh feed and at 5 kPa with a loading of 0.2.
    ``share`` is the part of the CO2 taken up without mixing points that is still free at the outlet.
    """
    q = [props.with_(f_k=f) for f in (slow, slow, slower, slower)]
    p, y0 = np.tile([9e4, 5e3], 2), np.tile([0.0, 0.2], 2)
    tube = AmineTubes(q, p, V_LOW, props.module.length)
    rise = tube.rise(y0)[0]
    share = tube.mean((tube.outlet - tube.feed(y0))[..., 0]) * tube.c_ref / tube.amine / rise
    rule = rule_table(q, p, y0, V_LOW, points=(3,), **defect)
    gain, raised = rule["gain"][0], rule["raised"][0]
    gap = gain - raised
    return {"free_share": share[:2].max(), "free_gap": np.abs(gap[:2]).max(), "freer_share": share[2:].min(), "freer_gap": gap[2:].min()}, share, gain, raised


def wall_claims(props, profile="parabolic", points=3, raised="D", many=9):
    """C3 and the limits of the rule at a constant wall loading.

    ``gap_wall_*`` is the gain of ``points`` mixing points minus the raised factor for the module at 8.4, 16.8 and
    33.6 mm/s; ``gap_wall9_fast`` is the same for ``many`` points at 33.6 mm/s.
    """
    g, f = ConstantWall(profile), (points + 1) ** 0.5
    up = (lambda x: g.raised(x, f)) if raised == "D" else (lambda x: g.faster(x, points + 1))
    gap = lambda x: g.gain(x, points) - up(x)                                   # noqa: E731
    xm = lambda v: float(props.d_cb(0.0)) * props.module.length / (v * props.module.radius**2)   # noqa: E731
    up9 = (lambda x: g.raised(x, (many + 1) ** 0.5)) if raised == "D" else (lambda x: g.faster(x, many + 1))
    out = {"c3_raised": up(0.008), "c3_gain": g.gain(0.008, points), "c3_faster": g.faster(0.008, points + 1),
           "c3_dev": up(0.008) - 1.54,
           "gap_wall_slow": gap(xm(V_LOW)), "gap_wall_module": gap(xm(props.module.velocity)), "gap_wall_fast": gap(xm(4 * V_LOW)),
           "gap_wall9_fast": g.gain(xm(4 * V_LOW), many) - up9(xm(4 * V_LOW))}
    if profile == "parabolic" and raised == "D":
        for name, level in (("x_zero", 0.0), ("x_limit", -0.02)):
            roots = find_roots(lambda x: gap(x) - level, 2e-4, 0.3, n_scan=80, log=True)["roots"]
            if len(roots) != 1:
                raise RuntimeError(f"{len(roots)} roots for {name}")
            out[name] = roots[0]
        # the largest gap: root of the slope of the gap in ln X, one sign change on the range
        d = lambda t: gap(np.exp(t + 1e-3)) - gap(np.exp(t - 1e-3))             # noqa: E731
        roots = find_roots(d, np.log(5e-4), np.log(0.02), n_scan=60)["roots"]
        if len(roots) != 1:
            raise RuntimeError(f"{len(roots)} extrema of the gap")
        out["x_worst"], out["gap_wall_max"] = float(np.exp(roots[0])), gap(np.exp(roots[0]))
    return out


def table_claims(props, printed, pressure="inlet", f_k=1.0, extrapolate=False):
    """C4: the 30 wt% MEA column of thesis Table 8-2 at 40 C. ``printed`` = (rate, 2 D_cb, 2 k2)."""
    base = props.with_(f_k=f_k)
    sets = [base, base.with_(f_cb=2.0), base.with_(f_k=2 * f_k)]
    kw = dict(pressure=pressure, extrapolate=extrapolate)
    r, pm = inlet_case(sets, 1e3, 0.0, props.module.velocity, **kw)
    r3, _ = inlet_case([base], 1e3, 0.0, props.module.velocity, points=3, **kw)
    feed = props.module.gas_molar_flow(props.c.T) * 1e3 / P_ATM
    fixed = uptake(base, [pm[0]] * 2, 0.0, props.module.velocity, points=[0, 3], extrapolate=extrapolate)
    return {"t82_gain_mean_p": fixed[1] / fixed[0], "c4_rate_dev": r[0] / printed[0] - 1, "c4_D_gap": r[1] / r[0] - printed[1], "c4_k_gap": r[2] / r[0] - printed[2],
            "t82_rate": r[0], "t82_two_D": r[1] / r[0], "t82_two_k": r[2] / r[0], "t82_three": r3[0] / r[0],
            "t82_mean_p": pm[0], "removed": r[0] / feed, "removed_three": r3[0] / feed}


def run_claims(props, runs, p_velocity=None, model_exponents=None):
    """C5, C6 and C8: the 32 runs of 30 wt% MEA with nothing fitted."""
    r = runs.model(props, p_velocity, grid=Grid(cells=64))
    n = runs.exponents(r) if model_exponents is None else model_exponents
    miss = runs.exponents(runs.measured) - n
    score = runs.score(r)
    e = (1 - runs.pressure_slopes(r)[:, 0]) / 3
    m = (1 - runs.pressure_slopes(runs.measured)[:, 0]) / 3
    lean = runs.velocity_runs & (runs.y0 == runs.loadings("7.17")[0])
    out = {"c5_rms": score["rms"], "c5_rms_value": score["rms"], "c5_within": score["within"], "c5_mean": score["mean"],
           "c6_gap": np.abs(n - runs.exponents(runs.simulated)).max(), "c8_misses": int((np.abs(miss) > 0.05).sum()),
           "floor_model": e[0], "floor_above": int((m > e).sum()), "floor_margin": float((m - e).min()),
           "lean_low": float((runs.measured / r)[lean].min()), "lean_high": float((runs.measured / r)[lean].max())}
    out.update({f"c8_{i}": q for i, q in enumerate(miss)})
    return out, r, n


def end_claims(sets, k_factor=1.0, extrapolate=False, use=None):
    """C10: gain of three points where the gas leaves (1.1 kPa) and enters (5 kPa), for each constant set.

    The claims are taken over the sets ``use`` (all by default); the gains and factors of all sets are returned.
    """
    if k_factor != 1:
        sets = [q.with_(f_k=k_factor * q.c.f_k, f_km=k_factor) for q in sets]
    p, y, v = (np.repeat(q, len(sets)) for q in np.array(END_CASES).T)
    t = rule_table(list(sets) * len(END_CASES), p, y, v, points=(3,), extrapolate=extrapolate)
    g, d = (t[k][0].reshape(len(END_CASES), -1) for k in ("gain", "raised"))
    extra = (t["rate"] * (t["gain"][0] - 1)).reshape(len(END_CASES), -1)
    every, every_d = g, d
    if use is not None:
        g, d, extra = g[:, use], d[:, use], extra[:, use]
    ratio = extra[2] / extra[1]
    out = {"c10_low_min": g[1].min(), "c10_low_max": g[1].max(), "c10_high_min": g[2].min(), "c10_high_max": g[2].max(),
           "c10_difference": (g[2] - g[1]).min(), "ends_gap": np.abs(g - d).max(), "fresh_min": g[0].min(),
           "fresh_max": g[0].max(), "extra_min": ratio.min(), "extra_max": ratio.max()}
    return out, every, every_d


def data_claims(runs, printed_mdea, printed_mea, ratio=None, drive_loading=None):
    """C7 and C9: arithmetic on the measured runs."""
    m = runs.props.module
    a = velocity_rule(runs.series("7.21"), runs.AMINE["7.21"], m, ratio=ratio)
    b = velocity_rule(runs.series("7.19"), runs.AMINE["7.19"], m, ratio=ratio)
    sim = velocity_rule(runs.series("7.21", "rate_simulated_1e4_mol_s"), runs.AMINE["7.21"], m, ratio=ratio)
    out = {"c9_mdea_dev": np.abs(a - printed_mdea).max(), "c9_mdea_sim_dev": np.abs(sim - printed_mdea).max(),
           "mea_more_first": b[0] - 1, "mea_more_last": b[-1] - 1,
           "gain_meas_lean": velocity_rule(runs.series("7.17"), runs.AMINE["7.17"], m, ratio=ratio)[0]}
    for name, y in (("c7_fall_a", 0.068), ("c7_fall_b", 0.20)):
        d = runs.drive[runs.velocity_runs & (runs.y0 == (y if drive_loading is None else drive_loading))]
        out[name] = 1 - d[-1] / d[0]
    return out


def ladder_claims(props, parts=("cells", "steps", "solver"), stretch=9.0, extrapolated_steps=False, tol=1e-9, passes=2,
                  reference=None):
    """C11: three grids and three step numbers at 5 kPa, loading 0.2, base-case velocity; ``parts`` selects the ladders."""
    m = props.module
    tube = lambda g: AmineTubes(props, 5e3, m.velocity, m.length, g)             # noqa: E731
    rise = lambda **g: float(tube(Grid(**g)).rise(0.2)[0][0])                    # noqa: E731

    def single(k):
        t = tube(Grid(steps=k))
        u0 = t.feed(0.2)
        d = t.march(u0, k) - u0
        return float(t.mean(d[..., 1] + d[..., 0] * t.c_ref[:, None] / t.amine)[0])

    out, n, k = {}, None, None
    if "cells" in parts:
        q = observed_orders(lambda c: rise(cells=c, stretch=stretch), (32, 64, 128))
        n, out["c11_grid"] = np.ravel(q["values"]), float(q["orders"][0])
        if reference is not None:
            out["c11_limit_gap"] = abs(m.velocity * m.section * props.c.amine * (4 * n[2] - n[1]) / 3 / reference - 1)
    if "steps" in parts:
        q = observed_orders((lambda c: rise(steps=c)) if extrapolated_steps else single, (30, 60, 120))
        k, out["c11_steps"] = np.ravel(q["values"]), float(q["orders"][0])
    if "solver" in parts:
        out["c11_solver"] = abs(rise(cells=32, tol=tol, passes=passes) / rise(cells=32, tol=1e-12) - 1)
    return out, n, k


def outlet_profile(props, p=5e3, y0=0.1, factor=1.5, cells=96):
    """Tube and outlet loading for the velocity test: 0.3 L/min; pressure and loading CHOSEN (not stated)."""
    v = factor * props.module.velocity
    t = AmineTubes(props, p, v, props.module.length, Grid(cells=cells))
    t.rise(y0)
    return t, t.outlet[0, :, 1], y0, v


def profile_claims(props, table, state, gravities=(0.0, 1.0, -1.0)):
    """C12: thesis Fig. 7.14 against the viscosity gradient alone and with the weight of the absorbed CO2."""
    t, y, y0, v = state
    r = table["r_mm"].to_numpy() * 1e-3 / props.module.radius
    u = [velocity_profile(t, y, props, y0, v, r, g) for g in gravities]
    e = [rms(q - table["ratio_to_parabola"].to_numpy()) for q in u]
    return {"c12_viscosity": e[0], "c12_up": e[1], "c12_down": e[2]}, r, u


def route_claims(props, law_props=None, profile="parabolic", two_field=None, two_raised=None):
    """The one-field model against the two-field model and against the eigenfunction series.

    ``route_gap`` is the gain of three points at 5 kPa, loading 0.2, 8.4 mm/s; ``route_gap_raised`` the factor of the raised
    diffusivity at 10 kPa, loading 0.4, 16.8 mm/s, the case of the largest gap between the routes.
    """
    q = props if law_props is None else law_props
    m = props.module
    one = mixing_gain(m.radius, m.length, V_LOW, props.d_cb, props.c.amine, q.wall_law(5e3), 0.2, 3)
    x, d = 0.008, 5e-10
    wall = mixing_gain(m.radius, x * V_LOW * m.radius**2 / d, V_LOW, d, props.c.amine, lambda y: 1e3 * (0.4 - y), 0.0, 3)
    if two_field is None:
        two_field = float((uptake(props, 5e3, 0.2, V_LOW, 3) / uptake(props, 5e3, 0.2, V_LOW))[0])
    far = mixing_gain(m.radius, m.length, m.velocity, props.d_cb, props.c.amine, q.wall_law(1e4), 0.4, 3)
    if two_raised is None:
        two_raised = float(rule_table(props, 1e4, 0.4, m.velocity, points=(3,))["raised"][0, 0])
    return {"route_gap": abs(one["gain"] - two_field), "route_gap_raised": abs(far["raised"] - two_raised),
            "series_gap": abs(wall["gain"] - ConstantWall(profile).gain(x))}


def table72_claims(factors, printed_mdea):
    """The one-at-a-time factors of TH Table 7-2 at 90 kPa: ``factors`` maps (solution, column) to the printed entry.

    ``t72_mea_am`` and ``t72_mea_cb`` are those of 15 wt% MEA; ``t72_mdea_dev`` is the largest distance of the two
    entries of 23.5 wt% MDEA from the factor ``printed_mdea`` of both diffusivities doubled together.
    """
    mdea = [factors[("23.5 wt% MDEA", c)] for c in ("factor_2D_am_alone", "factor_2D_cb_alone")]
    return {"t72_mea_am": factors[("15 wt% MEA", "factor_2D_am_alone")], "t72_mea_cb": factors[("15 wt% MEA", "factor_2D_cb_alone")],
            "t72_mdea_dev": max(abs(q - printed_mdea) for q in mdea)}


def fit_range(sets, p_in=1e3, y0=0.0, weight="flow", pressure="inlet", grid=Grid()):
    """Gain of three points in the case of TH Table 8-2 (``p_in`` at the gas inlet, falling along the module) for each set.

    Returns the smallest and the largest extra uptake (gain minus one) over ``sets``, and all gains.
    """
    v = sets[0].module.velocity
    kw = dict(pressure=pressure, grid=grid, weight=weight)
    with_points = inlet_case(list(sets), p_in, y0, v, points=3, **kw)[0]
    without = inlet_case(list(sets), p_in, y0, v, **kw)[0]
    g = with_points / without
    return {"fit_more_min": g.min() - 1, "fit_more_max": g.max() - 1}, g


def salting_claims(props, runs, printed=None):
    """The checks of Results 3 for a set of constants: exponents against the author's, misses, rms and 15 % count.

    All claims of ``run_claims`` are returned as well.

    ``printed`` = (rate, 2 D_cb, 2 k2) of TH Table 8-2 adds the factor of the doubled diffusivity.
    """
    q, _, n = run_claims(props, runs)
    margin = float(np.abs(np.abs(runs.exponents(runs.measured) - n) - 0.05).min())     # distance of the count of misses from a flip
    out = {**q, "salt_c6_gap": q["c6_gap"], "salt_misses": q["c8_misses"], "salt_rms": q["c5_rms"], "salt_within": q["c5_within"],
           "salt_margin": margin}
    if printed is not None:
        out["salt_two_D"] = table_claims(props, printed)["t82_two_D"]
    return out


def reuse_claims(props, radius=0.5e-3, f_k=1.0, points=3):
    """The other tube of the thesis (Table 8-4: 5 cm, 1 mm, 100 tubes, 1 s) and a slow reaction at 90 kPa."""
    q, length, v = props.with_(f_k=f_k), 0.05, 0.05
    a = mixing_gain(radius, length, v, q.d_cb, q.c.amine, q.wall_law(1e3, radius), 0.0, points)
    s = props.with_(f_k=f_k / 600)
    b = mixing_gain(props.module.radius, props.module.length, V_LOW, s.d_cb, s.c.amine, s.wall_law(9e4), 0.0, points)
    return {"other_gain": a["gain"], "other_raised": a["raised"], "other_X": a["X"],
            "other_rate": a["rise"] * v * 100 * np.pi * radius**2 * q.c.amine, "slow_gain": b["gain"], "slow_raised": b["raised"]}


def check_rows(props, runs, profile_table):
    """Every row of ``data/check_values.csv`` from the functions of this file."""
    c = {"prop_k2": props.k2, "prop_D_CO2_0": props.d_co2(0.0), "prop_D_cb_0": props.d_cb(0.0), "prop_D_cb_02": props.d_cb(0.2),
         "prop_D_cb_04": props.d_cb(0.4), "prop_H_0": props.henry(0.0), "prop_H_04": props.henry(0.4), "prop_k_m": props.k_m,
         "prop_G_0": props.conductance(0.0), "prop_G_02": props.conductance(0.2), "prop_G_04": props.conductance(0.4),
         "prop_mu_0": props.mu(0.0), "prop_mu_05": props.mu(0.5)}
    m = props.module
    for f in ("7.17", "7.19", "7.21"):
        for col, tag in (("rate_measured_1e4_mol_s", "meas"), ("rate_simulated_1e4_mol_s", "sim")):
            s = runs.series(f, col)
            for (y, x, r), g in zip(s, velocity_rule(s, runs.AMINE[f], m)):
                c[f"n_{tag}_{f}_{y:g}"], c[f"gain3v_{tag}_{f}_{y:g}"] = slope(x, r), g
    model = runs.model(props, grid=Grid(cells=64))
    kg = runs.measured / runs.drive / m.area
    for y, n in zip(runs.loadings("7.17"), runs.exponents(model)):
        k, t = runs.velocity_runs & (runs.y0 == y), f"7.17_{y:g}"
        c["n_KG_" + t], c["n_model_run_p_" + t] = slope(runs.v[k], kg[k]), n
        c["drive_first_" + t], c["drive_last_" + t] = runs.drive[k][[0, -1]] / 1e3
        c["p_mean_first_" + t], c["p_mean_last_" + t] = runs.p[k][[0, -1]]
    for y, e in zip(runs.loadings("7.16"), runs.pressure_slopes(runs.measured)):
        c.update({f"ep_7.16_{y:g}_{i}": q for i, q in enumerate(e)})
    c["rms_no_fit"], c["mean_ln_no_fit"] = (runs.score(model)[k] for k in ("rms", "mean"))
    c["rms_paper_simulated"] = runs.score(runs.simulated)["rms"]

    v0 = m.velocity
    cases = [("", props, q) for q in ((1e3, 0.0, v0), (1e3, 0.0, V_LOW), (1.1e3, 0.2, V_LOW), (5e3, 0.0, V_LOW),
                                      (5e3, 0.2, V_LOW), (5.5e3, 0.4, V_LOW), (5e3, 0.2, v0))]
    ter = props.with_(rate_law="termolecular")
    for tag, q in (("P3_", ter), ("F2_", props.with_(f_k=1.37**2, f_cb=0.58)), ("F5_", ter.with_(f_k=1.54**2, f_cb=0.64))):
        cases += [(tag, q, z) for z in END_CASES]
    sets, (p, y, v) = [q for _, q, _ in cases], np.array([z for *_, z in cases]).T
    t = rule_table(sets, p, y, v, points=(3,), extrapolate=True)
    for i, (tag, _, z) in enumerate(cases):
        n = f"{tag}{z[0] / 1e3:g}kPa_y{z[1]:g}_v{z[2] * 1e3:.1f}"
        c["rate_" + n], c["gain3_" + n], c["two_D_" + n] = t["rate"][i], t["gain"][0, i], t["raised"][0, i]
    c["rule_worst_gap"] = np.abs(t["gain"] - t["raised"]).max()
    s = "_5kPa_y0.2_v8.4"
    q = rule_table(props, 5e3, 0.2, V_LOW, points=(1, 9))
    (c["gain1" + s], c["gain9" + s]), (c["root2_D" + s], c["root10_D" + s]) = q["gain"][:, 0], q["raised"][:, 0]
    r = uptake([props, props.with_(f_k=2.0), props.with_(f_co2=2.0), props], [1e3] * 3 + [5e3], [0, 0, 0, 0.2],
               [v0] * 3 + [4 * V_LOW], extrapolate=True)
    c["two_k2_1kPa_y0"], c["two_DCO2_1kPa_y0"], c["four_v" + s] = r[1] / r[0], r[2] / r[0], r[3] / t["rate"][4]
    w = table_claims(props, (1.2e-4, 1.07, 1.24), extrapolate=True)
    for a, b in (("rate", "t82_rate"), ("two_D", "t82_two_D"), ("two_k2", "t82_two_k")):
        c[f"table82_{a}_inlet"] = w[b]
    c["table82_mean_pressure"] = w["t82_mean_p"]
    c["grid_order"] = ladder_claims(props, parts="cells", stretch=8.0)[0]["c11_grid"]
    g = ConstantWall()
    for x in (0.004, 0.008, 0.03):
        c[f"graetz_two_D_{x:g}"], c[f"graetz_gain3_{x:g}"], c[f"graetz_four_v_{x:g}"] = g.raised(x), g.gain(x), g.faster(x)
    e, _, u = profile_claims(props, profile_table, outlet_profile(props))
    for tag, q, k in zip(("viscosity", "up", "down"), u, ("c12_viscosity", "c12_up", "c12_down")):
        c[f"fig714_centre_{tag}"], c[f"fig714_wall_{tag}"], c[f"fig714_rms_{tag}"] = q[0], q[-1], e[k]
    return {k: float(x) for k, x in c.items()}, w, model
