"""Model of page I1.21: NH3-SCR over a Cu-chabazite monolith (Olsson et al., 2015).

Two parts:

- `Channel`: the monolith channel with a film and a resolved washcoat, three gas species and four
  coverages, in one Newton system per time stage (pymrm). `ramp` fills the catalyst with ammonia, stops the
  dosing, heats it, and splits the stored ammonia.
- `front_theory`: the limit of fast rates, in numpy, with no fitted number.

Units: s, m, mol, K inside the model; temperatures of the interface are in degrees C and mole fractions in
ppm. All amounts are per m3 of monolith. No plotting and no data loading here.
"""

import warnings
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm, toeplitz
from scipy.sparse import diags_array

from pymrm import NumJac, construct_convflux_upwind, construct_div, construct_grad_int, newton
from pymrm.checks import find_roots

R = 8.314          # J/(mol K)
P_ATM = 101325.0   # Pa
C_TO_K = 273.15
NH3, NO, N2O, TH1, TH2, TH3, THX = range(7)   # fields; THX is the coverage of S2 by NH3-NO
SITE_OF = (0, 1, 2, 1)                        # site (S1, S2, S3) that each coverage occupies
LU = {"permc_spec": "NATURAL"}                # cells couple only to the cell upstream: the matrix is already
                                              # block lower bidiagonal, so the ordering of the unknowns is kept


# --------------------------------------------------------------------------- constants
@dataclass(frozen=True)
class Kinetics:
    """Rates of Table 1 with the constants of Table 2 (p. 215) and the site densities of p. 219.

    ``A`` in 1/s, ``E`` in J/mol, site densities ``psi`` in mol/(m3 monolith). ``no_scale`` multiplies r6
    and r7 (1: the printed rate counts events of 4 NO; 1/4: it counts single NO).
    """

    A1f: float = 1.21e4
    A1b: float = 1e13
    E1b: float = 149.0e3
    alpha: float = 0.20      # footnote a: E1b (1 - alpha theta1)
    A2f: float = 2.47e6
    A2b: float = 1e13
    E2b: float = 137.8e3
    A3f: float = 10.6
    A3b: float = 2.04
    E3b: float = 18.6e3
    A4: float = 8.61e3
    E4: float = 72.7e3
    A5: float = 1.79e12
    E5: float = 195.0e3
    A6: float = 4.83e8
    E6: float = 68.3e3
    A7: float = 1.67e11
    E7: float = 105.0e3
    A8f: float = 3.30e7
    E8f: float = 63.0e3
    A8b: float = 2.68e16
    E8b: float = 145.0e3
    A9: float = 2.49e7
    E9: float = 35.0e3
    A10: float = 1.72e11
    E10: float = 112.0e3
    psi1: float = 81.1
    psi2: float = 7.84
    psi3: float = 129.0
    y_o2: float = 0.08       # p. 214
    n_ox: float = 0.6        # order in O2 of r4, r5
    n_scr: float = 0.5       # order in O2 of r6, r7
    no_scale: float = 1.0


@dataclass(frozen=True)
class Monolith:
    """Catalyst sample, gas flow and transport; "printed" is p. 214, "chosen" is not printed in the paper."""

    length: float = 0.02                    # m, printed
    diameter: float = 0.021                 # m, printed
    cell_density: float = 400 / 0.0254**2   # 1/m2, printed (400 cpsi)
    coating: float = 847e-6                 # kg, printed (67 mg alumina + 780 mg zeolite layer)
    space_velocity: float = 30300.0         # 1/h, printed; the state of the gas volume is not
    flow_T: float = 273.15                  # K, state at which the flow is counted, chosen
    d_h: float = 1.1e-3                     # m, channel diameter, chosen
    rho_w: float = 1000.0                   # kg/m3, washcoat density, chosen
    eps: float = 0.7                        # open fraction, chosen (gas hold-up only)
    eps_w: float = 0.5                      # washcoat voidage, chosen (gas hold-up only)
    d_eff: float = 5e-6                     # m2/s in the washcoat, printed
    sherwood: float = 3.0                   # Olsson et al. (2008), p. 206
    d_gas: float = 2.0e-5                   # m2/s at 298.15 K, grows as T^1.75, chosen
    half_cell: float = 0.5                  # part of the first layer in series with the film
    c_solid: float = 5.4e5                  # J/(m3 K), heat wave only, chosen
    cp_gas: float = 30.0                    # J/(mol K), heat wave only, chosen
    h_v: float = 2.98e5                     # W/(m3 K), heat wave only, chosen

    @property
    def volume(self):
        """Monolith volume, m3."""
        return np.pi / 4 * self.diameter**2 * self.length

    @property
    def flow(self):
        """Gas flow, mol/(m3 monolith s)."""
        return self.space_velocity / 3600 * P_ATM / (R * self.flow_T)

    @property
    def flow_mol(self):
        """Gas flow, mol/s."""
        return self.flow * self.volume

    @property
    def gsa(self):
        """Channel wall area, m2/(m3 monolith), Eq. 3."""
        return 4 * self.cell_density * self.d_h

    @property
    def delta(self):
        """Washcoat thickness, m."""
        return self.coating / self.volume / self.rho_w / self.gsa


@dataclass(frozen=True)
class Case:
    """One run: filled at ``T0`` with ``dose`` (NH3/NO in the feed), then heated to ``T_end`` at ``rate``.

    ``start`` "steady" is the steady state of the feed; "even", "inlet" and "outlet" put ``store`` mol/m3 of
    ammonia evenly, at the inlet end or at the outlet end, in equilibrium with gas. ``heating`` "even" heats
    the whole catalyst alike, "wave" ramps the inlet gas, "jump" sets the inlet gas to ``T_end`` at once.
    """

    dose: float = 1.0
    rate: float = 1.0         # K/s
    no: float = 400.0         # ppm
    T0: float = 200.0         # degrees C
    T_end: float = 400.0      # degrees C
    flow: float = 1.0         # multiplies Monolith.flow
    start: str = "steady"
    store: float = 0.0
    heating: str = "even"
    dosing_on: bool = False
    kin: Kinetics = Kinetics()
    bed: Monolith = Monolith()

    @property
    def G(self):
        """Gas flow, mol/(m3 monolith s)."""
        return self.bed.flow * self.flow

    @property
    def feed(self):
        """Feed while the catalyst is filled, ppm."""
        return np.array([self.dose * self.no, self.no, 0.0])


def _stack(objs, cls):
    """Fields of a list of dataclasses as arrays of shape (case, 1, 1)."""
    return SimpleNamespace(**{f.name: np.array([getattr(o, f.name) for o in objs], float)[:, None, None]
                              for f in fields(cls)})


# --------------------------------------------------------------------------- rates
def rate_constants(k, T):
    """Site density times rate constant of Table 1 at ``T`` (K), O2 included."""
    def arr(A, E):
        return A * np.exp(-E / (R * T))
    ox, scr = k.y_o2**k.n_ox, k.y_o2**k.n_scr * k.no_scale
    return SimpleNamespace(
        f1=k.psi1 * k.A1f, b1=k.psi1 * arr(k.A1b, k.E1b), a1=k.alpha * k.E1b / (R * T),
        f2=k.psi2 * k.A2f, b2=k.psi2 * arr(k.A2b, k.E2b),
        f3=k.psi3 * k.A3f, b3=k.psi3 * arr(k.A3b, k.E3b),
        k4=k.psi1 * arr(k.A4, k.E4) * ox, k5=k.psi2 * arr(k.A5, k.E5) * ox,
        k6=k.psi1 * arr(k.A6, k.E6) * scr, k7=k.psi2 * arr(k.A7, k.E7) * scr,
        f8=k.psi2 * arr(k.A8f, k.E8f), b8=k.psi2 * arr(k.A8b, k.E8b),
        k9=k.psi2 * arr(k.A9, k.E9) * k.y_o2, k10=k.psi2 * arr(k.A10, k.E10) * k.y_o2)


def reaction_rates(u, c):
    """Rates r1 to r10 of Table 1, mol/(m3 monolith s); ``u`` (..., 7), ``c`` from `rate_constants`."""
    y_nh3, y_no = u[..., NH3] * 1e-6, u[..., NO] * 1e-6
    t1, t2, t3, tx = u[..., TH1], u[..., TH2], u[..., TH3], u[..., THX]
    return (c.f1 * y_nh3 * (1 - t1) - c.b1 * np.exp(c.a1 * t1) * t1,   # NH3 + S1 <=> S1-NH3
            c.f2 * y_nh3 * (1 - t2 - tx) - c.b2 * t2,                  # NH3 + S2 <=> S2-NH3
            c.f3 * y_nh3 * (1 - t3) - c.b3 * t3,                       # NH3 + S3 <=> S3-NH3
            c.k4 * t1,                                                 # 2 S1-NH3 + 1.5 O2 -> N2
            c.k5 * t2,                                                 # 2 S2-NH3 + 1.5 O2 -> N2
            c.k6 * y_no * t1,                                          # 4 S1-NH3 + 4 NO + O2 -> 4 N2
            c.k7 * y_no * t2,                                          # 4 S2-NH3 + 4 NO + O2 -> 4 N2
            c.f8 * y_no * t2 - c.b8 * tx,                              # S2-NH3 + NO <=> S2-NH3-NO
            c.k9 * tx,                                                 # 2 S2-NH3-NO + O2 -> N2O + N2
            c.k10 * y_no * t2)                                         # 2 S2-NH3 + 2 NO + O2 -> N2O + N2


def production(u, c):
    """Net production of the seven fields, mol/(m3 monolith s), from the stoichiometry of Table 1."""
    r1, r2, r3, r4, r5, r6, r7, r8, r9, r10 = reaction_rates(u, c)
    g = np.empty(np.broadcast_shapes(u.shape, r1.shape + (1,)))
    g[..., NH3] = -r1 - r2 - r3
    g[..., NO] = -4 * r6 - 4 * r7 - r8 - 2 * r10
    g[..., N2O] = r9 + r10
    g[..., TH1] = r1 - 2 * r4 - 4 * r6
    g[..., TH2] = r2 - 2 * r5 - 4 * r7 - r8 - 2 * r10
    g[..., TH3] = r3
    g[..., THX] = r8 - 2 * r9
    return g


# --------------------------------------------------------------------------- equilibrium of the store
def isotherm(T, kin=Kinetics(), n=3000):
    """Ammonia held at equilibrium, mol/m3, and the mole fraction it belongs to, at ``T`` (K).

    Parametrised by the coverage of S1, so that no equation is solved.
    """
    t = np.r_[np.geomspace(1e-10, 1e-2, n // 5, endpoint=False), np.linspace(1e-2, 1 - 1e-7, n)]
    c = rate_constants(kin, T)
    y = c.b1 * np.exp(c.a1 * t) * t / (c.f1 * (1 - t))
    return y, kin.psi1 * t + kin.psi2 * y / (y + c.b2 / c.f2) + kin.psi3 * y / (y + c.b3 / c.f3)


def equilibrium_coverages(T, kin=Kinetics(), y=None, store=None):
    """Coverages of S1, S2, S3 at ``T`` (K) in equilibrium with ``y``, or with the gas that keeps ``store``."""
    c = rate_constants(kin, T)

    def theta1(y):
        return _one_root(lambda t: c.f1 * y * (1 - t) - c.b1 * np.exp(c.a1 * t) * t, 0.0, 1.0)

    def cover(y):
        return np.array([theta1(y), y / (y + c.b2 / c.f2), y / (y + c.b3 / c.f3)])
    psi = np.array([kin.psi1, kin.psi2, kin.psi3])
    if y is None:
        y = np.exp(_one_root(lambda q: psi @ cover(np.exp(q)) - store, np.log(1e-14), 0.0))
    return cover(y), y


def _one_root(f, lo, hi, n=60):
    """The single root of ``f`` in [lo, hi]; raises when the number of roots is not one."""
    r = find_roots(f, lo, hi, n_scan=n)["roots"]
    if len(r) != 1:
        raise ValueError(f"{len(r)} roots in [{lo:g}, {hi:g}], expected one")
    return float(r[0])


# --------------------------------------------------------------------------- the channel
class Channel:
    """Channel gas and washcoat of several cases that march together.

    Unknowns ``u[case, z, node, field]``: node 0 is the channel gas, nodes 1 to ``nl`` are the washcoat
    layers from the gas inwards; fields are y_NH3, y_NO, y_N2O (ppm) and the four coverages. The
    channel gas has no coverages; their rows there are kept at zero by a unit capacity.
    """

    GAMMA = 1 - 2**-0.5   # of SDIRK2

    def __init__(self, cases, nz, nl, tol=1e-7, maxfev=40):
        self.cases, self.nz, self.nl, self.tol, self.maxfev = list(cases), nz, nl, tol, maxfev
        nc = len(self.cases)
        self.shape = (nc, nz, 1 + nl, 7)
        self.kin = _stack([c.kin for c in self.cases], Kinetics)
        self.bed = _stack([c.bed for c in self.cases], Monolith)
        self.gsa = np.array([c.bed.gsa for c in self.cases])[:, None]
        self.delta = np.array([c.bed.delta for c in self.cases])[:, None]
        self.G = np.array([c.G for c in self.cases])
        self.psi = np.stack([np.array([c.kin.psi1, c.kin.psi2, c.kin.psi3])[list(SITE_OF)] for c in self.cases])
        z_f = np.linspace(0, 1, nz + 1)            # z / length
        n_f = np.arange(nl + 2) - 0.5              # node coordinate, one unit per node (Cartesian, nu = 0)
        # Only the channel gas flows; the flux is in mol/(m3 monolith s) per ppm.
        v = np.zeros((nc, nz + 1, 1 + nl, 7))
        v[:, :, 0, :3] = self.G[:, None, None] * 1e-6
        # inlet: y = feed; outlet: the gas of the last cell leaves (convection only)
        flux, flux_bc, _ = construct_convflux_upwind(
            self.shape, z_f, bc=({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True}), v=v, axis=1,
            shapes_d=((nc, 1, 1 + nl, 7), None))
        div_z = construct_div(self.shape, z_f, axis=1)
        self.conv, self.conv_bc = div_z @ flux, div_z @ flux_bc
        # y[j+1] - y[j] between neighbouring nodes; the outer faces carry nothing
        self.grad = construct_grad_int(self.shape, n_f, axis=2)
        self.div = construct_div(self.shape, n_f, axis=2)
        self.numjac = NumJac(self.shape)
        n = nc * nz * (1 + nl)
        self.scale = np.tile([100.0] * 3 + [1.0] * 4, n)     # ppm and coverages
        # The bounds keep Newton on the physical branch. Implicit Euler steps stay inside [0, 1]; a stage value
        # of SDIRK2 can overshoot a coverage of 1 a little, or undershoot 0 where a sharp front empties a cell.
        def bounds(gas, low, high):
            return np.tile([gas] * 3 + [low] * 4, n), np.tile([np.inf] * 3 + [high] * 4, n)
        self.bounds, self.bounds_march = bounds(-1e-3, -1e-9, 1 + 1e-9), bounds(-1.0, -5e-3, 1.02)

    def transport(self, T):
        """Capacities and film and pore conductances at ``T`` (case, z), K."""
        b, nl = self.bed, self.nl
        c = P_ATM / (R * T)
        km = b.sherwood[..., 0] * b.d_gas[..., 0] * (T / 298.15)**1.75 / b.d_h[..., 0]
        d, de = self.delta / nl, b.d_eff[..., 0]
        K = np.zeros((*self.shape[:2], nl + 2, 7))
        K[:, :, 1, :3] = (self.gsa * c / (1 / km + b.half_cell[..., 0] * d / de) * 1e-6)[..., None]
        K[:, :, 2:nl + 1, :3] = (self.gsa * c * de / d * 1e-6)[..., None, None]
        C = np.ones(self.shape)
        C[:, :, 0, :3] = (b.eps[..., 0] * c * 1e-6)[..., None]
        C[:, :, 1:, :3] = (b.eps_w[..., 0] * self.gsa * d * c * 1e-6)[..., None, None]
        C[:, :, 1:, 3:] = self.psi[:, None, None, :] / nl
        return C, K

    def _source(self, u, c):
        g = np.zeros_like(u)
        g[:, :, 1:] = production(u[:, :, 1:], c) / self.nl
        return g

    def system(self, x_old, h, T, feed):
        """Residual and Jacobian of C (x - x_old) / h = transport + production as one function of x.

        ``h`` (case,) s, ``T`` (case, z) K, ``feed`` (case, 3) ppm. Transport is linear, with an exact
        matrix; the pointwise production is differentiated by NumJac.
        """
        C, K = self.transport(T)
        C = (C / h[:, None, None, None]).ravel()
        A = self.conv - self.div @ (diags_array(K.ravel(), format="csc") @ self.grad)
        d = np.zeros((self.shape[0], 1, self.shape[2], 7))
        d[:, 0, 0, :3] = feed
        lin, inlet = A + diags_array(C, format="csc"), -(self.conv_bc @ d.ravel())
        c = rate_constants(self.kin, T[:, :, None])

        def residual(x):
            g, jac = self.numjac(lambda u: self._source(u, c), x.reshape(self.shape))
            return C * (x - x_old) + A @ x - inlet - g.ravel(), lin - jac
        return residual

    def stage(self, x0, x_old, h, T, feed, bounds=None, x_start=None):
        """Solve `system` from the extrapolation ``x0``; where that fails, from ``x_start``."""
        residual = self.system(x_old, h, T, feed)
        for guess in (x0, x_start):
            r = newton(residual, guess, maxfev=self.maxfev, tol=self.tol, bounds=bounds or self.bounds,
                       scale=self.scale, lin_solver_kwargs=LU)
            if r.success or x_start is None or self.maxfev == 1:
                break
        if not r.success and self.maxfev > 1:   # maxfev = 1 is a break row: one Newton step per stage
            raise RuntimeError(f"newton: {r.message}")
        return r.x

    def _T(self, T):
        T = np.asarray(T, float)
        return np.repeat(T[:, None], self.nz, 1) if T.ndim == 1 else T

    def steady(self, T, feed, x0=None):
        """Steady state by implicit steps that grow to 1e7 s, from an empty catalyst or from ``x0``."""
        T, nc = self._T(T), self.shape[0]
        if x0 is None:
            x = np.zeros(int(np.prod(self.shape)))
            steps = np.r_[np.geomspace(1e-2, 300, 40), np.full(20, 300.0), np.geomspace(500, 1e7, 10)]
        else:
            x, steps = x0, np.r_[np.geomspace(1.0, 1e7, 12)]
        for h in steps:
            x = self.stage(x, x, np.full(nc, h), T, feed)
        return x

    def settle(self, T, feed):
        """The placed stores of the cases after 0.05 s of implicit steps, in which the gas adjusts to them."""
        x = np.array([self.placed_store(c) for c in self.cases]).ravel()
        for h in np.geomspace(1e-4, 2e-2, 10):
            x = self.stage(x, x, np.full(self.shape[0], h), self._T(T), feed)
        return x

    def _sdirk(self, x, t0, h, T_of_t, feed, guess):
        """One SDIRK2 step: the parts (weight, state, change of state, T) of its two stages; the last state is the result."""
        g, box = self.GAMMA, self.bounds_march
        Ta, Tb = self._T(T_of_t(t0 + g * h)), self._T(T_of_t(t0 + h))
        a = self.stage(np.clip(guess, *box), x, g * h, Ta, feed, box, x)
        base = x + (1 - g) / g * (a - x)
        b = self.stage(np.clip(x + (a - x) / g, *box), base, g * h, Tb, feed, box, a)
        return [(1 - g, a, (a - x) / g, Ta), (g, b, (b - base) / g, Tb)]

    def _euler(self, x, t0, h, T_of_t, feed, n):
        """``n`` implicit Euler steps over ``h``, in the form of `_sdirk`."""
        parts = []
        for k in range(1, n + 1):
            T = self._T(T_of_t(t0 + k * h / n))
            a = self.stage(x, x, h / n, T, feed, self.bounds_march)
            parts.append((1 / n, a, n * (a - x), T))
            x = a
        return parts

    def march(self, x, T_of_t, feed_of_t, grid, euler_until=0.0):
        """SDIRK2 over ``grid`` (time, case), s, after implicit Euler up to the time ``euler_until`` (s).

        Implicit Euler keeps the coverages between 0 and 1 where a sharp front moves. A step that SDIRK2
        cannot make within the bounds is made with four Euler steps; ``n_replaced`` counts them. The feed is
        constant within a step. Returns the gas leaving (time, case, 3), the store (time, case), the ammonia
        oxidised (case,), the last state, and per case what NH3 minus NO leaves of the balance, integrated
        with the weights of the scheme (mol/m3, zero but for the Newton tolerance).
        """
        start, dx, h_old = x, 0.0, np.full(self.shape[0], np.inf)
        out, store, self.n_replaced = [self.outlet(x)], [self.store(x)], 0
        ox, gap = np.zeros(self.shape[0]), np.zeros(self.shape[0])
        for t0, t1 in zip(grid[:-1], grid[1:]):
            h, feed = t1 - t0, feed_of_t((t0 + t1) / 2)
            if t1.max() <= euler_until:
                parts = self._euler(x, t0, h, T_of_t, feed, 1)
            else:
                try:
                    parts = self._sdirk(x, t0, h, T_of_t, feed, x + self._per_case(self.GAMMA * h / h_old) * dx)
                except RuntimeError:
                    parts = self._euler(x, t0, h, T_of_t, feed, 4)
                    self.n_replaced += 1
            dx, h_old, x = parts[-1][1] - x, h, parts[-1][1]
            for w, s, ds, T in parts:
                burnt, net = self.oxidation(s, T), feed - self.outlet(s)
                ox += w * h * burnt
                gap += w * (h * ((net[:, NH3] - net[:, NO]) * self.G * 1e-6 - burnt) - self.holdup(ds, T))
            out.append(self.outlet(x))
            store.append(self.store(x))
        held = (x - start).reshape(self.shape)[:, :, 1:, THX].mean((1, 2)) * self.psi[:, 3]
        return np.array(out), np.array(store), ox, x, gap - (store[-1] - store[0] - held)

    def _per_case(self, q):
        """A number per case, repeated for all unknowns of the case."""
        return np.repeat(q, int(np.prod(self.shape[1:])))

    def outlet(self, x):
        """Gas leaving, ppm: with the outflow condition the outlet face carries the value of the last cell."""
        return x.reshape(self.shape)[:, -1, 0, :3].copy()

    def store(self, x):
        """Ammonia on the catalyst, mol/(m3 monolith)."""
        return (x.reshape(self.shape)[:, :, 1:, 3:] * self.psi[:, None, None, :]).sum(-1).mean((1, 2))

    def holdup(self, x, T):
        """NH3 minus NO in the gas of channel and washcoat for a state (or change of state) ``x``, mol/m3."""
        C, _ = self.transport(T)
        q = (C * x.reshape(self.shape)).sum(2).mean(1)
        return q[:, NH3] - q[:, NO]

    def oxidation(self, x, T):
        """Rate at which stored ammonia is oxidised (r4, r5), mol NH3/(m3 monolith s)."""
        r = reaction_rates(x.reshape(self.shape)[:, :, 1:], rate_constants(self.kin, T[:, :, None]))
        return (2 * r[3] + 2 * r[4]).mean((1, 2))

    def placed_store(self, case):
        """State of one case with its store put evenly, at the inlet end or at the outlet end."""
        u = np.zeros(self.shape[1:])
        T = case.T0 + C_TO_K
        if case.start == "even":
            part = [equilibrium_coverages(T, case.kin, store=case.store)] * self.nz
        else:
            full = equilibrium_coverages(T, case.kin, y=case.no * 1e-6)
            psi = np.array([case.kin.psi1, case.kin.psi2, case.kin.psi3])
            level = np.clip(case.store / (psi @ full[0]) * self.nz - np.arange(self.nz), 0, 1)
            part = [full if f == 1 else (np.zeros(3), 0.0) if f == 0 else
                    equilibrium_coverages(T, case.kin, store=f * (psi @ full[0])) for f in level]
            if case.start == "outlet":
                part = part[::-1]
        for j, (th, y) in enumerate(part):
            u[j, :, NH3] = y * 1e6
            u[j, 1:, TH1:TH3 + 1] = th
        return u


# --------------------------------------------------------------------------- heating
def heat_wave(case, nz, dt=0.5, t_end=1500.0):
    """Temperature of the catalyst when only the inlet gas is heated: function of time giving (z,) in K.

    Gas: G cp dTg/dz = -h_v (Tg - Ts), solved exactly in each of ``10 nz`` cells with constant Ts; solid:
    c_solid dTs/dt = h_v (Tg - Ts) averaged over the cell, solved exactly in time for an inlet temperature
    that is linear within a step. No axial conduction, no heat of reaction or desorption.
    """
    b, n = case.bed, 10 * nz
    cap = case.G * b.cp_gas
    e = np.exp(-b.h_v / (cap * n))
    # gas entering cell i = e^i T_in + (1 - e) sum_(j<i) e^(i-1-j) Ts_j
    L = np.tril(toeplitz((1 - e) * e**np.arange(-1.0, n - 1)), -1) - np.eye(n)
    rate = cap * n * (1 - e) / b.c_solid
    M = np.zeros((n + 2, n + 2))
    M[:n, :n], M[:n, n], M[n, n + 1] = rate * L, rate * e**np.arange(n), 1.0
    M = expm(M * dt)
    t = np.arange(0, t_end + dt / 2, dt)
    dT = case.T_end - case.T0
    T_in = np.minimum(case.rate * t, dT) if case.heating == "wave" else np.full(t.size, dT)
    s, out = np.zeros(n), np.zeros((t.size, nz))
    for k in range(t.size - 1):
        s = (M @ np.r_[s, T_in[k], (T_in[k + 1] - T_in[k]) / dt])[:n]
        out[k + 1] = s.reshape(nz, -1).mean(1)

    def T(time):
        k = min(int(time / dt), t.size - 2)
        w = min(time / dt - k, 1.0)
        return C_TO_K + case.T0 + (1 - w) * out[k] + w * out[k + 1]
    return T


# --------------------------------------------------------------------------- the ramp
def ramp_grid(duration, n_ramp=80, n_hold=60, hold=900.0):
    """Times (time, case): ``n_ramp`` equal steps over the ramp, ``n_hold`` growing steps (last/first 40) after it."""
    tail = np.cumsum(np.geomspace(1, 40, n_hold))
    return np.r_[np.linspace(0, 1, n_ramp + 1)[:, None] * duration, duration + tail[:, None] / tail[-1] * hold]


def ramp(cases, nz=24, nl=2, n_ramp=80, n_hold=60, hold=900.0, tol=1e-7, maxfev=40, euler=False):
    """Fill the catalyst at ``T0``, stop the dosing at t = 0, heat, and split the stored ammonia.

    Returns one namespace per case with, in mol/(m3 monolith), ``store`` (at the start), ``used`` (NO
    reduced), ``slip`` (NH3 leaving), ``oxidised`` and ``left``; ``conversion`` of NO at steady dosing;
    ``peak`` (ppm, largest NH3 over the step values); the step values ``t`` (s), ``nh3``, ``no`` (ppm); and ``gap``, what the
    balance of NH3 minus NO leaves with the weights of the time scheme; ``replaced`` counts the time steps
    of the group made with Euler steps (`Channel.march`). ``euler`` marches with implicit
    Euler, which keeps coverages positive behind a sharp front (used for the limit of fast rates).
    """
    cases = list(cases)
    # the filling depends on neither the ramp nor the heating: each start is solved once
    key = [replace(c, rate=1.0, T_end=400.0, heating="even", dosing_on=False) for c in cases]
    states = {}
    for steady in (True, False):
        fills = list(dict.fromkeys(k for k in key if (k.start == "steady") == steady))
        if fills:
            ch = Channel(fills, nz, nl)
            T, feed = [c.T0 + C_TO_K for c in fills], np.array([c.feed for c in fills])
            x = ch.steady(T, feed) if steady else ch.settle(T, feed * [0, 1, 1])
            states.update(zip(fills, x.reshape(ch.shape)))
    ch = Channel(cases, nz, nl, tol, maxfev)
    x = np.array([states[k] for k in key]).ravel()
    T0 = np.array([c.T0 for c in cases]) + C_TO_K
    dT = np.array([c.T_end for c in cases]) + C_TO_K - T0
    rate = np.array([c.rate for c in cases])
    duration = dT / rate
    waves = {i: heat_wave(c, nz, t_end=duration[i] + hold + 1) for i, c in enumerate(cases) if c.heating != "even"}

    def T(t):
        q = np.repeat((T0 + np.minimum(rate * t, dT))[:, None], nz, 1)
        for i, f in waves.items():
            q[i] = f(t[i])
        return q
    feed = np.array([c.feed for c in cases])
    feed[:, NH3] *= [c.dosing_on for c in cases]
    grid = ramp_grid(duration, n_ramp, n_hold, hold)
    if any(c.start != "steady" for c in cases):   # a placed store has a sharp edge: split the first step
        grid = np.r_[grid[:1], np.geomspace(1e-3, 1, 14)[:-1, None] * grid[1:2], grid[1:]]
    out, store, ox, _, gap = ch.march(x, T, lambda t: feed, grid, np.inf if euler else 0.0)
    res = []
    for i, c in enumerate(cases):
        t, y = grid[:, i], out[:, i]
        res.append(SimpleNamespace(
            case=c, t=t, nh3=y[:, NH3], no=y[:, NO], n2o=y[:, N2O], store=store[0, i], left=store[-1, i],
            used=c.G * 1e-6 * np.trapezoid(c.no - y[:, NO], t), slip=c.G * 1e-6 * np.trapezoid(y[:, NH3], t),
            n2o_out=c.G * 1e-6 * np.trapezoid(y[:, N2O], t),
            replaced=ch.n_replaced, oxidised=ox[i], conversion=1 - y[0, NO] / c.no, peak=y[:, NH3].max(), gap=gap[i]))
    return res


def breakthrough(r):
    """Time (s) at which the NO leaving passes half of the NO in the feed: one root of a spline through the steps."""
    f = CubicSpline(r.t, r.no / r.case.no - 0.5)
    return _one_root(lambda t: float(f(t)), 0.0, float(r.t[-1]), n=400)


def richardson(*levels):
    """Limit of a first-order quantity from two or three grids, each with twice the cells of the one before."""
    if len(levels) == 2:
        return 2 * levels[1] - levels[0]
    a, b, c = levels
    return (8 * c - 6 * b + a) / 3      # also removes the second-order term


# --------------------------------------------------------------------------- the paper's own runs
REFITTED = Kinetics(E1b=150.756e3, alpha=0.1562, psi1=92.34, psi2=9.653, psi3=83.07, A4=0.4241 * 8.61e3,
                    E6=75.380e3, A6=5.818 * 4.83e8, A3f=14.198, A3b=10.39, E3b=24.587e3)
"""Eleven constants refitted by the makers of this page (outside the notebook) to the measured lines of Fig. 11."""


def plateaus(variants, T, feed, x0=None, nz=20, nl=5):
    """Steady gas leaving, ppm, of each (Kinetics, Monolith) at each ``T`` (degrees C); the paper's grid is 20 x 5.

    ``x0`` is the state of an earlier call with one variant, from which the steps to the steady state start.
    Returns an array (variant, T, 3) and the state.
    """
    cases = [Case(kin=k, bed=b, T0=t) for k, b in variants for t in T]
    ch = Channel(cases, nz, nl)
    x0 = None if x0 is None else np.tile(x0, len(variants))
    x = ch.steady([c.T0 + C_TO_K for c in cases], np.tile(np.asarray(feed, float), (len(cases), 1)), x0)
    return ch.outlet(x).reshape(len(variants), len(T), 3), x


def step_programme(T_plateau, t_mid, K_per_min=20.0):
    """Temperature of the stepwise run, K, as a function of time in s: plateaus with rises centred at ``t_mid`` (min)."""
    T_plateau = np.asarray(T_plateau, float)
    half = np.diff(T_plateau) / K_per_min / 2
    knots = np.ravel(np.column_stack([t_mid - half, t_mid + half]))
    levels = np.r_[T_plateau[0], np.repeat(T_plateau[1:-1], 2), T_plateau[-1]]
    return lambda t: np.interp(np.asarray(t) / 60, knots, levels) + C_TO_K, knots


def step_run(variants, T_plateau, t_mid, t_end, nz=20, nl=5, n_rise=14, n_hold=26, n_first=50):
    """The SCR run of Fig. 11 from an empty catalyst: 400 ppm NH3 and NO, stepwise heating, up to ``t_end`` (min).

    Returns the time in min, and per (Kinetics, Monolith) the gas leaving (time, 3), ppm, and the store.
    """
    T, knots = step_programme(T_plateau, t_mid)
    up, down = knots[::2], knots[1::2]
    keep = up < t_end
    up, down, nxt = up[keep], down[keep], np.r_[up[1:], np.inf][keep]
    grid = [np.r_[0, np.geomspace(0.02, up[0], n_first)]]
    for a, b, c in zip(up, down, np.minimum(nxt, t_end)):
        grid += [np.linspace(a, b, n_rise + 1)[1:], b + (c - b) * np.geomspace(5e-3, 1, n_hold)]
    grid = np.concatenate(grid)
    cases = [Case(kin=k, bed=b) for k, b in variants]
    ch = Channel(cases, nz, nl)
    feed = np.tile([400.0, 400.0, 0.0], (len(cases), 1))
    out, store, *_ = ch.march(np.zeros(int(np.prod(ch.shape))), lambda t: T(t), lambda t: feed,
                              np.repeat(grid[:, None] * 60, len(cases), 1), euler_until=up[0] * 60)
    return grid, out.swapaxes(0, 1), store.T


def store_and_heat(runs, nz=20, nl=5, t_fill=90.0, t_ramp=166.5, t_end=221.0):
    """The storage runs of Fig. 6 for a list of (Kinetics, T0 in degrees C): 400 ppm NH3 without O2 for 90 min,
    none until ``t_ramp`` (min), then 10 K/min to 600 degrees C. Returns the time (min) and NH3 leaving (run, time), ppm."""
    t = np.r_[0, np.geomspace(0.05, 3, 12), np.arange(3.5, 30, 0.5), np.linspace(32, t_fill, 20),
              t_fill + np.geomspace(0.05, 20, 25), np.linspace(114, t_ramp, 12), np.arange(t_ramp + 0.5, t_end + 0.1, 0.5)]
    cases = [Case(kin=replace(k, y_o2=0.0), T0=T0) for k, T0 in runs]
    ch = Channel(cases, nz, nl)
    T0 = np.array([c.T0 for c in cases])
    on, off = np.tile([400.0, 0, 0], (len(cases), 1)), np.zeros((len(cases), 3))
    out, *_ = ch.march(np.zeros(int(np.prod(ch.shape))),
                       lambda s: C_TO_K + T0 + np.clip((s / 60 - t_ramp) * 10, 0, 600 - T0),
                       lambda s: on if s[0] < t_fill * 60 else off, np.repeat(t[:, None] * 60, len(cases), 1), euler_until=t_fill * 60 + 0.1)
    return t, out[:, :, NH3].T


def half_release(t, y, T0, t_ramp=166.5, window=(170.0, 220.0)):
    """Temperature (degrees C) at which half of the NH3 that leaves within ``window`` (min) has left."""
    g = np.linspace(*window, 1001)
    q = np.interp(g, t, y)
    c = np.r_[0, np.cumsum((q[1:] + q[:-1]) / 2)]
    half = float(np.interp(c[-1] / 2, c, g))     # c rises, so there is one crossing
    return T0 + min(max((half - t_ramp) * 10, 0), 600 - T0)


# --------------------------------------------------------------------------- fast rates: the front
def front_theory(no=400.0, rate=1.0, T0=200.0, T_end=400.0, store=None, kin=Kinetics(), bed=Monolith(),
                 flow=1.0, n_t=400, n_s=2000):
    """Used ammonia, critical store and sweep time when all rates are fast (no film, no pore resistance).

    With fast rates NH3 and NO do not coexist. For every store value S <= ``store``,
    ``G y_NO t = max over S of [S - G int_0^t y_eq(S, T) dt']`` at the time ``t`` at which the catalyst is
    empty; the S of the maximum is the critical store, above which ``store`` drops out. ``store=None``
    means a large store. Returns ``used``, ``critical`` (mol/m3) and ``time`` (s).
    """
    G, y_no = bed.flow * flow, no * 1e-6
    top = 0.995 * (kin.psi1 + kin.psi2 + kin.psi3) if store is None else store
    S = np.linspace(top / n_s, top, n_s)

    def y_eq(T):
        y, s = isotherm(T + C_TO_K, kin)
        return np.interp(S, s, y)
    duration = (T_end - T0) / rate
    t = np.linspace(0, min(duration, top / (G * y_no)), n_t + 1)    # the used amount cannot exceed ``top``
    I, y_old = np.zeros(n_s), y_eq(T0)
    f_old, hit = S.max(), None
    for k in range(1, n_t + 1):
        y = y_eq(T0 + rate * t[k])
        I_new = I + (y + y_old) / 2 * (t[k] - t[k - 1])
        f = (S - G * I_new).max() - G * y_no * t[k]
        if f <= 0:
            w = f_old / (f_old - f)
            I, hit = I + w * (I_new - I), t[k - 1] + w * (t[k] - t[k - 1])
            break
        I, y_old, f_old = I_new, y, f
    if hit is None:      # emptied after the ramp, at T_end: the integral grows linearly
        hit = duration + _one_root(lambda q: (S - G * (I + y_old * q)).max() - G * y_no * (duration + q),
                                   0.0, top / (G * y_no))
        I = I + y_old * (hit - duration)
    m = S - G * I
    return SimpleNamespace(used=G * y_no * hit, critical=S[m.argmax()], time=hit)


def langmuir_front(no, T, kin, psi=None):
    """Closed form of `front_theory` at constant ``T`` (K) for one Langmuir site: Q theta^2, theta = r/(1 + r)."""
    c = rate_constants(kin, T)
    r = np.sqrt(c.f1 / c.b1 * no * 1e-6)
    return (kin.psi1 if psi is None else psi) * (r / (1 + r))**2


# --------------------------------------------------------------------------- functions to reuse
T_RANGE = (100.0, 600.0)      # degrees C, the SCR run of the paper (p. 222)
RATE_RANGE = (0.02, 100.0)    # K/s, heating rates at which `split_store` was run and converged


def _check_inputs(no, dose, rate, T0, T_end, bed, flow):
    """Stop on an input on the wrong side; warn where the paper has no run."""
    if not dose > 0:
        raise ValueError(f"dose = {dose:g}: the NH3/NO ratio of the filling must be positive")
    if not (no > 0 and rate > 0 and flow > 0):
        raise ValueError("NO, heating rate and flow must be positive")
    if not T_end > T0:
        raise ValueError(f"T_end = {T_end:g} C is not above T0 = {T0:g} C: nothing is heated")
    if T0 < T_RANGE[0] or T_end > T_RANGE[1]:
        raise ValueError(f"{T0:g} to {T_end:g} C leaves the {T_RANGE[0]:g} to {T_RANGE[1]:g} C of the SCR run of the paper")
    if no != 400.0 or dose != 1.0:
        warnings.warn(f"feed of {no:g} ppm NO and {dose * no:g} ppm NH3: the paper's SCR run has 400 ppm of each "
                      "(1 atm, 8 % O2, 5 % H2O); the rates are extrapolated", stacklevel=3)


def scaled_washcoat(factor, kin=Kinetics(), bed=Monolith()):
    """``kin`` and ``bed`` for a washcoat ``factor`` times as much on the same channels.

    The coating and the three site densities (mol/m3 monolith) scale together; the site densities do not
    follow ``Monolith.coating`` by themselves. Returns the new ``Kinetics`` and ``Monolith``.
    """
    sites = {k: factor * getattr(kin, k) for k in ("psi1", "psi2", "psi3")}
    return replace(kin, **sites), replace(bed, coating=factor * bed.coating)


def split_store(no=400.0, dose=1.0, rate=1.0, T0=200.0, T_end=400.0, bed=Monolith(), kin=Kinetics(), flow=1.0,
                nz=24, nl=2, hold=900.0, washcoat=1.0):
    """What becomes of the ammonia stored at ``T0`` when the dosing stops and the catalyst is heated evenly.

    ``no`` in ppm, ``dose`` NH3 per NO, ``rate`` in K/s, ``T0`` and ``T_end`` in degrees C, ``flow`` as a multiple of the
    flow of ``bed`` (from 0.4; below it 24 cells are too coarse).
    Returns a dictionary: ``store``, ``used``, ``slip``, ``oxidised`` (mol/m3 monolith), ``peak`` (ppm) and
    ``conversion`` (of NO at steady dosing). ``washcoat`` multiplies the coating and the site densities
    together (`scaled_washcoat`). Raises when the run ends before the catalyst is empty, or when the solver
    stops: rates from 0.02 to 100 K/s were run. Warns when time steps had to be made with implicit Euler.
    """
    _check_inputs(no, dose, rate, T0, T_end, bed, flow)
    kin, bed = scaled_washcoat(washcoat, kin, bed)
    if not RATE_RANGE[0] <= rate <= RATE_RANGE[1]:
        warnings.warn(f"rate = {rate:g} K/s is outside the {RATE_RANGE[0]:g} to {RATE_RANGE[1]:g} K/s at which "
                      "the function was run", stacklevel=2)
    try:
        r = ramp([Case(dose, rate, no, T0, T_end, flow, kin=kin, bed=bed)], nz, nl, hold=hold)[0]
    except RuntimeError as err:
        raise ValueError(f"the solver stopped ({':'.join(str(err).split(':')[:2])}); rates from {RATE_RANGE[0]:g} to {RATE_RANGE[1]:g} K/s were run, "
                         "other rates or constants may need more time steps than this function takes") from err
    if r.replaced > 0:
        warnings.warn(f"{r.replaced} time steps were made with implicit Euler: check the result against more cells", stacklevel=2)
    if r.left > 1e-2 * r.store:
        raise ValueError(f"{r.left:.2g} of {r.store:.3g} mol/m3 is still stored at the end: raise hold ({hold:g} s) or T_end")
    return {k: float(getattr(r, k)) for k in ("store", "used", "slip", "oxidised", "peak", "conversion")}


def fast_limit(no=400.0, rate=1.0, T0=200.0, T_end=400.0, store=None, bed=Monolith(), kin=Kinetics(), flow=1.0):
    """`front_theory` with the input checks of `split_store`: ``used`` and ``critical`` store, mol/m3 monolith.

    Left out, ``store`` is taken as larger than the critical one; pass the real store when it is smaller,
    or ``used`` is too high. ``critical`` is that of a store that is not limited. A store above what the
    sites hold raises.
    """
    if store is not None:
        if not store > 0:
            raise ValueError(f"store = {store:g}: must be positive")
        if store > kin.psi1 + kin.psi2 + kin.psi3:
            raise ValueError(f"store = {store:g} mol/m3 is more than the sites hold ({kin.psi1 + kin.psi2 + kin.psi3:.0f})")
    _check_inputs(no, 1.0, rate, T0, T_end, bed, flow)
    f = front_theory(no, rate, T0, T_end, store, kin, bed, flow)
    critical = f.critical if store is None else front_theory(no, rate, T0, T_end, None, kin, bed, flow).critical
    return {"used": float(f.used), "critical": float(critical), "time": float(f.time)}
