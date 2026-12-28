"""Load limits of packed columns after Billet and Schultes (1999), and the film balance behind them.

Three layers:

- :class:`Film`: one laminar film with gas shear on its surface, solved with pymrm operators. Its zero
  surface velocity and its turning point are compared with Eqs. 11, 13, 31 and 36 of the paper.
- :class:`Column`: the printed algebra (Eqs. 6 to 16 and 23 to 44) for one packing and one fluid pair.
- the studies (:data:`STUDIES`, :func:`run`): every number of the page as a function of one
  :class:`Config`, so that a break row is a changed field and nothing else.

SI units; superficial velocities. The film and its conditions are those of
the authors' papers of 1993 and 1995; the step from the flooding conditions to Eqs. 13 and 36 and the solve
are the page's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq, minimize, minimize_scalar, nnls

from pymrm import checks, construct_div, construct_grad, continuation

HOUR = 3600.0
TABLE1_LOADS = (4.88, 144.0)      # Table 1, loading and flooding, m3/(m2 h)
PRESSURE_DROP_TOP = 60.1          # Table 1, pressure drop, largest liquid load, m3/(m2 h)
FLOOD_END = {"a": 3.205, "b": 3.42, "c": 4.06}   # DIGITISED ends of the curves of Fig. 3, Pa^0.5
PLATEAU = 3.00                    # DIGITISED level of panel b below loading, 1/m
LINE_45 = 3.356                   # DIGITISED: F_V of the drawn line of Fig. 4 for 45.3 m3/(m2 h) at 700 Pa/m, Pa^0.5
TAIL_READ = 0.02                  # difference in F_V between two readings of the tail of panel b of Fig. 3, Pa^0.5


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True)
class Fluids:
    """Densities (kg/m3), dynamic viscosities (Pa s) and surface tension (N/m) of a gas-liquid pair."""

    rhoV: float
    etaV: float
    rhoL: float
    etaL: float
    sigL: float = 0.0728
    sigW: float = 0.0728

    @property
    def nuV(self):
        """Kinematic viscosity of the gas, m2/s."""
        return self.etaV / self.rhoV

    @property
    def nuL(self):
        """Kinematic viscosity of the liquid, m2/s."""
        return self.etaL / self.rhoL

    @property
    def root(self):
        """Square root of the density ratio, sqrt(rhoL/rhoV)."""
        return (self.rhoL / self.rhoV) ** 0.5


AIR = {20: (1.188, 1.82e-5), 6: (1.248, 1.75e-5)}        # CHOSEN: 1 bar; degC: (kg/m3, Pa s)
WATER = {20: (998.2, 1.002e-3), 6: (999.9, 1.473e-3)}    # CHOSEN


def air_water(t_gas, t_liquid):
    """Air at 1 bar and water, CHOSEN handbook values at 6 or 20 degC."""
    return Fluids(*AIR[t_gas], *WATER[t_liquid])


def chlorobenzene_ethylbenzene(rhoL=942.0, nuL=0.52e-6, etaV=7.7e-6):
    """Panel a of Fig. 3 at 67 mbar: CHOSEN properties at 55 degC, ideal gas of 109.37 kg/kmol."""
    rhoV = 6700.0 * 0.10937 / (8.314462618 * 328.15)
    return Fluids(rhoV, etaV, rhoL, rhoL * nuL, 0.0265)


@dataclass(frozen=True)
class Packing:
    """One row of Table 2: a (m2/m3), void fraction and the six constants (nan where the print is blank)."""

    name: str
    material: str
    size: str
    table: str
    a: float
    eps: float
    C_S: float
    C_Fl: float
    C_h: float
    C_P0: float
    C_L: float
    C_V: float


def packings(table):
    """Rows of Table 2 (a DataFrame) as :class:`Packing` objects."""
    keys = ("a", "eps", "C_S", "C_Fl", "C_h", "C_P0", "C_L", "C_V")
    return [Packing(r["packing"], r["material"], str(r["size"]), r["table"], *(float(r[k]) for k in keys))
            for _, r in table.iterrows()]


def pick(rows, name, a):
    """The one packing with this name and specific surface area."""
    hit = [p for p in rows if p.name == name and p.a == a]
    if len(hit) != 1:
        raise ValueError(f"{name}, a = {a}: {len(hit)} rows")
    return hit[0]


@dataclass(frozen=True)
class Config:
    """Everything a study depends on; the defaults are the page, a changed field is a break row or a reading."""

    # film
    beta: float = 0.0            # share of the gas pressure gradient that acts on the film weight
    slip: float = 0.0            # slip length at the wall in cells (0: no slip)
    share_load: float = 0.5      # surface shear over film weight at loading (1/2: zero surface velocity)
    share_wall: float = 1.0      # the same at zero wall gradient
    share_wall_dp: float = 0.0   # added to the share 1 - H of the zero-gradient film with beta = 1
    k_top: float = 1.2           # end of the continuation over the flooding load of Eq. 36
    beta_reference: float = 0.0  # beta of the fold the continuation is compared with
    jac_shear: float = 1.0       # weight of d(shear)/dH in the Jacobian
    beta_dropped: float = 1.0    # beta of the film with the gas pressure gradient on it (C6)
    beta_wall: float = 1.0       # beta of the film without wall gradient that is compared with Eq. 36
    psi_powers: tuple = (1.5, 0.3)   # powers of 1 - H and of H in the resistance coefficient of Eq. 29
    nu_top: float = 0.0          # another liquid viscosity in the scan of W, m2/s (0: water)
    # printed algebra
    g: float = 9.81
    n_S: float = -0.326
    n_Fl: float = -0.194
    mu_power: bool = True        # viscosity powers of Eqs. 35 and 40
    C1: float = 13300.0          # Eq. 29
    n13: float = 13.0            # exponent of Eqs. 12 and 14
    c15: float = 10.5            # coefficient of Eq. 15
    q_printed: float = 0.5       # power of the bracket of Eq. 16 in beta_L, as printed
    c_rival: float = 7.0         # rival coefficient of Eq. 15 at the printed power
    six: bool = True             # factor 12^(1/6) of Eq. 6
    load_column: str = "C_Fl"    # column regressed on a
    own_psi: bool = False        # psi_Fl of Eq. 37 in Eq. 28
    # conditions
    aw: Fluids = field(default_factory=lambda: air_water(20, 20))
    fig4: Fluids = field(default_factory=lambda: air_water(6, 6))
    fig4_geometry: tuple = ()    # (a, eps) of the caption instead of Table 2
    d_S: float | None = 0.75     # column diameter of Fig. 4, m (None: no wall factor)
    dp_level: float = 700.0      # Pa/m
    organic: Fluids = field(default_factory=chlorobenzene_ethylbenzene)
    ring_b: float = 117.1        # a of the 50 mm plastic Hiflow row used in panel b
    window: float = 0.97         # largest F_V scored, over the drawn flood end
    ratio_refs: bool = True      # loading and flooding references at the flow ratio L/V of each operating point (False: at its liquid load)
    flood_end: bool = False      # with ratio_refs, panels b and c: h_L,Fl and a_Ph,Fl at the flooding liquid load of each point
    point_refs: bool = False     # panel a: loading and flooding references at the liquid load of each point
    full_room: bool = False      # panel a: (eps - h_L,S)^(1/2) of Eq. 8 varies with the load, not in the lump
    synthetic: bool = False      # Fig. 3 curves replaced by curves computed as printed


C0 = Config()


# ---------------------------------------------------------------- the film
class Film:
    r"""Laminar film of thickness ``h_L/a`` with gas shear on its surface, on ``n`` cells.

    With ``eta = y/s`` from the wall, ``U = u nu_L a^2/(g eps^2)``, ``H = h_L/eps``,
    ``W = nu_L a^2 u_L/(g eps^3)`` and ``k = psi rho_V u_V^2 a/(2 g rho_L eps^3)``::

        U'' = -H^2 [1 - beta k/(1-H)^3],   U(0) = 0,   U'(1) = -k H/(1-H)^2,   H int U d(eta) = W

    Parameters
    ----------
    n : int
        Cells across the film.
    beta : float
        0: gravity and shear only. 1: the gas pressure gradient also acts on the film.
    slip : float
        Slip length at the wall in cells (a defect; 0 is no slip).
    jac_shear : float
        Weight of the derivative of the shear in the Jacobian (a defect; 1 is exact).
    """

    def __init__(self, n, beta=0.0, slip=0.0, jac_shear=1.0):
        self.n, self.beta, self.jac_shear = n, beta, jac_shear
        faces = np.linspace(0.0, 1.0, n + 1)
        # wall:    slip * dU/dn + U = 0 (slip = 0: U = 0, no slip)
        # surface: dU/dn = 1, a unit gradient, multiplied by the shear -k H/(1-H)^2 where it is used
        bc = ({"a": slip / n, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 1})
        self.grad, grad_bc = construct_grad((n, 1), faces, bc=bc, axis=0)
        div = construct_div((n, 1), faces, axis=0, nu=0)      # Cartesian
        self.grad_bc = np.asarray(grad_bc.todense()).ravel()
        self.lap = sp.csc_array(div @ self.grad)
        self.lap_bc = np.asarray(div @ self.grad_bc).ravel()
        lu = sp.linalg.splu(self.lap)
        self.u_weight = lu.solve(-np.ones(n))     # profile of a unit weight without shear
        self.u_shear = lu.solve(-self.lap_bc)     # profile of a unit surface gradient without weight
        self.m_weight, self.m_shear = self.u_weight.mean(), self.u_shear.mean()

    # -- the full system, for newton and continuation
    def residual(self, x, k, W):
        """Residual and sparse Jacobian in ``x = (U, H)`` at gas load ``k`` and liquid load ``W``."""
        U, H = x[:-1], x[-1]
        e = 1.0 - H
        shear, d_shear = -k * H / e**2, -k * (1 / e**2 + 2 * H / e**3)
        weight = H**2 * (1 - self.beta * k / e**3)
        d_weight = 2 * H * (1 - self.beta * k / e**3) - 3 * self.beta * k * H**2 / e**4
        r = np.append(self.lap @ U + self.lap_bc * shear + weight, H * U.mean() - W)
        column = (self.lap_bc * self.jac_shear * d_shear + d_weight)[:, None]
        jac = sp.block_array([[self.lap, sp.csc_array(column)],
                              [sp.csc_array(np.full((1, self.n), H / self.n)), sp.csc_array([[U.mean()]])]],
                             format="csc")
        return r, jac

    # -- at given H the balance is linear in (U, k): two solves of the operator serve every state
    def _gas_mean(self, H):
        """Mean velocity per unit k at holdup H, and its derivative to H."""
        e = 1.0 - H
        s = -self.m_shear * H / e**2 - self.beta * self.m_weight * H**2 / e**3
        ds = (-self.m_shear * (1 / e**2 + 2 * H / e**3)
              - self.beta * self.m_weight * (2 * H / e**3 + 3 * H**2 / e**4))
        return s, ds

    def gas_load(self, H, W):
        """Gas load ``k`` that carries the liquid load ``W`` at holdup ``H``."""
        return (W / H - H**2 * self.m_weight) / self._gas_mean(H)[0]

    def slope(self, H, W):
        """``dk/dH`` at fixed ``W``, by implicit differentiation of the discrete balance."""
        s, ds = self._gas_mean(H)
        k = self.gas_load(H, W)
        mean = H**2 * self.m_weight + k * s
        return -(mean + H * (2 * H * self.m_weight + k * ds)) / (H * s)

    def profile(self, H, k):
        """Velocity profile at holdup ``H`` and gas load ``k``."""
        e = 1.0 - H
        return H**2 * (1 - self.beta * k / e**3) * self.u_weight - k * H / e**2 * self.u_shear

    def fold(self, W, powers=(0.0, 0.0)):
        """Turning point ``(H, k)``: the one root between the film without gas and H = 0.95.

        The root is that of ``d(k/f)/dH`` with ``f = (1 - H)^p H^m`` the part of the resistance coefficient
        that depends on the holdup; ``powers = (p, m)``, and ``(0, 0)`` is ``dk/dH = 0``.
        """
        p, m = powers
        r = checks.find_roots(lambda H: self.slope(H, W) - self.gas_load(H, W) * (m / H - p / (1 - H)), (3 * W) ** (1 / 3) * 1.001, 0.95,
                              n_scan=200, xtol=1e-14)
        if len(r["roots"]) != 1 or r["failed"]:
            raise RuntimeError(f"turning point: {r['message']}")
        H = r["roots"][0]
        return H, self.gas_load(H, W)

    def wall_gradient(self, H, k):
        """Velocity gradient at the wall over its value without gas at the same holdup."""
        shear = -k * H / (1 - H) ** 2
        return float((self.grad @ self.profile(H, k) + self.grad_bc * shear)[0]) / H**2

    def load_at_wall(self, H):
        """Gas load ``k`` at which the velocity gradient at the wall is zero (the gradient is linear in k)."""
        still, unit = self.wall_gradient(H, 0.0), self.wall_gradient(H, eq36(H))
        return eq36(H) * still / (still - unit)

    def at_share(self, H, share):
        """``(W, wall gradient)`` when the surface shear is ``share`` times the full weight of the film."""
        k = share * H * (1 - H) ** 2
        return H * self.profile(H, k).mean(), self.wall_gradient(H, k)


def richardson(v):
    """Second-order extrapolation from the last two entries of ``v`` (grid halved)."""
    return v[-1] + (v[-1] - v[-2]) / 3


def eq13(W):
    """Flooding holdup of Eq. 13, ``W = H^3 (3H - 1)/6`` with 1/3 <= H <= 1 (one root: the left side rises)."""
    return brentq(lambda H: H**3 * (3 * H - 1) / 6 - W, 1 / 3, 1.0, xtol=1e-15)


def eq36(H):
    """Gas load of the unnumbered flooding equation (36), ``k = H (1 - H)^3``."""
    return H * (1 - H) ** 3


def test_load(cfg, rows):
    """Dimensionless liquid load W of the test condition: Raschig Super-Ring 2, 22.6 m3/(m2 h)."""
    p = pick(rows, "Raschig Super-Ring", 97.6)
    return cfg.aw.nuL * p.a**2 * 22.6 / HOUR / cfg.g / p.eps**3


GRIDS = (20, 40, 80, 160)


def folds(W, beta=0.0, slip=0.0, grids=GRIDS):
    """``H``, square root of ``k`` (the gas velocity) and wall gradient at the turning point, one row per grid."""
    out = []
    for n in grids:
        film = Film(n, beta, slip)
        H, k = film.fold(W)
        out.append((H, k**0.5, film.wall_gradient(H, k)))
    return np.array(out)


def study_film(cfg, ctx):
    """C1 to C4: the film against Eqs. 11, 13 and 36, its orders, and the condition named in the text."""
    out = {}
    H5 = 0.05
    coeff = np.array([H5**3 / Film(n, cfg.beta, cfg.slip).at_share(H5, cfg.share_load)[0] for n in GRIDS])
    out["c1_coefficient"] = richardson(coeff)
    out["c1_gap"] = abs(richardson(coeff) / 12 - 1)
    gaps, selfs, exact = [], [], []
    out["folds"] = {}
    for tag, W in ctx.loads.items():
        v = folds(W, cfg.beta, cfg.slip)
        H = eq13(W)
        ref = np.array([H, eq36(H) ** 0.5])
        d, e = np.diff(v[:, :2], axis=0), v[:, :2] - ref
        selfs.append(np.log2(d[:-1] / d[1:]))
        exact.append(np.log2(np.abs(e[:-1] / e[1:])))
        gaps.append(richardson(v)[:2] / ref - 1)
        out["folds"][tag] = dict(W=W, H=ref[0], k=eq36(H), v=v, gap=gaps[-1], limit=richardson(v))
        out[f"c2_psi_H_{tag}"] = richardson(np.array([Film(n, cfg.beta).fold(W, cfg.psi_powers)[0] for n in (80, 160)]))
    out["c2_gap"] = float(np.abs(gaps).max())
    out["c3_order_min"], out["c3_order_max"] = float(np.min(selfs)), float(np.max(selfs))
    out["c3_exact_min"], out["c3_exact_max"] = float(np.min(exact)), float(np.max(exact))
    out.update(_named_condition(cfg))
    film = Film(40, 1.0, jac_shear=cfg.jac_shear)
    x = np.append(film.profile(0.3, 0.05), 0.3)
    out["jacobian_error"] = checks.check_jacobian(lambda z: film.residual(z, 0.05, 1e-3), x)["max_rel_error"]
    return out


def _named_condition(cfg):
    """C4: films with zero velocity gradient at the wall, without and with the gas pressure gradient."""
    Hs = np.linspace(0.02, 0.98, 49)
    f0, f1 = (Film(160, b) for b in (0.0, 1.0))
    flow0 = np.array([f0.at_share(H, cfg.share_wall)[0] for H in Hs])
    dp = np.array([f1.at_share(H, 1 - H + cfg.share_wall_dp * H) for H in Hs])
    velocity = np.array([(Film(160, cfg.beta_wall).load_at_wall(H) / eq36(H)) ** 0.5 - 1 for H in Hs])
    limit = richardson(np.array([Film(n).at_share(0.05, cfg.share_wall)[0] / 0.05**3 for n in (80, 160)]))
    return dict(c4_down=int(np.sum(flow0 > 0)), c4_flow=limit, c4_n=len(Hs),
                c4_down_dp=int(np.sum(dp[:, 0] > 0)), c4_wall_dp=float(np.abs(dp[:, 1]).max()),
                c4_wall_velocity=float(np.abs(velocity).max()))


def study_continuation(cfg, ctx):
    """C5: natural continuation in the gas load stops at the turning point."""
    W = ctx.loads["test"]
    film = Film(40)
    H0 = (3 * W) ** (1 / 3)
    x0 = np.append(film.profile(H0, 0.0), H0)
    r = continuation(lambda x, k: film.residual(x, k, W), x0, np.linspace(0, cfg.k_top * eq36(eq13(W)), 25),
                     max_halvings=12, newton_kwargs=dict(tol=1e-13))
    ref = Film(40, cfg.beta_reference).fold(W)[1]
    return dict(c5_success=bool(r.success), c5_short=1 - (r.last_param / ref) ** 0.5,
                branch=(np.array(r.params), np.array([x[-1] for x in r.xs])))


def study_dropped_term(cfg, ctx):
    """C6: turning-point velocity with over without the gas pressure gradient on the film, over Table 2."""
    nu = cfg.nu_top or cfg.aw.nuL
    group = [p.a**2 / cfg.g / p.eps**3 / HOUR for p in ctx.loaded]
    lo = cfg.aw.nuL * min(group) * TABLE1_LOADS[0]
    hi = nu * max(group) * TABLE1_LOADS[1]
    films = Film(160), Film(160, cfg.beta_dropped)
    Ws = np.geomspace(lo, hi, 13)
    ratio = np.array([(films[1].fold(W)[1] / films[0].fold(W)[1]) ** 0.5 for W in Ws])
    return dict(c6_W=Ws, c6_ratio=ratio, c6_min=ratio.min(), c6_max=ratio.max(),
                c6_spread=ratio.max() / ratio.min() - 1)


# ---------------------------------------------------------------- the printed algebra
class Column:
    """Eqs. 6 to 16 and 23 to 44 for one packing and one fluid pair; ``cfg`` carries the printed exponents."""

    def __init__(self, packing, fluids, cfg=C0, d_S=None):
        self.p, self.f, self.cfg, self.d_S = packing, fluids, cfg, d_S
        self.a, self.eps = packing.a, packing.eps
        self.d_h = 4 * self.eps / self.a                      # Eq. 10
        self.mu = fluids.etaL / fluids.etaV
        self.F = fluids.rhoV**0.5                             # F_V = u_V * F

    # -- resistance: C [FP mu^m]^n = sqrt(g/psi), Eqs. 32, 34, 35 and 37, 39, 40
    def _k(self, FP, upper, table, m, low, high):
        """``C [FP mu^m]^n``; ``low`` is n up to FP = 0.4, ``high`` = (factor on C, its viscosity power, n) above."""
        C, n = table, low
        if FP > 0.4 if upper is None else upper:
            factor, power, n = high
            C *= factor * (self.mu**power if self.cfg.mu_power else 1.0)
        return C * (FP * self.mu**m) ** n

    def k_S(self, FP, upper=None):
        """sqrt(g/psi_S) at flow parameter FP; ``upper`` forces the branch above 0.4 (Eqs. 32, 34, 35)."""
        return self._k(FP, upper, self.p.C_S, 0.4, self.cfg.n_S, (0.695, 0.1588, -0.723))

    def k_Fl(self, FP, upper=None):
        """sqrt(g/psi_Fl) at flow parameter FP; ``upper`` forces the branch above 0.4 (Eqs. 37, 39, 40)."""
        return self._k(FP, upper, self.p.C_Fl, 0.2, self.cfg.n_Fl, (0.6244, 0.1028, -0.708))

    # -- holdup
    def h_S(self, uL):
        """Eq. 11: theoretical holdup up to the loading point."""
        return (12 * self.f.nuL * uL * self.a**2 / self.cfg.g) ** (1 / 3)

    def h_Fl(self, uL):
        """Eq. 13: theoretical holdup at flooding (one root in [eps/3, eps])."""
        w = 6 * self.a**2 * self.eps * self.f.nuL * uL / self.cfg.g
        return brentq(lambda h: h**3 * (3 * h - self.eps) - w, self.eps / 3, self.eps, xtol=1e-15)

    def refs(self, uV, uL):
        """Loading and flooding gas velocity that the operating point (uV, uL) is measured against.

        The paper writes its load limits for a given L/V (Billet and Schultes 1995, p. 373 and the worked example of
        its appendix), so by default they are those at the flow ratio of the point; ``cfg.ratio_refs = False`` takes
        those at the liquid load of the point instead.
        """
        if self.cfg.ratio_refs:
            return self.at_ratio(uL * self.f.root / uV)
        return self.u_S(uL), self.u_Fl(uL)

    def h_L(self, uV, uL):
        """Eq. 12: theoretical holdup at any gas velocity below flooding."""
        h = self.h_S(uL)
        return h + (self.h_Fl(uL) - h) * (uV / self.refs(uV, uL)[1]) ** self.cfg.n13

    # -- load limits
    def _shape_S(self, h):
        return (self.eps - h) * (h / self.a) ** 0.5 * self.f.root

    def _shape_Fl(self, h):
        return 2**0.5 * (self.eps - h) ** 1.5 / self.eps**0.5 * (h / self.a) ** 0.5 * self.f.root

    def _velocity(self, k, shape, uL):
        """Root of ln u = ln(k(FP) shape), FP = uL root/u; the left side minus the right rises with u."""
        def gap(x):
            return x - np.log(k(uL * self.f.root / np.exp(x)) * shape)
        return float(np.exp(brentq(gap, -14.0, 7.0, xtol=1e-14)))

    def u_S(self, uL):
        """Eq. 31: gas velocity at the loading point for a given liquid load."""
        return self._velocity(self.k_S, self._shape_S(self.h_S(uL)), uL)

    def u_Fl(self, uL):
        """Eq. 36: gas velocity at the flooding point for a given liquid load."""
        return self._velocity(self.k_Fl, self._shape_Fl(self.h_Fl(uL)), uL)

    def at_ratio(self, FP):
        """Loading and flooding gas velocity at one mass flow ratio, as flow parameter (Eqs. 33 and 38)."""
        w = self.f.nuL * self.a**2 / self.cfg.g * FP / self.f.root
        kS, kF, e = self.k_S(FP), self.k_Fl(FP), self.eps
        hS = brentq(lambda h: h**3 - 12 * w * kS * self._shape_S(h), 1e-9, e, xtol=1e-15)
        hF = brentq(lambda h: h**3 * (3 * h - e) - 6 * e * w * kF * self._shape_Fl(h), e / 3, e, xtol=1e-15)
        return kS * self._shape_S(hS), kF * self._shape_Fl(hF)

    # -- pressure drop
    def wall(self):
        """Eq. 24: 1/K."""
        return 1.0 if self.d_S is None else 1 + 4 / (self.a * self.d_S)

    def re_V(self, uV):
        """Eq. 26: Reynolds number of the gas."""
        return uV * 6 / self.a / self.f.nuV / self.wall()

    def psi(self, uV, uL, h):
        """Eqs. 25 and 29: resistance coefficient, dry for ``uL = 0``."""
        re = self.re_V(uV)
        out = self.p.C_P0 * (64 / re + 1.8 / re**0.08)
        if uL:
            froude = uL * (self.a / self.cfg.g) ** 0.5
            out *= (((self.eps - h) / self.eps) ** 1.5 * (h / self.h_S(uL)) ** 0.3
                    * np.exp(self.cfg.C1 / self.a**1.5 * froude))
        return out

    def dp(self, uV, uL):
        """Eqs. 23 and 28: pressure drop per height, Pa/m."""
        h = self.h_L(uV, uL) if uL else 0.0
        return self.psi(uV, uL, h) * self.a / (self.eps - h) ** 3 * uV**2 * self.f.rhoV / 2 * self.wall()

    # -- interface and coefficients
    def area(self, uL):
        """Eqs. 9 and 15: a_Ph/a at loading and at flooding, surface tension at least 0.03 N/m (p. 500)."""
        s, d, g = max(self.f.sigL, 0.03), self.d_h, self.cfg.g
        base = ((self.a * d) ** -0.5 * (uL * d / self.f.nuL) ** -0.2 * (uL**2 * self.f.rhoL * d / s) ** 0.75
                * (uL**2 / g / d) ** -0.45)
        return 1.5 * base, self.cfg.c15 * (s / self.f.sigW) ** 0.56 * base

    def area_ratio(self, uV, uL):
        """Eq. 14: a_Ph/a at any gas velocity below flooding."""
        low, top = self.area(uL)
        return low + (top - low) * (uV / self.refs(uV, uL)[1]) ** self.cfg.n13

    def liquid_velocity(self, uV, uL, holdup="h_S"):
        """Eq. 16: effective liquid velocity between loading and flooding, m/s.

        ``holdup`` "h_S" is the printed form (holdup of Eq. 11); "h_L" takes the holdup of Eq. 12, as the worked
        example of the 1995 paper does. Below the loading velocity of :meth:`refs` the value is too low.
        """
        if holdup not in ("h_S", "h_L"):
            raise ValueError("holdup is 'h_S' (Eq. 11, as printed) or 'h_L' (Eq. 12)")
        uS, uF = self.refs(uV, uL)
        h = self.h_S(uL) if holdup == "h_S" else self.h_L(uV, uL)
        return uL / h * (1 - ((uV - uS) / (uF - uS)) ** 2)

    def beta_L(self, ubar, area, D_L):
        """Eq. 6: volumetric liquid-side coefficient, 1/s."""
        six = 12 ** (1 / 6) if self.cfg.six else 1.0
        return self.p.C_L * six * (ubar * D_L / self.d_h) ** 0.5 * self.a * area

    def beta_V(self, uV, h, area, D_V):
        """Eq. 8: volumetric gas-side coefficient, 1/s."""
        nu = self.f.nuV
        return (self.p.C_V / (self.eps - h) ** 0.5 * self.a**1.5 / self.d_h**0.5 * D_V
                * (uV / self.a / nu) ** 0.75 * (nu / D_V) ** (1 / 3) * area)

    def hydraulic_area(self, uL):
        """Eqs. 42 and 43: a_h/a."""
        re = uL / self.a / self.f.nuL
        fr = uL**2 * self.a / self.cfg.g
        return self.p.C_h * (re**0.15 if re < 5 else 0.85 * re**0.25) * fr**0.1


# ---------------------------------------------------------------- Table 2
FPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4)


def study_jump(cfg, ctx):
    """C7: jump of the two branches of sqrt(g/psi) at a flow parameter of 0.4."""
    col = Column(ctx.sr2, cfg.aw, cfg)
    jS, jF = (k(0.4, True) / k(0.4, False) - 1 for k in (col.k_S, col.k_Fl))
    return dict(c7_jump_S=jS, c7_jump_Fl=jF, c7_jump=max(abs(jS), abs(jF)))


FRACTION_LOADS = (4.88, 10, 20, 40, 80, 144)     # m3/(m2 h), over the range of Table 1


def fraction_at_load(cfg, ctx):
    """C8 at one liquid load: medians of u_V,S/u_V,Fl, and the packings whose loading point has FP > 0.4."""
    cols = [Column(p, cfg.aw, cfg) for p in ctx.loaded]
    uS, uF = (np.array([[getattr(c, f)(q / HOUR) for c in cols] for q in FRACTION_LOADS]) for f in ("u_S", "u_Fl"))
    FP = np.array(FRACTION_LOADS)[:, None] / HOUR * cfg.aw.root / uS
    med = np.median(uS / uF, axis=1)
    return dict(c8_load_medians=med, c8_load_above=(FP > 0.4).sum(axis=1), c8_load_4=med[0], c8_load_40=med[3],
                c8_load_144=med[-1], c8_above_80=int((FP[4] > 0.4).sum()),
                c8_above_margin=float(np.abs(FP[4] / 0.4 - 1).min()))


def study_fraction(cfg, ctx):
    """C8: loading over flooding velocity at one mass ratio, all packings with both constants."""
    pairs = np.array([[Column(p, cfg.aw, cfg).at_ratio(FP) for p in ctx.loaded] for FP in FPS])
    r = pairs[..., 0] / pairs[..., 1]
    med = np.median(r, axis=1)
    inside = ((r >= 0.65) & (r <= 0.75)).sum(axis=1)
    return dict(c8_all=r, c8_medians=med, c8_med_min=med.min(), c8_med_max=med.max(), c8_inside=inside,
                c8_inside_least=int(inside.min()), c8_margin=float(np.min([abs(r - 0.65), abs(r - 0.75)])),
                c8_low=r.min(), c8_high=r.max(), **fraction_at_load(cfg, ctx))


def slope_fit(y, x):
    """Least-squares slope and its standard error."""
    x = np.asarray(x) - np.mean(x)
    b = x @ (y - np.mean(y)) / (x @ x)
    e = y - np.mean(y) - b * x
    return b, (e @ e / (len(x) - 2) / (x @ x)) ** 0.5


def study_trend(cfg, ctx):
    """C9: slope of ln C_Fl on ln a, and what it does to the slope of ln u_V,Fl at 20 m3/(m2 h)."""
    ln_a = np.log([p.a for p in ctx.loaded])
    ln_C = np.log([getattr(p, cfg.load_column) for p in ctx.loaded])
    b, se = slope_fit(ln_C, ln_a)
    uL = 20 / HOUR
    u_table = np.log([Column(p, cfg.aw, cfg).u_Fl(uL) for p in ctx.loaded])
    u_one = np.log([Column(replace(p, C_Fl=1.9), cfg.aw, cfg).u_Fl(uL) for p in ctx.loaded])
    some = np.array([p.table == "2a" and p.material != "Ceramic" for p in ctx.loaded])
    keys = [(p.C_S, p.C_Fl) for p in ctx.loaded]
    group = [np.mean([a for a, k in zip(ln_a, keys) if k == key]) for key in sorted(set(keys))]
    return dict(c9_slope=b, c9_se=se, c9_low=b - 2 * se, c9_part=slope_fit(ln_C[some], ln_a[some]),
                c9_distinct=slope_fit(np.log([k[1] for k in sorted(set(keys))]), group), n_distinct=len(group),
                c9_u_table=slope_fit(u_table, ln_a)[0], c9_u_one=slope_fit(u_one, ln_a)[0])


STEP_LOADS = (10, 20, 40)


def study_step(cfg, ctx):
    """C10: Eq. 12 at the loading point over Eq. 11."""
    def excess(p, uL):
        col = Column(p, cfg.aw, cfg)
        return col.h_L(col.u_S(uL), uL) / col.h_S(uL) - 1
    z = np.array([[excess(p, q / HOUR) for q in STEP_LOADS] for p in ctx.loaded])
    return dict(c10_medians=np.median(z, axis=0), c10_median_max=np.median(z, axis=0).max(),
                c10_above=(z > 0.067).sum(axis=0), c10_above_10=int((z[:, 0] > 0.067).sum()),
                c10_margin=float(np.abs(z / 0.067 - 1).min()), c10_largest=z.max(),
                c10_where=ctx.loaded[int(z[:, 0].argmax())])


FLOOD_LOADS = (10, 20, 40, 60)


def flood_dp_ratio(cfg, p, uL):
    """Pressure drop at flooding: Eq. 28 over the film's own rho_L g h_L,Fl/eps, no wall factor."""
    col = Column(p, cfg.aw, cfg)
    uV, h = col.u_Fl(uL), col.h_Fl(uL)
    psi = cfg.g / col.k_Fl(uL * cfg.aw.root / uV) ** 2 if cfg.own_psi else col.psi(uV, uL, h)
    dp = psi * p.a / (p.eps - h) ** 3 * uV**2 * cfg.aw.rhoV / 2
    return dp / (cfg.aw.rhoL * cfg.g * h / p.eps)


def study_flood_dp(cfg, ctx):
    """C11: the pressure drop at flooding two ways, over the packings with C_P,0."""
    some = [p for p in ctx.loaded if np.isfinite(p.C_P0)]
    z = np.array([[flood_dp_ratio(cfg, p, q / HOUR) for q in FLOOD_LOADS] for p in some])
    below = (z < 1 - 1e-9).sum(axis=0)       # 1e-9: equal to round-off is not below
    return dict(c11_medians=np.median(z, axis=0), c11_below=below, c11_n=len(some),
                c11_below_least=int(below[1:].min()), c11_largest=z[:, 1:].max(), c11_smallest=z.min(),
                c11_largest_10=z[:, 0].max(), c11_median_20=float(np.median(z[:, 1])),
                c11_floor=cfg.aw.rhoL * cfg.g / 3)


# ---------------------------------------------------------------- Fig. 4
def study_fig4(cfg, ctx):
    """C12 and C13: Eqs. 23 to 30 against the DIGITISED markers of Fig. 4."""
    p = replace(ctx.sr2, **dict(zip(("a", "eps"), cfg.fig4_geometry)))
    col = Column(p, cfg.fig4, cfg, cfg.d_S)
    dev, load = {}, {}
    for q, rows in ctx.fig4.groupby("uL_m3_m2_h"):
        F, dp = rows.FV_sqrtPa.to_numpy(), rows.dp_Pa_m.to_numpy()
        dev[q] = np.array([col.dp(v / col.F, q / HOUR) for v in F]) / dp - 1
        if q:
            load[q] = _load_at(col, q / HOUR, cfg.dp_level) / _drawn_load(F, dp, cfg.dp_level) - 1
    mean = {k: float(np.abs(np.concatenate([d for q, d in dev.items() if test(q)])).mean())
            for k, test in (("dry", lambda q: q == 0), ("in", lambda q: 0 < q <= PRESSURE_DROP_TOP),
                            ("out", lambda q: q > PRESSURE_DROP_TOP))}
    return dict(c12_dry=mean["dry"], c12_in=mean["in"], c12_out=mean["out"], c12_ratio=mean["out"] / mean["in"],
                fig4_dev=dev, fig4_load=load, c13_line=_load_at(col, 45.3 / HOUR, 700.0) / LINE_45 - 1,
                fig4_last={q: r.FV_sqrtPa.max() / (col.u_Fl(q / HOUR) * col.F) for q, r in ctx.fig4.groupby("uL_m3_m2_h") if q},
                c13_in=max(abs(load[q]) for q in (22.6, 34.0, 45.3)),
                c13_out=min(load[q] for q in (90.5, 113.2, 135.8)))


def _load_at(col, uL, level):
    """Gas capacity factor at which Eq. 28 reaches ``level``; the pressure drop rises with the gas load."""
    top = col.u_Fl(uL) * (1 - 1e-9)
    return brentq(lambda u: col.dp(u, uL) - level, 0.2, top, xtol=1e-13) * col.F


def _drawn_load(F, dp, level):
    """The same from the markers: straight line in log-log between the two that bracket ``level``."""
    i = int(np.flatnonzero(dp > level)[0])
    t = np.log(level / dp[i - 1]) / np.log(dp[i] / dp[i - 1])
    return F[i - 1] * (F[i] / F[i - 1]) ** t


# ---------------------------------------------------------------- Fig. 3
class Panel:
    """One panel of Fig. 3: the paper's equations as a function of the gas load, up to fitted constants.

    Panel a has a liquid load proportional to the gas load (molar ratio 1), panels b and c a constant one.
    ``HTU_OV = c_V G_V(F) + c_L G_L(F)`` in a and c, with two lumps fitted to the drawn curve below loading;
    ``NTU_L/H = 3.00 A B^q`` in b, with the plateau read from the drawn curve.
    ``B`` is the bracket of Eq. 16 and ``q`` its power in ``beta_L`` (1/2 as printed). ``own=True`` takes the
    holdup of Eq. 12 in the liquid velocity of Eq. 16, as Eq. 7 defines it, in place of that of Eq. 11.
    The gas lump of panel a contains ``(eps - h_L,S)^(1/2)`` of Eq. 8 as a constant.
    """

    def __init__(self, key, cfg, ctx, area_at_loading=False):
        self.key = key
        name, a, fluids, load = {"a": ("Hiflow-ring", 194.5, cfg.organic, None),
                                 "b": ("Hiflow-ring", cfg.ring_b, cfg.aw, 15 / HOUR),
                                 "c": ("Hiflow-ring", 92.3, cfg.aw, 10 / HOUR)}[key]
        self.col = col = Column(pick(ctx.rows, name, a), fluids, cfg)
        self.load, self.n13 = load, cfg.n13
        self.point_refs = cfg.point_refs and not load
        self.ratio_refs = cfg.ratio_refs and bool(load)
        self.full_room = cfg.full_room and not load
        # panel a: molar L/V = 1 and nearly equal molar masses, so mass L/V = 1 and FP = sqrt(rhoV/rhoL)
        ends = (col.u_S(load), col.u_Fl(load)) if load else col.at_ratio(1 / fluids.root)
        self.F_S, self.F_Fl = (u * col.F for u in ends)
        self.area_at_loading = area_at_loading
        curve = ctx.fig3[ctx.fig3.panel == key]
        self.F, self.y = curve.FV_sqrtPa.to_numpy(), curve.NTU_per_m.to_numpy()
        if cfg.synthetic:
            lumps = None if key == "b" else np.array([0.3, 0.09])
            self.F = self.F[self.F < 0.969 * FLOOD_END[key]]
            self.y = self.curve(self.F, 0.5, 10.5, lumps=lumps)
        keep = self.F <= cfg.window * FLOOD_END[key]
        self.F, self.y = self.F[keep], self.y[keep]
        self.low = self.F <= self.F_S
        self.cache = self.terms(self.F)

    def liquid(self, F):
        """Liquid load at the gas load F, m/s."""
        return np.full_like(F, self.load) if self.load else F * self.col.F / self.col.f.rhoL

    def terms(self, F):
        """``(x, low, base, top, room, B, thin)``: terms of Eqs. 14 and 12, bracket of Eq. 16, h_L,S/h_L at F."""
        col = self.col
        uL, uL_end = self.liquid(F), self.load or self.F_Fl * col.F / col.f.rhoL
        F_S, F_Fl, h_end = self.F_S, self.F_Fl, None
        if self.point_refs:
            uL_end = uL
            F_S, F_Fl = (np.array([f(u) * col.F for u in uL]) for f in (col.u_S, col.u_Fl))
            h_end = np.array([col.h_Fl(u) for u in uL])
        elif self.ratio_refs:       # constant liquid load: the flow ratio changes with the gas load
            ends = np.array([col.at_ratio(self.load * col.f.root / (f / col.F)) for f in F])
            F_S, F_Fl = ends[:, 0] * col.F, ends[:, 1] * col.F
            if col.cfg.flood_end:
                uL_end = F_Fl / F * self.load        # u_L,Fl = u_V,Fl (u_L/u_V) at this point's flow ratio
                h_end = np.array([col.h_Fl(u) for u in uL_end])
        x = (F / F_Fl) ** self.n13
        base = np.array([col.area(u)[0] for u in uL])
        low = base
        if self.area_at_loading and not self.load:
            low = np.where(F > self.F_S, col.area(self.F_S * col.F / col.f.rhoL)[0], base)
        top = col.area(uL_end)[1] / col.cfg.c15
        h0 = np.array([col.h_S(u) for u in uL])
        h = h0 + ((col.h_Fl(uL_end) if h_end is None else h_end) - h0) * x
        z = np.clip((F - F_S) / (F_Fl - F_S), 0, None)
        room = (col.eps - h) / (1.0 if self.full_room else col.eps - h0)
        return x, low, base, top, room, 1 - z**2, h0 / h

    def basis(self, F, terms, q, c15, q_gas=0.0, own=False):
        """Panel b: the enhancement A B^q. Panels a and c: the two columns of HTU_OV, without the lumps."""
        x, low, base, top, room, B, thin = terms
        A = (low + (top * c15 - low) * x) / base
        slow = B**q * thin**0.5 if own else B**q
        if self.key == "b":
            return A * slow
        gas, liquid = (F**0.25, F) if self.load else (F**-0.15, F ** (4 / 15))
        return np.stack([gas * room**0.5 / A / B**q_gas, liquid / A / slow], axis=1)

    def fit(self, X):
        """The two lumps: non-negative least squares on the relative deviation of HTU below loading."""
        return nnls(X[self.low] * self.y[self.low][:, None], np.ones(int(self.low.sum())))[0]

    def curve(self, F, q, c15, q_gas=0.0, lumps=None, own=False):
        """Calculated transfer units per height at the gas loads F, 1/m."""
        terms = self.cache if F is self.F and hasattr(self, "cache") else self.terms(F)
        X = self.basis(F, terms, q, c15, q_gas, own)
        if self.key == "b":
            return PLATEAU * X
        if lumps is None:
            lumps = self.fit(self.basis(self.F, self.cache, q, c15, q_gas, own))
        return 1 / (X @ lumps)

    def sumsq(self, q, c15, **kw):
        """Sum of squared ln deviations above loading, and the number of points."""
        r = np.log(self.curve(self.F, q, c15, **kw) / self.y)[~self.low]
        return float(r @ r), len(r)

    def score(self, q, c15, **kw):
        """Scores of one reading against the drawn curve."""
        z = self.curve(self.F, q, c15, **kw)
        up, near = ~self.low, self.F <= 0.8 * self.F_Fl
        r = np.log(z / self.y)
        return dict(rms=float(np.mean(r[up] ** 2) ** 0.5), low=float(np.mean(r[self.low] ** 2) ** 0.5),
                    peak=float(z[up].max() / self.y[up].max()), d80=float(np.abs(z / self.y - 1)[near].max()),
                    at80=float(self.curve(np.array([0.8 * self.F_Fl]), q, c15, **kw)[0] / np.interp(0.8 * self.F_Fl, self.F, self.y) - 1),
                    n=int(up.sum()))

    def window_ratio(self, end, q, c15, **kw):
        """Largest calculated value from loading to ``end`` (or flooding) over the largest drawn one there."""
        return self.peak(q, c15, min(end, self.F_Fl * (1 - 1e-9)), **kw)[1] / self.y[~self.low].max()

    def peak(self, q, c15, top=None, **kw):
        """Largest calculated value from loading to ``top`` (default: the scored window), ``(F, value)``.

        A scan of 81 loads, then a bounded search between the neighbours of the best one.
        """
        def lowered(f):
            return -float(self.curve(np.array([f]), q, c15, **kw)[0])
        x = np.linspace(self.F_S, top or self.F.max(), 81)
        i = int(np.argmin([lowered(f) for f in x]))
        r = minimize_scalar(lowered, bounds=(x[max(i - 1, 0)], x[min(i + 1, 80)]), method="bounded",
                            options=dict(xatol=1e-10))
        best = min((lowered(x[i]), x[i]), (r.fun, r.x))       # x[i] wins when the largest value is at an end
        return float(best[1]), -float(best[0])


def bounded_min(f, lo, hi, n=41):
    """Bounded minimisation after a scan that must show exactly one turn, from falling to rising."""
    x = np.linspace(lo, hi, n)
    d = np.sign(np.diff([f(v) for v in x]))
    turns = np.flatnonzero(d[1:] != d[:-1])
    if len(turns) != 1 or d[0] > 0:
        raise RuntimeError(f"{len(turns)} turning points between {lo} and {hi}")
    i = turns[0]
    r = minimize_scalar(f, bounds=(x[i], x[i + 2]), method="bounded", options=dict(xatol=1e-10))
    return float(r.x), float(r.fun)


def best_power(panel, c15):
    """Power of the bracket in beta_L that comes closest to the drawn curve, and its rms ln deviation."""
    q, s = bounded_min(lambda v: panel.sumsq(v, c15)[0], 0.02, 3.0)
    return q, (s / panel.sumsq(q, c15)[1]) ** 0.5


def study_ends(cfg, ctx):
    """C14: calculated flood points against the ends of the drawn curves of Fig. 3."""
    ends = {k: Panel(k, cfg, ctx) for k in "abc"}
    dev = {k: p.F_Fl / FLOOD_END[k] - 1 for k, p in ends.items()}
    return dict(c14_dev=max(abs(d) for d in dev.values()), c14_devs=dev,
                c14_loads={k: (p.F_S, p.F_Fl) for k, p in ends.items()})


def plateau(cfg, ctx, D_L=1.77e-9):
    """Eq. 6 over the liquid load: transfer units per height in panel b below loading, 1/m."""
    col, uL = Column(pick(ctx.rows, "Hiflow-ring", cfg.ring_b), cfg.aw, cfg), 15 / HOUR
    return col.beta_L(uL / col.h_S(uL), col.area(uL)[0], D_L) / uL


def study_fig3(cfg, ctx):
    """C15, C16, C18: calculated curves above loading against the drawn ones, panel by panel."""
    out = dict(panels={}, plateau=plateau(cfg, ctx))
    for k in "abc":
        p = Panel(k, cfg, ctx)
        printed, moved = p.score(cfg.q_printed, cfg.c15), p.score(1.0, cfg.c15)
        rival = p.score(0.5, cfg.c_rival)
        q, rms = best_power(p, cfg.c15)
        own = p.score(cfg.q_printed, cfg.c15, own=True)
        end = min(cfg.window * FLOOD_END[k], p.F_Fl * (1 - 1e-9))
        Fp, top = p.peak(cfg.q_printed, cfg.c15, end)
        full = p.peak(cfg.q_printed, cfg.c15, p.F_Fl * (1 - 1e-9))
        out["panels"][k] = dict(panel=p, printed=printed, moved=moved, rival=rival, own=own, best=q, best_rms=rms,
                                peak_at=Fp, peak_ratio=top / p.y[~p.low].max(), full_at=full[0],
                                full_ratio=full[1] / p.y[~p.low].max(), window_end=end, last=p.F.max() / FLOOD_END[k],
                                drawn_at=p.F[~p.low][np.argmax(p.y[~p.low])])
        out[f"c15_peak_{k}"], out[f"c15_moved_{k}"] = printed["peak"], moved["peak"]
        out[f"c15_rival_{k}"], out[f"c16_best_{k}"] = rival["peak"], q
        out[f"c15_window_{k}"] = out["panels"][k]["peak_ratio"]
        out[f"c15_window_moved_{k}"] = p.window_ratio(end, 1.0, cfg.c15)
        out[f"c15_window_rival_{k}"] = p.window_ratio(end, 0.5, cfg.c_rival)
        out[f"c15_window_own_{k}"] = p.window_ratio(end, cfg.q_printed, cfg.c15, own=True)
    P = out["panels"].values()
    out["c15_peak_min"] = min(d["printed"]["peak"] for d in P)
    out["c16_min"], out["c16_max"] = min(d["best"] for d in P), max(d["best"] for d in P)
    out["c18_dev"] = max(d["printed"]["d80"] for d in P)
    out.update({f"c18_at80_{k}": out["panels"][k]["printed"]["at80"] for k in "abc"})
    return out


LUMP_SCALES = (0.8, 1.0, 1.25)


def study_lumps(cfg, ctx):
    """Panels a and c with the liquid-side lump at a multiple of its fitted value and the gas-side lump refitted."""
    out = dict(lumps={}, lump_share={})
    for k in "ac":
        p = Panel(k, cfg, ctx)
        X, y = p.basis(p.F, p.cache, cfg.q_printed, cfg.c15)[p.low], p.y[p.low]
        fit = p.fit(p.basis(p.F, p.cache, cfg.q_printed, cfg.c15))
        share = X[:, 1] * fit[1] / (X @ fit)
        out["lump_share"][k] = share.min(), share.max()
        for s in LUMP_SCALES:
            gas, rest = X[:, 0] * y, 1 - s * fit[1] * X[:, 1] * y
            lumps = np.array([gas @ rest / (gas @ gas), s * fit[1]])
            low = np.mean(((X @ lumps) * y - 1) ** 2) ** 0.5
            end = cfg.window * FLOOD_END[k]
            out["lumps"][k, s] = (low, p.window_ratio(end, cfg.q_printed, cfg.c15, lumps=lumps),
                                  p.window_ratio(end, 1.0, cfg.c15, lumps=lumps))
    out["c15_lump_min"] = min(v[1] for v in out["lumps"].values())
    return out


def pooled(panels, c15, q, **kw):
    """rms ln deviation above loading over the panels together."""
    z = [p.sumsq(q, c15, **kw) for p in panels]
    return (sum(s for s, _ in z) / sum(n for _, n in z)) ** 0.5


def fit_two(panels):
    """Coefficient of Eq. 15 and power of the bracket, fitted together; ``(c15, q, rms)``."""
    r = minimize(lambda v: pooled(panels, 10 * v[0], v[1]), [1.0, 0.9], method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-14, maxiter=2000))
    if not r.success:
        raise RuntimeError(r.message)
    return 10 * r.x[0], r.x[1], r.fun


WINDOWS = (0.95, 0.97, 0.99)
WHOLE = 1.001                     # every digitised point of the drawn curves
FORMS = ("printed", "moved", "rival", "own")


def form_scores(cfg, panels):
    """rms ln deviation of the printed form and the three readings: pooled, then in panels a, b and c."""
    forms = dict(printed=(10.5, 0.5, False), moved=(10.5, 1.0, False), rival=(cfg.c_rival, 0.5, False), own=(10.5, 0.5, True))
    return {f: [pooled(ps, c, q, own=own) for ps in (panels, *([p] for p in panels))] for f, (c, q, own) in forms.items()}


def study_fit(cfg, ctx):
    """C17: both free constants fitted over the three panels, in three windows, with the rivals beside them."""
    out = dict(windows={}, forms={WHOLE: form_scores(cfg, [Panel(k, replace(cfg, window=WHOLE), ctx) for k in "abc"])})
    for top in WINDOWS:
        panels = [Panel(k, replace(cfg, window=top), ctx) for k in "abc"]
        c, q, rms = fit_two(panels)
        out["forms"][top] = form_scores(cfg, panels)
        rc, rrms = bounded_min(lambda v: pooled(panels, v, 0.5), 2.0, 15.0)
        out["windows"][top] = dict(c15=c, q=q, rms=rms, printed=pooled(panels, 10.5, 0.5),
                                   moved=pooled(panels, 10.5, 1.0), rival=pooled(panels, cfg.c_rival, 0.5),
                                   rival_best=rc, rival_rms=rrms)
    W = out["windows"].values()
    out["c17_c15_dev"] = max(abs(w["c15"] / 10.5 - 1) for w in W)
    out["c17_q_min"], out["c17_q_max"] = min(w["q"] for w in W), max(w["q"] for w in W)
    mid = out["windows"][0.97]
    for k in ("printed", "moved", "rival"):
        out[f"c17_rms_{k}"] = mid[k]
    out["c17_rms_own"] = out["forms"][0.97]["own"][0]
    for k in FORMS[1:]:
        out[f"c17_whole_{k}"] = out["forms"][WHOLE][k][0]
    tops = (*WINDOWS, WHOLE)
    out["c17_own_lowest"] = sum(min(FORMS, key=lambda f: out["forms"][t][f][0]) == "own" for t in tops)
    out["c17_rival_drift"] = out["windows"][0.99]["rival_best"] / out["windows"][0.95]["rival_best"] - 1
    return out


def measured_scores(cfg, ctx, measured):
    """Measured points of Fig. 3 between 0.8 of the calculated and 0.97 of the drawn flood point."""
    out = {}
    for k in "abc":
        p = Panel(k, cfg, ctx)
        m = measured[(measured.panel == k) & (measured.FV_sqrtPa > 0.8 * p.F_Fl)
                     & (measured.FV_sqrtPa < 0.97 * FLOOD_END[k])]
        F, y = m.FV_sqrtPa.to_numpy(), m.NTU_per_m.to_numpy()
        out[k] = (len(m), *(float(np.mean(np.log(p.curve(F, q, 10.5, own=own) / y) ** 2) ** 0.5)
                            for q, own in ((0.5, False), (1.0, False), (0.5, True))))
    return out


# ---------------------------------------------------------------- the worked example of Billet and Schultes (1995)
EXAMPLE_G = 9.806                 # the example's g, m/s2 (9.81 in one line of it)
EXAMPLE_MASS_FLOWS = (1353.23, 1780.5)   # liquid and gas, kg/h (p. 378)
EXAMPLE_PRINTED = {   # pp. 378 and 379 of the paper, read on the page image
    "u_V_S": 2.470, "u_V_Fl": 3.442, "u_L_Fl": 3.113e-3, "h_L_S": 0.0347, "h_L_Fl": 0.309, "h_L": 0.0497}
EXAMPLE_UNIT = {"u_V_S": 1e-3, "u_V_Fl": 1e-3, "u_L_Fl": 1e-6, "h_L_S": 1e-4, "h_L_Fl": 1e-3, "h_L": 1e-4}   # last printed digit
EXAMPLE_PSI_S = 0.307             # the example's rounded psi_S, with which it finds u_V,S = 2.470


def worked_example(cfg):
    """The appendix example of the 1995 paper (50 mm plastic Hiflow ring, air and water at 25 C) on :class:`Column`.

    The operating gas velocity is 0.8 of the flooding velocity at the flow ratio L/V of the example. Returns the
    calculated counterparts of :data:`EXAMPLE_PRINTED` (keys ``ex_<name>``), their largest relative deviation, the
    number that return the printed digit, and u_V,S with the example's rounded psi_S.
    """
    cfg = replace(cfg, g=EXAMPLE_G)
    fluids = Fluids(1.187, 18.75e-6, 998.0, 0.998e-3, 0.07214, 0.07214)
    pack = Packing("Hiflow-ring", "Plastic", "50", "1995 appendix", 117.1, 0.925, 2.894, 1.871, np.nan, np.nan, 1.487, 0.345)
    col, ratio = Column(pack, fluids, cfg), EXAMPLE_MASS_FLOWS[0] / EXAMPLE_MASS_FLOWS[1]
    to_load = ratio / fluids.root**2                  # u_L over u_V at this flow ratio
    uV = 0.8 * col.at_ratio(ratio / fluids.root)[1]
    uL = uV * to_load
    uS, uF = col.refs(uV, uL)
    calc = {"u_V_S": uS, "u_V_Fl": uF, "u_L_Fl": uF * to_load, "h_L_S": col.h_S(uL), "h_L_Fl": col.h_Fl(uL),
            "h_L": col.h_L(uV, uL)}
    dev = {k: abs(calc[k] / EXAMPLE_PRINTED[k] - 1) for k in calc}
    back = sum(abs(calc[k] - EXAMPLE_PRINTED[k]) <= EXAMPLE_UNIT[k] / 2 for k in calc)
    u_psi = brentq(lambda u: (cfg.g / EXAMPLE_PSI_S) ** 0.5 * col._shape_S(col.h_S(u * to_load)) - u, 0.5, 6.0, xtol=1e-14)
    return {**{f"ex_{k}": v for k, v in calc.items()}, "ex_dev_max": max(dev.values()), "ex_devs": dev,
            "ex_digits_back": back, "ex_u_V_S_psi": u_psi, "ex_u_V_op": uV,
            "ex_ubar": col.liquid_velocity(uV, uL, "h_L"), "ex_ubar_printed_form": col.liquid_velocity(uV, uL)}


def study_example(cfg, ctx):
    """C19: the worked example of the 1995 paper against the page's :class:`Column`."""
    return worked_example(cfg)


# ---------------------------------------------------------------- running
class Context:
    """The digitised data and the rows of Table 2 every study reads."""

    def __init__(self, table, fig3, fig4):
        self.rows = packings(table)
        self.loaded = [p for p in self.rows if np.isfinite(p.C_S) and np.isfinite(p.C_Fl)]
        self.sr2 = pick(self.rows, "Raschig Super-Ring", 97.6)
        self.fig3, self.fig4 = fig3, fig4
        self.loads = {"test": test_load(C0, self.rows), "1e-4": 1e-4, "1e-3": 1e-3}


STUDIES = {"film": study_film, "continuation": study_continuation, "dropped": study_dropped_term,
           "jump": study_jump, "fraction": study_fraction, "trend": study_trend, "step": study_step,
           "flood_dp": study_flood_dp, "fig4": study_fig4, "ends": study_ends, "fig3": study_fig3,
           "lumps": study_lumps,
           "fit": study_fit, "example": study_example}


def run(cfg, names, ctx):
    """Run the named studies at one configuration and merge their results."""
    out = {}
    for name in names:
        out.update(STUDIES[name](cfg, ctx))
    return out


# ---------------------------------------------------------------- check values
def check_rows(ctx, B, caption):
    """Every row of data/check_values.csv from the page's functions; ``caption`` is Fig. 4 at 98 and 0.98."""
    return {**_check_film(ctx), **_check_test(ctx), **_check_table(ctx, B), **_check_figures(ctx, B, caption)}


def _check_film(ctx):
    out = {"film_loading_coefficient": richardson([0.05**3 / Film(n).at_share(0.05, 0.5)[0] for n in (80, 160)])}
    for tag, share, beta in (("", 1.0, 0.0), ("_with_dp", 0.95, 1.0)):
        out["film_flow_over_H3_zero_wall_gradient" + tag] = richardson(
            [Film(n, beta).at_share(0.05, share)[0] / 0.05**3 for n in (80, 160)])
    for tag, W in ctx.loads.items():
        H, u, wall = richardson(folds(W, grids=(80, 160)))
        H1, u1, _ = richardson(folds(W, 1.0, grids=(80, 160)))
        out |= {f"film_W{tag}_H_fold": H, f"film_W{tag}_k_fold": u**2, f"film_W{tag}_wall_gradient_over_no_gas": wall,
                f"film_W{tag}_u_ratio_with_dp": u1 / u, f"film_W{tag}_H_fold_with_dp": H1}
    return out


def _check_test(ctx):
    """The test condition: Super-Ring 2, air/water 20 degC, 22.6 m3/(m2 h), F_V 3.5 Pa^0.5, d_S 0.75 m."""
    # the independent values of the check table take the references at the liquid load (cfg.ratio_refs False)
    c, uL = Column(ctx.sr2, C0.aw, replace(C0, ratio_refs=False), 0.75), 22.6 / HOUR
    uV, h = 3.5 / c.F, c.h_L(3.5 / c.F, uL)
    low, top = c.area(uL)
    area, ubar, ah = c.area_ratio(uV, uL), c.liquid_velocity(uV, uL), c.hydraulic_area(uL)
    uS, uF = c.at_ratio(0.1)
    # Eq. 19 as the ratio of the two terms of Eq. 5 below loading, F_V = 2, slope 0.76 (CHOSEN, a check only)
    u2, DV, DL = 2 / c.F, 2.24e-5, 1.6e-9
    X = (0.76 * 18.02 / 28.96 * c.f.rhoV / c.f.rhoL * c.beta_V(u2, c.h_S(uL), low, DV)
         / c.beta_L(uL / c.h_S(uL), low, DL))
    return {"test_h_S": c.h_S(uL), "test_h_Fl": c.h_Fl(uL), "test_u_VS": c.u_S(uL), "test_u_VFl": c.u_Fl(uL),
            "test_F_S": c.u_S(uL) * c.F, "test_F_Fl": c.u_Fl(uL) * c.F, "test_dp_Pa_m": c.dp(uV, uL),
            "test_h_L": h, "test_psi_L": c.psi(uV, uL, h), "test_Re_V": c.re_V(uV), "test_dp_dry_Pa_m": c.dp(uV, 0),
            "test_aPh_S_over_a": low, "test_aPh_Fl_over_a": top, "test_aPh_over_a": area,
            "test_ubar_L_eq16": ubar, "test_beta_L_aPh_DL1.77e-9": c.beta_L(ubar, area, 1.77e-9),
            "test_beta_V_aPh_DV2.24e-5": c.beta_V(uV, h, area, DV), "test_uS_at_FP0.1": uS, "test_uFl_at_FP0.1": uF,
            "test_ah_over_a": ah, "test_h_real_S": c.h_S(uL) * ah ** (2 / 3),
            "test_h_real_Fl": 2.2 * c.h_S(uL) * ah ** (2 / 3), "test_X_eq19_F2_m0.76": X}


def _check_table(ctx, B):
    six = [p for p in ctx.rows if np.all(np.isfinite([p.C_S, p.C_Fl, p.C_h, p.C_P0, p.C_L, p.C_V]))]
    out = {"jump_FP0.4_loading": B["c7_jump_S"], "jump_FP0.4_flooding": B["c7_jump_Fl"],
           "jump_ReL5_ah": 0.85 * 5**0.25 / 5**0.15 - 1, "n_packings": len(ctx.rows), "n_six_constants": len(six),
           "n_with_load_constants": len(ctx.loaded), "slope_lnCFl_lna": B["c9_slope"],
           "slope_lnuFl_lna_20": B["c9_u_table"]}
    for i, FP in enumerate(FPS):
        out[f"median_uS_uFl_FP{FP}"], out[f"count_0.65_0.75_FP{FP}"] = B["c8_medians"][i], B["c8_inside"][i]
    for i, q in enumerate(STEP_LOADS):
        out[f"eq12_step_median_uL{q}"], out[f"eq12_step_count_above_6.7pc_uL{q}"] = B["c10_medians"][i], B["c10_above"][i]
    for i, q in enumerate(FLOOD_LOADS):
        out[f"dp_flood_eq28_over_film_median_uL{q}"] = B["c11_medians"][i]
        out[f"dp_flood_below_film_count_uL{q}"] = B["c11_below"][i]
    return out


def _check_figures(ctx, B, caption):
    out = {"DIG_fig4_n": len(ctx.fig4), "fig3b_plateau_DL1.77e-9": B["plateau"]}
    for tag, R in (("", B), ("_caption_geometry", caption)):
        for key, name in (("c12_dry", "dry"), ("c12_in", "in_range"), ("c12_out", "beyond")):
            out[f"DIG_fig4_meandev_{name}{tag}"] = R[key]
    for k in "abc":
        out[f"fig3{k}_F_S"], out[f"fig3{k}_F_Fl"] = B["c14_loads"][k]
        out[f"DIG_fig3{k}_peak_printed"], out[f"DIG_fig3{k}_peak_q1"] = B[f"c15_peak_{k}"], B[f"c15_moved_{k}"]
        out[f"DIG_fig3{k}_best_q"] = B[f"c16_best_{k}"]
    mid = B["windows"][0.97]
    return out | {"DIG_fig3_pooled_rms_c10.5_q0.5": mid["printed"], "DIG_fig3_pooled_rms_c10.5_q1.0": mid["moved"],
                  "DIG_fig3_pooled_rms_c7.0_q0.5": mid["rival"], "DIG_fig3_fit_c15": mid["c15"],
                  "DIG_fig3_fit_q": mid["q"]}
