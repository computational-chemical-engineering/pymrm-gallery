"""Vacuum desorption of CO2 and water from a square bed heated from its walls (Wurzbacher et al., 2016).

Three routes: the printed two-dimensional model solved with pymrm (:class:`BedModel`), its limit of a gas that is the
same everywhere in the cross section (:func:`uniform_gas`, scipy), and a heat balance by hand (:func:`standstill`).
Pressures are in mbar, loadings in mol per kg of dry sorbent, temperatures in K; times of the histories are in min.
"""

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from pymrm import (NumJac, construct_coefficient_matrix, construct_div, construct_grad, newton)
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

R = 8.314462618               # J/mol/K
ZERO_C = 273.15
M_W, M_C, M_A = 0.018015, 0.04401, 0.02896   # kg/mol, standard values (not printed)
CP_W, CP_C, CP_A = 1900.0, 860.0, 1006.0     # J/kg/K, gases, Table 1
CPM = np.array([CP_W * M_W, CP_C * M_C, CP_A * M_A])   # J/mol/K
ML_N = 22414.0                # ml (normal) per mol, Eq. 28
T_SCALE = 72.46               # K, from the start to the hottest wall


def p_vap(T):
    """Vapour pressure of water (mbar), Wagner and Pruss (1993): CHOSEN, the paper prints no formula."""
    tau = 1.0 - T / 647.096
    r, cube = np.sqrt(tau), tau * tau * tau                # the exponents are 1, 1.5, 3, 3.5, 4 and 7.5
    s = (tau * (-7.85951783 + 1.84408259 * r)
         + cube * (-11.7866497 + 22.6807411 * r - 15.9618719 * tau + 1.80122502 * cube * tau * r))
    return 220640.0 * np.exp(647.096 / T * s)


@dataclass(frozen=True)
class Sorbent:
    """Constants of the sorbent: Tables S1 and S2 (isotherms) and Table 1 (the rest).

    ``C_w`` is the heat capacity of adsorbed water and ``C_c`` that of adsorbed CO2 (J/kg/K); volumes are in m3/kg.
    """

    CG0: float = 6.86
    dHC: float = -4120.0
    K0: float = 2.27
    dHK: float = -2530.0
    Cm0: float = 0.0208
    beta: float = 1540.0
    Tr: float = 296.0
    b0: float = 22.5
    dh_toth: float = 60e3
    t0: float = 0.422
    alpha: float = 0.949
    ns0: float = 1.97
    chi: float = 2.37
    co2_law: float = 1.0      # multiplies the CO2 loading
    dh_w: float = 49e3
    dh_c: float = 60e3
    c_s: float = 2070.0
    C_w: float = 4190.0
    C_c: float = 2000.0
    rho_s: float = 55.4
    v_s: float = 629e-6
    v_ads: float = 1e-3
    k: float = 0.0445

    def water(self, T, p_w, pv=None):
        """Water loading, Eqs. 1 to 4; nan at and above the pole of the law, where no loading exists. ``pv`` is p_vap(T)."""
        x = self.K0 * np.exp(self.dHK / (R * T)) * p_w / (p_vap(T) if pv is None else pv)
        x = np.where(np.real(x) < 1.0, x, np.nan)
        C = self.CG0 * np.exp(self.dHC / (R * T))
        return self.Cm0 * np.exp(self.beta / T) * C * x / ((1.0 - x) * (1.0 + (C - 1.0) * x))

    def co2_dry(self, T, p_c):
        """CO2 loading of dry sorbent, Eqs. 5 to 8."""
        bp = self.b0 * np.exp(self.dh_toth / (R * self.Tr) * (self.Tr / T - 1.0)) * p_c
        t = self.t0 + self.alpha * (1.0 - self.Tr / T)
        n_s = self.ns0 * np.exp(self.chi * (1.0 - T / self.Tr))
        return self.co2_law * n_s * bp / (1.0 + bp**t) ** (1.0 / t)

    def co2(self, T, p_w, p_c, pv=None):
        """CO2 loading of humid sorbent, Eqs. 9 and 10."""
        return self.co2_dry(T, p_c) * (1.0 + p_w / (p_vap(T) if pv is None else pv) * (0.6 - 0.47 * p_c / 59.0))


@dataclass(frozen=True)
class Case:
    """One desorption run: pump pressure, loading state, bed width, diffusion and the page's switches.

    ``form`` is ``"density"`` (the printed law, gradient of the density) or ``"fraction"`` (gradient of the mole
    fraction). ``heat_term=False`` leaves the last term of Eq. 26 out. ``half_wall=False`` puts the wall one whole
    cell from the last cell centre (a defect for the break table).
    """

    p: float = 62.0
    T0: float = 293.15
    p_w0: float = 13.5
    p_c0: float = 0.4
    width: float = 0.072
    length: float = 0.299
    D0: float = 0.22e-4
    form: str = "density"
    heat_term: bool = True
    half_wall: bool = True
    sorbent: Sorbent = field(default_factory=Sorbent)

    def __post_init__(self):
        if self.form not in ("density", "fraction"):
            raise ValueError("form must be 'density' or 'fraction'")
        if not 0 < self.p_w0 + self.p_c0 < self.p:
            raise ValueError("the loading pressures must leave room for air: p_w0 + p_c0 < p")

    @property
    def volume(self):
        """Volume of the bed, m3."""
        return self.width**2 * self.length


def humid(rh, T0=293.15):
    """Water pressure (mbar) of air of relative humidity ``rh`` (0 to 1) at ``T0``."""
    return rh * p_vap(T0)


def contents(sb, T, p_w, p_c, p):
    """Gas and loading of a cubic metre of bed: ``(c V_g, q_w, q_c, V_g)`` with the gas in mol per m3 of bed."""
    pv = p_vap(T)
    q_w, q_c = sb.water(T, p_w, pv), sb.co2(T, p_w, p_c, pv)
    V_g = 1.0 - sb.rho_s * (sb.v_s + sb.v_ads * (M_W * q_w + M_C * q_c))    # Eq. 12
    gas = np.stack([p_w, p_c, p - p_w - p_c], axis=-1) * (100.0 * V_g / (R * T))[..., None]
    return gas, q_w, q_c, V_g


def heat_capacity(sb, gas, q_w, q_c):
    """Heat capacity of a cubic metre of bed (J/m3/K), the sum on the left of Eq. 26."""
    return sb.rho_s * (sb.c_s + M_W * sb.C_w * q_w + M_C * sb.C_c * q_c) + gas @ CPM


# --------------------------------------------------------------------------------------- the model solved with pymrm
def _rows(v, A):
    """``diag(v) @ A`` for a CSC matrix, on the structure of ``A``."""
    B = A.copy()
    B.data *= v[B.indices]
    return B


def _columns(A, v):
    """``A @ diag(v)`` for a CSC matrix, on the structure of ``A``."""
    B = A.copy()
    B.data *= np.repeat(v, np.diff(B.indptr))
    return B


class BedModel:
    """The printed model on a quarter of the square cross section.

    Cell ``[0, 0]`` touches both symmetry planes (the "centre"); the walls are at the other end of both axes. Unknowns per
    cell, in this order: ``(T - 293.15)/72.46``, ``p_w/p``, ``p_c/p`` and ``V`` (1/s, over ``V_SCALE``), the volume of gas
    that leaves the cell along the bed and keeps the pressure at ``p``.
    """

    V_SCALE = 0.1
    ROWS = np.array([0.1, 0.1, 0.1, 1e4])        # sizes of the balances: mol/m3/s (three) and W/m3

    def __init__(self, case, wall, n=10, dt=(2.5, 7.5), t_fine=900.0):
        """``wall`` is ``(t in min, T in degC)``; ``dt`` the steps (s) before and after ``t_fine`` (s)."""
        self.case, self.n, self.dt, self.t_fine = case, n, dt, t_fine
        self.wall_t, self.wall_T = np.asarray(wall[0], float) * 60.0, np.asarray(wall[1], float) + ZERO_C
        self.shape = (n, n, 4)
        self.h = 0.5 * case.width / n
        self._build_operators()

    def _build_operators(self):
        n, shape = self.n, self.shape
        x_f = np.linspace(0.0, 0.5 * self.case.width, n + 1)
        # fields: three gases, then T. x = 0, symmetry: d/dx = 0 for all. x = b/2, wall: d(gas)/dx = 0 and T = T_wall(t),
        # which enters through the external vector of shapes_d (d = 1 for T only)
        wall = {"a": np.array([[[1.0, 1.0, 1.0, 0.0]]]), "b": np.array([[[0.0, 0.0, 0.0, 1.0]]]),
                "d": np.array([[[0.0, 0.0, 0.0, 1.0]]])}
        bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, wall)
        no_flux = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 1.0, "b": 0.0, "d": 0.0})
        k = self.case.sorbent.k
        # both put their result in the row of the energy balance
        to_E = construct_coefficient_matrix(np.array([[[0.0, 0.0, 0.0, 1.0]]]), shape=(shape, shape[:2] + (1,)))
        sum_gas = to_E @ construct_coefficient_matrix(np.array([[[*CPM, 0.0]]]), shape=(shape[:2] + (1,), shape))
        take_T = construct_coefficient_matrix(np.array([[[0.0, 0.0, 0.0, 1.0]]]), shape=shape)
        parts = []
        for ax in (0, 1):
            one = tuple(1 if a == ax else m for a, m in enumerate(shape))
            faces = tuple(m + (a == ax) for a, m in enumerate(shape))
            grad, _, grad_w = construct_grad(shape, x_f, bc=bc, axis=ax, shapes_d=(None, one))
            if not self.case.half_wall:
                grad, grad_w = self._whole_cell_wall(grad, grad_w, faces, ax)
            div = construct_div(shape, x_f, nu=0, axis=ax)                   # nu = 0: Cartesian
            inner = construct_grad((n, n, 1), x_f, bc=no_flux, axis=ax)[0]
            to_face = 0.5 * self.h * abs(inner)                              # mean of two cells at inner faces, 0 at the ends
            f1 = faces[:2] + (1,)
            spread = construct_coefficient_matrix(np.array([[[1.0, 1.0, 1.0, 0.0]]]), shape=(faces, f1))
            pick_T = construct_coefficient_matrix(np.array([[[T_SCALE, 0.0, 0.0, 0.0]]]), shape=((n, n, 1), shape))
            mean = 0.5 * self.h * abs(div)                                   # mean of the two faces of a cell
            parts.append(dict(
                grad=grad, wall=np.asarray(grad_w @ np.ones(int(np.prod(one)))).ravel(), div=div, to_face=to_face,
                dT_face=spread @ to_face @ pick_T, k=np.broadcast_to(np.array([0.0, 0.0, 0.0, k]), faces).ravel(),
                div_k=div @ construct_coefficient_matrix(np.array([[[0.0, 0.0, 0.0, k]]]), shape=faces),
                mean_gas=sum_gas @ mean, mean_T=take_T @ mean))
        # the faces of both directions in one list, four fields per face: one set of matrices for both axes
        rows = lambda key: sp.vstack([A[key] for A in parts], format="csc")
        cols = lambda key: sp.hstack([A[key] for A in parts], format="csc")
        self.ops = {key: rows(key) for key in ("grad", "to_face", "dT_face")}
        self.ops.update({key: cols(key) for key in ("div", "div_k", "mean_gas", "mean_T")})
        self.ops.update({key: np.concatenate([A[key] for A in parts]) for key in ("wall", "k")})
        # the eight local outputs: first four the potentials, last four storage and outflow
        cells = sp.eye_array(n * n, format="csc")
        self._pot, self._store = (sp.kron(cells, sp.csc_array(np.eye(8)[part]), format="csc") for part in (slice(0, 4), slice(4, 8)))
        # perturbation of 1e-8: the unknowns come close to the pole of the water isotherm, where 1e-6 is too coarse
        self.numjac = NumJac(shape_in=shape, shape_out=(n, n, 8), eps_jac=1e-8)
        self.row = np.broadcast_to(1.0 / self.ROWS, shape).ravel()

    def _whole_cell_wall(self, grad, grad_w, faces, ax):
        """Defect: the gradient at the wall taken over a whole cell instead of half a cell."""
        f = np.ones(faces)
        f[(slice(None),) * ax + (-1,)] = 0.5
        half = construct_coefficient_matrix(f, shape=faces)
        return half @ grad, half @ grad_w

    # -- pieces of the residual --------------------------------------------------------------------------------------
    def unpack(self, U):
        """Temperatures (K), pressures of water and CO2 (mbar) and ``V`` (1/s) of a state."""
        c = self.case
        return 293.15 + T_SCALE * U[..., 0], c.p * U[..., 1], c.p * U[..., 2], self.V_SCALE * U[..., 3]

    def _local(self, U, old, dt):
        """Per cell: the four quantities whose gradients drive a flux, then storage and outflow of the four balances."""
        c, sb = self.case, self.case.sorbent
        T, p_w, p_c, V = self.unpack(U)
        gas, q_w, q_c, _ = contents(sb, T, p_w, p_c, c.p)
        y = np.stack([p_w, p_c, c.p - p_w - p_c], axis=-1) / c.p
        out = np.empty(U.shape[:-1] + (8,))
        out[..., :3] = gas if c.form == "density" else y
        out[..., 3] = T
        held = gas + sb.rho_s * np.stack([q_w, q_c, np.zeros_like(q_w)], axis=-1)
        out[..., 4:7] = (held - old["held"]) / dt + 100.0 * c.p * y / (R * T)[..., None] * V[..., None]
        out[..., 7] = (heat_capacity(sb, gas, q_w, q_c) * (T - old["T"])
                       - sb.rho_s * (sb.dh_w * (q_w - old["q_w"]) + sb.dh_c * (q_c - old["q_c"]))) / dt
        return out

    def _fluxes(self, pot, T, T_wall, jac=None):
        """Flux divergence of the four balances and the heat term of Eq. 26, with their Jacobians when ``jac`` = d pot/dU."""
        c = self.case
        a = c.D0 * (1013.0 / c.p) / 310.0**1.5                               # Eq. 11
        m = 1.5 if c.form == "density" else 0.5                              # D, or D times p/(RT)
        a = a if c.form == "density" else a * 100.0 * c.p / R
        A = self.ops
        T_f = A["to_face"] @ T.ravel()
        T_f = np.where(T_f > 0, T_f, 293.15)                                 # ends: no gas flux there, value not used
        gases = np.array([1.0, 1.0, 1.0, 0.0])
        K = np.outer(a * T_f**m, gases).ravel()
        slope = A["grad"] @ pot + A["wall"] * T_wall
        drive = K * slope                                                    # minus the gas fluxes
        res = -(A["div"] @ (drive + A["k"] * slope))
        # heat term: mean over the two faces of a cell of the product (heat flux of the gases) times (slope of T)
        g_T = np.repeat(slope.reshape(-1, 4)[:, 3], 4)
        g_gas = np.repeat(drive.reshape(-1, 4)[:, :3] @ CPM, 4)
        if c.heat_term:
            res -= A["mean_gas"] @ (drive * g_T)
        if jac is None:
            return res, None
        d_slope = A["grad"] @ jac
        dK = np.repeat(a * m * T_f ** (m - 1.0), 4)
        d_drive = _rows(K, d_slope) + _rows(slope * dK, A["dT_face"])
        left, right = A["div"], A["div_k"]
        if c.heat_term:
            left, right = left + _columns(A["mean_gas"], g_T), right + _columns(A["mean_T"], g_gas)
        d_res = -(left @ d_drive + right @ d_slope)
        return res, d_res

    def residual(self, U, old, dt, T_wall):
        """Scaled residual of one implicit Euler step and its Jacobian."""
        L = self._local(U, old, dt)
        if not np.all(np.isfinite(L)):                                       # beyond the pole of the water isotherm
            return np.full(U.size, np.nan), None
        _, J = self.numjac(lambda u: self._local(u, old, dt), U, L)
        d_pot, d_store = self._pot @ J, self._store @ J
        flux, d_flux = self._fluxes(L[..., :4].ravel(), 293.15 + T_SCALE * U[..., 0], T_wall, d_pot)
        return self.row * (L[..., 4:].ravel() + flux), _rows(self.row, d_store + d_flux)

    # -- the march ---------------------------------------------------------------------------------------------------
    def state(self, U):
        """Everything a time step needs to know of the state it starts from."""
        sb = self.case.sorbent
        T, p_w, p_c, _ = self.unpack(U)
        gas, q_w, q_c, _ = contents(sb, T, p_w, p_c, self.case.p)
        held = gas + sb.rho_s * np.stack([q_w, q_c, np.zeros_like(q_w)], axis=-1)
        return dict(T=T, q_w=q_w, q_c=q_c, held=held, gas=gas)

    def start(self):
        """Uniform start state of Eq. 22."""
        c = self.case
        U = np.zeros(self.shape)
        U[..., 0] = (c.T0 - 293.15) / T_SCALE
        U[..., 1], U[..., 2] = c.p_w0 / c.p, c.p_c0 / c.p
        return U

    def wall_at(self, t):
        """Wall temperature (K) at ``t`` seconds, linear between the points of the curve."""
        return np.interp(t, self.wall_t, self.wall_T)

    def times(self, t_end):
        """Step ends (s) up to ``t_end`` (min)."""
        d1, d2 = self.dt
        n1 = int(round(min(self.t_fine, t_end * 60.0) / d1))
        t = d1 * np.arange(1, n1 + 1)
        n2 = int(round(max(t_end * 60.0 - self.t_fine, 0.0) / d2))
        return np.concatenate([t, self.t_fine + d2 * np.arange(1, n2 + 1)])

    def run(self, t_end=180.0, stop=None, minutes_after=0.0):
        """March to ``t_end`` (min), or to ``minutes_after`` the moment ``stop(record)`` holds. Returns a :class:`History`."""
        U, U_old, t_old, d_old, rec, met = self.start(), None, 0.0, 1.0, [], None
        old = self.state(U)
        rec.append(self._record(0.0, U, old, old, 0.0, 0.0))
        for t in self.times(t_end):
            dt, T_w = t - t_old, self.wall_at(t)
            guess = U if U_old is None else U + dt / d_old * (U - U_old)      # straight on, unless that passes the pole
            if not np.all(np.isfinite(self._local(guess, old, dt))):
                guess = U
            sol = newton(self.residual, guess, args=(old, dt, T_w), tol=1e-5, maxfev=40)
            if not sol.success:
                raise RuntimeError(f"no solution of the time step ending at {t:.0f} s: {sol.message}")
            U_old, U, d_old = U, sol.x, dt
            new = self.state(U)
            rec.append(self._record(t, U, new, old, dt, T_w))
            old, t_old = new, t
            if stop is not None and met is None and stop(rec[-1]):
                met = t
            if met is not None and t >= met + 60.0 * minutes_after:
                break
        self.last = U
        return History(self.case, rec)

    def _record(self, t, U, new, old, dt, T_w):
        sb = self.case.sorbent
        T, p_w, p_c, V = self.unpack(U)
        heat = sb.rho_s * (sb.dh_w * (new["q_w"] - old["q_w"]) + sb.dh_c * (new["q_c"] - old["q_c"]))[0, 0]
        water = sb.rho_s * sb.dh_w * (new["q_w"] - old["q_w"])[0, 0]
        stored = (heat_capacity(sb, new["gas"], new["q_w"], new["q_c"]) * (new["T"] - old["T"]))[0, 0]
        cond, out, gas_z = 0.0, np.zeros(3), 0.0
        if dt:
            pot = np.concatenate([np.zeros(self.shape[:2] + (3,)), T[..., None]], axis=-1).ravel()
            q = self.ops["div_k"] @ (self.ops["grad"] @ pot + self.ops["wall"] * T_w)
            cond = float(q.reshape(self.shape)[0, 0, 3]) * dt
            flow = np.stack([p_w, p_c, self.case.p - p_w - p_c], axis=-1) * (100.0 * V / (R * T))[..., None] * dt
            out, gas_z = flow.mean((0, 1)), -flow[0, 0, 0]
        return dict(t=t / 60.0, T=T[0, 0], p_w=p_w[0, 0], p_c=p_c[0, 0], p_air=self.case.p - p_w[0, 0] - p_c[0, 0],
                    p_air_max=float((self.case.p - p_w - p_c).max()), p_air_mean=float((self.case.p - p_w - p_c).mean()),
                    q_w=new["q_w"][0, 0], q_c=new["q_c"][0, 0], held=new["held"].mean((0, 1)), out=out, heat=heat, water=water,
                    stored=stored, cond=cond, gas_z=gas_z)


class History:
    """What a run leaves behind: arrays over the step ends, first entry the start; the centre unless named otherwise."""

    def __init__(self, case, rec):
        self.case = case
        for key in rec[0]:
            setattr(self, key, np.array([r[key] for r in rec]))
        self.T_C = self.T - ZERO_C
        self._curves = {}

    def _curve(self, name, y):
        if name not in self._curves:
            self._curves[name] = PchipInterpolator(self.t, y)
        return self._curves[name]

    def at(self, name, t):
        """Value of a stored quantity at ``t`` (min), monotone cubic between the step ends."""
        return float(self._curve(name, getattr(self, name))(t))

    def passes(self, T_C, name="T_C"):
        """Time (min) at which the centre passes a value for the one time in the run."""
        return one_root(lambda t: self.at(name, t) - T_C, self.t[0], self.t[-1], n_scan=len(self.t))

    def released(self, i, t):
        """Water (``i = 0``), CO2 (1) or air (2) that has left the bed up to ``t`` (min), ml at normal conditions."""
        return float(self._curve(("released", i), (self.held[0, i] - self.held[:, i]) * self.case.volume * ML_N)(t))


def one_root(f, lo, hi, n_scan=64):
    """The single root of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    r = find_roots(f, lo, hi, n_scan=n_scan)["roots"]
    if len(r) != 1:
        raise ValueError(f"{len(r)} roots between {lo:.6g} and {hi:.6g}, expected one")
    return r[0]


# ------------------------------------------------------------------------------------------------- balance by hand
def hand_level(case, p_w=None, p_c=None, c_s=None, dh_w=None, start_dry=False):
    """Standstill temperature (K) of the page's hand balance.

    Sorbent that no conducted heat has reached takes up vapour until it is in equilibrium with it, and keeps the heat.
    Without ``p_c`` the gas is pure vapour at the pump pressure and the CO2 loading stays as it was (CHOSEN); with ``p_w``
    and ``p_c`` the gas is the given one and the CO2 taken up counts as well.
    """
    sb = case.sorbent
    sb = replace(sb, c_s=c_s or sb.c_s, dh_w=dh_w or sb.dh_w)
    p_gas = p_w or case.p
    q_w0 = 0.0 if start_dry else float(sb.water(case.T0, case.p_w0))
    q_c0 = float(sb.co2(case.T0, case.p_w0, case.p_c0))

    def gap(T):
        q_w = float(sb.water(T, p_gas))
        q_c = q_c0 if p_c is None else float(sb.co2(T, p_gas, p_c))
        cap = sb.c_s + M_W * sb.C_w * q_w + M_C * sb.C_c * q_c
        return cap * (T - case.T0) - sb.dh_w * (q_w - q_w0) - sb.dh_c * (q_c - q_c0)

    return one_root(gap, pole(sb, p_gas) + 1e-6, 420.0, 400)


def pole(sb, p_w):
    """Temperature (K) below which the printed water isotherm has no loading at the vapour pressure ``p_w``."""
    return one_root(lambda T: sb.K0 * np.exp(sb.dHK / (R * T)) * p_w / p_vap(T) - 1.0, 260.0, 400.0)


def boiling_point(p):
    """Boiling point of pure water (K) at ``p`` mbar."""
    return one_root(lambda T: p_vap(T) - p, 260.0, 400.0)


def loaded_boiling_point(case):
    """Temperature (K) at which sorbent with its start loading is in equilibrium with vapour at the pump pressure."""
    sb = case.sorbent
    q0 = sb.water(case.T0, case.p_w0)
    return one_root(lambda T: float(sb.water(T, case.p) - q0), pole(sb, case.p) + 1e-6, 420.0, 400)


# --------------------------------------------------------------------------------------------- uniform-gas limit
def uniform_gas(case, wall, t_end, n=10, k_factor=1.0, co2_law=1.0):
    """Limit of a gas with one composition over the whole cross section, integrated with ``scipy`` BDF.

    Unknown are the cell temperatures and the two pressures of the section. No diffusivity appears and nothing is said about
    where the gas leaves the bed. ``k_factor`` and ``co2_law`` spoil this route alone (break table). Returns a function of
    time (min) giving ``(T centre in degC, water released, CO2 released)``, the amounts in ml at normal conditions.
    """
    sb = replace(case.sorbent, co2_law=co2_law * case.sorbent.co2_law)
    h, p, n2 = 0.5 * case.width / n, case.p, n * n
    w_t, w_T = np.asarray(wall[0], float) * 60.0, np.asarray(wall[1], float) + ZERO_C

    def held(T, p_w, p_c):
        gas, q_w, q_c, _ = contents(sb, T, p_w, p_c, p)
        return gas, q_w, q_c

    def parts(T, p_w, p_c):
        """Value and derivatives (complex step) of contents and loadings in T, p_w and p_c."""
        e = 1e-30
        full = np.ones(n2)
        gas, q_w, q_c = held(T, p_w * full, p_c * full)
        d = []
        for dT, dw, dc in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            g, w, c = held(T + 1j * e * dT, (p_w + 1j * e * dw) * full, (p_c + 1j * e * dc) * full)
            d.append((g.imag / e, w.imag / e, c.imag / e))
        return gas, q_w, q_c, d

    def rhs(t, s):
        T, p_w, p_c = s[:n2], s[n2], s[n2 + 1]
        gas, q_w, q_c, d = parts(T, p_w, p_c)
        X = T.reshape(n, n)
        W = np.interp(t, w_t, w_T)
        g0 = np.concatenate([np.zeros((1, n)), np.diff(X, axis=0) / h, (W - X[-1:]) / (h / 2)])
        g1 = np.concatenate([np.zeros((n, 1)), np.diff(X, axis=1) / h, (W - X[:, -1:]) / (h / 2)], axis=1)
        cond = (k_factor * sb.k * (np.diff(g0, axis=0) + np.diff(g1, axis=1)) / h).ravel()
        ads = [sb.rho_s * (sb.dh_w * w + sb.dh_c * c) for _, w, c in d]
        cap = heat_capacity(sb, gas, q_w, q_c) - ads[0]
        T0, Tw, Tc = cond / cap, ads[1] / cap, ads[2] / cap                  # dT/dt = T0 + Tw dp_w/dt + Tc dp_c/dt
        n_T, n_w, n_c = (g + sb.rho_s * np.stack([w, c, 0 * w], axis=-1) for g, w, c in d)
        y = np.array([p_w, p_c, p - p_w - p_c]) / p
        # section balances: d<n_i>/dt = -y_i N, three equations for dp_w/dt, dp_c/dt and N
        A = np.column_stack([(n_w + n_T * Tw[:, None]).mean(0), (n_c + n_T * Tc[:, None]).mean(0), y])
        dp_w, dp_c, _ = np.linalg.solve(A, -(n_T * T0[:, None]).mean(0))
        return np.concatenate([T0 + Tw * dp_w + Tc * dp_c, [dp_w, dp_c]])

    s0 = np.concatenate([np.full(n2, case.T0), [case.p_w0, case.p_c0]])
    sol = solve_ivp(rhs, (0.0, 60.0 * t_end), s0, method="BDF", rtol=1e-6, atol=1e-6, max_step=60.0, dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)

    def mean_held(s):
        gas, q_w, q_c = held(s[:n2], np.full(n2, s[n2]), np.full(n2, s[n2 + 1]))
        return np.array([gas[:, 0].mean() + sb.rho_s * q_w.mean(), gas[:, 1].mean() + sb.rho_s * q_c.mean()])

    first = mean_held(s0)

    def at(t):
        s = sol.sol(60.0 * t)
        return (s[0] - ZERO_C, *((first - mean_held(s)) * case.volume * ML_N))

    return at


def square_centre(t, T0, T_w, k, heat_cap, width, x=0.0, terms=40):
    """Temperature of a square bar with a stepped wall at ``x`` from both symmetry planes: the product of two slab solutions."""
    j = 2 * np.arange(terms) + 1
    S = 4.0 / np.pi * np.sum((-1.0) ** (j // 2) / j * np.cos(j * np.pi * x / width) * np.exp(-((j * np.pi) ** 2) * k * t / (heat_cap * width**2)))
    return T_w - (T_w - T0) * S**2


# ------------------------------------------------------------------------------------------------- readings of a run
def air_out(h, share=0.01):
    """``(time in min, centre temperature in degC)`` when the air at the centre is down to ``share`` of the pump pressure."""
    t = h.passes(share * h.case.p, "p_air")
    return t, h.at("T_C", t)


def run_to_air_out(case, wall, n=10, t_end=45.0, minutes_after=0.5, **kw):
    """Run that ends ``minutes_after`` the air at the centre is down to 1 % of the pump pressure."""
    return BedModel(case, wall, n=n, **kw).run(t_end, stop=lambda r: r["p_air"] < 0.009 * case.p, minutes_after=minutes_after)


def run_to_hot(case, wall, T_C=82.5, n=10, t_end=150.0, **kw):
    """Run that ends when the centre has reached ``T_C`` (degC)."""
    return BedModel(case, wall, n=n, **kw).run(t_end, stop=lambda r: r["T"] > T_C + ZERO_C)


def text_values(h):
    """The quantities for which the paper's text prints a number for run M3."""
    flow = np.diff(h.out[:, 0].cumsum()) * h.case.volume * ML_N / np.diff(h.t)          # ml/min of water, per step
    k = int(np.argmax(flow))                                                            # a step: resolved to the step length
    gas = h.out[1:, 1] + h.out[1:, 2]
    pure = h.out[1:, 1] > 0.99 * gas
    try:
        t_air = h.passes(1e-3, "p_air")
    except ValueError:
        t_air = float(h.t[-1])                                                          # not within the run
    return dict(level=float(h.T_C[h.t <= 20.0].max()), p_c=float(h.p_c[-1]), p_w=float(h.p_w[-1]), co2=h.released(1, h.t[-1]),
                peak=float(flow[k]), t_peak=0.5 * float(h.t[k] + h.t[k + 1]), recovery=float(h.out[1:, 1][pure].sum() / h.out[1:, 1].sum()),
                t_air=t_air)


def conduction_share(h, t=7.0):
    """Conducted heat over conducted heat plus heat of adsorption, centre cell, from the start to ``t`` min."""
    i = h.t <= t + 1e-9
    return float(h.cond[i].sum() / (h.cond[i].sum() + h.heat[i].sum()))


def time_of_co2(h, share=0.95):
    """Time (min) at which ``share`` of the CO2 that leaves in the whole run has left."""
    total = h.released(1, h.t[-1])
    return one_root(lambda t: h.released(1, t) - share * total, 0.0, h.t[-1], n_scan=200)


def crossings(h, levels):
    """Times (min) at which the centre passes each of ``levels`` (degC)."""
    return np.array([h.passes(T) for T in levels])


def scaled_wall(wall, T_end):
    """The wall curve stretched from its start to another final temperature (degC)."""
    T = np.asarray(wall[1], float)
    return wall[0], T[0] + (T - T[0]) * (T_end - T[0]) / (T[-1] - T[0])


# ------------------------------------------------------------------------ the numbers of the page, as functions of the runs
NINE = [(p, rh) for p in (25.0, 62.0, 100.0) for rh in (0.4, 0.583, 0.8)]


def numbers_run(R):
    """Run M3 against the text, the heat budget of the centre and the origin of its early water."""
    h = R["M3"]
    b = {f"c1_{k}": v for k, v in text_values(h).items()}
    b["c5_share"] = conduction_share(h)
    for what in ("cond", "water"):
        total = np.cumsum(getattr(h, what)) / 1e3                                        # kJ per m3 of bed
        for t in (7, 20, 30, 40):
            b[f"c14_{what}_{t}"] = float(np.interp(t, h.t, total))
    i = h.t <= 7.0 + 1e-9
    zero = R["D zero"]
    cum = lambda g, t: float(np.interp(t, g.t, np.cumsum(g.cond))) / 1e6                   # conducted heat, MJ per m3 of bed
    b["c9_cond_80"], b["c9_cond_80_zero"] = cum(h, h.passes(80.0)), cum(zero, zero.passes(80.0))
    b["c9_cond_30"], b["c9_cond_30_zero"] = cum(h, 30.0), cum(zero, 30.0)
    b["c9_cond_80_gap"] = abs(b["c9_cond_80"] - b["c9_cond_80_zero"]) / b["c9_cond_80"]
    b["c16_z_share"] = float(h.gas_z[i].sum() / (h.case.sorbent.rho_s * (h.q_w[i][-1] - h.q_w[0])))
    b["c1_leaves"] = h.passes(43.0)
    b["c1_enters"] = h.passes(41.0)
    b["c1_band"] = b["c1_leaves"] - b["c1_enters"]
    b["c20_released"] = h.released(1, b["c1_leaves"]) / h.released(1, h.t[-1])             # share of the CO2 of the run that has left when the centre passes 43 degC
    b["c20_co2"] = h.at("q_c", b["c1_leaves"]) / h.q_c[0]                                  # CO2 loading of the centre then, over its start loading
    b["c20_water"] = h.at("q_w", b["c1_leaves"]) / h.q_w[0]                                # water loading of the centre then, over its start loading
    b["c13_closure"] = float(np.abs(h.out.sum(0) - (h.held[0] - h.held[-1])).max() / h.held[0].max())
    b["q_leaves"] = h.at("q_w", b["c1_leaves"])
    return b


def numbers_hand(R, **hand):
    """Hand balance at Table 1 and in the scans; ``hand`` spoils the balance (see :func:`hand_level`)."""
    base = Case()
    lev = lambda c, **k: hand_level(c, **{**hand, **k}) - ZERO_C
    b = {"c3_level": lev(base)}
    gap = {k: lev(R["air", k].case) - air_out(R["air", k])[1] for k in R["scan"]}
    b["gaps"] = gap
    nine = [gap[(p, rh, 20.0)] for p, rh in NINE]
    b["c2_min"], b["c2_max"] = min(nine), max(nine)
    b["c15_cold"] = [gap[62.0, 0.583, 10.0], gap[62.0, 0.4, 10.0]]
    b["c15_cold_100"] = gap[100.0, 0.4, 10.0]
    b["c15_warm"] = gap[62.0, 0.583, 30.0]
    high = [gap[k] for k in gap if k[0] > 100.0]
    b["c15_high_min"], b["c15_high_max"] = min(high), max(high)
    h = R["air", (100.0, 0.2, 20.0)]
    t, T = air_out(h)
    b["c15_rise"] = h.at("T_C", t + 10.0) - T
    cool = R["cool"]                                  # 100 mbar, 40 %, wall to 60 degC: the hand level against the middle
    b["c19_hand"] = lev(cool.case)
    r = find_roots(lambda t: cool.at("T_C", t) - b["c19_hand"], 0.0, cool.t[-1], n_scan=len(cool.t))["roots"]
    b["c19_pass"] = float(r[0]) if len(r) == 1 else float(cool.t[-1])                        # not within the run
    b["c19_after"] = cool.at("T_C", cool.t[-1]) - b["c19_hand"]                            # at the end of the run, 80 min
    b["c18_dp"] = (lev(replace(base, p=63.0)) - lev(replace(base, p=61.0))) / 2
    b["c18_drh"] = (lev(replace(base, p_w0=humid(0.593))) - lev(replace(base, p_w0=humid(0.573)))) / 2
    return b


def sag(h, T_C=43.0):
    """Lowest centre temperature (degC) from 10 min until the centre passes ``T_C``."""
    i = (h.t >= 10.0) & (h.t <= h.passes(T_C))
    return float(h.T_C[i].min())


def numbers_level(R):
    """Spread of the start of the standstill over the runs of ``R["vary"]``; its end and its sag over ``R["end"]``."""
    at = {k: air_out(h) for k, h in R["vary"].items()}
    T = [v[1] for v in at.values()]
    end = {k: h.passes(43.0) for k, h in R["end"].items()}
    low = {k: sag(h) for k, h in R["end"].items()}
    first = end["as printed"]
    sooner = first - max(end[k] for k in ("wall to 110 °C", "width 36 mm", "conductivity 89 mW/m/K"))
    return dict(at=at, end=end, low=low, c4_spread=max(T) - min(T), c4_low=min(T), c4_high=max(T), c4_sooner=sooner,
                c4_sag=low["wall to 75 °C"] - low["wall to 110 °C"])


def numbers_measured(R, meas, drawn, level, shift=0.0):
    """Centre temperature measured in run M3 against the model and the hand level; ``shift`` (K) spoils the thermometer."""
    h = R["M3"]
    t, T = np.asarray(meas[0], float), np.asarray(meas[1], float) + shift
    f, g = PchipInterpolator(t, T), PchipInterpolator(*drawn)
    flat = (t >= 10.0) & (t <= 32.0)
    enter = one_root(lambda x: float(f(x)) - 41.0, 0.0, 15.0)
    b = dict(c6_low=float(T[flat].min()), c6_high=float(T[flat].max()), c6_enter=enter,
             c6_leave=one_root(lambda x: float(f(x)) - 43.0, 15.0, 60.0), c6_t80=one_root(lambda x: float(f(x)) - 80.0, 60.0, 150.0),
             c6_model=float(max(abs(h.at("T_C", a) - b) for a, b in zip(t[flat], T[flat]))))
    b["c6_band"] = b["c6_leave"] - enter
    b["c6_over_min"], b["c6_over_max"] = level - b["c6_high"], level - b["c6_low"]
    meet = find_roots(lambda x: h.at("T_C", x) - float(f(x)), 45.0, 70.0)["roots"]
    if len(meet) == 1:
        b["c6_cross"] = float(f(meet[0]))
    b["c6_drawn_rms"] = float(np.sqrt(np.mean([(h.at("T_C", a) - float(g(a))) ** 2 for a in range(8, 171, 2)])))
    return b


def numbers_diffusion(R, levels, drawn):
    """Gaps between the curves of Fig. S7 in both forms of the law; ``drawn`` holds the digitised times for D = 0, D0, 2 D0."""
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    zero = R["D zero"]
    t0 = crossings(zero, levels)
    b, curves = {}, {}
    for form in ("density", "fraction"):
        one, two = R[form, 1.0], R[form, 2.0]
        t1, t2 = crossings(one, levels), crossings(two, levels)
        curves[form] = (t1 - t0, t2 - t1)
        b[f"c7_{form}"] = rms(t2 - t1 - (drawn[2] - drawn[1]))
        b[f"c7_zero_{form}"] = rms(t1 - t0 - (drawn[1] - drawn[0]))
        b[f"c9_delay_{form}"] = one.passes(80.0) - zero.passes(80.0)
        b[f"c9_co2_{form}"] = one.released(1, 150.0) / zero.released(1, 150.0) - 1.0
        t80 = [R[form, f].passes(80.0) for f in (0.5, 1.0, 2.0)]
        b[f"c8_{form}"] = max(t80) - min(t80)
    b["c7_no_term"] = abs(R["no term", 2.0].passes(80.0) - R["no term", 1.0].passes(80.0))
    b["curves"] = curves
    return b


def numbers_width(R, widths, drawn):
    """Time to 95 % of the CO2 for four widths, and the square law of a stepped wall."""
    t = [time_of_co2(R["width", w]) for w in widths]
    b = {f"c10_t{w:.0f}": x for w, x in zip(widths, t)}
    b["c10_gap"] = float(np.max(np.abs(np.array(t) - drawn)))
    b["c10_square"] = abs(R["square"][0].passes(80.0) / R["square"][1].passes(80.0) - 4.0)
    return b


def numbers_numerics(R):
    """Second route, conduction alone, grid ladder and step."""
    f, u = R["fraction", 4.0], R["uniform"]
    b = {"c11_T": max(abs(f.at("T_C", t) - u(t)[0]) for t in (7.0, 20.0, 30.0))}
    b["c11_t80"] = abs(f.passes(80.0) - one_root(lambda t: u(t)[0] - 80.0, 40.0, 110.0))
    b["c11_co2"] = abs(R["fraction", 1.0].released(1, 150.0) / u(150.0)[2] - 1.0)
    i = R["inert"]
    sb, T_w = i.case.sorbent, R["T_step"] + ZERO_C
    b["c11_inert"] = max(abs(i.at("T_C", t) + ZERO_C - square_centre(60 * t, i.case.T0, T_w, 0.0445, sb.rho_s * sb.c_s, i.case.width, 0.0018))
                         for t in (10.0, 20.0, 30.0))
    b["ladder"] = {n: (h.at("T_C", 7.0), h.at("T_C", 30.0), h.passes(80.0), h.released(1, 75.0)) for n, h in R["ladder"].items()}
    t80 = [v[2] for v in b["ladder"].values()]
    study = observed_orders(lambda n: b["ladder"][n][2], tuple(b["ladder"]))
    b["c12_order"], b["limit_cells"] = float(study["orders"][0]), float(study["extrapolated"])
    # implicit Euler is first order in the step: the run on half the step gives the shift to zero step
    b["limit_t80"] = b["limit_cells"] - 2.0 * (R["coarse step"].passes(80.0) - R["M3"].passes(80.0))
    b["c12_change"] = abs(t80[2] - t80[1])
    top = lambda h: float(h.T_C[h.t <= 20.0].max())
    b["c12_level"] = abs(top(R["M3"]) - top(R["coarse step"]))
    return b


# --------------------------------------------------------------------------------------------------------- for reuse
def standstill(p, T_load, p_w_load, water_loading, dh_w, c_s, q_co2=0.0, C_w=4190.0, C_c=2000.0):
    """Temperature (degC) at which the middle of a humid bed stands still under vacuum, by the hand balance.

    Parameters
    ----------
    p : float
        Pressure in the bed during desorption (mbar).
    T_load, p_w_load : float
        Temperature (degC) and water pressure (mbar) of the air the sorbent was loaded with.
    water_loading : callable
        ``water_loading(T, p_w)`` in mol/kg, ``T`` in K and ``p_w`` in mbar; nan where the isotherm has no value.
    dh_w, c_s : float
        Heat of adsorption of water (J/mol, positive; 2e4 to 2e5) and heat capacity of the dry sorbent (J/kg/K; 300 to 1e4).
    q_co2 : float, optional
        CO2 loading, taken as unchanged; the loading must be in mol/kg of dry sorbent (not g/g); ``C_w`` and ``C_c`` are heat capacities of adsorbed water and CO2 (J/kg/K).

    Raises
    ------
    ValueError
        For impossible inputs, and when the vapour at ``p`` would not be taken up by the loaded sorbent.

    Warns
    -----
    UserWarning
        Outside the tested range, and when ``water_loading`` at the loading state is outside 0.5 to 30 (a unit other than mol/kg).
    """
    T0 = T_load + ZERO_C
    if min(p, p_w_load) <= 0 or q_co2 < 0 or not 250.0 < T0 < 373.0:
        raise ValueError("pressures must be positive, q_co2 (mol/kg of dry sorbent) not negative, T_load a loading temperature in degC")
    if not 2e4 < dh_w < 2e5:
        raise ValueError(f"dh_w = {dh_w:g} is not a heat of adsorption in J/mol (expected 2e4 to 2e5; kJ/mol must be multiplied by 1000)")
    if not 300.0 < c_s < 1e4:
        raise ValueError(f"c_s = {c_s:g} is not a heat capacity in J/kg/K (expected 300 to 1e4; kJ/kg/K must be multiplied by 1000)")
    if p_w_load >= p_vap(T0):
        raise ValueError("the loading air cannot hold that much water: p_w_load is at or above the vapour pressure at T_load")
    if p <= p_w_load:
        raise ValueError("no standstill of this kind: the pump pressure is not above the water pressure of the loading air, so the "
                         "loaded sorbent takes up no vapour")
    if not (25.0 <= p <= 100.0 and 19.5 <= T_load <= 21.0 and 0.4 <= p_w_load / p_vap(T0) <= 0.8):
        warnings.warn("outside the tested range (25 to 100 mbar, loaded at 19.5 to 21 degC from air of 40 to 80 % humidity)", stacklevel=2)
    q0 = float(water_loading(T0, p_w_load))
    if not np.isfinite(q0):
        raise ValueError("the isotherm has no value at the loading state")
    if not 0.5 <= q0 <= 30.0:
        warnings.warn(f"the isotherm gives {q0:g} at the loading state; mol per kg of dry sorbent is expected, and most sorbents lie between 0.5 and 30 "
                      "(an isotherm in kg/kg or g/kg does not)", stacklevel=2)

    def gap(T):
        q = float(water_loading(T, p))
        return (c_s + M_W * C_w * q + M_C * C_c * q_co2) * (T - T0) - dh_w * (q - q0)

    lo, hi = T0, T0 + 150.0
    if not np.isfinite(gap(lo)):                       # move up to where the isotherm starts to have a value
        grid = np.linspace(lo, hi, 1501)
        first = next((i for i, T in enumerate(grid) if np.isfinite(gap(T))), None)
        if first is None:
            raise ValueError("the isotherm has no value at the pump pressure")
        a, b = grid[first - 1], grid[first]
        while b - a > 1e-9:
            m = 0.5 * (a + b)
            a, b = (a, m) if np.isfinite(gap(m)) else (m, b)
        lo = b
    return one_root(gap, lo, hi, 400) - ZERO_C
