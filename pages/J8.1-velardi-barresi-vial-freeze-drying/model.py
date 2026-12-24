"""Primary freeze-drying in a glass vial after Velardi and Barresi (2008).

Three models with one parameter set, :class:`Vial` (SI units, height ``z`` from the vial top, front at ``z = H``):

- :class:`WallSolution`: temperatures of product and glass at a fixed front, steady (the paper's simplified model II),
  as one 6 x 6 linear system per front height;
- :func:`quasi_steady_drying`: the front moves through these steady states (model II), or through the one-coefficient
  resistance chain without glass (model I);
- :class:`FrontFixedVial`: the transient four-field model on two front-fixed layers, with pymrm operators.

Heat fluxes are per product cross-section. No plotting and no data loading here.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sps
from numpy.polynomial import chebyshev, legendre
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from pymrm import BlockLayout, construct_convflux_upwind, construct_div, construct_grad, newton
from pymrm.checks import find_roots

R_GAS = 8314.46     # J/kmol/K
M_WATER = 18.015    # kg/kmol
T_REF = 273.156     # K, as printed in Table 1


def p_ice(T, bracket="repaired", xp=np):
    """Vapour pressure of ice in Pa, Table 1.

    Parameters
    ----------
    T : float or numpy.ndarray
        Temperature, K.
    bracket : {'repaired', 'printed'}
        Last bracket ``1 - T/273.156`` (repaired) or ``1 - 273.156/T`` (as printed). The value is in bar in both
        cases, converted here to Pa.
    xp : module
        ``numpy`` for arrays, ``math`` for a fast scalar.
    """
    last = 1 - T / T_REF if bracket == "repaired" else 1 - T_REF / T
    return 1e5 * xp.exp(-20.9470 * (T_REF / T - 1) - 3.56654 * xp.log(T_REF / T) + 2.0189 * last - 5.0983)


def latent_heat(T, bracket="repaired"):
    """Heat of sublimation in J/kg from :func:`p_ice` by Clausius-Clapeyron, analytic derivative."""
    d_last = -1 / T_REF if bracket == "repaired" else T_REF / T**2
    return R_GAS * T**2 / M_WATER * (20.9470 * T_REF / T**2 + 3.56654 / T + 2.0189 * d_last)


@dataclass(frozen=True)
class Vial:
    """Inputs of Table 3, cases 1 and 2. Sources and choices are listed on the page.

    ``ring``, ``caps`` and ``dry`` are 1 in the model. They scale the shelf coefficient of the glass ring, all heat
    capacities, and the heat that reaches the front through the dried layer.
    """

    Kv: float = 17.68           # shelf coefficient, W/m2/K, per own area of product and of ring (p. 19)
    L: float = 8e-3             # product height, m (Table 3)
    Ri: float = 7.125e-3        # inner radius, m
    d: float = 1e-3             # wall thickness, m
    kII: float = 2.3            # frozen layer, W/m/K
    kI: float = 5.192e-4 * 15 + 3.9806e-2   # dried layer at 15 Pa, W/m/K
    lg: float = 1.0041          # glass, W/m/K
    rho_II: float = 917.0       # frozen product, kg/m3
    rho_I: float = 252.0        # dried product, effective, kg/m3
    cp_I: float = 1679.3        # J/kg/K
    cp_II: float = 1967.8       # J/kg/K
    cp_gas: float = 1616.6      # J/kg/K
    rho_gl: float = 2230.0      # glass, kg/m3, CHOSEN
    cp_gl: float = 830.0        # glass, J/kg/K, CHOSEN
    dHs: float = 2840.3e3       # heat of sublimation, J/kg
    c1: float = 1.5e-5          # Knudsen constant of the dried layer
    kappa: float = 6.75e-11     # permeability constant of the dried layer
    visc: float = 8e-6          # vapour viscosity, Pa s, CHOSEN
    p_c: float = float(p_ice(230.75))       # water vapour pressure in the chamber, Pa, CHOSEN
    Ts0: float = 230.75         # shelf at the start, K
    Ts1: float = 268.15         # shelf after the ramp, K
    t_ramp: float = 3 * 3600.0  # s
    ring: float = 1.0
    caps: float = 1.0
    dry: float = 1.0

    @property
    def area_ratio(self):
        """Outer over inner cross-section of the vial."""
        return ((self.Ri + self.d) / self.Ri) ** 2

    @property
    def ice_share(self):
        """Weight a_II of Table 4: share of the axial conductance that the ice has beside the glass."""
        return 1 / (1 + self.lg * (self.area_ratio - 1) / self.kII)

    def shelf(self, t):
        """Shelf temperature, K."""
        return self.Ts0 + (self.Ts1 - self.Ts0) * min(t / self.t_ramp, 1.0)

    def exchange(self, k):
        """Product-glass coefficient of Eqs. 15 and 20, W/m2/K of inner wall."""
        return 1 / (self.d / self.lg + self.Ri / k)

    def flux_times_height(self, T, xp=np):
        """Vapour flux times dried height, N H in kg/m/s (Eqs. 46, 47), and its derivative to the front temperature."""
        p = p_ice(T, xp=xp)
        dp = p * (20.9470 * T_REF / T**2 + 3.56654 / T - 2.0189 / T_REF)
        a = M_WATER / (R_GAS * T)
        knudsen = self.c1 * xp.sqrt(R_GAS * T / M_WATER)
        k1 = knudsen + self.kappa / self.visc * 0.5 * (p + self.p_c)
        dk1 = 0.5 * knudsen / T + self.kappa / self.visc * 0.5 * dp
        J = a * k1 * (p - self.p_c)
        return J, -J / T + a * dk1 * (p - self.p_c) + a * k1 * dp


# --- steady wall model at a fixed front ------------------------------------------------------------------------------

class WallSolution:
    """Steady temperatures of product and glass at front heights ``H`` (model II of the paper).

    In each layer the difference ``D = T - Tg`` obeys ``D'' = alpha^2 D`` and ``W = g T + r Tg`` is linear, with
    ``r = 2 h/(Ri k)`` and ``g = 2 h Ri/((Re^2 - Ri^2) lg)``. The six constants follow from the conditions at the front
    and at the bottom; the top is insulated. Temperatures are scaled: 0 is the shelf, 1 the front.

    Attributes
    ----------
    U_ice : numpy.ndarray
        Heat that reaches the front through the ice per kelvin between shelf and front, W/m2/K (condition of model II).
    U_front : numpy.ndarray
        The same with the heat through the dried layer (front balance of the detailed model, Eq. 29).
    bottom, bottom_glass : numpy.ndarray
        Scaled temperatures of product and glass at ``z = L``.
    Kv_eq57, Kv_heat : numpy.ndarray
        Coefficient of Eq. 57 (temperature drop over the ice) and of the total heat, ``U_front/(Ts - TB)``.
    """

    def __init__(self, vial, H):
        H = np.atleast_1d(np.asarray(H, float))
        v, Lf = vial, vial.L - H
        ring_area = v.area_ratio - 1
        terms = []
        for k in (v.kI, v.kII):
            h = v.exchange(k)
            r, g = 2 * h / (v.Ri * k), 2 * h / (v.Ri * ring_area * v.lg)
            terms.append((r, g, r + g, math.sqrt(r + g)))
        (r1, g1, s1, a1), (r2, g2, s2, a2) = terms
        e = np.exp(-a2 * Lf)
        t1 = a1 * np.tanh(a1 * H)
        one, zero = np.ones_like(H), np.zeros_like(H)
        # unknowns: D_I(H), W_I, a and b of D_II = a exp(-a2 x) + b exp(-a2 (Lf - x)), W_II(0), dW_II/dx; x = z - H
        KvR = v.Kv * v.ring
        rows = [
            [r1 / s1 * one, one / s1, zero, zero, zero, zero],                                  # T_I(H) = 1
            [zero, zero, r2 / s2 * one, r2 / s2 * e, one / s2, zero],                           # T_II(H) = 1
            [-g1 / s1 * one, one / s1, g2 / s2 * one, g2 / s2 * e, -one / s2, zero],            # Tg continuous
            [-g1 / s1 * t1, zero, -g2 / s2 * a2 * one, g2 / s2 * a2 * e, zero, -one / s2],      # dTg/dz continuous
            [zero, zero, r2 / s2 * e * (v.Kv - v.kII * a2), r2 / s2 * (v.Kv + v.kII * a2) * one,      # kII T' = -Kv T
             v.Kv / s2 * one, (v.kII + v.Kv * Lf) / s2],
            [zero, zero, -g2 / s2 * e * (KvR - v.lg * a2), -g2 / s2 * (KvR + v.lg * a2) * one,      # lg Tg' = -ring Kv Tg
             KvR / s2 * one, (v.lg + KvR * Lf) / s2],
        ]
        A = np.moveaxis(np.array(rows), -1, 0)
        rhs = np.tile(np.array([1.0, 1.0, 0, 0, 0, 0])[:, None], (H.size, 1, 1))
        D1, _, a, b, W, S = np.linalg.solve(A, rhs)[..., 0].T
        self.U_ice = -v.kII * (S + r2 * a2 * (-a + b * e)) / s2
        self.U_front = self.U_ice + v.dry * v.kI * r1 / s1 * t1 * D1
        self.bottom = (W + S * Lf + r2 * (a * e + b)) / s2
        self.bottom_glass = (W + S * Lf - g2 * (a * e + b)) / s2
        self.shelf_heat = v.Kv * self.bottom + KvR * ring_area * self.bottom_glass
        self.Kv_eq57 = v.kII / Lf * (1 - self.bottom) / self.bottom
        self.Kv_heat = self.U_front / self.bottom


def mean_coefficients(vial, n=40):
    """Means over the front height of ``Kv_eq57`` and ``Kv_heat`` (Gauss-Legendre)."""
    x, w = legendre.leggauss(n)
    s = WallSolution(vial, vial.L * (1 + x) / 2)
    return float(w @ s.Kv_eq57) / 2, float(w @ s.Kv_heat) / 2


# --- quasi-steady drying ---------------------------------------------------------------------------------------------

def _front_temperature(vial, U, H, Ts, xp=np):
    """Front temperature from ``dHs N = U (Ts - Ti)``: Newton from above on an increasing, convex function."""
    T = Ts if xp is math else np.full_like(H, Ts)
    for _ in range(60):
        J, dJ = vial.flux_times_height(T, xp)
        step = (vial.dHs * J - U * (Ts - T) * H) / (vial.dHs * dJ + U * H)
        T = T - step
        if (abs(step) if xp is math else np.abs(step).max()) < 1e-10:
            return T
    raise RuntimeError("front temperature did not converge")


def _conductance(v, model):
    """Heat to the front per kelvin between shelf and front as a function of ``H``, for arrays or (``math``) scalars."""
    if model == "I":
        return lambda H, xp=np: 1 / (1 / v.Kv + (v.L - H) / v.kII)
    n = 96                                                  # Chebyshev nodes over the product height
    x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    s = WallSolution(v, v.L * (1 + x) / 2)
    coef = chebyshev.chebfit(x, s.U_ice if model == "II" else s.U_front, n - 1)
    backwards = coef[::-1].tolist()

    def U(H, xp=np):
        y = 2 * H / v.L - 1
        if xp is np:
            return chebyshev.chebval(y, coef)
        b1 = b2 = 0.0                                       # Clenshaw recurrence, scalar
        for c in backwards:
            b1, b2 = c + 2 * y * b1 - b2, b1
        return b1 - y * b2
    return U


def _maximum(f, grid):
    """Values of ``f`` on ``grid`` and its maximum: the end value, or an interior maximum refined between its neighbours."""
    y = np.array([f(x) for x in grid])
    k = int(np.argmax(y))
    if not 0 < k < grid.size - 1:
        return y, float(y[k])
    if np.count_nonzero(np.diff(np.sign(np.diff(y)))) != 1:
        raise RuntimeError("more than one extremum of the front temperature")
    best = minimize_scalar(lambda x: -f(x), bounds=(grid[k - 1], grid[k + 1]), method="bounded",
                           options=dict(xatol=1e-7 * (grid[-1] - grid[0])))
    return y, -float(best.fun)


def quasi_steady_drying(vial, model="IIb", h0=0.0, h1=1.0, rtol=1e-10):
    """Drying time and highest front temperature when all temperature profiles are steady.

    Parameters
    ----------
    vial : Vial
    model : {'I', 'II', 'IIb'}
        ``I``: one coefficient ``Kv``, no glass (Eqs. 54, 55). ``II``: glass wall, front fed through the ice only (the
        paper's model II). ``IIb``: as II with the heat through the dried layer (Eq. 29).
    h0, h1 : float
        First and last front height as a fraction of ``L``.

    Returns
    -------
    dict
        ``time`` (h), ``Tmax`` (K), ``curve`` (callable: time in h to front height / L and front temperature).
    """
    v = vial
    U = _conductance(vial, model)
    start = find_roots(lambda T: float(p_ice(T)) - v.p_c, 180.0, 272.0, n_scan=50, xtol=1e-12)["roots"]
    if len(start) != 1:
        raise RuntimeError("no single start temperature")
    t0 = 0.0 if v.Ts0 >= start[0] else (start[0] - v.Ts0) / (v.Ts1 - v.Ts0) * v.t_ramp
    if v.Ts1 <= start[0]:
        raise ValueError("the shelf never drives sublimation")
    melt = v.dHs * (v.rho_II - v.rho_I)

    def front(t, h):
        H, Ts = max(h, 0.0) * v.L, v.shelf(t)
        u = U(H, math)
        T = _front_temperature(v, u, H, Ts, math)
        return T, u * (Ts - T) / (melt * v.L)

    def done(t, y):
        return y[0] - h1
    done.terminal = True
    ramp = solve_ivp(lambda t, y: [front(t, y[0])[1]], (t0, v.t_ramp), [h0], method="DOP853", events=done,
                     rtol=rtol, atol=1e-13, dense_output=True)
    if ramp.status < 0:
        raise RuntimeError(ramp.message)
    t_ramp = np.linspace(t0, ramp.t[-1], 60)

    def ramp_T(t):
        return front(t, ramp.sol(t)[0])[0]
    T_ramp, T_ramp_max = _maximum(ramp_T, t_ramp)
    if ramp.status == 1:                                    # dry before the shelf reaches its plateau
        return dict(time=float(ramp.t[-1]) / 3600, Tmax=T_ramp_max, curve=None)

    # plateau: the front temperature depends on H alone, so the time is a quadrature in H
    ha = float(ramp.y[0, -1])
    x, w = legendre.leggauss(40)

    def plateau_T(h):
        H = np.atleast_1d(h) * v.L
        return _front_temperature(v, U(H), H, v.Ts1)

    def plateau_time(h):
        s = ha + (h - ha) * (1 + x) / 2
        return melt * v.L * (h - ha) / 2 * float(np.sum(w / (U(s * v.L) * (v.Ts1 - plateau_T(s)))))
    grid = np.linspace(ha, h1, 201)
    T, T_max = _maximum(lambda h: float(plateau_T(h)[0]), grid)

    def curve():
        """Time (h), front height / L and front temperature along the run."""
        return (np.r_[t_ramp, [v.t_ramp + plateau_time(h) for h in grid[1:]]] / 3600,
                np.r_[[ramp.sol(t)[0] for t in t_ramp], grid[1:]], np.r_[T_ramp, T[1:]])
    return dict(time=float(v.t_ramp + plateau_time(h1)) / 3600, Tmax=max(T_ramp_max, T_max), curve=curve)


# --- transient model on front-fixed layers ---------------------------------------------------------------------------

class FrontFixedVial:
    """Transient product and glass temperatures above and below the moving front (Eqs. 14, 19, 29 to 31, 34 to 38).

    Each layer has its own coordinate ``xi`` in [0, 1]: ``z = xi H`` above the front, ``z = H + xi (L - H)`` below it.
    The face temperatures at the front and at the bottom are unknowns, so every operator on ``xi`` is constant and is
    assembled once. The equations are then a sum of constant matrices times scalars that depend on the front height and
    on the front temperature only, which gives the exact Jacobian.

    Parameters
    ----------
    vial : Vial
    n : int
        Cells per layer and field.
    wall : bool
        ``False`` cuts the heat exchange between product and glass (case 1 of Table 3).
    """

    FACES = ("front", "front_glass", "bottom", "bottom_glass", "height")

    # field: (layer, face unknowns at xi = 0 and xi = 1); None is the insulated top
    FIELDS = {"dry": ("dry", (None, "front")), "dry_glass": ("dry", (None, "front_glass")),
              "ice": ("ice", ("front", "bottom")), "ice_glass": ("ice", ("front_glass", "bottom_glass"))}

    def __init__(self, vial, n=20, wall=True):
        v = self.vial = vial
        self.n = n
        self.x_f = np.linspace(0, 1, n + 1)
        self.layout = lay = BlockLayout({**{name: (n, 1) for name in self.FIELDS},
                                         **{name: (1, 1) for name in self.FACES}}, axis=0)
        self.div = construct_div((n, 1), self.x_f, nu=0)            # nu = 0: Cartesian along the height
        ring_area = v.area_ratio - 1
        glass = (v.rho_gl * v.cp_gl * ring_area, v.lg * ring_area)
        layers = {"dry": self._layer("dry", (v.rho_I * v.cp_I, v.kI), glass, self.x_f, wall),
                  "ice": self._layer("ice", (v.rho_II * v.cp_II, v.kII), glass, 1 - self.x_f, wall)}
        dry, ice = layers["dry"], layers["ice"]
        # vapour carries heat towards z = 0
        vapour = -self._cells(v.cp_gas * self._on_state(self._central(np.ones(n + 1)), "dry"), "dry")
        shelf = {"bottom": v.Kv, "bottom_glass": v.Kv * v.ring * ring_area}
        robin = sum(lay.place(np.array([[K]]), row, row) for row, K in shelf.items())
        self.matrices = [dry["store"], ice["store"], dry["conduct"], ice["conduct"], dry["exchange"], ice["exchange"],
                         dry["swept"] + ice["swept"], vapour, robin]
        self.shelf_vector = np.zeros(lay.size)
        for row, K in shelf.items():
            lay.put(self.shelf_vector, row, K)
        self.i_front = int(lay.index("front").item())
        self.i_height = int(lay.index("height").item())
        self.scale = np.full(lay.size, 100.0)                       # K; the front height is scaled with L
        self.scale[self.i_height] = 1.0

    def _on_state(self, build, name):
        """Face operator of field ``name`` on the whole state: cells plus the face unknowns at its two ends.

        ``build(bc, shapes_d)`` returns a pymrm operator and its two boundary parts.
        """
        insulated = {"a": 1, "b": 0, "d": 0}                        # dT/dz = 0 at the top
        given = {"a": 0, "b": 1, "d": 1}                            # T = face unknown, passed through shapes_d
        ends = self.FIELDS[name][1]
        op, *parts = build(tuple(insulated if e is None else given for e in ends),
                           tuple(None if e is None else (1, 1) for e in ends))
        blocks = [(op, None, name)] + [(p, None, e) for p, e in zip(parts, ends) if e is not None]
        return sum(self.layout.place(*block) for block in blocks)

    def _gradient(self, bc, shapes_d):
        return construct_grad((self.n, 1), self.x_f, bc=bc, shapes_d=shapes_d)

    def _central(self, velocity):
        """Builder of ``velocity`` times the central face value: the mean of the two upwind operators."""
        half = np.reshape(velocity, (-1, 1)) / 2

        def build(bc, shapes_d):
            plus, minus = (construct_convflux_upwind((self.n, 1), self.x_f, bc=bc, v=s * half, shapes_d=shapes_d)
                           for s in (1, -1))
            return [None if p is None else p - m for p, m in zip(plus, minus)]
        return build

    def _cells(self, flux, name):
        """Divergence of a face operator, on the rows of field ``name``."""
        return self.layout.place(self.div @ flux, name, None)

    def _layer(self, name, product, glass, speed, wall):
        """Constant matrices of one layer: storage, conduction, exchange with the glass, heat swept by moving faces.

        ``product`` and ``glass`` are heat capacity and conductivity per product cross-section; ``speed`` is the speed of
        a cell face over the speed of the front.
        """
        v, lay = self.vial, self.layout
        eye = sps.eye_array(self.n, format="csc")
        h = v.exchange(product[1]) if wall else 0.0
        out = dict.fromkeys(("store", "conduct", "exchange", "swept"), sps.csc_array((lay.size, lay.size)))
        pair = (name, name + "_glass")
        for field, other, (C, k) in zip(pair, pair[::-1], (product, glass)):
            C = C * v.caps
            flux = k / v.L * self._on_state(self._gradient, field)  # heat that moves up, k dT/dz
            out["store"] = out["store"] + lay.place(C * eye, field, field)
            out["swept"] = out["swept"] - self._cells(C * self._on_state(self._central(speed), field), field)
            e = 2 * h / v.Ri * v.L * eye
            out["exchange"] = out["exchange"] + lay.place(e, field, field) - lay.place(e, field, other)
            out["conduct"] = out["conduct"] - self._cells(flux, field) + self._face_balances(flux, field)
        return out

    def _face_balances(self, flux, field):
        """Rows of the face unknowns: heat arriving at the front minus heat leaving it, and k dT/dz at the bottom."""
        layer, (_, low) = self.FIELDS[field]
        front = "front_glass" if field.endswith("glass") else "front"
        if layer == "ice":
            return self.layout.place(flux[[0], :], front, None) + self.layout.place(flux[[self.n], :], low, None)
        share = self.vial.dry if front == "front" else 1.0
        return -share * self.layout.place(flux[[self.n], :], front, None)

    def factors(self, T_front, h, rate):
        """Scalars in front of the constant matrices, and their derivatives to front temperature and front height."""
        v = self.vial
        J, dJ = v.flux_times_height(T_front, math)
        N, N_T, N_h = J / (h * v.L), dJ / (h * v.L), -J / (h**2 * v.L)
        dr = v.rho_II - v.rho_I
        L = v.L
        s = np.array([rate * h * L, rate * (1 - h) * L, 1 / h, 1 / (1 - h), h, 1 - h, N / dr, N, 1.0])
        s_T = np.array([0, 0, 0, 0, 0, 0, N_T / dr, N_T, 0])
        s_h = np.array([rate * L, -rate * L, -1 / h**2, 1 / (1 - h) ** 2, 1, -1, N_h / dr, N_h, 0])
        return s, s_T, s_h, (N, N_T, N_h)

    def content(self, u):
        """Stored heat per cell and the front height: the quantities whose rates of change appear in the balances."""
        h, L = u[self.i_height], self.vial.L
        out = h * L * (self.matrices[0] @ u) + (1 - h) * L * (self.matrices[1] @ u)
        out[self.i_height] = h
        return out

    def residual(self, u, rate, history, Ts):
        """Residual and exact Jacobian of one implicit step; ``rate * content(u) - history`` is the time derivative."""
        v = self.vial
        u = np.asarray(u).ravel()
        s, s_T, s_h, (N, N_T, N_h) = self.factors(float(u[self.i_front]), float(u[self.i_height]), rate)
        parts = np.column_stack([m @ u for m in self.matrices])
        g = parts @ s - history - Ts * self.shelf_vector
        col_T, col_h = parts @ s_T, parts @ s_h
        fr, ht = self.i_front, self.i_height
        g[fr] -= v.dHs * N                                          # kII dT/dz - kI dT/dz = dHs N
        col_T[fr] -= v.dHs * N_T
        col_h[fr] -= v.dHs * N_h
        melt = (v.rho_II - v.rho_I) * v.L                           # dH/dt = N/(rho_II - rho_I)
        g[ht] = rate * u[ht] - history[ht] - N / melt
        col_T[ht] = -N_T / melt
        col_h[ht] = rate - N_h / melt
        jac = sum(c * m for c, m in zip(s, self.matrices) if c != 0)
        jac = jac + self.layout.place(col_T[:, None], None, "front") + self.layout.place(col_h[:, None], None, "height")
        return g, jac

    def run(self, steps=60, h0=0.01, h1=0.99, tol=1e-9, backward_tol=1e-8, second_order=True):
        """March with BDF2 (first step, or every step without ``second_order``, backward Euler) and ``steps`` steps in the shelf ramp until ``H = h1 L``.

        Returns
        -------
        dict
            ``time`` (h): root of the cubic Hermite polynomial of the last step. ``Tmax`` (K). ``t`` (h), ``h``,
            ``T_front``, ``T_bottom`` per step, and the largest number of Newton iterations.
        """
        v, dt = self.vial, self.vial.t_ramp / steps
        u = np.full(self.layout.size, v.Ts0)
        u[self.i_height] = h0
        old, now = None, self.content(u)
        states, speed, iters = [u], [0.0], 0
        melt = (v.rho_II - v.rho_I) * v.L
        while states[-1][self.i_height] < h1:
            k = len(states)
            Ts = v.shelf(k * dt)
            rate = (1.0 if old is None or not second_order else 1.5) / dt
            history = now / dt if old is None or not second_order else (2 * now - 0.5 * old) / dt
            guess = u if k < 3 else 2 * states[-1] - states[-2]
            sol = newton(self.residual, guess, args=(rate, history, Ts), tol=tol, scale=self.scale, maxfev=30,
                         backward_tol=backward_tol, stagnation=True)
            if not sol.success:
                raise RuntimeError(f"step {k}: {sol.message}")
            u = sol.x
            if not u[self.i_height] < 1:
                raise RuntimeError("the last step passes the bottom: take more steps")
            iters = max(iters, sol.nit)
            old, now = now, self.content(u)
            states.append(u)
            speed.append(v.flux_times_height(float(u[self.i_front]), math)[0] / (u[self.i_height] * v.L) / melt)
            if k > 200 * steps:
                raise RuntimeError("the front does not reach the bottom")
        U = np.array(states)
        t, h, T = np.arange(len(U)) * dt, U[:, self.i_height], U[:, self.i_front]
        a, b, va, vb = h[-2], h[-1], speed[-2] * dt, speed[-1] * dt

        def last_step(s):
            return ((2 * s**3 - 3 * s**2 + 1) * a + (s**3 - 2 * s**2 + s) * va + (3 * s**2 - 2 * s**3) * b
                    + (s**3 - s**2) * vb - h1)
        root = find_roots(last_step, 0.0, 1.0, n_scan=20, xtol=1e-14)["roots"]
        if len(root) != 1:
            raise RuntimeError("no single end time")
        end = t[-2] + root[0] * dt
        spline = CubicSpline(t[1:], T[1:])
        peaks = [z for z in spline.derivative().roots(extrapolate=False) if 0.6 * end < z < end]
        return dict(time=float(end) / 3600, Tmax=float(max([spline(end)] + [spline(z) for z in peaks])), t=t / 3600, h=h,
                    T_front=T, T_bottom=U[:, int(self.layout.index("bottom").item())], newton=iters, states=U,
                    steps=len(t) - 1)

    def steady_conductance(self, h):
        """Heat to the front per kelvin between shelf and front at a fixed front height, without vapour heat.

        The same matrices as in the march, with the front temperature given: the discrete ``U_front`` of
        :class:`WallSolution`.
        """
        s = np.array([0, 0, 1 / h, 1 / (1 - h), h, 1 - h, 0, 0, 1.0])
        A = sum(c * m for c, m in zip(s, self.matrices) if c != 0)
        keep = np.setdiff1d(np.arange(A.shape[0]), [self.i_front, self.i_height])
        rhs = -A[keep][:, [self.i_front]].toarray().ravel()         # front at 1, shelf at 0
        u = np.zeros(A.shape[0])
        u[self.i_front] = 1.0
        u[keep] = sps.linalg.splu(sps.csc_array(A[keep][:, keep])).solve(rhs)
        return -float((A @ u)[self.i_front])


def richardson(coarse, fine, ratio=2.0, order=2.0):
    """Limit from two grids for a known order."""
    return fine + (fine - coarse) / (ratio**order - 1)


__all__ = ["Vial", "WallSolution", "FrontFixedVial", "quasi_steady_drying", "mean_coefficients", "p_ice",
           "latent_heat", "richardson", "replace"]
