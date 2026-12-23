"""Reverse-flow SO2 oxidation with catalyst dynamics (Bunimovich et al. 1995): model, cyclic solver, closed forms.

Unknowns per cell, all scaled to order one: solid temperature Theta/100 K, dissolved SO3 C3/1000 mol m-3, the vanadium
complexes theta_1 to theta_3, gas temperature T/100 K and the gas mole fractions x1 (SO2), x2 (O2), x3 (SO3) over the SO2
feed. The first five carry a time derivative; the four gas rows are algebraic. Equation numbers are those of the paper.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import diags_array, kron
from pymrm import (NewtonBreakdown, NumJac, construct_convflux_upwind, construct_div, construct_grad, newton)
from pymrm.checks import find_roots

R = 1.987e-3          # kcal/(mol K), CHOSEN digits
R_ATM = 8.20574e-5    # m3 atm/(mol K), CHOSEN digits
V0 = 0.022414         # m3/mol, molar volume at normal conditions, CHOSEN digits
T_REF = 770.0         # K, temperature at which Table 1 gives the rate constants
KELVIN = 273.15
K_PRINTED = (12.0, 5.59, 1.46, 0.207, 0.075, 0.2, 0.091, 1.27)   # k1..k4, k-1..k-4 (Table 1)
E_ACT = (0.0, 9.6, 18.9, 10.0, 10.0, 28.6, 33.9, 0.0)            # E1..E4, E-1..E-4, kcal/mol (Table 1)
CP_GAS = 0.33         # kcal/(m3 K), Cp rho0 (Table 1)
Q_TOTAL = (E_ACT[4] - E_ACT[0] + E_ACT[5] - E_ACT[1] + E_ACT[6] - E_ACT[2]) / 2     # kcal per mol SO2
DT_AD = Q_TOTAL / (CP_GAS * V0)                                  # K per unit mole fraction of SO2 converted
SDIRK = 1 - 1 / np.sqrt(2.0)                                     # coefficient of the L-stable two-stage SDIRK2
LU = dict(permc_spec="NATURAL", diag_pivot_thresh=0.01)          # cells in flow order: the factors stay in the blocks

LOWER = np.array([2.0, -np.inf, -np.inf, -np.inf, -np.inf, 2.0, -np.inf, -np.inf, -np.inf])   # Theta, T > 200 K in exp(1/T)
DIVERGED = 1e6     # the unknowns are of order 1 to 10; past this the matrix is meaningless and the stage has failed


# ---------------------------------------------------------------- closed forms
def kp_rates(k, T=T_REF):
    """Equilibrium constant p3/(p1 p2^1/2), atm^-1/2, implied by k1..k3 and k-1..k-3."""
    kk = np.asarray(k) * np.exp(-np.array(E_ACT) / R * (1 / T - 1 / T_REF))
    return float(np.sqrt(np.prod(kk[:3]) / np.prod(kk[4:7])))


def kp_froment(T):
    """K_p of SO2 oxidation, atm^-1/2: Froment, Bischoff and De Wilde (2011), p. 523."""
    return float(np.exp(11300.0 / T - 10.68))


def kp_mars_van_krevelen(T):
    """K_p of SO2 oxidation, atm^-1/2, as used on page C1.3: 10^(9880/T - 9.34) = p3^2/(p1^2 p2)."""
    return float(np.sqrt(10 ** (9880.0 / T - 9.34)))


# codehealth: allow params -- the four readings of the repair and the feed they belong to
def step_equilibria(x1, th1, th3, th4, xin=0.06, xo=0.15, T_in=420.0 + KELVIN):
    """Four step equilibrium constants from the exit of an adiabatic steady state.

    The other readings follow by closure: theta_2 = 1 - sum, x3 = xin - x1, x2 = xo - x3/2, Theta = T_in + DT_AD x3.

    Returns
    -------
    dict with T (K), Kp at T (atm^-1/2) and K770, the four constants carried to 770 K with the printed E-i - Ei.
    """
    x3 = xin - x1
    x2 = xo - x3 / 2
    th2 = 1 - th1 - th3 - th4
    T = T_in + DT_AD * x3
    K = np.array([x3 * th2 / (x1 * th1), th3 / (x1 * th2), x3 * th1 / (x2 * th3), x3 * th4 / th3])
    E = np.array(E_ACT)
    K770 = K * np.exp((E[:4] - E[4:]) / R * (1 / T - 1 / T_REF))
    return dict(T=T, Kp=float(np.sqrt(np.prod(K[:3]))), K770=K770)


def repaired(K770, move="reverse"):
    """Rate constants that obey the step equilibria K770: reverse constants moved, or forward ones."""
    k = np.array(K_PRINTED)
    if move == "reverse":
        k[4:] = k[:4] / K770
    else:
        k[:4] = k[4:] * K770
    return tuple(k)


def balance_factor():
    """Factor on k-1..k-3 that makes Table 1 obey K_p of Froment et al. at 770 K."""
    return (kp_rates(K_PRINTED) / kp_froment(T_REF)) ** (2 / 3)


def scaled(k, factor, which):
    """Rate constants with the entries `which` multiplied by `factor`."""
    k = np.array(k, float)
    k[list(which)] *= factor
    return tuple(k)


def _one_root(f, lo, hi):
    r = find_roots(f, lo, hi)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} roots found where one is expected")
    return float(r[0])


def equilibrium_conversion(k, T, xin=0.06, xo=0.15):
    """SO2 conversion at equilibrium at temperature T (K), total moles constant as in the paper."""
    Kp = kp_rates(k, T)
    return _one_root(lambda X: X - (1 - X) * Kp * np.sqrt(xo - xin * X / 2), 1e-9, 1 - 1e-12)


def adiabatic_exit(k, T_in=420.0 + KELVIN, xin=0.06, xo=0.15):
    """Conversion and temperature (K) where the adiabatic line meets equilibrium."""
    X = _one_root(lambda q: q - (1 - q) * kp_rates(k, T_in + DT_AD * xin * q) * np.sqrt(xo - xin * q / 2),
                  1e-9, 1 - 1e-12)
    return X, T_in + DT_AD * xin * X


# ---------------------------------------------------------------- the bed
@dataclass(frozen=True)
class Case:
    """One bed, one feed, one model variant, one grid. Defaults: base case of the paper with Table 1 as printed."""

    k: tuple = K_PRINTED      # k1..k4, k-1..k-4 at 770 K
    xin: float = 0.06         # SO2 in the feed
    xo: float = 0.15          # O2 in the feed
    x3in: float = 1e-4        # SO3 trace in the feed, CHOSEN
    T_in: float = 50.0 + KELVIN
    t_cycle: float = 40.0     # min
    tau_c: float = 4.0        # s, L/u0
    eps_L: float = 0.23       # melt per bed volume
    C_V: float = 2.4e3        # mol/m3 melt
    C_0: float = 2e6          # mol/m3 melt
    H_3: float = 6.3e4        # mol/(m3 atm) at 450 C
    K_L: float = 1.9e-4       # m3/mol at 450 C
    Q_D: float = 12.0         # kcal/mol
    Q_L: float = 14.0         # kcal/mol
    heat_D: float = 1.0       # 0: no heat of dissolution (variant 7)
    cap: float = 265.0        # kcal/(m3 K), solid heat capacity per bed volume
    S_sp: float = 400.0       # 1/m
    alpha0: float = 0.04      # kcal/(m2 K s)
    beta0: float = 0.2        # m/s
    T_star: float = 500.0 + KELVIN
    width: float = 5.0        # K, smoothing of the rule at T_star, CHOSEN
    f_theta: float = 1.0      # factor on the inertia of theta_1..3 (small: quasi-steady)
    f_so3: float = 1.0        # factor on the inertia of C3 (small: quasi-steady)
    step_iv: float = 1.0      # 0: k4 = k-4 = 0
    n: int = 120
    nt: int = 48              # steps per half-cycle
    first_order: bool = False  # first-order upwind for every gas field
    x3_linear: bool = False    # linear upwind for x3 as well; used for the grid series of variant_sets.py
    first_face: float = 1.0    # weight of the inlet value in the first interior face (0: cell value; 2: line through it)

    def variant(self, i, inertia=0.05):
        """Variant i of Table 2."""
        q = dict(f_theta=inertia)
        c = dict(f_so3=inertia)
        return replace(self, **{1: {}, 2: {**q, **c}, 3: c, 4: q, 5: {**c, "step_iv": 0.0},
                                6: {**q, **c, "step_iv": 0.0}, 7: {**q, "heat_D": 0.0}}[i])


class Diverged(Exception):
    """A Newton iterate far outside any physical state."""


class Bed:
    """Finite-volume bed with quasi-steady gas, SDIRK2 in time, one Newton system per stage.

    Parameters
    ----------
    case : Case
    tol : float
        Newton step tolerance on the scaled unknowns.
    """

    def __init__(self, case, tol=1e-6):
        self.c = c = case
        self.tol = tol
        half = 30.0 * c.t_cycle                                   # s, length of a half-cycle
        self.alpha = c.alpha0 * c.S_sp * c.tau_c / CP_GAS
        self.beta_T = c.beta0 * c.S_sp * V0 * c.tau_c / R_ATM     # beta = beta_T / T
        self.Lam = c.eps_L * c.tau_c * c.C_V * V0
        self.g_D = c.eps_L * V0 * c.tau_c / half * c.f_so3
        self.g_T = c.cap * c.tau_c / CP_GAS / half
        self.g_th = c.f_theta / half
        self.dT_D = c.Q_D * c.heat_D / (CP_GAS * V0)
        E = np.array(E_ACT)
        self.dT = (E[4:] - E[:4]) / (CP_GAS * V0)
        self.k = np.array(c.k, float)
        self.k[[3, 7]] *= c.step_iv
        self.lnk = np.log(np.where(self.k > 0, self.k, 1e-300))
        self.E_R = E / R
        self._memo = None
        self._operators()
        self.numjac = NumJac((c.n, 9))
        self.newton_its = self.stages = self.halved = 0

    def _operators(self):
        """Constant gas operator d/dxi: linear upwind for T, x1, x2, first-order upwind for x3."""
        c, n = self.c, self.c.n
        self.x_f = x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = x_c = 0.5 * (x_f[1:] + x_f[:-1])
        # inlet xi = 0: value = feed (eq. 20); outlet: convection only, the face takes the upwind value
        bc = ({"a": 0, "b": 1, "d": 1}, {"outflow": True})
        up, up_b = construct_convflux_upwind((n, 1), x_f, x_c, bc, 1.0)
        grad, grad_b = construct_grad((n, 1), x_f, x_c, bc)
        # second-order face value: the upwind cell value plus half a cell along the gradient at its upstream face. Behind
        # the inlet that gradient is first_face (c_1 - c_in)/dx: 1 puts the feed in a cell before the bed
        shift = diags_array([np.r_[0.0, np.full(n - 1, 0.5 / n)]], offsets=[-1], shape=(n + 1, n + 1), format="csc")
        w = 0.5 * c.first_face
        lin = up + shift @ grad + diags_array([np.r_[w, np.zeros(n - 1)]], offsets=[-1], shape=(n + 1, n), format="csc")
        lin_b = up_b + shift @ grad_b - diags_array([[w]], offsets=[-1], shape=(n + 1, 1), format="csc")
        div = construct_div((n, 1), x_f, nu=0)                    # Cartesian
        if self.c.first_order:
            lin, lin_b = up, up_b
        e = lambda j: diags_array(np.eye(9)[j], format="csc")     # noqa: E731
        feed = [c.T_in / 100.0, 1.0, c.xo / c.xin, c.x3in / c.xin]
        self.L, self.Lb = 0, np.zeros((n, 9))
        self.out = []                                             # outlet face value of each gas field
        for j, (F, Fb) in enumerate(((lin, lin_b), (lin, lin_b), (lin, lin_b),
                                      (lin, lin_b) if c.x3_linear else (up, up_b))):
            self.L = self.L + kron(div @ F, e(5 + j), format="csc")
            Fb = np.asarray(Fb.todense()).ravel()
            self.Lb[:, 5 + j] = (div @ Fb) * feed[j]
            self.out.append((np.asarray(F[[n], :].todense()).ravel(), Fb[n] * feed[j]))
        self.Lb = self.Lb.ravel()

    def _thermal(self, Th):
        """Rate constants, K_L, H3 and the heat rule at Theta; the last Theta is remembered (NumJac moves one field)."""
        if self._memo is None or not np.array_equal(Th, self._memo[0]):
            c, T450 = self.c, 450.0 + KELVIN
            inv = 1 / Th
            k = np.exp(self.lnk - self.E_R * (inv - 1 / T_REF)[..., None])
            z = (Th - c.T_star) / c.width
            Te = c.T_star + c.width * np.logaddexp(0.0, z)        # smooth form of H3(Theta < Theta*) = H3(Theta*)
            self._memo = (Th.copy(), (k, c.K_L * np.exp(c.Q_L / R * (inv - 1 / T450)),
                                      c.H_3 * np.exp(c.Q_D / R * (1 / Te - 1 / T450)),              # (4)
                                      self.dT_D * np.exp(-np.logaddexp(0.0, -z))))    # heat only above Theta*
        return self._memo[1]

    def rates(self, y):
        """Rates and film fluxes at the state y, shape (..., 9): dict of r1..r4, N3, heat rule and p3."""
        c = self.c
        k, KL, H3, qd = self._thermal(y[..., 0] * 100.0)
        C3 = y[..., 1] * 1e3
        t1, t2, t3 = y[..., 2], y[..., 3], y[..., 4]
        T = y[..., 5] * 100.0
        xf1, xf2, xf3 = y[..., 6] * c.xin, y[..., 7] * c.xin, y[..., 8] * c.xin
        p3 = C3 / (H3 * (1 - C3 / c.C_0))                                                           # (2)
        tha = 1 / (1 + KL * np.maximum(C3, 0.0))                                                    # (5)
        be = self.beta_T / T
        LA = self.Lam * tha
        x1 = (be * xf1 + LA * (k[..., 4] * p3 * t2 + k[..., 5] * t3)) / (be + LA * (k[..., 0] * t1 + k[..., 1] * t2))
        x2 = (be * xf2 + LA * k[..., 6] * p3 * t1) / (be + LA * k[..., 2] * t3)
        r1 = tha * (k[..., 0] * x1 * t1 - k[..., 4] * p3 * t2)                                      # (6)
        r2 = tha * (k[..., 1] * x1 * t2 - k[..., 5] * t3)
        r3 = tha * (k[..., 2] * x2 * t3 - k[..., 6] * p3 * t1)
        r4 = tha * (k[..., 3] * t3 - k[..., 7] * p3 * (1 - t1 - t2 - t3)) * c.step_iv
        return dict(Th=y[..., 0] * 100.0, T=T, r=(r1, r2, r3, r4), N3=be * (xf3 - p3), qd=qd, x1=x1, x2=x2, p3=p3)

    def local(self, y, base, gh, frozen=False):
        """Rows without the convection operator: mass terms (y - base)/gh minus sources."""
        c, Lam = self.c, self.Lam
        q = self.rates(y)
        r1, r2, r3, r4 = q["r"]
        d = (y[..., :5] - base) / gh
        dC = self.g_D * 1e3 * d[..., 1]
        flux = self.alpha * (q["Th"] - q["T"])
        g = np.empty_like(y)
        g[..., 0] = (
            self.g_T * 100.0 * d[..., 0] - q["qd"] * dC + flux
            - Lam * (self.dT[0] * r1 + self.dT[1] * r2 + self.dT[2] * r3 + self.dT[3] * r4)) / 100.0       # (14)
        g[..., 1] = (dC - q["N3"] - Lam * (r1 + r3 + r4)) / c.xin                                   # (15)
        g[..., 2] = self.g_th * d[..., 2] + r1 - r3                                                 # (16)
        g[..., 3] = self.g_th * d[..., 3] - r1 + r2
        g[..., 4] = self.g_th * d[..., 4] - r2 + r3 + r4
        g[..., 5] = -flux / 100.0                                                                   # (18)
        g[..., 6] = Lam * (r1 + r2) / c.xin                                                         # (17), (19)
        g[..., 7] = Lam * r3 / c.xin
        g[..., 8] = q["N3"] / c.xin
        if frozen:                                                # solid rows held at base
            g[..., :5] = y[..., :5] - base
        return g

    def stage(self, guess, base, gh, frozen=False):
        """Solve one implicit stage; returns the state or None when newton does not converge."""
        def fun(y):
            if not np.abs(y).max() < DIVERGED:
                raise Diverged
            g, J = self.numjac(lambda u: self.local(u, base, gh, frozen), y)
            return g.ravel() + self.L @ y.ravel() + self.Lb, J + self.L
        try:
            s = newton(fun, guess, tol=self.tol, maxfev=25, stagnation=True, lin_solver_kwargs=LU,
                       bounds=(LOWER, None))
        except (NewtonBreakdown, Diverged):
            return None
        self.newton_its += s.nit
        self.stages += 1
        return s.x if s.success and self.physical(s.x) else None

    @staticmethod
    def physical(y, eps=0.05):
        """Reject roots of the stage equations that are far outside the physical range (found with theta_1 near -1).

        The margin leaves room for the undershoot of a second-order scheme behind a front (about 0.01).
        """
        th = y[:, 2:5]
        return bool(np.isfinite(y).all() and th.min() > -eps and th.sum(1).max() < 1 + eps and y[:, 1].min() > -eps
                    and y[:, 6:].min() > -eps)

    def outlet(self, y):
        """Gas at the outlet face: T/100, x1/xin, x2/xin, x3/xin."""
        return np.array([w @ y[:, 5 + j] + b for j, (w, b) in enumerate(self.out)])

    def step(self, y, h, level=0):
        """One SDIRK2 step of length h; a stage that fails halves the step. Returns end state and pieces."""
        g = SDIRK
        a = self.stage(y, y[:, :5], g * h)
        if a is not None:
            K = (a[:, :5] - y[:, :5]) / (g * h)
            b = self.stage(a + 0.5 * (1 - g) / g * (a - y), y[:, :5] + (1 - g) * h * K, g * h)
            if b is not None:
                return b, [(h * (1 - g), a), (h * g, b)]
        if level == 24:
            raise RuntimeError("time step below 2^-24 of the nominal step")
        self.halved += 1
        m, p1 = self.step(y, h / 2, level + 1)
        e, p2 = self.step(m, h / 2, level + 1)
        return e, p1 + p2

    def start(self, S):
        """Gas consistent with the solid state S (n, 5), which is held fixed."""
        c = self.c
        y = np.empty((c.n, 9))
        y[:, :5] = S
        y[:, 5] = S[:, 0]
        y[:, 6:] = np.array([0.3, c.xo / c.xin - 0.35, 0.7])
        y = self.stage(y, y[:, :5], 1.0, frozen=True)
        if y is None:
            raise RuntimeError("no gas state at frozen solid")
        return y

    def half_cycle(self, S, keep=False):
        """March one half-cycle from the solid state S.

        Returns
        -------
        dict: S end state (not flipped), X conversion (cycle average), Tmax (C), out time-averaged outlet gas, closure of
        SO2 + SO3 with storage, and with keep=True the profiles and outlet values at every step.
        """
        c = self.c
        y = y0 = self.start(S)
        mean = np.zeros(4)
        Tm = y[:, 0].max()
        prof, outs = [y], [self.outlet(y)]
        for _ in range(c.nt):
            y, parts = self.step(y, 1.0 / c.nt)
            for w, s in parts:
                mean += w * self.outlet(s)
            Tm = max(Tm, y[:, 0].max())
            if keep:
                prof.append(y)
                outs.append(self.outlet(y))
        stored = np.mean(self.g_D * 1e3 * (y[:, 1] - y0[:, 1]) + self.Lam * self.g_th * (y[:, 4] - y0[:, 4])) / c.xin
        r = dict(S=y[:, :5], X=100 * (1 - mean[1]), Tmax=100 * Tm - KELVIN, out=mean,
                 closure=float(mean[1] + mean[3] + stored - 1 - c.x3in / c.xin),
                 drift=float(mean[1] + mean[3] - 1 - c.x3in / c.xin))
        if keep:
            r.update(prof=np.array(prof), outs=np.array(outs), tau=np.linspace(0, 1, c.nt + 1), x_c=self.x_c)
        return r

    def initial(self, T0=590.0):
        """Uniform hot start."""
        S = np.tile([(T0 + KELVIN) / 100, 0.6, 0.3, 0.1, 0.3], (self.c.n, 1))
        return S

    def cyclic(self, S=None, tol=0.03, nmax=60, mem=5, keep=False):
        """Cyclic steady state: fixed point of half-cycle and flip, Anderson accelerated.

        Convergence (eq. 21) is tested on the flipped state: max |Theta_new - Theta_old| < tol (K).
        """
        S = self.initial() if S is None else S.copy()
        if self.c.step_iv == 0:                                   # theta_4 = 0 without step IV, CHOSEN
            S[:, 2:] /= S[:, 2:].sum(1, keepdims=True)
        X, G = [], []
        for m in range(1, nmax + 1):
            r = self.half_cycle(S)
            F = r["S"][::-1].copy()                               # reversal: flip along the bed
            d = 100 * np.abs(F - S)[:, 0].max()
            if d < tol:
                break
            X.append(S.ravel())
            G.append(F.ravel())
            S = F
            if m >= 3:
                q = min(mem, len(X) - 1)
                g = np.array(G[-q - 1:])
                f = g - np.array(X[-q - 1:])
                gam = np.linalg.lstsq((f[1:] - f[:-1]).T, f[-1], rcond=1e-6)[0]
                A = (G[-1] - gam @ (g[1:] - g[:-1])).reshape(F.shape)
                if np.isfinite(A).all() and 100 * np.abs(A - F)[:, 0].max() < 60:
                    A[:, 1] = np.maximum(A[:, 1], 1e-12)
                    A[:, 2:] = np.clip(A[:, 2:], 0, 1)
                    S = A
        else:
            raise RuntimeError(f"no cyclic state in {nmax} half-cycles (last change {d:.3g} K)")
        if keep:
            r = self.half_cycle(S, keep=True)
        r.update(start=S, half_cycles=m, change=d, halved=self.halved, its=self.newton_its, stages=self.stages)
        return r

    def steady(self, S=None):
        """Steady state without reversal: implicit Euler with growing steps."""
        y = self.start(self.initial(570.0) if S is None else S)
        h = 0.05
        while h < 1e7:
            z = self.stage(y, y[:, :5], h)
            if z is None:
                h /= 4
                if h < 1e-6:
                    raise RuntimeError("no steady state")
                continue
            y, h = z, 3 * h
        return y, self.outlet(y)


def onto(S, n):
    """Solid state on another uniform grid, linear between cell centres."""
    m = len(S)
    x, q = (np.arange(n) + 0.5) / n, (np.arange(m) + 0.5) / m
    return np.stack([np.interp(x, q, S[:, j]) for j in range(S.shape[1])], 1)


# codehealth: allow params -- case, start state and one output switch
def solve(case, S=None, keep=False, **kw):
    """Cyclic state of a case, started from the solid state S (any grid).

    Without S the cycle is first converged from the uniform hot start on half the cells and half the steps.
    """
    if S is None:
        S = Bed(replace(case, n=case.n // 2, nt=case.nt // 2)).cyclic(tol=0.3)["start"]
    r = Bed(case).cyclic(onto(S, case.n), keep=keep, **kw)
    r["case"] = case
    return r


def front(r, level=325.0, i=-1):
    """Position where the solid temperature first rises through `level` (C) in profile i of a kept half-cycle."""
    Th = 100 * r["prof"][i][:, 0] - KELVIN
    f = PchipInterpolator(r["x_c"], Th)
    hot = np.argmax(Th > level + 100)                             # a cell behind the front, inside the hot zone
    return _one_root(lambda x: float(f(x)) - level, r["x_c"][0], r["x_c"][hot])


def front_at(r, minutes, level=325.0):
    """Front position at a time (min) after the reversal, monotone cubic in time between the steps."""
    t = r["tau"] * r["case"].t_cycle / 2
    cold = 100 * r["prof"][:, 0, 0] - KELVIN < level              # the front is inside the bed once the first cell is cold
    first = int(np.argmax(cold))
    if not cold[first:].all() or t[first] > minutes:
        raise RuntimeError("no front inside the bed at this time")
    x = [front(r, level, i) for i in range(first, len(t))]
    return float(PchipInterpolator(t[first:], x)(minutes))


def breakthrough(r, level=0.03):
    """Time (fraction of the half-cycle) at which SO3 at the outlet rises through `level` (mole fraction)."""
    x3 = r["outs"][:, 3] * r["case"].xin
    top = int(np.argmax(x3 > 1.5 * level))
    f = PchipInterpolator(r["tau"], x3)
    return _one_root(lambda t: float(f(t)) - level, 0.0, r["tau"][top])


def midbed(r, lo=0.45, hi=0.60):
    """The four coverages half-way through a kept half-cycle, averaged over the cells with lo < xi < hi."""
    y = r["prof"][r["case"].nt // 2][(r["x_c"] > lo) & (r["x_c"] < hi), 2:5].mean(0)
    return np.r_[y, 1 - y.sum()]


# ---------------------------------------------------------------- scores against Table 2
CONTRASTS = ((1, 2), (3, 2), (4, 2), (5, 6), (7, 4))              # pairs of Table 2: one change each, except (1, 2) with two


def rms(X, T, X_ref, T_ref):
    """Root mean square gaps of conversion (points) and maximum temperature (K)."""
    d = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))     # noqa: E731
    return d(X, X_ref), d(T, T_ref)


def contrasts(X):
    """The five one-change differences of conversion; X in the order of variants 1 to 7."""
    return np.array([X[a - 1] - X[b - 1] for a, b in CONTRASTS])


def signs_as(X, X_ref):
    """Number of contrasts with the sign of the reference."""
    return int(np.sum(np.sign(contrasts(X)) == np.sign(contrasts(X_ref))))
