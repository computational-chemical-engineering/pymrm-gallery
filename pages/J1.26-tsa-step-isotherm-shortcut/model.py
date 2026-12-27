"""Shortcut and resolved models of a four-step temperature swing cycle with step isotherms (page J1.26).

``Material`` holds the isotherm of Hefti et al. (2016), Eqs. 1 to 7, with analytic derivatives. ``shortcut``
is the equilibrium model of Joss et al. (2015), Eqs. 4 to 24, vectorised over operating points. ``Column`` is
the non-isothermal column: mole fraction, temperature, loading and gas flow (and, in a closed step, the
pressure) are solved together by ``pymrm.newton``. Pressures in bar, loadings in mol/kg, SI elsewhere.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
import scipy.sparse as sps
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.special import expit
from pymrm import NewtonBreakdown, NumJac, construct_convflux_upwind, construct_div, newton
from pymrm.checks import check_jacobian, find_roots, observed_orders

R = 8.314462618
M_CO2 = 44.01e-3        # kg/mol
BAR = 1e5


@dataclass(frozen=True)
class Material:
    """Isotherm parameters of one adsorbent (Hefti Tables 1, 4, 5) and its printed mean heat.

    Energies in J/mol, ``chi2`` in K, ``p_step0`` in bar, ``H_step`` as a positive magnitude.
    """

    name: str
    nL: float
    bL: float
    EL: float
    nU: float
    bU: float
    EU: float
    bH: float
    EH: float
    chi1: float
    chi2: float
    dH: float
    p_step0: float
    H_step: float
    cp: float = 1500.0
    gamma: float = 4.0
    T0: float = 313.5

    def _parts(self, p, T):
        i = 1.0 / (R * T)
        a = self.bL * np.exp(self.EL * i) * p
        b = self.bU * np.exp(self.EU * i) * p
        h = self.bH * np.exp(self.EH * i) * p
        sigma = self.chi1 * np.exp(self.chi2 * (1 / self.T0 - 1 / T))
        x = (np.log(p) - np.log(self.p_step0) - self.H_step / R * (1 / self.T0 - 1 / T)) / sigma
        return a, b, h, sigma, x

    def n(self, p, T):
        """Equilibrium loading at partial pressure ``p`` (bar) and temperature ``T`` (K)."""
        a, b, h, _, x = self._parts(p, T)
        w = expit(x) ** self.gamma
        return self.nL * a / (1 + a) * (1 - w) + (self.nU * b / (1 + b) + h) * w

    def derivatives(self, p, T):
        """Loading and its derivatives ``(n, dn/dln p, dn/dT)``."""
        a, b, h, sigma, x = self._parts(p, T)
        w = expit(x) ** self.gamma
        wx = self.gamma * w * expit(-x)
        rt2 = 1 / (R * T * T)
        nl, nu = self.nL * a / (1 + a), self.nU * b / (1 + b)
        ll, lu = nl / (1 + a), nu / (1 + b)
        n = nl * (1 - w) + (nu + h) * w
        n_lnp = ll * (1 - w) + (lu + h) * w + (nu + h - nl) * wx / sigma
        x_T = -self.H_step * rt2 / sigma - x * self.chi2 / T**2
        n_T = -rt2 * (self.EL * ll * (1 - w) + (self.EU * lu + self.EH * h) * w) + (nu + h - nl) * wx * x_T
        return n, n_lnp, n_T

    def isosteric_heat(self, p, T):
        """Isosteric heat of the printed isotherm (Hefti Eq. 9), as a positive magnitude, J/mol."""
        _, n_lnp, n_T = self.derivatives(p, T)
        return -R * T**2 * n_T / n_lnp

    def T_step(self, p):
        """Temperature at which the step pressure equals ``p`` (Hefti Eq. 18)."""
        return 1 / (1 / self.T0 - R / self.H_step * np.log(p / self.p_step0))

    def with_step_at(self, T, p=0.12):
        """The same material with ``p_step0`` moved so that ``T_step(p) = T``."""
        return replace(self, p_step0=p * np.exp(-self.H_step / R * (1 / self.T0 - 1 / T)))

    def mean_heat(self, T_lo=300.0, T_hi=420.0, n_T=11, n_p=8001):
        """Mean heat of adsorption, Hefti Eq. 11, J/mol.

        At constant T the inner integral is ``-R T^2 int (dn/dT)_p dln p``, so no loading is inverted.
        """
        lnp = np.linspace(-40.0, 0.0, n_p)
        wt = np.ones(n_p)
        wt[1:-1:2], wt[2:-1:2] = 4, 2                      # Simpson
        wt *= (lnp[1] - lnp[0]) / 3
        T = np.linspace(T_lo, T_hi, n_T)[:, None]
        n, _, n_T_ = self.derivatives(np.exp(lnp), T)
        return float(np.mean(-R * T[:, 0] ** 2 * (n_T_ @ wt) / n[:, -1]))


MN = Material("MOF-Mn", 0.138, 6e-6, 44.8e3, 2.629, 1.4e-5, 45e3, 6e-4, 18e3, 0.183, -9e2, 58.1e3, 4.3e-3, 75.9e3,
              cp=1600.0)
FE = Material("MOF-Fe", 0.62, 1.0e-8, 54.1e3, 3.08, 4.0e-9, 56.8e3, 2.1e-4, 20.1e3, 0.076, 3.31e3, 54.6e3, 120.8e-3,
              56.9e3)
MG = Material("MOF-Mg", 0.146, 0.009, 31e3, 3.478, 9e-7, 59e3, 5e-4, 18e3, 0.124, 0.0, 67.2e3, 0.5e-3, 74.1e3)
CO = Material("MOF-Co", 1.93, 1.62e-8, 47.3e3, 3.26, 1.4e-7, 45.8e3, 3e-5, 25e3, 0.0174, 0.0, 47.6e3, 450.0e-3, 53.5e3)
ZN = Material("MOF-Zn", 0.97, 2.3e-6, 36.3e3, 2.466, 1.3e-9, 59.6e3, 8.4e-4, 15.8e3, 0.090, 0.0, 42.1e3, 127.0e-3,
              57.3e3)
A = replace(MN, name="A", p_step0=0.5e-3, H_step=113.3e3, dH=64.3e3)
B = replace(MN, name="B", p_step0=0.5e-3, H_step=97.9e3, dH=62.4e3)
MATERIALS = {"Mg": MG, "Mn": MN, "Fe": FE, "Co": CO, "Zn": ZN, "A": A, "B": B}


@dataclass(frozen=True)
class Process:
    """Column and operating data (Hefti Tables 2 and 3); CHOSEN marks a value the page picks where none, or more than one, is printed."""

    L: float = 1.2
    r_i: float = 15e-3
    r_o: float = 16e-3
    c_wall: float = 4e6
    U: float = 16.8
    T_heat: float = 420.0
    T_cool: float = 300.0
    T_feed: float = 303.0
    p_flux: float = 1.1         # bar, pressure of the printed volume flow (CHOSEN reading)
    Q: float = 3.5e-4
    y_F: float = 0.12
    rho: float = 575.0
    rho_s: float = 3200.0
    k: float = 0.15
    P: float = 1.0              # bar, bed pressure in the open steps (CHOSEN)
    cpg: float = 30.0           # J/(mol K), CHOSEN
    eps_: float = None          # total void; None: 1 - rho/rho_s, from the printed densities

    @property
    def eps(self):
        return 1 - self.rho / self.rho_s if self.eps_ is None else self.eps_

    @property
    def US(self):
        return self.U * 2 / self.r_i

    @property
    def F0(self):
        return self.Q * self.p_flux * BAR / (R * self.T_feed * np.pi * self.r_i**2)

    @property
    def Cw(self):
        return self.c_wall * (self.r_o**2 - self.r_i**2) / self.r_i**2

    def dT_star(self, mat):
        """Superheat at which the wall removes the heat of adsorption of all CO2 fed, K."""
        return self.F0 * self.y_F * mat.dH / (self.US * self.L)


# ---------------------------------------------------------------------------------------------- shortcut model


# codehealth: allow params -- material, process, two temperatures and a step count
def _heating(mat, pr, TL, TH, n_step):
    """Joss Eqs. 6 and 7 in ``v = -ln(1 - y)`` by classical Runge-Kutta in T; returns y_h and t_heat."""
    Cb, dT = pr.rho * mat.cp, (TH - TL) / n_step

    def rhs(T, v):
        x = np.exp(-v)
        y = 1 - x
        n, n_lnp, n_T = mat.derivatives(y * pr.P, T)
        v_T = -pr.rho * n_T / (pr.eps * pr.P * BAR / (R * T) + pr.rho * x * n_lnp / y)
        dn = n_T + n_lnp / y * x * v_T
        return v_T, (Cb - pr.rho * mat.dH * dn) / (pr.US * (pr.T_heat - T))

    T, v, t = np.array(TL, float), np.full(np.shape(TL), -np.log1p(-pr.y_F)), np.zeros(np.shape(TL))
    for _ in range(n_step):
        a, ta = rhs(T, v)
        b, tb = rhs(T + dT / 2, v + dT / 2 * a)
        c, tc = rhs(T + dT / 2, v + dT / 2 * b)
        d, td = rhs(T + dT, v + dT * c)
        v, t, T = v + dT / 6 * (a + 2 * b + 2 * c + d), t + dT / 6 * (ta + 2 * tb + 2 * tc + td), T + dT
    return -np.expm1(-v), t


def _newton_lnp(residual, lnp, what):
    """Vectorised safeguarded Newton in ln p; ``residual(lnp) -> (g, dg/dlnp)`` with g increasing."""
    lo, hi, last = np.full_like(lnp, -60.0), np.full_like(lnp, 3.0), np.full_like(lnp, np.inf)
    for _ in range(200):
        g, dg = residual(lnp)
        hi, lo = np.where(g > 0, lnp, hi), np.where(g > 0, lo, lnp)
        new = lnp - g / dg
        settled = np.abs(new - lnp) < 1e-10
        good = (new > lo) & (new < hi) & (np.abs(g) < 0.5 * last)        # else bisect: the step is steep in p
        new, last = np.where(good | settled, new, 0.5 * (lo + hi)), np.abs(g)
        lnp = new
        if np.all(settled):
            return lnp
    raise RuntimeError(f"{what}: no convergence")


# codehealth: allow params -- material, process, the two temperatures, the hot state and a node count
def _cooling(mat, pr, TL, TH, yh, nodes):
    """Joss Eqs. 9 to 11 for a closed bed: CO2 and N2 partial pressures at TL and the cooling time."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    T = np.concatenate([TL[None], TH + (TL - TH) * 0.5 * (1 + x[:, None])])
    ph = yh * pr.P
    total = pr.eps * ph * BAR / (R * TH) + pr.rho * mat.n(ph, TH)

    def res(lnp):
        n, n_lnp, _ = mat.derivatives(np.exp(lnp), T)
        g = pr.eps * np.exp(lnp) * BAR / (R * T)
        return g + pr.rho * n - total, g + pr.rho * n_lnp

    lnp = _newton_lnp(res, np.broadcast_to(np.log(ph), T.shape).copy(), "closed cooling")
    p1 = np.exp(lnp)
    _, n_lnp, n_T = mat.derivatives(p1, T)
    g = pr.eps * p1 * BAR / (R * T)
    lnp_T = (g / T - pr.rho * n_T) / (g + pr.rho * n_lnp)
    f = (pr.rho * mat.cp - pr.rho * mat.dH * (n_T + n_lnp * lnp_T)) / (pr.US * (pr.T_cool - T))
    return p1[0], (1 - yh) * pr.P * TL / TH, (TL - TH) * 0.5 * (w @ f[1:])


# codehealth: allow params -- material, process, temperature, start state and a scan size
def _front_slope(mat, pr, TL, yp, n_scan):
    """Slope at the feed state of the lower convex envelope of n(Y), Y = y/(1 - y), and whether it is a shock.

    The envelope's last piece is the steepest chord from the feed state to a state between y_p and y_F.
    """
    YF, nF = pr.y_F / (1 - pr.y_F), mat.n(pr.y_F * pr.P, TL)
    lo, hi = np.log(yp), np.full_like(yp, np.log(pr.y_F * (1 - 1e-6)))
    first = None
    for _ in range(3):
        y = np.exp(lo + (hi - lo) * np.linspace(0, 1, n_scan)[:, None])
        s = (nF - mat.n(y * pr.P, TL)) / (YF - y / (1 - y))
        j = np.argmax(s, axis=0)                      # refined twice below: the bracket shrinks (n_scan/2)-fold
        if first is None:
            first = j == 0
        ly = np.log(y)
        col = np.arange(len(yp))
        lo, hi = ly[np.maximum(j - 1, 0), col], ly[np.minimum(j + 1, n_scan - 1), col]
    return s[j, col], first


# codehealth: allow params -- the operating point plus numerical settings of three quadratures
def shortcut(mat, pr, TL, TH, n_step=400, nodes=64, n_scan=401, eq18=False):
    """The shortcut cycle of Joss et al. at adsorption and desorption temperatures ``TL`` and ``TH``.

    Parameters
    ----------
    TL, TH : float or 1-D arrays of equal length
        Temperatures at the end of cooling and of heating, K.
    n_step, nodes, n_scan : int
        Runge-Kutta steps of the heating step, Gauss nodes of the cooling time, scan of the envelope.
    eq18 : bool
        Use the single-shock time of Joss Eq. 18 also where the front is composite.

    Returns
    -------
    dict
        Step times ``th, tc, tp, ta`` (s), states ``yh, yp, PL, n0, nh, n1``, ``Phi`` (purity), ``r``
        (recovery), ``Pr`` in kg/(m3 h) per bed volume, ``e`` in MJ/kg, ``shock``.
    """
    scalar = np.ndim(TL) == 0 and np.ndim(TH) == 0
    TL, TH = np.broadcast_arrays(np.atleast_1d(np.asarray(TL, float)), np.atleast_1d(np.asarray(TH, float)))
    yh, th = _heating(mat, pr, TL, TH, n_step)
    p1, p2, tc = _cooling(mat, pr, TL, TH, yh, nodes)
    cL, cH = pr.eps * BAR / (R * TL), pr.eps * BAR / (R * TH)
    n1c = mat.n(p1, TL)

    def res(lnp):                                     # Joss Eq. 15, flat composition, feed gas added at TL
        n, n_lnp, _ = mat.derivatives(np.exp(lnp), TL)
        p = np.exp(lnp)
        g = (1 - pr.y_F) * (cL * (p - p1) + pr.rho * (n - n1c)) - pr.y_F * cL * (pr.P - p - p2)
        return g, (1 - pr.y_F) * (cL * p + pr.rho * n_lnp) + pr.y_F * cL * p

    yp = np.exp(_newton_lnp(res, np.log(p1), "pressurisation")) / pr.P
    n1 = mat.n(yp * pr.P, TL)
    gain = cL * (pr.P - p1 - p2) + pr.rho * (n1 - n1c)
    tp = gain * pr.L / pr.F0
    n0, nh = mat.n(pr.y_F * pr.P, TL), mat.n(yh * pr.P, TH)
    s, shock = _front_slope(mat, pr, TL, yp, n_scan)
    if eq18:
        s = (n0 - n1) / (pr.y_F / (1 - pr.y_F) - yp / (1 - yp))
    ta = pr.L / pr.F0 * (cL * pr.P + pr.rho * s / (1 - pr.y_F))
    N1 = pr.P * (cL * pr.y_F - cH * yh) + pr.rho * (n0 - nh)
    N2 = pr.P * (cL * (1 - pr.y_F) - cH * (1 - yh))
    out = dict(th=th, tc=tc, tp=tp, ta=ta, yh=yh, yp=yp, PL=p1 + p2, n0=n0, nh=nh, n1=n1, shock=shock,
               Phi=N1 / (N1 + N2), r=N1 * pr.L / (pr.F0 * pr.y_F * (ta + tp)),
               Pr=N1 * M_CO2 * 3600 / (th + tc + tp + ta),
               e=((pr.rho * mat.cp + pr.Cw) * (TH - TL) + pr.rho * (n0 - nh) * mat.dH) / (N1 * M_CO2) / 1e6)
    return {k: v[0].item() for k, v in out.items()} if scalar else out


# ---------------------------------------------------------------------------------------------- resolved column


@dataclass(frozen=True)
class Step:
    """One kind of step: ``heat``, ``cool``, ``press`` or ``ads``, coolant temperature, pressure of an open step."""

    kind: str
    Tw: float
    P: float = None

    @property
    def closed(self):
        return self.kind in ("cool", "press")

    @property
    def feed(self):
        return self.kind in ("press", "ads")


class Column:
    """Non-isothermal column with the gas flow as an unknown.

    Fields per cell: ``y / y_F``, ``T / 100 K``, ``n`` (mol/kg), ``F / F0`` at the downstream face and, in a
    closed step, ``P`` (bar). Backward Euler in time, first-order upwind in space, all fields in one Newton
    system. The mass balance of the total gas and the pressure rows have no time derivative of their unknown.

    Parameters
    ----------
    mat, pr : Material, Process
    N : int
        Number of cells.
    k : float or None
        Uptake rate, 1/s; ``np.inf`` is local equilibrium. ``None`` takes ``pr.k``.
    heat : {'printed', 'isotherm'}
        Constant printed mean heat, or the local isosteric heat of the isotherm.
    T_fixed : float or None
        Hold the bed at this temperature (isothermal column).
    T_wall : float or None
        Temperature of the coolant in the cooled steps; ``None`` takes ``pr.T_cool``.
    wall_state : bool
        Give the wall its own heat balance (100 and 20 W/(m2 K), Hefti Table 2).
    gas_heat : bool
        Convect the heat of the gas (``False`` is a defect for the break table).
    """

    # codehealth: allow params -- one switch per assumption that the page changes one at a time
    def __init__(self, mat, pr, N=60, k=None, heat="printed", T_fixed=None, T_wall=None, wall_state=False,
                 gas_heat=True):
        self.mat, self.pr, self.N = mat, pr, N
        self.k = pr.k if k is None else k
        self.heat, self.T_fixed, self.wall_state, self.gas_heat = heat, T_fixed, wall_state, gas_heat
        self.T_cool = pr.T_cool if T_wall is None else T_wall
        self.x_f = np.linspace(0, pr.L, N + 1)
        self.Cb = pr.rho * mat.cp
        self.scale = np.array([pr.y_F, 100.0, 1.0, pr.F0, 1.0])
        self.halved = {"heat": 0, "cool": 0, "press": 0, "ads": 0}
        self.halved_later = 0                         # halvings outside the first step of a pressurisation or adsorption
        self.damped = 0
        self.tol = 1e-5             # the last step is quadratic: its error is about tol squared
        self.n_newton = self.n_steps = 0
        self._sys = {}

    def _system(self, closed, feed):
        """Constant operators of one kind of step, assembled once.

        The upwind operator acts on the fluxes ``phi = (F y, F, F T)`` with unit velocity: the face
        downstream of cell i carries phi_i. Feed end: phi given (Dirichlet), zero when that end is closed.
        Far end: pure outflow, the last face carries phi of the last cell.
        """
        if (closed, feed) in self._sys:
            return self._sys[closed, feed]
        pr, N = self.pr, self.N
        nf = 5 if closed else 4
        shape = (N, nf)
        inlet = np.zeros((1, nf))
        if feed:
            inlet[0, :3] = pr.F0 * pr.y_F, pr.F0, pr.F0 * (pr.T_feed if self.T_fixed is None else self.T_fixed)
        flux, flux_bc = construct_convflux_upwind(
            shape, self.x_f, bc=({"a": 0, "b": 1, "d": inlet}, {"outflow": True}), v=1.0)
        div = construct_div(shape, self.x_f, nu=0)                              # Cartesian
        on = self.T_fixed is None and self.gas_heat
        row = np.zeros(nf)
        row[:3] = 1 / pr.rho, 1 / pr.rho, (pr.cpg if on else 0.0) / (self.Cb * 100.0)
        W = sps.diags_array(np.tile(row, N), format="csc")
        # the cell function returns (local terms, phi) in 2 nf columns; these pick one half
        pick = [sps.kron(sps.eye_array(N), sps.eye_array(nf, 2 * nf, k=j * nf), format="csc") for j in (0, 1)]
        local, conv = pick[0], W @ div @ flux @ pick[1]
        if closed:                                    # P_i = P_(i+1); far end closed: F_N = 0 (phi holds F and P)
            diff = sps.eye_array(N) - sps.eye_array(N, k=1)
            last = sps.diags_array(np.arange(N) == N - 1, dtype=float)
            inner = sps.eye_array(N) - last
            row_P = lambda k: np.outer(np.arange(nf) == 4, np.arange(nf) == k).astype(float)      # noqa: E731
            ends = sps.kron(inner @ diff, row_P(4)) + sps.kron(last, row_P(3))
            local = local + sps.csc_array(ends) @ pick[1]
        conv_bc = np.asarray((W @ div @ flux_bc).todense()).ravel()
        turn = closed and not feed                    # only then can the flow change sign
        stencil = dict(axes_blocks=[-1], axes_diagonals=[0]) if turn else {}
        jac = NumJac(shape_in=shape, shape_out=(N, 2 * nf), **stencil)
        self._sys[closed, feed] = dict(jac=jac, local=local, conv=conv, conv_bc=conv_bc, turn=turn, rows={})
        return self._sys[closed, feed]

    def _flux(self, u, turn):
        """(F y, F, F T) at the downstream face of each cell, upwinded by the sign of F when it can turn."""
        y, T, F = u[:, 0] * self.scale[0], u[:, 1] * 100.0, u[:, 3] * self.scale[3]
        if turn:
            y = np.where(F >= 0, y, np.append(y[1:], y[-1]))
            T = np.where(F >= 0, T, np.append(T[1:], T[-1]))
        phi = u.copy()                                # the fields F / F0 and P stay for the pressure rows
        phi[:, 0], phi[:, 1], phi[:, 2] = F * y, F, F * T
        return phi

    def _wall(self, T, Tw, W, dt):
        """Heat flow density from the wall to the bed, W/m3, and the wall temperature after the time step."""
        pr = self.pr
        if not self.wall_state:
            return pr.US * (Tw - T), W
        hi, ho = 20.0 * 2 / pr.r_i, 100.0 * 2 * pr.r_o / pr.r_i**2
        new = (pr.Cw * W + dt * (hi * T + ho * Tw)) / (pr.Cw + dt * (hi + ho))
        return hi * (new - T), new

    # codehealth: allow params -- the terms of one balance
    def _heat_row(self, T, old_T, dn, dtot, q, dH):
        """Residual of the heat balance; ``dn`` and ``dtot`` are the CO2 and total gas taken up, mol/m3."""
        if self.T_fixed is not None:
            return (T - self.T_fixed) / 100.0
        gas = self.pr.cpg * T * dtot if self.gas_heat else 0.0
        return (self.Cb * (T - old_T) - dH * dn + gas - q) / (self.Cb * 100.0)

    # codehealth: allow params -- the state and the old state of one time step
    def _local(self, u, old, dt, step, W):
        """Accumulation, uptake and wall terms of one time step (multiplied by dt and scaled)."""
        pr, mat = self.pr, self.mat
        y, T, n = u[:, 0] * pr.y_F, u[:, 1] * 100.0, u[:, 2]
        yo, To, no, co = old
        P = u[:, 4] if step.closed else step.P
        c = P * BAR / (R * T)
        dn = pr.rho * (n - no)
        dtot = pr.eps * (c - co) + dn
        p = np.maximum(y * P, 1e-6)                   # a Newton iterate can leave the physical range:
        T_iso = np.clip(T, 200.0, 700.0)              # below 1e-6 bar the isotherm goes on linearly
        dH = mat.dH if self.heat == "printed" else mat.isosteric_heat(p, T_iso)
        n_eq = mat.n(p, T_iso)
        n_eq = n_eq + (y * P - p) * n_eq / p
        out = np.zeros_like(u)
        out[:, 0] = (pr.eps * (c * y - co * yo) + dn) / pr.rho
        out[:, 1] = dtot / pr.rho
        out[:, 2] = self._heat_row(T, To, dn, dtot, dt * self._wall(T, step.Tw, W, dt)[0], dH)
        a = 0.0 if np.isinf(self.k) else 1 / (1 + self.k * dt)
        out[:, 3] = a * (n - no) + (1 - a) * (n - n_eq)            # (n - n_old - dt k (n_eq - n))/(1 + k dt)
        return out

    # codehealth: allow params -- the state and the old state of one time step
    def residual(self, u, old, dt, step, W):
        """Residual and sparse Jacobian of one backward Euler step."""
        op = self._system(step.closed, step.feed)
        if dt not in op["rows"]:
            op["rows"] = {dt: op["local"] + dt * op["conv"]}
        out, J = op["jac"](lambda v: np.hstack([self._local(v, old, dt, step, W), self._flux(v, op["turn"])]), u)
        self.n_newton += 1
        return op["rows"][dt] @ out.ravel() + dt * op["conv_bc"], op["rows"][dt] @ J

    def _solve(self, u, start, args):
        """Newton from ``start`` with full steps, then from ``u`` with damping; None when both fail."""
        for x0, damping, maxfev in ((start, "guarded", 8), (u, "monotone", 25)):
            try:
                sol = newton(self.residual, x0, args=args, tol=self.tol, maxfev=maxfev, damping=damping, backward_tol=self.tol)
            except NewtonBreakdown:
                continue
            if sol.success and sol.x[:, 0].min() > 0:     # a nan fails this too
                return sol.x
            self.damped += 1
        return None

    # codehealth: allow params -- the state of one time step and its Newton start
    def _advance(self, u, dt, step, W, start=None, first=False, depth=0):
        """One time step; a step that Newton cannot take is halved, and counted.

        ``first`` marks the first time step of a march, where a halving is expected in the steps with feed.

        Returns the new state, the wall temperature and the list of ``(length, state)`` of the steps taken.
        """
        T = u[:, 1] * 100.0
        old = (u[:, 0] * self.pr.y_F, T, u[:, 2].copy(), (u[:, 4] if step.closed else step.P) * BAR / (R * T))
        x = self._solve(u, u if start is None else start, (old, dt, step, W))
        if x is not None:
            self.n_steps += 1
            return x, self._wall(100 * x[:, 1], step.Tw, W, dt)[1], [(dt, x)]
        if depth > 9:
            raise RuntimeError(f"{step.kind}: no convergence at dt = {dt:g} s")
        self.halved[step.kind] += 1
        self.halved_later += not (first and step.feed)
        u, W, a = self._advance(u, dt / 2, step, W, first=first, depth=depth + 1)
        u, W, b = self._advance(u, dt / 2, step, W, first=first, depth=depth + 1)
        return u, W, a + b

    def state(self, y, T, P=None):
        """A flat state (mole fraction, temperature) in equilibrium at pressure ``P``."""
        P = self.pr.P if P is None else P
        u = np.empty((self.N, 4))
        u[:] = np.array([y, T, self.mat.n(y * P, T), self.pr.F0]) / self.scale[:4]
        return u

    def _book(self, parts, Tw):
        """CO2 and N2 out, heat from the wall and heat convected in, per area or volume, over the steps taken."""
        pr, total = self.pr, np.zeros(4)
        for h, v in parts:
            F, y = v[-1, 3] * pr.F0, v[-1, 0] * pr.y_F
            T = 100 * np.concatenate([[pr.T_feed / 100], v[:, 1]])
            gas = pr.cpg * np.sum(np.concatenate([[1.0], v[:-1, 3]]) * pr.F0 * np.diff(T)) / pr.L
            total += h * np.array([F * y, F * (1 - y), pr.US * (Tw - 100 * v[:, 1].mean()), gas])
        return total

    def _extrapolate(self, new, u):
        """Linear extrapolation in time, the next Newton start."""
        x = 2 * new - u
        x[:, 0] = np.clip(x[:, 0], 1e-3, None)
        return x

    def heating(self, u, t_end, n_t):
        """Heating with the end at z = 0 open. The gas flows towards z = 0, so the march uses mirrored arrays."""
        u = u[::-1, :4].copy()
        u[:, 3] = 0.0
        u, out = self._open(u, t_end, n_t, Step("heat", self.pr.T_heat, self.pr.P))
        return u[::-1].copy(), out

    # codehealth: allow params -- the state, the time grid and the outputs of one march
    def adsorbing(self, u, t_end, n_t, snapshots=(), wall0=None):
        """Adsorption with feed at z = 0 and constant pressure; ``wall0`` is the starting wall temperature."""
        return self._open(u[:, :4].copy(), t_end, n_t, Step("ads", self.T_cool, self.pr.P), snapshots, wall0)

    # codehealth: allow params -- the state, the time grid, the kind of step and two outputs of one time march
    def _open(self, u, t_end, n_t, step, snapshots=(), wall0=None):
        """March an open step; returns the end state and the histories."""
        dt, start, snap, total = t_end / n_t, None, {}, np.zeros(4)
        W = np.full(self.N, step.Tw if wall0 is None else wall0, float)
        look = lambda t, u: (t, u[:, 2].mean(), 100 * u[:, 1].max(), u[-1, 0] * self.pr.y_F, *total)  # noqa: E731
        hist = [look(0.0, u)]
        for i in range(n_t):
            new, W, parts = self._advance(u, dt, step, W, start, first=i == 0)
            start = self._extrapolate(new, u) if i > 1 else None
            u, total = new, total + self._book(parts, step.Tw)
            hist.append(look((i + 1) * dt, u))
            if i + 1 in snapshots:
                snap[i + 1] = u * self.scale[:4]
        out = dict(zip(("t", "n", "T_max", "y_out", "lost", "N2_out", "heat", "gas"), np.array(hist).T))
        return u, out | dict(N1=total[0], N2=total[1], Q=total[2], snap=snap)

    def cooling(self, u, P, t_end, n_t):
        """Cooling with both ends closed and P(t) unknown; returns the end state, the pressure and the flow range."""
        u = np.column_stack([u[:, :4], np.full(self.N, P)])
        u[:, 3] = 0.0
        step, W, flow = Step("cool", self.T_cool), np.full(self.N, self.T_cool), [0.0]
        for i in range(n_t):
            u, W, _ = self._advance(u, t_end / n_t, step, W, first=i == 0)
            flow += [u[:, 3].min(), u[:, 3].max()]
        return u, dict(P=u[-1, 4], F_min=min(flow), F_max=max(flow))

    def pressurising(self, u, P, dt):
        """Pressurisation with feed, far end closed, until the bed is at ``pr.P``; returns the end state and time."""
        u = np.column_stack([u[:, :4], np.full(self.N, P)])
        step, W, t = Step("press", self.T_cool), np.full(self.N, self.T_cool), 0.0
        for i in range(1000):
            new, W, _ = self._advance(u, dt, step, W, first=i == 0)
            if new[-1, 4] >= self.pr.P:
                new, h = self._reach(u, new, dt, step, W)
                return new, t + h
            u, t = new, t + dt
        raise RuntimeError("pressurisation: pressure not reached")

    # codehealth: allow params -- the bracket of one secant search
    def _reach(self, u, new, dt, step, W):
        """The last step of the pressurisation: its length is the root of P(h) = P (secant method)."""
        a, b, fa, fb = 0.0, dt, u[-1, 4] - self.pr.P, new[-1, 4] - self.pr.P
        for _ in range(30):
            h = b - fb * (b - a) / (fb - fa)
            new, _, _ = self._advance(u, h, step, W)
            a, b, fa, fb = b, h, fb, new[-1, 4] - self.pr.P
            if abs(fb) < 1e-10:
                return new, h
        raise RuntimeError("pressurisation: end time not found")


# codehealth: allow params -- the operating point, the grid and the outputs of one run
def adsorption(mat, pr, TL, TH=None, sc=None, N=60, n_t=240, times=1.0, snapshots=(), **kw):
    """The adsorption step from the shortcut's flat state after pressurisation.

    Returns the gain fraction ``f`` = (mean loading at ``times * t_ads`` minus n1)/(n0 - n1), the lost
    fraction of the CO2 fed, the largest temperature, the histories and the heat ceiling ``H``.
    """
    sc = shortcut(mat, pr, TL, TH) if sc is None else sc
    iso = kw.pop("isothermal", False)
    wall0 = None
    if kw.get("wall_state"):                          # wall at its steady temperature between bed and coolant
        hi, ho = 20.0 * pr.r_i, 100.0 * pr.r_o
        wall0 = (hi * TL + ho * pr.T_cool) / (hi + ho)
    col = Column(mat, pr, N, T_fixed=TL if iso else None, **kw)
    u, h = col.adsorbing(col.state(sc["yp"], TL), times * sc["ta"], n_t, snapshots, wall0)
    gain = (h["n"] - sc["n1"]) / (sc["n0"] - sc["n1"])
    t = times * sc["ta"]
    TF = mat.T_step(pr.y_F * pr.P)
    Q = pr.rho * mat.dH * (sc["n0"] - sc["n1"])
    return dict(f=gain[-1], lost=h["N1"] / (pr.F0 * pr.y_F * t), n=h["n"][-1], T_max=h["T_max"].max(), TF=TF,
                gain=gain, hist=h, sc=sc, col=col, H=heat_ceiling(mat, pr, TL, sc),
                budget=(col.Cb * (100 * u[:, 1].mean() - TL) / Q, -h["Q"] / Q, h["gas"][-1] / Q),
                halved=col.halved["ads"], y=u[:, 0] * pr.y_F, T=100 * u[:, 1])


# codehealth: allow params -- the operating point plus a switch for the break table
def heat_ceiling(mat, pr, TL, sc, wall=True):
    """Heat that leaves with the whole bed at the step temperature for the whole step, over the heat of the gain."""
    TF, t = mat.T_step(pr.y_F * pr.P), sc["ta"]
    q = pr.rho * mat.cp * (TF - TL) + wall * pr.US * (TF - pr.T_cool) * t
    q += pr.F0 * pr.cpg / pr.L * (TF - pr.T_feed) * t
    return q / (pr.rho * mat.dH * (sc["n0"] - sc["n1"]))


# codehealth: allow params -- the operating point plus a switch for the break table
def slice_estimate(mat, pr, TL, sc, n=800, supply=True):
    """Gain fraction from one slice of the bed and the CO2 supply: no column is solved and nothing is fitted.

    A slice jumps adiabatically along the feed isobar, then cools to the wall with its isobar loading. The
    front advances so that all slices together take up the CO2 that is fed. ``supply=False`` lets every slice
    see the feed from t = 0.
    """
    p, Cb, gain = pr.y_F * pr.P, pr.rho * mat.cp, sc["n0"] - sc["n1"]
    hot = find_roots(lambda T: Cb * (T - TL) - pr.rho * mat.dH * (mat.n(p, T) - sc["n1"]), TL, TL + 200, n_scan=200)
    if len(hot["roots"]) != 1:
        raise RuntimeError("slice: the adiabatic state is not unique")
    T0 = hot["roots"][0]
    # cooling time as a quadrature in ln(T - T_cool), which is even in time for a constant heat capacity
    x = np.linspace(np.log(T0 - pr.T_cool), np.log(T0 - pr.T_cool) - 12, 24001)
    T = pr.T_cool + np.exp(x)
    load, _, n_T = mat.derivatives(p, T)
    g = (Cb - pr.rho * mat.dH * n_T) / pr.US
    t = np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * (x[0] - x[1]))])
    grid = np.linspace(0, sc["ta"], n + 1)
    a = PchipInterpolator(t, (load - sc["n1"]) / gain)(grid)
    if not supply:
        return float(a[-1])
    da, dx = np.diff(a), np.zeros(n)
    covered = 0.0
    for i in range(n):
        dx[i] = max((1 / n - dx[:i] @ da[:i][::-1]) / a[0], 0.0)
        if covered + dx[i] >= 1:
            dx[i] = 1 - covered
            break
        covered += dx[i]
    return float(dx @ a[:0:-1])


# ---------------------------------------------------------------------------------------------- cycle


# codehealth: allow params -- the operating point, the step times and the numerical settings of one cycle run
def cycle(mat, pr, TL, times, N=30, steps=(60, 60, 120), dt_press=0.2, tol=1e-5, max_pass=15, isothermal=False,
          start=None):
    """March the four resolved steps to the cyclic steady state.

    Parameters
    ----------
    times : (t_heat, t_cool, t_ads), s
        The pressurisation ends when the bed reaches ``pr.P``.
    isothermal : bool
        Hold the bed at ``TL`` during pressurisation and adsorption, the shortcut's assumption.
    start : ndarray or None
        Start state, such as ``state`` of another run; the default is the bed in equilibrium with the feed at ``TL``.

    Returns
    -------
    dict
        Recovery ``r``, ``balance`` (1 - CO2 lost at the outlet/CO2 fed), purity, productivity, mean loading,
        halvings per kind of step, number of passes.
    """
    th, tc, ta = times
    real = Column(mat, pr, N)
    ads = Column(mat, pr, N, T_fixed=TL) if isothermal else real
    u = real.state(pr.y_F, TL) if start is None else start
    old, hist = None, []
    for i in range(max_pass):
        T0 = 100 * u[:, 1].mean()
        u, h = real.heating(u, th, steps[0])
        TH = 100 * u[:, 1].mean()
        u, c = real.cooling(u, pr.P, tc, steps[1])
        T_cold = 100 * u[:, 1].mean()
        u, tp = ads.pressurising(u, c["P"], dt_press)
        u, a = ads.adsorbing(u, ta, steps[2])
        fed = pr.F0 * pr.y_F * (tp + ta)
        d = dict(r=h["N1"] / fed, balance=1 - a["N1"] / fed, Phi=h["N1"] / (h["N1"] + h["N2"]),
                 Pr=h["N1"] / pr.L * M_CO2 * 3600 / (th + tc + tp + ta), n=u[:, 2].mean(), T_max=a["T_max"].max(),
                 TL=T_cold, TH=TH, PL=c["P"], tp=tp, F_min=c["F_min"], F_max=c["F_max"],
                 e=(h["Q"] + pr.Cw * (TH - T0)) / (h["N1"] / pr.L * M_CO2) / 1e6)
        hist.append(d["r"])
        if old and max(abs(d["r"] - old["r"]), abs(d["n"] - old["n"])) < tol:
            halved = {q: real.halved[q] + (ads.halved[q] if ads is not real else 0) for q in real.halved}
            damped = real.damped + (ads.damped if ads is not real else 0)
            return d | dict(passes=i + 1, halved=halved, damped=damped, hist=hist, state=u, steps=real.n_steps,
                            later=real.halved_later + (ads.halved_later if ads is not real else 0))
        old = d
    raise RuntimeError(f"cycle: not periodic after {max_pass} passes")


# ---------------------------------------------------------------------------------------------- studies

HEAD = {"Mn": (326.0, 387.0), "Fe": (305.0, 351.0)}
NODES = {"Mn": ((310.0, 387.0), (318.0, 387.0), (326.0, 387.0), (334.0, 387.0), (342.0, 387.0), (345.0, 387.0),
                (302.0, 410.0), (334.0, 410.0)),
         "Fe": ((301.0, 348.0), (303.0, 351.0), (305.0, 351.0), (307.0, 351.0), (309.0, 351.0), (311.0, 351.0),
                (301.0, 410.0), (309.0, 410.0))}
SLICE_NODES = (("Mn", 310.0, 387.0), ("Mn", 326.0, 387.0), ("Mn", 334.0, 387.0), ("Fe", 301.0, 348.0),
               ("Fe", 305.0, 351.0), ("Fe", 309.0, 351.0))
T_HOLD = {"Mn": 334.0, "Fe": 309.0}          # the verdict on f is judged up to these adsorption temperatures
LONGER = (1300.0, 900.0, 509.0)              # s, heating, cooling, adsorption (CHOSEN)
COOL_LONG = 3000.0                           # s, the longest cooling step run alone (CHOSEN)
ADS_SHORT = 300.0                            # s, the shortest adsorption step run alone (CHOSEN)
R4_T = (305.0, 419.0)                        # K, adsorption and desorption in the margin study (CHOSEN)
OTHER_X = (10.0, 30.0, 40.0, 75.0)   # K, margins run for MOF-Fe and MOF-Zn (CHOSEN)


@dataclass(frozen=True)
class Config:
    """One configuration of the page: the baseline, a competing reading, or a defect for the break table."""

    pr: Process = Process()
    mn: Material = MN
    fe: Material = FE
    T0_heat: float = 313.5          # reference temperature in the mean heats only
    N: int = 30                     # scans, readings, materials
    N_head: int = 60                # the two head points
    N_iso: int = 120                # the isothermal rows
    k_iso: float = None             # uptake rate in the isothermal rows only
    k_full: tuple = (None, None)    # uptake rate in the full runs only, (Mn, Fe)
    k_slow: float = 0.015           # 1/s, the slower uptake rate, a tenth of the one Hefti et al. assume (CHOSEN)
    gas_heat: bool = True
    wall_at_ads: bool = False       # coolant at T_ads in the adsorption step
    supply: bool = True             # slice estimate with the CO2 supply
    all_readings: bool = True
    jac_dt: float = 1.0             # time step of the Jacobian over that of the residual, in the Jacobian check only

    def mat(self, key):
        return {"Mn": self.mn, "Fe": self.fe}.get(key) or MATERIALS[key]


C0 = Config()
RUNS = []                                    # (halvings outside the first step, halvings, damped retries) of every column run


@lru_cache(maxsize=None)
def _sc(mat, pr, TL, TH):
    return shortcut(mat, pr, TL, TH)


# codehealth: allow params -- the hashable arguments of one cached run
@lru_cache(maxsize=None)
def _ads(mat, pr, TL, TH, N, times=1.0, snapshots=(), **kw):
    if pr == Process(P=pr.P, p_flux=pr.p_flux):
        sc = _sc(mat, pr, TL, TH)
    else:                                    # t_ads and the states do not depend on U or cpg
        sc = _sc(mat, replace(pr, U=Process.U, cpg=Process.cpg), TL, TH)
    d = adsorption(mat, pr, TL, TH, sc=sc, N=N, n_t=int(round(4 * N * times)), times=times, snapshots=snapshots, **kw)
    RUNS.append((d["col"].halved_later, d["halved"], d["col"].damped))
    return d


# codehealth: allow params -- the hashable arguments of one cached run
@lru_cache(maxsize=None)
def _cycle(mat, pr, TL, times, N, isothermal=False, start=None):
    n = 2 * N
    first = None if start is None else _cycle(*start)["state"]
    d = cycle(mat, pr, TL, times, N=N, steps=(n, n, 2 * n), isothermal=isothermal, start=first)
    RUNS.append((d["later"], sum(d["halved"].values()), d["damped"]))
    return d


def _kw(cfg, TL, key=None):
    kw = {}
    if not cfg.gas_heat:
        kw["gas_heat"] = False
    if cfg.wall_at_ads:
        kw["T_wall"] = TL
    if key is not None and cfg.k_full[key == "Fe"] is not None:
        kw["k"] = cfg.k_full[key == "Fe"]
    return kw


def study_heats(cfg, data):
    """R1: mean heats, step temperatures."""
    out = {}
    for key in MATERIALS:
        m = cfg.mat(key)
        out[f"c1_heat_{key}"] = replace(m, T0=cfg.T0_heat).mean_heat() / 1e3
        out[f"TF_{key}"], out[f"Tdes_{key}"] = m.T_step(cfg.pr.y_F * cfg.pr.P), m.T_step(cfg.pr.P)
    out["c1_max_dev"] = max(abs(out[f"c1_heat_{k}"] - MATERIALS[k].dH / 1e3) for k in MATERIALS)
    return out


def shortcut_map(mat, pr, T_ads, T_des):
    """The shortcut on a grid of nodes, arrays of shape (T_des, T_ads); 100 steps, 32 nodes, 201 scan points."""
    a, b = np.meshgrid(T_ads, T_des)
    ok = b >= a + 5.0                        # nodes with a smaller swing are left out (nan)
    s = shortcut(mat, pr, a[ok], b[ok], n_step=100, nodes=32, n_scan=201)
    out = {k: np.full(a.shape, np.nan) for k in s}
    for k, v in s.items():
        out[k][ok] = v
    return out | dict(T_ads=a, T_des=b)


def _printed_optimum(data, key, col):
    f = data["fig7"]
    return f[(f.material == f"MOF-{key}") & (f.quantity == col)].iloc[0]


def _specification(s, key):
    """Nodes of a map with purity 0.96 and recovery 0.90, the best of them, and the highest recovery at that purity."""
    spec = (s["Phi"] >= 0.96) & (s["r"] >= 0.90)
    j = np.unravel_index(np.argmax(np.where(spec, s["Pr"], 0)), spec.shape)
    best = tuple(s[q][j] for q in ("T_ads", "T_des", "Pr", "r")) if spec.any() else None
    return {f"spec_nodes_{key}": int(spec.sum()), f"spec_r_max_{key}": np.max(s["r"][s["Phi"] >= 0.96]), f"spec_best_{key}": best}


def study_optima(cfg, data):
    """R2: optima of Hefti Fig. 7 on 1 K nodes, and the best node that meets the specification."""
    out, dev, miss = {"maps": {}}, [], {"Pr": [], "e": []}
    for key, low in (("Mn", 371.0), ("Fe", 341.0)):
        s = shortcut_map(cfg.mat(key), cfg.pr, np.arange(301.0, 361.0), np.arange(low, 420.0))
        out["maps"][key] = s
        for q, col, sign in (("Pr", "max_productivity", 1), ("e", "min_energy", -1)):
            j = np.unravel_index(np.nanargmax(sign * s[q]), s[q].shape)       # 1 K nodes, as the source's own scan
            row = _printed_optimum(data, key, col)
            out |= {f"c2_{q}_{key}_Tads": s["T_ads"][j], f"c2_{q}_{key}_Tdes": s["T_des"][j], f"c3_{q}_{key}": s[q][j]}
            dev += [abs(s["T_ads"][j] - row.T_ads_K), abs(s["T_des"][j] - row.T_des_K)]
            miss[q].append((s[q][j] - row.printed_label) / (row.printed_label if q == "Pr" else 1))
        out |= _specification(s, key)
    return out | dict(c2_dev_max=max(dev), c3_Pr_dev=max(map(abs, miss["Pr"])), c3_e_dev=max(map(abs, miss["e"])),
                      dPr=miss["Pr"], de=miss["e"])


def study_contours(cfg, data):
    """R2: recovery contours of Hefti Fig. 6; the offset is computed minus DIGITISED adsorption temperature."""
    rows = []
    for q in data["fig6"].itertuples():
        mat = cfg.mat(q.material[-2:])
        f = lambda T: shortcut(mat, cfg.pr, T, q.T_des_K, n_step=60, nodes=24, n_scan=201)["r"] - q.recovery_label  # noqa: E731
        root = find_roots(f, q.T_ads_K - 3, q.T_ads_K + 3, n_scan=4, xtol=1e-6)["roots"]
        rows.append((q.material, float(q.T_des_K), q.recovery_label, q.T_ads_K, root[0] if len(root) == 1 else np.nan))
    off = [r[4] - r[3] for r in rows]
    pick = lambda m, T: max(abs(o) for o, r in zip(off, rows) if r[0] == m and r[1] == T)  # noqa: E731
    return dict(contours=rows, c4_mn_max=pick("MOF-Mn", 410.0), c4_fe_max=pick("MOF-Fe", 410.0),
                c4_fe390_max=pick("MOF-Fe", 390.0))


def study_isothermal(cfg, data):
    """R3: the two isothermal rows, on the finest grid."""
    out = {}
    for key, (a, b) in HEAD.items():
        k = {} if cfg.k_iso is None else dict(k=cfg.k_iso)
        out[f"f_iso_{key}"] = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N_iso, isothermal=True, **k)["f"]
        out[f"f_iso_eq_{key}"] = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N_iso, isothermal=True, k=np.inf)["f"]
        half = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N_iso // 2, isothermal=True, **k)["f"]
        out[f"f_iso_limit_{key}"] = 2 * out[f"f_iso_{key}"] - half        # first order in N, 4 N steps
    out["c5_f_iso_min"] = min(out["f_iso_Mn"], out["f_iso_Fe"])
    out["iso_loss"] = 1 - out["c5_f_iso_min"]
    return out


def study_heads(cfg, data):
    """R3: the head points with heat, in equilibrium and with the printed uptake rate."""
    out = {}
    for key, (a, b) in HEAD.items():
        m = cfg.mat(key)
        d = _ads(m, cfg.pr, a, b, cfg.N_head, snapshots=SNAPS(cfg.N_head), **_kw(cfg, a, key))
        q = _ads(m, cfg.pr, a, b, cfg.N_head, k=np.inf, **_kw(cfg, a))
        out |= {f"head_{key}": d, f"f_{key}": d["f"], f"f_heq_{key}": q["f"], f"lost_{key}": d["lost"],
                f"T_max_{key}": d["T_max"], f"T_max_heq_{key}": q["T_max"], f"navg_{key}": d["n"],
                f"c8_gap_{key}": d["TF"] - d["T_max"], f"c7_share_{key}": (1 - q["f"]) / (1 - d["f"]),
                f"H_{key}": d["H"], f"budget_{key}": d["budget"]}
    out["c7_share_min"] = min(out["c7_share_Mn"], out["c7_share_Fe"])
    out["c8_gap_min"], out["c8_gap_max"] = sorted((out["c8_gap_Mn"], out["c8_gap_Fe"]))
    return out


def study_slowrate(cfg, data):
    """R3: the head points with a slower uptake rate, isothermal and with heat, at the scan grid."""
    out = {}
    for key, (a, b) in HEAD.items():
        out[f"f_iso_slow_{key}"] = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N, isothermal=True, k=cfg.k_slow)["f"]
        out[f"f_slow_{key}"] = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N, k=cfg.k_slow)["f"]
    return out


def SNAPS(N):
    """Step numbers of the four profiles drawn: 0.1, 0.4, 0.7 and 1 times t_ads."""
    return tuple(int(round(4 * N * q)) for q in (0.1, 0.4, 0.7, 1.0))


def study_variants(cfg, data):
    """R3: one more assumption changed at a time, at the scan grid."""
    out = {}
    for key, (a, b) in HEAD.items():
        m = cfg.mat(key)
        out[f"var_base_{key}"] = _ads(m, cfg.pr, a, b, cfg.N)["f"]
        out[f"var_local_{key}"] = _ads(m, cfg.pr, a, b, cfg.N, heat="isotherm")["f"]
        out[f"var_wall_{key}"] = _ads(m, cfg.pr, a, b, cfg.N, T_wall=a)["f"]
        out[f"var_wallstate_{key}"] = _ads(m, cfg.pr, a, b, cfg.N, wall_state=True)["f"]
        out[f"var_U4_{key}"] = _ads(m, replace(cfg.pr, U=4 * cfg.pr.U), a, b, cfg.N)["f"]
        T = np.linspace(a, m.T_step(0.12) + 5, 400)
        n = m.n(0.12, T)
        h = m.isosteric_heat(0.12, T[(n > 0.25 * n[0]) & (n < 0.75 * n[0])]) / 1e3
        out[f"qst_{key}"] = (h.min(), h.max())
    return out


def _cross(x, y, level):
    """The one crossing of level by the monotone interpolant of samples of a computed history."""
    f = PchipInterpolator(x, y)
    r = find_roots(lambda t: float(f(t)) - level, x[0], x[-1], n_scan=len(x))["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} crossings of {level}")
    return r[0]


def study_time(cfg, data):
    """R3: what more time does; early breakthrough, the time of f = 1 and the CO2 lost by then."""
    out = {}
    for key, span in (("Mn", 1.5), ("Fe", 3.0)):
        a, b = HEAD[key]
        d = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N, times=span)
        h, sc = d["hist"], d["sc"]
        t = h["t"] / sc["ta"]
        yp = sc["yp"]
        t5 = _cross(t, h["y_out"], yp + 0.05 * (cfg.pr.y_F - yp))
        t1 = _cross(t, d["gain"], 1.0)
        fed = cfg.pr.F0 * cfg.pr.y_F * h["t"][1:]
        lost = PchipInterpolator(t[1:], h["lost"][1:] / fed)
        out |= {f"time_{key}": d, f"t5_{key}": t5, f"f5_{key}": float(PchipInterpolator(t, d["gain"])(t5)),
                f"t1_{key}": t1, f"lost1_{key}": float(lost(t1)), f"f_end_{key}": d["f"]}
    return out


# codehealth: allow params -- the changed inputs of one reading
def _reading(cfg, label, pr, **kw):
    """One reading: f with heat for both materials, then f of the isothermal column."""
    iso = replace(pr, U=Process.U, cpg=Process.cpg)                   # the isothermal column has no U and no cpg
    heat = [_ads(cfg.mat(k), pr, *HEAD[k], cfg.N, **kw, **_kw(cfg, HEAD[k][0]))["f"] for k in HEAD]
    return [label] + heat + [_ads(cfg.mat(k), iso, *HEAD[k], cfg.N, isothermal=True)["f"] for k in HEAD]


def study_readings(cfg, data):
    """C6: the 16 combinations of four inputs, and the isotherm's own heat with and without gas heat capacity."""
    pr = cfg.pr
    combos = [(pr.U, pr.cpg, pr.p_flux, pr.P)]
    if cfg.all_readings:
        combos = list(product((pr.U, 20.0), (pr.cpg, 0.0), (1.1, 1.0), (1.0, 1.1)))
    rows = [_reading(cfg, c, replace(pr, U=c[0], cpg=c[1], p_flux=c[2], P=c[3])) for c in combos]
    if cfg.all_readings:
        rows.append(_reading(cfg, "local isosteric heat", pr, heat="isotherm"))
        rows.append(_reading(cfg, "local heat, no gas heat capacity", replace(pr, cpg=0.0), heat="isotherm"))
    f = np.array([r[1:] for r in rows])
    return dict(readings=rows, c6_gap_min=float((f[:, 2:] - f[:, :2]).min()), c6_order_min=float((f[:, 0] - f[:, 1]).min()),
                read_min_Mn=f[:, 0].min(), read_max_Mn=f[:, 0].max(), read_min_Fe=f[:, 1].min(), read_max_Fe=f[:, 1].max())


def _node(cfg, key, a, b):
    m = cfg.mat(key)
    d = _ads(m, cfg.pr, a, b, cfg.N, **_kw(cfg, a))
    return dict(f=d["f"], H=d["H"], H_nowall=heat_ceiling(m, cfg.pr, a, d["sc"], wall=False), over=d["T_max"] - d["TF"], sc=d["sc"])


def _f_range(rows, key):
    f = [r["f"] for q, r in rows.items() if q[0] == key and q[1] <= T_HOLD[key]]
    return {f"map_f_min_{key}": min(f), f"map_f_max_{key}": max(f)}


def study_nodes(cfg, data):
    """R3 and R5: f over adsorption and desorption temperatures, the ceiling H and the slice estimate."""
    rows = {(key, a, b): _node(cfg, key, a, b) for key in NODES for a, b in NODES[key]}
    every = {q: slice_estimate(cfg.mat(q[0]), cfg.pr, q[1], r["sc"], supply=cfg.supply) for q, r in rows.items()}
    est = {q: every[q] for q in SLICE_NODES}
    below = max(abs(every[q] - r["f"]) for q, r in rows.items() if r["f"] < 1)
    low = [r for r in rows.values() if r["H"] < 1 and r["over"] <= 0]
    out = dict(nodes=rows, est=est, est_all=every, slice_below=below, est_345=every["Mn", 345.0, 387.0], c11_max=max(abs(est[q] - rows[q]["f"]) for q in est), c10_n=len(low),
               c10_min=min(r["H"] - r["f"] for r in low), c10_min_nowall=min(r["H_nowall"] - r["f"] for r in low),
               c15_f334=rows["Mn", 334.0, 387.0]["f"], c15_f345=rows["Mn", 345.0, 387.0]["f"])
    return out | _f_range(rows, "Mn") | _f_range(rows, "Fe")


# codehealth: allow params -- the operating point of one run and its changed inputs
def step_run(cfg, margin, pr=None, **kw):
    """The adsorption step at 305 K, after desorption at 419 K, with the isotherm step moved.

    The material is MOF-Mn, or ``mat=...``.

    The step temperature at the CO2 pressure of the feed is placed ``margin`` kelvin above the
    coolant; feed and coolant are those of ``pr`` (default ``cfg.pr``).
    """
    pr = pr or cfg.pr
    mat = kw.pop("mat", cfg.mn).with_step_at(pr.T_cool + margin, p=pr.y_F * pr.P)
    return _ads(mat, pr, *R4_T, cfg.N, **kw)


def study_margin(cfg, data):
    """R4: how far the step must lie above the coolant for 80 % of the isothermal gain."""
    pr = cfg.pr
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 72.0, 84.0, 96.0])
    f = np.array([step_run(cfg, q)["f"] for q in x])
    iso = np.array([step_run(cfg, q, isothermal=True)["f"] for q in (x[0], x[4], x[8])])
    d = np.sign(np.diff(f))
    if np.sum(d[1:] != d[:-1]) != 1:
        raise RuntimeError("margin: the scan does not have one extreme")
    top = minimize_scalar(lambda q: -step_run(cfg, float(q))["f"], bounds=(72.0, 96.0), method="bounded",
                          options=dict(xatol=3.0))
    cases = (("base", pr, {}, 40, 50), ("U2", replace(pr, U=2 * pr.U), {}, 24, 34), ("Uhalf", replace(pr, U=pr.U / 2), {}, 60, 72),
             ("dH2", pr, dict(mat=replace(cfg.mn, dH=cfg.mn.dH / 2)), 20, 32), ("local", pr, dict(heat="isotherm"), 48, 60),
             ("combo", replace(pr, U=20.0, cpg=0.0, p_flux=1.0), {}, 31, 41))
    out = dict(margin_x=x, margin_f=f, margin_iso=iso, top_f=-top.fun, top_x=top.x)
    for name, p, kw, lo, hi in cases:
        r = find_roots(lambda q: step_run(cfg, float(q), p, **kw)["f"] - 0.8, lo, hi, n_scan=2, xtol=0.1)["roots"]
        if len(r) != 1:
            raise RuntimeError(f"margin {name}: {len(r)} roots")
        out[f"margin_{name}"] = r[0]
    rule = lambda s: 45.0 * s**0.6                                                              # noqa: E731
    out["rule_err"] = max(abs(out[f"margin_{n}"] - rule(s)) for n, s in (("base", 1), ("U2", 0.5), ("Uhalf", 2)))
    out["rule_err_dH2"] = out["margin_dH2"] - rule(0.5)
    same = []
    for name, p in (("U2", replace(pr, Q=pr.Q / 2)), ("U2", replace(pr, L=2 * pr.L)), ("Uhalf", replace(pr, L=pr.L / 2))):
        same.append(step_run(cfg, out[f"margin_{name}"], p)["f"] - 0.8)
    out["rule_group"] = max(map(abs, same))
    out["rule_linear_err"] = max(abs(out[f"margin_{n}"] - 45.0 * s) for n, s in (("base", 1), ("U2", 0.5), ("Uhalf", 2)))
    out["rule_group_one_side"] = abs(step_run(cfg, out["margin_U2"])["f"] - 0.8)
    return out


def study_materials(cfg, data):
    """R3: the printed materials that the head points leave out, at 305 K."""
    out = {}
    for key, b in (("Zn", 351.0), ("A", 385.0), ("B", 398.0), ("Mg", 419.0)):
        out[f"mat_f_{key}"] = _ads(cfg.mat(key), cfg.pr, 305.0, b, cfg.N)["f"]
        out[f"mat_iso_{key}"] = _ads(cfg.mat(key), cfg.pr, 305.0, b, 2 * cfg.N, isothermal=True)["f"]
    return out


def study_cycles(cfg, data):
    """R6: the resolved cycle at the shortcut's step times, its isothermal limit, and the changed step times."""
    out = {}
    for key, (a, b) in HEAD.items():
        m, sc = cfg.mat(key), _sc(cfg.mat(key), cfg.pr, a, b)
        t = (sc["th"], sc["tc"], sc["ta"])
        out[f"cyc_{key}"] = _cycle(m, cfg.pr, a, t, cfg.N)
        out[f"iso_{key}"] = _cycle(m, cfg.pr, a, t, cfg.N, isothermal=True)
        for tag, d in ((f"cyc_{key}", out[f"cyc_{key}"]), (f"iso_{key}", out[f"iso_{key}"]), (f"sc_{key}", sc)):
            out |= {f"{tag}_{q}": d[q] for q in ("r", "Phi", "Pr", "e")}
        out[f"cyc_{key}_n"] = out[f"cyc_{key}"]["n"]
        out[f"c12_drop_{key}"] = sc["r"] - out[f"cyc_{key}"]["r"]
        out[f"c13_gap_{key}"] = abs(sc["r"] - out[f"iso_{key}"]["r"])
    a, b = HEAD["Mn"]
    sc = _sc(cfg.mn, cfg.pr, a, b)
    d = _cycle(cfg.mn, cfg.pr, a, LONGER, cfg.N, start=(cfg.mn, cfg.pr, a, (sc["th"], sc["tc"], sc["ta"]), cfg.N))
    out |= {"cyc_long": d, "long_r": d["r"], "long_Pr": d["Pr"], "long_Phi": d["Phi"], "long_n": d["n"], "long_e": d["e"]}
    out["c12_drop_min"] = min(out["c12_drop_Mn"], out["c12_drop_Fe"])
    out["c13_gap_max"] = max(out["c13_gap_Mn"], out["c13_gap_Fe"])
    q = out["cyc_Fe"]                        # the defect of the break table: pressurisation feed not counted
    ta = _sc(cfg.fe, cfg.pr, *HEAD["Fe"])["ta"]
    out["balance_no_press"] = abs(q["r"] - 1 + (1 - q["balance"]) * (ta + q["tp"]) / ta)
    out["balance_max"] = max(abs(q["r"] - q["balance"]) for q in (d, *[out[f"{t}_{k}"] for t in ("cyc", "iso") for k in HEAD]))
    return out


def study_onechange(cfg, data):
    """R6: the step times of MOF-Mn changed one at a time, and the page's changed step times."""
    a, b = HEAD["Mn"]
    m, sc = cfg.mn, _sc(cfg.mn, cfg.pr, a, b)
    own = (sc["th"], sc["tc"], sc["ta"])
    runs = dict(cool_only=(own[0], LONGER[1], own[2]), cool_long=(own[0], COOL_LONG, own[2]),
                ads_only=(own[0], own[1], LONGER[2]), ads_short=(own[0], own[1], ADS_SHORT),
                both=(own[0], LONGER[1], LONGER[2]), long=LONGER)
    out = dict(own_times=own, sc_Mn_e=sc["e"])
    for tag, t in runs.items():
        d = _cycle(m, cfg.pr, a, t, cfg.N, start=(m, cfg.pr, a, own, cfg.N))
        out |= {f"{tag}_r": d["r"], f"{tag}_Pr": d["Pr"], f"{tag}_Phi": d["Phi"], f"{tag}_e": d["e"], f"{tag}_TL": d["TL"],
                f"{tag}_times": t}
    out["long_Pr_drop"] = 1 - out["long_Pr"] / sc["Pr"]
    return out


def study_othersteps(cfg, data):
    """R4: the step of MOF-Fe and of MOF-Zn moved as that of MOF-Mn is, and two other feed compositions.

    For a feed composition the step is placed at the feed pressure; ``feed`` holds the margin for f = 0.8 and the fit.
    """
    out = dict(feed={})
    for y, lo, hi in ((0.06, 24.0, 36.0), (0.18, 49.0, 63.0)):
        p = replace(cfg.pr, y_F=y)
        mat = lambda q: cfg.mn.with_step_at(p.T_cool + float(q), p=y * p.P)                  # noqa: B023, E731
        r = find_roots(lambda q: adsorption(mat(q), p, *R4_T)["f"] - 0.8, lo, hi, n_scan=2, xtol=0.1)["roots"]    # noqa: B023
        if len(r) != 1:
            raise RuntimeError(f"feed composition {y}: {len(r)} roots")
        out["feed"][y] = r[0], 45.0 * (p.dT_star(cfg.mn) / 56.0)**0.6
    for tag, key in (("fe", "Fe"), ("zn", "Zn")):
        out[f"{tag}_step_max"] = max(step_run(cfg, float(x), mat=cfg.mat(key))["f"] for x in OTHER_X)
    return out


def study_ladder(cfg, data):
    """V6: f on four grids with 4 N time steps, against the extrapolated BDF value of the check table."""
    out, table = {}, {}
    for key, (a, b) in HEAD.items():
        f = lambda n: _ads(cfg.mat(key), cfg.pr, a, b, n, **(dict(snapshots=SNAPS(n)) if n == cfg.N_head else {}),  # noqa: E731
                           **_kw(cfg, a, key))["f"]
        o = observed_orders(f, (15, 30, 60, 120))
        ref = float(data["cv"].loc[f"uptake_f_{key}", "value"])
        e = [abs(v - ref) for v in o["values"]]
        table[key] = dict(values=o["values"], orders=o["orders"], limit=o["extrapolated"], ref=ref,
                          against=[np.log2(p / q) for p, q in zip(e, e[1:])])
        out[f"c14_gap_{key}"] = e[2]
        out[f"c14_limit_gap_{key}"] = abs(o["extrapolated"] - ref)
    return out | dict(ladder=table, c14_gap_max=max(out["c14_gap_Mn"], out["c14_gap_Fe"]))


def study_c14(cfg, data):
    """The gap of C14 alone, for the break table."""
    gap = [abs(_ads(cfg.mat(k), cfg.pr, *HEAD[k], cfg.N_head, snapshots=SNAPS(cfg.N_head), **_kw(cfg, HEAD[k][0], k))["f"]
               - float(data["cv"].loc[f"uptake_f_{k}", "value"])) for k in HEAD]
    return dict(c14_gap_Mn=gap[0], c14_gap_Fe=gap[1], c14_gap_max=max(gap))


def study_checks(cfg, data):
    """V4 and V7: the time of the isothermal equilibrium front, and the Jacobians of three kinds of step."""
    out = {}
    for key, (a, b) in HEAD.items():
        d = _ads(cfg.mat(key), cfg.pr, a, b, cfg.N_iso // 2, times=1.05, isothermal=True, k=np.inf)
        yp = d["sc"]["yp"]
        out[f"front_{key}"] = _cross(d["hist"]["t"], d["hist"]["y_out"], 0.5 * (yp + cfg.pr.y_F)) / d["sc"]["ta"] - 1
        hold = cfg.pr.L / cfg.pr.F0 * cfg.pr.eps * cfg.pr.P * BAR / (R * a)
        ta = d["sc"]["ta"]                   # the defect of the break table: the factor 1/(1 - y_F) left out
        out[f"front_no_inert_{key}"] = (1 + out[f"front_{key}"]) * ta / (hold + (ta - hold) * (1 - cfg.pr.y_F)) - 1
    out["front_max"] = max(abs(out["front_Mn"]), abs(out["front_Fe"]))
    col, worst = Column(cfg.mn, cfg.pr, 10), 0.0
    z = (np.arange(10) + 0.5) / 10
    for step in (Step("ads", 300.0, cfg.pr.P), Step("cool", 300.0), Step("press", 300.0)):
        u = col.state(0.1, 340.0)
        u[:, 0] *= 1 - 0.5 * z
        u[:, 1] += 0.1 * z
        u[:, 2] *= 1 - 0.3 * z
        u[:, 3] = 0.3 * np.cos(3 * z) if step.kind == "cool" else 1 - 0.2 * z
        if step.closed:
            u = np.column_stack([u, np.full(10, 0.6)])
        old = (0.9 * u[:, 0] * cfg.pr.y_F, 100 * u[:, 1] - 1, 0.95 * u[:, 2], np.full(10, 30.0))
        W = np.full(10, 310.0)
        f = lambda v: (col.residual(v, old, 5.0, step, W)[0], col.residual(v, old, 5.0 * cfg.jac_dt, step, W)[1])  # noqa: E731
        worst = max(worst, check_jacobian(f, u, rtol=1e-4)["max_rel_error"])
    return out | dict(jac_err=worst)


STUDIES = dict(heats=study_heats, optima=study_optima, contours=study_contours, isothermal=study_isothermal,
               heads=study_heads, slowrate=study_slowrate, variants=study_variants, time=study_time, readings=study_readings, nodes=study_nodes,
               margin=study_margin, materials=study_materials, cycles=study_cycles, onechange=study_onechange,
               othersteps=study_othersteps,
               ladder=study_ladder, c14=study_c14, checks=study_checks)


def run(cfg=C0, only=None, data=None):
    """Run the named studies (all by default) on one configuration; one dictionary of results."""
    out = {}
    for name in only or STUDIES:
        out.update(STUDIES[name](cfg, data))
    return out


def check_rows(B):
    """The page's value for every row of data/check_values.csv; ``B`` is the baseline ``run``."""
    pr, out = C0.pr, {}
    for key, m in MATERIALS.items():
        out |= {f"Tstep_feed_{key}": m.T_step(0.12), f"Tstep_des_{key}": m.T_step(1.0), f"mean_heat_{key}": B[f"c1_heat_{key}"]}
    for key, p, T in (("Mn", 0.12, 326), ("Mn", 1, 387), ("Fe", 0.12, 305), ("Fe", 1, 351)):
        out[f"n_{key}_{p}bar_{T}K"] = float(C0.mat(key).n(p, float(T)))
    for key, a, b in (("Mn", 326, 387), ("Fe", 305, 351), ("Mn", 334, 387), ("Mn", 345, 387), ("Fe", 301, 348), ("Fe", 301, 400)):
        s = _sc(C0.mat(key), pr, float(a), float(b))
        out |= {f"sc_{key}_{a}_{b}_{q}": s[q] for q in ("th", "tc", "ta", "PL", "yp", "Phi", "r", "Pr", "e")}
    for key in HEAD:
        m = C0.mat(key)
        out |= {f"dTstar_{key}": pr.dT_star(m), f"margin_{key}": m.T_step(0.12) - pr.T_cool, f"H_{key}": B[f"H_{key}"],
                f"uptake_f_{key}": B[f"f_{key}"], f"lost_{key}": B[f"lost_{key}"], f"navg_{key}": B[f"navg_{key}"],
                f"uptake_f_iso_{key}": B[f"f_iso_limit_{key}"], f"css_{key}_r": B[f"cyc_{key}_r"], f"css_{key}_Pr": B[f"cyc_{key}_Pr"]}
    return out | {"css_Mn_Phi": B["cyc_Mn_Phi"], "css_Mn_navg": B["cyc_Mn_n"]}
