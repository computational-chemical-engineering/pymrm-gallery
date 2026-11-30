"""Mehta, Sams and Luss (1981): closed forms and a box scheme on the characteristic grid.

The pseudo-homogeneous plug-flow bed of their eqs 2 and 3 in the paper's groups:
``x = C_A/C_A0``, ``y = T/T_0``, ``f(y) = exp[gamma (1 - 1/y)]``, ``z`` and ``t`` scaled so
that the temperature characteristic has unit slope (``t`` is thermal time) and the
concentration characteristic speed ``v_c``. Everything here is scipy: the steady
profiles (eqs 13a and 13b, the latter corrected), the limiting transient peak (eq 34)
and its cooled form (eq 35, quadrature), the finite-bed exit peak (eq 59, corrected),
the interior of region R4 (eqs 45, 46 corrected, 48) and, as a general solver that uses
none of these, a second-order box scheme on the characteristic grid. Every root is the
single root of ``pymrm.checks.find_roots`` on its physical range.

The misprints are switches, so a break row can inject them through a call argument:
``printed13b`` (eq 13b without the factor exp(-gamma) on its second term),
``printed59`` (eq 59 with theta exp(gamma/theta) not divided by gamma) and
``printed46`` (eq 46 with minus signs on both E1 terms).

No plotting and no data loading.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import exp1, expi

from pymrm.checks import find_roots


@dataclass(frozen=True)
class Case:
    """One bed in the paper's groups (eq 1).

    Attributes
    ----------
    gamma : float
        Activation energy ``E/(R T_0)``.
    beta : float
        Adiabatic temperature rise ``(-dH) C_A0/(rho_f c_f T_0)``.
    theta : float
        New feed temperature after the step, in units of ``T_0``.
    U : float
        Wall heat-transfer group (0: adiabatic).
    y_w : float
        Coolant temperature in units of ``T_0``.
    v_c : float
        Ratio of the concentration to the temperature propagation speed.
    z_r : float
        Bed length.
    """

    gamma: float = 12.0
    beta: float = 0.15
    theta: float = 0.98
    U: float = 0.0
    y_w: float = 0.9
    v_c: float = 500.0
    z_r: float = 2.0


T = Case()                                          # Figs 9, 10, 13
T8 = Case(beta=0.22, U=1.0, y_w=0.9)                # Fig. 8 (zeroth order, cooled)
Y_TOP = 1e4                                         # top of the y_p axis of Figs 4, 5


def one_root(f, lo, hi, what, n_scan=40, log=False, xtol=1e-15):
    """The single root of ``f`` on ``[lo, hi]`` (``find_roots``), or raise."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(r["roots"]) != 1:
        raise ValueError(f"{what}: {r['message']} on [{lo:g}, {hi:g}]")
    return r["roots"][0]


def f_arr(y, c):
    """Arrhenius factor ``f = k(T)/k(T_0) = exp[gamma (1 - 1/y)]`` (eq 1)."""
    return np.exp(c.gamma * (1.0 - 1.0 / np.asarray(y, dtype=float)))


def J(y, c):
    """``J(y) = y exp(gamma/y) - gamma Ei(gamma/y)``, with ``dJ/dy = exp(gamma/y)``."""
    y = np.asarray(y, dtype=float)
    return y * np.exp(c.gamma / y) - c.gamma * expi(c.gamma / y)


# ---------------------------------------------------------------- steady states
def z_n0(y, y0, c):
    """Eq 13a: position where the adiabatic zeroth-order steady state reaches ``y``."""
    return np.exp(-c.gamma) / c.beta * (J(y, c) - J(y0, c))


def zc_n0(y0, c):
    """Completion length ``z_c`` (x = 0) of the adiabatic zeroth-order state, eq 13a at y0 + beta."""
    return float(z_n0(y0 + c.beta, y0, c))


def z_n1(y, y0, c, printed13b=False):
    """Eq 13b: position where the adiabatic first-order steady state reaches ``y``.

    Corrected: the second term carries exp(gamma/a - gamma), a = y0 + beta (misprint
    M1: printed without exp(-gamma)).
    """
    g, a = c.gamma, y0 + c.beta
    y = np.asarray(y, dtype=float)
    pre = np.exp(g / a) if printed13b else np.exp(g / a - g)
    return (np.exp(-g) * (expi(g / y) - expi(g / y0))
            - pre * (expi(g / y - g / a) - expi(g / y0 - g / a)))


def y_n1(z, y0, c, printed13b=False):
    """Inverse of eq 13b: the steady temperature at ``z`` (root in ln(a - y))."""
    if z <= 0.0:
        return float(y0)
    a = y0 + c.beta
    lw = one_root(lambda lw: float(z_n1(a - np.exp(lw), y0, c, printed13b)) - z,
                  np.log(c.beta) - 40.0, np.log(c.beta), "eq 13b inverse", n_scan=24)
    return float(a - np.exp(lw))


def x_adiabatic(y, y0, c):
    """Adiabatic invariant (eq 19): ``x = 1 - (y - y0)/beta``."""
    return 1.0 - (np.asarray(y, dtype=float) - y0) / c.beta


def steady_dense(y0, c, z_end, n=1, rtol=1e-13, atol=1e-15):
    """DOP853 solution of the steady state (eqs 5, 6) with dense output, status checked."""
    def rhs(z, u):
        x, y = u
        r = (max(x, 0.0) ** n if n > 0 else float(x > 0.0)) * f_arr(y, c)
        return [-r, c.beta * r + c.U * (c.y_w - y)]
    sol = solve_ivp(rhs, (0.0, z_end), [1.0, y0], method="DOP853", rtol=rtol, atol=atol,
                    dense_output=True)
    if sol.status != 0:
        raise RuntimeError(f"steady state: {sol.message}")
    return sol


# ---------------------------------------------------------------- peaks
def yp_eq34(c):
    """Eq 34: limiting transient peak of the adiabatic bed, J(y_p) - J(1) = J(theta+beta) - J(theta)."""
    rhs = J(c.theta + c.beta, c) - J(c.theta, c) + J(1.0, c)
    return one_root(lambda y: float(J(y, c) - rhs), 1.0, 1e12, "eq 34", n_scan=80, log=True,
                    xtol=1e-14)


def yp_eq41(c, rtol=1e-12):
    """Eq 41 integrated in theta from y_p(1) = 1 + beta (DOP853, status checked)."""
    g, b = c.gamma, c.beta

    def rhs(th, y):
        return [np.exp(-g / y[0]) * (np.exp(g / (th + b)) - np.exp(g / th))]
    sol = solve_ivp(rhs, (1.0, c.theta), [1.0 + b], method="DOP853", rtol=rtol, atol=1e-14)
    if sol.status != 0:
        raise RuntimeError(f"eq 41: {sol.message}")
    return float(sol.y[0, -1])


def y_minus(z, c, printed13b=False, printed59=False):
    """Eq 59: temperature just right of OE at ``z`` (the exit peak when z = z_r).

    Corrected (misprint M2): J(y_-) = J(y_n) - J(theta) + J(1). As printed the last
    term of eq 59 reads gamma{... + exp(gamma)/gamma - theta exp(gamma/theta)}; J increases
    on y > 0 and tends to -inf at 0+, so it has one root, below theta (searched from 0.01).
    """
    g, th = c.gamma, c.theta
    yn = y_n1(z, th, c, printed13b)
    if printed59:
        rhs = J(yn, c) + g * (expi(g / th) - expi(g) + np.exp(g) / g - th * np.exp(g / th))
    else:
        rhs = J(yn, c) - J(th, c) + J(1.0, c)
    lo = 1e-2 if printed59 else 1.0
    r = find_roots(lambda y: float(J(y, c) - rhs), lo, 1e12, n_scan=80, log=True, xtol=1e-14)
    if len(r["roots"]) == 0:
        return float("nan")
    if len(r["roots"]) != 1:
        raise ValueError(f"eq 59: {r['message']}")
    return r["roots"][0]


def eq59_printed_scan(c, z, lo=1.0, hi=50.0, n=2001):
    """Both sides of eq 59 as printed on y in [lo, hi]: (min, max) of the left, the right."""
    g, th = c.gamma, c.theta
    yn = y_n1(z, th, c)
    y = np.linspace(lo, hi, n)
    left = J(y, c)
    right = float(J(yn, c) + g * (expi(g / th) - expi(g) + np.exp(g) / g - th * np.exp(g / th)))
    return float(left.min()), float(left.max()), right


def gap_longbed(c):
    """``y_p - y_-(z_r)`` without cancellation.

    Both peaks satisfy J(y) = J(1) + [J(upper) - J(theta)] with upper theta + beta (eq 34)
    or y_n(z_r) (eq 59), so int_{y_-}^{y_p} e^(gamma/y) dy = int_{y_n}^{theta+beta} e^(gamma/y) dy.
    """
    g = c.gamma
    yp = yp_eq34(c)
    yn = y_n1(c.z_r, c.theta, c)
    D = quad(lambda y: np.exp(g / y), yn, c.theta + c.beta, epsabs=0, epsrel=1e-13)[0]
    d0 = D * np.exp(-g / yp)
    return one_root(lambda d: quad(lambda y: np.exp(g / y), yp - d, yp, epsabs=0,
                                   epsrel=1e-13)[0] - D,
                    0.5 * d0, 2.0 * d0, "long-bed gap", n_scan=8, xtol=1e-14 * d0)


# ---------------------------------------------------------------- cooled, zeroth order
def F_arr(y, c):
    """Eq 11: ``F = f + U (y_w - y)/beta``."""
    return f_arr(y, c) + c.U * (c.y_w - np.asarray(y, dtype=float)) / c.beta


def _q(fun, a, b):
    return quad(fun, a, b, epsabs=0, epsrel=1e-13, limit=200)[0]


def y_c_cooled(y0, c):
    """Temperature where x = 0 on the cooled zeroth-order state: int f/F dy = beta (eq 17)."""
    return one_root(lambda y: _q(lambda s: f_arr(s, c) / F_arr(s, c), y0, y) - c.beta,
                    y0, y0 + 2.0 * c.beta, "x = 0 (eq 17)", n_scan=12)


def zc_cooled(y0, c):
    """Completion length (eq 10, beta z = int dy/F) and its temperature."""
    yc = y_c_cooled(y0, c)
    return _q(lambda s: 1.0 / F_arr(s, c), y0, yc) / c.beta, yc


def yp_eq35(c):
    """Eq 35 by quadrature: int_1^{y_p} dy/F = int_theta^{y_cn} dy/F."""
    yc = y_c_cooled(c.theta, c)
    L = _q(lambda s: 1.0 / F_arr(s, c), c.theta, yc)
    # searched up to y = 1e4, the top of the paper's Figs 4 and 5 (F > 0 there for
    # the printed cases; at larger y the wall term overtakes f); nan above
    if not np.all(F_arr(np.geomspace(1.0, Y_TOP, 400), c) > 0):
        raise ValueError(f"eq 35: F changes sign below y = {Y_TOP:g}")
    r = find_roots(lambda y: _q(lambda s: 1.0 / F_arr(s, c), 1.0, y) - L,
                   1.0, Y_TOP, n_scan=24, log=True, xtol=1e-14)
    if not r["roots"]:
        return float("nan")
    if len(r["roots"]) != 1:
        raise ValueError(f"eq 35: {r['message']}")
    return r["roots"][0]


def yp_eq3940(c, eq40_F=True, rtol=1e-12):
    """Eqs 39, 40 integrated in theta from theta = 1 (y_cn = y_p = y_i(z_ci)).

    ``eq40_F=False`` replaces F(theta) by f(theta) in eq 40 (a break row).
    """
    _, y0 = zc_cooled(1.0, c)

    def rhs(th, u):
        ycn, yp = u
        ft, Ft = float(f_arr(th, c)), float(F_arr(th, c))
        dycn = ft * F_arr(ycn, c) / (Ft * f_arr(ycn, c))
        den = Ft if eq40_F else ft
        dyp = F_arr(yp, c) / den * (ft / f_arr(ycn, c) - 1.0)
        return [dycn, dyp]
    sol = solve_ivp(rhs, (1.0, c.theta), [y0, y0], method="DOP853", rtol=rtol, atol=1e-14)
    if sol.status != 0:
        raise RuntimeError(f"eqs 39, 40: {sol.message}")
    return float(sol.y[1, -1])


def zc_cooled_event(y0, c, z_end=5.0, x_event=0.0):
    """Completion length of the cooled zeroth-order state by a DOP853 event on x = x_event (0)."""
    def rhs(z, u):
        return [-f_arr(u[1], c), c.beta * f_arr(u[1], c) + c.U * (c.y_w - u[1])]

    def ev(z, u):
        return u[0] - x_event
    ev.terminal, ev.direction = True, -1
    sol = solve_ivp(rhs, (0.0, z_end), [1.0, y0], method="DOP853", rtol=1e-13, atol=1e-15,
                    events=ev)
    if sol.status != 1:
        raise RuntimeError("cooled steady state: no x = 0 event")
    return float(sol.t_events[0][0]), float(sol.y_events[0][0][1])


# ---------------------------------------------------------------- region R4, first order
def Gz(y, c, printed46=False):
    """Left side of eqs 45 and 46: Ei(gamma/y) - exp(gamma/a1) Ei(gamma (1/y - 1/a1)), a1 = 1 + beta.

    Above a1 (region R4b) Ei of a negative argument is -E1; eq 46 as printed has the
    E1 terms with a minus sign (misprint M3), ``printed46=True``.
    """
    g, a1 = c.gamma, 1.0 + c.beta
    y = float(y)
    if printed46 and y > a1:
        return expi(g / y) - np.exp(g / a1) * exp1(g * (1.0 / a1 - 1.0 / y))
    return expi(g / y) - np.exp(g / a1) * expi(g * (1.0 / y - 1.0 / a1))


def y_R4(zeta, tau, c, printed46=False, printed13b=False):
    """Eqs 45, 46: temperature at (zeta, tau) in R4, from y_-(tau) along the x characteristic."""
    ym = y_minus(tau, c, printed13b)
    if zeta == 0.0:
        return ym
    a1 = 1.0 + c.beta
    target = zeta * np.exp(c.gamma) + Gz(ym, c, printed46)
    if abs(ym - a1) < 1e-14:
        return a1
    lo, hi = (ym, a1) if ym < a1 else (a1, ym)
    # y moves from y_- toward 1 + beta along the x characteristic (eq 44); nan when the
    # equation has no single root there (eq 46 as printed, M3)
    r = find_roots(lambda lw: Gz(a1 - np.sign(a1 - ym) * np.exp(lw), c, printed46) - target,
                   np.log(1e-14), np.log(hi - lo), n_scan=24, xtol=1e-15)
    if len(r["roots"]) != 1:
        return float("nan")
    return float(a1 - np.sign(a1 - ym) * np.exp(r["roots"][0]))


def x_R4(zeta, tau, c, printed46=False):
    """Eq 48: x at (zeta, tau) from x_n and y_- at R = (tau, tau)."""
    yn = y_n1(tau, c.theta, c)
    xn = float(x_adiabatic(yn, c.theta, c))
    ym = y_minus(tau, c)
    a1 = 1.0 + c.beta
    return xn * (y_R4(zeta, tau, c, printed46) - a1) / (ym - a1)


def char_of(z, t, v_c):
    """(zeta, tau) of the lab point (z, t): z = zeta + tau, t = zeta/v_c + tau (eq 25)."""
    zeta = (z - t) / (1.0 - 1.0 / v_c)
    return zeta, z - zeta


def y_lab(z, t, c, printed46=False):
    """Temperature at the lab point (z, t) for n = 1, adiabatic, any v_c > 1.

    Below OBC (t <= z/v_c) the initial steady state; right of OE (t >= z) the new one;
    between, region R4 by eqs 45, 46.
    """
    if t <= z / c.v_c:
        return y_n1(z, 1.0, c)
    if t >= z:
        return y_n1(z, c.theta, c)
    zeta, tau = char_of(z, t, c.v_c)
    return y_R4(zeta, tau, c, printed46)


def zcr(c, printed13b=False):
    """Critical length z_cr: y_-(z_cr) = 1 + beta (p. 241, point M); nan if none on [0.001, 5]."""
    r = find_roots(lambda z: y_minus(z, c, printed13b) - (1.0 + c.beta), 1e-3, 5.0, n_scan=20,
                   xtol=1e-15)
    if len(r["roots"]) > 1:
        raise ValueError(f"z_cr: {r['message']}")
    return r["roots"][0] if r["roots"] else float("nan")


def eq46_residual(y, zeta, tau, c, printed46=False):
    """Residual of eqs 45, 46 at a point (zeta, tau) with temperature y, over zeta e^gamma."""
    return (Gz(y, c, printed46) - Gz(y_minus(tau, c), c, printed46)) / (zeta * np.exp(c.gamma)) - 1.0


# ---------------------------------------------------------------- box scheme
def box_scheme(c, h, targets, newton_tol=1e-15, oe="trapezoid"):
    """General solver of eqs 23, 24 (n = 1, eta = 1, U = 0) on the characteristic grid.

    Nodes (i h, j h) in (zeta, tau). Data: on OBC (tau = 0) the initial steady state,
    DOP853 of eqs 5, 6; on OE (zeta = 0) x_n, y_n and y_- from eqs 50 to 53 by the
    trapezoidal rule. Each interior node closes the trapezoidal rule along its x
    characteristic (in zeta) and its y characteristic (in tau): second order, marched
    along anti-diagonals. Uses none of eqs 13b, 45, 46, 48, 59.

    Parameters
    ----------
    targets : sequence of (zeta, tau)
        Grid nodes to report.

    oe : {"trapezoid", "euler"}
        Rule for the OE data; "euler" (explicit, first order) is a break row.

    Returns
    -------
    list of (y, x) at the targets.
    """
    g, b = c.gamma, c.beta
    idx = [(int(round(zt / h)), int(round(tt / h))) for zt, tt in targets]
    for (i, j), (zt, tt) in zip(idx, targets):
        if abs(i * h - zt) > 1e-12 or abs(j * h - tt) > 1e-12:
            raise ValueError(f"target {(zt, tt)} is not a node of h = {h:g}")
    I = max(i for i, _ in idx)
    Jm = max(j for _, j in idx)
    # OBC
    st = steady_dense(1.0, c, I * h + h)
    xb, yb = st.sol(np.arange(I + 1) * h)
    # OE: trapezoid on x_n, y_n, y_-
    xn = np.empty(Jm + 1)
    yn = np.empty(Jm + 1)
    ym = np.empty(Jm + 1)
    xn[0], yn[0], ym[0] = 1.0, c.theta, 1.0
    for j in range(Jm):
        x0, y0, m0 = xn[j], yn[j], ym[j]
        r0 = x0 * f_arr(y0, c)
        if oe == "euler":
            xn[j + 1], yn[j + 1] = x0 - h * r0, y0 + h * b * r0
            ym[j + 1] = m0 + h * b * x0 * f_arr(m0, c)
            continue
        # x_n, y_n: invariant-free Newton on (x, y)
        x1, y1 = x0, y0
        for _ in range(50):
            f1 = float(np.exp(g * (1 - 1 / y1)))
            R1 = x1 - x0 + 0.5 * h * (r0 + x1 * f1)
            R2 = y1 - y0 - 0.5 * h * b * (r0 + x1 * f1)
            df = f1 * g / y1 ** 2
            a11, a12 = 1 + 0.5 * h * f1, 0.5 * h * x1 * df
            a21, a22 = -0.5 * h * b * f1, 1 - 0.5 * h * b * x1 * df
            det = a11 * a22 - a12 * a21
            dx, dy = (a22 * R1 - a12 * R2) / det, (a11 * R2 - a21 * R1) / det
            x1, y1 = x1 - dx, y1 - dy
            if abs(dx) < newton_tol and abs(dy) < newton_tol:
                break
        else:
            raise RuntimeError("box scheme: OE step did not converge")
        m1 = m0
        q0 = x0 * f_arr(m0, c)
        for _ in range(50):
            fm = float(np.exp(g * (1 - 1 / m1)))
            R = m1 - m0 - 0.5 * h * b * (q0 + x1 * fm)
            d = R / (1 - 0.5 * h * b * x1 * fm * g / m1 ** 2)
            m1 -= d
            if abs(d) < newton_tol:
                break
        else:
            raise RuntimeError("box scheme: y_- step did not converge")
        xn[j + 1], yn[j + 1], ym[j + 1] = x1, y1, m1
    want = {}
    for k, (i, j) in enumerate(idx):
        want.setdefault(i + j, []).append((k, i))
    out = [None] * len(targets)
    # diagonal d holds nodes (i, d - i); arrays indexed by i
    X = np.full(I + 1, np.nan)
    Y = np.full(I + 1, np.nan)
    X[0], Y[0] = xb[0], yb[0]                       # node (0, 0)
    for k, i in want.get(0, []):
        out[k] = (Y[i], X[i])
    for d in range(1, I + Jm + 1):
        Xn = np.full(I + 1, np.nan)
        Yn = np.full(I + 1, np.nan)
        if d <= Jm:                                 # OE node (0, d)
            Xn[0], Yn[0] = xn[d], ym[d]
        if d <= I:                                  # OBC node (d, 0)
            Xn[d], Yn[d] = xb[d], yb[d]
        i_lo, i_hi = max(1, d - Jm), min(I, d - 1)
        if i_lo <= i_hi:
            i = np.arange(i_lo, i_hi + 1)
            xl, yl = X[i - 1], Y[i - 1]             # (i - 1, j): along zeta
            xd, yd = X[i], Y[i]                     # (i, j - 1): along tau
            rl = xl * np.exp(g * (1 - 1 / yl))
            rd = xd * np.exp(g * (1 - 1 / yd))
            y = yd.copy()
            for _ in range(60):
                fy = np.exp(g * (1 - 1 / y))
                x = (xl - 0.5 * h * rl) / (1 + 0.5 * h * fy)
                R = y - yd - 0.5 * h * b * (rd + x * fy)
                dfy = fy * g / y ** 2
                dx = -x * 0.5 * h * dfy / (1 + 0.5 * h * fy)
                dR = 1 - 0.5 * h * b * (dx * fy + x * dfy)
                step = R / dR
                y = y - step
                if np.max(np.abs(step)) < newton_tol:
                    break
            else:
                raise RuntimeError("box scheme: interior node did not converge")
            fy = np.exp(g * (1 - 1 / y))
            Xn[i] = (xl - 0.5 * h * rl) / (1 + 0.5 * h * fy)
            Yn[i] = y
        X, Y = Xn, Yn
        for k, i in want.get(d, []):
            out[k] = (float(Y[i]), float(X[i]))
    return out


def with_gamma_shift(c, dg):
    """The case with gamma read ``dg`` high (a break row)."""
    return replace(c, gamma=c.gamma + dg)
