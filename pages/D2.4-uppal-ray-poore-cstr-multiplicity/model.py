"""The non-adiabatic CSTR of Uppal, Ray and Poore (1974): two ODEs, their Jacobian and two time marches.

All quantities are dimensionless. ``x1`` is the conversion, ``x2 = gamma (T - Tf)/Tf`` the scaled temperature rise,
``B = gamma (-dH) cAf/(rho Cp Tf)`` the scaled adiabatic rise (it contains gamma), ``beta = hA tau/(V rho Cp)`` the
heat-transfer group and ``Da = k(Tf) tau``; both are proportional to the residence time ``tau``. ``gamma = inf`` is the limit
``exp(x2/(1 + x2/gamma)) -> exp(x2)`` at fixed ``x2``, ``B`` and ``x2c``.

Every function takes the published constants as one dict ``par = {gamma, x2c, beta, B}``, so a break-table row
changes a constant with one call argument.
"""
import numpy as np
from pymrm import newton
from pymrm.checks import find_roots
from scipy.integrate import solve_ivp

# The test condition of the page (the panel values of the paper's Fig. 2(e): a page choice, region IV) and the seven
# numerical cases of Table 1 (beta, B), typed here and compared with the printed strings of data/uppal-1974-table1.csv.
TEST_PAR = {"gamma": 20.0, "x2c": -2.0, "beta": 3.0, "B": 18.5}
CASES = {1: (0.40, 15.0), 2: (3.0, 22.0), 3: (3.0, 19.0), 4: (3.0, 16.2), 5: (3.0, 14.0), 6: (3.0, 11.0), 7: (0.74, 7.06)}


def case_par(k, gamma=np.inf, x2c=0.0, cases=None):
    """Parameters of Table 1 case ``k``: gamma -> infinity and x2c = 0 unless given."""
    beta, B = (cases or CASES)[k]
    return {"gamma": gamma, "x2c": x2c, "beta": beta, "B": B}


def _phi(x2, gamma):
    """Exponent x2/(1 + x2/gamma); the limit gamma -> infinity is x2."""
    return x2 if np.isinf(gamma) else x2 / (1.0 + x2 / gamma)


def rhs(y, Da, par):
    """Right-hand sides of Eqs 3 and 4, ``(f1, f2)``. Accepts complex ``y`` (complex-step derivatives)."""
    x1, x2 = y[0], y[1]
    r = Da * (1.0 - x1) * np.exp(_phi(x2, par["gamma"]))
    return np.array([-x1 + r, -x2 + par["B"] * r - par["beta"] * (x2 - par["x2c"])])


def jac(y, Da, par, drop_denominator=False):
    """Analytic Jacobian of :func:`rhs`. ``drop_denominator`` omits the factor 1/(1 + x2/gamma)^2 of d(phi)/d(x2)."""
    x1, x2 = float(y[0]), float(y[1])
    g, B, beta = par["gamma"], par["B"], par["beta"]
    e = np.exp(_phi(x2, g))
    r = Da * (1.0 - x1) * e
    dphi = 1.0 if (np.isinf(g) or drop_denominator) else 1.0 / (1.0 + x2 / g) ** 2
    r1, r2 = -Da * e, r * dphi
    return np.array([[-1.0 + r1, r2], [B * r1, -1.0 - beta + B * r2]])


def branch_point(x1, par):
    """Steady state with conversion ``x1``: ``(y, Da)``. Eq 7 gives x2 (a linear identity), f1 = 0 gives Da."""
    x2 = (par["B"] * x1 + par["beta"] * par["x2c"]) / (1.0 + par["beta"])
    Da = x1 / ((1.0 - x1) * np.exp(_phi(x2, par["gamma"])))
    return np.array([x1, x2]), Da


def residual_jac(y, Da, par, drop_denominator=False):
    """``(rhs, jac)`` in the form ``pymrm.newton`` and ``pymrm.continuation`` take."""
    return rhs(y, Da, par), jac(y, Da, par, drop_denominator)


def steady_states(Da, par, n_scan=2000):
    """Conversions x1 in (0, 1) with Da(x1) = Da (Eq 8 as f1 = 0 on the branch): every sign change, by ``find_roots``.

    Raises ``ValueError`` when a steady state lies outside the scanned range of conversions (1e-9 to 1 - 1e-9).
    """
    def f(x1):
        _, d = branch_point(x1, par)
        return np.log(d / Da)
    if f(1e-9) > 0.0 or f(1.0 - 1e-9) < 0.0:
        raise ValueError(f"Da = {Da:g} has a steady state with x1 or 1 - x1 below 1e-9, outside the scan; "
                         "take x1 = 0 or 1 for it, or bring Da closer to the folds")
    out = find_roots(f, 1e-9, 1.0 - 1e-9, n_scan=n_scan, xtol=1e-14)
    return list(out["roots"])


def cn_march(y0, Da, par, dt, n_steps, theta=0.5, tol=1e-13):
    """March ``dy/dt = f(y)`` with the theta rule (Crank-Nicolson at 0.5), one ``pymrm.newton`` solve per step.

    Returns the step values ``Y`` (``n_steps + 1`` rows, initial state included), ``F`` (``f`` at them) and the
    largest Newton iteration count. Raises when a step does not converge.
    """
    Y = np.empty((n_steps + 1, 2))
    F = np.empty((n_steps + 1, 2))
    Y[0] = y0
    F[0] = rhs(Y[0], Da, par)
    nit = 0
    eye = np.eye(2)
    for n in range(n_steps):
        yn, fn = Y[n], F[n]

        def G(y):
            f = rhs(y, Da, par)
            return y - yn - dt * (theta * f + (1.0 - theta) * fn), eye - dt * theta * jac(y, Da, par)

        res = newton(G, yn + dt * fn, tol=tol, maxfev=50)
        if not res.success:
            raise RuntimeError(f"Crank-Nicolson step {n} did not converge: {res.message}")
        nit = max(nit, int(res.nit))
        Y[n + 1] = res.x
        F[n + 1] = rhs(res.x, Da, par)
    return Y, F, nit


def hermite_maxima(t, Y, F, comp=0):
    """Maxima of component ``comp`` from a cubic Hermite interpolant through the step values and slopes.

    Each maximum is the root in time of the (quadratic) derivative of the interpolant on a step where the slope
    changes from positive to negative; ``find_roots`` must return exactly one root there. Returns ``(times, values)``.
    """
    ts, vs = [], []
    for i in range(len(t) - 1):
        if F[i, comp] > 0.0 >= F[i + 1, comp]:
            h = t[i + 1] - t[i]
            p0, p1, m0, m1 = Y[i, comp], Y[i + 1, comp], h * F[i, comp], h * F[i + 1, comp]

            def dp(s):
                return s * s * (6 * p0 + 3 * m0 - 6 * p1 + 3 * m1) + s * (-6 * p0 - 4 * m0 + 6 * p1 - 2 * m1) + m0

            def p(s):
                h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
                return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

            roots = find_roots(dp, 0.0, 1.0, n_scan=16, xtol=1e-15)["roots"]
            if len(roots) != 1:
                raise RuntimeError(f"maximum on step {i}: {len(roots)} roots of the interpolant derivative")
            ts.append(t[i] + roots[0] * h)
            vs.append(p(roots[0]))
    return np.array(ts), np.array(vs)


def march_ode(y0, Da, par, t_end, rtol=1e-9, reverse=False, box=(0.0, 1.0, 1e3)):
    """DOP853 march of Eqs 3 and 4 (``reverse=True`` runs time backwards) with an event at every maximum of x1.

    The march stops at an escape event (x1 outside ``box[:2]`` or |x2| above ``box[2]``). Returns a dict with
    ``status`` (solve_ivp), ``escaped``, the event times ``t_max``, the states ``y_max`` at the maxima of x1 (``y_max2`` those of x2) and the final state.
    """
    sgn = -1.0 if reverse else 1.0

    def f(t, y):
        return sgn * rhs(y, Da, par)

    def peak(t, y):
        return f(t, y)[0]
    peak.direction = -1.0

    def escape(t, y):
        return min(y[0] - box[0], box[1] - y[0], box[2] - abs(y[1]))
    escape.terminal = True
    escape.direction = -1.0

    def peak2(t, y):
        return f(t, y)[1]
    peak2.direction = -1.0

    sol = solve_ivp(f, (0.0, t_end), np.asarray(y0, float), method="DOP853", rtol=rtol, atol=rtol * 1e-2,
                    events=(peak, escape, peak2))
    if sol.status < 0:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return {"status": sol.status, "escaped": len(sol.t_events[1]) > 0, "t_max": np.asarray(sol.t_events[0]),
            "y_max": np.asarray(sol.y_events[0]).reshape(-1, 2),
            "y_max2": np.asarray(sol.y_events[2]).reshape(-1, 2), "t_final": float(sol.t[-1]), "y_final": sol.y[:, -1]}


def find_cycle(y0, Da, par, xs, t_end, rtol=1e-9, reverse=False, tol=1e-6, min_events=6, min_amp=1e-5):
    """March from ``y0`` and say where the trajectory ends: ``cycle``, ``steady`` (collapsed onto the state with
    conversion ``xs``), ``escape`` (left the box) or ``unresolved`` (neither within ``t_end``).

    A cycle needs ``min_events`` maxima of x1 whose last two amplitudes (max x1 minus ``xs``) and periods agree to
    ``tol`` (relative) with an amplitude above ``min_amp``. Returns a dict with ``kind``, ``period``, ``amp_x1``,
    ``n_max`` (events seen) and ``t_final``.
    """
    res = march_ode(y0, Da, par, t_end, rtol=rtol, reverse=reverse)
    out = {"kind": "unresolved", "period": np.nan, "amp_x1": np.nan, "n_max": len(res["t_max"]), "t_final": res["t_final"]}
    if res["escaped"]:
        out["kind"] = "escape"
        return out
    if len(res["t_max"]) >= min_events:
        A = res["y_max"][:, 0] - xs
        T = np.diff(res["t_max"])
        out["period"], out["amp_x1"] = float(T[-1]), float(A[-1])
        if A[-1] > min_amp and abs(A[-1] - A[-2]) <= tol * A[-1] and abs(T[-1] - T[-2]) <= tol * T[-1]:
            out["kind"] = "cycle"
            return out
    if abs(res["y_final"][0] - xs) < 1e-4 and (len(res["t_max"]) < min_events or res["y_max"][-1, 0] - xs < min_amp):
        out["kind"] = "steady"
    return out


def periodic_orbit(par, Da, y_guess, T_guess, rtol=1e-12, tol=1e-11):
    """Periodic orbit by shooting: the state ``y0`` on the section f1 = 0 (a maximum of x1) and the period ``T`` with
    ``Phi_T(y0) = y0``, from ``pymrm.newton`` with a central-difference Jacobian of the shot. Raises unless newton
    converges. Returns ``(y0, T, newton_result)``."""
    def shot(z):
        sol = solve_ivp(lambda t, y: rhs(y, Da, par), (0.0, z[2]), z[:2], method="DOP853", rtol=rtol, atol=rtol * 1e-2)
        if sol.status != 0:
            raise RuntimeError(f"shot failed: {sol.message}")
        return np.array([sol.y[0, -1] - z[0], sol.y[1, -1] - z[1], rhs(z[:2], Da, par)[0]])

    def fun(z):
        J = np.empty((3, 3))
        for j in range(3):
            h = 1e-6 * max(abs(z[j]), 1.0)
            zp, zm = z.copy(), z.copy()
            zp[j] += h
            zm[j] -= h
            J[:, j] = (shot(zp) - shot(zm)) / (2 * h)
        return shot(z), J

    res = newton(fun, np.array([y_guess[0], y_guess[1], T_guess], float), tol=tol, maxfev=40)
    if not res.success:
        raise RuntimeError(f"periodic orbit: newton did not converge: {res.message}")
    return res.x[:2], float(res.x[2]), res
