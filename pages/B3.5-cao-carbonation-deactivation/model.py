"""Eq 5 of Criado, Arias & Abanades (2018) as an initial-value problem in the cycle number N (page B3.5).

dX/dN = s K (X - X_r)^2 with K = alpha_k exp(E_h/RT), X_r = beta_r exp(-E_h/RT). The printed eq 5 has
s = +1; eq 6 is its integral only with s = -1 and X(0) = 1 (the sign of the 2006 paper; the value of eq 6 at N = 0). The march is the
theta-method with one ``pymrm.newton`` solve per step (one unknown, analytic Jacobian). No plotting and
no data loading.
"""

from functools import lru_cache

import numpy as np
from pymrm import NewtonBreakdown, newton


class NoStep(RuntimeError):
    """The implicit step has no solution (or newton did not find one); ``n_reached`` is the last accepted N."""

    def __init__(self, n_reached, message):
        super().__init__(f"no step from N = {n_reached:.6g}: {message}")
        self.n_reached = n_reached


# codehealth: allow params -- the state, the step, the two constants of eq 5 at one T, and three switches of the method
def theta_step(x_old, h, K, xr, sign=-1.0, theta=0.5, form="x"):
    """One theta-step solved with ``pymrm.newton``; returns the new state.

    Parameters
    ----------
    x_old : float
        State at the start of the step: X (``form="x"``) or u = 1/(X - X_r) (``form="u"``).
    h, K, xr : float
        Step in N, the deactivation constant and the residual conversion at this temperature.
    sign : float
        -1 for the deactivation law that integrates to eq 6, +1 for eq 5 as printed.
    theta : float
        Weight of the new state (1/2 is Crank-Nicolson).
    form : {"x", "u"}
        ``"x"``: dX/dN = sign K (X - X_r)^2. ``"u"``: du/dN = -sign K, the same law in u = 1/(X - X_r),
        which the theta-method integrates exactly (the round-off companion of the ladder).
    """
    if form == "x":
        def f(z):
            return sign * K * (z - xr) ** 2, 2.0 * sign * K * (z - xr)
    else:
        def f(z):
            return -sign * K + 0.0 * z, 0.0 * z
    f_old = f(x_old)[0]

    def residual(Z):
        fn, dfn = f(Z[0])
        g = np.array([Z[0] - x_old - h * (theta * fn + (1.0 - theta) * f_old)])
        return g, np.array([[1.0 - h * theta * dfn]])

    guess = np.array([x_old + h * f_old])
    res = newton(residual, guess, tol=1e-15, maxfev=50, backward_tol=1e-14, stagnation=True)
    if not res.success:
        raise RuntimeError(f"newton: {res.message}")
    return float(res.x[0])


# codehealth: allow params -- the two constants of eq 5 at one T, the step, the end and four switches (cached by all of them)
@lru_cache(maxsize=None)
def march(K, xr, h, n_end, x0=1.0, sign=-1.0, theta=0.5, form="x"):
    """March from N = 0 to ``n_end`` with step ``h``; returns the states at every step (N = 0 included).

    Raises
    ------
    NoStep
        When a step has no solution: with the printed sign the solution has a pole at N_p = 1/(K (x0 - X_r)).
    """
    n = int(round(n_end / h))
    y = np.empty(n + 1)
    y[0] = x0 if form == "x" else 1.0 / (x0 - xr)
    for i in range(n):
        try:
            y[i + 1] = theta_step(y[i], h, K, xr, sign, theta, form)
        except (RuntimeError, NewtonBreakdown) as e:
            raise NoStep(i * h, f"{type(e).__name__}: {str(e)[:80]}") from None
        if form == "x" and not np.isfinite(y[i + 1]):
            raise NoStep(i * h, "non-finite state")
    y.setflags(write=False)
    return y


# codehealth: allow params -- the arguments of march, passed through
def x_end(K, xr, h, n_end, x0=1.0, sign=-1.0, theta=0.5, form="x"):
    """X at ``n_end`` from :func:`march` (u converted back to X for ``form="u"``)."""
    y = march(K, xr, h, n_end, x0, sign, theta, form)[-1]
    return float(y) if form == "x" else xr + 1.0 / float(y)


# codehealth: allow params -- the two constants of eq 5 at one T, the ladder (end, h0, levels) and the switches of march
def ladder(K, xr, n_end=10, h0=0.125, levels=6, x0=1.0, sign=-1.0, theta=0.5, form="x"):
    """X(n_end) on the step ladder h_k = h0 / 2^k, k = 0..levels-1."""
    hs = [h0 / 2 ** k for k in range(levels)]
    return hs, [x_end(K, xr, h, n_end, x0, sign, theta, form) for h in hs]
