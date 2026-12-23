"""Batch cooling model of page J2.3: nucleation at a counted size, size-independent growth, depletion.

The model is the page's own (Nyvlt 1968 prints the nucleation law (8)-(10) and the balance (11)-(16),
no population balance). With size-independent growth the moments close exactly, so the model is a
five-unknown initial-value problem in the dimensionless time ``s = Dt/Dt_N``::

    du/ds  = 1 - nm u^m - 3 gam u^g y2            (supersaturation u = P/P_N)
    dy0/ds = u^m                                  (crystal number)
    dy1/ds = gam u^g y0 + bs u^m
    dy2/ds = 2 gam u^g y1 + bs u^m
    dy3/ds = 3 gam u^g y2 + nm u^m                (u + y3 = s exactly)

It is marched by the theta-method (Crank-Nicolson at theta = 1/2) with ``pymrm.newton`` per step and
an analytic Jacobian. A detection event is the root of the cubic Hermite interpolant of the event
function on the step that brackets it, found with ``pymrm.checks.find_roots``.

The defect arguments (``deplete``, ``nm``, ``bs``, ``dep_moment``, ``inconsistent_y3``, ``theta``)
default to the model and exist so that the page's break table can inject each through a call argument.
"""

from __future__ import annotations

import math

import numpy as np
from pymrm import newton
from pymrm.checks import find_roots

M_ORDER = 4.0   # nucleation order m (CHOSEN by the page)
G_ORDER = 1.0   # growth order g (CHOSEN by the page)

#: detection rules ``_event_value`` knows; a new rule adds its name here and a branch there
RULES = ("count", "peak")

#: model switches; the first entry of each pair is the model, the break table uses the second
PHYS = dict(m=M_ORDER, g=G_ORDER, nm=1.0, deplete=True, bs=1.0, dep_moment=2, inconsistent_y3=False)


def rhs_jac(Y, gam, ph):
    """Right-hand side ``f(Y)`` and its 5 x 5 Jacobian of the dimensionless model.

    Parameters
    ----------
    Y : array, shape (5,)
        ``(u, y0, y1, y2, y3)``.
    gam : float
        Growth over birth-size group ``gam = k_g P_N^g tau_N / r_z`` at this cooling rate.
    ph : dict
        Model switches (see ``PHYS``).
    """
    m, g, nm, bs = ph["m"], ph["g"], ph["nm"], ph["bs"]
    u, y0, y1, y2, _ = Y
    u = max(u, 0.0)
    um, ug = u ** m, u ** g
    dum = m * u ** (m - 1.0)
    dug = g * u ** (g - 1.0) if (u > 0.0 or g == 1.0) else 0.0
    dep = 1.0 if ph["deplete"] else 0.0
    ymom = y2 if ph["dep_moment"] == 2 else y1          # moment the deposited growth mass is read from
    f = np.array([1.0 - dep * (nm * um + 3.0 * gam * ug * ymom),
                  um,
                  gam * ug * y0 + bs * um,
                  2.0 * gam * ug * y1 + bs * um,
                  (0.0 if ph["inconsistent_y3"] else nm * um) + 3.0 * gam * ug * y2])
    J = np.zeros((5, 5))
    J[0, 0] = -dep * (nm * dum + 3.0 * gam * dug * ymom)
    J[0, 3 if ph["dep_moment"] == 2 else 2] = -dep * 3.0 * gam * ug
    J[1, 0] = dum
    J[2, 0], J[2, 1] = gam * dug * y0 + bs * dum, gam * ug
    J[3, 0], J[3, 2] = 2.0 * gam * dug * y1 + bs * dum, 2.0 * gam * ug
    J[4, 0] = (0.0 if ph["inconsistent_y3"] else nm * dum) + 3.0 * gam * dug * y2
    J[4, 3] = 3.0 * gam * ug
    return f, J


def _event_value(rule, level, Y, f, gam, ph):
    """Event function and its time derivative at a state (count: y0 - level; peak: du/ds)."""
    if rule == "count":
        return Y[1] - level, f[1]
    if rule == "peak":
        return f[0], float(rhs_jac(Y, gam, ph)[1][0] @ f)  # J[0] @ f = d(du/ds)/ds
    raise ValueError(f"unknown detection rule {rule!r}; known: {', '.join(RULES)}")


def _hermite(t, a0, a1, d0, d1, h):
    """Cubic Hermite interpolant on a step of length ``h`` at ``t`` in [0, 1]."""
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * a0 + (t ** 3 - 2 * t ** 2 + t) * h * d0
            + (-2 * t ** 3 + 3 * t ** 2) * a1 + (t ** 3 - t ** 2) * h * d1)


def cn_step(Y, f_old, h, gam, ph, theta=0.5):
    """One theta-step (Crank-Nicolson at 1/2) solved with ``pymrm.newton``; returns the new state.

    The unknowns span 1e-10 to 1e2, so the step test is relative to a per-field scale (the larger of
    the old state, the explicit predictor and one step of the old slope), pitfall P7.
    """
    guess = Y + h * f_old
    scale = np.maximum(np.maximum(np.abs(Y), np.abs(guess)), np.abs(h * f_old)) + 1e-300

    def residual(Z):
        f_new, J = rhs_jac(Z, gam, ph)
        return Z - Y - h * (theta * f_new + (1.0 - theta) * f_old), np.eye(5) - h * theta * J

    res = newton(residual, guess, tol=1e-13, maxfev=60, scale=scale, backward_tol=1e-13)
    if not res.success:
        raise RuntimeError(f"newton did not converge at step from s: {res.message}")
    return res.x


def march_event(gam, rule, h, level=None, ph=None, theta=0.5, s_max=100.0):
    """March from ``Y = 0`` to the first detection event; returns the event and the march statistics.

    Parameters
    ----------
    gam : float
        Growth group at this cooling rate.
    rule : {"count", "peak"}
        ``count``: ``y0 = level`` (nucleus-count detection). ``peak``: ``du/ds = 0``.
    h : float
        Step in ``s``.
    level : float, optional
        Detection count ``n`` for the count rule.
    ph, theta : dict, float
        Model switches (the orders ``m`` and ``g`` among them; what is left out keeps its value in ``PHYS``)
        and the theta of the method (1/2 is Crank-Nicolson).

    Returns
    -------
    dict
        ``s`` (the event time ``delta``), ``u``, ``y0`` at the event, ``companion`` (largest relative
        ``|u + y3 - s|/s`` over the steps), ``umax``, ``n_u_ge_1`` (steps with ``u >= 1``), ``steps``.

    Raises
    ------
    ValueError
        For a ``rule`` that ``_event_value`` does not know.
    """
    ph = {**PHYS, **(ph or {})}
    Y = np.zeros(5)
    f_old = rhs_jac(Y, gam, ph)[0]
    s, companion, umax, n_ge1, steps = 0.0, 0.0, 0.0, 0, 0
    while s < s_max:
        Z = cn_step(Y, f_old, h, gam, ph, theta)
        f_new = rhs_jac(Z, gam, ph)[0]
        steps += 1
        umax = max(umax, Z[0])
        n_ge1 += int(Z[0] >= 1.0)
        s_new = steps * h
        companion = max(companion, abs(Z[0] + Z[4] - s_new) / s_new)
        a0, d0 = _event_value(rule, level, Y, f_old, gam, ph)
        a1, d1 = _event_value(rule, level, Z, f_new, gam, ph)
        if a0 * a1 < 0.0 or (rule == "peak" and a0 > 0.0 >= a1) or (rule == "count" and a0 < 0.0 <= a1):
            out = find_roots(lambda t: _hermite(t, a0, a1, d0, d1, h), 0.0, 1.0, n_scan=16, xtol=1e-15)
            if len(out["roots"]) != 1:
                raise RuntimeError(f"event: {out['message']}")
            t = out["roots"][0]
            ue = _hermite(t, Y[0], Z[0], f_old[0], f_new[0], h)
            ye = _hermite(t, Y[1], Z[1], f_old[1], f_new[1], h)
            return dict(s=s + t * h, u=ue, y0=ye, companion=companion, umax=umax, n_u_ge_1=n_ge1, steps=steps)
        Y, f_old, s = Z, f_new, s_new
    raise RuntimeError(f"no {rule} event before s = {s_max:g}")


def ladder(gam, rule, h0, level=None, ph=None, theta=0.5, ks=range(6)):
    """The event on the step ladder ``h_k = h0 / 2^k``; a list of ``march_event`` results."""
    return [march_event(gam, rule, h0 / 2 ** k, level, ph, theta) for k in ks]


def richardson(lo, hi, order=2.0):
    """Richardson value from two levels of a ladder (step ratio 2) at the stated order."""
    return hi + (hi - lo) / (2.0 ** order - 1.0)


def event_richardson(gam, rule, h0, level=None, ph=None, theta=0.5, ks=(4, 5)):
    """Event ``s`` and ``u`` from the two finest levels ``ks`` by Richardson at order 2; and the march statistics."""
    lo, hi = (march_event(gam, rule, h0 / 2 ** k, level, ph, theta) for k in ks)
    return dict(s=richardson(lo["s"], hi["s"]), u=richardson(lo["u"], hi["u"]),
                est_s=abs(hi["s"] - richardson(lo["s"], hi["s"])),
                companion=max(lo["companion"], hi["companion"]), umax=max(lo["umax"], hi["umax"]),
                n_u_ge_1=lo["n_u_ge_1"] + hi["n_u_ge_1"], steps=lo["steps"] + hi["steps"])


def h0_peak(gam):
    """Level-0 step of the peak march: 0.04 up to ``gam = 1`` and shrinking as the growth-limit scale ``gam^-0.3`` (``gam^(-3/(m + 3g + 3))``)."""
    return 0.04 * min(1.0, (6.0 * gam ** 3) ** (-1.0 / (M_ORDER + 3.0 * G_ORDER + 3.0)) / 6.0 ** (-0.1))


def h0_count():
    """Level-0 step of the count march."""
    return 0.02
