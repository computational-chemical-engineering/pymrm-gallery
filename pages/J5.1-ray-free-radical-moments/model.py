"""Ray's (1972) free-radical batch in dimensionless groups, for page J5.1.

Under the quasi-steady-state approximation every right-hand side is an explicit function of time, so the solve is a
quadrature. Three routes to the dead-polymer state share the groups and the state equations. The first two also share the
Simpson nodes and weights, the second and third the geometric tail, and the first and third the moment rates:

- the moment equations (eqs 204-207) integrated by composite Simpson or trapezoid on a uniform grid
  (:func:`moments`), and by ``scipy.integrate.quad`` (:func:`moments_quad`);
- the dead-polymer distribution (eq 198) for every chain length up to ``N`` plus a closed-form tail
  (:func:`distribution`);
- eq 198 and the moments as one initial value problem for ``solve_ivp`` (:func:`ivp_route`).

Groups (``par``): ``nu0`` initial kinetic chain length, ``kap`` the monomer-conversion number ``k_p P0 / k_d``,
``Cm`` and ``Cs`` the transfer ratios to monomer and solvent, ``q`` the combination share of the termination
events. Time is ``tau = k_d t``.

Every defect the page's break table injects enters through an argument: ``half`` (the factor on the combination
term; eq 185 as printed has 1 where eqs 198, 203 and 204 have 1/2), ``drop_f1`` (eq 206 without dF/ds),
``include_n1`` (dead polymer of length one counted), ``frozen`` (monomer and initiator held at their initial values),
``rule`` (trapezoid instead of Simpson), ``tail`` and ``N`` (the truncation of eq 198).
"""
from __future__ import annotations

import warnings
from math import comb

import numpy as np
from scipy.integrate import quad, solve_ivp


__all__ = ["geometric_tail", "nodes", "state", "rates", "moments", "moments_quad", "distribution", "frozen_distribution", "ivp_route"]


def _u_sums(alpha, e):
    """``U_i = sum_(j >= 0) j^i alpha^j`` for i = 0..3, with ``e = 1 - alpha`` given (not recomputed: alpha is near 1)."""
    return (1.0 / e, alpha / e**2, alpha * (1 + alpha) / e**3, alpha * (1 + 4 * alpha + alpha**2) / e**4)


def _power_sum(alpha, e, loga, M, k):
    """``sum_(n >= M) n^k alpha^n`` for k = 0..3 (ndarray ``alpha``, ``e = 1 - alpha``, ``loga = log(alpha)``)."""
    U = _u_sums(alpha, e)
    return np.exp(M * loga) * sum(comb(k, i) * float(M) ** (k - i) * U[i] for i in range(k + 1))


def geometric_tail(alpha, eps, loga, N):
    """Sums over ``n > N`` that close the truncated distribution of eq 198.

    The rate of eq 198 per node is ``c_a alpha^n + c_b (n - 1) alpha^n`` (n >= 2). This returns the tail sums of
    ``n^k alpha^n`` and ``(n - 1) n^k alpha^n`` for k = 0, 1, 2 as two arrays of shape (3, len(alpha)).

    Parameters
    ----------
    alpha, eps, loga : ndarray
        Probability of propagation at each time node, ``1 - alpha`` and ``log(alpha)``, each computed without
        cancellation (``alpha`` is near 1, so ``1 - alpha`` and ``log(alpha)`` are not recomputed from it here).
    N : int
        Last chain length kept in the truncated sum.
    """
    M = N + 1
    S = [_power_sum(alpha, eps, loga, M, k) for k in range(4)]
    tail_a = np.array([S[0], S[1], S[2]])
    tail_b = np.array([S[1] - S[0], S[2] - S[1], S[3] - S[2]])
    return tail_a, tail_b


def nodes(n, tau_end, rule="simpson"):
    """Uniform time nodes ``0..tau_end`` with ``n`` intervals and quadrature weights.

    Parameters
    ----------
    n : int
        Number of intervals (even for Simpson).
    tau_end : float
        End of the batch in ``tau = k_d t``.
    rule : {"simpson", "trapezoid"}
        Composite rule.

    Returns
    -------
    tuple of ndarray
        Nodes and weights, each of length ``n + 1``.
    """
    tau = np.linspace(0.0, tau_end, n + 1)
    h = tau_end / n
    if rule == "simpson":
        w = np.full(n + 1, 2.0)
        w[1::2] = 4.0
        w[0] = w[-1] = 1.0
        return tau, w * h / 3.0
    if rule == "trapezoid":
        w = np.full(n + 1, h)
        w[0] = w[-1] = 0.5 * h
        return tau, w
    raise ValueError(f"unknown rule {rule!r}")


def state(tau, par, frozen=False):
    """The quasi-steady state at ``tau``: radical level, monomer fraction, rates and the chain-stopping probability.

    Parameters
    ----------
    tau : float or ndarray
        ``k_d t``.
    par : dict
        Groups ``nu0, kap, Cm, Cs, q``.
    frozen : bool, optional
        Hold the radical level and the monomer fraction at their initial value 1 (Ray's constant-condition case).

    Returns
    -------
    dict
        ``p`` radical level over its initial value, ``m`` monomer fraction, ``a`` and ``b`` the stopping rates per
        ``k_p M_10`` without and with combination, ``alpha`` (eq 190), ``eps = 1 - alpha``, ``loga = log(alpha)`` (both
        without cancellation) and ``beta`` (the combination share of the stopping events).
    """
    tau = np.asarray(tau, dtype=float)
    p = np.ones_like(tau) if frozen else np.exp(-0.5 * tau)
    m = np.ones_like(tau) if frozen else np.exp(2.0 * par["kap"] * (p - 1.0))
    inv = par["Cs"] / m + par["Cm"] + p / (par["nu0"] * m)          # 1/alpha - 1 (eq 190)
    a = par["Cs"] + par["Cm"] * m + (1.0 - par["q"]) * p / par["nu0"]
    b = par["q"] * p / par["nu0"]
    return {"p": p, "m": m, "a": a, "b": b, "alpha": 1.0 / (1.0 + inv), "eps": inv / (1.0 + inv), "beta": b / (a + b),
            "loga": -np.log1p(inv)}


def rates(tau, par, half=0.5, drop_f1=False, include_n1=False, frozen=False):
    """Right-hand sides of eqs 204-207 per initial monomer, in ``tau``.

    Returns
    -------
    tuple of ndarray
        ``d(Lambda0)/dtau``, ``d(Lambda1)/dtau`` and ``d(Lambda2)/dtau`` of the dead polymer (n >= 2).
    """
    s = state(tau, par, frozen)
    al, eps, a, b = s["alpha"], s["eps"], s["a"], s["b"]
    kp = par["kap"] * s["p"]
    d0 = kp * (a * al + half * b)
    d1 = kp * (a * al * (2.0 - al) + 2.0 * half * b) / eps
    d2 = kp * (2.0 * al * a + 2.0 * half * b * (2.0 * al + 1.0)) / eps**2 + (0.0 if drop_f1 else d1)
    if include_n1:
        n1 = kp * a * eps          # the n = 1 term A P_1 of eq 203 that Ray's sums leave out
        d0, d1, d2 = d0 + n1, d1 + n1, d2 + n1
    return d0, d1, d2


def _wsum(w, f, order):
    """Weighted sum in numpy's pairwise order, or strictly forward or reversed (round-off companion)."""
    if order == "pairwise":
        return float(np.sum(w * f))
    c = np.cumsum((w * f) if order == "forward" else (w * f)[::-1])
    return float(c[-1])


def moments(par, tau_end, n=2048, rule="simpson", order="pairwise", **defects):
    """Dead-polymer moments, averages and monomer balance at ``tau_end`` from the moment equations.

    Parameters
    ----------
    par : dict
        Groups ``nu0, kap, Cm, Cs, q``.
    tau_end : float
        End of the batch.
    n : int, optional
        Number of intervals.
    rule : str, optional
        ``"simpson"`` or ``"trapezoid"``.
    order : str, optional
        ``"pairwise"``, ``"forward"`` or ``"reverse"`` summation.
    **defects
        ``half``, ``drop_f1``, ``include_n1``, ``frozen`` of :func:`rates`.

    Returns
    -------
    dict
        ``L0, L1, L2`` (moments per initial monomer), ``mun, muw, pdi``, ``X`` the monomer conversion of eq 197 and
        ``bal = L1 / X - 1``.
    """
    tau, w = nodes(n, tau_end, rule)
    d = rates(tau, par, **defects)
    L = [_wsum(w, di, order) for di in d]
    X = 1.0 - (1.0 if defects.get("frozen") else float(np.exp(2.0 * par["kap"] * (np.exp(-0.5 * tau_end) - 1.0))))
    mun, muw = L[1] / L[0], L[2] / L[1]
    return {"L0": L[0], "L1": L[1], "L2": L[2], "mun": mun, "muw": muw, "pdi": muw / mun, "X": X,
            "bal": L[1] / X - 1.0 if X > 0 else float("nan")}


def moments_quad(par, tau_end, **defects):
    """The same moments by adaptive ``scipy.integrate.quad`` (relative tolerance 1e-13), a second quadrature."""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # an IntegrationWarning must raise, never reach the output
        for k in range(3):
            out.append(quad(lambda t, k=k: float(rates(np.array(t), par, **defects)[k]), 0.0, tau_end,
                            epsabs=0.0, epsrel=1e-13, limit=400)[0])
    return {"L0": out[0], "L1": out[1], "L2": out[2], "pdi": out[2] * out[0] / out[1] ** 2}


def distribution(par, tau_end, n_t=2048, N=45000, record=(), half=0.5, tail=True, chunk=1500, frozen=False):
    """Dead-polymer distribution of eq 198 for ``n = 2..N`` at ``tau_end``, summed to moments plus a closed-form tail.

    The time integral of each ``dM_n/dtau`` uses the Simpson nodes of :func:`moments`, so the two routes differ only
    in the order of summation (over time first or over chain length first).

    Parameters
    ----------
    par : dict
        Groups.
    tau_end : float
        End of the batch.
    n_t : int, optional
        Intervals in time.
    N : int, optional
        Largest chain length kept; the tail beyond it is added in closed form when ``tail`` is true.
    record : sequence of int, optional
        Further truncation points ``N' <= N`` at which the partial sums are also returned.
    half : float, optional
        Factor on the combination term.
    tail : bool, optional
        Add the closed-form tail beyond each truncation point.
    chunk : int, optional
        Chain lengths per block (memory).
    frozen : bool, optional
        Constant conditions (see :func:`state`).

    Returns
    -------
    dict
        ``n``, ``Mn`` (per initial monomer, n = 2..N) and ``at[N']`` with ``trunc`` and ``tail`` (the sums of
        ``n^k M_n`` for k = 0, 1, 2 up to ``N'`` and beyond it) and ``L = trunc + tail`` (tail only when ``tail``).
    """
    tau, w = nodes(n_t, tau_end)
    s = state(tau, par, frozen)
    al, eps = s["alpha"], s["eps"]
    pref = w * par["kap"] * s["p"]
    ca = pref * s["a"] * eps / al                      # eq 198, first term: ca alpha^n
    cb = pref * half * s["b"] * eps**2 / al**2         # second term: cb (n - 1) alpha^n
    la = s["loga"]
    ns = np.arange(2, N + 1)
    Mn = np.empty(ns.size)
    for i0 in range(0, ns.size, chunk):
        nn = ns[i0:i0 + chunk]
        E = np.exp(np.outer(la, nn))
        Mn[i0:i0 + chunk] = np.einsum("j,jn->n", ca, E) + (nn - 1) * np.einsum("j,jn->n", cb, E)
    at = {}
    for Nk in sorted(set(record) | {N}):
        Mk, nk = Mn[:Nk - 1], ns[:Nk - 1].astype(float)
        trunc = np.array([Mk.sum(), (nk * Mk).sum(), (nk**2 * Mk).sum()])
        ta, tb = geometric_tail(al, eps, la, Nk)
        tl = np.array([np.sum(ca * ta[k] + cb * tb[k]) for k in range(3)])
        at[Nk] = {"trunc": trunc, "tail": tl, "L": trunc + (tl if tail else 0.0)}
    return {"n": ns, "Mn": Mn, "at": at}


def frozen_distribution(par, tau_end, ns, half=0.5):
    """Dead polymer of chain length ``ns`` (n >= 2) at constant conditions, eq 210, per initial monomer.

    Parameters
    ----------
    par : dict
        Groups.
    tau_end : float
        Time in ``k_d t``.
    ns : ndarray
        Chain lengths.
    half : float, optional
        Factor on the combination term.
    """
    s = state(0.0, par, frozen=True)
    al, eps, a, b = (float(s[k]) for k in ("alpha", "eps", "a", "b"))
    ns = np.asarray(ns, dtype=float)
    return tau_end * par["kap"] * (a * eps * al ** (ns - 1) + half * b * eps**2 * al ** (ns - 2) * (ns - 1))


def ivp_route(par, tau_end, N=45000, half=0.5, drop_f1=False, rtol=1e-12, atol=1e-24):
    """Eq 198 for ``n = 2..N``, the tail sums and the moment equations as one IVP for ``solve_ivp`` (DOP853).

    Returns
    -------
    dict
        ``Mn`` at ``tau_end``, ``L`` the three moments of eqs 204-207, ``trunc`` and ``tail`` the sums over the
        distribution up to ``N`` and beyond, and ``nfev``.
    """
    ns = np.arange(2, N + 1)
    nf = ns.astype(float)

    def rhs(tau, y):
        s = state(tau, par)
        al, eps, a, b, p, la = (float(s[k]) for k in ("alpha", "eps", "a", "b", "p", "loga"))
        kp = par["kap"] * p
        ca, cb = kp * a * eps / al, kp * half * b * eps**2 / al**2
        An = np.exp(la * ns)
        dMn = ca * An + cb * (nf - 1.0) * An
        ta, tb = geometric_tail(np.array(al), np.array(eps), np.array(la), N)
        dT = ca * ta + cb * tb
        d0, d1, d2 = (float(x) for x in rates(np.array(tau), par, half=half, drop_f1=drop_f1))
        return np.concatenate([dMn, [d0, d1, d2], dT])

    sol = solve_ivp(rhs, (0.0, tau_end), np.zeros(ns.size + 6), method="DOP853", rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    y = sol.y[:, -1]
    Mn = y[:ns.size]
    trunc = np.array([Mn.sum(), (nf * Mn).sum(), (nf**2 * Mn).sum()])
    return {"Mn": Mn, "L": y[ns.size:ns.size + 3], "trunc": trunc, "tail": y[ns.size + 3:], "nfev": sol.nfev}
