"""Model of page C2.26: the seven-species cellulose network, marched in time with pymrm, and the CISTR balance.

The batch reactor (and the plug-flow reactor in residence time, ``tau = t``) is the initial-value problem
``dy/dt = f(y, t)`` of Girisuta, Janssen and Heeres (2007) eqs 21-24 with the three by-product lumps that
Scheme 3 names but the paper does not balance,

    y = (C_CEL, C_GLC, C_HMF, C_LA, D_C, Hu_G, Hu_H),
    f = (-R1C - R2C, R1C - R1G - R2G, R1G - R1H - R2H, R1H, R2C, R2G, R2H),

``R1s = k1s c^a_s`` and ``R2s = k2s c^b_s`` with ``c = max(c, 0)`` (power laws below one have an infinite
derivative at zero). The seven concentrations sum to ``C_CEL,0`` for every t, and a linear multistep step keeps
that sum, which is the round-off companion of the page.

``Network.march`` takes the steps of the variable-step BDF2 formula (one backward-Euler step first), each
solved by ``pymrm.newton`` with a ``pymrm.NumJac`` Jacobian on the unknowns scaled by ``C_CEL,0`` (the default; the species run
from 1 down to 1e-11 of it) or, with ``jac="exact"``, the analytic Jacobian, which the long and extinction marches use because
NumJac's perturbation is a fixed 1e-6 for unknowns below 1. The Newton solve of a step starts from a positive explicit predictor. ``success``
is checked at every step. ``Cistr.solve`` solves the steady stirred-tank balance (eqs 34-38) with ``newton``
in ``ln C``.

The rate constants come in through ``kfun(t) -> (k1, k2)``, two arrays of length 3 for (C, G, H), and the
orders ``a`` and ``b`` as arrays of length 3; the page's ``closed_form.py`` builds them from the printed tables.
The defect arguments ``scheme`` and ``drop_lump_D`` default to the model and exist for the page's break table.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.sparse import csc_array, eye_array
from pymrm import NumJac, newton
from pymrm.checks import find_roots

SPECIES = ("CEL", "GLC", "HMF", "LA", "D", "HuG", "HuH")


def _pieces(c3, k1, k2, a, b):
    """The six rates (R1C, R2C, R1G, R2G, R1H, R2H) at concentrations ``c3`` of (CEL, GLC, HMF)."""
    c = np.maximum(c3, 0.0)
    with np.errstate(all="ignore"):
        return k1 * c ** a, k2 * c ** b


class Network:
    """Batch network of eqs 21-24 with the lumps, marched by BDF2 with ``pymrm.newton``.

    Parameters
    ----------
    a, b : array_like, shape (3,)
        Orders of the main and the side step of (CEL, GLC, HMF).
    kfun : callable
        ``kfun(t) -> (k1, k2)``, arrays of shape (3,) in min^-1 (the acid factor inside).
    C0 : float
        Initial cellulose concentration (as glucose units), M. Unknowns are scaled by it.
    isothermal : bool
        When True, ``kfun`` is evaluated once.
    jac : {"numjac", "exact"}
        Jacobian of each Newton step: ``pymrm.NumJac`` (forward differences, perturbation ``max(1e-6 |c|, 1e-6)`` in the
        scaled unknowns, which is wrong for a species far below 1e-6) or the exact ``jacobian`` (the marches that run
        into the finite extinction of the cellulose and the HMF, where species fall to 1e-20 and below).
    """

    def __init__(self, a, b, kfun, C0, isothermal=True, jac="numjac"):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.kfun, self.C0, self.isothermal, self.jac = kfun, float(C0), isothermal, jac
        self._k = kfun(0.0) if isothermal else None
        self.numjac = NumJac((1, 7))        # a pointwise system of seven coupled fields: last axis in full
        self._eye = eye_array(7, format="csc")
        self.n_newton = 0

    def k(self, t):
        return self._k if self.isothermal else self.kfun(t)

    def f(self, y, t=0.0):
        """dy/dt of the seven species (concentrations, M/min)."""
        k1, k2 = self.k(t)
        r1, r2 = _pieces(np.asarray(y)[:3], k1, k2, self.a, self.b)
        return np.array([-r1[0] - r2[0], r1[0] - r1[1] - r2[1], r1[1] - r1[2] - r2[2], r1[2], r2[0], r2[1], r2[2]])

    def jacobian(self, y, t=0.0):
        """Exact Jacobian df/dy (7 x 7) at ``max(c, 0) > 0``: the reference for the NumJac Jacobian."""
        k1, k2 = self.k(t)
        c = np.maximum(np.asarray(y)[:3], 1e-300)
        d1, d2 = k1 * self.a * c ** (self.a - 1.0), k2 * self.b * c ** (self.b - 1.0)
        J = np.zeros((7, 7))
        J[0, 0] = -d1[0] - d2[0]
        J[1, 0], J[1, 1] = d1[0], -d1[1] - d2[1]
        J[2, 1], J[2, 2] = d1[1], -d1[2] - d2[2]
        J[3, 2] = d1[2]
        J[4, 0], J[5, 1], J[6, 2] = d2[0], d2[1], d2[2]
        return J

    def _step(self, u_old, u_prev, dt, dt_prev, t_new, scheme):
        """One implicit step on scaled unknowns ``u = y / C0``; returns the new state."""
        C0 = self.C0
        if scheme == "BDF2" and dt_prev is not None:
            w = dt / dt_prev
            a2, bb = w ** 2 / (1.0 + 2.0 * w), (1.0 + w) / (1.0 + 2.0 * w)
            old = u_old + a2 * (u_old - u_prev)    # a1 u_n - a2 u_(n-1) with a1 = 1 + a2: keeps the linear invariant
        else:                                  # backward Euler (the start step, or scheme "BE")
            bb, old = 1.0, u_old

        def source(u):                         # pointwise f / C0 on the scaled unknowns, shape (1, 7)
            return (self.f(C0 * u.reshape(7), t_new) / C0).reshape(1, 7)

        def residual(u):
            if self.jac == "exact":
                s, jac_s = source(u), csc_array(self.jacobian(C0 * u.reshape(7), t_new))   # df/dy is scale free
            else:
                s, jac_s = self.numjac(source, u.reshape(1, 7))
            g = (u.reshape(-1, 1) - old.reshape(-1, 1) - bb * dt * s.reshape(-1, 1))
            return g, self._eye - bb * dt * jac_s

        # positive explicit predictor: HMF starts at zero and c^0.88 has an infinite slope there
        guess = np.maximum(u_old + dt * source(u_old).reshape(7), 1e-30)
        res = newton(residual, guess.reshape(1, 7), tol=1e-14, rtol=1e-13, maxfev=30, stagnation=True)
        if not res.success:
            raise RuntimeError(f"newton failed at t = {t_new:.6g}: {res.message}")
        self.n_newton = max(self.n_newton, int(res.nit))
        return res.x.reshape(7)

    def march(self, t, scheme="BDF2", drop_lump_D=False, y0=None):
        """March from ``y0`` (default ``(C0, 0, ..., 0)``) over the (possibly non-uniform) times ``t`` (``t[0] = 0``).

        Parameters
        ----------
        t : array_like
            Increasing times, min. A uniform grid gives the textbook BDF2; a stretched grid the variable-step formula.
        y0 : array_like, optional
            Initial concentrations of the seven species (the HMF-only start of the 2006 network, for one).
        scheme : {"BDF2", "BE"}
            ``"BE"`` (break table only) takes backward-Euler steps throughout.
        drop_lump_D : bool
            Break table only: leave the decomposition-products lump out of the round-off companion sum.

        Returns
        -------
        Trajectory
        """
        t = np.asarray(t, float)
        C0 = self.C0
        u = np.zeros((len(t), 7))
        u[0] = np.eye(7)[0] if y0 is None else np.asarray(y0, float) / C0
        comp = 0.0
        for n in range(1, len(t)):
            dt = t[n] - t[n - 1]
            dt_prev = t[n - 1] - t[n - 2] if n > 1 else None
            u[n] = self._step(u[n - 1], u[n - 2] if n > 1 else None, dt, dt_prev, t[n], scheme)
            tot = u[n].sum() - (u[n, 4] if drop_lump_D else 0.0)
            comp = max(comp, abs(tot - u[0].sum()))
        y = u * C0
        fy = np.array([self.f(y[n], t[n]) for n in range(len(t))])
        return Trajectory(self, t, y, fy, comp)


class Trajectory:
    """A march: times, states, right-hand sides and a Hermite interpolant (fourth order between nodes)."""

    def __init__(self, net, t, y, fy, companion):
        self.net, self.t, self.y, self.fy, self.companion = net, t, y, fy, companion
        self.spline = CubicHermiteSpline(t, y, fy, axis=0)

    def at(self, tt):
        return self.spline(tt)

    def final(self, i):
        return self.y[-1, i]

    def extremum(self, i, lo, hi, n_scan=64):
        """Time and value of the extremum of species ``i``: the root of ``dy_i/dt`` on ``[lo, hi]`` (one root, or raise)."""
        g = lambda tt: float(self.net.f(self.spline(tt), tt)[i])
        r = find_roots(g, lo, hi, n_scan=n_scan, xtol=1e-13)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"extremum of {SPECIES[i]}: {len(r['roots'])} roots on [{lo}, {hi}]")
        tt = r["roots"][0]
        return tt, float(self.spline(tt)[i])

    def time_at_X(self, X, lo, hi, n_scan=64):
        """Time at which the cellulose conversion equals ``X`` and the state there (one root, or raise)."""
        C0 = self.net.C0
        g = lambda tt: 1.0 - float(self.spline(tt)[0]) / C0 - X
        r = find_roots(g, lo, hi, n_scan=n_scan, xtol=1e-13)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"X = {X}: {len(r['roots'])} roots on [{lo}, {hi}]")
        tt = r["roots"][0]
        return tt, self.spline(tt)


def uniform_grid(T, N):
    """N equal steps to ``T``."""
    return np.linspace(0.0, T, N + 1)


def stretched_grid(T, N, lam):
    """N steps to ``T`` on the nested stretching ``t = T (exp(lam x) - 1) / (exp(lam) - 1)``, x uniform in [0, 1]."""
    x = np.linspace(0.0, 1.0, N + 1)
    return T * np.expm1(lam * x) / np.expm1(lam)


class Cistr:
    """Steady stirred-tank balance (eqs 34-38), parametrised by the conversion X as in the paper.

    With ``C_CEL = (1 - X) C0`` and ``tau = X C0 / (R1C + R2C)`` the glucose, HMF and LA equations are solved in
    sequence by ``pymrm.newton`` in ``ln C`` (the unknowns stay positive; the residual is scaled by ``C0``).
    """

    def __init__(self, a, b, kfun, C0):
        self.a, self.b, self.C0 = np.asarray(a, float), np.asarray(b, float), float(C0)
        self.k1, self.k2 = kfun(0.0)

    def solve(self, X, tol=1e-13):
        C0 = self.C0
        cc = (1.0 - X) * C0
        r1, r2 = _pieces(np.array([cc, 0.0, 0.0]), self.k1, self.k2, self.a, self.b)
        tau = X * C0 / (r1[0] + r2[0])

        def balance(i, feed):
            """Solve c = tau (feed - R1i(c) - R2i(c)) for c in ln c; the residual is relative to c."""
            def res(lc):
                c = np.exp(lc.reshape(-1)) * C0
                m1, m2 = self.k1[i] * c ** (self.a[i] - 1.0), self.k2[i] * c ** (self.b[i] - 1.0)
                g = 1.0 - tau * feed / c + tau * (m1 + m2)
                dg = tau * feed / c + tau * ((self.a[i] - 1.0) * m1 + (self.b[i] - 1.0) * m2)
                return g.reshape(-1, 1), csc_array(dg.reshape(1, 1))
            # start: a few fixed-point sweeps c <- tau feed / (1 + tau m(c)) from the upper bound c = tau feed
            c = min(tau * feed, C0)
            for _ in range(8):
                c = tau * feed / (1.0 + tau * (self.k1[i] * c ** (self.a[i] - 1.0) + self.k2[i] * c ** (self.b[i] - 1.0)))
            r = newton(res, np.log(np.array([c / C0])), tol=tol, rtol=0.0, maxfev=100)
            if not r.success:
                raise RuntimeError(f"CISTR newton failed at X = {X}: {r.message}")
            return float(np.exp(r.x.reshape(-1)[0]) * C0)

        cg = balance(1, r1[0])
        g1 = self.k1[1] * cg ** self.a[1]
        ch = balance(2, g1)
        la = tau * self.k1[2] * ch ** self.a[2]
        return dict(tau=tau, glc=cg, hmf=ch, la=la, psi=la / C0)

