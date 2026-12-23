"""The four-step Skarstrom cycle on pymrm operators, for page J1.11.

One bed, concentrations ``c' = c / c_F(P_H)`` (gas) and ``Q`` (adsorbed, per ``K c_F(P_H)``) on a uniform grid of
``n`` cells over ``x = z / L`` from the feed end, time in units ``L / v_H``. The model is linear (linear isotherm,
trace key component, prescribed pressure history), so every backward-Euler step is one sparse solve with a matrix
factorised once per step type (once per step index in the pressure steps when the rate constant varies as 1/P).
No Newton iteration and no numerical Jacobian are involved. No plotting, no data loading.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, expm_multiply, gmres, splu

from pymrm import (compute_boundary_values, construct_coefficient_matrix, construct_convflux_upwind, construct_div,
                   construct_grad)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # closed_form.py sits next to this file
from closed_form import groups  # noqa: E402

__all__ = ["Bed", "exact_drift_fn", "patch", "centroid"]


def patch(x_c, centre=0.5, half=0.06):
    """Interior ``cos**2`` patch of the key component (zero outside ``centre +- half``)."""
    u = np.clip((x_c - centre) / half, -1.0, 1.0)
    return np.cos(0.5 * np.pi * u) ** 2


def centroid(x_c, c):
    """First moment of a profile on the cell centres."""
    return float(np.sum(x_c * c) / np.sum(c))


class Bed:
    """A bed through the four steps of the Skarstrom cycle.

    Steps (G10): 1 pressurisation with feed through the feed end, product end closed; 2 feed at ``P_H``; 3
    countercurrent blowdown through the feed end, product end closed; 4 purge from the product end. With
    ``equilibrium=True`` the state is the gas concentration ``c'`` alone (``Q = c'``); otherwise ``(c', Q)`` in an
    ``(n, 2)`` layout with the linear driving force ``dQ/dt = k (c' - Q)``, ``k = k_H P_H / P``.

    Parameters
    ----------
    P : dict
        The page's constants (see :func:`closed_form.groups`).
    n : int
        Number of cells.
    Nt : int
        Backward-Euler steps in the feed step (a multiple of 4); every step is a whole number of steps.
    gamma : float
        Purge over feed, by actual volume (``v_L t_L / (v_H t_H)``; the purge lasts as long as the feed).
    equilibrium : bool, optional
        Equilibrium bed (infinite ``k``).
    coupled : bool, optional
        Purge supplied by the other bed's product (Table 11.4), closed by the symmetry of a two-bed cyclic steady
        state: the inlet of the purge is this bed's own feed-step outlet at the same step index, let down to ``P_L``.
        ``False`` is a clean purge.
    Pe : float, optional
        Peclet number (default ``P["Pe"]``); ``inf`` switches the dispersion off.
    kscale : float, optional
        Factor on ``k`` (a break row reads Table 11.5's ``k`` wrongly through it).
    freeze_pressure : bool, optional
        Steps 1 and 3 without flow (defect: the gas holdup does not carry the front).
    closed_end : {"product", "feed"}, optional
        Which end is closed in the pressure steps (the page uses the product end).
    dispersion_pressure : {"uniform", "local"}, optional
        ``D`` in steps 1 and 3: uniform in ``x`` (the page) or proportional to ``|w(x)|`` (defect).
    wdefect : float, optional
        Relative error of the feed velocity (defect; callers pass ``c sqrt(dx)`` or ``c sqrt(dt)``).
    press_feed_conc : {"P", "P_H"}, optional
        Feed concentration in step 1: ``P/P_H`` of the feed (the page) or the feed value at ``P_H`` (defect).
    purge_factor : float, optional
        Factor on the purge velocity (defect or what-if; the purge duration is unchanged).
    outlet_read : {"face", "zero_gradient"}, optional
        The product and exhaust values: the face value of ``compute_boundary_values`` under the step's boundary
        dictionary, or (defect) under a zero-gradient dictionary.
    dt : float, optional
        Time step (default ``theta_F / Nt``). With ``steps_rounding`` a step count that is not a whole number is
        rounded instead of refused (defect).
    steps_rounding : bool, optional
    pressure_exchange : tuple of str, optional
        The pressure steps in which the adsorbed phase exchanges with the gas: ``("press", "blow")`` (default, the
        linear driving force acts in all four steps) or ``()`` (``Q`` stays as it is while the pressure changes, the
        form of the pressure step in Ruthven's Table 11.4). Finite-rate bed only.
    """

    def __init__(self, P, n, Nt, gamma, *, equilibrium=False, coupled=False, Pe=None, kscale=1.0,
                 freeze_pressure=False, closed_end="product", dispersion_pressure="uniform", wdefect=0.0,
                 press_feed_conc="P", purge_factor=1.0, outlet_read="face", dt=None, steps_rounding=False,
                 pressure_exchange=("press", "blow")):
        if not set(pressure_exchange) <= {"press", "blow"}:
            raise ValueError(f"pressure_exchange names the steps 'press' and 'blow', not {pressure_exchange}")
        if equilibrium and set(pressure_exchange) != {"press", "blow"}:
            raise ValueError("the equilibrium bed exchanges in every step")
        self.exchange = tuple(pressure_exchange)
        self.P, self.n, self.equilibrium, self.coupled = P, n, equilibrium, coupled
        g = groups(P)
        self.kap, self.r = g["kap"], g["r"]
        self.thetaF = P["thetaF"]
        if dt is None:
            if Nt % 4:
                raise ValueError("Nt must be a multiple of 4")
            self.dt, self.mf, self.mp = self.thetaF / Nt, Nt, Nt // 4
        else:
            self.dt = dt
            mf, mp = self.thetaF / dt, P["pfrac"] * self.thetaF / dt
            if not steps_rounding and (abs(mf - round(mf)) > 1e-9 or abs(mp - round(mp)) > 1e-9):
                raise ValueError(f"dt does not divide the steps: {mf} and {mp} steps")
            self.mf, self.mp = int(round(mf)), int(round(mp))
        self.s = math.log(self.r) / g["thetap"]              # d ln P / d theta in steps 1 and 3
        self.gamma = gamma
        self.Pe = P["Pe"] if Pe is None else Pe
        self.kk = g["kk"] * kscale
        self.wdefect = wdefect
        self.freeze, self.closed_end, self.disp = freeze_pressure, closed_end, dispersion_pressure
        self.press_feed, self.purge_factor, self.outlet_read = press_feed_conc, purge_factor, outlet_read
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        self.dx = 1.0 / n
        self._eye = sp.eye_array(n, format="csc")
        self._div = construct_div((n, 1), self.x_f, nu=0)        # nu = 0: Cartesian bed
        self._row = {}
        # step velocities on the faces (feed-end inlet positive)
        s, x = self.s, self.x_f
        wp = (1.0 - x) * s if closed_end == "product" else -x * s
        if freeze_pressure:
            wp = np.zeros_like(x)
        wfeed = np.ones_like(x) * (1.0 + wdefect)
        self.w = {"press": wp, "feed": wfeed, "blow": -wp,
                  "purge": -gamma * purge_factor * np.ones_like(x)}
        self.ops = {}
        self._build()

    # -- operators ---------------------------------------------------------------------------------------------

    def _dface(self, name):
        """Dispersion coefficient on the faces: ``1/Pe`` (``|w|/Pe`` in the purge, ``D_L`` proportional to ``v``)."""
        if not np.isfinite(self.Pe):
            return np.zeros(self.n + 1)
        w = self.w[name]
        if name == "feed":
            return np.full(self.n + 1, 1.0 / self.Pe)
        if name == "purge":
            return np.full(self.n + 1, abs(w[0]) / self.Pe)
        if self.disp == "local":
            return np.abs(w) / self.Pe
        return np.full(self.n + 1, 1.0 / self.Pe)

    def _transport(self, name):
        """``T`` and ``b`` of ``dc/dt = -T c + b c_in`` for one step type.

        Outward-normal boundary conditions ``a dc/dn + b c = d``; the inlet end is Danckwerts, flux ``w c_in`` (the
        physical equation is written next to each dictionary), the outlet and a closed end are zero gradient
        (a closed end has ``w = 0``, so no convective flux either).
        """
        n, x_f, x_c = self.n, self.x_f, self.x_c
        w, D = self.w[name], self._dface(name)
        if w[0] > 0:        # feed-end inlet: x = 0, n = -x: -D dc/dx + w c = w c_in  ->  a = D, b = w, d = w
            left = {"a": D[0], "b": w[0], "d": w[0]}
        else:               # outlet or closed end: first-order outflow, no dispersive flux (w = 0 at a closed end)
            left = {"outflow": True}
        if w[-1] < 0:       # product-end inlet: x = 1, n = +x: D dc/dx - w c = -w c_in  ->  a = D, b = -w, d = -w
            right = {"a": D[-1], "b": -w[-1], "d": -w[-1]}
        else:
            right = {"outflow": True}
        bc = (left, right)
        conv, conv_bc = construct_convflux_upwind((n, 1), x_f, x_c, bc, v=w.reshape(-1, 1))
        grad, grad_bc = construct_grad((n, 1), x_f, x_c, bc)
        Dm = construct_coefficient_matrix(D.reshape(-1, 1), (n, 1), axis=0)
        T = self._div @ (conv - Dm @ grad)
        b = -np.asarray((self._div @ (conv_bc - Dm @ grad_bc)).todense()).ravel()
        return T, b, bc

    def _face_rows(self, bc):
        """Weights of the face values at the two ends on the gas cells (linear in ``c`` for ``d = 0``).

        Read with ``compute_boundary_values`` under the same ``bc`` the operators use, once per boundary pair, by
        applying it to the two cells next to each end.
        """
        n = self.n
        key = (str(bc[0]), str(bc[1]))
        if key not in self._row:
            homog = tuple(b if b.get("outflow") else {**b, "d": 0.0} for b in bc)
            rows = []
            for e in (0, 1):
                cols = (n - 1, n - 2) if e else (0, 1)
                w = []
                for j in cols:
                    c = np.zeros((n, 1))
                    c[j, 0] = 1.0
                    w.append(float(compute_boundary_values(c, self.x_f, self.x_c, homog)[2 * e][0, 0]))
                rows.append((cols, w))
            self._row[key] = rows
        return self._row[key]

    def _build(self):
        """Assemble the constant operators once and factorise (per step index where ``k`` varies as ``1/P``)."""
        n, dt, kap = self.n, self.dt, self.kap
        self.T, self.bvec, self.bcs = {}, {}, {}
        for name in ("press", "feed", "blow", "purge"):
            self.T[name], self.bvec[name], self.bcs[name] = self._transport(name)
        self.lu = {}
        r, s = self.r, self.s
        if self.equilibrium:
            for name in self.T:
                self.lu[name] = splu(((1.0 + kap) * self._eye + dt * self.T[name]).tocsc())
            return
        I = self._eye
        kf = self.kk
        def factor(T, k):
            M = sp.block_array([[I + dt * T, kap * I], [-dt * k * I, (1.0 + dt * k) * I]], format="csc")
            return splu(M)
        for name, k_of in (("press", lambda j: kf * r * math.exp(-s * (j + 1) * dt)),
                           ("blow", lambda j: kf * math.exp(s * (j + 1) * dt))):
            if name in self.exchange:
                self.lu[name] = [factor(self.T[name], k_of(j)) for j in range(self.mp)]
            else:                                                # k = 0: dQ/dt = 0, one matrix for the step
                self.lu[name] = [factor(self.T[name], 0.0)] * self.mp
        self.lu["feed"] = factor(self.T["feed"], kf)
        self.lu["purge"] = factor(self.T["purge"], kf * r)

    def set_gamma(self, gamma):
        """Rebuild the purge step for another purge ratio (the other steps do not depend on it)."""
        self.gamma = gamma
        self.w["purge"] = -gamma * self.purge_factor * np.ones_like(self.x_f)
        self.T["purge"], self.bvec["purge"], self.bcs["purge"] = self._transport("purge")
        if self.equilibrium:
            self.lu["purge"] = splu(((1.0 + self.kap) * self._eye + self.dt * self.T["purge"]).tocsc())
        else:
            I, dt = self._eye, self.dt
            M = sp.block_array([[I + dt * self.T["purge"], self.kap * I],
                                [-dt * self.kk * self.r * I, (1.0 + dt * self.kk * self.r) * I]], format="csc")
            self.lu["purge"] = splu(M)

    # -- one cycle ---------------------------------------------------------------------------------------------

    @property
    def size(self):
        """Length of the state vector."""
        return self.n if self.equilibrium else 2 * self.n

    def _adv(self, X, lu, b):
        n, dt = self.n, self.dt
        if self.equilibrium:
            return lu.solve((1.0 + self.kap) * X + dt * b)
        return lu.solve(np.concatenate([X[:n] + self.kap * X[n:] + dt * b, X[n:]]))

    def _face(self, X, name, end):
        """Face value at ``end`` (0 feed end, 1 product end) from the gas cells of ``X``.

        ``outlet_read="face"`` uses the boundary dictionary of the step; ``"zero_gradient"`` (defect) reads the
        face value under a zero-gradient dictionary instead of the one the operators were built with.
        """
        c = X[: self.n]
        bc = self.bcs[name]
        if self.outlet_read == "zero_gradient":
            bc = tuple({"a": 1.0, "b": 0.0, "d": 0.0} if b.get("outflow") else b for b in bc)
        (cols, w) = self._face_rows(bc)[end]
        return w[0] * c[cols[0]] + w[1] * c[cols[1]]

    def inventory(self, X):
        """Key component in the bed (gas plus adsorbed), per ``eps A L c_F(P_H)``."""
        if self.equilibrium:
            return (1.0 + self.kap) * float(np.sum(X)) * self.dx
        n = self.n
        return float(np.sum(X[:n]) + self.kap * np.sum(X[n:])) * self.dx

    def cycle(self, X, feed=1.0, record=False):
        """One cycle from state ``X``; ``feed`` scales every inlet concentration (``0``: the homogeneous part).

        Returns
        -------
        X : ndarray
            State at the end of the purge.
        phi : float
            Mean product-end concentration over the feed step.
        info : dict
            With ``record``: the state at the end of each step (``press``, ``feed``, ``blow``, ``purge``) and the
            integrated fluxes ``in_press``, ``in_feed``, ``out_prod``, ``out_blow``, ``out_purge`` (per
            ``eps A L c_F(P_H) / (L / v_H)``), ``in_purge`` for a coupled purge, and ``inv`` (inventory start, end).
        """
        n, dt, r, s = self.n, self.dt, self.r, self.s
        rec = {"press": None, "feed": None, "blow": None, "purge": None}
        fl = {"in_press": 0.0, "in_feed": 0.0, "out_prod": 0.0, "out_blow": 0.0, "out_purge": 0.0, "in_purge": 0.0}
        inv0 = self.inventory(X) if record else 0.0
        lp = self.lu["press"]
        for j in range(self.mp):
            cin = feed * (math.exp(s * (j + 1) * dt) / r if self.press_feed == "P" else 1.0)
            lu = lp if self.equilibrium else lp[j]
            X = self._adv(X, lu, self.bvec["press"] * cin)
            if record:
                fl["in_press"] += dt * abs(self.w["press"][0 if self.closed_end == "product" else -1]) * cin
        if record:
            rec["press"] = X.copy()
        outl = np.zeros(self.mf)
        for j in range(self.mf):
            X = self._adv(X, self.lu["feed"], self.bvec["feed"] * feed)
            outl[j] = self._face(X, "feed", 1)
        if record:
            rec["feed"] = X.copy()
            fl["in_feed"] = self.mf * dt * self.w["feed"][0] * feed
            fl["out_prod"] = float(np.sum(outl)) * dt * self.w["feed"][-1]
        lb = self.lu["blow"]
        z = np.zeros(n)
        for j in range(self.mp):
            lu = lb if self.equilibrium else lb[j]
            X = self._adv(X, lu, z)
            if record:
                fl["out_blow"] += dt * abs(self.w["blow"][0 if self.closed_end == "product" else -1]) \
                    * self._face(X, "blow", 0 if self.closed_end == "product" else 1)
        if record:
            rec["blow"] = X.copy()
        wp = abs(self.w["purge"][-1])
        for j in range(self.mf):
            # coupled: the purge inlet (x = 1) carries the other bed's simultaneous product, this bed's own
            # feed-step outlet at the same step index, let down from P_H to P_L (c' scales with P)
            cin = outl[j] / r if self.coupled else 0.0
            X = self._adv(X, self.lu["purge"], self.bvec["purge"] * cin)
            if record:
                fl["out_purge"] += dt * wp * self._face(X, "purge", 0)
                fl["in_purge"] += dt * wp * cin
        phi = float(np.sum(outl)) * dt / self.thetaF
        if not record:
            return X, phi
        rec["purge"] = X.copy()
        return X, phi, {**fl, "states": rec, "inv": (inv0, self.inventory(X))}

    # -- start-up of the two-bed unit --------------------------------------------------------------------------

    def start_up(self, half_cycles):
        """Two beds from saturation with feed gas, for ``half_cycles`` half cycles (finite-rate bed).

        In each half cycle one bed is pressurised and fed while the other is blown down and purged with the first
        one's simultaneous product (``coupled=True``) or with clean gas; then they swap. Both beds start with
        ``Q = 1`` (equilibrium with the feed at ``P_H``): the first to be fed at ``P_L`` with the feed's mole
        fraction in the gas (``c' = P_L/P_H``), the other at ``P_H`` (``c' = 1``).

        Returns
        -------
        end, mean : ndarray
            Product concentration ``c'`` at the end of the feed step and its mean over that step, per half cycle.
        """
        if self.equilibrium:
            raise ValueError("start_up is written for the finite-rate bed")
        n, dt, r, s = self.n, self.dt, self.r, self.s
        on = np.concatenate([np.full(n, 1.0 / r), np.ones(n)])
        off = np.ones(2 * n)
        end, mean, z = [], [], np.zeros(n)
        for _ in range(half_cycles):
            for j in range(self.mp):
                cin = math.exp(s * (j + 1) * dt) / r             # feed gas at P(t)
                on = self._adv(on, self.lu["press"][j], self.bvec["press"] * cin)
                off = self._adv(off, self.lu["blow"][j], z)
            out = np.zeros(self.mf)
            for j in range(self.mf):
                on = self._adv(on, self.lu["feed"], self.bvec["feed"])
                out[j] = self._face(on, "feed", 1)
                off = self._adv(off, self.lu["purge"], self.bvec["purge"] * (out[j] / r if self.coupled else 0.0))
            end.append(out[-1])
            mean.append(float(np.mean(out)))
            on, off = off, on
        return np.array(end), np.array(mean)

    # -- cyclic steady state -----------------------------------------------------------------------------------

    def css(self, tol_krylov=1e-12, tol_state=1e-10, record=False):
        """Cyclic steady state by GMRES on the periodic linear problem (one cycle per matrix-vector product).

        The cycle map is ``X -> A X + b``; the fixed point solves ``(I - A) X = b`` with ``b`` the cycle from a clean
        bed, ``A X`` the cycle with every inlet off.

        Returns
        -------
        X, phi : ndarray, float
            The state at the end of the purge and the product purity of the cycle that starts from it; with
            ``record`` also the information of :meth:`cycle`.
        """
        m = self.size
        b, _ = self.cycle(np.zeros(m), 1.0)
        op = LinearOperator((m, m), matvec=lambda X: X - self.cycle(np.ravel(X), 0.0)[0], dtype=float)
        X, info = gmres(op, b, rtol=tol_krylov, atol=0.0, restart=200, maxiter=2000)
        if info != 0:
            raise RuntimeError(f"GMRES did not converge (info {info})")
        out = self.cycle(X, 1.0, record=record)
        change = float(np.max(np.abs(out[0] - X)))
        if change > max(tol_state, 100.0 * tol_krylov):
            raise RuntimeError(f"state still changes by {change:.2e} over one cycle")
        return (X,) + tuple(out[1:])

    def css_substitution(self, tol=1e-11, cap=3000):
        """Cyclic steady state by repeating the cycle from a clean bed (successive substitution).

        Returns
        -------
        X, phi, cycles : ndarray, float, int
            The last state, its product purity and the number of cycles; raises when ``cap`` cycles are not enough.
        """
        X = np.zeros(self.size)
        for k in range(1, cap + 1):
            X1, phi = self.cycle(X, 1.0)
            if float(np.max(np.abs(X1 - X))) < tol:
                return X1, phi, k
            X = X1
        raise RuntimeError(f"no cyclic steady state in {cap} cycles")

    # -- drift of an interior patch ----------------------------------------------------------------------------

    def drift(self, c0=None):
        """Change over one cycle of the centroid of an interior patch, clean feed and purge, equilibrium bed (G11).

        Returns
        -------
        d, leak : float
            The centroid change in bed lengths (positive toward the product end) and the relative key-component
            mass that left through the ends (``1 - m_end / m_start``).
        """
        if not self.equilibrium:
            raise ValueError("the drift is defined for the equilibrium bed")
        c = patch(self.x_c) if c0 is None else c0
        X, _ = self.cycle(c, 0.0)
        return centroid(self.x_c, X) - centroid(self.x_c, c), 1.0 - float(np.sum(X) / np.sum(c))


def exact_drift_fn(P, n, **bed_kw):
    """Drift of the patch with the four steps advanced exactly in time (``expm_multiply`` of the constant operators).

    The space discretisation of :class:`Bed` (upwind, ``construct_grad``, Danckwerts) with no time error: the
    equilibrium bed has ``(1 + kap) dc/dt = -T c`` with ``T`` constant in each step. Steps 1 to 3 do not depend on
    the purge ratio and are advanced once.

    Parameters
    ----------
    P : dict
        The page's constants.
    n : int
        Number of cells.
    **bed_kw
        Defect and option arguments of :class:`Bed` (``Pe``, ``wdefect``, ``freeze_pressure``, ``closed_end``,
        ``dispersion_pressure``).

    Returns
    -------
    callable
        ``f(gamma) -> (d, leak)`` as :meth:`Bed.drift`.
    """
    bed = Bed(P, n, 4, 1.0, equilibrium=True, **bed_kw)
    c = patch(bed.x_c)
    beta = 1.0 / (1.0 + bed.kap)
    th, tp = P["thetaF"], P["pfrac"] * P["thetaF"]
    X = c
    for name, dur in (("press", tp), ("feed", th), ("blow", tp)):
        X = expm_multiply(-(dur * beta) * bed.T[name], X)

    def f(gamma):
        bed.set_gamma(gamma)
        Y = expm_multiply(-(th * beta) * bed.T["purge"], X)
        return centroid(bed.x_c, Y) - centroid(bed.x_c, c), 1.0 - float(np.sum(Y) / np.sum(c))
    return f
