"""A wall-cooled plug-flow methanol tube on Graaf's kinetics (page C2.4), solved with pymrm.

Model code of gallery page D3.3. Graaf's rate law is not here: every function takes the kinetics object of page C2.4
(``GraafKinetics``, with ``rates(f, T)``) and its stoichiometric matrix ``nu`` as arguments, so a break row or a
corner reaches the rates through a call argument.

Contents
--------
heats
    Reaction enthalpies of A, B and C from the van 't Hoff slopes of the two-term equilibrium correlation (E4).
CooledTube
    Steady pseudo-homogeneous plug-flow tube in ``tau = W/F0`` (kg_cat s per mol of feed): five species amounts
    per mol of feed and T on a uniform finite-volume grid, unit velocity, ``construct_convflux_upwind`` +
    ``construct_div``, the source averaged over the two faces of each cell (implicit trapezoidal rule, E8) or taken
    in the cell (implicit Euler, the order break row), ``pymrm.newton`` continued in the coolant temperature.
    The converged Jacobian gives ``dy_out/dT_c`` and ``dy_out/da`` by one sparse solve each (E13).
optimum
    The coolant (or isothermal) temperature of the largest outlet methanol fraction: the one root of the exact
    derivative on the coolant window (``pymrm.checks.find_roots``), E14.
CO2RouteKinetics
    The rate law of page C2.5 (methanol from CO2 only) in a form that accepts complex temperatures.
richardson
    Richardson extrapolation of two grid levels.

Units: T in K, p in bar, rates in mol/(s kg_cat), tau in kg_cat s/mol_feed, amounts n_j in mol per mol of feed,
a in W/(kg_cat K), C in J/(K mol_feed), heats in J/mol. Field order of a state ``u[..., k]``: CO, CO2, H2, CH3OH,
H2O (the species order of page C2.4), then T. No plotting, no data loading.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csc_array, eye_array, kron
from scipy.sparse.linalg import splu
from pymrm import (NewtonBreakdown, NumJac, compute_boundary_values, construct_convflux_upwind,
                   construct_div, newton)
from pymrm.checks import find_roots

__all__ = ["heats", "CO2RouteKinetics", "CooledTube", "optimum", "richardson", "TubeFailure", "pmap"]

_JOBS = []

M_INDEX = 3            # CH3OH in the species order of page C2.4
T_INDEX = 5            # temperature field of the state


class TubeFailure(RuntimeError):
    """A tube solve that did not converge after continuation in 0.5 K steps."""


def heats(eq, r_gas, ln10=np.log(10.0)):
    """Reaction enthalpies (J/mol) of A, B and C from ``log10 K = a/T + b`` (E4).

    ``d ln K/d(1/T) = ln10 a = -dH/R``: dH_A from Kp1 = Kp3/Kp2, dH_B from Kp2, dH_C from Kp3, so
    ``dH_C = dH_A + dH_B`` exactly. ``ln10`` is an argument so that a break row can read the log10 slope as ln.

    Parameters
    ----------
    eq : dict
        ``{"Kp3": (a, b), "Kp2": (a, b)}`` (page C2.4's ``EQUIL_VBF``).
    r_gas : float
        Gas constant, J/(mol K).
    ln10 : float
        ln 10 (the factor from log10 to ln).

    Returns
    -------
    numpy.ndarray
        ``[dH_A, dH_B, dH_C]``.
    """
    a3, a2 = eq["Kp3"][0], eq["Kp2"][0]
    return np.array([-r_gas * ln10 * (a3 - a2), -r_gas * ln10 * a2, -r_gas * ln10 * a3])


class CO2RouteKinetics:
    """Eq. 3 of Vanden Bussche and Froment (1996, J. Catal. 161) as page C2.5 uses it, for complex ``f`` and ``T``.

    Methanol forms from CO2 only (reaction C) and CO enters through the reverse water gas shift (reaction B). The
    ``Kinetics`` class of page C2.5 casts T to a real number, which removes the complex step in T; the formula is the
    same.

    Parameters
    ----------
    par : dict
        ``A_<key>`` and ``B_<key>`` of ``kappa = A exp(B/(R T))`` (page C2.5's ``table2``).
    equilibrium : callable
        ``T -> (Kp1, Kp2, Kp3)``, pressures in bar (page C2.4's ``equilibrium_constants``, the same correlation).
    r_gas : float
        Gas constant of the exponentials, J/(mol K).
    """

    def __init__(self, par, equilibrium, r_gas):
        self.par, self.equilibrium, self.r_gas = dict(par), equilibrium, float(r_gas)

    def rates(self, f, T):
        """``(r_C, r_B)`` in mol/(s kg_cat), shape ``(..., 2)``, from pressures ``f (..., 5)`` in bar."""
        k = {q: self.par["A_" + q] * np.exp(self.par["B_" + q] / (self.r_gas * T))
             for q in ("sqrtKH2", "KH2O", "Kw", "k5", "k1")}
        _, kp2, kp3 = self.equilibrium(T)
        co, co2, h2, m, w = np.moveaxis(np.asarray(f), -1, 0)
        den = 1.0 + k["Kw"] * w / h2 + k["sqrtKH2"] * np.sqrt(h2) + k["KH2O"] * w
        r_c = k["k5"] * (co2 * h2 - w * m / (kp3 * h2 ** 2)) / den ** 3
        r_b = k["k1"] * (co2 - w * co / (kp2 * h2)) / den
        return np.stack([r_c, r_b], axis=-1)


class CooledTube:
    """Steady wall-cooled plug-flow tube, pseudo-homogeneous, isobaric, ideal gas (E7, E8).

    ``dn/dtau = nu r(f, T)``, ``C dT/dtau = (-dH) . r - a (T - T_c)``, ``f = p n/(sum n + n_I)``, with
    ``n(0) = y_feed`` and ``T(0) = T_c`` (or a fixed ``T_in``). ``isothermal=True`` drops the energy balance, so
    ``T = T_c`` everywhere. First-order upwind with unit velocity stores in cell ``i`` the value at its downstream
    face, so the profile on the faces is ``[inlet, cells]``; the source averaged over the two faces of a cell makes
    the scheme the implicit trapezoidal rule (order 2), the source in the cell implicit Euler (order 1).

    Parameters
    ----------
    kin : object
        Kinetics with ``rates(f, T) -> (..., reactions)`` for fugacities ``f (..., 5)`` in bar (page C2.4's
        ``GraafKinetics``). It must accept complex ``f`` and ``T``: the sensitivities are taken by complex step.
        The number of reactions is free (the last axis of the rates, the columns of ``nu`` and ``dH`` agree).
    nu : numpy.ndarray
        Stoichiometric matrix (5, number of reactions), rows CO, CO2, H2, CH3OH, H2O.
    y_feed : array_like
        Feed mole fractions of the five reacting species (mol per mol of feed, inert excluded).
    y_inert : float
        Inert per mol of feed.
    p : float
        Pressure, bar.
    dH : array_like
        Reaction enthalpies of the reactions, J/mol.
    C : float
        Heat-capacity flow per mol of feed, J/(K mol_feed).
    a : float
        Cooling coefficient ``4 U/(d_t rho_b)``, W/(kg_cat K).
    tau_L : float
        Tube length in ``tau``, kg_cat s/mol_feed.
    n : int
        Number of cells.
    T_c : float
        Coolant temperature (and inlet temperature unless ``T_in`` is given), K.
    T_in : float, optional
        Fixed inlet temperature, K; ``None`` makes the inlet follow ``T_c``.
    isothermal : bool
        No energy balance; ``T = T_c``.
    scheme : str
        ``"trapezoid"`` (source averaged over the faces) or ``"cell"`` (source in the cell).
    jac : str
        Jacobian of the source in the Newton iteration: ``"numjac"`` (``pymrm.NumJac`` forward differences) or
        ``"complex"`` (blocks by complex step). The sensitivities always use the complex-step blocks, exact to
        round-off: a forward-difference Jacobian moves ``dy_out/dT_c`` in its fifth digit.
    """

    LOWER = np.array([0.0, 0.0, 1e-12, 0.0, 0.0, 1.0])

    # codehealth: allow params -- one operating point of the tube and its grid
    def __init__(self, kin, nu, y_feed, y_inert, p, dH, C, a, tau_L, n, T_c, T_in=None, isothermal=False,
                 scheme="trapezoid", jac="numjac"):
        self.kin, self.nu = kin, np.asarray(nu, float)
        self.y_feed, self.n_I = np.asarray(y_feed, float), float(y_inert)
        self.p, self.dH, self.C, self.a = float(p), np.asarray(dH, float), float(C), float(a)
        self.isothermal, self.scheme, self.jac = bool(isothermal), scheme, jac
        self.T_in_fixed = None if T_in is None else float(T_in)
        self.shape = (int(n), 6)
        self.x_f = np.linspace(0.0, float(tau_L), self.shape[0] + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        self._build_operators()
        self.scale = np.append(np.maximum(self.y_feed, 0.01), 500.0)
        self.states, self.tangents = {}, {}
        self.T_c = float(T_c)
        self._set_inlet()
        self.u = np.tile(self.u_in, (self.shape[0], 1))
        self.n_solves = 0

    def _build_operators(self):
        n = self.shape[0]
        # tau = 0, outward normal -tau: u = u_in            -> a = 0, b = 1, d = 1 x u_in (shapes_d)
        # tau = tau_L: first-order convective outlet         -> {"outflow": True}
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        conv, conv_in, _ = construct_convflux_upwind(self.shape, self.x_f, self.x_c, bc, v=1.0, axis=0,
                                                     shapes_d=((1, 6), None))
        # v = 1: tau is the space time, d(u)/dtau = source. nu = 0: Cartesian axis.
        div = construct_div(self.shape, self.x_f, nu=0, axis=0)
        self.jac_const = div @ conv
        self.g_inlet = div @ conv_in
        self.numjac = NumJac(self.shape)            # pointwise source: last axis in full
        # CSC pattern of the source Jacobian: column (cell b, field k) holds rows of cell b, and for the
        # trapezoid also the rows of cell b + 1 (the face average).
        rows_b = (6 * np.arange(n)[:, None, None] + np.arange(6)[None, None, :]) * np.ones((1, 6, 1), int)
        if self.scheme == "trapezoid":
            idx, ptr = [], [0]
            for b in range(n):
                r = np.arange(6 * b, min(6 * b + 12, 6 * n))
                for _ in range(6):
                    idx.append(r)
                    ptr.append(ptr[-1] + r.size)
            self._pattern = (np.concatenate(idx), np.array(ptr))
        else:
            self._pattern = (rows_b.reshape(-1), np.arange(0, 36 * n + 1, 6))

    def _set_inlet(self):
        T_in = self.T_c if self.T_in_fixed is None else self.T_in_fixed
        self.u_in = np.append(self.y_feed, T_in)
        self.g_const = (self.g_inlet @ self.u_in).reshape((-1, 1))

    # ---- source ---------------------------------------------------------------------------------------

    def source(self, u):
        """Pointwise ``(dn/dtau, dT/dtau)`` of a state ``u[..., 6]`` (real or complex)."""
        n, T = u[..., :5], u[..., 5]
        f = self.p * n / (n.sum(axis=-1, keepdims=True) + self.n_I)
        r = self.kin.rates(f, T)
        dn = r @ self.nu.T
        if self.isothermal:
            dT = np.zeros_like(T)
        else:
            dT = (r @ (-self.dH) - self.a * (T - self.T_c)) / self.C
        return np.concatenate([dn, dT[..., None]], axis=-1)

    def source_jacobian(self, u, h=1e-30):
        """Blocks ``dS/du (..., 6, 6)`` by complex step (exact to round-off)."""
        u = np.asarray(u, float)
        J = np.empty(u.shape + (6,))
        for k in range(6):
            uc = u.astype(complex)
            uc[..., k] += 1j * h
            J[..., k] = self.source(uc).imag / h
        return J

    def _assemble(self, J):
        """CSC matrix of the (averaged) source Jacobian from blocks ``J (n, 6, 6)``."""
        n = self.shape[0]
        cols = np.transpose(J, (0, 2, 1))                  # (cell, column field, row field)
        if self.scheme == "trapezoid":
            half = 0.5 * cols
            data = np.concatenate([half, half], axis=-1)   # rows of cell b, then of cell b + 1
            data = np.concatenate([data[:-1].reshape(-1), half[-1].reshape(-1)])
        else:
            data = cols.reshape(-1)
        idx, ptr = self._pattern
        return csc_array((data, idx, ptr), shape=(6 * n, 6 * n))

    def residual(self, u, jac=None):
        """Steady residual (convection minus source) and its Jacobian (``jac`` as the constructor's)."""
        u = np.asarray(u, float).reshape(self.shape)
        if (jac or self.jac) == "numjac":
            S, jac_s = self.numjac(self.source, u)
            if self.scheme == "trapezoid":
                S_in = self.source(self.u_in)
                S = 0.5 * (S + np.vstack([S_in[None, :], S[:-1]]))
                n = self.shape[0]
                shift = kron(eye_array(n, k=-1, format="csc"), eye_array(6, format="csc"), format="csc")   # one cell down
                jac_s = 0.5 * (jac_s + shift @ jac_s)
            g = self.g_const + self.jac_const @ u.reshape((-1, 1)) - S.reshape((-1, 1))
            return g, self.jac_const - jac_s
        S = self.source(u)
        if self.scheme == "trapezoid":
            S = 0.5 * (S + np.vstack([self.source(self.u_in)[None, :], S[:-1]]))
        g = self.g_const + self.jac_const @ u.reshape((-1, 1)) - S.reshape((-1, 1))
        return g, self.jac_const - self._assemble(self.source_jacobian(u))

    # ---- solving ----------------------------------------------------------------------------------------

    def _newton(self, u0, tol):
        try:
            res = newton(self.residual, np.asarray(u0, float).reshape(self.shape), tol=tol, maxfev=40,
                         scale=self.scale, stagnation=True, bounds=(self.LOWER, None))
        except NewtonBreakdown:
            return None
        self.n_solves += 1
        return res.x.reshape(self.shape) if res.success else None

    def _set_Tc(self, T_c):
        self.T_c = float(T_c)
        self._set_inlet()

    def solve_at(self, T_c, tol=1e-12, max_step=5.0):
        """Converge at coolant temperature ``T_c``, continued from the nearest converged state.

        The first solve of a tube starts cold (the inlet state in every cell) at the lowest temperature asked
        for; later ones continue from the nearest stored state in steps of at most ``max_step`` K. A failed
        step is retried in 0.5 K steps; a failure there raises ``TubeFailure`` (no temperature is skipped).
        """
        T_c = float(T_c)
        if T_c in self.states:
            self._set_Tc(T_c)
            self.u = self.states[T_c]
            return self
        if not self.states:
            self._set_Tc(T_c)
            u = self._newton(np.tile(self.u_in, (self.shape[0], 1)), tol)
            if u is None:
                raise TubeFailure(f"cold start failed at T_c {T_c:.4f} K")
            self.states[T_c], self.u = u, u
            return self
        T0 = min(self.states, key=lambda t: abs(t - T_c))
        u = self.states[T0]
        m = int(np.ceil(abs(T_c - T0) / max_step - 1e-12))
        for i, T in enumerate(np.linspace(T0, T_c, m + 1)[1:]):
            self._set_Tc(T)
            # predictor: the tangent du/dT_c of the start state when it is known (first step only)
            guess = (np.maximum(u + self.tangents[T0] * (T - T0), self.LOWER)
                     if i == 0 and T0 in self.tangents else u)
            u_new = self._newton(guess, tol)
            if u_new is None and guess is not u:
                u_new = self._newton(u, tol)
            if u_new is None:
                u_new = self._fine_steps(u, T - (T_c - T0) / m, T, tol)
            u = u_new
        self._set_Tc(T_c)
        self.states[T_c], self.u = u, u
        return self

    def continue_cooling(self, values, tol=1e-12):
        """Continue the current state through the cooling coefficients ``values`` (W/(kg_cat K)) at the present
        coolant temperature; a failed step is retried in ten equal sub-steps, then ``TubeFailure`` is raised.
        Stored states are cleared (they belong to the old ``a``)."""
        for a in values:
            u = self._step_a(a, tol)
            if u is None:
                a0, u = self.a, self.u
                for a_s in np.linspace(a0, a, 11)[1:]:
                    u = self._step_a(a_s, tol)
                    if u is None:
                        raise TubeFailure(f"newton failed at a {a_s:g} W/(kg K)")
                    self.u = u
            self.u = u
        self.states, self.tangents = {self.T_c: self.u}, {}
        return self

    def _step_a(self, a, tol):
        a_old = self.a
        self.a = float(a)
        u = self._newton(self.u, tol)
        if u is None:
            self.a = a_old
        return u

    def _fine_steps(self, u, T_from, T_to, tol):
        m = int(np.ceil(abs(T_to - T_from) / 0.5 - 1e-12))
        for T in np.linspace(T_from, T_to, m + 1)[1:]:
            self._set_Tc(T)
            u_new = self._newton(u, tol)
            if u_new is None:
                raise TubeFailure(f"newton failed at T_c {T:.4f} K in 0.5 K steps")
            u = u_new
        return u

    # ---- results ----------------------------------------------------------------------------------------

    @property
    def faces(self):
        """The state on the faces ``x_f``: the inlet, then the cells (downstream faces)."""
        return np.vstack([self.u_in, self.u])

    def outlet(self):
        """Outlet face state by ``compute_boundary_values`` under the outlet bc."""
        bc = ({"a": 0.0, "b": 1.0, "d": self.u_in[None, :]}, {"outflow": True})
        return compute_boundary_values(self.u, self.x_f, self.x_c, bc)[2].ravel()

    def y_methanol(self, state):
        """Methanol mole fraction of a state (inert included)."""
        state = np.asarray(state)
        return state[..., M_INDEX] / (state[..., :5].sum(axis=-1) + self.n_I)

    def y_out(self):
        return float(self.y_methanol(self.outlet()))

    def sensitivity(self, name, jac="complex"):
        """Outlet ``dy/dphi`` for ``phi`` = ``"T_c"`` or ``"a"`` and the face sensitivities ``du_f/dphi``.

        ``J du/dphi = -dg/dphi`` on the Jacobian at the converged state (E13): one sparse LU solve. ``jac``
        selects the source Jacobian (``"complex"``, exact to round-off, or ``"numjac"``).
        """
        g, jac = self.residual(self.u, jac=jac)
        n = self.shape[0]
        dS = np.zeros(self.shape)          # explicit d(source)/dphi at the cell states
        dS_in = np.zeros(6)                # ... and at the inlet state
        du_in = np.zeros(6)
        if name == "a":
            if not self.isothermal:
                dS[:, 5] = -(self.u[:, 5] - self.T_c) / self.C
                dS_in[5] = -(self.u_in[5] - self.T_c) / self.C
        elif name == "T_c":
            if not self.isothermal:
                dS[:, 5] = self.a / self.C
                dS_in[5] = self.a / self.C
            if self.T_in_fixed is None:
                du_in[5] = 1.0
                dS_in = dS_in + self.source_jacobian(self.u_in) @ du_in    # exact at the inlet in both
        else:
            raise ValueError(f"unknown parameter {name!r}")
        if self.scheme == "trapezoid":
            dS = 0.5 * (dS + np.vstack([dS_in[None, :], dS[:-1]]))
        dg = -dS.reshape((-1, 1)) + self.g_inlet @ du_in.reshape((-1, 1))
        du = splu(jac).solve(-dg).reshape((n, 6))
        out = du[-1]                        # outflow outlet: the face value is the last cell's
        st = self.outlet()
        N = st[:5].sum() + self.n_I
        dy = (out[M_INDEX] * N - st[M_INDEX] * out[:5].sum()) / N ** 2
        if name == "T_c":
            self.tangents[self.T_c] = du
        return float(dy), np.vstack([du_in, du])

    def hot_spot(self):
        """Hot spot ``(tau*, T*)`` from the parabola through the three faces around the largest face
        temperature. Raises when the largest face temperature is at either end of the tube."""
        T = self.faces[:, 5]
        k = int(np.argmax(T))
        if k == 0 or k == T.size - 1:
            raise RuntimeError(f"hot spot at a tube end (face {k} of {T.size})")
        a, b, c = T[k - 1], T[k], T[k + 1]
        den, d = a - 2.0 * b + c, a - c
        x = 0.5 * d / den
        return self.x_f[k] + x * (self.x_f[1] - self.x_f[0]), b - 0.25 * d * x

    def invariants(self, dH_energy=None):
        """C, H, O invariants on the faces (E12) and the adiabatic energy invariant
        ``C T - (-dH_A)(n_M - n_M0) - (-dH_B)(n_W - n_W0)`` with ``dH_energy`` (default the tube's heats)."""
        f = self.faces
        dH = self.dH if dH_energy is None else np.asarray(dH_energy)
        Cc = f[:, 0] + f[:, 1] + f[:, 3]
        H = 2 * f[:, 2] + 4 * f[:, 3] + 2 * f[:, 4]
        O = f[:, 0] + 2 * f[:, 1] + f[:, 3] + f[:, 4]
        E = self.C * f[:, 5] + dH[0] * (f[:, 3] - f[0, 3]) + dH[1] * (f[:, 4] - f[0, 4])
        return {"C": Cc, "H": H, "O": O, "energy": E}


def optimum(tube, lo=460.0, hi=580.0, n_scan=25, xtol=1e-10, jac="complex"):
    """Coolant temperature of the largest outlet methanol fraction: the one root of ``dy_out/dT_c`` on
    ``[lo, hi]`` (``find_roots``; raises unless exactly one root) (E14).

    Returns
    -------
    dict
        ``T`` (the root), ``y`` (outlet methanol fraction there), ``dy_da`` (outlet sensitivity to the cooling
        coefficient there) and ``scan`` (the scan points and derivatives).
    """
    scan = {}

    def dy(T):
        d = tube.solve_at(T).sensitivity("T_c", jac=jac)[0]
        scan[float(T)] = d
        return d

    res = find_roots(dy, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(f"optimum on [{lo}, {hi}] K: {len(res['roots'])} roots, {len(res['failed'])} "
                           f"failed points ({res['message']})")
    T = res["roots"][0]
    tube.solve_at(T)
    out = {"T": T, "y": tube.y_out(), "scan": scan}
    if not tube.isothermal:
        out["dy_da"] = tube.sensitivity("a", jac=jac)[0]
    return out


def richardson(coarse, fine, order=2.0, ratio=2.0):
    """Richardson extrapolation of two levels ``fine + (fine - coarse)/(ratio**order - 1)``."""
    return fine + (fine - coarse) / (ratio ** order - 1.0)


def _run_job(i):
    return _JOBS[i]()


def pmap(thunks, processes=None):
    """Run zero-argument callables, in forked worker processes on Linux when several cores exist (results in
    order, identical to a serial run: every job is independent and deterministic), otherwise serially."""
    import multiprocessing as mp
    import os
    import sys
    n = min(len(thunks), processes or (os.cpu_count() or 1), 12)
    if n < 2 or not sys.platform.startswith("linux") or "fork" not in mp.get_all_start_methods():
        return [t() for t in thunks]
    _JOBS[:] = list(thunks)
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_run_job, range(len(thunks)), chunksize=1)
    finally:
        _JOBS.clear()
