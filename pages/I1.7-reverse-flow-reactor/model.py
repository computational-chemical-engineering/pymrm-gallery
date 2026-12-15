"""Matros and Bunimovich (1996): the reverse-flow bed by pymrm, in the relaxed limit and switched.

Coordinates: ``tau = l/u`` (s, residence time) on ``[0, tauc]`` and ``s = t/gamma`` (s, the thermal scale).
The model is the review's pseudohomogeneous bed with a quasi-steady gas phase (eqs 1, 3 to 5, 7)::

    T_s = lam T_tautau - kappa T_tau + dTad w(x, T),     kappa x_tau = w(x, T),     w = k(T)(1 - x) - k_(T) x,

``kappa = +1`` forward, ``-1`` backward. Unknowns of one time step: ``T`` in the ``n`` cell centres and the conversion
``X`` on the ``n + 1`` faces (box scheme: the cell rate is ``w`` at the cell temperature and the mean of the two face
conversions, and the cell source of the heat equation is the increment ``(X[i+1] - X[i])/h``, so the cell sources
telescope and the cycle balance (eq. 6) closes to round-off). The rate enters through ``NumJac`` on an ``(n, 2)``
array ``[T, xbar]``; the operators ``construct_grad``, ``construct_div``, ``interp_cntr_to_stagg`` and the boundary
values ``compute_boundary_values`` are assembled once per grid. Time is backward Euler.

``Relaxed`` is the cycle average of the switched bed (eqs 17 to 21, corrected) discretised on the same grid.
``SwitchedBed`` marches a half-cycle forward and reflects (the review's rule, p. 14); the cyclic steady state is the
fixed point of that map, found by Newton shooting with the step Jacobians.

No plotting and no data loading. Defect arguments (``bc_average``, ``half_reaction``, ``convection``, ``end_bc``,
``x_scheme``, ``outlet_face``, ``dt_defect``, ``h_defect``) exist for the page's break table; each acts everywhere
the quantity enters.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, construct_grad, interp_cntr_to_stagg,
                   newton)
from pymrm.checks import find_roots

__all__ = ["StepFailed", "Relaxed", "SwitchedBed", "profile_max", "relaxed_states", "scurve", "fold_point"]


class StepFailed(RuntimeError):
    """A Newton solve did not converge (carries the pymrm result)."""

    def __init__(self, msg, result=None):
        super().__init__(msg)
        self.result = result


def _vec(x):
    """Dense 1-D copy of a sparse or dense column."""
    return np.asarray(x.todense() if sp.issparse(x) else x, dtype=float).ravel()


def _grid(tauc, n):
    xf = np.linspace(0.0, tauc, n + 1)
    return xf, 0.5 * (xf[1:] + xf[:-1])


def rate(T, x, p, fac=1.0):
    """Reaction rate ``w = k(T)(1 - x) - k_(T) x`` in 1/s (``fac`` multiplies it)."""
    with np.errstate(over="ignore", under="ignore"):
        k = p["k0"] * np.exp(-p["E"] / (p["R"] * T))
        km = p["k0m"] * np.exp(-p["Em"] / (p["R"] * T)) if p["k0m"] else 0.0
    return fac * (k * (1.0 - x) - km * x)


def _rate_u(p, fac):
    """Pointwise rate on an ``(n, 2)`` array ``[T, xbar]``, returned as ``(n, 2)`` ``[w, 0]`` (the layout NumJac needs)."""

    def f(u):
        out = np.zeros_like(u)
        out[:, 0] = rate(u[:, 0], u[:, 1], p, fac)
        return out

    return f


def _face_value_ops(n, xf, xc, bc):
    """Central face values ``Tf = Pf T + pbc``: ``interp_cntr_to_stagg`` inside, ``compute_boundary_values`` at the ends."""
    I = np.eye(n)
    Pf = interp_cntr_to_stagg(I, xf, xc)
    z = compute_boundary_values(np.zeros((n, 1)), xf, xc, bc)
    bv = compute_boundary_values(I, xf, xc, bc)
    Pf[0, :] = bv[0][0] - z[0][0, 0]
    Pf[-1, :] = bv[2][0] - z[2][0, 0]
    pbc = np.zeros(n + 1)
    pbc[0], pbc[-1] = z[0][0, 0], z[2][0, 0]
    return sp.csc_array(Pf), pbc


def _box_ops(n, h, x_scheme, downstream_left=False):
    """``Dx`` (cell increment over h) and ``Av`` (cell value of x from the two face values), both ``(n, n + 1)``."""
    Dx = sp.diags_array([np.full(n, -1.0 / h), np.full(n, 1.0 / h)], offsets=[0, 1], shape=(n, n + 1), format="csc")
    if x_scheme == "box":
        Av = sp.diags_array([np.full(n, 0.5), np.full(n, 0.5)], offsets=[0, 1], shape=(n, n + 1), format="csc")
    else:   # "upwind_cell": the cell rate uses the downstream face value (first order)
        Av = sp.diags_array([np.ones(n)], offsets=[0 if downstream_left else 1], shape=(n, n + 1), format="csc")
    return Dx, Av


def profile_max(xc, T):
    """Maximum of a cell-centred profile: the single maximum of the cubic spline, a root of its derivative.

    Raises unless the derivative has exactly one sign change from plus to minus on ``[xc[0], xc[-1]]``.
    Returns ``(x_peak, T_peak)``.
    """
    cs = CubicSpline(xc, T)
    d = cs.derivative()
    res = find_roots(lambda x: float(d(x)), float(xc[0]), float(xc[-1]), n_scan=256)
    peaks = [r for r in res["roots"] if float(d.derivative()(r)) < 0.0]
    if len(peaks) != 1:
        raise RuntimeError(f"profile_max: {len(peaks)} maxima, roots {res['roots']}")
    return peaks[0], float(cs(peaks[0]))


class Relaxed:
    """The relaxed (cycle averaged) bed: ``T``, ``x_f`` (forward) and ``x_b`` (backward) on one grid.

    Parameters
    ----------
    p : dict
        Parameters (see ``closed_form``); ``p['k0m'] = 0`` is the irreversible case.
    n : int
        Cells.
    bc_average : bool
        ``False`` is the defect of a Robin coefficient 1 instead of 1/2 at both ends.
    half_reaction : bool
        ``False`` is the defect of dropping the 1/2 of eq. 17 (source ``dTad (w_f + w_b)``).
    x_scheme : str
        ``"box"`` or ``"upwind_cell"`` (first order).
    h_defect : float
        Order-1/2 defect: the rate is multiplied by ``1 + h_defect sqrt(h)``.
    """

    def __init__(self, p, n, *, bc_average=True, half_reaction=True, x_scheme="box", h_defect=0.0, tol=1e-10):
        self.p, self.n, self.tol = p, n, tol
        self.bc_average, self.half_reaction, self.x_scheme, self.h_defect = bc_average, half_reaction, x_scheme, h_defect
        self.numjac = NumJac((n, 2))

    # -- operators for a given bed length ------------------------------------------------------------------------
    def ops(self, tauc):
        """Operators on ``[0, tauc]``: conduction ``C T + c`` (``= div(-lam grad T)``), ``Dx``, ``Av`` for both x."""
        p, n = self.p, self.n
        xf, xc = _grid(abs(tauc), n)    # a line search may pass through zero: the grid then mirrors
        b = 1.0 if not self.bc_average else 0.5
        # both ends: lam dT/dn + b (T - Tinp) = 0 with the outward normal (left -tau, right +tau); the physical
        # equation is lam T'(0) = (T - Tinp)/2 and lam T'(tauc) = -(T - Tinp)/2 (eq. 8 averaged, G8)
        end = {"a": p["lam"], "b": b, "d": b * p["Tinp"]}
        G, g = construct_grad((n, 1), xf, xc, (end, dict(end)))
        div = construct_div((n, 1), xf, nu=0)           # nu = 0: Cartesian
        C = div @ (-p["lam"] * G)
        c = _vec(div @ (-p["lam"] * g))
        h = abs(tauc) / n
        Dxf, Avf = _box_ops(n, h, self.x_scheme)
        Dxb, Avb = _box_ops(n, h, self.x_scheme, downstream_left=True)
        return C, c, Dxf, Avf, Dxb, Avb, xc

    def residual(self, z, tauc, extra=None):
        """Residual and Jacobian of the relaxed system. ``z = [T (n); X_f (n+1); X_b (n+1)]``."""
        p, n = self.p, self.n
        C, c, Dxf, Avf, Dxb, Avb, _ = self.ops(tauc)
        T, Xf, Xb = z[:n], z[n:2 * n + 1], z[2 * n + 1:3 * n + 2]
        fac = 1.0 + self.h_defect * np.sqrt(abs(tauc) / n)
        rate_u = _rate_u(p, fac)
        half = 0.5 if self.half_reaction else 1.0
        wf, Jf = self.numjac(rate_u, np.column_stack([T, Avf @ Xf]))
        wb, Jb = self.numjac(rate_u, np.column_stack([T, Avb @ Xb]))
        wf, wb = wf[:, 0], wb[:, 0]
        dfT, dfx = Jf.diagonal(0)[0::2], Jf.diagonal(1)[0::2]
        dbT, dbx = Jb.diagonal(0)[0::2], Jb.diagonal(1)[0::2]
        src = p["dTad"] * half * (Dxf @ Xf - Dxb @ Xb)      # cell sources: dTad/2 (w_f + w_b) with w_b = -dX_b
        gT = C @ T + c - src
        gf = np.r_[Xf[0], Dxf @ Xf - wf]                     # x_f(0) = 0, then x_f' = w
        gb = np.r_[-(Dxb @ Xb) - wb, Xb[-1]]                 # -x_b' = w, then x_b(tauc) = 0
        g = np.r_[gT, gf, gb]
        e0 = sp.csc_array(np.eye(1, n + 1, 0))
        en = sp.csc_array(np.eye(1, n + 1, n))
        zT = sp.csc_array((1, n))
        J_TT = C
        J_Tf = -p["dTad"] * half * Dxf
        J_Tb = p["dTad"] * half * Dxb
        J_fT = sp.vstack([zT, -sp.diags_array(dfT, format="csc")], format="csc")
        J_ff = sp.vstack([e0, Dxf - sp.diags_array(dfx, format="csc") @ Avf], format="csc")
        J_bT = sp.vstack([-sp.diags_array(dbT, format="csc"), zT], format="csc")
        J_bb = sp.vstack([-Dxb - sp.diags_array(dbx, format="csc") @ Avb, en], format="csc")
        J = sp.block_array([[J_TT, J_Tf, J_Tb], [J_fT, J_ff, None], [J_bT, None, J_bb]], format="csc")
        return g, J

    def initial(self, T_init, tauc=None):
        """Initial ``z`` from a temperature profile: the x equations marched explicitly in each direction."""
        p, n = self.p, self.n
        tauc = p["tauc"] if tauc is None else tauc
        T = np.asarray(T_init, float)
        h = tauc / n
        Xf, Xb = np.zeros(n + 1), np.zeros(n + 1)
        for i in range(n):
            Xf[i + 1] = Xf[i] + h * rate(T[i], Xf[i], p)
        for i in range(n - 1, -1, -1):
            Xb[i] = Xb[i + 1] + h * rate(T[i], Xb[i + 1], p)
        return np.r_[T, Xf, Xb]

    def solve(self, T_init=None, z0=None, tauc=None):
        """Solve at ``tauc``; returns ``(T, Xf, Xb, xc)``. Raises ``StepFailed`` unless Newton converged."""
        tauc = self.p["tauc"] if tauc is None else tauc
        z0 = self.initial(T_init, tauc) if z0 is None else z0
        with np.errstate(all="ignore"):      # line-search trial points may overflow the exponential
            r = newton(lambda z: self.residual(z, tauc), z0, tol=self.tol, maxfev=100)
        if not r.success:
            raise StepFailed(f"relaxed solve at tauc = {tauc:g}: status {r.status}, {r.message}", r)
        n = self.n
        self.z, self.nit = r.x, r.nit
        xc = _grid(tauc, n)[1]
        return r.x[:n], r.x[n:2 * n + 1], r.x[2 * n + 1:], xc


def relaxed_states(p, n, T_inits, **kw):
    """Relaxed states from several constant-temperature initial profiles: ``[(Tmax, x_out, T, Xf, Xb, xc), ...]``."""
    out = []
    for T0 in T_inits:
        rel = Relaxed(p, n, **kw)
        T, Xf, Xb, xc = rel.solve(np.full(n, T0))
        out.append((profile_max(xc, T)[1], Xf[-1], T, Xf, Xb, xc))
    return out


def scurve(p, n, xouts, T_init_value, start=None, return_states=False, **kw):
    """Bed space time ``tauc(x_out)`` of the relaxed irreversible branch, by a bordered system.

    The unknowns are the relaxed state and ``tauc``; the extra equation fixes ``x_f(tauc) = x_out``. Returns
    ``(tauc, Tmax)`` arrays, one entry per ``x_out`` in the given order, each solve warm-started from the converged state before it
    (``start = (z, tauc)`` replaces the first start; ``return_states`` adds the list of ``(z, tauc)``).
    """
    rel = Relaxed(p, n, **kw)
    N = 3 * n + 2
    tauc0 = p["tauc"]
    if start is None:
        rel.solve(np.full(n, T_init_value), tauc=tauc0)      # the relaxed state at the page's bed length starts the branch
        z, tc = rel.z.copy(), tauc0
    else:
        z, tc = start
    tcs, tms, states = [], [], []
    for xo in xouts:
        def f(u, xo=xo):
            zz, t = u[:N], u[N]
            g, J = rel.residual(zz, t)
            e = zz[2 * n] - xo                       # x_f at the outlet end of the bed
            eps = 1e-7 * max(abs(t), 1e-3)
            g2, _ = rel.residual(zz, t + eps)
            col = (g2 - g) / eps                     # d residual / d tauc, forward difference
            row = sp.csc_array(np.eye(1, N, 2 * n))
            JJ = sp.block_array([[J, sp.csc_array(col.reshape(-1, 1))], [row, None]], format="csc")
            return np.r_[g, e], JJ

        with np.errstate(all="ignore"):
            r = newton(f, np.r_[z, tc], tol=rel.tol, maxfev=100)
        if not r.success:
            raise StepFailed(f"scurve at x_out = {xo:g}: {r.message}", r)
        z, tc = r.x[:N], abs(r.x[N])
        tcs.append(tc)
        tms.append(profile_max(_grid(tc, n)[1], z[:n])[1])
        states.append((z.copy(), tc))
    return (np.array(tcs), np.array(tms), states) if return_states else (np.array(tcs), np.array(tms))


def fold_point(p, n, x_lo, x_hi, T_init_value, **kw):
    """The extinction fold ``min tauc(x_out)`` on ``[x_lo, x_hi]``: a bounded minimisation refined from a scan.

    The scan follows the branch from ``x_hi`` down (each solve warm-started from the last), so it passes the fold onto
    the middle branch. Returns ``(tauc_min, x_out_at_min, Tmax_at_min)``.
    """
    from scipy.optimize import minimize_scalar

    xs = np.linspace(x_hi, x_lo, 17)
    tcs, _, states = scurve(p, n, xs, T_init_value, return_states=True, **kw)
    i = int(np.argmin(tcs))
    if i in (0, len(xs) - 1):
        raise RuntimeError("fold_point: the minimum of the scan is on the end of the window")
    hi, lo = xs[i - 1], xs[i + 1]
    tm = {}

    def g(x):
        t, m = scurve(p, n, [x], T_init_value, start=states[i - 1], **kw)   # from the scan point above
        tm[float(x)] = m[-1]
        return t[-1]

    r = minimize_scalar(g, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    return float(r.fun), float(r.x), float(tm[float(r.x)])


class SwitchedBed:
    """The switched bed: a forward half-cycle by backward Euler, the review's reflection rule, the cycle by shooting.

    Parameters
    ----------
    p : dict
        Parameters; ``p['k0m'] = 0`` is the irreversible case.
    n : int
        Cells.
    convection : str
        ``"central"`` (``interp_cntr_to_stagg``) or ``"upwind"`` (``construct_convflux_upwind``).
    end_bc : str
        ``"alternating"`` (Danckwerts inlet, zero-gradient outlet, as the review) or ``"averaged"`` (the averaged
        condition of the relaxed model at both ends at all times).
    x_scheme : str
        ``"box"`` or ``"upwind_cell"``.
    outlet_face : str
        ``"face"`` reads the outlet temperature from ``compute_boundary_values``; ``"cell"`` from the last cell.
    dt_defect, h_defect : float
        Order-1/2 defects: the rate is multiplied by ``1 + dt_defect sqrt(dt) + h_defect sqrt(h)``.
    """

    def __init__(self, p, n, *, convection="central", end_bc="alternating", x_scheme="box", outlet_face="face",
                 dt_defect=0.0, h_defect=0.0, tol=1e-11):
        self.p, self.n, self.tol = p, n, tol
        self.dt_defect, self.h_defect = dt_defect, h_defect
        self.numjac = NumJac((n, 2))
        xf, xc = _grid(p["tauc"], n)
        self.xf, self.xc, self.h = xf, xc, p["tauc"] / n
        lam = p["lam"]
        if end_bc == "alternating":
            # left, outward normal -tau: Danckwerts lam T' = T - Tinp  ->  lam dT/dn + T = Tinp
            # right, outward normal +tau: zero gradient  ->  dT/dn = 0
            bc = ({"a": lam, "b": 1.0, "d": p["Tinp"]}, {"a": 1.0, "b": 0.0, "d": 0.0})
        else:
            end = {"a": lam, "b": 0.5, "d": 0.5 * p["Tinp"]}   # lam dT/dn + (T - Tinp)/2 = 0 at both ends
            bc = (end, dict(end))
        G, g = construct_grad((n, 1), xf, xc, bc)
        div = construct_div((n, 1), xf, nu=0)               # nu = 0: Cartesian
        if convection == "central":
            Pf, pb = _face_value_ops(n, xf, xc, bc)
            conv, convb = Pf, pb
        else:
            bcu = (bc[0], {"outflow": True})
            conv, convb = construct_convflux_upwind((n, 1), xf, xc, bcu, v=1.0, axis=0)
            convb = _vec(convb)
        self.A = div @ (conv - lam * G)
        self.b = _vec(div @ (convb - lam * _vec(g)))
        Pf, pb = _face_value_ops(n, xf, xc, bc)
        self.row_left, self.off_left = _vec(Pf[[0], :]), pb[0]          # inlet face value of T
        if outlet_face == "face":
            self.row_out, self.off_out = _vec(Pf[[-1], :]), pb[-1]      # outlet face value of T (zero gradient)
        else:
            self.row_out, self.off_out = np.eye(n)[-1], 0.0
        self.row_right, self.off_right = _vec(Pf[[-1], :]), pb[-1]
        self.Dx, self.Av = _box_ops(n, self.h, x_scheme)
        self._build_pattern()

    def _build_pattern(self):
        """Fixed sparsity pattern of the step Jacobian with the positions of its three kinds of entries.

        ``J = [[I + dt A, -dt dTad Dx], [-diag(dw/dT), e0 / (Dx - diag(dw/dx) Av)]]`` in the ordering ``[T; X]``. Only
        ``dw/dT`` and ``dw/dx`` change inside a step and only ``dt`` between steps, so the data array is
        ``const + dt dtpart + dynamic`` on one pattern (a plain ``block_array`` costs about ten times as much).
        """
        n, h, dTad = self.n, self.h, self.p["dTad"]
        i = np.arange(n)
        Ac = self.A.tocoo()
        Avc = self.Av.tocoo()
        const = [(i, i, np.ones(n)), (np.array([n]), np.array([n]), np.ones(1)),
                 (n + 1 + i, n + i, np.full(n, -1.0 / h)), (n + 1 + i, n + i + 1, np.full(n, 1.0 / h))]
        dtpart = [(Ac.row, Ac.col, Ac.data), (i, n + i, np.full(n, dTad / h)), (i, n + i + 1, np.full(n, -dTad / h))]
        dyn_T = (n + 1 + i, i)
        dyn_x = (n + Avc.row + 1, n + Avc.col, Avc.row)
        N = 2 * n + 1
        ones = lambda M: sp.csc_array(abs(M))
        pat = sp.block_array([[ones(self.A) + sp.eye_array(n, format="csc"), ones(self.Dx)],
                              [sp.vstack([sp.csc_array((1, n)), sp.eye_array(n, format="csc")], format="csc"),
                               sp.vstack([sp.csc_array(np.eye(1, n + 1, 0)), ones(self.Dx) + ones(self.Av)], format="csc")]], format="csc")
        pat.sort_indices()
        self._indices, self._indptr = pat.indices.copy(), pat.indptr.copy()
        key = np.repeat(np.arange(N), np.diff(pat.indptr)) * N + pat.indices

        def pos(r, c):
            return np.searchsorted(key, np.asarray(c) * N + np.asarray(r))

        self._d_const = np.zeros(pat.nnz)
        self._d_dt = np.zeros(pat.nnz)
        for r, c, v in const:
            np.add.at(self._d_const, pos(r, c), v)
        for r, c, v in dtpart:
            np.add.at(self._d_dt, pos(r, c), v)
        self._pos_T = pos(*dyn_T)
        self._pos_x = pos(dyn_x[0], dyn_x[1])
        self._row_x = dyn_x[2]
        self._av_data = Avc.data
        self._N = N
        # banded copy for the sensitivity solves: interleave T_i, X_i (new index 2i, 2i + 1; X_n last)
        old_c = np.repeat(np.arange(N), np.diff(pat.indptr))
        old_r = pat.indices

        def new(k):
            return np.where(k < n, 2 * k, np.where(k < 2 * n, 2 * (k - n) + 1, 2 * n))

        nr, nc = new(old_r), new(old_c)
        self._l, self._u = int(np.max(nr - nc)), int(np.max(nc - nr))
        self._band_r, self._band_c = self._u + nr - nc, nc

    # -- one backward Euler step ----------------------------------------------------------------------------------
    def _res(self, z, Told, dt):
        n, p = self.n, self.p
        T, X = z[:n], z[n:]
        fac = 1.0 + self.dt_defect * np.sqrt(dt) + self.h_defect * np.sqrt(self.h)
        w, Jw = self.numjac(_rate_u(p, fac), np.column_stack([T, self.Av @ X]))
        w = w[:, 0]
        dT, dx = Jw.diagonal(0)[0::2], Jw.diagonal(1)[0::2]
        dX = self.Dx @ X
        gT = (T - Told) + dt * (self.A @ T + self.b - p["dTad"] * dX)
        gX = np.r_[X[0], dX - w]
        data = self._d_const + dt * self._d_dt
        data[self._pos_T] += -dT
        np.add.at(data, self._pos_x, -dx[self._row_x] * self._av_data)
        J = sp.csc_array((data, self._indices, self._indptr), shape=(self._N, self._N))
        return np.r_[gT, gX], J

    def step(self, Told, dt, z0):
        """One implicit Euler step from ``Told``; ``z0 = [T; X]`` the initial guess. Returns the new ``z``."""
        with np.errstate(all="ignore"):
            r = newton(lambda z: self._res(z, Told, dt), z0, tol=self.tol, maxfev=60)
        if not r.success:
            raise StepFailed(f"step dt = {dt:g}: status {r.status}, {r.message}", r)
        return r.x

    def march(self, T0, H, N, sens=False):
        """Forward half-cycle of length ``H`` (s) in ``N`` steps from the profile ``T0``.

        Returns a dict with ``T_end``, the step-mean outlet temperature ``Tout`` (``compute_boundary_values`` face,
        values at the new time level), the step-mean outlet conversion ``xout``, the step means of the inlet face
        and outlet face temperatures, and, with ``sens``, ``Z = dT_end/dT0`` (the product of the step Jacobians).
        """
        n = self.n
        dt = H / N
        T = np.asarray(T0, float).copy()
        X = np.zeros(n + 1)
        z = np.r_[T, X]
        Z = np.eye(n) if sens else None
        sT = sX = sL = sR = 0.0
        for _ in range(N):
            z = self.step(T, dt, z)
            T, X = z[:n], z[n:]
            if sens:
                _, J = self._res(z, T, dt)
                ab = np.zeros((self._l + self._u + 1, 2 * n + 1))
                ab[self._band_r, self._band_c] = J.data
                rhs = np.zeros((2 * n + 1, n))
                rhs[0:2 * n:2] = Z                   # dz/dT_old: the T rows of J^{-1}, T columns
                Z = solve_banded((self._l, self._u), ab, rhs)[0:2 * n:2]
            sT += self.row_out @ T + self.off_out
            sX += X[-1]
            sL += self.row_left @ T + self.off_left
            sR += self.row_right @ T + self.off_right
        out = dict(T_end=T.copy(), Tout=sT / N, xout=sX / N, Tleft=sL / N, Tright=sR / N, X_end=X.copy())
        if sens:
            out["Z"] = Z
        return out

    # -- cycle ----------------------------------------------------------------------------------------------------
    def phi(self, T0, H, N, sens=False):
        """The reflection map: forward half-cycle then the mirror image ``T(tau) -> T(tauc - tau)`` (p. 14)."""
        m = self.march(T0, H, N, sens)
        m["T_new"] = m["T_end"][::-1].copy()
        if sens:
            m["dPhi"] = m["Z"][::-1, :]
        return m

    def css(self, H, T_init, N=None, tol=1e-9, maxfev=30):
        """Cyclic steady state: the fixed point of the reflection map by Newton shooting.

        Returns a dict: ``T0`` (profile at the reversal), the half-cycle record at the fixed point, the dominant
        Floquet multiplier ``mu`` of the map, the shooting iterations ``nit`` and the residual norm.
        """
        n = self.n
        N = 2 * n if N is None else N

        def f(T0):
            m = self.phi(T0, H, N, sens=True)
            return m["T_new"] - T0, m["dPhi"] - np.eye(n)

        with np.errstate(all="ignore"):
            r = newton(f, np.asarray(T_init, float), tol=tol, maxfev=maxfev)
        if not r.success:
            raise StepFailed(f"shooting at H = {H:g}: status {r.status}, {r.message}", r)
        m = self.phi(r.x, H, N, sens=True)
        ev = np.linalg.eigvals(m["dPhi"])
        mu = ev[np.argmax(np.abs(ev))]
        m.update(T0=r.x, nit=r.nit, mu=complex(mu), residual=float(np.max(np.abs(m["T_new"] - r.x))), N=N, H=H)
        return m

    def substitute(self, H, T_init, N=None, tol=1e-8, cap=3000):
        """Plain substitution ``T <- Phi(T)`` until the change is at most ``tol`` K; returns ``(T, count, last change)``."""
        n = self.n
        N = 2 * n if N is None else N
        T = np.asarray(T_init, float).copy()
        for k in range(1, cap + 1):
            Tn = self.phi(T, H, N)["T_new"]
            d = float(np.max(np.abs(Tn - T)))
            T = Tn
            if d <= tol:
                return T, k, d
        return T, cap, d
