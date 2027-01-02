"""The exact porous pellet of Sohn (1978) by pymrm, two ways, and the nonporous shell check.

Model code of gallery page B3.4. The law of additive reaction times [37] is
tested against the exact conversion of a spherical pellet with first-order gas
kinetics and Erofeev solid kinetics [24]-[36] (Sh* = inf, constant D_e).

Contents
--------
Pellet (route P1)
    The exposure BVP D1 (Problem 4.2 of Froment, De Wilde and Bischoff 2011), ``lap(z) = 2 F s^2 W(z)``,
    ``z'(0) = 0``, ``z(1) = t``, on a stretched grid by ``construct_grad`` and
    ``construct_div`` and solved by ``newton``. X is read twice: the volume sum
    of W and the face flux ``F z'(1) / (2 F s^2)``.
gap_extreme_P1, crossing_P1
    The law's gap ``X_law - X_exact`` over time (metric M1), its extreme and
    its zero, on one grid.
March (route P2)
    Sohn's own time march [24]-[25], written in z (D6): ``dz/dt = Z psi``
    and ``lap(psi) = 2 F s^2 Z W'(z) psi``, ``psi(1) = Y``, one ``newton`` per
    Crank-Nicolson step on the (z, psi) state of a ``BlockLayout``.
law_history, ramp_P2
    The law [42] integrated in time, and the R5 metrics of a march.
shell_dtdX
    The nonporous shrinking core [2]-[7] by the ``Shell`` of page B3.1.

Every function takes the defects of the page's break table as arguments whose
default is the correct model: ``modulus_factor`` (1; 0.5 drops the 2 of [24]),
``length_scale`` ("half": V_p/A_p in [28]; "radius" uses F_p V_p/A_p),
``law_shape`` (None; 1 puts the slab p_1 in [37]), ``reaction_shift`` (0; 1
evaluates W at the outer neighbour), ``flux_read`` ("face"; "cell"), ``theta``
(0.5), ``Y_twice`` (False).
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.sparse import diags_array
from scipy.sparse.linalg import spsolve

from pymrm import (BlockLayout, compute_boundary_values, construct_coefficient_matrix, construct_div,
                   construct_grad, newton)
from pymrm.checks import find_roots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # closed_form.py sits next to this file
from closed_form import W, X_law, dW, df_kin, dg_F, dp_F, g_F, p_F, t_law, unknown_kinetics

__all__ = ["stretched_faces", "Pellet", "gap_extreme_P1", "crossing_P1", "March", "law_history",
           "ramp_P2", "shell_dtdX", "departure_P1", "departure_core"]


def d2W(z, kin):
    """Second derivative of W for the Erofeev kinetics ("n1", "n3"); any other name raises ValueError."""
    z = np.asarray(z, float)
    if kin == "n1":
        return -np.exp(-z)
    if kin == "n3":
        return (6.0 * z - 9.0 * z**4) * np.exp(-z**3)
    raise unknown_kinetics(kin)


def stretched_faces(n, beta=4.0):
    """Faces ``eta = 1 - sinh(beta (1 - xi)) / sinh(beta)`` on uniform xi: cells crowd at the surface."""
    xi = np.linspace(0.0, 1.0, n + 1)
    return 1.0 - np.sinh(beta * (1.0 - xi)) / np.sinh(beta)


def _s_eff(s, F, length_scale):
    """The modulus the model sees: [28] with V_p/A_p, or the defect F_p V_p/A_p (s times F)."""
    return s * (F if length_scale == "radius" else 1.0)


class Pellet:
    """Route P1: the exposure BVP D1 at any time, by pymrm finite volume.

    Parameters
    ----------
    n : int
        Cells (stretched grid).
    s : float
        Sohn's modulus sigma-hat_N, [28].
    kin : {"n1", "n3", "grain"}
        Local kinetics f: Erofeev n = 1, 3 [36], or the grain law g_3 ([16]).
    F : int
        Pellet shape factor F_p (3 sphere, 2 long cylinder, 1 slab).
    modulus_factor, length_scale, reaction_shift, flux_read
        Defects of the break table (module docstring).
    """

    def __init__(self, n, s, kin, F=3, modulus_factor=1.0, length_scale="half", reaction_shift=0,
                 flux_read="face"):
        self.n, self.kin, self.F = n, kin, F
        self.s = _s_eff(s, F, length_scale)
        self.c = 2.0 * F * self.s**2 * modulus_factor
        self.shift, self.flux_read = reaction_shift, flux_read
        self.x_f = stretched_faces(n)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        # bc: a dz/dn + b z = d, n the OUTWARD normal.
        #   eta = 0: symmetry, dz/deta = 0 ([29] integrated in time)
        #   eta = 1: z = t (psi = 1 [30] integrated), d = 1 multiplies the external value t (P5)
        self.bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
        grad, _, grad_bc = construct_grad((n, 1), self.x_f, self.x_c, self.bc, shapes_d=(None, (1, 1)))
        div = construct_div((n, 1), self.x_f, nu=F - 1)     # nu = F - 1: 2 sphere, 0 slab
        self.lap = div @ grad
        self.lap_bc = (div @ grad_bc).toarray().ravel()      # times the surface exposure t
        self.vol = self.x_f[1:] ** F - self.x_f[:-1] ** F    # exact volume fractions, sum 1
        self._t, self._z = None, None

    def _source(self, z):
        zs = np.append(z[1:], z[-1]) if self.shift else z
        return self.c * W(zs, self.kin), self.c * dW(zs, self.kin)

    def residual(self, z, t):
        """``-lap(z) + 2 F s^2 W(z)`` and its Jacobian."""
        z = np.asarray(z).ravel()
        src, dsrc = self._source(z)
        g = -(self.lap @ z) - self.lap_bc * t + src
        if self.shift:      # defect: W at the outer neighbour; the last cell reads itself
            d0 = np.r_[np.zeros(self.n - 1), dsrc[-1]]
            jac = -self.lap + diags_array([d0, dsrc[:-1]], offsets=[0, 1], format="csc")
        else:
            jac = -self.lap + diags_array(dsrc, format="csc")
        return g, jac

    def _newton(self, t, guess):
        res = newton(self.residual, guess, args=(t,), tol=1e-11, maxfev=60,
                     scale=np.maximum(np.abs(guess), 1e-300), bounds=(-1e-3 * t, None), stagnation=True)
        return np.asarray(res.x).ravel() if res.success else None

    def solve(self, t, _depth=0):
        """Exposure profile at time t, warm started from the last solve. On a failed
        newton the step is halved in ln t (from t/10 on the first solve);
        a failure after twelve halvings raises."""
        first = self._z is None
        z = self._newton(t, np.full(self.n, t) if first else self._z * (t / self._t))
        if z is None:
            if _depth >= 12:
                raise RuntimeError(f"newton failed at t = {t:g}")
            self.solve(0.1 * t if first else math.sqrt(self._t * t), _depth + 1)
            return self.solve(t, _depth + 1)
        self._t, self._z = t, z
        return z

    def X_vol(self, z):
        """Conversion [32] as the volume sum of W over the cells."""
        return float(self.vol @ W(z, self.kin))

    def X_flux(self, z, t):
        """Conversion from the surface flux, ``F z'(1) / c`` (face gradient, P8)."""
        if self.flux_read == "cell":     # defect: gradient between the last two cells
            g1 = (z[-1] - z[-2]) / (self.x_c[-1] - self.x_c[-2])
        else:
            bc = (self.bc[0], {"a": 0.0, "b": 1.0, "d": t})
            g1 = float(np.ravel(compute_boundary_values(z.reshape(-1, 1), self.x_f, self.x_c, bc)[3])[0])
        return self.F * g1 / self.c

    def X(self, t):
        """Conversion at time t (volume read)."""
        return self.X_vol(self.solve(t))

    def initial_rate(self):
        """``dX/dt`` at t = 0: the linearised BVP ``lap(psi) = c W'(0) psi``, ``psi(1) = 1``."""
        a = float(dW(0.0, self.kin))
        psi = spsolve(-self.lap + diags_array(np.full(self.n, self.c * a), format="csc"), self.lap_bc)
        return float(self.vol @ (a * psi))


def _law(kin, s, F, length_scale, law_shape):
    s_l = _s_eff(s, F, length_scale)
    return lambda t: float(X_law(t, kin, s_l, F, law_shape))


def gap_extreme_P1(kin, s, n, sign=1, n_scan=40, t_lo=1e-3, law_shape=None, **defects):
    """Signed extreme of ``X_law - X_exact`` over t in (0, inf) on one grid of route P1.

    A log scan from ``t_lo`` to the law's time of X = 1 - 1e-6 (beyond it both are
    within 1e-6 of 1), refined by a bounded maximisation in ln t between the
    neighbours of the scan's best point. Returns ``(gap, t)``.
    """
    F = defects.get("F", 3)
    pel = Pellet(n, s, kin, **defects)
    law = _law(kin, s, F, defects.get("length_scale", "half"), law_shape)
    t_hi = float(t_law(1.0 - 1e-6, kin, _s_eff(s, F, defects.get("length_scale", "half")), F))
    ts = np.geomspace(t_lo, t_hi, n_scan)
    h = np.array([sign * (law(t) - pel.X(t)) for t in ts])
    i = int(np.argmax(h))                  # scan of the whole window, refined below
    if i in (0, n_scan - 1):
        raise RuntimeError(f"gap extreme at the end of the scan ({kin}, s = {s})")
    pel.solve(ts[i])
    r = minimize_scalar(lambda lt: -sign * (law(math.exp(lt)) - pel.X(math.exp(lt))),
                        bounds=(math.log(ts[i - 1]), math.log(ts[i + 1])), method="bounded",
                        options={"xatol": 1e-9})
    t = math.exp(r.x)
    return law(t) - pel.X(t), t


def crossing_P1(kin, s, n, lo=0.2, hi=5.0, law_shape=None, **defects):
    """The one time where the law and the exact conversion cross (find_roots, raises unless one).

    ``F`` among the keywords sets the shape of the pellet and of the law.
    """
    pel = Pellet(n, s, kin, **defects)
    law = _law(kin, s, defects.get("F", 3), defects.get("length_scale", "half"), law_shape)
    out = find_roots(lambda t: law(t) - pel.X(t), lo, hi, n_scan=24, xtol=1e-13)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"{len(out['roots'])} crossings ({kin}, s = {s}): {out['message']}")
    return out["roots"][0]


def departure_P1(kin, s, which, n, n_scan=48, **defects):
    """R4: largest ``|X_exact - asymptote|`` over time on one grid of route P1.

    ``which = "kin"``: the kinetic asymptote [33], ``X = W(t)``; ``"diff"``: the
    diffusion asymptote [35], ``s^2 p_F(X) = t``. Log scan from t = 1e-4 to the
    law's time of X = 1 - 1e-6, refined by a bounded maximisation. ``F`` among the
    keywords sets the shape of the pellet and of the asymptote.
    """
    from closed_form import X_diff
    F = defects.get("F", 3)
    pel = Pellet(n, s, kin, **defects)

    def dev(t):
        ref = float(W(t, kin)) if which == "kin" else X_diff(t, s, F)
        return abs(pel.X(t) - ref)

    ts = np.geomspace(1e-4, float(t_law(1.0 - 1e-6, kin, s, F)), n_scan)
    d = np.array([dev(t) for t in ts])
    i = int(np.argmax(d))                  # scan of the whole window, refined below
    if i in (0, n_scan - 1):
        raise RuntimeError("departure maximum at the end of the scan")
    pel.solve(ts[i])
    r = minimize_scalar(lambda lt: -dev(math.exp(lt)), bounds=(math.log(ts[i - 1]), math.log(ts[i + 1])),
                        method="bounded", options={"xatol": 1e-9})
    return dev(math.exp(r.x))


def departure_core(s, which, modulus_factor=1.0):
    """R4 for the nonporous shrinking core, whose exact X(t) is [2] (Sh* = inf, sphere).

    ``modulus_factor`` scales sigma_s^2 in [2] (the break table's defect).
    """
    from closed_form import X_diff
    s2 = s**2 * modulus_factor

    def dev(x):
        t = float(g_F(x, 3) + s2 * p_F(x, 3))
        ref = float(W(t, "grain")) if which == "kin" else X_diff(t, s)
        return abs(x - ref)

    xs = np.linspace(1e-6, 1.0 - 1e-9, 64)
    d = np.array([dev(x) for x in xs])
    i = int(np.argmax(d))                  # scan of the whole window, refined below
    if i in (0, len(xs) - 1):
        raise RuntimeError("departure maximum at the end of the scan")
    r = minimize_scalar(lambda x: -dev(x), bounds=(xs[i - 1], xs[i + 1]), method="bounded",
                        options={"xatol": 1e-11})
    return dev(r.x)


class March:
    """Route P2: Sohn's march [24]-[25] in the exposure z, Crank-Nicolson in time.

    State ``(n, 2)``: z and psi on each cell (``BlockLayout``, fields last).
    Per step: ``z - z_old - dt [theta Z psi + (1 - theta) Z_old psi_old] = 0`` and
    ``-lap(psi) + 2 F s^2 Z W'(z) psi = 0`` with ``psi(1) = Y``.

    Parameters
    ----------
    n : int
        Cells (stretched grid as P1).
    s : float
        Initial modulus sigma-hat_Ni.
    kin : {"n1", "n3"}
    Z, Y : callable
        ``k/k_i`` and ``C_Ab/C_Abi`` as functions of t*_Ni ([40]-[41]).
    theta : float
        0.5 is Crank-Nicolson; 0.55 is a defect (order 1).
    Y_twice : bool
        Defect: Y also multiplies the kinetics.
    """

    def __init__(self, n, s, kin, Z=lambda t: 1.0, Y=lambda t: 1.0, theta=0.5, F=3, modulus_factor=1.0,
                 length_scale="half", Y_twice=False):
        self.n, self.kin, self.Z, self.Y, self.theta, self.Y_twice = n, kin, Z, Y, theta, Y_twice
        self.c = 2.0 * F * _s_eff(s, F, length_scale) ** 2 * modulus_factor
        x_f = stretched_faces(n)
        x_c = 0.5 * (x_f[:-1] + x_f[1:])
        # bc for psi: centre symmetry dpsi/deta = 0 [29]; surface psi = Y [30], d = 1 times Y (P5)
        bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
        grad, _, grad_bc = construct_grad((n, 1), x_f, x_c, bc, shapes_d=(None, (1, 1)))
        div = construct_div((n, 1), x_f, nu=F - 1)            # nu = 2: sphere
        self.lap = div @ grad
        self.lap_bc = (div @ grad_bc).toarray().ravel()
        self.vol = x_f[1:] ** F - x_f[:-1] ** F
        self.layout = BlockLayout({"z": (n, 1), "psi": (n, 1)}, axis=-1)
        self.lin = self.layout.place(-self.lap, "psi", "psi")
        self.t = 0.0
        self.z = np.zeros(n)
        self.psi = self._psi_at(self.z, 0.0)
        self.hist_t, self.hist_X = [0.0], [0.0]

    def _psi_at(self, z, t):
        a = self.c * self.Z(t) * dW(z, self.kin)
        return spsolve(-self.lap + diags_array(a, format="csc"), self.lap_bc * self.Y(t))

    def residual(self, v):
        v = np.asarray(v).reshape(self.n, 2)
        z, psi = v[:, 0], v[:, 1]
        th, dt, Zn = self.theta, self.dt, self.Z(self.t_new)
        yk = self.Y(self.t_new) if self.Y_twice else 1.0
        src = np.stack([z - dt * th * Zn * yk * psi - self.z_rhs,
                        self.c * Zn * dW(z, self.kin) * psi], axis=-1)
        dsrc = np.empty((self.n, 2, 2))
        dsrc[:, 0, 0], dsrc[:, 0, 1] = 1.0, -dt * th * Zn * yk
        dsrc[:, 1, 0], dsrc[:, 1, 1] = self.c * Zn * d2W(z, self.kin) * psi, self.c * Zn * dW(z, self.kin)
        jac_src = construct_coefficient_matrix(dsrc, shape=((self.n, 2, 1), (self.n, 1, 2)))
        g = (self.lin @ v.reshape(-1, 1)).reshape(self.n, 2) + src
        g[:, 1] -= self.lap_bc * self.Y(self.t_new)
        return g.reshape(-1, 1), self.lin + jac_src

    def step(self, dt):
        """One Crank-Nicolson step; raises if newton fails."""
        self.dt, self.t_new = dt, self.t + dt
        yk = self.Y(self.t) if self.Y_twice else 1.0
        self.z_rhs = self.z + dt * (1.0 - self.theta) * self.Z(self.t) * yk * self.psi
        v0 = np.column_stack([self.z + dt * self.Z(self.t) * yk * self.psi, self.psi])
        res = newton(self.residual, v0, tol=1e-12, maxfev=40, scale=np.maximum(np.abs(v0), 1e-12),
                     stagnation=True)
        if not res.success:
            raise RuntimeError(f"newton failed at t = {self.t_new:g}: {res.message}")
        v = np.asarray(res.x).reshape(self.n, 2)
        self.z, self.psi, self.t = v[:, 0].copy(), v[:, 1].copy(), self.t_new
        self.hist_t.append(self.t)
        self.hist_X.append(float(self.vol @ W(self.z, self.kin)))

    def run(self, dt, t_end=None, x_stop=None, t_min=0.0):
        """March with step dt to ``t_end`` (step count rounded) or until X >= ``x_stop`` and t >= ``t_min``."""
        if t_end is not None:
            for _ in range(int(round(t_end / dt))):
                self.step(dt)
        else:
            while self.hist_X[-1] < x_stop or self.t < t_min + 2 * dt:
                self.step(dt)
        return np.array(self.hist_t), np.array(self.hist_X)


def law_history(kin, s, Z=lambda t: 1.0, Y=lambda t: 1.0, t_end=1.0, x_stop=None, F=3, length_scale="half",
                law_shape=None):
    """The law [42] (Sh* = inf) integrated in time (DOP853, dense output); status checked.

    Returns the ``solve_ivp`` result; ``res.sol(t)[0]`` and ``res.y[0]`` are the conversion
    (``res.y_events`` holds u = f(X) where f'(0) is infinite). Where ``f'(0)`` is infinite
    (Erofeev n > 1) the rate at X = 0 is zero and X = 0 solves [42] for all time, so there the law is
    integrated in ``u = f(X)``: ``du/dt = Y / (1/Z + s^2 p_F'(X) W'(u))``, ``X = W(u)``.
    """
    s_l = _s_eff(s, F, length_scale)
    sh = law_shape or F
    in_u = float(dW(0.0, kin)) == 0.0      # W'(0) = 1/f'(0)

    def rhs_u(t, y):
        X = min(float(W(y[0], kin)), 1.0 - 1e-14)
        return [Y(t) / (1.0 / Z(t) + s_l**2 * float(dp_F(X, sh)) * float(dW(y[0], kin)))]

    def rhs(t, y):
        X = min(y[0], 1.0 - 1e-14)
        return [Y(t) / (float(df_kin(X, kin)) / Z(t) + s_l**2 * float(dp_F(X, sh)))]

    ev = None
    if x_stop is not None:
        def ev(t, y):
            return (float(W(y[0], kin)) if in_u else y[0]) - x_stop
        ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs_u if in_u else rhs, (0.0, t_end), [0.0], method="DOP853", rtol=1e-12, atol=1e-15, dense_output=True,
                    events=ev)
    if sol.status not in (0, 1):
        raise RuntimeError(f"law integration failed: {sol.message}")
    if in_u:
        u_of_t = sol.sol
        sol.y, sol.sol = W(sol.y, kin), lambda t: W(u_of_t(t), kin)
    return sol


def ramp_P2(case_Z, s, n, dt, kin="n1", x_stop=0.9995, t_sigma3=None, theta=0.5, law_shape=None, strict_roots=True,
             **defects):
    """R5 metrics of one march: the signed largest gap over (0, t_0.999], its time, t_0.999,
    and the law's relative time error at X = 0.9 and 0.3 (``relt90``, ``relt30``).

    Step values are joined by a cubic spline; t_0.999 and t_0.9 are its roots (find_roots) and the
    extreme a bounded maximisation refined from the step values in the window. ``F`` among the
    keywords sets the shape of the pellet and of the law.
    """
    m = March(n, s, kin, Z=case_Z, theta=theta, **defects)
    t, X = m.run(dt, x_stop=x_stop, t_min=t_sigma3 or 0.0)
    law = law_history(kin, s, Z=case_Z, t_end=t[-1], F=defects.get("F", 3),
                      length_scale=defects.get("length_scale", "half"), law_shape=law_shape)
    Xs = CubicSpline(t, X)
    gap = CubicSpline(t, law.sol(t)[0] - X)
    roots = find_roots(lambda x: Xs(x) - 0.999, 0.5 * t[-1], t[-1], n_scan=64, xtol=1e-14)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} roots of X = 0.999")
    t999 = roots[0]
    inside = t <= t999
    g = gap(t[inside])
    i = int(np.argmax(np.abs(g)))          # step values over the window, refined below
    sg = np.sign(g[i])
    lo, hi = t[max(i - 1, 1)], t[min(i + 1, int(inside.sum()) - 1)]
    r = minimize_scalar(lambda x: -sg * float(gap(x)), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-13})
    out = dict(gap=float(gap(r.x)), t_gap=float(r.x), t999=float(t999), hist=(t, X, law.sol(t)[0]))
    for level, key in ((0.9, "relt90"), (0.3, "relt30")):
        tl = [find_roots(lambda x: f(x) - level, t[1], t[-1], n_scan=64, xtol=1e-14)["roots"]
              for f in (Xs, lambda x: law.sol(x)[0])]
        if [len(r_) for r_ in tl] != [1, 1]:
            if strict_roots:
                raise RuntimeError(f"no single root of X = {level:g}")
            out[key] = float("nan")       # a break row whose march never reaches the level records nothing
            continue
        out[key] = float(tl[1][0] / tl[0][0] - 1.0)
    if t_sigma3 is not None:
        out["X_sigma3"] = float(Xs(t_sigma3))
    return out


def shell_dtdX(Shell, X, F, s_s=1.0, Sh=10.0, n=400, half_in_sigma_s=True, read="face"):
    """R1: dt*_s/dX of the nonporous shrinking core by B3.1's pymrm ``Shell``, and by [2].

    Dimensionless pellet: ``R = F_p V_p/A_p = 1``, ``k = 1`` (surface constant),
    ``C_Ab = 1``, ``D_e = k (V_p/A_p) / (2 sigma_s^2)`` from [6], ``k_m = Sh* D_e / R``
    from [7]. The core at ``r_c = (1 - X)^(1/F)`` receives ``r_c^(F-1) D_e dC/dr``, so
    ``dt*/dX = k C_Ab / (F r_c^(F-1) D_e dC/dr)`` by [5].

    Parameters
    ----------
    half_in_sigma_s : bool
        False builds the shell with D_e from [6] without its 1/2 (a defect).
    read : {"face", "cell"}
        Core gradient from ``compute_boundary_values`` (Shell.faces) or the first two cells.

    Returns
    -------
    shell, law : float
    """
    D = 1.0 / ((2.0 if half_in_sigma_s else 1.0) * F * s_s**2)   # [6] solved for D_e; V_p/A_p = 1/F
    rc = (1.0 - X) ** (1.0 / F)
    sh = Shell(rc, 1.0, D, 1.0, Sh * D, n, C1=1.0, nu=F - 1)
    C = sh.solve()
    if read == "face":
        dCdr = sh.faces(C)[1]
    else:
        dCdr = (C[1] - C[0]) / (sh.x_c[1] - sh.x_c[0])
    shell = 1.0 / (F * rc ** (F - 1) * D * dCdr)
    s2 = s_s**2
    law = float(dg_F(X, F) + s2 * (dp_F(X, F) + 2.0 / Sh))
    return shell, law
