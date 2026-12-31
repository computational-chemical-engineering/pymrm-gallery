"""Mehta, Sams and Luss (1981): the transient bed after a feed-temperature step, by pymrm.

Finite-volume models of the bed (eqs 2 and 3, first order, adiabatic, eta = 1) in the
paper's groups, each one ``newton`` solve per implicit Euler step,
every step checked.

``FrontFrame`` writes the bed in the frame of the temperature front, ``s = z - t`` on
``[0, z_r]``: the temperature has no transport there (dY/dt = beta X f(Y)), the
concentration moves at ``v_c - 1`` relative to it, and its inflow at ``s = 0`` is the
concentration of the new steady state at the front, ``x_n(t)``. Three ODEs on the front
(the paper's eqs 50 to 53 in lab time: x_n and y_n of the new steady state at z = t,
and y_- just ahead of the front) are unknowns of the same Newton system; ``x_n`` enters
the concentration's upwind flux as an external boundary value (``shapes_d``), so the
operators are assembled once. The bed exit at lab time ``t`` sits at ``s = z_r - t``;
the part ``s > z_r - t`` is the bed continued past its exit, which nothing upstream
sees (all characteristics run downstream).

``LabFrame`` is the same physics on a fixed grid in ``z`` with upwind convection of
both fields, inlet ``x = 1``, ``y = theta``: the temperature jump is a contact
discontinuity there, and the numerical diffusion of upwind with an implicit Euler step smears it.

``DispersedBed`` is the bed on a fixed grid in ``z`` with axial heat dispersion added to
eq 3. With ``dt = h`` the temperature is moved exactly one cell per step, which has no
numerical diffusion, so the only smearing is the dispersion term. It holds no front
equations.

No plotting and no data loading.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import block_array, csc_array, diags_array

from pymrm import (NumJac, construct_coefficient_matrix, construct_convflux_upwind,
                   construct_div, construct_grad, newton)


class StepFailed(RuntimeError):
    """A time step whose Newton solve did not converge; ``result`` holds it."""

    def __init__(self, message, result=None):
        super().__init__(message)
        self.result = result


@dataclass
class March:
    """What :meth:`FrontFrame.march` and :meth:`LabFrame.march` return.

    Attributes
    ----------
    t : numpy.ndarray
        Step times, starting at 0.
    front : numpy.ndarray
        ``(n_t, 3)``: x_n, y_n, y_- at every step (front frame), else empty.
    exit : numpy.ndarray
        Exit temperature at every step (front frame: interpolated at ``s = z_r - t``;
        lab frame: the last cell).
    obs : dict
        ``{t_obs: state}`` at the requested observation times.
    nit : numpy.ndarray
        Newton iterations of every step.
    y_cell0 : numpy.ndarray
        Temperature of the first cell (next to the front) at every step.
    """

    t: np.ndarray
    front: np.ndarray
    exit: np.ndarray
    obs: dict
    nit: np.ndarray
    y_cell0: np.ndarray = None


def _source(gamma, beta):
    def source(u):
        X, Y = u[..., 0], u[..., 1]
        r = X * np.exp(gamma * (1.0 - 1.0 / Y))
        return np.stack([-r, beta * r], axis=-1)
    return source


class FrontFrame:
    """The bed in the frame of the temperature front, ``s = z - t``.

    Parameters
    ----------
    case : characteristics.Case
        gamma, beta, theta, v_c, z_r.
    x0, y0 : callable
        Initial steady state ``x_i(z)``, ``y_i(z)`` (vectorised).
    n_s : int
        Cells on ``[0, z_r]`` (uniform).
    tol : float
        ``newton`` step tolerance.
    inflow : {"x_n", "x_i"}
        Concentration fed to the front and to ``s = 0``: the new steady state (correct,
        x is continuous across OE) or the initial one at ``z = t`` (a break row).
    cy : float
        Coefficient of dY/dt (1; a break row puts 1/v_c there).
    permc_spec : str
        Column ordering of the sparse LU.
    s_f : numpy.ndarray, optional
        Face positions on ``[0, z_r]`` (default uniform with ``n_s`` cells).
    """

    def __init__(self, case, x0, y0, n_s=800, tol=1e-10, inflow="x_n", cy=1.0,
                 permc_spec="COLAMD", s_f=None):
        self.c = case
        self.n = n_s
        self.tol = tol
        self.inflow = inflow
        self.cy = cy
        self.x0, self.y0 = x0, y0
        self.lin = {"permc_spec": permc_spec}
        self.s_f = np.linspace(0.0, case.z_r, n_s + 1) if s_f is None else np.asarray(s_f)
        self.n = n_s = len(self.s_f) - 1
        self.s_c = 0.5 * (self.s_f[1:] + self.s_f[:-1])
        self._build_operators()
        self.u = np.stack([x0(self.s_c), y0(self.s_c)], axis=-1)
        self.front = np.array([1.0, case.theta, 1.0])    # x_n, y_n, y_- at t = 0
        self.t = 0.0

    def _build_operators(self):
        c, n = self.c, self.n
        shape = (n, 2)                                   # (cells, [X, Y])
        # X moves at (1 - 1/v_c) in s (its accumulation carries 1/v_c); Y does not move
        v = np.array([1.0 - 1.0 / c.v_c, 0.0])
        # s = 0, OUTWARD normal -s: Dirichlet b*X = d * x_n(t), the value through
        # shapes_d (d = 1 is a coefficient on the external vector, pitfall P5);
        # s = z_r: outflow, the face carries the last cell (characteristics leave)
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        conv, conv_bc_left, _ = construct_convflux_upwind(
            shape, self.s_f, self.s_c, bc, v=v, axis=0, shapes_d=((1, 2), None))
        div = construct_div(shape, self.s_f, nu=0, axis=0)   # nu = 0: Cartesian
        self.A = div @ conv
        # the column multiplying x_n (Y's entry of the external vector is unused, v = 0)
        self.b_in = csc_array((div @ conv_bc_left)[:, [0]])
        self.m = np.tile([1.0 / c.v_c, self.cy], n)       # accumulation per unknown
        self.numjac = NumJac(shape)                       # last axis in full: pointwise
        self.source = _source(c.gamma, c.beta)
        self.b_vec = self.b_in.toarray()[:, 0]
        # constant part of the full Jacobian (cells and the three front unknowns):
        # transport, and the inflow column d(cells)/d(x_n); built once in CSC
        nf = 2 * n + 3
        self.A_ext = block_array([[self.A, self.b_in, csc_array((2 * n, 2))],
                                  [csc_array((3, 2 * n)), csc_array((3, 1)), csc_array((3, 2))]],
                                 format="csc")
        self.A_ext_xi = block_array([[self.A, csc_array((2 * n, 3))],
                                     [csc_array((3, 2 * n)), csc_array((3, 3))]], format="csc")
        self.M_ext = diags_array(np.concatenate([self.m, np.ones(3)]), format="csc")
        self.nf = nf

    def _x_in(self, t):
        """x_i at the front position z = t (the break row's inflow)."""
        return float(self.x0(np.array([t]))[0])

    def residual(self, w, u_old, f_old, dt, t_new):
        """Residual and Jacobian of one implicit Euler step; ``w`` = [cells, front]."""
        c, n = self.c, self.n
        u = w[:2 * n].reshape(n, 2)
        xn, yn, ym = w[2 * n:]
        x_in = xn if self.inflow == "x_n" else self._x_in(t_new)
        src, jsrc = self.numjac(self.source, u)
        g_cells = (self.m * (u - u_old).ravel() / dt + self.A @ u.ravel()
                   + self.b_vec * x_in - src.ravel())
        g = c.gamma
        fn = np.exp(g * (1 - 1 / yn))
        fm = np.exp(g * (1 - 1 / ym))
        xf = xn if self.inflow == "x_n" else x_in
        g_front = np.array([
            (xn - f_old[0]) / dt + xn * fn,
            (yn - f_old[1]) / dt - c.beta * xn * fn,
            (ym - f_old[2]) / dt - c.beta * xf * fm])
        dfn = fn * g / yn ** 2
        dfm = fm * g / ym ** 2
        dxf = 1.0 if self.inflow == "x_n" else 0.0
        # front block without its 1/dt (that is in M_ext), column-major
        J_ff = np.array([[fn, xn * dfn, 0.0],
                         [-c.beta * fn, -c.beta * xn * dfn, 0.0],
                         [-c.beta * fm * dxf, 0.0, -c.beta * xf * dfm]])
        js = csc_array(jsrc)
        js.sort_indices()
        nnz = js.indptr[-1]
        indptr = np.concatenate([js.indptr, nnz + 3 * np.arange(1, 4)])
        indices = np.concatenate([js.indices, np.tile(np.arange(2 * n, 2 * n + 3), 3)])
        data = np.concatenate([-js.data, J_ff.T.ravel()])
        K = csc_array((data, indices, indptr), shape=(self.nf, self.nf))
        A = self.A_ext if self.inflow == "x_n" else self.A_ext_xi
        jac = A + self.M_ext / dt + K
        return np.concatenate([g_cells, g_front]), jac

    def step_from(self, u_old, f_old, t_old, dt):
        """One implicit Euler step of length ``dt``; the model state is untouched.

        Raises
        ------
        StepFailed
            When ``newton`` returns without converging.
        """
        w0 = np.concatenate([u_old.ravel(), f_old])
        t_new = t_old + dt
        r = newton(lambda w: self.residual(w, u_old, f_old, dt, t_new), w0, tol=self.tol,
                   maxfev=50, lin_solver_kwargs=self.lin)
        if not r.success:
            raise StepFailed(f"step dt = {dt:g} from t = {t_old:g}: status {r.status}, "
                             f"{r.message}", r)
        n = self.n
        return r.x[:2 * n].reshape(n, 2), r.x[2 * n:].copy(), r

    def exit_value(self, u, t, s=None):
        """Temperature at ``s`` (default the bed exit ``z_r - t``), linear between cell centres."""
        s = self.c.z_r - t if s is None else s
        return float(np.interp(s, self.s_c, u[:, 1]))   # second order; never extrapolates

    def march(self, t_end, dt, obs=(), dt_last=None):
        """March to ``t_end`` with steps ``dt`` (every step checked).

        Parameters
        ----------
        obs : sequence of float
            Times at which the state is kept; a time between two levels is reached by a
            partial step from the level before (the march continues from the full one).
        dt_last : float, optional
            Length of the last step (a break row: a term of the schedule that does not
            scale with ``dt``).
        """
        ts, fr, ex, nit = [0.0], [self.front.copy()], [self.exit_value(self.u, 0.0)], []
        y0c = [self.u[0, 1]]
        out = {}
        pend = sorted(obs)
        tail = [dt_last] if dt_last else []
        steps = [dt] * int(round((t_end - sum(tail)) / dt)) + tail
        for h in steps:
            while pend and pend[0] < self.t + h - 1e-12:
                tau = pend[0] - self.t
                if tau <= 1e-14:
                    out[pend.pop(0)] = (self.u.copy(), self.front.copy())
                    continue
                u_p, f_p, _ = self.step_from(self.u, self.front, self.t, tau)
                out[pend.pop(0)] = (u_p, f_p)
            self.u, self.front, r = self.step_from(self.u, self.front, self.t, h)
            self.t += h
            nit.append(r.nit)
            ts.append(self.t)
            fr.append(self.front.copy())
            y0c.append(self.u[0, 1])
            ex.append(self.exit_value(self.u, self.t) if self.t <= self.c.z_r + 1e-12
                      else np.nan)
            while pend and abs(pend[0] - self.t) <= 1e-12:
                out[pend.pop(0)] = (self.u.copy(), self.front.copy())
        return March(np.array(ts), np.array(fr), np.array(ex), out, np.array(nit),
                     np.array(y0c))


class LabFrame:
    """The bed on a fixed grid in ``z``: upwind for x and y, implicit Euler.

    Parameters
    ----------
    case : characteristics.Case
    x0, y0 : callable
        Initial steady state.
    n_z : int
        Cells on ``[0, z_r]``.
    """

    def __init__(self, case, x0, y0, n_z=400, tol=1e-10):
        self.c = case
        self.n = n_z
        self.tol = tol
        self.z_f = np.linspace(0.0, case.z_r, n_z + 1)
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        shape = (n_z, 2)
        # z = 0, OUTWARD normal -z: Dirichlet x = 1, y = theta (eqs 4c, 4d, t >= 0);
        # z = z_r: outflow, the face carries the last cell
        bc = ({"a": 0.0, "b": 1.0, "d": np.array([1.0, case.theta])}, {"outflow": True})
        conv, conv_bc = construct_convflux_upwind(shape, self.z_f, self.z_c, bc,
                                                  v=1.0, axis=0)
        div = construct_div(shape, self.z_f, nu=0, axis=0)   # nu = 0: Cartesian
        self.A = div @ conv
        self.g_bc = np.asarray((div @ conv_bc).todense()).ravel()
        self.m = np.tile([1.0 / case.v_c, 1.0], n_z)
        self.numjac = NumJac(shape)
        self.source = _source(case.gamma, case.beta)
        self.u = np.stack([x0(self.z_c), y0(self.z_c)], axis=-1)
        self.t = 0.0

    def residual(self, w, u_old, dt):
        u = w.reshape(self.n, 2)
        src, jsrc = self.numjac(self.source, u)
        g = self.m * (u - u_old).ravel() / dt + self.A @ w + self.g_bc - src.ravel()
        return g, diags_array(self.m / dt, format="csc") + self.A - jsrc

    def step_from(self, u_old, dt):
        """One implicit Euler step; the model state is untouched."""
        r = newton(lambda w: self.residual(w, u_old, dt), u_old.ravel(), tol=self.tol,
                   maxfev=50)
        if not r.success:
            raise StepFailed(f"lab step dt = {dt:g}: status {r.status}, {r.message}", r)
        return r.x.reshape(self.n, 2), r

    def march(self, t_end, dt):
        """March with steps ``dt``; returns the last-cell temperature history."""
        ts, ex, nit = [0.0], [self.u[-1, 1]], []
        best, u_before = -np.inf, None
        for _ in range(int(round(t_end / dt))):
            u_prev = self.u
            self.u, r = self.step_from(self.u, dt)
            self.t += dt
            ts.append(self.t)
            ex.append(self.u[-1, 1])      # last cell; with the outflow bc also the outlet face
            nit.append(r.nit)
            if self.u[-1, 1] > best:
                best, u_before = self.u[-1, 1], u_prev
        # the level before the sampled maximum, for :meth:`peak`
        return March(np.array(ts), np.empty((0, 3)), np.array(ex), {"before_max": u_before},
                     np.array(nit))

    def peak(self, u_prev, dt, xatol=1e-9):
        """Refine a sampled maximum of the last-cell temperature in time.

        Maximises it over the length ``tau`` in ``[0, 2 dt]`` of one implicit Euler step
        from ``u_prev``, the level before the sampled maximum.
        """
        def neg(tau):
            return -self.step_from(u_prev, tau)[0][-1, 1]
        r = minimize_scalar(neg, bounds=(1e-6 * dt, 2.0 * dt), method="bounded",
                            options={"xatol": xatol})
        if not r.success:
            raise RuntimeError(f"peak refinement did not converge: {r.message}")
        if not (1e-3 * dt < r.x < 1.999 * dt):
            raise RuntimeError(f"peak refinement ended on its bracket, tau = {r.x:g}")
        return float(r.x), float(-r.fun)


class DispersedBed:
    """The bed on a fixed grid in ``z`` with axial heat dispersion, ``dt = h``.

    The temperature balance is eq 3 (adiabatic) plus ``(z_r / Pe) d2y/dz2``. Each step moves
    the temperature one cell downstream (exact transport at unit speed) and then solves the
    source, the dispersion and the implicit upwind balance of ``x`` in one Newton system.
    The initial state is the steady state of the same discrete equations with feed 1.

    Parameters
    ----------
    case : characteristics.Case
    peclet : float
        Peclet number of heat: superficial velocity times bed length times the volumetric
        heat capacity of the fluid, over the effective axial heat conductivity of the bed.
        ``numpy.inf`` switches the dispersion off.
    n_z : int
        Cells on ``[0, z_r]``.
    tol : float
        ``newton`` step tolerance.
    """

    def __init__(self, case, peclet, n_z=400, tol=1e-10):
        self.c = case
        self.n = n_z
        self.tol = tol
        self.h = case.z_r / n_z
        z_f = np.linspace(0.0, case.z_r, n_z + 1)
        self.z_c = 0.5 * (z_f[1:] + z_f[:-1])
        shape = (n_z, 2)                                   # (cells, [x, y])
        div = construct_div(shape, z_f, nu=0, axis=0)      # nu = 0: Cartesian

        def upwind(v, inlet):
            # z = 0, OUTWARD normal -z: Dirichlet, x = 1 and y = feed; z = z_r: outflow
            bc = ({"a": 0.0, "b": 1.0, "d": np.array(inlet)}, {"outflow": True})
            conv, conv_bc = construct_convflux_upwind(shape, z_f, self.z_c, bc,
                                                      v=np.array(v), axis=0)
            return div @ conv, np.asarray((div @ conv_bc).todense()).ravel()
        # Dispersion. OUTWARD normal n at both ends: dy/dn = 0, no dispersive heat flux
        # through the end faces. At z = 0 the feed then brings in all the heat, y(feed) per
        # unit time in total (the flux condition of a closed inlet); at z = z_r it is the
        # zero gradient of a closed outlet, so the last cell carries the outlet temperature.
        no_flux = {"a": 1.0, "b": 0.0, "d": 0.0}
        grad, _ = construct_grad(shape, z_f, self.z_c, (no_flux, no_flux), axis=0)
        d_ax = construct_coefficient_matrix(np.array([[0.0, case.z_r / peclet]]),
                                            shape=(n_z + 1, 2))
        disp = -(div @ d_ax @ grad)
        A_x, self.g_x = upwind([1.0, 0.0], [1.0, 0.0])
        self.A = A_x + disp                                # one time step, y already moved
        A_xy, self.g_1 = upwind([1.0, 1.0], [1.0, 1.0])
        self.A_1 = A_xy + disp                             # steady state with feed 1
        self.m = np.tile([1.0 / case.v_c, 1.0], n_z)
        self.numjac = NumJac(shape)
        self.source = _source(case.gamma, case.beta)

    def _solve(self, w0, A, g_const, m_dt, what):
        def residual(w):
            src, jsrc = self.numjac(self.source, w.reshape(self.n, 2))
            return (m_dt * (w - w0) + A @ w + g_const - src.ravel(),
                    diags_array(m_dt, format="csc") + A - jsrc)
        r = newton(residual, w0, tol=self.tol, maxfev=50)
        if not r.success:
            raise StepFailed(f"{what}: status {r.status}, {r.message}", r)
        return r.x

    def steady(self, x0, y0):
        """Steady state with feed 1, from the starting profiles ``x0(z)``, ``y0(z)``."""
        w0 = np.stack([x0(self.z_c), y0(self.z_c)], axis=-1).ravel()
        return self._solve(w0, self.A_1, self.g_1, np.zeros(2 * self.n), "steady state")

    def march(self, x0, y0, t_end):
        """Step the feed from 1 to ``theta`` at ``t = 0`` and march to ``t_end``.

        ``x0`` and ``y0`` are functions of ``z``: the initial conversion and temperature profiles.

        Returns
        -------
        t, exit : numpy.ndarray
            Times and outlet temperatures; ``exit[0]`` is the initial steady state.
        """
        w = self.steady(x0, y0)
        ex = [w[-1]]
        n_t = int(round(t_end / self.h))
        for k in range(n_t):
            w_old = w.copy()
            w_old[1::2] = np.concatenate([[self.c.theta], w[1:-1:2]])   # one cell downstream
            w = self._solve(w_old, self.A, self.g_x, self.m / self.h, f"step {k + 1}")
            ex.append(w[-1])
        return self.h * np.arange(n_t + 1), np.array(ex)
