"""A cooled iron-catalyst Fischer-Tropsch tube, 1-D and 2-D (Jess and Kern 2009).

Model code of gallery page D3.7. Steady pseudo-homogeneous tube with the effective
kinetics of eqs 13-15 (FT with water inhibition, methanation, shift), constant
superficial velocity and molar density (reading A3), no mass dispersion, radial
heat conduction (2-D, eq 22) with the wall in series (eqs 23-26), or a lumped wall
coefficient (1-D, eq 28 with the cooling term written as a loss, reading M1).

Fields, last axis: ``c_H2, c_CO, c_H2O, c_CO2, c_CH4`` (mol/m3) and ``T`` (K).
Shapes: ``(n_z, n_r, 6)`` for the 2-D model, ``(n_z, 6)`` for the 1-D model.

Contents
--------
Kinetics
    Rates of eqs 13-15 and the source terms, with every reading as an argument.
FTTube
    The pymrm finite-volume tube (upwind in z, cylindrical conduction in r).
march_1d
    The 1-D model by scipy's Radau, with no pymrm; the page's 1-D numbers come from it.
hot_spot
    Bounded maximum of a profile, from a local cubic.
regrid
    A state carried to another grid, as an initial guess.
critical_tc
    The cooling temperatures at which the axial maximum reaches given ceilings.
critical_tc_march
    The same for the 1-D march.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from pymrm import (NumJac, compute_boundary_values, construct_coefficient_matrix,
                   construct_convflux_upwind, construct_div, construct_grad, newton)
from pymrm.checks import find_roots

sys.path.insert(0, str(Path(__file__).resolve().parent))   # closed_forms.py sits beside this file
from closed_forms import PAR, TK, h_wall, heat_per_h2, inlet, scale_post  # noqa: E402

NF = 6
FIELDS = ("H2", "CO", "H2O", "CO2", "CH4", "T")


class Kinetics:
    """Rates and sources of the tube, per kg of catalyst and per mol of H2.

    Parameters
    ----------
    par : dict
        Constants (``closed_forms.PAR``).
    heat_basis : {"per_H2", "per_reaction"}
        Reading A1 of eq 22, or the literal per-reaction heats.
    shift_sign : float
        +1: the shift of eq 15 forms H2 and CO2 (eq 3); -1 runs it backwards.
    post : bool
        Multiply eqs 13-15 by ``closed_forms.scale_post(T_ref, par, D_post)`` (E16), a constant
        factor unless ``post_power`` is set.
    D_post : float
        Required with ``post``: the diffusivity (m2/s) at ``T_ref``, per volume of pellet. Post et al.'s printed
        value ``par["D_post"]`` is per volume of bed: give it divided by rho_b/rho_p.
    post_power : float
        Exponent on the factor's temperature dependence. 0 (default) keeps its value at
        ``T_ref``, for a ``D_post`` that grows with T as Jess and Kern's diffusivity does;
        1 holds ``D_post`` constant in T, so that the factor falls with T.
    T_ref : float
        Reference temperature for ``post_power`` (K).
    frozen_T : bool
        Release no heat (the temperature stays at the inlet value; with U = 0 the tube
        is isothermal).
    """

    def __init__(self, par=PAR, heat_basis="per_H2", shift_sign=1.0, post=False, D_post=None,
                 post_power=0.0, T_ref=224.0 + TK, frozen_T=False):
        self.par, self.frozen_T = par, frozen_T
        self.q = heat_per_h2(par, heat_basis)
        self.shift_sign = shift_sign
        self.post, self.D_post, self.post_power, self.T_ref = post, D_post, post_power, T_ref
        self.k0 = np.asarray(par["k0"], dtype=float)
        self.ER = np.asarray(par["E"], dtype=float) / par["R"]

    def scale(self, T):
        """Factor on all three rate constants (1 unless ``post``)."""
        if not self.post:
            return 1.0
        if self.D_post is None:
            raise ValueError("post=True needs D_post, per volume of pellet")
        s_ref = scale_post(self.T_ref, self.par, self.D_post)
        return s_ref * (scale_post(T, self.par, self.D_post) / s_ref) ** self.post_power

    def rates(self, c):
        """``(r_FT, r_M, r_S)`` in mol H2/(kg s) at state ``c`` (fields last)."""
        cH2, cCO, cH2O, T = c[..., 0], c[..., 1], c[..., 2], c[..., 5]
        s = self.scale(T)
        r_ft = s * self.k0[0] * np.exp(-self.ER[0] / T) * cH2 / (1.0 + self.par["K_w"] * cH2O / cCO)
        r_m = s * self.k0[1] * np.exp(-self.ER[1] / T) * cH2
        r_s = self.shift_sign * s * self.k0[2] * np.exp(-self.ER[2] / T) * cH2O
        return r_ft, r_m, r_s

    def source(self, c):
        """d(field)/dz from reaction alone: mol/(m3 m) for the species, K/m for T."""
        p = self.par
        r_ft, r_m, r_s = self.rates(c)
        f = p["rho_b"] / p["u_s"]
        s = np.empty_like(c)
        s[..., 0] = -f * (r_ft + r_m - r_s)
        s[..., 1] = -f * (r_ft / 2.0 + r_m / 3.0 + r_s)
        s[..., 2] = f * (r_ft / 2.0 + r_m / 3.0 - r_s)
        s[..., 3] = f * r_s
        s[..., 4] = f * r_m / 3.0
        s[..., 5] = f * (self.q[0] * r_ft + self.q[1] * r_m + self.q[2] * r_s) / (p["rho_mol"] * p["c_p"])
        if self.frozen_T:
            s[..., 5] = 0.0
        return s


class FTTube:
    """The steady tube on a finite-volume grid, solved for all cells at once by ``newton``.

    Parameters
    ----------
    kin : Kinetics
        Rates and sources.
    dim : {1, 2}
        1: lumped wall coefficient ``U`` (eq 28); 2: radial conduction (eq 22).
    n_z, n_r : int
        Axial cells; radial cells (2-D).
    U : float, optional
        Overall coefficient of the 1-D model (W/(m2 K)); required for ``dim=1``.
    cool_sign : float
        +1: cooling term 4U(T_cool - T)/d_R (reading M1); -1: the sign of eq 28 as printed.
    lam_rad, h_w : float, optional
        Radial conductivity and bed-to-coolant coefficient of the 2-D model; default
        Table 1 and ``closed_forms.h_wall``.
    local_inlet : bool
        Inlet concentrations from p/(R T_in) instead of rho_mol (reading A3).
    length : float, optional
        Tube length (m); default Table 1.
    """

    def __init__(self, kin, dim=2, n_z=1200, n_r=20, U=None, cool_sign=1.0, lam_rad=None,
                 h_w=None, local_inlet=False, length=None):
        p = kin.par
        self.kin, self.par, self.dim = kin, p, dim
        self.n_z, self.n_r = n_z, n_r
        self.L = p["L"] if length is None else length
        self.R_t = 0.5 * p["d_in"]
        self.U, self.cool_sign, self.local_inlet = U, cool_sign, local_inlet
        self.lam = p["lam_rad"] if lam_rad is None else lam_rad
        self.h_w = h_wall(p) if h_w is None else h_w
        self.z_f = np.linspace(0.0, self.L, n_z + 1)
        self.z_c = 0.5 * (self.z_f[1:] + self.z_f[:-1])
        if dim == 2:
            self.r_f = np.linspace(0.0, self.R_t, n_r + 1)
            self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1])
            self.w_r = np.diff(self.r_f**2) / self.R_t**2         # exact annulus areas, sum 1
            self.shape = (n_z, n_r, NF)
        else:
            if U is None:
                raise ValueError("the 1-D model needs U")
            self.shape = (n_z, NF)
        self._build_operators()
        self.jac = NumJac(self.shape)          # last axis in full: a pointwise source
        self.state, self.T_cool = None, None

    def _bcs(self, d_in, d_wall):
        """Boundary dictionaries for inlet values ``d_in`` (6) and wall value ``d_wall``."""
        one, zero = np.ones(NF), np.zeros(NF)
        # z = 0: fixed inlet values (a = 0, b = 1, d = inlet); z = L: dc/dz = 0, n = +z.
        bcz = ({"a": zero, "b": one, "d": d_in}, {"a": one, "b": zero, "d": zero})
        if self.dim == 1:
            return bcz, None
        # r = 0: symmetry, dc/dn = 0 (n = -r). r = R: for T, -lam dT/dr = h_w (T - T_cool)
        # with n = +r reads dT/dn + (h_w/lam) T = (h_w/lam) T_cool; the species have no
        # radial flux (their radial diffusivity is zero, A4), dc/dn = 0.
        bi = self.h_w / self.lam if self.lam > 0 else 0.0     # lam = 0: no radial flux at all
        b_w = zero.copy(); b_w[5] = bi
        d_w = zero.copy(); d_w[5] = bi * d_wall
        bcr = ({"a": one, "b": zero, "d": zero}, {"a": one, "b": b_w, "d": d_w})
        return bcz, bcr

    def _ops(self, d_in, d_wall):
        """Linear operator and boundary vector for given boundary values."""
        bcz, bcr = self._bcs(d_in, d_wall)
        conv, dconv = construct_convflux_upwind(self.shape, self.z_f, self.z_c, bcz, v=1.0, axis=0)
        divz = construct_div(self.shape, self.z_f, nu=0, axis=0)            # Cartesian in z
        A, g = divz @ conv, divz @ dconv
        if self.dim == 2:
            p = self.par
            Dr = np.zeros(NF); Dr[5] = self.lam / (p["rho_mol"] * p["c_p"] * p["u_s"])   # m
            grad, dgrad = construct_grad(self.shape, self.r_f, self.r_c, bcr, axis=1)
            divr = construct_div(self.shape, self.r_f, nu=1, axis=1)        # cylindrical
            Dm = construct_coefficient_matrix(Dr, shape=(self.n_z, self.n_r + 1, NF))
            A, g = A - divr @ (Dm @ grad), g - divr @ (Dm @ dgrad)
        g = np.asarray(g.todense()).ravel() if hasattr(g, "todense") else np.asarray(g).ravel()
        return A, g

    def _build_operators(self):
        """Assemble the constant operator once; the boundary vector is linear in its values."""
        zero = np.zeros(NF)
        self.A, self.g0 = self._ops(zero, 0.0)
        self.g_unit = []
        for f in range(NF):                     # one unit inlet value per field
            e = zero.copy(); e[f] = 1.0
            self.g_unit.append(self._ops(e, 0.0)[1] - self.g0)
        self.g_wall = (self._ops(zero, 1.0)[1] - self.g0) if self.dim == 2 else 0.0

    def inlet_values(self, T_cool):
        """The six inlet values at ``T_in = T_cool`` (reading A6)."""
        cH2, cCO = inlet(self.par, T_cool, self.local_inlet)
        return np.array([cH2, cCO, 0.0, 0.0, 0.0, T_cool])

    def source(self, c):
        """Pointwise source: reaction, plus the 1-D wall loss."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            s = self.kin.source(c)
            if self.dim == 1:
                p = self.par
                s[..., 5] += (self.cool_sign * 4.0 * self.U * (self.T_cool - c[..., 5])
                              / (p["d_in"] * p["rho_mol"] * p["c_p"] * p["u_s"]))
        return s

    def solve(self, T_cool, guess=None, tol=1e-9, permc_spec="NATURAL", maxfev=60,
              diag_pivot_thresh=0.01):
        """Steady state at ``T_in = T_cool`` (K).

        Parameters
        ----------
        T_cool : float
            Coolant and inlet temperature (K).
        guess : ndarray, optional
            Initial state; default ``self.state`` if set, else the flat inlet state.
        tol : float
            Newton step tolerance (absolute; unknowns are mol/m3 and K).
        permc_spec : str
            Column ordering of the sparse LU. The natural order of the (z, r, field)
            layout is block lower bidiagonal in z, so its LU fills only within a slice.
        diag_pivot_thresh : float
            SuperLU's threshold for keeping the diagonal pivot; 0.01 keeps the fill of
            the natural order near the critical point (the convection term 1/dz is on
            every diagonal), newton's backward-error test judges each solve.

        Returns
        -------
        ndarray
            The state, shape ``self.shape``; also stored as ``self.state``.

        Raises
        ------
        RuntimeError
            When ``newton`` does not succeed or the state is not finite.
        """
        self.T_cool = T_cool
        d_in = self.inlet_values(T_cool)
        g = self.g0 + sum(d * gu for d, gu in zip(d_in, self.g_unit)) + T_cool * self.g_wall
        A, jac = self.A, self.jac

        def fun(x):
            cc = x.reshape(self.shape)
            s, J = jac(self.source, cc)
            return A @ x.ravel() + g - s.ravel(), A - J
        if guess is None:
            guess = self.state if self.state is not None else np.broadcast_to(d_in, self.shape)
        kw = {"lin_solver_kwargs": {"permc_spec": permc_spec, "diag_pivot_thresh": diag_pivot_thresh}}
        try:
            sol = newton(fun, np.array(guess, dtype=float).ravel(), tol=tol, maxfev=maxfev,
                         stagnation=True, **kw)
        except Exception as e:                              # NewtonBreakdown and friends
            raise RuntimeError(f"newton raised at T_cool = {T_cool - TK:.6f} C: {e}") from e
        if not sol.success or not np.all(np.isfinite(sol.x)):
            raise RuntimeError(f"newton failed at T_cool = {T_cool - TK:.6f} C: {sol.message}")
        self.state = sol.x.reshape(self.shape)
        return self.state

    # -- read-outs ---------------------------------------------------------------------
    def axis_T(self, c=None):
        """T on the axis (2-D: (9 T_1 - T_2)/8, second order in r) or the 1-D T, per cell."""
        c = self.state if c is None else c
        if self.dim == 1:
            return c[:, 5]
        return (9.0 * c[:, 0, 5] - c[:, 1, 5]) / 8.0

    def T_at_r(self, rr, c=None):
        """T at radius ``rr`` (m), linear between the two cell centres around it."""
        c = self.state if c is None else c
        return np.array([np.interp(rr, self.r_c, row) for row in c[..., 5]])

    def z_nodes(self):
        """Positions of the cell values: first-order upwind stores the downstream face."""
        return self.z_f[1:]

    def outlet(self, c=None):
        """Outlet face values (n_r, 6) or (6,) under the z boundary conditions."""
        c = self.state if c is None else c
        bcz, _ = self._bcs(self.inlet_values(self.T_cool), self.T_cool)
        out = compute_boundary_values(c, self.z_f, self.z_c, bcz, axis=0)
        return np.asarray(out[2]).reshape(self.shape[1:])

    def wall_T(self, c=None):
        """Bed temperature at the wall face T_W,int,1 per axial cell (2-D)."""
        c = self.state if c is None else c
        _, bcr = self._bcs(self.inlet_values(self.T_cool), self.T_cool)
        out = compute_boundary_values(c, self.r_f, self.r_c, bcr, axis=1)
        return np.asarray(out[2]).reshape(self.n_z, NF)[:, 5]

    def summary(self, c=None):
        """Outlet conversions and selectivities on a carbon basis (E10)."""
        c = self.state if c is None else c
        o = self.outlet(c)
        if self.dim == 2:
            o = self.w_r @ o                    # area mean = cup mean at uniform u_s
        cH2_in, cCO_in = inlet(self.par, self.T_cool, self.local_inlet)
        conv = cCO_in - o[1]
        return dict(XCO=conv / cCO_in, XH2=1.0 - o[0] / cH2_in, SCH4=o[4] / conv, SCO2=o[3] / conv)


def hot_spot(z, T):
    """Maximum of ``T(z)`` from a cubic through seven points around the largest value.

    Returns
    -------
    tuple
        ``(T_max, z_max)``.

    Raises
    ------
    RuntimeError
        When the largest value is at a domain end or the cubic has no interior maximum.
    """
    i = int(np.argmax(T))
    if i < 3 or i > len(T) - 4:
        raise RuntimeError("maximum at or beyond a domain end")
    sl = slice(i - 3, i + 4)
    zs = z[sl] - z[i]
    co = np.polyfit(zs, T[sl], 3)
    dc = np.polyder(co)
    rts = [r.real for r in np.roots(dc) if abs(r.imag) < 1e-12 and zs[2] <= r.real <= zs[4]
           and np.polyval(np.polyder(dc), r.real) < 0]
    if len(rts) != 1:
        raise RuntimeError("no single interior maximum of the local cubic")
    return float(np.polyval(co, rts[0])), float(rts[0] + z[i])


def tube_hot_spot(tube, where="axis"):
    """``(T_max, z_max)`` of a solved tube on the axis or at r = 0.35 d_R (2-D)."""
    if where == "axis":
        T = tube.axis_T()
    else:
        T = tube.T_at_r(0.35 * tube.par["d_in"])
    return hot_spot(tube.z_nodes(), T)


def regrid(state, shape):
    """Carry a state to a grid refined or coarsened by integer factors on each axis.

    Refinement repeats cell values; coarsening averages groups of cells. Used only as
    an initial guess for ``newton``.
    """
    c = np.asarray(state)
    for ax in range(c.ndim - 1):
        n0, n1 = c.shape[ax], shape[ax]
        if n1 > n0:
            c = np.repeat(c, n1 // n0, axis=ax)
        elif n1 < n0:
            k = n0 // n1
            c = c.reshape(c.shape[:ax] + (n1, k) + c.shape[ax + 1:]).mean(axis=ax + 1)
    return c


def critical_tc(tube, ceilings, lo, hi, guess=None, step=0.5, min_step=1e-4, jump=150.0,
                xtol=1e-5, maxfev=12):
    """Cooling temperatures (K) at which the axial maximum reaches each of ``ceilings`` (K).

    Continuation along ``T_cool`` from ``lo``, each solve started from the last converged
    state (D1.1's pattern). The step aims at 60 % of the remaining rise to the highest
    ceiling and is halved whenever a solve fails or the maximum jumps past
    ``max(ceilings) + jump``: a failed solve never decides a side. Every bracket end is a
    converged state on the start-up branch; the root inside each bracket is found by
    ``pymrm.checks.find_roots``, each evaluation started from the state at the lower end.

    Parameters
    ----------
    tube : FTTube
    ceilings : sequence of float
        Ceilings (K), ascending.
    lo, hi : float
        Search interval for ``T_cool`` (K); the maximum must lie below every ceiling at lo.
    guess : ndarray, optional
        Initial guess for the solve at ``lo`` (for example a state from another grid,
        carried over by ``regrid``); default ``tube.state``.

    Returns
    -------
    dict
        ``{ceiling: T_cool}``. ``tube.trace`` holds the converged ``(T_cool, T_max)`` pairs
        and ``tube.lower`` the last converged state below the highest ceiling.

    Raises
    ------
    RuntimeError
        When the interval holds no crossing or ``find_roots`` does not return one root.
    """
    ceilings = sorted(ceilings)
    top = ceilings[-1]
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # a poor guess is retried by the ramp
            tube.solve(lo, guess=guess, maxfev=maxfev)
    except RuntimeError:                  # a poor guess: ramp up from the flat inlet state
        g = None
        for t in (lo - 24.0, lo - 12.0, lo - 6.0, lo - 3.0, lo):
            g = tube.solve(t, guess=g if g is not None else np.broadcast_to(
                tube.inlet_values(t), tube.shape))
    a, Ta, c_a = lo, tube_hot_spot(tube)[0], tube.state.copy()
    if not Ta < ceilings[0]:
        raise RuntimeError("the maximum is above a ceiling at the lower end")
    trace, brackets, h, slope = [(a, Ta)], {}, step, None
    while len(brackets) < len(ceilings):
        if a >= hi:
            raise RuntimeError("no crossing of the ceiling below hi")
        if slope is not None and slope > 0:
            h = min(h, max(0.6 * (top - Ta) / slope, min_step))
        b = min(a + h, hi)
        try:
            # a trial step past the fold may diverge; it is rejected and retried with half the step
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                tube.solve(b, guess=c_a, maxfev=maxfev)
            Tb = tube_hot_spot(tube)[0]
        except RuntimeError:
            Tb = np.nan
        if not (np.isfinite(Tb) and Tb < top + jump):
            h *= 0.5
            if h < min_step:
                raise RuntimeError(f"continuation stalled at T_cool = {a - TK:.6f} C")
            continue
        for ce in ceilings:
            if ce not in brackets and Ta < ce <= Tb:
                brackets[ce] = (a, b, c_a)
        trace.append((b, Tb))
        slope = (Tb - Ta) / (b - a)
        a, Ta, c_a = b, Tb, tube.state.copy()
    tube.trace, tube.lower = trace, c_a
    out = {}
    for ce, (a_, b_, c_) in brackets.items():
        memo = {}

        def f(x, c_=c_, ce=ce, memo=memo):
            if (x, ce) not in memo:
                tube.solve(x, guess=c_, maxfev=maxfev)
                memo[(x, ce)] = tube_hot_spot(tube)[0] - ce
            return memo[(x, ce)]
        r = find_roots(f, a_, b_, n_scan=2, xtol=xtol)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"critical T_cool at {ce - TK:.1f} C: {r['message']}")
        out[ce] = r["roots"][0]
    return out


def march_1d(T_cool, U, par=PAR, kin=None, ceiling=None, rtol=1e-12, method="Radau",
             cool_sign=1.0, local_inlet=False):
    """The 1-D model as an initial-value problem in z (scipy, no pymrm).

    Returns
    -------
    dict
        ``XCO, XH2, SCH4, SCO2`` (at the outlet, or where the march stopped), ``Tmax`` (K)
        and ``zmax`` from the event dT/dz = 0 (the ceiling and its position when the march
        stopped there), ``hit`` (True when T reached ``ceiling``).
    """
    kin = Kinetics(par) if kin is None else kin
    cH2, cCO = inlet(par, T_cool, local_inlet)
    a = cool_sign * 4.0 * U / (par["d_in"] * par["rho_mol"] * par["c_p"] * par["u_s"])

    def f(z, y):
        s = kin.source(np.asarray(y)[None, :])[0]
        s[5] += a * (T_cool - y[5])
        return s

    def peak(z, y):
        return f(z, y)[5]
    peak.direction = -1
    ev = [peak]
    if ceiling is not None:
        def hot(z, y):
            return y[5] - ceiling
        hot.terminal, hot.direction = True, 1
        ev.append(hot)
    sol = solve_ivp(f, (0.0, par["L"]), [cH2, cCO, 0.0, 0.0, 0.0, T_cool], method=method,
                    rtol=rtol, atol=1e-10 * rtol / 1e-12, events=ev)
    if sol.status not in (0, 1):
        raise RuntimeError(f"march_1d: {sol.message}")
    hit = ceiling is not None and len(sol.t_events[1]) > 0
    zp, yp = sol.t_events[0], sol.y_events[0]
    out = dict(hit=bool(hit))
    if hit:                              # stopped at the ceiling: report where it was reached
        out.update(Tmax=float(sol.y_events[1][0][5]), zmax=float(sol.t_events[1][0]))
    elif len(zp):
        k = int(np.argmax(yp[:, 5]))
        out.update(Tmax=float(yp[k, 5]), zmax=float(zp[k]))
    yl = sol.y[:, -1]
    conv = cCO - yl[1]
    out.update(XCO=conv / cCO, XH2=1.0 - yl[0] / cH2, SCH4=yl[4] / conv, SCO2=yl[3] / conv)
    return out


def critical_tc_march(U, ceiling, lo, hi, par=PAR, kin=None, xtol=1e-7, n_scan=4, cap=40.0,
                      rtol=1e-10, method="LSODA", **kw):
    """Critical cooling temperature of the 1-D march (K).

    The root of ``T_max(T_cool) - ceiling`` by ``find_roots``; the march stops at
    ``ceiling + cap``, where the objective is set to ``cap`` (beyond the root, so only its
    sign matters there).
    """
    def g(tc):
        m = march_1d(tc, U, par, kin, ceiling=ceiling + cap, rtol=rtol, method=method, **kw)
        return cap if m["hit"] else m["Tmax"] - ceiling
    out = find_roots(g, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"critical_tc_march: {out['message']}")
    return out["roots"][0]
