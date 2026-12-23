"""The Doyle-Fuller-Newman (P2D) cell of Chen et al. (2020), Table I, on pymrm operators.

A full cell (negative electrode | separator | positive electrode) on one finite-volume
grid in x, with a resolved spherical particle in every electrode cell. Each cell holds
``4 + n_r`` unknowns: c_e / c_e0, phi_e (V), phi_s (V), the surface stoichiometry and
the stoichiometry of the ``n_r`` particle shells. One implicit step (variable-step
BDF2, backward Euler first) is one ``pymrm.newton`` solve; the Jacobian is
``pymrm.NumJac`` and its ``splu`` factorisation is reused across iterations and steps
while the iteration contracts. Parameters come in as a dictionary ``P`` (see
``closed_form.parameters``); nothing here loads data.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu
from pymrm import NumJac, construct_div, construct_grad, newton
from pymrm.checks import find_roots

F_CONST = 96485.33212     # C/mol, CODATA 2018 (CHOSEN: the paper prints no value)
R_GAS = 8.314462618       # J/(mol K), CODATA 2018 (CHOSEN)


def ocp_p(x, c):
    """Eq. 8, positive OCP in V at stoichiometry ``x``; ``c`` the 11 printed coefficients."""
    a, b, c1, d1, e1, c2, d2, e2, c3, d3, e3 = c
    return (a * x + b - c1 * np.tanh(d1 * (x - e1)) - c2 * np.tanh(d2 * (x - e2))
            + c3 * np.tanh(d3 * (x - e3)))


def ocp_n(x, c):
    """Eq. 9, negative OCP in V at stoichiometry ``x``; ``c`` the 12 printed coefficients."""
    a, b, c0, c1, d1, e1, c2, d2, e2, c3, d3, e3 = c
    return (a * np.exp(-b * x) + c0 - c1 * np.tanh(d1 * (x - e1))
            - c2 * np.tanh(d2 * (x - e2)) - c3 * np.tanh(d3 * (x - e3)))


def d_e(c, P):
    """Eq. 23, electrolyte diffusivity in m2/s at ``c`` in mol/m3 (the fit takes mol/dm3)."""
    a2, a1, a0 = P["De_coef"]
    cm = c / 1000.0
    return P.get("De_factor", 1.0) * (a2 * cm ** 2 + a1 * cm + a0)


def sigma_e(c, P):
    """Eq. 24, electrolyte ionic conductivity in S/m at ``c`` in mol/m3."""
    s3, s15, s1 = P["sigma_e_coef"]
    cm = c / 1000.0
    return s3 * cm ** 3 + s15 * cm ** 1.5 + s1 * cm


def _harmonic(w, b):
    """dx-weighted harmonic mean of cell values ``b`` on the interior faces (the
    porosity and the Bruggeman factor jump on the two interface faces)."""
    return (w[:-1] + w[1:]) / (w[:-1] / b[:-1] + w[1:] / b[1:])


class DFN:
    """The P2D cell of Table I (reading A1-A3: F eta / 2RT, the factor ``bv_factor`` and V on phi_s).

    Parameters
    ----------
    P : dict
        Parameters (``closed_form.parameters``): geometry, porosities, Bruggeman
        exponents ``b_n``, ``b_s``, ``b_p``, ``Dsn``, ``Dsp``, ``cmax_n``, ``cmax_p``,
        ``xn100``, ``xp100``, ``m_n``, ``m_p``, ``sig_n``, ``sig_p``, ``tplus``, ``ce0``,
        ``T``, ``I1C`` (A/m2), ``bv_factor``, the material functions ``ocp_n(x, Un_coef)``,
        ``ocp_p(x, Up_coef)`` (V), ``d_e(c, P)`` (m2/s) and ``sigma_e(c, P)`` (S/m) with ``c`` in
        mol/m3, and their coefficients.
    f : int, optional
        Grid factor: 10 f cells in each region and 5 f shells per particle; f = 2 is
        the paper's grid (20/20/20 and 10).
    surface : {"face", "last_cell"}, optional
        Surface stoichiometry from the face (the last shell plus the exact flux
        gradient, pitfall P8) or the last shell centre (defect injection only).
    scheme : {"BDF2", "BE"}, optional
        Time scheme; "BE" is defect injection only.
    ce_right : {"flux", "dirichlet"}, optional
        Zero salt flux at x = L, or c_e = c_e0 there (defect injection only: salt is
        then not conserved).
    js_factor : float, optional
        Multiplier of the surface flux in the particle balance only (defect
        injection only: lithium is then not conserved against the current).
    """

    def __init__(self, P, f=2, surface="face", scheme="BDF2", ce_right="flux", js_factor=1.0):
        self.P = P = dict(P)
        self.js_factor = js_factor
        self.f, self.surface, self.scheme, self.ce_right = f, surface, scheme, ce_right
        Nn = Ns = Np = 10 * f
        Nr = 5 * f
        self.Nn, self.Ns, self.Np, self.Nr = Nn, Ns, Np, Nr
        self.nx, self.m = Nn + Ns + Np, 4 + Nr
        L1, L2 = P["Ln"], P["Ln"] + P["Ls"]
        self.L = L2 + P["Lp"]
        xf = np.concatenate([np.linspace(0.0, L1, Nn + 1), np.linspace(L1, L2, Ns + 1)[1:],
                             np.linspace(L2, self.L, Np + 1)[1:]])
        self.xf, self.dx = xf, np.diff(xf)
        self.xc = 0.5 * (xf[:-1] + xf[1:])
        reg = np.array([0] * Nn + [1] * Ns + [2] * Np)
        self.neg, self.sep, self.pos = reg == 0, reg == 1, reg == 2
        self.el = ~self.sep
        pick = lambda n, p, s: np.where(self.neg, n, np.where(self.pos, p, s))
        self.eps = pick(P["eps_n"], P["eps_p"], P["eps_s"])
        self.epsb = self.eps ** pick(P["b_n"], P["b_p"], P["b_s"])
        self.a = pick(3 * P["act_n"] / P["Rn"], 3 * P["act_p"] / P["Rp"], 0.0)       # eq. 26
        self.act = pick(P["act_n"], P["act_p"], 0.0)
        self.cmax = pick(P["cmax_n"], P["cmax_p"], 1.0)
        self.Rk = pick(P["Rn"], P["Rp"], 1.0)
        self.Ds = pick(P["Dsn"], P["Dsp"], 1.0)
        self.mk = pick(P["m_n"], P["m_p"], 0.0)
        self.fRT = F_CONST / (R_GAS * P["T"])
        self.beta = 2 * (1 - P["tplus"]) / self.fRT          # psi = phi_e - beta ln c_e
        self.i_ref = P["I1C"]
        # solid conductivity on faces: sigma_k inside electrode k, zero on the faces
        # that touch the separator (the solid is not connected across it)
        sf = np.zeros(self.nx + 1)
        sf[1:Nn] = P["sig_n"]
        sf[Nn + Ns + 1:self.nx] = P["sig_p"]
        self.sig_f = sf
        self._build_operators()
        self.numjac = NumJac((self.nx, self.m), axes_diagonals=[0])
        self._lu, self._key = None, None
        self.n_fact = 0
        self.failures = []

    def _build_operators(self):
        nx, nr = self.nx, self.Nr
        zero = {"a": 1.0, "b": 0.0, "d": 0.0}
        # x: zero-gradient data on both collector faces (outward normal); every flux
        # whose boundary value is not zero (the solid current i_app) is set on the
        # face array directly, so one gradient serves c_e, ln c_e, phi_e and phi_s
        self.Gx, _ = construct_grad((nx, 1), self.xf, self.xc, bc=(zero, zero))
        self.Dx = construct_div((nx, 1), self.xf, nu=0)                # nu=0: Cartesian slab
        # particles on the normalised radius rho = r / R in [0, 1], nu=2 (sphere),
        # along the last axis of shape (n_x, n_r)
        self.rf = np.linspace(0.0, 1.0, nr + 1)
        self.rc = 0.5 * (self.rf[:-1] + self.rf[1:])
        self.w_shell = self.rf[1:] ** 3 - self.rf[:-1] ** 3           # volume fractions, sum 1
        self.Gr, _ = construct_grad((nx, nr), self.rf, self.rc, bc=(zero, zero), axis=1)
        self.Dr = construct_div((nx, nr), self.rf, nu=2, axis=1)

    # -- state ----------------------------------------------------------------
    def fields(self, y):
        """c_e (mol/m3), phi_e, phi_s (V), surface and shell stoichiometries."""
        Y = np.asarray(y).reshape(self.nx, self.m)
        return Y[:, 0] * self.P["ce0"], Y[:, 1], Y[:, 2], Y[:, 3], Y[:, 4:]

    def ocp(self, x):
        """U_k at stoichiometry ``x`` per cell (``P["ocp_n"]`` in the negative, ``P["ocp_p"]`` in the positive)."""
        return np.where(self.neg, self.P["ocp_n"](x, self.P["Un_coef"]), self.P["ocp_p"](x, self.P["Up_coef"]))

    def initial(self):
        """Uniform c_e0 and 100 % SOC stoichiometries; potentials at rest with phi_s,n = 0."""
        P = self.P
        Un, Up = P["ocp_n"](P["xn100"], P["Un_coef"]), P["ocp_p"](P["xp100"], P["Up_coef"])
        Y = np.zeros((self.nx, self.m))
        Y[:, 0] = 1.0
        Y[:, 1] = -Un
        Y[:, 2] = np.where(self.pos, Up - Un, 0.0)
        Y[:, 3:] = np.where(self.neg, P["xn100"], np.where(self.pos, P["xp100"], 0.0))[:, None]
        return Y

    def current(self, y):
        """Volumetric transfer current J (A/m3) per cell, eq. 15 at alpha = 0.5 times
        ``bv_factor`` / 2 (Table I: J = a j0 sinh(F eta / 2RT) with the factor)."""
        ce, phe, phs, xs_surf, _ = self.fields(y)
        cm = self.cmax
        j0 = self.mk * np.sqrt(ce * cm * xs_surf * cm * (1.0 - xs_surf))           # eq. 19
        eta = phs - phe - self.ocp(xs_surf)
        return np.where(self.el, self.P["bv_factor"] * self.a * j0 * np.sinh(0.5 * self.fRT * eta), 0.0)

    # -- residual -------------------------------------------------------------
    def residual(self, y, hist, coef, I):
        """Scaled residual, shape (n_x, 4 + n_r).

        ``hist`` holds the previous states, ``coef`` = (c_new, c_old, c_older) the
        step coefficients of the time derivative (already divided by h).
        """
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._residual(y, hist, coef, I)

    def _residual(self, y, hist, coef, I):
        P, nx = self.P, self.nx
        Y = y.reshape(nx, self.m)
        ce, phe, phs, xsurf, xs = self.fields(Y)
        dY = coef[0] * Y + sum(c * h for c, h in zip(coef[1:], hist))
        dce, dxs = dY[:, 0] * P["ce0"], dY[:, 4:]
        J = self.current(Y)
        js = np.where(self.el, J / np.where(self.el, self.a * F_CONST, 1.0), 0.0)   # mol/(m2 s) out of the particle
        # electrolyte: salt flux and ionic current on the faces (zero on both collectors)
        w = self.dx
        Kd = np.zeros(nx + 1)
        Kk = np.zeros(nx + 1)
        Kd[1:-1] = _harmonic(w, self.epsb * P["d_e"](ce, P))
        Kk[1:-1] = _harmonic(w, self.epsb * P["sigma_e"](ce, P))
        N = -Kd * (self.Gx @ ce)
        if self.ce_right == "dirichlet":        # defect: c_e = c_e0 at x = L
            Kd_L = self.epsb[-1] * P["d_e"](ce[-1], P)
            N[-1] = -Kd_L * (P["ce0"] - ce[-1]) / (0.5 * w[-1])
        psi = phe - self.beta * np.log(ce)
        ie = -Kk * (self.Gx @ psi)
        r_ce = self.eps * dce + self.Dx @ N - (1 - P["tplus"]) * J / F_CONST
        r_phe = self.Dx @ ie - J
        # solid current: -sigma dphi_s/dx inside each electrode, i_app on both collectors
        isf = -self.sig_f * (self.Gx @ phs)
        isf[0] = isf[-1] = I
        r_phs = np.where(self.sep, phs, (self.Dx @ isf + J) * self.L / self.i_ref)
        # gauge phi_s,n(x = 0) = 0 replaces the first solid-charge row (the charge rows sum to an identity)
        r_phs[0] = self.face_phi_s(phs, I)[0]
        # particles: flux in rho per unit c_max, zero at the centre, j_s/(c_max R) at the surface
        q = (-(self.Ds / self.Rk ** 2)[:, None] * (self.Gr @ xs.ravel()).reshape(nx, self.Nr + 1))
        q[:, -1] = self.js_factor * js / (self.cmax * self.Rk)
        r_xs = np.where(self.sep[:, None], xs, dxs + (self.Dr @ q.ravel()).reshape(nx, self.Nr))
        if self.surface == "face":
            g = -self.Rk * js / (self.Ds * self.cmax)          # outward dx_s/drho at the surface
            x_face = xs[:, -1] + (1.0 - self.rc[-1]) * g          # last shell plus half a shell of the exact gradient
            r_surf = np.where(self.el, xsurf - x_face, xsurf)
        else:                                                   # defect: the last shell centre
            r_surf = np.where(self.el, xsurf - xs[:, -1], xsurf)
        out = np.empty((nx, self.m))
        out[:, 0] = r_ce * self.L * F_CONST / (self.i_ref * P["ce0"]) * 1e-3
        out[:, 1] = r_phe * self.L / self.i_ref
        out[:, 2] = r_phs
        out[:, 3] = r_surf
        out[:, 4:] = r_xs
        return out

    # -- outputs --------------------------------------------------------------
    def voltage(self, y, I):
        """V = phi_s(x = L) - phi_s(x = 0) from the collector face values (reading A3)."""
        v_0, v_L = self.face_phi_s(self.fields(y)[2], I)
        return float(v_L - v_0)

    def face_phi_s(self, phs, I):
        """phi_s on the two collector faces: the end cell plus half a cell of the
        exact gradient -i_app/sigma (the same two-term form as the particle surface)."""
        P = self.P
        return (phs[0] + 0.5 * self.dx[0] * I / P["sig_n"],
                phs[-1] - 0.5 * self.dx[-1] * I / P["sig_p"])

    def ce_min(self, y):
        """Smallest cell value of c_e (mol/m3)."""
        return float(self.fields(y)[0].min())

    def salt(self, y):
        """Salt per unit area, sum of eps c_e dx (mol/m2)."""
        return float(np.sum(self.eps * self.dx * self.fields(y)[0]))

    def lithium(self, y, electrode):
        """Lithium in the particles of one electrode per unit area (mol/m2)."""
        xs = self.fields(y)[4]
        m = self.neg if electrode == "n" else self.pos
        return float(np.sum((self.act * self.cmax * self.dx)[m] * (xs[m] @ self.w_shell)))

    # -- one implicit step ----------------------------------------------------
    def step(self, hist, h, h_prev, I, fresh=False, tol=1e-11):
        """One implicit step of size ``h`` from ``hist`` = [y_n, y_{n-1}] (y_{n-1} unused
        for backward Euler). The factorised NumJac Jacobian is reused while
        ``(h, omega, I)`` is unchanged and every iteration contracts by 0.3 or better;
        ``fresh=True`` refactorises at every iteration (plain Newton)."""
        if h_prev is None or self.scheme == "BE":
            coef, hs, key = (1.0 / h, -1.0 / h), [hist[0]], (h, None, I)
        else:
            w = h / h_prev
            coef = ((1 + 2 * w) / ((1 + w) * h), -(1 + w) / h, w * w / ((1 + w) * h))
            hs, key = [hist[0], hist[1]], (h, w, I)
        if key != self._key:
            self._lu, self._key = None, key
        fun_r = lambda z: self.residual(z, hs, coef, I)
        track = {"x": None, "step": None}

        def fun(z):
            refresh = fresh or self._lu is None
            if track["x"] is not None:
                s = float(np.max(np.abs(z - track["x"])))
                if track["step"] is not None and s > 0.3 * track["step"]:
                    refresh = True
                track["step"] = s
            track["x"] = z.copy()
            if refresh:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    g, jac = self.numjac(fun_r, z)
                if not np.all(np.isfinite(jac.data)):
                    raise FloatingPointError("non-finite Jacobian")
                try:
                    self._lu = splu(jac)
                except RuntimeError as err:      # singular at a trial point: newton shortens the step
                    raise FloatingPointError(str(err)) from err
                self.n_fact += 1
                return g, self._lu
            return fun_r(z), self._lu

        for attempt in range(2):
            try:
                # first attempt guarded full steps; the retry refactorises every iteration
                # and uses the natural monotonicity test (far from the root at a current jump)
                sol = newton(fun, hist[0], tol=tol, maxfev=60 if attempt == 0 else 200, solver="splu",
                             damping="guarded" if attempt == 0 else "monotone")
                if sol.success:
                    return sol.x
                self.failures.append(sol.message)
            except (ValueError, FloatingPointError) as err:      # NewtonBreakdown is a ValueError
                self.failures.append(str(err).split(":")[0])
            self._lu, track["x"], track["step"] = None, None, None
            fresh = True
        raise RuntimeError(f"newton failed for h = {h:.4g} s at I = {I:.4g} A/m2: {self.failures[-1]}")

    # -- marches --------------------------------------------------------------
    @staticmethod
    def ramp(dt, n=8):
        """Steps dt 2^-n, dt 2^-n, dt 2^-(n-1), ..., dt/2 (they sum to dt), then dt."""
        return [dt * 2.0 ** (-n)] + [dt * 2.0 ** (j - n) for j in range(n)]

    def march(self, I, dt, y0=None, nodes=(), v_cut=None, ce_floor=None, t_end=None,
              fresh=False, record=True):
        """Galvanostatic march at current density ``I`` (A/m2) from ``y0`` (default the
        initial state), with the ramp of :meth:`ramp` so that multiples of ``dt`` are
        step ends.

        The march ends at ``t_end`` or at an event: V reaching ``v_cut`` or the
        smallest c_e reaching ``ce_floor``. The step that crosses the level is redone
        with the step size h* that puts the quantity exactly on it (a root in h* by
        ``find_roots``, each evaluation one implicit step); no interpolation.

        Returns
        -------
        dict
            ``t``, ``V``, ``ce_min`` (step ends from t = 0), ``nodes`` (state at each
            requested node), ``event`` (``"v_cut"``, ``"ce_floor"`` or ``"t_end"``),
            ``t_event``, ``y`` (final state), ``steps``.
        """
        y = self.initial() if y0 is None else np.asarray(y0).reshape(self.nx, self.m)
        self._lu, self._key = None, None
        steps = self.ramp(dt)
        t, hist, hp, k = 0.0, [y, y], None, 0
        out = {"t": [0.0], "V": [self.voltage(y, I)], "ce_min": [self.ce_min(y)], "nodes": {},
               "event": "t_end", "steps": 0}
        while True:
            h = steps[k] if k < len(steps) else dt
            if t_end is not None and t + h > t_end * (1 + 1e-12):
                h = t_end - t
            yn = self.step(hist, h, hp, I, fresh)
            level = None
            if v_cut is not None and self.voltage(yn, I) < v_cut:
                level = ("v_cut", lambda z: self.voltage(z, I) - v_cut)
            elif ce_floor is not None and self.ce_min(yn) < ce_floor:
                level = ("ce_floor", lambda z: self.ce_min(z) - ce_floor)
            if level is not None:
                name, g = level
                res = find_roots(lambda s: g(self.step(hist, s, hp, I, fresh)), 1e-9 * h, h,
                                 n_scan=2, xtol=1e-12 * max(t, 1.0))
                if len(res["roots"]) != 1:
                    raise RuntimeError(f"{len(res['roots'])} event roots in the last step: {res['message']}")
                hs = float(res["roots"][0])
                yn = self.step(hist, hs, hp, I, fresh)
                t += hs
                out["event"], out["t_event"] = name, t
            else:
                t += h
                k += 1
                hist, hp = [yn, hist[0]], h
            out["steps"] += 1
            y = yn
            if record:
                out["t"].append(t)
                out["V"].append(self.voltage(y, I))
                out["ce_min"].append(self.ce_min(y))
            for nd in nodes:
                if abs(t - nd) <= 1e-9 * nd:
                    out["nodes"][nd] = y.copy()
            if level is not None or (t_end is not None and t >= t_end * (1 - 1e-12)):
                break
        out["y"] = y
        out["t_end"] = t
        for key in ("t", "V", "ce_min"):
            out[key] = np.array(out[key])
        return out
