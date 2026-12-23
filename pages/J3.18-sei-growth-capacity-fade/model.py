"""SEI growth by solvent diffusion as a moving-boundary problem, on pymrm operators.

The page's model (EQUATIONS E15-E19): the solvent diffuses through a layer of thickness s(t), is
consumed at the graphite-SEI face at the first-order rate k c_b, and the new solid formed there
pushes the layer outward (CHOSEN, Pinson Fig. 1) carrying the solvent it holds (Ploehn eq. 10's
c_S dL/dt term). In the scales of the page (length D/k, time D/(eps k^2), concentration c_eq,
eps = V c_eq) the layer is mapped on xi in [0, 1] (Landau transformation; xi = 0 the reacting face)
and the conservative form

    d/dt (s a c) + d/dxi [ c_b (1 - xi a / a1) c - a / (eps s) dc/dxi ] = 0

is discretised by finite volumes: exact shell weights for the accumulation, central face values
for the convective term, the operator's face gradient for the diffusive one. The unknowns of one
implicit step are the cell values, the face value c_b and ln s (a bordered system); the bordered
Jacobian is assembled from ``pymrm.NumJac`` blocks and solved by ``pymrm.newton`` with a ``splu``
factorisation that is reused while the iteration contracts. Time is variable-step BDF2 (backward
Euler first) on a geometric grid of t^.

``SimilarityBVP`` solves Ploehn's similarity problem (eqs. 18-21 in eta = z / L) on the same
operators and finds the growth constant lambda from the Stefan condition with
``pymrm.checks.find_roots``. Nothing here loads data or plots.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import block_array, csc_array
from scipy.sparse.linalg import splu, spsolve
from pymrm import (NumJac, compute_boundary_values, construct_convflux_upwind, construct_div,
                   construct_grad, interp_cntr_to_stagg, newton)
from pymrm.checks import find_roots

T0_HAT = 1e-4          # start of every march in t^ (CHOSEN; the C4 state is exact there to O(eps^2 s))


def _shell_factor(y1, y2, nu):
    """Exact (1/(nu+1)) [(1+y2)^(nu+1) - (1+y1)^(nu+1)] / (y2 - y1), written without cancellation."""
    if nu == 0:
        return np.ones_like(np.asarray(y1 + y2, dtype=float))
    if nu == 1:
        return 1.0 + 0.5 * (y1 + y2)
    if nu == 2:
        return 1.0 + (y1 + y2) + (y1 * y1 + y1 * y2 + y2 * y2) / 3.0
    raise ValueError("nu must be 0, 1 or 2")


class SEILayer:
    """The growing SEI layer of the page (planar, or a cylindrical or spherical shell), one implicit step at a time.

    The cell unknown is the solvent deficit w = 1 - c^ (c^ = c / c_eq), so that the gradients, which are
    of the size of s^ at early times, are differenced from small numbers and keep their relative precision.

    Parameters
    ----------
    eps : float
        eps = c_eq V, the solvent concentration times the SEI molar volume.
    n : int
        Finite-volume cells in xi.
    nu : {0, 1, 2}
        0 planar (Pinson's constant area), 1 a cylinder, 2 a sphere (the page's particle), of radius ``Rhat`` (in D/k).
    Rhat : float
        Particle radius R k / D (ignored for nu = 0).
    growth : {"outward", "inward"}
        Outward: the new solid forms at r = R and pushes the layer out (the page's choice).
        Inward: the reacting face moves into the graphite (break row of the curvature law).
    transient : bool
        False drops the accumulation, the solid convection and the filling term: the eps -> 0
        (quasi-steady) limit, Pinson's eqs. [1]-[3] on a plane and C5 on a sphere.
    fill : float
        1 keeps the solvent carried by the new solid (the eps c_b^2 term of the reacting-face
        condition); 0 drops it (break row).
    conv : {"central", "upwind"}
        Face values of the convective term (upwind is first order: break row).
    scheme : {"BDF2", "BE"}
        Time scheme (BE: backward Euler at every step, first order: break row).
    tol : float
        newton step tolerance on the scaled unknowns (w and w_b by the deficit's size, ln s^ as is).
    """

    # codehealth: allow params -- the solvent fraction, the grid, the geometry (nu, R^, direction) and four switches of the model and method
    def __init__(self, eps, n=40, nu=0, Rhat=math.inf, growth="outward", transient=True, fill=1.0,
                 conv="central", scheme="BDF2", tol=1e-12):
        self.eps, self.n, self.nu, self.Rhat = float(eps), int(n), int(nu), float(Rhat)
        self.growth, self.transient, self.fill = growth, bool(transient), float(fill)
        self.conv, self.scheme, self.tol = conv, scheme, tol
        if nu == 0:
            self.Rhat = math.inf
        self._build_operators()

    # -- operators, assembled once ------------------------------------------
    def _build_operators(self):
        n = self.n
        self.xf = np.linspace(0.0, 1.0, n + 1)
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        self.dxi = np.diff(self.xf)
        # Deficit w = 1 - c^. xi = 0 (reacting face): w = w_b = 1 - c_b, an unknown passed through shapes_d
        # (d = 1 is the coefficient on it, pitfall P5); xi = 1 (SEI-electrolyte face): c = c_eq (Pinson's c,
        # Ploehn eq. 16), so w = 0. Both Dirichlet: a dw/dn + b w = d with the outward normal, a = 0.
        self.bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 0.0, "b": 1.0, "d": 0.0})
        G, Gb0, _ = construct_grad((n, 1), self.xf, self.xc, bc=self.bc, shapes_d=((1, 1), None))
        self.G = G                                              # face gradient d w / d xi from the cells
        self.g_b = Gb0.toarray().ravel()                        # ... from w_b (unit coefficient)
        self.Div = construct_div((n, 1), self.xf, nu=0)         # nu = 0: xi is Cartesian; the shell geometry
        #                                                         enters through a(xi) and the exact cell weights
        if self.conv == "upwind":
            Cf, Cb0, _ = construct_convflux_upwind((n, 1), self.xf, self.xc, bc=self.bc, v=1.0,
                                                   shapes_d=((1, 1), None))
            self.Cf, self.c_b = Cf, Cb0.toarray().ravel()       # upwind face values of w (unit velocity)
        else:
            # central: interior faces from the linear interpolation of the cell centres, end faces the
            # Dirichlet values (w_b at xi = 0, 0 at xi = 1)
            M = interp_cntr_to_stagg(np.eye(n), self.xf, self.xc)
            M[0, :], M[-1, :] = 0.0, 0.0
            self.Cf = csc_array(M)
            self.c_b = np.zeros(n + 1)
            self.c_b[0] = 1.0
        self.numjac_cells = NumJac((n, 1), axes_diagonals=[0])          # the cell block, tridiagonal
        self.numjac_border = NumJac(shape_in=(2,), shape_out=(n + 2,))   # two border columns, dense (n+2) x 2
        self.G0 = self.G[[0], :].toarray()                              # face-0 gradient row (bc row against the cells)

    # -- geometry -------------------------------------------------------------
    def geometry(self, s):
        """Face areas a(xi_f), cell weights W_i (the integral of s^ a over the cell), the SEI volume per
        unit graphite area, the convective factor on the faces and the reacting-face area a0."""
        u = 0.0 if math.isinf(self.Rhat) else s / self.Rhat
        xf, nu = self.xf, self.nu
        if self.growth == "outward":
            y = u * xf                                           # r / R - 1 on the faces
            vol = s * float(_shell_factor(0.0, u, nu))
            a_f = (1.0 + y) ** nu
            a1, a0 = (1.0 + u) ** nu, 1.0
            convfac = 1.0 - xf * a_f / a1                        # solid velocity minus mesh velocity, times a / c_b
        else:
            y = -u * (1.0 - xf)
            vol = s * float(_shell_factor(-u, 0.0, nu))
            a_f = (1.0 + y) ** nu
            a0 = (1.0 - u) ** nu
            convfac = a_f * (1.0 - xf)                           # resting solid, mesh moving inward
        W = s * self.dxi * _shell_factor(y[:-1], y[1:], nu)
        return {"a_f": a_f, "W": W, "vol": vol, "convfac": convfac, "a0": a0, "u": u}

    # -- kinetics -------------------------------------------------------------
    def rate(self, cb):
        """Reaction rate per unit graphite area over its value at c = c_eq, for c^ = cb at the reacting face: first
        order (Pinson's assumption). A subclass that returns another function of cb, with rate(1) = 1, changes the
        kinetics everywhere: the reacting-face row, the volume row, the solid velocity and the quadrature companion
        read it here. k is then the rate at c_eq divided by c_eq. The march still starts from the first-order state
        at t^ = 1e-4, where c^ is within about 1e-4 of 1."""
        return cb

    # -- residual -------------------------------------------------------------
    def split(self, z):
        """(w, w_b, s^) from the unknowns (w, w_b, ln s^); c_b = 1 - w_b."""
        return z[: self.n], z[self.n], math.exp(z[self.n + 1])

    def fluxes(self, w, wb, s, geo):
        """Face gradient of w and the total solvent flux on the faces (relative to the moving mesh).
        w_b enters as itself, never as 1 - c_b, which would lose its digits at early times."""
        gw = self.G @ w + self.g_b * wb
        diff = geo["a_f"] / (self.eps * s) * gw                 # -a/(eps s) dc/dxi = +a/(eps s) dw/dxi
        if not self.transient:
            return gw, diff
        wf = self.Cf @ w + self.c_b * wb
        return gw, self.rate(1.0 - wb) * geo["convfac"] * (1.0 - wf) + diff

    def residual(self, z, hist, coef):
        """Rows: n cells (the conservative form times eps), the reacting-face condition, the volume ODE."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            w, wb, s = self.split(z)
            cb = 1.0 - wb
            geo = self.geometry(s)
            gw, F = self.fluxes(w, wb, s, geo)
            rc = self.Div @ F
            if self.transient:                                   # d/dt (W c) = d/dt W - d/dt (W w), BDF2
                acc = coef[0] * (geo["W"] - geo["W"] * w)
                for k, hq in enumerate(hist):
                    acc = acc + coef[k + 1] * (hq["W"] - hq["Ww"])
                rc = rc + acc / self.dxi
            # at xi = 0: D dc/dr = r (1 + eps c_b), scaled: (1/s) dc/dxi = r + fill eps r c_b, r = c_b at first order
            r = self.rate(cb)
            rb = (self.fill * self.eps * r * cb if self.transient else 0.0) + r + gw[0] / s
            rv = coef[0] * geo["vol"] - geo["a0"] * r            # d vol / dt^ = a0 r (lithium lost)
            for k, hq in enumerate(hist):
                rv = rv + coef[k + 1] * hq["vol"]
        return np.concatenate((self.eps * rc, [rb, rv]))

    def jacobian(self, z, hist, coef):
        """Bordered Jacobian: the cell block by NumJac (tridiagonal), the two border columns by NumJac
        (dense), the reacting-face row against the cells from the gradient operator's face-0 row."""
        n = self.n
        w, zb = z[:n], z[n:].copy()
        g0 = self.residual(z, hist, coef)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            _, A = self.numjac_cells(lambda ww: self.residual(np.concatenate((ww.ravel(), zb)), hist, coef)[:n].reshape(-1, 1),
                                     w.reshape(-1, 1))
            _, B = self.numjac_border(lambda b: self.residual(np.concatenate((w, b)), hist, coef), zb, f_value=g0)
        C = csc_array(np.vstack((self.G0 / math.exp(zb[1]), np.zeros((1, n)))))
        J = block_array([[A, B[:n, :]], [C, B[n:, :]]], format="csc")
        if not np.all(np.isfinite(J.data)):
            raise FloatingPointError("non-finite Jacobian")
        return g0, J

    # -- one step ---------------------------------------------------------------
    def _coef(self, h, h_prev):
        if h_prev is None or self.scheme == "BE":
            return (1.0 / h, -1.0 / h), 1
        r = h / h_prev
        return ((1 + 2 * r) / ((1 + r) * h), -(1 + r) / h, r * r / ((1 + r) * h)), 2

    def _factorise(self, z, hs, coef):
        """Residual and splu factorisation of the bordered Jacobian at z."""
        g, J = self.jacobian(z, hs, coef)
        try:
            lu = splu(J)
        except RuntimeError as err:                  # singular at a trial point: newton shortens the step
            raise FloatingPointError(str(err)) from err
        return g, lu

    def _chord(self, z, hs, coef, track):
        """The newton callback: the factorisation is reused while each step contracts by 0.3 or better."""
        st = float(np.max(np.abs(z - track["x"]))) if track["x"] is not None else None
        stale = st is not None and track["step"] is not None and st > 0.3 * track["step"]
        track["step"], track["x"] = st, z.copy()
        if track["lu"] is None or stale:
            g, track["lu"] = self._factorise(z, hs, coef)
            return g, track["lu"]
        return self.residual(z, hs, coef), track["lu"]

    def step(self, z_guess, hist, h, h_prev):
        """One implicit step of size h. ``hist`` = [state n, state n-1] as dicts of W, W w and vol.
        The Jacobian is factorised at the first iterate and reused while each step contracts by 0.3
        or better, otherwise refactorised."""
        coef, nh = self._coef(h, h_prev)
        hs = hist[:nh]
        track = {"x": None, "step": None, "lu": None}
        ws = max(abs(z_guess[self.n]), 1e-12)                 # typical size of the deficit (scale, pitfall P7)
        scale = np.concatenate((np.full(self.n + 1, ws), [1.0]))
        sol = newton(lambda z: self._chord(z, hs, coef, track), z_guess, tol=self.tol, maxfev=60, solver="splu", scale=scale)
        if not sol.success:
            raise RuntimeError(f"newton failed at h = {h:.3g}: {sol.message}")
        return sol.x, coef, hs

    # -- march ----------------------------------------------------------------
    def initial_state(self, s0):
        """Cell means of the C4 deficit at s0 (planar; at t^ = 1e-4 the curvature terms are of relative size 1e-8)."""
        from closed_form import pert_rate
        _, Gp, bp = pert_rate(s0, self.eps)
        za, zb = 1.0 - self.xf[:-1], 1.0 - self.xf[1:]
        m1, m3 = 0.5 * (za + zb), 0.25 * (za ** 2 + zb ** 2) * (za + zb)
        w = s0 * m1 / (1 + s0) - self.eps * (Gp * m3 / 6 + bp * m1)
        geo = self.geometry(s0)
        # w_b from the reacting-face condition at these cells: fill eps c_b^2 + c_b + (G0 w + g_b (1 - c_b)) / s0 = 0
        a = self.fill * self.eps if self.transient else 0.0
        b = 1.0 - self.g_b[0] / s0
        cc = (float((self.G0 @ w)[0]) + self.g_b[0]) / s0
        cb = (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a) if a > 0 else -cc / b
        z = np.concatenate((w, [1.0 - cb, math.log(s0)]))
        return z, {"W": geo["W"], "Ww": geo["W"] * w, "vol": geo["vol"]}

    @staticmethod
    def schedule(targets, m, t0=T0_HAT):
        """Step ends: between consecutive targets a, b, m * max(1, round(10 log10(b / a))) geometric steps,
        so every target is a step end and doubling m halves every step in ln t^."""
        pts, a = [t0], t0
        for b in sorted(targets):
            k = m * max(1, int(round(10 * math.log10(b / a))))
            pts.extend(a * (b / a) ** (np.arange(1, k + 1) / k))
            pts[-1] = b
            a = b
        return np.array(pts)

    def companions(self, z, coef, hs):
        """Round-off companions of one solved step: the discrete solvent balance (sum of the cell rows plus the
        two boundary fluxes, relative to the reacting-face flux; 0 for the quasi-steady mode) and the gap between
        vol and the BDF2 quadrature of a0 rate(c_b) (relative to vol). Also returns the history entry of the step."""
        w, wb, s = self.split(z)
        geo = self.geometry(s)
        bal = 0.0
        if self.transient:
            with np.errstate(over="ignore", invalid="ignore"):
                _, F = self.fluxes(w, wb, s, geo)
            acc = coef[0] * (geo["W"].sum() - (geo["W"] * w).sum())
            acc += sum(cf * (hq["W"].sum() - hq["Ww"].sum()) for cf, hq in zip(coef[1:], hs))
            bal = abs(acc + F[-1] - F[0]) / abs(F[0])
        vq = (geo["a0"] * self.rate(1.0 - wb) - sum(cf * hq["vol"] for cf, hq in zip(coef[1:], hs))) / coef[0]
        quad = abs(vq - geo["vol"]) / geo["vol"]
        return bal, quad, {"W": geo["W"], "Ww": geo["W"] * w, "vol": geo["vol"]}

    @staticmethod
    def _guess(z, z_prev, ts, i):
        """The last solved state with ln s^ extrapolated linearly in ln t^."""
        guess = z.copy()
        if z_prev is not None:
            guess[-1] = z[-1] + (z[-1] - z_prev[-1]) * math.log(ts[i] / ts[i - 1]) / math.log(ts[i - 1] / ts[i - 2])
        return guess

    def march(self, targets, m=16, s0=None):
        """March from t^ = 1e-4 through every target. Returns s^, vol, c_b at the targets and the largest
        round-off companions over all steps (see ``companions``)."""
        from closed_form import s_pert
        s0 = float(s_pert(self.eps, [T0_HAT])[0]) if s0 is None else s0
        ts = self.schedule(targets, m)
        z, h0 = self.initial_state(s0)
        hist, out, want = [h0], {}, set(float(t) for t in targets)
        bal, quad, z_prev, h_prev = 0.0, 0.0, None, None
        for i in range(1, len(ts)):
            h = ts[i] - ts[i - 1]
            z_new, coef, hs = self.step(self._guess(z, z_prev, ts, i), hist, h, h_prev)
            b, q, entry = self.companions(z_new, coef, hs)
            bal, quad = max(bal, b), max(quad, q)
            hist = [entry] + hist[:1]
            z_prev, z, h_prev = z, z_new, h
            if float(ts[i]) in want:
                out[float(ts[i])] = (math.exp(z[-1]), entry["vol"], 1.0 - z[self.n])
        tt = sorted(out)
        col = lambda k: np.array([out[t][k] for t in tt])          # noqa: E731
        return {"t": np.array(tt), "s": col(0), "vol": col(1), "cb": col(2),
                "balance": bal, "quadrature": quad, "steps": len(ts) - 1}


class SimilarityBVP:
    """Ploehn's similarity problem (eqs. 18-21) in eta = z / L in [0, 1] on pymrm operators:
    c'' + 2 lambda^2 eta c' = 0, written as c'' + 2 lambda^2 [(eta c)' - c] = 0, with c(0) = 1 (eq. 20)
    and c(1) = 0 (eq. 19); lambda from the Stefan row stefan_factor * lambda^2 + eps c'(1) = 0
    (Ploehn eqs. 13-15 with c_S(L) = 0; the factor is 2)."""

    def __init__(self, n, conv="central", stefan_factor=2.0):
        self.n, self.conv, self.stefan_factor = int(n), conv, float(stefan_factor)
        n = self.n
        self.xf = np.linspace(0.0, 1.0, n + 1)
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        # eta = 0 (SEI-electrolyte face): c = 1; eta = 1 (carbon-SEI face): c = 0. Dirichlet, a = 0.
        self.bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 0.0, "b": 1.0, "d": 0.0})
        G, gb = construct_grad((n, 1), self.xf, self.xc, bc=self.bc)
        self.Div = construct_div((n, 1), self.xf, nu=0)          # nu = 0: Ploehn's planar layer
        self.L, self.l_bc = self.Div @ G, (self.Div @ gb).toarray().ravel()
        ef = self.xf.reshape(-1, 1)
        if conv == "upwind":
            Cf, cbc = construct_convflux_upwind((n, 1), self.xf, self.xc, bc=self.bc, v=ef)
            self.K, self.k_bc = self.Div @ Cf, (self.Div @ cbc).toarray().ravel()
        else:
            M = interp_cntr_to_stagg(np.eye(n), self.xf, self.xc)
            M[0, :], M[-1, :] = 0.0, 0.0
            fb = np.zeros(n + 1)
            fb[0] = 1.0                                            # c = 1 at eta = 0 (the eta c flux is 0 there anyway)
            self.K = self.Div @ csc_array(ef * M)
            self.k_bc = self.Div @ (ef.ravel() * fb)
        self.I = csc_array(np.eye(n))

    def profile(self, lam):
        """Cell values of c for a given lambda (the BVP is linear in c)."""
        A = self.L + 2 * lam * lam * (self.K - self.I)
        rhs = -(self.l_bc + 2 * lam * lam * self.k_bc)
        return spsolve(A, rhs)

    def stefan(self, lam, eps):
        """Stefan residual with the face gradient at eta = 1 read under the same bc (compute_boundary_values)."""
        c = self.profile(lam)
        _, g1 = compute_boundary_values(c.reshape(-1, 1), self.xf, self.xc, self.bc[1], bound_id=1)
        return self.stefan_factor * lam * lam + eps * float(np.ravel(g1)[0])

    def growth_constant(self, eps):
        """lambda from find_roots on [0.5, 2] sqrt(eps/2), exactly one root required."""
        q = math.sqrt(eps / 2.0)
        r = find_roots(lambda lam: self.stefan(lam, eps), 0.5 * q, 2.0 * q, n_scan=16, xtol=1e-15)["roots"]
        if len(r) != 1:
            raise ValueError(f"similarity BVP: {len(r)} roots for eps = {eps}")
        return float(r[0])
