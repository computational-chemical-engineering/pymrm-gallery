"""Porous electrode of Biesheuvel and Bazant (2010) for page J3.32: the full model, two constant-salt lines and the studies.

Everything is dimensionless: x over the electrode thickness, time over L_e^2/D_e, concentration over the
initial one, potential over k_B T/e. ``D`` is the potential drop over the diffuse layer, positive for the
negative electrode of the paper, so that the double-layer charge ``q`` and salt ``w`` are both positive.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.sparse import block_array, csc_array, csr_array, diags_array, eye_array

from pymrm import compute_boundary_values, construct_div, construct_grad, newton
from pymrm.checks import find_roots

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)   # SDIRK2, L-stable and stiffly accurate
N_AV = 6.02214076e23


@dataclass(frozen=True)
class Case:
    """One electrode and one voltage step; the last five fields exist for the break table.

    Parameters
    ----------
    eps : float
        Debye length over pore thickness, Eq. 15.
    phi1 : float
        Electrode potential (negative).
    p, d, L : float
        Porosity, ``d_sdl`` and diffusion-layer thickness over electrode thickness.
    delta : float
        Stern-layer thickness over Debye length (0: no Stern layer).
    wall : bool
        Add conduction along the pore walls (the page's addition).
    q_sign, wall_factor : float
        Sign of the charge and size of the excess in the wall terms.
    salt_storage : float
        Factor on the salt taken up by the double layers.
    scheme : str
        ``"sdirk2"`` or ``"euler"`` (implicit Euler).
    """

    eps: float = 0.121
    phi1: float = -10.0
    p: float = 0.5
    d: float = 1.0
    L: float = 1.0
    delta: float = 0.0
    wall: bool = False
    q_sign: float = 1.0
    wall_factor: float = 1.0
    salt_storage: float = 1.0
    scheme: str = "sdirk2"

    @property
    def Bi(self):
        """Biot number, Eq. 17."""
        return self.d / (self.p * self.L)


# ---------------------------------------------------------------- closed forms

def charge(c, D):
    """Double-layer charge per wall area, Eq. A12 (positive for D > 0)."""
    return 2.0 * np.sqrt(c) * np.sinh(D / 2)


def salt(c, D):
    """Salt taken up by the double layer per wall area, Eq. A13."""
    return 4.0 * np.sqrt(c) * np.sinh(D / 4) ** 2


def constants(lambda_B=0.72e-9, C=10.0, p=0.5, a=2e7):
    """Debye length (m), pore thickness, eps and beta from the printed inputs (p. 8 and p. 13), SI units."""
    lam = 1.0 / np.sqrt(8 * np.pi * lambda_B * N_AV * C)
    h = p / a
    return {"lambda_D": lam, "h_p": h, "eps": lam / h, "beta": 2 * lam / lambda_B}


def salt_group(eps, D):
    """Salt the charged double layers want at the initial concentration, over the salt in the pores."""
    return 4.0 * eps * np.sinh(D / 4) ** 2


def drop_from_group(eps, chi):
    """Diffuse-layer drop at which :func:`salt_group` equals ``chi``."""
    return 4.0 * np.arcsinh(np.sqrt(chi / (4.0 * eps)))


def wall_floor(eps):
    """Concentration ``4 eps^2`` at which ``c + eps (w - q)``, the pore-averaged co-ion content, reaches zero.

    ``w - q = -2 sqrt(c) (1 - exp(-D/2))``, so this is the limit of a strongly charged wall; below it the
    thin-layer excess is no longer small and the wall terms lose their meaning.
    """
    return 4.0 * eps**2


def voltage(D, delta=0.0):
    """Total voltage at equilibrium: diffuse layer plus Stern layer (Eqs. 5 and 6)."""
    return D + 2.0 * delta * np.sinh(D / 2)


def roots(Bi, n):
    """First ``n`` positive roots of ``l tan l = Bi``, one in each interval ``(k pi, (k + 1/2) pi)``."""
    k = np.arange(n) * np.pi
    lo, hi = k.copy(), k + np.pi / 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = mid * np.sin(mid - k) > Bi * np.cos(mid - k)
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return 0.5 * (lo + hi)


def final_charge_ratio(phi1, delta=0.0):
    """Charge of the line with a fixed capacity over the charge of the model, both at equilibrium."""
    D = np.abs(phi1)
    if delta:
        D = find_roots(lambda s: voltage(s, delta) - abs(phi1), 0.0, abs(phi1))["roots"][0]
    return np.abs(phi1) / (2 * np.sinh(D / 2))


def linear_line(t, x, case, n=400):
    """Eq. 18: ``(charge, phi(x))`` of the line with a fixed capacity at the times ``t``."""
    lam = roots(case.Bi, n)
    f = 4 * np.sin(lam) / (2 * lam + np.sin(2 * lam))
    e = np.exp(-np.outer(np.atleast_1d(t) / case.eps, lam**2))
    q = -case.phi1 * (1 - e @ (f * np.sin(lam) / lam))
    return q, case.phi1 * (e * f) @ np.cos(np.outer(lam, np.asarray(x) - 1))


# ---------------------------------------------------------------- grids

def faces(n, length, ratio=40.0):
    """Faces from 0 to ``length``; the widths grow exponentially by ``ratio`` away from 0."""
    return length * np.expm1(np.log(ratio) * np.linspace(0, 1, n + 1)) / (ratio - 1)


def time_grid(eps, t_end, per_decade, marks=(), refine=1, t0=1e-5):  # codehealth: allow params -- grid settings, not physics
    """Geometric step times from ``t0 eps/0.121`` that hit every mark.

    The base steps are laid out once and every step is split in ``refine`` parts, so grids are nested.
    """
    first = t0 * eps / 0.121
    pts = np.array(sorted({first, *[m for m in marks if first < m < t_end], t_end}))
    base = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.ceil(per_decade * np.log10(b / a))))
        base += list(np.geomspace(a, b, k + 1)[:-1])
    base.append(t_end)
    base = np.array(base)
    if refine == 1:
        return base
    s = np.arange(refine) / refine
    head = first * s
    geo = base[1:-1, None] * (base[2:, None] / base[1:-1, None]) ** s
    return np.concatenate([head, geo.ravel(), [t_end]])


class _Blocks:
    """The Jacobian blocks ``div @ diag(f) @ X @ diag(s)`` on one shared sparsity pattern.

    ``div`` and the operators ``X`` are constant, so each block needs only the data of its nonzeros: one
    sparse product with ``f`` and one scaling by columns. ``assemble`` puts four such data vectors (salt
    and charge balance, by ``c`` and ``v``) in one CSC matrix.
    """

    def __init__(self, div, operators):
        rows, M = csr_array(div), div.shape[0]
        pat = csc_array(sum(abs(div) @ abs(X) for X in operators.values()) + eye_array(M, format="csc"))
        pat.sort_indices()
        self.nnz = pat.indices.size
        self.col = np.repeat(np.arange(M), np.diff(pat.indptr))
        self.diagonal = np.flatnonzero(pat.indices == self.col)
        # nonzero k = (i, j) is sum over faces f of div[i, f] f_f X[f, j]: row k of the map is div[i, :] X[:, j]
        self.maps = {name: csc_array(rows[pat.indices].multiply(csr_array(X.T)[self.col]))
                     for name, X in operators.items()}
        code = [csc_array((np.arange(1, self.nnz + 1) + m * self.nnz, pat.indices, pat.indptr), shape=pat.shape)
                for m in range(4)]
        self.full = block_array([code[:2], code[2:]], format="csc")
        self.full.sort_indices()
        self.order = self.full.data.astype(int) - 1

    def __call__(self, name, f, s=None):
        data = self.maps[name] @ f
        return data if s is None else data * s[self.col]

    def assemble(self, blocks, diagonals, h):
        """``[[d0 + h b0, d1 + h b1], [d2 + h b2, d3 + h b3]]`` with diagonal ``d``."""
        data = h * np.concatenate(blocks)
        for m, d in enumerate(diagonals):
            data[m * self.nnz + self.diagonal] += d
        return csc_array((data[self.order], self.full.indices, self.full.indptr), shape=self.full.shape)


# ---------------------------------------------------------------- the full model

class Electrode:
    """Diffusion layer and electrode with charge and salt balances (Eqs. 12 to 14), solved with pymrm.

    The unknowns are ``c`` and ``v`` in ``ns + n`` cells and at the interface x = 0 (last entry); ``v`` is
    the potential in the diffusion layer and ``D`` in the electrode and at the interface. The interface
    pair has no storage: its two equations say that the salt flux and the current are the same on both sides.
    """

    def __init__(self, case, n=80, tol=1e-9, backward_tol=1e-8):
        self.case, self.n, self.ns = case, n, n // 2
        self.newton_options = {"tol": tol, "backward_tol": backward_tol, "stagnation": backward_tol is not None}
        ns, M = self.ns, self.ns + n + 1
        xs = -faces(ns, case.L)[::-1]
        xe = faces(n, 1.0)
        self.xs, self.xe = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (xe[1:] + xe[:-1])
        self.xs_f, self.xe_f, self.he = xs, xe, np.diff(xe)
        fixed = {"a": 0, "b": 1, "d": 1}     # value given: c = 1, phi = 0 at x = -L; the interface value at x = 0
        closed = {"a": 1, "b": 0, "d": 0}    # dc/dx = 0 and dphi/dx = 0 at x = 1, the blocked back side
        Gs, Gs_l, Gs_r = construct_grad((ns,), xs, self.xs, (fixed, fixed), shapes_d=((1,), (1,)))
        Ge, Ge_l, _ = construct_grad((n,), xe, self.xe, (fixed, closed), shapes_d=((1,), (1,)))
        self.G = block_array([[Gs, None, Gs_r], [None, Ge, Ge_l]], format="csc")
        self.g_out = np.concatenate([Gs_l.toarray()[:, 0], np.zeros(n + 1)])   # times the value at x = -L
        self.Me = self._means(electrode_only=True)
        self.M_ = self._means(electrode_only=False)
        self.m_out = np.zeros(ns + n + 2)
        self.m_out[0] = 1.0
        # last row, the interface: flux at the last face of the layer minus flux at the first face of the electrode
        self.div = block_array([[construct_div((ns,), xs), None], [None, construct_div((n,), xe)],
                                [eye_array(1, ns + 1, k=ns), -eye_array(1, n + 1)]], format="csc")
        self.K = np.concatenate([np.full(ns + 1, case.d), np.full(n + 1, case.p)])
        self.el = np.concatenate([np.zeros(ns), np.ones(n + 1)])               # 1 where v is D
        self.store_c = np.concatenate([np.ones(ns), np.full(n, case.p), [0.0]])
        self.store_dl = np.concatenate([np.zeros(ns), np.full(n, case.p * case.eps), [0.0]])
        self.blocks = _Blocks(self.div, {"G": self.G, "M": self.M_, "E": self.Me})
        self.N = M

    def _means(self, electrode_only):
        """Face values by linear interpolation; at x = 0 the interface value itself."""

        def inner(xf, xc):
            w = (xf[1:-1] - xc[:-1]) / np.diff(xc)     # weight of the right cell at each inner face
            return diags_array([np.append(1 - w, 0.0), np.append(0.0, w)], offsets=[-1, 0], shape=(xf.size, xc.size))

        ns, layer = self.ns, 0.0 if electrode_only else 1.0
        return block_array([[layer * inner(self.xs_f, self.xs), None, layer * eye_array(ns + 1, 1, k=-ns)],
                            [None, inner(self.xe_f, self.xe), eye_array(self.n + 1, 1)]], format="csc")

    def start(self):
        """State at t = 0: c = 1, no charge in the double layers; the interface starts at the potential jump."""
        v = np.zeros(self.N)
        v[-1] = 1.0
        return np.concatenate([np.ones(self.N), v])

    def parts(self, y):
        """Potential and its derivatives, double-layer charge and salt with theirs."""
        k = self.case
        c, v = y[:self.N], y[self.N:]
        D = np.where(self.el > 0, v, 0.0)
        r, sh2, ch2, sh4 = np.sqrt(c), np.sinh(D / 2), np.cosh(D / 2), np.sinh(D / 4)
        q, q_c, q_D = 2 * r * sh2, sh2 / r, r * ch2
        w, w_c, w_D = 4 * r * sh4**2, 2 * sh4**2 / r, r * sh2
        phi = v + self.el * (k.phi1 + k.delta * q)
        return c, phi, self.el * k.delta * q_c, 1 + self.el * k.delta * q_D, (q, q_c, q_D), (w, w_c, w_D)

    def fluxes(self, y, jac=False):
        """Salt flux and current per total area at all faces, and the Jacobian blocks of their divergence."""
        k, K = self.case, self.K
        c, phi, phi_c, phi_D, (q, q_c, q_D), (w, w_c, w_D) = self.parts(y)
        gc, gp, cf = self.G @ c + self.g_out, self.G @ phi, self.M_ @ c + self.m_out
        a, b, s, e = np.ones_like(K), 0.0, cf, 0.0
        if k.wall:   # excess ions of the diffuse layers move with their electrochemical potential
            f = k.eps * k.wall_factor
            g = f * k.q_sign
            a, b, s, e = 1 + self.Me @ (f * w / c), self.Me @ (g * q), cf + self.Me @ (f * w), self.Me @ (g * q / c)
        J, I = -K * (a * gc + b * gp), -K * (s * gp + e * gc)
        if not jac:
            return J, I
        Kc, Kp, B = -K * gc, -K * gp, self.blocks
        Jc, JD = B("G", -K * a), np.zeros(B.nnz)
        Ic, ID = B("M", Kp) + B("G", -K * s, phi_c), B("G", -K * s, phi_D)
        if k.wall:
            Jc += B("G", -K * b, phi_c) + B("E", Kc, f * (w_c / c - w / c**2)) + B("E", Kp, g * q_c)
            JD += B("G", -K * b, phi_D) + B("E", Kc, f * w_D / c) + B("E", Kp, g * q_D)
            Ic += B("E", Kp, f * w_c) + B("G", -K * e) + B("E", Kc, g * (q_c / c - q / c**2))
            ID += B("E", Kp, f * w_D) + B("E", Kc, g * q_D / c)
        return J, I, (Jc, JD, Ic, ID)

    def storage(self, y):
        """Salt and charge stored per total volume, with derivatives."""
        c, _, _, _, (q, q_c, q_D), (w, w_c, w_D) = self.parts(y)
        s = self.store_dl
        fs = s * self.case.salt_storage
        return (self.store_c * c + fs * w, s * q), (self.store_c + fs * w_c, fs * w_D, s * q_c, s * q_D)

    def residual(self, y, known, h):
        """Residual and Jacobian of one implicit stage: storage - known + h div(flux) = 0."""
        (S, Q), diagonals = self.storage(y)
        J, I, blocks = self.fluxes(y, jac=True)
        g = np.concatenate([S - known[0] + h * (self.div @ J), Q - known[1] + h * (self.div @ I)])
        return g, self.blocks.assemble(blocks, diagonals, h)

    def _stage(self, y, known, h):
        sol = newton(self.residual, y, args=(known, h), maxfev=60, **self.newton_options)
        if not sol.success:
            raise RuntimeError(f"newton: {sol.message}")
        return sol.x

    def _advance(self, y, store, dt):
        """One implicit stage of length ``dt``: new state, new storage, and what entered the electrode."""
        y = self._stage(y, store, dt)
        S, Q, passed = self._explicit(y, store, dt)
        return y, (S, Q), passed

    def _explicit(self, y, store, dt):
        """Storage after ``dt`` with the fluxes of ``y``, and charge and salt that passed x = 0."""
        J, I = self.fluxes(y)
        S, Q = store[0] - dt * (self.div @ J), store[1] - dt * (self.div @ I)
        S[-1] = Q[-1] = 0.0                       # the interface stores nothing
        return S, Q, dt * np.array([I[self.ns + 1], J[self.ns + 1]])

    def _step(self, y, store, dt):
        """One time step with SDIRK2 or implicit Euler: ``(state, storage, passed)``."""
        if self.case.scheme == "euler":
            return self._advance(y, store, dt)
        y1 = self._stage(y, store, GAMMA * dt)
        S, Q, first = self._explicit(y1, store, (1 - GAMMA) * dt)
        y2, store, second = self._advance(y1, (S, Q), GAMMA * dt)
        return y2, store, first + second

    def march(self, times, keep=()):
        """March over ``times`` (first entry 0) and return the history as a dictionary of arrays.

        ``keep`` lists times whose full states are stored under ``states``. With wall conduction the
        march stops where the concentration falls below :func:`wall_floor` (``complete`` is then False).
        """
        y = self.start()
        store, passed = self.storage(y)[0], np.zeros(2)
        rows, states, keep = [self._outputs(y, passed, start=True)], {}, set(keep)
        floor = wall_floor(self.case.eps) if self.case.wall else 0.0
        for t0, t1 in zip(times[:-1], times[1:]):
            y, store, new = self._step(y, store, t1 - t0)
            passed = passed + new
            rows.append(self._outputs(y, passed))
            if t1 in keep:
                states[t1] = y
            if rows[-1]["cmin"] < floor:
                break
        out = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        return out | {"t": np.asarray(times)[:len(rows)], "states": states, "complete": len(rows) == len(times)}

    def _outputs(self, y, passed, start=False):
        """Charge, salt, mean concentration, current, salt rate, face values, lowest concentration."""
        c, phi, _, _, (q, _, _), (w, _, _) = self.parts(y)
        J, I = self.fluxes(y)
        el = slice(self.ns, self.ns + self.n)
        he, p = self.he, self.case.p
        fixed = {"a": 0, "b": 1}
        bc = [({**fixed, "d": u[-1]}, {"a": 1, "b": 0, "d": 0}) for u in (c, phi)]
        back = [compute_boundary_values(u[el], self.xe_f, self.xe, b)[2] for u, b in zip((c, phi), bc)]
        return {"q": he @ q[el], "w": he @ w[el], "c": he @ c[el], "i": np.nan if start else I[self.ns + 1] / p,
                "js": J[0] / p, "phi0": -phi[-1], "phib": -float(np.squeeze(back[1])), "c0": c[-1],
                "cb": float(np.squeeze(back[0])), "cmin": min(c.min(), float(np.squeeze(back[0]))),
                "wall_ratio": np.max(self.case.eps * w[el] / c[el]),
                "wall_mean": self.case.eps * (he @ (w[el] / c[el])),
                "coion": np.min(c[el] + self.case.eps * (w[el] - q[el])),
                "passed_q": passed[0], "stored_q": p * self.case.eps * (he @ q[el]),
                "passed_s": passed[1],
                "stored_s": p * (he @ (c[el] - 1 + self.case.eps * self.case.salt_storage * w[el]))}

    def profile(self, y):
        """Splines of c and phi in each layer through the cell and face values: ``f(x) -> (c, phi)``."""
        c, phi, *_ = self.parts(y)
        ns, el = self.ns, slice(self.ns, self.ns + self.n)
        fixed, closed = {"a": 0, "b": 1}, {"a": 1, "b": 0, "d": 0}
        S = []
        for u, left in ((c, 1.0), (phi, 0.0)):
            end = compute_boundary_values(u[el], self.xe_f, self.xe, ({**fixed, "d": u[-1]}, closed))[2]
            S.append((CubicSpline(np.r_[self.xs_f[0], self.xs, 0.0], np.r_[left, u[:ns], u[-1]]),
                      CubicSpline(np.r_[0.0, self.xe, 1.0], np.r_[u[-1], u[el], float(np.squeeze(end))])))
        return lambda x: tuple(np.where(x < 0, a(x), b(x)) for a, b in S)


class ConstantSaltLine:
    """Eq. 20 with the resistance of the diffusion layer: the charge balance alone, salt at its initial value.

    The diffusion layer enters as the Robin condition of Eq. 16, ``dphi/dx = Bi phi`` at x = 0.
    """

    def __init__(self, case, n=80):
        self.case, self.n = case, n
        self.xe_f = faces(n, 1.0)
        self.xe = 0.5 * (self.xe_f[1:] + self.xe_f[:-1])
        self.he = np.diff(self.xe_f)
        # x = 0: dphi/dx = Bi phi, outward normal -x, so dphi/dn + Bi phi = 0;  x = 1: dphi/dx = 0
        self.bc = ({"a": 1, "b": case.Bi, "d": 0}, {"a": 1, "b": 0, "d": 0})
        G, _ = construct_grad((n,), self.xe_f, self.xe, self.bc)
        self.G = csc_array(G)
        self.lap = csc_array(construct_div((n,), self.xe_f) @ self.G)
        self.lap.sort_indices()
        self.col = np.repeat(np.arange(n), np.diff(self.lap.indptr))
        self.diagonal = np.flatnonzero(self.lap.indices == self.col)

    def march(self, times):
        """Charge, salt wanted at c = 1, current and end potentials at ``times``."""
        k = self.case

        def phi(D):
            return D + k.phi1 + 2 * k.delta * np.sinh(D / 2)

        def fun(D, known, h):
            g = 2 * k.eps * np.sinh(D / 2) - known - h * (self.lap @ phi(D))
            data = -h * self.lap.data * (1 + k.delta * np.cosh(D / 2))[self.col]
            data[self.diagonal] += k.eps * np.cosh(D / 2)
            return g, csc_array((data, self.lap.indices, self.lap.indptr), shape=self.lap.shape)

        def stage(D, known, h):
            sol = newton(fun, D, args=(known, h), tol=1e-9, stagnation=True, maxfev=60)
            if not sol.success:
                raise RuntimeError(f"newton: {sol.message}")
            return sol.x

        D, store = np.zeros(self.n), np.zeros(self.n)
        Q, W, P, C = [0.0], [0.0], [phi(D)], [np.nan]
        for t0, t1 in zip(times[:-1], times[1:]):
            dt = t1 - t0
            if k.scheme == "euler":
                D = stage(D, store, dt)
                store = store + dt * (self.lap @ phi(D))
            else:
                D1 = stage(D, store, GAMMA * dt)
                known = store + (1 - GAMMA) * dt * (self.lap @ phi(D1))
                D = stage(D1, known, GAMMA * dt)
                store = known + GAMMA * dt * (self.lap @ phi(D))
            Q.append(self.he @ charge(1.0, D))
            W.append(self.he @ salt(1.0, D))
            P.append(phi(D))
            C.append(-(self.G @ phi(D))[0])
        return {"t": np.asarray(times), "q": np.array(Q), "w": np.array(W), "i": np.array(C), "phi": np.array(P)}


# ---------------------------------------------------------------- studies

def extreme(t, e, sign=1.0, single=True):
    """Largest (``sign=1``) or lowest (``sign=-1``) value of ``e`` over the time steps: ``(value, time)``.

    The steps are scanned, the differences must change sign once within the region above half the extreme,
    and the value is refined by a bounded search on a cubic spline in ``ln t``. An extreme at or below zero
    size (1e-3) is returned as sampled. ``single=False`` skips the test of one extreme, for a history that
    has several (the lowest concentration with wall conduction), and refines the largest of the scan.
    """
    z = sign * np.asarray(e)
    j = int(np.argmax(z))
    if z[j] < 1e-3:
        return float(e[j]), float(t[j])
    if j in (0, len(t) - 1):
        raise ValueError("the extreme lies at the end of the time window")
    a = b = j
    while a > 0 and z[a - 1] > 0.5 * z[j]:
        a -= 1
    while b < len(t) - 1 and z[b + 1] > 0.5 * z[j]:
        b += 1
    if single and np.count_nonzero(np.diff(np.sign(np.diff(z[a:b + 1])))) != 1:
        raise ValueError("more than one extreme above half the largest")
    f = CubicSpline(np.log(t), z)
    r = minimize_scalar(lambda s: -f(s), bounds=np.log([t[j - 1], t[j + 1]]), method="bounded",
                        options={"xatol": 1e-9})
    return float(sign * f(r.x)), float(np.exp(r.x))


def step_case(chi, eps=0.121, Bi=2.0, delta=0.0, **kw):  # codehealth: allow params -- the axes of the table of the rule
    """Voltage step at which the charged double layers want ``chi`` times the salt in the pores."""
    base = Case(eps=eps, delta=delta, **kw)
    return replace(base, L=base.d / (base.p * Bi), phi1=-float(voltage(drop_from_group(eps, chi), delta)))


@lru_cache(maxsize=None)
def _line(eps, phi1, Bi, delta, n, per_decade, t_end):  # codehealth: allow params -- one sample of the cache key
    case = Case(eps=eps, phi1=phi1, p=1.0, d=1.0, L=1.0 / Bi, delta=delta)
    return ConstantSaltLine(case, n).march(time_grid(eps, t_end, per_decade))


@lru_cache(maxsize=None)
def line_error(case, n=40, per_decade=15):
    """Error of the constant-salt line in the charge, relative to the model ``case``, over all times.

    Returns the largest and the lowest value with their times and the lowest concentration of the run. The
    line has no salt balance, so the salt and wall settings of ``case`` do not enter it. The window ends at
    60 diffusion times of the thicker layer.
    """
    t_end = 60.0 * max(1.0, case.L)
    t = time_grid(case.eps, t_end, per_decade)
    full = Electrode(case, n).march(t)
    if not full["complete"]:
        raise RuntimeError("concentration below 4 eps^2: the wall terms do not apply")
    line = _line(case.eps, case.phi1, case.Bi, case.delta, n, per_decade, t_end)
    e = line["q"][1:] / full["q"][1:] - 1
    (hi, t_hi), (lo, t_lo) = extreme(t[1:], e), extreme(t[1:], e, -1.0)
    return {"max": hi, "t_max": t_hi, "min": lo, "t_min": t_lo, "cmin": 1 - extreme(t[1:], 1 - full["cmin"][1:], single=False)[0]}


def threshold(eps, Bi=2.0, delta=0.0, target=0.10, start=(0.30, 0.45), n=40, **kw):  # codehealth: allow params -- the axes of the table and the settings of the search
    """Group and voltage at which the largest error of the line equals ``target``.

    Two runs start a secant in ``ln(error)`` against ``ln(chi)``, nearly a straight line; it stops when the
    error meets the target to 1e-5 relative.
    """
    x = [np.log(s) for s in start]
    runs = [line_error(step_case(np.exp(v), eps, Bi, delta, **kw), n) for v in x]
    y = [np.log(r["max"] / target) for r in runs]
    for _ in range(12):
        x.append(x[-1] - y[-1] * (x[-1] - x[-2]) / (y[-1] - y[-2]))
        runs.append(line_error(step_case(np.exp(x[-1]), eps, Bi, delta, **kw), n))
        y.append(np.log(runs[-1]["max"] / target))
        if abs(y[-1]) < 1e-5:
            break
    else:
        raise RuntimeError("threshold not found")
    chi = float(np.exp(x[-1]))
    return {"chi": chi, "V": -step_case(chi, eps, Bi, delta, **kw).phi1, "alpha_d": chi / np.sqrt(np.pi * eps),
            "t": runs[-1]["t_max"], "c": runs[-1]["cmin"]}


def at(t, y, when):
    """``y`` at the step times ``when``."""
    j = np.array([int(np.flatnonzero(np.isclose(t, w, rtol=1e-12))[0]) for w in np.atleast_1d(when)])
    return np.asarray(y)[j]


def one_root(f, lo, hi):
    """The only root of ``f`` on ``[lo, hi]``, searched on a logarithmic scan."""
    r = find_roots(f, lo, hi, n_scan=200, log=True)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"expected one root: {r['message']}")
    return r["roots"][0]


def curve_scores(case, fig, n=80, per_decade=40):  # codehealth: allow params -- grid settings, not physics
    """Fit one time per curve of Fig. 3b (salt) and score Fig. 3a (potential) at the same times.

    ``fig`` is the digitised table with columns ``curve, x, phi, c``. Returns the times and the two rms
    differences over all nodes.
    """
    t = time_grid(case.eps, 1.0, per_decade)
    use = t[t > 4e-4]
    model = Electrode(case, n)
    states = model.march(t, keep=use)["states"]
    curves = [g for _, g in fig.groupby("curve")]
    x = curves[0]["x"].to_numpy()
    prof = np.array([model.profile(states[s])(x) for s in use])
    fc, fp = (CubicSpline(np.log(use), prof[:, k]) for k in (0, 1))
    times, rc, rp = [], [], []
    for g in curves:
        c, phi = g["c"].to_numpy(), g["phi"].to_numpy()
        scan = np.sum((prof[:, 0] - c) ** 2, axis=1)
        j = int(np.clip(np.argmin(scan), 1, len(use) - 2))
        r = minimize_scalar(lambda s: np.sum((fc(s) - c) ** 2), bounds=np.log(use[[j - 1, j + 1]]),
                            method="bounded", options={"xatol": 1e-9})
        times.append(float(np.exp(r.x)))
        rc.append(fc(r.x) - c)
        rp.append(fp(r.x) - phi)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))   # noqa: E731
    return {"t": np.array(times), "c_rms": rms(rc), "phi_rms": rms(rp), "c_dev": np.array(rc), "phi_dev": np.array(rp),
            "profiles": lambda s: (fc(np.log(s)), fp(np.log(s))), "x": x}


def ladder(case, marks=(), t_end=60.0, per_decade=20, cells=(40, 80, 160), **options):  # codehealth: allow params -- grid settings, not physics
    """The same run on nested grids: cells and time steps are refined together by factors of two."""
    return [Electrode(case, n, **options).march(time_grid(case.eps, t_end, per_decade, marks, n // 40)) for n in cells]


def low_voltage_errors(phi1=-0.01, cells=(40, 80, 160)):
    """Largest relative charge error against Eq. 18 for 1e-3 < t <= 10 on three nested grids."""
    case, out = Case(phi1=phi1), []
    for h in ladder(case, marks=(1e-3,), t_end=10.0, cells=cells):
        use = h["t"] > 1e-3
        out.append(np.max(np.abs(h["q"][use] / linear_line(h["t"][use], [0.0], case)[0] - 1)))
    return np.array(out)


def paper_events(full, line, case):
    """Times and extremes of the paper's case from step values, by roots of splines in ``ln t``."""
    t, z = full["t"][1:], np.log(full["t"][1:])
    sp = {k: CubicSpline(z, full[k][1:]) for k in ("q", "i", "js", "cb")}
    ql = CubicSpline(z, line["q"][1:])
    q18 = lambda s: linear_line(s, [0.0], case)[0][0]   # noqa: E731
    qe = charge(1.0, -case.phi1)
    f = lambda k, s: float(sp[k](np.log(s)))   # noqa: E731
    cross = one_root(lambda s: f("i", s) - f("js", s), 0.05, 5.0)
    js, t_js = extreme(t, full["js"][1:])
    cb, t_cb = extreme(t, 1 - full["cb"][1:])
    out = {"t_salt_equals_current": cross, "i_at_crossing": f("i", cross), "js_max": js, "t_js_max": t_js,
           "cb_min": 1 - cb, "t_cb_min": t_cb,
           "t_linear_loses": one_root(lambda s: 1 - q18(s) / f("q", s) - float(ql(np.log(s))) / f("q", s) + 1, 3.0, 15.0),
           "t_linear_10pct": one_root(lambda s: q18(s) / f("q", s) - 0.9, 0.08, 0.3),
           "t90_lin": one_root(lambda s: q18(s) + 0.9 * case.phi1, 0.05, 1.0)}
    for frac, tag in ((0.5, "t50"), (0.9, "t90")):
        out[f"{tag}_full"] = one_root(lambda s: f("q", s) - frac * qe, 1.0, 59.0)
        out[f"{tag}_const"] = one_root(lambda s: float(ql(np.log(s))) - frac * qe, 0.5, 59.0)
    return out


def closure_rows(eps=0.121, c=0.5, d=-4.0, c_t=-1.0, d_t=-3.0):  # codehealth: allow params -- the state named in the check table
    """Eqs. 23 and A18 of the repository copy at one state, for the rows of the check table that hold them.

    No result of the page uses these two equations: Eqs. 14 and A10 to A13 are solved.
    """
    r = np.sqrt(c)
    q_t = -(np.sinh(d / 2) / r * c_t + r * np.cosh(d / 2) * d_t)
    w_t = 2 * np.sinh(d / 4) ** 2 / r * c_t + r * np.sinh(d / 2) * d_t
    lap_c, div_i = c_t + eps * w_t, eps * q_t
    left = (1 - eps / r * np.tanh(d / 4)) * c_t
    return {"eq23_printed_residual": left - lap_c - eps * np.tanh(d / 2) * div_i, "lambda_diff_exact": w_t / q_t,
            "A18_printed": -np.tanh(d / 4) * (1 + np.tanh(d / 4) / r * c_t / q_t)}


def voltage_limit(salt_mM, pore_nm, group=1 / 3, lambda_B=0.72e-9, V_T=25.693):  # codehealth: allow params -- laboratory inputs with their constants
    """Reuse: ``(eps, limit in mV)`` of the diffuse-layer voltage for a salt concentration and pore thickness.

    ``pore_nm`` is pore volume over pore area (half the radius of a cylindrical pore, p. 7).
    """
    eps = constants(lambda_B, salt_mM, 1.0, 1.0 / (pore_nm * 1e-9))["eps"]
    return eps, V_T * drop_from_group(eps, group)
