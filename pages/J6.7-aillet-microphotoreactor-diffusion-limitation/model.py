"""Photoreaction A -> B in a thin channel: light, laminar flow and diffusion over the depth.

Model of Aillet et al. (2015), Eqs. 1, 16 and 24, in dimensionless form with ``s = DaI x``::

    u dC/ds = (1/DaII) C_yy - A/(1 + v) C (E_plus + E_minus)
    dE_plus/dy = -A a E_plus,   dE_minus/dy = +A a E_minus,   a = b C + (1 - b)(1 - C)
    E_plus(0) = 1,  E_minus(1) = v,  C_y = 0 at both walls,  C = 1 at the inlet

``Channel`` solves it with pymrm (finite volumes, all cases of a batch in one Newton system).
``linear_*``, ``Spectral`` and ``mixed_*`` are the second routes (numpy and scipy). The studies at the
end return the page's numbers from one ``Config``, so that a break row is one changed argument.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from pymrm import (NumJac, checks, construct_convflux_upwind, construct_div, construct_grad,
                   newton)
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

INF = np.inf
GAMMA = 1 - 1 / np.sqrt(2)      # SDIRK2, L-stable
TARGET = 0.95                   # conversion in the depth-mixed channel at the dose used (p. 1290)


# --------------------------------------------------------------------- depth-mixed channel
def mixed_rate(X, A, b):
    """Photokinetic factor f of Eq. 31 (collimated light)."""
    a = b * (1 - X) + (1 - b) * X
    return (1 - X) / a * -np.expm1(-A * a)


@lru_cache(maxsize=None)
def mixed_dose(A, b, X=TARGET):
    """DaI at which the depth-mixed channel reaches conversion ``X`` (quadrature of 1/f, Eq. 31)."""
    return quad(lambda x: 1 / mixed_rate(x, A, b), 0, X, epsabs=0, epsrel=1e-12, limit=200)[0]


def mixed_doses(A, b, X=TARGET):
    """``mixed_dose`` for arrays."""
    A, b = np.broadcast_arrays(np.atleast_1d(A), np.atleast_1d(b))
    return np.array([mixed_dose(float(p), float(q), float(X)) for p, q in zip(A, b)])


def eq35(X, A):
    """DaI of Eq. 35: only the reactant absorbs (b = 1), collimated light."""
    return X + np.log(np.expm1(-A) / np.expm1(-A * (1 - X))) / A


def eq34(X, b):
    """DaI of Eq. 34: strongly absorbing liquid."""
    return -(1 - b) * (X + np.log(1 - X)) + b * X


def mixed_conversion_half(s, A):
    """Conversion of the depth-mixed channel at dose ``s`` for b = 1/2."""
    return -np.expm1(2 * s * np.expm1(-A / 2))


# --------------------------------------------------------------------- pymrm route
class Channel:
    """A batch of channels marched along the length in one Newton system.

    Parameters
    ----------
    A, b, dose, daii, v : float or array
        Napierian absorbance, share of the reactant in the absorption coefficients, DaI,
        DaII (``inf`` for no diffusion), light from the second wall (1) or not (0).
    flow : str or array of str
        ``"laminar"``, ``"flat"``, ``"reversed"`` (the laminar speeds, fast at the walls) or
        ``"point"`` (defect: laminar speed at the cell centre instead of the cell mean).
    even : bool or array
        Spread the absorbed light evenly over the depth. Closed form for b = 1/2 only.
    n : int
        Cells over the depth and steps along the length (steps end at ``(k/n)**2``).
    light_exit : str
        ``"outflow"``, or ``"closed"`` (defect: no light leaves through the far wall).
    absorb : str
        ``"balance"`` (exact absorption in a cell) or ``"local"`` (defect: rate from the light
        that leaves the cell).
    scheme : str
        ``"sdirk2"`` or ``"euler"`` (defect: first order).
    ordering : str
        Column ordering of the sparse factorisation; the unknowns are banded as numbered.
    """

    # codehealth: allow params -- each is one physical input of the model or one numerical setting
    def __init__(self, A, b, dose, daii, v=1.0, flow="laminar", even=False, n=40,
                 light_exit="outflow", absorb="balance", scheme="sdirk2", ordering="NATURAL"):
        A, b, dose, daii, v, flow, even = np.broadcast_arrays(
            *(np.atleast_1d(q) for q in (A, b, dose, daii, v, flow, even)))
        if np.any(even & (b != 0.5)):
            raise ValueError("light spread evenly has a local rate only for b = 1/2")
        m, h = len(A), 1 / n
        self.m, self.n, self.h, self.ordering = m, n, h, ordering
        self.absorb, self.scheme = absorb, scheme
        self.A, self.b, self.dose, self.v = (np.asarray(q, float)[:, None] for q in (A, b, dose, v))
        self.even = even[:, None]
        yf = np.linspace(0, 1, n + 1)
        self.y = (yf[1:] + yf[:-1]) / 2
        z = np.minimum(yf, 1 - yf)
        speeds = {"laminar": np.diff(3 * yf**2 - 2 * yf**3) / h,             # cell means of 6 y (1 - y)
                  "flat": np.ones(n),
                  "reversed": np.abs(np.diff(1.5 * z - 2 * z**3)) / h,       # 6 (1/4 - z^2), n even
                  "point": 6 * self.y * (1 - self.y)}
        self.u = np.array([speeds[str(f)] for f in flow])
        shape = (m, n)
        # no flux through the walls: dC/dn = 0 at y = 0 and y = 1
        wall = {"a": 1, "b": 0, "d": 0}
        grad, _ = construct_grad(shape, yf, bc=(wall, wall), axis=1)
        div = construct_div(shape, yf, nu=0, axis=1)                         # nu = 0: parallel plates
        leaves = {"outflow": True} if light_exit == "outflow" else {"a": 0, "b": 1, "d": 0}
        # E_plus = 1 at y = 0, leaves at y = 1; E_minus = v at y = 1, leaves at y = 0
        plus, b_plus = construct_convflux_upwind(
            shape, yf, bc=({"a": 0, "b": 1, "d": 1}, leaves), v=1.0, axis=1)
        minus, b_minus = construct_convflux_upwind(
            shape, yf, bc=(leaves, {"a": 0, "b": 1, "d": self.v}), v=-1.0, axis=1)
        N = m * n
        put = [sp.kron(sp.eye_array(N), np.eye(3)[:, [k]], format="csc") for k in range(3)]   # field k, last axis
        fo = sp.diags_array(np.repeat(np.asarray(dose / daii, float), n), format="csc")
        self.diffusion = put[0] @ (fo @ div @ grad) @ put[0].T
        self.light = put[1] @ (div @ plus) @ put[1].T + put[2] @ (div @ minus) @ put[2].T
        self.source = (put[1] @ (div @ b_plus) + put[2] @ (div @ b_minus)).toarray().ravel()
        self.mass = sp.diags_array(np.stack([self.u, 0 * self.u, 0 * self.u], -1).ravel(), format="csc")
        self.numjac = NumJac((m, n, 3))

    def sinks(self, z):
        """Consumption of C and absorption of each light beam per unit depth."""
        C, p, q = z[..., 0], z[..., 1], z[..., 2]
        a = self.b * C + (1 - self.b) * (1 - C)
        g = np.expm1(self.A * a * self.h) / self.h       # light absorbed per light leaving the cell
        out = np.empty_like(z)
        out[..., 1], out[..., 2] = p * g, q * g
        ga = g if self.absorb == "balance" else self.A * a
        faded = C / a * (p + q) * ga / (1 + self.v)
        out[..., 0] = self.dose * np.where(self.even, -2 * np.expm1(-self.A / 2) * C, faded)
        return out

    def residual(self, z, base, step):
        """Residual and Jacobian of one implicit stage of length ``step``."""
        r, J = self.numjac(self.sinks, z)
        w = np.tile([step, 1.0, 1.0], self.m * self.n)
        x = z.ravel()
        res = (self.mass @ (x - base) - step * (self.diffusion @ x) + self.light @ x + self.source
               + w * r.ravel())
        jac = self.mass - step * self.diffusion + self.light + sp.diags_array(w, format="csc") @ J
        return res.reshape(z.shape), jac

    def _stage(self, z, base, step):
        sol = newton(self.residual, z, args=(base, step), tol=1e-7, backward_tol=1e-6,
                     lin_solver_kwargs={"permc_spec": self.ordering})
        if not sol.success:
            raise RuntimeError(f"newton stopped with status {sol.status}")
        return sol.x

    def initial(self):
        """Inlet state: C = 1 and the light in the unconverted liquid."""
        depth = np.arange(1, self.n + 1) * self.h * self.A * self.b
        return np.stack([np.ones_like(depth), np.exp(-depth), self.v * np.exp(-depth[:, ::-1])], -1)

    def march(self):
        """March to the outlet; returns the flux-mean conversion of each case (Eq. 24)."""
        z, used = self.initial(), np.zeros(self.m)
        before, last = z, 1.0
        for step in np.diff(np.linspace(0, 1, self.n + 1) ** 2):
            base = z.ravel()
            slope, before, last = (z - before) / last, z, step       # for the first guess of the stages
            if self.scheme == "euler":
                z = self._stage(z + step * slope, base, step)
                used += step * self.h * self.sinks(z)[..., 0].sum(1)
                continue
            z1 = self._stage(z + GAMMA * step * slope, base, GAMMA * step)
            z = self._stage(before + (z1 - before) / GAMMA, base + (1 - GAMMA) / GAMMA * (z1.ravel() - base), GAMMA * step)
            used += step * self.h * ((1 - GAMMA) * self.sinks(z1)[..., 0]
                                     + GAMMA * self.sinks(z)[..., 0]).sum(1)
        self.z, self.C = z, z[..., 0]
        X = 1 - self.h * (self.u * self.C).sum(1)
        a = self.b * self.C + (1 - self.b) * (1 - self.C)
        absorbed = ((z[..., 1] + z[..., 2]) * np.expm1(self.A * a * self.h)).sum(1)
        self.photon_gap = np.abs(1 + self.v[:, 0] - z[:, -1, 1] - z[:, 0, 2] - absorbed).max()
        self.mole_gap = np.abs(used - X).max()
        self.slope = self.h * self.sinks(z)[..., 0].sum(1) / self.dose[:, 0]    # dX/dDaI at fixed DaII
        return X


def conversion(n=40, **case):
    """Outlet conversion, Richardson from ``n`` and ``2 n`` cells (second order)."""
    coarse, fine = (Channel(n=k, **case).march() for k in (n, 2 * n))
    return (4 * fine - coarse) / 3


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def dose_ratio(A, b, daii, X=TARGET, n=40, **case):
    """DaI for conversion ``X`` over the DaI of the depth-mixed channel, by Newton in DaI.

    Newton starts from the eigenvalue dose where b = 1/2 (it converges to the same root from any start).
    """
    A, b, daii = np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (A, b, daii)))
    s0 = mixed_doses(A, b, X)
    s = s0.copy()
    v, flow, even = (np.broadcast_to(np.asarray(case.get(key, default)), A.shape)
                     for key, default in (("v", 1.0), ("flow", "laminar"), ("even", False)))
    for i in np.flatnonzero(b == 0.5):
        s[i] = _eigen_dose(s0[i], X, A[i], daii[i], float(v[i]), str(flow[i]), bool(even[i]))
    for _ in range(14):
        ch = [Channel(A, b, s, daii, n=k, **case) for k in (n, 2 * n)]
        x = [c.march() for c in ch]
        gap = (4 * x[1] - x[0]) / 3 - X
        if np.abs(gap).max() < 1e-9:
            return s / s0
        s = np.minimum(s - gap / ch[1].slope, 3 * s)
    raise RuntimeError("no dose found")


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def _eigen_dose(s0, X, A, daii, v, flow, even):
    """Dose for conversion ``X`` at b = 1/2 from ``linear_conversion``; ``s0`` when it finds no bracket."""
    def gap(s):
        return linear_conversion(s, A, daii, v, flow, even) - X
    lo, hi = 0.5 * s0, 2 * s0
    for _ in range(12):
        if gap(hi) > 0:
            return brentq(gap, lo, hi, xtol=1e-8) if gap(lo) < 0 else s0
        lo, hi = hi, 2 * hi
    return s0


# --------------------------------------------------------------------- second routes (numpy, scipy)
def speed(y, flow):
    """Speed over the mean speed at depth ``y``."""
    if flow == "laminar":
        return 6 * y * (1 - y)
    if flow == "flat":
        return np.ones_like(y)
    return 6 * (0.25 - np.minimum(y, 1 - y) ** 2)        # reversed


@lru_cache(maxsize=None)
def _gauss(n, width=1.0, clustered=False):
    t, w = np.polynomial.legendre.leggauss(n)
    t, w = (t + 1) / 2, w / 2
    if clustered:                                        # nodes drawn to both ends
        t, w = t * t * (3 - 2 * t), w * 6 * t * (1 - t)
    return width * t, width * w


@lru_cache(maxsize=None)
def _operators(n, width=1.0):
    """Gauss nodes, weights, differentiation matrix and integral from 0 to each node."""
    y, w = _gauss(n, width)
    V = np.polynomial.legendre.legvander(2 * y / width - 1, n - 1)
    dV = np.stack([np.polynomial.legendre.legval(2 * y / width - 1, np.polynomial.legendre.legder(e))
                   for e in np.eye(n)], -1) * 2 / width
    iV = np.stack([np.polynomial.legendre.legval(2 * y / width - 1,
                                                 np.polynomial.legendre.legint(e, lbnd=-1))
                   for e in np.eye(n)], -1) * width / 2
    inv = np.linalg.inv(V)
    return y, w, dV @ inv, iV @ inv


def half_light(y, A, v=1.0, even=False):
    """Rate constant over depth for b = 1/2, where the light does not depend on conversion."""
    if even:
        return np.full_like(y, -2 * np.expm1(-A / 2))
    return A / (1 + v) * (np.exp(-A * y / 2) + v * np.exp(-A * (1 - y) / 2))


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def linear_profile(s, A, daii, v=1.0, flow="laminar", even=False, n=49):
    """Nodes, weights and exit concentration for b = 1/2: eigenvalues, or a formula without diffusion."""
    if flow == "reversed" and v != 1.0:
        raise ValueError("the reversed profile is solved on half the depth: light both walls")
    width = 0.5 if flow == "reversed" else 1.0
    if np.isinf(daii):
        y, w = _gauss(400, width, clustered=True)
        u = speed(y, flow)
        return y, w / width, np.exp(-half_light(y, A, v, even) * s / u)
    y, w, D, _ = _operators(n, width)
    r = np.sqrt(w * speed(y, flow))
    K = D.T @ (w[:, None] * D) / daii + np.diag(w * half_light(y, A, v, even))
    lam, Q = np.linalg.eigh(K / np.outer(r, r))
    return y, w / width, Q @ (np.exp(-lam * s) * (Q.T @ r)) / r


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def linear_conversion(s, A, daii, v=1.0, flow="laminar", even=False, n=49):
    """Flux-mean conversion for b = 1/2 by the second route."""
    y, w, C = linear_profile(s, A, daii, v, flow, even, n)
    return 1 - w @ (speed(y, flow) * C)


class Spectral:
    """Second route for any b: Gauss collocation in weak form over the depth, Radau along the length.

    ``even=True`` spreads the light absorbed in the whole depth evenly; its rate needs the depth
    mean of the concentration, which this route carries in a dense Jacobian.
    """

    # codehealth: allow params -- each is one physical input of the model or one numerical setting
    def __init__(self, A, b, daii, v=1.0, flow="laminar", even=False, n=32):
        self.A, self.b, self.v, self.even = A, b, v, even
        if np.isinf(daii):                               # no diffusion: nodes drawn to the walls
            t, wt, _, It = _operators(n)
            dy = 6 * t * (1 - t)
            self.y, self.w = t * t * (3 - 2 * t), wt * dy
            self.I, self.K = It * dy, np.zeros((n, n))
        else:
            self.y, self.w, D, self.I = _operators(n)
            self.K = D.T @ (self.w[:, None] * D) / (daii * self.w[:, None])
        self.u = speed(self.y, flow)

    def rate(self, C):
        """Consumption of C and its derivative matrix."""
        A, c1 = self.A, 2 * self.b - 1
        a = self.b * C + (1 - self.b) * (1 - C)
        if self.even:
            m = self.w @ a
            k = -np.expm1(-A * m) / m
            dk = (A * np.exp(-A * m) - k) / m * c1
            return k * C, k * np.eye(len(C)) + dk * np.outer(C, self.w)
        T, total = A * (self.I @ a), A * (self.w @ a)
        p, q = np.exp(-T), self.v * np.exp(T - total)
        f = A / (1 + self.v)
        dE = -p[:, None] * (A * c1 * self.I) + q[:, None] * (A * c1 * (self.I - self.w[None, :]))
        return f * C * (p + q), f * (np.diag(p + q) + C[:, None] * dE)

    def solve(self, s_end, rtol=1e-7):
        """Integrate to ``s_end``; keeps the dense output."""
        def fun(_, C):
            return -(self.K @ C + self.rate(C)[0]) / self.u

        def jac(_, C):
            return -(self.K + self.rate(C)[1]) / self.u[:, None]
        sol = solve_ivp(fun, (0, s_end), np.ones(len(self.y)), method="Radau", jac=jac, rtol=rtol,
                        atol=rtol * 1e-2, dense_output=True)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        self.at, self.s_end = sol.sol, s_end
        return self

    def conversion(self, s, mean="flux"):
        """Conversion at dose ``s``: flux mean (Eq. 24) or plain depth mean."""
        weight = self.w * (self.u if mean == "flux" else 1.0)
        return 1 - weight @ self.at(s) / weight.sum()

    def dose(self, X=TARGET, mean="flux"):
        """Dose at which the conversion is ``X``, inside the integrated range."""
        r = checks.find_roots(lambda s: self.conversion(s, mean) - X, 1e-6, self.s_end, n_scan=24)
        if len(r["roots"]) != 1:
            raise RuntimeError(r["message"])
        return r["roots"][0]


def _even_no_diffusion(s, A, b, flow):
    """Even light without diffusion: each layer has C = exp(-K / u), with dK/ds = k(depth mean of C)."""
    y, w = _gauss(400, clustered=True)
    u = speed(y, flow)

    def rate(_, K):
        a = b * (w @ np.exp(-K[0] / u)) + (1 - b) * (1 - w @ np.exp(-K[0] / u))
        return [-np.expm1(-A * a) / a]
    sol = solve_ivp(rate, (0, s), [0.0], method="DOP853", rtol=1e-11, atol=1e-13)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return 1 - w @ (u * np.exp(-sol.y[0, -1] / u))


# codehealth: allow params -- each is one physical input of the model or one numerical setting
@lru_cache(maxsize=None)
def spectral_conversion(A, b, daii, X=TARGET, n=32, **case):
    """Conversion at the dose of the depth-mixed channel: ``Spectral``, or a quadrature for even light without diffusion."""
    s = mixed_dose(float(A), float(b), float(X))
    if np.isinf(daii) and case.get("even", False):
        return _even_no_diffusion(s, A, b, case.get("flow", "laminar"))
    return Spectral(A, b, daii, n=n, **case).solve(s).conversion(s)


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def spectral_ratio(A, b, daii=INF, mean="flux", reach=1.6, **case):
    """Dose ratio by ``Spectral``."""
    s0 = mixed_dose(float(A), float(b))
    return Spectral(A, b, daii, **case).solve(reach * s0).dose(mean=mean) / s0


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def one_root(f, lo, hi, n_scan=16, log=False, xtol=1e-9):
    """The single root of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    r = checks.find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(r["roots"]) != 1 or len(r["failed"]):
        raise RuntimeError(f"expected one root: {r['message']}")
    return r["roots"][0]


def linear_losses(A, daii, X=TARGET, v=1.0):
    """Losses (points) for b = 1/2 by the second route: light only, velocity only, both."""
    s = mixed_dose(float(A), 0.5, float(X))
    x = [linear_conversion(s, A, daii, v, flow, even)
         for flow, even in (("flat", False), ("laminar", True), ("laminar", False))]
    return 100 * (X - np.array(x))


# --------------------------------------------------------------------- laboratory units
# codehealth: allow params -- each is one physical input of the model or one numerical setting
def numbers_from_lab(depth, flux, conc, diffusivity, kappa_a, kappa_b, quantum_yield=1.0,
                     both_sides=True, collimation=1):
    """Dimensionless groups of Tables 2 and 3 from laboratory units.

    Parameters
    ----------
    depth : float
        Channel depth in the light direction, m.
    flux : float
        Photon flux density at each lit wall, einstein m-2 s-1.
    conc : float
        Inlet concentration of A, mol m-3.
    diffusivity : float
        m2 s-1, taken equal for A and B.
    kappa_a, kappa_b : float
        Molar NAPIERIAN absorption coefficients, m2 mol-1. A decadic coefficient in L mol-1 cm-1
        is multiplied by 0.1 ln(10).
    quantum_yield : float
        mol einstein-1.
    both_sides : bool
        Light through both walls.
    collimation : int
        1 for collimated light, 2 for isotropic light (Eq. 13). It multiplies the absorbance.

    Returns
    -------
    dict
        ``A`` (including the collimation factor), ``b``, ``v``, ``daii`` and ``tau_r`` (s).
    """
    v = 1.0 if both_sides else 0.0
    b = kappa_a / (kappa_a + kappa_b)
    tau_r = depth * conc / (quantum_yield * b * flux * (1 + v))
    return {"A": collimation * (kappa_a + kappa_b) * conc * depth, "b": b, "v": v,
            "daii": depth**2 / diffusivity / tau_r, "tau_r": tau_r}


# codehealth: allow params -- each is one physical input of the model or one numerical setting
def channel_report(X=TARGET, n=40, **lab):
    """Loss of conversion of a channel given in laboratory units, at the dose for ``X`` when mixed.

    Returns the groups, the residence time (s), the conversion and the losses in points: ``both``,
    ``light_only``, ``velocity_only`` and ``needs_both``. ``needs_both`` can be negative (for example
    with b = 1 and one wall lit): the loss with both causes is then smaller than the sum of the two.
    """
    g = numbers_from_lab(**lab)
    s = mixed_dose(float(g["A"]), float(g["b"]), float(X))
    case = {"A": g["A"], "b": g["b"], "dose": s, "daii": g["daii"], "v": g["v"]}
    x = conversion(n=n, flow=np.array(["laminar", "flat"]), **case)
    even = Spectral(g["A"], g["b"], g["daii"], v=g["v"], even=True).solve(s).conversion(s)
    both, light, velocity = 100 * (X - x[0]), 100 * (X - x[1]), 100 * (X - even)
    return g | {"dose": s, "residence_time": s * g["tau_r"], "conversion": x[0], "both": both,
                "light_only": light, "velocity_only": velocity, "needs_both": both - light - velocity}


# --------------------------------------------------------------------- studies
LADDER_DAII = (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 800.0, 1000.0, INF)
T5_DAII = (0, 1, 5, 10, 25, 50, 100, 200, 500, 800, INF)
SCAN_A = (1, 2, 3, 5, 7.5, 10, 12, 15, 20, 25, 30)
SCAN_B = (1.0, 0.9, 0.7, 0.5, 0.25, 0.1)
C4_B = (0.1, 0.25, 0.5, 0.7, 0.9)


@dataclass(frozen=True)
class Config:
    """Everything a break row can change; the defaults are the page's baseline."""

    A: float = 10.0                    # paper's example, Eq. 44
    b: float = 0.5                     # paper's example, Eq. 44
    v: float = 1.0
    flow_velocity: str = "laminar"     # profile of the velocity-only run
    flow_light: str = "flat"           # profile of the light-only run
    levels: tuple = (1.0, 100.0, INF)  # other values of DaII
    dose_levels: tuple = (1.0, 10.0, 100.0, INF)
    scan_A: tuple = SCAN_A
    scan_b: tuple = SCAN_B
    target: float = TARGET             # conversion of the mixed channel for the roots
    one_point: float = 1.0             # loss, points
    daii: float = 10.0                 # ten times the paper's advised flux in its example
    flow: str = "laminar"              # the profile of the full model
    device: str = "reversed"           # profile of the device run
    b_identity: float = 1.0
    flow_identity: str = "flat"
    b_other: float = 0.9               # case where the velocity is the larger cause
    A_equal: float = 8.058795          # check row A_equal_b05
    A_far: float = 20.0                # absorbance at which an even velocity removes less than half
    mean: str = "flux"                 # mean conversion for the dose at b = 1
    b_extra: float = 1.0
    daii_rule: float = 1.0             # the paper's rule, DaII <= 1
    fit_dose: float = 0.0              # 0: fit the dose of Table 5
    light_exit: str = "outflow"
    absorb: str = "balance"
    scheme: str = "sdirk2"
    extra_level: float = 0.10          # the paper's bound on the extra light at b = 1
    companion_scheme: str = ""         # scheme of the round-off companion; empty: as the ladder

    @property
    def numerics(self):
        """Keyword arguments of ``Channel`` for the discretisation."""
        return {"light_exit": self.light_exit, "absorb": self.absorb, "scheme": self.scheme}


def split(c, daii, A=None, b=0.5):
    """Losses in points at b = 1/2: light only, velocity only, both, for each DaII (pymrm)."""
    A = c.A if A is None else A
    s = mixed_dose(float(A), float(b))
    d = np.repeat(np.atleast_1d(np.asarray(daii, float)), 3)
    k = len(d) // 3
    x = conversion(A=A, b=b, dose=s, daii=d, v=c.v, flow=np.tile([c.flow_light, c.flow_velocity, c.flow], k),
                   even=np.tile([False, True, False], k), **c.numerics)
    return 100 * (TARGET - x.reshape(k, 3))


def study_message(c):
    """The paper's example at ten times the advised light flux."""
    if c.b == 0.5:
        L, V, B = split(c, c.daii)[0]
    else:                              # break rows: even light by the second route
        s = mixed_dose(c.A, c.b)
        x = conversion(A=c.A, b=c.b, dose=s, daii=c.daii, v=c.v, flow=np.array([c.flow_light, c.flow]))
        L, B = 100 * (TARGET - x)
        V = 100 * (TARGET - spectral_conversion(c.A, c.b, c.daii, v=c.v, even=True))
    s = mixed_dose(c.A, c.b)
    dev = 100 * (TARGET - conversion(A=c.A, b=c.b, dose=s, daii=c.daii, v=c.v, flow=c.device)[0])
    return {"x_both_pct": 100 * TARGET - B, "loss_both": B, "loss_light": L, "loss_velocity": V,
            "joint_share": (B - L - V) / B, "removed_by_flat_flow": 1 - L / B,
            "removed_by_even_light": 1 - V / B, "joint_points": B - L - V, "loss_reversed": dev,
            "device_margin": L - dev}


def study_levels(c):
    """The same split at other values of DaII, and the dose scale at DaII of the message."""
    out = {}
    for name, row in zip(Config.levels, split(c, c.levels)):
        tag = "inf" if np.isinf(name) else f"{name:g}"
        out |= {f"light_D{tag}": row[0], f"velocity_D{tag}": row[1], f"both_D{tag}": row[2]}
    return out


def study_dose(c):
    """Extra dose (%) for 95 % conversion: light only, velocity only, both, per DaII (b = 1/2)."""
    levels = c.dose_levels
    d = np.repeat(levels, 3)
    k = len(levels)
    r = dose_ratio(c.A, 0.5, d, v=c.v, flow=np.tile([c.flow_light, c.flow_velocity, c.flow], k),
                   even=np.tile([False, True, False], k), **c.numerics).reshape(k, 3)
    out = {"dose_table": 100 * (r - 1)}
    L, V, B = out["dose_table"][levels.index(10.0)]
    return out | {"dose_light": L, "dose_velocity": V, "dose_both": B,
                  "dose_joint_share": (B - L - V) / B}


def study_other_b(c):
    """DaII = 10 (or the configured value) with b = 0.25, 0.9, 1 and with one side lit."""
    out, rows = {}, []
    for tag, b, v in (("b025", 0.25, c.v), ("b09", c.b_other, c.v), ("b1", 1.0, c.v), ("one", 0.5, 0.0)):
        s = mixed_dose(c.A, b)
        x = conversion(A=c.A, b=b, dose=s, daii=c.daii, v=v, flow=np.array([c.flow_light, c.flow]), **c.numerics)
        e = spectral_conversion(c.A, b, c.daii, v=v, flow=c.flow_velocity, even=True)
        L, B, V = *(100 * (TARGET - x)), 100 * (TARGET - e)
        rows.append((tag, b, v, L, V, B, (B - L - V) / B))
        out |= {f"both_{tag}": B, f"velocity_{tag}": V, f"joint_{tag}": (B - L - V) / B}
        if tag != "b1":
            out[f"light_{tag}"] = L
    out["b09_velocity_minus_light"] = rows[1][4] - rows[1][3]
    one, clear = rows[3], rows[2]
    out["joint_points_one"] = one[5] - one[4] - one[3]
    out["removed_even_light_b1"] = 1 - clear[4] / clear[5]
    return out | {"other_rows": rows}


def study_half(c):
    """Share of the loss removed by flat flow or even light over b at DaII = 10 and infinity."""
    b = np.repeat(C4_B, 2)
    d = np.tile([10.0, INF], len(C4_B))
    s = mixed_doses(c.A, b)
    lam, flat = (100 * (TARGET - conversion(A=c.A, b=b, dose=s, daii=d, v=c.v, flow=f, **c.numerics))
                 for f in (c.flow, "flat"))
    even = np.array([100 * (TARGET - spectral_conversion(c.A, float(q), float(r), v=c.v, even=True)) for q, r in zip(b, d)])
    by_flat, by_even = 1 - flat / lam, 1 - even / lam
    return {"half_rows": list(zip(b, d, by_flat, by_even)), "removed_min": min(by_flat.min(), by_even.min()),
            "removed_over_half": int(np.sum(np.concatenate([by_flat, by_even]) > 0.5))}


def study_removed(c):
    """Share of the loss that an even velocity removes at a higher absorbance (b = 1/2, ``c.daii``)."""
    L, _, B = split(c, c.daii, A=c.A_far)[0]
    return {"removed_flat_far": 1 - L / B}


def study_scan(c, daii):
    """Losses in points over absorbance (columns) and b (rows): light only, velocity only, both."""
    A, b = (q.ravel() for q in np.meshgrid(np.array(c.scan_A, float), c.scan_b))
    s = mixed_doses(A, b)
    k = len(A)
    x = conversion(A=np.tile(A, 2), b=np.tile(b, 2), dose=np.tile(s, 2), daii=daii, v=c.v,
                   flow=np.repeat(["flat", c.flow], k), **c.numerics)
    even = np.array([linear_conversion(t, p, daii, c.v, even=True) if q == 0.5
                     else spectral_conversion(p, q, daii, v=c.v, even=True) for p, q, t in zip(A, b, s)])
    return tuple(100 * (TARGET - q).reshape(len(c.scan_b), -1) for q in (x[:k], even, x[k:]))


def study_joint(c):
    """Smallest part of the loss (points) that needs both causes, over the scan at DaII = 10 and infinity."""
    scan = {d: study_scan(c, d) for d in (10.0, INF)}
    return {"scan": scan, "joint_min": min((B - L - V).min() for L, V, B in scan.values())}


def study_equal(c):
    """Light only against velocity only at the absorbance where they are equal, no diffusion."""
    L, V, _ = split(c, INF, A=c.A_equal)[0]
    return {"equal_gap": abs(L - V), "equal_loss": V}


def study_identity(c):
    """b = 1 and flat flow follow Eq. 35 at any DaII (identity)."""
    AA, DD = (q.ravel() for q in np.meshgrid([1.0, 10.0, 30.0], [1.0, 100.0, INF]))
    s = eq35(TARGET, AA)
    x = [Channel(AA, c.b_identity, s, DD, v=c.v, flow=c.flow_identity, n=k, **c.numerics).march()
         for k in (40, 80)]
    return {"identity_gap": np.abs((4 * x[1] - x[0]) / 3 - TARGET).max(),
            "identity_spread": np.ptp(x[1].reshape(3, 3), axis=0).max()}


def study_fig7(c, fig7):
    """Conversions at the markers of Fig. 7, dose for 95 % in the mixed channel."""
    A, b, d = (fig7[k].to_numpy(float) for k in ("A", "beta", "DaII"))
    x = conversion(A=A, b=b, dose=mixed_doses(A, b), daii=d, flow=c.flow, **c.numerics)
    gap = x - fig7["X"].to_numpy(float)
    panel_a = (fig7["panel"] == "A").to_numpy()
    return {"fig7_x": x, "fig7_gap_max": np.abs(gap).max(), "fig7_rms": np.sqrt(np.mean(gap**2)),
            "fig7_a_points": int(panel_a.sum()), "fig7_a_not_above": int(np.sum(gap[panel_a] <= 0))}


def table5_ea(s, c):
    """Mean rate of photon absorption by A as in Table 5: 1000 b X / DaI (scale from the printed total)."""
    x = [mixed_conversion_half(s, c.A) if d == 0 else linear_conversion(s, c.A, d, flow=c.flow)
         for d in T5_DAII]
    return 500 * np.array(x) / s


def study_table5(c, table5, fig6):
    """One fitted dose for the eleven rows of Table 5, then Fig. 6 at that dose."""
    printed = table5["eA"].to_numpy(float)

    def worst(s):
        return np.abs(table5_ea(s, c) - printed).max()
    s = c.fit_dose
    if not s:
        scan = np.linspace(1.3, 1.8, 26)
        f = np.array([worst(q) for q in scan])
        if np.sum(np.diff(np.sign(np.diff(f))) != 0) != 1:
            raise RuntimeError("the misfit has no single minimum on the scan")
        k = int(np.argmin(f))
        s = minimize_scalar(worst, bounds=(scan[k - 1], scan[k + 1]), method="bounded",
                            options={"xatol": 1e-6}).x
    ea = table5_ea(s, c)
    stated = mixed_dose(float(c.A), 0.5, float(c.target))        # the footnote's "conversion of 95%"
    f6 = fig6[(fig6.DaII > 0) & np.isfinite(fig6.DaII)]
    mid = np.array([centre(s, c.A, d, c.flow) for d in f6.DaII])
    return {"t5_dose": s, "t5_stated_dose": stated, "t5_stated_gap": worst(stated), "t5_ea": ea, "t5_worst": np.abs(ea - printed).max(),
            "t5_within": int(np.sum(np.abs(ea - printed) <= 1)),
            "fig6_mid": mid, "fig6_gap": np.abs(mid - f6.C_centre.to_numpy(float)).max()}


def centre(s, A, daii, flow="laminar"):
    """Exit concentration at mid-depth for b = 1/2 (odd number of nodes: one lies there)."""
    if np.isinf(daii):
        return float(np.exp(-half_light(np.array([0.5]), A) * s / speed(np.array([0.5]), flow))[0])
    y, _, C = linear_profile(s, A, daii, flow=flow)
    return C[len(y) // 2]


def study_extra_light(c, absorbances=(1.0, 3.0, 5.0, 10.0)):
    """Extra dose at b = 1 without diffusion, as a fraction."""
    if c.mean == "flux":
        r = dose_ratio(absorbances, c.b_extra, INF, flow=c.flow, **c.numerics)
    else:
        r = np.array([spectral_ratio(a, c.b_extra, mean=c.mean) for a in absorbances])
    out = {f"extra_b1_A{a:g}": q - 1 for a, q in zip(absorbances, r)}
    return out | {"extra_all": r - 1, "extra_above": int(np.sum(r - 1 > 0.10)),
                  "extra_margin": np.abs((r - 1) / 0.10 - 1).min()}


def study_ten_percent(c):
    """Absorbance between 5 and 10 at which the extra dose at b = 1 is 10 % (no diffusion, second route)."""
    return {"A_ten_percent": one_root(
        lambda A: spectral_ratio(A, c.b_extra) - 1 - c.extra_level, 5.0, 10.0, n_scan=3, xtol=1e-5)}


def study_routes(c):
    """Finite volumes against the second route at b = 0.25 and 0.9, DaII = 10 (laminar and flat)."""
    b = np.repeat([0.25, 0.9], 2)
    flow = np.tile(["laminar", "flat"], 2)
    x = conversion(A=10.0, b=b, dose=mixed_doses(10.0, b), daii=10.0, flow=flow, **c.numerics)
    ref = np.array([spectral_conversion(10.0, float(q), 10.0, flow=str(f)) for q, f in zip(b, flow)])
    return {"route_gap": np.abs(x / ref - 1).max()}


def study_roots(c):
    """Roots at b = 1/2 by the second route: equal causes, and one point of loss."""
    out = {f"A_equal_D{tag}": one_root(
        lambda A: np.subtract(*linear_losses(A, d, c.target)[:2]), 1.0, 30.0) for tag, d in (("10", 10.0), ("inf", INF))}
    for A in (10.0, 30.0):
        out[f"daii_one_point_A{A:g}"] = one_root(
            lambda d: linear_losses(A, d, c.target)[2] - c.one_point, 0.1, 100.0, log=True)
    return out


def study_middle(c):
    """Light, time and dose of the middle streamline over their depth means (b = 1/2)."""
    y, w = _gauss(60)
    light = half_light(np.array([0.5]), c.A, c.v)[0] / (w @ half_light(y, c.A, c.v))
    return {"middle_light": light, "middle_dose": light / speed(np.array([0.5]), c.flow)[0]}


def study_rule(c):
    """Loss at DaII = 1, the paper's limit."""
    A = np.repeat([10.0, 30.0], len(SCAN_B))
    b = np.tile(SCAN_B, 2)
    x = conversion(A=A, b=b, dose=mixed_doses(A, b), daii=c.daii_rule, v=c.v, flow=c.flow, **c.numerics)
    loss = 100 * (TARGET - x).reshape(2, -1)
    return {"rule_max_A10": loss[0].max(), "rule_A10_b05": loss[0][SCAN_B.index(0.5)],
            "rule_A30_b05": loss[1][SCAN_B.index(0.5)]}


# codehealth: allow params -- each is one physical input of the model or one numerical setting
@lru_cache(maxsize=None)
def _ladder(n, flow, light_exit, absorb, scheme, ordering="NATURAL"):
    ch = Channel(10.0, 0.5, 1.5, LADDER_DAII, flow=flow, n=n, light_exit=light_exit, absorb=absorb,
                 scheme=scheme, ordering=ordering)
    return ch.march(), ch.photon_gap, ch.mole_gap


def study_ladder(c):
    """Orders from 40, 80 and 160 cells at DaI = 1.5, balances, and the round-off companion."""
    ref = np.array([linear_conversion(1.5, 10.0, d) for d in LADDER_DAII])
    got = [_ladder(n, c.flow, **c.numerics) for n in (40, 80, 160)]
    X = [g[0] for g in got]
    order = np.log2((X[1] - X[0]) / (X[2] - X[1]))
    err = np.array(X) - ref
    # companion: the finest run again with another ordering of the factorisation
    again = _ladder(160, c.flow, ordering="COLAMD", **(c.numerics | {"scheme": c.companion_scheme or c.scheme}))[0]
    return {"order_min": order.min(), "order_max": order.max(), "order": order,
            "order_ref": np.log2(np.abs(err[:-1] / err[1:])), "ladder_err": err,
            "limit_gap": np.abs((4 * X[1] - X[0]) / 3 - ref).max(),
            "companion": np.abs((again - X[2]) / (X[2] - X[1])).max(),
            "photon_gap": max(g[1] for g in got), "mole_gap": max(g[2] for g in got)}


# ------------------------------------------------------------------ check values and figures
def _fv_cases():
    """Check rows computed by the finite-volume route: name -> (A, b, dose, DaII, v, flow, even)."""
    def at(A, b, d, v=1.0, flow="laminar", even=False):
        return A, b, mixed_dose(float(A), b), d, v, flow, even
    c = {f"x_t5_{d if d < INF else 'inf'}": (10, 0.5, 1.5, d, 1.0, "laminar", False)
         for d in (1, 5, 10, 25, 50, 100, 200, 500, 800, 1000, INF)}
    c["x_fig5_s1_inf"] = (10, 0.5, 1.0, INF, 1.0, "laminar", False)
    for d in (1, 25, 1000):
        c[f"eA_1488_{d}"] = (10, 0.5, 1.488, d, 1.0, "laminar", False)
    for A in (1, 5, 10, 15, 30):
        c[f"x_lam_b05_A{A}"] = at(A, 0.5, INF)
        if A > 1:
            c[f"x_flat_b05_A{A}"] = at(A, 0.5, INF, flow="flat")
    for d in (10, 100):
        c[f"x_lam_b05_A10_D{d}"] = at(10, 0.5, d)
        c[f"x_flat_b05_A10_D{d}"] = at(10, 0.5, d, flow="flat")
    for A in (10, 1):
        c[f"x_reversed_b05_A{A}"] = at(A, 0.5, INF, flow="reversed")
    c["x_velocity_only"] = at(10, 0.5, INF, even=True)
    c["x_lam_b05_A10_one"] = at(10, 0.5, INF, v=0.0)
    c["x_flat_b05_A10_one"] = at(10, 0.5, INF, v=0.0, flow="flat")
    c["x_lam_b1_A10_one"] = at(10, 1.0, INF, v=0.0)
    c["x_lam_b1_A1"], c["x_lam_b1_A10"] = at(1, 1.0, INF), at(10, 1.0, INF)
    c["x_lam_b1_A10_D1000"] = at(10, 1.0, 1000)
    for A, b, tag in ((10, 0.5, "b05_A10"), (30, 0.5, "b05_A30"), (10, 0.1, "b01_A10"),
                      (30, 0.1, "b01_A30"), (10, 1.0, "b1_A10")):
        c[f"loss_D1_{tag}"] = at(A, b, 1)
    for A in (10, 30):
        c[f"loss_flat_D1_b05_A{A}"] = at(A, 0.5, 1, flow="flat")
    for d in (1, 10, 100, 1000):
        c[f"x_even_b05_A10_D{d}"] = at(10, 0.5, d, even=True)
    c["x_lam_b05_A10_one_D10"] = at(10, 0.5, 10, v=0.0)
    c["x_flat_b05_A10_one_D10"] = at(10, 0.5, 10, v=0.0, flow="flat")
    c["x_reversed_b05_A10_D10"] = at(10, 0.5, 10, flow="reversed")
    for b, tag in ((0.25, "b025"), (0.9, "b09")):
        c[f"x_lam_{tag}_A10_D10"] = at(10, b, 10)
        c[f"x_flat_{tag}_A10_D10"] = at(10, b, 10, flow="flat")
    return c


def fv_rows(**numerics):
    """The finite-volume check rows, Richardson from 40 and 80 cells."""
    cases = _fv_cases()
    A, b, s, d, v, flow, even = (np.array(q) for q in zip(*cases.values()))
    x = conversion(A=A, b=b, dose=s, daii=d, v=v, flow=flow, even=even, **numerics)
    out = {}
    for name, q, dose in zip(cases, x, s):
        out[name] = TARGET - q if name.startswith("loss") else 500 * q / dose if name.startswith("eA") else q
    return out


def other_rows(fv):
    """The remaining check rows: closed forms, quadratures, dose ratios and roots."""
    out = {f"dai95_mixed_b1_A{A}": eq35(TARGET, A) for A in (1, 3, 10, 30)}
    out |= {f"dai95_mixed_b05_A{A}": mixed_dose(float(A), 0.5) for A in (5, 10)}
    out |= {"dai95_mixed_b01_A10": mixed_dose(10.0, 0.1), "dai95_eq34_b01": eq34(TARGET, 0.1),
            "x_mixed_b05_A10_s1": mixed_conversion_half(1.0, 10), "x_mixed_b05_A10_s15": mixed_conversion_half(1.5, 10),
            "c_mid_50": centre(1.5, 10, 50.0), "c_mid_inf": centre(1.5, 10, INF)}
    for A in (5, 10, 15, 30):
        out[f"share_light_A{A}"] = (TARGET - fv[f"x_flat_b05_A{A}"]) / (TARGET - fv[f"x_lam_b05_A{A}"])

    def share(A):
        L, _, B = linear_losses(A, INF)
        return L / B
    out["A_half"] = one_root(lambda A: share(A) - 0.5, 5.0, 30.0)
    for A, q in zip((1, 3, 5, 10), dose_ratio([1.0, 3.0, 5.0, 10.0], 1.0, INF)):
        out[f"ratio_b1_A{A}"] = q
    out["ratio_b1_A1_D100"] = dose_ratio(1.0, 1.0, 100.0)[0]
    out["ratio_b1_A2_depth"] = spectral_ratio(2.0, 1.0, mean="depth")
    # A -> 0: even light, C = exp(-g/u), against the mixed channel's exp(-g)
    y, w = _gauss(400, clustered=True)
    u = speed(y, "laminar")
    out["ratio_A0"] = one_root(lambda g: w @ (u * np.exp(-g / u)) - (1 - TARGET), 1.0, 10.0) / -np.log(1 - TARGET)
    r = dose_ratio([1.0, 10.0, 10.0], 0.5, INF, flow=np.array(["laminar", "laminar", "flat"]))
    out["ratio_b05_A1"], out["ratio_b05_A10"], out["ratio_b05_A10_flat"] = r
    c = Config()
    roots = study_roots(c)
    out["DaII_one_point_b05_A10"] = roots["daii_one_point_A10"]
    out["DaII_one_point_b05_A30"] = roots["daii_one_point_A30"]
    out["A_equal_b05"] = roots["A_equal_Dinf"]
    out["A_ten_percent"] = study_ten_percent(c)["A_ten_percent"]
    for tag, b in (("b025", 0.25), ("b09", 0.9)):
        out[f"x_even_{tag}_A10_D10"] = spectral_conversion(10.0, b, 10.0, v=1.0, even=True)
    return out | example_rows()


def example_rows():
    """The paper's example (Eqs. 36, 39, 41, 42, 44, 45) from laboratory units."""
    W, conc, D, b = 1e-3, 10.0, 1e-9, 0.5                 # Eq. 44 (p. 1297) and p. 1296
    k = D / (b * W**2)                                    # Eq. 41, 1/s
    chi, chi1 = mixed_dose(10.0, b) / b, mixed_dose(10.0, 1.0)
    eta10, eta5 = (b * TARGET / mixed_dose(A, b) for A in (10.0, 5.0))
    return {"case_k": 60 * k, "case_flux": k * conc * W / 2, "case_tau_min": chi / (60 * k),
            "case_H": chi / chi1, "case_eta_A10": eta10, "case_eta_A5": eta5,
            "case_productivity": 2 * eta5 / eta10}


def check_worst(fv, tables):
    """Largest gap over rtol of the finite-volume rows, with the name of the row."""
    gaps = {q.name: abs(fv[q.name] / q.value - 1) / q.rtol for t in tables for q in t.itertuples() if q.name in fv}
    name = max(gaps, key=gaps.get)
    return {"check_worst": gaps[name], "check_worst_row": name, "check_fv_rows": len(gaps)}


def linear_dose(A, daii=INF, mean="flux", flow="laminar"):
    """Dose for 95 % conversion at b = 1/2 by the second route, flux mean or depth mean."""
    def gap(s):
        y, w, C = linear_profile(s, A, daii, flow=flow)
        return w @ ((speed(y, flow) if mean == "flux" else 1.0) * C) - (1 - TARGET)
    return one_root(gap, 0.5, 300.0, log=True)


def study_figures(c, fig5, fig8a, fig8b):
    """Scores on Figs. 5 and 8: gaps in X, and drawn over computed doses for both means."""
    f5 = fig5[fig5.DaII > 0]
    x5 = np.array([linear_conversion(s, 10.0, d, flow=c.flow) for s, d in zip(f5.DaI, f5.DaII)])
    finite = np.isfinite(f5.DaII.to_numpy(float))
    gap = x5 - f5.X.to_numpy(float)
    last = f5[~finite]
    x1000 = np.array([linear_conversion(s, 10.0, 1000.0, flow=c.flow) for s in last.DaI])
    out = {"fig5_gap": np.abs(gap[finite]).max(), "fig5_gap_inf": np.abs(gap[~finite]).max(),
           "fig5_gap_1000": np.abs(x1000 - last.X.to_numpy(float)).max(), "fig5_points": int(finite.sum())}
    A8 = fig8a.A.to_numpy(float)
    drawn = fig8a.DaI_no_diffusion.to_numpy(float)
    flux, depth = (np.array([linear_dose(a, mean=m, flow=c.flow) for a in A8]) for m in ("flux", "depth"))
    mixed = fig8a.DaI_mixed.to_numpy(float) / mixed_doses(A8, 0.5)
    out |= {"fig8a_flux": drawn / flux, "fig8a_depth": drawn / depth, "fig8a_mixed": mixed[np.isfinite(mixed)]}
    ratio, f, d = (fig8b.DaI_no_diffusion / fig8b.DaI_mixed).to_numpy(float), [], []
    for a in fig8b.A:
        s0 = mixed_dose(float(a), 1.0)
        run_ = Spectral(float(a), 1.0, INF, flow=c.flow).solve(1.6 * s0)
        f.append(run_.dose(mean="flux") / s0)
        d.append(run_.dose(mean="depth") / s0)
    out |= {"fig8b_drawn": ratio, "fig8b_flux": np.array(f), "fig8b_depth": np.array(d)}

    def off(q):
        return np.abs(q - 1).max()
    return out | {"fig8a_flux_off": off(out["fig8a_flux"]), "fig8a_depth_off": off(out["fig8a_depth"]),
                  "fig8b_flux_off": off(ratio / out["fig8b_flux"]), "fig8b_depth_off": off(ratio / out["fig8b_depth"])}


def run(c, only, data):
    """The named studies with configuration ``c``."""
    table = {"message": study_message, "levels": study_levels, "dose": study_dose,
             "other_b": study_other_b, "half": study_half, "equal": study_equal,
             "identity": study_identity, "extra": study_extra_light, "ten": study_ten_percent,
             "rule": study_rule, "ladder": study_ladder, "joint": study_joint, "roots": study_roots,
             "middle": study_middle, "routes": study_routes, "removed": study_removed,
             "check": lambda q: check_worst(fv_rows(**q.numerics), data["checks"]),
             "figures": lambda q: study_figures(q, data["fig5"], data["fig8a"], data["fig8b"]),
             "fig7": lambda q: study_fig7(q, data["fig7"]),
             "table5": lambda q: study_table5(q, data["table5"], data["fig6"])}
    out = {}
    for name in only:
        out |= table[name](c)
    return out
