"""Packed-bed membrane reactor for ammonia decomposition, page H1.15 (Cechetto et al. 2021).

The paper prints measurements and three definitions. This module holds

- closed forms on the printed numbers: exit hydrogen pressure, ceiling, equilibrium;
- the page's own reactor (`Bed`): four balances and an algebraic membrane-surface row per cell, solved
  with pymrm operators and `newton`, for a family of rate and permeation laws (`Closure`);
- a second route for plug flow by scipy marching (`march`);
- fits, equal-factor levers and the nitrogen leak, built on `Bed`.

Units: bar, mol, s, m, kg; conversions and recoveries are fractions unless a name ends in ``_pt``
(points of percent). Flows are per mol of NH3 fed. No plotting and no data loading here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import least_squares

from pymrm import (NewtonBreakdown, NumJac, construct_coefficient_matrix, construct_convflux_upwind, construct_div,
                   construct_grad, newton)
from pymrm.checks import find_roots

# ------------------------------------------------------------------ printed (page in the comment) and CHOSEN
V_N = 22.414            # L/mol, normal litre at 0 C and 1 atm (checked on the WHSV axis of Fig. 5)
M_NH3 = 17.031          # g/mol
D_OUT = 0.014           # m, membrane support, outer diameter (p. 2)
D_REACTOR = 0.045       # m, inner diameter (p. 3)
L_BED = 0.28            # m, active length (p. 3)
L_PRE = 0.05            # m, membrane bottom above the distributor (p. 7)
L_DOUBLE = 0.190        # m, membrane with double sealing (p. 3)
L_DEAD = 0.202          # m, dead-end membrane (p. 3)
W_CAT = 0.250           # kg (p. 3)
D_P = 0.003             # m, pellets (p. 3)
Q_N2 = 3.7e-11 * 1e5    # mol/m2/s/bar, N2 permeance at 450 C, double sealing (p. 3)
Q_N2_DEAD = 3.0e-12 * 1e5   # the same, dead-end membrane (p. 3)
Q_H2 = 1.5e-6 * 1e5     # mol/m2/s/bar, H2 permeance, printed as a lower bound (p. 4)
X_BARE_450 = 0.968      # conversion without membrane, 450 C, 4 bar, 0.5 L_N/min (Table 5)
XEQ_450 = 0.982         # equilibrium conversion, 450 C, 4 bar (Table 5)
VOIDAGE = 0.4           # CHOSEN
T_450 = 723.15          # K
R_GAS = 8.314462618     # J/mol/K
STOICH = np.array([-1.0, 0.5, 1.5])     # NH3, N2, H2 per NH3 converted


def feed(q):
    """Ammonia feed in mol/s for ``q`` in L_N/min."""
    return q / V_N / 60.0


# ------------------------------------------------------------------ E1 to E6: printed numbers only
def p_exit(P, X, R, permeated=1.0, n2=1.0):
    """Hydrogen pressure of the retentate at the exit (E1), bar.

    ``permeated=0`` leaves the mole change by permeation out of the total (a defect);
    ``n2=0`` with X = 1 leaves nitrogen out (a defect).
    """
    h2 = 1.5 * (X - R)
    return P * h2 / ((1 - X) + n2 * 0.5 * X + 1.5 * X - 1.5 * permeated * R)


def ceiling(P, p_perm=1.0, X=1.0, n2=1.0):
    """Recovery at which the exit hydrogen pressure meets the permeate pressure (E2)."""
    r = p_perm / P
    inert = (1 - X) + n2 * 0.5 * X
    return X - r * inert / (1.5 * (1 - r))


def p_exit_corners(P, X, R, half=5e-4, **kw):
    """Smallest and largest `p_exit` over the half-unit rounding corners of X and R."""
    c = [p_exit(P, X + a * half, R + b * half, **kw) for a in (-1, 1) for b in (-1, 1)]
    return min(c), max(c)


def flip_pressure(P, R):
    """Permeate pressure at which the ceiling at ``P`` equals the recovery ``R`` (E4), bar."""
    s = 3 * (1 - R)
    return P * s / (1 + s)


def k_from_equilibrium(P, X):
    """K = p_N2^(1/2) p_H2^(3/2) / p_NH3 in bar from an equilibrium conversion of pure NH3 (E5)."""
    return math.sqrt(0.5) * 1.5**1.5 * P * X**2 / (1 - X**2)


def equilibrium_conversion(P, K):
    """Inverse of `k_from_equilibrium`."""
    return 1 / math.sqrt(1 + math.sqrt(0.5) * 1.5**1.5 * P / K)


def k_dyson_simon(T):
    """K in bar from Eq. 2 of Dyson and Simon (1968), p. 605, inverted (E6)."""
    log_ka = (-2.691122 * math.log10(T) - 5.519265e-5 * T + 1.848863e-7 * T**2 + 2001.6 / T + 2.6899)
    return 1.01325 / 10**log_ka


K_450 = k_from_equilibrium(4.0, XEQ_450)


# ------------------------------------------------------------------ E13: dispersion and the film scale
def c_diffusivity(T=T_450):
    """Molar density times the H2-N2 diffusivity (Fuller et al. 1966, Eq. 4), mol/m/s; free of pressure."""
    p_d = 1e-3 * T**1.75 * math.sqrt(1 / 2.016 + 1 / 28.014) / (7.07 ** (1 / 3) + 17.9 ** (1 / 3)) ** 2
    return 1e5 / (R_GAS * T) * p_d * 1e-4 * 1.01325


def dispersion_group(q):
    """Free cross section times c D_L (Edwards and Richardson 1968, abstract), mol m/s."""
    area = math.pi / 4 * (D_REACTOR**2 - D_OUT**2) * VOIDAGE
    cd, cud = c_diffusivity(), 2 * feed(q) / area * D_P
    return area * (0.73 * cd + 0.5 * cud / (1 + 9.7 * cd / cud))


def film_scale():
    """Film length of an annulus with a uniform flux at the membrane (m) and the kc it gives (E13b)."""
    a, b = D_OUT / 2, D_REACTOR / 2
    s = b * b - a * a
    length = a / s * (b * b * (b * b * math.log(b / a) / s - 0.5) - s / 4)
    return length, VOIDAGE * 0.73 * c_diffusivity() / length


# ------------------------------------------------------------------ closures
@dataclass(frozen=True)
class Closure:
    """One CHOSEN set of rate and permeation laws with its constants.

    Parameters
    ----------
    law : str or float
        ``"complete"`` (no ammonia from the start of the membrane), ``"first"``, or the Temkin exponent b.
    form : str
        ``"both"`` resistances in series, ``"membrane"`` or ``"film"`` alone.
    Pi : float
        Membrane constant, mol/m2/s/bar^m.
    kc : float
        Film coefficient, mol/m2/s.
    k : float
        Rate constant, mol/kg/s/bar^(1, b).
    m : float
        Pressure exponent of the membrane law: 0.5 is Sieverts' law, 1 is linear.
    of_difference : bool
        Flux with (p - p_perm)^m instead of p^m - p_perm^m.
    dispersion : bool
        Axial dispersion (E12); used with complete decomposition.
    r_support : float
        Permeate-side resistance, bar per mol/m2/s.
    shrink, back_pressure, stefan, reverse_h2 : bool
        Switches for the break table: mole change by permeation in the total balance, permeate pressure in
        the membrane law, logarithmic film law, and an extra p_H2^3 in the reverse Temkin term.
    """

    law: object = "complete"
    form: str = "both"
    Pi: float = 0.27
    kc: float = 0.25
    k: float = 0.0
    m: float = 0.5
    of_difference: bool = False
    dispersion: bool = False
    r_support: float = 0.0
    shrink: bool = True
    back_pressure: bool = True
    stefan: bool = True
    reverse_h2: bool = False
    K: float = K_450


def rate(cl, pa, pn, ph):
    """Decomposition rate of NH3, mol/kg/s (E10), pressures in bar; arrays allowed."""
    if cl.law == "complete":
        return 0.0 * pa
    if cl.law == "first":
        return cl.k * (pa - np.sqrt(pn) * ph**1.5 / cl.K)
    g = pa * pa / ph**3
    back = pn / cl.K**2 * (ph**3 if cl.reverse_h2 else 1.0)
    return cl.k * (g**cl.law - back * g ** (cl.law - 1))


def rate_at(cl, P, X, R=0.0):
    """`rate` at conversion X and recovery R."""
    N = 1 + X - 1.5 * R
    return rate(cl, P * (1 - X) / N, P * 0.5 * X / N, P * 1.5 * (X - R) / N)


def _film(cl, y, yw):
    return cl.kc * (np.log((1 - yw) / (1 - y)) if cl.stefan else (y - yw))


def _membrane(cl, p, pp):
    pp = pp if cl.back_pressure else 0.0
    if cl.of_difference:
        return cl.Pi * np.sign(p - pp) * np.abs(p - pp) ** cl.m
    return cl.Pi * (p**cl.m - pp**cl.m)


def surface_flux(cl, P, pp, y, yw):
    """Hydrogen flux (mol/m2/s) and the residual of the surface row (E7) for bulk y and surface yw."""
    if cl.form == "membrane":
        return _membrane(cl, P * yw, pp), yw - y
    if cl.form == "film":
        return _film(cl, y, yw), yw - pp / P
    J = _film(cl, y, yw)
    if cl.of_difference:        # inverted, smooth at zero flux
        return J, P * yw - pp - np.sign(J) * np.abs(J / cl.Pi) ** (1 / cl.m)
    return J, J - _membrane(cl, P * yw, pp + cl.r_support * J)


def flux(cl, P, pp, y):
    """Hydrogen flux for a scalar bulk fraction y, the surface row solved by bisection-safe Newton."""
    r = pp / P
    if cl.form != "both":
        return float(surface_flux(cl, P, pp, y, y if cl.form == "membrane" else r)[0])
    lo, hi = min(r, y), max(r, y)
    x = 0.5 * (lo + hi)
    for _ in range(200):
        g = float(surface_flux(cl, P, pp, y, x)[1])
        d = -cl.kc / (1 - x) if cl.stefan else -cl.kc
        d -= cl.Pi * cl.m * P**cl.m * x ** (cl.m - 1)
        lo, hi = (x, hi) if g > 0 else (lo, x)
        new = x - g / d
        new = new if lo < new < hi else 0.5 * (lo + hi)
        if abs(new - x) < 1e-15:
            break
        x = new
    return float(surface_flux(cl, P, pp, y, x)[0])


# ------------------------------------------------------------------ the pymrm reactor
class Bed:
    """Finite-volume bed on one grid; operators are assembled once.

    Unknowns per cell: y_NH3, y_N2, y_H2, N (total flow per mol NH3 fed) and y_w (surface H2 fraction).

    Parameters
    ----------
    n : int
        Cells per 28 cm; a multiple of 28 puts faces on both membrane ends.
    kind : str
        ``"bed"`` (whole bed, pure NH3 inlet), ``"membrane"`` (membrane length only, decomposed inlet) or
        ``"uniform"`` (whole bed, decomposed inlet, uniform cells: the membrane ends may fall inside cells).
    l_mem, l_pre : float
        Membrane length and the bed length before it, m.
    """

    def __init__(self, n, kind="bed", l_mem=L_DOUBLE, l_pre=L_PRE):
        self.n, self.kind = n, kind
        nm = round(n * l_mem / L_BED)
        if kind == "membrane":
            self.x_f = np.linspace(0, l_mem, nm + 1)
            zone = np.ones(nm)
        elif kind == "uniform":
            self.x_f = np.linspace(0, L_BED, n + 1)
            xc = 0.5 * (self.x_f[1:] + self.x_f[:-1])
            zone = ((xc > l_pre) & (xc < l_pre + l_mem)).astype(float)
        else:
            n1 = round(n * L_PRE / L_BED) if l_pre > 0 else 0
            nt = n - n1 - nm
            pre = l_pre * (np.arange(n1) / n1) ** 3 if n1 else np.empty(0)     # clustered: Temkin is singular at z = 0
            self.x_f = np.concatenate([pre, l_pre + l_mem * np.arange(nm) / nm,
                                       np.linspace(l_pre + l_mem, L_BED, nt + 1)])
            zone = np.concatenate([np.zeros(n1), np.ones(nm), np.zeros(nt)])
        self.dz = np.diff(self.x_f)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        self.zone = zone[:, None]
        self.nz = self.dz.size
        self.shape = (self.nz, 5)
        n_in = [1.0, 0.0, 0.0, 1.0, 0.0] if kind == "bed" else [0.0, 0.5, 1.5, 2.0, 0.0]
        self.n_in = np.array(n_in)
        # convected flows n_i = N y_i and N itself; the fifth field (y_w) is not transported
        v = np.array([[1.0, 1.0, 1.0, 1.0, 0.0]])
        bc = ({"a": 0, "b": 1, "d": self.n_in[None, :]},   # inlet, x = 0: n_i = n_i,feed
              {"outflow": True})                            # outlet: the flow leaves with the last cell value
        conv, conv_bc = construct_convflux_upwind(self.shape, self.x_f, self.x_c, bc, v)
        div = construct_div(self.shape, self.x_f, nu=0)     # nu = 0: constant cross section
        self.A, self.b = div @ conv, (div @ conv_bc).toarray().ravel()
        # dispersion: no dispersive flux through either end, so the total flux at the inlet is the feed (Danckwerts)
        bcd = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 0})       # dy/dx = 0 at both end faces
        grad, _ = construct_grad(self.shape, self.x_f, self.x_c, bcd)
        species = construct_coefficient_matrix(np.array([[1.0, 1.0, 1.0, 0.0, 0.0]]), self.shape)
        self.G = -div @ grad @ species                      # multiply by (eps A c D_L)/F0
        # local terms: fields coupled within a cell; a step of 1e-8 because y_H2 is small in the first cells
        self.numjac = NumJac(self.shape, eps_jac=1e-8)
        self.solves = self.restarts = 0

    def local(self, u, cl, P, pp, am, aw):
        """Sources of the four balances (1/m) and the surface row."""
        y, yw = u[:, 2:3], u[:, 4:5]
        J, row = surface_flux(cl, P, pp, y, yw)
        J = self.zone * am * J
        r = 0.0 * y if cl.law == "complete" else aw * rate(cl, P * u[:, 0:1], P * u[:, 1:2], P * y)
        row = np.where(self.zone > 0, row, yw - y)
        return np.concatenate([-r, 0.5 * r, 1.5 * r - J, r - J * (1.0 if cl.shrink else 0.0), row], axis=1)

    def residual(self, u, cl, P, q, pp, area, cat):
        """Residual and Jacobian for `pymrm.newton`."""
        f = feed(q)
        am, aw = math.pi * D_OUT * area / f, W_CAT / L_BED * cat / f
        flows = u.copy()
        flows[:, :3] *= u[:, 3:4]
        s, js = self.numjac(lambda w: self.local(w, cl, P, pp, am, aw), u)
        block = np.zeros((self.nz, 5, 5))
        block[:, [0, 1, 2], [0, 1, 2]] = u[:, 3:4]
        block[:, [0, 1, 2], 3] = u[:, :3]
        block[:, 3, 3] = 1.0
        C = construct_coefficient_matrix(block, shape=((self.nz, 5, 1), (self.nz, 1, 5)))
        g = self.A @ flows.ravel() + self.b - s.ravel()
        jac = self.A @ C - js
        if cl.dispersion:
            D = dispersion_group(q) / f
            g = g + D * (self.G @ u.ravel())
            jac = jac + D * self.G
        return g, jac

    def guess(self, cl, P, pp):
        """A profile between the inlet and the ceiling: the start for the first solve of a case."""
        xi = np.clip((self.x_c - (0.0 if self.kind == "membrane" else L_PRE)) / L_DOUBLE, 0, 1)
        R = 0.85 * ceiling(P, pp) * (1 - np.exp(-3 * xi))
        X = np.ones(self.nz) if self.kind != "bed" else 0.96 * (1 - np.exp(-((self.x_c / 0.03) ** 0.4)))
        X = np.maximum(X, R + 0.02)
        N = 1 + X - 1.5 * R
        y = 1.5 * (X - R) / N
        share = 0.0             # share of the film in the total resistance, linearized
        if cl.form == "both":
            share = cl.Pi * cl.m * P**cl.m / (cl.Pi * cl.m * P**cl.m + cl.kc)
        return np.stack([(1 - X) / N, 0.5 * X / N, y, N, y - share * (y - pp / P)], axis=1)

    def solve(self, cl, P, q, pp=1.0, area=1.0, cat=1.0, start=None, tol=1e-7):
        """Steady state; returns the unknowns. ``area`` scales the membrane, ``cat`` the catalyst.

        Raises
        ------
        RuntimeError
            When Newton does not converge from the given start nor, damped, from `guess`.
        """
        low = np.array([-1.0 if cl.law == "complete" else 1e-14, -1.0 if self.kind != "bed" else 1e-14, 1e-9, 1e-3, 1e-9])
        up = np.array([2.0, 2.0, 1 - 1e-9, 10.0, 1 - 1e-9])
        self.solves += 1
        tries = ([(start, "auto")] if start is not None else []) + [(self.guess(cl, P, pp), "auto"),
                                                                    (self.guess(cl, P, pp), "monotone")]
        for i, (u0, damping) in enumerate(tries):
            try:
                with np.errstate(all="ignore"):
                    s = newton(lambda u: self.residual(u, cl, P, q, pp, area, cat), u0, tol=tol, maxfev=60,
                               bounds=(low, up), damping=damping,
                               lin_solver_kwargs={"permc_spec": "NATURAL"})   # cells in flow order: nearly triangular
            except NewtonBreakdown:       # a singular trial Jacobian counts as a failed start
                s = None
            if s is not None and s.success and np.all(np.isfinite(s.x)):
                return s.x
            self.restarts += 1
        raise RuntimeError(f"no solution: {cl}, P {P}, q {q}, pp {pp}, area {area}, cat {cat}, n {self.n}")

    def outlet(self, u):
        """(X, R) from the outflow face, which carries the last cell value (upwind)."""
        n = u[-1, :3] * u[-1, 3]
        return 1 - n[0], 1 - (n[2] + 1.5 * n[0]) / 1.5

    def leak(self, u, P, q, q_n2=Q_N2):
        """N2 through the printed membrane area by its printed permeance, mol per mol NH3 fed (E15)."""
        return math.pi * D_OUT / feed(q) * q_n2 * P * float(np.sum(self.zone[:, 0] * u[:, 1] * self.dz))


class Reactor:
    """Two grids (280 and 560 cells per 28 cm) with Richardson extrapolation and warm starts.

    Parameters
    ----------
    ns : tuple of int
        The two grids; the second is twice the first.
    l_mem, l_pre : float
        Passed to `Bed`.
    """

    def __init__(self, ns=(280, 560), l_mem=L_DOUBLE, l_pre=L_PRE):
        self.ns, self.l_mem, self.l_pre = ns, l_mem, l_pre
        self.beds = {}
        self.warm = {}

    def bed(self, n, cl):
        """The grid for a closure: complete decomposition needs the membrane length only."""
        kind = "membrane" if cl.law == "complete" else "bed"
        if (n, kind) not in self.beds:
            self.beds[n, kind] = Bed(n, kind, self.l_mem, self.l_pre)
        return self.beds[n, kind]

    def run(self, cl, P, q, pp=1.0, area=1.0, cat=1.0, q_n2=Q_N2, tag=None):
        """(X, R, N2 leak) in the limit of zero cell size (first-order scheme, two grids)."""
        out = []
        for n in self.ns:
            b = self.bed(n, cl)
            key = (n, b.kind, cl.law, cl.form, cl.m, cl.of_difference, cl.dispersion, P, q, pp > 0.75, tag)
            u = b.solve(cl, P, q, pp, area, cat, start=self.warm.get(key))
            self.warm[key] = u
            out.append((*b.outlet(u), b.leak(u, P, q, q_n2)))
        return tuple(2 * np.array(out[1]) - np.array(out[0]))

    def coarse(self, cl, P, q, area=1.0):
        """Recovery on the first grid alone: for the iterations of a calibration."""
        b = self.bed(self.ns[0], cl)
        key = (self.ns[0], b.kind, cl.law, cl.form, cl.m, cl.of_difference, cl.dispersion, P, q, True, None)
        u = self.warm[key] = b.solve(cl, P, q, area=area, start=self.warm.get(key))
        return b.outlet(u)[1]

    def recovery_pt(self, cl, P, q, **kw):
        """Recovery in points of percent."""
        return 100 * self.run(cl, P, q, **kw)[1]

    @property
    def restarts(self):
        """Newton starts that did not converge, over all grids."""
        return sum(b.restarts for b in self.beds.values())

    @property
    def solves(self):
        """Newton solves, over all grids."""
        return sum(b.solves for b in self.beds.values())


# ------------------------------------------------------------------ second route: marching and quadrature
def conversion_before_membrane(cl, P, q, length=L_PRE, cat=1.0):
    """Conversion after ``length`` of bed without permeation (E9): root of a quadrature in X = Xe (1 - e^-t)."""
    target = W_CAT / L_BED * cat / feed(q) * length
    xe = equilibrium_conversion(P, cl.K)

    def integrand(t):
        return 0.0 if t == 0 else xe * math.exp(-t) / float(rate_at(cl, P, -xe * math.expm1(-t)))

    def gap(t):
        return quad(integrand, 0, t, epsabs=0, epsrel=1e-11, limit=400)[0] - target
    hi = 1.0
    while gap(hi) < 0:
        hi *= 1.4
        if hi > 20:             # closer than 1e-8 to equilibrium
            return -xe * math.expm1(-20.0)
    t = find_roots(gap, 1e-9, hi, n_scan=6, xtol=1e-13)["roots"]
    if len(t) != 1:
        raise RuntimeError(f"{len(t)} roots for the conversion before the membrane")
    return -xe * math.expm1(-t[0])


def rate_constant(cl, X=X_BARE_450, P=4.0, q=0.5):
    """Rate constant that gives the printed conversion of the bed without membrane (E9, E11)."""
    one = replace(cl, k=1.0)
    val = quad(lambda s: 0.0 if s == 0 else 1 / float(rate_at(one, P, s)), 0, X, epsabs=0, epsrel=1e-11, limit=400)[0]
    return val * feed(q) / W_CAT


def march(cl, P, q, pp=1.0, area=1.0, cat=1.0, l_mem=L_DOUBLE, q_n2=Q_N2):
    """(X, R, N2 leak) by marching the plug-flow balances with scipy LSODA (no grid, no pymrm)."""
    f = feed(q)
    am, aw = math.pi * D_OUT * area / f, W_CAT / L_BED * cat / f

    def rhs(z, s, on):
        X = min(s[0], 1 - 1e-13) if cl.law != "complete" else 1.0
        N = 1 + X - 1.5 * s[1]
        y = 1.5 * (X - s[1]) / N
        J = on * am * flux(cl, P, pp, y) / 1.5 if on else 0.0
        r = 0.0 if cl.law == "complete" else aw * float(rate_at(cl, P, X, s[1]))
        return [r, J, on * math.pi * D_OUT / f * q_n2 * P * 0.5 * X / N]
    if cl.law == "complete":
        s, parts = np.array([1.0, 0.0, 0.0]), ((l_mem, 1),)
    else:
        s = np.array([conversion_before_membrane(cl, P, q, cat=cat), 0.0, 0.0])
        parts = ((l_mem, 1), (L_BED - L_PRE - l_mem, 0))
    for length, on in parts:
        o = solve_ivp(rhs, (0, length), s, args=(on,), method="LSODA", rtol=1e-11, atol=1e-13)
        if o.status != 0:
            raise RuntimeError(o.message)
        s = o.y[:, -1]
    return tuple(s)


def recovery_by_quadrature(cl, P, q, pp=1.0, l_mem=L_DOUBLE):
    """Recovery for complete decomposition from the area integral of 1.5 dR/J (third evaluation).

    For recoveries more than 1e-6 below the ceiling.
    """
    goal = math.pi * D_OUT * l_mem / feed(q)
    rm = ceiling(P, pp)

    def gap(R):
        # s = Rm (1 - e^-t) takes out the pole at the ceiling Rm
        return quad(lambda t: 1.5 * rm * math.exp(-t) / flux(cl, P, pp, 1.5 * (1 + rm * math.expm1(-t))
                                                             / (2 + 1.5 * rm * math.expm1(-t))),
                    0, -math.log1p(-R / rm), epsabs=0, epsrel=1e-10, limit=400)[0] - goal
    t = find_roots(gap, 1e-6, rm - 1e-6, n_scan=6, xtol=1e-14)["roots"]
    if len(t) != 1:
        raise RuntimeError(f"{len(t)} roots for the recovery")
    return t[0]


# ------------------------------------------------------------------ fits and levers
def rms(v):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(v))))


FREE = {"both": ("Pi", "kc"), "membrane": ("Pi",), "film": ("kc",)}


def errors_pt(rx, cl, runs, pp=1.0, area=1.0):
    """Model minus measured recovery, points, for runs (label, P, q, X, R).

    ``pp`` is the permeate pressure (bar) and ``area`` the membrane area over that of the double-sealed
    membrane of the paper (83.57 cm2), the same for all runs.
    """
    return np.array([rx.recovery_pt(cl, r[1], r[2], pp=pp, area=area) - 100 * r[4] for r in runs])


def fit(rx, cl, runs, free=None, pp=1.0, area=1.0):
    """Least-squares fit of the free constants (in log10) to the recoveries.

    The constants in ``cl`` are the start; ``pp`` and ``area`` are passed to ``errors_pt``. Returns the fitted closure and its errors in points.
    """
    free = free or FREE[cl.form]
    x0 = np.log10([getattr(cl, p) for p in free])
    low = np.array([-4.0 if p == "k" else -2.5 for p in free])      # a fit that ends on a bound has one resistance

    def build(v):
        return replace(cl, **{p: 10 ** float(x) for p, x in zip(free, v)})

    s = least_squares(lambda v: errors_pt(rx, build(v), runs, pp, area), x0, diff_step=1e-4, bounds=(low, 2.5),
                      xtol=1e-6, ftol=1e-8, gtol=1e-8)
    if not s.success:
        raise RuntimeError(s.message)
    return build(s.x), s.fun


def calibrate(rx, cl, P, q, R, tol=1e-7):
    """Factor on all conductances (Pi and kc) that returns the recovery R.

    The secant (in the logarithm) runs on the coarse grid; its target is then corrected by the difference between the
    coarse and the extrapolated recovery until the extrapolated one equals R. Returns None when the closure cannot
    reach R; the caller records it.
    """
    try:
        a, b, target = 0.0, 0.05, R
        fa, fb = (rx.coarse(cl, P, q, math.exp(v)) for v in (a, b))
        for _ in range(12):
            for _ in range(40):
                if abs(fb - target) < 0.1 * tol:
                    break
                step = (target - fb) * (b - a) / (fb - fa)
                a, fa = b, fb
                b += min(max(step, -0.7), 0.7)
                if abs(b) > 4:
                    return None
                fb = rx.coarse(cl, P, q, math.exp(b))
            error = rx.run(cl, P, q, area=math.exp(b))[1] - R
            if abs(error) < tol:
                return math.exp(b)
            target -= error
    except (RuntimeError, ZeroDivisionError):
        return None
    return None


def levers(rx, cl, P, q, R, factor=2.0, catalyst=True, both=True):
    """Equal-factor remedies after calibration to one run (E14), in points.

    Returns
    -------
    dict or None
        ``scale``, ``halve`` (permeate pressure divided by ``factor``) and ``double`` (membrane area and, with
        ``catalyst``, catalyst times ``factor``; left out unless ``both``); None when the closure cannot reach R.
    """
    s = calibrate(rx, cl, P, q, R)
    if s is None:
        return None
    halve = rx.run(cl, P, q, pp=1.0 / factor, area=s, tag="halve")[1] - R
    if not both:
        return {"scale": s, "halve": 100 * halve}
    double = rx.run(cl, P, q, area=factor * s, cat=factor if catalyst else 1.0, tag="double")[1] - R
    return {"scale": s, "halve": 100 * halve, "double": 100 * double}


def impurity_ppm(leak, R):
    """N2 in the permeate, ppm, for a leak and a recovery (E15)."""
    return 1e6 * leak / (leak + 1.5 * R)


# ------------------------------------------------------------------ studies: each returns {claim: value}
ALT_PERM = 1.01325      # bar, one standard atmosphere: the other reading of "atmospheric"
SHIFTS = (1.6, 3.3)     # points: gap between two printed 3 bar runs; climb of Fig. 9 as read by eye before the build
RMS_CUT = 1.2           # points, CHOSEN: a closure "describes the runs" below this
LAWS = {"complete": "complete", "first": "first", "tk50": 0.5, "tk25": 0.25}


def printed_study(D, permeated=1.0, n2=1.0, p_perm=1.0, p_alt=ALT_PERM, produced=False, vacuum=True, p_fig9=3.0,
                  selectivity=(Q_H2, Q_N2)):
    """R1, R2 and the bounds of R6: arithmetic on the printed (and digitised) numbers.

    ``D`` holds ``runs`` (label: (P, q, X, R, purity)), ``dead`` (T: (X, R)), ``vac`` (label: (P, R)), ``fig9``
    (array of X, R), ``fig3`` (T: R), ``fig7`` and ``fig8`` ({abscissa: (X, R)}). The other arguments are the
    defects of the break table.
    """
    kw = dict(permeated=permeated, n2=n2)
    R = {a: r[3] * (r[2] if produced else 1.0) for a, r in D["runs"].items()}
    out = {}
    t3 = [a for a in D["runs"] if a.startswith("T3")]
    t4 = ["T3_P5"] + [a for a in D["runs"] if a.startswith("T4")]
    corners = {}
    for a, (P, q, X, _, _) in D["runs"].items():
        out[f"pexit_{a}"] = p_exit(P, X, R[a], **kw)
        out[f"room_{a}"] = 100 * (ceiling(P, p_perm, n2=n2) - R[a])
        corners[a] = p_exit_corners(P, X, R[a], **kw)
    out["c1_pexit_min"] = min(corners[a][0] for a in t3)
    out["c1_pexit_max"] = max(corners[a][1] for a in t3)
    out["c1_corner_half"] = max((corners[a][1] - corners[a][0]) / 2 for a in t3)
    half = 0.05             # points: rounding of the printed recovery at the higher pressure
    for tag, a, b, P in (("2to4", "T3_P2", "T3_P4", 2.0), ("3to6", "T3_P3", "T3_P6", 3.0)):
        cl_lo, cl_hi = 100 * ceiling(P, p_perm, n2=n2), 100 * ceiling(2 * P, p_perm, n2=n2)
        out[f"gain_{tag}"] = 100 * (R[b] - R[a])
        out[f"split_ceiling_{tag}"] = cl_hi - cl_lo
        out[f"split_closer_{tag}"] = out[f"gain_{tag}"] - (cl_hi - cl_lo)
        out[f"c2_excess_{tag}"] = 100 * R[b] - half - cl_lo
        out[f"c3_excess_{tag}"] = 100 * R[b] - half - 100 * ceiling(P, p_alt, n2=n2)
        out[f"gauge_excess_{tag}"] = 100 * R[b] - 100 * ceiling(P + ALT_PERM, p_perm * ALT_PERM, n2=n2)
        out[f"shifted_excess_{tag}"] = out[f"c2_excess_{tag}"] + half - SHIFTS[1]
        out[f"flip_{tag}"] = flip_pressure(P, R[b])
    out["gain_flow"] = 100 * (R["T3_P5"] - R["T4_q10"])
    f6, dead = D["runs"]["F6_P3"], D["dead"]
    v = [(3.0, D["vac"]["V_P3_q05"][1] if vacuum else f6[3]), (4.0, D["vac"]["V_P4_q05_dead"][1] if vacuum else dead[450][1])]
    out["c4_above_min"] = min(100 * (r - ceiling(P, p_perm, n2=n2)) for P, r in v)
    p4 = [out[f"pexit_{a}"] for a in t4]
    out["c5_steps"] = sum(b > a for a, b in zip(p4, p4[1:]))
    out["c5_margin"] = min(b - a for a, b in zip(p4, p4[1:]))
    out["c5_exit_q10"] = p4[-1]
    for T, (X, r) in dead.items():
        out[f"pexit_T5_{T}"] = p_exit(4.0, X, r, **kw)
        out[f"room_T5_{T}"] = 100 * (ceiling(4.0, p_perm, n2=n2) - r)
    for T, r in D["fig3"].items():
        out[f"room_fig3_{T}"] = 100 * (ceiling(5.0, p_perm, n2=n2) - r)
    c9 = 100 * ceiling(p_fig9, p_perm, n2=n2)
    r9 = 100 * D["fig9"][:, 1] * (D["fig9"][:, 0] if produced else 1.0)
    out["c17_below"] = int(np.sum(r9 < c9))
    out["c17_margin"] = float(np.min(np.abs(c9 - r9)))
    out["c17_room_least"] = float(c9 - r9.max())
    out["c17_max"], out["c17_min"] = float(r9.max()), float(r9.min())
    i = int(np.argmax(r9))
    out["c17_pexit_top"] = p_exit(p_fig9, *D["fig9"][i], **kw)
    ev = {a: p_exit(P, 1.0, r, **kw) for a, (P, r) in D["vac"].items()}
    out.update({f"pexit_{a}": x for a, x in ev.items()})
    out["c16_low_max"] = max(ev["V_P1_q05"], ev["V_P3_q05"])
    out["c16_high_min"] = min(ev["V_P1_q10"], ev["V_P4_q05_dead"])
    out["pexit_fig7_P2"] = p_exit(2.0, *D["fig7"][2.0], **kw)
    out["pexit_fig8_q075"] = p_exit(1.0, *D["fig8"][0.75], **kw)
    s = selectivity[0] / selectivity[1]
    out["c15_selectivity"], out["c15_factor"] = s, 4e5 / s
    return out


def starts():
    """The closures of the page: (closure at its start constants, free constants).

    Starts are rounded planning values; the page fits all of them again.
    """
    k = {a: (rate_constant(Closure(law)) if law != "complete" else 0.0) for a, law in LAWS.items()}
    ini = {"complete": (0.155, 0.146), "first": (0.80, 0.271), "tk50": (0.195, 0.229), "tk25": (0.363, 0.639)}
    S = {"complete_both": (Closure(Pi=0.272, kc=0.251), None),
         "disp_both": (Closure(dispersion=True, Pi=0.276, kc=0.267), None)}
    for a, law in LAWS.items():
        S[f"{a}_membrane"] = (Closure(law, "membrane", Pi=ini[a][0], k=k[a]), None)
        S[f"{a}_film"] = (Closure(law, "film", kc=ini[a][1], k=k[a]), None)
    S["tk50_both"] = (Closure(0.5, Pi=0.271, kc=0.569, k=k["tk50"]), None)
    S["linear_both"] = (Closure(m=1.0, Pi=0.133, kc=0.230), None)
    for a, x, y, z in (("first", 0.308, 0.251, 4.1), ("tk25", 0.274, 0.271, 6.7), ("tk50", 0.273, 0.273, 5.5)):
        S[f"{a}_free"] = (Closure(LAWS[a], Pi=x, kc=y, k=z * k[a]), ("Pi", "kc", "k"))
    S["first_film_free"] = (Closure("first", "film", kc=0.215, k=1.26 * k["first"]), ("kc", "k"))
    return S, k


def split_runs(D):
    """The ten tabulated runs as (label, P, q, X, R), and their flow and pressure series."""
    ten = [(a, *r[:4]) for a, r in D["runs"].items() if a != "F6_P3"]
    return ten, [r for r in ten if r[0] == "T3_P5" or r[0].startswith("T4")], [r for r in ten if r[0].startswith("T3")]


def left_out(rx, cl, D, free=None):
    """Fit on the flow series, score on the pressure runs left out, and the reverse: two error arrays."""
    ten, flow, pres = split_runs(D)
    out = []
    for S in (flow, pres):
        c, _ = fit(rx, cl, S, free)
        out.append((c, errors_pt(rx, c, [r for r in ten if r not in S])))
    return out


def lever_table(rx, D, closures, labels, factor=2.0, shift=0.0, both=True):
    """{(closure, run): levers} with the measured recovery lowered by ``shift`` points; None is kept."""
    return {(n, a): levers(rx, c, D["runs"][a][0], D["runs"][a][1], D["runs"][a][3] - shift / 100, factor, both=both)
            for n, c in closures.items() for a in labels}


def least_over_room(D, tab, labels, shift=0.0):
    """Smallest over closures of (gain by halving p_perm) minus the whole room, per run (C8)."""
    return {a: min(v["halve"] - 100 * (ceiling(D["runs"][a][0]) - D["runs"][a][3]) - shift
                   for (n, b), v in tab.items() if b == a and v is not None) for a in labels}


def purity_study(rx, cl, D, q_n2=Q_N2, q_dead=Q_N2_DEAD):
    """N2 leak from the printed permeance against the measured impurity (E15), closure calibrated per run."""
    ppm, ratio = {}, {}
    for a, (P, q, X, R, pur) in D["runs"].items():
        if pur is None:
            continue
        s = calibrate(rx, cl, P, q, R)
        ppm[a] = impurity_ppm(rx.run(cl, P, q, area=s, q_n2=q_n2)[2], R)
        ratio[a] = ppm[a] / (1e4 * (100 - pur))
    P, q, X, R, _ = D["runs"]["T4_q10"]         # dead-end purity at 1 L_N/min: recovery assumed equal to this run
    rd = Reactor(rx.ns, l_mem=L_DEAD)
    s = calibrate(rd, cl, P, q, R)
    dead = impurity_ppm(rd.run(cl, P, q, area=s, q_n2=q_dead)[2], R)
    return ppm, ratio, dead, dead / (1e4 * (100 - D["pure_dead"]))


def ladder(cl, ns=(140, 280, 560, 1120), kind="membrane", P=5.0, q=0.5, tol=1e-9, single=False):
    """Recovery in points on a ladder of grids at the test condition (C12)."""
    v = []
    for n in ns:
        b = Bed(n, kind)
        r = 100 * b.outlet(b.solve(cl, P, q, tol=tol))[1]
        v.append(float(np.float32(r)) if single else r)
    return np.array(v)


def orders(v, ref=None):
    """Observed orders: from successive differences, or from the errors against ``ref``."""
    e = np.abs(np.diff(v)) if ref is None else np.abs(np.asarray(v) - ref)
    return np.log2(e[:-1] / e[1:])


def bare_bed(cl, rx, P=4.0, q=0.5):
    """Conversion of the bed without membrane from the pymrm route, percent."""
    return 100 * rx.run(cl, P, q, area=0.0, tag="bare")[0]


def zero_rate(cl, pressures=(2.0, 4.0, 6.0)):
    """Largest |rate at the equilibrium conversion| over the rate at half that conversion (C13)."""
    x = [(P, equilibrium_conversion(P, cl.K)) for P in pressures]
    return max(abs(float(rate_at(cl, P, xe))) / abs(float(rate_at(cl, P, 0.5 * xe))) for P, xe in x)


def zero_conversion(cl, P=4.0):
    """Conversion at which the rate vanishes without permeation."""
    r = find_roots(lambda X: float(rate_at(cl, P, X)), 0.3, 1 - 1e-9)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} zeros of the rate")
    return r[0]
