"""Ward and Dao (1999): hydrogen permeation through palladium as seven steps in series.

Units: cm, s, mol, atm, K; energies in cal/mol (the paper's kcal/mol times 1000). Fluxes are H atoms,
mol H cm-2 s-1, as in the paper.

Two routes solve the same steady model:

- route A, :func:`solve_chain`: the paper's sequential calculation (p. 218). Given a trial flux, the upstream film,
  the upstream coverage, the subsurface H/Pd ratio, the bulk, the downstream coverage and the downstream gas follow
  in turn; a root on the flux matches the downstream pressure. Every coverage root is taken in the logit
  phi = ln(theta / (1 - theta)), so a coverage near 1 keeps its digits.
- route B, :class:`MembraneFV`: one monolithic Newton system (pymrm) for both surface closures, their coverages and
  the finite-volume bulk, with the two subsurface values as wall unknowns.

The physics functions are written with ``**`` and arithmetic only, so they accept complex arguments; route B uses
that for complex-step derivatives of its four surface rows (exact to round-off).
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import block_diag, csc_array, diags_array, hstack, vstack

from pymrm import construct_div, construct_grad, newton

# ---------------------------------------------------------------- constants (CHOSEN)
R_CAL = 8.314462618 / 4.184      # cal/(mol K): thermochemical calorie; reproduces the 351.6 of Eq. (30)
R_ERG = 8.314462618e7            # erg/(mol K), Eq. (3)
R_ATM = 82.05736148              # cm3 atm/(mol K), C = P/(RT)
ATM = 1.01325e6                  # dyn/cm2 per atm
N_AV = 6.02214076e23             # 1/mol
E = math.e
READINGS = ("L", "U", "Z")       # Eq. (31): each face at its own theta; bracket = 1; bracket at theta -> 0


@dataclass(frozen=True)
class Params:
    """Printed parameters (Table 1, pp. 213-217) and the page's CHOSEN constants, in the paper's units.

    Every field a break row may change is here, so a defect enters everywhere the parameter enters.

    ``Ed``, ``EB``, ``Ediff`` and ``D0`` can be changed alone. ``C31`` and ``dEA`` are not free: Eqs. (23) and (30)
    tie them to the other constants so that a thick membrane gives the Sieverts flux. After a change of ``k0``,
    ``Ns``, ``S0``, ``M`` or ``Ks0`` also set

        C31 = Ks0 * (S0 * ATM)**0.5 / (k0**0.5 * Ns * (2 * pi * M * R_ERG)**0.25)

    (10.128 for the default values; the paper prints 10.154), and after a change of ``KsT`` set

        dEA = -R_CAL * KsT.
    """

    Nb: float = 0.113            # mol Pd/cm3, Table 1
    Ns: float = 2.8e-9           # mol Pd/cm2, Table 1 (CHOSEN over the p. 215 formula; Fig. 9b decides)
    k0: float = 4.8e21           # cm2/(mol H s), Table 1, Eq. (8)
    beta0: float = 6.8e13        # cm3/(mol H s), Table 1, Eq. (19)
    D0: float = 2.9e-3           # cm2/s, Table 1, Eq. (17)
    EB: float = 5300.0           # cal/mol, Table 1
    Ediff: float = 5300.0        # cal/mol, Table 1
    Ed: float = 10000.0          # cal/mol, Table 1 (10 used, p. 220)
    dEA: float = -2000.0         # -R KsT; EA = Ed + EB + dEA (Eq. 15 with dE_ab: EA = 13.3 at Ed = 10, p. 216)
    S0: float = 1.0              # p. 214
    K: float = 0.05              # precursor constant, p. 214
    w: float = 500.0             # cal/mol, p. 214; w/kT read as w/(RT)
    C31: float = 10.154          # Eq. (31) constant as printed (CHOSEN); depends on k0, Ns, S0, M, Ks0 (above)
    c31_texp: float = 0.25       # Eq. (31) temperature exponent
    Ks0: float = 351.6           # atm^0.5, Eq. (30)
    KsT: float = 1007.0          # K, Eq. (30)
    M: float = 2.01588           # g/mol, H2 (CHOSEN; not printed)
    two_pi: bool = True          # Eq. (3) with its 2 pi
    gamma_factor: float = 1.0    # multiplies Gamma (1 in the paper's model)


P0 = Params()


# ---------------------------------------------------------------- quasi-chemical functions
def theta_q(phi):
    """theta and 1 - theta from the logit ``phi``, both to full relative precision (float or complex)."""
    if getattr(phi, "real", phi) >= 0:
        ex = E ** (-phi)
        return 1.0 / (1.0 + ex), ex / (1.0 + ex)
    ex = E ** phi
    return ex / (1.0 + ex), 1.0 / (1.0 + ex)


def quasi_chemical(theta, q, e, K):
    """theta00 (Eq. 5), F (Eq. 11), G (Eq. 6) and the Eq. (31) bracket G theta / (F (1 - theta)^2).

    Written without cancellation at either end: ``q`` = 1 - theta is passed separately, and
    s = sqrt(1 - 4 theta q (1 - e)) with e = exp(-w/RT) enters only through s + 1.
    """
    sp = (1.0 - 4.0 * theta * q * (1.0 - e)) ** 0.5 + 1.0
    th00 = 2.0 * q * q * (1.0 - 2.0 * theta * (1.0 - e) / sp) / sp
    f = 2.0 * theta * (1.0 - 2.0 * q * (1.0 - e) / sp) / sp
    den = 1.0 + K * (1.0 / th00 - 1.0)
    return th00, f, 1.0 / den, theta / (f * q * q * den)


@dataclass(frozen=True)
class Case:
    """One temperature, parameter set, reading of Eq. (31) and sticking law.

    Parameters
    ----------
    T : float
        Temperature (K).
    p : Params
        Parameters.
    reading : {"L", "U", "Z"}
        Eq. (31) at each face's own coverage (L), with the bracket set to 1 (U), or at theta -> 0 (Z).
    langmuir : bool
        Langmuir sticking (Eq. 4) and desorption (Eq. 7) instead of the quasi-chemical Eqs. (5)-(12).
    """

    T: float
    p: Params = P0
    reading: str = "L"
    langmuir: bool = False

    @cached_property
    def e(self):
        return math.exp(-self.p.w / (R_CAL * self.T))

    @cached_property
    def kd(self):
        """Eq. (8), cm2/(mol H s)."""
        return self.p.k0 * math.exp(-2.0 * self.p.Ed / (R_CAL * self.T))

    @cached_property
    def beta_d(self):
        """Eq. (19)."""
        return self.p.beta0 * math.exp(-self.p.EB / (R_CAL * self.T))

    @cached_property
    def D(self):
        """Eq. (17), cm2/s."""
        return self.p.D0 * math.exp(-self.p.Ediff / (R_CAL * self.T))

    @cached_property
    def EA(self):
        return self.p.Ed + self.p.EB + self.p.dEA

    @cached_property
    def nu_factor(self):
        return math.exp(-self.EA / (R_CAL * self.T))

    @cached_property
    def gamma(self):
        """Eq. (3) per atm: mol H2 cm-2 s-1 atm-1."""
        p = self.p
        return p.gamma_factor * ATM / math.sqrt((2.0 * math.pi if p.two_pi else 1.0) * p.M * R_ERG * self.T)

    @cached_property
    def Ks(self):
        """Eq. (30), atm^0.5."""
        return self.p.Ks0 * math.exp(-self.p.KsT / self.T)

    def functions(self, theta, q):
        """(F, G, bracket) of the sticking law in use."""
        if self.langmuir:
            return theta, q * q, 1.0 + 0.0 * theta
        _, f, g, br = quasi_chemical(theta, q, self.e, self.p.K)
        return f, g, br

    def ratio(self, theta, q):
        """beta0 / nu0, Eq. (31) under the reading."""
        base = self.p.C31 / self.T ** self.p.c31_texp
        if self.reading == "U":
            return base + 0.0 * theta
        if self.reading == "Z":
            return base / math.sqrt(self.e) + 0.0 * theta
        return base * self.functions(theta, q)[2] ** 0.5

    def ads(self, theta, q, P):
        """Eqs. (2)-(3) with (6) or (4): adsorption rate in H atoms at H2 pressure P (atm)."""
        return 2.0 * self.p.S0 * self.functions(theta, q)[1] * self.gamma * P

    def des(self, theta, q):
        """Eqs. (9)-(12) with z = 4 (or Eq. 7): 2 kd Ns^2 theta F(theta)."""
        return 2.0 * self.kd * self.p.Ns ** 2 * theta * self.functions(theta, q)[0]

    def s2b(self, theta, q, X):
        """Net surface-to-bulk rate, Eq. (13) minus Eq. (18), with nu0 = beta0 / ratio."""
        p = self.p
        nud = p.beta0 / self.ratio(theta, q) * self.nu_factor
        return p.Ns * p.Nb * (nud * theta * (1.0 - X) - self.beta_d * X * q)


def _root_phi(fun, lo=-60.0, hi=60.0):
    """Root of a coverage balance in phi; None when [lo, hi] holds no sign change."""
    flo, fhi = fun(lo), fun(hi)
    if flo * fhi > 0:
        return None
    return brentq(fun, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500)


# codehealth: allow params -- the paper's chain needs the case, thickness, trial flux, gas pressure and two films
def _chain(c, L, J, p1, h1, h2):
    """The paper's sequence (p. 218) for a trial flux J; None where a step has no solution."""
    p = c.p
    p1s = p1 if h1 is None else p1 - J * R_ATM * c.T / (2.0 * h1)     # Eq. (1), high side
    if p1s <= 0:
        return None
    phi1 = _root_phi(lambda ph: c.ads(*theta_q(ph), p1s) - c.des(*theta_q(ph)) - J)
    if phi1 is None:
        return None
    t1, q1 = theta_q(phi1)
    nud1 = p.beta0 / c.ratio(t1, q1) * c.nu_factor
    x1 = (nud1 * t1 - J / (p.Ns * p.Nb)) / (nud1 * t1 + c.beta_d * q1)   # s2b(theta1, X1) = J
    x2 = x1 - J * L / (c.D * p.Nb)                                      # Eq. (16)
    if x2 <= 0:
        return None
    phi2 = _root_phi(lambda ph: -c.s2b(*theta_q(ph), x2) - J)
    if phi2 is None:
        return None
    t2, q2 = theta_q(phi2)
    g2 = c.functions(t2, q2)[1]
    p2s = (c.des(t2, q2) - J) / (2.0 * p.S0 * g2 * c.gamma)           # des - ads(P2s) = J
    p2c = p2s if h2 is None else p2s - J * R_ATM * c.T / (2.0 * h2)    # Eq. (1), low side
    return {"J": J, "theta1": t1, "q1": q1, "X1": x1, "X2": x2, "theta2": t2, "q2": q2,
            "P1s": p1s, "P2s": p2s, "P2": p2c, "ratio1": c.ratio(t1, q1), "ratio2": c.ratio(t2, q2)}


@lru_cache(maxsize=None)
# codehealth: allow params -- one operating point: case, thickness, two gas pressures and two optional films
def solve_chain(c, L, p1, p2=0.0, h1=None, h2=None):
    """Route A: the paper's sequential calculation with a root on ln J.

    Parameters
    ----------
    c : Case
    L : float
        Thickness (cm).
    p1, p2 : float
        Gas H2 pressures (atm), high and low side.
    h1, h2 : float or None
        Film mass transfer coefficients (cm/s); None omits the film.

    Returns
    -------
    dict
        J (mol H cm-2 s-1), theta1, q1 = 1 - theta1, X1, X2, theta2, q2, P1s, P2s, P2, ratio1, ratio2.
    """

    def res(lj):
        st = _chain(c, L, math.exp(lj), p1, h1, h2)
        return -1.0 if st is None else (st["P2"] - p2) / (1.0 + p2)

    grid = np.linspace(math.log(1e-16), math.log(10.0), 80)
    prev = res(grid[0])
    for a, b in zip(grid[:-1], grid[1:]):
        cur = res(b)
        if prev > 0 >= cur:
            lj = brentq(res, a, b, xtol=1e-15, rtol=1e-15, maxiter=500)
            st = _chain(c, L, math.exp(lj), p1, h1, h2)
            if st is None or abs(st["P2"] - p2) > 1e-9 * (1.0 + p2):
                raise RuntimeError(f"route A stopped at an edge, not a root (T = {c.T}, L = {L})")
            return st
        prev = cur
    raise RuntimeError(f"route A: no bracket (T = {c.T}, L = {L}, P1 = {p1})")


def theta_eq(c, P):
    """Coverage at adsorption-desorption equilibrium with the gas (zero net flux)."""
    return theta_q(_root_phi(lambda ph: c.ads(*theta_q(ph), P) - c.des(*theta_q(ph))))[0]


def j_sieverts(c, L, p1, p2=0.0):
    """Eqs. (16), (28), (30): diffusion-limited flux with Sieverts equilibrium at both faces."""
    return c.D * c.p.Nb * (math.sqrt(p1) - math.sqrt(p2)) / (c.Ks * L)


def limits(c, L=1e-4):
    """Fig. 11 closed forms at P1 = 1 atm: the flux of each forward step when it alone limits.

    The surface-to-bulk limit (theta1 = 1, X1 = 0) is returned for the three readings of Eq. (31): under L the
    bracket tends to e/K as theta -> 1.
    """
    p = c.p
    base = p.C31 / c.T ** p.c31_texp
    s2b = {"U": base, "Z": base / math.sqrt(c.e), "L": base * math.sqrt(c.e / p.K)}
    out = {"bulk_to_surface": p.Ns * p.Nb * c.beta_d,
           "adsorption": 2.0 * p.S0 * c.gamma,
           "diffusion_1um": j_sieverts(c, L, 1.0),
           "desorption": 2.0 * c.kd * p.Ns ** 2}
    for r, v in s2b.items():
        out[f"surface_to_bulk_{r}"] = p.Ns * p.Nb * p.beta0 / v * c.nu_factor
    return out


def t_star(L, p=P0, P1=1.0, R=R_CAL):
    """Temperature where the desorption limit 2 kd Ns^2 equals the Sieverts diffusion limit (closed form).

    ``R`` (cal/(mol K)) is the gas constant of the Arrhenius factors (the printed constants fix it only to an interval).
    """
    lhs = math.log(2.0 * p.k0 * p.Ns ** 2 * p.Ks0 * L / (p.D0 * p.Nb * math.sqrt(P1)))
    return ((2.0 * p.Ed - p.Ediff) / R + p.KsT) / lhs


def n_local(fun, P, h=1e-3):
    """d ln J / d ln P by central differences in ln P, Richardson-extrapolated over h and h/2 (CHOSEN h)."""
    def d(hh):
        return (math.log(fun(P * math.exp(hh))) - math.log(fun(P * math.exp(-hh)))) / (2.0 * hh)
    return (4.0 * d(h / 2.0) - d(h)) / 3.0


def fit_nls(P, J):
    """Exponent of J = a P^n by least squares on J (a eliminated in closed form, root on dSSE/dn)."""
    P, J = np.asarray(P, float), np.asarray(J, float)

    def dsse(n):
        # SSE(n) = sum J^2 - (sum J P^n)^2 / sum P^2n; its derivative in closed form
        s1, s2 = np.sum(J * P ** n), np.sum(P ** (2 * n))
        ds1, ds2 = np.sum(J * P ** n * np.log(P)), np.sum(2 * P ** (2 * n) * np.log(P))
        return -(2 * s1 * ds1 * s2 - s1 ** 2 * ds2) / s2 ** 2
    return brentq(dsse, 0.01, 2.0, xtol=1e-14)


def fit_loglog(P, J):
    """Exponent of a straight line through ln J against ln P (least squares)."""
    return float(np.polyfit(np.log(P), np.log(J), 1)[0])


class MembraneFV:
    """Route B: the steady model without its two gas films (five of the seven steps) as one Newton system (pymrm).

    Unknowns ``u = [phi1, x_w1, x_1 .. x_n, x_w2, phi2]`` with phi = ln(theta / (1 - theta)) and x = X Ks(T)
    (order one): the upstream coverage, the subsurface value at x = 0 (wall unknown), ``n`` cells of a uniform grid
    over the membrane (layout ``(n, 1)``), the subsurface value at x = L (wall unknown) and the downstream coverage.
    Rows, each divided by the Sieverts flux J_S:

    - upstream surface: ads(theta1) - des(theta1) - s2b(theta1, X_w1) = 0;
    - upstream face: s2b(theta1, X_w1) - J_face[0] = 0;
    - cells: J_face[i+1] - J_face[i] = 0 (``construct_div`` times the cell width);
    - downstream face: J_face[n] + s2b(theta2, X_w2) = 0;
    - downstream surface: -s2b(theta2, X_w2) - (des(theta2) - ads(theta2, P2)) = 0.

    J_face = -D Nb dX/dz from ``construct_grad`` with Dirichlet walls whose values are the unknowns x_w1, x_w2
    (through ``shapes_d``). The bulk is linear and its operators are assembled once; the four surface rows are
    differentiated by complex step (exact to round-off).

    Parameters
    ----------
    c : Case
    L : float
        Thickness (cm).
    n : int
        Number of cells.
    p1, p2 : float
        Gas pressures (atm); no films.
    wall : float
        Factor on the gradient at the two wall faces (1 in the model; 0.5, a full cell for the half cell, is a
        break row of this route only).
    """

    # codehealth: allow params -- one case, thickness, grid, two pressures and a route-only break-row factor
    def __init__(self, c, L, n, p1=1.0, p2=0.0, wall=1.0):
        self.c, self.L, self.n, self.p1, self.p2 = c, float(L), int(n), float(p1), float(p2)
        self.xs = 1.0 / c.Ks                                   # X = x / Ks
        self.js = j_sieverts(c, L, 1.0)
        x_f = np.linspace(0.0, self.L, self.n + 1)
        # Dirichlet at both faces, a dX/dn + b X = d with a = 0, b = 1: X(0) = x_w1, X(L) = x_w2; with shapes_d,
        # d = 1 multiplies the external wall unknowns, so no operator changes during the solve.
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
        grad, g_lo, g_hi = construct_grad((self.n, 1), x_f, None, bc, axis=0, shapes_d=((1, 1), (1, 1)))
        G = hstack([g_lo, grad, g_hi], format="csc")          # (n + 1) faces x [x_w1, cells, x_w2]
        if wall != 1.0:
            w = np.ones(self.n + 1)
            w[0] = w[-1] = wall
            G = diags_array(w, format="csc") @ G
        self.Jf = -c.D * c.p.Nb * self.xs / self.js * G       # scaled face fluxes, linear in x
        div = construct_div((self.n, 1), x_f, nu=0, axis=0)    # nu = 0: plane membrane
        bulk = diags_array(np.diff(x_f), format="csc") @ div @ self.Jf
        m = self.n + 4
        zero = csc_array((1, 1))
        # constant part of every row: [phi1 | x_w1 cells x_w2 | phi2]
        rows = [csc_array((1, m)),
                hstack([zero, -self.Jf[[0], :], zero], format="csc"),
                hstack([csc_array((self.n, 1)), bulk, csc_array((self.n, 1))], format="csc"),
                hstack([zero, self.Jf[[self.n], :], zero], format="csc"),
                csc_array((1, m))]
        self.A = vstack(rows, format="csc")

    def _up(self, phi1, x1):
        c = self.c
        t, q = theta_q(phi1)
        s = c.s2b(t, q, x1 * self.xs) / self.js
        return (c.ads(t, q, self.p1) - c.des(t, q)) / self.js - s, s

    def _down(self, phi2, x2):
        c = self.c
        t, q = theta_q(phi2)
        b = -c.s2b(t, q, x2 * self.xs) / self.js
        return -b, b - (c.des(t, q) - c.ads(t, q, self.p2)) / self.js

    def residual(self, u):
        """Residual and Jacobian of the system."""
        u = np.asarray(u, dtype=float).ravel()
        n, h = self.n, 1e-30
        res = self.A @ u
        r0, s1 = self._up(u[0], u[1])
        r2, r3 = self._down(u[-1], u[-2])
        res[0] += r0
        res[1] += s1
        res[n + 2] += r2
        res[n + 3] += r3
        # complex-step derivatives of the nonlinear surface parts (exact to round-off)
        up_p, up_x = self._up(u[0] + 1j * h, u[1]), self._up(u[0], u[1] + 1j * h)
        dn_p, dn_x = self._down(u[-1] + 1j * h, u[-2]), self._down(u[-1], u[-2] + 1j * h)
        # upstream block: rows (0, 1) x unknowns (phi1, x_w1); downstream block: rows (n+2, n+3) x (x_w2, phi2)
        up = np.array([[up_p[0].imag, up_x[0].imag], [up_p[1].imag, up_x[1].imag]]) / h
        dn = np.array([[dn_x[0].imag, dn_p[0].imag], [dn_x[1].imag, dn_p[1].imag]]) / h
        jac = self.A + block_diag([up, csc_array((n, n)), dn], format="csc")
        return res, jac

    def guess(self):
        """Local closures only: theta1 at gas equilibrium; a trial flux J0, half the smaller of the Sieverts and
        desorption limits; theta2 from the downstream balance at J0; X linear with the drop J0 L / (D Nb)."""
        c = self.c
        phi1 = _root_phi(lambda ph: c.ads(*theta_q(ph), self.p1) - c.des(*theta_q(ph)))
        j0 = 0.5 * min(self.js * (math.sqrt(self.p1) - math.sqrt(self.p2)), 2.0 * c.kd * c.p.Ns ** 2)
        phi2 = _root_phi(lambda ph: c.des(*theta_q(ph)) - c.ads(*theta_q(ph), self.p2) - j0)
        x1 = math.sqrt(self.p1)
        x2 = x1 - j0 * self.L / (c.D * c.p.Nb * self.xs)
        z = np.concatenate([[0.0], (np.arange(self.n) + 0.5) / self.n, [1.0]])
        return np.concatenate([[phi1], x1 + (x2 - x1) * z, [phi2]])

    def solve(self, tol=1e-12, maxfev=50):
        """Undamped Newton from the local closures; one damped restart if that fails (counted).

        Returns
        -------
        dict
            J (mean face flux), spread (relative spread of the face fluxes), theta1, theta2, X1, X2 (wall values),
            nit, restarts.
        """
        restarts = 0
        sol = newton(self.residual, self.guess(), tol=tol, maxfev=maxfev, damping="none", stagnation=True)
        if not sol.success:
            restarts = 1
            sol = newton(self.residual, self.guess(), tol=tol, maxfev=200, damping="monotone", stagnation=True)
            if not sol.success:
                raise RuntimeError(f"MembraneFV n = {self.n}, T = {self.c.T}: {sol.message}")
        u = np.asarray(sol.x, dtype=float).ravel()
        jf = (self.Jf @ u[1:-1]) * self.js
        jm = float(np.mean(jf))
        return {"J": jm, "spread": float(np.ptp(jf) / abs(jm)), "theta1": theta_q(u[0])[0],
                "theta2": theta_q(u[-1])[0], "X1": u[1] * self.xs, "X2": u[-2] * self.xs,
                "nit": int(sol.nit), "restarts": restarts}


def with_params(c, **kw):
    """The same case with some parameters replaced."""
    return replace(c, p=replace(c.p, **kw))
