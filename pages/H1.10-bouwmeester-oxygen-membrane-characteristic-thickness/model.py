"""Oxygen permeation through a mixed-conducting oxide membrane with surface exchange at both faces.

The model of Bouwmeester, Kruidhof and Burggraaf (1994), Eq. (3): Wagner transport in the bulk, a linear
(Onsager) exchange law at each face, with the BE25 power laws of Eq. (9), sigma_el = sigma_r (P/P_ref)^a and
j0 = j_r (P/P_ref)^m. The unknown is s = ln(P / P_ref); the flux is in mol O2 cm-2 s-1, lengths in cm and
conductivity in S cm-1 (Table 1 units).

Three routes solve the same model:

- :func:`kirchhoff` (closed form): with Phi(s) = (sigma_r / a) e^(a s) the bulk flux is exactly
  J L / K = Phi(s1) - Phi(s2), and the two surface laws give s1, s2 as functions of J, so J is one scalar root;
- :func:`bvp_flux` (scipy ``solve_bvp`` on s and J), a general route with no closed form;
- :class:`MembraneFV` (pymrm): cell-centred finite volumes with the two surface values as wall unknowns
  (``construct_grad`` with ``shapes_d``), ``construct_div`` and ``newton`` with the exact Jacobian.

Also here: Eq. (6) and Eq. (8) with rounding corners of printed entries (Tables 1 and 2).
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
from scipy.sparse import diags_array, eye_array, hstack, vstack

from pymrm import NewtonBreakdown, construct_div, construct_grad, newton

R_GAS = 8.314462618       # J mol-1 K-1 (CODATA; CHOSEN, the paper prints none)
FARADAY = 96485.33212     # C mol-1 (CODATA; CHOSEN)
P_REF = 1.0e5             # Pa, the anchor of the power laws (Table 1's 1e5 Pa rows, CHOSEN)
READINGS = ("A", "B", "C", "D")
ALL_READINGS = READINGS + ("E",)


@dataclass(frozen=True)
class Case:
    """One membrane case: BE25 at one temperature under one reading of where j0 is evaluated.

    Parameters
    ----------
    T_C : float
        Temperature (degC).
    sigma_r, j_r : float
        sigma_el (S cm-1) and j0 (mol O2 cm-2 s-1) at ``P_REF`` (Table 1, 1e5 Pa rows).
    a, m : float
        Exponents of sigma_el and j0 in P (Eq. 9: 1/4 and 5/8).
    P1, P2 : float
        Feed and permeate oxygen pressures (Pa).
    reading : str
        Where j0 sits at a finite gradient: ``"A"`` each face at its gas, ``"B"`` each face at its solid surface
        value, ``"C"`` both at j0(P1), ``"D"`` both at j0(P2), ``"E"`` each face with the rate averaged over
        ln P between its gas and its solid surface, J = (j_r / m)(P_gas^m - P_solid^m) in units of ``P_REF``
        (the page's own choice, not printed in the paper).
    t_ion : float
        Ionic transference number, constant over the thickness (Table 1 prints 1 for BE25). Where it varies, set 1 and
        give ``sigma_r`` and ``a`` for the product t_el t_ion sigma_total.
    kelvin : float
        Offset from degC to K (273.15; a break row sets 0).
    """

    T_C: float
    sigma_r: float
    j_r: float
    a: float = 0.25
    m: float = 0.625
    P1: float = 1.0e5
    P2: float = 10.0
    reading: str = "A"
    t_ion: float = 1.0
    kelvin: float = 273.15

    @property
    def T(self):
        return self.T_C + self.kelvin

    @property
    def K(self):
        """RT/(16 F^2), so that K sigma ds/dx is the Wagner flux of Eq. (3) (t_el t_ion sigma_tot = t_ion sigma_el)."""
        return R_GAS * self.T / (16.0 * FARADAY ** 2)

    @property
    def sg1(self):
        return np.log(self.P1 / P_REF)

    @property
    def sg2(self):
        return np.log(self.P2 / P_REF)

    def sigma(self, s):
        """Bulk conductivity t_ion sigma_el at s (S cm-1)."""
        return self.t_ion * self.sigma_r * np.exp(self.a * s)

    def phi(self, s):
        """Kirchhoff potential, dPhi/ds = t_ion sigma(s)."""
        if self.a == 0.0:
            return self.t_ion * self.sigma_r * s
        return self.t_ion * self.sigma_r / self.a * np.exp(self.a * s)

    def j0(self, s):
        """Exchange rate j0 at s (Eq. 9 form)."""
        return self.j_r * np.exp(self.m * s)


# codehealth: allow params -- the four printed Table 1 entries of one row, each cornered separately, and two break-row constants
def lc_eq6(T_C, t_ion, sigma_el, j0, f2=8.0, kelvin=273.15):
    """Characteristic thickness by Eq. (6), L_c = R T t_ion sigma_el / (f2 F^2 j0), in cm (f2 = 8 printed)."""
    return R_GAS * (T_C + kelvin) * t_ion * sigma_el / (f2 * FARADAY ** 2 * j0)


def lc_case(case, f2=8.0):
    """Eq. (6) at the anchor pressure of a case."""
    return lc_eq6(case.T_C, case.t_ion, case.sigma_r, case.j_r, f2=f2, kelvin=case.kelvin)


def half_unit(text):
    """Half a unit of the last printed digit of a number written as a string ('2.1e-3', '1.3', '1230')."""
    t = text.strip().lower()
    mant, _, exp = t.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-dec + (int(exp) if exp else 0))


def sig_digits(text):
    """Number of significant digits of a printed mantissa."""
    mant = text.strip().lower().partition("e")[0].replace(".", "").lstrip("0")
    return len(mant)


def corner_range(fun, texts, exact=()):
    """Smallest and largest of ``fun(*values)`` over the rounding corners of the printed ``texts``.

    Entries whose index is in ``exact`` are taken as exact (no half unit).
    """
    vals = [float(t) for t in texts]
    spans = [(v,) if i in exact else (v - half_unit(t), v + half_unit(t))
             for i, (v, t) in enumerate(zip(vals, texts))]
    out = [fun(*c) for c in product(*spans)]
    return min(out), max(out), len(out)


def overlap_half_units(lo, hi, printed):
    """Overlap of [lo, hi] with the rounding interval of a printed entry, in half units (negative: a gap)."""
    p, h = float(printed), half_unit(printed)
    return (min(hi, p + h) - max(lo, p - h)) / h


def rounds_to(value, printed):
    """Whether ``value`` lies within half a unit of the printed entry (ties included), i.e. may print as it."""
    return abs(value - float(printed)) <= half_unit(printed) * (1.0 + 1e-12)


# --- the finite-gradient model: surface states and the Kirchhoff closed form -----------------------------

def _j0_faces(case, s1=None, s2=None):
    """(j0', j0'') under the case's reading; reading B needs the surface values."""
    r = case.reading
    if r == "A":
        return case.j0(case.sg1), case.j0(case.sg2)
    if r == "B":
        return case.j0(s1), case.j0(s2)
    if r == "C":
        return case.j0(case.sg1), case.j0(case.sg1)
    if r == "D":
        return case.j0(case.sg2), case.j0(case.sg2)
    if r == "E":
        raise ValueError("reading E has no constant face rates: use surface_states or j_top")
    raise ValueError(f"unknown reading {r!r}")


def j_max_feed(case):
    """Largest flux the feed-face law admits (reading B only: j0(s1)(sg1 - s1) peaks at s1 = sg1 - 1/m)."""
    if case.reading != "B":
        return np.inf
    return case.j0(case.sg1 - 1.0 / case.m) / case.m


def l_min_B(case):
    """Smallest thickness on reading B's kept branch s1 in [sg1 - 1/m, sg1] (cm).

    The kept branch ends at the flux ``j_max_feed``, where the feed law peaks; its thickness is
    ``K (Phi(s1) - Phi(s2)) / J_max`` with ``s1 = sg1 - 1/m`` and ``s2`` the permeate surface value at that flux.
    """
    Jm = j_max_feed(case)
    s1 = case.sg1 - 1.0 / case.m
    s2 = brentq(lambda s: case.j0(s) * (s - case.sg2) - Jm, case.sg2, case.sg1 + 1.0, xtol=1e-15, rtol=1e-15)
    return case.K * (case.phi(s1) - case.phi(s2)) / Jm


def surface_states(case, J):
    """Solid surface values (s1, s2) at flux J from the two surface laws of Eq. (3)."""
    if case.reading == "E":
        # J = (j_r / m)(exp(m sg1) - exp(m s1)) at the feed face and (j_r / m)(exp(m s2) - exp(m sg2)) at the permeate face
        k = case.m * J / case.j_r
        return (np.log(np.exp(case.m * case.sg1) - k) / case.m, np.log(np.exp(case.m * case.sg2) + k) / case.m)
    if case.reading != "B":
        j1, j2 = _j0_faces(case)
        return case.sg1 - J / j1, case.sg2 + J / j2
    # reading B: J = j0(s1)(sg1 - s1) on the branch s1 in [sg1 - 1/m, sg1]; J = j0(s2)(s2 - sg2), s2 >= sg2
    if J <= 0.0:
        return case.sg1, case.sg2
    s1 = brentq(lambda s: case.j0(s) * (case.sg1 - s) - J, case.sg1 - 1.0 / case.m, case.sg1,
                xtol=1e-15, rtol=1e-15)
    s2 = brentq(lambda s: case.j0(s) * (s - case.sg2) - J, case.sg2, case.sg1 + 1.0,
                xtol=1e-15, rtol=1e-15)
    return s1, s2


def j_top(case, faces=2):
    """Surface-only flux (zero bulk resistance, s1 = s2) under a constant-j0 reading or reading E.

    ``faces=1`` keeps the feed face only (a break row).
    """
    if case.reading == "E":
        e = case.j_r / case.m * (np.exp(case.m * case.sg1) - np.exp(case.m * case.sg2))
        return e if faces == 1 else e / 2.0
    j1, j2 = _j0_faces(case)
    d = case.sg1 - case.sg2
    return d * j1 if faces == 1 else d / (1.0 / j1 + 1.0 / j2)


def j_wagner(case, L, mean="kirchhoff"):
    """Wagner flux with no surface resistance; ``mean="arithmetic"`` averages sigma at the two gases (break row)."""
    if mean == "arithmetic":
        return case.K * 0.5 * (case.sigma(case.sg1) + case.sigma(case.sg2)) * (case.sg1 - case.sg2) / L
    return case.K * (case.phi(case.sg1) - case.phi(case.sg2)) / L


def _j_upper(case):
    if case.reading == "B":
        return j_max_feed(case)
    return j_top(case)


def kirchhoff(case, L):
    """Closed-form flux at thickness L: the root of K (Phi(s1) - Phi(s2)) / L = J.

    Returns
    -------
    dict
        ``J`` (mol O2 cm-2 s-1), ``s1``, ``s2`` (surface values of ln(P/P_REF)).
    """
    def f(J):
        s1, s2 = surface_states(case, J)
        return case.K * (case.phi(s1) - case.phi(s2)) / L - J

    hi = _j_upper(case)
    if f(hi) > 0.0:
        raise ValueError(f"no flux at this thickness on the branch connected to equilibrium "
                         f"(reading B: L must exceed l_min_B = {l_min_B(case):.4g} cm)" if case.reading == "B"
                         else "no flux at this thickness on the physical branch")
    J = brentq(f, 0.0, hi, xtol=1e-300, rtol=1e-15, maxiter=500)
    s1, s2 = surface_states(case, J)
    return {"J": J, "s1": s1, "s2": s2}


def kirchhoff_profile(case, L, x, sol=None):
    """Exact s(x) from Phi(s(x)) = Phi(s1) - J x / K."""
    sol = kirchhoff(case, L) if sol is None else sol
    ph = case.phi(sol["s1"]) - sol["J"] * np.asarray(x) / case.K
    if case.a == 0.0:
        return ph / (case.t_ion * case.sigma_r)
    return np.log(case.a * ph / (case.t_ion * case.sigma_r)) / case.a


def dlnJ_dlnL(case, L):
    """d ln J / d ln L of the closed form (implicit differentiation; constant-j0 readings)."""
    sol = kirchhoff(case, L)
    j1, j2 = _j0_faces(case)
    return -1.0 / (1.0 + case.K / L * (case.sigma(sol["s1"]) / j1 + case.sigma(sol["s2"]) / j2))


def j_half(case):
    """Flux at which the bulk takes half the Kirchhoff drop: Phi(s1) - Phi(s2) = (Phi(sg1) - Phi(sg2)) / 2."""
    half = 0.5 * (case.phi(case.sg1) - case.phi(case.sg2))

    def h(J):
        s1, s2 = surface_states(case, J)
        return case.phi(s1) - case.phi(s2) - half

    return brentq(h, 0.0, _j_upper(case), xtol=1e-300, rtol=1e-15, maxiter=500)


def l_half(case):
    """Half-flux thickness: J(L) = J_W(L) / 2. J_half does not depend on L, so L = K dPhi_g / (2 J_half)."""
    return case.K * (case.phi(case.sg1) - case.phi(case.sg2)) / (2.0 * j_half(case))


# --- second general route: scipy solve_bvp -----------------------------------------------------------------

def bvp_flux(case, L, j0_factor=1.0, tol=1e-10):
    """Flux by ``solve_bvp`` on y = (s, J / J_W) over xi = x / L; ``j0_factor`` scales j0 in the
    boundary rows of this route only (a break row)."""
    jw = j_wagner(case, L)

    def ode(xi, y):
        return np.vstack([-L * y[1] * jw / (case.K * case.sigma(y[0])), np.zeros_like(y[1])])

    def bc(ya, yb):
        if case.reading == "E":
            q1 = case.j_r / case.m * (np.exp(case.m * case.sg1) - np.exp(case.m * ya[0]))
            q2 = case.j_r / case.m * (np.exp(case.m * yb[0]) - np.exp(case.m * case.sg2))
            return np.array([ya[1] * jw - j0_factor * q1, yb[1] * jw - j0_factor * q2]) / jw
        if case.reading == "B":
            j1, j2 = case.j0(ya[0]), case.j0(yb[0])
        else:
            j1, j2 = _j0_faces(case)
        return np.array([ya[1] * jw - j0_factor * j1 * (case.sg1 - ya[0]),
                         yb[1] * jw - j0_factor * j2 * (yb[0] - case.sg2)]) / jw

    xi = np.linspace(0.0, 1.0, 101)
    y0 = np.vstack([case.sg1 + (case.sg2 - case.sg1) * xi, np.full_like(xi, 0.5)])
    res = solve_bvp(ode, bc, xi, y0, tol=tol, bc_tol=1e-13, max_nodes=100000)
    if res.status != 0:
        raise RuntimeError(f"solve_bvp: {res.message}")
    return float(res.y[1, 0] * jw)


# --- pymrm route -------------------------------------------------------------------------------------------

class MembraneFV:
    """Finite-volume solve of the membrane with the two surface values as wall unknowns.

    Unknowns ``u = [s1, s_1 .. s_n, s2]`` (shape ``(n + 2, 1)``): ``n`` cells of s = ln(P / P_REF) on a uniform
    grid over [0, L] and the solid's surface values at the two faces. Rows: the feed-face law, the cell balances
    div(J) = 0 and the permeate-face law. The bulk flux at the faces is J_f = -K sigma_f ds/dx, with ds/dx from
    ``construct_grad`` (Dirichlet walls whose values are the unknowns s1, s2 through ``shapes_d``) and sigma_f the
    arithmetic mean of the two cells' sigma (CHOSEN) or, at a wall, sigma of the wall value. All operators are
    constant and assembled once; the Jacobian is exact.

    Parameters
    ----------
    case : Case
    L : float
        Thickness (cm).
    n : int
        Number of cells.
    face : {"arithmetic", "left"}
        Face conductivity; ``"left"`` takes the left cell (a break row).
    sigma_factor : float
        Multiplies sigma in this route only (a break row).
    """

    # codehealth: allow params -- one case, its thickness and grid, and two pymrm-route-only break-row switches
    def __init__(self, case, L, n, face="arithmetic", sigma_factor=1.0):
        self.case, self.L, self.n = case, float(L), int(n)
        self.sigma_factor = float(sigma_factor)
        self.x_f = np.linspace(0.0, self.L, self.n + 1)
        self.x_c = 0.5 * (self.x_f[1:] + self.x_f[:-1])
        # Dirichlet at both faces, a ds/dn + b s = d with a = 0, b = 1: s(0) = s1 and s(L) = s2.
        # With shapes_d, d = 1 multiplies the external wall unknowns, so the operators do not depend on them.
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 0.0, "b": 1.0, "d": 1.0})
        grad, g_lo, g_hi = construct_grad((self.n, 1), self.x_f, None, bc, axis=0, shapes_d=((1, 1), (1, 1)))
        self.G = hstack([g_lo, grad, g_hi], format="csc")        # (n + 1) faces x (n + 2) unknowns
        div = construct_div((self.n, 1), self.x_f, nu=0, axis=0)  # nu = 0: plane membrane
        dx = np.diff(self.x_f)
        nf = self.n + 1
        # rows: the feed face (face 0), the cell balances J_{i+1/2} - J_{i-1/2} (div times the cell width),
        # the permeate face (face n); one constant (n + 2) x (n + 1) map from face fluxes to rows
        first, last = eye_array(1, nf, k=0, format="csc"), eye_array(1, nf, k=nf - 1, format="csc")
        self.M = vstack([first, diags_array(dx, format="csc") @ div, last], format="csc")
        # face conductivity map, faces x [s1, cells, s2]: the wall faces carry the wall values; an interior face
        # i (between cells i - 1 and i) the arithmetic mean of the two cells (CHOSEN) or the left cell (break row)
        n, m = self.n, self.n + 2
        if face == "arithmetic":
            inner = 0.5 * (eye_array(n - 1, m, k=1, format="csc") + eye_array(n - 1, m, k=2, format="csc"))
        elif face == "left":
            inner = eye_array(n - 1, m, k=1, format="csc")
        else:
            raise ValueError(face)
        self.A = vstack([eye_array(1, m, k=0, format="csc"), inner, eye_array(1, m, k=m - 1, format="csc")],
                        format="csc")

    def _sigma(self, u):
        return self.sigma_factor * self.case.sigma(u)

    def face_flux(self, u):
        """Bulk flux at the n + 1 faces."""
        return -self.case.K * (self.A @ self._sigma(u)) * (self.G @ u)

    def residual(self, u):
        """Residual and exact Jacobian."""
        c, n = self.case, self.n
        u = np.asarray(u, dtype=float).ravel()
        sf, g = self.A @ self._sigma(u), self.G @ u
        F = -c.K * sf * g
        dF = -c.K * (diags_array(sf, format="csc") @ self.G
                     + diags_array(g, format="csc") @ self.A @ diags_array(c.a * self._sigma(u), format="csc"))
        s1, s2 = u[0], u[-1]
        if c.reading == "E":
            q1 = c.j_r / c.m * (np.exp(c.m * c.sg1) - np.exp(c.m * s1))   # averaged-rate exchange flux, feed face
            q2 = c.j_r / c.m * (np.exp(c.m * s2) - np.exp(c.m * c.sg2))   # and permeate face
            d1, d2 = c.j_r * np.exp(c.m * s1), -c.j_r * np.exp(c.m * s2)
        elif c.reading == "B":
            j1, j2 = c.j0(s1), c.j0(s2)
            d1 = -j1 * (c.m * (c.sg1 - s1) - 1.0)       # d/ds1 of -j0(s1)(sg1 - s1)
            d2 = -j2 * (c.m * (s2 - c.sg2) + 1.0)       # d/ds2 of -j0(s2)(s2 - sg2)
            q1, q2 = j1 * (c.sg1 - s1), j2 * (s2 - c.sg2)
        else:
            j1, j2 = _j0_faces(c)
            d1, d2 = j1, -j2
            q1, q2 = j1 * (c.sg1 - s1), j2 * (s2 - c.sg2)
        res = self.M @ F
        # feed face: bulk flux at x = 0 equals the exchange flux q1
        res[0] -= q1
        # permeate face: bulk flux at x = L equals the exchange flux q2
        res[-1] -= q2
        wall = np.zeros(n + 2)
        wall[0], wall[-1] = d1, d2
        jac = self.M @ dF + diags_array(wall, format="csc")
        return res, jac

    def guess(self):
        """Linear profile between the two gas values, walls at the gas values."""
        c = self.case
        x = np.concatenate([[0.0], self.x_c, [self.L]])
        return c.sg1 + (c.sg2 - c.sg1) * x / self.L

    def solve(self, tol=1e-12, maxfev=50):
        """Undamped Newton from the linear guess; one damped restart if it fails (counted).

        Returns
        -------
        dict
            ``J`` (mean face flux), ``spread`` (relative spread of the face fluxes), ``s1``, ``s2``, ``s``
            (cells), ``nit``, ``restarts``.
        """
        restarts = 0
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                res = newton(self.residual, self.guess(), tol=tol, maxfev=maxfev, damping="none", stagnation=True)
        except NewtonBreakdown:       # a full step left the physical range (reading E: exp overflow)
            res = None
        if res is None or not res.success:
            restarts = 1
            res = newton(self.residual, self.guess(), tol=tol, maxfev=200, damping="monotone", stagnation=True)
            if not res.success:
                raise RuntimeError(f"MembraneFV n = {self.n}, L = {self.L}: {res.message}")
        u = np.asarray(res.x, dtype=float).ravel()
        F = self.face_flux(u)
        Jm = float(np.mean(F))
        return {"J": Jm, "spread": float((F.max() - F.min()) / abs(Jm)), "s1": u[0], "s2": u[-1],
                "s": u[1:-1].copy(), "nit": int(res.nit), "restarts": restarts}
