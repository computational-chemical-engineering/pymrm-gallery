"""Model functions of page I1.4: Groppi and Tronconi (1996), honeycomb radial conductivity and continuum model.

Three parts, all dimensionless:

1. Eq. 12 (the resistance network of Eqs. 8-11) and the two classical bounds of the square unit cell.
2. ``UnitCell``: the exact conduction problem of the square cell of Fig. 1a (walls of half thickness
   (1 - sqrt(eps))/2 in a cell of pitch 1, gas core of side sqrt(eps)), solved with pymrm on a quarter cell.
3. The continuum model of Eqs. 1-7 by three routes: ``Continuum`` (pymrm, two phases on (z, r), one monolithic
   Newton system), ``modal`` (exact Bessel modes in r, exact exponentials in z) and ``semidiscrete`` (any radial
   operator, exact in z: the 20-ring surrogate and the Jacobi collocation of the paper's method).

No plotting and no data loading here.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import j0, j1, jn_zeros, roots_jacobi

from pymrm import ConvFluxTVD, construct_coefficient_matrix, construct_div, construct_grad, newton

PE0 = 202.0      # Pe'^0, Fig. 3 and Fig. 4 captions (pp. 2385-2386)
LSTAR = 40.0     # L*, same captions
DSTAR = 40.0     # D*, same captions
TEXT = 1.76      # T*_ext, same captions
EPS_F4 = 0.7     # eps, same captions
KS_F4 = 5.4      # k_s*, Fig. 4 caption (p. 2386)


# ----------------------------------------------------------------------------------------------- Eq. 12 and bounds
def eq12(eps, ks, r2_div=2.0, kg_term=1.0):
    """Eq. 12: k_rs / k_s from the resistance network of Eqs. 8-11.

    Parameters
    ----------
    eps : float or ndarray
        Open frontal area.
    ks : float or ndarray
        k_s* = k_s / k_g.
    r2_div : float
        Divisor of R2 in the parallel branch of Eq. 11 (printed: 2, the two side walls in parallel).
    kg_term : float
        Weight of the gas resistance R3 (printed: 1; 0 drops the gas).

    Returns
    -------
    float or ndarray
        f(eps, k_s*) = k_rs / k_s.
    """
    s = np.sqrt(eps)
    g_par = r2_div * (1.0 - s) / (2.0 * s) + kg_term / ks    # k_s times the conductance of R2/r2_div || R3
    return 1.0 / ((1.0 - s) + 1.0 / g_par)


def eq12_inf(eps):
    """Eq. 12 in the limit k_s* -> infinity."""
    s = np.sqrt(eps)
    return 1.0 / ((1.0 - s) + s / (1.0 - s))


def f_up(eps, kf, kc):
    """Isothermal-planes bound: series in x of the y-averaged conductivity (frame kf, core kc)."""
    s = np.sqrt(eps)
    return 1.0 / ((1.0 - s) / kf + s / ((1.0 - s) * kf + s * kc))


def f_low(eps, kf, kc):
    """Adiabatic-lines bound: parallel in y of the x-series conductivity (frame kf, core kc)."""
    s = np.sqrt(eps)
    return kf * (1.0 - s) + s / ((1.0 - s) / kf + s / kc)


# ----------------------------------------------------------------------------------------------- the unit cell
def half_wall(eps, wall="sqrt"):
    """Half wall thickness in units of the pitch: (1 - sqrt(eps))/2 (Fig. 1a); ``wall="linear"`` gives (1 - eps)/2."""
    return 0.5 * (1.0 - (np.sqrt(eps) if wall == "sqrt" else eps))


def cell_faces(t, n_seg, p=3.0):
    """Faces on [0, 1/2]: n_seg cells on the wall [0, t] and n_seg on the core [t, 1/2], both graded with power p
    toward the interface x = t, which is a face."""
    u = np.linspace(0.0, 1.0, n_seg + 1)
    wall = t * (1.0 - (1.0 - u) ** p)
    core = t + (0.5 - t) * u ** p
    return np.concatenate([wall, core[1:]])


@lru_cache(maxsize=64)
def _cell_operators(eps, m, p, wall):
    t = half_wall(eps, wall)
    xf = cell_faces(t, 8 * m, p)
    xc = 0.5 * (xf[1:] + xf[:-1])
    n = xc.size
    shape = (n, n, 1)
    bc_x = ({"a": 0, "b": 1, "d": 0.0}, {"a": 0, "b": 1, "d": 0.5})   # T = 0 at the mid-wall plane x = 0, 1/2 at
    #                                                                   # the centre line (antisymmetry)
    bc_y = ({"a": 1, "b": 0, "d": 0.0}, {"a": 1, "b": 0, "d": 0.0})   # dT/dy = 0 on both symmetry planes
    gx, gx_bc = construct_grad(shape, xf, xc, bc_x, axis=0)
    gy, gy_bc = construct_grad(shape, xf, xc, bc_y, axis=1)
    dx = construct_div(shape, xf, nu=0, axis=0)                       # nu = 0: Cartesian
    dy = construct_div(shape, xf, nu=0, axis=1)
    return t, xf, xc, shape, gx, gx_bc, gy, gy_bc, dx, dy


# codehealth: allow params -- one face field: the cell values, both grids, the axis and the mean the break table swaps
def face_conductivity(k, xf, xc, axis, mean="harmonic"):
    """Face values of a cell conductivity along ``axis`` (a 2-D array): distance-weighted harmonic mean (two
    resistances in series) or, as a comparison, the distance-weighted arithmetic mean; boundary faces take the
    adjacent cell."""
    k = np.moveaxis(k, axis, 0)
    dl = (xf[1:-1] - xc[:-1])[:, None]
    dr = (xc[1:] - xf[1:-1])[:, None]
    if mean == "harmonic":
        inner = (dl + dr) / (dl / k[:-1] + dr / k[1:])
    else:
        inner = (dr * k[:-1] + dl * k[1:]) / (dl + dr)
    kf = np.concatenate([k[:1], inner, k[-1:]], axis=0)
    return np.moveaxis(kf, 0, axis)


@dataclass(frozen=True)
class UnitCell:
    """Quarter of the square unit cell (Fig. 1a), conduction across x, on graded Cartesian grids.

    Parameters
    ----------
    eps : float
        Open frontal area.
    m : int
        Grid level: 8 m cells on the wall and 8 m on the core segment of each axis.
    p : float
        Grading power toward the wall/core interface (1: uniform).
    wall : str
        ``"sqrt"`` (Fig. 1a) or ``"linear"`` (a geometry defect: half wall (1 - eps)/2).
    mean : str
        Face conductivity: ``"harmonic"`` or ``"arithmetic"``.
    """

    eps: float
    m: int
    p: float = 3.0
    wall: str = "sqrt"
    mean: str = "harmonic"

    def solve(self, kframe, kcore):
        """Conductivity of the cell over the frame conductivity unit: f = (heat flow) / (k_frame-free drop).

        Returns
        -------
        dict
            ``f`` from the face at x = 0, ``f_out`` from the face at x = 1/2 (equal by conservation).
        """
        t, xf, xc, shape, gx, gx_bc, gy, gy_bc, dx, dy = _cell_operators(float(self.eps), int(self.m),
                                                                          float(self.p), self.wall)
        n = xc.size
        core = (xc[:, None] > t) & (xc[None, :] > t)
        k = np.where(core, kcore, kframe)
        kx = face_conductivity(k, xf, xc, 0, self.mean)[:, :, None]
        ky = face_conductivity(k, xf, xc, 1, self.mean)[:, :, None]
        Kx = construct_coefficient_matrix(kx, shape, axis=0)
        Ky = construct_coefficient_matrix(ky, shape, axis=1)
        A = dx @ Kx @ gx + dy @ Ky @ gy
        rhs = -(dx @ Kx @ gx_bc + dy @ Ky @ gy_bc).toarray().ravel()
        lu = splu(sp.csc_array(A))
        T = lu.solve(rhs)
        T += lu.solve(rhs - A @ T)                      # one step of iterative refinement
        grad = (gx @ T + gx_bc.toarray().ravel()).reshape(n + 1, n)
        h = np.diff(xf)
        q0 = np.sum(kx[0, :, 0] * grad[0] * h)
        q1 = np.sum(kx[-1, :, 0] * grad[-1] * h)
        vol = np.outer(h, h).ravel()
        roundoff = np.finfo(float).eps * float(np.sum(vol * (abs(A) @ np.abs(T)))) / abs(q0)
        return {"f": 2.0 * q0, "f_out": 2.0 * q1, "n": n, "roundoff": roundoff}


# codehealth: allow params -- the cell (eps, ks), its grid level, the material swap of the break table and the grid options
def cell_conductivity(eps, ks, m, swap=False, **kw):
    """f_cell on grid level m with frame 1 and core 1/k_s* (``swap``: frame 1/k_s*, core 1)."""
    kf, kc = (1.0 / ks, 1.0) if swap else (1.0, 1.0 / ks)
    return UnitCell(eps, m, **kw).solve(kf, kc)


# ----------------------------------------------------------------------------------------------- continuum groups
# codehealth: allow params -- the cell (eps, ks), Nu, the conductivity and the two factors of Eqs. 1-2 the break table moves
def groups(eps, ks, nu, f=None, kz_factor=None, kr_factor=4.0, lstar=None):
    """Groups of the page form of Eqs. 1-2: dT/dz = a (W - T); kz W_zz + kr (1/r)(r W_r)_r + b (T - W) = 0.

    Parameters
    ----------
    eps, ks, nu : float
        Open frontal area, k_s*, Nu.
    f : float, optional
        k_rs / k_s (default: Eq. 12).
    kz_factor : float, optional
        k_as / k_s (default: 1 - eps, p. 2383).
    kr_factor : float
        The factor 4 of Eq. 2 (r* = 2r/D).
    lstar : float, optional
        L* (default: the module constant ``LSTAR``).

    Returns
    -------
    tuple
        (a, kz, kr, b).
    """
    f = eq12(eps, ks) if f is None else f
    kz_factor = (1.0 - eps) if kz_factor is None else kz_factor
    lstar = LSTAR if lstar is None else lstar
    a = 4.0 * nu * lstar / PE0
    kz = kz_factor * ks / lstar ** 2
    kr = kr_factor * f * ks / DSTAR ** 2
    b = 4.0 * nu
    return a, kz, kr, b


# ----------------------------------------------------------------------------------------------- exact z per mode
# codehealth: allow params -- the four coefficients of the modal ODE pair and one eigenvalue
def mode_outlet(lam2, a, kz, kr, b):
    """Outlet amplitudes of one radial mode with eigenvalue lam2 of -Lap_r, exact in z.

    In theta = T_ext - T, omega = T_ext - W: theta' = a (omega - theta), kz omega'' - (kr lam2 + b) omega
    + b theta = 0, omega'(0) = omega'(1) = 0, theta(0) = 1. Solutions e^{s z} with
    kz s^3 + a kz s^2 - (kr lam2 + b) s - a kr lam2 = 0: one root above 0 (written e^{s (z - 1)}), one in
    (-a, 0) and one below -a.

    Returns
    -------
    tuple of ndarray
        (theta(1), omega(1)) per mode.
    """
    lam2 = np.atleast_1d(np.asarray(lam2, float))
    n = lam2.size
    coef = np.stack([np.full(n, kz), np.full(n, a * kz), -(kr * lam2 + b), -a * kr * lam2], axis=1)
    comp = np.zeros((n, 3, 3))
    comp[:, 0, :] = -coef[:, 1:] / coef[:, :1]
    comp[:, 1, 0] = 1.0
    comp[:, 2, 1] = 1.0
    s = np.sort(np.linalg.eigvals(comp).real, axis=1)
    for _ in range(4):   # polish the roots
        p = ((coef[:, :1] * s + coef[:, 1:2]) * s + coef[:, 2:3]) * s + coef[:, 3:]
        dp = (3.0 * coef[:, :1] * s + 2.0 * coef[:, 1:2]) * s + coef[:, 2:3]
        s = s - p / dp
    s_lo, s_mid, s_hi = s[:, 0], s[:, 1], s[:, 2]
    e_hi = np.exp(-s_hi)                               # basis e^{s_hi (z - 1)} at z = 0
    e_lo, e_mid = np.exp(s_lo), np.exp(s_mid)          # bases e^{s z} at z = 1
    g_hi, g_lo, g_mid = a / (s_hi + a), a / (s_lo + a), a / (s_mid + a)
    M = np.empty((n, 3, 3))
    M[:, 0] = np.stack([s_hi * e_hi, s_lo, s_mid], 1)                  # omega'(0) = 0
    M[:, 1] = np.stack([s_hi, s_lo * e_lo, s_mid * e_mid], 1)          # omega'(1) = 0
    M[:, 2] = np.stack([g_hi * e_hi, g_lo, g_mid], 1)                  # theta(0) = 1
    rhs = np.zeros((n, 3, 1))
    rhs[:, 2, 0] = 1.0
    B = np.linalg.solve(M, rhs)[:, :, 0]
    theta1 = B[:, 0] * g_hi + B[:, 1] * g_lo * e_lo + B[:, 2] * g_mid * e_mid
    omega1 = B[:, 0] + B[:, 1] * e_lo + B[:, 2] * e_mid
    return theta1, omega1


# codehealth: allow params -- the case (eps, ks, nu), the conductivity, the mode count and the group factors passed through
def modal_q(eps, ks, nu, f=None, n_modes=4000, **gk):
    """Q = int_0^1 2 r (T(1, r) - 1) dr by Bessel modes J0(lam_n r), whose identity sum 4/lam_n^2 = 1 subtracts
    the large-lam limit e^{-a} of each mode."""
    a, kz, kr, b = groups(eps, ks, nu, f, **gk)
    lam = jn_zeros(0, n_modes)
    th, _ = mode_outlet(lam ** 2, a, kz, kr, b)
    ea = np.exp(-a)
    return (TEXT - 1.0) * (1.0 - ea - np.sum(4.0 / lam ** 2 * (th - ea)))


# codehealth: allow params -- modal_q's inputs plus the radii where the profiles are read
def modal_profiles(eps, ks, nu, r, f=None, n_modes=4000, **gk):
    """Outlet profiles W(1, r) and T(1, r) by Bessel modes (T with its uniform large-lam part e^{-a} summed
    in closed form)."""
    a, kz, kr, b = groups(eps, ks, nu, f, **gk)
    lam = jn_zeros(0, n_modes)
    th, om = mode_outlet(lam ** 2, a, kz, kr, b)
    c = 2.0 / (lam * j1(lam))
    J = j0(np.outer(np.atleast_1d(r), lam))
    ea = np.exp(-a)
    W = TEXT - (TEXT - 1.0) * (J @ (c * om))
    T = TEXT - (TEXT - 1.0) * (ea + J @ (c * (th - ea)))
    return W, T


# ----------------------------------------------------------------------------------------------- semi-discrete r
# codehealth: allow params -- a radial operator with its wall weights and the case it is solved for
def semidiscrete_q(L, w_int, w_wall, eps, ks, nu, f=None, **gk):
    """Q for a radial operator L (approximating -Lap_r with W = T_ext at r = 1), exact in z.

    Parameters
    ----------
    L : ndarray
        (n, n) operator on the interior unknowns.
    w_int : ndarray
        Cup-mixing weights of the interior unknowns (int 2 r dr).
    w_wall : float
        Weight of a node on the wall, whose gas follows theta = e^{-a z} exactly.
    """
    a, kz, kr, b = groups(eps, ks, nu, f, **gk)
    mu, V = np.linalg.eig(L)
    if np.max(np.abs(mu.imag)) > 1e-8 * np.max(np.abs(mu)):
        raise ValueError("complex eigenvalues of the radial operator")
    mu, V = mu.real, V.real
    coef = np.linalg.solve(V, np.ones(L.shape[0]))
    th, _ = mode_outlet(mu, a, kz, kr, b)
    mix = w_int @ (V @ (coef * th)) + w_wall * np.exp(-a)
    return (TEXT - 1.0) * (1.0 - mix)


def ring_operator(n_r, closure="pymrm", nu_r=1):
    """-Lap_r on n_r uniform cells from pymrm's construct_grad and construct_div (Dirichlet at r = 1 through the
    wall value and the two nearest cells); ``closure="two_point"`` replaces the wall face gradient by
    (u_w - u_n)/(dr/2). Returns (L, cup-mixing weights)."""
    rf = np.linspace(0.0, 1.0, n_r + 1)
    rc = 0.5 * (rf[1:] + rf[:-1])
    g, _ = construct_grad((n_r, 1), rf, rc, ({"a": 1, "b": 0, "d": 0.0}, {"a": 0, "b": 1, "d": 0.0}))
    g = g.toarray()
    if closure == "two_point":
        g[-1, :] = 0.0
        g[-1, -1] = -1.0 / (rf[-1] - rc[-1])
    d = construct_div((n_r, 1), rf, nu=nu_r).toarray()
    return -(d @ g), rf[1:] ** 2 - rf[:-1] ** 2


# codehealth: allow params -- the case, the ring count, the wall closure and geometry the break table moves, passed through
def ring_q(eps, ks, nu, n_r=20, closure="pymrm", f=None, nu_r=1, **gk):
    """Q of the surrogate with n_r uniform radial cells (one per channel ring at n_r = D*/2), exact in z."""
    L, w = ring_operator(n_r, closure, nu_r)
    return semidiscrete_q(L, w, 0.0, eps, ks, nu, f, **gk)


def collocation_operator(n, alpha=1.0, beta=0.0, laplacian="cylinder"):
    """Orthogonal collocation in x = r^2 (the paper's method, p. 2385): interior nodes the roots of the shifted
    Jacobi polynomial P_n^(alpha, beta) on [0, 1], plus x = 1. Returns (-Lap on the interior nodes, quadrature
    weights int_0^1 l_j dx of all n + 1 nodes). ``laplacian="slab"`` uses 4 x u'' + 2 u' (a defect)."""
    t, _ = roots_jacobi(n, alpha, beta)
    x = np.append(np.sort(0.5 * (t + 1.0)), 1.0)
    k = np.arange(n + 1)
    V = x[:, None] ** k
    Vinv = np.linalg.inv(V)
    D1 = (k * x[:, None] ** np.maximum(k - 1, 0)) @ Vinv
    D2 = (k * (k - 1) * x[:, None] ** np.maximum(k - 2, 0)) @ Vinv
    first = 4.0 if laplacian == "cylinder" else 2.0
    lap = 4.0 * x[:, None] * D2 + first * D1
    w = (1.0 / (k + 1.0)) @ Vinv
    return -lap[:n, :n], w


# codehealth: allow params -- the point count, the case, the Jacobi weights and Laplacian the break table moves
def collocation_q(n, eps, ks, nu, alpha=1.0, beta=0.0, laplacian="cylinder", f=None):
    """Q by n-point Jacobi collocation in r, exact in z."""
    L, w = collocation_operator(n, alpha, beta, laplacian)
    return semidiscrete_q(L, w[:n], w[n], eps, ks, nu, f)


# ----------------------------------------------------------------------------------------------- pymrm continuum
def linear_upwind(cn, xc, xd):
    """Linear-upwind face value in normalised variables (unbounded): c_f - c_C = (c_C - c_U)(x_f - x_C)/(x_C - x_U)."""
    return cn * (xd - xc) / xc


linear_upwind.derivative = lambda cn, xc, xd: (xd - xc) / xc + 0.0 * cn


def first_order_upwind(cn, xc, xd):
    """Upwind face value (limiter zero)."""
    return 0.0 * cn


first_order_upwind.derivative = lambda cn, xc, xd: 0.0 * cn


def z_faces(nz):
    """Axial faces 0.5 (1 - cos(pi xi)), clustered to both ends."""
    return 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, nz + 1)))


def r_faces(nr, uniform=False):
    """Radial faces 1 - (1 - xi)^2, clustered to the wall (or uniform)."""
    xi = np.linspace(0.0, 1.0, nr + 1)
    return xi if uniform else 1.0 - (1.0 - xi) ** 2


class Continuum:
    """Eqs. 1-7 on (n_z, n_r, 2) with fields [W, T], solved by one monolithic pymrm Newton system.

    Parameters
    ----------
    eps, ks, nu : float
        Open frontal area, k_s*, Nu.
    nz, nr : int
        Cells in z and r.
    f : float, optional
        k_rs / k_s (default Eq. 12).
    uniform_r : bool
        Uniform radial cells (the ring surrogate) instead of wall-clustered ones.
    limiter : callable
        ConvFluxTVD limiter of the gas (default linear upwind).
    kz_factor : float, optional
        k_as / k_s (default 1 - eps).
    nu_r : int
        Geometry of the radial divergence (1: cylinder).
    """

    # codehealth: allow params -- the case, the grid and the five discretisation switches the break table moves
    def __init__(self, eps, ks, nu, nz, nr, f=None, uniform_r=False, limiter=linear_upwind, kz_factor=None,
                 nu_r=1):
        self.a, self.kz, self.kr, self.b = groups(eps, ks, nu, f, kz_factor=kz_factor)
        self.nz, self.nr = nz, nr
        self.zf = z_faces(nz)
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.rf = r_faces(nr, uniform_r)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        sh = (nz, nr, 1)
        n = nz * nr
        # solid, z: dW/dz = 0 at z = 0 and z = 1 (Eqs. 3,4 and 6)
        gz, _ = construct_grad(sh, self.zf, self.zc, ({"a": 1, "b": 0, "d": 0.0}, {"a": 1, "b": 0, "d": 0.0}),
                               axis=0)
        self.dz = construct_div(sh, self.zf, nu=0, axis=0)          # nu = 0: z is Cartesian
        # solid, r: dW/dr = 0 at r = 0 (Eq. 5), W = T_ext at r = 1 (Eq. 7)
        self.gr, gr_bc = construct_grad(sh, self.rf, self.rc,
                                        ({"a": 1, "b": 0, "d": 0.0}, {"a": 0, "b": 1, "d": TEXT}), axis=1)
        self.gr_bc = gr_bc.toarray().ravel()
        dr = construct_div(sh, self.rf, nu=nu_r, axis=1)              # nu = 1: cylinder
        self.LW = self.kz * (self.dz @ gz) + self.kr * (dr @ self.gr)
        self.LW_bc = self.kr * (dr @ gr_bc).toarray().ravel()
        # gas: T = 1 at the inlet (Eqs. 3,4), pure outflow at z = 1; linear upwind, v = 1
        self.tvd = ConvFluxTVD(sh, self.zf, self.zc, ({"a": 0, "b": 1, "d": 1.0}, {"outflow": True}),
                               tvd_limiter=limiter, axis=0)
        I = sp.eye_array(n, format="csc")
        self.PW = sp.kron(I, sp.csc_array(np.array([[1.0], [0.0]])), format="csc")
        self.PT = sp.kron(I, sp.csc_array(np.array([[0.0], [1.0]])), format="csc")
        self.n = n

    def residual(self, x):
        """Residual and exact Jacobian in the (n_z, n_r, 2) layout."""
        x = x.reshape(self.nz, self.nr, 2)
        W = x[:, :, 0].ravel()
        T = x[:, :, 1:]
        F, JF = self.tvd(T, 1.0)
        rW = self.LW @ W + self.LW_bc + self.b * (T.ravel() - W)
        rT = self.dz @ F.ravel() - self.a * (W - T.ravel())
        I = sp.eye_array(self.n, format="csc")
        JWW = self.LW - self.b * I
        JWT = self.b * I
        JTW = -self.a * I
        JTT = self.dz @ JF + self.a * I
        res = self.PW @ rW + self.PT @ rT
        jac = (self.PW @ (JWW @ self.PW.T + JWT @ self.PT.T) + self.PT @ (JTW @ self.PW.T + JTT @ self.PT.T))
        return res, sp.csc_array(jac)

    def solve(self, outlet_read="face"):
        """Solve; returns Q from the outlet faces, Q from the wall flux, the Newton iterations and the fields.

        ``outlet_read="extrapolated"`` reads the outlet by linear extrapolation of the last two cells instead
        of the transported face value (a reading defect).
        """
        # Guess rising in z: with c_D = c_U at every face (a flat guess) ConvFluxTVD returns the upwind
        # derivative there, not the linear-upwind one.
        x0 = np.broadcast_to((1.0 + 0.5 * self.zc)[:, None, None], (self.nz, self.nr, 2)).copy()
        lu = {}

        def fun(x):   # the model is linear: its exact Jacobian is constant, factorised once and reused
            res, jac = self.residual(x)
            if "lu" not in lu:
                lu["lu"] = splu(jac)
            return res, lu["lu"]

        sol = newton(fun, x0, solver="splu")
        if not sol.success:
            raise RuntimeError(f"newton failed: {sol.message}")
        W = sol.x[:, :, 0]
        T = sol.x[:, :, 1:]
        F, _ = self.tvd(T, 1.0)
        F = F.reshape(self.nz + 1, self.nr)
        area = self.rf[1:] ** 2 - self.rf[:-1] ** 2                  # int 2 r dr per ring
        if outlet_read == "face":
            t_out = F[-1]
        else:
            c = (self.zf[-1] - self.zc[-1]) / (self.zc[-1] - self.zc[-2])
            t_out = T[-1, :, 0] + c * (T[-1, :, 0] - T[-2, :, 0])
        q = float(np.sum(area * (t_out - 1.0)))
        grad = (self.gr @ W.ravel() + self.gr_bc).reshape(self.nz, self.nr + 1)
        q_wall = float(2.0 * self.a / self.b * self.kr * np.sum(np.diff(self.zf) * self.rf[-1] * grad[:, -1]))
        n_nonmono = int(np.sum(np.diff(T[:, :, 0], axis=0) < -1e-12))
        return {"Q": q, "Q_wall": q_wall, "nit": int(sol.nit), "W": W, "T": T[:, :, 0], "n_nonmono": n_nonmono}
