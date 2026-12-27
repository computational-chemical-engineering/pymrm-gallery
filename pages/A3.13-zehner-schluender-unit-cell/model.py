"""Zehner and Schlünder's bed conductivity and heat conduction in its own unit cell (page A3.13).

Lengths are in units of the inner-cylinder radius (equal to the half height of the cell), conductivities
in units of the gas conductivity. Sources: K = Kandula (2010), Eqs. 8 to 10; M = Mou et al. (2025), Eqs. 3
to 8 and 14. The strip integral, the bounds, the two-dimensional solutions and the local gas gap are the
page's own. No plotting and no data loading here.
"""

from functools import lru_cache

import numpy as np
import scipy.sparse as sps
from scipy.integrate import quad
from scipy.sparse.linalg import splu, spsolve

from pymrm import construct_div, construct_grad
from pymrm.checks import find_roots

DELTA = 1.7e-3          # contact fraction, M p. 6
HALF_UNIT = 5e-4        # half a unit in the last digit of a printed conductivity, W/m/K
GAS_DIAMETER = {"He": 0.218e-9, "N2": 0.375e-9, "Ar": 0.364e-9}     # m, M p. 5
GAS_MASS = {"He": 4.0026, "N2": 28.0134, "Ar": 39.948}              # g/mol
ALPHA_RANGE = {"He": (0.013, 0.021), "N2": (0.084, 0.128), "Ar": (0.115, 0.172)}    # M p. 14


# ---------------------------------------------------------------------------------------------------
# The published formula
# ---------------------------------------------------------------------------------------------------
# codehealth: allow params -- the function, its range and three switches of the scan
def single_root(f, lo, hi, n_scan=32, log=True, xtol=1e-13):
    """The one root of ``f`` on ``[lo, hi]`` by ``pymrm.checks.find_roots``; raises unless there is one."""
    res = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(res["roots"]) != 1 or len(res["failed"]):
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {res['message']}")
    return float(res["roots"][0])


def shape_fit(eps, c=1.25, m=10 / 9):
    """Fitted shape factor ``B = C ((1 - eps)/eps)^m`` (K Eq. 10, M Eq. 8).

    ``c`` is 1.25 for spheres, 1.40 for broken particles and 2.5 for cylinders (K p. 7)."""
    return c * ((1 - eps) / eps) ** m


def solid_fraction_inner(b):
    """Solid volume fraction of the inner cylinder, the square root in K Eq. 9b; series near ``B = 1``."""
    x = b - 1
    if abs(x) < 0.1:
        return 2 * b * sum((-x) ** k / (k + 3) for k in range(25))
    return b * (3 - 4 * b + b * b + 2 * np.log(b)) / x**3


def porosity(b, squared=True):
    """Porosity of the cell with shape factor ``b`` (K Eq. 9b); ``squared=False`` drops its square."""
    return 1 - solid_fraction_inner(b) ** (2 if squared else 1)


def shape_exact(eps):
    """Shape factor that satisfies K Eq. 9b for the porosity ``eps``."""
    return single_root(lambda b: porosity(b) - eps, 1e-2, 1e2)


def volume_fraction_quad(b):
    """Solid volume fraction of the inner cylinder by integrating the shape of K Eq. 8 over ``z``."""
    return quad(lambda z: 1 - (z / (b - (b - 1) * z)) ** 2, 0, 1, epsabs=0, epsrel=1e-13)[0]


def strip_integral(kappa, b, eps, b_shape=None):
    """Parallel strips through the cell: ``k_e/k_g`` when heat flows along ``z`` only.

    ``b_shape`` replaces the shape factor in the integral (a defect argument)."""
    f, bs = np.sqrt(1 - eps), b if b_shape is None else b_shape

    def strip(s):       # s = sqrt(1 - r^2), so 2 r dr = -2 s ds
        return 2 * s / (1 - (1 - 1 / kappa) * bs * s / (1 + (bs - 1) * s))
    return 1 - f + f * quad(strip, 0, 1, epsabs=0, epsrel=1e-13, limit=400)[0]


# codehealth: allow params -- the arguments of Eq. 7, and one defect switch for the break table
def zs_conductivity(kappa, eps, b=None, delta=0.0, weight="sqrt"):
    """Zehner and Schlünder's ``k_e/k_g`` (K Eq. 9a), with the contact term of M Eq. 7 when ``delta > 0``.

    Parameters
    ----------
    kappa, eps : float
        Conductivity ratio solid to gas, and porosity.
    b : float, optional
        Shape factor; default the exact root of K Eq. 9b.
    delta : float
        Contact fraction.
    weight : {'sqrt', 'linear'}
        Area fraction of the inner cylinder: ``sqrt(1 - eps)``, or ``1 - eps`` (a defect argument).
    """
    b = shape_exact(eps) if b is None else b
    f = np.sqrt(1 - eps) if weight == "sqrt" else 1 - eps
    n = 1 - b / kappa
    if abs(n) < 1e-2:           # removable 0/0 at kappa = B: use the integral the formula comes from
        inner = 1 + (strip_integral(kappa, b, eps) - 1) / np.sqrt(1 - eps)
    else:
        inner = 2 / n * ((kappa - 1) / n**2 * b / kappa * np.log(kappa / b) - (b - 1) / n - (b + 1) / 2)
    return 1 - f + f * (1 - delta) * inner + f * delta * kappa


def upper_bound(kappa, b, eps, weight="sqrt"):
    """``k_e/k_g`` when every horizontal plane is isothermal: an upper bound on the resolved cell."""
    f = np.sqrt(1 - eps) if weight == "sqrt" else 1 - eps
    return 1 / quad(lambda z: 1 / (1 + (kappa - 1) * f * (1 - (z / (b - (b - 1) * z)) ** 2)), 0, 1,
                    epsabs=0, epsrel=1e-13, limit=400)[0]


def gas_film(r, b):
    """Gas thickness between the solid and the contact plane (K Eq. 8), written without cancellation."""
    s = np.sqrt(np.maximum(1 - r * r, 0))
    return np.where(r < 1, r * r / (1 + s) / (1 + (b - 1) * s), 1.0)


def film_factor(r, b, jump):
    """Local gas conductivity over ``k_g``: M Eq. 3 with the local gap as its length (the page's reading).

    ``jump`` is ``2 (2 - alpha) lambda/(alpha d_p)``; the full gap between two particles is
    ``gas_film * d_p``."""
    if jump == 0:
        return np.ones_like(r)
    g = np.maximum(gas_film(r, b), 1e-300)
    return np.where(r < 1, g / (g + jump), 1 / (1 + jump))


# ---------------------------------------------------------------------------------------------------
# The resolved cell with pymrm
# ---------------------------------------------------------------------------------------------------
class UnitCell:
    """Heat conduction in the unit cell of K Eq. 8, finite volumes on an ``(r, z)`` grid.

    The domain is two half cells, ``z`` in [0, 2] from one particle mid-plane to the next, so the contact
    plane ``z = 1`` is an interior face; ``r`` in [0, R] with ``R = (1 - eps)^(-1/4)`` unless ``r_out`` is given.

    Parameters
    ----------
    eps : float
        Porosity of the bed; it sets the defaults of ``b`` and ``r_out``. With another ``b`` the cell has this
        porosity only if ``r_out`` is ``sqrt(solid_fraction_inner(b) / (1 - eps))``.
    b : float, optional
        Shape factor; default the exact root of K Eq. 9b.
    n : int
        Radial cells on [0, 1]; ``n/4`` more on [1, R] and ``2 n`` cells along ``z``.
    beta : float
        Clustering of the grid towards the contact point.
    contact_radius : float
        Radius of a solid contact disc in the plane ``z = 1``; 0 is a point contact.
    face_mean : {'segment', 'harmonic'}
        Face conductivity: series resistance of the segment between the two cell centres, cut at the
        interface, or the harmonic mean of the two cell-centre values.
    aligned : bool
        Put the ``z`` faces on the interface at the ``r`` faces; False takes a graded grid that ignores it.
    r_out : float, optional
        Outer radius in particle radii, larger than 1 (not checked); default ``(1 - eps)^(-1/4)``. For a sphere
        (``b=1``) of porosity ``eps`` take ``sqrt(2 / (3 (1 - eps)))``, which needs ``eps > 1/3``.
    """

    # codehealth: allow params -- the cell, its grid and the two choices of the face rule
    def __init__(self, eps, b=None, n=128, beta=5.0, contact_radius=0.0, face_mean="segment", aligned=True,
                 r_out=None):
        self.eps, self.b = eps, shape_exact(eps) if b is None else b
        self.a, self.face_mean = contact_radius, face_mean
        self.r_out = (1 - eps) ** -0.25 if r_out is None else r_out
        self.r_f, self.z_f = self._faces(n, beta) if aligned else self._faces_ignoring_interface(n)
        self.r_c = (self.r_f[1:] + self.r_f[:-1]) / 2
        self.z_c = (self.z_f[1:] + self.z_f[:-1]) / 2
        self.shape = (len(self.r_c), len(self.z_c))
        self._build_operators()

    def _outer_faces(self, n):
        return 1 + (self.r_out - 1) * np.linspace(0, 1, n // 4 + 1)[1:]

    def _faces(self, n, beta):
        """``r = sin(phi)`` clustered at the axis; ``z`` faces on the interface at those radii."""
        if self.a == 0:
            phi = np.pi / 2 * np.sinh(beta * np.linspace(0, 1, n + 1)) / np.sinh(beta)
        else:                   # a face on the rim of the disc, clustered from both sides
            rim, m = np.arcsin(self.a), n // 4
            x, y = np.linspace(0, 1, m + 1), np.linspace(0, 1, n - m + 1)[1:]
            phi = np.concatenate([rim * (1 - np.sinh(3 * (1 - x)) / np.sinh(3)),
                                  rim + (np.pi / 2 - rim) * np.sinh(beta * y) / np.sinh(beta)])
        r = np.sin(phi)
        r[-1] = 1.0
        g = gas_film(r, self.b)
        return np.concatenate([r, self._outer_faces(n)]), np.concatenate([1 - g[::-1], 1 + g[1:]])

    def _faces_ignoring_interface(self, n):
        x = np.sinh(4 * np.linspace(0, 1, n + 1)) / np.sinh(4)
        return np.concatenate([x, self._outer_faces(n)]), np.concatenate([1 - x[::-1], 1 + x[1:]])

    def _build_operators(self):
        """Constant operators: ``nu = 1`` (cylindrical) along r, ``nu = 0`` (plane) along z."""
        symmetry = {"a": 1, "b": 0, "d": 0}                          # dT/dn = 0 at r = 0 and r = R
        hot, cold = {"a": 0, "b": 1, "d": 1}, {"a": 0, "b": 1, "d": 0}      # T = 1 at z = 0, T = 0 at z = 2
        self.grad_r, _ = construct_grad(self.shape, self.r_f, bc=(symmetry, symmetry), axis=0)
        self.grad_z, self.grad_z_bc = construct_grad(self.shape, self.z_f, bc=(hot, cold), axis=1)
        self.div_r = construct_div(self.shape, self.r_f, nu=1, axis=0)
        self.div_z = construct_div(self.shape, self.z_f, nu=0, axis=1)

    def _solid_radius(self, z):
        """Radius of the solid at height ``z`` (K Eq. 8 solved for r, mirrored in the contact plane)."""
        z = np.where(z > 1, 2 - z, z)
        r = np.sqrt(np.maximum(1 - (z / (self.b - (self.b - 1) * z)) ** 2, 0))
        return np.maximum(r, self.a)

    def _segment_conductivities(self, kappa, jump):
        """Gas and solid parts of each centre-to-centre segment in series."""
        r, z = self.r_c, self.z_c
        g = np.where(r < self.a, 0.0, gas_film(r, self.b))[:, None]
        lo, hi = np.concatenate([[0.0], z]), np.concatenate([z, [2.0]])
        gas = np.clip(np.minimum(hi, 1 + g) - np.maximum(lo, 1 - g), 0, None)
        length = (hi - lo)[None]
        k_z = length / (gas / film_factor(r, self.b, jump)[:, None] + (length - gas) / kappa)
        lo, hi = r[:-1, None], r[1:, None]                           # along r with the measure dr/r
        solid = np.log(np.clip(self._solid_radius(z)[None], lo, hi) / lo)
        length = np.log(hi / lo)
        k_r = np.ones((self.shape[0] + 1, self.shape[1]))            # the two walls carry no flux
        k_r[1:-1] = length / ((length - solid) / film_factor(self.r_f[1:-1], self.b, jump)[:, None]
                              + solid / kappa)
        return k_r, k_z

    def _harmonic_conductivities(self, kappa):
        """Harmonic mean of the conductivities at the two cell centres."""
        k = np.where(self.r_c[:, None] < self._solid_radius(self.z_c)[None], kappa, 1.0)
        k_r = np.ones((self.shape[0] + 1, self.shape[1]))
        k_r[1:-1] = 2 * k[1:] * k[:-1] / (k[1:] + k[:-1])
        k_z = np.hstack([k[:, :1], 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1]), k[:, -1:]])
        return k_r, k_z

    def solve(self, kappa, jump=0.0, lateral=True, dtype=float):
        """Solve for the temperature; the problem is linear, one sparse solve.

        Parameters
        ----------
        kappa : float
            Conductivity ratio solid to (uncorrected) gas.
        jump : float
            Gas jump length over the particle diameter, applied with the local gap.
        lateral : bool
            False switches conduction along ``r`` off.
        dtype : type
            Precision of the linear solve.

        Returns
        -------
        dict
            ``k`` (``k_e/k_g``), ``T`` with shape ``(n_r, n_z)``, ``flux_spread`` (relative range of the
            heat flow over all ``z`` faces) and ``antisymmetry`` (largest ``|T(z) + T(2 - z) - 1|``).
        """
        if self.face_mean == "segment":
            k_r, k_z = self._segment_conductivities(kappa, jump)
        else:
            k_r, k_z = self._harmonic_conductivities(kappa)
        k_z = sps.diags_array(k_z.ravel(), format="csc")
        jac = self.div_z @ k_z @ self.grad_z
        if lateral:
            jac = jac + self.div_r @ sps.diags_array(k_r.ravel(), format="csc") @ self.grad_r
        rhs = -(self.div_z @ (k_z @ self.grad_z_bc)).toarray().ravel()
        if dtype is float:      # symmetric ordering: faster than the default on this pattern
            temp = splu(jac, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                        options={"SymmetricMode": True}).solve(rhs)
        else:
            temp = spsolve(jac.astype(dtype), rhs.astype(dtype)).astype(float)
        flux = -(k_z @ (self.grad_z @ temp + self.grad_z_bc.toarray().ravel())).reshape(self.shape[0], -1)
        flow = (flux * np.diff(self.r_f**2)[:, None]).sum(0)         # times pi
        temp = temp.reshape(self.shape)
        return {"k": 2 * flow[0] / self.r_out**2,                    # length 2, unit temperature difference
                "T": temp, "flux_spread": float(np.ptp(flow) / flow[0]),
                "antisymmetry": float(np.abs(temp + temp[:, ::-1] - 1).max())}


# codehealth: allow params -- the arguments of UnitCell and of solve, passed through
def cell_conductivity(kappa, eps, b=None, n=128, jump=0.0, lateral=True, dtype=float, **grid):
    """``k_e/k_g`` of the resolved cell; ``grid`` goes to :class:`UnitCell`."""
    return UnitCell(eps, b=b, n=n, **grid).solve(kappa, jump=jump, lateral=lateral, dtype=dtype)["k"]


def crossing_jump(kappa, eps, n=128, jump_scale=1.0):
    """Jump length over ``d_p`` at which the resolved cell with a local gap equals the formula.

    ``jump_scale=2`` refers the jump to the particle radius (a defect argument)."""
    cell, target = UnitCell(eps, n=n), zs_conductivity(kappa, eps)
    return 10 ** single_root(lambda x: cell.solve(kappa, jump=jump_scale * 10**x)["k"] / target - 1,
                             -4, -1, n_scan=4, log=False, xtol=1e-6)


# ---------------------------------------------------------------------------------------------------
# Check only. Plain NumPy and SciPy on purpose, so that it shares no operator, grid or face rule with
# UnitCell. The page's results come from UnitCell; do not copy this as a pymrm pattern.
# Second route: biquadratic finite elements fitted to the interface, z in [0, 1]
# ---------------------------------------------------------------------------------------------------
def _element_tables(n_gauss):
    """Values and derivatives of the nine biquadratic shape functions at the Gauss points."""
    x, w = np.polynomial.legendre.leggauss(n_gauss)
    n = np.stack([x * (x - 1) / 2, 1 - x**2, x * (x + 1) / 2], -1)
    d = np.stack([x - 0.5, -2 * x, x + 0.5], -1)

    def tensor(p, q):
        return np.einsum("ai,bj->abij", p, q).reshape(n_gauss**2, 9)
    return tensor(n, n), tensor(d, n), tensor(n, d), np.outer(w, w).ravel()


def _with_midpoints(edges):
    out = np.empty(2 * len(edges) - 1)
    out[::2], out[1::2] = edges, (edges[1:] + edges[:-1]) / 2
    return out


# codehealth: allow params -- the cell, the mesh level and two fixed grading lengths
def _fem_mesh(b, r_out, m, h0=1e-3, r1=0.8):
    """Three blocks (film below the contact plane, outer gas, solid), nodes merged where they meet.

    Returns node coordinates, element connectivity (nine nodes each) and a solid flag per element."""
    n_out, n_gas = 4 * m, 2 * m
    r_in = _with_midpoints(np.concatenate([[0.0], np.geomspace(h0, r1, 10 * m + 1)]))
    r_o = np.cos(_with_midpoints(np.linspace(np.arccos(r1), 0, n_out + 1)))
    r_o[-1] = 1.0
    z_in, z_o = 1 - gas_film(r_in, b), 1 - gas_film(r_o, b)
    t = np.linspace(0, 1, 2 * n_gas + 1)
    k = 2 * max(1, min(n_out - 1, round(n_out * (r_out - r1) / (r_out - r1 + 1))))      # corner (R, 1)
    q_r = np.concatenate([np.linspace(r1, r_out, k + 1), np.full(len(r_o) - k - 1, r_out)])
    q_z = np.concatenate([np.ones(k + 1), np.linspace(1, 0, len(r_o) - k)[1:]])
    rho = _with_midpoints(1 - np.concatenate([np.geomspace(1, h0, 8 * m + 1), [0.0]]))
    r_i, z_i = np.concatenate([r_in, r_o[1:]]), np.concatenate([z_in, z_o[1:]])
    blocks = [(r_in[:, None] * np.ones(len(t)), z_in[:, None] + (1 - z_in)[:, None] * t, False),
              (r_o[:, None] + (q_r - r_o)[:, None] * t, z_o[:, None] + (q_z - z_o)[:, None] * t, False),
              (r_i[:, None] * rho, z_i[:, None] * rho, True)]
    points, elements, solid, offset = [], [], [], 0
    for r, z, is_solid in blocks:
        p, q = r.shape
        idx = np.arange(p * q).reshape(p, q) + offset
        offset += p * q
        points.append(np.stack([r.ravel(), z.ravel()], 1))
        elements.append(np.stack([idx[i:p - 2 + i:2, j:q - 2 + j:2].ravel()
                                  for i in range(3) for j in range(3)], 1))
        solid.append(np.full(len(elements[-1]), is_solid))
    points, elements = np.concatenate(points), np.concatenate(elements)
    _, first, inverse = np.unique(np.round(points / 1e-13).astype(np.int64), axis=0,
                                  return_index=True, return_inverse=True)
    return points[first], inverse.ravel()[elements], np.concatenate(solid)


# codehealth: allow params -- the cell, the mesh and one defect switch for the break table
def fem_bounds(kappa, eps, b=None, m=4, n_gauss=4, kappa_flow=None):
    """Two-sided finite-element bracket of the resolved cell with a point contact.

    The temperature solution minimises the dissipation, which bounds ``k_e`` from above; the stream
    function minimises the complementary energy, which bounds it from below. Both hold up to the
    quadrature error of the element integrals (``n_gauss`` points per direction) and the parabolic
    element edges on the interface.

    Parameters
    ----------
    m : int
        Mesh level.
    kappa_flow : float, optional
        Conductivity ratio in the stream-function route alone (a defect argument).

    Returns
    -------
    tuple of float
        ``(lower, upper)`` in units of the gas conductivity.
    """
    b = shape_exact(eps) if b is None else b
    r_out = (1 - eps) ** -0.25
    points, elements, solid = _fem_mesh(b, r_out, m)
    shape, d_x, d_y, weight = _element_tables(n_gauss)
    r_e, z_e = points[elements][:, :, 0], points[elements][:, :, 1]
    j11, j12, j21, j22 = r_e @ d_x.T, z_e @ d_x.T, r_e @ d_y.T, z_e @ d_y.T
    det, r = j11 * j22 - j12 * j21, r_e @ shape.T
    if not ((det > 0).all() or (det < 0).all()):
        raise RuntimeError("folded mesh")
    g_r = (j22[:, :, None] * d_x[None] - j12[:, :, None] * d_y[None]) / det[:, :, None]
    g_z = (j11[:, :, None] * d_y[None] - j21[:, :, None] * d_x[None]) / det[:, :, None]
    count = len(elements)
    gather = sps.eye_array(len(points), format="csr")[elements.ravel()]     # nodal to element values

    def energy(coefficient, fixed, one):
        w = weight[None] * np.abs(det) * coefficient
        k_e = (np.einsum("eq,eqi,eqj->eij", w, g_r, g_r, optimize=True)
               + np.einsum("eq,eqi,eqj->eij", w, g_z, g_z, optimize=True))
        blocks = sps.bsr_array((k_e, np.arange(count), np.arange(count + 1)))     # one 9 x 9 block each
        mat = (gather.T @ blocks @ gather).tocsc()      # spsolve needs CSC; the product of CSR and BSR is not
        u, free = one.astype(float), ~fixed
        u[free] = spsolve(mat[free][:, free], -(mat[free] @ u))
        return float(u @ (mat @ u))

    bottom, top = points[:, 1] < 1e-12, points[:, 1] > 1 - 1e-12
    axis, wall = points[:, 0] < 1e-12, points[:, 0] > r_out - 1e-12
    k_t = np.where(solid[:, None], kappa, 1.0)
    k_s = np.where(solid[:, None], kappa if kappa_flow is None else kappa_flow, 1.0)
    upper = 2 * energy(r * k_t, bottom | top, bottom) / r_out**2
    lower = 2 / energy(1 / (r * k_s), axis | wall, wall) / r_out**2
    return lower, upper


# ---------------------------------------------------------------------------------------------------
# The gas gap and the printed rows
# ---------------------------------------------------------------------------------------------------
def accommodation(m_gas, m_solid):
    """Thermal accommodation coefficient (M Eq. 4)."""
    x = m_gas / m_solid
    return 2 * x / (1 + x) ** 2


def molar_mass_from_alpha(m_gas, alpha):
    """Molar mass of the solid that gives ``alpha`` through M Eq. 4 (the root heavier than the gas)."""
    return m_gas * alpha / (1 - alpha - np.sqrt(1 - 2 * alpha))


def mean_free_path(gas, p_mpa, t_c=20.0):
    """Mean free path in m (M Eq. 5)."""
    return 1.381e-23 * (t_c + 273.15) / (np.sqrt(2) * np.pi * GAS_DIAMETER[gas] ** 2 * p_mpa * 1e6)


def jump_length(alpha, mfp, d):
    """The gap term ``2 (2 - alpha) lambda/(alpha l)`` of M Eq. 3 with the length ``l = d``."""
    return 2 * (2 - alpha) * mfp / (alpha * d)


@lru_cache(maxsize=None)
def gas_conductivity(k_s, eps, predicted, delta=DELTA):
    """The corrected gas conductivity ``k_g*`` that returns a printed prediction through M Eq. 7."""
    b = shape_fit(eps)
    return single_root(lambda k: k * zs_conductivity(k_s / k, eps, b, delta) - predicted, 1e-3, 1.9,
                       n_scan=12, xtol=1e-14)


# codehealth: allow params -- the rows, their gas and three switches of the break table
def rows_cell(rows, k_gas, n=128, shape=shape_exact, lateral=True):
    """Conductivity of the resolved cell in W/m/K for each printed row, with ``k_gas`` for its gas."""
    return np.array([k * cell_conductivity(k_s / k, eps, b=shape(eps), n=n, lateral=lateral)
                     for k, k_s, eps in zip(k_gas, rows["k_s"], rows["eps"])])


# codehealth: allow params -- one printed row, the grid and one defect switch
def gas_factor_needed(k_s, eps, k_gas, measured, n=64, lateral=True):
    """Factor on ``k_g*`` at which the resolved cell meets the measured conductivity."""
    cell = UnitCell(eps, n=n)
    return single_root(lambda x: x * k_gas * cell.solve(k_s / (x * k_gas), lateral=lateral)["k"] - measured,
                       0.3, 2.0, n_scan=3, xtol=1e-7)


def pressure_rise(rows, column, half_unit=0.0):
    """Predicted over measured rise from the lowest to the highest pressure, per material and gas.

    ``half_unit`` moves all four printed values to the corner that gives the largest ratio."""
    out = {}
    for key, g in rows.groupby(["material", "gas"], sort=False):
        lo, hi = g.loc[g["p_MPa"].idxmin()], g.loc[g["p_MPa"].idxmax()]
        out[key] = ((hi[column] - lo[column] + 2 * half_unit)
                    / (hi["k_exp"] - lo["k_exp"] - 2 * half_unit))
    return out


def error_audit(rows, models, half_unit=HALF_UNIT):
    """Recompute every printed relative error (M Eq. 14) at the rounding corners of its two inputs.

    Returns a list of dicts with the row index, the model, the printed and recomputed error in % and
    ``excess``, the distance of the printed error outside its window (negative inside)."""
    out = []
    for i, row in rows.iterrows():
        for name in models:
            p, printed = row.get(f"pred_{name}", np.nan), row.get(f"RE_{name}", np.nan)
            if not np.isfinite(p):
                continue
            corners = [100 * abs((p + s * half_unit) / (row["k_exp"] + t * half_unit) - 1)
                       for s in (-1, 0, 1) for t in (-1, 0, 1)]
            out.append({"row": i, "model": name, "printed": printed,
                        "recomputed": 100 * abs(p / row["k_exp"] - 1),
                        "excess": max(min(corners) - 0.5 - printed, printed - max(corners) - 0.5)})
    return out


def pair_overlaps(rows, solid_mass, unknown_mass=(56.0, 610.0)):
    """Do the two beds of M Table 2 share one gas conductivity?

    For each gas and pressure that both beds share, ``k_g`` follows from ``k_g*`` through M Eqs. 3 to 5 as
    a window set by the rounding of the printed prediction. HWT 5800 has no printed molar mass, so its
    window also spans ``unknown_mass`` in g/mol. ``solid_mass`` is the molar mass taken for
    LaNi4.7Al0.3; None leaves the correction out. Returns the overlap of the windows relative to
    ``k_g`` per pair, negative when they are disjoint."""
    def window(row, masses):
        jumps = [0.0] if solid_mass is None else [
            jump_length(accommodation(GAS_MASS[row.gas], m), mean_free_path(row.gas, row.p_MPa),
                        row.d_p_um * 1e-6) for m in masses]
        low, high = (gas_conductivity(row.k_s, row.eps, row.pred_modified_SZBS + s * HALF_UNIT)
                     for s in (-1, 1))
        return low * (1 + min(jumps)), high * (1 + max(jumps))
    first, second = (g for _, g in rows.groupby("material", sort=False))
    out = {}
    for b in second.itertuples():
        for a in first.itertuples():
            if a.gas == b.gas and a.p_MPa == b.p_MPa:
                (a0, a1), (b0, b1) = window(a, unknown_mass), window(b, (solid_mass,))
                out[(a.gas, a.p_MPa)] = (min(a1, b1) - max(a0, b0)) / b1
    return out
