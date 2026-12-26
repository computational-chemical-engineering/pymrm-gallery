"""Rate-based sections of a ternary wetted-wall column, for page F3.6.

Benzene (1), toluene (2) and ethylbenzene (3) distilled at total reflux. The film model of
Krishnamurthy and Taylor (1985, Part II, Eqs 6-9) with binary coefficients from the
Gilliland-Sherwood correlation (Part II p. 459), the linearized theory (Part II p. 459), the
eigenvalue route of Taylor and Krishna (1993) Example 8.8.1, a finite-volume Maxwell-Stefan film
in pymrm, and a column of rate-based sections solved as one pymrm Newton system.

Conventions: mole fractions last on every array (``(..., 3)``); fluxes ``N_i`` in mol/(m2 s),
positive from the bulk vapour towards the interface; the total flux is zero (``N_t = 0``).
Every printed constant sits in one dictionary ``p`` (keys as in :data:`KEYS_IN`), so a defect in
one constant is one call. No plotting and no data loading here.
"""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp
from scipy.optimize import root
from pymrm import construct_grad, construct_div, NumJac, newton

KEYS_IN = ("y10", "y20", "y30", "y1d", "y2d", "y3d", "D12", "D13", "D23",
           "mu", "rho", "ct", "G", "d")          # the 14 printed inputs of Example 8.8.1
PAIRS = ((0, 1), (0, 2), (1, 2))
Z0, ZT = 0.30, 0.90                               # CHOSEN segment [m]: printed point to the 90 cm station
NEWTON_TOL = 1e-13                                # newton step tolerance; unknowns of order 0.01 to 1


def y_bulk(p):
    """Bulk vapour composition at the printed point, shape (3,)."""
    return np.array([p["y10"], p["y20"], p["y30"]])


def y_interface(p):
    """Interface vapour composition at the printed point, shape (3,)."""
    return np.array([p["y1d"], p["y2d"], p["y3d"]])


# ----------------------------------------------------------------- Example 8.8.1 (book route)
def tsp_route(p):
    """Taylor and Krishna (1993) Example 8.8.1, the book's own route; works on arrays of corners.

    [D] by TK Eq. 4.2.7 at the arithmetic mean of bulk and interface, its eigenvalues, the
    Gilliland-Sherwood correlation on each eigenvalue (TK Eq. 8.8.10), [k] by the Sylvester
    expansion the example cites (TK Eqs. 8.4.31), and ``N = c_t [k] (y0 - yd)`` with ``N_t = 0``.

    Parameters
    ----------
    p : dict
        The printed inputs (:data:`KEYS_IN`) and the correlation constants ``gs_a``, ``gs_re``,
        ``gs_sc``; each entry a float or an array of corner values.

    Returns
    -------
    dict
        The 20 printed outputs: ``D11, D12m, D21m, D22, Dhat1, Dhat2, Re, Sc1, Sc2, Sh1, Sh2,
        khat1, khat2, k11, k12, k21, k22, N1, N2, N3`` (SI units).
    """
    x1, x2, x3 = (0.5 * (p[f"y{i}0"] + p[f"y{i}d"]) for i in (1, 2, 3))
    D12, D13, D23 = p["D12"], p["D13"], p["D23"]
    S = x1 * D23 + x2 * D13 + x3 * D12
    D11 = D13 * (x1 * D23 + (1 - x1) * D12) / S
    Dm12 = x1 * D23 * (D13 - D12) / S
    Dm21 = x2 * D13 * (D23 - D12) / S
    D22 = D23 * (x2 * D13 + (1 - x2) * D12) / S
    tr, det = D11 + D22, D11 * D22 - Dm12 * Dm21
    disc = np.sqrt(0.25 * tr ** 2 - det)
    l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc
    Re = p["G"] * p["d"] / p["mu"]
    Sc1, Sc2 = p["mu"] / (p["rho"] * l1), p["mu"] / (p["rho"] * l2)
    Sh1 = p["gs_a"] * Re ** p["gs_re"] * Sc1 ** p["gs_sc"]
    Sh2 = p["gs_a"] * Re ** p["gs_re"] * Sc2 ** p["gs_sc"]
    k1, k2 = Sh1 * l1 / p["d"], Sh2 * l2 / p["d"]
    a1, a2 = k1 / (l1 - l2), k2 / (l2 - l1)
    k11 = a1 * (D11 - l2) + a2 * (D11 - l1)
    k12 = (a1 + a2) * Dm12
    k21 = (a1 + a2) * Dm21
    k22 = a1 * (D22 - l2) + a2 * (D22 - l1)
    dy1, dy2 = p["y10"] - p["y1d"], p["y20"] - p["y2d"]
    N1 = p["ct"] * (k11 * dy1 + k12 * dy2)
    N2 = p["ct"] * (k21 * dy1 + k22 * dy2)
    return {"D11": D11, "D12m": Dm12, "D21m": Dm21, "D22": D22, "Dhat1": l1, "Dhat2": l2,
            "Re": Re, "Sc1": Sc1, "Sc2": Sc2, "Sh1": Sh1, "Sh2": Sh2, "khat1": k1, "khat2": k2,
            "k11": k11, "k12": k12, "k21": k21, "k22": k22, "N1": N1, "N2": N2, "N3": -N1 - N2}


def k_matrix_by_eigen(p):
    """``[k] = [Sh][D]/d`` with ``[Sh] = a Re^b [Sc]^c`` by eigen-decomposition, shape (2, 2).

    A second route to the Sylvester expansion of :func:`tsp_route`, at nominal inputs.
    """
    t = tsp_route(p)
    D = np.array([[t["D11"], t["D12m"]], [t["D21m"], t["D22"]]])
    w, v = np.linalg.eig(p["mu"] / p["rho"] * np.linalg.inv(D))
    sh = p["gs_a"] * t["Re"] ** p["gs_re"] * (v @ np.diag(w ** p["gs_sc"]) @ np.linalg.inv(v))
    return np.real(sh @ D) / p["d"]


# ----------------------------------------------------------------- binary coefficients and film
def kappa_matrix(p, dpair=None):
    """Binary coefficients ``kappa_ik = c_t D_ik/d * a Re^b Sc_ik^c`` [mol/(m2 s)], shape (3, 3).

    KT-II p. 459 with ``Re = G d/mu`` and ``Sc_ik = mu/(rho_t D_ik)`` (TK p. 218). The
    diagonal is ``inf`` (no self-friction).

    Parameters
    ----------
    p : dict
        Printed constants.
    dpair : sequence of 3 floats, optional
        ``(D12, D13, D23)`` to use instead of the printed pair diffusivities.
    """
    dp = (p["D12"], p["D13"], p["D23"]) if dpair is None else dpair
    re = p["G"] * p["d"] / p["mu"]
    K = np.full((3, 3), np.inf)
    for (i, k), D in zip(PAIRS, dp):
        sc = p["mu"] / (p["rho"] * D)
        K[i, k] = K[k, i] = p["ct"] * D / p["d"] * p["gs_a"] * re ** p["gs_re"] * sc ** p["gs_sc"]
    return K


def swap_13_23(K):
    """``K`` with ``kappa13`` and ``kappa23`` exchanged (an injected defect)."""
    Ks = K.copy()
    Ks[0, 2] = Ks[2, 0] = K[1, 2]
    Ks[1, 2] = Ks[2, 1] = K[0, 2]
    return Ks


def m_matrix(m, K):
    """KT-II Eqs 8-9, ``[M](m)`` with component 3 eliminated, shape (..., 2, 2).

    ``M_ii = m_i/kappa_i3 + sum_{k != i} m_k/kappa_ik`` and ``M_ij = -m_i (1/kappa_ij -
    1/kappa_i3)``. ``[B] = M(y)``, ``[Phi] = M(N)``.

    Parameters
    ----------
    m : ndarray, shape (..., 3)
    K : ndarray, shape (3, 3)
    """
    inv = 1.0 / K
    out = np.zeros(m.shape[:-1] + (2, 2))
    for i in range(2):
        j = 1 - i
        out[..., i, i] = m[..., i] * inv[i, 2] + sum(m[..., k] * inv[i, k] for k in range(3) if k != i)
        out[..., i, j] = -m[..., i] * (inv[i, j] - inv[i, 2])
    return out


def _f(lam):
    """``f(l) = l/(exp(l) - 1)`` with ``f(0) = 1``."""
    small = np.abs(lam) < 1e-8
    safe = np.where(small, 1.0, lam)
    return np.where(small, 1.0 - 0.5 * lam, safe / np.expm1(safe))


def xi_matrix(phi, route="eigen", series_terms=4):
    """``[Xi] = f([Phi])``, ``f(l) = l/(e^l - 1)``, shape (..., 2, 2); never inverts ``exp[Phi] - I``.

    Parameters
    ----------
    phi : ndarray, shape (..., 2, 2)
    route : {"eigen", "series"}
        ``"eigen"``: the 2x2 eigenvalues in closed form and ``f(Phi) = f(l2) I + (f(l1) -
        f(l2))/(l1 - l2) (Phi - l2 I)`` with ``f(0) = 1`` (real distinct eigenvalues).
        ``"series"``: the Bernoulli series ``I - Phi/2 + Phi^2/12 - Phi^4/720 + Phi^6/30240``,
        radius ``2 pi``.
    series_terms : int
        Terms of the series kept (4 keeps up to ``Phi^6``; 2 keeps ``I - Phi/2``, a defect).
    """
    eye = np.broadcast_to(np.eye(2), phi.shape)
    if route == "series":
        coef = (1.0, -0.5, 1.0 / 12.0, 0.0, -1.0 / 720.0, 0.0, 1.0 / 30240.0)
        n_pow = {1: 1, 2: 2, 3: 4, 4: 6}[series_terms]
        out, pk = eye.copy(), eye.copy()
        for k in range(1, n_pow + 1):
            pk = pk @ phi
            out = out + coef[k] * pk
        return out
    tr = phi[..., 0, 0] + phi[..., 1, 1]
    det = phi[..., 0, 0] * phi[..., 1, 1] - phi[..., 0, 1] * phi[..., 1, 0]
    disc = np.sqrt(np.maximum(0.25 * tr ** 2 - det, 0.0))
    l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc
    f1, f2 = _f(l1), _f(l2)
    dd = (f1 - f2) / np.where(l1 - l2 == 0.0, 1.0, l1 - l2)
    return f2[..., None, None] * eye + dd[..., None, None] * (phi - l2[..., None, None] * eye)


# codehealth: allow params -- the film state (bulk, interface, coefficients), two defect switches of the break table and the fixed-point controls
def flux_ks(yb, yi, K, xi_on=True, b_at="bulk", xi_route="eigen", tol=2e-15, maxit=60):
    """Krishna-Standart exact film fluxes at ``N_t = 0`` (KT-II Eqs 6-9), vectorised.

    ``(N1, N2) = [B]^-1 [Xi] (yb - yi)``, ``[B] = M(yb)``, ``[Phi] = M(N)``, ``N3 = -N1 - N2``,
    solved by the fixed point ``N -> Phi(N) -> N`` from ``N = 0``.

    Parameters
    ----------
    yb, yi : ndarray, shape (..., 3)
        Bulk and interface vapour compositions.
    K : ndarray, shape (3, 3)
        Binary coefficients.
    xi_on : bool
        ``False`` drops ``[Xi]`` (an injected defect).
    b_at : {"bulk", "interface"}
        Composition of ``[B]``; ``"interface"`` is an injected defect.
    xi_route : {"eigen", "series"}
        Route of the matrix function (:func:`xi_matrix`).

    Returns
    -------
    N : ndarray, shape (..., 3)
    iterations : int
        Index of the update that met ``tol`` (relative to the largest flux).
    """
    yb, yi = np.asarray(yb, float), np.asarray(yi, float)
    B = m_matrix(yb if b_at == "bulk" else yi, K)
    dy = (yb - yi)[..., :2]
    N = np.zeros(np.broadcast_shapes(yb.shape, yi.shape))
    for it in range(maxit):
        X = xi_matrix(m_matrix(N, K), xi_route) if xi_on else np.broadcast_to(np.eye(2), B.shape)
        J = np.linalg.solve(B, (X @ dy[..., None]))[..., 0]
        Nn = np.concatenate([J, -J.sum(axis=-1, keepdims=True)], axis=-1)
        if np.max(np.abs(Nn - N)) <= tol * np.max(np.abs(Nn)):
            return Nn, it
        N = Nn
    raise RuntimeError("Krishna-Standart fixed point did not converge")


def flux_lin(yb, yi, K):
    """Linearized theory (KT-II p. 459): ``[B] = M((yb + yi)/2)``, ``[Xi] = I`` at ``N_t = 0``."""
    yb, yi = np.asarray(yb, float), np.asarray(yi, float)
    J = np.linalg.solve(m_matrix(0.5 * (yb + yi), K), (yb - yi)[..., :2, None])[..., 0]
    return np.concatenate([J, -J.sum(axis=-1, keepdims=True)], axis=-1)


def flux_bvp(yb, yi, K, tol=1e-11):
    """The raw Maxwell-Stefan film by ``scipy.integrate.solve_bvp``, fluxes as parameters.

    ``-dy_i/deta = sum_k (y_k N_i - y_i N_k)/kappa_ik`` on ``eta`` in [0, 1] (TK Eq. 8.3.1 with
    ``c_t D_ik/l -> kappa_ik``), ``y(0) = yb``, ``y(1) = yi``, ``N3 = -N1 - N2``.
    """
    inv = np.where(np.isfinite(K), 1.0 / K, 0.0)[:2]          # 1/kappa_ij, rows i = 1, 2

    def rhs(eta, y, q):
        N = np.array([q[0], q[1], -q[0] - q[1]])
        Y = np.vstack([y[0], y[1], 1 - y[0] - y[1]])           # (3, n_eta)
        # -dy_i/deta = sum_j (y_j N_i - y_i N_j)/kappa_ij; the j = i term is zero
        return -(N[:2, None] * (inv @ Y) - Y[:2] * (inv @ N)[:, None])

    def bc(ya, yb_, q):
        return np.array([ya[0] - yb[0], ya[1] - yb[1], yb_[0] - yi[0], yb_[1] - yi[1]])

    eta = np.linspace(0.0, 1.0, 41)
    guess = yb[:2, None] + (yi - yb)[:2, None] * eta
    q0 = flux_lin(yb, yi, K)[:2]
    sol = solve_bvp(rhs, bc, eta, guess, p=q0, tol=tol, max_nodes=200000)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed: {sol.message}")
    return np.array([sol.p[0], sol.p[1], -sol.p.sum()])


class FilmFV:
    """Maxwell-Stefan film in finite volumes (pymrm), ``N_t = 0``, on ``eta`` in [0, 1].

    At every face ``N = -[B(y_f)]^-1 dy/deta`` with ``[B] = M(y_f)`` from the binary coefficients
    (the film thickness is folded into ``kappa``), and the cell balance is ``div N = 0``.

    Parameters
    ----------
    yb, yi : ndarray, shape (3,)
        Bulk (``eta = 0``) and interface (``eta = 1``) compositions.
    K : ndarray, shape (3, 3)
        Binary coefficients [mol/(m2 s)].
    n : int
        Cells.
    face : {"mean", "left"}
        Composition of ``[B]`` on an interior face: the mean of the two cells (second order) or
        the cell on the bulk side (an injected defect, first order).
    """

    # codehealth: allow params -- the film's end states, coefficients, grid and one defect switch
    def __init__(self, yb, yi, K, n, face="mean"):
        self.yb, self.yi, self.K, self.n, self.face = np.asarray(yb), np.asarray(yi), K, n, face
        self.shape = (n, 2)                                  # space first, species last
        self.x_f = np.linspace(0.0, 1.0, n + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        # Outward normal, a dy/dn + b y = d. Both ends Dirichlet: eta = 0: y = bulk; eta = 1: y = interface.
        self.bc = ({"a": 0.0, "b": 1.0, "d": self.yb[:2]}, {"a": 0.0, "b": 1.0, "d": self.yi[:2]})
        self.grad, self.grad_bc = construct_grad(self.shape, self.x_f, self.x_c, self.bc, axis=0)
        self.div = construct_div(self.shape, self.x_f, nu=0, axis=0)     # nu = 0: planar film
        # div N(y) reads each cell and both neighbours through the face compositions: a [-1, 0, 1]
        # stencil along axis 0, the two species coupled in full at each point.
        self.numjac = NumJac(self.shape, axes_diagonals=[0], axes_blocks=[-1])

    def face_values(self, y):
        """Independent fractions at every face, shape (n + 1, 2)."""
        yf = np.empty((self.n + 1, 2))
        yf[1:-1] = 0.5 * (y[:-1] + y[1:]) if self.face == "mean" else y[:-1]
        yf[0], yf[-1] = self.yb[:2], self.yi[:2]
        return yf

    def flux(self, y):
        """Fluxes ``(N1, N2)`` at every face, shape (n + 1, 2)."""
        g = (self.grad @ y.reshape((-1, 1)) + self.grad_bc).reshape(self.n + 1, 2)
        yf = self.face_values(y)
        y3 = np.concatenate([yf, 1.0 - yf.sum(axis=1, keepdims=True)], axis=1)
        return -np.linalg.solve(m_matrix(y3, self.K), g[..., None])[..., 0]

    def solve(self):
        """Solve ``div N = 0``; returns ``(N at eta = 0 as shape (3,), newton iterations)``."""
        s = (self.x_c[:, None])
        y_init = self.yb[:2] + s * (self.yi - self.yb)[:2]

        y, nit = solve_numjac(self.numjac,
                              lambda yy: (self.div @ self.flux(yy).reshape((-1, 1))).reshape(self.shape),
                              y_init, "film")
        n0 = self.flux(y)[0]
        return np.array([n0[0], n0[1], -n0.sum()]), nit


def solve_numjac(numjac, rows, u0, what):
    """``newton`` on ``rows(u) = 0`` with the ``NumJac`` Jacobian; raises unless it succeeds.

    Returns the solution, shaped as ``u0``, and the Newton iterations.
    """
    def residual(u):
        g, jac = numjac(rows, u.reshape(u0.shape))
        return g.reshape((-1, 1)), jac

    res = newton(residual, u0.reshape((-1, 1)), tol=NEWTON_TOL, maxfev=40, stagnation=True)
    if not res.success:
        raise RuntimeError(f"{what} newton failed: {res.message}")
    return res.x.reshape(u0.shape), res.nit


# ----------------------------------------------------------------- the column (CHOSEN construction)
def alpha_from_point(yb, yi):
    """Constant relative volatilities ``alpha_i3`` from one bubble point, shape (..., 3)."""
    return (yi / yb) / (yi[..., 2:3] / yb[..., 2:3])


def y_eq(x, alpha):
    """Interface vapour in equilibrium with liquid ``x``: ``alpha_i x_i / sum_k alpha_k x_k``."""
    return alpha * x / np.sum(alpha * x, axis=-1, keepdims=True)


class Column:
    """A wetted-wall segment at total reflux (``x = y`` at a cross-section), vapour flowing up.

    Parameters
    ----------
    p : dict
        Printed constants (diameter ``d``, ``G``, ``rho``, ``ct`` and the point compositions).
    K : ndarray, shape (3, 3), optional
        Binary coefficients for the KS route; :func:`kappa_matrix` of ``p`` when omitted.
    alpha : ndarray, shape (..., 3), optional
        Relative volatilities; from the printed point when omitted.
    ystart : ndarray, shape (..., 3), optional
        Vapour at ``z = z0``; the printed bulk composition when omitted.
    flux : {"ks", "lin"}
        Film route.
    ks_kw : dict, optional
        Defect switches passed to :func:`flux_ks` (``xi_on``, ``b_at``) and its fixed-point controls
        ``tol`` and ``maxit``.
    perim_factor : float
        Multiplies the interfacial perimeter ``pi d`` (``1/pi`` is an injected defect).
    z0, zt : float
        Heights of the bottom and the top of the segment [m].
    """

    # codehealth: allow params -- the physical inputs of one segment, its two end heights and the defect switches of the break table
    def __init__(self, p, K=None, alpha=None, ystart=None, flux="ks", ks_kw=None, perim_factor=1.0,
                 z0=Z0, zt=ZT):
        self.p = p
        self.z0, self.zt = float(z0), float(zt)
        self.K = kappa_matrix(p) if K is None else K
        self.alpha = alpha_from_point(y_bulk(p), y_interface(p)) if alpha is None else np.asarray(alpha)
        self.y0 = y_bulk(p) if ystart is None else np.asarray(ystart, float)
        self.flux_name, self.ks_kw = flux, dict(ks_kw or {})
        self.V = p["G"] * np.pi * p["d"] ** 2 / 4.0 * p["ct"] / p["rho"]    # mol/s, constant at N_t = 0
        self.perim = np.pi * p["d"] * perim_factor                          # interfacial area per length [m]
        self.kbar = np.mean([self.K[i, k] for i, k in PAIRS])               # scale of N-hat

    def film(self, ybar, xbar):
        """Fluxes at bulk vapour ``ybar`` and liquid ``xbar`` (interface ``y_eq(xbar)``)."""
        yi = y_eq(xbar, self.alpha)
        if self.flux_name == "lin":
            return flux_lin(ybar, yi, self.K)
        return flux_ks(ybar, yi, self.K, **self.ks_kw)[0]

    def ode(self, z_end=None):
        """Continuous limit ``V dy/dz = -pi d N(y, y_eq(y))`` by DOP853, rtol 1e-13.

        Integrated from ``z0`` to ``z_end`` (the top ``zt`` when omitted); a ``z_end`` below
        ``z0`` marches the column down.
        """
        z_end = self.zt if z_end is None else z_end
        shape = self.y0.shape

        def rhs(z, y):
            yy = y.reshape(shape)
            return (-self.perim * self.film(yy, yy) / self.V).ravel()

        sol = solve_ivp(rhs, (self.z0, z_end), self.y0.ravel(), method="DOP853", rtol=1e-13, atol=1e-15,
                        dense_output=True)
        if sol.status != 0:
            raise RuntimeError(f"solve_ivp failed: {sol.message}")

        def at(z):
            """Vapour at height ``z`` (scalar or array; the height axis last)."""
            v = sol.sol(z)
            return v.reshape(shape + np.shape(z))
        return at

    def _section_means(self, y_in, y_out, rule):
        """Bulk vapour and liquid of a section under reading A, B or L."""
        ybar = 0.5 * (y_in + y_out) if rule in ("A", "B") else y_out
        xbar = ybar if rule == "A" else y_in
        return ybar, xbar

    def section_area(self, h, area_per_metre=False):
        """Interfacial area of one section [m2]; per metre instead of per section is a defect."""
        return self.perim * (1.0 if area_per_metre else h)

    def sections_pymrm(self, n, rule, area_per_metre=False):
        """All ``n`` sections as one pymrm Newton system (KT-I Eq. 4 with ``r = f = 0``).

        State shape ``(n, 2, 3)``: ``[:, 0]`` the vapour leaving each section, ``[:, 1]`` the
        scaled fluxes ``N/kappa_bar``; rows: three component balances, two Krishna-Standart
        rate rows (``[B] N - [Xi](ybar - yI) = 0``, Xi by the Bernoulli series) and ``N_t = 0``.

        Returns
        -------
        y : ndarray, shape (n + 1, 3)
            Vapour at ``z0`` and leaving every section; the last row is at ``zt``.
        nit : int
            Newton iterations.
        """
        h = (self.zt - self.z0) / n
        a = self.section_area(h, area_per_metre)
        shape = (n, 2, 3)

        def rows(u):
            y_out, nh = u[:, 0], u[:, 1]
            y_in = np.concatenate([self.y0[None], y_out[:-1]], axis=0)
            ybar, xbar = self._section_means(y_in, y_out, rule)
            N = self.kbar * nh
            r = np.empty_like(u)
            r[:, 0] = y_out - y_in + a * N / self.V
            dy = (ybar - y_eq(xbar, self.alpha))[..., :2]
            X = xi_matrix(m_matrix(N, self.K), "series")
            r[:, 1, :2] = (m_matrix(ybar, self.K) @ N[..., :2, None])[..., 0] - (X @ dy[..., None])[..., 0]
            r[:, 1, 2] = nh.sum(axis=-1)                                  # N_t = 0
            return r

        # each section reads the section below (y_in): a [-1, 0, 1] stencil on axis 0;
        # vapour and flux rows of one section coupled in full (axes -2, -1).
        numjac = NumJac(shape, axes_diagonals=[0], axes_blocks=[-2, -1])
        u0 = np.empty(shape)
        u0[:, 0] = self.y0
        u0[:, 1] = flux_lin(self.y0, y_eq(self.y0, self.alpha), self.K) / self.kbar

        u, nit = solve_numjac(numjac, rows, u0, "section")
        return np.concatenate([self.y0[None], u[:, 0]], axis=0), nit

    def sections_march(self, n, rule, area_per_metre=False):
        """The same sections one at a time, bottom up, each by ``scipy.optimize.root`` (hybr)."""
        h = (self.zt - self.z0) / n
        a = self.section_area(h, area_per_metre)
        y = [self.y0.copy()]
        for _ in range(n):
            y_in = y[-1]

            def res(u):
                y_out = np.array([u[0], u[1], 1.0 - u[0] - u[1]])
                ybar, xbar = self._section_means(y_in, y_out, rule)
                return (y_out - y_in + a * self.film(ybar, xbar) / self.V)[:2]

            sol = root(res, y_in[:2], method="hybr", options={"xtol": 1e-15})
            if not sol.success and np.max(np.abs(res(sol.x))) > 1e-15:
                raise RuntimeError(f"section march failed: {sol.message}")
            y.append(np.array([sol.x[0], sol.x[1], 1.0 - sol.x.sum()]))
        return np.array(y)

    def balance_residual(self, y, rule, n):
        """``V (y_top - y_0) + sum_j a N_j`` over ``V max|y_top - y_0|``: the telescoped balance."""
        a = self.section_area((self.zt - self.z0) / n)
        ybar, xbar = self._section_means(y[:-1], y[1:], rule)
        total = self.V * (y[-1] - y[0]) + a * self.film(ybar, xbar).sum(axis=0)
        return float(np.max(np.abs(total)) / (self.V * np.max(np.abs(y[-1] - y[0]))))
