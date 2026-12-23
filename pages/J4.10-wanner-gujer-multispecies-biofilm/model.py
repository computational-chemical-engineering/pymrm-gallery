"""Multispecies biofilm of Wanner and Gujer (1986), Biotechnol. Bioeng. 28, 314-328.

The film ``0 < z < L(t)`` is mapped on ``zeta = z/L`` (Eq. 20 of the paper). Unknowns per cell are the
volume fractions ``f`` of heterotrophs, autotrophs and inerts, the substrates ``S`` (organics, ammonium,
oxygen) and the scaled biomass velocity ``w = u/L``; the film surface concentrations, the bulk
concentrations and ``ln L`` are global unknowns. pymrm supplies the operators, the state layout and
Newton; the front-fixing terms and the BDF2 march are written here. Units: m, d, g. Uptake fluxes are
positive here (the paper prints them negative).
"""

import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.sparse import csc_array

from pymrm import (BlockLayout, ConvFluxTVD, construct_boundary_value_matrices, construct_convflux_upwind,
                   construct_div, construct_grad, interp_cntr_to_stagg, newton, vanleer)
from pymrm.checks import find_roots, observed_orders

T_SLOUGH, T_END_SLOUGH, T_TABLE = 5.984, 5.994, 6.0   # d, p. 322
EQ33_MAX = 0.5   # CHOSEN: largest relative departure from Eq. 33 that `Film.steady` accepts (0.06 in case 3 on 112 cells)


@dataclass(frozen=True)
class Params:
    """Constants of Tables II to V and of the cases (pp. 320-326), with the knobs of the break table."""

    mu: tuple = (4.8, 0.95)           # 1/d, Table III
    Ks: tuple = (5.0, 1.0)            # g COD/m3, g N/m3
    Ko: float = 0.1                   # g O2/m3, both species
    Y: tuple = (0.4, 0.22)            # g COD/g COD, g COD/g N
    b: tuple = (0.2, 0.05)            # 1/d
    k: tuple = (0.1, 0.1)             # 1/d
    alpha: tuple = (1.0, 4.57)        # g O2/g COD, g O2/g N
    rho: float = 5000.0               # g COD/m3
    D: tuple = (83e-6, 149e-6, 175e-6)  # m2/d in the film, Table IV
    L0: float = 5e-6                  # m, Table V
    f0: tuple = (0.65, 0.35, 0.0)
    Sb: tuple = (3.0, 13.0, 8.0)      # g/m3, bulk (cases 1 to 4) or feed (case 5)
    lam: float = 0.0                  # 1/(m d), Eq. 34
    sig: float = 0.0                  # m/d, exchange velocity during sloughing
    Ll: float | None = None           # m, sublayer; None: Eq. 28 and a constant bulk
    ratio: float = 0.8                # D/D_l, p. 323
    Q: float = 0.5                    # m3/d, listing p. 326
    VR: float = 0.01                  # m3
    AL: float = 1.0                   # m2
    speed: float = 1.0                # factor on substrate reaction and diffusion; 1/speed is the capacity factor
    inerts: bool = True               # False: inactivated biomass vanishes instead of becoming inert (a defect)


CASE1 = Params()
CASE2 = replace(CASE1, Sb=(0.0, 13.0, 8.0))
CASE3 = replace(CASE1, lam=750.0)
CASE4 = replace(CASE1, sig=-0.05)
CASE5 = replace(CASE1, Ll=20e-6)


# ---------------------------------------------------------------------------------- closed forms
def monod(p, S1, S2):
    """Growth factors ``h_i`` (1/d) without the oxygen term, Table II."""
    return p.mu[0] * S1 / (p.Ks[0] + S1), p.mu[1] * S2 / (p.Ks[1] + S2)


def surface_rates(p):
    """Net growth rates ``mu_o1, mu_o2`` (1/d) at the bulk concentrations."""
    h1, h2 = monod(p, *p.Sb[:2])
    M = p.Sb[2] / (p.Ko + p.Sb[2])
    return (h1 - p.b[0]) * M - p.k[0], (h2 - p.b[1]) * M - p.k[1]


def uniform_film(p, t):
    """Film without substrate gradients: fractions, thickness (m) and relative rate (1/d) at time ``t``."""
    m1, m2 = surface_rates(p)
    a, b = p.f0[0] * np.exp(m1 * t), p.f0[1] * np.exp(m2 * t)
    c = p.k[0] * p.f0[0] * np.expm1(m1 * t) / m1 + p.k[1] * p.f0[1] * np.expm1(m2 * t) / m2
    s = a + b + c
    return np.array([a, b, c]) / s, p.L0 * s, ((m1 + p.k[0]) * a + (m2 + p.k[1]) * b) / s


def support_S1(p, S2):
    """Organics at the support for equal net growth rates there (steady film, needs ``k1 = k2``)."""
    g = p.b[0] - p.b[1] + p.mu[1] * S2 / (p.Ks[1] + S2)
    return p.Ks[0] * g / (p.mu[0] - g)


def terminal_wave(p, depth=4e-3, start=1e-9, tol=1e-8):
    """Wave of fixed shape below the surface of a thick film without autotrophs.

    Returns
    -------
    dict
        ``U`` (m/d) and the uptake fluxes ``J1``, ``J3`` (g/(m2 d)).
    """
    um = 1e6                               # depth in um, velocities in um/d
    m1 = surface_rates(p)[0]
    fs = m1 / (m1 + p.k[0])                # f1 at the surface for large times
    D1, D3 = p.D[0] * um**2, p.D[2] * um**2
    s, end = start * um, depth * um

    def rhs(x, y, q):
        W, G, S1, P1, S3, P3 = y
        f1, M, h1 = G / W, S3 / (p.Ko + S3), p.mu[0] * S1 / (p.Ks[0] + S1)
        r1 = -p.rho / p.Y[0] * h1 * M * f1
        r3 = (p.alpha[0] - p.Y[0]) * r1 - p.b[0] * p.rho * M * f1
        # the substrates do not move with the biomass: seen from the surface they stream inwards at U
        return np.array([(h1 - p.b[0]) * M * f1, ((h1 - p.b[0]) * M - p.k[0]) * f1,
                         P1, (q[0] * P1 - r1) / D1, P3, (q[0] * P3 - r3) / D3])

    def bc(a, b, q):
        return np.array([a[0] - m1 * s, a[1] - m1 * fs * s, a[2] - p.Sb[0] - s * a[3], a[4] - p.Sb[2] - s * a[5],
                         b[3], b[5], b[0] - q[0]])

    x = s + (end - s) * np.linspace(0, 1, 400)**2
    W0 = 60 * (1 - np.exp(-x / 40)) + m1 * s
    guess = np.array([W0, fs * W0 * np.exp(-x / 200), p.Sb[0] * np.exp(-x / 70), -p.Sb[0] / 70 * np.exp(-x / 70),
                      p.Sb[2] * np.exp(-x / 250), -p.Sb[2] / 250 * np.exp(-x / 250)])
    sol = solve_bvp(rhs, bc, x, guess, p=[60.0], tol=tol, max_nodes=200000)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    return {"U": sol.p[0] / um, "J1": -p.D[0] * um * sol.y[3, 0], "J3": -p.D[2] * um * sol.y[5, 0]}


# ---------------------------------------------------------------------------------- finite volumes
def _product(A, B):
    """Entries of ``A diag(x) B``: row, column, coefficient and index in ``x``."""
    A, B = A.tocoo(), B.tocsr()            # CSR only to read the rows of B here, once
    row, col, val, mid = [], [], [], []
    for i, m, v in zip(A.row, A.col, A.data):
        s = slice(B.indptr[m], B.indptr[m + 1])
        for j, w in zip(B.indices[s], B.data[s]):
            if v * w != 0:
                row.append(i), col.append(j), val.append(v * w), mid.append(m)
    return np.array(row), np.array(col), np.array(val), np.array(mid)


class Film:
    """Finite-volume film on a grid fixed in ``zeta``, with an exact Jacobian.

    Parameters
    ----------
    p : Params
        Constants and case.
    n : int
        Number of cells; a multiple of 7 puts the printed positions of Table VI on faces.
    scheme : {'central', 'upwind', 'vanleer'}
        Face values of the volume fractions.
    x_f : array_like, optional
        Face positions in ``zeta``; uniform by default.
    """

    def __init__(self, p, n=112, scheme="central", x_f=None):
        self.p, self.n, self.scheme = p, n, scheme
        self.zf = zf = np.linspace(0, 1, n + 1) if x_f is None else np.asarray(x_f, float)
        self.zc, self.dz = 0.5 * (zf[1:] + zf[:-1]), np.diff(zf)
        self.layout = lay = BlockLayout({"f": (n, 3), "S": (n, 3), "w": (n, 1), "Ss": (1, 3), "SL": (1, 3), "l": (1, 1)},
                                        axis=None)
        self.N = lay.size
        ix = {k: lay.index(k) for k in lay.shapes}
        self.i_f, self.i_S, self.i_w = ix["f"], ix["S"], ix["w"][:, 0]
        self.i_s, self.i_b, self.i_l = ix["Ss"][0], ix["SL"][0], int(ix["l"][0, 0])
        shape = (n, 1)
        self.div = construct_div(shape, zf, nu=0)                      # nu = 0: flat film
        # support: dS/dzeta = 0 (Eq. 26); surface: S = S_s, the external vector S_s times d = 1
        no_flux, surface = {"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1}
        self.grad, _, self.grad_s = construct_grad(shape, zf, bc=(no_flux, surface), shapes_d=(None, (1, 1)))
        self.mean = csc_array(interp_cntr_to_stagg(np.eye(n), zf, axis=0))   # linear interpolation to the faces
        self.at_support = construct_boundary_value_matrices(shape, zf, bc=no_flux, bound_id=0)[0]
        if scheme == "central":
            self.plus = self.minus = self.mean
        else:                                                          # face values taken from the upstream cell
            out = {"outflow": True}
            self.plus = construct_convflux_upwind(shape, zf, bc=(None, out), v=1.0)[0]
            self.minus = -construct_convflux_upwind(shape, zf, bc=(out, None), v=-1.0)[0]
        self.tvd = ConvFluxTVD((n, 3), zf, bc=(None, {"outflow": True}), tvd_limiter=vanleer) if scheme == "vanleer" else None
        inner = self.mean.toarray()
        inner[[0, -1]] = 0.0                                           # face 0 has zeta = 0, face n uses S_s
        self.S_mean = csc_array(inner)
        self.lap = self.div @ self.grad
        self.lap_s = (self.div @ self.grad_s).toarray()[:, 0]
        self.D_zf = csc_array(self.div.toarray() * zf)
        self.stretch = self.D_zf @ self.S_mean
        self.stretch_s = self.D_zf.toarray()[:, -1]
        self._pattern()

    def _pattern(self):
        """Fixed row and column lists of the Jacobian, one block per group of terms."""
        i_f, i_S, i_w, n = self.i_f, self.i_S, self.i_w, self.n
        blocks = []

        def add(row, col):
            row, col = np.broadcast_arrays(np.asarray(row), np.asarray(col))
            blocks.append((row.ravel(), col.ravel()))
        self.t_plus, self.t_minus = _product(self.div, self.plus), _product(self.div, self.minus)
        for r, c, _, _ in (self.t_plus, self.t_minus):
            add(i_f[r], i_f[c])
        dv = self.div.tocoo()
        keep = dv.col > 0                                              # the support face has w = 0
        self.d_row, self.d_face, self.d_val = dv.row[keep], dv.col[keep], dv.data[keep]
        add(i_f[self.d_row], i_w[self.d_face - 1][:, None])
        add(i_f, i_f)
        add(i_f[:, 2], i_f[:, 0]), add(i_f[:, 2], i_f[:, 1])
        for j in (0, 1):
            add(i_f[:, j], i_S[:, j]), add(i_f[:, j], i_S[:, 2])
        add(i_f, i_w[-1]), add(i_f, self.i_l)
        self.K, self.T = self.lap.tocoo(), self.stretch.tocoo()
        for A in (self.K, self.T):
            add(i_S[A.row], i_S[A.col])
        add(i_S, i_S), add(i_S, self.i_s[None, :])
        for i, cols in enumerate(((0, 3, 5), (1, 4, 5), (0, 1, 3, 4, 5))):
            for c in cols:
                add(i_S[:, i], i_f[:, c] if c < 3 else i_S[:, c - 3])
        add(i_S, i_w[-1]), add(i_S, self.i_l)
        add(i_w, i_w), add(i_w[1:], i_w[:-1])
        for c in (i_f[:, 0], i_f[:, 1], i_S[:, 0], i_S[:, 1], i_S[:, 2]):
            add(i_w, c)
        s = self.grad.tocoo()
        m = s.row == n
        self.gs_col, self.gs_val, self.gs_s = s.col[m], s.data[m], self.grad_s.toarray()[-1, 0]
        add(self.i_s, self.i_b), add(self.i_s, self.i_s), add(self.i_s[:, None], i_S[self.gs_col].T), add(self.i_s, self.i_l)
        add(self.i_b, self.i_b), add(self.i_b, self.i_s), add(self.i_b, i_w[-1]), add(self.i_b, self.i_l)
        add(self.i_l, i_w[-1]), add(self.i_l, self.i_l)
        add(np.arange(self.N), np.arange(self.N))                      # time derivative
        row, col = (np.concatenate(q) for q in zip(*blocks))
        key, self._where = np.unique(col.astype(np.int64) * self.N + row, return_inverse=True)
        self._indices = key % self.N
        self._indptr = np.searchsorted(key, np.arange(self.N + 1) * self.N)

    def mass(self):
        """1 for the unknowns with a time derivative, 0 for the algebraic ones."""
        m = np.zeros(self.N)
        m[self.i_f], m[self.i_S], m[self.i_l] = 1, 1, 1
        if self.p.Ll is not None:
            m[self.i_b[:2]] = 1
        return m

    def initial(self):
        """Uniform film of Table V, with the velocity and surface unknowns consistent."""
        p, u = self.p, np.zeros(self.N)
        u[self.i_f], u[self.i_S], u[self.i_s], u[self.i_b], u[self.i_l] = p.f0, p.Sb, p.Sb, p.Sb, np.log(p.L0)
        u[self.i_w] = np.cumsum(self.dz * self.growth(u)["mob"])
        return u

    def growth(self, u):
        """Kinetic terms of Table II in every cell."""
        p = self.p
        S1, S2, S3 = u[self.i_S].T
        f1, f2, _ = u[self.i_f].T
        h1, h2 = monod(p, S1, S2)
        M = S3 / (p.Ko + S3)
        return dict(h1=h1, h2=h2, M=M, G1=(h1 - p.b[0]) * M, G2=(h2 - p.b[1]) * M,
                    dh1=p.mu[0] * p.Ks[0] / (p.Ks[0] + S1)**2, dh2=p.mu[1] * p.Ks[1] / (p.Ks[1] + S2)**2,
                    dM=p.Ko / (p.Ko + S3)**2, mob=((h1 - p.b[0]) * f1 + (h2 - p.b[1]) * f2) * M)

    def rate(self, u):
        """Relative rate of thickening ``u_L/L`` (1/d), Eqs. 32 and 34."""
        L = np.exp(u[self.i_l])
        return u[self.i_w[-1]] - self.p.lam * L + self.p.sig / L

    def rhs(self, u):
        """Right-hand side ``F(u)`` of ``mass du/dt = F`` and the values of its Jacobian."""
        p, n = self.p, self.n
        f, S, w, Ss, SL = u[self.i_f], u[self.i_S], u[self.i_w], u[self.i_s], u[self.i_b]
        L = np.exp(u[self.i_l])
        g = self.growth(u)
        f1, f2 = f[:, 0], f[:, 1]
        M, dM, h1, h2, G1, G2 = g["M"], g["dM"], g["h1"], g["h2"], g["G1"], g["G2"]
        a, da = self.rate(u), -p.lam * L - p.sig / L                   # u_L/L and its derivative to ln L
        v = np.concatenate([[0.0], w]) - self.zf * a                   # biomass velocity relative to the grid, over L
        F, J = np.zeros(self.N), []
        k1, k2 = p.k if p.inerts else (0.0, 0.0)
        # species, Eq. 23 in flux form
        if self.tvd is None:
            vp, vm = np.maximum(v, 0), np.minimum(v, 0)
            face = np.where(v[:, None] >= 0, self.plus @ f, self.minus @ f)
            flux, self._extra = v[:, None] * face, None
        else:
            vp = vm = np.zeros(n + 1)
            flux, jac, jac_v = self.tvd(f, v[:, None] * np.ones(3), jac_v=True)
            flux = flux.reshape(n + 1, 3)
            face = jac_v.diagonal().reshape(n + 1, 3)
            self._extra = jac
        F[self.i_f] = -(self.div @ flux) - a * f
        F[self.i_f[:, 0]] += (G1 - p.k[0]) * f1
        F[self.i_f[:, 1]] += (G2 - p.k[1]) * f2
        F[self.i_f[:, 2]] += k1 * f1 + k2 * f2
        for (_, _, c, m), vv in ((self.t_plus, vp), (self.t_minus, vm)):
            J.append(np.repeat(-c * vv[m], 3))
        J.append((-self.d_val[:, None] * face[self.d_face]).ravel())
        diag = np.zeros((n, 3)) - a
        diag[:, 0] += G1 - p.k[0]
        diag[:, 1] += G2 - p.k[1]
        J += [diag.ravel(), np.full(n, k1), np.full(n, k2)]
        g1S, g2S, g1O, g2O = f1 * g["dh1"] * M, f2 * g["dh2"] * M, f1 * (h1 - p.b[0]) * dM, f2 * (h2 - p.b[1]) * dM
        J += [g1S, g1O, g2S, g2O]
        grid = self.D_zf @ face - f
        J += [grid.ravel(), (grid * da).ravel()]
        # substrates, Eq. 24
        c1, c2 = p.rho / p.Y[0], p.rho / p.Y[1]
        o1, o2 = p.alpha[0] - p.Y[0], p.alpha[1] - p.Y[1]
        r1, r2 = -c1 * h1 * M * f1, -c2 * h2 * M * f2
        r3 = o1 * r1 - p.b[0] * p.rho * M * f1 + o2 * r2 - p.b[1] * p.rho * M * f2
        De = p.speed * np.array(p.D) / L**2
        diffusion = De * (self.lap @ S + self.lap_s[:, None] * Ss)
        moving = self.stretch @ S + self.stretch_s[:, None] * Ss - S   # zeta dS/dzeta
        F[self.i_S] = p.speed * np.column_stack([r1, r2, r3]) + diffusion + a * moving
        J += [(self.K.data[:, None] * De).ravel(), np.repeat(a * self.T.data, 3), np.full(3 * n, -a),
              (self.lap_s[:, None] * De + a * self.stretch_s[:, None]).ravel()]
        d1 = np.array([-c1 * h1 * M, -c1 * g["dh1"] * M * f1, -c1 * h1 * dM * f1])      # r1 to f1, S1, S3
        d2 = np.array([-c2 * h2 * M, -c2 * g["dh2"] * M * f2, -c2 * h2 * dM * f2])      # r2 to f2, S2, S3
        d3 = [o1 * d1[0] - p.b[0] * p.rho * M, o2 * d2[0] - p.b[1] * p.rho * M, o1 * d1[1], o2 * d2[1],
              o1 * d1[2] + o2 * d2[2] - p.rho * (p.b[0] * f1 + p.b[1] * f2) * dM]
        J += [p.speed * q for q in (*d1, *d2, *d3)]
        J += [moving.ravel(), (moving * da - 2 * diffusion).ravel()]
        # velocity, Eq. 31
        F[self.i_w] = self.dz * g["mob"] - np.diff(np.concatenate([[0.0], w]))
        J += [-np.ones(n), np.ones(n - 1)] + [self.dz * q for q in (G1, G2, g1S, g2S, g1O + g2O)]
        # film surface, Eq. 28 or Eq. 27, and bulk, Eq. 38
        e = 0.0 if p.Ll is None else p.ratio * p.Ll / L
        slope = self.gs_val @ S[self.gs_col] + self.gs_s * Ss
        F[self.i_s] = SL - Ss - e * slope
        J += [np.ones(3), np.full(3, -1 - e * self.gs_s), np.tile(-e * self.gs_val, 3), e * slope]
        F[self.i_b] = np.array(p.Sb) - SL
        bb, bs, bw, bl = -np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3)
        if p.Ll is not None:
            VL = p.VR - p.AL * (L + p.Ll)
            kl = np.array(p.D[:2]) / (p.ratio * p.Ll) - a * L
            gap = SL[:2] - Ss[:2]
            q = (p.Q * (np.array(p.Sb[:2]) - SL[:2]) - p.AL * kl * gap) / VL
            F[self.i_b[:2]] = q
            bb[:2], bs[:2], bw[:2] = -(p.Q + p.AL * kl) / VL, p.AL * kl / VL, p.AL * L * gap / VL
            bl[:2] = p.AL * L * (a + da) * gap / VL + q * p.AL * L / VL
        J += [bb, bs, bw, bl]
        F[self.i_l] = a
        J += [np.ones(1), np.array([da])]
        return F, J

    def system(self, u, lead, past, mass):
        """Residual ``mass (lead u + past) - F(u)`` and its sparse Jacobian for `newton`."""
        F, J = self.rhs(u)
        data = np.bincount(self._where, weights=-np.concatenate(J + [-lead * mass]), minlength=len(self._indices))
        jac = csc_array((data, self._indices, self._indptr), shape=(self.N, self.N))
        if self._extra is not None:
            jac = jac + self.layout.place(self._div3() @ self._extra, "f", "f")
        return mass * (lead * u + past) - F, jac

    def _div3(self):
        if not hasattr(self, "_d3"):
            self._d3 = construct_div((self.n, 3), self.zf, nu=0)
        return self._d3

    def solve(self, u, lead, past, mass, tol=1e-7):
        """One checked Newton solve."""
        sol = newton(self.system, u, args=(lead, past, mass), tol=tol, maxfev=40)
        if not sol.success:
            raise RuntimeError("newton: " + sol.message)
        return sol.x

    def steady(self, u):
        """Steady state (``u_L = 0``) from a nearby state.

        Raises `RuntimeError` on a negative fraction, and when a species that is present in the first cell at
        the support does not grow near the mean rate there (Eq. 33; `support_misfit` above ``EQ33_MAX``). Newton can end on such a film, because on a grid
        the balance of the first cell also closes with a steep fraction profile.
        """
        with np.errstate(over="ignore", invalid="ignore"):             # exp(ln L) of a trial step that newton rejects
            u = self.solve(u, 0.0, 0.0, np.zeros(self.N), tol=1e-9)
        if u[self.i_f].min() <= 0:
            raise RuntimeError("steady film with a negative fraction")
        misfit = self.support_misfit(u)
        if misfit > EQ33_MAX:
            raise RuntimeError("steady film rejected: in the first cell at the support the net growth rate of a species present "
                               f"differs from the mean rate by {misfit:.2f} times the mean rate")
        return u

    def support_misfit(self, u, present=1e-6):
        """Eq. 33 in the first cell: largest ``|mu_oi - mean| / |mean|`` over the growing species with ``f_i > present``."""
        g, f = self.growth(u), u[self.i_f][0]
        rates, mean = (g["G1"][0] - self.p.k[0], g["G2"][0] - self.p.k[1]), g["mob"][0]
        return float(max((abs(m - mean) / abs(mean) for m, f_ in zip(rates, f) if f_ > present), default=0.0))

    # ---------------------------------------------------------------- output
    def look(self, u):
        """Scalars of one state: thickness (m), uptake fluxes, surface and support values."""
        p, f, S, L = self.p, u[self.i_f], u[self.i_S], np.exp(u[self.i_l])
        slope = self.gs_val @ S[self.gs_col] + self.gs_s * u[self.i_s]
        a = self.rate(u)
        J = np.array(p.D) * slope / L
        return dict(L=L, uL=a * L, J=J, Jm=J + a * L * u[self.i_s], w1=u[self.i_w[-1]], S0=(self.at_support @ S).ravel(),
                    SL=u[self.i_b].copy(), f0=self.mean[[0], :] @ f, f1=self.mean[[-1], :] @ f, sumf=np.abs(f.sum(1) - 1).max(), fmin=f.min())

    def table(self, u):
        """The eleven rows of Table VI at ``zeta = k/7``: um, -, g COD/(m2 d), g/m3, g/(m2 d) with the paper's sign."""
        p, step = self.p, self.n // 7
        if self.n % 7:
            raise ValueError("n must be a multiple of 7")
        f, S, L = u[self.i_f], u[self.i_S], np.exp(u[self.i_l])
        ff, Sf = self.mean @ f, self.mean @ S
        Sf[0], Sf[-1] = (self.at_support @ S).ravel(), u[self.i_s]
        Jf = -np.array(p.D) / L * (self.grad @ S + self.grad_s.toarray() * u[self.i_s])
        ru = p.rho * L * np.concatenate([[0.0], u[self.i_w]])
        T = [self.zf * L * 1e6, *ff.T, ru]
        for i in range(3):
            T += [Sf[:, i], Jf[:, i]]
        return np.array(T)[:, ::step]

    def profile(self, u):
        """``zeta`` with both ends, fractions, substrates and net rates ``mu_o`` there."""
        f, S = u[self.i_f], u[self.i_S]
        z = np.concatenate([[0], self.zc, [1]])
        f = np.vstack([self.mean[[0], :] @ f, f, self.mean[[-1], :] @ f])
        S = np.vstack([(self.at_support @ S).ravel(), S, u[self.i_s]])
        h1, h2 = monod(self.p, S[:, 0], S[:, 1])
        M = S[:, 2] / (self.p.Ko + S[:, 2])
        return dict(z=z, f=f, S=S, mo1=(h1 - self.p.b[0]) * M - self.p.k[0], mo2=(h2 - self.p.b[1]) * M - self.p.k[1],
                    grow2=h2 * M)


class History:
    """Step values of a march, with interpolants through them."""

    def __init__(self):
        self.t, self.rows, self.solves = [], [], 0

    def add(self, t, row):
        """Store one step; a restart time replaces the step that ended there."""
        if self.t and t <= self.t[-1]:
            self.t.pop(), self.rows.pop()
        self.t.append(t), self.rows.append(row)

    def get(self, name):
        """Array of one quantity over the steps."""
        return np.array([r[name] for r in self.rows])

    def thickness(self):
        """``L(t)`` in m from cubic Hermite pieces in ``ln L`` with the computed slope ``u_L/L``."""
        L = self.get("L")
        s = CubicHermiteSpline(self.t, np.log(L), self.get("uL") / L)
        return lambda t: np.exp(s(t))

    def spline(self, name, part=None, start=0.0):
        """Cubic spline in time through the steps from ``start`` on."""
        t = np.array(self.t)
        y = self.get(name)
        y = y if part is None else y[:, part]
        return CubicSpline(t[t >= start], y[t >= start])


def steps(t0, t1, dt, ramp=10):
    """Step sizes from ``t0`` to ``t1``: a doubling ramp that fills the first step, then equal steps."""
    m = max(int(np.ceil((t1 - t0) / dt - 1e-9)), 1)
    h = (t1 - t0) / m
    first = h * 2.0**-ramp
    return np.concatenate([[first], first * 2.0**np.arange(ramp), np.full(m - 1, h)])


def march(film, u, t0, hs, hist, order=2):
    """BDF2 with variable steps and an implicit Euler start; ``order=1`` keeps implicit Euler."""
    mass = film.mass()
    hist.add(t0, film.look(u)) if not hist.t else None
    old, h_old, t = None, None, t0
    for h in hs:
        if old is None:
            lead, past, guess = 1 / h, -u / h, u
        else:
            r = h / h_old
            guess = u + r * (u - old)
            if order == 2:
                lead = (1 + 2 * r) / (1 + r) / h
                past = (-(1 + r) * u + r**2 / (1 + r) * old) / h
            else:
                lead, past = 1 / h, -u / h
        new = film.solve(guess, lead, past, mass)
        old, u, h_old, t = u, new, h, t + h
        hist.add(t, film.look(u))
        hist.solves += 1
    return u


# ---------------------------------------------------------------------------------- the cases
def copy_history(h):
    """A history that continues from ``h``."""
    q = History()
    q.t, q.rows, q.solves = list(h.t), list(h.rows), h.solves
    return q


def grow(p, t_end, n=112, dt=0.02, scheme="central", order=2, x_f=None):
    """Growth from Table V to ``t_end`` in one march; returns film, state and history."""
    film, h = Film(p, n, scheme, x_f), History()
    u = march(film, film.initial(), 0.0, steps(0.0, t_end, dt), h, order)
    return film, u, h


def table_states(p, n=112, dt=0.02, scheme="central", slough=True):
    """States of cases 1 and 4 at 6 d (Table VI), with the march stopped at every change of sigma."""
    q = dt / 0.02
    film, u, h = grow(p, T_SLOUGH, n, dt, scheme)
    h1, h4 = copy_history(h), copy_history(h)
    out = {"film": film, 1: march(film, u, T_SLOUGH, steps(T_SLOUGH, T_TABLE, 0.004 * q, 4), h1), "h1": h1}
    if slough:
        pulse = Film(replace(p, sig=CASE4.sig), n, scheme)
        v = march(pulse, u, T_SLOUGH, steps(T_SLOUGH, T_END_SLOUGH, 5e-5 * q, 4), h4)
        out[4], out["h4"] = march(film, v, T_END_SLOUGH, steps(T_END_SLOUGH, T_TABLE, 0.001 * q, 6), h4), h4
    return out


def remove_organics(p, u, h, n=112, dt=0.02, to=10.0):
    """Case 2: bulk organics ``p.Sb[0]`` from 6 d on; returns film, state, history and the look at 6.01 d."""
    q, film, h = dt / 0.02, Film(p, n), copy_history(h)
    u = march(film, u, T_TABLE, steps(T_TABLE, 6.01, 0.002 * q, 8), h)
    early = film.look(u)
    if to > 6.01:
        u = march(film, u, 6.01, steps(6.01, 6.1, 0.002 * q, 4), h)
        u = march(film, u, 6.1, steps(6.1, to, dt, 5), h)
    return film, u, h, early


def relax(p, u, n=112, t0=10.0, t1=3000.0, cap=50.0):
    """Implicit Euler with van Leer fluxes from ``t0`` to ``t1``, steps growing by 1.3 up to ``cap``.

    The state at ``t1`` is a point of the march, not a steady film: `Film.steady` solves for that and checks it.
    Returns the film, the state at ``t1``, the look at 1000 d, the largest departure of sum f from 1 and
    ``(L, t)`` at the largest thickness of the steps.
    """
    film = Film(p, n, "vanleer")
    mass, t, h, at, worst, peak = film.mass(), t0, 0.02, None, 0.0, (0.0, t0)
    while t < t1 - 1e-9:
        stop = 1000.0 if t < 1000.0 - 1e-9 else t1
        s = min(h, cap, stop - t)
        u = film.solve(u, 1 / s, -u / s, mass)
        t, h = t + s, 1.3 * h
        worst = max(worst, np.abs(u[film.i_f].sum(1) - 1).max())
        peak = max(peak, (float(np.exp(u[film.i_l])), t))
        if abs(t - 1000.0) < 1e-9:
            at = film.look(u)
    return film, u, at, worst, peak


def settle(p, u, n=112, t0=10.0, t1=100.0, dt=0.02, growth=1.1, cap=0.5):
    """BDF2 with van Leer fluxes from ``t0`` to ``t1``, steps growing by ``growth`` up to ``cap``; returns the history."""
    hs = [dt]
    while np.sum(hs) < t1 - t0:
        hs.append(min(growth * hs[-1], cap))
    h = History()
    march(Film(p, n, "vanleer"), u, t0, np.array(hs) * (t1 - t0) / np.sum(hs), h)
    return h


def support_history(p, h, times):
    """Inerts and organics at the support at ``times``, and how far the organics are below their closed form (Eq. 33)."""
    f3, S = CubicSpline(h.t, h.get("f0")[:, 0, 2])(times), CubicSpline(h.t, h.get("S0"))(times)
    return dict(inerts=f3, S1=S[:, 0], S1_low=1 - S[:, 0] / support_S1(p, S[:, 1]))


def support_rates(film, u):
    """Net growth rates of the two species and the mean rate (Eq. 7) at the support, 1/d."""
    q, p = film.profile(u), film.p
    m, f = (float(q["mo1"][0]), float(q["mo2"][0])), q["f"][0]
    return *m, float((m[0] + p.k[0]) * f[0] + (m[1] + p.k[1]) * f[1])


def _long_steps(t0, t1, dt, growth, cap):
    """Steps from ``t0`` to ``t1`` that grow with time up to ``cap``."""
    t, hs = t0, [dt]
    while t + hs[-1] < t1:
        t += hs[-1]
        hs.append(min(1.2 * hs[-1], growth * t, cap))
    return np.array(hs) * (t1 - t0) / np.sum(hs)


def _crowded(n, power):
    """Faces crowded towards the surface, ``1 - zeta = (1 - s)^power``."""
    return 1 - (1 - np.linspace(0, 1, n + 1))**power


def late_growth(p, t_end=150.0, n=168, dt=0.04, growth=0.015, cap=0.25, power=1.5):
    """Growth without detachment far beyond 10 d; steps grow with time up to ``cap``.

    The faces crowd towards the surface because the active layer keeps its thickness while the film grows.
    The fractions use van Leer fluxes (see `march_stops` for linear face values).
    """
    film, u, h = grow(p, 10.0, n, dt, "vanleer", x_f=_crowded(n, power))
    march(film, u, 10.0, _long_steps(10.0, t_end, dt, growth, cap), h)
    return h


def late_without_autotrophs(p, t_switch=20.0, t_end=75.0, n=168, dt=0.04, growth=0.015, cap=0.25, power=1.5):
    """`late_growth` with all autotrophs turned into inerts at ``t_switch``; history from there on."""
    film, u, _ = grow(p, t_switch, n, dt, "vanleer", x_f=_crowded(n, power))
    u = u.copy()
    u[film.i_f[:, 2]] += u[film.i_f[:, 1]]
    u[film.i_f[:, 1]] = 0.0
    h = History()
    march(film, u, t_switch, _long_steps(t_switch, t_end, dt, growth, cap), h)
    return h


def march_stops(p, scheme="central", t_end=150.0, n=56, dt=0.04, growth=0.015, cap=0.25, power=1.5):
    """Time (d) that the long march reaches: ``t_end``, or less when newton stops."""
    film, u, h = grow(p, 10.0, n, dt, scheme, x_f=_crowded(n, power))
    with warnings.catch_warnings(), np.errstate(all="ignore"):     # trial steps that newton then gives up on
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            march(film, u, 10.0, _long_steps(10.0, t_end, dt, growth, cap), h)
        except RuntimeError:
            pass
    return float(h.t[-1])


# ---------------------------------------------------------------------------------- measures
def one_root(f, lo, hi, n_scan=64):
    """The single root of ``f`` on ``[lo, hi]``; raises when the scan finds none or more than one."""
    r = find_roots(f, lo, hi, n_scan=n_scan)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} roots on [{lo}, {hi}] instead of 1")
    return r[0]


def maximum(z, y, lo, hi, n_scan=400):
    """Interior maximum of the cubic spline through ``(z, y)``: place and value, one zero of the slope."""
    s = CubicSpline(z, y)
    at = one_root(s.derivative(), lo, hi, n_scan)
    if s(at) <= max(s(lo), s(hi)):
        raise RuntimeError("the turning point is not a maximum")
    return at, float(s(at)), s


def autotroph_layer(film, u):
    """Depths (m) of the maximum of the autotroph turnover ``mu_o2 f2`` and of gross growth, and the 90 % band."""
    q, L = film.profile(u), np.exp(u[film.i_l])
    z, y = q["z"], q["mo2"] * q["f"][:, 1]
    at, top, s = maximum(z, y, 0.1, 0.95)
    band = find_roots(lambda x: s(x) - 0.9 * top, 0.02, 0.98, n_scan=400)["roots"]
    if len(band) != 2:
        raise RuntimeError("the 90 % band has not two ends")
    gross, _, _ = maximum(z, q["grow2"] * q["f"][:, 1], 0.1, 0.95)
    return dict(depth=(1 - at) * L, at350=float(s(1 - 350e-6 / L)) / top, lo=(1 - band[1]) * L, hi=(1 - band[0]) * L,
                gross=(1 - gross) * L, top=top)


def exponential_phase(p, h):
    """Relative rate of thickening over the rate of a film without gradients: at 3 d, and times of 95, 90, 80 %."""
    s = CubicSpline(h.t, h.get("uL") / h.get("L"))

    def share(t):
        return float(s(t)) / uniform_film(p, t)[2]
    t, uL = np.array(h.t), h.get("uL")
    falls = np.flatnonzero((np.diff(uL) < 0) & (t[:-1] > 0.5))          # first time the thickening rate falls
    return dict(at3=share(3.0), rate3=float(s(3.0)), share=share, uL3=float(h.spline("uL")(3.0)),
                t_rise=float(t[falls[0]] if len(falls) else t[-1]),
                uL_lo=float(uL[(t >= 3.25) & (t <= 5.0)].min()), uL_hi=float(uL[(t >= 3.25) & (t <= 5.0)].max()),
                **{f"t{q}": one_root(lambda t: share(t) - q / 100, 0.5, 6.0) for q in (95, 90, 80)})


def units(T, printed):
    """Largest deviation from Table VI in units of its last printed digit (0.001), the depth row left out."""
    return float(np.abs(T - printed)[1:].max() * 1e3)


def row_scaled(T, printed):
    """Largest deviation of every row over the largest printed entry of that row."""
    return np.abs(T - printed).max(1) / np.abs(printed).max(1)


def cod_residuals(printed, alpha=CASE1.alpha):
    """``alpha1 J1 + alpha2 J2 - J3 + rho u`` of the printed columns (paper's sign of J)."""
    return alpha[0] * printed[6] + alpha[1] * printed[8] - printed[10] + printed[4]


# ---------------------------------------------------------------------------------- 15-node readings of the program
def fd_weights(x, x0, m):
    """Weights of the ``m``-th derivative at ``x0`` on the nodes ``x``."""
    q = np.arange(len(x))
    return np.linalg.solve((x - x0)[None, :]**q[:, None], np.where(q == m, float(max(m, 1)), 0.0))


class FifteenNodes:
    """Method of lines on the 15 nodes of the listing (p. 326) with one reading of its difference formula.

    Parameters
    ----------
    width : {3, 5}
        Points per formula.
    second : {'even', 'slope4', 'slope5', 'direct', 'twice'}
        Second derivative of S: own formula with an even reflection at the support, with the support node from
        the zero slope and 4 or 5 nodes, own formula at every node, or the first-derivative formula twice.
    support : {'slope', 'value'}
        Zero slope written in the slope array, or solved for the support value.
    spline : str
        End condition of the cubic spline that integrates the mean growth rate.
    """

    def __init__(self, width, second, support, spline="not-a-knot", p=CASE1, n=15):
        self.p, self.n, self.second, self.support = p, n, second, support
        self.z = z = np.linspace(0, 1, n)
        lo = np.clip(np.arange(n) - width // 2, 0, n - width)
        self.D1, self.D2 = np.zeros((n, n)), np.zeros((n, n))
        for i, a in enumerate(lo):
            s = slice(a, a + width)
            self.D1[i, s], self.D2[i, s] = fd_weights(z[s], z[i], 1), fd_weights(z[s], z[i], 2)
        self.integral = CubicSpline(z, np.eye(n), bc_type=spline).antiderivative()(z)
        self.slope = self.D1.copy()
        if support == "slope":
            self.slope[0] = 0
        self.curve = self.D2.copy()
        if second == "twice":
            self.curve = self.D1 @ self.slope
        elif second == "even":
            x = np.arange(-2, 5) * z[1]
            fold = np.zeros((7, n))
            fold[np.arange(7), np.abs(np.arange(-2, 5))] = 1
            for i in (0, 1):
                self.curve[i] = fd_weights(x[i:i + 5], z[i], 2) @ fold[i:i + 5]
                self.slope[i] = fd_weights(x[i:i + 5], z[i], 1) @ fold[i:i + 5]
        elif second in ("slope4", "slope5"):
            m = int(second[-1])
            q, x = np.arange(m + 1), z[:m]
            A = np.column_stack([x[None, :]**q[:, None], np.where(q == 1, 1.0, 0.0)])
            self.curve[0] = 0
            self.curve[0, :m] = np.linalg.solve(A, np.where(q == 2, 2.0, 0.0))[:m]

    def unpack(self, y):
        """Fractions, substrates with their boundary values, thickness."""
        n, S = self.n, y[2 * self.n:-1].reshape(3, self.n).copy()
        S[:, -1] = self.p.Sb
        if self.support == "value":
            S[:, 0] = -(S[:, 1:] @ self.D1[0, 1:]) / self.D1[0, 0]
        return y[:n], y[n:2 * n], S, np.exp(y[-1])

    def rates(self, f1, f2, S):
        """Specific rates and the scaled biomass velocity."""
        p, M = self.p, S[2] / (self.p.Ko + S[2])
        h1, h2 = monod(p, S[0], S[1])
        g1, g2 = (h1 - p.b[0]) * M, (h2 - p.b[1]) * M
        mob = g1 * f1 + g2 * f2
        return h1 * M, h2 * M, M, g1, g2, mob, self.integral @ mob

    def rhs(self, t, y, sig=0.0):
        """Time derivatives, Eqs. 22 to 24."""
        p = self.p
        f1, f2, S, L = self.unpack(y)
        H1, H2, M, g1, g2, mob, w = self.rates(f1, f2, S)
        a = w[-1] + sig / L
        v = w - self.z * a
        r1, r2 = -p.rho / p.Y[0] * H1 * f1, -p.rho / p.Y[1] * H2 * f2
        r3 = ((p.alpha[0] - p.Y[0]) * r1 - p.b[0] * p.rho * M * f1
              + (p.alpha[1] - p.Y[1]) * r2 - p.b[1] * p.rho * M * f2)
        dS = np.array([r1, r2, r3]) + np.array(p.D)[:, None] / L**2 * (S @ self.curve.T) + a * self.z * (S @ self.slope.T)
        dS[:, -1] = 0
        if self.support == "value":
            dS[:, 0] = 0
        return np.concatenate([(g1 - p.k[0] - mob) * f1 - v * (self.D1 @ f1),
                               (g2 - p.k[1] - mob) * f2 - v * (self.D1 @ f2), dS.ravel(), [a]])

    def table(self, slough=False):
        """Table VI from this reading, every second node."""
        p, n = self.p, self.n
        y = np.concatenate([np.full(n, p.f0[0]), np.full(n, p.f0[1]), np.repeat(p.Sb, n), [np.log(p.L0)]])
        parts = ((0, T_SLOUGH, 0.0), (T_SLOUGH, T_END_SLOUGH, CASE4.sig), (T_END_SLOUGH, T_TABLE, 0.0))
        for t0, t1, sig in parts if slough else ((0, T_TABLE, 0.0),):
            sol = solve_ivp(self.rhs, (t0, t1), y, method="Radau", rtol=1e-7, atol=1e-8, args=(sig,))
            if sol.status != 0:
                raise RuntimeError(sol.message)
            y = sol.y[:, -1]
        f1, f2, S, L = self.unpack(y)
        _, _, _, _, g2, _, w = self.rates(f1, f2, S)
        self.peak_um = float((1 - self.z[np.argmax((g2 - p.k[1]) * f2)]) * L * 1e6)
        J = -np.array(p.D)[:, None] / L * (S @ self.slope.T)
        return np.array([self.z * L * 1e6, f1, f2, 1 - f1 - f2, p.rho * L * w, S[0], J[0], S[1], J[1], S[2], J[2]])[:, ::2]


READINGS = {   # name: arguments of FifteenNodes
    "fd15_5pt_even_slope": (5, "even", "slope"),
    "fd15_5pt_slope4_slope": (5, "slope4", "slope"),
    "fd15_5pt_slope5_slope": (5, "slope5", "slope"),
    "fd15_5pt_direct_value": (5, "direct", "value"),
    "fd15_5pt_twice_slope": (5, "twice", "slope"),
    "fd15_5pt_twice_value": (5, "twice", "value"),
    "fd15_5pt_slope5_slope_natural": (5, "slope5", "slope", "natural"),
    "fd15_3pt_twice_value": (3, "twice", "value"),
    "fd15_3pt_direct_value": (3, "direct", "value"),
}


# ---------------------------------------------------------------------------------- studies
def table_vi(frame):
    """Printed blocks of Table VI as ``{case: (11, 8) array}``."""
    cols = [f"z{k}" for k in range(8)]
    return {c: frame[frame.case == c][cols].to_numpy(float) for c in (1, 4)}


def study_table(p, printed, n=112, dt=0.02, scheme="central", slough=True):
    """Cases 1 and 4 at 6 d against Table VI."""
    r = table_states(p, n, dt, scheme, slough)
    for c in (1, 4) if slough else (1,):
        T = r["film"].table(r[c])
        r[f"T{c}"], r[f"look{c}"] = T, r["film"].look(r[c])
        r[f"units{c}"], r[f"scaled{c}"] = units(T, printed[c]), row_scaled(T, printed[c])
    return r


def study_shear(p, n=112, dt=0.02, scheme="central", order=2):
    """Case 3 to 10 d."""
    film, u, h = grow(p, 10.0, n, dt, scheme, order)
    return dict(film=film, u=u, h=h, look=film.look(u), L8=float(h.thickness()(8.0)))


def study_steady(p, u, n):
    """Steady sheared film from the state ``u``."""
    film = Film(p, n, "vanleer")
    u = film.steady(u)
    q = film.profile(u)
    return dict(film=film, u=u, look=film.look(u), mo=(q["mo1"][0], q["mo2"][0]), S0=q["S"][0], f0=q["f"][0], f1=q["f"][-1])


def steady_from(p, starts=(100.0, 300.0, 1000.0, 3000.0), n=112):
    """`Film.steady` from the state of `relax` at each of ``starts`` (d): the misfit of that state, and the misfit and
    support fractions of the steady film, or the message of the error."""
    u10, out = study_shear(p, n)["u"], {}
    for t1 in starts:
        film, u = relax(p, u10, n, t1=t1)[:2]
        out[t1] = dict(start=film.support_misfit(u), f_start=film.look(u)["f0"][0])
        try:
            v = film.steady(u)
            out[t1].update(misfit=film.support_misfit(v), f=film.look(v)["f0"][0])
        except (RuntimeError, np.linalg.LinAlgError) as err:          # newton raises a LinAlgError when it breaks down
            out[t1]["error"] = str(err)
    return out


def misplaced(film, a, b):
    """Half the sum of the absolute differences of the fractions: depth mean, and at the surface."""
    df = np.abs(a[film.i_f] - b[film.i_f])
    end = np.abs(film.mean[[-1], :] @ (a[film.i_f] - b[film.i_f]))
    return 0.5 * float(film.dz @ df.sum(1)), 0.5 * float(end.sum())


def study_reactor(p, n=112, dt=0.02, t_end=10.0):
    """Case 5: history and the organics flux as a share of the feed ``Q S_I1 / A_L``."""
    film, u, h = grow(p, t_end, n, dt)
    feed = p.Q * p.Sb[0] / p.AL
    r = dict(film=film, u=u, h=h, look=film.look(u), share=float(h.spline("Jm", 0)(5.5)) / feed)
    if t_end > 6:
        r["share_max"] = maximum(np.array(h.t), h.get("Jm")[:, 0], 4.0, 7.0)[1] / feed
    return r


def fig6_deviation(frame, case, thickness):
    """Model minus digitised thickness of Fig. 6 in mm."""
    q = frame[frame.case == case]
    return np.array([thickness(t) * 1e3 for t in q.t_d]) - q.L_mm.to_numpy()


def gap_to_check(T, check, case):
    """Largest absolute gap between a table and the collocation rows of the check values, the depth row left out."""
    names = "L f1 f2 f3 rhou S1 J1 S2 J2 S3 J3".split()
    return max(abs(T[i, k] - check[q]) for i, nm in enumerate(names) for k in range(8)
               if (q := f"case{case}_{nm}_z{k}") in check)


def baseline(printed, fig6):
    """All solves of the page at the settings of the results, with the wall time of each part."""
    R, cost = {}, {}

    def run(name, f, *a, **k):
        s = time.perf_counter()
        R[name] = f(*a, **k)
        cost[name] = time.perf_counter() - s
        return R[name]
    n = 112
    T = run("table", study_table, CASE1, printed)
    film = T["film"]

    def onwards(c, t0=T_TABLE):
        h = copy_history(T[f"h{c}"])
        u = march(film, T[c], t0, steps(t0, 10.0, 0.02, 8), h)
        return dict(u=u, h=h, look=film.look(u))
    run("case1", onwards, 1), run("case4", onwards, 4)

    def case2():
        f, u, h, early = remove_organics(CASE2, T[1], T["h1"])
        return dict(film=f, u=u, h=h, early=early, look=f.look(u))
    run("case2", case2)
    s3 = run("case3", study_shear, CASE3)

    def steady():
        f, u, at, worst, peak = relax(CASE3, s3["u"], n)
        return dict(study_steady(CASE3, u, n), at1000=at, worst=worst, peak=peak)
    run("steady", steady)
    run("settle", settle, CASE3, s3["u"], n)
    run("case5", study_reactor, CASE5)
    run("wave", terminal_wave, CASE1)
    run("late", late_growth, CASE1, n=336)
    run("late_coarse", late_growth, CASE1, n=168)
    run("removed", late_without_autotrophs, CASE1)
    run("central_stop", march_stops, CASE1)
    run("ammonium_dt", study_shear, CASE3, n, 0.01)
    run("ammonium_grid", study_shear, CASE3, 2 * n)
    run("quasi", lambda: {q: float(film_L(replace(CASE1, speed=q))) for q in (100.0, 0.01)})
    fifteen = {k: FifteenNodes(*a) for k, a in READINGS.items()}
    run("nodes", lambda: {k: q.table() for k, q in fifteen.items()})
    R["node_peaks"] = {k: q.peak_um for k, q in fifteen.items()}
    run("nodes4", lambda: {k: FifteenNodes(*READINGS[k]).table(True) for k in NODES4})
    h1 = {c: R[f"case{c}"]["h"].thickness() for c in range(1, 6)}
    R["fig6"] = {c: fig6_deviation(fig6, c, h1[c]) for c in h1}
    R["layer"] = autotroph_layer(film, T[1])
    R["phase"] = exponential_phase(CASE1, R["case1"]["h"])
    return R, cost


NODES4 = ("fd15_5pt_even_slope", "fd15_5pt_twice_slope", "fd15_5pt_twice_value", "fd15_3pt_direct_value")


def grow_with_history(p, t_end, n, dt):
    """State and history of `grow`."""
    return grow(p, t_end, n, dt)[1:]


def film_L(p, n=112, dt=0.02):
    """Thickness (m) at 6 d of a film without detachment."""
    film, u, _ = grow(p, T_TABLE, n, dt)
    return np.exp(u[film.i_l])


def defects(printed, fig6, u_steady, n=56, dt=0.04):
    """Runs with one changed constant for the check table and the break table .

    The Table VI blocks and the steady films use the 112 cells of the results, the other runs ``n`` and ``dt``.
    """
    D = {}
    for name, p in (("D_water", replace(CASE1, D=tuple(d / 0.8 for d in CASE1.D))), ("Ko_02", replace(CASE1, Ko=0.2)),
                    ("k1_009", replace(CASE1, k=(0.09, 0.1))), ("Y1_042", replace(CASE1, Y=(0.42, 0.22)))):
        D[name] = study_table(p, printed)
    p = replace(CASE1, b=(0.0, 0.05))
    film, u, h = grow(p, 10.0, n, dt)
    D["b1_0"] = dict(film=film, h=h, uL=film.look(u)["uL"], U=terminal_wave(p)["U"])
    film, u, h = grow(replace(CASE1, inerts=False), 6.0, n, dt)
    D["no_inerts"] = film.look(u)
    film, u, h = grow(replace(CASE3, f0=(1.0, 0.0, 0.0)), 10.0, n, dt)
    D["no_autotrophs"] = film.look(u)
    D["kept"] = remove_organics(CASE1, *grow_with_history(CASE1, 6.0, n, dt), n, dt, to=6.01)[3]
    p = replace(CASE1, D=tuple(10 * d for d in CASE1.D))
    film, u, h = grow(p, 6.0, n, dt)
    D["D_x10"] = exponential_phase(p, h)
    p = replace(CASE1, Sb=(3.0, 13.0, 5.0))
    film, u, _ = grow(p, 6.0, n, dt)
    D["O2_5"] = autotroph_layer(film, u)
    D["Q_1"] = study_reactor(replace(CASE5, Q=1.0), n, dt, 6.0)
    D["no_film"] = study_reactor(replace(CASE5, Ll=1e-7), n, dt, 6.0)
    D["lam_700"] = study_shear(replace(CASE3, lam=700.0), n, dt)
    u = u_steady
    for lam in (800.0, 850.0, 900.0):                                  # continuation in lambda
        D[f"lam_{lam:.0f}"] = q = study_steady(replace(CASE3, lam=lam), u, 112)
        u = q["u"]
    q = FifteenNodes(*READINGS["fd15_5pt_even_slope"], p=replace(CASE1, Sb=(3.0, 13.0, 5.0)))
    q.table()
    D["nodes_O2_5"] = q.peak_um
    D["lam_700_peak"] = relax(replace(CASE3, lam=700.0), D["lam_700"]["u"], n, t1=30.0)[4]
    p = replace(CASE3, k=(0.05, 0.05))
    D["k_005"] = q = study_shear(p, n, dt)
    D["k_005_settle"] = settle(p, q["u"], n)
    D["steady_try"] = {lam: steady_from(replace(CASE3, lam=lam)) for lam in (1500.0, 1300.0)}
    D["Ll_100"] = study_reactor(replace(CASE5, Ll=1e-4), n, dt)
    D["late_even"] = late_growth(CASE1, n=56, power=1.0)
    D["central_vanleer"] = march_stops(CASE1, "vanleer", t_end=120.0)
    D["negative_seed"] = grow(replace(CASE1, f0=(0.651, -0.001, 0.35)), 1.0, n, dt)[2]
    D["ammonium_euler"] = [study_shear(CASE3, 112, d_, order=1)["look"]["J"][1] for d_ in (0.02, 0.01)]
    D["ammonium_upwind"] = [study_shear(CASE3, m_, scheme="upwind")["look"]["J"][1] for m_ in (112, 224)]
    film, u, h = grow(replace(CASE1, L0=1e-5), 10.0, n, dt)
    D["L0_10um"] = fig6_deviation(fig6, 1, h.thickness())
    return D


def space_ladder(printed, check, scheme="central", ns=(28, 56, 112)):
    """Case 1 at 6 d on three grids: largest Table VI gap to the check values, and the three uptake fluxes."""
    gaps, J = [], []
    for n in ns:
        r = study_table(CASE1, printed, n, scheme=scheme, slough=False)
        gaps.append(gap_to_check(r["T1"], check, 1))
        J.append(r["look1"]["J"])
    return dict(ns=ns, gaps=np.array(gaps), orders=np.log2(np.array(gaps[:-1]) / gaps[1:]), J=np.array(J))


def time_ladder(order=2, counts=(75, 150, 300, 600), n=56):
    """Ammonium and oxygen flux of case 1 at 6 d for four step sizes (`observed_orders`)."""
    def flux(m):
        film, u, _ = grow(CASE1, T_TABLE, n, T_TABLE / m, order=order)
        return film.look(u)["J"][1:]
    return observed_orders(flux, counts)


def printed_turnover(p, printed):
    """Autotroph turnover ``mu_o2 f2`` (1/d) from the printed S and f of Table VI, at its eight positions."""
    M = printed[9] / (p.Ko + printed[9])
    return ((monod(p, printed[5], printed[7])[1] - p.b[1]) * M - p.k[1]) * printed[2]


def check_rows(R, D, printed):
    """The page's value for every name of ``data/check_values.csv`` (units as in the row names, um, g, m2, d)."""
    um, T, c1, c2, c3, c4, c5, ss = 1e6, R["table"], R["case1"], R["case2"], R["case3"], R["case4"], R["case5"], R["steady"]
    C = {}
    for c in (1, 4):
        C[f"tab_cod_max_residual_case{c}"] = np.abs(cod_residuals(printed[c])).max()
    al = CASE1.alpha

    def net(J):
        return al[0] * J[0] + al[1] * J[1] - J[2]
    half = 0.005 * (al[0] + al[1] + 1)
    g, lam = net(PRINTED_STEADY), CASE3.lam * CASE1.rho
    C["tab_cod_rounding_allowance"] = 5e-4 * (al[0] + al[1] + 2)
    C.update(tab_ss_net_growth_gCOD=g, tab_ss_L_um_lo=um * np.sqrt((g - half) / lam), tab_ss_L_um_mid=um * np.sqrt(g / lam),
             tab_ss_L_um_hi=um * np.sqrt((g + half) / lam), tab_10d_net_growth_gCOD=net(PRINTED_10D),
             break_cod_alpha2_435=np.abs(cod_residuals(printed[1], (1.0, 4.35))).max())
    m1, m2 = surface_rates(CASE1)
    fs = uniform_film(CASE1, 6.0)[0]
    C.update(cf_mu_o1_surface=m1, cf_mu_o2_surface=m2, cf_surface_f1_limit=m1 / (m1 + CASE1.k[0]),
             cf_uniform_L_1d_um=um * uniform_film(CASE1, 1.0)[1], cf_uniform_L_3d_um=um * uniform_film(CASE1, 3.0)[1],
             cf_uniform_rate_0d=uniform_film(CASE1, 0.0)[2], cf_uniform_rate_3d=uniform_film(CASE1, 3.0)[2],
             break_surface_f1_no_respiration=uniform_film(replace(CASE1, b=(0.0, 0.05)), 6.0)[0][0])
    for i in range(3):
        C[f"cf_surface_f{i + 1}_6d"] = fs[i]
    names = "L f1 f2 f3 rhou S1 J1 S2 J2 S3 J3".split()
    for c in (1, 4):
        q = T[f"look{c}"]
        C[f"case{c}_6d_L_um"], C[f"case{c}_6d_rhou_surface"] = um * q["L"], CASE1.rho * q["L"] * q["w1"]
        C[f"case{c}_max_dev_units"], C[f"case{c}_max_row_scaled_dev"] = T[f"units{c}"], T[f"scaled{c}"].max()
        for i in range(3):
            C[f"case{c}_6d_j{i + 1}"] = q["J"][i]
        for i, nm in enumerate(names):
            for k in range(8):
                C[f"case{c}_{nm}_z{k}"] = T[f"T{c}"][i, k]
    y, L6 = R["layer"], T["look1"]["L"]
    pr = T["film"].profile(T[1])
    at = CubicSpline(pr["z"], pr["S"])
    quasi, thick = R["quasi"], R["quasi"][0.01]
    C.update(case1_S3_support=T["look1"]["S0"][2], case1_aut_max_depth_um=um * y["depth"], case1_aut_rate_at_350um_over_max=y["at350"],
             case1_aut_90pct_depth_lo_um=um * y["lo"], case1_aut_90pct_depth_hi_um=um * y["hi"],
             case1_S1_at_200um=at(1 - 200e-6 / L6)[0], case1_S3_at_400um=at(1 - 400e-6 / L6)[2],
             case1_pseudo_steady_L_um=um * quasi[100.0], case1_pseudo_steady_L_gap_um=um * (L6 - quasi[100.0]),
             break_pseudo_steady_capacity_x100_L_um=um * thick)
    for k in ("D_water", "Ko_02", "k1_009"):
        C[f"break_{k}_case1_units"] = D[k]["units1"]
    h, e = c1["h"], R["phase"]
    L, uL, t = h.thickness(), h.spline("uL"), np.array(h.t)
    C.update(case1_L_3d_um=um * L(3.0), case1_L_3d_over_uniform=L(3.0) / uniform_film(CASE1, 3.0)[1], case1_rate_3d_over_uniform=e["at3"],
             case1_t_rate_95pct_of_uniform_d=e["t95"], case1_t_rate_90pct_of_uniform_d=e["t90"], case1_t_rate_80pct_of_uniform_d=e["t80"],
             case1_10d_L_um=um * c1["look"]["L"], case1_10d_uL_um_d=um * c1["look"]["uL"], case1_10d_uL_fall_last_day=uL(9.0) / uL(10.0) - 1,
             case1_uL_max_um_d=um * maximum(t, h.get("uL"), 4.2, 5.9)[1], case1_j3_max=maximum(t, h.get("J")[:, 2], 3.0, 5.9)[1],
             case1_t_S3_support_Ko_d=one_root(lambda x: float(h.spline("S0", 2)(x)) - CASE1.Ko, 3.0, 9.0),
             break_D_x10_rate_3d_over_uniform=D["D_x10"]["at3"], break_O2_5_aut_max_depth_um=um * D["O2_5"]["depth"])
    w = R["wave"]
    C.update(wave_terminal_rate_um_d=um * w["U"], wave_j1=w["J1"], wave_j3=w["J3"], case1_10d_uL_over_terminal=c1["look"]["uL"] / w["U"],
             break_b1_0_10d_uL_over_terminal=D["b1_0"]["uL"] / D["b1_0"]["U"])
    h2 = c2["h"]
    t_min = one_root(h2.spline("uL", start=6.1), 6.1, 9.9)
    R["t_min2"] = t_min
    C.update(case2_t_min_L_d=t_min, case2_min_L_um=um * h2.thickness()(t_min), case2_10d_L_um=um * c2["look"]["L"],
             case2_601d_j3=c2["early"]["J"][2], case2_601d_j2=c2["early"]["J"][1], case2_10d_j3=c2["look"]["J"][2])
    q = c5["look"]
    C.update(case5_55d_fraction_of_feed=c5["share"], case5_max_fraction_of_feed=c5["share_max"],
             case5_55d_S3_support=float(c5["h"].spline("S0", 2)(5.5)), case5_10d_L_um=um * q["L"], case5_10d_SL1=q["SL"][0],
             case5_10d_SL2=q["SL"][1], case5_10d_j3=q["Jm"][2], break_case5_Q1_fraction=D["Q_1"]["share"])
    q, s, full = c3["look"], ss["look"], misplaced(ss["film"], c3["u"], ss["u"])
    C.update(case3_10d_L_um=um * q["L"], case3_10d_uL_um_d=um * q["uL"], case3_10d_f3_support=q["f0"][0, 2], case3_ss_L_um=um * s["L"],
             case3_10d_L_excess=q["L"] / s["L"] - 1, case3_ss_mu_o_support=ss["mo"][0], case3_ss_support_time_d=1 / ss["mo"][0],
             case3_ss_S1_support=ss["S0"][0], cf_support_S1_from_S2=support_S1(CASE3, ss["S0"][1]), case3_ss_S3_support=ss["S0"][2],
             case3_ss_f3_support=ss["f0"][2], case3_ss_f1_surface=ss["f1"][0], case3_ss_f2_surface=ss["f1"][1],
             case3_10d_misplaced_biomass=full[0], break_case3_10d_misplaced_surface_only=full[1],
             case3_1000d_f3_support=ss["at1000"]["f0"][0, 2], case3_1000d_L_um=um * ss["at1000"]["L"],
             break_lam800_ss_L_um=um * D["lam_800"]["look"]["L"], break_lam900_support_time_d=1 / D["lam_900"]["mo"][0],
             break_8d_L_over_ss=c3["L8"] / s["L"] - 1, case4_10d_L_um=um * c4["look"]["L"],
             case4_7d_j3=float(c4["h"].spline("J", 2, start=6.0)(7.0)), break_fig6_L0_10um_max_abs_dev_mm=np.abs(D["L0_10um"]).max())
    for i in range(3):
        C[f"case3_10d_j{i + 1}"], C[f"case3_ss_j{i + 1}"] = q["J"][i], s["J"][i]
        C[f"case3_10d_j{i + 1}_over_ss"], C[f"break_lam700_10d_j{i + 1}"] = q["J"][i] / s["J"][i], D["lam_700"]["look"]["J"][i]
    for c, d in R["fig6"].items():
        C[f"fig6_case{c}_max_abs_dev_mm"], C[f"fig6_case{c}_rms_mm"] = np.abs(d).max(), np.sqrt((d**2).mean())
    for k, X in R["nodes"].items():
        C[f"{k}_J1_surface"], C[f"{k}_max_dev_units"], C[f"{k}_L_um"] = -X[6, -1], units(X, printed[1]), X[0, -1]
    return {k: float(v) for k, v in C.items()}


PRINTED_STEADY, PRINTED_10D = (1.33, 2.33, 11.01), (1.54, 2.14, 10.38)   # g/(m2 d), Fig. 7, p. 322
