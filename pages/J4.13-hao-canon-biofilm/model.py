"""Film of ammonium oxidisers, nitrite oxidisers and anammox organisms after Hao, Heijnen and van Loosdrecht (2002).

Units: g, m, d. ``Case`` holds the constants, ``Film`` the finite-volume film with its bulk liquid (pymrm),
``SteadyFilm`` the steady film by collocation (scipy, no cells). z = 0 is the wall, z = L the film surface.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg.lapack import dgetrf, dgetrs
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import coo_array, csc_array, csr_array, diags_array, eye_array
from scipy.sparse.linalg import splu
from pymrm import (BlockLayout, NewtonBreakdown, construct_convflux_upwind, construct_div,
                   construct_grad, newton)

AN, NH, NO, XI, O2, NH4, NO2, NO3, N2, U = range(10)
FIELDS = 10
LOCAL = (AN, NH, NO, O2, NH4, NO2, NO3)  # the fields that the rates depend on
U_UNIT = 1e-3  # m/d; the displacement velocity is solved in mm/d


@dataclass(frozen=True)
class Case:
    """Constants of Tables AIII, AIV and II and of p. 269; fields marked CHOSEN are not printed."""

    mu_NH: float = 2.05
    K_O2_NH: float = 0.6
    K_NH4_NH: float = 2.4
    b_NH: float = 0.13
    mu_NO: float = 1.45
    K_O2_NO: float = 2.2
    K_NO2_NO: float = 5.5
    b_NO: float = 0.06
    mu_AN: float = 0.072
    K_O2_AN: float = 0.01
    K_NH4_AN: float = 0.07
    K_NO2_AN: float = 0.05
    b_AN: float = 0.003
    eta: float = 0.5
    Y_NH: float = 0.150
    Y_NO: float = 0.041
    Y_AN: float = 0.159
    f_XI: float = 0.1
    i_NBM: float = 0.07
    i_NXI: float = 0.02
    K_NO3: float = 0.5  # CHOSEN
    growth_NO: str = "K_O2_NH"  # oxygen constant in the growth of nitrite oxidisers, as Table AII prints it
    no3_growth_AN: float = 1 / 1.14  # Table AI prints 1/1/14; 1/1.14 closes the nitrogen balance
    L: float = 0.7e-3
    rho: float = 50000.0
    theta: float = 0.75
    D: tuple = (2.2e-4, 1.5e-4, 1.4e-4, 1.4e-4, 2.2e-4)  # O2, NH4, NO2, NO3, N2
    flux_factor: float = None  # factor on D in the film; None is the porosity
    Q: float = 50.0
    V: float = 13.2
    A: float = 3240.0
    NH4_in: float = 80.0
    DO: float = 0.6
    layer: float = 0.0  # liquid layer on the film, m
    bulk: bool = True  # CHOSEN: detached organisms react in the bulk liquid
    start: tuple = (1 / 3, 1 / 3, 1 / 3, 0.0)  # CHOSEN: initial fractions AN, NH, NO, inert

    @property
    def X(self):
        """Organisms and inerts per volume of film, g COD/m3."""
        return (1 - self.theta) * self.rho

    @property
    def D_film(self):
        """Diffusivities per area of film, m2/d."""
        return np.array(self.D) * (self.theta if self.flux_factor is None else self.flux_factor)


PRINTED = Case()
REFIT = Case(growth_NO="K_O2_NO", b_AN=0.0077, b_NO=0.015)  # this page's fit of three constants
FIGURES = {  # Table II and p. 273: what each figure changes
    "2": {}, "4a": dict(K_O2_AN=0.1), "4b": dict(K_O2_AN=0.001), "4c": dict(K_O2_NH=1.6),
    "4d": dict(K_O2_NO=0.1), "4e": dict(K_NO2_NO=0.2), "4f": dict(K_O2_NO=0.1, K_NO2_NO=0.2),
    "7": dict(rho=1e5)}


def stoichiometry(p):
    """Table AI: nine processes (order of Table AII) by AN, NH, NO, XI, O2, NH4, NO2, NO3, N2."""
    S = np.zeros((9, 9))
    lysis = p.i_NBM - p.i_NXI * p.f_XI
    S[0, [O2, NH4, NO2, NH]] = 1 - 3.43 / p.Y_NH, -1 / p.Y_NH - p.i_NBM, 1 / p.Y_NH, 1
    S[3, [O2, NH4, NO2, NO3, NO]] = 1 - 1.14 / p.Y_NO, -p.i_NBM, -1 / p.Y_NO, 1 / p.Y_NO, 1
    S[6, [NH4, NO2, NO3, N2, AN]] = -1 / p.Y_AN - p.i_NBM, -1 / p.Y_AN - 1 / 1.14, p.no3_growth_AN, 2 / p.Y_AN, 1
    for k, x in ((1, NH), (4, NO), (7, AN)):
        S[k, [O2, NH4, x, XI]] = -(1 - p.f_XI), lysis, -1, p.f_XI
        S[k + 1, [NH4, NO3, N2, x, XI]] = lysis, -(1 - p.f_XI) / 2.86, (1 - p.f_XI) / 2.86, -1, p.f_XI
    return S


def nitrogen_closure(p):
    """Largest nitrogen residual over the nine rows of Table AI, g N per g COD."""
    n = np.array([p.i_NBM] * 3 + [p.i_NXI, 0, 1, 1, 1, 1])
    return float(np.abs(stoichiometry(p) @ n).max())


def process_rates(p, xan, xnh, xno, o, a, n, t):
    """Table AII in g COD/(m3 d), for organisms in g COD/m3 and solutes in g/m3; shape (9, ...)."""
    K = getattr(p, p.growth_NO)
    anoxic = p.eta * t / (p.K_NO3 + t)
    mo_NH, mo_NO, mo_AN = o / (p.K_O2_NH + o), o / (p.K_O2_NO + o), o / (p.K_O2_AN + o)
    io_NH, io_NO, io_AN = (p.K_O2_NH / (p.K_O2_NH + o), p.K_O2_NO / (p.K_O2_NO + o),
                           p.K_O2_AN / (p.K_O2_AN + o))
    return np.array([
        p.mu_NH * mo_NH * a / (p.K_NH4_NH + a) * xnh, p.b_NH * mo_NH * xnh, p.b_NH * io_NH * anoxic * xnh,
        p.mu_NO * o / (K + o) * n / (p.K_NO2_NO + n) * xno, p.b_NO * mo_NO * xno, p.b_NO * io_NO * anoxic * xno,
        p.mu_AN * io_AN * n / (p.K_NO2_AN + n) * a / (p.K_NH4_AN + a) * xan, p.b_AN * mo_AN * xan,
        p.b_AN * io_AN * anoxic * xan])


# ---------------------------------------------------------------- grids
def equal_faces(L, n=8):
    """Faces of ``n`` equal cells; ``n = 8`` with the two walls is the ten points of the paper."""
    return np.linspace(0.0, L, n + 1)


def thin_faces(L, n, thin=None):
    """Faces of ``n`` cells in geometric progression, the thinnest (``1e-4/n`` m) at the film surface."""
    thin = 1e-4 / n if thin is None else thin
    if thin * n >= L * (1 - 1e-9):
        return equal_faces(L, n)
    q = brentq(lambda q: thin * np.expm1(n * np.log(q)) / (q - 1) - L, 1 + 1e-9, 3.0)
    w = thin * q ** np.arange(n)[::-1]
    return np.concatenate(([0.0], np.cumsum(w))) * L / w.sum()


def split_faces(L, n=20, thin=2e-6):
    """The 8 equal cells with only the outermost one divided into ``n`` cells."""
    return np.concatenate((np.linspace(0, 7 * L / 8, 8), 7 * L / 8 + thin_faces(L / 8, n, thin)[1:]))


def faces(L, grid):
    """Faces from a grid name: ``("equal", 8)``, ``("thin", 50)``, ``("split", 20)`` or ``("thin", 50, 2e-5)``."""
    return {"equal": equal_faces, "thin": thin_faces, "split": split_faces}[grid[0]](L, *grid[1:])


def film(p, grid):
    """Film on a named grid. ``("three-point", n)``: equal cells with the second-order surface flux.
    ``("points", n)``: ``n`` equidistant points that all react, the last one ON the surface.
    ``("nodes", n)``: ``n`` equidistant points from wall to surface; the surface point carries the value of the
    liquid and does not react, so there are ``n - 1`` boxes. ``("cosine", n)``: ``n`` cells with cosine-spaced
    faces, narrow at both walls."""
    if grid[0] == "three-point":
        return Film(p, equal_faces(p.L, grid[1]), surface="three-point")
    if grid[0] == "points":
        z = np.linspace(0, p.L, grid[1])
        x_f = np.concatenate(([0.0], (z[1:] + z[:-1]) / 2, [p.L]))
        z[0], z[-1] = 1e-6 * p.L, (1 - 1e-6) * p.L  # half boxes at the walls with their point (almost) on the wall
        return Film(p, x_f, x_c=z)
    if grid[0] == "nodes":
        z = np.linspace(0, p.L, grid[1])[:-1]
        x_f = np.concatenate(([0.0], (z[1:] + z[:-1]) / 2, [p.L]))
        z[0] = 1e-6 * p.L
        return Film(p, x_f, x_c=z)
    if grid[0] == "cosine":
        return Film(p, p.L * (1 - np.cos(np.linspace(0, np.pi, grid[1] + 1))) / 2)
    return Film(p, faces(p.L, grid))


# ---------------------------------------------------------------- finite volumes
SCALE = np.array([1.0] * 4 + [0.1, 1.0, 1.0, 1.0, 1.0, 1.0])  # size of the unknowns for the Newton step test
LOWER = np.array([0.0] * 9 + [-np.inf])


class CellOrderLU:
    """LU for :func:`pymrm.newton` that keeps the cell-by-cell order: the Jacobian is block tridiagonal."""

    def factorize(self, jac):
        """Factorise a dense (small grids) or CSC Jacobian; a singular one raises ``LinAlgError``."""
        if isinstance(jac, np.ndarray):
            lu, piv, info = dgetrf(jac)
            if info:
                raise np.linalg.LinAlgError("singular Jacobian")
            return _Dense(lu, piv)
        return splu(jac, permc_spec="NATURAL")


class _Dense:
    def __init__(self, lu, piv):
        self.lu, self.piv = lu, piv

    def solve(self, b):
        """Back substitution."""
        return dgetrs(self.lu, self.piv, b)[0]


class Film:
    """The film (``n`` cells) and its bulk liquid (one row) in one state of shape ``(n + 1, 10)``.

    Fields: fractions of AN, NH, NO and inerts, then O2, NH4, NO2, NO3, N2 (g/m3) and the displacement
    velocity at the upper face of the cell (mm/d). The bulk row carries the detached organisms, divided by X.
    The solids are carried by first-order upwind; the flux through the film surface is the difference
    between the bulk and the outermost centre over half a cell (``surface="two-point"``).
    ``surface="three-point"`` takes the second-order Dirichlet face gradient of ``construct_grad``.
    """

    def __init__(self, p, x_f, surface="two-point", x_c=None):
        self.p, self.x_f, self.n = p, x_f, len(x_f) - 1
        n = self.n
        self.h, self.x_c = np.diff(x_f), (x_f[1:] + x_f[:-1]) / 2 if x_c is None else x_c
        self.S = stoichiometry(p)
        self.layout = lay = BlockLayout({"film": (n, FIELDS), "bulk": (1, FIELDS)}, axis=0)
        lay.subdomain("solids", "film", np.s_[:, :4])
        lay.subdomain("solutes", "film", np.s_[:, 4:9])
        lay.subdomain("u", "film", np.s_[:, 9:])
        lay.subdomain("top", "film", np.s_[-1:, 4:9])
        lay.subdomain("bulk_solutes", "bulk", np.s_[:, 4:9])
        size, D = lay.size, p.D_film
        # solutes: theta dS/dt = d/dz(theta D dS/dz) + r; dS/dz = 0 at the wall
        div5, wall = construct_div((n, 5), x_f), {"a": 1, "b": 0, "d": 0}
        diff = diags_array(np.tile(D, n + 1)).tocsc()
        if surface == "two-point":  # the surface flux is added below, so the operator closes the film there
            grad, _ = construct_grad((n, 5), x_f, self.x_c, bc=(wall, wall))
            # half a cell and the liquid layer in series, m/d
            self.G = 1 / ((x_f[-1] - self.x_c[-1]) / D + p.layer / np.array(p.D))
            g = diags_array(self.G)
            to_top, to_bulk = g, g
            lin = (lay.place(-div5 @ diff @ grad, "solutes", "solutes")
                   + lay.place(to_top / self.h[-1], "top", "top")
                   - lay.place(to_bulk / self.h[-1], "top", "bulk_solutes"))
            outflux = (lay.place(g, "bulk_solutes", "bulk_solutes") - lay.place(g, "bulk_solutes", "top"))
        else:  # c = S_bulk at z = L
            grad, _, gb = construct_grad((n, 5), x_f, self.x_c, bc=(wall, {"a": 0, "b": 1, "d": 1}),
                                         shapes_d=(None, (1, 5)))
            flux, flux_b = diff @ grad, diff @ gb
            lin = lay.place(-div5 @ flux, "solutes", "solutes") - lay.place(div5 @ flux_b, "solutes", "bulk_solutes")
            last = eye_array(5 * n + 5, format="csr")[5 * n:]  # the surface face
            outflux = lay.place(last @ flux, "bulk_solutes", "solutes") + lay.place(last @ flux_b, "bulk_solutes", "bulk_solutes")
        # bulk: V dS/dt = Q (S_in - S) - A (flux into the film) + V r, organisms washed out with Q
        i_b = lay.index("bulk").ravel()
        self.flux_into_film = csc_array(outflux)[i_b[O2:U]]
        lin = lin + p.A / p.V * outflux
        rate_out = np.full(FIELDS, p.Q / p.V)
        rate_out[[O2, U]] = 1.0
        if not p.bulk:
            rate_out[:4] = 1.0
        out_diag = np.zeros(size)
        out_diag[i_b] = rate_out
        # O2 of the bulk is set: its row keeps only S = DO
        keep = np.ones(size)
        keep[i_b[O2]] = 0
        lin = diags_array(keep) @ lin + diags_array(out_diag)
        # displacement: du/dz = sum of the net growth
        div1 = construct_div((n, 1), x_f)
        self.lin = csc_array(lin + lay.place(U_UNIT * div1[:, 1:], "u", "u"))
        self.source = np.zeros((n + 1, FIELDS))
        self.source[n, O2], self.source[n, NH4] = p.DO, p.Q / p.V * p.NH4_in
        self.mass = np.zeros((n + 1, FIELDS))
        self.mass[:n, :4], self.mass[:n, O2:U], self.mass[n, NH4:U] = 1.0, p.theta, 1.0
        if p.bulk:
            self.mass[n, :4] = 1.0
        # solids: fluxes u f at the faces, upwind on either side
        v = np.ones((n + 1, 1))
        v[0] = 0.0  # the wall
        bc = (None, {"outflow": True})
        self.up = construct_convflux_upwind((n, 4), x_f, self.x_c, bc, v)[0]
        self.down = -construct_convflux_upwind((n, 4), x_f, self.x_c, bc, -v)[0]
        self.div4 = construct_div((n, 4), x_f)
        self._pattern()

    def _pattern(self):
        """The Jacobian as a constant matrix times a vector of weights: every entry knows its weight."""
        n, lay, size = self.n, self.layout, self.layout.size
        idx = np.arange(size).reshape(n + 1, FIELDS)
        lin, div, m = coo_array(self.lin), coo_array(self.div4), n + 1
        r, c, w, k = [lin.row], [lin.col], [np.zeros(lin.nnz, int)], [lin.data]  # weight 0 is 1
        r.append(idx.ravel()), c.append(idx.ravel()), w.append(np.ones(size, int)), k.append(self.mass.ravel())  # weight 1 is 1/dt
        o_loc = 2
        eq, var, cell = np.meshgrid(np.arange(FIELDS), np.arange(7), np.arange(m), indexing="ij")
        r.append(idx[cell, eq].ravel()), c.append(idx[cell, np.array(LOCAL)[var]].ravel())
        w.append(o_loc + np.arange(eq.size)), k.append(np.full(eq.size, -1.0))
        o_up = o_loc + eq.size
        o_dn, o_f = o_up + m, o_up + 2 * m
        solid = lay.index("solids").ravel()
        for op, off in ((self.up, o_up), (self.down, o_dn)):  # div (u f): derivative to f
            op = op.tocsr()  # row access to the operator, once
            for a, b, d in zip(div.row, div.col, div.data):
                for q in range(op.indptr[b], op.indptr[b + 1]):
                    r.append([solid[a]]), c.append([solid[op.indices[q]]]), w.append([off + b // 4]), k.append([d * op.data[q]])
        inner = div.col >= 4  # derivative to the velocity of a face; the wall has none
        r.append(solid[div.row[inner]]), c.append(idx[div.col[inner] // 4 - 1, U])
        w.append(o_f + div.col[inner]), k.append(div.data[inner] * U_UNIT)
        if self.p.bulk:  # detached organisms: A u f of the surface enters the liquid
            s = self.p.A / self.p.V
            r.append(idx[n, :4]), c.append(idx[n - 1, :4]), w.append(np.full(4, o_up + n)), k.append(np.full(4, -s))
            r.append(idx[n, :4]), c.append(np.full(4, idx[n - 1, U])), w.append(o_f + 4 * n + 4 + np.arange(4)), k.append(np.full(4, -s * U_UNIT))
        r, c, w, k = (np.concatenate([np.asarray(a) for a in b]) for b in (r, c, w, k))
        n_w = o_f + 4 * m + 4
        self.dense = size <= 200
        if self.dense:
            pos, n_e = r * size + c, size * size
        else:
            key, pos = np.unique(c * size + r, return_inverse=True)  # column by column: the entries of the csc pattern
            self.indices, n_e = key % size, len(key)
            self.indptr = np.searchsorted(key, np.arange(size + 1) * size)
        order = np.argsort(pos, kind="stable")
        self.T = csr_array((k[order], w[order], np.searchsorted(pos[order], np.arange(n_e + 1))), shape=(n_e, n_w))  # weights to entries

    def initial(self, solutes=(30.0, 10.0, 10.0, 10.0)):
        """CHOSEN start: ``p.start`` fractions, O2 at a tenth of the bulk value, the given nitrogen species."""
        y = np.zeros((self.n + 1, FIELDS))
        y[:-1, :4] = self.p.start
        y[:, O2] = 0.1 * self.p.DO
        y[-1, O2] = self.p.DO
        y[:, NH4:U] = solutes
        return y

    def local(self, y):
        """Sources of all cells ``(10, n + 1)`` and their derivatives to the seven fields in ``LOCAL``."""
        p, X = self.p, self.p.X
        c = y[:, LOCAL].T
        z = np.repeat(c[:, None, :].astype(complex), 8, axis=1)
        z[np.arange(7), np.arange(1, 8)] += 1e-30j  # complex step: no truncation, no cancellation
        q = np.tensordot(self.S.T, process_rates(p, X * z[0], X * z[1], X * z[2], *z[3:]), 1)
        r = np.empty((FIELDS, 8, self.n + 1), dtype=complex)
        r[:4], r[O2:U], r[U] = q[:4] / X, q[4:], q[:4].sum(0) / X
        r[[O2, U], :, -1] = 0
        if not p.bulk:
            r[:, :, -1] = 0
        return r[:, 0].real, r[:, 1:].imag / 1e-30

    def residual(self, y, y0, idt, positive):
        """Backward Euler residual and Jacobian; ``positive`` is the upwind side of each face."""
        n = self.n
        r, dr = self.local(y)
        u = np.concatenate(([0.0], y[:n, U])) * U_UNIT
        f = y[:n, :4].ravel()
        face = np.where(positive[:, None], (self.up @ f).reshape(n + 1, 4), (self.down @ f).reshape(n + 1, 4))
        g = (self.lin @ y.ravel()).reshape(n + 1, FIELDS) - self.source + self.mass * (y - y0) * idt - r.T
        g[:n, :4] += (self.div4 @ (u[:, None] * face).ravel()).reshape(n, 4)
        out = face[n] if positive[n] else np.zeros(4)  # nothing enters the film from the liquid
        if self.p.bulk:
            g[n, :4] -= self.p.A / self.p.V * u[n] * out
        w = np.concatenate(([1.0, idt], dr.ravel(), np.where(positive, u, 0), np.where(positive, 0, u), face.ravel(), out))
        data = self.T @ w
        size = self.layout.size
        if self.dense:
            return g, data.reshape(size, size)
        return g, csc_array((data, self.indices, self.indptr), shape=(size, size))

    def step(self, y0, dt, tol=1e-7):
        """One backward Euler step; ``None`` when Newton fails (then the march repeats it with a smaller step)."""
        positive = np.concatenate(([True], y0[:self.n, U] > 0))
        try:  # amounts stay positive: no unknown moves more than 90 % of the way to zero in one iteration
            with np.errstate(over="ignore", invalid="ignore"):  # a step that runs away ends without success
                sol = newton(self.residual, y0, args=(y0, 1 / dt, positive), tol=tol, maxfev=20, solver=CellOrderLU(),
                             damping="none", bounds=(LOWER, np.inf), tau=0.9, scale=SCALE, backward_tol=None)
        except (NewtonBreakdown, np.linalg.LinAlgError, RuntimeError):  # a singular matrix is a rejected step
            return None, 20
        return (sol.x if sol.success and np.isfinite(sol.x).all() else None), sol.nit

    def march(self, T=2000.0, y=None, dt=1e-3, grow=1.7, dt_max=40.0, tol=1e-7):
        """March to time ``T`` (d). Failed steps and steps to a negative amount are repeated at a third of the size."""
        y, t = self.initial() if y is None else y, 0.0
        self.rejected = self.steps = self.its = 0
        while t < T * (1 - 1e-12):
            dt = min(dt, T - t)
            new, it = self.step(y, dt, tol)
            self.its += it
            if new is None or (new[:, :U] < -1e-6 * SCALE[:U]).any():
                dt /= 3
                self.rejected += 1
                if dt < 1e-9:
                    raise RuntimeError("time step below 1e-9 d")
                continue
            t, y = t + dt, new
            self.steps += 1
            dt = min(dt * grow, dt_max) if it <= 9 else dt
        self.y = y
        return y

    def outputs(self, y=None):
        """Effluent (g N/m3), O2 flux into the film (g/(m2 d)), O2 in the outermost centre, removals in %."""
        y = self.y if y is None else y
        b, p = y[-1], self.p
        J = self.flux_into_film @ y.ravel()
        return dict(NH4=b[NH4], NO2=b[NO2], NO3=b[NO3], N2=b[N2], JO2=J[0], Oc=y[-2, O2],
                    G=y[0, U] * U_UNIT / self.h[0], u_top=y[-2, U] * U_UNIT,
                    N_removal=100 * b[N2] / p.NH4_in, NH4_removal=100 * (1 - b[NH4] / p.NH4_in))




_CACHE = {}


def solve(p, grid, T=2000.0):
    """Film ``p`` on ``grid`` at time ``T``, with its outputs; kept for the length of the run."""
    key = (p, grid, T)
    if key not in _CACHE:
        f = film(p, grid)
        if T > 2000.0:  # the paper's time first, then longer steps
            f.march(T - 2000.0, y=f.march(2000.0), dt=40.0, dt_max=max(40.0, T / 100))
        else:
            f.march(T)
        _CACHE[key] = f, f.outputs()
    return _CACHE[key]


def scan(p, grid, DO, T=2000.0):
    """Outputs at each oxygen level, every one from the cold start."""
    return [solve(replace(p, DO=float(q)), grid, T)[1] for q in DO]


def optimum(p, grid, lo=0.12, hi=1.3, m=9, xatol=1e-3, T=2000.0):
    """Oxygen level of the largest N2 in the effluent, with the outputs there.

    ``m`` log-spaced levels must show one interior maximum (one sign change of the differences); then a
    bounded search between its neighbours.
    """
    x = np.geomspace(lo, hi, m)
    v = np.array([o["N2"] for o in scan(p, grid, x, T)])
    k, turns = int(np.argmax(v)), int((np.diff(np.sign(np.diff(v))) != 0).sum())
    if not 0 < k < m - 1 or turns != 1:
        raise ValueError(f"no single interior maximum: {np.round(x, 3)} {np.round(v, 3)}")
    r = minimize_scalar(lambda q: -scan(p, grid, [q], T)[0]["N2"], bounds=(x[k - 1], x[k + 1]),
                        method="bounded", options=dict(xatol=xatol))
    if not r.success:
        raise RuntimeError(r.message)
    return dict(solve(replace(p, DO=float(r.x)), grid, T)[1], DO=float(r.x))


def fine_optimum(p, n=100, lo=0.12, hi=1.3, T=2000.0):
    """Optimum on ``n`` thin cells.

    :func:`optimum` on 50 cells, then 13 equidistant levels within 15 % of it on ``n`` cells, then a bounded
    search between the neighbours of the best level. N2 on ``n`` cells has ripples, so the level returned is the
    better of the search result and the best scanned level. The best scanned level must not be an end of the range.
    """
    c = optimum(p, ("thin", 50), lo, hi, T=T)["DO"]
    grid = ("thin", n)
    x = np.linspace(0.85 * c, 1.15 * c, 13)
    v = np.array([o["N2"] for o in scan(p, grid, x, T)])
    k = int(np.argmax(v))
    if not 0 < k < len(x) - 1:
        raise ValueError(f"no interior maximum on {n} cells: {np.round(x, 3)} {np.round(v, 3)}")
    r = minimize_scalar(lambda q: -scan(p, grid, [q], T)[0]["N2"], bounds=(x[k - 1], x[k + 1]),
                        method="bounded", options=dict(xatol=1e-3))
    if not r.success:
        raise RuntimeError(r.message)
    q = float(r.x if -r.fun > v[k] else x[k])
    return dict(solve(replace(p, DO=q), grid, T)[1], DO=q)


# ---------------------------------------------------------------- the steady film without cells
class SteadyFilm:
    """The steady film as a boundary value problem (scipy ``solve_bvp``): no cells, no numerical mixing of solids.

    Thirteen first-order equations: fractions of AN and NH, the velocity u, five concentrations and five
    fluxes theta D dS/dz. No nitrite oxidisers; the inerts are the rest. At the wall u = 0, so an organism that
    persists there grows at the rate G of the film. The conditions are set at ``eps`` with the first terms of
    the Taylor series of u and of the fluxes. The bulk organisms are parameters of the problem.
    """

    def __init__(self, p, DO, n=60, eps=1e-7, tol=1e-5):
        self.p, self.eps, self.tol, self.S = p, eps, tol, stoichiometry(p)
        f, _ = solve(replace(p, DO=float(DO)), ("thin", n))  # the finite volumes give the first guess only
        y, z = f.y, np.concatenate(([eps], f.x_c, [p.L]))
        flux = np.vstack((np.zeros(5), p.D_film * np.diff(y[:-1, O2:U], axis=0) / np.diff(f.x_c)[:, None],
                          f.flux_into_film @ y.ravel()))
        self.z = z / p.L  # depth over thickness: solve_bvp judges residuals against 1 + |y'|
        self.y = np.vstack([np.interp(z, f.x_c, y[:-1, AN]), np.interp(z, f.x_c, y[:-1, NH]),
                            np.maximum(np.interp(z, f.x_f, np.append(0, y[:-1, U])), 1e-9),
                            *(np.interp(z, np.append(f.x_c, p.L), y[:, O2 + j]) for j in range(5)),
                            *(np.interp(z, np.concatenate(([0], f.x_f[1:-1], [p.L])), flux[:, j]) for j in range(5))])
        self.w = y[-1, [AN, NH, XI]] * p.X

    def sources(self, p, y):
        """Net rates of the nine components at states ``y`` (13, m)."""
        return np.tensordot(self.S.T, process_rates(p, y[0] * p.X, y[1] * p.X, 0 * y[0], *y[3:7]), 1)

    def at(self, DO):
        """Solve at the oxygen level ``DO`` from the last solution; returns the outputs."""
        p = replace(self.p, DO=float(DO))
        solids, X, S_in = [AN, NH, XI], p.X, np.array([p.NH4_in, 0, 0, 0])

        def ode(z, y, w=None):
            r = self.sources(p, y)
            G, u = r[:4].sum(0) / X, y[2] * U_UNIT
            return p.L * np.vstack(((r[AN] / X - y[0] * G) / u, (r[NH] / X - y[1] * G) / u, G / U_UNIT,
                                    y[8:] / p.D_film[:, None], -r[4:]))

        def ends(a, b, w=None):
            r = self.sources(p, a)
            G = r[:4].sum() / X
            made, extra = np.zeros(4), np.zeros(0)
            if p.bulk:
                q = self.S.T @ process_rates(p, w[0], w[1], 0.0, *b[3:7])
                f = np.array([b[0], b[1], 1 - b[0] - b[1]])
                extra = (p.Q * w - p.V * q[solids] - p.A * b[2] * U_UNIT * X * f) / p.Q
                made = p.V / p.Q * q[O2 + 1:U]
            return np.concatenate(([10 * (r[AN] / (X * a[0]) - G), 10 * (r[NH] / (X * a[1]) - G), a[2] - G * self.eps / U_UNIT],
                                   a[8:] + r[4:] * self.eps, [b[3] - p.DO],
                                   b[4:8] - S_in + p.A / p.Q * b[9:] - made, extra))

        with warnings.catch_warnings():  # trial states of solve_bvp may leave the physical range
            warnings.simplefilter("ignore", RuntimeWarning)
            s = solve_bvp(ode, ends, self.z, self.y, p=self.w if p.bulk else None, tol=self.tol, max_nodes=100000)
        if s.status:
            raise RuntimeError(s.message)
        self.z, self.y, self.w = s.x, s.y, s.p if p.bulk else self.w
        a, b = s.y[:, 0], s.y[:, -1]
        G = self.sources(p, a)[:4].sum() / X
        k = process_rates(p, 0.0, 0.0, 1.0, *a[3:7])
        return dict(NH4=b[4], NO2=b[5], NO3=b[6], N2=b[7], JO2=b[8], O2w=a[3], G=G, DO=p.DO,
                    invasion=k[3] - k[4] - k[5] - G)  # growth of a trace of nitrite oxidisers at the wall, minus G

    def optimum(self, path, hi, xatol=1e-5):
        """Walk along ``path``, then a bounded search between its last level and ``hi``."""
        for q in path:
            self.at(q)
        keep = self.z, self.y, self.w

        def f(q):
            self.z, self.y, self.w = keep  # every evaluation starts from the same solution
            return -self.at(q)["N2"]
        r = minimize_scalar(f, bounds=(path[-1], hi), method="bounded", options=dict(xatol=xatol))
        if not path[-1] + 1e-4 < r.x < hi - 1e-4:
            raise ValueError("no interior maximum")
        f(r.x)
        return self.at(r.x)

    def invasion_level(self, path, hi, xtol=1e-8):
        """Oxygen level from which a trace of nitrite oxidisers grows at the wall."""
        for q in path:
            self.at(q)
        return brentq(lambda q: self.at(q)["invasion"], path[-1], hi, xtol=xtol)


# ---------------------------------------------------------------- comparisons with the paper's figures
def figure_scores(p, data, grid=("equal", 8), figures=tuple(FIGURES)):
    """Root-mean-square difference (g N/m3) over the digitised points of each figure."""
    out = {}
    for k in figures:
        d = data[data.figure.astype(str) == k]
        o = scan(replace(p, **FIGURES[k]), grid, d.DO_g_m3)
        gap = np.array([[v[c] for c in ("NH4", "NO2", "NO3", "N2")] for v in o]) - d[["NH4_gN_m3", "NO2_gN_m3", "NO3_gN_m3", "N2_gN_m3"]].to_numpy(float)
        out[k] = float(np.sqrt(np.nanmean(gap**2)))
    return out


def drawn_profile(f, field=AN):
    """Points and values of a solid as the paper draws it: centres, and walls extrapolated from the two next ones."""
    c, z = f.y[:-1, field] * f.p.X, f.x_c
    ends = [c[0] + (c[1] - c[0]) * (0 - z[0]) / (z[1] - z[0]), c[-1] + (c[-1] - c[-2]) * (f.p.L - z[-1]) / (z[-1] - z[-2])]
    return np.concatenate(([0], z, [f.p.L])), np.concatenate((ends[:1], c, ends[1:]))


def anammox_rms(p, traces, panel, DO, grid=("equal", 8)):
    """Root-mean-square difference (g COD/m3) with the anammox curve of Fig. 3a or 3b."""
    d = traces[(traces.panel == panel) & (traces.curve == "X_AN")]
    z, v = drawn_profile(solve(replace(p, DO=DO), grid)[0])
    return float(np.sqrt(np.mean((np.interp(d.z_um * 1e-6, z, v) - d.value) ** 2)))


def polyline_misfit(z, v, nodes):
    """Rms misfit of the best polyline with kinks at ``nodes`` only: where the drawn curve has its points."""
    H = np.array([np.interp(z, nodes, e) for e in np.eye(len(nodes))]).T
    H = H[:, H.sum(0) > 0.5]
    return float(np.sqrt(np.mean((H @ np.linalg.lstsq(H, v, rcond=None)[0] - v) ** 2)))


def oxygen_need(p, NO2_out, NO3_out, N2_out):
    """Oxygen (g/(m2 d)) that Table AI needs for an effluent: without aerobic decay, and with all growth decayed.

    Three balances (NO2, NO3, N2) fix the growth of the three organisms; when nitrate falls short of what the
    anammox organisms make, the shortfall is taken by anoxic decay and no nitrite oxidisers are assumed.
    """
    c = (1 - p.f_XI) / 2.86
    g_AN = N2_out * p.Y_AN / 2
    if g_AN / 1.14 > NO3_out:
        g_NO = 0.0
        g_AN, anoxic = np.linalg.solve([[1 / 1.14, -c], [2 / p.Y_AN, c]], [NO3_out, N2_out])
    else:
        g_NO, anoxic = p.Y_NO * (NO3_out - g_AN / 1.14), 0.0
    g_NH = p.Y_NH * (NO2_out + g_NO / p.Y_NO + (1 / p.Y_AN + 1 / 1.14) * g_AN)
    growth = (3.43 / p.Y_NH - 1) * g_NH + (1.14 / p.Y_NO - 1) * g_NO
    decay = (1 - p.f_XI) * (g_NH + g_NO + g_AN - anoxic)
    return p.Q / p.A * growth, p.Q / p.A * (growth + decay)


def surface_flux(p, DO, c1, c2, rule):
    """O2 flux into the film from the two outermost values of the 8-cell grid, g/(m2 d)."""
    h, D = p.L / 8, p.D_film[0]
    return {"half a cell": D * (DO - c1) / (h / 2), "whole cell": D * (DO - c1) / h,
            "three points": D * (8 * DO - 9 * c1 + c2) / (3 * h),
            "half a cell, no porosity": p.D[0] * (DO - c1) / (h / 2)}[rule]


# ---------------------------------------------------------------- the table of resolved cases
SETS = {"printed": PRINTED, "refitted": REFIT}
STARTS = {"anammox": (0.98, 0.01, 0.01, 0.0), "NH oxidisers": (0.05, 0.90, 0.05, 0.0),
          "NO oxidisers": (0.05, 0.05, 0.90, 0.0), "inerts": (0.03, 0.03, 0.03, 0.91)}


def case_of(row):
    """``Case`` and grid of a row of ``film-cases.csv``: set, thickness, flow, layer and the listed changes."""
    p = replace(SETS[row["set"]], L=row["L_mm"] * 1e-3, Q=float(row["Q_m3_d"]), layer=row["layer_um"] * 1e-6)
    for item in str(row["change"]).split(";"):
        if "=" not in item:
            continue  # "none"
        k, v = (a.strip() for a in item.split("="))
        p = replace(p, **{k: STARTS[v] if k == "start" else v if k == "growth_NO" else v == "True" if k == "bulk" else float(v)})
    return p, (row["grid"], int(row["n"]))


def case_row(row):
    """Compute one row: ``kind`` optimum (searched DO) or point (given DO)."""
    p, grid = case_of(row)
    T = float(row["T_d"])
    if row["kind"] == "point":
        o = dict(solve(replace(p, DO=float(row["DO_g_m3"])), grid, T)[1], DO=float(row["DO_g_m3"]))
    elif grid[0] == "thin" and grid[1] > 50:
        o = fine_optimum(p, grid[1], hi=row.get("hi", 1.3), T=T)
    else:
        o = optimum(p, grid, lo=row.get("lo", 0.12), hi=row.get("hi", 1.3), T=T)
    return dict(DO_g_m3=o["DO"], **{k: o[k] for k in ("NH4", "NO2", "NO3", "N2", "JO2", "Oc")})
