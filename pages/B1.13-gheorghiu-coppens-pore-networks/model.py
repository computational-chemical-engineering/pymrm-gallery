"""Square catalyst pellet with a resolved network of straight pores (Gheorghiu and Coppens, 2004).

Units of the code: pellet side L = 1, nanoporous diffusivity De = 1, surface concentration C0 = 1.
So sizes are fractions of the full side, diffusivities are ratios to De, and
``phi2 = L**2 k rho / De``. The network is the same in both directions and mirror symmetric, so one
quarter of the pellet is discretised and the unknowns are the cells on one side of its diagonal.
"""

from itertools import permutations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, minimize_scalar

from pymrm import construct_div, construct_grad
from pymrm.checks import find_roots, observed_orders


# -- networks: pore widths w (outer to outer) and block widths b, sum(w) + sum(b) = 1 --------------

def uniform(eps, m):
    """Network of ``m`` equal pores and ``m + 1`` equal blocks at pellet porosity ``eps``."""
    q = np.sqrt(1.0 - eps)
    return np.full(m, (1.0 - q) / m), np.full(m + 1, q / (m + 1))


def self_similar(eps, gen, lam=None):
    """Network of ``gen`` generations, ``2**gen - 1`` pores of widths ``d0 / lam**n``, equal blocks.

    Parameters
    ----------
    eps : float
        Pellet porosity.
    gen : int
        Number of generations.
    lam : float, optional
        Similarity ratio. Default: strict self-similarity, where each half of the side beside the
        central pore is the whole side divided by ``lam``, so ``lam = 2 (1 - eps)**(-1 / (2 gen))``.
    """
    q = np.sqrt(1.0 - eps)
    lam = 2.0 * q ** (-1.0 / gen) if lam is None else lam
    d0 = (1.0 - q) / sum((2.0 / lam) ** n for n in range(gen))
    level = [gen - (i & -i).bit_length() for i in range(1, 2 ** gen)]
    return np.array([d0 / lam ** n for n in level]), np.full(2 ** gen, q / 2 ** gen)


def segments(w, b):
    """Segments of the half side, edge to centre: b1, w1, b2, w2, ..., half of the central pore."""
    m = len(b) // 2
    g = np.empty(2 * m)
    g[0::2], g[1::2] = b[:m], w[:m]
    g[-1] /= 2
    return g


def from_segments(g):
    """Pore and block widths of the full side from the segments of the half side."""
    b, w = g[0::2], g[1::2].copy()
    w[-1] *= 2
    return np.concatenate([w, w[-2::-1]]), np.concatenate([b, b[::-1]])


def catalyst(net):
    """Catalyst content of the pellet, ``1 - eps``."""
    return float(np.sum(net[1]) ** 2)


# -- the pellet ------------------------------------------------------------------------------------

def _graded(n, r):
    """``n`` cell sizes growing by the ratio ``r`` from both ends, sum 1."""
    h = np.array([r ** min(k, n - 1 - k) for k in range(n)], float)
    return h / h.sum()


class Pellet:
    """First-order reaction in the blocks, diffusion in blocks and pores, c = 1 on the sides.

    Parameters
    ----------
    w, b : array_like
        Pore and block widths of one direction, as fractions of the side.
    D0, DK : float
        Molecular pore diffusivity and Knudsen diffusivity of a pore as wide as the side, over De.
        ``inf`` switches a resistance off (Eq. 4).
    level : float
        Refinement: ``8 * level`` cells per block, ``4 * level`` per pore.
    cross : {'max', 'min', 'sum'}
        Width used where two pores cross.
    face : {'harmonic', 'arithmetic'}
        Diffusivity on a cell face. Two cells are resistances in series: harmonic.
    count_pores : bool
        Defect for the break table: Eq. 2 also integrates over the pores.
    """

    def __init__(self, w, b, D0=np.inf, DK=np.inf, level=1, cross="max", face="harmonic",
                 count_pores=False):
        m = (len(w) + 1) // 2
        nb, nw = int(round(8 * level)), int(round(4 * level))
        fb, fw = _graded(nb, 1.5 ** (1 / level)), _graded(nw, 1.3 ** (1 / level))
        h, width = [], []
        for i in range(m):
            k = nw if i < m - 1 else nw // 2             # half of the central pore
            h += [b[i] * fb, w[i] * fw[:k]]
            width += [np.zeros(nb), np.full(k, w[i])]
        self.h, width = np.concatenate(h), np.concatenate(width)
        self.x_f = np.concatenate([[0.0], np.cumsum(self.h)])
        self.n = n = len(self.h)
        X, Y = width[:, None], width[None, :]
        W = np.maximum(X, Y)
        if cross != "max":
            both = (X > 0) & (Y > 0)
            W = np.where(both, np.minimum(X, Y) if cross == "min" else X + Y, W)
        self.solid = W == 0.0
        Wp = np.where(self.solid, 1.0, W)
        self.D = np.where(self.solid, 1.0, 1.0 / (1.0 / D0 + 1.0 / (DK * Wp)))
        counted = np.ones((n, n)) if count_pores else self.solid
        self.weight = 4.0 * np.outer(self.h, self.h) * counted
        self.eps = 1.0 - np.sum(b) ** 2
        # face diffusivity along axis 0; the one along axis 1 is its transpose (same network)
        a = 0.5 * self.h[:, None]
        self.Df = np.empty((n + 1, n))
        if face == "harmonic":
            self.Df[1:-1] = (a[:-1] + a[1:]) / (a[:-1] / self.D[:-1] + a[1:] / self.D[1:])
        else:
            self.Df[1:-1] = 0.5 * (self.D[:-1] + self.D[1:])
        self.Df[0], self.Df[-1] = self.D[0], self.D[-1]
        # one direction; outward normal: c = 1 on the pellet side, dc/dn = 0 on the mirror line
        bc = ({"a": 0, "b": 1, "d": 1}, {"a": 1, "b": 0, "d": 0})
        self.G, g = construct_grad((n,), self.x_f, bc=bc, axis=0)
        self.g = g.toarray().ravel()[:, None]
        self.V = construct_div((n,), self.x_f, nu=0, axis=0)          # nu = 0: Cartesian

    def flux(self, c):
        """Diffusive flux along axis 0 on the faces, for a field ``c`` of shape (n, n)."""
        return -self.Df * (self.G @ c + self.g)

    def residual(self, c, phi2):
        """Divergence of both fluxes plus reaction, for a field symmetric about the diagonal."""
        T = self.V @ self.flux(c)
        return T + T.T + phi2 * self.solid * c

    def _assemble(self):
        """Matrix and right-hand side on the triangle i <= j of the quarter pellet."""
        n = self.n
        i, j = np.triu_indices(n)
        number = np.empty((n, n), dtype=np.int64)
        number[i, j] = number[j, i] = np.arange(len(i))
        spread = sp.eye_array(len(i), format="csr")[number.ravel()]   # triangle -> symmetric field
        eye = sp.eye_array(n, format="csc")
        Df = sp.diags_array(self.Df.ravel(), format="csc")
        A0 = -(sp.kron(self.V, eye, format="csc") @ Df @ sp.kron(self.G, eye, format="csc"))
        # direction 1 is direction 0 with the axes exchanged, so the balance of cell (i, j) is the
        # sum of rows (i, j) and (j, i) of A0; on the diagonal it is twice the same row
        twice = sp.diags_array(np.where(i == j, 2.0, 1.0), format="csr")
        self.A = (twice @ spread.T @ A0 @ spread).tocsc()
        T = self.V @ (self.Df * self.g)
        self.rhs = (T + T.T)[i, j]
        self.tri = (i, j)
        self.number = number

    def solve(self, phi2):
        """Solve the linear balance; returns ``eta``, ``Y`` (reaction) and ``Y_flux`` (sides).

        ``Y`` is Y/(De C0) of the whole pellet.
        """
        if not hasattr(self, "A"):
            self._assemble()
        i, j = self.tri
        K = self.A + sp.diags_array(phi2 * self.solid[i, j].astype(float), format="csc")
        self.lu = spl.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                           options={"SymmetricMode": True})
        self.c = self.lu.solve(self.rhs)[self.number]
        self.phi2 = phi2
        self.Y = phi2 * float(np.sum(self.weight * self.c))
        return {"eta": self.Y / (phi2 * (1.0 - self.eps)), "Y": self.Y,
                "Y_flux": 8.0 * float(self.flux(self.c)[0] @ self.h)}

    def adjoint(self):
        """Adjoint field: A^T lam = dY/dc, with the factorisation of the last solve."""
        i, j = self.tri
        dJ = self.phi2 * self.weight[i, j] * np.where(i == j, 1.0, 2.0)
        lam = np.zeros((self.n, self.n))
        lam[i, j] = self.lu.solve(dJ, trans="T")
        return lam


# -- the best network ------------------------------------------------------------------------------

def _softmax(q):
    e = np.exp(q - q.max())
    return e / e.sum()


def sizes(q, solid=None):
    """Segments of the half side from logarithmic sizes ``q``.

    With ``solid`` the blocks share ``sqrt(solid) / 2`` and the pores the rest, so the catalyst
    content is fixed; without it all segments share the half side.
    """
    if solid is None:
        return 0.5 * _softmax(q)
    s, g = np.sqrt(solid), np.empty(len(q))
    g[0::2], g[1::2] = 0.5 * s * _softmax(q[0::2]), 0.5 * (1.0 - s) * _softmax(q[1::2])
    return g


def yield_and_gradient(q, phi2, kw, solid=None, step=1e-7, adjoint=True):
    """Yield and its derivative with respect to the logarithmic sizes ``q``.

    One factorisation: dY/dq = dY/dq at fixed c - lam . d(residual)/dq at fixed c. The two
    derivatives at fixed ``c`` are differences of explicit expressions; no solve is repeated.
    ``adjoint=False`` leaves the second term out (break table).
    """
    p = Pellet(*from_segments(sizes(q, solid)), **kw)
    y = p.solve(phi2)["Y"]
    lam = p.adjoint() if adjoint else np.zeros((p.n, p.n))

    def explicit(t):
        return phi2 * np.sum(t.weight * p.c) - np.sum(lam * t.residual(p.c, phi2))

    base = explicit(p)
    moved = [Pellet(*from_segments(sizes(q + step * e, solid)), **kw) for e in np.eye(len(q))]
    return y, np.array([explicit(t) - base for t in moved]) / step


def optimise(net, phi2, kw, solid=None, ftol=1e-9, reach=4.0):
    """Best network near the start ``net`` (L-BFGS-B on the logarithms of the sizes).

    Returns a dictionary with the network, its yield on the grid of ``kw`` and the iterations.
    The bounds keep every size within ``exp(reach)`` of the start.
    """
    q0 = np.log(segments(*net))

    def f(q):
        y, g = yield_and_gradient(q, phi2, kw, solid)
        return -np.log(y), -g / y

    r = minimize(f, q0, jac=True, method="L-BFGS-B", bounds=[(v - reach, v + reach) for v in q0],
                 options={"ftol": ftol, "gtol": 1e-6, "maxiter": 300, "maxcor": 30})
    if not r.success:
        raise RuntimeError(f"optimiser: {r.message}")
    return {"net": from_segments(sizes(r.x, solid)), "Y": float(np.exp(-r.fun)), "nfev": r.nfev}


# -- the paper's cases and the comparisons ---------------------------------------------------------

LAWS = {"mol": (100.0, np.inf), "mix": (200.0, 2000.0), "kn": (np.inf, 1000.0)}   # D0/De, DK/De as printed


def case(law, phi_star, half=(True, True)):
    """``phi2`` and pore diffusivities of the code for a printed case.

    ``half`` says whether half the side is the length in Eq. 3 and in Eq. 4. The code measures in
    full sides, so half the side in Eq. 3 gives ``phi2 = 4 phi*^2`` and in Eq. 4 a factor 2 on DK.
    ``law`` is a key of ``LAWS`` or a pair (D0/De, DK/De).
    """
    D0, DK = LAWS[law] if isinstance(law, str) else law
    return (4.0 if half[0] else 1.0) * phi_star ** 2, {"D0": D0, "DK": (2.0 if half[1] else 1.0) * DK}


def extrapolated(net, phi2, kw, levels=(1, 2, 4)):
    """Richardson limit of the yield from three grids, with the observed order."""
    r = observed_orders(lambda k: Pellet(*net, level=k, **kw).solve(phi2)["Y"], levels)
    return {"Y": float(r["extrapolated"]), "order": r["orders"][-1], "values": [float(v) for v in r["values"]]}


def one_maximum(y):
    """Index of the largest of the samples ``y``; raises unless they rise and then fall, inside."""
    s = np.sign(np.diff(y))
    k = int(np.argmax(y))
    if not (0 < k < len(y) - 1 and np.all(s[:k] > 0) and np.all(s[k:] < 0)):
        raise RuntimeError("the samples do not have one interior maximum")
    return k


def best_porosity(make, phi2, kw, scan=np.linspace(0.05, 0.95, 9), level=2):
    """Porosity of largest yield in a one-parameter class ``make(eps)``: a scan, then a bounded search."""
    def f(e, lev):
        return Pellet(*make(e), level=lev, **kw).solve(phi2)["Y"]

    k = one_maximum([f(e, 1) for e in scan])
    r = minimize_scalar(lambda e: -f(e, level), bounds=(scan[k - 1], scan[k + 1]), method="bounded",
                        options={"xatol": 5e-4})
    return float(r.x)


def best_network(starts, phi2, kw, refine=2, ftol=1e-9):
    """Best local optimum over the starts, on the coarse grid; refined on grid level ``refine``.

    Returns the network, the coarse one, and the coarse yields of all starts over the best.
    """
    runs = [optimise(n, phi2, kw, ftol=ftol) for n in starts]
    best = max(runs, key=lambda r: r["Y"])
    net = optimise(best["net"], phi2, dict(kw, level=refine), ftol=1e-8)["net"] if refine else best["net"]
    return {"net": net, "coarse": best["net"], "Y_coarse": best["Y"],
            "relative": np.array([r["Y"] / best["Y"] for r in runs])}


def random_starts(net, n, spread=0.5, seed=1):
    """``n`` networks with the logarithms of all sizes of ``net`` perturbed by normal noise."""
    rng = np.random.default_rng(seed)
    q = np.log(segments(*net))
    return [from_segments(sizes(q + spread * rng.normal(size=len(q)))) for _ in range(n)]


def compare(law, phi_star=100.0, gen=4, n_random=0, half=(True, True), levels=(1, 2, 4), refine=2,
            with_uniform=True, eps_level=2, ftol=1e-9, **defect):
    """Best network, best self-similar and best uniform network with ``2**gen - 1`` pores.

    Yields are Richardson limits (``levels``); ``eta = Y / (phi2 (1 - eps))``.
    """
    phi2, kw = case(law, phi_star, half)
    kw.update(defect)

    def ss(e):
        return self_similar(e, gen)

    def un(e):
        return uniform(e, 2 ** gen - 1)

    nets = {"ss": ss(best_porosity(ss, phi2, kw, level=eps_level))}
    if with_uniform:
        nets["uni"] = un(best_porosity(un, phi2, kw, level=eps_level))
    starts = list(nets.values()) + random_starts(nets["ss"], n_random)
    opt = best_network(starts, phi2, kw, refine, ftol)
    nets["best"] = opt["net"]
    out = {"phi2": phi2, "kw": kw, "nets": nets, "opt": opt, "gen": gen}
    for k, net in nets.items():
        r = extrapolated(net, phi2, kw, levels)
        out[k] = {"eps": 1 - catalyst(net), "eta": r["Y"] / (phi2 * catalyst(net)), "Y": r["Y"], "order": r["order"]}
    return out


class Front:
    """Best yield at a given catalyst content, on the coarse grid, relative to the best network."""

    def __init__(self, c, ftol=1e-9):
        self.phi2, self.kw, self.ftol = c["phi2"], c["kw"], ftol
        r = optimise(c["opt"]["coarse"], self.phi2, self.kw, ftol=ftol)
        self.s0, self.Y0 = catalyst(r["net"]), r["Y"]
        self.known = {1.0: (r["Y"], r["net"])}

    def at(self, x):
        """Yield over the best yield, at ``x`` times the catalyst content of the best network."""
        key = round(float(x), 10)                       # so 0.8 from a scan and from a list are one solve
        if key not in self.known:
            near = min(self.known, key=lambda v: abs(v - x))
            r = optimise(self.known[near][1], self.phi2, self.kw, solid=x * self.s0, ftol=self.ftol)
            self.known[key] = (r["Y"], r["net"])
        return self.known[key][0] / self.Y0

    def network(self, x):
        """The best network at ``x`` times the catalyst content of the best one."""
        self.at(x)
        return self.known[round(float(x), 10)][1]

    def content_at_loss(self, loss, lo, hi, n_scan=4):
        """Catalyst content (over that of the best network) where the yield is ``loss`` lower."""
        r = find_roots(lambda x: self.at(x) - (1.0 - loss), lo, hi, n_scan=n_scan, xtol=1e-3)
        if len(r["roots"]) != 1 or r["failed"]:
            raise RuntimeError(f"{len(r['roots'])} roots, {len(r['failed'])} failed solves")
        return r["roots"][0]


def solid_square_eta(phi2, n=2001):
    """Effectiveness factor of a homogeneous square of side 1 with c = 1 on its sides (series)."""
    m = np.arange(1, n, 2) * np.pi
    a = np.sqrt(phi2 + m * m)
    f = 8.0 / m ** 2
    return float(np.sum(f * (1 - phi2 / a ** 2 * (1 - 2 / a * np.tanh(a / 2)))) + 1.0 - f.sum())


# -- the drawn curves and the printed numbers ------------------------------------------------------

def eta_curve(net, law, phis, half=(True, True), levels=(1, 2, 4), **defect):
    """Effectiveness factor of a fixed network at the printed moduli ``phis``: Richardson limits, or one grid."""
    _, kw = case(law, 1.0, half)
    pellets = {k: Pellet(*net, level=k, **kw, **defect) for k in levels}
    eta = []
    for phi in phis:
        phi2, _ = case(law, phi, half)
        if len(levels) == 1:
            y = pellets[levels[0]].solve(phi2)["Y"]
        else:
            y = float(observed_orders(lambda k: pellets[k].solve(phi2)["Y"], levels)["extrapolated"])
        eta.append(y / (phi2 * catalyst(net)))
    return np.array(eta)


def deviations(phis, model, phi_read, read):
    """log10(model / read) at the read moduli; cubic spline through the model in log-log."""
    s = CubicSpline(np.log10(phis), np.log10(model))
    return s(np.log10(phi_read)) - np.log10(read)


def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(x))))


def optimised_eta(kind, gen, law, phi_star, half=(True, True), level=2, levels=(1, 2, 4), **defect):
    """Best porosity in the class ``kind`` ('ss' or 'uni') and its yield and effectiveness factor."""
    phi2, kw = case(law, phi_star, half)
    kw.update(defect)

    def make(e):
        return self_similar(e, gen) if kind == "ss" else uniform(e, 2 ** gen - 1)

    e = best_porosity(make, phi2, kw, level=level)
    y = extrapolated(make(e), phi2, kw, levels)["Y"]
    return {"eps": e, "Y": y, "eta": y / (phi2 * (1 - e))}


def largest_gain_at_equal_porosity(law, eps=0.58, gen=5, lo=5.0, hi=200.0, n_scan=7, **defect):
    """Largest yield ratio self-similar / uniform over the modulus, and where it lies."""
    _, kw = case(law, 1.0)
    kw.update(defect)
    nets = self_similar(eps, gen), uniform(eps, 2 ** gen - 1)
    a, b = (Pellet(*net, **kw) for net in nets)

    def f(x):
        phi2, _ = case(law, 10 ** x)
        return a.solve(phi2)["Y"] / b.solve(phi2)["Y"]

    xs = np.linspace(np.log10(lo), np.log10(hi), n_scan)
    k = one_maximum([f(x) for x in xs])
    r = minimize_scalar(lambda x: -f(x), bounds=(xs[k - 1], xs[k + 1]), method="bounded", options={"xatol": 2e-3})
    phi2, _ = case(law, 10 ** r.x)
    y = [extrapolated(net, phi2, kw, (0.5, 1, 2))["Y"] for net in nets]
    return {"gain": y[0] / y[1], "phi": float(10 ** r.x)}


def inset_fit(net, start_px, end_px):
    """Edges of the drawn pores fitted by offset, scale and line width; rms in pixels."""
    w, b = net
    hi = np.cumsum(w) + np.cumsum(b[:-1])
    lo, one = hi - w, np.ones(len(w))
    A = np.column_stack([np.concatenate([one, one]), np.concatenate([lo, hi]), np.concatenate([-one, one])])
    y = np.concatenate([start_px, end_px])
    z = np.linalg.lstsq(A, y, rcond=None)[0]
    return rms(A @ z - y)


def drawn_network(start, end, pixel):
    """Network from drawn pore edges: one pixel of line width removed, both halves averaged."""
    w, c = end - start - pixel, 0.5 * (start + end)
    w, c = 0.5 * (w + w[::-1]), 0.5 * (c + 1 - c[::-1])
    edges = np.concatenate([[0.0], np.column_stack([c - w / 2, c + w / 2]).ravel(), [1.0]])
    return w, np.diff(edges)[0::2]


def pore_orders(net):
    """All mirror-symmetric orders of the pores of ``net`` with its widest pore in the centre."""
    w, b = net
    m = len(w) // 2
    first = sorted(set(permutations([round(x, 13) for x in w[:m]])))
    return [(np.concatenate([p, [w[m]], p[::-1]]), b) for p in first]


def equal_catalyst(c, front):
    """Yield of the best network with the catalyst content of the best self-similar one, over the latter's."""
    s = catalyst(c["nets"]["ss"])
    net = front.network(s / front.s0)
    r = extrapolated(net, c["phi2"], c["kw"])
    return {"ratio": r["Y"] / c["ss"]["Y"], "eta_ratio": r["Y"] / (c["phi2"] * catalyst(net)) / c["ss"]["eta"]}


def uniform_with_eta(c):
    """Uniform network, more porous than the best one, with the effectiveness factor of the best network."""
    phi2, kw, gen = c["phi2"], c["kw"], c["gen"]

    def eta(net):
        return Pellet(*net, level=2, **kw).solve(phi2)["eta"]

    target = eta(c["nets"]["best"])
    r = find_roots(lambda e: eta(uniform(e, 2 ** gen - 1)) - target, c["uni"]["eps"], 0.95, n_scan=6, xtol=1e-6)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{len(r['roots'])} roots")
    e = r["roots"][0]
    return {"eps": e, "Y": extrapolated(uniform(e, 2 ** gen - 1), phi2, kw)["Y"]}


def check_rows(C, gains, fig4):
    """The page's value for every row of ``data/check_values.csv``.

    ``C`` holds ``compare`` for the three laws at phi* = 100, ``gains`` the largest gains at equal porosity and
    ``fig4[tag][DK]`` the effectiveness factors at phi* = 10 and 100 for the two networks of Fig. 4.
    """
    out = {}
    w, b = self_similar(0.58, 5)
    out["lambda_eps0.58_5gen"] = w[15] / w[7]
    for k, i in enumerate((15, 7, 3, 1, 0)):
        out[f"d{k}_over_L_eps0.58_5gen"] = w[i]
    out["block_over_L_eps0.58_5gen"], out["uniform_pore_over_L_eps0.58_31"] = b[0], uniform(0.58, 31)[0][0]
    w, b = self_similar(0.5, 4)
    out["lambda_eps0.50_4gen"], out["d0_over_L_eps0.50_4gen"] = w[7] / w[3], w[7]
    for p2 in (10, 100):
        out[f"eta_solid_square_phi2_{p2}"] = solid_square_eta(p2)
    out["eta_infinitely_fast_pores_eps0.81"] = solid_square_eta(4e4 * self_similar(0.81, 4)[1][0] ** 2)
    for DK in (10000, 1000, 100):
        for tag, k in (("uni", "uni"), ("fra", "ss")):
            for phi, e in zip((10, 100), fig4[k][DK]):
                out[f"fig4_{tag}_DK{DK}_phi{phi}_eta"] = e
    for tag, net in (("uni", uniform(0.5, 15)), ("fra", self_similar(0.5, 4))):
        out[f"fig6_{tag}_phi100_Ystar"] = eta_curve(net, (np.inf, 2000.0), [100.0], half=(False, True))[0] * 0.5 * 1e4
    for law, c in C.items():
        o, f, u = c["best"], c["ss"], c["uni"]
        for tag, r in (("opt", o), ("fra", f), ("uni", u)):
            for q, key in (("eps", "eps"), ("eta", "eta"), ("Y", "Ystar")):
                out[f"{law}_{tag}_{key}"] = r[q]
        for tag, r in (("fra", f), ("uni", u)):
            out[f"{law}_yield_opt_over_{tag}"] = o["Y"] / r["Y"]
            out[f"{law}_eta_{tag}_over_opt"] = r["eta"] / o["eta"]
        s = uniform_with_eta(c)
        out[f"{law}_uni_eps_with_eta_opt"] = s["eps"]
        out[f"{law}_uni_with_eta_opt_yield_over_opt"] = s["Y"] / o["Y"]
        out[f"{law}_uni_with_eta_opt_yield_over_own_best"] = s["Y"] / u["Y"]
        y = extrapolated(self_similar(0.9, 4), c["phi2"], c["kw"])["Y"]
        out[f"{law}_fra_eps0.90_eta"], out[f"{law}_fra_eps0.90_Ystar"] = y / (c["phi2"] * 0.1), y
        fine = 2 if law == "mol" else 1.5             # enough for the tolerance of these rows
        yields = [Pellet(*n, level=fine, **c["kw"]).solve(c["phi2"])["Y"] for n in [c["nets"]["ss"]] + pore_orders(c["nets"]["ss"])]
        r = np.array(yields[1:]) / yields[0]
        out[f"{law}_orders_better_than_fra_plus_1"] = int(np.sum(r > 1 + 1e-9)) + 1
        out[f"{law}_orders_best_over_fra"], out[f"{law}_orders_worst_over_fra"] = r.max(), r.min()
        out[f"{law}_orders_median_over_fra"] = np.median(r)
    for law, g in gains.items():
        out[f"{law}_equal_eps_31_largest_yield_ratio"], out[f"{law}_equal_eps_31_phi_at_largest"] = g["gain"], g["phi"]
    return out
