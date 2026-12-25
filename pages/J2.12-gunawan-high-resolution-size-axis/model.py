"""Growth schemes on a crystal-size axis for page J2.12 (Gunawan, Fusman and Braatz, 2004).

The printed explicit schemes (Eqs. 10 and 11 with the limiter of Eqs. 6 and 8), the steady state of the
unlimited scheme from a linear solve, the exact solutions, and a steady number balance in pymrm with the
nucleation rate as inflow. Units: sizes in um, times in s, densities in um^-3 um^-1.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import erf

from pymrm import construct_div, newton
from pymrm.convect import ConvFluxTVD, vanleer


@dataclass(frozen=True)
class Crystallizer:
    """Continuous well-mixed crystallizer of Example 4 (Table 8, p. 2747).

    Attributes
    ----------
    G0, B0, tau : float
        Growth rate at zero size (um/s), nucleation rate (um^-3 s^-1), residence time (s).
    gamma, z : float
        Constants of the growth law, Eq. 44: ``G = G0 (1 + gamma L)**z`` with ``z < 1``.
    """

    G0: float = 0.00168
    B0: float = 2e-10
    tau: float = 100.0
    gamma: float = 1.0
    z: float = 0.0

    def __post_init__(self):
        if not (self.G0 > 0 and self.tau > 0 and self.z < 1 and self.gamma > 0 and self.B0 >= 0):
            raise ValueError("needs G0 > 0, tau > 0, gamma > 0, B0 >= 0 and z < 1")

    def growth(self, L):
        """Growth rate, Eq. 44."""
        return self.G0 * (1 + self.gamma * np.asarray(L, float)) ** self.z

    def growth_slope(self, L):
        """Derivative of the growth rate with respect to size."""
        return self.G0 * self.z * self.gamma * (1 + self.gamma * np.asarray(L, float)) ** (self.z - 1)

    def _decay(self, L):
        e = 1 - self.z
        return np.exp((1 - (1 + self.gamma * np.asarray(L, float)) ** e) / (self.G0 * self.tau * self.gamma * e))

    def steady(self, L):
        """Steady density at size ``L``, Eq. 45."""
        return self.B0 / self.growth(L) * self._decay(L)

    def steady_mean(self, L_f):
        """Cell means of Eq. 45 between the faces ``L_f`` (its integral is ``-B0 tau`` times the exponential)."""
        return -self.B0 * self.tau * np.diff(self._decay(L_f)) / np.diff(L_f)


# --------------------------------------------------------------------------------------------------
# the printed explicit schemes
# --------------------------------------------------------------------------------------------------
def limiter(name, theta):
    """Flux limiter ``phi(theta)``; ``hr`` is Eq. 8 (van Leer), ``up`` zero, ``lw`` one (p. 2741)."""
    if name == "hr":
        a = np.abs(theta)
        return (a + theta) / (1 + a)
    if name == "minmod":
        return np.clip(theta, 0, 1)
    if name == "mc":
        return np.maximum(0, np.minimum(np.minimum((1 + theta) / 2, 2), 2 * theta))
    if name in ("up", "lw"):
        return np.full_like(theta, float(name == "lw"))
    raise ValueError(f"unknown limiter {name!r}")


# codehealth: allow params -- physical inputs and numerical settings of one run
def coefficients(eq, growth, slope, h, k, n, term=0.0):
    """Face coefficients of one printed scheme on ``n`` cells.

    The number carried through face ``i`` in one step, over ``h``, is
    ``c f_left + phi (e_right f_right - e_left f_left)``.

    Parameters
    ----------
    eq : {10, 11}
        Printed equation: growth rate at the faces (10) or at the cell centres (11).
    growth, slope : callable
        Growth rate and its derivative.
    h, k : float
        Cell width and time step.
    n : int
        Number of cells.
    term : float
        Multiple of ``-(k/2) G G' f`` added to the flux of Eq. 10; 1 makes it second order.
    """
    L_f = np.arange(n + 1) * h
    if eq == 10:
        nu = growth(L_f) * k / h
        e = 0.5 * nu * (1 - nu)
        return nu - term * 0.5 * k * nu * slope(L_f), e, e
    if eq == 11:
        left, right = growth(L_f - h / 2) * k / h, growth(L_f + h / 2) * k / h
        b = 0.5 * (1 - right)
        return left, b * left, b * right
    raise ValueError("eq is 10 or 11")


# codehealth: allow params -- physical inputs and numerical settings of one run
def advance(f, coef, steps, scheme, fixed=(), source="after", decay=0.0, nuclei=0.0, inflow=None):
    """March densities with a printed scheme; several runs are stacked along the first axis.

    Parameters
    ----------
    f : ndarray, shape (runs, cells)
        Start densities.
    coef : tuple of ndarray, each (runs, cells + 1)
        ``c, e_left, e_right`` of :func:`coefficients`.
    steps : int
        Number of time steps.
    scheme : str
        Name for :func:`limiter`.
    fixed : iterable of (run, face, value)
        Faces on which ``phi`` is set by hand; face 0 is the face at zero size.
    source : {'after', 'old', 'before'}
        Decay and nuclei added after the transport step (p. 2741), decay taken from the density
        before the step, or both added before the step.
    decay : float
        ``k/tau``.
    nuclei : float or ndarray, shape (steps,)
        ``k B0/h``, constant or one value for each step; the nuclei go into the first cell.
    inflow : ndarray, shape (runs,) or (steps, runs), optional
        Density at zero size, constant or one row for each step. No correction term acts on face 0, and the slope in the first cell uses
        this value half a cell away in place of a zero point; the nuclei go into the first cell as
        before. ``None`` keeps the zero points of the paper.
    """
    c, el, er = coef
    f = np.array(f, float)
    ext = np.zeros((f.shape[0], f.shape[1] + 3))   # two zero points below zero size, one repeated cell on top
    linear = scheme in ("up", "lw")
    phi = np.full(c.shape, float(scheme == "lw"))
    theta = np.zeros_like(c)
    fixed = list(fixed)
    for r, i, v in fixed:
        phi[r, i] = v
    if inflow is not None:
        phi[:, 0] = 0.0
    if linear:                                     # constant coefficients: fold phi in once
        a, b = c - phi * el, phi * er
    nuclei = np.broadcast_to(nuclei, steps)
    if inflow is not None:
        inflow = np.broadcast_to(inflow, (steps, f.shape[0]))
    for m in range(steps):
        g = f
        if source == "before":
            g = f * (1 - decay)
            g[:, 0] += nuclei[m]
        ext[:, 2:-1] = g
        ext[:, -1] = g[:, -1]
        if inflow is not None:
            ext[:, 1] = 2 * inflow[m] - g[:, 0]
        if linear:
            flux = a * ext[:, 1:-1] + b * ext[:, 2:]
        else:
            d = ext[:, 1:] - ext[:, :-1]
            theta.fill(0.0)
            np.divide(d[:, :-1], d[:, 1:], out=theta, where=d[:, 1:] != 0)
            phi = limiter(scheme, theta)
            for r, i, v in fixed:
                phi[r, i] = v
            flux = c * ext[:, 1:-1] + phi * (er * ext[:, 2:] - el * ext[:, 1:-1])
        if inflow is not None:
            flux[:, 0] = 0.0
        new = g - (flux[:, 1:] - flux[:, :-1])
        if source == "after":
            new *= 1 - decay
        elif source == "old":
            new -= decay * f
        if source != "before":
            new[:, 0] += nuclei[m]
        f = new
    return f


@dataclass(frozen=True)
class Run:
    """One run of Example 4: a scheme and one reading of the steps that the paper does not print.

    ``phi0`` and ``phi1`` set the limiter value on the face at zero size and on the next face (``None``
    leaves it to the scheme); ``at`` says what a cell value is: ``centre``, ``mean``, ``right`` or ``left``.
    """

    z: float = 0.0
    scheme: str = "hr"
    phi0: float = None
    phi1: float = None
    source: str = "after"
    at: str = "centre"
    eq: int = 10
    term: float = 0.0
    inflow: bool = False


def march_example4(runs, base=Crystallizer(), h=0.01, k=0.01, t=400.0, n=700):
    """March runs of Example 4 from the steady solution (Eq. 45) and compare with it.

    Returns
    -------
    dict
        For each :class:`Run`: ``x`` (sizes), ``f``, ``start``, ``sum`` (sum over the cells of the
        absolute error; divide by the number of cells for the average), and ``m0, m1, m3`` (moments
        over those of the start).
    """
    L_f = np.arange(n + 1) * h
    out, groups = {}, {}
    for r in dict.fromkeys(runs):
        groups.setdefault((r.scheme, r.source, r.inflow), []).append(r)
    steps = int(round(t / k))
    for (scheme, source, inflow), rs in groups.items():
        start, sizes, coef, fixed = [], [], [], []
        for j, r in enumerate(rs):
            cr = replace(base, z=r.z)
            x = {"centre": L_f[1:] - h / 2, "mean": L_f[1:] - h / 2, "right": L_f[1:], "left": L_f[:-1]}[r.at]
            sizes.append(x)
            start.append(cr.steady_mean(L_f) if r.at == "mean" else cr.steady(x))
            coef.append(coefficients(r.eq, cr.growth, cr.growth_slope, h, k, n, r.term))
            fixed += [(j, i, v) for i, v in ((0, r.phi0), (1, r.phi1)) if v is not None]
        start = np.array(start)
        f = advance(start, tuple(np.array(c) for c in zip(*coef)), steps, scheme, fixed, source,
                    k / base.tau, k * base.B0 / h, np.full(len(rs), base.B0 / base.G0) if inflow else None)
        for r, x, f0, f1 in zip(rs, sizes, start, f):
            e = np.abs(f1 - f0)
            if not e[-1] <= 1e-10 * e.sum():
                raise RuntimeError("the size axis is too short for this run")
            out[r] = dict(x=x, f=f1, start=f0, sum=e.sum(),
                          **{f"m{m}": (f1 * x ** m).sum() / (f0 * x ** m).sum() for m in (0, 1, 3)})
    return out


# codehealth: allow params -- physical inputs and numerical settings of one run
def error_history(cases, base, h, k, times, n):
    """Summed absolute error of Example 4 at several end times (centre values, decay after the step).

    ``cases`` maps a label to ``(z, scheme)`` and ``times`` is increasing. Returns a dict from end time to
    ``{label: sum over the cells}``.
    """
    x = (np.arange(n) + 0.5) * h
    out = {float(t): {} for t in times}
    for scheme in dict.fromkeys(s for _, s in cases.values()):
        labels = [q for q, (_, s) in cases.items() if s == scheme]
        crs = [replace(base, z=cases[q][0]) for q in labels]
        coef = tuple(np.array(c) for c in zip(*(coefficients(10, cr.growth, cr.growth_slope, h, k, n) for cr in crs)))
        start = np.array([cr.steady(x) for cr in crs])
        f, done = start, 0
        for t in times:
            steps = int(round(t / k))
            f = advance(f, coef, steps - done, scheme, decay=k / base.tau, nuclei=k * base.B0 / h)
            done = steps
            out[float(t)].update(zip(labels, np.abs(f - start).sum(axis=1)))
    return out


# codehealth: allow params -- physical inputs and numerical settings of one run
def march(cr, f_start, h, k, t, scheme="hr", face="inflow", eq=10, nucleation=None):
    """March any crystallizer with a printed scheme and a stated treatment of the face at zero size.

    Parameters
    ----------
    cr : Crystallizer
        Growth law, nucleation rate and residence time. The growth rate at zero size must be above zero.
    f_start : array_like, shape (cells,)
        Start densities.
    h, k, t : float
        Cell width, time step and end time.
    scheme : str
        Name for :func:`limiter`.
    face : {'inflow', 'closed', 'zero points'}
        The nuclei go into the first cell in all three.
        ``inflow``: no correction term on the face, and ``B0/G(0)`` as the density there for the slope
        in the first cell.
        ``closed``: no correction term on the face (``phi = 0``), zero densities below zero size.
        ``zero points``: zero densities below zero size and ``phi`` from the scheme, as in the paper.
    eq : {10, 11}
        Printed equation.
    nucleation : callable, optional
        Nucleation rate as a function of time, in place of the constant ``cr.B0``. The nuclei of a step
        use its value halfway the step, the density ``B0/G(0)`` its value at the start of the step.
    """
    f_start = np.asarray(f_start, float)
    n = f_start.size
    if not (h > 0 and k > 0 and t > 0):
        raise ValueError("needs h > 0, k > 0 and t > 0")
    if face not in ("inflow", "closed", "zero points"):
        raise ValueError("face is 'inflow', 'closed' or 'zero points'")
    if cr.growth([0.0, n * h]).max() * k / h > 1 + 1e-12:
        raise ValueError("the largest Courant number is above 1 (Eq. 24)")
    if k >= cr.tau:
        raise ValueError("the time step must be shorter than the residence time")
    steps = int(round(t / k))
    if steps < 1 or abs(steps * k - t) > 1e-9 * t:
        raise ValueError("t must be a whole number of time steps")
    now, halfway = cr.B0, cr.B0
    if nucleation is not None:
        now = np.array([nucleation(m * k) for m in range(steps)], float)
        halfway = np.array([nucleation((m + 0.5) * k) for m in range(steps)], float)
        if min(now.min(), halfway.min()) < 0:
            raise ValueError("the nucleation rate must not be negative")
    coef = tuple(c[None, :] for c in coefficients(eq, cr.growth, cr.growth_slope, h, k, n))
    return advance(f_start[None, :], coef, steps, scheme, [(0, 0, 0.0)] if face == "closed" else [], "after",
                   k / cr.tau, k * halfway / h, np.reshape(now / cr.G0, (-1, 1)) if face == "inflow" else None)[0]


# --------------------------------------------------------------------------------------------------
# steady state of the unlimited scheme with the source of the paper: a linear solve
# --------------------------------------------------------------------------------------------------
# codehealth: allow params -- physical inputs and numerical settings of one run
def unlimited_steady(cr, nu0, h, phi0=1.0, L_max=8.0):
    """Number held at steady state over ``B0 tau`` for Eq. 10 with ``phi = 1`` and ``phi0`` at zero size.

    ``nu0`` is the Courant number at zero size. Solves the fixed point of one step directly.
    """
    n = int(round(L_max / h))
    k = nu0 * h / cr.G0
    keep = 1 - k / cr.tau
    c, e, _ = coefficients(10, cr.growth, cr.growth_slope, h, k, n)
    e = e.copy()
    e[0] *= phi0
    band = np.zeros((3, n))
    band[1] = 1 - keep * (1 - (c[1:] - e[1:]) + e[:-1])
    band[1, -1] += keep * e[-1]                    # the last point repeats the last cell
    band[0, 1:] = keep * e[1:-1]
    band[2, :-1] = -keep * (c[1:-1] - e[1:-1])
    rhs = np.zeros(n)
    rhs[0] = k * cr.B0 / h
    f = solve_banded((1, 1), band, rhs)
    return f.sum() * h / (cr.B0 * cr.tau), f[0] / (cr.B0 / cr.G0)


def excess_factor(nu0):
    """Limit of :func:`unlimited_steady` for a fine grid with the face at zero size open."""
    return 2 / (1 + nu0)


# --------------------------------------------------------------------------------------------------
# CHOSEN test problems: order for size-dependent growth, and a box seed
# --------------------------------------------------------------------------------------------------
LAWS = {  # growth rate, its slope, and the start size of a crystal that has size L at time t
    "linear": (lambda L: 0.5 * (1 + L), lambda L: 0.5 + 0 * L, lambda L, t: (1 + L) * np.exp(-0.5 * t) - 1),
    "power": (lambda L: (1 + L) ** 0.3, lambda L: 0.3 * (1 + L) ** -0.7,
              lambda L, t: np.maximum((1 + L) ** 0.7 - 0.7 * t, 1e-12) ** (1 / 0.7) - 1),
}


# codehealth: allow params -- physical inputs and numerical settings of one run
def smooth_seed(n, eq=10, scheme="lw", law="linear", nu_max=0.9, term=0.0, at="mean", L_max=3.0, t=0.5,
                mean=1.0, sd=0.15, k=None):
    """Error for a Gaussian seed under size-dependent growth, against the characteristics (dimensionless).

    ``nu_max`` is the largest Courant number; a time step ``k``, when given, takes its place.

    Returns
    -------
    tuple
        ``(L1 error, signed error of the first moment, time step)``.
    """
    growth, slope, foot = LAWS[law]
    h = L_max / n
    steps = int(round(t * growth(L_max) / (nu_max * h) if k is None else t / k))
    k = t / steps
    L_f = np.arange(n + 1) * h

    def number_below(L, s):
        return 0.5 * erf((foot(L, s) - mean) / sd / 2 ** 0.5)

    if at == "mean":
        x = L_f[1:] - h / 2
        exact = lambda s: np.diff(number_below(L_f, s)) / h  # noqa: E731
    elif at in ("right", "centre"):                # f_n read as the density at n h, or at the cell centre
        x, d = L_f[1:] - (h / 2 if at == "centre" else 0), 1e-5
        exact = lambda s: (number_below(x + d, s) - number_below(x - d, s)) / (2 * d)  # noqa: E731
    else:
        raise ValueError("at is 'mean', 'right' or 'centre'")
    coef = tuple(c[None, :] for c in coefficients(eq, growth, slope, h, k, n, term))
    e = advance(exact(0.0)[None, :], coef, steps, scheme)[0] - exact(t)
    return np.abs(e).sum() * h, (e * x).sum() * h, k


# codehealth: allow params -- physical inputs and numerical settings of one run
def box_seed(n, scheme, nu, phi0=None, a=0.2, b=0.4, shift=0.4):
    """Box seed of height 1 on ``[a, b]`` moved over ``shift`` at constant growth, cell means.

    Returns a dict with the L1 error, the smallest density, and the relative errors of the number
    and of the third moment (midpoint sums).
    """
    h = 1 / n
    L_f = np.arange(n + 1) * h
    x = L_f[1:] - h / 2
    steps = int(round(shift / (nu * h)))
    nu = shift / (steps * h)

    def exact(s):
        return np.diff(np.clip(L_f, a + s, b + s)) / h

    one = lambda L: np.ones_like(L)  # noqa: E731
    coef = tuple(c[None, :] for c in coefficients(10, one, lambda L: 0 * L, h, nu * h, n))
    f = advance(exact(0.0)[None, :], coef, steps, scheme, [] if phi0 is None else [(0, 0, phi0)])[0]
    e = f - exact(shift)
    third = ((b + shift) ** 4 - (a + shift) ** 4) / 4
    return dict(L1=np.abs(e).sum() * h, min=f.min(), number=e.sum() * h / (b - a), third=(e * x ** 3).sum() * h / third, f=f, x=x)


# codehealth: allow params -- physical inputs and numerical settings of one run
def example1_maximum(eq, lift=1.0, h=1e-4, k=1e-4, t=4.0, n=500, nu0=0.01, G0=0.1):
    """Largest error of Example 1 (Eqs. 25 to 27, Table 1) for Eq. 10 or 11 with the limiter.

    Only the first ``n`` cells are marched: the largest error sits in the smallest sizes. ``lift``
    multiplies the start density.
    """
    v = (np.arange(n) + 0.5) * h
    exact = lambda s: np.exp(-v / nu0 * np.exp(-G0 * s) - G0 * s) / nu0  # noqa: E731
    coef = tuple(c[None, :] for c in coefficients(eq, lambda L: G0 * L, lambda L: G0 + 0 * L, h, k, n))
    f = advance(lift * exact(0.0)[None, :], coef, int(round(t / k)), "hr")[0]
    e = np.abs(f - exact(t))[: n - 50]
    if e.argmax() > n // 4:
        raise RuntimeError("the largest error is not at the smallest sizes")
    return e.max()


# --------------------------------------------------------------------------------------------------
# steady balance in pymrm, nucleation as the inflow
# --------------------------------------------------------------------------------------------------
def central(cc, xc, xd):
    """Linear interpolation to the face as a correction for ``ConvFluxTVD`` (no limiter)."""
    return (1 - cc) * (xd - xc) / (1 - xc)


class SizeBalance:
    """Steady number balance ``d(G f)/dL + f/tau = 0`` with ``G f = B0`` at zero size.

    The unknown is the density over ``B0/G0``; the residual is multiplied by ``tau``, so both are of
    order one near zero size.

    Parameters
    ----------
    cr : Crystallizer
        Growth law, nucleation rate and residence time.
    h, L_max : float
        Cell width and largest size (um).
    scheme : callable
        Limiter of ``ConvFluxTVD``.
    inflow : float
        Density at zero size over ``B0/G0``; 1 is the nucleation rate as inflow.
    first_cell : float
        Share of the nucleation rate put into the first cell as a source (0 with ``inflow=1``).
    distance : float
        Distance from the boundary value to the first cell centre, in cells, for the slope that the
        limiter reads. pymrm's rule is 0.5; 1 is a value one full cell away.
    """

    def __init__(self, cr=Crystallizer(), h=0.01, L_max=6.0, scheme=vanleer, inflow=1.0, first_cell=0.0,
                 distance=0.5):
        n = int(round(L_max / h))
        self.cr, self.h = cr, L_max / n
        self.L_f = np.linspace(0.0, L_max, n + 1)
        self.L_c = 0.5 * (self.L_f[1:] + self.L_f[:-1])
        shape = (n, 1)
        self.G = cr.growth(self.L_f)[:, None]
        self.exact = (cr.steady(self.L_c) * cr.G0 / cr.B0)[:, None]
        if self.exact[-1, 0] > 1e-8:
            raise ValueError(f"L_max = {L_max:g} is too short: the density has not decayed there")
        # left end, L = 0:      G f = B0, that is f/(B0/G0) = inflow (a value, so the normal plays no part)
        # right end, L = L_max: crystals leave the axis with the density of the last cell
        bc = ({"a": 0, "b": 1, "d": inflow}, {"outflow": True})
        faces = self.L_f.copy()
        faces[0] = (0.5 - distance) * self.h
        self.flux = ConvFluxTVD(shape, faces, self.L_c, bc=bc, tvd_limiter=scheme, axis=0)
        self.div = construct_div(shape, self.L_f, nu=0, axis=0)     # nu = 0: size is a Cartesian axis
        from scipy.sparse import eye_array
        self.eye = eye_array(n, format="csc")
        self.src = np.zeros(shape)
        self.src[0] = first_cell * cr.G0 / self.h

    def residual(self, u):
        """Residual times ``tau`` and its exact Jacobian."""
        flux, jac = self.flux(u, self.G)
        tau = self.cr.tau
        res = tau * ((self.div @ flux.ravel()).reshape(u.shape) - self.src) + u
        return res, tau * (self.div @ jac) + self.eye

    def solve(self):
        """Solve from the exact density; returns the solution and its scores."""
        sol = newton(self.residual, self.exact.copy(), tol=1e-12, maxfev=80, damping="monotone")
        if not sol.success:
            raise RuntimeError(f"newton did not converge: {sol.message}")
        u, ex, cr = sol.x[:, 0], self.exact[:, 0], self.cr
        w = self.h / (cr.G0 * cr.tau)
        return dict(L=self.L_c, u=u, f=u * cr.B0 / cr.G0, area=np.abs(u - ex).sum() * self.h * cr.B0 / cr.G0,
                    number=u.sum() * w, m3=(u * self.L_c ** 3).sum() * self.h, nfev=sol.nfev)


# --------------------------------------------------------------------------------------------------
# the check for a reader's own code
# --------------------------------------------------------------------------------------------------
def _expected_number(n0, t, rate, tau, k):
    """Number of crystals after ``t`` from ``dN/dt = rate(t) - N/tau``, exact or in steps ``k``."""
    if k is None:
        kept = np.exp(-t / tau)
        born = quad(lambda s: rate(s) * np.exp(-(t - s) / tau), 0, t, limit=500, epsabs=0, epsrel=1e-10)[0]
        return n0 * kept + born
    steps = int(round(t / k))
    if not 0 < k < tau or steps < 1 or abs(steps * k - t) > 1e-9 * t:
        raise ValueError("needs 0 < k < tau and t a whole number of time steps")
    n = n0
    for m in range(steps):
        n = n * (1 - k / tau) + k * rate((m + 0.5) * k)
    return n


# codehealth: allow params -- physical inputs and numerical settings of one run
def number_balance(f_end, f_start, h, t, nucleation, tau=np.inf, k=None, tail=1e-6, missing=0.01):
    """Number of crystals in a run over the number that nucleation and outflow allow.

    With a well-mixed outflow, growth moves crystals but makes none, so ``dN/dt = B0 - N/tau`` whatever
    the growth law. A result away from 1 means crystals entered or left through a face, or, without
    ``k``, that the time step is not small against ``tau`` (1.03 at ``k/tau = 0.1``, for one residence
    time from an empty vessel). A result of 1 does not show that the distribution is accurate.

    Parameters
    ----------
    f_end, f_start : array_like
        Densities in cells of width ``h`` at the end and at the start.
    h, t : float
        Cell width and elapsed time.
    nucleation : float or callable
        Nucleation rate, crystals per volume and time: a constant or a function of time.
    tau : float
        Residence time; infinite for a batch.
    k : float, optional
        Time step of the run. When given, the expected number is computed with the same steps as
        :func:`march` (decay ``1 - k/tau`` per step), and a run without a leak returns 1 to round-off.
    tail : float
        Largest density allowed in the last cell over the largest density. Above it crystals may have
        left the axis at the large end, and the function raises.
    missing : float
        Share of the expected crystals that may be missing. Above it the function raises, as for a seed
        that has left the axis. Crystals that left and are fewer than this share are not reported.
    """
    f_end, f_start = np.asarray(f_end, float), np.asarray(f_start, float)
    if f_end.ndim != 1 or f_end.shape != f_start.shape:
        raise ValueError("f_end and f_start must be densities on the same cells")
    rate = nucleation if callable(nucleation) else lambda s: float(nucleation)
    if not (h > 0 and t > 0 and tau > 0 and all(rate(s) >= 0 for s in np.linspace(0.0, t, 201))):
        raise ValueError("needs h > 0, t > 0, tau > 0 and a nucleation rate that is not negative between 0 and t")
    if not (np.isfinite(f_end).all() and np.isfinite(f_start).all()):
        raise ValueError("the densities must be finite")
    if abs(f_end[-1]) > tail * np.abs(f_end).max():
        raise ValueError("crystals reach the end of the size axis: extend it, or add their outflow to the balance")
    expected = _expected_number(f_start.sum() * h, t, rate, tau, k)
    if not expected > 0:
        raise ValueError("no crystals are expected: nothing to compare with")
    ratio = f_end.sum() * h / expected
    if ratio < 1 - missing:
        step = ", or the time step is not small against tau (for a run of `march` give k)" if k is None else ""
        raise ValueError(f"only {ratio:.3f} of the expected crystals are on the size axis: some left at the large end or "
                         "through another face" + step)
    return ratio
