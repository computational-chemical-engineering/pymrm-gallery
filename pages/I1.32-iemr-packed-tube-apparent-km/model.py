"""Packed-tube immobilised-enzyme reactor of Abdul Halim, Szita and Baganz (2013).

Units: mM (mol/m3), s, m; flow rates in uL/min and capacities in mM/min as the paper prints them.
Rates and residence times are per tube volume, the basis of the Lilly-Hornby relation.

Two routes to the outlet of the bed:

- ``BedAndBead``: pymrm, axial convection, film and resolved bead with Michaelis-Menten kinetics.
- ``product``: the exact integral of plug flow with Michaelis-Menten kinetics behind a film (no bead).
"""

from dataclasses import dataclass, replace

import numpy as np
from pymrm import (BlockLayout, ConvFluxTVD, construct_coefficient_matrix, construct_div,
                   construct_grad, newton, upwind, vanleer)
from pymrm.checks import find_roots, observed_orders
from scipy.optimize import least_squares, root
from scipy.stats import t as student_t

FLOWS = np.array([2.0, 5.0, 10.0, 20.0, 30.0])                              # uL/min, p. 572 and Fig. 8
VOLUME = np.pi / 4 * 0.5**2 * 50.0                                          # uL, tube of 500 um x 5 cm (p. 569)
AREA = np.pi / 4 * 500e-6**2                                                # m2
LENGTH = 0.05                                                               # m
FEEDS = {"GA": np.array([50.0, 25.0, 15.0, 10.0]), "ERY": np.array([300.0, 200.0, 100.0, 50.0])}   # mM, p. 573
SERIES = ("GA", "ERY")


def residence_time(flow):
    """Residence time in the empty tube volume, min."""
    return VOLUME / flow


@dataclass(frozen=True)
class Bed:
    """One packed tube: printed geometry, chosen transport properties.

    Attributes
    ----------
    capacity : float
        Reactor capacity C per tube volume, mM/min.
    km : float
        Intrinsic Michaelis constant, mM.
    dp, eps : float
        Bead diameter (m) and bed voidage.
    diff, diff_bead : float
        Diffusivity in the liquid and effective diffusivity in the bead, m2/s.
    nu : float
        Kinematic viscosity, m2/s.
    """

    capacity: float = 12.88
    km: float = 40.0
    dp: float = 1e-4
    eps: float = 0.40
    diff: float = 1e-9
    diff_bead: float = 0.5e-9
    nu: float = 1e-6

    def velocity(self, flow):
        """Superficial velocity, m/s."""
        return flow * 1e-9 / 60 / AREA

    def reynolds(self, flow):
        """Particle Reynolds number with the superficial velocity."""
        return self.velocity(flow) * self.dp / self.nu

    def sherwood(self, flow):
        """Wakao and Funazkri (page A3.4), used here below its range of Re."""
        return 2 + 1.1 * (self.nu / self.diff)**(1 / 3) * self.reynolds(flow)**0.6

    def film(self, flow=None, sherwood=None):
        """Film coefficient times bead surface per tube volume, 1/s."""
        sh = self.sherwood(flow) if sherwood is None else sherwood
        return sh * self.diff / self.dp * 6 * (1 - self.eps) / self.dp

    def thiele(self):
        """First-order Thiele modulus on the bead radius."""
        return self.dp / 2 * np.sqrt(self.capacity / 60 / (1 - self.eps) / (self.km * self.diff_bead))

    def effectiveness(self):
        """First-order effectiveness factor of the sphere."""
        phi = self.thiele()
        return 3 / phi**2 * (phi / np.tanh(phi) - 1)


class BedAndBead:
    """Steady plug flow through a bed of beads, all feeds of a series in one solve.

    The unknowns are ``y = c / feed`` with shape ``(n_z, n_r + 1, n_feed)``: the bead cells and, as
    the last row, the liquid. The feeds do not interact. Axial coordinate and bead radius are scaled
    to one.

    Parameters
    ----------
    bed : Bed
        Kinetics and bead.
    feeds : array_like
        Feed concentrations, mM.
    n_z, n_r : int
        Axial and radial cells.
    limiter : callable
        Limiter of the axial convective flux.
    cell_film : bool
        Defect for the break table: the film condition uses the last bead cell instead of the surface.
    flat_weights : bool
        Defect for the break table: the rate integral of the balance weighs all shells alike.
    """

    # codehealth: allow params -- independent physical inputs or grid options
    def __init__(self, bed, feeds, n_z=160, n_r=8, limiter=vanleer, cell_film=False, flat_weights=False):
        self.bed, self.feeds = bed, np.asarray(feeds, float)
        m = self.feeds.size
        self.layout = BlockLayout({"bead": (n_z, n_r, m), "liquid": (n_z, 1, m)}, axis=1)
        self.r_f = np.linspace(0, 1, n_r + 1)
        z_f = np.linspace(0, 1, n_z + 1)
        self.shape_bead, self.shape_liquid = (n_z, n_r, m), (n_z, 1, m)
        self.div_r = construct_div(self.shape_bead, self.r_f, nu=2, axis=1)     # nu = 2: sphere
        self.div_z = construct_div(self.shape_liquid, z_f, nu=0, axis=0)        # nu = 0: straight tube
        # inlet: c = feed at z = 0; outlet: convection only
        self.convection = ConvFluxTVD(self.shape_liquid, z_f, bc=({"a": 0, "b": 1, "d": 1}, {"outflow": True}),
                                      tvd_limiter=limiter, axis=0)
        # picks the outer face of each bead: rows (n_z, 1, m), columns (n_z, n_r + 1, m)
        faces = np.arange(n_z * (n_r + 1) * m).reshape(n_z, n_r + 1, m)[:, -1:, :].ravel()
        eye = construct_coefficient_matrix(np.ones((n_z, n_r + 1, m)))
        self.outer = eye[faces, :].tocsc()                                      # row selection returns CSR
        self.weight_r = np.full(n_r, 1 / n_r) if flat_weights else np.diff(self.r_f**3)   # volume fractions
        self.film_shift = 0.5 / n_r if cell_film else 0.0

    def _linear(self, flow, film):
        """Constant part of the Jacobian for one flow rate and film coefficient."""
        bed = self.bed
        radius = bed.dp / 2
        # film condition at r = R: Deff dc/dr = kf (Cb - c), so (1/Bi) dc/dx + c = Cb with x = r/R,
        # Bi = kf R / Deff and film = kf 3 (1 - eps) / R; film = inf gives c = Cb
        inverse_biot = 3 * (1 - bed.eps) * bed.diff_bead / (film * radius**2) - self.film_shift
        grad, _, grad_liquid = construct_grad(
            self.shape_bead, self.r_f, bc=({"a": 1, "b": 0, "d": 0}, {"a": inverse_biot, "b": 1, "d": 1}),
            axis=1, shapes_d=(None, self.shape_liquid))
        # liquid: dC/dz* = -tau 3 (1 - eps) Deff / R^2 (dc/dx at the bead surface), z* = z/L
        tau = 60 * residence_time(flow)
        uptake = tau * 3 * (1 - bed.eps) * bed.diff_bead / radius**2
        place = self.layout.place
        return (place(-self.div_r @ grad, "bead", "bead") + place(-self.div_r @ grad_liquid, "bead", "liquid")
                + place(uptake * (self.outer @ grad), "liquid", "bead")
                + place(uptake * (self.outer @ grad_liquid), "liquid", "liquid"))

    def _rate(self, y):
        """Michaelis-Menten rate over feed in the bead, scaled with R^2 / Deff, and its derivative."""
        bed = self.bed
        scale = bed.capacity / 60 / (1 - bed.eps) * (bed.dp / 2)**2 / bed.diff_bead
        denominator = bed.km + self.feeds * y
        return scale * y / denominator, scale * bed.km / denominator**2

    def residual(self, y, linear):
        """Residual and exact Jacobian."""
        bead, liquid = self.layout.view(y, "bead"), self.layout.view(y, "liquid")
        rate, slope = self._rate(bead)
        flux, jac_flux = self.convection(liquid, 1.0)
        g = (linear @ y.ravel()).reshape(y.shape)
        self.layout.add(g, "bead", rate)
        self.layout.add(g, "liquid", self.div_z @ flux.ravel())
        jac = (linear + self.layout.place(construct_coefficient_matrix(slope), "bead", "bead")
               + self.layout.place(self.div_z @ jac_flux, "liquid", "liquid"))
        return g, jac

    def solve(self, flow, film=None):
        """Solve one flow rate.

        Parameters
        ----------
        flow : float
            Flow rate, uL/min.
        film : float, optional
            Film coefficient times surface per tube volume, 1/s; default the Sherwood correlation,
            ``numpy.inf`` for no film resistance.

        Returns
        -------
        dict
            ``product`` (mM, one per feed), ``y`` (state) and ``balance``, the relative gap between
            the substrate lost by the liquid and the rate integrated over the beads.
        """
        film = self.bed.film(flow) if film is None else film
        linear = self._linear(flow, film)
        result = newton(self.residual, np.ones(self.layout.shape), args=(linear,), tol=1e-10, maxfev=50,
                        damping="monotone", bounds=(0.0, np.inf))
        if not result.success:
            raise RuntimeError(f"newton: {result.message}")
        y = result.x
        # the convection-only outlet face carries the value of the last cell
        lost = 1 - self.layout.view(y, "liquid")[-1, 0, :]
        rate, _ = self._rate(self.layout.view(y, "bead"))
        bed = self.bed
        per_tube = 60 * residence_time(flow) * (1 - bed.eps) * bed.diff_bead / (bed.dp / 2)**2
        reacted = per_tube * np.einsum("ijk,j->k", rate, self.weight_r) / y.shape[0]
        return {"product": self.feeds * lost, "y": y, "balance": float(np.abs(reacted / lost - 1).max())}

    def km_app(self, flow, film=None):
        """Apparent Michaelis constant that the paper's fit returns for this bed, mM."""
        return lilly_hornby(self.feeds, self.solve(flow, film)["product"])[0]


def lilly_hornby(feeds, product):
    """The paper's fit at one flow rate: a straight line of P = f [A0] against -ln(1 - f).

    Returns
    -------
    tuple
        Apparent Michaelis constant (minus the slope, mM), the intercept (C V/Q, mM) and the 95 %
        half width of the constant (two degrees of freedom for four feeds).
    """
    x = -np.log1p(-product / feeds)
    dx = x - x.mean()
    slope = (dx * (product - product.mean())).sum() / (dx**2).sum()
    intercept = product.mean() - slope * x.mean()
    rest = product - intercept - slope * x
    dof = feeds.size - 2
    return -slope, intercept, student_t.ppf(0.975, dof) * np.sqrt((rest**2).sum() / dof / (dx**2).sum())


# codehealth: allow params -- independent physical inputs or grid options
def product(feeds, time, capacity, km, film=np.inf):
    """Exact product of plug flow with Michaelis-Menten kinetics behind a film, no bead interior.

    With S the concentration at the bead surface, ``k (A - S) = C S / (Km + S)`` and
    ``dA/dt = -C S / (Km + S)`` integrate to
    ``t = [Km y + S0 - S]/C + [y - ln((Km + S0)/(Km + S))]/k`` with ``y = ln(S0/S)``.
    All arguments broadcast; time in min, capacity in mM/min, film in 1/min.
    """
    a0, time, capacity, km, film = np.broadcast_arrays(*(np.asarray(v, float)
                                                         for v in (feeds, time, capacity, km, film)))
    q = km + capacity / film - a0
    root = np.sqrt(q * q + 4 * a0 * km)
    s0 = np.where(q > 0, 2 * a0 * km / (q + root), (root - q) / 2)              # no cancellation

    def lost(y):
        return -s0 * np.expm1(-y)

    def elapsed(y):
        return (km * y + lost(y)) / capacity + (y + np.log1p(-lost(y) / (km + s0))) / film

    def slope(y):
        s = s0 * np.exp(-y)
        return (km + s) / capacity + km / (km + s) / film

    lo = np.zeros_like(s0)
    hi = time / (km / capacity + km / (km + s0) / film)                         # the slope is never below this
    y = 0.5 * hi
    for _ in range(200):
        g = elapsed(y) - time
        lo, hi = np.where(g < 0, y, lo), np.where(g < 0, hi, y)
        new = y - g / slope(y)
        new = np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
        if np.all(np.abs(new - y) <= 1e-14 * np.abs(new)):
            y = new
            break
        y = new
    s = s0 * np.exp(-y)
    return lost(y) + capacity / film * km * lost(y) / ((km + s0) * (km + s))


# codehealth: allow params -- independent physical inputs or grid options
def film_km_app(series, capacity, km, film, flow, feeds=None):
    """Apparent constant from ``product``: film (1/s) only, no bead.

    Parameters
    ----------
    series : str or None
        Key of ``FEEDS``; not read when ``feeds`` is given.
    capacity, km, film, flow : float
        Capacity (mM/min per tube volume), Michaelis constant (mM), film coefficient (1/s), flow (uL/min).
    feeds : array_like, optional
        Feed concentrations (mM); default ``FEEDS[series]``.
    """
    feeds = FEEDS[series] if feeds is None else np.asarray(feeds, float)
    return lilly_hornby(feeds, product(feeds, residence_time(flow), capacity, km, 60 * film))[0]


def one_root(f, lo, hi, n_scan=24):
    """The single root of ``f`` on a logarithmic scan of the whole range; raises otherwise."""
    found = find_roots(f, lo, hi, n_scan=n_scan, log=True, xtol=1e-13)
    if len(found["roots"]) != 1 or found["failed"]:
        raise RuntimeError(f"{len(found['roots'])} roots, {len(found['failed'])} failed points")
    return found["roots"][0]


# ---------------------------------------------------------------------------------------------------
# Studies: every number of the page as a function of one configuration, so that a break row is one call.

@dataclass(frozen=True)
class Config:
    """Everything the studies depend on: printed values, chosen values and the defects of the break table."""

    capacity_ga: float = 12.88              # mM/min, p. 573
    capacity_ery: float = 0.28              # mM/min, p. 573
    km_ga: float = 40.0                     # mM, CHOSEN intrinsic constant of R1
    km_ery: float = 46.0                    # mM, CHOSEN intrinsic constant of R1
    diff_ga: float = 1e-9                   # m2/s, CHOSEN
    diff_ery: float = 0.75e-9               # m2/s, CHOSEN
    scan_dp: tuple = (45e-6, 100e-6, 165e-6)     # m, the printed range (p. 570) and the base bead
    scan_eps: tuple = (0.26, 0.40)          # CHOSEN
    scan_diff: tuple = (3e-10, 1.5e-9)      # m2/s, CHOSEN
    scan_diff_bead: tuple = (2e-10, 1e-9)   # m2/s, CHOSEN
    scan_km_ga: tuple = (28.0, 40.0, 75.0)  # mM, about the range of Fig. 8
    scan_km_ery: tuple = (46.0, 85.0, 140.0)     # mM, the same
    film_ratios: tuple = (1.0, 0.75**(2 / 3), 0.5)    # film coefficient of ERY over that of GA, CHOSEN
    dp_factor: float = 1.0
    sherwood_factor: float = 1.0
    n_z: int = 160
    n_r: int = 8
    limiter: str = "vanleer"
    cell_film: bool = False
    flat_weights: bool = False
    identity_film: float = np.inf           # 1/s, film in the plug-flow identity
    triangle_shift: float = 0.0             # 1: triangles read at the middle of the bounding box
    reading: str = "used"                   # which reading of the figures: used, fig6 or fig7
    film_law_data: bool = False             # replace the points by those of the fitted film law
    offset: str = "free"                    # "zero" forces the product offset to zero
    subtract_offset: bool = False           # subtract the fitted offsets before the mean rates are taken
    fig8_flow: float = 2.0                  # uL/min, low end of the change of Fig. 8
    bypass_km_factor: float = 1.0
    exact_capacity_factor: float = 1.0      # defect of the exact route only
    protein_ga: float = 0.05                # mg/mL of immobilised enzyme, Fig. 6 caption
    protein_ery: float = 0.4                # mg/mL, the same
    mba_feed: float = 10.0                  # mM methylbenzylamine, p. 572
    companion: float = 1e-12                # relative change of Km in the round-off companion


BASE = Config()
LIMITERS = {"vanleer": vanleer, "upwind": upwind}


def make_bed(cfg, series, **changes):
    """Base bed of one series."""
    ga = series == "GA"
    bed = Bed(capacity=cfg.capacity_ga if ga else cfg.capacity_ery, km=cfg.km_ga if ga else cfg.km_ery,
              diff=cfg.diff_ga if ga else cfg.diff_ery)
    bed = replace(bed, **changes)
    return replace(bed, dp=bed.dp * cfg.dp_factor)


def make_model(cfg, bed, series, **grid):
    """Bed-and-bead model of one series on the grid of the configuration."""
    grid = {"n_z": cfg.n_z, "n_r": cfg.n_r, **grid}
    return BedAndBead(bed, FEEDS[series], limiter=LIMITERS[cfg.limiter], cell_film=cfg.cell_film,
                      flat_weights=cfg.flat_weights, **grid)


def change(model, cfg=BASE):
    """Km(app) at 2 minus that at 30 uL/min with the Sherwood correlation, mM."""
    bed = model.bed
    return tuple(model.km_app(q, cfg.sherwood_factor * bed.film(q)) for q in (2.0, 30.0))


def study_film(cfg, data):
    """R1: film and bead with a textbook film coefficient, base case."""
    out = {}
    for s in SERIES:
        bed = make_bed(cfg, s)
        low, high = change(make_model(cfg, bed, s), cfg)
        out[f"film_{s}_low"], out[f"film_{s}_high"], out[f"film_{s}_change"] = low, high, low - high
        out[f"film_{s}_excess"] = low - bed.km
        # two hand criteria: film resistance and first-order bead resistance, as additions to Km
        out[f"hand_{s}_excess"] = bed.capacity / 60 / bed.film(2.0) + bed.km * bed.thiele()**2 / 15
    low, high = change(make_model(cfg, make_bed(cfg, "GA", dp=105e-6), "GA"), cfg)
    out["film_GA_change_105"] = low - high
    return out


def study_scan(cfg, data):
    """R1: the same over bead size, voidage, both diffusivities and the intrinsic constant."""
    out = {}
    for s, kms in (("GA", cfg.scan_km_ga), ("ERY", cfg.scan_km_ery)):
        rows = []
        for dp in cfg.scan_dp:
            for eps in cfg.scan_eps:
                for diff in cfg.scan_diff:
                    for diff_bead in cfg.scan_diff_bead:
                        for km in kms:
                            bed = make_bed(cfg, s, dp=dp, eps=eps, diff=diff, diff_bead=diff_bead, km=km)
                            low, high = change(make_model(cfg, bed, s), cfg)
                            rows.append((low - high, low - km, bed.effectiveness(), dp, eps, diff, diff_bead, km))
        out[f"scan_{s}"] = rows
        out[f"scan_{s}_change_max"] = max(r[0] for r in rows)
        out[f"scan_{s}_change_min"] = min(r[0] for r in rows)
        out[f"scan_{s}_excess_max"] = max(r[1] for r in rows)
    return out


def study_same_film(cfg, data):
    """R2: the film that gives GA the constants of Fig. 8, applied to ERY; no film resistance at 30 uL/min."""
    fig8 = data["fig8"]
    ga = make_model(cfg, make_bed(cfg, "GA", km=fig8["GA"][-1]), "GA")
    ery = make_model(cfg, make_bed(cfg, "ERY", km=fig8["ERY"][-1]), "ERY")
    free = {"GA": ga.km_app(30.0, np.inf), "ERY": ery.km_app(30.0, np.inf)}
    printed = fig8["GA"] - fig8["GA"][-1]
    low = int(np.flatnonzero(FLOWS == cfg.fig8_flow)[0])
    films, curves = [], {r: [] for r in cfg.film_ratios}
    for i, q in enumerate(FLOWS[:-1]):
        k = one_root(lambda k: ga.km_app(q, k) - free["GA"] - printed[i], 1e-3, 10.0, 8)
        films.append(k)
        for r in cfg.film_ratios:
            curves[r].append(ery.km_app(q, r * k) - free["ERY"])
    needed = films[low]
    out = {"same_film_needed": needed, "same_films": np.array(films), "same_curves": curves,
           "same_free": free, "printed_GA": printed[low], "printed_ERY": fig8["ERY"][low] - fig8["ERY"][-1],
           "capacity_ratio": cfg.capacity_ga / cfg.capacity_ery}
    for name, r in zip(("same", "scaled", "half"), cfg.film_ratios):
        out[f"same_ERY_{name}"] = curves[r][low]
    out["same_ERY_ratio"] = out["printed_ERY"] / max(c[low] for c in curves.values())
    # film only, exact integral: the second route
    base = {s: fig8[s][-1] for s in SERIES}
    capacity = cfg.exact_capacity_factor * cfg.capacity_ga
    k = one_root(lambda k: film_km_app("GA", capacity, base["GA"], k, FLOWS[low]) - base["GA"] - printed[low],
                 1e-3, 1.0)
    out["exact_ERY_scaled"] = film_km_app("ERY", cfg.capacity_ery, base["ERY"], cfg.film_ratios[1] * k,
                                          FLOWS[low]) - base["ERY"]
    out["same_ERY_ga_capacity"] = film_km_app("ERY", cfg.capacity_ga, base["ERY"], cfg.film_ratios[1] * k,
                                              FLOWS[low]) - base["ERY"]
    out["exact_gap_needed"] = abs(needed / k - 1)
    out["exact_gap_ERY"] = abs(out["same_ERY_scaled"] / out["exact_ERY_scaled"] - 1)
    # a film layer thicker in proportion to the protein, on the transaminase beads
    thick = cfg.film_ratios[1] * needed * cfg.protein_ga / cfg.protein_ery
    out["same_ERY_thick"] = ery.km_app(FLOWS[low], thick) - free["ERY"]
    out["protein_ratio"] = cfg.protein_ery / cfg.protein_ga
    out.update(_matched(cfg, base, fig8["GA"][low], FLOWS[low], needed))
    return out


def _matched(cfg, base, target, flow, needed):
    """Film only: what the fit returns with the printed capacity as true rate, and the case that matches it too."""
    tau = residence_time(flow)

    def fit(capacity, film):
        k, b, _ = lilly_hornby(FEEDS["GA"], product(FEEDS["GA"], tau, capacity, base["GA"], 60 * film))
        return k, b / tau

    sol = root(lambda z: np.array(fit(*np.exp(z))) / (target, cfg.capacity_ga) - 1,
               np.log([10.0, 0.008]), tol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    capacity, film = np.exp(sol.x)
    out = {"film_capacity_returned": fit(cfg.capacity_ga, needed)[1], "matched_capacity": capacity,
           "matched_film": film}
    for name, r in zip(("same", "scaled", "half"), cfg.film_ratios):
        out[f"matched_ERY_{name}"] = film_km_app("ERY", cfg.capacity_ery, base["ERY"], r * film, flow) - base["ERY"]
    return out


def study_bound(cfg, data):
    """R2 without kinetics for the first enzyme: the smallest GA film coefficient and the ERY change at it.

    A film passes at most ``1 - exp(-kf a tau)`` of a feed, so the largest measured conversion at 2 uL/min
    bounds ``kf a`` from below. The ERY film is the smallest ratio times that, with no film resistance at
    30 uL/min, the largest line capacity of the ERY series and the worst bead of the scan.
    """
    tau = residence_time(2.0)                                                    # min
    conversion = (points(cfg, data, "GA")[0] / FEEDS["GA"]).max()
    film = -np.log1p(-conversion) / (60 * tau)                                   # 1/s
    capacity = max(cfg.capacity_ery, *(ls[1] for ls in data["lines"]["ERY"]))
    km, ratio = data["fig8"]["ERY"][-1], min(cfg.film_ratios)
    changes = []
    for dp in cfg.scan_dp:
        for diff_bead in cfg.scan_diff_bead:
            e = make_model(cfg, make_bed(cfg, "ERY", km=km, capacity=capacity, dp=dp, diff_bead=diff_bead), "ERY")
            changes.append(e.km_app(2.0, ratio * film) - e.km_app(30.0, np.inf))
    return {"bound_conversion": conversion, "bound_film": film, "bound_capacity": capacity,
            "same_ERY_bound": max(changes)}


SH_CASES = {"GA": ((1e-4, 1e-9), (1.65e-4, 1e-9), (1.65e-4, 3e-10)),
            "ERY": ((1e-4, 0.75e-9), (1.65e-4, 0.75e-9), (1.65e-4, 3e-10))}


def study_sherwood(cfg, data):
    """The Sherwood number at which each conclusion fails; film only, no resistance at 30 uL/min."""
    out = {}
    for s in SERIES:
        capacity = cfg.capacity_ga if s == "GA" else cfg.capacity_ery
        km = data["fig8"][s][-1]
        target = data["fig8"][s][0] - km
        k = one_root(lambda k: film_km_app(s, capacity, km, k, 2.0) - km - target, 1e-6, 10.0)
        beds = [make_bed(cfg, s, dp=dp, diff=diff, km=km) for dp, diff in SH_CASES[s]]
        out[f"film_only_needed_{s}"] = k
        out[f"sh_needed_{s}"] = [k / b.film(sherwood=1.0) for b in beds]
        out[f"sh_needed_{s}_min"], out[f"sh_needed_{s}_max"] = min(out[f"sh_needed_{s}"]), max(out[f"sh_needed_{s}"])
        for sh in (0.1, 0.01):
            out[f"sh_change_{s}_{sh:g}"] = [film_km_app(s, capacity, km, b.film(sherwood=sh), 2.0) - km for b in beds]
    out["sh_change_ERY_max"] = max(out["sh_change_ERY_0.01"])
    return out


def points(cfg, data, series):
    """Product (mM), shape (flow, feed), under the reading and the defects of the configuration."""
    d = data[series]
    p = d[cfg.reading].copy()
    p = np.where(np.isfinite(p), p, d["used"])
    return p + cfg.triangle_shift * d["shift7" if (series == "ERY") != (cfg.reading == "fig6") else "shift6"]


def _fall(feeds, low, high):
    """Fall of the fitted constant between two flow rates and its 95 % half width.

    Each line keeps its own residual variance; the degrees of freedom are those of Welch and Satterthwaite.
    """
    slope, var, dof = [], [], feeds.size - 2
    for p in (low, high):
        k, _, half = lilly_hornby(feeds, p)
        slope.append(k)
        var.append((half / student_t.ppf(0.975, dof))**2)
    combined = sum(var)**2 / sum(v**2 / dof for v in var)
    return slope[0] - slope[1], student_t.ppf(0.975, combined) * np.sqrt(sum(var))


def study_points(cfg, data):
    """The digitised points: own consistency, the paper's fit repeated, mean rates."""
    out = {}
    tau = residence_time(FLOWS)
    for s in SERIES:
        d = data[s]
        y = d["fig7"] + cfg.triangle_shift * d["shift7"]
        out[f"feed_dev_{s}"] = np.abs(y / -np.expm1(-d["fig7_x"]) / FEEDS[s] - 1).max()
        p = points(cfg, data, s)
        lines = np.array([lilly_hornby(FEEDS[s], row) for row in p])
        out[f"lines_{s}"] = lines
        out[f"refit_dev_{s}"] = np.abs(lines[:, 0] / data["fig8"][s] - 1).max()
        capacity = lines[:, 1] / tau
        out[f"line_capacity_{s}"] = capacity
        out[f"capacity_spread_{s}"] = capacity.max() / capacity.min()
        out[f"half_width_{s}"] = lines[:, 2]
        out[f"half_width_{s}_max"], out[f"half_width_{s}_min"] = lines[:, 2].max(), lines[:, 2].min()
        out[f"fall_{s}"], out[f"fall_{s}_half"] = _fall(FEEDS[s], p[0], p[-1])
    out["capacity_end_ratio_GA"] = out["line_capacity_GA"][-1] / out["line_capacity_GA"][0]
    out["feed_dev"] = max(out["feed_dev_GA"], out["feed_dev_ERY"])
    p = points(cfg, data, "ERY")[:, 0]
    if cfg.subtract_offset:
        p = p - fit_model(cfg, data, "ERY", "offset")["constants"][2]
    out["mean_rate"] = p / tau
    out["mean_rate_ratio"] = (p[-1] / tau[-1]) / (p[0] / tau[0])
    out["conversion_300"] = p.max() / 300
    out["conversion_mba"] = p.max() / cfg.mba_feed
    out["increments"] = np.diff(p) / np.diff(tau)
    return out


def _bypass(p, feeds, time):
    b = p[2] / (1 + p[2])                   # fitted as b / (1 - b), positive
    return (1 - b) * product(feeds, time / (1 - b), p[1], p[0])


# name: (predicted product of (constants, feeds, time, flow), starts for GA, starts for ERY)
MODELS = {
    "one": (lambda p, a, t, q: product(a, t, p[1], p[0]), [(40, 13), (100, 20)], [(80, 0.28), (30, 0.2)]),
    "perflow": (lambda p, a, t, q: product(a, t, p[5], p[:5, None]),
                [(75, 64, 45, 39, 27, 13)], [(140, 115, 85, 52, 46, 0.28)]),
    "perflow_capacity": (lambda p, a, t, q: product(a, t, p[5:, None], p[:5, None]),
                         [(75, 64, 45, 39, 27) + (13,) * 5], [(140, 115, 85, 52, 46) + (0.28,) * 5]),
    "film": (lambda p, a, t, q: product(a, t, p[1], p[0], p[2] * q**p[3]),
             [(20, 13, 0.3, 0.4), (40, 13, 1.3, 1.0), (8, 20, 0.2, 0.5)],
             [(40, 0.28, 0.007, 0.4), (80, 0.28, 0.028, 1.0), (16, 0.4, 0.005, 0.5), (13, 0.27, 4e-4, 0.8)]),
    "capacity_perflow": (lambda p, a, t, q: product(a, t, p[1:, None], p[0]), [(50,) + (13,) * 5], [(85,) + (0.28,) * 5]),
    "offset": (lambda p, a, t, q: p[2] + product(a, t, p[1], p[0]), [(300, 50, 0.7), (40, 13, 0.3)],
               [(120, 0.17, 0.06), (80, 0.28, 0.02)]),
    "time": (lambda p, a, t, q: product(a, t + p[2], p[1], p[0]), [(50, 10, 0.3), (120, 13, 0.1)],
             [(90, 0.17, 0.4), (80, 0.28, 0.3)]),
    "capacity_flow": (lambda p, a, t, q: product(a, t, p[1] * q**p[2], p[0]), [(50, 8, 0.3)], [(80, 0.14, 0.3)]),
    "bypass": (lambda p, a, t, q: _bypass(p, a, t), [(40, 13, 0.1), (10, 13, 0.7)], [(80, 0.28, 0.1), (20, 0.28, 0.7)]),
}


# codehealth: allow params -- independent physical inputs or grid options
def fit_points(name, series, p, fixed_km=None, zero_offset=False):
    """Least squares on the logarithm of the 20 products of one series.

    Returns the constants, the rms of the log residuals and AICc = n ln(SSE/n) + 2 K + 2 K (K + 1)/(n - K - 1)
    with K the number of fitted constants plus one for the variance.
    """
    predict, *starts = MODELS[name]
    feeds, flow = np.meshgrid(FEEDS[series], FLOWS)
    time = residence_time(flow)
    log_p = np.log(p)

    def expand(q):
        c = np.exp(q)
        if fixed_km is not None:
            c = np.concatenate([[fixed_km], c])
        if zero_offset:
            c = np.concatenate([c, [0.0]])
        return c

    best = None
    for start in starts[SERIES.index(series)]:
        q0 = np.log(np.asarray(start, float))
        q0 = q0[1:] if fixed_km is not None else q0
        q0 = q0[:-1] if zero_offset else q0
        r = least_squares(lambda q: (np.log(predict(expand(q), feeds, time, flow)) - log_p).ravel(), q0,
                          jac="3-point", x_scale=0.3, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    n, k = p.size, best.x.size + 1
    sse = 2 * best.cost
    constants = expand(best.x)
    model = predict(constants, feeds, time, flow)
    return {"constants": constants, "rms": np.sqrt(sse / n), "model": model, "status": best.status,
            "aicc": n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)}


def fit_model(cfg, data, series, name, **kw):
    """Fit one description under the configuration."""
    p = points(cfg, data, series)
    if cfg.film_law_data:
        p = fit_points("film", series, p)["model"]
    return fit_points(name, series, p, zero_offset=name == "offset" and cfg.offset == "zero", **kw)


def study_fits(cfg, data):
    """R3: the 20 points of each series described in nine ways."""
    out = {"fits": {}}
    for s in SERIES:
        for name in MODELS:
            r = fit_model(cfg, data, s, name)
            if r["status"] <= 0:
                raise RuntimeError(f"fit {s} {name} did not converge")
            out["fits"][s, name] = r
            out[f"{s}_{name}_rms"], out[f"{s}_{name}_aicc"] = r["rms"], r["aicc"]
        r = out["fits"][s, "offset"]
        out[f"{s}_offset"] = r["constants"][2]
        out[f"offset_km_{s}"] = r["constants"][0]
        share = r["constants"][2] / points(cfg, data, s)[-1]                   # of the products at 30 uL/min
        out[f"offset_share_{s}_min"], out[f"offset_share_{s}_max"] = share.min(), share.max()
        kapp = np.array([lilly_hornby(FEEDS[s], row)[0] for row in r["model"]])
        out[f"{s}_offset_kapp"] = kapp
        out[f"{s}_offset_kapp_low"], out[f"{s}_offset_kapp_high"] = kapp[0], kapp[-1]
        out[f"{s}_offset_fall_fraction"] = (kapp[0] - kapp[-1]) / (data["fig8"][s][0] - data["fig8"][s][-1])
        out[f"{s}_offset_step_min"] = -np.diff(kapp).max()
        out[f"{s}_aicc_difference"] = out[f"{s}_offset_aicc"] - out[f"{s}_perflow_aicc"]
    out["ERY_film_over_offset"] = out["ERY_film_rms"] / out["ERY_offset_rms"]
    # ERY with one Km and one C behind the film of the bound (R2) at 2 to 10 uL/min and no film above: of all film
    # coefficients at or above the bound at each flow rate these miss the points least
    conversion = (points(cfg, data, "GA")[0] / FEEDS["GA"]).max()
    film = np.where(FLOWS <= 10, -min(cfg.film_ratios) * np.log1p(-conversion) / residence_time(2.0), np.inf)[:, None]
    log_p, time = np.log(points(cfg, data, "ERY")), residence_time(FLOWS)[:, None]
    r = least_squares(lambda z: (np.log(product(FEEDS["ERY"], time, np.exp(z[1]), np.exp(z[0]), film)) - log_p).ravel(),
                      np.log([80.0, 0.28]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    out["ERY_bound_film_rms"] = np.sqrt(2 * r.cost / log_p.size)
    return out


def study_profile(cfg, data):
    """The offset description with its Michaelis constant held at 100 and at 1000 mM."""
    return {f"{s}_offset_rms_km{km:g}": fit_model(cfg, data, s, "offset", fixed_km=km)["rms"]
            for s in SERIES for km in (100.0, 1000.0)}


def study_readings(cfg, data):
    """AICc of the offset minus that of the paper's reading when all points come from one figure."""
    out = {}
    for s in SERIES:
        for reading in ("fig6", "fig7"):
            c = replace(cfg, reading=reading)
            a, b = fit_model(c, data, s, "offset"), fit_model(c, data, s, "perflow")
            out[f"{s}_{reading}_aicc_difference"] = a["aicc"] - b["aicc"]
    return out


def study_bypass(cfg, data):
    """A part of the flow that meets no enzyme: the fraction that gives each change of Fig. 8."""
    def shift(s, b):
        km = cfg.bypass_km_factor * (cfg.km_ga if s == "GA" else cfg.km_ery)
        capacity = cfg.capacity_ga if s == "GA" else cfg.capacity_ery
        k = [lilly_hornby(FEEDS[s], (1 - b) * product(FEEDS[s], residence_time(q) / (1 - b), capacity, km))[0]
             for q in FLOWS]
        return np.array(k)

    drop = {s: data["fig8"][s][0] - data["fig8"][s][-1] for s in SERIES}
    # scanned in the flow fraction 1 - b that meets the enzyme, down to where that part is fully converted
    lowest = {"GA": residence_time(2.0) * cfg.capacity_ga / cfg.km_ga / 25,
              "ERY": residence_time(2.0) * cfg.capacity_ery / cfg.km_ery / 25}
    part = {s: one_root(lambda g: np.subtract(*shift(s, 1 - g)[[0, -1]]) - drop[s], lowest[s], 0.999, 60)
            for s in SERIES}
    at_ga = shift("GA", 1 - part["GA"])
    ery = shift("ERY", 1 - part["GA"])
    return {"bypass_GA": 1 - part["GA"], "treated_ERY": part["ERY"], "bypass_GA_kapp": at_ga,
            "bypass_ERY_change": ery[0] - ery[-1]}


def study_orders(cfg, data):
    """Convergence of the bed-and-bead model, two definitions, and the identities."""
    base, worst = make_bed(cfg, "GA"), make_bed(cfg, "GA", dp=1.65e-4, diff=3e-10, diff_bead=2e-10)
    ladder_z, ladder_r, ladder_exact = (40, 80, 160, 320), (8, 16, 32), (20, 40, 80, 160)

    def quantities(bed, **grid):
        m = make_model(cfg, bed, "GA", **grid)
        low = m.solve(2.0)["product"]
        return np.array([lilly_hornby(m.feeds, low)[0], low[0]])

    out = {}
    orders = {"axial": [], "radial": []}
    for tag, bed in (("base", base), ("worst", worst)):
        for i, name in enumerate(("Km(app)", "P")):
            z = observed_orders(lambda n: quantities(bed, n_z=n)[i], ladder_z)
            r = observed_orders(lambda n: quantities(bed, n_z=40, n_r=n)[i], ladder_r)
            orders["axial"].append((tag, name, z["values"], z["orders"]))
            orders["radial"].append((tag, name, r["values"], r["orders"]))
    out["orders"] = orders
    for axis, rows in orders.items():
        every = np.concatenate([np.atleast_1d(r[3]) for r in rows])
        out[f"order_{axis}_min"], out[f"order_{axis}_max"] = every.min(), every.max()
    # against the exact integral: a bead without internal resistance (diffusivity 1e-6 m2/s)
    flat = replace(base, diff_bead=1e-6)
    k = flat.film(2.0)
    exact = product(FEEDS["GA"], residence_time(2.0), flat.capacity, flat.km, 60 * k)
    exact = np.array([lilly_hornby(FEEDS["GA"], exact)[0], exact[0]])
    error = np.array([np.abs(quantities(flat, n_z=n) / exact - 1) for n in ladder_exact])
    out["exact_errors"], out["exact_orders"] = error, np.log2(error[:-1] / error[1:])
    out["order_exact_min"], out["order_exact_max"] = out["exact_orders"].min(), out["exact_orders"].max()
    fine = [quantities(flat, n_z=n) for n in ladder_exact[-2:]]
    out["exact_limit_gap"] = np.abs((fine[1] + (fine[1] - fine[0]) / 3) / exact - 1).max()
    # grid error of the quoted change and the round-off companion
    def drop(bed, n):
        return -np.diff(change(make_model(cfg, bed, "GA", n_z=n), cfg))[0]
    d = observed_orders(lambda n: drop(base, n), ladder_z)
    out["change_extrapolated"], out["change_grid_error"] = d["extrapolated"], abs(drop(base, 160) / d["extrapolated"] - 1)
    twin = replace(base, km=base.km * (1 + cfg.companion))
    noise = abs(quantities(twin, n_z=320)[0] - quantities(base, n_z=320)[0] - (twin.km - base.km))
    step = abs(quantities(base, n_z=320)[0] - quantities(base, n_z=160)[0])
    out["roundoff_share"] = noise / step
    out["balance"] = max(make_model(cfg, b, "GA").solve(q)["balance"] for b in (base, worst) for q in (2.0, 30.0))
    out["identity_km"] = max(abs(film_km_app(s, c, km, cfg.identity_film, q) / km - 1) for q in FLOWS
                             for s, c, km in (("GA", cfg.capacity_ga, cfg.km_ga), ("ERY", cfg.capacity_ery, cfg.km_ery)))
    return out


STUDIES = {"film": study_film, "scan": study_scan, "same_film": study_same_film, "bound": study_bound,
           "sherwood": study_sherwood, "points": study_points, "fits": study_fits, "readings": study_readings,
           "profile": study_profile, "bypass": study_bypass, "orders": study_orders}


def run(cfg, data, only=tuple(STUDIES)):
    """Run the named studies and merge their results."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


def prepare(ga, ery, fig8):
    """Data dictionary of the studies from the three tables of ``data/``."""
    data = {"fig8": {s: fig8[fig8.substrate == s].km_app_mM.to_numpy(float) for s in SERIES}}
    for s, table in (("GA", ga), ("ERY", ery)):
        def grid(column, table=table):
            return table[column].to_numpy(float).reshape(FLOWS.size, 4)
        if not (np.array_equal(grid("flow_uL_per_min")[:, 0], FLOWS) and np.array_equal(grid("feed_mM")[0], FEEDS[s])):
            raise ValueError(f"unexpected order of the points of {s}")
        data[s] = {"fig6": grid("product_fig6_mM"), "fig7": grid("product_fig7_mM"), "fig7_x": grid("fig7_abscissa"),
                   "used": grid("product_used_mM")}
        # middle of the bounding box minus centroid of a triangle: 0.10 mM on the axes of Figs. 6a and 7a,
        # the same height on paper on those of Figs. 6b and 7b; negative for a triangle that points down
        unit = 0.10 * (1.0 if s == "GA" else 0.7 / 25)
        by_feed, by_flow = np.zeros((5, 4)), np.zeros((5, 4))
        by_feed[:, 2], by_feed[:, 3] = -unit, unit
        by_flow[2], by_flow[3] = -unit, unit
        data[s]["shift6"], data[s]["shift7"] = by_feed, by_flow
    data["lines"] = {s: [(k, b / t) for (k, b, _), t in
                         ((lilly_hornby(FEEDS[s], row), residence_time(q)) for row, q in zip(data[s]["used"], FLOWS))]
                     for s in SERIES}
    return data


def conversion_limit(bed, feed, flow):
    """Conversion of the bed-and-bead model extrapolated (second order) to zero cell size on both axes."""
    def f(n_z, n_r):
        return BedAndBead(bed, [feed], n_z, n_r).solve(flow)["product"][0] / feed

    axial = [f(n, 8) for n in (320, 640)]
    radial = [f(40, n) for n in (32, 64)]
    return (axial[1] + (axial[1] - axial[0]) / 3) + (radial[1] + (radial[1] - radial[0]) / 3) - f(40, 8)


def check_rows(cfg, results, data):
    """The rows of ``data/check_values.csv`` from the functions of this module."""
    ga, big = make_bed(cfg, "GA"), make_bed(cfg, "GA", dp=1.65e-4)
    ery = make_bed(cfg, "ERY", dp=1.65e-4)
    worst = make_bed(cfg, "GA", dp=1.65e-4, diff=3e-10, diff_bead=2e-10)
    low_km = replace(worst, km=28.0)                    # the row takes the smallest scanned constant
    vmax = {"GA": cfg.capacity_ga / 60, "ERY": cfg.capacity_ery / 60}

    def peclet(bed, q):
        u = bed.velocity(q) / bed.eps
        return u * LENGTH / (bed.diff / 1.4 + 0.5 * u * bed.dp)

    def solve(bed, series, q):
        m = make_model(cfg, bed, series)
        return lilly_hornby(m.feeds, m.solve(q)["product"])

    rows = {"tube_volume_uL": VOLUME, "tau_two_tubes_min_Q1": 2 * VOLUME, "Vmax_GA_mM_per_s": vmax["GA"],
            "Vmax_ERY_mM_per_s": vmax["ERY"], "Sc_base": ga.nu / ga.diff,
            "Km_film_GA_Q2_base_mM": vmax["GA"] / ga.film(2), "Km_film_GA_Q2_dp165_mM": vmax["GA"] / big.film(2),
            "Km_film_GA_drop_dp165_mM": vmax["GA"] / big.film(2) - vmax["GA"] / big.film(30),
            "Km_film_ERY_Q2_dp165_mM": vmax["ERY"] / ery.film(2),
            "thiele_base": ga.thiele(), "eta_base_firstorder": ga.effectiveness(),
            "thiele_worst": low_km.thiele(), "eta_worst_firstorder": low_km.effectiveness(),
            "f_plugflow_A50_Q2": conversion_limit(ga, 50.0, 2.0)}
    for q in (2, 30):
        rows |= {f"tau_tube_min_Q{q}": residence_time(q), f"Re_Q{q}_dp100": ga.reynolds(q),
                 f"Sh_wf_Q{q}_dp100": ga.sherwood(q), f"kfa_Q{q}_base_per_s": ga.film(q),
                 f"Pe_axial_Q{q}_base": peclet(ga, q),
                 f"km_fit_ideal_plugflow_Km40_Q{q}": film_km_app("GA", cfg.capacity_ga, 40.0, np.inf, q)}
        k = solve(ga, "GA", q)
        rows |= {f"km_app_model_base_Q{q}_mM": k[0], f"intercept_model_base_Q{q}_mM": k[1]}
    tam = replace(worst, capacity=cfg.capacity_ery, km=cfg.km_ery)
    w, t = [solve(worst, "GA", q)[0] for q in (2, 30)], [solve(tam, "ERY", q)[0] for q in (2, 30)]
    w75 = [solve(replace(worst, km=75.0), "GA", q)[0] for q in (2, 30)]
    rows |= {"km_app_model_base_drop_mM": rows["km_app_model_base_Q2_mM"] - rows["km_app_model_base_Q30_mM"],
             "km_app_model_worst_Q2_mM": w[0], "km_app_model_worst_drop_mM": w[0] - w[1],
             "km_app_model_worst_Km75_drop_mM": w75[0] - w75[1], "km_app_model_TAm_worst_Q2_mM": t[0],
             "km_app_model_TAm_worst_Q30_mM": t[1], "km_app_model_TAm_worst_drop_mM": t[0] - t[1]}
    for s in SERIES:
        f8 = data["fig8"][s]
        rows |= {f"fig8_km_app_{s}_Q{q:g}_mM": v for q, v in zip(FLOWS, f8)}
        rows[f"km_drop_fig8_{s}_mM"] = f8[0] - f8[-1]
        rows[f"film_kfa_for_{s}_drop_per_s"] = results[f"film_only_needed_{s}"]
        for name in ("one", "offset", "time", "perflow"):
            rows[f"{s}_{name}_rms_log"], rows[f"{s}_{name}_AICc"] = results[f"{s}_{name}_rms"], results[f"{s}_{name}_aicc"]
        rows |= {f"{s}_offset_mM": results[f"{s}_offset"], f"{s}_offset_model_kapp_Q2": results[f"{s}_offset_kapp_low"],
                 f"{s}_offset_model_kapp_Q30": results[f"{s}_offset_kapp_high"]}
    # film only, as in the check route
    k, km = results["film_only_needed_GA"], data["fig8"]["ERY"][-1]
    for name, r in zip(("same", "scaled", "half"), cfg.film_ratios):
        rows[f"ERY_change_under_GA_film_{name}_mM"] = film_km_app("ERY", cfg.capacity_ery, km, r * k, 2.0) - km
    rows["ERY_change_GA_film_and_capacity_mM"] = film_km_app("ERY", cfg.capacity_ga, km, cfg.film_ratios[1] * k, 2.0) - km
    rows["ERY300_mean_rate_ratio"] = results["mean_rate_ratio"]
    return {n: float(v) for n, v in rows.items()}
