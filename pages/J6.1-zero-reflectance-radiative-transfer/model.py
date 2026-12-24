"""Light in a slab of suspended catalyst: zero reflectance against radiative transfer (page J6.1).

Sources. BR: Brucato and Rizzuti, Ind. Eng. Chem. Res. 36 (1997) 4740 (the zero-reflectance model, ZRM).
CA: Cassano and Alfano, Catal. Today 58 (2000) 167 (the radiative transfer equation, Eqs. 32, 33a, 33b,
the phase functions, Eqs. 13, 14, and the coefficients of Fig. 9).

Dimensionless variables: t = beta x (depth), t0 = beta L (optical thickness), omega = sigma/beta (albedo),
share = kappa/beta = 1 - omega, and y_m = 2 pi I(mu_m)/q0 with q0 the light flux that enters at x = 0.
Then g = G/q0 = sum(w y), a flux is sum(w mu y), and LVREA/(q0 beta) = share g.

No plotting and no data loading here. The studies at the end take a :class:`Config` whose fields hold the
page's choices, so that a defect for the break table is one changed field.
"""

import itertools
import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import diags_array, eye_array
from scipy.sparse.linalg import splu
from scipy.special import eval_legendre, expn

from pymrm import (construct_coefficient_matrix, construct_convflux_upwind, construct_div,
                   construct_grad)
from pymrm.checks import find_roots, observed_orders

LN100 = np.log(100.0)
INLETS = ("diff", "col")  # diffuse window (Eq. 33a) and a beam along x (CHOSEN extension)
BRANDS = ("P25", "Aldrich", "Hombikat")
C9_LIMIT = 0.55  # CHOSEN limit on the four plateaus of the headline
READINGS = {"A": "lambda_drawn_nm", "B": "lambda_275_405_nm", "C": "lambda_280_410_nm"}

# ---------------------------------------------------------------- printed numbers of BR (SI, sizes in um)
PRINTED = {
    "rho_tio2": 3000.0, "rho_glass": 2600.0, "path": 0.05,          # kg/m3, kg/m3, m (pp. 4745, 4744)
    "slope_merck": 6.2, "slope_p25": 35.0, "slope_carlo": 95.0,     # m3/kg, minus sign dropped (p. 4745)
    "slope_glass": 0.27, "slope_mix": 0.21,                         # m3/kg (pp. 4745, 4746)
    "size_merck": "4.03", "size_p25": "0.71", "size_carlo": "0.26",  # um (p. 4745)
    "size_glass": "106.8", "size_mix": "137.4", "size_mix_eq15": "137.1",  # um (pp. 4745, 4746)
    "mcrit": "0.3", "mcrit_size": 1e-6, "mcrit_path": 0.03,         # g/L, m, m (p. 4743)
    "sieve_lo": (40.0, 90.0, 125.0, 150.0, 210.0), "sieve_hi": (70.0, 105.0, 150.0, 180.0, 250.0),
    "optical": (77.8, 106.8, 144.0, 154.6, 192.0),                  # um (pp. 4745, 4746)
    "mix_classes": ((90.0, 105.0), (212.0, 250.0)),                 # um (p. 4746)
}


@dataclass(frozen=True)
class Config:
    """The page's choices and inputs. Every break row changes one or two of these fields."""

    shape: float = 2 / 3              # alpha/gamma of a sphere (BR p. 4745)
    optical_from: str = "printed"     # "printed" (BR p. 4745) or "sieve" (sieve means instead)
    mix_slope: float = PRINTED["slope_mix"]
    ns: tuple = (400, 800, 1600)      # cells of the finite-volume ladder
    n_dir: int = 16                   # directions per half range
    n_dir_low: int = 8                # the coarser set of the direction check
    stretch: float = 1.0              # dt/ds of the grid map at both faces; inf: uniform grid
    fv_scatter: float = 1.0           # factor on omega in the finite-volume route only
    omega_none: float = 0.0           # albedo of the "no scattering" check
    phase: str = "iso"                # "iso" (CA Eq. 13), "eq14" (CA Eq. 14) or "hg" (Henyey-Greenstein)
    cosine: float = 0.0               # mean cosine for "hg"
    loadings: tuple = (0.1, 0.25, 0.5)  # g/L (CA Fig. 25)
    thickness: float = 1.2            # cm (CA p. 188)
    p25_as: str = "P25"               # brand whose coefficients stand for P25
    sigma_scale: float = 1.0          # factor on every sigma*
    kappa_p25: float = 1.0            # factor on kappa* of P25
    equal_sigma: bool = False         # gives Aldrich the sigma* of P25
    share: float = None               # overrides kappa/beta wherever P25 is used
    fig27_aldrich: float = None       # overrides the digitised plateau of Aldrich in CA Fig. 27
    simple: str = "zrm"               # "zrm", "kappa_front" (kappa exp(-beta x)) or "kappa" (kappa exp(-kappa x))
    detector_t0: tuple = (0.35, 3.5)  # optical thicknesses of the line seen by a wide detector (CHOSEN)
    detector_share: float = 0.3       # absorption share of the wide-detector fit to BR's points (CHOSEN)
    load_rise: float = 5.0            # loading at the rear over that at the window, linear in depth (CHOSEN)
    load_depth: str = "t"             # depth handed to the modes: "t" (the integral of beta dx) or "x"
    alt_phase: tuple = ("eq14", 0.0)  # phase function of the rerun, with its mean cosine
    hg_cosine: float = 0.5            # mean cosine of the forward-peaked sensitivity (CHOSEN)
    mc_cosine: float = None           # another mean cosine in the Monte Carlo only
    mc_photons: int = 200000          # per case
    wall: float = 0.1                 # part of the light leaving at the window that comes back (CHOSEN sensitivity)
    moved: float = 0.01               # part of sigma* counted as kappa* or the reverse (CHOSEN sensitivity)
    refit_cells: tuple = (0.3, 1.0, 4.0, 16.0)  # optical thickness of CA's sample cell (CHOSEN, not printed)
    cell_inlet: str = "col"           # light on the sample cell: a beam (CA Fig. 7)
    reactor_length: float = 10.0      # cm (CA p. 183)
    front_loss: float = 4.6           # optical thickness of BR's 1 % rule (p. 4742)
    path_cm: float = 5.0              # path of the transmission test (BR Fig. 2)
    limit_share: float = 1e-8         # absorption share from which the limit without absorption is extrapolated
    window: float = 0.02              # kg/m3, lower end of the points used (CHOSEN)
    conc_scale: float = 1.0           # factor on the concentration axis of BR Fig. 3
    mix_classes: tuple = PRINTED["mix_classes"]
    slope_br: float = PRINTED["slope_p25"]
    wavelength: float = 366.0         # nm (BR p. 4744)
    marshak: float = 1 / 6            # gradient coefficient of the P1 face conditions
    marshak_fv: float = None          # the same in the finite-volume P1 route only
    p1_centre: float = 0.5            # place of the unknown in its cell (P1 route)
    p1_ns: tuple = (100, 200, 400)


# ---------------------------------------------------------------- zero-reflectance model (BR)
def optical_size(slope, rho, path=PRINTED["path"], shape=2 / 3):
    """Eq. 17 of BR without its first minus sign: size in um from minus the slope in m3/kg."""
    return 1e6 * path / (rho * shape * slope)


def mean_size(sizes, masses=None):
    """Eq. 15 of BR: the mass-weighted harmonic mean."""
    sizes = np.asarray(sizes, float)
    masses = np.ones_like(sizes) if masses is None else np.asarray(masses, float)
    return masses.sum() / (masses / sizes).sum()


def critical_loading(size, rho, path, shape=2 / 3, thicknesses=4.6):
    """Eq. 7 of BR, kg/m3 (equal to g/L); size and path in m."""
    return thicknesses * rho * size * shape / path


def zrm_absorbed(t0, inlet="col"):
    """Absorbed fraction without scattering: 1 - exp(-t0) (beam, BR Eq. 8) or 1 - 2 E3(t0) (diffuse, the page's)."""
    return -np.expm1(-t0) if inlet == "col" else 1 - 2 * expn(3, t0)


# ---------------------------------------------------------------- directions, phase functions, grid
def directions(n):
    """Double-Gauss nodes and weights, ``n`` per half range, ordered from mu = -1 to 1."""
    x, w = np.polynomial.legendre.leggauss(n)
    mu, w = (x + 1) / 2, w / 2
    return np.concatenate([-mu[::-1], mu]), np.concatenate([w[::-1], w])


def eq14(angle):
    """CA Eq. 14, the diffuse-reflectance phase function; ``angle`` in rad."""
    return 8 / (3 * np.pi) * (np.sin(angle) - angle * np.cos(angle))


def phase_matrix(mu_out, mu_in, kind="iso", cosine=0.0, n_azimuth=400):
    """Azimuth-averaged phase function p(mu_out, mu_in).

    ``"iso"`` is CA Eq. 13, ``"eq14"`` CA Eq. 14 and ``"hg"`` the Henyey-Greenstein form with mean cosine
    ``cosine``, through its Legendre series (CHOSEN by the page, in neither paper).
    """
    a, b = np.asarray(mu_out)[:, None], np.asarray(mu_in)[None, :]
    if kind == "iso":
        return np.ones(np.broadcast_shapes(a.shape, b.shape))
    if kind == "hg":
        return sum((2 * j + 1) * cosine ** j * eval_legendre(j, a) * eval_legendre(j, b) for j in range(32))
    phi = (np.arange(n_azimuth) + 0.5) * np.pi / n_azimuth
    c = (a * b)[..., None] + (np.sqrt(1 - a ** 2) * np.sqrt(1 - b ** 2))[..., None] * np.cos(phi)
    return eq14(np.arccos(np.clip(c, -1, 1))).mean(-1)


def scattering_matrix(mu, w, kind, cosine):
    """(1/2) p(mu_m, mu_n) for diffuse directions, each column scaled so that sum_m w_m p/2 = 1.

    The scaling keeps the number of photons in a scattering event exact on the discrete directions.
    Returns the matrix and the column for a beam at mu = 1.
    """
    p = 0.5 * phase_matrix(mu, np.append(mu, 1.0), kind, cosine)
    p /= w @ p
    return p[:, :-1], p[:, -1]


def tanh_faces(t0, n, stretch=1.0):
    """Faces t0 [1 + tanh(a (2 s - 1))/tanh a]/2, with dt/ds = ``stretch`` at both ends; uniform if stretch >= t0."""
    s = np.linspace(0, 1, n + 1)
    if stretch >= t0:
        return t0 * s
    # dt/ds at the ends is t0 a/(sinh a cosh a) = 2 a t0/sinh(2 a)
    a = one_root(lambda q: np.log(2 * q * t0 / stretch) - np.log(np.sinh(2 * q)), 1e-6, 50)
    return t0 * 0.5 * (1 + np.tanh(a * (2 * s - 1)) / np.tanh(a))


def one_root(f, lo, hi, n_scan=64, xtol=1e-13):
    """The single root of ``f`` on [lo, hi]; raises when the scan finds none, more than one, or a failed point."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one root on [{lo}, {hi}], found {r['roots']}; {r['message']}")
    return r["roots"][0]


# ---------------------------------------------------------------- route 1: finite volumes with pymrm
class SlabRTE:
    """Discrete ordinates on ``n`` finite volumes in depth: one upwind transport operator per direction.

    Unknowns y[i, m] on shape (n, M), depth first, direction last. For a beam one more direction, mu = 1,
    carries the beam and receives no in-scattering.

    ``omega`` is a number or a function of the depth (a composition that varies). ``beta`` is the local extinction
    coefficient per unit of the depth coordinate, 1 when the depth is t itself, or a function of the depth.
    """

    def __init__(self, t0, omega, n, n_dir=16, inlet="diff", phase="iso", cosine=0.0, stretch=1.0, beta=1.0):
        mu, w = directions(n_dir)
        p, p_beam = scattering_matrix(mu, w, phase, cosine)
        block = p * w                                  # block[m, n'] = p(m, n') w_n'/2
        value = 2.0 * (mu > 0)                         # y = 2 for a diffuse window with flux q0
        if inlet == "col":
            mu, w, value = np.append(mu, 1.0), np.append(w, 1.0), np.append(0 * value, 1.0)
            block = np.block([[block, p_beam[:, None]], [np.zeros((1, len(mu)))]])
        self.mu, self.w = mu, w
        m = len(mu)
        self.shape = (n, m)
        self.t_f = tanh_faces(t0, n, stretch)
        t_c = (self.t_f[1:] + self.t_f[:-1]) / 2
        omega, beta = (q(t_c) if callable(q) else np.full(n, q) for q in (omega, beta))
        self.kappa = beta * (1 - omega)                # absorption coefficient per cell
        inward = (mu > 0)[None, :] * 1.0
        # Outward normal. Light that travels to +x enters at t = 0 with y = value (Eq. 33a) and leaves at t0
        # with zero normal gradient; light that travels to -x enters at t0 with y = 0 (Eq. 33b) and leaves at 0.
        bc = ({"a": 1 - inward, "b": inward, "d": value[None, :]},
              {"a": inward, "b": 1 - inward, "d": 0.0})
        self.conv, self.conv_bc = construct_convflux_upwind(self.shape, self.t_f, bc=bc, v=mu[None, :])
        self.div = construct_div(self.shape, self.t_f, nu=0)      # slab
        in_scatter = construct_coefficient_matrix((beta * omega)[:, None, None] * block[None], shape=((n, m, 1), (n, 1, m)))
        self.matrix = self.div @ self.conv + diags_array(np.repeat(beta, m), format="csc") - in_scatter

    def solve(self):
        """One sparse linear solve; absorbed, reflected and transmitted fractions from the face fluxes."""
        bc = self.conv_bc.toarray().ravel()
        y = splu(self.matrix).solve(-(self.div @ bc))
        flux = (self.conv @ y + bc).reshape(-1, len(self.mu)) * self.w     # w mu y on every face
        out, back = self.mu > 0, self.mu < 0
        g = y.reshape(self.shape) @ self.w
        return {"A": self.kappa * np.diff(self.t_f) @ g, "R": -flux[0, back].sum(), "T": flux[-1, out].sum(),
                "inflow": flux[0, out].sum(), "g": g, "t_f": self.t_f, "kappa": self.kappa}


@lru_cache(maxsize=None)
def fv(t0, omega, n, **kw):
    """Cached :class:`SlabRTE` solution."""
    return SlabRTE(t0, omega, n, **kw).solve()


def ladder(t0, omega, ns=(400, 800, 1600), scatter=1.0, **kw):
    """Three levels: Richardson value, self-convergence order and levels of A, R, T, and the worst balance."""
    out = {"levels": {}, "order": {}}
    sol = [fv(t0, scatter * omega, n, **kw) for n in ns]
    for key in "ART":
        study = observed_orders(lambda n: sol[ns.index(n)][key], ns)
        q1, q2, q3 = study["values"]
        out["levels"][key] = (q1, q2, q3)
        out["order"][key] = study["orders"][0]
        out[key] = (8 * q3 - 6 * q2 + q1) / 3          # removes the errors in h and h^2
    out["balance"] = max(abs(s["A"] + s["R"] + s["T"] - s["inflow"]) for s in sol)
    return out


# ---------------------------------------------------------------- route 2: eigenmodes, exact in depth
@lru_cache(maxsize=None)
def _eigen(omega, n, phase, cosine):
    """Eigenmodes of y' = B y and the particular solution z exp(-t) for a beam at mu = 1."""
    mu, w = directions(n)
    p, p_beam = scattering_matrix(mu, w, phase, cosine)
    block = omega * p * w
    lam, vec = np.linalg.eig((block - np.eye(2 * n)) / mu[:, None])
    if np.abs(np.imag(lam)).max() > 0:
        raise RuntimeError("complex eigenvalue in the slab problem")
    # mu y' + y = block y + omega p_beam exp(-t) with y = z exp(-t): (1 - mu) z = block z + omega p_beam
    z = np.linalg.solve(np.diag(1 - mu) - block, omega * p_beam)
    return mu, w, lam.real, vec.real, z


class Modes:
    """The same discrete ordinates, exact in depth: a sum of exponentials (needs omega < 1)."""

    def __init__(self, t0, omega, n_dir=16, inlet="diff", phase="iso", cosine=0.0):
        self.mu, self.w, self.lam, self.vec, z = _eigen(omega, n_dir, phase, cosine)
        self.t0, self.beam = t0, 1.0 if inlet == "col" else 0.0
        self.z = self.beam * z
        out = self.mu > 0
        rows = np.vstack([(self.vec * self._decay(0.0))[out], (self.vec * self._decay(t0))[~out]])
        known = np.concatenate([2.0 * (1 - self.beam) - self.z[out], -self.z[~out] * np.exp(-t0)])
        self.c = np.linalg.solve(rows, known)
        y0, y1 = self.y(0.0), self.y(t0)
        self.R = -(self.w * self.mu * y0)[~out].sum()
        self.T = (self.w * self.mu * y1)[out].sum() + self.beam * np.exp(-t0)
        self.A = 1.0 - self.R - self.T
        self.k = -self.lam[self.lam < 0].max()         # slowest decay, in units of beta

    def _decay(self, t):
        """Each mode scaled to 1 at the face it decays from."""
        return np.exp(np.where(self.lam < 0, self.lam * t, self.lam * (t - self.t0)))

    def y(self, t):
        """Diffuse part of y at depth t."""
        return self.vec @ (self.c * self._decay(t)) + self.z * np.exp(-t)

    def g(self, t):
        """G/q0 at depth t, beam included."""
        return self.w @ self.y(t) + self.beam * np.exp(-t)

    def absorbed_to(self, t, share):
        """Fraction of q0 absorbed between the window and depth t (the modes integrated exactly)."""
        a, b = self._decay(0.0), self._decay(t)
        part = (self.w @ self.vec) * self.c * (b - a) / self.lam
        return share * (part.sum() + (self.w @ self.z + self.beam) * -np.expm1(-t))


def slab(t0, share, inlet="diff", cfg=None, n_dir=None):
    """:class:`Modes` with the directions and the phase function of ``cfg``."""
    cfg = cfg or Config()
    return Modes(t0, 1 - share, n_dir or cfg.n_dir, inlet, cfg.phase, cfg.cosine)


def thick(share):
    """Optical thickness that stands for "any loading": max(40, 24/sqrt(3 share))."""
    return max(40.0, 24 / np.sqrt(3 * share))


def plateau(share, inlet="diff", cfg=None):
    """Absorbed fraction of a slab so thick that no light leaves at the rear."""
    return slab(thick(share), share, inlet, cfg).A


def exponent(share):
    """k/beta of isotropic scattering: (omega/2k) ln[(1+k)/(1-k)] = 1, solved in z = atanh(k)."""
    omega = 1 - share
    return np.tanh(one_root(lambda z: omega * z / np.tanh(z) - 1, 1e-9, 1 / omega + 1e-9))


# ---------------------------------------------------------------- diffusion approximation (P1)
def p1_absorbed(t0, share, a=1 / 6):
    """Closed form of g'' = 3 share g with g/4 - a g' = 1 at t = 0 and g/4 + a g' = 0 at t0 (t0 may be inf)."""
    s = np.sqrt(3 * share)
    if np.isinf(t0):
        return share / (s * (0.25 + a * s))
    x = np.exp(-s * t0)
    m = np.array([[0.25 + a * s, (0.25 - a * s) * x], [(0.25 - a * s) * x, 0.25 + a * s]])
    c1, c2 = np.linalg.solve(m, [1.0, 0.0])
    return share * (c1 + c2) * (1 - x) / s


def p1_fv(t0, share, n, a=1 / 6, centre=0.5):
    """The same slab with construct_grad and construct_div; B1.1's isothermal slab with film conditions."""
    t_f = tanh_faces(t0, n)
    t_c = t_f[:-1] + centre * np.diff(t_f)
    # outward normal: at t = 0, g/4 - a g' = 1 (light enters); at t0, g/4 + a g' = 0 (none enters)
    bc = ({"a": a, "b": 0.25, "d": 1.0}, {"a": a, "b": 0.25, "d": 0.0})
    grad, grad_bc = construct_grad((n, 1), t_f, t_c, bc=bc)
    div = construct_div((n, 1), t_f, nu=0)
    matrix = share * eye_array(n, format="csc") - div @ grad / 3
    g = splu(matrix).solve(div @ grad_bc.toarray().ravel() / 3)
    return share * np.diff(t_f) @ g


# ---------------------------------------------------------------- the digitised coefficients
class Fig9:
    """kappa* and sigma* (cm2/g) of CA Fig. 9, DIGITISED, with the defects of ``cfg`` applied."""

    def __init__(self, table, cfg):
        self.cfg, self.raw = cfg, {}
        for r in table.itertuples():
            self.raw[r.brand, int(r.marker)] = (float(r.kappa_star_cm2_g), float(r.sigma_star_cm2_g))
        p25 = table[table.brand == "P25"].sort_values("marker")
        self.wave = {q: p25[c].to_numpy(float) for q, c in READINGS.items()}
        self.pairs = [(b, m) for b in BRANDS for m in range(1, 11)]

    def __call__(self, brand, marker):
        c, m = self.cfg, marker
        k, _ = self.raw[c.p25_as if brand == "P25" else brand, m]
        s = self.raw["P25" if c.equal_sigma else (c.p25_as if brand == "P25" else brand), m][1]
        return k * (c.kappa_p25 if brand == "P25" else 1.0), s * c.sigma_scale

    def share(self, brand, marker):
        if brand == "P25" and self.cfg.share is not None:
            return self.cfg.share
        k, s = self(brand, marker)
        return k / (k + s)

    def thickness(self, marker, loading):
        """t0 of P25 at this marker, loading in g/L; linear in the loading (CA p. 173)."""
        return sum(self("P25", marker)) * loading * 1e-3 * self.cfg.thickness

    def at(self, wavelength, reading):
        """(kappa*, sigma*) of P25 between two markers, linear in the wavelength."""
        v = np.array([self("P25", m) for m in range(1, 15)])
        return tuple(np.interp(wavelength, self.wave[reading], v[:, i]) for i in (0, 1))


def reading_errors(fig9_meta, fig3_meta, lines_meta):
    """Reading errors from the texts of the provenance sidecars; raises when a text no longer holds them.

    ``kappa`` and ``sigma`` in cm2/g, ``c`` (kg/m3) and ``ln`` for the points of BR Fig. 3, ``c_low`` and
    ``ln_low`` for its overlapping markers below ``low`` kg/m3, ``slope`` in m3/kg for the drawn P25 line.
    """
    num = r"\+-([\d.]*\d)"
    a, b, c = (m["acquisition"]["estimated_error"] for m in (fig9_meta, fig3_meta, lines_meta))
    found = [re.search(pattern, " ".join(text.split())) for pattern, text in (
        (rf"sigma\* {num} cm2/g, kappa\* {num} cm2/g", a),
        (rf"C {num} kg/m3, .*? {num}; .* below ([\d.]+) kg/m3 {num} and {num}", b),
        (rf"about {num} m3/kg on the slope of the P25 line", c))]
    names = ("sigma", "kappa", "c", "ln", "low", "c_low", "ln_low", "slope")
    return dict(zip(names, (float(x) for m in found for x in m.groups()), strict=True))


# ---------------------------------------------------------------- studies
def optical_sizes(cfg):
    """BR's five computed diameters, or the sieve means in their place."""
    if cfg.optical_from == "sieve":
        return (np.array(PRINTED["sieve_lo"]) + np.array(PRINTED["sieve_hi"])) / 2
    return np.array(PRINTED["optical"])


def study_zrm(cfg, data):
    """R1 and the mixture test: BR's printed results from BR's printed slopes."""
    P, out = PRINTED, {}
    size = lambda key, rho: optical_size(P["slope_" + key], P[rho], shape=cfg.shape)
    got = {"merck": size("merck", "rho_tio2"), "p25": size("p25", "rho_tio2"),
           "carlo": size("carlo", "rho_tio2"), "glass": size("glass", "rho_glass"),
           "mix": size("mix", "rho_glass"),
           "mix_eq15": mean_size([np.mean(c) for c in cfg.mix_classes]),
           "mcrit": critical_loading(P["mcrit_size"], P["rho_tio2"], P["mcrit_path"], cfg.shape, cfg.front_loss)}
    margins, count = [], 0
    for key, x in got.items():
        text = P["mcrit" if key == "mcrit" else "size_" + key]
        half = 0.5 * 10.0 ** -len(text.split(".")[1])
        margins.append(1 - abs(x - float(text)) / half)
        count += margins[-1] > 0
        out["zrm_" + key] = x
    # CA p. 183: 212.4 cm3 for a "radius" of 5.2 cm and a length of 10 cm
    out["volume_radius"] = np.pi * 5.2 ** 2 * cfg.reactor_length
    out["volume_diameter"] = np.pi * 2.6 ** 2 * cfg.reactor_length
    out["n_printed"] = len(got)
    out["c1_count"], out["c1_margin"] = count, min(map(abs, margins))
    window = [optical_size(cfg.mix_slope + d, P["rho_glass"], shape=cfg.shape) for d in (0.005, -0.005)]
    sizes = optical_sizes(cfg)
    optical = mean_size([sizes[1], sizes[4]])
    mass_low = np.mean([c[0] for c in cfg.mix_classes])
    inside = [min(x - window[0], window[1] - x) for x in (out["zrm_mix_eq15"], optical)]
    tests = inside + [max(window[0] - mass_low, mass_low - window[1])]
    out.update(c4_window_lo=window[0], c4_window_hi=window[1], c4_optical=optical, c4_mass_low=mass_low,
               c4_mass=np.mean(cfg.mix_classes), c4_count=sum(x > 0 for x in tests), c4_margin=min(map(abs, tests)))
    return out


def study_glass(cfg, data):
    """R2: sieve sizes against the optical sizes that BR computed from the slopes."""
    lo, hi = np.array(PRINTED["sieve_lo"]), np.array(PRINTED["sieve_hi"])
    mid = (lo + hi) / 2
    opt = optical_sizes(cfg)
    fit = lambda x, y: np.polyfit(np.log(x), np.log(y), 1)[0]
    corners = [fit(np.array(c), opt) for c in itertools.product(*zip(lo, hi))]
    leave = [fit(np.delete(mid, i), np.delete(opt, i)) for i in range(5)]
    return {"glass_needed": (opt / hi).max(), "glass_allowed": (opt / lo).min(),
            "c2_ratio": (opt / hi).max() / (opt / lo).min(), "n_corners": len(corners), "c3_max": max(corners), "c3_min": min(corners),
            "c3_centre": fit(mid, opt), "c3_loo_min": min(leave), "c3_loo_max": max(leave)}


def study_ladder(cfg, data):
    """R3: the finite volumes against the eigenmodes at the test condition, six cases."""
    f9, out = Fig9(data["fig9"], cfg), {}
    share = f9.share("P25", 9)
    gaps, orders, exact, balance, cases = [], [], [], [], {}
    for c in cfg.loadings:
        t0 = f9.thickness(9, c)
        for inlet in INLETS:
            kw = dict(n_dir=cfg.n_dir, inlet=inlet, phase=cfg.phase, cosine=cfg.cosine, stretch=cfg.stretch)
            a = ladder(t0, 1 - share, cfg.ns, cfg.fv_scatter, **kw)
            m = slab(t0, share, inlet, cfg)
            gaps += [abs(a[q] / getattr(m, q) - 1) for q in "AR"]
            err = [abs(v - m.A) for v in a["levels"]["A"]]
            orders.append(a["order"]["A"])
            exact += [np.log2(err[0] / err[1]), np.log2(err[1] / err[2])]
            balance.append(a["balance"])
            cases[c, inlet] = dict(t0=t0, fv=a, modes=m, order=orders[-1], exact=exact[-2:],
                                   order_T=a["order"]["T"])
    out.update(c5_gap=max(gaps), c6_order_min=min(orders), c6_order_max=max(orders), c6_exact_min=min(exact),
               c6_exact_max=max(exact), c23_balance=max(balance), cases=cases,
               t0_ratio=cases[cfg.loadings[-1], "col"]["t0"] / LN100, order_T_last=max(cases[cfg.loadings[-1], i]["order_T"] for i in INLETS))
    for c, tag in zip(cfg.loadings, ("low", "mid", "high")):
        for inlet in INLETS:
            m = cases[c, inlet]["modes"]
            out.update({f"T_{q}_{inlet}_{tag}": getattr(m, q) for q in "ART"})
        out["t0_" + tag] = cases[c, "diff"]["t0"]
    return out


def study_directions(cfg, data):
    """Change of A and R between two sets of directions at the test condition."""
    f9 = Fig9(data["fig9"], cfg)
    share, gap = f9.share("P25", 9), []
    for c in cfg.loadings:
        for inlet in INLETS:
            a, b = (slab(f9.thickness(9, c), share, inlet, cfg, n) for n in (cfg.n_dir_low, 2 * cfg.n_dir_low))
            gap += [abs(getattr(a, q) / getattr(b, q) - 1) for q in "AR"]
    return {"c7_gap": max(gap)}


def study_none(cfg, data):
    """The finite volumes without scattering against 1 - exp(-t0) and 1 - 2 E3(t0)."""
    gap = [abs(ladder(t0, cfg.omega_none, cfg.ns, n_dir=cfg.n_dir, inlet=i, stretch=cfg.stretch)["A"]
               / zrm_absorbed(t0, i) - 1) for t0 in (1.0, 5.0) for i in INLETS]
    return {"c8_gap": max(gap)}


def study_plateaus(cfg, data):
    """R4: the plateau of the absorbed fraction for 30 powder-marker pairs, and P25 against Aldrich."""
    f9, out, err = Fig9(data["fig9"], cfg), {}, data["errors"]
    pl = {(b, m, i): plateau(f9.share(b, m), i, cfg) for b, m in f9.pairs for i in INLETS}
    out["plateaus"] = pl
    for m in (8, 9):
        for i in INLETS:
            out[f"p25_m{m}_{i}"], out[f"aldrich_m{m}_{i}"] = pl["P25", m, i], pl["Aldrich", m, i]
        out[f"share_p25_m{m}"] = f9.share("P25", m)
    for m in (7, 10):
        for i in INLETS:
            out[f"p25_m{m}_{i}"] = pl["P25", m, i]
    out["c9_max"], out["c9_min"] = (f(out[f"p25_m{m}_{i}"] for m in (8, 9) for i in INLETS) for f in (max, min))
    for i in INLETS:
        out["c10_" + i] = max(pl[b, m, i] for b, m in f9.pairs)
        corner = max(plateau((f9(b, m)[0] + err["kappa"]) / (sum(f9(b, m)) + err["kappa"] - err["sigma"]), i, cfg)
                     for b, m in f9.pairs)
        out[f"c10_{i}_corner"] = corner
    top = [max(f9.pairs, key=lambda q: pl[(*q, i)]) for i in INLETS]
    out["c10_top"] = top[0] if top[0] == top[1] else None
    out["c10_max"] = max(out["c10_diff"], out["c10_col"])
    out["c10_corner"] = max(out["c10_diff_corner"], out["c10_col_corner"])
    out["c16_gap"] = min(f9("Aldrich", m)[0] - f9("P25", m)[0] for m in (8, 9, 10))
    f27 = data["fig27"].set_index("brand").plateau_tau_A
    out["fig27_ratio"] = f27["P25"] / (cfg.fig27_aldrich or f27["Aldrich"])
    for m in range(6, 11):
        out[f"ratio_m{m}"] = pl["P25", m, "diff"] / pl["Aldrich", m, "diff"]
    return out


def study_causes(cfg, data):
    """R4: how much of ln(A_Aldrich/A_P25) the scattering coefficient carries, both orders of the swap."""
    f9, out = Fig9(data["fig9"], cfg), {}
    part, lnp = [], lambda k, s: np.log(plateau(k / (k + s), "diff", cfg))
    for m in (8, 9, 10):
        (kp, sp), (ka, sa) = f9("P25", m), f9("Aldrich", m)
        total = lnp(ka, sa) - lnp(kp, sp)
        first, last = (lnp(kp, sa) - lnp(kp, sp)) / total, (lnp(ka, sa) - lnp(ka, sp)) / total
        out[f"c17_first_m{m}"], out[f"c17_last_m{m}"] = first, last
        part += [first, last]
    out["c17_min"], out["c17_max"] = min(part), max(part)
    return out


def study_exponent(cfg, data):
    """R5, the decay constant k of the light deep in the slab, 30 pairs."""
    f9 = Fig9(data["fig9"], cfg)
    share = {q: f9.share(*q) for q in f9.pairs}
    k = {q: slab(thick(s), s, "diff", cfg).k for q, s in share.items()}
    closed = max(abs(exponent(s) / k[q] - 1) for q, s in share.items())
    return {"c13_share_over_k": max(share[q] / k[q] for q in k), "c13_k": max(k.values()), "k_gap": closed,
            "k": k}


def study_beam(cfg, data):
    """R5 at markers 8 and 9 of P25, beam: rear loss, 1 % thickness, kappa exponential, local rate."""
    f9, out = Fig9(data["fig9"], cfg), {}
    front = lambda e: e if cfg.simple.startswith("kappa") else 1.0     # LVREA/(q0 beta) of the simple model at t = 0
    for m in (8, 9):
        e = f9.share("P25", m)
        s = lambda t: slab(t, e, "col", cfg)
        out[f"c11_m{m}"] = s(cfg.front_loss).T
        out[f"tau1_m{m}"] = one_root(lambda t: np.log(100 * s(t).T), 2.0, 100.0)
        out[f"c12_m{m}"] = out[f"tau1_m{m}"] / LN100
        t0 = f9.thickness(m, cfg.loadings[-1])
        q = s(t0)
        out[f"c15_wall_m{m}"] = front(e) / (e * q.g(0.0))
        if e < 1:
            r = find_roots(lambda t: e * q.g(t) - front(e) * np.exp(-t), 0.0, t0, n_scan=721)
            out[f"c15_roots_m{m}"] = len(r["roots"])
            if r["roots"]:
                tx = out[f"c15_cross_m{m}"] = r["roots"][0]
                out[f"beyond_m{m}"] = 1 - q.absorbed_to(tx, e) / q.A
                out[f"beyond_zrm_m{m}"] = np.exp(-tx)
    kap = lambda c: zrm_absorbed(e * f9.thickness(9, c)) / s(f9.thickness(9, c)).A - 1
    out["c14_low"], out["c14_high"] = kap(cfg.loadings[0]), kap(cfg.loadings[-1])
    # total absorbed light: the simple model minus the RTE over 30 pairs, three thicknesses and both inlets
    simple = lambda t, x, i: zrm_absorbed(x * t if cfg.simple == "kappa" else t, i)
    out["zrm_excess_min"] = min(simple(t, f9.share(*p), i) - slab(t, f9.share(*p), i, cfg).A
                                for p in f9.pairs for t in (1.0, 5.0, 20.0) for i in INLETS if f9.share(*p) < 1)
    lo, hi = (f([out["c11_m8"], out["c11_m9"]]) for f in (min, max))
    out.update(c11_min=lo, c11_max=hi, c12_min=min(out["c12_m8"], out["c12_m9"]),
               c15_wall_min=min(out["c15_wall_m8"], out["c15_wall_m9"]),
               c15_roots=max(out.get("c15_roots_m8", 0), out.get("c15_roots_m9", 0)))
    return out


def transmitted_no_absorption(t0, inlet="col", cfg=None):
    """T without absorption: the modes need omega < 1, so T(share) is extrapolated linearly from two shares to 0."""
    e = (cfg or Config()).limit_share
    return 2 * slab(t0, e, inlet, cfg).T - slab(t0, 2 * e, inlet, cfg).T


def ceiling(tau, cfg=None):
    """ln T of a beam into the whole forward hemisphere, no absorption."""
    return np.log(transmitted_no_absorption(tau, "col", cfg))


def p25_points(cfg, data):
    """(C, ln T) of BR's P25 points inside the window, as read and with the reading errors that favour CA's sigma*."""
    e = data["errors"]
    pts = [(cfg.conc_scale * c, y) for n, c, y in data["fig3"].itertuples(index=False)
           if n.startswith("P25") and c >= cfg.window]
    corner = [(c - e["c_low"], y - e["ln_low"]) if c < e["low"] else (c - e["c"], y - e["ln"]) for c, y in pts]
    return pts, corner


def study_transmission(cfg, data):
    """R7: BR's P25 points (Fig. 3) against CA's P25 coefficients (Fig. 9), both DIGITISED."""
    f9, out = Fig9(data["fig9"], cfg), {}
    f3 = data["fig3"]
    pts, corner = p25_points(cfg, data)
    # sigma* (cm2/g) for which even the whole hemisphere without absorption passes as little light as measured
    need = lambda c, y: one_root(lambda t: ceiling(t, cfg) - y, 0.01, 400, n_scan=40) / (cfg.path_cm * 1e-3 * c)
    sig = [need(c, y) for c, y in pts]
    err = [need(c, y) for c, y in corner]
    ref = f9("P25", 11)[1]
    out.update(c18_sigma=min(sig), c18_ratio=min(sig) / ref, c18_corner=min(err) / ref, c18_points=len(pts),
               c18_sigma_max=max(sig), narrow=[-y / c for c, y in pts], c18_ref=ref)
    out["narrow_min"], out["narrow_max"] = min(out["narrow"]), max(out["narrow"])
    beta_br = cfg.slope_br / PRINTED["path"] * 10          # m3/kg over m, to cm2/g
    out["beta_br"] = beta_br
    for q in READINGS:
        k, s = f9.at(cfg.wavelength, q)
        e = k / (k + s)
        out[f"c19_{q}"], out[f"c20_{q}"] = (k + s) / beta_br, e
        t0 = cfg.slope_br * 0.1
        out[f"br_line_{q}"] = slab(t0, e, "col", cfg).A
        d = lambda x: f9.at(x, q)[0] - np.interp(x, f9.wave[q][:10],
                                                 [f9("Aldrich", m)[0] for m in range(1, 11)])
        out[f"kappa_cross_{q}"] = one_root(d, f9.wave[q][0], f9.wave[q][8])
    out["br_line_zrm"] = zrm_absorbed(t0)
    out["c19_min"], out["c20_max"] = min(out[f"c19_{q}"] for q in READINGS), max(out[f"c20_{q}"] for q in READINGS)
    p7 = f3[f3.series == "P25 pH 7"]
    out["fit_ph7"] = -(p7.C_kg_m3 @ p7.ln_GL_G0) / (p7.C_kg_m3 @ p7.C_kg_m3) / cfg.conc_scale
    ln = data["lines"]
    for name, tag in (("Degussa P25", "line_p25"), ("Carlo Erba", "line_carlo")):
        q = ln[ln.line == name]
        out[tag] = -(q.C_kg_m3 @ q.ln_GL_G0) / (q.C_kg_m3 @ q.C_kg_m3) / cfg.conc_scale
    return out


def study_hemisphere(cfg, data):
    """R7: mean cosine at which the largest sigma* that fits BR's points is a given part of CA's at marker 11.

    The largest sigma* that fits is r times CA's when the hemisphere without absorption, at r times CA's
    sigma*, touches the first point: no inner root is needed.
    """
    ref = Fig9(data["fig9"], cfg)("P25", 11)[1]

    def cosine(points, ratio):
        def gap(g):
            c1 = replace(cfg, phase="hg", cosine=g)
            return min(ceiling(ratio * ref * c * cfg.path_cm * 1e-3, c1) - y for c, y in points)
        return one_root(gap, 0.0, 0.8, n_scan=9, xtol=1e-10)
    pts, corner = p25_points(cfg, data)
    return {"c18_flip_half": cosine(pts, 0.5), "c18_flip_one": cosine(pts, 1.0),
            "c18_flip_one_corner": cosine(corner, 1.0)}


def study_detector(cfg, data):
    """R7: what a detector that collects the whole forward hemisphere makes of a transmission line.

    ``det_slope_*``: slope through the origin of -ln T against the optical thickness, 1 for a narrow beam, for P25
    at markers 8 and 9. ``fit_*``: rms in ln T of BR's points for one beta* (cm2/g) at a given absorption share.
    """
    f9, out = Fig9(data["fig9"], cfg), {}
    hg = lambda g: replace(cfg, phase="hg", cosine=g)
    t, slope, r2 = np.linspace(*cfg.detector_t0, 10), {}, []
    for tag, c1 in (("iso", cfg), ("hg", hg(cfg.hg_cosine))):
        for m in (8, 9):
            y = np.array([-np.log(slab(v, f9.share("P25", m), "col", c1).T) for v in t])
            slope[tag, m] = (t @ y) / (t @ t)
            r2.append(np.corrcoef(t, y)[0, 1] ** 2)
        out[f"det_slope_{tag}_min"], out[f"det_slope_{tag}_max"] = (f(slope[tag, m] for m in (8, 9)) for f in (min, max))
    out["det_slope_max"], out["det_r2_min"] = max(slope.values()), min(r2)
    c, y = np.array(p25_points(cfg, data)[0]).T
    rms = lambda r: np.sqrt(np.mean(r ** 2))

    def fit(share, c1):
        miss = lambda b: rms([np.log(slab(np.exp(b) * v * cfg.path_cm * 1e-3, share, "col", c1).T) for v in c] - y)
        q = minimize_scalar(miss, bounds=np.log([3e3, 2e5]), method="bounded", options={"xatol": 1e-9})
        return np.exp(q.x), q.fun
    out["fit_narrow"] = rms(y - c * (c @ y) / (c @ c))
    out["fit_beta"], out["fit_wide"] = fit(cfg.detector_share, cfg)
    ca, out["fit_ca_beta"] = max((k / (k + s), k + s) for k, s in (f9.at(cfg.wavelength, q) for q in READINGS))
    out["fit_ca_iso"] = fit(ca, cfg)[1]
    out["fit_ca_hg_beta"], out["fit_ca_hg"] = fit(ca, hg(0.8))
    return out


def study_loading(cfg, data):
    """A loading of P25 that rises linearly with depth: finite volumes in x against the modes in t = int beta dx.

    Marker 9, beam, 0.1 g/L on average. The depth is scaled so that the average of beta is 1. Compared are A, R
    and the light absorbed in the front half of the slab.
    """
    f9 = Fig9(data["fig9"], cfg)
    share, t0 = f9.share("P25", 9), f9.thickness(9, cfg.loadings[0])
    front = 2 / (1 + cfg.load_rise)                    # beta at the window over its average
    beta = lambda x: front * (1 + (cfg.load_rise - 1) * x / t0)
    sol = [SlabRTE(t0, cfg.fv_scatter * (1 - share), n, n_dir=8, inlet="col", beta=beta).solve() for n in cfg.ns]
    half = lambda s: (s["kappa"] * np.diff(s["t_f"]) * s["g"])[:len(s["g"]) // 2].sum()
    q1, q2, q3 = (np.array([s["A"], s["R"], half(s)]) for s in sol)
    m = slab(t0, share, "col", cfg, 8)
    t_half = t0 / 2 * (front * (3 + cfg.load_rise) / 4 if cfg.load_depth == "t" else 1.0)
    exact = np.array([m.A, m.R, m.absorbed_to(t_half, share)])
    return {"loading_gap": np.abs((8 * q3 - 6 * q2 + q1) / 3 / exact - 1).max()}


def smallest_excess(cfg, data, extrapolate=True):
    """Smallest ln T of BR's P25 points minus the hemisphere without absorption, 0.02 to 0.055 kg/m3."""
    ref = Fig9(data["fig9"], cfg)("P25", 11)[1]
    tau = lambda c: ref * c * cfg.path_cm * 1e-3
    top = (lambda t: ceiling(t, cfg)) if extrapolate else (lambda t: np.log(slab(t, cfg.limit_share, "col", cfg).T))
    near = [y - top(tau(c)) for n, c, y in data["fig3"].itertuples(index=False)
            if n.startswith("P25") and 0.02 <= c <= 0.055]
    return min(near), len(near)


def study_limit(cfg, data):
    """What the extrapolation to zero absorption removes, on the check value that shows it most."""
    return {"limit_gap": abs(smallest_excess(cfg, data, False)[0] / smallest_excess(cfg, data)[0] - 1)}


def study_p1(cfg, data):
    """R6: the diffusion approximation, its closed form against the RTE and pymrm against the closed form."""
    f9, out = Fig9(data["fig9"], cfg), {}
    share = lambda b, m: cfg.share if cfg.share is not None else f9.share(b, m)
    err = [p1_absorbed(np.inf, share(b, m), cfg.marshak)
           / (plateau(share(b, m)) if share(b, m) < 1 else 1.0) - 1 for b, m in f9.pairs]
    out["c21_min"], out["c21_max"] = min(err), max(err)
    beam = [p1_absorbed(np.inf, share(b, m), cfg.marshak)
            / (plateau(share(b, m), "col") if share(b, m) < 1 else 1.0) - 1 for b, m in f9.pairs]
    out["p1_beam_min"], out["p1_beam_max"] = min(beam), max(beam)
    e, t0 = f9.share("P25", 9), f9.thickness(9, cfg.loadings[0])
    a = cfg.marshak if cfg.marshak_fv is None else cfg.marshak_fv
    study = observed_orders(lambda n: p1_fv(t0, e, n, a, cfg.p1_centre), cfg.p1_ns)
    q = study["values"]
    exact = p1_absorbed(t0, e, cfg.marshak)
    out["c22_order"] = study["orders"][-1]
    out["c22_exact_order"] = np.log2(abs(q[-2] - exact) / abs(q[-1] - exact))
    out["c22_gap"] = abs((4 * q[-1] - q[-2]) / 3 / exact - 1)
    out["p1_black"] = p1_absorbed(np.inf, 1.0, cfg.marshak)
    out["p1_A"], out["thiele"] = exact, t0 * np.sqrt(3 * e)
    return out


def headline(cfg, data, k_error=0.0, s_error=0.0, factor=1.0, wall=0.0, moved=0.0):
    """Smallest and largest of the four plateaus of the headline: P25, markers 8 and 9, diffuse light and a beam.

    ``moved`` is the part of sigma* that is counted as kappa* instead, with beta* kept.
    """
    f9, v = Fig9(data["fig9"], cfg), []
    for m in (8, 9):
        k, s = f9("P25", m)
        k, s = k + moved * s, s - moved * s
        e = (k + k_error) / (k + k_error + s + s_error)
        a = {i: slab(factor * thick(e), e, i, cfg).A for i in INLETS}
        # a window that sends back the part `wall` of the light that leaves there, spread evenly over all directions
        v += [a[i] + (1 - a[i]) * wall * a["diff"] / (1 - wall * (1 - a["diff"])) for i in INLETS]
    return min(v), max(v)


def study_headline(cfg, data):
    """The headline range at every alternative of the page's choices."""
    hg, err = replace(cfg, phase="hg", cosine=cfg.hg_cosine), data["errors"]
    cases = {"base": headline(cfg, data), "eq14": headline(replace(cfg, phase="eq14"), data),
             "hg": headline(hg, data), "low": headline(cfg, data, -err["kappa"], err["sigma"]),
             "high": headline(cfg, data, err["kappa"], -err["sigma"]),
             "up": headline(cfg, data, moved=cfg.moved), "down": headline(cfg, data, moved=-cfg.moved),
             "wall": headline(cfg, data, wall=cfg.wall), "dirs": headline(replace(cfg, n_dir=cfg.n_dir_low), data),
             "deep": headline(cfg, data, factor=2.0)}
    out = {f"hl_{n}_{q}": v[j] for n, v in cases.items() for j, q in enumerate(("min", "max"))}
    out["hl_numeric"] = max(abs(cases[n][j] / cases["base"][j] - 1) for n in ("dirs", "deep") for j in (0, 1))
    f9 = Fig9(data["fig9"], cfg)
    for m in (8, 9):
        for i in INLETS:
            out[f"hg_m{m}_{i}"] = plateau(f9.share("P25", m), i, hg)
    return out


def study_margins(cfg, data):
    """How far the largest plateau of the headline is from C9_LIMIT: part of sigma* moved, light sent back."""
    top = lambda **kw: headline(cfg, data, **kw)[1] - C9_LIMIT
    return {"sigma_flip": one_root(lambda f: top(moved=f), 0.0, 0.1, n_scan=9, xtol=1e-12),
            "wall_flip": one_root(lambda w: top(wall=w), 0.0, 0.5, n_scan=9, xtol=1e-12)}


def refit_share(cfg, share, cell):
    """Absorption share that keeps CA's two measurements when the phase function becomes that of ``cfg``.

    beta* is kept, and so is the light that leaves a sample cell of optical thickness ``cell`` in the forward
    hemisphere (CA Fig. 7b). ``share`` belongs to isotropic scattering. Returns None when even a powder that
    absorbs nothing sends less light forward: no kappa* >= 0 fits.
    """
    target = Modes(cell, 1 - share, cfg.n_dir, cfg.cell_inlet).T
    if transmitted_no_absorption(cell, cfg.cell_inlet, cfg) < target:
        return None
    return one_root(lambda e: np.log(slab(cell, e, cfg.cell_inlet, cfg).T / target), 1e-8, 0.99, n_scan=7, xtol=1e-14)


def study_refit(cfg, data):
    """The headline when the coefficients change with the phase function: a sensitivity, not a fit to a target.

    ``refit_sim``: kappa* and sigma*(1 - g) kept, beta* not. ``refit_c1`` to ``refit_c4``: beta* and the forward
    light through a sample cell kept, for the optical thicknesses of ``cfg.refit_cells``.
    """
    f9 = Fig9(data["fig9"], cfg)
    pairs = [f9("P25", m) for m in (8, 9)]
    hg = lambda g: replace(cfg, phase="hg", cosine=g)
    # light scattered forward goes deeper: the thickness of "any loading" grows with 1/(1 - g)
    deep = lambda e, i, c1: slab(thick(e) / (1 - c1.cosine), e, i, c1).A
    ends = lambda shares, c1: [f(deep(e, i, c1) for e in shares for i in INLETS) for f in (min, max)]
    sim = lambda g: ends([k / (k + s / (1 - g)) for k, s in pairs], hg(g))
    cell = lambda c1, t: ends([refit_share(c1, k / (k + s), t) for k, s in pairs], c1)
    flip = lambda f, lo, hi: one_root(lambda g: f(g)[1] - C9_LIMIT, lo, hi, n_scan=5, xtol=1e-10)
    out = dict(zip(("refit_sim_min", "refit_sim_max"), sim(cfg.hg_cosine)))
    out["refit_sim_flip"] = flip(sim, 0.0, 0.9)
    alt, rows = replace(cfg, phase="eq14"), []
    for j, t in enumerate(cfg.refit_cells, 1):
        out[f"refit_c{j}_min"], out[f"refit_c{j}_max"] = rows_j = cell(hg(cfg.hg_cosine), t)
        rows += rows_j
        if None not in [refit_share(alt, k / (k + s), t) for k, s in pairs]:
            out[f"refit_eq14_c{j}_min"], out[f"refit_eq14_c{j}_max"] = cell(alt, t)
    out["refit_lo"], out["refit_hi"] = min(rows), max(rows)
    for j, tag in ((0, "lo"), (-1, "hi")):
        out["refit_cell_flip_" + tag] = flip(lambda g: cell(hg(g), cfg.refit_cells[j]), 0.0, 0.2)
    for m, (k, s) in zip((8, 9), pairs):     # the thinnest cell for which Eq. 14 leaves a kappa* >= 0
        gap = lambda t: np.log(transmitted_no_absorption(t, cfg.cell_inlet, alt)
                               / Modes(t, s / (k + s), cfg.n_dir, cfg.cell_inlet).T)
        out[f"refit_eq14_from_m{m}"] = one_root(gap, 0.3, 16.0, n_scan=17, xtol=1e-10)
    return out


def _rerun(alt, data, tag):
    res = run(alt, ("plateaus", "causes", "exponent", "beam", "transmission"), data)
    held, margin = verdicts(res)
    names = ("c9_max", "c10_max", "c11_min", "c12_min", "c13_share_over_k", "c13_k", "c14_low", "c14_high",
             "c15_wall_min", "c17_min", "c17_max", "c18_ratio")
    return {tag + "held": sum(held.values()), tag + "margin": margin, tag + "verdicts": held,
            **{tag + n: res[n] for n in names}}


def study_phase(cfg, data):
    """The verdicts of ``VERDICTS`` rerun with CA's other phase function."""
    return _rerun(replace(cfg, phase=cfg.alt_phase[0], cosine=cfg.alt_phase[1]), data, "alt_")


def study_forward(cfg, data):
    """The same with the CHOSEN forward-peaked (Henyey-Greenstein) phase function."""
    return _rerun(replace(cfg, phase="hg", cosine=cfg.hg_cosine), data, "fwd_")


def study_flip(cfg, data):
    """Mean cosine of a Henyey-Greenstein phase function at which C9 and C10 reach their thresholds."""
    f9 = Fig9(data["fig9"], cfg)

    def cosine(pairs, limit):
        top = lambda g: max(plateau(f9.share(*p), i, replace(cfg, phase="hg", cosine=g)) for p in pairs for i in INLETS)
        return one_root(lambda g: top(g) - limit, 0.0, 0.7, n_scan=15, xtol=1e-10)
    return {"c9_flip": cosine([("P25", 8), ("P25", 9)], C9_LIMIT), "c10_flip": cosine(f9.pairs, 0.75)}


def monte_carlo(t0, share, inlet, kind, cosine, photons, rng):
    """Absorbed fraction by photon tracking: no directions, no averaged phase function, no grid.

    The scattering angle is drawn from the tabulated cumulative distribution of the phase function itself.
    """
    x = np.linspace(-1, 1, 20001)
    p = eq14(np.arccos(x)) if kind == "eq14" else (1 - cosine ** 2) / (1 + cosine ** 2 - 2 * cosine * x) ** 1.5
    cdf = np.append(0.0, np.cumsum((p[1:] + p[:-1]) / 2))
    cdf /= cdf[-1]
    mu = np.sqrt(rng.random(photons)) if inlet == "diff" else np.ones(photons)
    t, absorbed = np.zeros(photons), 0
    while t.size:
        t = t - mu * np.log1p(-rng.random(t.size))
        inside = (t > 0) & (t < t0)
        dies = rng.random(t.size) < share
        absorbed += np.count_nonzero(inside & dies)
        t, mu = t[inside & ~dies], mu[inside & ~dies]
        c, phi = np.interp(rng.random(t.size), cdf, x), 2 * np.pi * rng.random(t.size)
        mu = np.clip(mu * c + np.sqrt((1 - mu ** 2) * (1 - c ** 2)) * np.cos(phi), -1, 1)
    a = absorbed / photons
    return a, np.sqrt(a * (1 - a) / photons)


def study_photons(cfg, data):
    """The eigenmodes with the two anisotropic phase functions against photon tracking and the finite volumes."""
    f9 = Fig9(data["fig9"], cfg)
    share, t0, z, table, gap = f9.share("P25", 9), f9.thickness(9, cfg.loadings[0]), [], [], []
    for j, (kind, g) in enumerate((("eq14", 0.0), ("hg", cfg.hg_cosine))):
        for i in INLETS:
            m = Modes(t0, 1 - share, cfg.n_dir, i, kind, g)
            g_mc = g if cfg.mc_cosine is None else cfg.mc_cosine
            a, se = monte_carlo(t0, share, i, kind, g_mc, cfg.mc_photons, np.random.default_rng([61, j, i == "col"]))
            z.append(abs(a - m.A) / se)
            f = ladder(t0, 1 - share, cfg.ns, cfg.fv_scatter, n_dir=8, inlet=i, phase=kind, cosine=g)["A"]
            gap.append(abs(f / m.A - 1))
            table.append((kind, i, m.A, a, se, f))
    return {"mc_z": max(z), "phase_gap": max(gap), "mc_table": table}


STUDIES = {"zrm": study_zrm, "glass": study_glass, "ladder": study_ladder, "directions": study_directions,
           "none": study_none, "plateaus": study_plateaus, "causes": study_causes, "exponent": study_exponent, "beam": study_beam,
           "transmission": study_transmission, "limit": study_limit,
           "p1": study_p1, "headline": study_headline, "phase": study_phase,
           "forward": study_forward, "flip": study_flip, "photons": study_photons,
           "margins": study_margins, "refit": study_refit, "hemisphere": study_hemisphere,
           "detector": study_detector, "loading": study_loading}


def run(cfg, only, data):
    """Results of the named studies as one dictionary."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


# ---------------------------------------------------------------- verdicts
VERDICTS = {  # claim: (result, lower limit, upper limit), the limits of the claims
    "C9": [("c9_max", None, C9_LIMIT)], "C10": [("c10_max", None, 0.75)], "C11": [("c11_min", 0.05, None)],
    "C12": [("c12_min", 1.5, None)], "C13": [("c13_share_over_k", None, 0.5), ("c13_k", None, 0.9)],
    "C14": [("c14_low", None, -0.2), ("c14_high", 0.5, None)],
    "C15": [("c15_wall_min", 5.0, None), ("c15_roots", 1, 1)],
    "C17": [("c17_min", 0.4, None), ("c17_max", None, 0.95)], "C18": [("c18_ratio", None, 0.5)],
}


def verdicts(res):
    """Which of the verdicts that depend on scattering hold for ``res``, and the smallest relative distance to a limit."""
    held, margin = {}, np.inf
    for c, rules in VERDICTS.items():
        held[c] = True
        for name, lo, hi in rules:
            x = res[name]
            held[c] &= bool((lo is None or x >= lo) and (hi is None or x <= hi))
            if lo != hi:
                margin = min([margin] + [abs(x / v - 1) for v in (lo, hi) if v is not None])
    return held, margin


# ---------------------------------------------------------------- rows of the check table
def check_rows(cfg, B, data):
    """The page's value for every row of data/check_values.csv, from the results ``B`` of all studies."""
    f9, c = Fig9(data["fig9"], cfg), {}
    P = PRINTED
    c.update(zrm_size_merck_um=B["zrm_merck"], zrm_size_p25_um=B["zrm_p25"], zrm_size_carlo_erba_um=B["zrm_carlo"],
             zrm_size_glass_027_um=B["zrm_glass"], zrm_size_mix_021_um=B["zrm_mix"], zrm_mix_sieve_um=B["zrm_mix_eq15"],
             zrm_mix_optical_um=B["c4_optical"], mix_mass_mean_um=B["c4_mass"],
             mix_mass_mean_lowest_corner_um=B["c4_mass_low"], mix_slope_0205_um=B["c4_window_hi"],
             zrm_mcrit_kg_m3=B["zrm_mcrit"], ln_100=LN100, glass_factor_needed_smallest=B["glass_needed"],
             glass_factor_allowed_largest=B["glass_allowed"], glass_exponent=B["c3_centre"],
             glass_exponent_corner_min=B["c3_min"], glass_exponent_corner_max=B["c3_max"],
             glass_exponent_loo_min=B["c3_loo_min"], glass_exponent_loo_max=B["c3_loo_max"])
    for m in (8, 9, 10):
        c[f"share_p25_m{m}"], c[f"share_aldrich_m{m}"] = f9.share("P25", m), f9.share("Aldrich", m)
    for q in READINGS:
        c[f"share_p25_366nm_reading_{q}"] = B[f"c20_{q}"]
        c[f"beta_ratio_366nm_reading_{q}"] = B[f"c19_{q}"]
        c[f"kappa_crossing_nm_reading_{q}"] = B[f"kappa_cross_{q}"]
        c[f"A_col_brucato_line_C0.1_share_{q}"] = B[f"br_line_{q}"]
    c["zrm_A_brucato_line_C0.1"] = B["br_line_zrm"]
    c["zrm_size_from_cassano_beta_um"] = optical_size(0.1 * sum(f9.at(366.0, "A")), P["rho_tio2"], path=1.0)
    e = f9.share("P25", 9)
    for (load, inlet), r in B["cases"].items():
        c[f"T_tau0_C{load}"] = r["t0"]
        for q in "ART":  # the finite volumes, except the transmission at 0.5 g/L (pre-asymptotic)
            c[f"T_{q}_{inlet}_C{load}"] = r["modes"].T if (q == "T" and load == 0.5) else r["fv"][q]
        if load == 0.1:
            for lab, t in (("wall", 0.0), ("mid", r["t0"] / 2), ("back", r["t0"])):
                c[f"T_lvrea_{lab}_{inlet}_C0.1"] = e * r["modes"].g(t)
    t1, t5 = (B["cases"][x, "col"]["t0"] for x in (0.1, 0.5))
    c.update({"T_zrm_A_col_C0.1": zrm_absorbed(t1), "T_zrm_A_diff_C0.1": zrm_absorbed(t1, "diff"),
              "T_kappa_exp_A_col_C0.1": zrm_absorbed(e * t1), "T_kappa_exp_A_col_C0.5": zrm_absorbed(e * t5)})
    named = [("P25", m) for m in (1, 2, 5, 6, 7, 8, 9, 10)] + [("Aldrich", m) for m in range(5, 11)]
    for b, m in named + [("Hombikat", m) for m in (1, 9, 10)]:
        for i in INLETS:
            c[f"plateau_{b}_m{m}_{i}"] = B["plateaus"][b, m, i]
    for i in INLETS:
        c["plateau_max_" + i] = B["c10_" + i]
    for m in (8, 9, 10):
        c[f"scatter_share_swap_first_m{m}"], c[f"scatter_share_swap_last_m{m}"] = B[f"c17_first_m{m}"], B[f"c17_last_m{m}"]
    c["fig27_ratio"] = B["fig27_ratio"]
    for b, m in (("P25", 2), ("P25", 8), ("P25", 9), ("P25", 10), ("Aldrich", 9)):
        c[f"k_over_beta_{b}_m{m}"] = exponent(f9.share(b, m))
        c[f"P1_exponent_{b}_m{m}"] = np.sqrt(3 * f9.share(b, m))
    for m in (8, 9):
        em = f9.share("P25", m)
        s, top = (lambda t: slab(t, em, "col", cfg)), plateau(em, "col", cfg)
        c[f"rear_loss_tau_4.6_P25_m{m}_col"] = B[f"c11_m{m}"]
        c[f"tau_rear_1pct_P25_m{m}_col"] = B[f"tau1_m{m}"]
        c[f"tau_99pct_of_plateau_P25_m{m}_col"] = one_root(lambda t: s(t).A / top - 0.99, 2, 40)
        c[f"tau_kappa_exponential_exact_P25_m{m}_col"] = one_root(lambda t: s(t).A - zrm_absorbed(em * t), 2, 40)
    c.update({"lvrea_wall_zrm_over_rte_col_C0.5": B["c15_wall_m9"], "lvrea_crossing_tau_col_C0.5": B["c15_cross_m9"],
              "absorbed_beyond_crossing_fraction_col_C0.5": B["beyond_m9"],
              "zrm_absorbed_beyond_crossing_fraction": B["beyond_zrm_m9"], "P1_A_diff_C0.1": B["p1_A"],
              "P1_A_diff_C0.5": p1_absorbed(t5, e), "P1_max_rel_error_30_plateaus": B["c21_max"],
              "P1_plateau_no_scattering": p1_absorbed(np.inf, 1.0), "thiele_modulus_T_C0.1": B["thiele"]})
    for t0 in (1, 5):
        for i in INLETS:
            c[f"conservative_T_{i}_tau{t0}"] = transmitted_no_absorption(float(t0), i, cfg)
    c.update(no_scattering_A_diff_tau1=zrm_absorbed(1.0, "diff"), no_scattering_A_col_tau1=zrm_absorbed(1.0))
    tau = lambda x: B["c18_ref"] * x * 5e-3
    for x in (0.0223, 0.0501):
        c[f"lnT_hemisphere_no_absorption_C{x}"] = ceiling(tau(x))
    excess, n_near = smallest_excess(cfg, data)
    c.update({"largest_sigma_star_that_fits_cm2_g": B["c18_sigma"], "smallest_excess_lnT_C0.02_0.055": excess,
              "points_in_window": n_near, "points_used_for_largest_sigma": B["c18_points"]})
    return c
