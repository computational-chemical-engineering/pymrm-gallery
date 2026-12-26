"""Protein A capture of IgG: the Part II design shortcut and the Part I models it approximates.

Perez-Almodovar, E. X. and Carta, G. (2009), J. Chromatogr. A 1216:

* Part I, 8339-8347 (journal page = PDF page + 8338): the Langmuir isotherm (Eq. 2, p. 8341),
  the film correlation (Eq. 4, p. 8342), the pore-diffusion particle (Eqs. 6 and 7, p. 8341),
  the heterogeneous two-site particle (Eqs. 8-10, p. 8343), the column balances (p. 8345) and
  the rectangular-isotherm closed form (Eqs. 12-16, pp. 8345-8346).
* Part II, 8348-8354 (journal page = PDF page + 8347): the two-parameter dynamic-binding-capacity
  shortcut (Eqs. 9-11, p. 8353) and the productivity model (Eq. 7, p. 8352).

Units are the paper's: cm, s, mg/cm3. ``q`` is per cm3 of particle, ``C`` per cm3 of liquid,
DBC and EBC per cm3 of column. No plotting and no data loading here.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares
from scipy.sparse import block_array, diags_array, eye_array, kron

from pymrm import (BlockLayout, NumJac, construct_convflux_upwind, construct_div,
                   construct_grad)
from pymrm.checks import find_roots

SQRT3 = np.sqrt(3.0)
#: The additive constant of Part I Eq. 12, ``5 pi / (2 sqrt 3) - 5/2``.
ETA_OFFSET = 5.0 * np.pi / (2.0 * SQRT3) - 2.5


# --------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """The Part I parameter set, with the page's own run conditions.

    Defaults are the printed values: ``qm`` 46 +- 1 mg/cm3 and ``K`` 72 +- 4 cm3/mg (Part I
    p. 8341), ``De`` 8.0 +- 0.3e-8 cm2/s and ``k2`` 2.0e-4 cm3/(mg s) with ``frac2`` 0.17
    (Part I Table 1 and its footnote, p. 8344), ``k1`` 10 cm3/(mg s) (Part I p. 8343),
    ``dp`` 57 um and ``eps_p`` 0.62 (Part I pp. 8340-8341), ``D0`` 3.7e-7 cm2/s (Part I
    p. 8342) and ``eps`` 0.35 (Part II p. 8353). ``u`` is the **superficial** velocity
    (Part I Nomenclature, p. 8347).

    ``hold``, ``film`` and ``grading`` are the page's own switches: they are how the break
    table removes one term at a time, not readings of the paper.
    """

    CF: float = 2.1              # feed concentration, mg/cm3
    L: float = 2.0               # column length, cm
    u: float = 2.0 / 60.0        # superficial velocity, cm/s (L/u = 1 min)
    eps: float = 0.35            # column void fraction, Part II p. 8353
    eps_p: float = 0.62          # particle porosity, Part I p. 8341
    qm: float = 46.0             # Langmuir capacity, mg/cm3 particle, Part I p. 8341
    K: float = 72.0              # Langmuir constant, cm3/mg, Part I p. 8341
    De: float = 8.0e-8           # effective pore diffusivity, cm2/s, Part I Table 1 footnote
    dp: float = 57.0e-4          # volume-average particle diameter, cm, Part I p. 8340
    D0: float = 3.7e-7           # free IgG diffusivity, cm2/s, Part I p. 8342
    k1: float = 10.0             # fast-site rate constant, cm3/(mg s), Part I p. 8343
    k2: float = 2.0e-4           # slow-site rate constant, cm3/(mg s), Part I Table 1
    frac2: float = 0.17          # qm2/qm, Part I Table 1
    diameter: float = 0.5        # column inner diameter, cm, Part I p. 8340
    hold: bool = True            # False: the liquid in the pores is left out of the accumulation
    film: str = "reading1"       # 'reading1', 'literal' or 'none' (see :func:`film_coefficient`)
    grading: float = 0.5         # particle face grading, r_face = rp * s**grading

    @property
    def rp(self):
        """Particle radius, cm."""
        return 0.5 * self.dp

    @property
    def residence_time(self):
        """L/u on the empty column, s."""
        return self.L / self.u

    def at_residence_time(self, seconds):
        """The same column at another superficial velocity."""
        return replace(self, u=self.L / seconds)

    def at_flow(self, cm3_per_min):
        """The same column at a volumetric flow rate, cm3/min."""
        return replace(self, u=flow_to_velocity(cm3_per_min, self.diameter))

    def one_site(self):
        """The slow site removed: qm2 = 0 and qm1 = qm, every other constant unchanged."""
        return replace(self, frac2=0.0)

    def fast_slow_site(self, k2):
        """The slow site kept but made fast: only ``k2`` changes."""
        return replace(self, k2=k2)


def flow_to_velocity(cm3_per_min, diameter):
    """Superficial velocity, cm/s, from a volumetric flow rate in cm3/min."""
    return cm3_per_min / 60.0 / (0.25 * np.pi * diameter ** 2)


def film_coefficient(cfg):
    """Film coefficient k_f, cm/s, from Part I Eq. 4 (p. 8342).

    Eq. 4 prints ``Sh = (1.09/eps)(rho u dp/eta)^0.33 (rho/(eta D0))^0.33``. The second group is
    not dimensionless, so the printed form cannot be evaluated as it stands; ``cfg.film`` selects
    what is done about it.

    ``'reading1'``
        The Schmidt group is inverted, ``Sc = eta/(rho D0)``, so that ``Re Sc = dp u / D0`` and
        Eq. 4 is the Wilson-Geankoplis packed-bed correlation ``Sh = (1.09/eps)(dp u/D0)^0.33``.
        This is the page's reading, stated as a reading and scored on the page.
    ``'literal'``
        The printed groups evaluated in cgs with water at 25 C
        (``rho`` 0.997 g/cm3, ``eta`` 0.00089 g/(cm s)), which the paper does not print: the page
        uses it only as the competing reading of a break row.
    ``'none'``
        No film resistance at all (k_f infinite), for the break row that removes the term.

    Returns
    -------
    float
        k_f in cm/s, or ``inf`` for ``'none'``.
    """
    if cfg.film == "none":
        return np.inf
    if cfg.film == "reading1":
        sh = (1.09 / cfg.eps) * (cfg.dp * cfg.u / cfg.D0) ** 0.33
    elif cfg.film == "literal":
        rho, eta = 0.997, 0.00089          # water at 25 C, cgs; the paper prints neither
        sh = (1.09 / cfg.eps) * (rho * cfg.u * cfg.dp / eta) ** 0.33 * (rho / (eta * cfg.D0)) ** 0.33
    else:
        raise ValueError(f"film must be 'reading1', 'literal' or 'none', not {cfg.film!r}")
    return sh * cfg.D0 / cfg.dp


def sherwood(cfg):
    """Sherwood number k_f dp / D0 of Part I Eq. 4 under ``cfg.film``."""
    return film_coefficient(cfg) * cfg.dp / cfg.D0


def n_pore(cfg):
    """Pore-diffusion transfer units, Part I Eq. 17 and Part II Eq. 11: 60 (1-eps) De/dp^2 L/u."""
    return 60.0 * (1.0 - cfg.eps) * cfg.De / cfg.dp ** 2 * cfg.residence_time


def r_ratio(cfg):
    """n_pore/n_film = 10 De/(k_f dp), the pore-to-film resistance ratio of Part I p. 8345."""
    return 10.0 * cfg.De / (film_coefficient(cfg) * cfg.dp)


def ebc(cfg):
    """Equilibrium binding capacity, Part II Eq. 10: eps CF + (1-eps) qm, mg/cm3 column."""
    return cfg.eps * cfg.CF + (1.0 - cfg.eps) * cfg.qm


def qm_from_ebc(ebc_value, cfg):
    """Invert Part II Eq. 10 for qm at the eps and CF of ``cfg``."""
    return (ebc_value - cfg.eps * cfg.CF) / (1.0 - cfg.eps)


def qstar(c, cfg):
    """Langmuir isotherm, Part I Eq. 2 (p. 8341): qm K C/(1 + K C), mg/cm3 particle."""
    return cfg.qm * cfg.K * c / (1.0 + cfg.K * c)


# --------------------------------------------------------------------------------------------
# The rectangular-isotherm closed form (Part I Eqs. 12-16)
# --------------------------------------------------------------------------------------------

def phi(w, r):
    """Part I Eq. 12's function Phi(w), with b = (1-w)^(1/3).

    ``Phi(w) = 7.5 ln(1 + b + b^2) - (15/sqrt3) atan((2b+1)/sqrt3) - r (ln w + 1)``.
    """
    w = np.asarray(w, dtype=float)
    b = np.cbrt(1.0 - w)
    return (7.5 * np.log1p(b + b * b)
            - (15.0 / SQRT3) * np.arctan((2.0 * b + 1.0) / SQRT3)
            - r * (np.log(w) + 1.0))


def eta(x, r):
    """Part I Eq. 12's eta(X) = Phi(X) + 5 pi/(2 sqrt3) - 5/2."""
    return phi(x, r) + ETA_OFFSET


def n_cp_onset(x, r):
    """Smallest n_pore at which the constant pattern is reached at breakthrough ``x``.

    Eq. 14 with Y0 = 1 gives ``n tau_1 = 5/2 + r``; with Eq. 12's ``tau_1 = 1 - eta/n`` that is
    ``n = 5/2 + r + eta(X, r)``, i.e. ``3.5325641 + 2.3025851 r`` at X = 0.1. It is an identity of
    Eqs. 12 and 14, not a condition the paper prints.
    """
    return 2.5 + r + eta(x, r)


def _theta_eq14(y0, r):
    """Part I Eq. 14's left-hand side, n_pore tau_1, for a particle saturation ``y0``."""
    return 5.0 * (1.5 - 1.5 * (1.0 - y0) ** (2.0 / 3.0) - (1.0 - r / 5.0) * y0)


def tau1_exact(x, n, r):
    """Throughput parameter tau_1 at outlet fraction ``x``, from Part I Eqs. 12-15.

    Above the constant-pattern onset the solution is Eq. 12. Below it, Eqs. 13-15 give
    ``X = Y/Y0`` with ``Phi(X Y0) - Phi(Y0) = n``; because the ``r`` terms of Phi cancel to
    ``-r ln X``, that is one monotone scalar equation in ``Y0`` on (0, 1], solved by ``brentq``,
    and ``tau_1 = theta(Y0)/n`` from Eq. 14.

    Parameters
    ----------
    x : float
        Outlet concentration over the feed, 0 < x < 1.
    n : float
        Pore-diffusion transfer units n_pore.
    r : float
        Pore-to-film resistance ratio.

    Returns
    -------
    float
        tau_1 = (u t/L - eps)/((1-eps) qm/CF) at that outlet fraction.

    Raises
    ------
    ValueError
        When ``n <= -r ln x``: the outlet never falls below ``x`` before the pattern forms, so
        Eqs. 13-15 have no solution.
    """
    onset = n_cp_onset(x, r)
    if n >= onset:
        return 1.0 - eta(x, r) / n
    if n <= -r * np.log(x) + 1e-12:
        raise ValueError(f"no pre-pattern solution at n = {n:g}, r = {r:g}, X = {x:g}: "
                         f"the outlet stays above {x:g} (the limit is n > {-r * np.log(x):g})")

    def gap(y0):
        return float(phi(x * y0, r) - phi(y0, r)) - n

    y0 = brentq(gap, 1e-13, 1.0, xtol=1e-15, rtol=8.9e-16)
    return _theta_eq14(y0, r) / n


def time_from_tau1(cfg, tau1):
    """Invert tau_1 = (u t/L - eps)/((1-eps) qm/CF) for the time t, s."""
    return cfg.residence_time * (cfg.eps + (1.0 - cfg.eps) * cfg.qm / cfg.CF * tau1)


def closed_form_curve(cfg, xs):
    """Breakthrough times, s, of the rectangular closed form at the outlet fractions ``xs``."""
    n, r = n_pore(cfg), r_ratio(cfg)
    return np.array([time_from_tau1(cfg, tau1_exact(float(x), n, r)) for x in np.atleast_1d(xs)])


def dbc_closed_form(cfg, x=0.1, q_feed=None):
    """DBC, mg/cm3 column, of the rectangular closed form at breakthrough ``x``.

    ``DBC = eps CF + (1-eps) q_F tau_1(X)`` follows from Part I Eq. 16; it is **not printed**.
    Eq. 16 carries ``q_F``, the capacity in equilibrium with the feed. The page takes
    ``q_F = qm`` (CHOSEN: the closed form assumes a rectangular isotherm, and Part I p. 8345 says
    the Fig. 7 predictions use the true isotherm capacity). ``q_feed`` overrides it, which is how
    the page scores the alternative ``q*(CF) = 45.70``.
    """
    q_f = cfg.qm if q_feed is None else q_feed
    tau1 = tau1_exact(x, n_pore(cfg), r_ratio(cfg))
    return cfg.eps * cfg.CF + (1.0 - cfg.eps) * q_f * tau1


# --------------------------------------------------------------------------------------------
# Part II's shortcut (Eqs. 9-11) and productivity (Eq. 7)
# --------------------------------------------------------------------------------------------

def eq9_poly(n):
    """The polynomial branch of Part II Eq. 9, evaluated at any n."""
    n = np.asarray(n, dtype=float)
    return 0.36 * n - 0.061 * n ** 2 + 0.0042 * n ** 3


def eq9_cp(n):
    """The constant-pattern branch of Part II Eq. 9, evaluated at any n."""
    return 1.0 - 1.03 / np.asarray(n, dtype=float)


def eq9_bracket(n, poly_below=True):
    """Part II Eq. 9's bracket: the polynomial below n = 2.5 and 1 - 1.03/n above it.

    ``poly_below=False`` evaluates the constant-pattern branch everywhere, which is the break row
    of the polynomial claim.
    """
    n = np.asarray(n, dtype=float)
    if not poly_below:
        return eq9_cp(n)
    return np.where(n < 2.5, eq9_poly(n), eq9_cp(n))


def eq9_dbc(n, ebc_value, poly_below=True):
    """Part II Eq. 9: DBC = EBC (bracket), mg/cm3 column."""
    return ebc_value * eq9_bracket(n, poly_below)


def productivity(lu_min, ebc_value, de, cfg, eta_e=1.0, cv=(4.0, 4.0, 3.0),
                 lu_elute_min=1.0, t_clean_min=20.0, poly_below=True):
    """Part II Eq. 7 (p. 8352) with the shortcut's DBC, mg/(cm3 column h).

    ``P = eta_E DBC / [ (DBC/CF)(L/u_Load) + (CV_W + CV_D + CV_E)(L/u_E) + t_Clean ]``, with all
    times in minutes and the result multiplied by 60.
    """
    lu_min = np.asarray(lu_min, dtype=float)
    n = 60.0 * (1.0 - cfg.eps) * de / cfg.dp ** 2 * (lu_min * 60.0)
    dbc = eq9_dbc(n, ebc_value, poly_below)
    denom = (dbc / cfg.CF) * lu_min + sum(cv) * lu_elute_min + t_clean_min
    return 60.0 * eta_e * dbc / denom


# --------------------------------------------------------------------------------------------
# The column: first-order upwind in z, a resolved sphere in every axial cell
# --------------------------------------------------------------------------------------------

class Column:
    """Finite-volume column with a resolved spherical particle in every axial cell.

    Unknowns are scaled: ``x = C/CF`` in the liquid and in the pores, ``y1 = q1/qm`` and
    ``y2 = q2/qm`` on the two site populations, so every unknown is of order one and NumJac's
    fixed perturbation is a relative one. The layout is ``(n_z, n_r, n_c)`` with the fields last.
    All transport operators are constant and assembled once in :meth:`_build_operators`.

    Parameters
    ----------
    cfg : Config
        Parameters and the run condition.
    n_z, n_r : int
        Axial cells and particle shells.
    two_site : bool
        True: the heterogeneous model of Part I Eqs. 8-10, three fields per shell.
        False: pore diffusion with local Langmuir equilibrium (Part I Eqs. 6 and 7), one field.
    """

    def __init__(self, cfg, n_z=60, n_r=24, two_site=False):
        self.cfg, self.n_z, self.n_r, self.two_site = cfg, n_z, n_r, two_site
        self.n_c = 3 if two_site else 1
        self.sb, self.sp = (n_z, 1), (n_z, n_r, self.n_c)
        self.nb = n_z
        self.np_ = n_z * n_r * self.n_c
        self.steps = self.newton_steps = self.halvings = 0
        self._build_operators()

    # -- assembly ----------------------------------------------------------------------------

    def _build_operators(self):
        cfg, n_z, n_r, n_c = self.cfg, self.n_z, self.n_r, self.n_c
        z_f = np.linspace(0.0, cfg.L, n_z + 1)
        r_f = cfg.rp * np.linspace(0.0, 1.0, n_r + 1) ** cfg.grading   # graded towards the surface
        self.kf = film_coefficient(cfg)

        slope0 = {"a": 1.0, "b": 0.0, "d": 0.0}            # dc/dn = 0 (outward normal)
        inlet = {"a": 0.0, "b": 1.0, "d": 1.0}             # x = x_feed, an external unknown
        # Axial: eps dx/dt + u dx/dz + (1-eps)(3/rp) J = 0, no axial dispersion (Part I p. 8345).
        self.up, self.up_in, _ = construct_convflux_upwind(
            self.sb, z_f, bc=(inlet, slope0), v=cfg.u, axis=0, shapes_d=((1, 1), None))
        self.div_z = construct_div(self.sb, z_f, nu=0, axis=0)         # nu = 0: Cartesian

        # Particle: De dx/dr + kf x = kf x_bulk at r = rp (outward normal n = +r), divided by kf;
        # with no film (kf = inf) that becomes x = x_bulk. Fields 1 and 2 do not diffuse: their
        # face diffusivity is zero and their boundary rows are a harmless zero slope.
        a_s = np.zeros((1, 1, n_c))
        a_s[0, 0, 0] = 0.0 if not np.isfinite(self.kf) else cfg.De / self.kf
        a_s[0, 0, 1:] = 1.0
        b_s = np.zeros((1, 1, n_c))
        b_s[0, 0, 0] = 1.0
        surface = {"a": a_s, "b": b_s, "d": b_s}
        grad_r, _, grad_rb = construct_grad(self.sp, r_f, bc=(slope0, surface), axis=1,
                                            shapes_d=(None, (n_z, 1, 1)))
        div_r = construct_div(self.sp, r_f, nu=2, axis=1)              # nu = 2: spheres
        dif = np.zeros(n_c)
        dif[0] = cfg.De
        d_f = diags_array(np.broadcast_to(dif, (n_z, n_r + 1, n_c)).ravel(), format="csc")
        self.pp = -div_r @ d_f @ grad_r
        self.pb = -div_r @ d_f @ grad_rb

        # The film flux that leaves the liquid: (1-eps)(3/rp) De dx/dr at the outer face r = rp.
        # The outer-face rows come from a BlockLayout over the face space, never from a hand-built
        # flat index. Summing the fields there is exact because d_f carries De on the liquid field
        # and zero on the site fields, so only the liquid's flux survives the sum.
        faces = BlockLayout({"inner": (n_z, n_r, n_c), "outer": (n_z, 1, n_c)}, axis=1)
        sum_fields = kron(eye_array(n_z), np.ones((1, n_c)), format="csc")
        collect = (1.0 - cfg.eps) * 3.0 / cfg.rp * (sum_fields @ faces.pick("outer"))
        film = collect @ d_f
        self.bp = film @ grad_r
        self.bb = film @ grad_rb
        self.numjac = NumJac(self.sp)        # couples the last axis in full: the pointwise source

    # -- the right-hand side -----------------------------------------------------------------

    def _rates(self, yp):
        """Adsorption rates R1 and R2 per particle cell, Part I Eqs. 9 and 10 scaled by qm."""
        cfg = self.cfg
        x, y1, y2 = yp[..., 0], yp[..., 1], yp[..., 2]
        r1 = cfg.k1 * ((1.0 - cfg.frac2 - y1) * cfg.CF * x - y1 / cfg.K)
        r2 = cfg.k2 * ((cfg.frac2 - y2) * cfg.CF * x - y2 / cfg.K)
        return r1, r2

    def pointwise(self, yp):
        """The part of dy/dt that is local to one particle cell, in the layout of ``yp``.

        Both particle models are explicit ODEs once the stored amount is differentiated:

        * two site (Part I Eqs. 8-10), with ``s = qm/CF``,
          ``dx/dt = (De lap x - s (R1 + R2))/eps_p``, ``dy1/dt = R1``, ``dy2/dt = R2``;
          the local part is ``(-s (R1 + R2)/eps_p, R1, R2)``.
        * pore diffusion (Eqs. 6 and 7), ``dx/dt = De lap x / slope(x)`` with
          ``slope(x) = eps_p + qm K/(1 + K CF x)^2 / CF * CF``; the local part is zero and
          :meth:`inverse_slope` carries the division.
        """
        cfg = self.cfg
        if not self.two_site:
            return np.zeros_like(yp)
        r1, r2 = self._rates(yp)
        s = cfg.qm / cfg.CF
        return np.stack([-s * (r1 + r2) / cfg.eps_p, r1, r2], axis=-1)

    def inverse_slope(self, yp):
        """1 over d(stored)/dx per particle cell, the factor that multiplies the diffusion term."""
        cfg = self.cfg
        hold = cfg.eps_p if cfg.hold else 0.0
        if self.two_site:
            out = np.ones_like(yp)
            out[..., 0] = 1.0 / cfg.eps_p if cfg.hold else np.inf
            return out
        slope = hold + cfg.qm * cfg.K / (1.0 + cfg.K * cfg.CF * yp[..., 0]) ** 2
        return (1.0 / slope)[..., None]

    def rhs(self, t, y):
        """dy/dt of the whole column, with the feed held at the inlet."""
        cfg = self.cfg
        yb, yp = y[:self.nb], y[self.nb:]
        flux = self.up @ yb + self.up_in @ np.ones(1)
        dyb = -(self.div_z @ flux + self.bb @ yb + self.bp @ yp) / cfg.eps
        lap = -(self.pp @ yp + self.pb @ yb)          # De lap x on field 0, zero on the sites
        shaped = yp.reshape(self.sp)
        dyp = lap.reshape(self.sp) * self.inverse_slope(shaped) + self.pointwise(shaped)
        return np.concatenate([dyb, dyp.ravel()])

    def jacobian(self, t, y):
        """Sparse Jacobian of :meth:`rhs`.

        The transport blocks are the constant operators scaled by :meth:`inverse_slope`. The
        local block of the two-site model comes from ``NumJac((n_z, n_r, 3))``, which couples
        the last axis in full: that is exactly the stencil of a pointwise source whose last axis
        is the field index. No ``axes_diagonals``: the Laplacian coupling arrives analytically
        through ``construct_div``.
        """
        cfg = self.cfg
        yb, yp = y[:self.nb], y[self.nb:]
        shaped = yp.reshape(self.sp)
        inv = diags_array(np.broadcast_to(self.inverse_slope(shaped), self.sp).ravel(),
                          format="csc")
        jbb = -(self.div_z @ self.up + self.bb) / cfg.eps
        jbp = -self.bp / cfg.eps
        jpb = inv @ (-self.pb)
        jpp = inv @ (-self.pp)
        if self.two_site:
            _, local = self.numjac(self.pointwise, shaped)
            jpp = jpp + local
        else:
            lap = -(self.pp @ yp + self.pb @ yb)
            d_inv = (-2.0 * cfg.qm * cfg.K ** 2 * cfg.CF
                     / (1.0 + cfg.K * cfg.CF * shaped[..., 0]) ** 3)
            slope = ((cfg.eps_p if cfg.hold else 0.0)
                     + cfg.qm * cfg.K / (1.0 + cfg.K * cfg.CF * shaped[..., 0]) ** 2)
            jpp = jpp + diags_array((lap.reshape(self.sp)[..., 0]
                                     * (-d_inv / slope ** 2)).ravel(), format="csc")
        return block_array([[jbb, jbp], [jpb, jpp]], format="csc")

    def start(self):
        """A clean column: nothing in the liquid, nothing on either site."""
        return np.zeros(self.nb + self.np_)

    def outlet(self, y):
        """Outlet concentration over the feed, from the flux through the last face."""
        if y.ndim == 2:
            return np.array([self.outlet(y[:, k]) for k in range(y.shape[1])])
        flux = self.up @ y[:self.nb] + self.up_in @ np.ones(1)
        return float(flux.reshape(self.n_z + 1, 1)[-1, 0] / self.cfg.u)

    def march(self, t_end, n_out=400, stop_above=None, rtol=1e-8, atol=1e-10):
        """Integrate to ``t_end`` with a stiff BDF and the analytic sparse Jacobian.

        Both particle models are explicit ODEs (see :meth:`pointwise`), so no mass matrix and no
        outer Newton loop are needed; the time error is controlled by ``rtol`` and ``atol``, not
        by a step the page chooses. ``stop_above`` ends the run at the first time the outlet
        passes that fraction of the feed, through a terminal event, so the march never runs far
        past the breakthrough point it is wanted for.

        Returns
        -------
        tuple of numpy.ndarray
            Times, s, outlet concentrations over the feed, and the final state.
        """
        event = None
        if stop_above is not None:
            def event(t, y):
                return self.outlet(y) - stop_above
            event.terminal = True
            event.direction = 1.0
        sol = solve_ivp(self.rhs, (0.0, t_end), self.start(), method="BDF",
                        jac=self.jacobian, rtol=rtol, atol=atol,
                        t_eval=np.linspace(0.0, t_end, n_out + 1), events=event,
                        dense_output=False)
        if not sol.success:
            raise RuntimeError(f"the integration failed: {sol.message}")
        t = sol.t
        y = sol.y
        if sol.t_events is not None and len(sol.t_events[0]):
            t = np.append(t, sol.t_events[0][0])
            y = np.column_stack([y, sol.y_events[0][0]])
        self.n_rhs, self.n_jac, self.n_lu = sol.nfev, sol.njev, sol.nlu
        self.final = y[:, -1]
        return t, self.outlet(y), self.final



def crossing(times, outs, level):
    """First time at which the outlet rises through ``level``, s.

    The curve is interpolated with a monotone cubic (PchipInterpolator) and the root is found
    with :func:`pymrm.checks.find_roots`, never taken at the nearest time step.
    """
    curve = PchipInterpolator(times, np.asarray(outs) - level)
    above = np.flatnonzero(np.asarray(outs) > level)
    if above.size == 0:
        raise ValueError(f"the outlet never reaches {level:g}")
    k = int(above[0])
    found = find_roots(curve, float(times[max(k - 1, 0)]), float(times[k]), n_scan=8, xtol=1e-10)
    if len(found["roots"]) != 1:
        raise ValueError(f"{len(found['roots'])} crossings of {level:g} in the bracket")
    return float(found["roots"][0])


def breakthrough(cfg, n_z=60, n_r=24, two_site=False, levels=(0.1,), n_steps=400,
                 reach=1.6, tol=(1e-8, 1e-10)):
    """Run one column and read the times at ``levels`` from the outlet curve.

    ``reach`` multiplies the closed form's own time at the highest level to set the end of the
    march, so that the curve always covers the levels asked for. ``tol`` is the integrator's
    ``(rtol, atol)``; loosening it is the break row of the mass balance.

    Returns
    -------
    dict
        ``times`` at each level (s), ``dbc`` (mg/cm3 column at the first level), the outlet
        curve ``t`` and ``x``, the number of implicit steps and the mass-balance residual.
    """
    top = max(levels)
    t_end = reach * float(closed_form_curve(cfg, [min(top + 0.05, 0.98)])[0])
    col = Column(cfg, n_z=n_z, n_r=n_r, two_site=two_site)
    t, x, final = col.march(t_end, n_out=n_steps, stop_above=min(top + 0.01, 0.999),
                            rtol=tol[0], atol=tol[1])
    out = {lev: crossing(t, x, lev) for lev in levels}
    first = out[levels[0]]
    return dict(times=out, dbc=cfg.CF * cfg.u * first / cfg.L, t=t, x=x, final=final,
                column=col, mass_balance=mass_balance(col, t, x, final))


def mass_balance(col, t, x, y):
    """Relative closure of the overall balance: in minus out minus what the column holds."""
    cfg = col.cfg
    fed = cfg.CF * cfg.u * t[-1] / cfg.L                 # per cm3 of column
    left = cfg.CF * cfg.u * float(np.trapezoid(x, t)) / cfg.L
    liquid = cfg.eps * cfg.CF * float(np.mean(y[:col.nb]))
    r_f = cfg.rp * np.linspace(0.0, 1.0, col.n_r + 1) ** cfg.grading
    vol = (r_f[1:] ** 3 - r_f[:-1] ** 3) / cfg.rp ** 3
    yp = y[col.nb:].reshape(col.sp)
    hold = cfg.eps_p if cfg.hold else 0.0
    if col.two_site:
        w = (hold * yp[..., 0] + cfg.qm / cfg.CF * (yp[..., 1] + yp[..., 2])) * cfg.CF
    else:
        w = (hold * yp[..., 0] + qstar(cfg.CF * yp[..., 0], cfg) / cfg.CF) * cfg.CF
    held = (1.0 - cfg.eps) * float(np.mean(w @ vol))
    return (fed - left - liquid - held) / fed


# --------------------------------------------------------------------------------------------
# Fitting the shortcut to a computed capacity curve
# --------------------------------------------------------------------------------------------

def fit_eq9(lu_seconds, dbc_values, cfg, start=(26.0, 7.0e-8)):
    """Fit Part II Eq. 9's two parameters (EBC, De) to a computed DBC curve.

    Nothing else is adjusted: ``eps``, ``CF`` and ``dp`` stay at the page's values, and the
    residence times are those of the computed curve.

    Returns
    -------
    dict
        ``ebc``, ``de``, ``qm`` (from Eq. 10 at the page's eps and CF) and the rms residual in
        mg/cm3.
    """
    lu = np.asarray(lu_seconds, dtype=float)
    data = np.asarray(dbc_values, dtype=float)

    def residual(p):
        n = 60.0 * (1.0 - cfg.eps) * p[1] / cfg.dp ** 2 * lu
        return eq9_dbc(n, p[0]) - data

    sol = least_squares(residual, np.array(start), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return dict(ebc=float(sol.x[0]), de=float(sol.x[1]),
                qm=qm_from_ebc(float(sol.x[0]), cfg), rms=rms)


def closed_form_dbc_curve(cfg, lu_seconds, x=0.1):
    """DBC of the rectangular closed form at each residence time, mg/cm3 column."""
    return np.array([dbc_closed_form(cfg.at_residence_time(float(s)), x) for s in lu_seconds])


# --------------------------------------------------------------------------------------------
# Bounded searches and the second route for the closed form
# --------------------------------------------------------------------------------------------

def bounded_extreme(f, lo, hi, n_scan=81, maximum=True):
    """Scan ``f`` on [lo, hi], assert one sign change of the differences, root the derivative.

    An extreme is never taken from a scan sample. The scan must show at most one turning point;
    the extreme over the closed interval is then the best of that turning point and the two ends,
    and ``interior`` says which it was. The turning point itself is a root of a fourth-order
    central difference of ``f``, found with ``brentq``.

    Returns
    -------
    dict
        ``x``, ``value``, ``interior``, ``turning`` (the turning point, or None) and the scan
        ``xs`` and ``ys``.
    """
    xs = np.linspace(lo, hi, n_scan)
    ys = np.array([float(f(x)) for x in xs])
    sign = np.sign(np.diff(ys))
    turns = np.flatnonzero(sign[:-1] * sign[1:] < 0)
    if turns.size > 1:
        raise ValueError(f"{turns.size} sign changes of the scan differences on [{lo:g}, {hi:g}]")
    cand = [lo, hi]
    turning = None
    if turns.size == 1:
        j = int(turns[0])
        h = 1e-4 * (hi - lo)
        def slope(v):
            return (8.0 * (f(v + h) - f(v - h)) - (f(v + 2 * h) - f(v - 2 * h))) / (12.0 * h)
        turning = float(brentq(slope, xs[j], xs[j + 2], xtol=1e-14, rtol=8.9e-16))
        cand.append(turning)
    vals = [float(f(x)) for x in cand]
    k = int(np.argmax(vals) if maximum else np.argmin(vals))
    return dict(x=float(cand[k]), value=vals[k], interior=(turning is not None and k == 2),
                turning=turning, turning_value=None if turning is None else vals[2],
                xs=xs, ys=ys)


def shrinking_core_pde(n, r, theta_end, n_nu=3000, n_theta=3000):
    """Integrate the shrinking-core column equations directly, with no closed form.

    In the paper's own variables (``nu`` the transfer units travelled, ``theta = n tau_1``):
    ``dY/dtheta = X / g(Y)`` and ``dX/dnu = -X / g(Y)`` with ``g(Y) = r + 5 (1/s - 1)`` and
    ``s = (1-Y)^(1/3)`` the core radius over the particle radius. The ``nu`` sweep is the
    trapezoidal rule, which is a cumulative product because the rate is linear in ``X``; the
    ``theta`` march is classical fourth-order Runge-Kutta.

    This is the second route that licenses Eqs. 12-15 as the page's reference.

    Returns
    -------
    float
        The outlet ``X`` at ``nu = n`` and ``theta = theta_end``.
    """
    nu = np.linspace(0.0, n, n_nu + 1)
    dnu = nu[1] - nu[0]

    def profile(y):
        s = np.cbrt(np.clip(1.0 - y, 1e-300, 1.0))
        g = r + 5.0 * (1.0 / s - 1.0)
        half = 0.5 * dnu / g
        step = (1.0 - half[:-1]) / (1.0 + half[1:])
        return np.concatenate([[1.0], np.cumprod(step)]), g

    def rate(y):
        x, g = profile(y)
        return x / g

    y = np.zeros(n_nu + 1)
    dt = theta_end / n_theta
    for _ in range(n_theta):
        k1 = rate(y)
        k2 = rate(np.clip(y + 0.5 * dt * k1, 0.0, 1.0 - 1e-14))
        k3 = rate(np.clip(y + 0.5 * dt * k2, 0.0, 1.0 - 1e-14))
        k4 = rate(np.clip(y + dt * k3, 0.0, 1.0 - 1e-14))
        y = np.clip(y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0, 1.0 - 1e-14)
    return float(profile(y)[0][-1])


# --------------------------------------------------------------------------------------------
# One particle in a bath: the exact uptake of Part I Eq. 14
# --------------------------------------------------------------------------------------------

def theta_eq14(y, r):
    """Part I Eq. 14: the dimensionless time at which a shrinking core reaches saturation ``y``.

    ``theta = 7.5 [1 - (1-Y)^(2/3)] - 5 Y + r Y``, exact for a rectangular isotherm with a film
    resistance ``r`` and a quasi-steady shell. The hypotheses are the rectangular isotherm and the
    quasi-steady diffusion in the shell; every other resistance of the page's particle, the film
    included, is kept.
    """
    return _theta_eq14(np.asarray(y, dtype=float), r)


class Particle:
    """One sphere in a bath held at the feed, with the page's own particle discretisation.

    Used only to score the particle operators against :func:`theta_eq14`: the same
    ``construct_grad``/``construct_div`` pair with ``nu = 2``, the same graded faces and the same
    film boundary condition as :class:`Column`, with the bulk concentration a constant instead of
    an unknown. ``cfg.K`` is raised by the caller to make the isotherm rectangular.

    Parameters
    ----------
    cfg : Config
        Parameters; ``cfg.K`` should be large enough that ``q*(CF)/qm`` is 1 to the accuracy wanted.
    n_r : int
        Particle shells.
    graded : bool
        True: faces at ``rp s**cfg.grading``. False: a uniform grid, the break row.
    """

    def __init__(self, cfg, n_r=24, graded=True):
        self.cfg, self.n_r = cfg, n_r
        self.sp = (n_r, 1)
        s = np.linspace(0.0, 1.0, n_r + 1)
        self.r_f = cfg.rp * (s ** cfg.grading if graded else s)
        self.kf = film_coefficient(cfg)
        slope0 = {"a": 1.0, "b": 0.0, "d": 0.0}                        # dc/dn = 0 at the centre
        # De dx/dr + kf x = kf x_bath at r = rp (outward normal), divided by kf.
        surface = {"a": 0.0 if not np.isfinite(self.kf) else cfg.De / self.kf, "b": 1.0, "d": 1.0}
        grad_r, self.grad_rb = construct_grad(self.sp, self.r_f, bc=(slope0, surface), axis=0)
        div_r = construct_div(self.sp, self.r_f, nu=2, axis=0)         # nu = 2: spheres
        self.lap, self.lap_b = -cfg.De * (div_r @ grad_r), -cfg.De * (div_r @ self.grad_rb)
        self.vol = (self.r_f[1:] ** 3 - self.r_f[:-1] ** 3) / cfg.rp ** 3

    def _slope(self, x):
        cfg = self.cfg
        hold = cfg.eps_p if cfg.hold else 0.0
        return hold + cfg.qm * cfg.K / (1.0 + cfg.K * cfg.CF * x) ** 2

    def rhs(self, t, x):
        return (-(self.lap @ x + self.lap_b.toarray().ravel())) / self._slope(x)

    def jacobian(self, t, x):
        cfg = self.cfg
        lap = -(self.lap @ x + self.lap_b.toarray().ravel())
        slope = self._slope(x)
        d_slope = -2.0 * cfg.qm * cfg.K ** 2 * cfg.CF / (1.0 + cfg.K * cfg.CF * x) ** 3
        return (diags_array(1.0 / slope, format="csc") @ (-self.lap)
                + diags_array(-lap * d_slope / slope ** 2, format="csc"))

    def uptake(self, thetas):
        """Mean particle saturation ``Y`` at each dimensionless time ``theta``.

        ``theta = 15 De CF/(rp^2 qm) t`` is the paper's own time, so the comparison with
        :func:`theta_eq14` needs no fitted scale.
        """
        cfg = self.cfg
        rate = 15.0 * cfg.De * cfg.CF / (cfg.rp ** 2 * cfg.qm)
        t_eval = np.asarray(thetas, dtype=float) / rate
        sol = solve_ivp(self.rhs, (0.0, t_eval[-1]), np.zeros(self.n_r), method="BDF",
                        jac=self.jacobian, rtol=1e-10, atol=1e-12, t_eval=t_eval)
        if not sol.success:
            raise RuntimeError(f"the particle integration failed: {sol.message}")
        load = qstar(cfg.CF * sol.y, cfg) / cfg.qm
        return self.vol @ load
