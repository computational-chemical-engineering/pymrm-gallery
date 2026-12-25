"""General rate model of an ion-exchange column with a native and a labelled protein.

von Lieres, E. and Andersson, J. (2010), Computers & Chemical Engineering 34, 1180-1191:
Eqs. 1-13, 38, 39 and Table 1. Units: mm, s, mM. Component 0 is the salt, 1 the native
protein, 2 the labelled protein. The class :class:`Column` carries the transport
(pymrm operators), :func:`ideal_column` the column without any transport resistance
(jump conditions). No plotting and no data loading here.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import block_array, block_diag, diags_array, eye_array
from scipy.sparse.linalg import splu

from pymrm import (BlockLayout, ConvFluxTVD, NumJac, construct_convflux_upwind, construct_div,
                   construct_grad, newton, vanleer)
from pymrm.checks import find_roots


@dataclass(frozen=True)
class Config:
    """Table 1 (p. 1187) in mm, s and mM; ``kf`` is read as m/s (the unit is not printed)."""

    length: float = 1300.0          # L, mm
    radius: float = 0.045           # r_p, mm
    eps_c: float = 0.7              # interstitial porosity
    eps_p: float = 0.6              # bead porosity
    u: float = 30.0                 # interstitial velocity, mm/s
    dax: float = 1000.0             # axial dispersion, mm2/s
    kf: float = 1e-2                # film coefficient, mm/s (1e-5 m/s)
    dp: tuple = (700e-6, 40e-6, 40e-6)   # pore diffusivities of salt, native, label, mm2/s
    keq: tuple = (0.0355, 0.0611)   # equilibrium constants of native, label
    nu: tuple = (4.70, 3.93)        # characteristic charges
    sigma: tuple = (11.83, 11.83)   # shielding factors
    capacity: float = 1200.0        # Lambda, mM per volume of solid
    salt: float = 94.2              # salt in the bed at the start and in the feed, mM
    feed: tuple = (0.143, 0.00143)  # proteins in the feed, mM
    q_basis_solid: bool = True      # False: a deliberate mistake, q taken per bead volume
    film_to_bulk: float = 1.0       # not 1: a deliberate mistake in the film flux of the bulk

    def __post_init__(self):
        if min(self.feed) <= 0:
            raise ValueError(f"both proteins need a positive feed concentration (feed = {tuple(self.feed)})")

    @property
    def tau(self):
        """Residence time of the liquid between the beads, s."""
        return self.length / self.u

    @property
    def phase(self):
        """Bead volume over interstitial volume, 1/beta_c."""
        return (1 - self.eps_c) / self.eps_c

    def resistances(self, divisor):
        """Dispersion divided, film coefficient and every pore diffusivity multiplied by ``divisor``."""
        return replace(self, dax=self.dax / divisor, kf=self.kf * divisor,
                       dp=tuple(d * divisor for d in self.dp))

    def label_binds_as_native(self):
        """The label with the charge, equilibrium constant and shielding of the native protein."""
        return replace(self, keq=(self.keq[0],) * 2, nu=(self.nu[0],) * 2, sigma=(self.sigma[0],) * 2)

    def label_weaker(self, selectivity):
        """The label with the native charge and an equilibrium constant ``selectivity`` times smaller."""
        return replace(self, keq=(self.keq[0], self.keq[0] / selectivity), nu=(self.nu[0],) * 2,
                       sigma=(self.sigma[0],) * 2)


TABLE1 = Config()


# ----------------------------------------------------------------------------------------------
# Isotherm (Eqs. 6-9 with a = 0) and closed forms
# ----------------------------------------------------------------------------------------------

def free_sites(c, cfg, iterations=60):
    """Free counter ions qbar_0, mM, from Eqs. 6 and 8 at equilibrium.

    Parameters
    ----------
    c : numpy.ndarray
        Pore concentrations with the components on the last axis, mM.
    cfg : Config
        Isotherm constants.
    iterations : int
        Largest number of Newton steps. The balance is convex and increasing in qbar_0, so
        that the iteration from qbar_0 = Lambda goes down to the root without overshoot.
    """
    x = np.full(c.shape[:-1], cfg.capacity)
    s = c[..., 0]
    for _ in range(iterations):
        f, df = x - cfg.capacity, np.ones_like(x)
        for i in range(2):
            t = (cfg.nu[i] + cfg.sigma[i]) * cfg.keq[i] * c[..., i + 1] * (x / s) ** cfg.nu[i]
            f, df = f + t, df + cfg.nu[i] * t / x
        dx = f / df
        x = x - dx
        if np.max(np.abs(dx)) < 1e-12 * cfg.capacity:
            break
    return x


def sorbed(c, cfg, iterations=60):
    """Sorbed proteins q_1, q_2 (mM of solid) in equilibrium with ``c`` (Eq. 6 with a = 0)."""
    r = free_sites(c, cfg, iterations) / c[..., 0]
    return np.stack([cfg.keq[i] * c[..., i + 1] * r ** cfg.nu[i] for i in range(2)], axis=-1)


def content(c, cfg):
    """Amount per bead volume, eps_p c + (1 - eps_p) q, of salt, native and label, mM.

    The salt on the solid is q_0 = Lambda - sum nu_i q_i (Eqs. 8 and 9).
    """
    q = sorbed(c, cfg)
    q0 = cfg.capacity - cfg.nu[0] * q[..., 0] - cfg.nu[1] * q[..., 1]
    solid = 1 - cfg.eps_p if cfg.q_basis_solid else 1.0
    return cfg.eps_p * c + solid * np.stack([q0, q[..., 0], q[..., 1]], axis=-1)


def feed_state(cfg):
    """Concentrations of salt, native and label in the feed, mM."""
    return np.array([cfg.salt, *cfg.feed])


def equilibrium(cfg):
    """Slopes K = q/c of both proteins at the feed and on the empty bed, and what follows from them."""
    c = feed_state(cfg)
    x = float(free_sites(c, cfg))
    q = sorbed(c, cfg)
    trace = np.array([cfg.salt, 1e-12 * cfg.feed[0], 1e-12 * cfg.feed[1]])    # empty bed: slopes from the isotherm itself
    clean = sorbed(trace, cfg) / trace[1:]
    w = content(c, cfg)
    return dict(free=x, r=x / cfg.salt, K=q / c[1:], q=q, K_clean=clean, S=q[0] / c[1] / (q[1] / c[2]),
                content=w, stoich=cfg.tau * (1 + cfg.phase * w[1:] / c[1:]),
                salt_sorbed=cfg.capacity - cfg.nu[0] * q[0] - cfg.nu[1] * q[1])


def ideal_column(cfg):
    """Fronts of the column without dispersion, film or bead resistance, from jump conditions.

    Between the feed (behind) and the empty bed (ahead) lies one band that holds salt and label
    but no native protein. The band ends at the native front (time ``t_native``) and at the
    label front (``t_label``). Five unknowns: both times, the salt ahead of the label front, the
    salt in the band and the label in the band.

    Parameters
    ----------
    cfg : Config
        Isotherm constants, feed, salt, porosities; of the column only the residence time
        ``length / u`` is used.

    Returns
    -------
    dict
        ``t_native``, ``t_label`` (half-feed times, s), ``ratio``, ``plateau`` (label in the band
        over its feed), ``salt_ahead``, ``salt_band`` (mM), ``area_ratio``, ``area_label`` (s,
        from the fronts), ``pushed`` (True when the label binds the empty bed more strongly than
        the native protein binds at its feed).

    Raises
    ------
    ValueError
        When the label binds as strongly as the native protein at the feed, or more strongly:
        there is then no band of label ahead of the native front.

    Warns
    -----
    UserWarning
        When the label binds the empty bed less than the native protein binds at its feed. The
        returned fronts still satisfy the jump conditions, but the label then runs ahead by
        itself, and the ratio can lie well below 1 however little label there is.
    """
    e = equilibrium(cfg)
    if e["S"] <= 1 + 1e-9:
        raise ValueError(f"the label binds at the feed as strongly as the native protein or more (S = {e['S']:.3f}): "
                         "no band of label ahead of the native front")
    pushed = bool(e["K_clean"][1] > e["K"][0])
    if not pushed:
        warnings.warn(f"the label binds the empty bed (K = {e['K_clean'][1]:.4g}) less than the native protein at its "
                      f"feed (K = {e['K'][0]:.4g}): it runs ahead by itself", UserWarning, stacklevel=2)
    feed, wf = feed_state(cfg), e["content"]
    kn = wf[1] / feed[1]                       # native front: content over concentration

    def band(plateau):
        """Salt in the band from the salt balance over the native front, for a given plateau."""
        cl = plateau * feed[2]

        def gap(s):
            return (feed[0] - s) * kn - (wf[0] - content(np.array([s, 0.0, cl]), cfg)[0])
        # the salt set free by the label can only raise the salt; the bracket is wide on purpose
        s = brentq(gap, 0.05 * feed[0], 20 * feed[0], xtol=1e-12, rtol=1e-14)
        return s, content(np.array([s, 0.0, cl]), cfg)

    def label_gap(logp):
        """Label balance over the native front."""
        p = np.exp(logp)
        return ((p - 1) * feed[2] * kn - (band(p)[1][2] - wf[2])) / (p * feed[2] * kn)

    top = np.log(1e4 * max(1.0, feed[1] / feed[2]))
    roots = find_roots(label_gap, 1e-9, top, n_scan=80, xtol=1e-13)["roots"]
    if len(roots) != 1:
        raise ValueError(f"{len(roots)} label plateaus satisfy the jump conditions, one is needed")
    p = float(np.exp(roots[0]))
    s2, wb = band(p)
    kl = wb[2] / (p * feed[2])                 # label front
    empty = content(np.array([feed[0], 0.0, 0.0]), cfg)[0] - cfg.eps_p * feed[0]    # salt on the empty solid
    s1 = (kl * s2 - wb[0] + empty) / (kl - cfg.eps_p)
    tn, tl = cfg.tau * (1 + cfg.phase * kn), cfg.tau * (1 + cfg.phase * kl)
    return dict(t_native=tn, t_label=tl, ratio=tl / tn, plateau=p, salt_ahead=s1, salt_band=s2, pushed=pushed,
                area_ratio=e["stoich"][1] / e["stoich"][0], area_label=tl + (tn - tl) * (1 - p),
                jump_residual=max(abs(label_gap(roots[0])), abs((feed[0] - s2) * kn - (wf[0] - wb[0])) / wf[0]))


def slopes(cfg, c):
    """Eigenvalues of dw/dc (central differences of :func:`content`) at the concentrations ``c``, ascending.

    A wave of slope ``s`` leaves the column after ``tau (1 + s / beta_c)``. A front, with the slope of its own jump, is a sharp
    jump when that slope lies between the largest eigenvalue behind it and the largest ahead of it.
    """
    c = np.asarray(c, float)
    jac = np.zeros((3, 3))
    for j in range(3):
        h = 1e-6 * max(c[j], 1e-6)
        hi, lo = c.copy(), c.copy()
        hi[j] += h
        lo[j] = c[j] - h if c[j] > 0 else 0.0
        jac[:, j] = (content(hi, cfg) - content(lo, cfg)) / (hi[j] - lo[j])
    return np.sort(np.linalg.eigvals(jac).real)


def linear_moments(cfg, film=True):
    """Mean (s) and variance (s2) of the outlet step response of each protein at trace level.

    Closed ends (Eqs. 10 and 11), linear isotherm with the slope on the empty bed. ``film=False``
    leaves the film term out (a deliberate mistake for the break table).
    """
    out = []
    pe = cfg.u * cfg.length / cfg.dax
    for i in range(2):
        kappa = cfg.eps_p + (1 - cfg.eps_p) * cfg.keq[i] * (cfg.capacity / cfg.salt) ** cfg.nu[i]
        mean = cfg.tau * (1 + cfg.phase * kappa)
        bead = cfg.radius ** 2 / (15 * cfg.eps_p * cfg.dp[i + 1]) + (cfg.radius / (3 * cfg.kf) if film else 0.0)
        var = mean ** 2 * (2 / pe - 2 * (1 - np.exp(-pe)) / pe ** 2) + 2 * cfg.tau * cfg.phase * kappa ** 2 * bead
        out.append((mean, var))
    return out


# ----------------------------------------------------------------------------------------------
# The column
# ----------------------------------------------------------------------------------------------

class Column:
    """Finite-volume general rate model: bulk (n_z, 3) and beads (n_z, n_r, 3).

    Unknowns are concentrations divided by their feed values. All transport operators are
    constant and assembled once; the limited convective flux and the bead content are evaluated
    in every Newton step.

    Parameters
    ----------
    cfg : Config
        Parameters.
    n_z, n_r : int
        Axial cells and shells of equal thickness.
    scheme : {'vanleer', 'upwind'}
        Convective face values.
    outflow : bool
        True: the outlet face takes the concentration of the last cell (extrapolated) instead of
        the zero slope of Eq. 11; only for the van Leer scheme.
    """

    def __init__(self, cfg, n_z=80, n_r=50, scheme="vanleer", outflow=False):
        self.cfg, self.n_z, self.n_r, self.scheme, self.outflow = cfg, n_z, n_r, scheme, outflow
        self.ref = feed_state(cfg)
        self.sb, self.sp = (n_z, 3), (n_z, n_r, 3)
        self.nb = 3 * n_z
        self.newton_steps = self.steps = self.retries = self.halvings = 0
        self._build_operators()

    def _build_operators(self):
        cfg, n_z, n_r = self.cfg, self.n_z, self.n_r
        z_f = np.linspace(0, cfg.length, n_z + 1)
        r_f = np.linspace(0, cfg.radius, n_r + 1)
        # Axial. Eq. 10: u c - Dax dc/dz = u c_in at z = 0. The convective flux carries u c_in, so the
        # dispersive flux through that face is zero. Eq. 11: dc/dz = 0 at z = L.
        slope0 = {"a": 1.0, "b": 0.0, "d": 0.0}                    # dc/dn = 0
        inlet = {"a": 0.0, "b": 1.0, "d": 1.0}                     # c = c_in, an external vector
        grad_z, _ = construct_grad(self.sb, z_f, bc=(slope0, slope0), axis=0)
        self.div_z = construct_div(self.sb, z_f, nu=0, axis=0)     # nu = 0: flat cells
        if self.scheme == "vanleer":
            self.tvd = ConvFluxTVD(self.sb, z_f, bc=(inlet, {"outflow": True} if self.outflow else slope0), tvd_limiter=vanleer, axis=0,
                                   shapes_d=((1, 3), None))
        else:
            self.up, self.up_in, _ = construct_convflux_upwind(self.sb, z_f, bc=(inlet, slope0), v=cfg.u,
                                                               axis=0, shapes_d=((1, 3), None))
        # Bead. n = +r at r_p; Eqs. 3 and 12: eps_p D_p dc_p/dr + k_f c_p = k_f c, with c the bulk value.
        d = cfg.eps_p * np.asarray(cfg.dp)
        surface = {"a": (d / cfg.kf).reshape(1, 1, 3), "b": 1.0, "d": 1.0}
        grad_r, _, grad_rb = construct_grad(self.sp, r_f, bc=(slope0, surface), axis=1,
                                            shapes_d=(None, (n_z, 1, 3)))
        div_r = construct_div(self.sp, r_f, nu=2, axis=1)          # nu = 2: spheres
        d_f = diags_array(np.broadcast_to(d, (n_z, n_r + 1, 3)).ravel(), format="csc")
        self.pp, self.pb = -div_r @ d_f @ grad_r, -div_r @ d_f @ grad_rb
        outer = BlockLayout({"inner": (n_z, n_r, 3), "outer": (n_z, 1, 3)}, axis=1).pick("outer")
        film = cfg.phase * 3 / cfg.radius * outer @ d_f             # (1/beta_c)(3/r_p) j_f in Eq. 1
        self.bp = cfg.film_to_bulk * film @ grad_r
        self.bb = -cfg.dax * self.div_z @ grad_z + cfg.film_to_bulk * film @ grad_rb
        self.eye_b = eye_array(self.nb, format="csc")
        self.numjac = NumJac(self.sp)                               # three components of one shell

    def _content(self, y):
        return content(y * self.ref, self.cfg) / self.ref

    def _convection(self, yb, inlet):
        """Flux through the axial faces and its Jacobian."""
        if self.scheme == "vanleer":
            flux, jac, *_ = self.tvd(yb.reshape(self.sb), self.cfg.u, d=(inlet, None))
            return flux.ravel(), jac
        return self.up @ yb + self.up_in @ inlet.ravel(), self.up

    def residual(self, y, a, hb, hp, inlet):
        """Residual and Jacobian blocks of one implicit step, ``a * content - h + transport = 0``."""
        yb, yp = y[:self.nb], y[self.nb:]
        w, jw = self.numjac(self._content, yp.reshape(self.sp))
        flux, jf = self._convection(yb, inlet)
        gb = a * yb - hb + self.div_z @ flux + self.bb @ yb + self.bp @ yp
        gp = a * w.ravel() - hp + self.pp @ yp + self.pb @ yb
        return np.concatenate([gb, gp]), (a * self.eye_b + self.div_z @ jf + self.bb, a * jw + self.pp)

    def full_jacobian(self, blocks):
        """The Jacobian as one matrix (for checks only)."""
        return block_array([[blocks[0], self.bp], [self.pb, blocks[1]]], format="csc")

    def solve_linear(self, blocks, g):
        """Eliminate the beads: one bead couples to its own axial cell only (Schur complement)."""
        bb, pp = blocks
        gb, gp = g[:self.nb], g[self.nb:]
        lu = splu(pp, permc_spec="NATURAL")
        w = lu.solve(self.pb @ np.tile(np.eye(3), (self.n_z, 1)))
        schur = block_diag(list((self.bp @ w).reshape(self.n_z, 3, 3)), format="csc")
        yb = splu(bb - schur).solve(gb - self.bp @ lu.solve(gp))
        return np.concatenate([yb, lu.solve(gp - self.pb @ yb)])

    def start(self):
        """Empty bed at the salt concentration of the feed (Eq. 38)."""
        y = np.zeros(self.nb + 3 * self.n_z * self.n_r)
        y[0:self.nb:3] = 1.0
        y[self.nb::3] = 1.0
        return dict(y=y, t=0.0, old=None, dt=None)

    def _stored(self, y):
        return np.concatenate([y[:self.nb], self._content(y[self.nb:].reshape(self.sp)).ravel()])

    def outlet(self, y):
        """Concentration that the outlet face transports, over the feed."""
        flux, _ = self._convection(y[:self.nb], np.ones((1, 3)))
        return flux.reshape(self.n_z + 1, 3)[-1] / self.cfg.u

    def march(self, state, plan, washing=False, stop=None):
        """Implicit march (BDF2 with variable step; one Euler step at a start or a feed change).

        Parameters
        ----------
        state : dict
            From :meth:`start` or an earlier :meth:`march`.
        plan : sequence of (dt, t_end)
            Step sizes and the time up to which each holds, s.
        washing : bool
            True: the inlet carries salt only, and the march starts with an Euler step.
        stop : callable, optional
            ``stop(outlet) -> bool`` ends the march early.

        Returns
        -------
        tuple
            Final state, times and outlet concentrations over the feed (first row: the start).
        """
        inlet = np.array([[1.0, 0.0, 0.0]]) if washing else np.ones((1, 3))
        state = dict(state, old=None) if washing else state
        times, outs = [state["t"]], [self.outlet(state["y"])]
        for dt, t_end in plan:
            for _ in range(int(round((t_end - times[-1]) / dt))):
                pieces = [dt]                                       # a step that fails is halved
                while pieces:
                    new = self._step(state, pieces[-1], inlet)
                    if new is not None:
                        state = new
                        pieces.pop()
                        times.append(state["t"])
                        outs.append(self.outlet(state["y"]))
                        continue
                    if pieces[-1] < dt / 100:
                        raise RuntimeError(f"no convergence from {state['t']:g} s with steps down to {pieces[-1]:g} s")
                    self.halvings += 1
                    pieces[-1:] = [pieces[-1] / 2] * 2
                if stop is not None and stop(outs[-1]):
                    return state, np.array(times), np.array(outs)
        return state, np.array(times), np.array(outs)

    def _step(self, state, dt, inlet):
        """One implicit step from ``state``; the new state, or None when Newton does not converge."""
        y, old = state["y"], state["old"]
        w1 = self._stored(y)
        if old is None:
            a, h, guess = 1 / dt, w1 / dt, y
        else:
            r = dt / state["dt"]
            a = (1 + 2 * r) / (1 + r) / dt
            h = ((1 + r) * w1 - r ** 2 / (1 + r) * old[0]) / dt
            guess = np.maximum(y + r * (y - old[1]), 0.5 * y)
        args = (a, h[:self.nb], h[self.nb:], inlet)
        for start, damping in ((guess, "auto"), (y, "monotone")):
            res = newton(self.residual, start, args=args, maxfev=25 if damping == "auto" else 100,
                         solver=self.solve_linear, bounds=(0.0, np.inf), tol=1e-8, rtol=1e-9, damping=damping)
            if res.success:
                self.newton_steps += res.nit
                self.steps += 1
                return dict(y=res.x, t=state["t"] + dt, old=(w1, y), dt=dt)
            self.retries += 1
        return None


# ----------------------------------------------------------------------------------------------
# What is read from an outlet curve
# ----------------------------------------------------------------------------------------------

def crossing(t, c, level):
    """First time at which ``c`` rises through ``level``, s (root of a local cubic)."""
    k = int(np.flatnonzero(c > level)[0])
    lo = min(max(k - 2, 0), len(t) - 4)
    ts, cs = t[lo:lo + 4], c[lo:lo + 4] - level
    x = (ts - ts[0]) / (ts[-1] - ts[0])
    p = np.polynomial.Polynomial(np.linalg.solve(np.vander(x, increasing=True), cs))
    return float(ts[0] + (ts[-1] - ts[0]) * brentq(p, x[k - 1 - lo], x[k - lo]))


def maximum(t, c):
    """Time and value of the interior maximum of ``c``, from the parabola through three samples."""
    k = int(np.argmax(c))
    if k in (0, len(c) - 1):
        return float(t[k]), float(c[k])
    d = np.polynomial.Polynomial(np.linalg.solve(np.vander(t[k - 1:k + 2] - t[k], increasing=True), c[k - 1:k + 2]))
    x = -d.coef[1] / (2 * d.coef[2])
    return float(t[k] + x), float(d(x))


def area(t, c, until=None):
    """Integral of 1 - c over time (trapezium rule), up to ``until`` (s) when given."""
    if until is not None:
        keep = t < until
        t, c = np.append(t[keep], until), np.append(c[keep], np.interp(until, t, c))
    return float(np.trapezoid(1 - c, t))


def readings(t, out):
    """Half-feed and tenth-feed times, their ratios, the label's maximum and the areas."""
    n, lab = out[:, 1], out[:, 2]
    r = {}
    for tag, level in (("t50", 0.5), ("t10", 0.1)):
        if min(n.max(), lab.max()) > level:
            r[f"{tag}_native"], r[f"{tag}_label"] = crossing(t, n, level), crossing(t, lab, level)
            r[f"{tag}_ratio"] = r[f"{tag}_label"] / r[f"{tag}_native"]
    r["max_time"], r["max"] = maximum(t, lab)
    r["area_native"], r["area_label"] = area(t, n), area(t, lab)
    r["area_ratio"] = r["area_label"] / r["area_native"]
    if lab.max() > 1:
        r["area_first_return"] = area(t, lab, crossing(t, lab, 1.0))
    r["end_gap"] = float(np.max(np.abs(out[-1, 1:] - 1)))
    return r


def breakthrough(cfg, n_z=40, n_r=20, plan=None, scheme="vanleer"):
    """Feed the column and return ``(readings, t, outlet, column, state)``.

    Without a ``plan`` the step is 1/75 of the native stoichiometric time of ``cfg`` and the feed
    lasts 10 of these times (longer steps after 2.7). ``readings["end_gap"]`` is the largest distance of the two proteins
    from their feed at the end, over the feed: the areas mean something only when it is small.

    Warns
    -----
    UserWarning
        With the default plan, when the outlet is still more than 1e-3 from the feed at the end, or
        when the label reaches half its feed within 20 steps: the step or the feed is then too coarse
        or too short for the column, and the readings are wrong without any other sign.
    """
    default_plan = plan is None
    if plan is None:
        ts = equilibrium(cfg)["stoich"][0]
        plan = ((ts / 75, 2.7 * ts), (ts / 10, 10 * ts))
    col = Column(cfg, n_z, n_r, scheme)
    state, t, out = col.march(col.start(), plan)
    r = readings(t, out)
    if default_plan and (r["end_gap"] > 1e-3 or r["t50_label"] < 20 * plan[0][0]):
        warnings.warn("the default step or feed is too coarse or too short for this column: give a plan",
                      UserWarning, stacklevel=2)
    return r, t, out, col, state


def profile_at(cfg, time, n_z=80, n_r=50, dt=25.0):
    """The concentrations between the beads at ``time`` (feed on), over the feed.

    Returns
    -------
    dict
        ``label_max``: largest label concentration over the cells; ``native_half``: axial position
        (over the length, linear between cell centres) where the native protein has half its feed.
    """
    steps = max(1, int(round(time / dt)))
    col = Column(cfg, n_z, n_r)
    state, _, _ = col.march(col.start(), ((time / steps, time),))
    y = state["y"][:col.nb].reshape(col.sb)
    z, native = (np.arange(n_z) + 0.5) / n_z, y[:, 1]
    k = int(np.argmax(native < 0.5))
    return dict(label_max=float(y[:, 2].max()), native_half=float(np.interp(0.5, [native[k], native[k - 1]], [z[k], z[k - 1]])))


def step_moments(t, c):
    """Mean and variance of the step response ``c``: integrals of 1 - c and 2 t (1 - c)."""
    mean = np.trapezoid(1 - c, t)
    return float(mean), float(2 * np.trapezoid(t * (1 - c), t) - mean ** 2)


# ----------------------------------------------------------------------------------------------
# Studies of the page: each takes the configuration (and a defect as an argument)
# ----------------------------------------------------------------------------------------------

LONG = ((25.0, 5000.0), (200.0, 15000.0))


def root_gap(cfg, iterations=60):
    """Largest relative gap between :func:`free_sites` and a bracketing root (brentq), 60 states."""
    worst = 0.0
    for salt in (40.0, 94.2, 150.0, 300.0):
        for cn in (0.0, 1e-4, 1e-2, 0.143, 1.0):
            for cl in (0.0, 1.43e-3, 0.11):
                c = np.array([salt, cn, cl])

                def gap(x):
                    return x - cfg.capacity + sum((cfg.nu[i] + cfg.sigma[i]) * cfg.keq[i] * c[i + 1]
                                                  * (x / salt) ** cfg.nu[i] for i in range(2))
                x = brentq(gap, 1e-9, cfg.capacity, xtol=1e-13, rtol=1e-15)
                worst = max(worst, abs(float(free_sites(c, cfg, iterations)) / x - 1))
    return worst


def edge_rms(t, out, t_wash, out_wash, edges):
    """Rms distance to the digitised outlet edges, over the feed.

    ``edges`` maps ``(panel, part)`` to ``(t, c/c_feed)``; panel ``d`` is the native protein, ``g`` the label.
    """
    r = {}
    for i, k in enumerate("dg", 1):
        for part, tt, oo in (("load", t, out), ("wash", t_wash, out_wash)):
            if tt is not None:
                te, ce = edges[k, part]
                r[f"{k}_{part}"] = float(np.sqrt(np.mean((np.interp(te, tt, oo[:, i]) - ce) ** 2)))
    return r


def fig3_run(cfg, edges, n_z=40, n_r=20, dt=50.0, washing=True):
    """Feed for 5000 s, wash until 8000 s, and score both parts on Fig. 3(d) and (g)."""
    r, t, out, col, state = breakthrough(cfg, n_z, n_r, ((dt, 5000.0),))
    tw = ow = None
    if washing:
        _, tw, ow = col.march(state, ((dt, 8000.0),), washing=True)
    return dict(rms=edge_rms(t, out, tw, ow, edges), readings=r, t=t, out=out, tw=tw, ow=ow, col=col, state=state)


def linear_ladder(cfg, scheme="vanleer", film=True, closed_cfg=None, levels=((20, 8, 20.0), (40, 16, 10.0), (80, 32, 5.0))):
    """Moments of the trace step response on three levels against the closed form.

    Cells, shells and time step are refined together by 2. ``closed_cfg`` and ``film`` put a
    defect in the closed form only.
    """
    trace = replace(cfg, salt=300.0, feed=(1e-6 * cfg.feed[0], 1e-6 * cfg.feed[1]))
    exact = np.array(linear_moments(replace(closed_cfg or cfg, salt=300.0), film)).ravel()
    vals = []
    for n_z, n_r, dt in levels:
        _, t, out, *_ = breakthrough(trace, n_z, n_r, ((dt, 2400.0),), scheme)
        vals.append([*step_moments(t, out[:, 1]), *step_moments(t, out[:, 2])])
    v = np.array(vals)
    p = np.log2(np.abs(v[1] - v[0]) / np.abs(v[2] - v[1]))
    limit = v[2] + (v[2] - v[1]) / 3                 # second order in all three steps
    e = np.abs(v / exact - 1)
    return dict(values=v, exact=exact, gap=np.abs(limit / exact - 1), self_orders=p, err=e,
                exact_orders=np.log2(e[:-1] / e[1:]))


def axial_ladder(cfg, scheme="vanleer", cells=(20, 40, 80), n_r=12, dt=25.0, outflow=False):
    """Self-convergence of the native bulk profile in dz over the feed period, Table 1.

    The difference of two levels is taken after averaging pairs of fine cells; mean and maximum
    are over all cells of the coarse level and all time steps, over the feed. ``order_late`` is the
    order of the mean after the first 500 s. ``outflow`` is passed to :class:`Column`.
    """
    prof = []
    for n in cells:
        col = Column(cfg, n, n_r, scheme, outflow)
        state, rows = col.start(), []
        for k in range(int(round(5000.0 / dt))):
            state, _, _ = col.march(state, ((dt, (k + 1) * dt),))
            rows.append(state["y"][:col.nb].reshape(col.sb)[:, 1].copy())
        prof.append(np.array(rows))
    d = [prof[i] - prof[i + 1].reshape(len(prof[i]), -1, 2).mean(-1) for i in range(len(cells) - 1)]
    m1, mx = [np.abs(x).mean() for x in d], [np.abs(x).max() for x in d]
    late = [np.abs(x[int(round(500.0 / dt)):]).mean() for x in d]
    return dict(order_late=float(np.log2(late[0] / late[1])), mean=m1, max=mx, order_mean=[np.log2(a / b) for a, b in zip(m1[:-1], m1[1:])],
                order_max=[np.log2(a / b) for a, b in zip(mx[:-1], mx[1:])])
