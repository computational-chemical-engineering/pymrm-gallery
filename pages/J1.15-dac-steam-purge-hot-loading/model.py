"""Temperature-vacuum swing capture of CO2 from air on an amine-cellulose, with and without a steam purge.

Units everywhere: T in K, pressure in Pa, loadings in mol per kg of sorbent, time in s, flow in mol/s, unless a
name or docstring says otherwise. SB = Stampi-Bombelli et al. (2020), W16 = Wurzbacher et al. (2016),
W12 = Wurzbacher et al. (2012), G14 = Gebald et al. (2014).

Contents: the isotherms (:class:`Law`), the packed-bed cycle solved for a batch of cases at once with pymrm
(:class:`Bed`), the best desorption time (:func:`best_time`), the steam test, the dry heating run in two dimensions
(:func:`dry_run`), the heat balance of a square bed, and the two functions for reuse
(:func:`steam_gain`, :func:`steam_test_extra`).
"""

from dataclasses import dataclass, fields, replace

import numpy as np
from scipy import sparse
from pymrm import (construct_coefficient_matrix, construct_convflux_upwind, construct_div, construct_grad,
                   newton)

R = 8.314                    # J/mol/K
M_CO2 = 44.01e-3             # kg/mol
STEAM_HEAT = 46.7e3          # J/mol: water at 20 degC to steam at 95 degC (CHOSEN, steam tables)
STEAM_FULL = 8.9e-6          # mol/s: the flow that the curves labelled 25 cm3/s correspond to
P_CAP = 5900.0               # Pa: W16 Eq. 10 is used up to 59 mbar of CO2


# ---------------------------------------------------------------- isotherms
def p_sat(T):
    """Vapour pressure of water (Pa) at ``T`` (K), Antoine equation."""
    return 133.322 * 10 ** (8.07131 - 1730.63 / (T - 273.15 + 233.426))


GAB = (36.48, 0.1489, 0.5751)   # c_m (mol/kg), c_G, K (SB Table 2)


def gab(x, par=GAB):
    """Water loading (mol/kg) at relative humidity ``x`` (0 to 1), SB Eq. 6."""
    cm, cg, k = par
    return cm * cg * k * x / ((1 - k * x) * (1 + (cg - 1) * k * x))


def gab_slope(x, par=GAB):
    """Derivative of :func:`gab` with respect to the relative humidity (mol/kg)."""
    cm, cg, k = par
    a, b = 1 - k * x, 1 + (cg - 1) * k * x
    return cm * cg * k * (a * b - x * (-k * b + a * (cg - 1) * k)) / (a * b) ** 2


def gab_inverse(w, par=GAB):
    """Relative humidity (0 to 1) at which :func:`gab` gives the water loading ``w`` (mol/kg)."""
    cm, cg, k = par
    # w (1 - z)(1 + g z) = cm cg z with z = k x and g = cg - 1: w g z^2 + (cm cg - w g + w) z - w = 0
    g = cg - 1
    a, b = w * g, cm * cg - w * g + w
    return 2 * w / (b + np.sqrt(b * b + 4 * a * w)) / k


@dataclass(frozen=True)
class Law:
    """Toth isotherm of CO2 with an effect of adsorbed water; one form for the four laws of the page.

    ``q = scale f n bp / (1 + (bp)^t)^(1/t)`` with ``n = ns0 exp(chi (1 - T/T0)) / (1 - gamma w)``,
    ``b = b0 exp(dh/(R T0) (T0/T - 1)) (1 + beta_T w)``, ``t = t0 + alpha (1 - T0/T)``,
    ``beta_T = beta exp(e_beta/R (1/T - 1/323))`` and ``f = 1 + humid x (0.6 - 0.47 p/59 mbar)`` (W16 Eq. 10).

    Parameters
    ----------
    ns0 : float
        Capacity, mol/kg. ``b0`` in 1/Pa, ``dh`` and ``e_beta`` in J/mol, ``gamma`` and ``beta`` in kg/mol,
        ``T0`` in K; ``t0``, ``alpha``, ``chi``, ``humid`` and ``scale`` have no unit.
    """
    ns0: float
    chi: float
    b0: float
    dh: float
    t0: float
    alpha: float
    gamma: float = 0.0
    beta: float = 0.0
    e_beta: float = 0.0
    humid: float = 0.0
    scale: float = 1.0
    T0: float = 296.0

    def __call__(self, T, p, w):
        """CO2 loading (mol/kg) at ``T`` (K), CO2 pressure ``p`` (Pa) and water loading ``w`` (mol/kg)."""
        n = self.ns0 * np.exp(self.chi * (1 - T / self.T0)) / (1 - self.gamma * w)
        b = (self.b0 * np.exp(self.dh / (R * self.T0) * (self.T0 / T - 1))
             * (1 + self.beta * np.exp(self.e_beta / R * (1 / T - 1 / 323.0)) * w))
        t = self.t0 + self.alpha * (1 - self.T0 / T)
        u = b * p
        f = 1 + self.humid * gab_inverse(w) * (0.6 - 0.47 * np.where(np.real(p) < P_CAP, p, P_CAP) / P_CAP)
        return self.scale * f * n * u / (1 + u ** t) ** (1 / t)


PAPER = Law(ns0=2.38, chi=0.0, b0=70.7e-3, dh=-57.047e3, t0=0.4148, alpha=-1.606, gamma=0.0016, beta=59.1)
TABLE2_2020 = replace(PAPER, gamma=0.0061, beta=28.907)      # 2020 constants of the humid form, with b0 70.7 1/kPa
DEVELOPERS_BATCH = Law(ns0=1.97, chi=2.37, b0=0.225, dh=60e3, t0=0.422, alpha=0.949, humid=1.0)  # W16, 3.40 mmol N/g
DEVELOPERS = replace(DEVELOPERS_BATCH, scale=1.18)           # the same for 4.2 mmol N/g, their factor
RIVAL_A = replace(DEVELOPERS, humid=0.0, gamma=0.00278, beta=60.14)
RIVAL_B = replace(DEVELOPERS, humid=0.0, gamma=0.00578, beta=76.18, e_beta=-81.6e3)
LAWS = {"paper": PAPER, "developers": DEVELOPERS, "rival A": RIVAL_A, "rival B": RIVAL_B}


P_LOW = 1e-3                 # Pa: below this CO2 pressure the isotherm is continued as a straight line through zero


def loading_and_slopes(law, T, p, w):
    """Loading of ``law`` and its derivatives to T, p and w (complex step for a :class:`Law`, else differences).

    Below ``P_LOW`` the loading is proportional to the pressure, so that Newton's method may pass through zero.
    """
    pm = np.maximum(p, P_LOW)
    if isinstance(law, Law):
        h = 1e-30
        q = law(T, pm, w)
        out = (q, np.imag(law(T + 1j * h, pm, w)) / h, np.imag(law(T, pm + 1j * h, w)) / h,
               np.imag(law(T, pm, w + 1j * h)) / h)
    else:
        dT, dp, dw = 1e-3, 1e-5 * pm, 1e-5 * (np.abs(w) + 1e-3)
        q = law(T, pm, w)
        out = (q, (law(T + dT, pm, w) - law(T - dT, pm, w)) / (2 * dT),
               (law(T, pm + dp, w) - law(T, pm - dp, w)) / (2 * dp), (law(T, pm, w + dw) - law(T, pm, w)) / dw)
    low, f = p < P_LOW, p / pm
    return out[0] * f, out[1] * f, np.where(low, out[0] / pm, out[2]), out[3] * f


def isosteric_heat(law, T, q, dT=1.0):
    """Isosteric heat of dry adsorption (J/mol) at ``T`` (K) and loading ``q`` (mol/kg), over ``T -+ dT``."""
    from pymrm.checks import find_roots

    def ln_p(TT):
        r = find_roots(lambda s: law(TT, np.exp(s), 0.0) - q, np.log(1e-5), 17.0)["roots"]
        if len(r) != 1:
            raise ValueError(f"loading {q} is not reached exactly once at {TT} K")
        return r[0]
    return -R * (ln_p(T + dT) - ln_p(T - dT)) / (1 / (T + dT) - 1 / (T - dT))


# ---------------------------------------------------------------- the cycle
T3 = {30: 477.0, 50: 704.0, 80: 969.0, 100: 1120.0, 200: 1732.0}   # heating time (s) at p_L (mbar), SB Table 5


@dataclass(frozen=True)
class Case:
    """One cycle: law, bed, operation. Defaults are those of SB at 50 mbar without steam."""
    law: object = PAPER
    k_hot: float = 2e-4          # 1/s, CO2 uptake rate in heating and desorption
    steam: float = 0.0           # mol/s of steam in the desorption step
    t4: float = 12000.0          # s, desorption
    p_L: float = 5000.0          # Pa
    t1: float = 13772.0          # s, adsorption
    t2: float = 30.0             # s, blowdown
    t3: float = 704.0            # s, heating
    k_cold: float = 2e-4         # 1/s, CO2 uptake rate in adsorption and blowdown (SB Table 1)
    k_w: float = 2e-3            # 1/s, water
    L: float = 0.01              # m, bed length
    area: float = np.pi * 0.04 ** 2     # m2
    R_in: float = 0.040          # m
    R_out: float = 0.041         # m
    rho: float = 55.4            # kg/m3, bed density
    rho_mat: float = 1590.0      # kg/m3, material density
    C_w: float = 4e6             # J/m3/K, wall
    C_s: float = 2070.0          # J/kg/K, sorbent
    h_L: float = 3.0             # W/m2/K, bed to wall
    h_W: float = 26.0            # W/m2/K, wall to jacket
    dH_c: float = -57e3          # J/mol
    dH_w: float = -49e3          # J/mol
    C_c: float = 42.46           # J/mol/K, adsorbed CO2
    C_a: float = 73.1            # J/mol/K, adsorbed water
    C_g: float = 29.1            # J/mol/K, gas (CHOSEN)
    air: float = 50e-6 * 1e5 / (R * 293.15)    # mol/s
    T_L: float = 293.15          # K, air and jacket in adsorption and blowdown
    T_H: float = 368.15          # K, jacket in heating and desorption, and steam
    p_H: float = 1e5             # Pa
    y_c: float = 4e-4            # mole fraction of CO2 in the feed
    y_w: float = 0.0115          # mole fraction of water in the feed
    tau: float = 5.0             # s, decay of the pressure in the blowdown (CHOSEN)

    @property
    def mass(self):
        """Sorbent in the bed (kg)."""
        return self.rho * self.area * self.L

    @property
    def wall_capacity(self):
        """Heat capacity of the wall metal (J/K)."""
        return self.C_w * np.pi * (self.R_out ** 2 - self.R_in ** 2) * self.L


_NUM = [f.name for f in fields(Case) if f.name != "law"]
GAMMA = 1 - 1 / np.sqrt(2)     # SDIRK2, L-stable, second order
STEPS = dict(ads=(44, 1.0), blow=(12, None), heat=(24, 1.0), des=(44, 1.0))    # number of steps, first step (s)


def time_steps(t_end, n, first):
    """Step sizes (s), shape (n, n_case): geometric from ``first`` to a sum of ``t_end``; equal when None."""
    t_end = np.atleast_1d(t_end)
    if first is None:
        return np.tile(t_end / n, (n, 1))
    lo, hi = np.full(t_end.shape, 1.0 + 1e-9), np.full(t_end.shape, 4.0)
    for _ in range(60):                      # bisection for the ratio r: first (r^n - 1)/(r - 1) = t_end
        r = 0.5 * (lo + hi)
        big = first * (r ** n - 1) / (r - 1) > t_end
        lo, hi = np.where(big, lo, r), np.where(big, r, hi)
    s = r ** np.arange(n)[:, None]
    return s * t_end / s.sum(0)


class Bed:
    """The packed bed of SB (Eqs. 1 to 5) for a batch of cases, on ``n`` upwind cells.

    The gas unknowns are the mole fractions of CO2 and water, the temperature and the molar flux at the outlet face
    of each cell, layout ``(case, z, field)``. The flux follows from the total balance; it is a field, not a lagged
    value. Loadings and wall temperature are linear in their own rates and are eliminated cell by cell. The convected
    quantities (flux times mole fraction, flux times temperature, flux) are fields, so that one constant pymrm
    operator of unit velocity convects them.

    Parameters
    ----------
    cases : list of Case
        Cases solved together. All may differ in every number and in the law.
    n : int
        Cells along the bed.
    refine : float
        Factor on the number of time steps.
    downwind : float
        Defect for the break table: this share of the value that a flux carries comes from the next cell.
    """

    def __init__(self, cases, n=10, refine=1, downwind=0.0):
        self.cases, self.n, self.refine = list(cases), n, refine
        nc = len(self.cases)
        self.c = {k: np.array([getattr(c, k) for c in self.cases], float)[:, None] for k in _NUM}
        self.c["eps"] = 1 - self.c["rho"] / self.c["rho_mat"]
        self.groups = {}
        for i, c in enumerate(self.cases):
            self.groups.setdefault(c.law, []).append(i)
        self.shape = (nc, n, 4)
        x_f = np.linspace(0, 1, n + 1)       # z/L; the length of each case enters as a factor
        # inlet: the convected quantity is given; outlet: the last cell flows out
        bc = ({"a": 0, "b": 1, "d": 1}, {"outflow": True})
        conv, conv_in, _ = construct_convflux_upwind(self.shape, x_f, bc=bc, v=1.0, axis=1,
                                                     shapes_d=((nc, 1, 4), None))
        if downwind:
            ends = ({"a": 0, "b": 1, "d": 0}, {"outflow": True})
            back = construct_convflux_upwind(self.shape, x_f, bc=ends, v=-1.0, axis=1)[0]
            conv = (1 - downwind) * conv - downwind * back
        div = construct_div(self.shape, x_f, nu=0, axis=1)      # nu = 0: constant cross-section
        self.div, self.div_in = div @ conv, div @ conv_in
        self.block = ((nc, n, 4, 1), (nc, n, 1, 4))
        self.scale = np.broadcast_to(np.array([1e-2, 1e-2, 300.0, 1e-3]), self.shape)
        self.iterations = 0
        self.lowest_flux = 0.0

    def loading(self, T, p, w):
        """Equilibrium CO2 loading of every case and its slopes to T, p and w, shape (case, z)."""
        if len(self.groups) == 1:
            return loading_and_slopes(next(iter(self.groups)), T, p, w)
        out = np.empty((4,) + T.shape)
        for law, i in self.groups.items():
            out[:, i] = loading_and_slopes(law, T[i], p[i], w[i])
        return out

    def start(self):
        """A state from which the cycles start: a partly loaded bed at the air temperature."""
        o = np.ones((len(self.cases), self.n))
        return dict(qc=0.3 * o, qw=0.3 * o, T=self.c["T_L"] * o, Tw=self.c["T_L"] * o,
                    yc=self.c["y_c"] * o, yw=self.c["y_w"] * o, flux=1e-3 * o)

    def _stage(self, u, old, g, p, dp, k, T_jacket, inflow):
        """Residual and exact Jacobian of one implicit stage; ``g`` is the stage time, ``old`` the explicit part."""
        c = self.c
        yc, yw, T, G = np.moveaxis(u, -1, 0)
        conc = p / (R * T)
        dconc = -conc / T
        # water: linear driving force, implicit in its own loading
        ps = p_sat(T)
        x = yw * p / ps
        dps = np.log(10) * 1730.63 / (T - 273.15 + 233.426) ** 2      # d ln p_sat / dT
        qws, sl = gab(x), gab_slope(x)
        fw = c["k_w"] / (1 + g * c["k_w"])
        rw = fw * (qws - old["qw"])
        qw = old["qw"] + g * rw
        rw_y, rw_T = fw * sl * p / ps, -fw * sl * x * dps
        # CO2 at the new water loading
        qcs, s_T, s_p, s_w = self.loading(T, yc * p, qw)
        fc = k / (1 + g * k)
        rc = fc * (qcs - old["qc"])
        qc = old["qc"] + g * rc
        rc_c, rc_w, rc_T = fc * s_p * p, fc * s_w * g * rw_y, fc * (s_T + s_w * g * rw_T)
        # wall
        cw = 2 / (c["C_w"] * (c["R_out"] ** 2 - c["R_in"] ** 2))
        a_in, a_out = cw * c["h_L"] * c["R_in"], cw * c["h_W"] * c["R_out"]
        dn = 1 + g * (a_in + a_out)
        Tw = (old["Tw"] + g * (a_in * T + a_out * T_jacket)) / dn
        # transport: d/dz of (G yc, G yw, G T, G)
        phi = np.stack((G * yc, G * yw, G * T, G), -1)
        D = ((self.div @ phi.ravel() + self.div_in @ inflow.ravel()).reshape(self.shape)) / c["L"][:, :, None]
        eps, rho = c["eps"], c["rho"]
        H = rho * (c["C_s"] + c["C_c"] * qc + c["C_a"] * qw) + eps * conc * c["C_g"]
        source = (eps * dp - c["C_g"] * (D[..., 2] - T * D[..., 3]) - rho * (c["dH_c"] * rc + c["dH_w"] * rw)
                  - 2 * c["h_L"] / c["R_in"] * (T - Tw))
        dT = T - old["T"]
        res = np.stack((eps * conc * yc - old["mc"] + g * (D[..., 0] + rho * rc),
                        eps * conc * yw - old["mw"] + g * (D[..., 1] + rho * rw),
                        H * dT - g * source,
                        eps * conc - old["m"] + g * (D[..., 3] + rho * (rc + rw))), -1)
        # Jacobian: pointwise blocks and (mixing) @ divergence @ (convected quantities)
        z = np.zeros_like(T)
        o = z + 1
        H_c, H_w = rho * c["C_c"] * g, rho * c["C_a"] * g
        rows = [[eps * conc + g * rho * rc_c, g * rho * rc_w, eps * yc * dconc + g * rho * rc_T, z],
                [z, eps * conc + g * rho * rw_y, eps * yw * dconc + g * rho * rw_T, z],
                [H_c * rc_c * dT + g * rho * c["dH_c"] * rc_c,
                 (H_c * rc_w + H_w * rw_y) * dT + g * rho * (c["dH_c"] * rc_w + c["dH_w"] * rw_y),
                 H + (H_c * rc_T + H_w * rw_T + eps * dconc * c["C_g"]) * dT
                 + g * (rho * (c["dH_c"] * rc_T + c["dH_w"] * rw_T) - c["C_g"] * D[..., 3]
                        + 2 * c["h_L"] / c["R_in"] * (1 - g * a_in / dn)), z],
                [g * rho * rc_c, g * rho * (rc_w + rw_y), eps * dconc + g * rho * (rc_T + rw_T), z]]
        local = np.stack([np.stack(r, -1) for r in rows], -2)
        gl = (g / c["L"]) * o
        mix = np.stack([np.stack(r, -1) for r in ([gl, z, z, z], [z, gl, z, z],
                                                  [z, z, gl * c["C_g"], -gl * c["C_g"] * T], [z, z, z, gl])], -2)
        carried = np.stack([np.stack(r, -1) for r in ([G, z, z, yc], [z, G, z, yw], [z, z, G, T], [z, z, z, o])], -2)
        blk = lambda a: construct_coefficient_matrix(a, self.block)      # noqa: E731
        jac = blk(local) + blk(mix) @ (self.div @ blk(carried))
        # rows scaled to order one, for the backward error of newton
        c0 = eps * p / (R * 300.0)
        w = 1 / np.stack([a * o for a in (c0 * 1e-2 + g * rho * fc, c0 * 1e-2 + g * rho * fw,
                                          rho * c["C_s"] * 300.0, c0)], -1)
        self._out = dict(qc=qc, qw=qw, T=T, Tw=Tw, yc=yc, yw=yw, flux=G, mc=eps * conc * yc, mw=eps * conc * yw,
                         m=eps * conc)
        return res * w, construct_coefficient_matrix(w.ravel()) @ jac

    def _solve(self, guess, *args):
        """One stage by :func:`pymrm.newton`; stops when it does not converge."""
        lo = np.broadcast_to(np.array([-np.inf, -np.inf, 200.0, -np.inf]), self.shape)
        r = newton(lambda u: self._stage(u, *args), guess, tol=1e-7, scale=self.scale, maxfev=40, bounds=(lo, None))
        self.iterations += r.nit
        if not r.success:
            raise RuntimeError(f"newton: {r.message}")
        self._stage(r.x, *args)
        return self._out

    def run(self, s, t_end, steps, hot, steam=False, air=False, t_since=None):
        """March one step of the cycle.

        Parameters
        ----------
        s : dict
            State at the start (loadings, temperatures, gas).
        t_end : array_like
            Duration for each case (s).
        steps : (int, float or None)
            Number of time steps and the first one (s).
        hot : bool
            Jacket at ``T_H`` and CO2 rate ``k_hot`` (heating, desorption) or ``T_L`` and ``k_cold``.
        steam, air : bool
            Inlet open to steam or to air; closed when both are False.
        t_since : array_like, optional
            Time since the blowdown started (s); None keeps the pressure at ``p_H``.

        Returns
        -------
        state : dict
        totals : dict
            CO2, water and gas that left (mol), CO2 that entered (mol) and heat from the jacket (J), per case.
        """
        c = self.c
        nc = len(self.cases)
        k, Tj = (c["k_hot"], c["T_H"]) if hot else (c["k_cold"], c["T_L"])
        n0 = c["air"] if air else (c["steam"] if steam else 0 * c["steam"])
        G0 = n0 / c["area"]
        y0 = (c["y_c"], c["y_w"], c["T_L"]) if air else (0 * G0, 1 + 0 * G0, c["T_H"])
        inflow = np.stack((G0 * y0[0], G0 * y0[1], G0 * y0[2], G0), -1)
        tot = {n: np.zeros(nc) for n in ("co2", "water", "gas", "heat")}
        t = np.zeros((nc, 1)) if t_since is None else np.asarray(t_since, float).reshape(nc, 1)
        heater = c["h_W"] * 2 * np.pi * c["R_out"] * c["L"] / self.n

        def pressure(tt):
            if t_since is None:
                return c["p_H"], 0 * tt
            e = (c["p_H"] - c["p_L"]) * np.exp(-tt / c["tau"])
            return c["p_L"] + e, -e / c["tau"]
        p, _ = pressure(t)
        eps_c = c["eps"] * p / (R * s["T"])
        s = dict(s, mc=eps_c * s["yc"], mw=eps_c * s["yw"], m=eps_c)
        keys = ("qc", "qw", "T", "Tw", "mc", "mw", "m")
        guess = np.stack((s["yc"], s["yw"], s["T"], s["flux"]), -1)
        n, first = steps
        for dt in time_steps(np.ravel(t_end), int(round(n * self.refine)), None if first is None else first / self.refine):
            dt = dt[:, None]
            g = GAMMA * dt
            old = {q: s[q] for q in keys}
            for stage, (tt, weight) in enumerate(((t + g, 1 - GAMMA), (t + dt, GAMMA))):
                if stage:
                    old = {q: s[q] + (1 - GAMMA) / GAMMA * (a[q] - s[q]) for q in keys}
                pp, dp = pressure(tt)
                a = self._solve(guess, old, g, pp, dp, k, Tj, inflow)
                guess = np.stack((a["yc"], a["yw"], a["T"], a["flux"]), -1)
                out = a["flux"][:, -1] * c["area"][:, 0]
                w = weight * dt[:, 0]
                tot["co2"] += w * out * a["yc"][:, -1]
                tot["water"] += w * out * a["yw"][:, -1]
                tot["gas"] += w * out
                tot["heat"] += w * (heater * (Tj - a["Tw"])).sum(1)
                self.lowest_flux = min(self.lowest_flux, float((a["flux"] / np.abs(a["flux"]).max()).min()))
            s, t = a, t + dt
        tot["co2_in"] = (n0 * y0[0])[:, 0] * np.ravel(t_end)
        return s, tot

    def cycle(self, s):
        """The four steps from state ``s``; returns the new state and what each step gave."""
        c = self.c
        o = np.ones_like(s["T"])
        s = dict(s, yc=c["y_c"] * o, yw=c["y_w"] * o, flux=c["air"] / c["area"] * o)     # refilled with air
        gas_in = (c["eps"] * c["p_H"] / (R * s["T"]) * c["y_c"]).mean(1) * (c["area"] * c["L"])[:, 0]
        a, ta = self.run(s, c["t1"], STEPS["ads"], hot=False, air=True)
        b, tb = self.run(a, c["t2"], STEPS["blow"], hot=False, t_since=0 * c["t2"])
        h, th = self.run(b, c["t3"], STEPS["heat"], hot=True, t_since=c["t2"])
        d, td = self.run(h, c["t4"], STEPS["des"], hot=True, steam=True, t_since=c["t2"] + c["t3"])
        return d, dict(ads=ta, blow=tb, heat=th, des=td, states=(a, b, h, d), gas_in=gas_in)

    def steady(self, s=None, tol=1e-5, most=60):
        """Successive cycles until loadings (mol/kg) and temperatures (over 300 K) repeat to ``tol``."""
        s = self.start() if s is None else s
        for i in range(most):
            new, out = self.cycle(s)
            gap = max(np.abs(new["qc"] - s["qc"]).max(), np.abs(new["qw"] - s["qw"]).max(),
                      np.abs(new["T"] - s["T"]).max() / 300)
            s = new
            if gap < tol:
                return s, self.report(out, i + 1)
        raise RuntimeError(f"no cyclic steady state in {most} cycles (last change {gap:.1e})")

    def report(self, out, cycles):
        """Production and heat of a cycle, one array entry per case.

        Returns
        -------
        dict
            ``production`` (kg/h), ``heat`` and ``heat_no_wall`` (J per kg CO2, with and without the heat that the
            wall metal takes up), ``swing`` (mol/kg leaving in desorption), ``released`` (mol/kg leaving in blowdown,
            heating and desorption), ``balance`` (CO2 in over out, minus 1), ``cycles``.
        """
        c = {k: v[:, 0] for k, v in self.c.items()}
        mass = c["rho"] * c["area"] * c["L"]
        co2 = out["des"]["co2"]
        kg = co2 * M_CO2
        jacket = out["heat"]["heat"] + out["des"]["heat"] + c["steam"] * c["t4"] * STEAM_HEAT
        wall = (c["C_w"] * np.pi * (c["R_out"] ** 2 - c["R_in"] ** 2) * c["L"]
                * (out["states"][3]["Tw"].mean(1) - out["states"][1]["Tw"].mean(1)))
        # what the refill replaces: the gas left at the end of the desorption is pushed out unused
        left = (out["states"][3]["mc"].mean(1)) * c["area"] * c["L"]
        gone = sum(out[k]["co2"] for k in ("ads", "blow", "heat", "des")) + left
        return dict(production=kg / (c["t1"] + c["t2"] + c["t3"] + c["t4"]) * 3600, heat=jacket / kg,
                    heat_no_wall=(jacket - wall) / kg, swing=co2 / mass,
                    released=(out["blow"]["co2"] + out["heat"]["co2"] + co2) / mass,
                    balance=(out["ads"]["co2_in"] + out["gas_in"]) / gone - 1, cycles=cycles, out=out)


# ---------------------------------------------------------------- the best desorption time
KEYS = ("production", "heat", "heat_no_wall", "swing", "released")


def _tail(s, i):
    return {k: v[i] for k, v in s.items() if k in ("qc", "qw", "T", "Tw", "yc", "yw", "flux")}


def _parabola(x, f, at=None):
    """Top of the parabola through three points, or its value ``at`` a position."""
    a = np.polyfit(x - x[1], f, 2)
    if at is None:
        return x[1] - a[1] / (2 * a[0])
    return np.polyval(a, at - x[1])


def best_time(cases, n=10, scan=(2000.0, 25000.0, 7), half=0.15, guess=None, tol=1e-5, **bed):
    """Desorption time with the highest production, for each case.

    A scan in ``ln t4`` must have its highest production inside the range (it raises otherwise). Three runs at the
    top of the parabola through the best three, and at ``exp(-+half)`` times that, then give the production at the top
    of a second parabola, and the heat at the same time.

    Parameters
    ----------
    cases : list of Case
        ``t4`` is ignored.
    n : int
        Cells along the bed.
    scan : tuple
        First and last desorption time (s) and their number.
    guess : array_like, optional
        Desorption times (s) that replace the scan, for example those of a coarser grid.

    Returns
    -------
    list of dict
        ``t4`` (s), ``production`` (kg/h), ``heat`` and ``heat_no_wall`` (J/kg), ``swing``, ``released`` (mol/kg).
    """
    state = None
    if guess is None:
        grid = np.linspace(np.log(scan[0]), np.log(scan[1]), scan[2])
        many = [replace(c, t4=float(np.exp(x))) for c in cases for x in grid]
        state, r = Bed(many, n, **bed).steady(tol=max(tol, 1e-4))
        P = r["production"].reshape(len(cases), -1)
        top = []
        for i, row in enumerate(P):
            k = int(np.argmax(row))
            if k in (0, len(grid) - 1):
                raise RuntimeError(f"case {i}: the best desorption time is outside the scan {scan[:2]} s")
            top.append((_parabola(grid[k - 1:k + 2], row[k - 1:k + 2]), i * len(grid) + k))
        guess = np.exp([t for t, _ in top])
        near = [k for _, k in top]
        state = _tail(state, np.repeat(near, 3))
    x3 = np.log(np.asarray(guess, float))[:, None] + half * np.array([-1.0, 0.0, 1.0])
    many = [replace(c, t4=float(np.exp(x))) for c, row in zip(cases, x3) for x in row]
    b = Bed(many, n, **bed)
    _, r = b.steady(state, tol=tol)
    out = []
    for i, c in enumerate(cases):
        v = {k: r[k][3 * i:3 * i + 3] for k in KEYS}
        x = _parabola(x3[i], v["production"])
        if not x3[i][0] < x < x3[i][2]:
            raise RuntimeError(f"case {i}: the best desorption time left its bracket")
        out.append(dict(t4=float(np.exp(x)), **{k: float(_parabola(x3[i], v[k], x)) for k in KEYS}))
    return out


def limit(coarse, fine):
    """First-order extrapolation of a quantity from ``n`` and ``2 n`` cells."""
    return 2 * fine - coarse


# ---------------------------------------------------------------- the steam test
def steam_test(cases, n=10, wait=7200.0, hour=3600.0, steam=0.2 * STEAM_FULL, period=None):
    """Simulated steam test on a bed that is held hot.

    The cycle without steam (desorption ``hour``) is run to its steady state; the hot step then goes on for ``wait``
    seconds without steam, and for another ``period`` (default ``hour``) once with ``steam`` (mol/s) and once without.

    Returns
    -------
    dict of numpy.ndarray
        ``before`` (mol/kg that left from the blowdown to the end of the waiting), ``with_steam`` and ``without``
        (mol/kg in the last hour), and ``cold``: the last two for a test started at the beginning of the hot step
        instead of on a hot bed, ``cold_before`` being the CO2 that had left by then.
    """
    period = hour if period is None else period
    cases = [replace(c, steam=0.0, t4=hour) for c in cases]
    bed = Bed(cases, n)
    s, r = bed.steady(tol=1e-6)
    mass = np.array([c.mass for c in cases])
    lots = 1e6                                    # s since the blowdown: the pressure is at p_L

    def hot(state, t, flow):
        b = Bed([replace(c, steam=flow) for c in cases], n)
        s1, tot = b.run(state, t, STEPS["des"], hot=True, steam=True, t_since=np.full(len(cases), lots))
        return s1, tot["co2"] / mass
    s1, waited = hot(s, wait, 0.0)
    after_heating = r["out"]["states"][2]
    out = dict(before=r["released"] + waited, with_steam=hot(s1, period, steam)[1], without=hot(s1, period, 0.0)[1])
    out["cold_before"] = r["released"] - r["swing"]
    out["cold_with"], out["cold_without"] = hot(after_heating, period, steam)[1], hot(after_heating, period, 0.0)[1]
    return out


# ---------------------------------------------------------------- closed cycles of W12
def lab_case(law, k_hot, T_ads, rh, h_L=6.1):
    """Closed cycle of W12: 10 g in 45 x 45 x 80 mm, 5 h of air, 1 h at 95 degC and 50 mbar without purge.

    ``T_ads`` in degC, ``rh`` in % (relative humidity of the air), ``h_L`` in W/m2/K. The loading of the law is
    scaled to 3.86 mmol N/g. A round tube of the same section stands for the square one; 450 ppm CO2.
    """
    area, T = 0.045 ** 2, T_ads + 273.15
    r = np.sqrt(area / np.pi)
    return Case(law=replace(law, scale=law.scale * 3.86 / 4.20), k_hot=k_hot, L=0.08, area=area, R_in=r,
                R_out=r + 1e-3, rho=0.010 / (area * 0.08), h_L=h_L, air=4e-3 / 60 / 0.022414, T_L=T, y_c=450e-6,
                y_w=rh / 100 * p_sat(T) / 1e5, t1=18000.0, t3=600.0, t4=3000.0)


# ---------------------------------------------------------------- the dry heating run of W16
B_DRY, K_EFF, P_DRY = 0.072, 0.0445, 6200.0      # m, W/m/K, Pa (W16 Table 1)
T_START, T_END = 19.77, 92.45                    # degC, bed centre at the start and at the end of the dry run
Q_START = 0.94                                   # mol/kg, measured at 23 degC and 0.4 mbar (W16 SI Table S3)
C_ADS_W16 = 2000.0 * M_CO2                       # J/mol/K, adsorbed CO2 (W16 Table 1: 2.0 kJ/kg/K)


def square_factor(terms=60, slab=False):
    """Centre value of the solution of ``-lap u = 1`` on the unit square, zero on its sides; ``slab``: 1/8."""
    n = np.arange(1, 2 * terms, 2)
    s = 0.0 if slab else (4 / np.pi ** 3) * np.sum((-1.0) ** ((n - 1) // 2) / (n ** 3 * np.cosh(n * np.pi / 2)))
    return 0.125 - s


def area_between(t_wall, T_wall, t, T, t_end=110.0, shift=0.0):
    """Area between the wall and centre temperature curves (K min), times in min, both read linearly.

    ``shift`` lowers the centre curve by that many K from 25 min on (break table).
    """
    s = np.arange(0, t_end + 0.01, 0.5)
    centre = np.interp(s, t, T) - shift * (s >= 25)
    return float(np.trapezoid(np.interp(s, t_wall, T_wall) - centre, s))


def heat_capacity(area, slab=False, rise=T_END - T_START):
    """Heat capacity (J/kg/K) of an inert square bed from the area (K min) between its two curves."""
    return area * 60 / (55.4 * square_factor(slab=slab) * B_DRY ** 2 / K_EFF) / rise


def net_release(area, cp, c_ads, q0=Q_START, heat=60e3, rise=T_END - T_START):
    """CO2 (mol/kg) that left a square bed heated from its sides, from the area (K min) between the curves.

    The heat per kg is ``cp rise + c_ads q0 rise + D (heat - c_ads rise / 2)`` with ``D`` the CO2 that left;
    ``cp`` in J/kg/K, ``c_ads`` in J/mol/K, ``heat`` of adsorption in J/mol. The balance takes the heat sink as
    uniform over the section.
    """
    H = area * 60 / (55.4 * square_factor() * B_DRY ** 2 / K_EFF)
    return (H - cp * rise - c_ads * q0 * rise) / (heat - c_ads * rise / 2)


class DryBed:
    """Square bed heated from its sides at 62 mbar, dry (equations of W16 with a linear driving force).

    A batch of runs on a quarter of the section, ``(run, x, y)`` with the walls at x = 0 and y = 0. The CO2 pressure
    is uniform and equal to 62 mbar minus that of the air; the CO2 that is released sweeps the air out. The logarithm
    of the air fraction is an unknown of the same Newton system as the temperatures, so nothing is lagged.

    Parameters
    ----------
    runs : list of tuple
        ``(law or None, k, q0)``: isotherm at the amine content of the bed, rate (1/s), start loading (mol/kg).
    wall : tuple of array_like
        Times (s) and temperatures (K) of the wall.
    n : int
        Cells per side of the quarter.
    """

    def __init__(self, runs, wall, n=12, rho=55.4, c_s=2070.0, heat=60e3, c_ads=C_ADS_W16):
        self.runs, self.wall, self.n = runs, wall, n
        self.rho, self.c_s, self.heat, self.c_ads = rho, c_s, heat, c_ads
        nr = len(runs)
        self.shape = (nr, n, n)
        x_f = np.linspace(0, B_DRY / 2, n + 1)
        # wall: T = T_wall(t); middle of the bed: dT/dn = 0
        bc = ({"a": 0, "b": 1, "d": 1}, {"a": 1, "b": 0, "d": 0})
        self.lap = 0
        self.lap_wall = np.zeros(int(np.prod(self.shape)))
        for ax in (1, 2):
            sd = tuple(1 if i == ax else m for i, m in enumerate(self.shape))
            grad, g_wall, _ = construct_grad(self.shape, x_f, bc=bc, axis=ax, shapes_d=(sd, None))
            div = construct_div(self.shape, x_f, nu=0, axis=ax)
            self.lap = self.lap + K_EFF * (div @ grad)
            self.lap_wall += K_EFF * (div @ (g_wall @ np.ones(int(np.prod(sd)))))
        self.eps = 1 - rho / 1590.0

    def _loading(self, T, p):
        q, q_T, q_p = np.zeros_like(T), np.zeros_like(T), np.zeros_like(T)
        for i, (law, _, _) in enumerate(self.runs):
            if law is not None:
                q[i], q_T[i], q_p[i], _ = loading_and_slopes(law, T[i], np.broadcast_to(p[i], T[i].shape), 0.0 * T[i])
        return q, q_T, q_p

    def _stage(self, u, old, g, T_wall, k):
        nT = int(np.prod(self.shape))
        T, s = u[:nT].reshape(self.shape), u[nT:].reshape(-1, 1, 1)
        air = np.exp(s)
        p = P_DRY * (1 - air) + 1e-3
        qs, q_T, q_p = self._loading(T, p)
        f = k / (1 + g * k)
        r = f * (qs - old["q"])
        q = old["q"] + g * r
        H = self.rho * (self.c_s + self.c_ads * q)
        dT = T - old["T"]
        rho, m = self.rho, self.n ** 2
        conduct = (self.lap @ T.ravel() + self.lap_wall * T_wall).reshape(self.shape)
        gas = R / (self.eps * P_DRY)
        Tm, rm = T.mean((1, 2), keepdims=True), r.mean((1, 2), keepdims=True)
        F1 = H * dT - g * (conduct + rho * self.heat * r)
        F2 = s - old["s"] - g * rho * rm * gas * Tm
        w = 1 / (self.rho * self.c_s * 300.0)
        r_T, r_s = f * q_T, f * q_p * (-P_DRY * air)
        J11 = (construct_coefficient_matrix(H + rho * self.c_ads * g * r_T * dT - g * rho * self.heat * r_T, self.shape)
               - g * self.lap)
        one = (self.shape[0], 1, 1)
        J12 = construct_coefficient_matrix(rho * (self.c_ads * dT - self.heat) * g * r_s, (self.shape, one))
        J21 = construct_coefficient_matrix(-g * rho * gas * (r_T * Tm + rm) / m, (one, self.shape))
        J22 = construct_coefficient_matrix(1 - g * rho * gas * Tm * r_s.mean((1, 2), keepdims=True), one)
        self._out = dict(T=T, s=s, q=q)
        return (np.concatenate((F1.ravel() * w, F2.ravel())),
                sparse.block_array([[w * J11, w * J12], [J21, J22]], format="csc"))

    def solve(self, t_end=6600.0, dt=30.0):
        """March to ``t_end`` (s) in steps of ``dt`` (s).

        Returns
        -------
        t : numpy.ndarray
            Times (s).
        centre : numpy.ndarray
            Temperature of the cell in the middle of the bed (K), shape (time, run).
        loading : numpy.ndarray
            Mean CO2 loading (mol/kg), shape (time, run).
        """
        nr = self.shape[0]
        k = np.array([r[1] for r in self.runs], float).reshape(nr, 1, 1)
        a = dict(T=np.full(self.shape, T_START + 273.15),
                 q=np.array([r[2] for r in self.runs], float).reshape(nr, 1, 1) * np.ones(self.shape),
                 s=np.zeros((nr, 1, 1)))
        T_w = lambda t: np.interp(t, *self.wall)        # noqa: E731
        steps = int(round(t_end / dt))
        centre, loading = [a["T"][:, -1, -1]], [a["q"].mean((1, 2))]
        scale = np.concatenate((np.full(int(np.prod(self.shape)), 300.0), np.ones(nr)))
        g = GAMMA * dt
        for i in range(steps):
            s0, old = a, a
            for tt in (i * dt + g, (i + 1) * dt):
                guess = np.concatenate((a["T"].ravel(), a["s"].ravel()))
                sol = newton(lambda u: self._stage(u, old, g, T_w(tt), k), guess, tol=1e-9, scale=scale, maxfev=60)
                if not sol.success:
                    raise RuntimeError(f"newton: {sol.message}")
                self._stage(sol.x, old, g, T_w(tt), k)
                a = self._out
                old = {q: s0[q] + (1 - GAMMA) / GAMMA * (a[q] - s0[q]) for q in a}
            centre.append(a["T"][:, -1, -1])
            loading.append(a["q"].mean((1, 2)))
        return dt * np.arange(steps + 1), np.array(centre), np.array(loading)


def score(t, centre, t_data, T_data, after=1800.0):
    """Root-mean-square difference (K) from the measured curve, minute by minute from ``after`` (s) on."""
    s = np.arange(after, t[-1] + 1, 60.0)
    return float(np.sqrt(np.mean((np.interp(s, t, centre) - np.interp(s, t_data, T_data)) ** 2)))


# ---------------------------------------------------------------- for reuse
def check_law(law, case=Case()):
    """Raise when ``law(T, p, w)`` is negative, not finite, falls with pressure or rises with temperature in the range of ``case``.

    T from the air to the jacket temperature (K), CO2 pressure from 0.01 Pa to ``p_L`` (Pa), water loading from 0 to
    that of the feed (mol/kg).
    """
    T = np.linspace(case.T_L, case.T_H, 9)[:, None, None]
    p = np.geomspace(1e-2, case.p_L, 25)[None, :, None]
    w = np.linspace(0, gab(min(case.y_w * case.p_H / p_sat(case.T_L), 0.95)), 5)[None, None, :]
    T, p, w = np.broadcast_arrays(T, p, w)
    q = np.asarray(law(T, p, w), float)
    if not np.all(np.isfinite(q)) or q.min() < 0:
        raise ValueError("the law gives a negative or non-finite loading in the range of the cycle")
    if np.diff(q, axis=1).min() < -1e-9:
        raise ValueError("the law gives a loading that falls with the CO2 pressure")
    if np.diff(q, axis=0).max() > 1e-9:
        raise ValueError("the law gives a loading that rises with temperature at some pressure: "
                         "the isotherm of an exothermic adsorption falls with temperature (check the sign of the heat)")


def steam_gain(law, k_hot, steam=None, n=10, case=Case()):
    """Production and heat of the cycle with steam over those without, each at its best desorption time.

    Parameters
    ----------
    law : callable
        ``law(T, p, w)``: CO2 loading (mol/kg) at temperature ``T`` (K), CO2 PRESSURE ``p`` IN PA and water loading
        ``w`` (mol/kg), for arrays.
    k_hot : float
        CO2 uptake rate in the hot steps (1/s).
    steam : float, optional
        Steam flow (mol/s) for the bed of ``case``. Default: the smallest flow of the paper, ``0.2 * STEAM_FULL``,
        scaled with the mass of the bed (``case.mass`` over that of the default ``Case``).
    n : int
        Cells; the ratios are extrapolated from ``n`` and ``2 n``.
    case : Case
        Bed and operation; ``law``, ``k_hot``, ``steam`` and ``t4`` of it are ignored.

    Returns
    -------
    dict
        ``production``, ``heat``, ``heat_no_wall`` (ratios, with steam over without), ``t4`` (s, without and with), and
        ``loading_feed`` and ``loading_hot`` (mol/kg, at the feed and dry at ``T_H`` and ``p_L``): look at these two
        first, a pressure taken in the wrong unit shows there and nowhere else.
    """
    if steam is None:
        steam = 0.2 * STEAM_FULL * case.mass / Case().mass
    if not steam > 0 or not k_hot > 0:
        raise ValueError("steam (mol/s) and k_hot (1/s) must be positive")
    check_law(law, case)
    pair = [replace(case, law=law, k_hot=k_hot, steam=f) for f in (0.0, steam)]
    a = best_time(pair, n, scan=(1000.0, 60000.0, 10))
    b = best_time(pair, 2 * n, guess=[x["t4"] for x in a])
    v = {k: [limit(a[i][k], b[i][k]) for i in (0, 1)] for k in ("production", "heat", "heat_no_wall")}
    feed = law(case.T_L, case.y_c * case.p_H, gab(case.y_w * case.p_H / p_sat(case.T_L)))
    return dict({k: float(x[1] / x[0]) for k, x in v.items()}, t4=tuple(x["t4"] for x in b),
                loading_feed=float(feed), loading_hot=float(law(case.T_H, case.p_L, 0.0)))


def steam_test_extra(before, with_steam, without):
    """Extra CO2 of a steam test as a fraction of what came before.

    Parameters
    ----------
    before : float
        CO2 that left the bed from the start of the evacuation until the steam is opened (any unit of amount).
    with_steam : float
        CO2 that left in the hour with steam (same unit).
    without : float
        CO2 that leaves in an hour without steam at that time (same unit); 0 only when the CO2 has stopped.

    Returns
    -------
    float
        ``(with_steam - without) / before``.
    """
    if not (before > 0 and without >= 0 and with_steam >= 0):
        raise ValueError("amounts must be positive")
    if with_steam < without:
        raise ValueError("less CO2 with steam than without: check the balance or the leak rate")
    return (with_steam - without) / before
