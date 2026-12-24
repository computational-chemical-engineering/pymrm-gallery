"""Four-step vacuum swing adsorption of CO2 on zeolite 13X, after Haghpanah et al. (2013).

One implicit column in pymrm (`Column`): two gases, a linear driving force into the solid, Darcy's law and an energy
balance; the flow in the bed follows from the pressure changes and from what the solid takes up. The cyclic steady
state is found by Newton's method on the map from the start to the end of one cycle. The energy of a design is
arithmetic on two ideal works (`energy`, `turning_ratio`, `compare_routes`), and the measured pilot-plant energies
are reduced in `pilot_table`. No plotting and no data loading here.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from pymrm import (ConvFluxTVD, NumJac, construct_boundary_value_matrices, construct_coefficient_matrix,
                   construct_convflux_upwind, construct_div, construct_grad, upwind, vanleer)
from pymrm.checks import find_roots, observed_orders

R = 8.314            # J/(mol K), Table 3 of Haghpanah et al.
M_CO2 = 44.01e-6     # t/mol
BAR = 1e5            # Pa
KWH = 3.6e6          # J
STEPS = ("press", "ads", "bd", "evac")


@dataclass(frozen=True)
class Params:
    """Constants of Haghpanah et al. (2013), Tables 2 and 3, and the switches of the readings.

    Loadings are in mol per m3 of solid (printed mmol/g times `rho_s`). `tortuosity` divides the molecular diffusivity
    in the particle (the paper prints 3; the page uses 1, see the readings). `D_exponent` = 1 makes that diffusivity
    proportional to 1/P (1.6e-5 m2/s at 1 bar). `heat_RT` = 1 is dH = dU - RT, 0 is dH = dU.
    """

    L: float = 1.0              # m
    r_in: float = 0.1445        # m
    eps: float = 0.37           # bed voidage
    eps_p: float = 0.35         # particle porosity
    r_p: float = 1.0e-3         # m
    tortuosity: float = 1.0     # CHOSEN reading (printed: 3)
    rho_s: float = 1130.0       # kg/m3
    Cpg: float = 30.7           # J/(mol K), gas
    Cpa: float = 30.7           # J/(mol K), adsorbed phase
    Cps: float = 1070.0         # J/(kg K)
    mu: float = 1.72e-5         # kg/(m s)
    D_m: float = 1.60e-5        # m2/s
    D_exponent: float = 0.0
    gamma: float = 1.4
    T_feed: float = 298.15      # K
    y_feed: float = 0.15        # CO2 mole fraction
    lam: float = 0.5            # 1/s, rate of the pressure changes
    P_flue: float = 1.0         # bar, pressure at which the flue gas is delivered
    eta: float = 0.72           # efficiency of both machines in the paper
    b0: float = 8.65e-7         # m3/mol, CO2 site 1
    d0: float = 2.63e-8         # m3/mol, CO2 site 2
    Ub: float = -36641.21       # J/mol
    Ud: float = -35690.66       # J/mol
    qsb: float = 3.09           # mmol/g
    qsd: float = 2.54           # mmol/g
    b0n: float = 2.50e-6        # m3/mol, N2
    Ubn: float = -1.58e4        # J/mol
    qsbn: float = 5.84          # mmol/g
    heat_RT: float = 1.0
    isothermal: bool = False
    dispersion: bool = False

    @property
    def phi(self):
        """Solid volume per gas volume in the bed."""
        return (1 - self.eps) / self.eps

    @property
    def k_ldf(self):
        """Rate constant 15 eps_p D_p / r_p^2 of the driving force in gas concentrations, 1/s (at 1 bar)."""
        return 15 * self.eps_p * self.D_m / self.tortuosity / self.r_p**2

    @property
    def darcy(self):
        """Interstitial velocity per unit pressure gradient, m/s per Pa/m (Eq. A.7)."""
        return 4 / 150 * (self.eps / (1 - self.eps))**2 * self.r_p**2 / self.mu

    def henry(self, c1, c2, T):
        """Equilibrium loading over concentration of both gases, and both heats of adsorption (Eqs. 37 to 39)."""
        inv = -1 / (R * T)
        b, d, bn = self.b0 * np.exp(self.Ub * inv), self.d0 * np.exp(self.Ud * inv), self.b0n * np.exp(self.Ubn * inv)
        s1, s2 = 1 + b * c1 + bn * c2, 1 + d * c1
        w1, w2 = self.qsb * self.rho_s * b / s1, self.qsd * self.rho_s * d / s2
        rt = self.heat_RT * R * T
        return w1 + w2, self.qsbn * self.rho_s * bn / s1, (w1 * self.Ub + w2 * self.Ud) / (w1 + w2) - rt, self.Ubn - rt

    def ideal_work(self, ratio, T=298.15):
        """Isentropic work of compressing one mole by a pressure ratio, J/mol."""
        a = (self.gamma - 1) / self.gamma
        return R * T / a * (ratio**a - 1)


@dataclass(frozen=True)
class Design:
    """Operating values of one cycle: step times in s, pressures in bar, interstitial feed velocity in m/s."""

    t_ads: float
    t_bd: float
    t_evac: float
    P_I: float
    P_L: float
    P_H: float
    v_feed: float
    t_press: float = 20.0

    @property
    def times(self):
        """Durations of the four steps, s."""
        return self.t_press, self.t_ads, self.t_bd, self.t_evac


# The two designs of the page (CHOSEN, from an offline search; step times, blowdown pressure and feed velocity inside the bounds of
# Table 5, evacuation pressure below them) and the printed base case.
VACUUM = Design(100.0, 30.0, 200.0, P_I=0.241, P_L=0.0173, P_H=1.0, v_feed=0.72)
COMPRESSED = Design(100.0, 30.0, 200.0, P_I=0.38, P_L=0.0243, P_H=1.47, v_feed=0.60)
BASE_CASE = Design(30.0, 30.0, 40.0, P_I=0.2, P_L=0.1, P_H=1.0, v_feed=1.0, t_press=15.0)


class Column:
    """The bed on `n` cells through one cycle, backward Euler with `nt` steps in the four steps of the cycle.

    Unknowns per cell: c_CO2, c_N2 and p = P/R, so T = p/(c_CO2 + c_N2); the solid loadings q are implicit in time and
    eliminated cell by cell. Species and enthalpy are carried by one `ConvFluxTVD`, whose face velocity is Darcy's law
    on the unknown pressure, with its derivative in the Jacobian. The operators of each step are assembled once.
    """

    grading = {"press": 7.0, "ads": 2.5, "bd": 5.0, "evac": 5.0}   # step ends at expm1(g k/nt)/expm1(g)
    scale = np.array([40.0, 40.0, 12000.0])                        # mol/m3, mol/m3, mol K/m3
    state_scale = np.array([40.0, 40.0, 12000.0, 3000.0, 3000.0])

    # codehealth: allow params -- design, constants and numerical settings are separate concepts
    def __init__(self, design, par=Params(), n=30, nt=(16, 16, 20, 30), limiter=vanleer):
        self.design, self.par, self.n, self.nt = design, par, n, nt
        self.z_f = np.linspace(0, par.L, n + 1)
        self.kv = par.darcy * R                                     # v = -kv dp/dz
        self.div = construct_div((n, 3), self.z_f, nu=0)            # nu = 0: Cartesian, along the bed
        self.numjac = NumJac((n, 3))                                # storage and uptake, cell by cell
        self.numjac_q = NumJac(shape_in=(n, 3), shape_out=(n, 2))   # new loadings, cell by cell
        self.lift = construct_coefficient_matrix(np.array([0.0, 0.0, 1.0]), shape=((n, 1), (n, 3)))      # p out of (c1, c2, p)
        self.lift.eliminate_zeros()
        # Pressure at the two ends, outward normal: given pressure p = d; closed end dp/dn = 0 (no flow, Darcy);
        # given feed velocity at z = 0: v = -kv dp/dz = +kv dp/dn, so dp/dn = v_feed/kv = d.
        given, closed, feed = {"a": 0, "b": 1, "d": 1}, {"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 1}
        ends = {"press": (given, closed), "ads": (feed, given), "bd": (closed, given), "evac": (given, closed)}
        self.mixing = self._dispersion_operators() if par.dispersion else None
        self.ops = {m: self._operators(m in ("press", "ads"), bc, limiter) for m, bc in ends.items()}

    def _operators(self, inflow, bc, limiter):
        n = self.n
        grad, g_left, g_right = construct_grad((n, 1), self.z_f, bc=bc, shapes_d=((1, 1), (1, 1)))
        p_left = construct_boundary_value_matrices((n, 1), self.z_f, bc=bc[0], bound_id=0, shape_d=(1, 1))
        out, value = {"outflow": True}, {"a": 0, "b": 1, "d": 1}    # gas leaves with the cell state; feed: value = d
        tvd = ConvFluxTVD((n, 3), self.z_f, bc=(value if inflow else out, out), tvd_limiter=limiter,
                          shapes_d=((1, 3) if inflow else None, None))
        return {"grad": grad @ self.lift, "left": g_left.toarray().ravel(), "right": g_right.toarray().ravel(),
                "p_left": p_left[0] @ self.lift, "p_left_d": float(p_left[1].toarray()[0, 0]), "tvd": tvd, "inflow": inflow}

    def _dispersion_operators(self):
        """Gradient of the CO2 fraction, zero at the two ends, and arithmetic face mean of the gas concentration."""
        n, closed = self.n, {"a": 1, "b": 0, "d": 0}
        grad, _ = construct_grad((n, 1), self.z_f, bc=(closed, closed))
        both = ({"outflow": True}, {"outflow": True})
        from_left, _ = construct_convflux_upwind((n, 1), self.z_f, bc=both, v=1.0)
        from_right, _ = construct_convflux_upwind((n, 1), self.z_f, bc=both, v=-1.0)
        return grad, 0.5 * (from_left - from_right)

    def _dispersion(self, u):
        """Dispersive face fluxes -D_L c dy/dz of CO2 and the opposite flux of N2 (Eqs. A.2 and 42), with Jacobian."""
        par, n, (grad, mean) = self.par, self.n, self.mixing
        D_L = 0.7 * par.D_m + 0.5 * self.design.v_feed * 2 * par.r_p
        c = u[:, 0] + u[:, 1]
        y = u[:, 0] / c
        slope, c_face = grad @ y, mean @ c
        dy = construct_coefficient_matrix(np.stack([(1 - y) / c, -y / c, 0 * y], axis=1), shape=((n, 1), (n, 3)))
        dc = construct_coefficient_matrix(np.array([1.0, 1.0, 0.0]), shape=((n, 1), (n, 3)))
        jac = -D_L * (construct_coefficient_matrix(c_face.reshape(-1, 1)) @ grad @ dy
                      + construct_coefficient_matrix(slope.reshape(-1, 1)) @ mean @ dc)
        share = construct_coefficient_matrix(np.array([1.0, -1.0, 0.0]), shape=((n + 1, 3), (n + 1, 1)))
        return (-D_L * c_face * slope)[:, None] * np.array([1.0, -1.0, 0.0]), share @ jac

    # -- one time step ---------------------------------------------------------------------------------------------

    def _uptake(self, u, q_old, dt):
        """New loadings for the state `u` (implicit driving force, solved for q), and the factors of the elimination."""
        par, c = self.par, u[:, :2]
        T = u[:, 2] / (c[:, 0] + c[:, 1])
        h1, h2, dH1, dH2 = par.henry(c[:, 0], c[:, 1], T)
        k = par.k_ldf * (BAR / (R * u[:, 2]))**par.D_exponent if par.D_exponent else par.k_ldf
        a = np.stack([1 / (1 + dt * k / h1), 1 / (1 + dt * k / h2)], axis=1)
        return a * (q_old + dt * (k * c.T).T), a, np.stack([dH1, dH2], axis=1), T

    def _local(self, u, u_old, q_old, dt):
        """Storage and uptake terms of the three balances, shape (n, 3)."""
        par, phi = self.par, self.par.phi
        q, _, dH, T = self._uptake(u, q_old, dt)
        rate = (q - q_old) / dt
        T_old = u_old[:, 2] / (u_old[:, 0] + u_old[:, 1])
        heat = self._solid_heat(q) * (T - (par.T_feed if par.isothermal else T_old)) / dt
        heat = heat + phi * (par.Cpa * T * rate.sum(1) + (dH * rate).sum(1))
        return np.concatenate([(u[:, :2] - u_old[:, :2]) / dt + phi * rate,
                               ((u[:, 2] - u_old[:, 2]) / dt + heat / par.Cpg)[:, None]], axis=1)

    def _solid_heat(self, q):
        """Heat capacity of the loaded solid per gas volume; very large in the isothermal variant."""
        par = self.par
        return 1e7 if par.isothermal else par.phi * (par.rho_s * par.Cps + par.Cpa * q.sum(1))

    def _inlet(self, step, u, d_left):
        """p = P/R at the feed end during the feed steps (0 in the other steps)."""
        op = self.ops[step]
        return float((op["p_left"] @ u.ravel())[0] + op["p_left_d"] * d_left) if op["inflow"] else 0.0

    def _fluxes(self, step, u, d_left, d_right):
        """Face fluxes v (c1, c2, p) and their Jacobian."""
        op, par, flat = self.ops[step], self.par, u.ravel()
        v = -self.kv * (op["grad"] @ flat + op["left"] * d_left + op["right"] * d_right)
        dv = -self.kv * op["grad"]
        if not op["inflow"]:
            flux, jac, jac_v = op["tvd"](u, v.reshape(-1, 1), jac_v=True)
            return flux, jac + jac_v @ dv
        p0 = self._inlet(step, u, d_left)
        w = np.array([par.y_feed / par.T_feed, (1 - par.y_feed) / par.T_feed, 1.0])     # feed state per unit p
        flux, jac, jac_d, _, jac_v = op["tvd"](u, v.reshape(-1, 1), d=((w * p0).reshape(1, 3), None), jac_v=True)
        jac = jac + jac_v @ dv
        if step == "ads":                                           # the inlet pressure follows the bed
            jac = jac + jac_d @ (sp.csc_array(w.reshape(3, 1)) @ op["p_left"])
        return flux, jac

    def _ends(self, step, t):
        """Boundary data (left, right) at time `t` of a step (Eqs. 57 to 59)."""
        d, e, b = self.design, np.exp(-self.par.lam * t), BAR / R
        return {"press": (b * (d.P_H - (d.P_H - d.P_L) * e), 0.0), "ads": (d.v_feed / self.kv, b * d.P_H),
                "bd": (0.0, b * (d.P_I + (d.P_H - d.P_I) * e)), "evac": (b * (d.P_L + (d.P_I - d.P_L) * e), 0.0)}[step]

    @staticmethod
    def _damped(x, dx):
        """Newton update, halved until pressure and N2 keep a fifth of their value and T moves by less than 60 K."""
        T, f = x[:, 2] / (x[:, 0] + x[:, 1]), 1.0
        for _ in range(60):
            y = x - f * dx
            y[:, 0] = np.maximum(y[:, 0], 0.1 * x[:, 0])
            if np.all(y[:, 1:] > 0.2 * x[:, 1:]) and np.all(np.abs(y[:, 2] / (y[:, 0] + y[:, 1]) - T) < 60.0):
                return y
            f *= 0.5
        raise RuntimeError("no admissible Newton step")

    # codehealth: allow params -- the arguments of one time step
    def _implicit_step(self, step, u_old, q_old, dt, ends):
        """One backward-Euler step by Newton's method; returns the state, its fluxes and the factorised Jacobian."""
        x = u_old.copy()
        for it in range(60):
            g, jac = self.numjac(lambda y: self._local(y, u_old, q_old, dt), x)
            flux, jac_f = self._fluxes(step, x, *ends)
            if self.mixing:
                mix, jac_m = self._dispersion(x)
                flux, jac_f = flux + mix, jac_f + jac_m
            res = g.ravel() + self.div @ flux.ravel()
            lu = splu(jac + self.div @ jac_f)
            dx = lu.solve(res).reshape(self.n, 3)
            # shorter steps when the limiter makes the iteration cycle
            x_old, x = x, self._damped(x, dx * (1.0 if it < 8 else 0.5 if it < 25 else 0.2))
            if np.max(np.abs(dx) / self.scale) < 1e-5:           # quadratic: the next step would be far smaller
                return x, flux + (jac_f @ (x - x_old).ravel()).reshape(flux.shape), lu
        raise RuntimeError(f"no convergence in step {step}")

    # -- one cycle -------------------------------------------------------------------------------------------------

    # codehealth: allow params -- the arguments of one time step
    def _tangent(self, tangent, u, u_old, q_old, dt, lu):
        """Derivative of the new state with respect to the start of the cycle, from the solved step."""
        n, par, phi = self.n, self.par, self.par.phi
        q, a, dH, T = self._uptake(u, q_old, dt)
        c_old = u_old[:, 0] + u_old[:, 1]
        T_old, heat = u_old[:, 2] / c_old, self._solid_heat(q)
        B = np.zeros((n, 3, 5))                                     # d(residual)/d(old state)
        B[:, 0, 0] = B[:, 1, 1] = B[:, 2, 2] = -1 / dt
        B[:, 0, 3], B[:, 1, 4] = phi * (a[:, 0] - 1) / dt, phi * (a[:, 1] - 1) / dt
        free = 0.0 if par.isothermal else 1.0
        B[:, 2, 0] = B[:, 2, 1] = free * heat / dt * T_old / c_old / par.Cpg
        B[:, 2, 2] -= free * heat / dt / c_old / par.Cpg
        for j in (0, 1):
            B[:, 2, 3 + j] = phi / par.Cpg / dt * (free * par.Cpa * a[:, j] * (T - T_old)
                                                  + (par.Cpa * T + dH[:, j]) * (a[:, j] - 1))
        old = tangent.reshape(n, 5, 5 * n)
        du = -lu.solve(np.matmul(B, old).reshape(3 * n, 5 * n))
        _, dq_du = self.numjac_q(lambda x: self._uptake(x, q_old, dt)[0], u)
        dq = (dq_du @ du).reshape(n, 2, 5 * n) + a[:, :, None] * old[:, 3:]
        return np.concatenate([du.reshape(n, 3, 5 * n), dq], axis=1).reshape(5 * n, 5 * n)

    def _power(self, step, flux, p0, ends):
        """Ideal power over eps pi r_in^2 gamma/(gamma-1), W/m2 (Eqs. 66 to 69): blower on the feed, pump on the vents."""
        a = (self.par.gamma - 1) / self.par.gamma
        if step in ("press", "ads"):
            return flux[0, 2] * R * max((p0 * R / BAR / self.par.P_flue)**a - 1, 0.0)
        if step == "bd":
            return flux[-1, 2] * R * max((BAR / (ends[1] * R))**a - 1, 0.0)
        return -flux[0, 2] * R * max((BAR / (ends[0] * R))**a - 1, 0.0)

    def cycle(self, state, tangent=False, record=None):
        """March one cycle from `state` (n, 5).

        Returns the end state, the 5n by 5n derivative of end with respect to start (or None), and per step the CO2
        and N2 that crossed z = 0 and z = L (mol) and the ideal work (J). `record` collects the state after each step.
        """
        par, d = self.par, self.design
        u, q = state[:, :3], state[:, 3:]
        M = np.eye(5 * self.n) if tangent else None
        area, totals = par.eps * np.pi * par.r_in**2, {}
        for step, nt, dur in zip(STEPS, self.nt, d.times):
            g, acc = self.grading[step], np.zeros(5)
            ts = dur * np.expm1(np.linspace(0, 1, nt + 1) * g) / np.expm1(g)
            for k in range(nt):
                dt, ends = ts[k + 1] - ts[k], self._ends(step, ts[k + 1])
                u_new, flux, lu = self._implicit_step(step, u, q, dt, ends)
                if tangent:
                    M = self._tangent(M, u_new, u, q, dt, lu)
                u, q = u_new, self._uptake(u_new, q, dt)[0]
                power = par.gamma / (par.gamma - 1) * self._power(step, flux, self._inlet(step, u, ends[0]), ends)
                acc += dt * area * np.array([*flux[0, :2], *flux[-1, :2], power])
            totals[step] = acc
            if record is not None:
                record[step] = np.concatenate([u, q], axis=1)
        return np.concatenate([u, q], axis=1), M, totals

    def start(self, y=0.5):
        """Bed at P_L and feed temperature with a uniform gas of CO2 fraction `y`, in equilibrium."""
        par, c = self.par, self.design.P_L * BAR / R / self.par.T_feed
        u = np.tile([y * c, (1 - y) * c, c * par.T_feed], (self.n, 1))
        h1, h2, _, _ = par.henry(u[:, 0], u[:, 1], par.T_feed)
        return np.column_stack([u, h1 * u[:, 0], h2 * u[:, 1]])

    def periodic(self, state=None, tol=1e-6, max_iter=25, y0=0.5, plain=0):
        """Cyclic steady state by Newton's method on the cycle map.

        `plain` cycles are marched first; at least three from `start(y0)` when no `state` is given. Returns a dictionary with the state, the
        largest scaled change over the last cycle, the number of cycles and the totals of `cycle`.
        """
        if state is None:
            state, plain = self.start(y0), max(plain, 3)
        for _ in range(plain):
            state, _, _ = self.cycle(state)
        cycles = plain
        gap = 1.0
        for _ in range(max_iter):
            end, M, totals = self.cycle(state, tangent=gap > 1e-4)    # below 1e-4 the next cycle is normally the last
            if M is None and np.max(np.abs(end - state) / self.state_scale) >= tol:
                end, M, totals = self.cycle(state, tangent=True)
            cycles += 1
            change = (end - state).ravel()
            gap = np.max(np.abs(change.reshape(-1, 5)) / self.state_scale)
            if gap < tol:
                return {"state": end, "gap": gap, "cycles": cycles, "totals": totals}
            dx = np.linalg.solve(np.eye(change.size) - M, change)
            shrink = np.max(np.where(dx < 0, -dx / state.ravel(), 0.0))
            state = state + (min(1.0, 0.9 / max(shrink, 1e-30)) * dx).reshape(state.shape)
        raise RuntimeError("the cycle did not become periodic")

    def performance(self, totals):
        """Purity, recovery (%), productivity (mol/m3 adsorbent/s) and ideal works (kWh/t) of a periodic cycle."""
        par, d = self.par, self.design
        co2, n2 = -totals["evac"][0], -totals["evac"][1]
        fed = totals["press"][0] + totals["ads"][0]
        per_t = 1 / (KWH * co2 * M_CO2)
        solid = (1 - par.eps) * np.pi * par.r_in**2 * par.L
        return {"purity": 100 * co2 / (co2 + n2), "recovery": 100 * co2 / fed,
                "productivity": co2 / solid / sum(d.times),
                "W_c": per_t * (totals["press"][4] + totals["ads"][4]), "W_v": per_t * (totals["bd"][4] + totals["evac"][4]),
                "balance": (fed - co2 - totals["ads"][2] - totals["bd"][2]) / fed}


# -- operating points on two or more time steps ----------------------------------------------------------------------

def steps(m):
    """Time steps in the four steps of the cycle: 41 per cycle for m = 1, 82 for 2, 164 for 4."""
    return tuple(m * k for k in (8, 8, 10, 15))


# codehealth: allow params -- design, constants and numerical settings are separate concepts
def solve_point(design, par=Params(), levels=(1, 2), state=None, nts=None, plain=0, **kw):
    """Cyclic steady state of one design on each time step of `levels`, warm-started from level to level.
    `plain` cycles are marched before Newton's method when `state` comes from another design.

    Returns a dictionary: `runs` (performance per level), `states`, `fields` (extrapolated to zero step in the first order of
    backward Euler; the single level when only one is given), `state`, `column` and `result` of the last level.
    """
    runs, states = [], []
    for nt in nts or [steps(m) for m in levels]:
        column = Column(design, par, nt=nt, **kw)
        result = column.periodic(state, plain=plain)
        state, plain = result["state"], 0
        runs.append(column.performance(result["totals"]))
        states.append(state)
    fields = runs[-1] if len(runs) == 1 else {k: 2 * runs[-1][k] - runs[-2][k] for k in runs[-1]}
    return {"runs": runs, "fields": fields, "state": state, "states": states, "column": column, "result": result}


def refine(state, factor=2):
    """Start for a finer grid: each cell value copied into `factor` cells."""
    return np.repeat(state, factor, axis=0)


# -- energy of a design ----------------------------------------------------------------------------------------------

def energy(works, eta_v, eta_c=0.72):
    """Energy in kWh per t of CO2 from the ideal works `W_v` (vacuum pump) and `W_c` (compressor)."""
    return works["W_v"] / eta_v + works["W_c"] / eta_c


def penalty(vacuum, compressed, eta_v, eta_c=0.72, better=1.0):
    """Extra energy of the compressed route over the vacuum-only route, % (negative: compression costs less).

    The pump has the efficiency `eta_v` in the vacuum-only route and `better * eta_v` in the compressed one.
    """
    return 100 * (energy(compressed, better * eta_v, eta_c) / energy(vacuum, eta_v, eta_c) - 1)


def turning_ratio(vacuum, compressed, better=1.0):
    """Ratio eta_v/eta_c at which both routes cost the same: vacuum work saved over compression work added.

    `eta_v` belongs to the vacuum-only route; the pump is `better` times as efficient in the compressed one.
    """
    return (vacuum["W_v"] - compressed["W_v"] / better) / (compressed["W_c"] - vacuum["W_c"])


def turning_eta(vacuum, compressed, eta_c=0.72):
    """Vacuum pump efficiency at which both routes cost the same, the one root of the difference on [0.05, 1]."""
    roots = find_roots(lambda e: energy(vacuum, e, eta_c) - energy(compressed, e, eta_c), 0.05, 1.0)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"expected one turning point, found {roots}")
    return roots[0]


# Ideal works of the two designs, kWh per t of CO2, from the run of this page (a claim holds them to it). Conditions:
# dry flue gas with 15 % CO2 at 25 degC and 1 bar, purity and recovery 90 %, zeolite 13X, basic four-step cycle.
STORED = {"vacuum": {"W_v": 111.99, "W_c": 1.28}, "compressed": {"W_v": 90.15, "W_c": 44.04}}


def blower_works(works, design, P_flue, par=Params()):
    """Works of a design when the flue gas reaches the machine at `P_flue` <= 1 bar instead of 1 bar.

    The ideal work of the compressor grows with the pressure ratio; the inlet pressure is P_H plus Darcy's pressure drop
    at the feed velocity. The gas of the pressurisation step between P_flue and 1 bar is left out.
    """
    inlet = design.P_H + design.v_feed / par.darcy * par.L / BAR
    return {"W_v": works["W_v"], "W_c": works["W_c"] * par.ideal_work(inlet / P_flue) / par.ideal_work(inlet)}


def compare_routes(eta_v, eta_c=0.72, ratio=COMPRESSED.P_H, tie=5.0):
    """Energy of both routes for your two machines, from the stored works of the two designs.

    Parameters
    ----------
    eta_v, eta_c : float
        Efficiency of the vacuum pump and of the compressor as fractions: ideal isentropic work to 1 bar over
        measured electric energy.
    ratio : float
        Pressure ratio that the compressor delivers in the compressed route: 1.47 bar over the pressure at which the
        flue gas reaches the machine. Above 1.47 when ducts, cooler and dryer take it below 1 bar; the vacuum-only
        route then needs a blower too, and its work is added.
    tie : float
        Difference in % below which the function gives no preference (CHOSEN).

    Returns
    -------
    dict
        `vacuum_only` and `compressed` (kWh per t of CO2), `penalty` (%), `turning_ratio` and `verdict`.
    """
    for name, value in (("eta_v", eta_v), ("eta_c", eta_c)):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} = {value}: give a fraction between 0 and 1, not a percentage")
    if not COMPRESSED.P_H <= ratio <= 1.65:
        raise ValueError(f"ratio = {ratio}: give {COMPRESSED.P_H} to 1.65. For gas that arrives above 1 bar the stored "
                         "vacuum-only design is not the right one: solve a new design")
    P_flue = COMPRESSED.P_H / ratio
    vacuum, compressed = (blower_works(STORED[k], d, P_flue) for k, d in (("vacuum", VACUUM), ("compressed", COMPRESSED)))
    extra = penalty(vacuum, compressed, eta_v, eta_c)
    verdict = "too close to call" if abs(extra) < tie else "vacuum only" if extra > 0 else "compress first"
    return {"vacuum_only": energy(vacuum, eta_v, eta_c), "compressed": energy(compressed, eta_v, eta_c),
            "penalty": extra, "turning_ratio": turning_ratio(vacuum, compressed), "verdict": verdict}


def printed_works(total, vacuum_part, eta=0.72):
    """Ideal works behind a printed total energy and the part of it that belongs to the vacuum pump."""
    return {"W_v": vacuum_part * eta, "W_c": (total - vacuum_part) * eta}


# -- the pilot plant of Krishnamurthy et al. (2014) ------------------------------------------------------------------

PILOT = Params(b0n=2.50e-6, Ubn=-15820.0)     # nitrogen constants as printed in their Table 1


def pilot_efficiency(measured, model72):
    """Pump efficiency that carries the model energy at 72 % to the measured energy."""
    return 0.72 * np.asarray(model72) / np.asarray(measured)


# codehealth: allow params -- printed data of the pilot plant
def pilot_upper_bound(table, r_in=0.15, L=0.867, eps=0.428, qsbn=6613.55, T=298.15):
    """Largest pump efficiency that the measured purity, recovery, productivity and pressures allow, per run.

    No column model. The ideal work is taken too high: the whole product is pumped from the lowest pressure P_L, all CO2
    that is lost leaves in the blowdown at its end pressure P_I, and the blowdown removes the nitrogen of a bed that
    holds no CO2. Too much ideal work over the measured energy is an upper bound on the efficiency.
    """
    par, a = PILOT, (PILOT.gamma - 1) / PILOT.gamma
    t = table
    bed = np.pi * r_in**2 * L
    cycle = t.t_press_s + t.t_ads_s + t.t_bd_s + t.t_evac_s
    co2 = t.productivity_exp * (1 - eps) * bed * cycle / 86400 / M_CO2                        # mol per cycle
    henry_n2 = qsbn * par.b0n * np.exp(-par.Ubn / (R * T))
    n2_per_bar = BAR * bed * (eps + (1 - eps) * henry_n2) / (R * T)
    x = t.P_I_bar
    blowdown = n2_per_bar * R * T / a * ((1 - x**(1 - a)) / (1 - a) - (1 - x))                # work integrated over P
    lost = co2 * (100 / t.recovery_exp - 1) * par.ideal_work(1 / x, T)
    product = co2 * 100 / t.purity_exp * par.ideal_work(1 / t.P_L_bar, T)
    return ((product + blowdown + lost) / (co2 * M_CO2 * KWH) / t.E_exp).to_numpy()


def feed_compression(ratio, recovery, y=0.15, eta=1.0):
    """Energy to compress the whole feed by `ratio`, kWh per t of CO2 recovered (recovery in %)."""
    return Params().ideal_work(ratio) / (y * np.asarray(recovery) / 100 * M_CO2 * KWH) / eta


def mean_deviation(model, measured):
    """Mean of |measured/model - 1| in %, the measure of Table 2 of Krishnamurthy et al."""
    return 100 * float(np.mean(np.abs(np.asarray(measured) / np.asarray(model) - 1)))


def best_constant(measured):
    """Smallest `mean_deviation` of one constant energy for all runs (the optimum lies at a datum)."""
    return min(mean_deviation(c, measured) for c in np.asarray(measured, dtype=float))


# -- the runs of the page --------------------------------------------------------------------------------------------

VARIANTS = {   # reading: change of the parameters (all at the fixed designs)
    "page": {},
    "pressure rate 0.1 1/s": {"lam": 0.1},
    "heat of adsorption dU": {"heat_RT": 0.0},
    "N2 capacity +10 %": {"qsbn": 1.1 * Params.qsbn},
    "D_p = D_m/3 (as printed)": {"tortuosity": 3.0},
    "D_p = D_m, as 1/P": {"D_exponent": 1.0},
    "D_p = D_m/3, as 1/P": {"D_exponent": 1.0, "tortuosity": 3.0},
    "isothermal": {"isothermal": True},
}
TWO_LEVELS = ("D_p = D_m/3, as 1/P", "isothermal")     # ends of the range: solved on 41 and 82 steps and extrapolated
TAU = Params(tortuosity=3.0)
MIXED = Params(dispersion=True)
AS_PRINTED = replace(BASE_CASE, t_ads=15.0)


def extrapolate(coarse, fine):
    """First-order extrapolation in the time step from two levels with twice the steps."""
    return {k: 2 * fine[k] - coarse[k] for k in fine}


def design_of(row):
    """Design of one row of Table 6."""
    return Design(row.t_ads_s, row.t_bd_s, row.t_evac_s, row.P_I_bar, row.P_L_bar, row.P_H_bar, row.v_feed_m_s)


def solve_designs():
    """Designs V (three time levels) and W (two), both compared on the first two levels."""
    v, w = solve_point(VACUUM, levels=(1, 2, 4)), solve_point(COMPRESSED)
    v["fine"], v["fields"] = v["fields"], extrapolate(*v["runs"][:2])
    return v, w


def solve_table6(table, stored, v, w):
    """Fields of the seven optima of Table 6 by P_L: four rows live, the three rows of `stored` from file."""
    rows = {r["P_L_bar"]: {k: r[k] for k in ("purity", "recovery", "productivity", "W_v", "W_c")}
            for r in stored.to_dict("records")}
    for r in table.itertuples():
        if r.P_L_bar not in rows:
            near = v if r.P_H_bar == 1.0 else w
            rows[r.P_L_bar] = solve_point(design_of(r), state=near["state"], plain=2)["fields"]
    return [rows[p] for p in table.P_L_bar]


def solve_base():
    """The base case of Table 4 under the readings of the page, warm-started from the first."""
    base = solve_point(BASE_CASE)
    start = {"state": base["state"]}
    return {"page": base, "tau": solve_point(BASE_CASE, TAU, **start), "mixed": solve_point(BASE_CASE, MIXED, **start),
            "printed": solve_point(AS_PRINTED, replace(TAU, dispersion=True), **start)}


def solve_variants(v, w):
    """Fields of both designs under every reading of `VARIANTS`, on 41 steps per cycle; those of `TWO_LEVELS` extrapolated."""
    out = {"page": (v["runs"][0], w["runs"][0])}
    for name, change in VARIANTS.items():
        if change:
            par = Params(**change)
            starts = (None, None) if par.isothermal else (v["state"], w["state"])
            levels = (1, 2) if name in TWO_LEVELS else (1,)
            out[name] = tuple(solve_point(d, par, levels=levels, state=s)["fields"] for d, s in zip((VACUUM, COMPRESSED), starts))
    return out


def solve_numerics(v):
    """Runs behind the grid, order and start checks of design V."""
    coarse = {"levels": (1,), "state": v["state"]}
    starts = [Column(VACUUM, nt=steps(1)).periodic(y0=y, tol=1e-8) for y in (0.05, 0.9)]
    return {"fine_grid": solve_point(VACUUM, levels=(1,), state=refine(v["state"]), n=60)["fields"],
            "upwind": solve_point(VACUUM, limiter=upwind, **coarse)["fields"],
            "evac_left": solve_point(VACUUM, nts=[(32, 32, 40, 30)], state=v["state"])["fields"],
            "starts": [s["state"] for s in starts]}


def plain_cycles(y0, cycles=3):
    """State, scaled change and CO2 balance after a few plain cycles, without Newton's method."""
    column = Column(VACUUM, nt=steps(1))
    state = column.start(y0)
    for _ in range(cycles):
        old = state
        state, _, totals = column.cycle(old)
    return state, float(np.max(np.abs(state - old) / column.state_scale)), column.performance(totals)["balance"]


def profiles(point):
    """State of the bed at the end of the four steps of the periodic cycle, by step."""
    record = {}
    point["column"].cycle(point["state"], record=record)
    return record


def co2_fraction(state):
    """CO2 mole fraction of the gas per cell."""
    return state[:, 0] / (state[:, 0] + state[:, 1])


# -- scores: each claim and its break rows call the same function ----------------------------------------------------

def e72(fields, eta=0.72):
    """Energy with one efficiency for both machines, kWh/t."""
    return energy(fields, eta, eta)


def table6_scores(rows, printed, eta=0.72):
    """Lowest purity and recovery and the distance to the printed total energies (% of the printed value)."""
    dev = np.array([100 * (e72(f, eta) / e - 1) for f, e in zip(rows, printed)])
    return {"t6_min_purity": min(f["purity"] for f in rows), "t6_min_recovery": min(f["recovery"] for f in rows),
            "t6_rms": float(np.sqrt(np.mean(dev**2))), "t6_low": dev.min(), "t6_high": dev.max()}


# codehealth: allow params -- each efficiency is a break-row argument
def pair_scores(v, w, eta_low=0.30, eta_mid=0.50, eta_c=0.72):
    """What the two designs say about the choice of route."""
    ratio = turning_ratio(v, w)
    return {"feasible": min(v["purity"], v["recovery"], w["purity"], w["recovery"]),
            "gap72": penalty(v, w, 0.72, eta_c), "gap50": penalty(v, w, eta_mid, eta_c),
            "gap30": penalty(v, w, eta_low, eta_c), "tie30": abs(penalty(v, w, eta_low, eta_c)),
            "turn_ratio": ratio, "turn_eta": ratio * eta_c, "eta_c_needed": eta_low / ratio,
            "productivity_ratio": w["productivity"] / v["productivity"]}


def printed_scores(totals, vacuum_parts, eta_c=0.72, err=0.0):
    """The same choice from the printed optima alone; `err` moves both readings of Fig. 13 to the worst corner."""
    v, w = (printed_works(t, p + s * err) for t, p, s in zip(totals, vacuum_parts, (-1, 1)))
    return {"p_gap72": penalty(v, w, 0.72, eta_c), "p_gap50": penalty(v, w, 0.50, eta_c),
            "p_gap30": penalty(v, w, 0.30, eta_c), "p_turn": turning_ratio(v, w)}


def mild_scores(optima, vacuum_reading="page"):
    """The compressed designs of the offline search (reading of the page) against its best vacuum-only design, by pressure."""
    def works(row):
        return {"W_v": 0.72 * row.E_vacuum_at_072, "W_c": 0.72 * row.E_compression_at_072}

    alone = optima[(optima.reading == vacuum_reading) & (optima.P_H_bar == 1)]
    base = works(alone.loc[alone.E_total_at_eta_v.idxmin()])
    rows = optima[(optima.reading == "page") & (optima.P_H_bar > 1)].sort_values("P_H_bar")
    return [{"P_H": r.P_H_bar, "eta_v": r.eta_v, "gap50": penalty(base, works(r), 0.50), "gap30": penalty(base, works(r), 0.30),
             "turn_ratio": turning_ratio(base, works(r)), "E30": energy(works(r), 0.30)} for r in rows.itertuples()]


def pilot_scores(table, extra, eta=0.30):
    """Pump efficiencies behind the pilot-plant energies: Table 2, and with the two further runs of Fig. 14."""
    eff, bound = pilot_efficiency(table.E_exp, table.E_eta72), pilot_upper_bound(table)
    measured, model = (np.r_[table[a], extra[b]] for a, b in (("E_exp", "E_measured_kWh_t"), ("E_eta72", "E_model_eta72_kWh_t")))
    return {"pilot_median": float(np.median(eff)), "pilot_low": eff.min(), "pilot_high": eff.max(), "pilot_bound": bound.max(),
            "pilot_dev": mean_deviation(table.E_eta72 * 0.72 / eta, table.E_exp),
            "pilot_dev10": mean_deviation(model * 0.72 / eta, measured),
            "pilot_median10": float(np.median(pilot_efficiency(measured, model)))}


def variant_scores(variants):
    """Turning ratio and penalties of every reading, and the extremes over the readings."""
    rows = {k: {**pair_scores(v, w), "V": v, "W": w} for k, (v, w) in variants.items()}
    ratios = [r["turn_ratio"] for r in rows.values()]
    return rows, {"var_low": min(ratios), "var_high": max(ratios), "var_spread": max(abs(r - 0.5) for r in ratios),
                  "var_gap50": min(r["gap50"] for r in rows.values()), "var_tie30": max(r["tie30"] for r in rows.values())}


def order_score(runs):
    """Self-convergence order in time of the energy of design V from three levels."""
    values = dict(zip((41, 82, 164), (e72(f) for f in runs)))
    return observed_orders(lambda n: values[n], (41, 82, 164))["orders"][0]


# codehealth: allow params -- each condition is a break-row argument
def blower_score(points, P_flue=0.9, scaled=True, eta_v=0.50, eta_c=0.72):
    """Largest error of `blower_works` in the energy of either route, %, against Eqs. 66 and 67 with that P_flue."""
    worst = 0.0
    for p in points:
        d, run = p["column"].design, p["runs"][1]
        column = Column(d, Params(P_flue=P_flue), nt=steps(2))
        exact = column.performance(column.cycle(p["states"][1])[2])
        quick = blower_works(run, d, P_flue) if scaled else run
        worst = max(worst, abs(100 * (energy(quick, eta_v, eta_c) / energy(exact, eta_v, eta_c) - 1)))
    return worst


# -- the table of independent check values ---------------------------------------------------------------------------

def _closed_rows():
    par, T = Params(), 298.15

    def loading(p1, p2):
        c1, c2 = p1 * BAR / (R * T), p2 * BAR / (R * T)
        h1, h2, _, _ = par.henry(c1, c2, T)
        return h1 * c1, h2 * c2

    def constant(k, U):
        return k * np.exp(-U / (R * T))

    rows = {"iso_b_co2": constant(par.b0, par.Ub), "iso_d_co2": constant(par.d0, par.Ud), "iso_b_n2": constant(par.b0n, par.Ubn),
            "iso_q_co2_feed": loading(0.15, 0.85)[0], "iso_q_n2_feed": loading(0.15, 0.85)[1],
            "iso_q_co2_pure_002bar": loading(0.02, 0)[0], "iso_q_co2_pure_018bar": loading(0.18, 0)[0],
            "iso_q_n2_pure_1bar": loading(0, 1.0)[1], "iso_heat_co2_dilute": par.henry(0.0, 0.0, T)[2],
            "ldf_coefficient_no_tortuosity": par.k_ldf, "darcy_v_per_gradient": par.darcy}
    rows.update({f"work_J_mol_{p}": par.ideal_work(1 / p) for p in (0.02, 0.03, 0.07)})
    rows["work_J_mol_feed_1.47"] = par.ideal_work(1.47)
    return rows


def _pilot_rows(t, extra):
    eff, bound = pilot_efficiency(t.E_exp, t.E_eta72), pilot_upper_bound(t)
    more = pilot_efficiency(extra.E_measured_kWh_t, extra.E_model_eta72_kWh_t)
    all_exp = np.r_[t.E_exp, extra.E_measured_kWh_t]
    s = pilot_scores(t, extra)
    impurity = (100 - t.purity_exp) / (100 - t.purity_theo)
    rows = {f"pilot_eta_run{i + 1}": v for i, v in enumerate(eff)}
    rows.update({f"pilot_eta_upper_run{i + 1}": v for i, v in enumerate(bound)})
    rows.update({"pilot_eta_median8": s["pilot_median"], "pilot_eta_median10": s["pilot_median10"],
                 "pilot_eta_run_fig14_6": more[0], "pilot_eta_run_fig14_7": more[1], "pilot_dev30_8": s["pilot_dev"],
                 "pilot_dev72_8": mean_deviation(t.E_eta72, t.E_exp), "pilot_dev30_10": s["pilot_dev10"],
                 "pilot_devconst_8": best_constant(t.E_exp), "pilot_devconst_10": best_constant(all_exp),
                 "pilot_impurity_ratio_max": impurity.max(), "pilot_impurity_ratio_min": impurity.min()})
    return rows


def _cycle_rows(points):
    rows = {}
    for tag, f in points.items():
        rows.update({f"css_{tag}_purity": f["purity"], f"css_{tag}_recovery": f["recovery"],
                     f"css_{tag}_productivity": f["productivity"], f"css_{tag}_E72": e72(f), f"css_{tag}_vac72": f["W_v"] / 0.72,
                     f"css_{tag}_comp72": f["W_c"] / 0.72})
    for tail in ("", "_full"):
        a, b, v, w = (points[k + tail] for k in ("A", "B", "V", "W"))
        rows.update({f"css_E30_V{tail}": energy(v, 0.30), f"css_E30_W{tail}": energy(w, 0.30),
                     f"css_gain30_pct{tail}": -penalty(v, w, 0.30), f"css_breakeven_eta{tail}": turning_eta(v, w),
                     f"css_breakeven_printed_designs{tail}": turning_eta(a, b),
                     f"css_productivity_ratio{tail}": w["productivity"] / v["productivity"]})
    return rows


# codehealth: allow params -- the tables and the runs of the page
def check_rows(table6, fig13, pilot, extra, rows6, v, w, base):
    """The page's value for every row of `check_values.csv`.

    The rows `*_full` belong to the complete printed model. For the base case they are met with axial dispersion switched
    on; for the other designs the page gives its model without dispersion, conduction and wall, whose effect is smaller
    than the tolerance of those rows.
    """
    a, b = rows6[2], rows6[3]
    points = {"T4": base["page"]["fields"], "T4_full": base["mixed"]["fields"], "A": a, "A_full": a, "B": b, "B_full": b,
              "V": v["fields"], "V_full": v["fields"], "W": w["fields"], "W_full": w["fields"]}
    tot, vac = table6.E_total_kWh_t.to_numpy()[2:4], fig13.bd_evac_read_kWh_t.to_numpy()[2:4]
    pv, pw = (printed_works(t, x) for t, x in zip(tot, vac))
    printed = base["printed"]["fields"]
    return {**_closed_rows(), **_pilot_rows(pilot, extra), **_cycle_rows(points),
            "printed_E30_vsa": energy(pv, 0.30), "printed_E30_pvsa": energy(pw, 0.30), "printed_gap72_pct": penalty(pv, pw, 0.72),
            "printed_gap30_pct": penalty(pv, pw, 0.30), "printed_breakeven_eta": turning_eta(pv, pw),
            "css_T4_as_printed_purity": printed["purity"], "css_T4_as_printed_recovery": printed["recovery"]}
