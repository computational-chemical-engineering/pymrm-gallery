"""Vanadium redox-flow cell of Shah, Watt-Smith and Walsh (2008) and its vanadium balance.

``Case`` holds one set of parameters, every printed constant included. ``FlowCell`` is the transient
two-dimensional cell (two porous electrodes with collectors, a membrane, two tanks) on pymrm operators.
``Electrode1D`` is one electrode through its thickness on pymrm operators; ``cell_bvp`` and
``electrode_bvp`` solve the same thickness problem with scipy's ``solve_bvp``. The closed forms and the
analysis of the digitised maps are functions of a ``Case``. No plotting and no data loading.
"""

from dataclasses import dataclass, replace

import numpy as np
import pymrm
import scipy.sparse as sps
from pymrm.checks import find_roots
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize_scalar

F = 96485.33212  # C/mol
R = 8.314462618  # J/(mol K)


@dataclass(frozen=True)
class Case:
    """Parameters of one run, SI units; the defaults are Tables 2 to 5 of the paper (p. 8091)."""

    T: float = 300.15  # K, Table 2 (27 C)
    c_ox: float = 1053.0  # V(III) in the negative and V(IV) in the positive electrolyte at t = 0, Table 2
    c_ch: float = 27.0  # V(II) and V(V) at t = 0 (the charged species), Table 2
    c_H: float = 1200.0  # H+, Table 2
    c_HSO4: float = 1200.0  # HSO4-, Table 2
    flow: float = 1e-6  # volumetric flow of the pump, m3/s, Table 2
    current: float = 10.0  # A, Table 2
    h: float = 0.10  # electrode height, Table 3
    L_t: float = 4e-3  # electrode thickness, Table 3
    L_w: float = 0.10  # electrode width, Table 3
    L_m: float = 180e-6  # membrane thickness, Table 3
    L_c: float = 6e-3  # collector thickness, Table 3
    eps: float = 0.68  # porosity, Table 3
    d: float = 10e-6  # inter-fibre distance, Table 3
    V_T: float = 250e-6  # electrolyte per side, m3, Table 3 (its unit is a misprint, mL meant)
    A: float = 2e6  # specific surface, 1/m, Table 3
    k1: float = 1.75e-7  # m/s, Table 4 (fitted by the authors)
    k2: float = 3e-9  # m/s, Table 4
    E01: float = -0.255  # V, Table 4
    E02: float = 1.004  # V, Table 4
    c_f: float = 1200.0  # fixed sites of the membrane, Table 4
    D_neg: float = 2.4e-10  # V(II) and V(III), m2/s, Table 5
    D_pos: float = 3.9e-10  # V(IV) and V(V), Table 5
    D_HSO4: float = 1.23e-9  # Table 5
    D_SO4: float = 2.2e-10  # Table 5
    D_Hm: float = 1.4e-9  # H+ in the membrane, Table 5
    sigma_s: float = 500.0  # S/m, Table 5
    sigma_coll: float = 1000.0  # S/m, Table 5
    shift: float = 0.131  # V, added to the whole curve (p. 8094, fitted by the authors)
    D_H: float = 1.4e-9  # H+ in the electrolyte: CHOSEN, not printed
    velocity_factor: float = 1.0  # superficial velocity times A_out / flow; 1/eps is the literal reading
    tank_factor: float = 1.0  # tank exchange / flow; eps is the competing reading
    film: bool = True  # Eq. 24 on or off
    t_charge: float = 2017.0  # s (p. 8094)
    t_rest: float = 120.0  # s
    E_end: float = 0.6  # V, end of the discharge: CHOSEN

    @property
    def c_tot(self):
        """Vanadium per side, mol/m3."""
        return self.c_ox + self.c_ch

    @property
    def f(self):
        """F/(R T), 1/V."""
        return F / (R * self.T)

    @property
    def A_out(self):
        """Outlet cross-section, m2."""
        return self.L_t * self.L_w

    @property
    def V_e(self):
        """Electrode volume, m3."""
        return self.h * self.A_out

    @property
    def b(self):
        """Share of the electrolyte that is inside the electrode."""
        return self.eps * self.V_e / self.V_T

    @property
    def J(self):
        """Current density on the outer collector faces, A/m2."""
        return self.current / (self.h * self.L_w)

    @property
    def sigma_eff(self):
        """Electronic conductivity of the electrode, S/m."""
        return self.sigma_s * (1 - self.eps) ** 1.5

    @property
    def kappa_m(self):
        """Ionic conductivity of the membrane (Eq. 17), S/m."""
        return F * self.f * self.D_Hm * self.c_f


# ---------------------------------------------------------------- closed forms


def kappa_coefficients(p, negative=True, c_tot=None):
    """Ionic conductivity of Eq. 10 as ``k0 + k1 c`` in the oxidised (negative) or reduced (positive) vanadium.

    ``c`` is V(III) in the negative and V(IV) in the positive electrode; sulphate follows from Eq. 7.
    """
    ct = p.c_tot if c_tot is None else c_tot
    z, z_other, D = (3, 2, p.D_neg) if negative else (2, 1, p.D_pos)
    excess = p.c_H - p.c_HSO4
    pre = p.eps**1.5 * F * p.f
    k0 = pre * (D * z_other**2 * ct + p.D_H * p.c_H + p.D_HSO4 * p.c_HSO4
                + 4 * p.D_SO4 * (z_other * ct + excess) / 2)
    k1 = pre * (D * (z**2 - z_other**2) + 4 * p.D_SO4 * (z - z_other) / 2)
    return k0, k1


def kappa(p, c, negative=True, c_tot=None):
    """Effective ionic conductivity (Eq. 10), S/m."""
    k0, k1 = kappa_coefficients(p, negative, c_tot)
    return k0 + k1 * c


def delta(p, holdup=True):
    """Quasi-steady difference of the charged vanadium between inlet and outlet, mol/m3."""
    return p.current / (F * p.flow) * ((1 - p.b) if holdup else 1.0)


def soc_faraday(p, t=None):
    """State of charge 1 - c_av/c_III(0) from Eq. 34."""
    return p.current * (p.t_charge if t is None else t) / (F * p.V_T * p.c_ox)


def charge_limit(p):
    """State of charge at which the outlet runs out of V(III), quasi-steady electrode and tank."""
    return 1 - delta(p) * (1 - p.b / 2) / p.c_ox


def discharge_time(p, outlet_limit=True, holdup=True):
    """Closed form for the discharge time: the outlet runs out of V(II), quasi-steady electrode and tank.

    Raises
    ------
    ValueError
        When the charge of ``p.t_charge`` needs more V(III) than `charge_limit` allows, or is so short that the
        balance gives no positive time.
    """
    if soc_faraday(p) > charge_limit(p):
        raise ValueError(f"a charge of {p.t_charge:g} s reaches a state of charge of {soc_faraday(p):.3f}; "
                         f"the outlet runs out of V(III) at {charge_limit(p):.3f}: shorten t_charge")
    d = delta(p, holdup) * (1 - (p.b if holdup else 0.0) / 2) if outlet_limit else 0.0
    t = p.t_charge + F * p.V_T / p.current * (p.c_ch - d)
    if t <= 0:
        raise ValueError(f"a charge of {p.t_charge:g} s is too short for a quasi-steady balance: it gives {t:.0f} s of discharge")
    return t


def start_needed(p, t_charge, t_discharge, outlet_limit=True):
    """V(II) at the start that a discharge time needs, the closed form read backwards, mol/m3."""
    d = delta(p) * (1 - p.b / 2) if outlet_limit else 0.0
    return (t_discharge - t_charge) * p.current / (F * p.V_T) + d


def open_circuit(p, c_ch, slope=1.0):
    """Cell voltage without current at a uniform composition; ``slope=1/ln 10`` is Eq. 22 as printed."""
    return p.E02 - p.E01 + 2 * slope / p.f * np.log(c_ch / (p.c_tot - c_ch)) + p.shift


def lossy_volume(p):
    """Volume that replaces V_T when the tank sees ``eps`` times the electrode flow, m3."""
    return (p.V_T - p.eps * p.V_e) / p.eps + p.eps * p.V_e


# ---------------------------------------------------------------- grid helpers


def stretched_faces(length, n, growth):
    """Face positions of ``n`` (even) cells whose widths grow by ``growth`` from both ends."""
    w = growth ** np.minimum(np.arange(n), np.arange(n)[::-1]).astype(float)
    return length * np.concatenate(([0.0], np.cumsum(w))) / w.sum()


def _face_sides(shape, axis):
    """Matrices that pick, per face along ``axis``, the cell on the low and on the high side."""
    idx = np.arange(np.prod(shape)).reshape(shape)
    first, last = np.take(idx, [0], axis), np.take(idx, [-1], axis)
    low = np.concatenate((first, idx), axis).ravel()
    high = np.concatenate((idx, last), axis).ravel()
    cells = sps.eye_array(idx.size, format="csc")
    return cells[low, :], cells[high, :]


NEUMANN = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 0})  # dc/dn = 0 at both ends


# ---------------------------------------------------------------- the two-dimensional cell


class FlowCell:
    """Transient 2-D flow cell with tanks: one Newton system per time step.

    Unknowns, region-major (`pymrm.BlockLayout`): electronic potential of each collector plus electrode,
    V(III) in the negative and V(IV) in the positive electrode over ``c_tot``, the ionic potential over
    both electrodes, and the two tank concentrations. Potentials are in units of RT/F; each electronic
    potential is measured from the standard potential of its own electrode.

    Parameters
    ----------
    p : Case
    nx, ny : int
        Cells per electrode through the thickness (stretched to both faces) and along the flow.
    nc : int
        Cells per collector.
    growth : float
        Ratio of neighbouring cell widths.
    """

    def __init__(self, p=Case(), nx=16, ny=8, nc=6, growth=1.12):
        self.p, self.nx, self.ny, self.nc = p, nx, ny, nc
        x_e = stretched_faces(p.L_t, nx, growth)
        x_c = np.linspace(0, p.L_c, nc + 1)
        self.y_f = np.linspace(0, p.h, ny + 1)
        self.x_neg = np.concatenate((x_c, p.L_c + x_e[1:]))  # collector | electrode
        self.x_pos = np.concatenate((x_e, p.L_t + x_c[1:]))  # electrode | collector
        self.x_ion = np.concatenate((x_e, p.L_t + x_e[1:]))  # both electrodes; the membrane is one face
        self.dx = np.diff(x_e)
        ns = nx + nc
        self.layout = pymrm.BlockLayout(
            {"s_neg": (ns, ny), "c_neg": (nx, ny), "s_pos": (ns, ny), "c_pos": (nx, ny),
             "ion": (2 * nx, ny), "tank": (2,)}, axis=None)
        self.layout.subdomain("el_neg", "s_neg", np.s_[nc:, :])
        self.layout.subdomain("el_pos", "s_pos", np.s_[:nx, :])
        self.layout.subdomain("gauge", "s_neg", np.s_[:1, :1])
        self.layout.subdomain("tank_neg", "tank", np.s_[:1])
        self.layout.subdomain("tank_pos", "tank", np.s_[1:])
        self._build_operators()

    # -- operators, assembled once

    def _pick(self, name):
        """Matrix that takes one domain out of the state."""
        idx = self.layout.view(np.arange(self.layout.size), name).ravel()
        return sps.eye_array(self.layout.size, format="csc")[idx, :]

    def _solid(self, x_f, conductivity, left):
        """Constant electronic operator div(sigma grad) of one side and its source per unit J (scaled)."""
        p, shape = self.p, (x_f.size - 1, self.ny)
        w, J_s = np.diff(x_f), 1.0 / p.f  # potentials are in RT/F
        k_x = np.empty(x_f.size)
        k_x[0], k_x[-1] = conductivity[0], conductivity[-1]
        k_x[1:-1] = (w[:-1] + w[1:]) / (w[:-1] / conductivity[:-1] + w[1:] / conductivity[1:])  # harmonic mean
        # charge: sigma d(phi_s)/dx = +J at both outer faces. Outward normal: at the left end
        # dphi/dn = -dphi/dx = -J/sigma, at the right end dphi/dn = +J/sigma; d is per unit J.
        flux = {"a": 1, "b": 0, "d": (-1.0 if left else 1.0) * p.f / p.sigma_coll}
        zero = NEUMANN[0]
        g_x, g_x_bc = pymrm.construct_grad(shape, x_f, bc=(flux, zero) if left else (zero, flux), axis=0)
        g_y, _ = pymrm.construct_grad(shape, self.y_f, bc=NEUMANN, axis=1)
        d_x = pymrm.construct_div(shape, x_f, nu=0, axis=0)  # nu = 0: Cartesian
        d_y = pymrm.construct_div(shape, self.y_f, nu=0, axis=1)
        s_x = pymrm.construct_coefficient_matrix(J_s * k_x[:, None], shape=shape, axis=0)
        s_y = pymrm.construct_coefficient_matrix(J_s * conductivity[:, None], shape=shape, axis=1)
        return d_x @ s_x @ g_x + d_y @ s_y @ g_y, (d_x @ s_x @ g_x_bc).toarray().ravel()

    def _build_operators(self):
        p, lay, nx, ny = self.p, self.layout, self.nx, self.ny
        n, shape = lay.size, (nx, ny)
        self.charge_scale = p.L_t / 1000.0  # charge rows are divided by 1000 A/m2 over the thickness
        q = self.charge_scale
        # electronic charge balance: div(sigma grad phi_s) - i = 0
        cond = np.concatenate((np.full(self.nc, p.sigma_coll), np.full(nx, p.sigma_eff)))
        L_neg, b_neg = self._solid(self.x_neg, cond, True)
        L_pos, b_pos = self._solid(self.x_pos, cond[::-1], False)
        gauge = lay.place(pymrm.construct_coefficient_matrix(np.ones(1)), "gauge", "gauge")  # one phi_s cell fixed at 0
        self.C_charge = lay.place(q * L_neg, "s_neg", "s_neg") + lay.place(q * L_pos, "s_pos", "s_pos") + gauge
        self.b_current = np.zeros(n)
        lay.put(self.b_current, "s_neg", q * b_neg.reshape(lay.shapes["s_neg"]))
        lay.put(self.b_current, "s_pos", q * b_pos.reshape(lay.shapes["s_pos"]))
        # vanadium: eps dc/dt + v dc/dy - div(eps^1.5 D grad c) = source
        v = p.velocity_factor * p.flow / p.A_out  # superficial velocity, plug flow
        d_x = pymrm.construct_div(shape, self.x_ion[: nx + 1], nu=0, axis=0)
        d_y = pymrm.construct_div(shape, self.y_f, nu=0, axis=1)
        g_x, _ = pymrm.construct_grad(shape, self.x_ion[: nx + 1], bc=NEUMANN, axis=0)  # no flux, Eq. 25
        g_y, _ = pymrm.construct_grad(shape, self.y_f, bc=NEUMANN, axis=1)  # no diffusive flux at the ends
        inlet = {"a": 0, "b": 1, "d": 1}  # c = c_in(t): the tank concentration is an unknown (shapes_d)
        conv, conv_in, _ = pymrm.construct_convflux_upwind(
            shape, self.y_f, bc=(inlet, {"outflow": True}), v=v, axis=1, shapes_d=((1, 1), None))
        V_tank = p.V_T - p.eps * p.V_e
        out = np.zeros(shape)
        out[:, -1] = self.dx / p.L_t  # outlet mean
        out = sps.csc_array(out.reshape(1, -1))
        rate = p.tank_factor * p.flow / V_tank
        C_t = sps.csc_array((n, n))
        for name, tank, D_free in (("c_neg", "tank_neg", p.D_neg), ("c_pos", "tank_pos", p.D_pos)):
            D = p.eps**1.5 * D_free
            C_t = C_t + lay.place(d_y @ conv - D * (d_x @ g_x + d_y @ g_y), name, name)
            C_t = C_t + lay.place(d_y @ conv_in, name, tank)
            C_t = C_t + lay.place(pymrm.construct_coefficient_matrix(np.array([rate])), tank, tank)
            C_t = C_t + lay.place(-rate * out, tank, name)
        self.C_transport = C_t
        mass = np.zeros(n)
        for name, m in (("c_neg", p.eps), ("c_pos", p.eps), ("tank", 1.0)):
            lay.put(mass, name, np.full(lay.shapes[name], m))
        self.mass = mass
        # ionic charge balance: div(kappa grad phi_e) + i = 0, kappa from Eq. 10 at the local composition
        ion = (2 * nx, ny)
        G_x, _ = pymrm.construct_grad(ion, self.x_ion, bc=NEUMANN, axis=0)
        G_y, _ = pymrm.construct_grad(ion, self.y_f, bc=NEUMANN, axis=1)
        pick_ion = self._pick("ion")
        self.P_c = sps.vstack((self._pick("c_neg"), self._pick("c_pos")), format="csc")
        P_u = sps.vstack((self._pick("el_neg"), self._pick("el_pos")), format="csc") - pick_ion
        self.P_u = P_u
        self.G = [G_x @ pick_ion, G_y @ pick_ion]
        self.D_ion = [pick_ion.T @ (q / p.f * pymrm.construct_div(ion, x, nu=0, axis=a))
                      for a, x in enumerate((self.x_ion, self.y_f))]
        half = [np.diff(x) / 2 for x in (self.x_ion, self.y_f)]
        self.h_low = [np.concatenate((w[:1], w)) for w in half]
        self.h_high = [np.concatenate((w, w[-1:])) for w in half]
        self.R_mem = np.zeros(2 * nx + 1)
        self.R_mem[nx] = p.L_m / p.kappa_m  # the membrane as a resistance on the middle face
        sides = [_face_sides(ion, a) for a in (0, 1)]
        self.side_c = [[s @ self.P_c for s in ab] for ab in sides]
        self.sides = sides
        k = [kappa_coefficients(p, neg) for neg in (True, False)]
        block = np.ones((nx, ny))
        self.kap0 = np.concatenate([k_[0] * block for k_ in k]).ravel()
        self.kap1 = np.concatenate([k_[1] * p.c_tot * block for k_ in k]).ravel()
        # reaction: anodic current per volume i > 0 leaves the solid and enters the electrolyte
        self.A_charge = q * (pick_ion.T - sps.hstack((self._pick("el_neg").T, self._pick("el_pos").T), format="csc"))
        sign = np.concatenate((block, -block)).ravel() / (F * p.c_tot)  # +i/F makes V(III), -i/F uses V(IV)
        self.A_species = -self.P_c.T @ sps.diags_array(sign, format="csc")
        self.k_rate = np.concatenate((np.full(nx * ny, p.k1), np.full(nx * ny, p.k2)))
        self.gamma = np.concatenate((np.full(nx * ny, p.D_neg), np.full(nx * ny, p.D_pos))) / p.d
        self.neg = np.concatenate((block, 0 * block)).ravel().astype(bool)
        # Jacobian of the nonlinear terms: left @ diag(local derivatives) @ right, blocks in one fixed order
        pairs = [(self.D_ion[a], self.G[a]) for a in (0, 1)]
        pairs += [(self.D_ion[a], self.side_c[a][s]) for a in (0, 1) for s in (0, 1)]
        pairs += [(A, B) for A in (self.A_charge, self.A_species) for B in (self.P_c, self.P_u)]
        self.left = sps.hstack([A for A, _ in pairs], format="csc")
        self.right = sps.vstack([B for _, B in pairs], format="csc")
        self.C_mass = sps.diags_array(self.mass, format="csc")

    # -- residual

    def rate(self, c, u):
        """Transfer current per volume (Eqs. 20 to 24), A/m3, and its derivatives to c and u.

        ``c`` is the scaled unknown (V(III) or V(IV)), ``u`` is F(phi_s - phi_e - E'_0)/RT.
        """
        p = self.p
        red, ox = np.where(self.neg, 1 - c, c), np.where(self.neg, c, 1 - c)
        e, g = np.exp(u / 2), np.exp(-u / 2)
        K = p.eps * p.A * F * self.k_rate * p.c_tot
        film = p.eps * self.k_rate / self.gamma if p.film else 0.0
        N, M = red * e - ox * g, 1 + film * (e + g)
        i = K * N / M
        di_c = K * np.where(self.neg, -(e + g), e + g) / M
        di_u = K * ((red * e + ox * g) / 2 - N / M * film * (e - g) / 2) / M
        return i, di_c, di_u

    def residual(self, x, old, alpha, dt, sign):
        """Residual and exact Jacobian of one step; ``old`` is the BDF history, ``dt = 0`` freezes c."""
        c = self.P_c @ x
        kap = self.kap0 + self.kap1 * c
        with np.errstate(over="ignore", invalid="ignore"):  # a trial step too long: newton shortens it
            i, di_c, di_u = self.rate(c, self.P_u @ x)
        g = self.C_charge @ x + sign * self.p.J * self.b_current + dt * (self.C_transport @ x)
        if not np.all(np.isfinite(i)):
            raise FloatingPointError("rate overflow")
        g += self.mass * (alpha * x - old) + self.A_charge @ i + dt * (self.A_species @ i)
        coef, coef_c = [], []
        for a in (0, 1):
            shape = (-1, 1) if a == 0 else (1, -1)
            size = (2 * self.nx + 1, self.ny) if a == 0 else (2 * self.nx, self.ny + 1)
            lo, hi = (np.broadcast_to(w.reshape(shape), size).ravel() for w in (self.h_low[a], self.h_high[a]))
            k_lo, k_hi = (s @ kap for s in self.sides[a])
            R_m = np.broadcast_to(self.R_mem.reshape(-1, 1), size).ravel() if a == 0 else 0.0
            k_f = (lo + hi) / (lo / k_lo + hi / k_hi + R_m)  # resistances in series: harmonic face mean
            slope = self.G[a] @ x
            g += self.D_ion[a] @ (k_f * slope)
            coef.append(k_f)
            for w, k_, s in ((lo, k_lo, 0), (hi, k_hi, 1)):
                coef_c.append(slope * k_f**2 / (lo + hi) * w / k_**2 * (self.sides[a][s] @ self.kap1))
        d = np.concatenate(coef + coef_c + [di_c, di_u, dt * di_c, dt * di_u])
        jac = self.C_charge + dt * self.C_transport + alpha * self.C_mass
        return g, jac + self.left @ (sps.diags_array(d, format="csc") @ self.right)

    # -- solution

    def initial(self):
        """Uniform composition at open circuit."""
        p, x = self.p, np.zeros(self.layout.size)
        s = p.c_ox / p.c_tot
        for name in ("c_neg", "c_pos", "tank"):
            self.layout.put(x, name, np.full(self.layout.shapes[name], s))
        ocv = np.log(p.c_ox / p.c_ch)  # negative: phi_s - phi_e = ln(ox/red); positive: the opposite
        self.layout.put(x, "ion", np.full(self.layout.shapes["ion"], -ocv))
        self.layout.put(x, "s_pos", np.full(self.layout.shapes["s_pos"], -2 * ocv))
        return x

    def step(self, guess, old, alpha, dt, sign):
        """One Newton solve; returns the pymrm result (or None after a breakdown)."""
        lo, hi = np.full(guess.size, -np.inf), np.full(guess.size, np.inf)
        lo[self.mass > 0], hi[self.mass > 0] = 0.0, 1.0
        try:
            sol = pymrm.newton(self.residual, guess, args=(old, alpha, dt, sign), tol=1e-7, maxfev=40,
                               bounds=(lo, hi))
        except pymrm.NewtonBreakdown:
            return None
        return sol

    def jump(self, x, before, sign):
        """Potentials under a new current at frozen composition: a guess for the first time step.

        Solved at once or, when that fails, along a ramp of the current in ten steps.
        """
        for ramp in ((1.0,), np.linspace(0.1, 1.0, 10)):
            z = x
            for a in ramp:
                sol = self.step(z, x, 1.0, 0.0, before + a * (sign - before))
                if sol is None or not sol.success:
                    break
                z = sol.x
            else:
                return z
        return x

    def at_start(self, sign=1.0):
        """State at t = 0+: the potentials under current at the initial, uniform composition."""
        x = self.initial()
        sol = self.step(x, x, 1.0, 0.0, sign)
        if sol is None or not sol.success:
            raise RuntimeError("no solution at t = 0+")
        return sol.x

    def interface(self, x, cells=False):
        """Electronic potentials (V) on the collector | electrode faces, for each y cell.

        ``cells=True`` returns the electrode cell next to the face instead: a reading defect.
        """
        p, out = self.p, []
        for name, x_f, k in (("s_neg", self.x_neg, self.nc), ("s_pos", self.x_pos, self.nx)):
            phi, w = self.layout.view(x, name), np.diff(x_f)
            s = [p.sigma_coll, p.sigma_eff] if name == "s_neg" else [p.sigma_eff, p.sigma_coll]
            g_lo, g_hi = s[0] / w[k - 1], s[1] / w[k]
            face = (g_lo * phi[k - 1] + g_hi * phi[k]) / (g_lo + g_hi)
            out.append((phi[k] if name == "s_neg" else phi[k - 1]) if cells else face)
        return p.E01 + out[0] / p.f, p.E02 + out[1] / p.f

    def voltage(self, x, end="outlet", cells=False):
        """Cell voltage at y = h (``end='outlet'``) or y = 0, with the 131 mV shift."""
        neg, pos = self.interface(x, cells)
        e = (pos - neg)[None, :]
        if cells:
            return float(e[0, -1 if end == "outlet" else 0]) + self.p.shift
        m, _ = pymrm.construct_boundary_value_matrices(
            (1, self.ny), self.y_f, bc=NEUMANN[0], axis=1, bound_id=1 if end == "outlet" else 0)
        return float((m @ e.ravel())[0]) + self.p.shift

    def vanadium(self, x, name="c_neg", tank=0):
        """Average concentration of the unknown over electrode and tank, mol/m3."""
        p = self.p
        c_e = float(self.dx @ self.layout.view(x, name).mean(axis=1)) / p.L_t
        return p.c_tot * (p.b * c_e + (1 - p.b) * self.layout.view(x, "tank")[tank])

    def soc(self, x):
        """State of charge 1 - c_av/c_III(0) of the negative side."""
        return 1 - self.vanadium(x) / self.p.c_ox

    @staticmethod
    def _step_size(s, dt, marks):
        """Next step: ``dt``, or a whole number of near-equal steps to the next mark."""
        left = min(m for m in marks if m > s + 1e-9) - s
        if left < 1.2 * dt:
            return left
        return left / 2 if left < 2 * dt else dt

    def _history(self, x, x_old, w):
        """BDF2 coefficient, history and extrapolated guess for a step ``w`` times the last one."""
        guess, m = x + w * (x - x_old), self.mass > 0
        guess[m] = np.clip(guess[m], 0.1 * x[m], 1 - 0.1 * (1 - x[m]))
        return (1 + 2 * w) / (1 + w), (1 + w) * x - w**2 / (1 + w) * x_old, guess

    def _stage(self, x, before, sign, length, options):
        """March one stage of constant current; yields ``(s, x, h, retries, iterations)`` per step."""
        dt_max, dt, growth, dE_max, marks = options
        marks = [m for m in marks if m < length - 1.0] + [length]
        s, x_old, h_old, E_old, retries = 0.0, None, None, None, 0
        while s < length:
            h = min(self._step_size(s, dt, marks), dt_max)
            if x_old is None:  # first order after a change of current
                alpha, old, guess = 1.0, x, self.jump(x, before, sign)
            else:
                alpha, old, guess = self._history(x, x_old, h / h_old)
            sol = self.step(guess, old, alpha, h, sign)
            if sol is None or not sol.success:
                retries, dt = retries + 1, h / 2
                if dt < 1e-3:
                    raise RuntimeError(f"step below 1 ms after {s:.1f} s of a stage")
                continue
            x_old, x, h_old, s = x, sol.x, h, s + h
            E, dt = self.voltage(x), min(dt_max, growth * h)
            if sign < 0 and s > 60 and E_old > E:
                dt = min(dt, 0.7 * h * dE_max / (E_old - E))
            E_old = E
            yield s, x, E, retries, sol.nit
            if sign < 0 and E < self.p.E_end:
                return

    def cycle(self, dt_max=100.0, dt_first=0.5, growth=1.5, dE_max=0.03, stop=None, marks=(60.0, 1000.0)):
        """Charge, rest and discharge with variable-step BDF2.

        Every change of current restarts at first order with ``dt_first``; steps grow by ``growth`` up to
        ``dt_max`` and, in the discharge, are cut so that one step takes about ``dE_max``. The march ends
        when E passes ``E_end``. ``stop`` ends it at that time of the charge.
        """
        p, x, t, before = self.p, self.initial(), 0.0, 0.0
        out = {"t": [], "E": [], "soc": [], "stage": [], "outlet": [], "mean": [], "tank": [], "state": {},
               "iterations": 0, "retries": 0, "closure": 0.0}
        stages = [("charge", 1.0, p.t_charge), ("rest", 0.0, p.t_rest), ("discharge", -1.0, np.inf)]
        if stop is not None:
            stages = [("charge", 1.0, stop)]
        for k, (name, sign, length) in enumerate(stages):
            for s, x, E, retries, nit in self._stage(x, before, sign, length, (dt_max, dt_first, growth, dE_max, marks)):
                out["t"].append(t + s)
                out["E"].append(E)
                out["soc"].append(self.soc(x))
                out["stage"].append(k)
                c3 = self.dx @ self.layout.view(x, "c_neg") * p.c_tot / p.L_t  # V(III) along y, mean over x
                out["outlet"].append(float(c3[-1]))
                out["mean"].append(float(c3.mean()))
                out["tank"].append(float(self.layout.view(x, "tank")[0]) * p.c_tot)
                out["iterations"] += nit
                charged = (s, p.t_charge, p.t_charge - s)[k]  # net seconds of charging current
                expected = p.c_ox - p.current * charged / (F * p.V_T)
                out["closure"] = max(out["closure"], abs(self.vanadium(x) - expected) / p.c_tot)
            t, before = t + s, sign
            out["retries"] += retries
            out["state"][name] = x
        for name in ("t", "E", "soc", "stage", "outlet", "mean", "tank"):
            out[name] = np.array(out[name])
        return out


def discharge_times(p, run, E):
    """Seconds of discharge at which the cell passes each voltage in ``E`` (one root each)."""
    use = (run["stage"] == 2) & (run["t"] > p.t_charge + p.t_rest + 59.0)
    t, e = run["t"][use] - p.t_charge - p.t_rest, run["E"][use]
    curve, out = PchipInterpolator(t, e), []
    for level in np.atleast_1d(E):
        roots = find_roots(lambda s: float(curve(s)) - level, t[0], t[-1])["roots"]
        if len(roots) != 1:
            raise RuntimeError(f"{len(roots)} roots at {level} V")
        out.append(roots[0])
    return out[0] if np.ndim(E) == 0 else np.array(out)


def voltage_at(run, t):
    """Voltage at a step time of the march (no interpolation)."""
    k = np.flatnonzero(np.abs(run["t"] - t) < 1e-6)
    if k.size != 1:
        raise RuntimeError(f"{t} s is not a step time")
    return float(run["E"][k[0]])


# ---------------------------------------------------------------- one electrode through its thickness


class Electrode1D:
    """One electrode at uniform composition on pymrm operators, second route to ``electrode_bvp``.

    Unknowns ``(n, 2)``: F phi_s/RT (from the standard potential) and F phi_e/RT. The current density
    ``J`` flows from the positive to the negative side (charge). ``kap=None`` is no ionic drop.
    """

    def __init__(self, p, c_ox, c_red, k, sigma, kap, J, negative=True, n=400, growth=1.01):
        self.x_f = stretched_faces(p.L_t, n, growth)
        self.x_c = (self.x_f[1:] + self.x_f[:-1]) / 2
        kap = 1e12 if kap is None else kap
        shape, zero, fixed = (n, 1), NEUMANN[0], {"a": 0, "b": 1, "d": 0}
        flux = {"a": 1, "b": 0, "d": (-1.0 if negative else 1.0) * p.f * J / sigma}
        # negative: x = 0 is the collector, sigma dphi_s/dx = J there, so dphi_s/dn = -J/sigma;
        # positive: x = L_t is the collector and dphi_s/dn = +J/sigma. phi_e = 0 at the membrane.
        bc_s, bc_e = ((flux, zero), (zero, fixed)) if negative else ((zero, flux), (fixed, zero))
        div = pymrm.construct_div(shape, self.x_f, nu=0, axis=0)
        self.lap = []
        for bc, s in ((bc_s, sigma), (bc_e, kap)):
            g, g_bc = pymrm.construct_grad(shape, self.x_f, bc=bc, axis=0)
            scale = 1e-3 * p.L_t * s / p.f
            self.lap.append((scale * div @ g, (scale * div @ g_bc).toarray().ravel()))
        self.scale = 1e-3 * p.L_t
        self.layout = pymrm.BlockLayout.from_fields(["s", "e"], (n,))
        place = self.layout.place
        self.L = place(self.lap[0][0], "s", "s") + place(self.lap[1][0], "e", "e")
        self.b = np.stack((self.lap[0][1], self.lap[1][1]), axis=1)
        self.K, self.ox, self.red = p.eps * p.A * F * k, c_ox, c_red
        self.eq, self.f = np.log(c_ox / c_red), p.f

    def rate(self, u):
        """Anodic transfer current per volume, A/m3."""
        return self.K * (self.red * np.exp(u / 2) - self.ox * np.exp(-u / 2))

    def residual(self, y):
        """Residual and Jacobian of the two charge balances."""
        u = y[:, :1] - y[:, 1:]
        i = self.scale * self.rate(u)
        di = self.scale * self.K * (self.red * np.exp(u / 2) + self.ox * np.exp(-u / 2)) / 2
        g = (self.L @ y.ravel()).reshape(y.shape) + self.b + np.hstack((-i, i))
        m = pymrm.construct_coefficient_matrix(di, shape=di.shape)
        place = self.layout.place
        jac = self.L + place(m, "s", "e") + place(m, "e", "s") - place(m, "s", "s") - place(m, "e", "e")
        return g, jac

    def solve(self):
        """Solve and return ``(eta(x) in V, anodic current(x) in A/m3)`` as functions of x in m."""
        y0 = np.column_stack((np.full(self.x_c.size, self.eq), np.zeros(self.x_c.size)))
        sol = pymrm.newton(self.residual, y0, tol=1e-9, maxfev=60, stagnation=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        spline = CubicSpline(self.x_c, sol.x[:, 0] - sol.x[:, 1])
        return (lambda x: (spline(x) - self.eq) / self.f), (lambda x: self.rate(spline(x)))


def electrode_bvp(p, negative, k, kap, J, tol=1e-10):
    """One electrode at its start composition by ``solve_bvp``; z = 0 is the collector, 1 the membrane.

    Returns ``eta`` in V at both ends and the electronic potential of the collector face against the
    ionic potential of the membrane face, V from the standard potential.
    """
    ox, red = (p.c_ox, p.c_ch) if negative else (p.c_ch, p.c_ox)
    gam = (p.D_neg if negative else p.D_pos) / p.d
    side = -1.0 if negative else 1.0  # current through the thickness, collector to membrane, over J
    K, eq = p.eps * p.A * F * k, np.log(ox / red)
    ionic = 0.0 if kap is None else 1.0 / kap

    def rate(u):
        e, g = np.exp(u / 2), np.exp(-u / 2)
        return K * (red * e - ox * g) / (1 + p.eps * k * (e + g) / gam)

    def rhs(z, y):  # u = F(phi_s - phi_e - E0')/RT, s = solid current/J, F phi_e/RT
        u, s, _ = y
        return p.L_t * np.stack((p.f * J * ((side - s) * ionic - s / p.sigma_eff), -rate(u) / J,
                                 -p.f * J * (side - s) * ionic))

    z = (1 - np.cos(np.pi * np.linspace(0, 1, 161))) / 2
    guess = np.stack((np.full(z.size, eq + side), side * (1 - z), 0 * z))
    sol = solve_bvp(rhs, lambda a, b: np.array([a[1] - side, b[1], b[2]]), z, guess, tol=tol, max_nodes=200000)
    if not sol.success:
        raise RuntimeError(sol.message)
    a, b = sol.sol(0.0), sol.sol(1.0)
    return {"eta_collector": (a[0] - eq) / p.f, "eta_membrane": (b[0] - eq) / p.f, "phi": (a[0] + a[2]) / p.f}


def cell_bvp(p, ionic_drop=True):
    """Cell voltage at t = 0+ of the charge from two ``solve_bvp`` electrodes and the membrane."""
    kap = [kappa(p, p.c_ox, neg) if ionic_drop else None for neg in (True, False)]
    neg = electrode_bvp(p, True, p.k1, kap[0], p.J)
    pos = electrode_bvp(p, False, p.k2, kap[1], p.J)
    E = p.E02 - p.E01 + pos["phi"] - neg["phi"] + p.J * p.L_m / p.kappa_m + p.shift
    return {"E": E, "neg": neg, "pos": pos}


# ---------------------------------------------------------------- the digitised maps of Figs. 3, 9 and 11

# map name: (panel of V(III), panel of the current density, porosity, printed time s, flow of the caption m3/s)
MAPS = {"9": ("9a", "9b", 0.68, 2045.0, 2e-6), "11 left": ("11a", "11e", 0.6, 2311.0, 1e-6),
        "11 right": ("11b", "11f", 0.8, 1796.0, 1e-6)}


def map_rows(points, name, y):
    """Columns x (mm), V(III), i (A/cm3) and eta (mV) of one row of a map."""
    q = points[(points["map"] == name) & (points["y_cm"] == y)]
    return [q[c].to_numpy(float) for c in ("x_mm", "c_V3_mol_m3", "i_A_cm3", "eta_mV")]


def map_rate_constants(points, c_tot, p=Case(), with_eps=True):
    """k from Eq. 20 at every point of the maps: ``{(map, y): k in m/s}``."""
    out = {}
    for name, (_, _, eps, _, _) in MAPS.items():
        for y in (0.15, 9.0):
            _, c, i, eta = map_rows(points, name, y)
            drive = 2 * np.sinh(-p.f * eta * 1e-3 / 2) * np.sqrt(c * (c_tot - c))
            out[name, y] = i * 1e6 / ((eps if with_eps else 1.0) * p.A * F * drive)
    return out


def map_current(contours, name):
    """Integral of the drawn current density over the inlet row (A/m2) and its collector/membrane ratio."""
    q = contours[(contours["panel"] == MAPS[name][1]) & (contours["y_cm"] < 1)]
    fit = np.polyfit((10 - q["x_mm"].to_numpy(float)) ** 2, np.log(q["level"].to_numpy(float)), 5)
    x = np.linspace(6, 10, 401)
    prof = np.exp(np.polyval(fit, (10 - x) ** 2))
    return np.trapezoid(prof, x) * 1e3, prof[0] / prof[-1]


def map_balance(conc, name, c0, p=Case(), volume=1.0):
    """V(III) that a concentration map has lost over what the current supplies in the printed time.

    Tank at the inlet value, electrode at its mean; ``volume`` scales V_T (a competing reading).
    """
    panel, _, eps, t, _ = MAPS[name]
    row, q = conc.loc[panel], replace(p, eps=eps)
    c_av = (1 - q.b) * row["c_in_labels"] + q.b * row["c_electrode_mean"]
    return (c0 - c_av) * p.V_T * volume * F / (p.current * t), c_av


def map_drop(conc, panel, eps, p=Case(), factor=1.0):
    """In-out difference of a map over the quasi-steady difference at 1 mL/s."""
    q = replace(p, eps=eps, flow=1e-6)
    return (conc.loc[panel, "c_in_labels"] - conc.loc[panel, "c_out_mean"]) / (delta(q) * factor)


def map_electrode(data, name, k, sigma_s, D_H, p=Case(), eps_sigma=None, n=400):
    """`Electrode1D` at the inlet row of a map against the drawn points.

    ``D_H=None`` is no ionic drop; ``eps_sigma`` replaces the porosity in the electronic conductivity.
    """
    panel, _, eps, _, _ = MAPS[name]
    c, ct = data["conc"].loc[panel, "c_in_labels"], 1080.0
    q = replace(p, eps=eps, sigma_s=sigma_s)
    kap = None if D_H is None else kappa(replace(q, D_H=D_H), c, True, ct)
    sigma = sigma_s * (1 - (eps if eps_sigma is None else eps_sigma)) ** 1.5
    eta, cur = Electrode1D(q, c, ct - c, k, sigma, kap, map_current(data["contours"], name)[0], n=n).solve()
    x, _, i, e = map_rows(data["points"], name, 0.15)
    x = (x - 6) * 1e-3
    d_i, d_eta = -cur(x) * 1e-6 - i, eta(x) * 1e3 - e
    return {"rms_i": np.sqrt(np.mean(d_i**2)), "rms_eta": np.sqrt(np.mean(d_eta**2)), "eta_x61": eta(x[0]) * 1e3,
            "d_eta": d_eta, "eta": eta, "current": cur}


def fit_maps(data, k=3e-9):
    """The two numbers fitted by the page, without ionic drop: sigma_s on Fig. 11, then eps in sigma on Fig. 9."""
    def misfit(s):
        return np.sqrt(np.mean(np.concatenate([map_electrode(data, m, k, s, None, n=200)["d_eta"]
                                               for m in ("11 left", "11 right")]) ** 2))
    s = minimize_scalar(misfit, bounds=(100.0, 500.0), method="bounded", options={"xatol": 1e-3})
    e = minimize_scalar(lambda q: map_electrode(data, "9", k, s.x, None, eps_sigma=q, n=200)["rms_eta"],
                        bounds=(0.6, 0.8), method="bounded", options={"xatol": 1e-6})
    if not (105 < s.x < 495 and 0.61 < e.x < 0.79):
        raise RuntimeError("a fit stopped on its bound")
    return s.x, e.x


# ---------------------------------------------------------------- check rows

DH_LIST = {"dh0": 0.0, "dh14": 1.4e-9, "dh93": 9.31e-9}
START5 = {"c_ox": 1053.0, "c_ch": 55.42}  # V(III) of Table 2 with V(II) as 5 % of the total (its footnote)
START_1080 = {"c_ox": 1080.0, "c_ch": 56.84}  # the 1080 mol/m3 of the text with 5 %; start of the check rows soc5


def drawn_events(events):
    """Drawn end of charge (end of rest minus 2 min), discharge time and last voltage, by case."""
    out = {}
    for name, fig, series in (("w1", 8, "flow 1"), ("w2", 8, "flow 2"), ("w3", 8, "flow 3"), ("c1440", 2, "1440")):
        r = events[(events["figure"] == fig) & (events["series"] == series)].iloc[0]
        rest = r["rest_end_min"] * 60
        out[name] = (rest - 120.0, r["t_last_min"] * 60 - rest, r["E_last_V"])
    return out


def check_cases(data):
    """The 13 cycles of the check table."""
    p, ev = Case(), drawn_events(data["events"])
    cases = {"base": p, "dh0": replace(p, D_H=0.0), "dh93": replace(p, D_H=9.31e-9),
             "swap": replace(p, k1=p.k2, k2=p.k1), "w2": replace(p, flow=2e-6, t_charge=2045.0),
             "w3": replace(p, flow=3e-6, t_charge=2045.0), "eps06": replace(p, eps=0.6),
             "eps08": replace(p, eps=0.8), "w2_2017": replace(p, flow=2e-6), "w3_2017": replace(p, flow=3e-6)}
    for k in (1, 2, 3):
        cases[f"soc5_w{k}"] = replace(p, flow=k * 1e-6, t_charge=ev[f"w{k}"][0], **START_1080)
    return cases


def closed_form_rows(p=Case()):
    """Rows of the check table that need no grid."""
    r = {"faraday_moles_2017s": p.current * 2017 / F, "soc_faraday_c1053": soc_faraday(p),
         "soc_faraday_c1080": p.current * 2017 / (F * p.V_T * 1080), "time_to_soc0794_s": 0.794 * p.c_ox * F * p.V_T / p.current,
         "initial_soc_table2": p.c_ch / p.c_tot, "total_v_at_5pct": 1080 / 0.95}
    for tag, q in (("base", p), ("w2", replace(p, flow=2e-6, t_charge=2045.0)),
                   ("w3", replace(p, flow=3e-6, t_charge=2045.0)),
                   ("eps06", replace(p, eps=0.6)), ("eps08", replace(p, eps=0.8))):
        t = discharge_time(q)
        r[f"in_out_drop_{tag}"], r[f"ce_closed_{tag}"] = delta(q), t / q.t_charge
        r["t_dis_closed_" + tag + "_s"] = t
    for e in (0.6, 0.8):
        r[f"lossy_time_ratio_eps{e:.1f}".replace(".", "")] = lossy_volume(replace(p, eps=e)) / lossy_volume(p)
    r["lossy_soc_2017s"] = p.current * 2017 / (F * lossy_volume(p) * p.c_ox)
    c_end = p.c_ch + p.current * 2017 / (F * p.V_T)
    for tag, slope in (("ln", 1.0), ("log10", 1 / np.log(10))):
        r[f"rest_voltage_{tag}_V"] = open_circuit(p, c_end, slope)
        r[f"ocv_start_{tag}_V"] = open_circuit(p, p.c_ch, slope)
    for e in (0.6, 0.68, 0.8):
        r[f"sigma_eff_{e:g}"] = replace(p, eps=e).sigma_eff
    for tag, D in DH_LIST.items():
        q = replace(p, D_H=D)
        r[f"kappa_eff_neg_start_{tag}"], r[f"kappa_eff_pos_start_{tag}"] = kappa(q, p.c_ox), kappa(q, p.c_ox, False)
    for tag, c in (("start", p.c_ox), ("end", p.c_tot - c_end)):
        per_D = p.eps**1.5 * F * p.f * p.c_H
        r[f"DH_kappa_equals_sigma_{tag}"] = (p.sigma_eff - kappa(replace(p, D_H=0.0), c)) / per_D
    r["membrane_conductivity"], r["membrane_drop_mV"] = p.kappa_m, 1e3 * p.J * p.L_m / p.kappa_m
    return r


def start_rows(p=Case()):
    """Rows at t = 0+ (solve_bvp), for the readings of D_H+ and of k1, k2."""
    r = {}
    for tag, D in list(DH_LIST.items()) + [("dhinf", None)]:
        for s, k1, k2 in (("", p.k1, p.k2), ("_swap", p.k2, p.k1)):
            q = replace(p, k1=k1, k2=k2, D_H=0.0 if D is None else D)
            o = cell_bvp(q, D is not None)
            r[f"E_start_{tag}{s}_V"] = o["E"]
            for side in ("neg", "pos"):
                for end in ("collector", "membrane"):
                    r[f"eta_{side}_{end}_{tag}{s}_mV"] = 1e3 * o[side][f"eta_{end}"]
    return r


def map_table(data, p=Case()):
    """Rows of the check table from the digitised maps and drawn events; the electrode is `Electrode1D`."""
    tag, r = {"9": "fig9", "11 left": "fig11_eps06", "11 right": "fig11_eps08"}, {}
    for ct in (1080, 1137):
        ks = map_rate_constants(data["points"], ct)
        for (m, y), k in ks.items():
            r[f"k_neg_{tag[m]}_y{y:g}_ct{ct}"] = k.mean()
        every = np.concatenate(list(ks.values()))
        r[f"k_neg_min_ct{ct}"], r[f"k_neg_max_ct{ct}"] = every.min(), every.max()
    s, e = fit_maps(data)
    r["sigma_s_from_fig11"], r["eps_in_sigma_from_fig9"] = s, e
    for m, (panel, _, eps, _, _) in MAPS.items():
        t = tag[m]
        r[f"J_inlet_{t}_A_m2"], r[f"i_ratio_collector_membrane_{t}"] = map_current(data["contours"], m)
        r[f"in_out_drop_ratio_to_w1_{t}"] = map_drop(data["conc"], panel, eps)
        for c0 in (1053, 1080):
            r[f"closure_{t}_c{c0}"], r[f"c_average_{t}"] = map_balance(data["conc"], m, c0)
        o = map_electrode(data, m, 3e-9, s, None)
        r[f"map_rms_i_recovered_{t}"], r[f"map_rms_eta_recovered_{t}_mV"] = o["rms_i"], o["rms_eta"]
        for q, D in DH_LIST.items():
            o = map_electrode(data, m, p.k1, p.sigma_s, D)
            r[f"map_rms_i_tables_{t}_{q}"], r[f"map_rms_eta_tables_{t}_{q}_mV"] = o["rms_i"], o["rms_eta"]
            r[f"eta_x61_tables_{t}_{q}_mV"] = o["eta_x61"]
    r["in_out_drop_ratio_to_w1_fig3a"] = map_drop(data["conc"], "3a", 0.68)
    for name, (tc, td, _) in drawn_events(data["events"]).items():
        q = replace(p, flow={"w2": 2e-6, "w3": 3e-6}.get(name, 1e-6))
        r[f"drawn_t_charge_{name}_s"], r[f"drawn_t_dis_{name}_s"] = tc, td
        r[f"c2_start_needed_{name}"] = start_needed(q, tc, td)
    return r


def curve_gap(p, a, b):
    """Largest voltage difference of two runs, 60 s after each change of current up to 3700 s, in V.

    Taken at the step times of ``a``; ``b`` is interpolated inside the same stage.
    """
    gap = 0.0
    for stage, lo, hi in ((0, 60.0, p.t_charge), (2, p.t_charge + p.t_rest + 60.0, 3700.0)):
        ka, kb = a["stage"] == stage, b["stage"] == stage
        t = a["t"][ka]
        use = (t >= lo - 1e-6) & (t <= hi + 1e-6)
        gap = max(gap, np.max(np.abs(a["E"][ka][use] - PchipInterpolator(b["t"][kb], b["E"][kb])(t[use]))))
    return float(gap)


def cycle_rows(cases, cells, runs, data):
    """Rows of the check table that come from the cycles."""
    r, ev = {}, drawn_events(data["events"])
    for name in check_cases(data):
        p, run, cell = cases[name], runs[name], cells[name]
        t8, t6 = discharge_times(p, run, [0.8, 0.6])
        x = run["state"]["charge"]
        vals = {"E60": voltage_at(run, 60), "E1000": voltage_at(run, 1000), "Eend": voltage_at(run, p.t_charge),
                "Erest": voltage_at(run, p.t_charge + p.t_rest), "Edis60": voltage_at(run, p.t_charge + p.t_rest + 60),
                "t_dis08_s": t8, "t_dis06_s": t6,
                "E_corner_minus_inlet_end": cell.voltage(x) - cell.voltage(x, "inlet")}
        r.update({f"cycle_{name}_{k}": v for k, v in vals.items()})
        if name.startswith("soc5"):
            r[f"cycle_{name}_t_dis_at_drawn_voltage_s"] = discharge_times(p, run, ev[name[-2:]][2])
    r["swap_max_abs_dE_mV"] = 1e3 * curve_gap(cases["base"], runs["base"], runs["swap"])
    return r


# ---------------------------------------------------------------- studies: one function per claim group
# Every function takes the cache of runs and the digitised data, and its defects as arguments, so a break
# row calls the same code as the claim.


class Runs:
    """Cycles by case and grid, solved once inside a run of the page."""

    def __init__(self):
        self.store, self.iterations, self.retries, self.closure = {}, 0, 0, 0.0

    def __call__(self, p, stop=None, dt_max=100.0, **grid):
        """``(cell, run)`` of one case; ``stop`` ends the run at that time of the charge."""
        key = (p, stop, dt_max, tuple(sorted(grid.items())))
        if key not in self.store:
            cell = FlowCell(p, **grid)
            run = cell.cycle(dt_max=dt_max, stop=stop)
            self.iterations += run["iterations"]
            self.retries += run["retries"]
            if p.tank_factor == p.velocity_factor:  # readings in which Eq. 34 fails are left out
                self.closure = max(self.closure, run["closure"])
            self.store[key] = cell, run
        return self.store[key]

    def t_d(self, p, E=None, **grid):
        """Discharge time to ``E`` (default the end voltage of the case), s."""
        return discharge_times(p, self(p, **grid)[1], p.E_end if E is None else E)


def study_soc(runs, data, tank=lambda e: 1.0, c0=None):
    """C1, C2: state of charge after 2017 s; ``tank`` is the tank exchange over the pump flow."""
    p, out = Case(), {}
    q = p if c0 is None else replace(p, c_ox=c0)
    gaps = []
    for e in (0.6, 0.68, 0.8):
        case = replace(q, eps=e, tank_factor=tank(e))
        cell, run = runs(case, stop=2017.0)
        soc = cell.soc(run["state"]["charge"])
        out[f"soc_{e:g}"] = soc
        gaps.append(abs(soc - soc_faraday(p)))
    return dict(out, c1_soc_gap=max(gaps), c2_soc_superficial=out["soc_0.68"])


def study_literal(runs, data, factor=None):
    """C2: the literal v = omega/(eps A_out) with the tank at omega."""
    p = Case()
    cell, run = runs(replace(p, velocity_factor=1 / p.eps if factor is None else factor), stop=2017.0)
    return {"c2_soc_literal": cell.soc(run["state"]["charge"])}


def closed_cases(D_H=None):
    """The five cases on which the closed form is compared with the cell."""
    p = Case() if D_H is None else replace(Case(), D_H=D_H)
    return {"1 mL/s": p, "2 mL/s": replace(p, flow=2e-6, t_charge=2045.0),
            "3 mL/s": replace(p, flow=3e-6, t_charge=2045.0), "porosity 0.6": replace(p, eps=0.6),
            "porosity 0.8": replace(p, eps=0.8)}


def study_closed(runs, data, holdup=True, D_H=None, E=None, only=None, **grid):
    """C3: discharge time of the 2-D cell over the closed form, minus 1; ``only`` picks one of the cases."""
    gap = {k: runs.t_d(q, E, **grid) / discharge_time(q, holdup=holdup) - 1
           for k, q in closed_cases(D_H).items() if only in (None, k)}
    return {"gaps": gap, "c3_max_gap": max(abs(g) for g in gap.values())}


def study_current(runs, data, current=20.0):
    """Discharge time of the cell over the closed form, minus 1 (%), at another current and the charge of 2017 s at 10 A.

    Steps of at most 20 s: near the end of a 20 A charge Newton does not converge with steps of 100 s.
    """
    p, out = Case(), {}
    for tag, D in (("", p.D_H), ("_dh0", 0.0), ("_dh93", 9.31e-9)):
        q = replace(p, current=current, t_charge=p.t_charge * p.current / current, D_H=D)
        out[f"c23_gap_20A{tag}"] = 100 * (runs.t_d(q, dt_max=20.0) / discharge_time(q) - 1)
    return out


def study_balance_drawn(runs, data, start=None, outlet_limit=True):
    """Closed form against the drawn discharge times at 1, 2 and 3 mL/s: times and steps in s, gaps in %."""
    t, drawn, ev = [], [], drawn_events(data["events"])
    for k in (1, 2, 3):
        tc, td, _ = ev[f"w{k}"]
        t.append(discharge_time(replace(Case(), flow=k * 1e-6, t_charge=tc, **(START5 if start is None else start)),
                                outlet_limit))
        drawn.append(td)
    gaps = [100 * (a / b - 1) for a, b in zip(t, drawn)]
    return {"t": t, "drawn": drawn, "gaps": gaps, "steps": np.diff(t), "c22_step_12": t[1] - t[0], "c22_step_23": t[2] - t[1],
            "c22_balance_max_gap": max(abs(g) for g in gaps),
            "c22_balance_min_gap": min(abs(g) for g in gaps)}


def study_current_low(runs, data, current=20.0, D_H=None):
    """The gap of `study_current` (%) for a discharge that goes on to 0.4 and 0.2 V."""
    p = Case() if D_H is None else replace(Case(), D_H=D_H)
    q = replace(p, current=current, t_charge=p.t_charge * p.current / current, E_end=0.2)
    return {f"c23_gap_20A_{tag}": 100 * (runs.t_d(q, E, dt_max=20.0) / discharge_time(q) - 1)
            for tag, E in (("04V", 0.4), ("02V", 0.2))}


def study_short_charge(runs, data, t=300.0, D_H=None, later=(1000.0, 2017.0)):
    """Discharge time of the cell minus the closed form (s) after a short charge and after longer ones.

    Returns the gap to 0.6 V and to 0.8 V after ``t`` (steps of at most 5 s) and after each charge time of
    ``later`` (steps of at most 20 s, which moves the gap by less than 0.1 s). ``c26_short_300s`` is the closed
    form's shortfall after ``t`` as a percentage of the cell's discharge time to 0.6 V.
    """
    p = Case() if D_H is None else replace(Case(), D_H=D_H)
    out = {}
    for tc, dt in [(t, 5.0)] + [(x, 20.0) for x in later]:
        q = replace(p, t_charge=tc)
        b = discharge_time(q)
        g6, g8 = runs.t_d(q, 0.6, dt_max=dt) - b, runs.t_d(q, 0.8, dt_max=dt) - b
        if tc == t:
            out.update({"c26_short_300s": 100 * g6 / (b + g6), "c26_gap_s_300": g6, "gap_s_08V_300": g8, "balance_300": b})
        else:
            out.update({f"c26_gap_s_{tc:g}": g6, f"gap_s_08V_{tc:g}": g8, f"share_{tc:g}": 100 * g6 / (b + g6)})
    return out


def study_gap_protons(runs, data, D=(0.0, 9.31e-9), t=2017.0):
    """Discharge time of the cell minus the closed form (s) to 0.6 and 0.8 V after ``t``, for other proton diffusivities ``D``."""
    out = {}
    for k, value in enumerate(D):
        q = replace(Case(), D_H=value, t_charge=t)
        b = discharge_time(q)
        out[f"gap6_{k}"], out[f"gap8_{k}"] = (runs.t_d(q, E, dt_max=20.0) - b for E in (0.6, 0.8))
    return out


def study_charge_limit(runs, data, states=(0.927, 0.945)):
    """The charge limit of the closed form against the charge the cell completes.

    Each state of charge in ``states`` is charged for the time Eq. 34 gives, in ``FlowCell(p).cycle()`` with its
    default steps (outside ``runs``: near the limit Newton repeats steps, and the shorter steps of such a run
    change whether it completes). ``done`` lists the states at which the cell completes its cycle and ``failed``
    those at which it stops with an error; ``E_max`` is the highest voltage during the charge of the completed runs (V).
    """
    p = Case()
    done, failed, E_max = [], [], 0.0
    for s in states:
        q = replace(p, t_charge=s * F * p.V_T * p.c_ox / p.current)
        try:
            run = FlowCell(q).cycle()
            E_max = max(E_max, float(run["E"][run["stage"] == 0].max()))
            done.append(s)
        except RuntimeError:  # the step falls below 1 ms
            failed.append(s)
    return {"limit": charge_limit(p), "done": done, "failed": failed, "E_max": E_max}


def study_start_defaults(runs, data, shift=0.0):
    """Reuse of `Case`: the page's cell without the 131 mV shift, and a start without V(II) and V(V).

    ``dt_shift`` is the discharge time to 0.8 V of the page's cell minus that with ``shift``; ``c_ch_error`` is
    the name of the error that a run with ``c_ch = 0`` raises.
    """
    p = Case()
    out = {"dt_shift": runs.t_d(p, 0.8) - runs.t_d(replace(p, shift=shift), 0.8), "c_ch_error": "none"}
    try:
        FlowCell(replace(p, c_ch=0.0)).cycle()
    except Exception as e:  # any error is the answer
        out["c_ch_error"] = type(e).__name__
    return out


def study_charge_only(runs, data, with_rest=False):
    """Drawn charge time over the drawn discharge time, minus 1 (%), at 1, 2 and 3 mL/s: the first term of the closed
    form alone. ``with_rest`` counts the rest as charge (a defect)."""
    ev = drawn_events(data["events"])
    return {f"c27_charge_only_{k}": 100 * ((ev[f"w{k}"][0] + (120.0 if with_rest else 0.0)) / ev[f"w{k}"][1] - 1) for k in (1, 2, 3)}


def study_measured(runs, data, E=0.6):
    """How much longer (%) the closed form is than the measured discharges at 1 mL/s (Figs. 2 and 8), down to ``E``.

    The end of the rest lies between two measured points, so each discharge has a shortest and a longest reading.
    """
    m, short, long_ = data["measured"], [], []
    for fig in (2, 8):
        q = m[(m["figure"] == fig) & (m["c_total_mol_m3"] == 1080) & (m["flow_mL_s"] == 1) & (m["t_min"] > 33.5)]
        t, e = q["t_min"].to_numpy() * 60, q["E_V"].to_numpy()
        k = int(np.argmax(e < 1.3))  # first point of the discharge
        end = np.interp(-E, -e, t)
        short.append(end - t[k])
        long_.append(end - t[k - 1])
    table, five = discharge_time(Case()), discharge_time(replace(Case(), **START5))
    return {"t_short": min(short), "t_long": max(long_), "t_table": table, "t_five": five,
            "c24_measured_min": 100 * (table / max(long_) - 1), "c24_measured_max": 100 * (five / min(short) - 1)}


def study_start(runs, data, outlet_limit=True):
    """C4: start state of charge (in % of V(III)) that the drawn discharge times need."""
    p, out = Case(), {}
    for name, (tc, td, _) in drawn_events(data["events"]).items():
        q = replace(p, flow={"w2": 2e-6, "w3": 3e-6}.get(name, 1e-6))
        out[name] = 100 * start_needed(q, tc, td, outlet_limit) / (1440.0 if name == "c1440" else 1080.0)
    return {"start": out, "c4_min_start": min(out.values()), "c4_max_start": max(out.values())}


def study_start_cell(runs, data, D_H=None, E=None, names=("w1", "w2", "w3"), check=False):
    """C4: start that the 2-D cell needs to meet the drawn time at the last voltage read of each curve.

    In % of the V(III), 1080 or 1440 mol/m3 as the paper names the cases. The discharge time is linear in the V(II) of the
    start, so two marches per curve fix it; ``check`` marches from the result and returns the largest miss.
    ``E`` replaces the last voltages.
    """
    p, ev, out, miss = Case() if D_H is None else replace(Case(), D_H=D_H), drawn_events(data["events"]), {}, 0.0
    for name in names:
        tc, td, E_last = ev[name]
        high = name == "c1440"
        q = replace(p, t_charge=tc, flow={"w2": 2e-6, "w3": 3e-6}.get(name, 1e-6), c_ox=1440.0 if high else 1080.0,
                    E_end=0.55 if high else p.E_end)
        level = E_last if E is None else E
        a, b = (65.0, 80.0) if high else (START_1080["c_ch"], 75.0)
        ta, tb = (runs.t_d(replace(q, c_ch=c), level) for c in (a, b))
        need = a + (td - ta) * (b - a) / (tb - ta)
        if check:
            miss = max(miss, abs(runs.t_d(replace(q, c_ch=need), level) - td))
        out[f"c4_cell_{name[1:]}"] = 100 * need / q.c_ox
    return dict(out, miss=miss)


def study_drawn_times(runs, data, start=None, D_H=None, E=None, t_first=None, from_zero=False):
    """C5, C6: discharge time to the last voltage read against the drawn one, relative gaps in %, and the steps in s.

    ``t_first`` replaces the drawn charge time at 1 mL/s and ``E`` the last voltages; ``from_zero`` counts the
    drawn discharge from the start of the charge (a defect).
    """
    p, ev, gap, drawn, cell = Case(), drawn_events(data["events"]), {}, [], []
    p = p if D_H is None else replace(p, D_H=D_H)
    for k in (1, 2, 3):
        tc, td, E_last = ev[f"w{k}"]
        drawn.append(td + (tc + p.t_rest if from_zero else 0.0))
        tc = t_first if k == 1 and t_first else tc
        q = replace(p, flow=k * 1e-6, t_charge=tc, **(START5 if start is None else start))
        cell.append(runs.t_d(q, E_last if E is None else E))
        gap[k] = 100 * (cell[-1] / drawn[-1] - 1)
    out = {f"c5_gap_{k}": g for k, g in gap.items()}
    return dict(out, c5_max_gap=max(abs(g) for g in gap.values()), c5_min_gap=min(abs(g) for g in gap.values()),
                c6_drawn_12=drawn[1] - drawn[0], c6_drawn_23=drawn[2] - drawn[1],
                c6_cell_12=cell[1] - cell[0], c6_cell_23=cell[2] - cell[1])


def study_start_soc(runs, data, start=None):
    """State of charge after 2017 s (Eq. 34) of the start used for the drawn curves."""
    return {"c5_soc_start": soc_faraday(replace(Case(), **(START5 if start is None else start)))}


def study_flow(runs, data, first=1e-6, third=3e-6):
    """C6: gains in discharge time between 1, 2 and 3 mL/s after the same charge of 2017 s."""
    p = Case()
    t = [runs.t_d(replace(p, flow=w)) for w in (first, 2e-6, third)]
    return {"c6_gain_12": t[1] - t[0], "c6_gain_23": t[2] - t[1], "c6_ratio": (t[1] - t[0]) / (t[2] - t[1])}


def study_efficiency(runs, data, D_H=None, tank=lambda e: 1.0, velocity=lambda e: 1.0, E=None,
                     start=None):
    """C7: coulombic efficiency t_d/t_c for the three porosities after the same charge."""
    p = replace(Case(), **(start or {}))
    p = p if D_H is None else replace(p, D_H=D_H)
    ce = [runs.t_d(replace(p, eps=e, tank_factor=tank(e), velocity_factor=velocity(e)), E) / p.t_charge
          for e in (0.6, 0.68, 0.8)]
    return {"ce": ce, "c7_total": ce[2] - ce[0], "c7_min_step": min(np.diff(ce))}


def study_efficiency_drawn(runs, data, same=False, D_H=None, levels=(1.016, 0.6)):
    """Discharge over charge time of the cell for the three porosities, each after its own drawn charge (Fig. 10).

    ``levels`` holds the two end voltages of the claims; ``same`` gives all three the charge of 2017 s (a defect).
    The longest charge, at porosity 0.6, takes steps of at most 20 s: with 100 s some Newton solves fail.
    """
    ev, p = data["events"], Case() if D_H is None else replace(Case(), D_H=D_H)
    out = {"t_charge": []}
    for fig, series, eps, tag in ((10, "eps 0.6", 0.6, "06"), (8, "flow 1", 0.68, "068"), (10, "eps 0.8", 0.8, "08")):
        rest = ev[(ev["figure"] == fig) & (ev["series"] == series)].iloc[0]["rest_end_min"]
        q = replace(p, eps=eps, t_charge=p.t_charge if same else rest * 60 - 120.0)
        out["t_charge"].append(q.t_charge)
        dt_max = 20.0 if q.t_charge > 2100 else 100.0
        for name, E in zip(("c28_cell_{}_1016", "c28_cell_{}_06V"), levels):
            out[name.format(tag)] = runs.t_d(q, E, dt_max=dt_max) / q.t_charge
        out[f"to_08V_{tag}"] = runs.t_d(q, 0.8, dt_max=dt_max) / q.t_charge
    return out


def study_map_balance(runs, data, volume=lambda e: 1.0, faraday=False):
    """C8: vanadium balance of the three concentration maps, and their state of charge."""
    p, clo, soc = Case(), {}, []
    for m, (_, _, eps, t, _) in MAPS.items():
        for c0 in (1053.0, 1080.0):
            clo[m, c0], c_av = map_balance(data["conc"], m, c0, volume=volume(eps))
        soc.append(soc_faraday(p, t) if faraday else 1 - c_av / p.c_ox)
    pick = {m: [v for (q, _), v in clo.items() if q == m] for m in MAPS}
    return {"closure": clo, "soc": soc, "c8_fig9_min": min(pick["9"]), "c8_fig9_max": max(pick["9"]),
            "c8_eps06_max": max(pick["11 left"]), "c8_eps08_min": min(pick["11 right"]),
            "c8_eps06": clo["11 left", 1053.0], "c8_eps08": clo["11 right", 1053.0],
            "c8_soc_spread": max(soc) - min(soc)}


def charge_until(p, run, name, target, lo=1000.0):
    """Time of the charge at which a recorded quantity reaches ``target``, s (one root)."""
    curve = PchipInterpolator(run["t"], run[name])
    roots = find_roots(lambda t: float(curve(t)) - target, lo, run["t"][-1])["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"no single charge time for {name}")
    return roots[0]


def charge_end(e, tank):
    """End of the marches at porosity ``e`` and tank exchange ``tank``, s: before V(III) runs out."""
    return 2100.0 if tank == 1 else 2350.0 if e < 0.68 else 1900.0


def study_tank_scaled(runs, data, tank=lambda e: e / 0.68, flow=1e-6, t=2017.0):
    """Charge time to the state of charge of ``t`` at porosity 0.68 if the tank exchange scales with porosity."""
    p, out = replace(Case(), flow=flow), {}
    for e in (0.6, 0.8):
        q = replace(p, eps=e, tank_factor=tank(e))
        run = runs(q, stop=charge_end(e, tank(e)))[1]
        out[f"c8_time_scaled_{e:g}".replace(".", "")] = charge_until(q, run, "soc", soc_faraday(p, t))
    return out


def study_soc_meanings(runs, data, tank=lambda e: 1.0, second=2e-6):
    """Charge times at which the outlet, the electrode mean, the tank and the voltage reach their value for
    porosity 0.68 after 2017 s at 1 mL/s; and the outlet at the flow ``second``."""
    p, out = Case(), {}
    base = runs(p, stop=2017.0)[1]
    for e in (0.6, 0.8):
        q = replace(p, eps=e, tank_factor=tank(e))
        run = runs(q, stop=charge_end(e, tank(e)))[1]
        for name, tag in (("outlet", "outlet"), ("mean", "mean"), ("tank", "tank"), ("E", "voltage")):
            out[f"c8_{tag}_{e:g}".replace(".", "")] = charge_until(q, run, name, base[name][-1])
    q = replace(p, flow=second)
    return dict(out, c8_outlet_2mL=charge_until(q, runs(q, stop=2200.0)[1], "outlet", base["outlet"][-1]))


def study_discharge_08(runs, data, start=None, from_zero=False):
    """Drawn discharge at porosity 0.8 (Fig. 10), and the closed form and the cell after the drawn charge, s."""
    ev = data["events"]
    r = ev[(ev["figure"] == 10) & (ev["series"] == "eps 0.8")].iloc[0]
    rest = r["rest_end_min"] * 60
    q = replace(Case(), eps=0.8, t_charge=rest - 120.0, **(START5 if start is None else start))
    fast = replace(q, flow=2e-6)
    return {"c8_drawn_08": r["t_last_min"] * 60 - (0.0 if from_zero else rest), "c8_balance_08": discharge_time(q),
            "c8_balance_08_2mL": discharge_time(fast), "c8_cell_08": runs.t_d(q, r["E_last_V"]),
            "c8_cell_08_2mL": runs.t_d(fast, r["E_last_V"]), "t_charge": q.t_charge, "E_last": r["E_last_V"]}


def study_drawn_ratio(runs, data, with_rest=False):
    """Discharge over charge time of the drawn curves of Fig. 10, down to 1.016 V and to 0.8 V, and at the last point
    of every drawn curve (``ends``). ``with_rest`` counts the rest as discharge (a defect)."""
    ev, v = data["events"], data["voltage"]
    rest = {f"eps {r.porosity:g}" if r.figure == 10 else r.series: r.rest_end_min for r in ev.itertuples()}
    rest["eps 0.68"] = rest["flow 1"]  # the base case, drawn in Figs. 8 and 10
    out, extra = {}, 2.0 if with_rest else 0.0
    for series, tag in (("eps 0.6", "06"), ("eps 0.68", "068"), ("eps 0.8", "08")):
        q = v[(v["figure"] == 10) & (v["series"] == series) & (v["t_min"] > rest[series] + 0.2)]
        curve = PchipInterpolator(q["t_min"], q["E_V"])
        for E, end in ((1.016, ""), (0.8, "_08V")):
            if q["E_V"].min() <= E:
                t = q["t_min"].iloc[-1] if q["E_V"].min() == E else curve.solve(E, extrapolate=False)[0]
                out[f"c25_drawn_{tag}{end}"] = (t - rest[series] + extra) / (rest[series] - 2)
    ends = [(r.t_last_min - r.rest_end_min) / (r.rest_end_min - 2) for r in ev.itertuples()]
    return dict(out, ends=(min(ends), max(ends)))


def study_protons(runs, data, gain=1.0):
    """What the left-out proton balance is worth: ``gain`` protons per side and electron, added to c_H+.

    The conductivity is taken at the end of the charge. The voltages and times come from a cycle with that
    proton concentration from the start, an upper bound of the effect before the end of the charge.
    """
    p = Case()
    dc = p.current * p.t_charge / (F * p.V_T)
    q, c_end = replace(p, c_H=p.c_H + gain * dc), p.c_ox - dc
    a, b = runs(p)[1], runs(q)[1]
    t60 = p.t_charge + p.t_rest + 60.0
    return {"c21_protons": gain * dc, "c21_kappa_neg": kappa(q, c_end) / kappa(p, c_end) - 1,
            "c21_kappa_pos": kappa(q, c_end, False) / kappa(p, c_end, False) - 1,
            "c21_dE_end": 1e3 * (voltage_at(b, p.t_charge) - voltage_at(a, p.t_charge)),
            "c21_dE_dis": 1e3 * (voltage_at(b, t60) - voltage_at(a, t60)),
            "c21_dt_08": runs.t_d(q, 0.8) - runs.t_d(p, 0.8), "c21_dt_06": runs.t_d(q) - runs.t_d(p),
            "c21_start_gap": study_voltage_start(runs, data, c_H=q.c_H)["c15_min_gap"]}


def study_map_flow(runs, data, factor=lambda e: 1.0):
    """C9: in-out difference of the maps over its value at 1 mL/s."""
    c = data["conc"]
    a, b = map_drop(c, "11a", 0.6, factor=factor(0.6)), map_drop(c, "11b", 0.8, factor=factor(0.8))
    return {"c9_fig11_min": min(a, b), "c9_fig11_max": max(a, b),
            "c9_fig3a": map_drop(c, "3a", 0.68, factor=factor(0.68))}


def study_map_k(runs, data, with_eps=True):
    """C10: k of the negative electrode from Eq. 20 at the 48 points, for two total concentrations, 1e-9 m/s."""
    v = 1e9 * np.concatenate([k for ct in (1080.0, 1080 / 0.95)
                        for k in map_rate_constants(data["points"], ct, with_eps=with_eps).values()])
    return {"c10_points": v.size, "c10_k_min": v.min(), "c10_k_max": v.max()}


def study_map_recovered(runs, data, sigma_s):
    """C11: the pymrm electrode with k = 3e-9 m/s and no ionic drop against Fig. 11."""
    o = [map_electrode(data, m, 3e-9, sigma_s, None) for m in ("11 left", "11 right")]
    return {"c11_rms_i": max(q["rms_i"] for q in o), "c11_rms_eta": max(q["rms_eta"] for q in o)}


def study_map_tables(runs, data, k=1.75e-7, D_list=tuple(DH_LIST.values())):
    """C12: the pymrm electrode with the values of Tables 4 and 5 against the three maps."""
    o = [map_electrode(data, m, k, 500.0, D) for m in MAPS for D in D_list]
    return {"c12_min_rms_i": min(q["rms_i"] for q in o), "c12_max_eta": max(abs(q["eta_x61"]) for q in o)}


def study_swap(runs, data, k1=3e-9, k2=1.75e-7, D_H=None):
    """C13: largest voltage difference between Table 4 and other rate constants, mV."""
    p = Case() if D_H is None else replace(Case(), D_H=D_H)
    return {"c13_max_dE": 1e3 * curve_gap(p, runs(p)[1], runs(replace(p, k1=k1, k2=k2))[1])}


def study_times_kinetics(runs, data, E=None):
    """Change of the discharge time by k (both constants times 0.1 and 10) and D_H+, over that by the flow."""
    p = Case()
    base = runs.t_d(p, E)
    alt = {"k/10": replace(p, k1=p.k1 / 10, k2=p.k2 / 10), "10 k": replace(p, k1=10 * p.k1, k2=10 * p.k2),
           "k1, k2 interchanged": replace(p, k1=p.k2, k2=p.k1), "D_H+ 0": replace(p, D_H=0.0),
           "D_H+ 9.31e-9": replace(p, D_H=9.31e-9)}
    change = {n: runs.t_d(q, E) - base for n, q in alt.items()}
    flow = runs.t_d(replace(p, flow=2e-6), E) - base
    return {"change": change, "flow": flow, "c20_time_ratio": max(abs(v) for v in change.values()) / flow}


def study_rest(runs, data, shift=0.131, slope_printed=1 / np.log(10), use_drawn=False):
    """C14, C16: voltage at rest against the drawn and the measured one."""
    v, m = data["voltage"], data["measured"]
    q = v[(v["figure"] == 10) & (v["series"] == "eps 0.68") & (v["t_min"] > 33.9) & (v["t_min"] < 35.5)]
    drawn = float(q["E_V"].mean())
    q = m[(m["figure"] == 2) & (m["c_total_mol_m3"] == 1080) & (m["t_min"] > 34) & (m["t_min"] < 36.5)]
    measured = float(q["E_V"].mean())
    p = replace(Case(), shift=shift)
    c_end = p.c_ch + p.current * p.t_charge / (F * p.V_T)
    ln, lg = open_circuit(p, c_end), open_circuit(p, c_end, slope_printed)
    return {"drawn": drawn, "measured": measured, "ln": ln, "c14_gap_ln": ln - drawn, "c14_gap_log10": lg - drawn,
            "c16_missing": (drawn if use_drawn else measured) - ln}


def study_voltage_start(runs, data, k1=1.75e-7, k2=3e-9, D_list=tuple(DH_LIST.values()), c_H=None):
    """C15: drawn minus computed voltage at the first drawn point (0.96 min) against 60 s of charge."""
    p, stop = (Case(), None) if c_H is None else (replace(Case(), c_H=c_H), 60.0)
    v = data["voltage"]
    drawn = float(v[(v["figure"] == 8) & (v["series"] == "flow 1")]["E_V"].iloc[0])
    gap = [drawn - voltage_at(runs(replace(p, k1=k1, k2=k2, D_H=D), stop=stop)[1], 60.0) for D in D_list]
    return {"start_gap": gap, "c15_min_gap": min(gap)}


def study_start_order(runs, data, cells=False, ladder=(12, 24, 48, 96)):
    """C17: E at t = 0+ on refined grids against `cell_bvp`."""
    p, E = Case(), {}
    for n in ladder:
        cell = FlowCell(p, nx=n, ny=2, growth=1 + 2.88 / n)
        E[n] = cell.voltage(cell.at_start(), cells=cells)
    ref = cell_bvp(p)["E"]
    gap = np.array([E[n] - ref for n in ladder])
    against = np.log2(np.abs(gap[:-1] / gap[1:]))
    three = pymrm.checks.observed_orders(lambda n: E[n], ladder)
    return {"gap": 1e3 * gap, "against": against, "three": np.array(three["orders"]), "ref": ref,
            "extrapolated": float(three["extrapolated"]), "c17_order_12_24": against[0], "c17_order_24_48": against[1],
            "c17_gap_48": 1e3 * abs(gap[2]), "c17_order_self": three["orders"][0],
            "c17_limit_gap": 1e3 * abs(float(three["extrapolated"]) - ref)}


def study_grid(runs, data, nx=16, ny=8, dt_max=100.0):
    """C18: the page's grid against 24 x 16 cells and 20 s."""
    p = Case()
    a, b = runs(p, nx=nx, ny=ny, dt_max=dt_max)[1], runs(p, nx=24, ny=16, dt_max=20.0)[1]
    dE = [1e3 * abs(voltage_at(a, t) - voltage_at(b, t)) for t in (60.0, 1000.0, p.t_charge)]
    return {"dE": dE, "c18_max_dE": max(dE), "c18_dt_d": abs(discharge_times(p, a, 0.6) - discharge_times(p, b, 0.6))}


def study_reading_height(runs, data, sigma_coll=1000.0, flow=1e-6):
    """C19: E at y = h minus E at y = 0 at the end of the charge, mV."""
    cell, run = runs(replace(Case(), sigma_coll=sigma_coll, flow=flow), stop=2017.0)
    x = run["state"]["charge"]
    return {"c19_height": 1e3 * (cell.voltage(x) - cell.voltage(x, "inlet"))}


def study_closure(runs, data, tank_factor=None):
    """Vanadium balance of the marches: largest departure of c_av from Eq. 34 over c_tot, at every step."""
    if tank_factor is None:
        return {"c0_closure": runs.closure}
    return {"c0_closure": runs(replace(Case(), tank_factor=tank_factor), stop=2017.0)[1]["closure"]}


def study_jacobian(runs, data, film_in_jacobian=True):
    """Hand-written Jacobian against central differences at a state away from the solution."""
    cell, other = FlowCell(Case()), FlowCell(replace(Case(), film=film_in_jacobian))
    x0, rng = cell.initial(), np.random.default_rng(1)
    x = x0 + rng.standard_normal(x0.size) * np.where(cell.mass > 0, 0.01, 0.05)
    x = np.where(cell.mass > 0, np.clip(x, 0.05, 0.95), x)

    def fun(z):
        return cell.residual(z, x0, 1.3, 20.0, 1.0)[0], other.residual(z, x0, 1.3, 20.0, 1.0)[1]

    return {"c0_jacobian": pymrm.checks.check_jacobian(fun, x)["max_rel_error"]}


def study_order_y(runs, data, ladder=(4, 8, 16, 32), centre=False):
    """Order in the flow direction (first-order upwind) from E at 1000 s, self-convergence."""
    p, E = Case(), {}
    for n in ladder:
        cell, run = runs(p, ny=n, stop=1000.0)
        E[n] = cell.voltage(run["state"]["charge"], cells=centre)
    o = pymrm.checks.observed_orders(lambda n: E[n], ladder)
    return {"E": np.array(list(E.values())), "orders": np.array(o["orders"]), "extrapolated": float(o["extrapolated"])}


def voltage_scores(p, run, data):
    """Rms difference to the drawn base curve (Fig. 10) on charge, and on discharge up to 58 min, V."""
    v = data["voltage"]
    v = v[(v["figure"] == 10) & (v["series"] == "eps 0.68")]
    t, e, out = v["t_min"].to_numpy() * 60, v["E_V"].to_numpy(), []
    for stage, use in ((0, t < 1995), (2, (t > 2150) & (t < 3500))):
        k = run["stage"] == stage
        model = PchipInterpolator(run["t"][k], run["E"][k])(t[use])
        out.append(float(np.sqrt(np.mean((model - e[use]) ** 2))))
    return out
