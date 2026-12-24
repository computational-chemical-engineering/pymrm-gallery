"""Smith and Dmello's sodium-ion desalination cell (2016): closed forms and the two-dimensional pymrm cell.

SI units unless a name says otherwise. Potentials inside the solver are in units of RT/F, salt in units of the
influent concentration, membrane current in units of the applied current density.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.interpolate import PchipInterpolator

import pymrm

F, R_GAS, T = 96485.33212, 8.314462618, 298.0  # C/mol, J/mol/K, K (temperature: p. A532)
VT = R_GAS * T / F  # V
D_0, T_PLUS = 1.61e-9, 0.39  # m2/s, - (p. A532)
KAPPA_700 = 1.6  # S/m, effective, at 700 mol/m3 and 40 % porosity (p. A533)
C_CAL, EPS_CAL = 700.0, 0.4  # the condition of KAPPA_700
L_0 = F**2 * (D_0 / (2 * T_PLUS) + D_0 / (2 * (1 - T_PLUS))) / (R_GAS * T)  # S m2/mol, dilute limit
B_K = (L_0 * C_CAL / (KAPPA_700 / EPS_CAL**1.5) - 1) / np.sqrt(C_CAL)  # (m3/mol)^0.5, from KAPPA_700
PARTS = ("stored", "reaction", "ohmic", "membrane", "concentration")


@dataclass(frozen=True)
class Material:
    """Constants of one electrode material (pp. A531 to A534; start states read from Fig. 2)."""

    name: str
    c_max: float  # terminal concentration of intercalated Na, mol/m3
    a: float  # particle surface per particle volume, 1/m
    k: float  # rate constant, mol/m2/s per (mol/m3)^1.5
    x_start: tuple  # intercalated fraction at the start: positive, negative electrode
    V_cut: float  # cut-off voltage, V

    @property
    def exchange(self):
        """Group a k c_max that sets the exchange current per particle volume."""
        return self.a * self.k * self.c_max


NMO = Material("NMO", 8095.0, 5.73e6, 2.12e-11, (0.970072, 0.028422), 0.455)
NTP = Material("NTP", 14687.0, 2.14e7, 6.31e-13, (0.929517, 0.085395), 0.200)


@dataclass(frozen=True)
class Case:
    """Geometry and operation of the cell (pp. A533, A534), 50 % water recovery: equal flows in both electrodes."""

    w: float = 1e-3  # electrode thickness, m
    L: float = 0.02  # length along the flow, m
    eps: float = 0.4  # porosity
    nu_s: float = 0.5  # volume fraction of active material
    sigma_s: float = 100.0  # effective electronic conductivity, S/m
    c_in: float = 700.0  # influent salt, mol/m3
    i: float = 51.0  # applied current density, A/m2
    target: float = 0.68  # removal by charge counting

    @property
    def u_s(self):
        """Superficial velocity from the corrected charge balance (Comment, p. Y17), m/s."""
        return self.i * self.L / (self.w * F * self.target * self.c_in)

    @property
    def tau(self):
        """Residence time of the water, s."""
        return self.eps * self.L / self.u_s

    @property
    def energy_per_volt(self):
        """Energy per volume of desalinated water for one volt of mean cell voltage, kWh/m3."""
        return self.i * self.L / (self.u_s * self.w) / 3.6e6


# ---------------------------------------------------------------- closed forms


def pore_velocity(case=Case(), printed=False):
    """Pore velocity (m/s): superficial velocity over porosity (Comment), or their product as printed on p. A534."""
    return case.u_s * case.eps if printed else case.u_s / case.eps


def kappa_0(c, b=B_K):
    """Bulk conductivity (S/m) through the one printed value, and its derivative. CHOSEN form."""
    s = np.sqrt(c)
    d = 1 + b * s
    return L_0 * c / d, L_0 / d - L_0 * c * b / (2 * s * d**2)


def areal_capacity(m, case=Case()):
    """Charge between the start states, mAh/cm2."""
    return (m.x_start[0] - m.x_start[1]) * case.nu_s * case.w * m.c_max * F / 3.6e4


def minimum_energy(s, r=0.5, c_in=700.0):
    """Reversible work of removing the fraction ``s`` at water recovery ``r``, kWh per m3 of desalinated water."""
    c_d, c_c, q = c_in * (1 - s), c_in * (1 + s * r / (1 - r)), (1 - r) / r
    return 2 * R_GAS * T * (c_d * np.log(c_d / c_in) + q * c_c * np.log(c_c / c_in)) / 3.6e6


def membrane_potential(s):
    """Potential (V) across the membrane between streams enriched and depleted by the fraction ``s``."""
    return 2 * VT * np.log((1 + s) / (1 - s))


def membrane_potential_mean(s):
    """Mean of `membrane_potential` from 0 to ``s``: the current spread evenly along the channel."""
    return 2 * VT * ((1 + s) * np.log(1 + s) + (1 - s) * np.log(1 - s)) / s


def front_ratio(dU, s=0.68):
    """Mean half gap over the minimum for one front and a potential linear in charge that spans ``dU`` (V)."""
    if not 0 <= dU <= membrane_potential(s):
        raise ValueError("one front needs 0 <= dU <= D(s)")
    return (membrane_potential(s) - dU / 2) / membrane_potential_mean(s)


def removal_formula(tau, t_step, r=0.5, target=0.68, share=0.5, both=True):
    """Removal after the residual pore water of the preceding step is flushed out (derived on the page)."""
    return target * (1 - share * (1 + (r / (1 - r) if both else 0.0)) * tau / t_step)


def reservoir_profile(y, case, i, printed=False):
    """Salt excess of an electrode on a stationary reservoir; ``printed`` keeps the factor 2 of p. A533."""
    D = D_0 * case.eps**1.5
    return i * y * (case.L - 0.5 * y) * (1 - T_PLUS) / ((2 if printed else 1) * case.w * F * D)


def reservoir_solve(case, i, n=20, source=1.0):
    """The same excess at the closed end from D c'' + (1 - t+) i/(w F) = 0 with pymrm operators."""
    D, y_f = D_0 * case.eps**1.5, np.linspace(0, case.L, n + 1)
    # c = 0 (excess) at the reservoir, dc/dy = 0 at the closed end
    bc = ({"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0})
    grad, _ = pymrm.construct_grad((n, 1), y_f, bc=bc, axis=0)
    div = pymrm.construct_div((n, 1), y_f, nu=0, axis=0)  # nu = 0: Cartesian
    c = spla.spsolve(-D * div @ grad, np.full(n, source * (1 - T_PLUS) * i / (case.w * F))).reshape(n, 1)
    return float(pymrm.compute_boundary_values(c, y_f, bc=bc, axis=0)[2].item())


def front_march(dU, s_out=0.68, n=200, end=0.0025, height=0.4):
    """Mean half gap over the minimum of the loss-free channel, marched in charge: second route for `front_ratio`.

    Local equilibrium V = U(z) + D(s) with the charge balance s_out dz/dtheta = ds/dxi; U is linear in the state
    of charge z, spans ``dU`` and is closed by steep parabolas of width ``end`` and height ``height`` (V) at both ends.
    One charge from z = 0 gives the half gap, because U(1 - z) = -U(z).
    """
    def U(z):
        hi, lo = np.maximum(z - 1 + end, 0) / end, np.maximum(end - z, 0) / end
        return dU * (z - 0.5) + height * (hi**2 - lo**2), dU + 2 * height / end * (hi + lo)

    theta, dt, total = 0.0, 1.0 / (4 * n), 0.0
    z, s, V = np.zeros(n), np.linspace(s_out / n, s_out, n), membrane_potential(s_out)
    V_end = dU / 2 + membrane_potential(s_out) + 0.02
    eye = np.eye(n) - np.eye(n, k=-1)
    limit = np.append(np.full(n, 0.2), 0.03)

    def limited(jac, rhs):
        dx = np.linalg.solve(jac, rhs)
        return dx * min(1.0, 1.0 / np.max(np.abs(dx) / limit))

    def fun(x, z_old, k):
        q = np.clip(x[:n], -0.97, 0.97)
        u, du = U(z_old + k * (eye @ q))
        jac = np.zeros((n + 1, n + 1))
        jac[:n, :n] = du[:, None] * k * eye + np.diag(4 * VT / (1 - q**2))
        jac[:n, n], jac[n, n - 1] = -1.0, 1.0
        return np.append(u + membrane_potential(q) - x[n], q[-1] - s_out), jac

    while dt > 1e-6:
        k = dt * n / s_out
        sol = pymrm.newton(fun, np.append(s, V), args=(z, k), tol=1e-9, maxfev=60, solver=limited)
        if not sol.success or sol.x[n] > V_end:
            dt /= 2
            continue
        s, V = sol.x[:n].copy(), float(sol.x[n])
        z, theta, total = z + k * (eye @ s), theta + dt, total + V * dt
        dt = min(1.4 * dt, 1.0 / (2 * n))
    stored = np.trapezoid(U(np.linspace(0, 1, 20001))[0], dx=1 / 20000)  # zero by symmetry
    return (total / theta - stored) / membrane_potential_mean(s_out)


# ---------------------------------------------------------------- equilibrium potential


def ocp_knots(points):
    """Average the drawn staircase of Fig. 2 over windows of 0.01 to 0.02 in x_Na. CHOSEN.

    ``points`` is the digitised table (x_Na in %, potential in V); returns knots in x_Na and V.
    """
    x, v = points.iloc[:, 0].to_numpy() / 100, points.iloc[:, 1].to_numpy()
    edges = np.concatenate((np.arange(-3, 12) * 0.01, np.arange(6, 45) * 0.02, np.arange(90, 103) * 0.01))
    knots = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (x >= lo - 1e-12) & (x < hi - 1e-12)
        if inside.any():
            knots.append((x[inside].mean(), v[inside].mean()))
    return np.array(knots)


def ocp(points, slope=1.0, plateau=(0.25, 0.85), slope_0=0.037):
    """Equilibrium potential as a PCHIP function; ``slope`` multiplies the mean slope of the plateau.

    The extra potential is linear in x_Na inside ``plateau`` and constant outside, so the ends keep their shape.
    ``slope_0`` (V per unit x_Na) is the mean slope of the NTP curve on that interval.
    """
    k = ocp_knots(points)
    mid, half = sum(plateau) / 2, (plateau[1] - plateau[0]) / 2
    extra = -(slope - 1) * slope_0 * np.clip(k[:, 0] - mid, -half, half)
    return PchipInterpolator(k[:, 0], k[:, 1] + extra, extrapolate=True)


# ---------------------------------------------------------------- the two-dimensional cell


ZERO_FLUX = {"a": 1, "b": 0, "d": 0}  # dc/dn = 0


class DesalinationCell:
    """Two identical porous electrodes with flow along both and a membrane that passes chloride only.

    Every field has the shape ``(2, nx, ny)``: electrode (0 positive, 1 negative), distance from its own current
    collector to the membrane, distance along the flow. No operator couples the two electrodes; they meet in the
    membrane rows only. Unknowns (`pymrm.BlockLayout`): salt, ionic and electronic potential, intercalated fraction,
    the membrane current per row and the cell voltage, solved together.

    Parameters
    ----------
    material : Material
    phi_eq : callable with ``derivative()``
        Equilibrium potential against x_Na, V.
    case : Case
    k_factor : float
        Multiplies the rate constant.
    V_cut : float, optional
        Cut-off voltage; the material's by default.
    nx, ny : int
        Cells per electrode across and along the flow.
    defects : dict, optional
        Changes of the model for the break table and the sensitivity runs. ``membrane_salt``: factor on the salt
        flux t+ i_m/F at the membrane (1 by default, 0 leaves it out). ``central``: central instead of upwind
        convection. ``jac_factor``: multiplies the derivative of the reaction to x_Na in the Jacobian only.

    Notes
    -----
    Very fast reactions can stop the time stepping with "no convergence". Seen for NTP at ``k_factor`` = 1000:
    with 0.5 mm electrodes, and with 5 x 128 cells on 1 mm electrodes.
    """

    def __init__(self, material, phi_eq, case=Case(), k_factor=1.0, V_cut=None, nx=5, ny=32,
                 defects=None):
        opts = {"membrane_salt": 1.0, "central": False, "jac_factor": 1.0, **(defects or {})}
        self.m, self.case, self.k_factor, self.nx, self.ny = material, case, k_factor, nx, ny
        self.phi_eq, self.dphi_eq = phi_eq, phi_eq.derivative()
        self.V_cut = material.V_cut if V_cut is None else V_cut
        self.membrane_salt, self.central, self.jac_factor = opts["membrane_salt"], opts["central"], opts["jac_factor"]
        self.shape = (2, nx, ny)
        fields = {name: self.shape for name in ("c", "e", "s", "x")}
        self.layout = pymrm.BlockLayout({**fields, "im": (1, 1, ny), "V": (1, 1, 1)}, axis=None)
        self._build_operators()

    def _build_operators(self):
        p, lay, shape = self.case, self.layout, self.shape
        nx, ny, n = self.nx, self.ny, int(np.prod(shape))
        x_f, y_f = np.linspace(0, p.w, nx + 1), np.linspace(0, p.L, ny + 1)
        self.h, self.dy = p.w / nx, p.L / ny
        sign = sps.csc_array(np.array([[1.0], [-1.0]]))  # the membrane current leaves (+) and enters (-)
        spread = sps.kron(sign, sps.eye_array(ny), format="csc")  # i_m -> outward current of both electrodes
        self.spread = spread
        self.D = D_0 * p.eps**1.5
        div = [pymrm.construct_div(shape, f, nu=0, axis=a) for a, f in ((1, x_f), (2, y_f))]  # nu = 0: Cartesian
        unit = {"a": 1, "b": 0, "d": 1}  # dc/dn = d, with d an unknown of the system (shapes_d)

        # salt: eps dc/dt + u dc/dy - div(D grad c) = (1 - t+) J/F
        # collector: dc/dn = 0; membrane: D dc/dn = +- t+ i_m/F (chloride alone crosses, so Na+ stands still)
        gx, _, gx_m = pymrm.construct_grad(shape, x_f, bc=(ZERO_FLUX, unit), axis=1, shapes_d=(None, (2, 1, ny)))
        inlet = {"a": 0, "b": 1, "d": 1}  # c = c_in, scaled to 1
        gy, gy_in = pymrm.construct_grad(shape, y_f, bc=(inlet, ZERO_FLUX), axis=2)
        conv, conv_in = pymrm.construct_convflux_upwind(shape, y_f, bc=(inlet, {"outflow": True}), v=p.u_s, axis=2)
        if self.central:  # arithmetic face mean on the inner faces instead of the upwind cell
            lo, hi = self._face_sides(2)
            inner = np.ones((2, nx, ny + 1))
            inner[:, :, [0, -1]] = 0.0
            pick = pymrm.construct_coefficient_matrix(0.5 * p.u_s * inner.ravel())
            conv = conv + pick @ (hi - lo)
        self.flux_y, self.flux_in = conv - self.D * gy, (conv_in - self.D * gy_in).toarray().ravel()
        transport = div[1] @ self.flux_y - self.D * (div[0] @ gx)
        g_m = self.membrane_salt * T_PLUS * p.i / (F * self.D * p.c_in)  # dc/dn at the membrane per unit i_m
        self.C_salt = lay.place(transport, "c", "c") - lay.place(self.D * g_m * (div[0] @ gx_m @ spread), "c", "im")
        self.b_salt = np.zeros(lay.size)
        lay.put(self.b_salt, "c", div[1] @ self.flux_in)
        self.g_half = g_m * self.h / 2  # salt difference over the half cell at the membrane, per unit i_m

        # electronic charge: div(-sigma grad phi_s) + J = 0, phi_s = V at the positive collector, 0 at the negative
        q = p.w / p.i  # charge rows are divided by i/w
        value = {"a": 0, "b": 1, "d": 1}
        sx, sx_c, _ = pymrm.construct_grad(shape, x_f, bc=(value, ZERO_FLUX), axis=1, shapes_d=((2, 1, ny), None))
        sy, _ = pymrm.construct_grad(shape, y_f, bc=(ZERO_FLUX, ZERO_FLUX), axis=2)
        to_collector = sps.csc_array(np.repeat([1.0, 0.0], ny)[:, None])
        k_s = p.sigma_s * VT
        self.solid_x, self.solid_V, self.solid_y = -k_s * sx, -k_s * (sx_c @ to_collector), -k_s * sy
        C = lay.place(q * (div[0] @ self.solid_x + div[1] @ self.solid_y), "s", "s")
        C = C + lay.place(q * (div[0] @ self.solid_V), "s", "V")
        # ionic charge: div(i_e) - J = 0 with i_e = i_m on the membrane faces, zero on every other outer face
        C = C + lay.place(q * p.i * (div[0] @ gx_m @ spread), "e", "im")
        # intercalated fraction: dx/dt = -a i_n/(F c_max)
        C = C + lay.place(sps.eye_array(n, format="csc"), "x", "x")
        self.C_static = C
        self.C_mass = lay.place(p.eps * sps.eye_array(n, format="csc"), "c", "c")

        # reaction: J = a nu_s i_n (A/m3) enters four balances and the galvanostat
        one = sps.eye_array(n, format="csc")
        vol = self.h * self.dy
        self.vol = vol
        total = sps.csc_array(np.repeat([1.0, 0.0], n // 2)[None, :] * vol / (p.i * p.L))
        self.R_static = (lay.place(q * one, "s", None) - lay.place(q * one, "e", None) + lay.place(total, "V", None))
        self.R_time = (lay.place(-(1 - T_PLUS) / (F * p.c_in) * one, "c", None)
                       + lay.place(one / (p.nu_s * F * self.m.c_max), "x", None))
        # ionic flux on inner faces: i_e = -kappa (grad phi_e - 2 (1 - t+) grad ln c) RT/F
        ends = (ZERO_FLUX, ZERO_FLUX)
        self.G = [pymrm.construct_grad(shape, f, bc=ends, axis=a)[0] for a, f in ((1, x_f), (2, y_f))]
        self.half = [0.5 * (lo + hi) for lo, hi in (self._face_sides(1), self._face_sides(2))]
        self.D_ion = [q * VT * lay.place(-d, "e", None) for d in div]
        self.P = {name: lay.pick(name) for name in ("c", "e", "s", "x")}
        self.at_m = lay.index("c")[:, -1, :], lay.index("e")[:, -1, :], lay.index("im").ravel()
        last = np.arange(n).reshape(shape)[:, -1, :].ravel()
        self.last = one[last, :]  # picks the cells at the membrane, both electrodes
        self.fold = sps.kron(np.ones((1, 2)), sps.eye_array(ny), format="csc")  # sums the two sides of the membrane
        self.C_static = self.C_static + lay.place(self.fold @ sps.diags_array(np.repeat([1.0, -1.0], ny)) @ self.last, "im", "e")
        self.beta = 2 * (1 - T_PLUS)

    def _face_sides(self, axis):
        """Matrices that pick, per face along ``axis``, the cell on its low and on its high side."""
        idx = np.arange(np.prod(self.shape)).reshape(self.shape)
        low = np.concatenate((np.take(idx, [0], axis), idx), axis).ravel()
        high = np.concatenate((idx, np.take(idx, [-1], axis)), axis).ravel()
        cells = sps.eye_array(idx.size, format="csc")
        return cells[low, :], cells[high, :]

    # -- residual

    def reaction(self, c, u, x):
        """Reaction current J = a nu_s i_n (A/m3) of Eqs. 1 and 2 and its derivatives; ``u`` is phi_s - phi_e."""
        k = 2 * F * self.case.nu_s * self.m.exchange * self.k_factor * np.sqrt(self.case.c_in)
        i_0 = k * np.sqrt(c * x * (1 - x))  # s+ = 1 for NaCl
        e = (u - self.phi_eq(x) / VT) / 2
        if np.max(np.abs(e)) > 300:
            raise FloatingPointError("overpotential overflow")
        J, dJ = i_0 * np.sinh(e), i_0 * np.cosh(e) / 2
        return J, J / (2 * c), dJ, J * (1 - 2 * x) / (2 * x * (1 - x)) - dJ * self.dphi_eq(x) / VT

    def conductivity(self, c):
        """Effective conductivity (S/m) and its derivative to the scaled salt."""
        k, dk = kappa_0(c * self.case.c_in)
        b = self.case.eps**1.5
        return b * k, b * dk * self.case.c_in

    def membrane_side(self, y):
        """State on the membrane faces: scaled salt, ionic potential and the half-cell terms, shape ``(2, ny)``."""
        ic, ie, im = self.at_m
        c, i_out = y[ic], np.array([[1.0], [-1.0]]) * y[im]
        k, dk = self.conductivity(c)
        r = self.case.i * self.h / (2 * VT)
        c_f = c + self.g_half * i_out  # salt gradient fixed by the flux through the membrane
        phi_f = y[ie] - r * i_out / k + self.beta * np.log(c_f / c)
        return c, c_f, phi_f, i_out, k, dk, r

    def residual(self, y, old, dt, sign):
        """Residual and exact Jacobian of one implicit Euler step."""
        P = self.P
        c, x = P["c"] @ y, P["x"] @ y
        J, J_c, J_u, J_x = self.reaction(c, P["s"] @ y - P["e"] @ y, x)
        R = self.R_static + dt * self.R_time
        C = self.C_static + self.C_mass + dt * self.C_salt
        g = C @ y + dt * self.b_salt + R @ J
        self.layout.add(g, "c", -self.case.eps * old[0])
        self.layout.add(g, "x", -old[1])
        g[-1] -= sign
        dJ = (sps.diags_array(J_c, format="csc") @ P["c"] + sps.diags_array(J_u, format="csc") @ (P["s"] - P["e"])
              + sps.diags_array(self.jac_factor * J_x, format="csc") @ P["x"])
        jac = C + R @ dJ
        kap, dkap = self.conductivity(c)
        phi_e, ln_c = P["e"] @ y, np.log(c)
        for D, G, half in zip(self.D_ion, self.G, self.half):
            k_f, slope = half @ kap, G @ phi_e - self.beta * (G @ ln_c)
            g += D @ (k_f * slope)
            K = sps.diags_array(k_f, format="csc") @ G
            jac = jac + D @ (K @ P["e"] + (sps.diags_array(slope, format="csc") @ half @ sps.diags_array(dkap, format="csc")
                                           - self.beta * K @ sps.diags_array(1 / c, format="csc")) @ P["c"])
        # membrane rows: phi_e(+) - phi_e(-) = 2 ln(c(+)/c(-)) in RT/F (Comment, Eq. 3)
        c_m, c_f, phi_f, i_out, k, dk, r = self.membrane_side(y)
        _, ie, im = self.at_m
        s = np.array([[1.0], [-1.0]])
        g[im] += np.sum(s * (phi_f - y[ie] - 2 * np.log(c_f)), axis=0)  # the y[ie] part is in C_static
        d_c = s * (r * i_out * dk / k**2 - self.beta / c_m + (self.beta - 2) / c_f)
        d_i = -r / k + (self.beta - 2) * self.g_half / c_f
        jac = jac + self.layout.place(self.fold @ sps.diags_array(d_c.ravel()) @ self.last, "im", "c")
        jac = jac + self.layout.place(sps.diags_array(d_i.sum(axis=0)), "im", "im")
        return g, jac

    # -- solution

    def initial(self):
        """Influent salt and the start states of Fig. 2, at open circuit."""
        lay, y = self.layout, np.zeros(self.layout.size)
        x = np.empty(self.shape)
        x[0], x[1] = self.m.x_start
        f = self.phi_eq(np.array(self.m.x_start)) / VT
        lay.put(y, "c", np.ones(self.shape))
        lay.put(y, "x", x)
        lay.put(y, "e", np.full(self.shape, -f[1]))
        lay.view(y, "s")[0] = f[0] - f[1]
        y[-1] = f[0] - f[1]
        return y

    def _limited(self, jac, rhs):
        """Newton step by sparse LU, shortened so that no potential moves more than 0.08 V."""
        dx = spla.splu(jac, permc_spec="COLAMD").solve(rhs)
        lay = self.layout
        big = max(np.max(np.abs(lay.view(dx, "e"))), np.max(np.abs(lay.view(dx, "s"))), abs(dx[-1]))
        return dx * min(1.0, 0.08 / VT / big) if big > 0 else dx

    def step(self, y, dt, sign, tol=1e-7, backward_tol=1e-8):
        """One time step; returns the new state, or None when Newton does not converge."""
        old = self.P["c"] @ y, self.P["x"] @ y
        lo, hi = np.full(y.size, -np.inf), np.full(y.size, np.inf)
        lo[self.layout.index("c").ravel()] = 0.0
        ix = self.layout.index("x").ravel()
        lo[ix], hi[ix] = 0.0, 1.0
        try:
            sol = pymrm.newton(self.residual, y, args=(old, dt, sign), tol=tol, maxfev=15, bounds=(lo, hi),
                               solver=self._limited, backward_tol=backward_tol)
        except (pymrm.NewtonBreakdown, FloatingPointError):
            return None
        return sol.x if sol.success else None

    def split(self, y, sign):
        """Parts of the cell voltage (V) in the order of `PARTS`: stored, reaction, ohmic, membrane, concentration.

        The balance multiplies each current by the potential difference it crosses, half cells at the collectors
        and at the membrane included, and divides by the total current.
        """
        p, P, vol = self.case, self.P, self.vol
        c, x, phi_e, phi_s = (P[k] @ y for k in ("c", "x", "e", "s"))
        J = self.reaction(c, phi_s - phi_e, x)[0]
        f = self.phi_eq(x) / VT
        stored, react = J @ f * vol, J @ (phi_s - phi_e - f) * vol
        kap, ln_c = self.conductivity(c)[0], np.log(c)
        ohm = conc = 0.0
        faces = ((0, self.dy), (1, self.h))  # face area per depth of the x and y faces
        width = (self.h, self.dy)
        for (a, area), solid in zip(faces, (self.solid_x, self.solid_y)):
            d_phi, d_ln = width[a] * (self.G[a] @ phi_e), width[a] * (self.G[a] @ ln_c)
            i_e = -(self.half[a] @ kap) * VT * (d_phi - self.beta * d_ln) / width[a]
            conc -= area * self.beta * (i_e @ d_ln)
            ohm -= area * (i_e @ (d_phi - self.beta * d_ln))
            ohm -= area * ((solid @ phi_s) @ (width[a] * (self.G[a] @ phi_s)))  # inner faces; G is zero on outer ones
        i_c = (self.solid_x @ phi_s + self.solid_V.toarray().ravel() * y[-1]).reshape(2, self.nx + 1, self.ny)[:, 0]
        ohm += self.dy * np.sum(i_c * (np.array([[y[-1]], [0.0]]) - self.layout.view(y, "s")[:, 0]))
        c_m, c_f, _, i_out, k, _, r = self.membrane_side(y)
        ohm += self.dy * p.i * np.sum(i_out**2 * r / k)
        conc -= self.dy * p.i * self.beta * np.sum(i_out * np.log(c_f / c_m))
        i_m = self.layout.view(y, "im").ravel()
        memb = self.dy * p.i * np.sum(i_m * 2 * np.log(c_f[0] / c_f[1]))
        return VT * np.array([stored, react, ohm, memb, conc]) / (sign * p.i * p.L)

    def _record(self, h, t, y, sign):
        p = self.case
        c = self.layout.view(y, "c")
        i_m = sign * self.layout.view(y, "im").ravel()
        flow = (self.flux_y @ c.ravel() + self.flux_in).reshape(2, self.nx, self.ny + 1)
        net = self.h * p.c_in * (flow[:, :, 0] - flow[:, :, -1]).sum(axis=1)  # salt in minus out, mol/m/s
        k = 1 if sign > 0 else 0  # the electrode that loses salt
        for key, v in (("t", t), ("V", y[-1] * VT), ("parts", self.split(y, sign)), ("c_out", c[k, :, -1].mean()),
                       ("i_m", i_m.copy()), ("net_salt", net[k]), ("pore_salt", p.eps * p.c_in * c[k].sum() * self.vol)):
            h[key].append(v)

    def half_cycle(self, y, sign, dt_max=120.0, dV=0.012, tol=1e-7, backward_tol=1e-8):
        """Charge (``sign`` = 1) or discharge (-1) at constant current until the cut-off voltage."""
        keys = ("t", "V", "parts", "c_out", "i_m", "net_salt", "pore_salt")
        h = {k: [] for k in keys}
        t, dt, V_end = 0.0, dt_max / 50, sign * self.V_cut
        self._record(h, t, y, sign)
        while True:
            new = self.step(y, dt, sign, tol, backward_tol)
            if new is None:
                dt /= 3
                if dt < 1e-4:
                    raise RuntimeError(f"no convergence at t = {t:.1f} s")
                continue
            V_old, V = y[-1] * VT, new[-1] * VT
            if sign * (V - V_end) > 2e-5:  # past the limit: secant step back to it
                if dt < 1e-3:
                    raise RuntimeError("the cut-off is passed in the first instant")
                dt *= np.clip((V_end - V_old) / (V - V_old), 0.02, 0.98)
                continue
            y, t = new, t + dt
            self._record(h, t, y, sign)
            if abs(V - V_end) <= 2e-5:
                break
            move = abs(V - V_old)
            dt = min(dt_max, dt * (1.5 if move < dV / 2 else 1.0 if move < dV else 0.7))
        return y, {k: np.array(v) for k, v in h.items()}

    def cycle(self, **options):
        """First charge and discharge; returns `measures` of the discharge with the histories attached."""
        y, charge = self.half_cycle(self.initial(), 1, **options)
        y, discharge = self.half_cycle(y, -1, **options)
        return {**measures(self, discharge), "charge": charge, "discharge": discharge, "state": y}


def _mean(t, v, end_values=False):
    """Time mean by the trapezoid; the first step, which holds the jump at the switch, uses its end value."""
    dt = np.diff(t)
    mid = v[1:].copy() if end_values else 0.5 * (v[1:] + v[:-1])
    mid[0] = v[1]
    return np.tensordot(dt, mid, axes=1) / t[-1]


def measures(cell, h, end_values=False, skip=()):
    """Energy, its parts (kWh/m3), removal, utilisation, gathering of the current and salt balance of a discharge.

    ``end_values`` sums the voltage at the end of each step instead of the trapezoid; ``skip`` names parts of the
    split to leave out. Both are defects for the break table.
    """
    p, t, dt = cell.case, h["t"], np.diff(h["t"])
    parts = -_mean(t, h["parts"], end_values) * p.energy_per_volt
    V_mean = _mean(t, h["V"], end_values)
    keep = np.array([name not in skip for name in PARTS])
    at = h["i_m"].max(axis=1) / h["i_m"].mean(axis=1)
    charge = p.i * p.L * t[-1] / F  # mol of electrons per m depth
    stream = dt @ h["net_salt"][1:]
    pore = h["pore_salt"][-1] - h["pore_salt"][0]
    return {
        "E": -V_mean * p.energy_per_volt, "V_mean": V_mean, "t_h": t[-1] / 3600,
        "removal": 1 - dt @ h["c_out"][1:] / t[-1],
        "util": t[-1] * p.i / (areal_capacity(cell.m, p) * 3.6e4),
        **{name: float(v) for name, v in zip(PARTS, parts)},
        "closing": float(abs(-V_mean - parts[keep].sum() / p.energy_per_volt)),
        "gather": float(dt @ at[1:] / t[-1]),
        "salt_gap": float(abs((stream - pore) / charge - 1)), "steps": dt.size}


# ---------------------------------------------------------------- comparisons used by the page


def removal_points(fig5, fig7, fig8):
    """Drawn removals of Figs. 5b, 7c and 8c with tau, step length and recovery of the same run.

    The step length follows from the drawn utilisation and the charge between the start states.
    Returns ``(figure, removal, tau, t_step, recovery)`` rows, removal as a fraction.
    """
    rows = []

    def add(figure, table, keys, removal, utilisation, material, case, recovery):
        s = table[table["quantity"] == removal]
        u = table[table["quantity"] == utilisation]
        for r in s.merge(u, on=keys, suffixes=("", "_util")).itertuples():
            c, rec = case(r), recovery(r)
            t = r.value_util / 100 * areal_capacity(material(r), c) * 3.6e4 / c.i
            rows.append((figure, r.value / 100, c.tau, t, rec))

    by_name = {"NMO": NMO, "NTP": NTP}
    add("5b", fig5, ["cell", "i_A_m2"], "s", "util", lambda r: by_name[r.cell], lambda r: Case(i=r.i_A_m2), lambda r: 0.5)

    def case_7(r):
        w = float(r.thickness.replace("mm", "")) * 1e-3
        return Case(w=w, c_in=1e3 * r.c_in_mol_L, i=51.0 * (w / 1e-3) * (r.c_in_mol_L / 0.7))

    add("7c", fig7, ["thickness", "c_in_mol_L"], "removal", "utilisation", lambda r: NMO, case_7, lambda r: 0.5)

    def case_8(r):
        c = float(r.influent.replace("mM", ""))
        return Case(c_in=c, i=51.0 * c / 700.0)

    add("8c", fig8, ["influent", "recovery_percent"], "removal", "utilisation", lambda r: NMO, case_8,
        lambda r: r.recovery_percent / 100)
    return rows


def removal_misfit(rows, **options):
    """Largest gap (percentage points) between `removal_formula` and the drawn removals."""
    return max(abs(removal_formula(tau, t, r, **options) - s) * 100 for _, s, tau, t, r in rows)


def closed_form_rows(points):
    """The page's value of every closed-form row of ``data/check_values.csv``; ``points``: drawn removals."""
    c = Case()
    D = D_0 * c.eps**1.5
    drawn = {(f, round(r, 3)): (tau, t, r) for f, s, tau, t, r in points if f == "8c" and s < 0.64}
    out = {
        "superficial_velocity_m_s": c.u_s, "pore_velocity_m_s": pore_velocity(c), "residence_time_s": c.tau,
        "energy_per_volt_kWh_m3": c.energy_per_volt,
        "removal_if_printed_velocity_is_eps_times_us": c.i * c.L / (c.w * F * 56e-6 / c.eps) / c.c_in,
        "minimum_68_kWh_m3": minimum_energy(0.68), "minimum_63_kWh_m3": minimum_energy(0.63),
        "minimum_68_recovery80": minimum_energy(0.68, 0.8), "printed_074_over_minimum_63": 0.74 / minimum_energy(0.63),
        "membrane_potential_outlet_V": membrane_potential(0.68), "membrane_potential_mean_V": membrane_potential_mean(0.68),
        "flat_potential_ratio": front_ratio(0.0), "front_ratio_dU_20mV": front_ratio(0.02),
        "conductivity_L0": L_0, "conductivity_b": B_K, "kappa0_224": kappa_0(224.0)[0], "kappa0_1176": kappa_0(1176.0)[0],
        "exchange_current_ratio_NMO_NTP": NMO.exchange / NTP.exchange,
        "areal_capacity_NMO_mAh_cm2": areal_capacity(NMO), "areal_capacity_NTP_mAh_cm2": areal_capacity(NTP),
        # stationary closed cell at 5e-3 C (102 A/m2 is 1 C): t+ x^2/(2 D) i/(w F) between collector and membrane, p. A533
        "closed_cell_profile_span_mol_m3": T_PLUS * c.w**2 / (2 * D) * 102 * 5e-3 / (c.w * F),
    }
    for percent in (50, 80, 90):
        out[f"removal_NMO_{percent}"] = removal_formula(*drawn[("8c", percent / 100)])
    return out


def observed_order(a, b, c):
    """Observed order from three values on grids refined by a factor of two."""
    return float(np.log2(abs(a - b) / abs(b - c)))


def gap_left(E_NMO, E_NTP, E_NMO_fast, E_NTP_fast):
    """Share of the energy difference between the two cells that stays with the faster reaction."""
    return (E_NTP_fast - E_NMO_fast) / (E_NTP - E_NMO)


def returned(base, fast):
    """Rise of ohmic, membrane and concentration losses over the reaction loss that a faster reaction removes."""
    other = ("ohmic", "membrane", "concentration")
    return sum(fast[k] - base[k] for k in other) / (base["reaction"] - fast["reaction"])


def saved(base, fast):
    """Energy saved by a faster reaction over the reaction loss of the base run."""
    return (base["E"] - fast["E"]) / base["reaction"]
