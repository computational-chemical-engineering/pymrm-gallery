"""Bernardi and Verbrugge (1992): the solid-polymer-electrolyte fuel cell with a saturated membrane.

``FuelCell`` solves the printed equations (Fig. 2 and Eqs. 1 to 23 of J. Electrochem. Soc. 139(9),
2477-2491) on one grid through anode catalyst layer, membrane and cathode catalyst layer, with pymrm
operators. ``closed_form`` is the explicit water velocity: Eq. A-11 when the layers have no thickness, and
the page's own extension when they have. ``explicit`` closes that extension with two moments of the gas
balances, so that no kinetic constant is left.

Units: cm, s, A, V, mol, atm. ``J`` is the magnitude of the current density, A/cm2; the paper's I is -J.
Velocities are superficial (cm/s) and positive from anode to cathode.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.sparse import csc_array, lil_array
from pymrm import (BlockLayout, compute_boundary_values, construct_coefficient_matrix, construct_div,
                   construct_grad, interp_cntr_to_stagg, newton)
from pymrm.checks import check_jacobian, find_roots, observed_orders

F = 96487.0          # C/equivalent, list of symbols, p. 2490
R = 8.3143           # J/(mol K), list of symbols, p. 2490
ATM = 1.01325e6      # dyn/cm2 per atm


@dataclass(frozen=True)
class Params:
    """Base case of Tables I to III (pp. 2481-2483). ``T`` is CHOSEN for the printed 80 C."""

    l_m: float = 0.023          # cm, wet membrane, Table I
    l_d: float = 0.026          # cm, each gas diffuser, Table I
    l_a: float = 1.0e-3         # cm, anode catalyst layer, Table I
    l_c: float = 1.0e-3         # cm, cathode catalyst layer, Table I
    T: float = 353.0            # K
    zeta: float = 3.0           # O2 stoichiometric flow, Table I
    n2_o2: float = 0.79 / 0.21  # inlet nitrogen-oxygen mole ratio, Table I
    p_plus: float = 5.0         # atm, air side, Table I
    p_minus: float = 3.0        # atm, fuel side, Table I
    U: float = 1.194            # V, open-circuit potential, Table I
    kappa: float = 0.17         # S/cm, Table II
    c_f: float = 1.2e-3         # mol/cm3, fixed charge, Table II
    D_O: float = 1.22e-6        # cm2/s, dissolved O2, Table II
    D_H: float = 2.59e-6        # cm2/s, dissolved H2, Table II
    K_O: float = 2.0e5          # atm cm3/mol, Henry, Table II
    K_H: float = 4.5e4          # atm cm3/mol, Henry, Table II
    k_phi: float = 7.18e-16     # cm2, electrokinetic permeability, Table II
    k_p: float = 1.8e-14        # cm2, hydraulic permeability, Table II, FITTED by the authors (p. 2482)
    mu: float = 3.56e-3         # g/(cm s), Table II prints 3.56e-4 kg/(m s)
    rho: float = 0.054          # mol/cm3, pore water, Table II
    p_w: float = 0.467          # atm, saturated vapour, Table II
    eps_w: float = 0.28         # water porosity of the membrane, Table II
    sigma: float = 0.53         # S/cm, electronic, layers and diffusers, Table III
    pD_ON: float = 0.279        # atm cm2/s, O2-N2, Table III
    pD_wN: float = 0.387        # atm cm2/s, water-N2, Table III
    pD_wO: float = 0.370        # atm cm2/s, water-O2, Table III
    eps_g: float = 0.4          # gas porosity of the diffusers, Table III
    eps_m: float = 0.4          # membrane fraction of the catalyst layers, Table III
    k_d: float = 4.73e-15       # cm2, hydraulic permeability of the diffusers, Table III
    ai0_c: float = 1.0e-5       # A/cm3, cathode a i0ref, Table III, FITTED by the authors (p. 2483)
    ai0_a: float = 1.4e5        # A/cm3, anode a i0ref, Table III
    alpha_c: float = 2.0        # both cathode transfer coefficients, Table III
    alpha_a: float = 0.5        # both anode transfer coefficients, Table III
    c_O_ref: float = 3.39e-6    # mol/cm3, Table III
    c_H_ref: float = 5.64e-5    # mol/cm3, Table III
    gamma_O: float = 0.5        # Table III
    gamma_H: float = 0.25       # Table III
    d_reg: float = 1e-4         # CHOSEN: c^gamma is replaced by c (c^2 + d^2)^((gamma-1)/2)

    @property
    def a(self):
        """Electro-osmotic mobility k_phi c_f F/mu, cm2/(V s)."""
        return self.k_phi * self.c_f * F / self.mu * 1e7

    @property
    def b(self):
        """Hydraulic mobility k_P/mu, cm2/(s atm)."""
        return self.k_p / self.mu * ATM

    @property
    def beta(self):
        """F^2 c_f^2 k_phi/(kappa mu): streaming potential against conduction."""
        return self.a * F * self.c_f / self.kappa

    @property
    def h(self):
        """Resistance of one diffuser to liquid water, atm per cm/s."""
        return self.mu * self.l_d / self.k_d / ATM

    @property
    def vapour_a(self):
        """Water vapour carried to the anode layer, mol per mol of electrons (Eq. 7)."""
        x = self.p_w / self.p_minus
        return 0.5 * x / (1 - x)

    @property
    def c_H_sat(self):
        """Dissolved hydrogen at the anode diffuser (Eq. 12), mol/cm3."""
        return (self.p_minus - self.p_w) / self.K_H


BASE = Params()
HALF_UNITS = dict(l_m=5e-4, l_d=5e-4, l_a=5e-5, l_c=5e-5, kappa=5e-3, c_f=5e-5, k_phi=5e-19, k_p=5e-16,
                  mu=5e-6, rho=5e-4, p_w=5e-4, eps_w=5e-3, eps_m=5e-2, k_d=5e-18)  # half the last printed digit


# --------------------------------------------------------------------------- cathode gas diffuser
def henry_oxygen(T):
    """Henry constant of oxygen in the membrane, Eq. 30 (p. 2482), atm cm3/mol; ``T`` in K."""
    return float(np.exp(-666 / T + 14.1))


def open_circuit(T, p_H2, p_O2):
    """Thermodynamic open-circuit potential, Eq. 27 (p. 2481), V; dry inlet partial pressures in atm."""
    return float(1.23 - 0.9e-3 * (T - 298) + 2.3 * R * T / (4 * F) * np.log10(p_H2 ** 2 * p_O2))


def nafion_95(K_O=None, **changes):
    """The 95 C Nafion 117 cell of Table II and Fig. 12: pure oxygen at 5 atm, hydrogen at 4 atm.

    ``K_O`` defaults to Eq. 30, which the table contradicts at 95 C (it prints 8.1e6). ``T`` = 368 K is CHOSEN
    for the printed 95 C; the inputs that Tables I and III give for the base case only are kept."""
    T, p_w, p_minus = 368.0, 0.784, 4.0
    values = dict(T=T, p_w=p_w, p_minus=p_minus, n2_o2=0.0, U=open_circuit(T, p_minus - p_w, BASE.p_plus - p_w),
                  kappa=0.21, D_O=1.69e-6, D_H=3.48e-6, mu=2.99e-3, K_O=henry_oxygen(T) if K_O is None else K_O)
    return replace(BASE, **{**values, **changes})


class CathodeGas:
    """Nitrogen, oxygen and vapour in the cathode diffuser: Eqs. 5, 6, 20 to 23 and Fig. 2, integrated.

    With ``A = 1 - x_w`` and ``B = 1/r_w - 1`` the vapour flux toward the layer is
    ``(J/4F) x_w/(A + B x)`` (Eq. 5) and the nitrogen equation integrates to ``nu s = G(x) - G(x_L)``.
    """

    _s, _w = np.polynomial.legendre.leggauss(16)

    def __init__(self, P=BASE):
        self.P = P
        self.x_w = P.p_w / P.p_plus                                       # Eq. 21
        z = P.zeta / (P.zeta - 1) * P.n2_o2
        self.A = 1 - self.x_w
        self.x_L = self.A * z / (1 + z)                                   # Eq. 23, at the chamber
        self.B = P.pD_wO / P.pD_wN - 1                                    # 1/r_w - 1, Eq. 6
        self.r_n = P.pD_wN / P.pD_ON                                      # Eq. 6

    def G(self, x):
        """Integral of dx/(x (r_N2 + x_w/(A + B x)))."""
        d0 = self.r_n * self.A + self.x_w
        return (self.A / d0) * np.log(x) + self.x_w / (self.r_n * d0) * np.log(d0 + self.r_n * self.B * x)

    def nu_per_J(self):
        """Dimensionless oxygen flux per A/cm2: R T l_d/(4 F p D_wN eps_g^1.5) (Eq. 31)."""
        P = self.P
        return R * P.T * P.l_d / (4 * F * P.pD_wN * P.eps_g ** 1.5 * ATM * 1e-7)

    def nu_lim(self):
        """Dimensionless oxygen flux at which no oxygen is left at the layer."""
        return self.G(self.A) - self.G(self.x_L)

    def vapour(self, x):
        """Vapour flux toward the layer, mol per mol of electrons (Eq. 5)."""
        return 0.25 * self.x_w / (self.A + self.B * x)

    def at(self, J):
        """State at ``J``: x_N2 and oxygen at the layer, vapour flux there and its mean over the diffuser."""
        if self.x_L == 0:                                                 # pure oxygen (n2_o2 = 0): uniform gas
            vap = self.vapour(0.0)
            return dict(x_n=0.0, vap=vap, vap_mean=vap, c_O_sat=self.A * self.P.p_plus / self.P.K_O)
        nu = J * self.nu_per_J()
        if nu >= self.nu_lim():
            raise ValueError(f"J = {J} A/cm2 is above the oxygen limiting current")
        g_l = self.G(self.x_L)
        r = find_roots(lambda x: float(self.G(x) - g_l - nu), self.x_L, self.A, n_scan=4, xtol=1e-15)
        assert len(r["roots"]) == 1, r["message"]
        x_n = r["roots"][0]
        x = self.x_L + (x_n - self.x_L) * (self._s + 1) / 2
        w = self._w / (x * (self.r_n + self.x_w / (self.A + self.B * x)))  # ds is proportional to this
        return dict(x_n=x_n, vap=self.vapour(x_n), vap_mean=float(w @ self.vapour(x) / w.sum()),
                    c_O_sat=(self.A - x_n) * self.P.p_plus / self.P.K_O)   # Eq. 20


# --------------------------------------------------------------------------- closed forms
def closed_form(J, P=BASE, la=0.0, lc=0.0, ta=1.0, tc=1.0, vapour="chamber", anode_vapour=True):
    """Water velocity from the pressure balance over layers, membrane and diffusers.

    ``la = lc = 0`` is Eq. A-11 with the sign of its middle term corrected. ``la`` and ``lc`` are the layers
    as thicknesses of plain membrane (l_c/eps_m for the printed model), ``ta`` and ``tc`` the means of i/J
    in them. ``vapour`` takes the cathode vapour flux at the chamber composition (assumption 2 of
    Appendix A) or from the integrated diffuser (``"diffuser"``). Vectorised in ``J`` and in the parameters
    for ``vapour="chamber"``.
    """
    if vapour == "chamber":
        g = CathodeGas(P)
        n_layer = n_mean = g.vapour(g.x_L)
    else:
        s = CathodeGas(P).at(J)
        n_layer, n_mean = s["vap"], s["vap_mean"]
    e = J / F / P.rho                                                    # electrons as a water volume flux
    n_a = P.vapour_a if anode_vapour else 0.0
    made = 0.5 * e / P.eps_w                                             # water made, as eps v
    length = P.l_m + la + lc
    drive = (P.a * J / P.kappa * (P.l_m + ta * la + tc * lc) - (1 + P.beta) * made * (1 - tc) * lc
             - P.b * (P.p_plus - P.p_minus + P.h * e * (0.5 + n_mean - n_a)))
    q = drive / ((1 + P.beta) * length + 2 * P.b * P.h * P.eps_w)
    vm = P.eps_w * q
    va, vc = vm - n_a * e, vm + (0.5 + n_layer) * e
    return dict(q=q, vm=vm, va=va, vc=vc, p0=P.p_minus - P.h * va, p3=P.p_plus + P.h * (vm + (0.5 + n_mean) * e),
                ratio=vm / e)


def eq_a11(J, P=BASE, middle_sign=-1):
    """Eq. A-11 term by term in the paper's own signs (I = -J); ``middle_sign=+1`` is as printed.

    Returns the three superficial velocities (Eqs. A-7 and A-9)."""
    I = -J
    x_p, x_m = P.p_w / P.p_plus, P.p_w / P.p_minus
    z = P.zeta / (P.zeta - 1) * P.n2_o2
    x_n = (1 - x_p) * z / (1 + z)
    r_w = P.pD_wN / P.pD_wO
    n_p = I / (4 * F) * x_p / (1 - x_p - x_n + x_n / r_w)                # Eq. 5
    n_m = -I / (2 * F) * x_m / (1 - x_m)                                 # Eq. 7
    d = P.mu / P.k_d / ATM * P.l_d / P.l_m
    bracket = (P.p_plus - P.p_minus) / P.l_m + middle_sign * d * (n_p / P.rho + I / (2 * F * P.rho)) - d * n_m / P.rho
    v = (-P.a * I / P.kappa - P.b * bracket) / (1 + P.beta + P.eps_w * P.k_p / P.l_m * 2 * P.l_d / P.k_d)
    vm = P.eps_w * v
    return dict(vm=vm, va=vm - n_m / P.rho, vc=vm - n_p / P.rho - I / (2 * F * P.rho))


EDGES = (("lo", "vc"), ("mem", "vm"), ("hi", "va"))   # cathode side starts to give water; membrane zero; anode side stops


def linear_edges(fun):
    """Currents at which v_d+, v_m and v_d- vanish, for velocities linear in J (exact)."""
    y1, y2 = fun(0.1), fun(0.2)
    return {e: 0.1 - 0.1 * y1[k] / (y2[k] - y1[k]) for e, k in EDGES}


def closed_edges(P=BASE, layer=0.0):
    """Edges of the closed form with each layer counted as ``layer`` cm of membrane (0: Eq. A-11)."""
    return linear_edges(lambda J: closed_form(J, P, layer, layer))


def equivalent(P=BASE):
    """Membrane thickness equivalent to one catalyst layer, l_c/eps_m, cm."""
    return P.l_c / P.eps_m


def explicit(J, P=BASE):
    """The model with its layers and without kinetics: moments of the two gas balances give ta and tc.

    Hypothesis: each gas is used up inside its layer; convection of dissolved gas is dropped."""
    s = CathodeGas(P).at(J)
    ta = 1 - 2 * F * P.eps_m * P.D_H * P.c_H_sat / (J * P.l_a)
    tc = 1 - 4 * F * P.eps_m * P.D_O * s["c_O_sat"] / (J * P.l_c)
    return dict(closed_form(J, P, P.l_a / P.eps_m, P.l_c / P.eps_m, ta, tc, "diffuser"), ta=ta, tc=tc)


def root(fun, lo, hi, n_scan=8, xtol=1e-12):
    """The one root of ``fun`` on [lo, hi]; raises unless exactly one sign change is found."""
    r = find_roots(fun, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or len(r["failed"]):
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {r}")
    return r["roots"][0]


def corner_params(P=BASE, units=None):
    """All 2^n corners of the printed half units, as one Params of arrays."""
    units = HALF_UNITS if units is None else units
    bits = (np.arange(2 ** len(units))[:, None] >> np.arange(len(units))) & 1
    return replace(P, **{k: getattr(P, k) + (2 * bits[:, j] - 1) * u for j, (k, u) in enumerate(units.items())})


# --------------------------------------------------------------------------- the full model
def cell_faces(P, m):
    """Faces of 30 m + 15 m + 40 m cells: exponential stretch in the layers, finest at the diffusers."""
    def stretch(n, s):
        return np.expm1(s * np.linspace(0, 1, n + 1)) / np.expm1(s)
    fa = P.l_a * stretch(30 * m, 4.0)
    s = np.linspace(-1, 1, 15 * m + 1)
    fm = P.l_m * (1 + s + 0.9 * np.sin(np.pi * s) / np.pi) / 2            # clustered at both membrane faces
    fc = P.l_c * (1 - stretch(40 * m, 6.5)[::-1])
    return np.concatenate([fa, P.l_a + fm[1:], P.l_a + P.l_m + fc[1:]])


class FuelCell:
    """The printed 1992 model at a given current density.

    Unknowns, each on its own region: ``psi`` = f (phi + F c_f b p/kappa_t) and the pressure ``p`` on all
    cells, the solid potential f phi_s on each layer (``phi_a``, ``phi_c``), dissolved hydrogen and oxygen
    over their saturation values on anode layer + membrane (``H``) and membrane + cathode layer (``O``).
    With psi the current is i = -eps kappa_t dpsi/dz /f alone, so that i = 0 at the diffusers is a plain
    zero gradient.

    Parameters
    ----------
    P : Params
    m : int
        Grid level, 85 m cells.
    layer_flux_porosity : bool
        False leaves eps_m out of the current and water laws of the layers (a break row).
    wall : {"face", "centre"}
        "centre" imposes the dissolved-gas wall value at the first cell centre (a break row).
    exact_rate_jacobian : bool
        False drops dr/dc from the Jacobian (a break row of the Jacobian check).
    """

    def __init__(self, P=BASE, m=2, layer_flux_porosity=True, wall="face", exact_rate_jacobian=True, tol=1e-7):
        self.P, self.m, self.wall, self.exact_rate_jacobian, self.tol = P, m, wall, exact_rate_jacobian, tol
        self.na, self.nm, self.nc = na, nm, nc = 30 * m, 15 * m, 40 * m
        self.n = n = na + nm + nc
        self.x_f = x_f = cell_faces(P, m)
        self.x_c = 0.5 * (x_f[1:] + x_f[:-1])
        self.dx = np.diff(x_f)
        self.f = F / (R * P.T)
        self.kappa_t = P.kappa * (1 + P.beta)
        self.alp = P.b * P.kappa / self.kappa_t                          # q = -eps a dphi/dz - eps b dp/dz in psi, p
        self.gp = self.f * F * P.c_f * P.b / self.kappa_t                # f phi = psi - gp p
        self.gas = CathodeGas(P)
        self.layout = lay = BlockLayout({"psi": (n, 1), "p": (n, 1), "phi_a": (na, 1), "phi_c": (nc, 1),
                                         "H": (na + nm, 1), "O": (nm + nc, 1)}, axis=None)
        for field in ("psi", "p"):
            lay.subdomain(f"{field}_a", field, np.s_[:na])
            lay.subdomain(f"{field}_c", field, np.s_[na + nm:])
        lay.subdomain("H_a", "H", np.s_[:na])
        lay.subdomain("O_c", "O", np.s_[nm:])
        eps = np.concatenate([np.full(na, P.eps_m), np.ones(nm), np.full(nc, P.eps_m)])
        self._build_flow(eps if layer_flux_porosity else np.ones(n))
        self._build_electrons()
        self._build_gases(eps)
        self._build_sources()

    # -- constant operators, built once
    @staticmethod
    def _face_mean(eps, dx):
        """Harmonic face mean weighted by the half cells (eps jumps at the membrane)."""
        inner = (dx[1:] + dx[:-1]) / (dx[1:] / eps[1:] + dx[:-1] / eps[:-1])
        return np.concatenate([eps[:1], inner, eps[-1:]])

    def _balance(self, x_f):
        """Flux out minus flux in per cell: divergence times cell width."""
        n = len(x_f) - 1
        return construct_coefficient_matrix(np.diff(x_f)) @ construct_div((n, 1), x_f)

    def _build_flow(self, eps):
        P, n, lay = self.P, self.n, self.layout
        self.eps_flux = eps
        e_f = construct_coefficient_matrix(self._face_mean(eps, self.dx))
        no_flux = {"a": 1, "b": 0, "d": 0}                               # i = 0 at both diffusers
        grad_psi, _ = construct_grad((n, 1), self.x_f, self.x_c, bc=(no_flux, no_flux))
        # Darcy in the diffusers (Eqs. 2, 10, 22), n outward:
        # p + h eps_w eps alp dp/dn = p_chamber + h (vapour flux)/rho
        r0, r1 = (P.h * P.eps_w * e * self.alp for e in (eps[0], eps[-1]))
        grad_p, self._gp0, self._gp1 = construct_grad(
            (n, 1), self.x_f, self.x_c, bc=({"a": r0, "b": 1, "d": 1}, {"a": r1, "b": 1, "d": 1}),
            shapes_d=((1, 1), (1, 1)))
        self.i_psi = (-self.kappa_t / self.f) * (e_f @ grad_psi)
        self.q_psi = (-P.a / self.f) * (e_f @ grad_psi)
        self.q_p = -self.alp * (e_f @ grad_p)
        self._q0 = (-self.alp * (e_f @ self._gp0), -self.alp * (e_f @ self._gp1))
        self.water = 1 / (2 * F * P.rho * P.eps_w)                       # d(eps v)/di of the reaction
        div = self._balance(self.x_f)
        self.div_q = div / self.water
        self.lin = (lay.place(div @ self.i_psi, "psi", "psi") + lay.place(self.div_q @ self.q_psi, "p", "psi")
                    + lay.place(self.div_q @ self.q_p, "p", "p"))

    def _build_electrons(self):
        P, lay, na, nc = self.P, self.layout, self.na, self.nc
        s = P.sigma / self.f
        xa, xc = self.x_f[:na + 1], self.x_f[-nc - 1:]
        # sigma dphi_s/dz = i - J: phi_s = 0 at the anode diffuser, 0 at the membrane, -J at the cathode diffuser
        ga, _ = construct_grad((na, 1), xa, bc=({"a": 0, "b": 1, "d": 0}, {"a": 1, "b": 0, "d": 0}))
        gc, _, gc1 = construct_grad((nc, 1), xc, bc=({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": 1}),
                                    shapes_d=(None, (1, 1)))
        self.lin = (self.lin + lay.place(s * (self._balance(xa) @ ga), "phi_a", "phi_a")
                    + lay.place(s * (self._balance(xc) @ gc), "phi_c", "phi_c"))
        self._electron_out = s * (self._balance(xc) @ gc1).toarray().ravel() * (-self.f / P.sigma)

    def _build_gases(self, eps):
        P, na, nm = self.P, self.na, self.nm
        c_chamber = (self.gas.A - self.gas.x_L) * P.p_plus / P.K_O
        self.species = {}
        for name, cells, D, walls, scale in (
                ("H", slice(0, na + nm), P.D_H, (1.0, 0.0), 2 * F * P.c_H_sat),       # Eqs. 12, 18
                ("O", slice(na, None), P.D_O, (0.0, 1.0), 4 * F * c_chamber)):        # c_O2 = 0 at the anode; Eq. 20
            x_f = self.x_f[cells.start:] if cells.stop is None else self.x_f[:cells.stop + 1]
            x_c, n = self.x_c[cells], len(x_f) - 1
            bc = tuple({"a": 0, "b": 1, "d": w} for w in walls)
            grad, grad_b = construct_grad((n, 1), x_f, x_c, bc=bc)
            if self.wall == "centre":
                grad, grad_b = self._wall_at_centre(grad, grad_b, x_f, x_c, bc, 0 if name == "H" else n)
            e_f = construct_coefficient_matrix(-D * self._face_mean(eps[cells], np.diff(x_f)))
            # linear face values of the convected concentration, the wall value at the two ends
            face = interp_cntr_to_stagg(np.eye(n), x_f, x_c, axis=0)
            face[0] = face[-1] = 0.0
            end = np.zeros(n + 1)
            end[0], end[-1] = walls
            self.species[name] = dict(
                faces=slice(cells.start, None if cells.stop is None else cells.stop + 1), scale=scale,
                div=scale * self._balance(x_f), dif=e_f @ grad, dif_b=(e_f @ grad_b).toarray().ravel(),
                face=csc_array(face), end=end)
            s = self.species[name]
            self.lin = self.lin + self.layout.place(s["div"] @ s["dif"], name, name)
        self.c_chamber = c_chamber

    @staticmethod
    def _wall_at_centre(grad, grad_b, x_f, x_c, bc, face):
        """Break row: the wall gradient taken as if the first cell centre sat on the wall."""
        x = x_c.copy()
        cell = 0 if face == 0 else -1
        x[cell] = x_f[face] + 1e-4 * (x_c[cell] - x_f[face])
        g2, b2 = construct_grad((len(x_c), 1), x_f, x, bc=bc)
        out, out_b = lil_array(grad), lil_array(grad_b)
        out[[face], :], out_b[[face], :] = lil_array(g2)[[face], :], lil_array(b2)[[face], :]
        return csc_array(out), csc_array(out_b)

    def _build_sources(self):
        """Where the reaction current of each layer enters the balances (one column per cell)."""
        lay = self.layout
        ones = {k: construct_coefficient_matrix(np.ones(k_n)) for k, k_n in (("a", self.na), ("c", self.nc))}
        self.src_a = (lay.place(-ones["a"], "psi_a", None) + lay.place(-ones["a"], "phi_a", None)
                      + lay.place(ones["a"], "H_a", None))
        self.src_c = (lay.place(-ones["c"], "psi_c", None) + lay.place(ones["c"], "p_c", None)
                      + lay.place(-ones["c"], "phi_c", None))
        self.src_o = lay.place(-ones["c"], "O_c", None)

    # -- residual and exact Jacobian
    def _rate(self, u, side, k0, gamma, alpha, order_field):
        """Reaction current per cell, A/cm2, and its derivative with respect to the full state."""
        lay, P = self.layout, self.P
        psi, p = lay.view(u, f"psi_{side}").ravel(), lay.view(u, f"p_{side}").ravel()
        phi_s, c = lay.view(u, f"phi_{side}").ravel(), lay.view(u, order_field).ravel()
        eta = phi_s - psi + self.gp * p                                  # f (phi_s - phi)
        w = k0 * (self.dx[:self.na] if side == "a" else self.dx[-self.nc:])
        s2 = c * c + P.d_reg ** 2
        g = c * s2 ** ((gamma - 1) / 2)                                  # c^gamma, smooth and odd at zero
        dg = s2 ** ((gamma - 1) / 2) * (1 + (gamma - 1) * c * c / s2)
        r = 2 * w * g * np.sinh(alpha * eta)
        dr = 2 * w * g * alpha * np.cosh(alpha * eta)
        drc = 2 * w * dg * np.sinh(alpha * eta) * (1.0 if self.exact_rate_jacobian else 0.0)
        jac = sum(lay.place(construct_coefficient_matrix(v), None, name) for v, name in (
            (-dr, f"psi_{side}"), (self.gp * dr, f"p_{side}"), (dr, f"phi_{side}"), (drc, order_field)))
        return r, jac

    def _system(self, J):
        """Current-dependent vectors, then the function newton solves."""
        P, lay, gas = self.P, self.layout, self.gas.at(J)
        e = J / F / P.rho
        q0 = (self._q0[0].toarray().ravel() * (P.p_minus + P.h * P.vapour_a * e)
              + self._q0[1].toarray().ravel() * (P.p_plus + P.h * gas["vap_mean"] * e))
        const = np.zeros(lay.size)
        lay.add(const, "p", self.div_q @ q0)
        lay.add(const, "phi_c", self._electron_out * J)
        ka = P.ai0_a * (P.c_H_sat / P.c_H_ref) ** P.gamma_H
        kc = P.ai0_c * (gas["c_O_sat"] / P.c_O_ref) ** P.gamma_O
        src_c = self.src_c + (self.c_chamber / gas["c_O_sat"]) * self.src_o

        def fun(u):
            ra, dra = self._rate(u, "a", ka, P.gamma_H, P.alpha_a, "H_a")
            rc, drc = self._rate(u, "c", kc, P.gamma_O, P.alpha_c, "O_c")
            res = self.lin @ u + const + self.src_a @ ra + src_c @ rc
            jac = self.lin + self.src_a @ dra + src_c @ drc
            q = self.q_psi @ lay.view(u, "psi").ravel() + self.q_p @ lay.view(u, "p").ravel() + q0
            for name, s in self.species.items():
                c_f = s["face"] @ lay.view(u, name).ravel() + s["end"]
                lay.add(res, name, s["div"] @ (q[s["faces"]] * c_f + s["dif_b"]))
                conv = s["div"] @ construct_coefficient_matrix(q[s["faces"]]) @ s["face"]
                by_q = s["div"] @ construct_coefficient_matrix(c_f)
                jac = (jac + lay.place(conv, name, name) + lay.place(by_q @ self.q_psi[s["faces"], :], name, "psi")
                       + lay.place(by_q @ self.q_p[s["faces"], :], name, "p"))
            return res, jac
        return fun, gas, q0

    def guess(self, J):
        """Start from the closed forms: linear pressure and potential, dead-zone gas profiles."""
        P, lay, gas = self.P, self.layout, self.gas.at(J)
        q = closed_form(J, P, P.l_a / P.eps_m, P.l_c / P.eps_m)["q"]
        eps = np.concatenate([np.full(self.na, P.eps_m), np.ones(self.nm), np.full(self.nc, P.eps_m)])
        z = np.cumsum(np.diff(self.x_c, prepend=self.x_c[0]) / eps)      # membrane-equivalent distance
        field = (J - F * P.c_f * q) / P.kappa
        p = P.p_minus - P.h * (P.eps_w * q - P.vapour_a * J / F / P.rho) + z * (P.a * field - q) / P.b
        phi = -self.f * field * z
        da = min(16 / 3 * F * P.eps_m * P.D_H * P.c_H_sat / J, P.l_a)     # depth of the hydrogen zone
        dc = min(16 * F * P.eps_m * P.D_O * gas["c_O_sat"] / J, P.l_c)    # depth of the oxygen zone
        eta_a = J / (P.ai0_a * da * P.alpha_a)
        eta_c = -np.log(3 * J / (dc * P.ai0_c)) / P.alpha_c
        u = np.zeros(lay.size)
        lay.put(u, "p", p)
        lay.put(u, "psi", phi - eta_a + self.gp * p)
        lay.put(u, "phi_c", np.full(self.nc, phi[-1] - eta_a + eta_c))
        lay.put(u, "H_a", (1 - np.clip(self.x_c[:self.na] / da, 0, 1)) ** (8 / 3))
        lay.put(u, "O_c", (1 - np.clip((self.x_f[-1] - self.x_c[-self.nc:]) / dc, 0, 1)) ** 4)
        return u

    def solve(self, J, start_shift=0.0):
        """Solve at ``J`` A/cm2; raises unless newton reports success. One start, no continuation.

        ``start_shift`` multiplies the start by ``1 + start_shift``: a second path to the same state."""
        P, lay = self.P, self.layout
        fun, gas, q0 = self._system(J)
        sol = newton(fun, (1 + start_shift) * self.guess(J), tol=self.tol, damping="monotone", stagnation=True)
        if not sol.success:
            raise RuntimeError(f"newton failed at J = {J}, m = {self.m}: {sol.message}")
        u, na, nc = sol.x, self.na, self.nc
        psi, p = lay.view(u, "psi").ravel(), lay.view(u, "p").ravel()
        i = self.i_psi @ psi
        q = self.q_psi @ psi + self.q_p @ p + q0
        e = J / F / P.rho
        vm = P.eps_w * q[na + self.nm // 2]
        va, vc = P.eps_w * q[0] - P.vapour_a * e, P.eps_w * q[-1] + gas["vap"] * e
        mean = lambda y, dx: float((0.5 * (y[1:] + y[:-1])) @ dx / dx.sum())  # noqa: E731
        ta, tc = mean(i[:na + 1], self.dx[:na]) / J, mean(i[-nc - 1:], self.dx[-nc:]) / J
        # solid potential at the outer cathode face, under the boundary condition of the operator
        bc = ({"a": 1, "b": 0, "d": 0}, {"a": 1, "b": 0, "d": -self.f * J / P.sigma})
        phi_out = float(compute_boundary_values(lay.view(u, "phi_c"), self.x_f[-nc - 1:], bc=bc)[2].ravel()[0]) / self.f
        p0, p3 = P.p_minus - P.h * va, P.p_plus + P.h * (P.eps_w * q[-1] + gas["vap_mean"] * e)
        w = self.eps_flux / self.dx                                      # interface pressures: eps dp/dz is continuous
        p_if = lambda k: (w[k - 1] * p[k - 1] + w[k] * p[k]) / (w[k - 1] + w[k])  # noqa: E731
        drop = lambda length, t, qm, eps: (J * t - F * P.c_f * qm) * length / (eps * P.kappa)  # noqa: E731
        va_, vm_ = drop(P.l_a, ta, q[0], P.eps_m), drop(P.l_m, 1.0, q[na], 1.0)
        vc_ = drop(P.l_c, tc, mean(q[-nc - 1:], self.dx[-nc:]), P.eps_m)
        v_el = 2 * J * P.l_d / P.sigma
        V = P.U + phi_out - v_el                                         # Eqs. 63 and 64 of the 1991 paper, extended
        no_flux = {"a": 1, "b": 0, "d": 0}
        psi0 = float(compute_boundary_values(lay.view(u, "psi"), self.x_f, bc=(no_flux, no_flux))[0].ravel()[0])
        eta_a = -(psi0 - self.gp * p0) / self.f                          # phi_s = 0 at the outer anode face
        flux = {}
        for name, sp in self.species.items():                            # dissolved gas, in units of J
            c_f = sp["face"] @ lay.view(u, name).ravel() + sp["end"]
            flux[name] = sp["scale"] / J * (q[sp["faces"]] * c_f + sp["dif"] @ lay.view(u, name).ravel() + sp["dif_b"])
        flux["O"] = flux["O"] * gas["c_O_sat"] / self.c_chamber
        return dict(J=J, V=V, vm=vm, va=va, vc=vc, ta=ta, tc=tc, p0=p0, p3=p3, dp_a=p_if(na) - p0,
                    dp_c=p3 - p_if(self.n - nc), eta_a=eta_a, eta_c=V - P.U + eta_a + va_ + vm_ + vc_ + v_el,
                    V_a=va_, V_m=vm_, V_c=vc_, V_el=v_el, ratio=vm / e, share=1 + va / (0.5 * e), nit=sol.nit,
                    i=i, q=q, p=p, u=u, H=lay.view(u, "H").ravel(), O=lay.view(u, "O").ravel(),
                    flux_H=flux["H"], flux_O=flux["O"], gas=gas)


@lru_cache(maxsize=None)
def cell(P=BASE, m=2, **options):
    """FuelCell with its operators, built once per parameter set and grid within one run."""
    return FuelCell(P, m, **options)


SOLVES = []          # (J, m, Newton iterations) of every solve of this run


@lru_cache(maxsize=None)
def full(J, P=BASE, m=2, **options):
    """The printed model at ``J`` (cached within one run)."""
    s = cell(P, m, **options).solve(float(J))
    SOLVES.append((float(J), m, s["nit"]))
    return s


def richardson(name, J, P=BASE, **options):
    """Second-order extrapolation of one result from grid levels 2 and 4."""
    x2, x4 = (full(J, P, m, **options)[name] for m in (2, 4))
    return x4 + (x4 - x2) / 3


def full_edges(P=BASE, lo=0.10, hi=0.60, **options):
    """Edges of the full model by find_roots on [lo, hi], five scan points shared by the three."""
    return {e: root(lambda J, k=k: full(J, P, **options)[k] * 1e5, lo, hi, n_scan=5, xtol=1e-9) for e, k in EDGES}


# --------------------------------------------------------------------------- studies: one function per claim group
# Each returns {claim name: value}; a break row calls the same function with the defect as an argument.
J_PLAN = (0.05, 0.105, 0.2, 0.4, 0.6, 0.8, 1.0)
J_ORDER = (0.105, 0.4, 0.6, 1.0)
REGION = {"anode": "va", "membrane": "vm", "cathode": "vc"}


def printed_numbers(P=BASE):
    """C1: the three printed numbers of Eq. A-11 and Appendix B, and whether they round to the print."""
    v = {"c1_factor": 1 / (1 + P.beta),
         "c1_ratio": closed_form(1.0, replace(P, p_plus=P.p_minus))["ratio"], "c1_vapour": P.vapour_a}
    printed = {"c1_factor": (0.86, 0.005), "c1_ratio": (0.4, 0.05), "c1_vapour": (0.09, 0.005)}
    off = [abs(v[k] - x) / half for k, (x, half) in printed.items()]
    return dict(v, c1_count=sum(o < 1 for o in off), c1_margin=min(abs(1 - o) for o in off))


READING_FIG9 = 0.03          # 1e-5 cm/s, reading error of a level of Fig. 9 (sidecar)


def fig9_score(velocity, fig9, tag="c2"):
    """Root mean square, largest gap and count within the reading error, nine levels of Fig. 9, 1e-5 cm/s (DIGITISED)."""
    e = np.array([1e5 * velocity(r.J_A_cm2)[REGION[r.region]] - r.vs_1e5_cm_s for r in fig9.itertuples()])
    return {f"{tag}_rms": float(np.sqrt(np.mean(e ** 2))), f"{tag}_max": float(np.abs(e).max()),
            f"{tag}_within": int((np.abs(e) < READING_FIG9).sum()),
            f"{tag}_within_margin": float(np.min(np.abs(np.abs(e) / READING_FIG9 - 1)))}


def fig9_layer_fit(fig9, P=BASE):
    """Equivalent layer thickness (um of membrane per layer, all current at the outer face) that fits Fig. 9 best.

    Root of the derivative of the mean square gap of ``closed_form(J, P, t, t)`` on [-5, 30] um; also its rms at the
    page's l_c/eps_m."""
    def msq(t):
        return fig9_score(lambda J: closed_form(J, P, t, t), fig9)["c2_rms"] ** 2
    h = 1e-8
    t_best = root(lambda t: (msq(t + h) - msq(t - h)) / (2 * h), -5e-4, 3e-3, n_scan=12, xtol=1e-12)
    return {"c2_best_layer": 1e4 * t_best, "c2_layer_rms": float(np.sqrt(msq(equivalent(P))))}


def a11_identity(middle_sign=-1):
    """Eq. A-11 term by term against ``closed_form`` without layers: largest relative gap of v_m (identity)."""
    return {"a11_identity": max(abs(eq_a11(J, middle_sign=middle_sign)["vm"] / closed_form(J)["vm"] - 1) for J in J_PLAN)}


def readings(fig9, P=BASE):
    """rms on Fig. 9 of the four readings that compete with the corrected Eq. A-11, 1e-5 cm/s."""
    t = equivalent(P)
    routes = {"full": lambda J: full(J, P), "no_eps": lambda J: closed_form(J, P, P.l_a, P.l_c),
              "inner": lambda J: closed_form(J, P, t, t, 0.0, 0.0), "printed": lambda J: eq_a11(J, P, +1)}
    return {f"read_{k}": fig9_score(f, fig9)["c2_rms"] for k, f in routes.items()}


def route_gap(P=BASE, currents=J_PLAN, **options):
    """C3: finite volumes against the closed form with layers and gas moments."""
    g = [full(J, P, **options)["vm"] / explicit(J, P)["vm"] - 1 for J in currents]
    return {"c3_gap": max(map(abs, g)), "c3_gaps": g}


def grid_study(reference, P=BASE, repeat_d=1e-4, **options):
    """C4, C5: order of V from grid levels 1, 2, 4 and its Richardson limit against the collocation rows.

    ``repeat`` is the same finest solve from a perturbed start: its change is the round-off and stopping
    noise under the smallest grid difference."""
    order, gap, table, share = [], [], [], []
    for J in J_ORDER:
        r = observed_orders(lambda m, J=J: full(J, P, m, **options)["V"], (1, 2, 4))
        v = np.asarray(r["values"], float).ravel()
        limit = v[2] + (v[2] - v[1]) / 3
        o = float(np.ravel(r["orders"])[0])
        exact = np.abs(v - reference[J])                                 # the order against the reference value
        order.append(o)
        gap.append(limit - reference[J])
        table.append((J, *v, o, np.log2(exact[1] / exact[2]), limit - reference[J]))
        again = cell(replace(P, d_reg=repeat_d), 4, **options).solve(J, start_shift=1e-3)["V"]
        share.append(abs(again - v[2]) / abs(v[2] - v[1]))
    return {"c4_order_min": min(order), "c4_order_max": max(order), "c4_noise_share": max(share),
            "c5_gap": max(map(abs, gap)), "table": table}


def edge_shifts(P=BASE, P_a11=None, **options):
    """C6, C11: edges of the full model against Eq. A-11 and against the thicker membrane."""
    e, c = full_edges(P, **options), closed_edges(P if P_a11 is None else P_a11)
    out = {f"c6_shift_{k}": e[k] / c[k] - 1 for k in e}
    out.update({f"edge_full_{k}": 1e3 * e[k] for k in e})
    return out


def thick_membrane(edges, P=BASE, layers=2):
    """C11: Eq. A-11 with l_m + layers l_c/eps_m for l_m, against the edges of the full model."""
    c = closed_edges(replace(P, l_m=P.l_m + layers * equivalent(P)))
    g = {k: c[k] / edges[k] - 1 for k in edges}
    return dict({f"c11_dev_{k}": v for k, v in g.items()}, c11_worst=max(map(abs, g.values())))


def corners(P=BASE, layer_porosity=True, leave_out=(), extra=None):
    """C7: edges at all corners of the printed half units (plus ``extra`` units), with and without the layers."""
    q = corner_params(P, {**{k: u for k, u in HALF_UNITS.items() if k not in leave_out}, **(extra or {})})
    a = closed_edges(q)
    b = closed_edges(q, q.l_c / q.eps_m if layer_porosity else q.l_c)
    shift = {k: b[k] / a[k] - 1 for k in a}
    return dict({f"c7_largest_{k}": float(v.max()) for k, v in shift.items()},
                c7_corners=len(a["lo"]), a11=a, layers=b, shift=shift)


def fig9_crossings(fig9):
    """Zero crossings of the three plateaus of Fig. 9, straight lines between its levels (both forms are linear)."""
    v = {(r.J_A_cm2, r.region): r.vs_1e5_cm_s for r in fig9.itertuples()}
    z = lambda reg, a, b: a - v[a, reg] * (b - a) / (v[b, reg] - v[a, reg])  # noqa: E731
    return {"lo": z("cathode", 0.105, 0.4), "mem": z("membrane", 0.4, 0.6), "hi": z("anode", 0.4, 0.6)}


def crossings_against_corners(fig9, P=BASE, layer_porosity=True):
    """C8: which crossings of Fig. 9 lie above every corner of the model with layers, and inside those of A-11."""
    x, c = fig9_crossings(fig9), corners(P, layer_porosity)
    above = {k: x[k] / c["layers"][k].max() - 1 for k in x}
    inside = {k: min(x[k] / c["a11"][k].min() - 1, 1 - x[k] / c["a11"][k].max()) for k in x}
    return {"c8_above": sum(v > 0 for v in above.values()), "c8_above_margin": min(map(abs, above.values())),
            "c8_inside": sum(v > 0 for v in inside.values()), "c8_inside_margin": min(map(abs, inside.values())),
            **{f"fig9_zero_{k}": 1e3 * v for k, v in x.items()}}


def pressure_rounding(fig9, P=BASE):
    """The two chamber pressures, printed as 5 and 3 atm, with half a unit (0.5 atm) added to the corner inputs: the
    smallest shift of each edge; and the pressure difference (p_minus fixed) at which C8 falls to 2 of 3."""
    c = corners(P, extra={"p_plus": 0.5, "p_minus": 0.5})
    x = fig9_crossings(fig9)

    def margin(dp):
        top = corners(replace(P, p_plus=P.p_minus + dp))["layers"]
        return min(x[k] / top[k].max() - 1 for k in x)
    return {**{f"p_largest_{k}": float(v.max()) for k, v in c["shift"].items()}, "p_corners": c["c7_corners"],
            "c8_flip_dp": root(margin, P.p_plus - P.p_minus, 2.5, n_scan=6, xtol=1e-9)}


def layer_pressures(fig8, P=BASE):
    """C9: pressure rise across each catalyst layer, full model and Fig. 8 (DIGITISED), atm."""
    rows = []
    for r in fig8.itertuples():
        s = full(r.J_A_cm2, P)
        rows.append((r.J_A_cm2, r.layer, r.p_atm_right - r.p_atm_left, s["dp_a" if r.layer == "anode" else "dp_c"]))
    d = [m - f for _, _, f, m in rows]
    return {"c9_count": sum(x > 0.05 for x in d), "c9_margin": min(abs(x / 0.05 - 1) for x in d),
            "c9_least": min(d), "rows": rows}


C10_GAP_MAX, C10_EXCESS_MIN = 0.004, 0.008      # V, CHOSEN: a band edge is read to 2 mV, so a band to at most 4 mV


def anode_band(fig4, P=BASE, with_drop=True):
    """C10: the anode band of Fig. 4 (DIGITISED) against eta_a plus the potential drop of the anode layer, V.

    Also the competing reading: the cathode band against -eta_c, the two activation bands together against
    -eta_c + eta_a, and the whole loss against the page's sum without the drops of both layers."""
    rows, deficit, pair, total = [], [], [], []
    for r in fig4.itertuples():
        s = full(r.J_A_cm2, P)
        cathode, anode = P.U - r.V_below_cathode, r.V_below_electrodes - r.V_cell
        rows.append((r.J_A_cm2, anode, s["eta_a"], s["V_a"]))
        deficit.append(-s["eta_c"] - cathode)
        pair.append(abs(cathode + anode + s["eta_c"] - s["eta_a"]))
        total.append(abs((P.U - r.V_cell) - (P.U - s["V"] - s["V_a"] - s["V_c"])))
    gap = [abs(b - e - (v if with_drop else 0.0)) for _, b, e, v in rows]
    return {"c10_gap": max(gap), "c10_excess": min(b - e for _, b, e, _ in rows), "rows": rows,
            "fig4_cathode_deficit": min(deficit), "fig4_pair_gap": max(pair), "fig4_total_gap": max(total)}


def anode_need(P=BASE, J=0.6):
    """C12: water the anode needs, full model minus Eq. A-11, per water molecule made."""
    return {"c12_need": (full(J, P)["va"] - closed_form(J, P)["va"]) / (0.5 * J / F / P.rho)}


KINETICS = (("cathode a i0 x 100", dict(ai0_c=1e-3)), ("cathode a i0 x 0.01", dict(ai0_c=1e-7)),
            ("anode a i0 x 10", dict(ai0_a=1.4e6)), ("anode a i0 x 0.1", dict(ai0_a=1.4e4)),
            ("gamma_O2 = 1", dict(gamma_O=1.0)))


def kinetics_independence(P=BASE, currents=J_PLAN):
    """C13: largest relative change of v_m under five changes of the kinetics."""
    rows = [(J, name, full(J, replace(P, **k))["vm"] / full(J, P)["vm"] - 1) for J in currents for name, k in KINETICS]
    left = [max(full(J, P)["H"][cell(P).na - 1], full(J, P)["O"][cell(P).nm]) for J in currents]
    return {"c13_change": max(abs(r[2]) for r in rows), "c13_left": max(left), "rows": rows}


def tafel_shift(P=BASE, factor=100.0, J=0.6):
    """C14: the voltage gained by ``factor`` in the cathode a i0, minus (RT/2F) ln 100 (identity of the Tafel limit)."""
    dv = full(J, replace(P, ai0_c=factor * P.ai0_c))["V"] - full(J, P)["V"]
    return {"c14_gap": abs(dv - R * P.T / (P.alpha_c * F) * np.log(100.0)), "c14_dV": dv}


def vapour_variation(P=BASE):
    """C15: variation of the cathode vapour flux over the diffuser at the limiting current, and what taking it constant
    does to the three edges of Eq. A-11 (largest relative change)."""
    g = CathodeGas(P)
    chamber = closed_edges(P)
    diffuser = {e: root(lambda J, k=k: closed_form(J, P, vapour="diffuser")[k] * 1e5, 0.05, 0.7, xtol=1e-13) for e, k in EDGES}
    return {"c15_variation": abs(g.vapour(g.A) / g.vapour(g.x_L) - 1),
            "c15_edge": max(abs(diffuser[e] / chamber[e] - 1) for e in chamber)}


def polarisation(fig3, P=BASE):
    """C16: model minus the model line of Fig. 3 (DIGITISED), V."""
    sol = [full(J, P) for J in fig3.J_A_cm2]
    e = np.array([s["V"] for s in sol]) - fig3.V.to_numpy()
    no_layer = e + np.array([s["V_a"] + s["V_c"] for s in sol])
    return {"c16_rms": float(np.sqrt(np.mean(e ** 2))), "c16_negative": int((e < 0).sum()),
            "c16_margin_mV": float(1e3 * np.abs(e).min()), "fig3_rms_no_layer_drop": float(np.sqrt(np.mean(no_layer ** 2))),
            "residual": e}


PERMEABILITIES = tuple((k, x) for k in ("k_p", "k_phi", "k_d") for x in (2.0, 0.5))


def permeability_effect(P=BASE, changes=PERMEABILITIES):
    """C17: voltage at 1 A/cm2 and membrane water velocity at 0.6 A/cm2 under changed permeabilities."""
    rows = []
    for k, x in changes:
        Q = replace(P, **{k: x * getattr(P, k)})
        rows.append((k, x, full(1.0, Q)["V"] - full(1.0, P)["V"], 1e5 * full(0.6, Q)["vm"]))
    v = [r[3] for r in rows]
    return {"c17_dV": max(abs(r[2]) for r in rows), "c17_vm_min": min(v), "c17_vm_max": max(v), "rows": rows}


def printed_window(edges, tag, half=25.0):
    """C18: how many ends of a window (A/cm2) lie within 25 mA/cm2 (CHOSEN) of the printed 150 and 550."""
    d = [abs(1e3 * edges["lo"] - 150), abs(1e3 * edges["hi"] - 550)]
    return {f"c18_{tag}": sum(x < half for x in d), f"c18_{tag}_margin": min(abs(x / half - 1) for x in d), "off": d}


def half_cell_1991(k_phi=1.13e-15, k_p=1.58e-14, allowance=25.0):
    """C19: the ends of the water-leaves-both-sides range of the 1991 half cell from its Tables 2 to 4, mA/cm2.

    ``c19_zero_*`` is the zero membrane flux with 2 atm across the membrane alone (no diffuser); the ends ``c19_lo_*``
    and ``c19_up_*`` include the diffuser.

    Lower end: the cathode diffuser starts to give water; upper end: the membrane flux vanishes. 2 atm across the
    membrane, no anode vapour, both conductivities of the paper. ``c19_both_25`` counts the conductivities
    (of 2) with both ends within ``allowance`` (CHOSEN, as in C18) of the printed approximate 125 and 175."""
    ends, alone = {}, {}
    for kappa in (0.07, 0.17):
        Q = replace(BASE, kappa=kappa, k_phi=k_phi, k_p=k_p, mu=3.565e-3, k_d=3.03e-12)
        e = linear_edges(lambda J: closed_form(J, Q, anode_vapour=False))
        ends[kappa] = (1e3 * e["lo"], 1e3 * e["mem"])
        alone[kappa] = 1e3 * Q.b * 2.0 / Q.l_m * kappa / Q.a          # 2 atm across the membrane alone, no diffuser
    gaps = {k: [abs(x - p) for x, p in zip(v, (125.0, 175.0))] for k, v in ends.items()}
    return {"c19_lo_07": ends[0.07][0], "c19_up_07": ends[0.07][1], "c19_lo_17": ends[0.17][0], "c19_up_17": ends[0.17][1],
            "c19_zero_07": alone[0.07], "c19_zero_17": alone[0.17],
            "c19_diffuser_shift": max(abs(ends[k][1] / alone[k] - 1) for k in ends),
            "c19_both_25": sum(max(g) < allowance for g in gaps.values()),
            "c19_margin": min(abs(g / allowance - 1) for v in gaps.values() for g in v)}


def thickness_for(P=BASE, cost=0.10):
    """R4: membrane-equivalent layer thickness (um) at which each edge of Eq. A-11 is ``cost`` too high."""
    base = closed_edges(P)
    return {f"r4_thickness_{k}": 1e4 * root(lambda t, k=k: closed_edges(P, t)[k] / base[k] - 1 + cost, 1e-6, 0.01,
                                            xtol=1e-14) for k in base}


def thickness_for_full(P=BASE, cost=0.10):
    """R4 in the full model: layer thickness (um of membrane per layer, l_c/eps_m) at which each edge is ``cost`` too high."""
    base, start = closed_edges(P), thickness_for(P, cost)

    def shift(t, k):
        layer = 1e-4 * t * P.eps_m                                       # l_c whose l_c/eps_m is t um
        Q = replace(P, l_a=layer, l_c=layer)
        edge = root(lambda J: full(float(J), Q)[dict(EDGES)[k]] * 1e5, 0.6 * base[k], 1.02 * base[k], n_scan=4, xtol=1e-9)
        return edge / base[k] - 1 + cost
    return {f"r4_full_{k}": root(lambda t, k=k: shift(t, k), 0.8 * start[f"r4_thickness_{k}"], 1.4 * start[f"r4_thickness_{k}"],
                                 n_scan=4, xtol=1e-5) for k in base}


def hand_formula(P=BASE, layer=None, currents=J_PLAN):
    """``closed_form`` with each layer as ``layer`` cm of membrane (default l_c/eps_m) minus the full model: smallest and
    largest difference of the three velocities over ``currents``, 1e-5 cm/s, and the part of v_m at 0.4 A/cm2, %."""
    layer = equivalent(P) if layer is None else layer
    off = [1e5 * (closed_form(J, P, layer, layer)[k] - full(J, P)[k]) for J in currents for k in ("va", "vm", "vc")]
    return {"hand_offset_min": min(off), "hand_offset_max": max(off),
            "hand_vm_percent": 100 * (closed_form(0.4, P, layer, layer)["vm"] / full(0.4, P)["vm"] - 1)}


def nafion_95_potential(K_O=None, J=0.4):
    """Cell potential (V) of the 95 C Nafion 117 cell on oxygen, and the oxygen Henry constant used (default: Eq. 30)."""
    P = nafion_95(K_O)
    return {"n95_K_O": P.K_O, "n95_V": full(J, P)["V"]}


def balances(P=BASE, J=0.4, water_per_electron=0.5, tight=1e-10):
    """Water, charge, hydrogen and oxygen over the cell from the face fluxes: largest relative gap (identities),
    at the page's Newton tolerance and at ``tight``."""
    c = cell(P)
    e = J / F / P.rho

    def gap(s):
        made = (s["vc"] - s["va"]) / e - s["gas"]["vap"] - P.vapour_a
        charge = np.abs(s["i"][c.na:c.na + c.nm + 1] / J - 1).max()
        return max(abs(made / water_per_electron - 1), charge,
                   abs(s["flux_H"][0] - s["flux_H"][-1] - 1), abs(s["flux_O"][0] - s["flux_O"][-1] - 1))
    return {"balance_gap": gap(full(J, P)), "balance_gap_tight": gap(full(J, P, tol=tight))}


def regularisation(P=BASE, d=1e-5):
    """Largest change of V over the seven currents when d is changed from the page's 1e-4, V."""
    return {"regularisation_dV": max(abs(full(J, replace(P, d_reg=d))["V"] - full(J, P)["V"]) for J in J_PLAN)}


def jacobian_check(J=0.4, **options):
    """Largest relative error of the exact Jacobian against central differences at the starting state."""
    c = cell(BASE, 2, **options)
    return {"jacobian_error": float(check_jacobian(c._system(J)[0], c.guess(J))["max_rel_error"])}


def drag_limit(P=BASE, h_cathode=0.0, h_anode=0.0):
    """Water per proton at zero pressure difference when the diffuser resistances ``h`` (atm s/cm) are as given.

    Both zero: the printed asymptote of very permeable diffusers (Eq. A-11 algebra, vapour flux at the chamber)."""
    e = 1 / F / P.rho
    n = CathodeGas(P).vapour(CathodeGas(P).x_L)
    q = (P.a / P.kappa - P.b * (h_cathode * e * (0.5 + n) - h_anode * e * P.vapour_a) / P.l_m) \
        / (1 + P.beta + P.eps_w * P.b * (h_cathode + h_anode) / P.l_m)
    return P.eps_w * q / e


def table_values(P=BASE):
    """The printed numbers that are shown with both columns and carry no verdict."""
    w = lambda s, J: 1 + s["va"] / (0.5 * J / F / P.rho)                 # noqa: E731
    z = lambda fun: 1e3 * root(lambda J: fun(J)["ratio"] + 1.3, 0.05, 0.2, n_scan=5)  # noqa: E731
    flat = replace(P, p_plus=P.p_minus)
    gas = CathodeGas(P)                                                  # last two terms of Eq. 25, per four electrons
    return {"t_eq25_net": 4 * gas.vapour(gas.x_L) - gas.x_w / gas.A, "t_drag": P.eps_w * F * P.rho * P.a / P.kappa / (1 + P.beta),
            "t_ratio_full": full(0.6, flat)["ratio"],
            "t_share_a11": 100 * w(closed_form(0.4, P), 0.4), "t_share_full": 100 * full(0.4, P)["share"],
            "t_back_a11": closed_form(0.6, P)["p3"] - P.p_plus, "t_back_full": full(0.6, P)["p3"] - P.p_plus,
            "t_back_full_membrane": full(0.6, P)["p3"] - full(0.6, P)["dp_c"] - P.p_plus,
            "t_drag_cathode": drag_limit(P, 0.0, P.h),
            "t_J13_a11": z(lambda J: closed_form(J, P)), "t_J13_full": z(lambda J: full(J, P)),
            "t_vapour_c": CathodeGas(P).vapour(CathodeGas(P).x_L)}


def bruggeman_window(P=BASE, exponent=1.5):
    """Window when the layers' transport coefficients fall as eps_m^exponent instead of the printed eps_m, mA/cm2."""
    e = closed_edges(P, P.l_c / P.eps_m ** exponent)
    return {"bruggeman_lo": 1e3 * e["lo"], "bruggeman_hi": 1e3 * e["hi"]}


def check_rows(P=BASE):
    """The page's value for every row of data/check_values.csv."""
    g, t = CathodeGas(P), equivalent(P)
    flat = replace(P, p_plus=P.p_minus)
    q = corner_params(P)
    drag = lambda x: x.eps_w * F * x.rho * x.a / x.kappa / (1 + x.beta)  # noqa: E731
    limit = lambda x: CathodeGas(x).nu_lim() / CathodeGas(x).nu_per_J()  # noqa: E731
    v = {"mobility_a_cm2_Vs": P.a, "mobility_b_cm2_s_atm": P.b, "beta": P.beta, "B1_factor": 1 / (1 + P.beta),
         "kappa_t_S_cm": P.kappa * (1 + P.beta), "onsager_ratio_kp_over_ew_kphi": P.k_p / (P.eps_w * P.k_phi),
         "drag_open_electrodes": drag(P), "drag_open_corner_min": drag(q).min(), "drag_open_corner_max": drag(q).max(),
         "a11_ratio_dP0": closed_form(1.0, flat)["ratio"], "layers_ratio_dP0": closed_form(1.0, flat, t, t)["ratio"],
         "a11_literal_ratio_dP0": eq_a11(1.0, flat, +1)["vm"] * P.rho * F, "vapour_anode_per_proton": P.vapour_a,
         "vapour_cathode_per_proton": g.vapour(g.x_L), "xN2_chamber": g.x_L, "xw_cathode": g.x_w,
         "vapour_variation_at_limit": g.vapour(g.A) / g.vapour(g.x_L) - 1,
         "nu_lim": g.nu_lim(), "I_lim_eps11": limit(replace(P, eps_g=0.11)), "I_lim_base": limit(P),
         "a11_J600_p_anode_face": closed_form(0.6, P)["p0"], "a11_J600_p_cathode_face": closed_form(0.6, P)["p3"],
         "a11_J100_ratio": closed_form(0.1, P)["ratio"], "a11_J400_cathode_share": table_values(P)["t_share_a11"] / 100}
    for J in (0.105, 0.4, 0.6):
        s = eq_a11(J, P)
        v.update({f"a11_J{1e3 * J:.0f}_{k}_1e5": 1e5 * s[k] for k in ("va", "vm", "vc")})
    c = corners(P)
    v["corner_count"] = c["c7_corners"]
    for tag, layer in (("a11", 0.0), ("layers", t), ("layers_eps1", P.l_c)):
        v.update({f"{tag}_edge_{k}": x for k, x in closed_edges(P, layer).items()})
    for tag, name in (("a11", "a11_edge"), ("layers", "layers_edge"), ("shift", "shift")):
        for k, x in c[tag].items():
            v[f"{name}_{k}_corner_min"], v[f"{name}_{k}_corner_max"] = x.min(), x.max()
    r4 = thickness_for(P)
    v.update({f"layer_thickness_for_10pct_{k}_um": r4[f"r4_thickness_{k}"] for k in ("lo", "hi")})
    for J in J_PLAN:
        s, tag = full(J, P), f"full_J{1e3 * J:.0f}"
        v.update({f"{tag}_{k}_1e5": 1e5 * s[k] for k in ("va", "vm", "vc")})
        v.update({f"{tag}_V": richardson("V", J, P), f"{tag}_theta_a": richardson("ta", J, P),
                  f"{tag}_1mtheta_c": 1 - richardson("tc", J, P)})
    for J in (0.4, 0.6, 0.8):
        tag = f"full_J{1e3 * J:.0f}"
        x = {k: richardson(k, J, P) for k in ("eta_c", "eta_a", "V_a", "V_m", "V_c", "V_el")}
        v.update({f"{tag}_eta_c_outer": x["eta_c"], f"{tag}_eta_a_outer": x["eta_a"], f"{tag}_Va": x["V_a"],
                  f"{tag}_Vm": x["V_m"], f"{tag}_Vc": x["V_c"], f"{tag}_Vel": x["V_el"],
                  f"{tag}_anode_band": x["eta_a"] + x["V_a"]})
    s = full(0.6, P)
    e, x = full_edges(P), {k: root(lambda J, w=w: 1e5 * explicit(J, P)[w], 0.08, 0.8) for k, w in EDGES}
    a11 = closed_edges(P)
    v.update({"full_J600_p0": s["p0"], "full_J600_p3": s["p3"], "full_J600_dp_anode_layer": s["dp_a"],
              "full_J600_dp_cathode_layer": s["dp_c"], "full_J100_ratio": full(0.1, P)["ratio"],
              "full_J400_cathode_share": full(0.4, P)["share"], "full_J600_ratio_dP0": full(0.6, flat)["ratio"],
              "water_need_anode_J600_full_over_a11": s["va"] / closed_form(0.6, P)["va"],
              "dV_aioc_x100_J600": tafel_shift(P)["c14_dV"]})
    for k in e:
        v.update({f"full_edge_{k}": e[k], f"explicit_edge_{k}": x[k], f"shift_{k}": e[k] / a11[k] - 1})
    for tag, k in (("kp_x2", dict(k_p=2 * P.k_p)), ("kp_half", dict(k_p=P.k_p / 2)), ("kphi_x2", dict(k_phi=2 * P.k_phi)),
                   ("kd_half", dict(k_d=P.k_d / 2)), ("kappa_half", dict(kappa=P.kappa / 2))):
        Q = replace(P, **k)
        v[f"dV_mV_J1000_{tag}"] = 1e3 * (full(1.0, Q)["V"] - full(1.0, P)["V"])
        if tag != "kappa_half":
            v[f"vm_J600_{tag}_1e5"] = 1e5 * full(0.6, Q)["vm"]
    half = half_cell_1991()
    v.update({"half1991_zero_J_kappa7": half["c19_zero_07"] / 1e3, "half1991_zero_J_kappa17": half["c19_zero_17"] / 1e3})
    return v
