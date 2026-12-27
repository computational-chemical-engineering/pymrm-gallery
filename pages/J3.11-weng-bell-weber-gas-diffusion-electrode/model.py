"""Gas-diffusion and planar electrode for CO2 reduction to CO on silver, after Weng, Bell and Weber (2018).

Equation numbers are those of the paper (PCCP 20, 16973-16984). SI units: mol/m3, m, s, A/m2, V. Potentials
are V against the standard hydrogen electrode (SHE). Results are returned in mA/cm2, mol/L and per cent.

`GDE` solves the catalyst layer (liquid, solid and, when wetted, gas) and the diffusion medium (solid and gas)
in one Newton system. `Planar` solves one stagnant liquid layer in front of a flat metal surface with the same
kinetics. `Params` holds the parameters; its defaults are the baseline set of the page ("as drawn") and
`PRINTED` is the set as printed. The switches and the defects of the break table are fields of `Params`.

Each class has its own electrolyte: `GDE` takes the KHCO3 concentration as its argument ``c_salt`` (default 500
mol/m3, without added CO2), `Planar` reads `Params.c_salt` (default 100 mol/m3, saturated with CO2).
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from pymrm import (BlockLayout, NewtonBreakdown, NumJac, construct_coefficient_matrix, construct_div, construct_grad,
                   interp_cntr_to_stagg, newton)
from pymrm.checks import find_roots

F, R, ATM = 96485.33212, 8.314462618, 101325.0
LN10 = np.log(10.0)
# Table 1, liquid diffusivities (m2/s), in the order of the concentration array
SPECIES = ("CO2", "HCO3", "CO3", "OH", "H")
D_LIQ = np.array([1.910e-9, 1.185e-9, 0.923e-9, 5.293e-9, 9.311e-9])
Z = np.array([0.0, -1.0, -2.0, -1.0, 1.0])
K_OF_C = np.array([0.0, 1.0, 2.0, 1.0, -1.0])       # Eq. 21: c_K = c_HCO3 + 2 c_CO3 + c_OH - c_H
# Table 1, binary gas diffusivities (m2/s); molar masses (kg/mol)
D_CO_H2, D_CO_CO2, D_H2_CO2 = 0.743e-4, 0.152e-4, 0.646e-4
M_CO, M_H2, M_CO2 = 28.010e-3, 2.016e-3, 44.009e-3
# Eq. 5, in mol/m3
K1, K2, KW = 10**-6.37 * 1e3, 10**-10.32 * 1e3, 1e-14 * 1e6


@dataclass(frozen=True)
class Params:
    """Parameters of one run. The defaults are the baseline of the page (the set "as drawn").

    ``c_salt`` and ``delta`` belong to `Planar`; `GDE` does not read them and takes its electrolyte as an argument.
    """

    # the six departures from the printed text (see `PRINTED`)
    T: float = 298.15               # K; printed 293.15 (Table 1)
    k_one: float = 5.0e-5           # m/s at 0.5 ml/min, all species; 0 means Eq. 34 per species
    rb_eps: bool = True             # homogeneous source per liquid volume (True) or per total volume
    ck_eps0: bool = True            # Eq. 16 in the catalyst layer with eps0 (True) or eps0 (1 - S)
    acid: float = 1.0e8             # factor on the acid term of Eq. 28; printed 1
    sigma_brugg: bool = False       # solid conductivity times porosity^1.5; printed True
    # electrode and operation (Table 1 and text)
    eps0: float = 0.5
    load: float = 2.0               # mg/cm2
    q: float = 0.5                  # ml/min
    S: float = 0.64
    film: float = 10e-9             # m
    # not printed, CHOSEN
    henry: float = 34.0             # mol/(m3 atm)
    mu_gas: float = 1.47e-5         # Pa s
    rho_ag: float = 10490.0         # kg/m3
    nu_liq: float = 1.0e-6          # m2/s
    # switches
    reaction: float = 1.0           # factor on k1 and k3
    buffer: float = 1.0             # factor on k2 and k4
    ph_co: float = 1.0              # weight of the local pH in Eq. 29 for CO: 1 printed, 0 held at the bulk pH
    ph_h2: float = 1.0              # the same for H2
    ph_fix: float = 0.0             # pH that replaces the bulk pH in Eq. 29 of the gas-diffusion electrode; 0 means the bulk pH
    # factors for the sensitivities
    x_k: float = 1.0
    x_area: float = 1.0
    x_dco2: float = 1.0             # CO2 diffusivity in the layer, not in the film
    x_sigma: float = 1.0
    # defects for the break table
    migration_sign: float = 1.0     # -1: Eq. 19 with the sign as printed
    h2_hydroxide: float = 1.0       # 0: hydroxide made with H2 left out of the charge row
    co_carbon: float = 1.0          # 0: CO2 used by the electrode left out of the total-carbon row
    # read by `Planar` only: CHOSEN electrolyte, FITTED layer
    c_salt: float = 100.0           # mol/m3 KHCO3, saturated with CO2
    delta: float = 130e-6           # m


C_GDE = 500.0                       # mol/m3 KHCO3 of the gas-diffusion electrode (p. 16975), without added CO2
PRINTED = Params(T=293.15, k_one=0.0, rb_eps=False, ck_eps0=False, acid=1.0, sigma_brugg=True)


def bulk(c_salt, c_co2=None):
    """Equilibrium KHCO3 solution: (pH, concentrations), without added CO2 or saturated at ``c_co2``."""

    def state(ph):
        h = 10.0**-ph * 1e3
        b = c_salt / (1 + h / K1 + K2 / h) if c_co2 is None else K1 * c_co2 / h
        return np.array([b * h / K1, b, b * K2 / h, KW / h, h])

    roots = find_roots(lambda ph: c_salt - K_OF_C @ state(ph), 5.0, 10.0)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"bulk pH: {len(roots)} roots")
    return roots[0], state(roots[0])


def k_eq34(p):
    """Eq. 34: electrolyte-side mass-transfer coefficient (m/s) of each species in ``SPECIES``."""
    length, area = 0.02, 7.5e-6
    v = p.q * 1e-6 / 60 / area
    return D_LIQ / length * 0.664 * np.sqrt(v * length / p.nu_liq) * (p.nu_liq / D_LIQ)**(1 / 3)


def tanh_faces(length, n, stretch):
    """Faces refined towards both ends (``stretch`` 0: uniform)."""
    t = np.linspace(0, 1, n + 1)
    return length * (0.5 * (1 + np.tanh(stretch * (2 * t - 1)) / np.tanh(stretch)) if stretch else t)


def _scale_rows(a, v):
    """diag(v) @ a for a CSC matrix, keeping its pattern."""
    return sp.csc_array((a.data * v[a.indices], a.indices, a.indptr), shape=a.shape)


def _kron(a, b):
    return sp.csc_array(sp.kron(a, np.atleast_2d(b), format="csc"))


def _gather(index, size):
    """Matrix whose column k is the unit vector of entry ``index[k]``: it maps a local block to the whole system."""
    return sp.eye_array(size, format="csc")[:, np.ravel(index)]


def tafel(p, u, phi, phis, ph_bulk):
    """Eqs. 27 to 29: |i_CO| and the acid and basic parts of |i_H2| (A/m2), with log-derivatives.

    ``u`` holds ln c of CO2, HCO3-, CO3 2- and OH- (last axis), ``phi`` = F phi_l/(RT). The derivatives are
    with respect to (u_CO2, u_OH, phi, phis).
    """
    f = F / (R * p.T)
    ph = 3.0 - np.log10(KW) + u[..., 3] / LN10
    pot = f * phis - phi

    def one(alpha, u0, weight, prefactor, log_c, d_co2, d_oh):
        eta_f = pot - f * u0 + 2.303 * (ph_bulk + weight * (ph - ph_bulk))
        i = prefactor * np.exp(log_c - alpha * eta_f)
        return i, (d_co2 * i, (d_oh - alpha * 2.303 * weight / LN10) * i, alpha * i, -alpha * f * i)

    ln_h = np.log(KW) - u[..., 3]
    co = one(0.44, -0.11, p.ph_co, 4.71e-3 / 1e3, u[..., 0], 1.0, 0.0)
    acid = one(0.27, 0.0, p.ph_h2, p.acid * 9.79e-3 / 1e3, ln_h, 0.0, -1.0)
    base = one(0.36, 0.0, p.ph_h2, 1.16e-5, 0.0, 0.0, 0.0)
    h2 = acid[0] + base[0], tuple(a + b for a, b in zip(acid[1], base[1]))
    return co, h2


def carbonate(p, c):
    """Eqs. 5, 30, 31: rates of CO2 -> HCO3- and HCO3- -> CO3 2- (mol/m3/s) and derivatives in ln c."""
    k1, k3 = 3.71e-2 * p.reaction, 2.23e3 * 1e-3 * p.reaction
    k2, k4 = 59.44 * p.buffer, 6.0e9 * 1e-3 * p.buffer
    c0, c1, c2, oh, h = c.T
    a1, a2, a3, a4 = k1 * c0, k1 / K1 * h * c1, k3 * c0 * oh, k3 * KW / K1 * c1
    b1, b2, b3, b4 = k2 * c1, k2 / K2 * h * c2, k4 * c1 * oh, k4 * KW / K2 * c2
    zero = np.zeros_like(c0)
    r13, d13 = a1 - a2 + a3 - a4, np.stack([a1 + a3, -a2 - a4, zero, a2 + a3], 1)
    r24, d24 = b1 - b2 + b3 - b4, np.stack([zero, b1 + b3, -b2 - b4, b2 + b3], 1)
    return r13, d13, r24, d24


class Liquid:
    """Nernst-Planck transport of the dissolved species on one grid, with K+ from electroneutrality.

    Unknowns per cell: ln c of CO2, HCO3-, CO3 2-, OH- and Phi = F phi_l/(RT); c_H = Kw/c_OH (CHOSEN: water at
    equilibrium). Rows: CO2; CO2 + HCO3- + CO3 2-; CO3 2-; charge; zero flux of K+ (through the left face of the
    cell; in the first cell of a Robin layer, phi_l = 0 at x = 0).

    Left end: ``k_mt`` gives the Robin condition of Eq. 35 (N = k (c_b - c) at the face, not for K+); without it
    c = c_b. Right end: no flux, except CO2 when ``k_gl`` is given (flux k_gl (c_eq - c) into the layer).
    """

    COMB = np.array([[1, 0, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 1, 0, 0], [0, -1, -2, -1, 1], [0, 0, 0, 0, 0]], float)

    def __init__(self, x_f, d_eff, c_b, sign, k_mt=None, k_gl=0.0):
        n = self.n = len(x_f) - 1
        self.x_f, self.x_c, self.dx = x_f, 0.5 * (x_f[1:] + x_f[:-1]), np.diff(x_f)
        robin = k_mt is not None
        # outward normal. Left: dc/dx = 0 here (the Robin flux is added below) or c = c_b.
        # Right: D dc/dx = k_gl (c_eq - c) for CO2 (c_eq is the external value), dc/dx = 0 for the ions.
        left = {"a": 1, "b": 0, "d": 0} if robin else {"a": 0, "b": 1, "d": c_b[None, :]}
        k = np.array([[k_gl, 0, 0, 0, 0]])
        right = {"a": np.where(k > 0, d_eff, 1.0), "b": k, "d": k}
        grad, g_left, g_right = construct_grad((n, 5), x_f, self.x_c, (left, right), shapes_d=(None, (1, 5)))
        weights = interp_cntr_to_stagg(np.eye(n), x_f, self.x_c)       # linear, extrapolated to the two ends
        self.to_left, self.to_right = weights[0], weights[-1]
        inner = weights.copy()
        inner[-1] = 0.0                                                # migration at the end faces: see below
        inner[0] = 0.0
        self.c_face_0 = np.zeros((n + 1, 5))
        phi_left = {"a": 1, "b": 0, "d": 0} if robin else {"a": 0, "b": 1, "d": 0}
        g_phi, _ = construct_grad((n, 1), x_f, self.x_c, (phi_left, {"a": 1, "b": 0, "d": 0}))
        if not robin:
            self.c_face_0[0] = c_b
        self.zd = np.tile(-sign * Z * d_eff, n + 1)
        diff, const = _scale_rows(sp.csc_array(-grad), np.tile(d_eff, n + 1)), np.zeros((n + 1, 5))
        const -= d_eff * np.asarray(g_left.todense() if sp.issparse(g_left) else g_left).reshape(n + 1, 5)
        self.from_ceq = -d_eff[0] * np.asarray(g_right.todense())[n * 5, 0]
        if robin:
            end = np.zeros((n + 1, n))
            end[0] = -weights[0]
            diff, const[0] = diff + _kron(sp.csc_array(end), np.diag(k_mt)), k_mt * c_b
        self.robin, self.c_b, self.k_mt = robin, c_b, k_mt
        self.w = _kron(sp.csc_array(inner), np.eye(5))
        self.diff, self.const = sp.csc_array(diff), const
        self.g_phi = sp.csc_array(g_phi)
        e4 = np.eye(5)[:, 4:]
        self.rep = _kron(self.g_phi, np.ones((5, 1)) @ e4.T)
        self.div = _kron(sp.csc_array(construct_div((n, 1), x_f)), self.COMB)
        # K+ row, scaled with the cell size
        grad_k, g_k = construct_grad((n, 1), x_f, self.x_c, (
            {"a": 1, "b": 0, "d": 0} if robin else {"a": 0, "b": 1, "d": float(K_OF_C @ c_b)}, {"a": 1, "b": 0, "d": 0}))
        self.h = np.concatenate([[self.x_c[0]], np.diff(self.x_c)])
        self.gk, self.gk_0 = sp.csc_array(grad_k)[:n], np.asarray(g_k.todense()).ravel()[:n]
        self.wk, self.wk_0 = sp.csc_array(inner[:n]), np.zeros(n)
        first = np.zeros((n, n))
        if robin:
            self.wk_0[0] = 1.0                                          # face 0 carries the reference instead
            first[0] = weights[0] / self.h[0]
        else:
            self.wk_0[0] = float(K_OF_C @ c_b)
        self.sign = sign
        self.phi_row = sp.csc_array(self.g_phi[:n] + first)
        ek = np.outer(e4[:, 0], K_OF_C)
        self.gk5, self.wk5 = _kron(self.gk, ek), _kron(self.wk, ek)
        self.phi5 = _scale_rows(_kron(self.phi_row, e4 @ e4.T), np.repeat(self.h, 5))
        # pattern of dc/du: one entry in the columns of CO2, HCO3-, CO3 2-; OH- and H+ in the column of OH-
        base = 5 * np.arange(n)[:, None]
        self.dc_rows = (base + np.arange(5)).ravel()
        self.dc_ptr = np.concatenate([[0], (base + np.array([1, 2, 3, 5, 5])).ravel()])

    def conc(self, u):
        """Concentrations (n, 5) from the unknowns (n, 5)."""
        c = np.empty_like(u)
        c[:, :4] = np.exp(u[:, :4])
        c[:, 4] = KW / c[:, 3]
        return c

    def transport(self, u, c_eq=0.0):
        """Divergence rows (n, 5), their Jacobian, and the species fluxes at the faces (n + 1, 5)."""
        n, c, phi = self.n, self.conc(u), u[:, 4]
        dphi = self.g_phi @ phi
        c_face = (self.w @ c.ravel()).reshape(n + 1, 5) + self.c_face_0
        mig = self.zd * np.repeat(dphi, 5)
        flux = (self.diff @ c.ravel() + mig * c_face.ravel()).reshape(n + 1, 5) + self.const
        flux[n, 0] += self.from_ceq * c_eq
        res = (self.div @ flux.ravel()).reshape(n, 5)
        ck = c @ K_OF_C
        gk, wk = self.gk @ ck + self.gk_0, self.wk @ ck + self.wk_0
        res[:, 4] = self.h * (gk / wk + self.sign * (self.phi_row @ phi))
        dc = sp.csc_array((np.column_stack([c[:, :4], -c[:, 4]]).ravel(), self.dc_rows, self.dc_ptr), shape=(5 * n, 5 * n))
        h5 = np.repeat(self.h, 5)
        by_c = (self.div @ (self.diff + _scale_rows(self.w, mig)) + _scale_rows(self.gk5, h5 / np.repeat(wk, 5))
                - _scale_rows(self.wk5, h5 * np.repeat(gk / wk**2, 5)))
        jac = by_c @ dc + self.div @ _scale_rows(self.rep, self.zd * c_face.ravel()) + self.sign * self.phi5
        return res, jac, flux

    def profile_ends(self, y):
        """Linear extrapolation of cell values to the two end faces."""
        return self.to_left @ y, self.to_right @ y


class Continuation:
    """Newton with continuation in the potential; subclasses give ``system``, ``guess`` and ``post``."""

    E_START, E_STEP = -0.9, 0.05

    def newton(self, e, u, maxfev=40):
        """Solve at one potential; raises when Newton does not converge."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sol = newton(lambda v: self.system(v, e), u, tol=1e-9, maxfev=maxfev, stagnation=True)
        self.iterations = getattr(self, "iterations", 0) + sol.nit
        if not (sol.success and np.all(np.isfinite(sol.x))):
            raise RuntimeError(f"E = {e:g} V: {sol.message}")
        return sol.x

    def sweep(self, potentials):
        """``{E: post}`` at the potentials (V vs SHE), in steps of at most 0.05 V with a secant predictor.

        A step on which Newton fails is halved and counted in ``self.halvings``.
        """
        self.halvings, self.states = 0, {}
        e, u, old, step, out = self.E_START, self.newton(self.E_START, self.guess()), None, self.E_STEP, {}
        for target in sorted(potentials, reverse=True):
            while abs(e - target) > 1e-9:
                new = max(e - step, target) if target < e else target
                start = u if old is None else u + (u - old[1]) * (new - e) / (e - old[0])
                try:
                    v = self.newton(new, start, maxfev=25)
                except (RuntimeError, NewtonBreakdown):
                    old, step, self.halvings = None, min(step, abs(e - new)) / 2, self.halvings + 1
                    if step < 1e-3:
                        raise RuntimeError(f"continuation stopped at E = {e:g} V") from None
                    continue
                old, e, u, step = (e, u), new, v, min(1.5 * step, self.E_STEP)
            self.states[target] = u
            out[target] = self.post(u, e)
        return out


class GDE(Continuation):
    """Catalyst layer and diffusion medium, ``layer`` "flooded" or "wetted".

    Domains (`pymrm.BlockLayout`): liquid (n_cl, 5), solid (n_cl + n_dm, 1) with phi_s, gas (cells, 3) with
    y_CO, y_H2 and p/P0. The gas domain is the diffusion medium, and also the catalyst layer when wetted.

    ``c_salt`` is the KHCO3 concentration of the bulk electrolyte (mol/m3), in equilibrium without added CO2.
    `Params.c_salt` belongs to `Planar` and is not read here.
    """

    def __init__(self, layer, p=Params(), n_cl=60, n_dm=10, stretch=3.0, c_salt=C_GDE):
        self.layer, self.p, self.n, self.wetted, self.c_salt = layer, p, n_cl, layer == "wetted", c_salt
        rt = R * p.T
        self.l_cl = p.load * 1e-2 / (p.rho_ag * (1 - p.eps0))                       # Eq. 24
        self.a_v = p.x_area * 3 * (1 - p.eps0) / 5e-8                                # Eq. 25
        eps_l, eps_g = (p.eps0 * p.S if self.wetted else p.eps0), p.eps0 * (1 - p.S)
        ph_bulk, self.c_b = bulk(c_salt)
        self.ph_b = p.ph_fix or ph_bulk
        self.k_mt = p.x_k * (np.full(5, p.k_one * np.sqrt(p.q / 0.5)) if p.k_one else k_eq34(p))
        self.k_gl = D_LIQ[0] / p.film                                                # Eq. 32
        self.theta = eps_l if p.rb_eps else 1.0
        d_eff = eps_l**1.5 * D_LIQ * np.array([p.x_dco2, 1, 1, 1, 1])
        x_cl = tanh_faces(self.l_cl, n_cl, stretch)
        self.liquid = Liquid(x_cl, d_eff, self.c_b, p.migration_sign, self.k_mt, 0.0 if self.wetted else self.k_gl)
        x_f = np.concatenate([x_cl, self.l_cl + np.linspace(0, 325e-6, n_dm + 1)[1:]])
        x_c, n_all = 0.5 * (x_f[1:] + x_f[:-1]), n_cl + n_dm
        in_cl = np.arange(n_all) < n_cl
        n_gas = n_all if self.wetted else n_dm
        self.layout = BlockLayout({"liquid": (n_cl, 5), "solid": (n_all, 1), "gas": (n_gas, 3)}, axis=None)
        self.unknown = {k: self.layout.view(np.arange(self.layout.size), k) for k in ("liquid", "solid", "gas")}

        # solid (Eqs. 22, 23): no current at x = 0, phi_s = E at the gas channel; harmonic face means of sigma
        sigma = np.where(in_cl, 100.0 * (p.eps0**1.5 if p.sigma_brugg else 1), 220.0 * (0.8**1.5 if p.sigma_brugg else 1))
        sigma_f = p.x_sigma * self._harmonic(sigma, x_f, x_c)
        grad, g_bc = construct_grad((n_all, 1), x_f, x_c, ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1}))
        div = sp.csc_array(construct_div((n_all, 1), x_f))
        self.s_scale = np.diff(x_f) / 1e3
        ohm = _scale_rows(div @ _scale_rows(sp.csc_array(grad), -sigma_f), self.s_scale)
        self.ohm = self.layout.place(ohm, "solid", "solid")
        self.ohm_bc = self.s_scale * (div @ (-sigma_f * np.asarray(g_bc.todense()).ravel()))

        # gas: one flux function per face, of the states on both sides (Eqs. 7 to 17)
        first = n_all - n_gas
        xf, xc, cl = x_f[first:], x_c[first:], in_cl[first:]
        e_ck = p.eps0 if p.ck_eps0 else eps_g
        kappa = np.where(cl, 16e-16 * e_ck**3 / (1 - e_ck)**2 * (1 - p.S)**3, 1.34e-12 * 0.8**3 / 0.2**2)
        brugg = np.where(cl, eps_g**1.5, 0.8**1.5)
        r_pore = np.where(cl, p.film / (1 - np.sqrt(1 - p.S)), 1.0)                  # CHOSEN: no Knudsen term in the DM
        right = np.minimum(np.arange(n_gas) + 1, n_gas - 1)
        dist = np.stack([xf[1:] - xc, np.append(xc[1:] - xf[1:-1], 0.0)])            # the last face is the channel
        self.face = dict(dist=dist, kappa=np.stack([kappa, kappa[right]]), brugg=np.stack([brugg, brugg[right]]),
                         knudsen=np.stack([r_pore, r_pore[right]]) * 2 / 3)
        self.v_th = {m: np.sqrt(8 * rt / (np.pi * m)) for m in (M_CO, M_H2)}
        left_state = np.zeros((n_gas, 2, n_gas))
        left_state[np.arange(n_gas), 0, np.arange(n_gas)] = 1
        left_state[np.arange(n_gas - 1), 1, np.arange(1, n_gas)] = 1
        self.both = _kron(sp.csc_array(left_state.reshape(2 * n_gas, n_gas)), np.eye(3))
        self.channel = np.zeros((n_gas, 6))
        self.channel[-1, 3:] = [1e-3, 1e-3, 1.0]                                     # gas feed, p. 16978
        self.numjac = NumJac(shape_in=(n_gas, 6), shape_out=(n_gas, 3), eps_jac=1e-8)
        self.g_scale = np.array([1.0, 1.0, 1.0 / 0.03]) * 1e2
        diff = np.eye(n_gas) - np.eye(n_gas, k=-1)                                   # flux out minus flux in
        self.g_div = _kron(sp.csc_array(diff), np.diag(self.g_scale))
        self.n_gas = n_gas
        if not self.wetted:                                                          # gas side of the CL/DM boundary
            self.y_edge = interp_cntr_to_stagg(np.eye(n_gas), xf, xc)[0]
            self.near = np.abs(self.y_edge) > 0
            liq, g0 = self.unknown["liquid"], self.unknown["gas"]
            self.edge_rows = _gather([g0[0, 2], liq[-1, 0], liq[-1, 1]], self.layout.size)
            self.edge_cols_t = sp.csc_array(_gather(np.append(liq[-3:, 0], g0[self.near]), self.layout.size).T)
            self.tail = self.liquid.diff[[5 * n_cl]].toarray().ravel()[-15::5]       # d(CO2 flux at x = L)/d(last 3 cells)

        # local terms: rows and columns of the unknowns of one catalyst-layer cell
        cols = [self.unknown["liquid"], self.unknown["solid"][:n_cl]] + ([self.unknown["gas"][:n_cl]] if self.wetted else [])
        self.local = np.concatenate(cols, axis=1)
        m = self.local.shape[1]
        self.cells = _gather(self.local, self.layout.size)                           # cell blocks -> whole system
        self.cells_t, self.block_shape = sp.csc_array(self.cells.T), ((n_cl, m, 1), (n_cl, 1, m))

    @staticmethod
    def _harmonic(k, x_f, x_c):
        mean = np.empty(len(x_f))
        mean[0], mean[-1] = k[0], k[-1]
        left, right = x_f[1:-1] - x_c[:-1], x_c[1:] - x_f[1:-1]
        mean[1:-1] = (left + right) / (left / k[:-1] + right / k[1:])
        return mean

    def gas_flux(self, s):
        """Molar fluxes of CO and H2 and the mass flux at the faces, from the states on both sides (n, 6)."""
        g, p = self.face, self.p
        y_co, y_h2, pr = (0.5 * (s[..., i] + s[..., i + 3]) for i in range(3))
        y_c = 1 - y_co - y_h2
        mass = y_co * M_CO + y_h2 * M_H2 + y_c * M_CO2
        conc = pr * ATM / (R * p.T)
        u = -(s[..., 5] - s[..., 2]) * ATM / p.mu_gas / (g["dist"] / g["kappa"]).sum(0)

        def flux(y, m, left, right, resist):
            d_m = (1 - y * m / mass) / resist                                        # Eq. 10
            r = sum(g["dist"][i] / g["brugg"][i] * (1 / d_m + 1 / (g["knudsen"][i] * self.v_th[m])) for i in (0, 1))
            return conc * (-(right - left) / r + y * u)                              # Eqs. 7 to 9, 11, 12

        n_co = flux(y_co, M_CO, s[..., 0], s[..., 3], y_h2 / D_CO_H2 + y_c / D_CO_CO2)
        n_h2 = flux(y_h2, M_H2, s[..., 1], s[..., 4], y_co / D_CO_H2 + y_c / D_H2_CO2)
        return np.stack([n_co, n_h2, conc * mass * u], axis=-1)

    def local_terms(self, u, phis, gas):
        """Sources of the catalyst-layer cells: rows (n, 6 or 9) as they stand in the residual, and derivatives."""
        p, n, m = self.p, self.n, self.local.shape[1]
        c = self.liquid.conc(u)
        (i_co, d_co), (i_h2, d_h2) = tafel(p, u, u[:, 4], phis, self.ph_b)
        r13, d13, r24, d24 = carbonate(p, c)
        half = self.a_v / (2 * F)
        q, jac = np.zeros((n, m)), np.zeros((n, m, m))
        co, h2 = np.zeros((n, m)), np.zeros((n, m))
        for k, col in enumerate((0, 3, 4, 5)):
            co[:, col], h2[:, col] = half * d_co[k], half * d_h2[k]
        s_co, s_h2 = half * i_co, half * i_h2
        q[:, 0], q[:, 1], q[:, 2] = s_co + self.theta * r13, p.co_carbon * s_co, -self.theta * r24
        jac[:, 0], jac[:, 1] = co, p.co_carbon * co
        jac[:, 0, :4] += self.theta * d13
        jac[:, 2, :4] = -self.theta * d24
        q[:, 3], jac[:, 3] = 2 * (s_co + p.h2_hydroxide * s_h2), 2 * (co + p.h2_hydroxide * h2)
        ds = self.s_scale[:n]
        q[:, 5], jac[:, 5] = -ds * 2 * F * (s_co + s_h2), -(ds * 2 * F)[:, None] * (co + h2)
        uptake = np.zeros(n)
        if self.wetted:                                                              # Eqs. 32, 33 in every cell
            y, pr, dx = 1 - gas[:, 0] - gas[:, 1], gas[:, 2], self.liquid.dx
            ak = self.a_v * self.k_gl
            uptake = ak * (p.henry * pr * y - c[:, 0])
            d_up = np.zeros((n, m))
            d_up[:, 0], d_up[:, 6], d_up[:, 7], d_up[:, 8] = -ak * c[:, 0], -ak * p.henry * pr, -ak * p.henry * pr, ak * p.henry * y
            for row in (0, 1):
                q[:, row] -= uptake
                jac[:, row] -= d_up
            for row, val, der in ((6, s_co, co), (7, s_h2, h2), (8, M_CO * s_co + M_H2 * s_h2 - M_CO2 * uptake,
                                                               M_CO * co + M_H2 * h2 - M_CO2 * d_up)):
                w = self.g_scale[row - 6] * dx
                q[:, row], jac[:, row] = -w * val, -w[:, None] * der
        return q, jac, dict(i_co=i_co, i_h2=i_h2, uptake=uptake, c=c)

    def system(self, v, e, parts=False):
        """Residual and Jacobian of the whole electrode at the potential ``e`` (V vs SHE)."""
        lay, n = self.layout, self.n
        u, phis, gas = (lay.view(v, k) for k in ("liquid", "solid", "gas"))
        c_eq = 0.0
        if not self.wetted:
            y = 1 - gas[:, 0] - gas[:, 1]
            c_eq = self.p.henry * float(self.y_edge @ (gas[:, 2] * y))
        r_liq, j_liq, n_liq = self.liquid.transport(u, c_eq)
        state = (self.both @ gas.ravel()).reshape(-1, 6) + self.channel
        flux, j_face = self.numjac(self.gas_flux, state)
        res = np.zeros(lay.size)
        lay.put(res, "liquid", r_liq)
        lay.put(res, "solid", self.ohm_bc[:, None] * e)
        res += self.ohm @ v
        r_gas = (self.g_div @ flux.ravel()).reshape(-1, 3)
        jac = lay.place(j_liq, "liquid", "liquid") + lay.place(self.g_div @ (j_face @ self.both), "gas", "gas") + self.ohm
        q, j_loc, info = self.local_terms(u, phis[:n, 0], gas[:n] if self.wetted else None)
        jac = jac + self.cells @ construct_coefficient_matrix(j_loc, self.block_shape) @ self.cells_t
        if not self.wetted:
            # CO2 leaves the gas and enters the liquid: mass flux M N at the left face of the medium
            w, dx = self.g_scale[2] * M_CO2, self.liquid.dx[-1]
            r_gas[0, 2] -= w * n_liq[-1, 0]
            d_ceq = self.p.henry * self.y_edge[:, None] * np.stack([-gas[:, 2], -gas[:, 2], 1 - gas[:, 0] - gas[:, 1]], 1)
            d_gas = self.liquid.from_ceq * d_ceq[self.near].ravel()
            edge = np.zeros((3, 3 + d_gas.size))             # rows: gas mass, liquid CO2 and the next row, last cell
            edge[0, :3] = -w * self.tail * info["c"][-3:, 0]
            edge[:, 3:] = np.array([-w, 1 / dx, 1 / dx])[:, None] * d_gas
            jac = jac + self.edge_rows @ sp.csc_array(edge) @ self.edge_cols_t
        lay.add(res, "gas", r_gas)
        res[self.local.ravel()] += q.ravel()
        if parts:
            return dict(info, flux=n_liq, u=u, phis=phis[:, 0], gas=gas, gas_flux=flux)
        return res, sp.csc_array(jac)

    def guess(self):
        """Bulk electrolyte with 30 mol/m3 CO2, feed gas, phi_s = -1 V."""
        v = np.zeros(self.layout.size)
        u = np.zeros((self.n, 5))
        u[:, :4] = np.log(self.c_b[:4])
        u[:, 0] = np.log(30.0)
        self.layout.put(v, "liquid", u)
        self.layout.put(v, "solid", np.full((len(self.unknown["solid"]), 1), -1.0))
        self.layout.put(v, "gas", np.tile([1e-3, 1e-3, 1.0], (self.n_gas, 1)))
        return v

    def post(self, v, e):
        """Currents, profiles, end values and balances of one state."""
        s, liq = self.system(v, e, parts=True), self.liquid
        j_co, j_h2 = (0.1 * self.a_v * float(np.sum(s[k] * liq.dx)) for k in ("i_co", "i_h2"))
        ph = 3.0 - np.log10(s["c"][:, 4])
        ck = s["c"] @ K_OF_C / 1e3
        n0 = s["flux"][0]
        uptake = float(np.sum(s["uptake"] * liq.dx)) if self.wetted else -float(s["flux"][-1, 0])
        carbon_out = -float(n0[:3].sum())
        k0 = float(liq.to_left @ ck)
        phi_l = s["u"][:, 4] * R * self.p.T / F
        hco3 = s["c"][:, 1] / self.c_b[1]
        return dict(JCO=j_co, JH=j_h2, J=j_co + j_h2, FE=100 * j_co / (j_co + j_h2), K0=k0, x=liq.x_c / self.l_cl,
                    hco3_0=float(liq.to_left @ hco3), hco3_av=float(hco3 @ liq.dx) / self.l_cl,
                    pH=ph, pH0=float(liq.to_left @ ph), pHL=float(liq.to_right @ ph), cCO2=s["c"][:, 0],
                    cCO2_0=float(liq.to_left @ s["c"][:, 0]), cK=ck, i_co=0.1 * s["i_co"], loss=carbon_out / uptake,
                    phi_l=phi_l, phi_gap=1e3 * float(np.max(np.abs(phi_l + R * self.p.T / F * np.log(ck / k0)))),
                    charge=float(-Z @ n0) * -F / 10 / (j_co + j_h2) - 1,
                    carbon=(uptake - carbon_out - 10 * j_co / (2 * F)) / uptake)


class Planar(Continuation):
    """Planar electrode: one stagnant layer of thickness ``p.delta`` between the bulk and the metal surface.

    The bulk is ``p.c_salt`` mol/m3 KHCO3, saturated with CO2.
    """

    def __init__(self, p=Params(), n=240, stretch=5.0):
        self.p, self.n = p, n
        self.ph_b, self.c_b = bulk(p.c_salt, p.henry)
        self.liquid = Liquid(tanh_faces(p.delta, n, stretch), D_LIQ, self.c_b, p.migration_sign)
        self.j_lim = 0.1 * 2 * F * D_LIQ[0] * self.c_b[0] / p.delta
        self.ends = np.nonzero(self.liquid.to_right)[0]
        self.w_end = self.liquid.to_right[self.ends]
        cell = np.arange(5 * n).reshape(n, 5)
        self.last, self.ends_t = _gather(cell[-1], 5 * n), sp.csc_array(_gather(cell[self.ends], 5 * n).T)

    def surface(self, u, e):
        """ln c and Phi at the metal (linear extrapolation) and the two currents there."""
        us = self.w_end @ u[self.ends]
        return (us, *tafel(self.p, us, us[4], e, self.ph_b))

    def system(self, v, e):
        """Residual and Jacobian at the potential ``e``."""
        n, u = self.n, v.reshape(-1, 5)
        res, jac, _ = self.liquid.transport(u)
        r13, d13, r24, d24 = carbonate(self.p, self.liquid.conc(u))
        block = np.zeros((n, 5, 5))
        res[:, 0] += r13
        res[:, 2] -= r24
        block[:, 0, :4], block[:, 2, :4] = d13, -d24
        _, (co, d_co), (h2, d_h2) = self.surface(u, e)
        dx, q, dq = self.liquid.dx[-1], np.zeros(5), np.zeros((5, 5))
        q[[0, 1]], q[3] = co / (2 * F * dx), (co + self.p.h2_hydroxide * h2) / (F * dx)
        for k, col in enumerate((0, 3, 4)):
            dq[[0, 1], col] = d_co[k] / (2 * F * dx)
            dq[3, col] = (d_co[k] + self.p.h2_hydroxide * d_h2[k]) / (F * dx)
        res[-1] += q
        jac = jac + construct_coefficient_matrix(block, ((n, 5, 1), (n, 1, 5))) + self.last @ sp.csc_array(np.kron(self.w_end, dq)) @ self.ends_t
        return res.ravel(), sp.csc_array(jac)

    def guess(self):
        """The bulk electrolyte everywhere."""
        return np.tile(np.append(np.log(self.c_b[:4]), 0.0), self.n)

    def post(self, v, e):
        """Currents and surface state."""
        us, (co, _), (h2, _) = self.surface(v.reshape(-1, 5), e)
        return dict(JCO=0.1 * float(co), JH=0.1 * float(h2), FE=100 * float(co / (co + h2)), c_s=float(np.exp(us[0])),
                    pH=float(3.0 - np.log10(KW) + us[3] / LN10))


def fall(y):
    """Depth of the turn: the largest fall of ``y`` along its order, and the index where that fall starts."""
    y = np.asarray(y)
    drops = [y[i] - y[i:].min() for i in range(len(y))]
    i = int(np.argmax(drops))
    return float(drops[i]), i


def spline_maximum(e, y, i):
    """Maximum of the cubic spline through (e, y) next to node ``i``: the only root of its derivative there."""
    s = CubicSpline(e[::-1], y[::-1])
    lo, hi = sorted((e[min(i + 1, len(e) - 1)], e[max(i - 1, 0)]))
    roots = find_roots(s.derivative(), lo, hi)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} stationary points between {lo} and {hi} V")
    return roots[0], float(s(roots[0]))


def rms(v):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(v))))


E9 = tuple(round(-1.10 - 0.05 * k, 2) for k in range(23))      # the 23 potentials of Fig. 9, V vs SHE
AXIS = 0.492                                                    # CHOSEN: axis of the GDE figures = SHE + 0.492 V
AXIS_PLANAR = 0.400                                             # CHOSEN: axis of the planar line = SHE + 0.400 V
SWITCH = {
    "base": {}, "reaction_off": dict(reaction=0.0), "pH_term_frozen": dict(ph_co=0.0, ph_h2=0.0),
    "pH_term_half": dict(ph_co=0.5, ph_h2=0.5), "pH_term_frozen_CO_only": dict(ph_co=0.0),
    "buffer_off": dict(buffer=0.0), "reaction_x2": dict(reaction=2.0),
    "flow_x10": dict(q=5.0), "porosity_07": dict(eps0=0.7), "half_loading": dict(load=1.0),
    "k_half": dict(k_one=2.5e-5), "k_double": dict(k_one=1.0e-4),
}


class Runs:
    """Sweeps of one notebook run, kept so that no state is solved twice; counts sweeps and step halvings."""

    def __init__(self):
        self.kept, self.halvings, self.sweeps, self.iterations = {}, {}, 0, 0

    def gde(self, layer, p, potentials, n=60, n_dm=None, c_salt=C_GDE, **grid):
        """``{E: post}`` of the gas-diffusion electrode (n cells in the layer, n/4 or, at 60, 10 in the medium).

        ``c_salt`` is the KHCO3 concentration of its electrolyte (mol/m3).
        """
        n_dm = n_dm or (10 if n == 60 else n // 6 if n == 120 else n // 4)
        return self._get(("gde", layer, p, n, n_dm, c_salt, *grid.values()), potentials,
                         lambda: GDE(layer, p, n, n_dm, c_salt=c_salt, **grid))

    def planar(self, p, potentials, n=240):
        """``{E: post}`` of the planar electrode; the scan of :func:`planar_scan` is computed once for each input."""
        if tuple(potentials) == PLANAR_E:
            g, out = planar_scan(p, n)
            self.halvings["planar", p, n] = g.halvings
            return out
        return self._get(("planar", p, n), potentials, lambda: Planar(p, n))

    def _get(self, key, potentials, make):
        have = self.kept.setdefault(key, {})
        missing = [e for e in potentials if e not in have]
        if missing:
            g = make()
            if len(missing) <= 5:
                g.E_STEP = 0.175        # few potentials asked for: fewer continuation points on the way
            have.update(g.sweep(missing))
            self.halvings[key] = self.halvings.get(key, 0) + g.halvings
            self.sweeps, self.iterations = self.sweeps + 1, self.iterations + g.iterations
        return {e: have[e] for e in potentials}

    def half_loading(self, layer, p, potentials=E9, c_salt=C_GDE):
        """Fig. 9: change of the CO current (per cent) at half the loading of ``p``."""
        full, half = (self.gde(layer, replace(p, load=p.load * x), potentials, c_salt=c_salt) for x in (1.0, 0.5))
        return [100 * (half[e]["JCO"] / full[e]["JCO"] - 1) for e in potentials]

    def turn(self, layer, p, supply_k=None, c_salt=C_GDE):
        """Where the Fig. 9 curve turns: potential, total current there (mA/cm2), and that over F k c_HCO3.

        ``supply_k`` is the coefficient in the supply (default: ``p.k_one``, the coefficient at 0.5 ml/min; for
        another flow rate give the one of the run, ``p.k_one * sqrt(p.q / 0.5)``), ``c_salt`` the KHCO3
        concentration of the electrolyte (mol/m3), which sets c_HCO3.
        """
        y = self.half_loading(layer, p, c_salt=c_salt)
        e_top, _ = spline_maximum(E9, y, fall(y)[1])
        j = self.gde(layer, p, (e_top,), c_salt=c_salt)[e_top]["J"]
        k = p.k_one if supply_k is None else supply_k
        return e_top, j, j / (0.1 * F * k * bulk(c_salt)[1][1])


PLANAR_E = tuple(round(-1.0 - 0.05 * k, 2) for k in range(20))      # potentials of the planar scan, V against SHE


@lru_cache(maxsize=None)
def planar_scan(p, n=240):
    """The planar electrode at ``PLANAR_E``: the solver object with its states, and ``{E: post}``."""
    g = Planar(p, n)
    return g, g.sweep(PLANAR_E)


@lru_cache(maxsize=None)
def planar_maximum(p, n=240):
    """Largest CO current of the planar electrode (mA/cm2) and its potential, or None when there is none.

    A scan every 0.05 V from -1.0 to -1.95 V must show one change from rising to falling; the maximum is then a
    bounded search with a solve at every trial potential.
    """
    (g, scan), es = planar_scan(p, n), PLANAR_E
    j = np.array([q["JCO"] for q in scan.values()])
    up = np.sign(np.diff(j))
    if np.all(up > 0):
        return None
    if np.count_nonzero(np.diff(up)) != 1:
        raise RuntimeError("the scan shows more than one extreme")
    i = int(np.argmax(j))
    start = g.states[es[i]]
    best = minimize_scalar(lambda e: -g.post(g.newton(e, start), e)["JCO"], bounds=(es[i + 1], es[i - 1]),
                           method="bounded", options=dict(xatol=1e-5))
    return -best.fun, best.x


def largest_drop(j):
    """Largest relative fall of ``j`` from any value to a later one, along its order."""
    j = np.asarray(j)
    return float(max(1 - j[i:].min() / j[i] for i in range(len(j))))


def check_rows(runs, base=Params(), printed=PRINTED, n_point=160, n_sweep=60, n_planar=240):
    """The page's value for every row of ``data/check_values.csv`` (point rows on ``n_point`` cells)."""
    o = {}
    g = GDE("flooded", base)
    ph_b, c_b = bulk(g.c_salt)
    k34 = k_eq34(printed)
    o.update({"L_CL_um": 1e6 * g.l_cl, "roughness": g.a_v * g.l_cl, "r_p_CL_nm": 1e9 * base.film / (1 - np.sqrt(1 - base.S)),
              "pH_bulk": ph_b, "c_CO2_bulk_mM": c_b[0], "RHE_shift_V": 2.303 * R * base.T / F * ph_b,
              "delta_eq34_CO2_um": 1e6 * D_LIQ[0] / k34[0], "K0_minus_bulk_per_100mAcm2_M": 1000.0 / (F * base.k_one) / 1e3,
              "bicarbonate_supply_mAcm2": 0.1 * F * base.k_one * c_b[1]})
    o.update({f"k_eq34_{s}_m_s": k for s, k in zip(SPECIES, k34)})
    planar = Planar(base, n_planar)
    o.update({"planar_pH_bulk": planar.ph_b, "planar_J_lim_mAcm2": planar.j_lim})
    es = tuple(round(-1.0 - 0.05 * k, 2) for k in range(20))
    for name in ("base", "reaction_off", "pH_term_frozen"):
        p = replace(base, **SWITCH[name])
        r = runs.planar(p, es, n_planar)
        for e in es:
            o.update({f"planar_{name}_{e:g}_JCO_mAcm2": r[e]["JCO"], f"planar_{name}_{e:g}_FE_pct": r[e]["FE"],
                      f"planar_{name}_{e:g}_pH_xL": r[e]["pH"]})
        if name != "reaction_off":
            top, at = planar_maximum(p, n_planar)
            o.update({f"planar_{name}_max_JCO_mAcm2": top, f"planar_{name}_max_at_V": at,
                      f"planar_{name}_fall_after_max_at_-1.95": 1 - r[-1.95]["JCO"] / top})
    three = (-1.3, -1.6, -1.9)
    for layer in ("flooded", "wetted"):
        r = runs.gde(layer, base, three, n_point)
        for e in three:
            q, tag = r[e], f"F2_{layer}_{e:g}_"
            o.update({tag + "JCO_mAcm2": q["JCO"], tag + "FE_pct": q["FE"], tag + "K0_M": q["K0"], tag + "pH_x0": q["pH0"],
                      tag + "pH_xL": q["pHL"], tag + "cCO2_x0_mM": q["cCO2_0"], tag + "CO2_loss_share": q["loss"]})
        for name, some in dict(reaction_off=three, reaction_x2=three, pH_term_frozen=three[:2], pH_term_half=three[1:2],
                               pH_term_frozen_CO_only=three[1:2], buffer_off=three[1:2], flow_x10=three[1:2],
                               porosity_07=three[1:2], half_loading=three[1:2]).items():
            s = runs.gde(layer, replace(base, **SWITCH[name]), some, n_point)
            o.update({f"F2_{layer}_{e:g}_ratio_{name}": s[e]["JCO"] / r[e]["JCO"] for e in some})
        for name in ("base", "reaction_off", "pH_term_frozen", "pH_term_half", "pH_term_frozen_CO_only", "buffer_off",
                     "k_half", "k_double"):
            p = replace(base, **SWITCH[name])
            some = E9[:14] if "frozen" in name else E9
            y, tag = runs.half_loading(layer, p, some), f"F2_{layer}_fig9_{name}_"
            o[tag + "depth_points"] = fall(y)[0]
            o.update({tag + f"{e:g}_factor": 1 + y[some.index(e)] / 100 for e in (-1.5, -1.6)})
            if name in ("base", "k_half", "k_double"):
                o[tag + "top_V"], _, o[tag + "top_current_over_supply"] = runs.turn(layer, p)
        for name in ("base", "reaction_off"):
            o[f"P_{layer}_fig9_{name}_depth_points"] = fall(
                runs.half_loading(layer, replace(printed, **SWITCH[name]), E9[:13]))[0]
    o["F2_flooded_ratio_reaction_off_crosses_1_at_V"], o["F2_flooded_max_ratio_reaction_off"], _ = reaction_cost(runs, base)
    return o


def reaction_cost(runs, base=Params(), layer="flooded", potentials=E9):
    """Ratio of the CO current without and with the reaction: where it passes 1, its maximum and where that lies."""
    off, on = (runs.gde(layer, replace(base, reaction=x), potentials) for x in (0.0, 1.0))
    ratio = np.array([off[e]["JCO"] / on[e]["JCO"] for e in potentials])
    s = CubicSpline(potentials[::-1], ratio[::-1])
    # from the smallest ratio on: at weaker potentials the ratio approaches 1 and does not decide a crossing
    lowest = potentials[int(np.argmin(ratio))]
    roots = find_roots(lambda e: float(s(e)) - 1, potentials[-1], lowest)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{len(roots)} crossings")
    i = int(np.argmax(ratio))
    at, top = spline_maximum(potentials, ratio, i)
    return roots[0], top, at


# -- scores against the digitised curves ---------------------------------------------------------------------------

STATES = (-0.5, -0.8, -1.1, -1.4, -1.7)                         # labels of Figs. 5 and 6; SHE = label - 0.5 V


def score(runs, layer, p, data, only=("4", "56", "9", "1011"), n_profile=60):
    """Distances between the model and the digitised curves of one layer.

    4a rms of log10 J_CO; 4b rms of the Faradaic efficiency (points); 5ab rms of c_CO2 (mM); 5cd rms of log10 i_CO;
    6a rms of pH; 6b relative rms of K+; 9 rms (points); 1011 relative rms of the four end points of Figs. 10 and 11.
    """
    o = {}
    if "4" in only:
        o.update(_score_polarisation(runs, layer, p, data))
    if "56" in only:
        o.update(_score_profiles(runs, layer, p, data, n_profile))
    if "9" in only:
        o["9"] = rms(np.array(runs.half_loading(layer, p)) - drawn_fig9(data, layer))
    if "1011" in only:
        o["1011"] = _score_design(runs, layer, p, data)
    return o


def _score_polarisation(runs, layer, p, data):
    """Scores 4a and 4b."""
    t = data["fig4"][data["fig4"].case == layer]
    t = t.assign(she=[round(e - AXIS, 4) for e in t.E_V_RHE])
    r = runs.gde(layer, p, tuple(sorted(set(t.she), reverse=True)))
    o = {}
    for key, quantity, col in (("4a", "j_co_mA_cm2", "JCO"), ("4b", "fe_co_pct", "FE")):
        s = t[t.quantity == quantity]
        m = np.array([r[e][col] for e in s.she])
        o[key] = rms(np.log10(m / s.value) if key == "4a" else m - s.value)
    return o


def _score_profiles(runs, layer, p, data, n_profile):
    """Scores 5ab, 5cd, 6a and 6b (profiles in the catalyst layer)."""
    i5 = 0 if layer == "flooded" else 1
    r = runs.gde(layer, p, tuple(round(v - 0.5, 2) for v in STATES), n_profile)
    o = {}
    for key, name, col, val in (("5ab", ("fig5a", "fig5b")[i5], "c_co2_mM", lambda q: q["cCO2"]),
                                ("5cd", ("fig5c", "fig5d")[i5], "log10_i_co_mA_cm2", lambda q: np.log10(q["i_co"])),
                                ("6a", "fig6a", "ph", lambda q: q["pH"]), ("6b", "fig6b", "c_k_M", lambda q: q["cK"])):
        t, d = data[name], []
        for label, s in t[t.case == layer].groupby("label_V_RHE"):
            q = r[round(label - 0.5, 2)]
            m = np.interp(s.position, q["x"], val(q))
            d.extend(m / s[col] - 1 if key == "6b" else m - s[col])
        o[key] = rms(d)
    return o


def _score_design(runs, layer, p, data):
    """Score 1011: the end points of Figs. 10 and 11."""
    d = []
    for name, col, field, ends in (("fig10", "porosity", "eps0", (0.3, 0.7)), ("fig11", "q_ml_min", "q", (0.05, 5.0))):
        t = data[name][data[name].case == layer].set_index(col).j_co_mA_cm2
        d += [runs.gde(layer, replace(p, **{field: v}), (-1.6,))[-1.6]["JCO"] / t[v] - 1 for v in ends]
    return rms(d)


def drawn_fig9(data, layer):
    """The 23 digitised changes of Fig. 9 of one layer, in the order of ``E9``."""
    t = data["fig9"][data["fig9"].case == layer].sort_values("E_V_RHE", ascending=False)
    return t.change_pct.to_numpy()


def coefficient(data, layer, label, current_of=None):
    """R1, no solver: k = (i/F)/(c_K(0) - 0.5 M) (m/s) from the digitised Figs. 4b, 5c or 5d, and 6b.

    The current is the integral of the drawn local CO current over the drawn Faradaic efficiency; ``current_of``
    takes the current of another layer (break row).
    """
    src, other = current_of or layer, data["fig5c"] if (current_of or layer) == "flooded" else data["fig5d"]
    t = other[other.label_V_RHE == label].sort_values("position")
    z = np.linspace(0, 1, 2001)
    i = 10**np.interp(z, t.position, t.log10_i_co_mA_cm2)
    g = GDE(layer)
    j_co = g.a_v * g.l_cl * float(np.sum(0.5 * (i[1:] + i[:-1]) * np.diff(z)))
    fe = data["fig4"][(data["fig4"].case == src) & (data["fig4"].quantity == "fe_co_pct")].sort_values("E_V_RHE")
    eff = np.interp(label - 0.5 + AXIS, fe.E_V_RHE, fe.value) / 100
    s = data["fig6b"][(data["fig6b"].case == layer) & (data["fig6b"].label_V_RHE == label)].sort_values("position")[:3]
    c_k0 = np.polyval(np.polyfit(s.position, s.c_k_M, 1), 0.0)
    return 10 * j_co / eff / F / (1e3 * (c_k0 - 0.5))
