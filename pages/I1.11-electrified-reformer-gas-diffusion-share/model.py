"""Laminar reformer tube with the wall gas at reaction equilibrium (page I1.11).

The gas in a wall-heated tube is marched along the axis (backward Euler) on a radial finite-volume
grid. No rate constant enters: in the coated part the gas at the wall is at equilibrium of steam reforming
and water-gas shift, so the wall is only as hot as diffusion and conduction in the gas require. Many cases
(flow, heat flux, diffusivity factor, ...) are solved side by side in one Newton system per step.

Species order: CH4, H2O, H2, CO, CO2. SI units, temperatures in K unless a name says otherwise.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import spsolve
from pymrm import (BlockLayout, NumJac, compute_boundary_values, construct_coefficient_matrix, construct_div,
                   construct_grad, newton)
from pymrm.checks import find_roots, observed_orders

SPECIES = ("CH4", "H2O", "H2", "CO", "CO2")
NU = np.array([[-1.0, -1.0, 3.0, 1.0, 0.0], [0.0, -1.0, 1.0, -1.0, 1.0]])  # Eqs. 1 and 2 of the paper
MOLAR_MASS = np.array([16.043, 18.015, 2.016, 28.010, 44.010])  # g/mol
R_GAS, ATM = 8.314462618, 101325.0
KELVIN = 273.15


class Gas:
    """Equilibrium, enthalpies and diffusivities of the five-component gas.

    Parameters
    ----------
    shomate : pandas.DataFrame
        NIST Shomate rows with columns ``species, T_min_K, T_max_K, A..G``.
    volumes : dict
        Fuller diffusion volume per species.
    pressure : float
        Total pressure in Pa.
    feed : tuple
        Feed mole fractions.
    """

    def __init__(self, shomate, volumes, pressure=ATM + 5.0e3, feed=(0.30, 0.60, 0.10, 0.0, 0.0)):
        self.p = pressure
        self._t_eq = {}
        self.feed = np.array(feed, float)
        rows = [shomate[shomate["species"] == s].sort_values("T_min_K") for s in SPECIES]
        cols = list("ABCDEFG")
        self._low = np.array([r[cols].to_numpy(float)[0] for r in rows]).T
        self._high = np.array([r[cols].to_numpy(float)[1] for r in rows]).T
        self._limit = np.array([r["T_max_K"].to_numpy(float)[0] for r in rows])
        root = np.array([volumes[s] for s in SPECIES]) ** (1 / 3)
        # Fuller et al. (1966), cm2/s with P in atm, converted to m2/s; without the factor T^1.75
        self.d_binary = (1e-4 * 1.00e-3 * np.sqrt(1 / MOLAR_MASS[:, None] + 1 / MOLAR_MASS)
                         / (pressure / ATM * (root[:, None] + root) ** 2))

    def _coef(self, temp):
        temp = np.asarray(temp, float)[..., None]
        low = temp <= self._limit
        return temp / 1e3, [np.where(low, a, b) for a, b in zip(self._low, self._high)]

    def cp(self, temp):
        """Molar heat capacities, J/(mol K), species on the last axis."""
        t, (a, b, c, d, e, _, _) = self._coef(temp)
        return a + t * (b + t * (c + t * d)) + e / t**2

    def enthalpy(self, temp):
        """Molar enthalpies with the enthalpy of formation, J/mol."""
        t, (a, b, c, d, e, f, _) = self._coef(temp)
        return 1e3 * (t * (a + t * (b / 2 + t * (c / 3 + t * d / 4))) - e / t + f)

    def entropy(self, temp):
        """Molar standard entropies, J/(mol K)."""
        t, (a, b, c, d, e, _, g) = self._coef(temp)
        return a * np.log(t) + t * (b + t * (c / 2 + t * d / 3)) - e / (2 * t**2) + g

    def ln_k(self, temp):
        """``ln K`` of the two reactions (1 bar standard state), last axis of length 2."""
        temp = np.asarray(temp, float)
        g = self.enthalpy(temp) - temp[..., None] * self.entropy(temp)
        return -(g @ NU.T) / (R_GAS * temp[..., None])

    def dln_k(self, temp):
        """Temperature derivative of :meth:`ln_k` (van 't Hoff)."""
        temp = np.asarray(temp, float)
        return (self.enthalpy(temp) @ NU.T) / (R_GAS * temp[..., None] ** 2)

    def composition(self, x, w):
        """Mole fractions of the feed after conversion ``x`` of CH4, of which ``w`` to CO2."""
        n = self.feed + self.feed[0] * (np.multiply.outer(x, NU[0]) + np.multiply.outer(w, NU[1]))
        return n / n.sum(-1, keepdims=True)

    def equilibrium(self, temp):
        """Conversion of CH4 and conversion to CO2 of the feed at full equilibrium at one temperature.

        The unknowns are the logits of the conversion and of the CO2 fraction, so every iterate is physical.
        """
        lnk = self.ln_k(temp)

        def residual(u):
            s = 1 / (1 + np.exp(-u))
            x, w = s[0], s[0] * s[1]
            n = self.feed + self.feed[0] * (x * NU[0] + w * NU[1])
            tot = n.sum()
            y = n / tot
            res = NU @ np.log(y) + np.array([2.0, 0.0]) * np.log(self.p / 1e5) - lnk
            dn = self.feed[0] * np.stack([NU[0] + s[1] * NU[1], x * NU[1]], axis=1)
            dly = dn / n[:, None] - dn.sum(0) / tot
            return res, NU @ dly * (s * (1 - s))

        guess = np.array([(temp - 830.0) / 70.0, (950.0 - temp) / 150.0])
        sol = newton(residual, guess, tol=1e-12, damping="monotone", stagnation=True)
        if not sol.success:
            raise RuntimeError(f"equilibrium at {temp} K: {sol.message}")
        s = 1 / (1 + np.exp(-sol.x))
        return s[0], s[0] * s[1]

    def t_eq(self, x):
        """Temperature (K) at which the feed at full equilibrium has conversion ``x``."""
        x = float(x)
        if x not in self._t_eq:  # kept within the run
            found = find_roots(lambda t: self.equilibrium(t)[0] - x, 550.0, 1290.0, n_scan=24)["roots"]
            if len(found) != 1:
                raise RuntimeError(f"T_eq({x}): {len(found)} roots")
            self._t_eq[x] = found[0]
        return self._t_eq[x]

    def diffusivity(self, y, temp):
        """Wilke diffusivities (m2/s) of each species in the mixture of the others."""
        y = np.maximum(y, 1e-12)
        y = y / y.sum(-1, keepdims=True)
        others = (1 - np.eye(5)) / self.d_binary
        return (1 - y) / (y @ others) * np.asarray(temp)[..., None] ** 1.75


@dataclass(frozen=True)
class Tube:
    """Geometry of the coated tube (m), from Fig. 2 of the paper, and the inlet temperature (K)."""

    d_outer: float = 6.0e-3
    wall: float = 0.35e-3
    coat: float = 128e-6
    l_coat: float = 0.28
    t_in: float = 373.15

    @property
    def radius(self):
        """Radius of the open channel."""
        return self.d_outer / 2 - self.wall - self.coat


def molar_flow(nml_min):
    """Feed in mol/s from Nml/min at 0 C and 1 atm."""
    return np.asarray(nml_min, float) * 1e-6 / 60 * ATM / (R_GAS * KELVIN)


class Cases:
    """One march of many cases side by side; every argument broadcasts to the number of cases.

    Parameters
    ----------
    flow : array_like
        Feed, Nml/min.
    q : array_like
        Mean heat flux to the gas over the heated length, W/m2.
    f_d : array_like
        Factor on all diffusivities.
    lewis : array_like
        Conductivity over ``C cp D`` of water in the mixture.
    l_bare : array_like
        Heated length before the coat, m.
    tilt : array_like
        Relative rise of the flux from the middle to the end of the heated length.
    drop : array_like
        Added catalyst-side temperature drop, K at a methane flux of 0.05 mol/m2/s.
    drop_from : array_like
        Position from the start of the coat, m, where the drop begins; by default it acts everywhere.
    """

    NAMES = ("flow", "q", "f_d", "lewis", "l_bare", "tilt", "drop", "drop_from")

    def __init__(self, flow, q, f_d=1.0, lewis=1.0, l_bare=0.05, tilt=0.0, drop=0.0, drop_from=-np.inf):
        arrays = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float))
                                       for v in (flow, q, f_d, lewis, l_bare, tilt, drop, drop_from)))
        for name, a in zip(self.NAMES, arrays):
            setattr(self, name, a.copy())
        self.m = arrays[0].size


class March:
    """Finite-volume march along the tube for a set of :class:`Cases`.

    Unknowns of one step (``BlockLayout``): ``gas`` ``(case, r, 6)`` with five mole fractions and T/1000,
    ``wall`` ``(case, 6)`` with the same fields at the wall, and ``rate`` ``(case, 2)``, the extents of the
    two reactions per wall area divided by 0.05 mol/m2/s.

    Parameters
    ----------
    gas : Gas
    tube : Tube
    cases : Cases
    nr : int
        Radial cells.
    dz : float
        Axial step, m.
    plug : bool
        Flat velocity profile instead of the parabola (a defect for the break table).
    """

    RATE = 0.05  # mol/m2/s, scale of the wall extents
    HEAT = 3.0e4  # J/mol, scale of the enthalpy rows

    def __init__(self, gas, tube, cases, nr=20, dz=5e-3, plug=False):
        self.gas, self.tube, self.cases, self.nr, self.dz = gas, tube, cases, nr, dz
        a, m = tube.radius, cases.m
        self.r_f = np.linspace(0.0, a, nr + 1)
        shape = (m, nr, 6)
        faces = (m, nr + 1, 6)
        self.layout = BlockLayout({"gas": shape, "wall": (m, 6), "rate": (m, 2)}, axis=None)
        # axis: dv/dr = 0.  wall: v = v_wall, an unknown, so its value enters through shapes_d
        self.bc = ({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1})
        self.grad, _, self.grad_wall = construct_grad(shape, self.r_f, bc=self.bc, axis=1,
                                                      shapes_d=(None, (m, 1, 6)))
        self.div = construct_div(shape, self.r_f, nu=1, axis=1)  # nu = 1: cylindrical
        # face values: mean of the two cells inside, the wall value at r = a, the first cell at the axis
        # (no flux passes there)
        inner, last = np.zeros((nr + 1, nr)), np.zeros((nr + 1, 1))
        inner[1:-1] = (np.eye(nr - 1, nr) + np.eye(nr - 1, nr, k=1)) / 2
        inner[0, 0] = last[-1, 0] = 1.0

        def per_field(radial):
            """The same radial matrix for each case and field."""
            return sp.kron(sp.eye_array(m), sp.kron(sp.csc_array(radial), sp.eye_array(6)), format="csc")

        self.mean, self.mean_wall, self.at_wall = per_field(inner), per_field(last), per_field(last.T)
        r = self.r_f
        cum = r**2 / 2 if plug else r**2 - r**4 / (2 * a**2)  # int_0^r u/u_mean r dr
        self.velocity = np.diff(cum) / (np.diff(r**2) / 2)  # exact cell mean of u/u_mean
        self.weight = 2 / a**2 * np.diff(cum)  # share of the flow per cell, sums to 1
        self.radial = np.r_[0.0, cum[1:] / r[1:]]  # inward molar flux over d(G_m)/dz
        self.jac_values = NumJac(faces)
        self.fm = faces
        self.g_feed = molar_flow(cases.flow) / (np.pi * a**2)
        self.newton_steps = 0

    def flux(self, v, g, n_r):
        """Radial fluxes ``(case, face, 6)``: five species (mol/m2/s) and enthalpy (J/m2/s).

        ``v`` are face values, ``g`` radial gradients and ``n_r`` the total molar flux.
        """
        temp = v[..., 5] * 1e3
        conc_d = self._conc_d(v)
        n_i = n_r[..., None] * v[..., :5] - conc_d * g[..., :5]
        heat = (n_i * self.gas.enthalpy(temp)).sum(-1) - self._lam(v, conc_d) * g[..., 5] * 1e3
        return np.concatenate([n_i, heat[..., None]], axis=-1)

    def _conc_d(self, v):
        temp = v[..., 5] * 1e3
        return ((self.gas.p / (R_GAS * temp) * self.cases.f_d[:, None])[..., None]
                * self.gas.diffusivity(v[..., :5], temp))

    def _lam(self, v, conc_d):
        c = self.cases
        return ((c.lewis / c.f_d)[:, None] * conc_d[..., 1]
                * (v[..., :5] * self.gas.cp(v[..., 5] * 1e3)).sum(-1))

    def _step(self, u, old, q, coated, drop=None):
        """Residual and Jacobian of one axial step; ``drop`` is the catalyst-side drop of each case here."""
        drop = self.cases.drop if drop is None else drop
        lay, gas, m, nr, dz = self.layout, self.gas, self.cases.m, self.nr, self.dz
        a, n_scale = self.tube.radius, self.RATE
        y_old, g_old = old
        y, wall, rate = lay.view(u, "gas"), lay.view(u, "wall"), lay.view(u, "rate")
        ext = rate * n_scale
        made = 4 * ext[:, 0] / a  # dG_m/dz: two moles gas per mole CH4 converted
        g_new = g_old + dz * made
        n_r = -made[:, None] * self.radial  # the gas made at the wall flows inwards
        v = (self.mean @ y.ravel() + self.mean_wall @ wall.ravel()).reshape(self.fm)
        g = (self.grad @ y.ravel() + self.grad_wall @ wall.ravel()).reshape(self.fm)
        phi, dphi_v = self.jac_values(lambda x: self.flux(x, g, n_r), v)

        # gradient part of the flux Jacobian, linear in g
        conc_d = self._conc_d(v)
        h_f = gas.enthalpy(v[..., 5] * 1e3)
        blk = np.zeros(self.fm + (6,))
        i = np.arange(5)
        blk[..., i, i] = -conc_d
        blk[..., 5, :5] = -conc_d * h_f
        blk[..., 5, 5] = -self._lam(v, conc_d) * 1e3
        dphi_g = construct_coefficient_matrix(blk, (self.fm + (1,), self.fm[:-1] + (1, 6)))
        # derivative of the flux with respect to the first wall extent, through n_r
        dn = -4 * n_scale / a * self.radial[None, :, None]
        dphi_n = dn * np.concatenate([v[..., :5], (v[..., :5] * h_f).sum(-1, keepdims=True)], axis=-1)

        # cells: d(G y_i)/dz + (1/r) d(r N_i)/dr = 0, and the same for the enthalpy
        temp = y[..., 5] * 1e3
        h_c = gas.enthalpy(temp)
        hold = np.concatenate([y[..., :5], (y[..., :5] * h_c).sum(-1, keepdims=True)], axis=-1)
        y_o = y_old
        hold_o = np.concatenate([y_o[..., :5],
                                 (y_o[..., :5] * gas.enthalpy(y_o[..., 5] * 1e3)).sum(-1, keepdims=True)], axis=-1)
        vel = self.velocity[None, :, None]
        row = 1 / (self.g_feed[:, None, None] / dz * np.r_[np.ones(5), self.HEAT])
        cell = (g_new[:, None, None] * hold - g_old[:, None, None] * hold_o) * vel / dz
        cell = (cell + (self.div @ phi.ravel()).reshape(y.shape)) * row
        acc = np.zeros(y.shape + (6,))
        acc[..., i, i] = 1.0
        acc[..., 5, :5] = h_c
        acc[..., 5, 5] = (y[..., :5] * gas.cp(temp)).sum(-1) * 1e3
        acc *= (g_new[:, None, None] * vel / dz)[..., None]
        acc = construct_coefficient_matrix(acc, (y.shape + (1,), y.shape[:-1] + (1, 6)))
        scale = sp.diags_array(np.broadcast_to(row, y.shape).ravel(), format="csc")
        face_gas = dphi_v @ self.mean + dphi_g @ self.grad
        face_wall = dphi_v @ self.mean_wall + dphi_g @ self.grad_wall
        rate_col = np.zeros(y.shape + (2,))
        rate_col[..., 0] = 4 * n_scale / a * hold * vel + (self.div @ dphi_n.ravel()).reshape(y.shape)
        rate_col = self._per_case(rate_col.reshape(m, -1, 2))

        # wall: species leave the wall at the rate they are made, -N_i = nu_1i N1 + nu_2i N2; the heat that
        # enters is q (the enthalpies carry the heat of formation, so the heat of reaction is in it)
        w_row = np.tile(1 / np.r_[np.full(5, n_scale), 2e4], m)
        res_wall = phi[:, -1].copy()
        res_wall[:, :5] += ext @ NU
        res_wall[:, 5] += q
        res_wall = res_wall.ravel() * w_row
        dwall_rate = np.zeros((m, 6, 2))
        dwall_rate[:, :5] = NU.T * n_scale
        dwall_rate[..., 0] += dphi_n[:, -1]
        w_scale = sp.diags_array(w_row, format="csc")
        pick = w_scale @ self.at_wall

        # rate rows: equilibrium at the catalyst temperature in the coated part, no reaction before it
        deq_wall, deq_rate = np.zeros((m, 2, 6)), np.zeros((m, 2, 2))
        if coated:
            t_cat = wall[:, 5] * 1e3 - drop * rate[:, 0]
            res_rate = (np.log(wall[:, :5]) @ NU.T + np.array([2.0, 0.0]) * np.log(gas.p / 1e5) - gas.ln_k(t_cat))
            dk = gas.dln_k(t_cat)
            deq_wall[..., :5] = NU / wall[:, None, :5]
            deq_wall[..., 5] = -dk * 1e3
            deq_rate[..., 0] = dk * drop[:, None]
        else:
            res_rate = rate.copy()
            deq_rate[:] = np.eye(2)

        jac = lay.assemble([
            (scale @ (acc + self.div @ face_gas), "gas", "gas"), (scale @ (self.div @ face_wall), "gas", "wall"),
            (scale @ rate_col, "gas", "rate"), (pick @ face_gas, "wall", "gas"), (pick @ face_wall, "wall", "wall"),
            (w_scale @ self._per_case(dwall_rate), "wall", "rate"), (self._per_case(deq_wall), "rate", "wall"),
            (self._per_case(deq_rate), "rate", "rate")])
        return np.concatenate([cell.ravel(), res_wall, res_rate.ravel()]), jac

    @staticmethod
    def _per_case(blocks):
        """Block-diagonal matrix from ``(case, rows, cols)`` blocks."""
        m, n, k = blocks.shape
        return construct_coefficient_matrix(blocks, ((m, n, 1), (m, 1, k)))

    def _flux_at(self, z):
        """Wall heat flux at the middle ``z`` of a step (coat starts at 0)."""
        c, l_c = self.cases, self.tube.l_coat
        half = (l_c + c.l_bare) / 2
        return np.where(z > -c.l_bare, c.q * (1 + c.tilt * ((z + c.l_bare) / half - 1)), 0.0)

    def solve(self):
        """March to the end of the coat; returns ``self`` with the profiles as attributes.

        ``z`` (m, 0 at the start of the coat), ``x_cup`` and ``x_centre`` (conversion of the mixed gas and
        of the gas on the axis), ``t_wall`` (K), ``n1`` (mol/m2/s), each ``(step, case)``.
        """
        cs, lay, dz, m = self.cases, self.layout, self.dz, self.cases.m
        n_bare, n_coat = round(cs.l_bare.max() / dz), round(self.tube.l_coat / dz)
        u = np.zeros(lay.size)
        y, wall, rate = lay.view(u, "gas"), lay.view(u, "wall"), lay.view(u, "rate")
        y[..., :5], y[..., 5] = self.gas.feed, self.tube.t_in / 1e3
        wall[:, :5], wall[:, 5] = self.gas.feed, self.tube.t_in / 1e3 + 0.05
        g_m = self.g_feed.copy()
        out = []
        for k in range(n_bare + n_coat):
            coated = k >= n_bare
            q = self._flux_at((k + 0.5 - n_bare) * dz)
            old = (y.copy(), g_m.copy())
            bounds = None
            if coated:
                if k == n_bare:
                    self._first_guess(wall, rate, q)
                low = np.full(lay.size, -np.inf)
                lay.view(low, "wall")[:, :5] = 0.0
                bounds = (low, np.full(lay.size, np.inf))
            drop = np.where((k + 0.5 - n_bare) * dz >= cs.drop_from, cs.drop, 0.0)
            sol = newton(self._step, u, args=(old, q, coated, drop), tol=1e-8, maxfev=60, bounds=bounds, stagnation=True)
            if not sol.success:
                raise RuntimeError(f"step {k}: {sol.message}")
            self.newton_steps += sol.nit
            u = sol.x
            y, wall, rate = lay.view(u, "gas"), lay.view(u, "wall"), lay.view(u, "rate")
            g_m = old[1] + dz * 4 * rate[:, 0] * self.RATE / self.tube.radius
            x_cup = 1 - np.einsum("j,cj->c", self.weight, y[..., 0]) * g_m / (self.g_feed * self.gas.feed[0])
            axis, _ = compute_boundary_values(y, self.r_f, bc=self.bc[0], axis=1, bound_id=0)
            axis = axis.reshape(m, 6)
            x_ax = 1 - axis[:, 0] / (axis[:, 0] + axis[:, 3] + axis[:, 4])  # carbon balance on the axis
            out.append(((k + 1 - n_bare) * dz, x_cup, x_ax, wall[:, 5] * 1e3, rate[:, 0] * self.RATE))
        self.z = np.array([o[0] for o in out])
        self.x_cup, self.x_centre, self.t_wall, self.n1 = (np.array([o[j] for o in out]) for j in range(1, 5))
        self.y, self.wall, self.g_m = y.copy(), wall.copy(), g_m
        return self

    def _first_guess(self, wall, rate, q):
        """Start of the first coated step: a half-converted wall gas instead of the feed."""
        short = self.cases.l_bare < 0.025
        wall[:, :5] = np.where(short[:, None], [0.24, 0.48, 0.21, 0.002, 0.068], [0.15, 0.50, 0.28, 0.02, 0.05])
        wall[:, 5] = np.minimum(wall[:, 5], np.where(short, 0.68, 0.80))
        rate[:, 0] = 0.6 * q / 2.2e5 / self.RATE
        rate[:, 1] = 0.3 * rate[:, 0]

    def curve(self, which, last_cell=False):
        """:class:`GapCurve` through the cases ``which`` (a slice) of this march."""
        x, c = self.x_cup[-1][which], self.cases
        t_read = (self.y[:, -1, 5] * 1e3 if last_cell else self.t_wall[-1])[which]
        n1 = self.n1[-1][which]
        gap = t_read - c.drop[which] * n1 / self.RATE - np.array([self.gas.t_eq(v) for v in x])
        return GapCurve(x, gap, c.q[which], n1)

    def balances(self):
        """Relative gaps of the carbon and the enthalpy balance over the whole tube, per case."""
        a, feed = self.tube.radius, self.gas.feed
        cup = np.einsum("j,cjs->cs", self.weight, self.y[..., :5]) * self.g_m[:, None]
        carbon = (cup[:, 0] + cup[:, 3] + cup[:, 4]) / (self.g_feed * feed[0]) - 1
        h_out = np.einsum("j,cj->c", self.weight,
                          (self.y[..., :5] * self.gas.enthalpy(self.y[..., 5] * 1e3)).sum(-1)) * self.g_m
        h_in = self.g_feed * (feed @ self.gas.enthalpy(self.tube.t_in))
        heat = self.cases.q * 2 / a * (self.cases.l_bare + self.tube.l_coat)
        return carbon, (h_out - h_in) / heat - 1


def flux_for(gas, tube, flow, x, l_bare=0.05):
    """Heat flux (W/m2) that brings the feed to equilibrium at conversion ``x``: overall heat balance."""
    out = []
    for f, xi in zip(*np.broadcast_arrays(np.atleast_1d(flow), np.atleast_1d(x))):
        t = gas.t_eq(xi)
        _, w = gas.equilibrium(t)
        n = gas.feed + gas.feed[0] * (xi * NU[0] + w * NU[1])
        heat = n @ gas.enthalpy(t) - gas.feed @ gas.enthalpy(tube.t_in)
        out.append(molar_flow(f) * heat)
    return np.array(out) / (2 * np.pi * tube.radius * (tube.l_coat + np.asarray(l_bare)))


def graetz_limits():
    """Fully developed laminar tube flow with uniform wall flux and constant properties, in units of ``N a/D``.

    Returns wall minus mixed mean (11/24, so Sh = 48/11) and centre minus wall (3/4) by integration of the
    profile ``c(r) = r**2 - r**4/4`` that solves ``(1/r) d/dr(r dc/dr) = 4 (1 - r**2)``.
    """
    profile = np.polynomial.Polynomial([0, 0, 1, 0, -0.25])
    weight = np.polynomial.Polynomial([0, 4, 0, -4])  # 2 r u/u_mean
    mean = (profile * weight).integ()(1.0)
    return profile(1.0) - mean, abs(profile(0.0) - profile(1.0))


def graetz_errors(cells, plug=False):
    """Error of the discrete wall-minus-mean value of :func:`graetz_limits`, on the radial operators of :class:`March`.

    Solves ``(1/r) d/dr(r dc/dr) = 2 u/u_mean`` (unit radius, wall value 0, unit wall flux ``dc/dr = 1``) with
    ``construct_grad`` and ``construct_div`` (``nu = 1``) and returns ``mean wall minus mixed value - 11/24``
    for each number of cells. ``plug=True`` gives a flat velocity profile (its exact value is 1/4).
    """
    out = []
    for n in cells:
        r_f = np.linspace(0.0, 1.0, n + 1)
        grad, _, _ = construct_grad((n, 1), r_f, bc=({"a": 1, "b": 0, "d": 0}, {"a": 0, "b": 1, "d": 1}), axis=0,
                                    shapes_d=(None, (1, 1)))  # axis: dc/dr = 0; wall: c = 0
        div = construct_div((n, 1), r_f, nu=1, axis=0)  # nu = 1: cylindrical
        cum = r_f**2 / 2 if plug else r_f**2 - r_f**4 / 2
        velocity = np.diff(cum) / (np.diff(r_f**2) / 2)
        c = spsolve(sp.csc_array(div @ grad), 2 * velocity)
        out.append(-(np.diff(cum) / cum[-1]) @ c - (1 / 4 if plug else 11 / 24))
    return np.array(out)


def film_gap(gas, tube, flow, x, sherwood=48 / 11):
    """Film estimate of the gas-side gap (K): Maxwell-Stefan film of thickness ``2a/Sh``.

    The bulk gas has conversion ``x`` and is at equilibrium; the methane flux is uniform along the coat; the
    gas at the wall is at equilibrium at the wall temperature. The film is taken 10 K below the wall (the
    convention of the check table).
    """
    a = tube.radius
    t_b = gas.t_eq(x)
    y_b = gas.composition(x, gas.equilibrium(t_b)[1])
    n_ch4 = gas.feed[0] * molar_flow(flow) * x / (2 * np.pi * a * tube.l_coat)

    def residual(u):
        t_w = u[0] * 1e3
        n = n_ch4 * (NU[0] + u[1] * NU[1])
        t_f = t_w - 10.0
        inv = (1 - np.eye(5)) / (gas.d_binary * t_f**1.75)
        mat = np.diag(inv @ n) - n[:, None] * inv
        y_w = expm(-mat * 2 * a / sherwood / (gas.p / (R_GAS * t_f))) @ y_b
        return (NU @ np.log(y_w) + np.array([2.0, 0.0]) * np.log(gas.p / 1e5) - gas.ln_k(t_w))

    def with_jac(u):
        eps = 1e-6
        jac = np.stack([(residual(u + eps * e) - residual(u - eps * e)) / (2 * eps) for e in np.eye(2)], axis=1)
        return residual(u), jac

    sol = newton(with_jac, np.array([t_b * 1.02 / 1e3, 0.0]), tol=1e-11, damping="monotone", stagnation=True)
    if not sol.success:
        raise RuntimeError(f"film: {sol.message}")
    return sol.x[0] * 1e3 - t_b


class GapCurve:
    """Gas-side gap, heat flux and wall extent against conversion, for one flow and one set of options.

    The flux values are chosen from the overall heat balance so that the cases end near the wanted
    conversions; the curve through them is a cubic spline (logarithm of the gap).
    """

    def __init__(self, x, gap, q, n1):
        order = np.argsort(x)
        self.x = x[order]
        self._gap = CubicSpline(self.x, np.log(gap[order]))
        self._q, self._n1 = CubicSpline(self.x, q[order]), CubicSpline(self.x, n1[order])

    def _inside(self, x):
        x = np.asarray(x, float)
        if x.min() < self.x[0] - 1e-9 or x.max() > self.x[-1] + 1e-9:
            raise ValueError(f"conversion outside the computed range {self.x[0]:.3f} to {self.x[-1]:.3f}")
        return x

    def gap(self, x):
        """Wall temperature at the end of the coat minus the equilibrium temperature, K."""
        return np.exp(self._gap(self._inside(x)))

    def q(self, x):
        """Mean heat flux, W/m2."""
        return self._q(self._inside(x))

    def n1(self, x):
        """Methane flux to the wall at the end of the coat, mol/m2/s."""
        return self._n1(self._inside(x))


def gap_curves(gas, tube, sets, nr=20, dz=5e-3, plug=False, last_cell=False):
    """Solve all sets in one march and return one :class:`GapCurve` per set.

    Parameters
    ----------
    sets : list of (dict, sequence)
        Keyword arguments of :class:`Cases` (without ``q``) and the conversions near which the cases end.
    last_cell : bool
        Read the temperature from the last cell instead of the wall (a defect for the break table).
    """
    kw = {k: [] for k in Cases.NAMES}
    default = dict(f_d=1.0, lewis=1.0, l_bare=0.05, tilt=0.0, drop=0.0, drop_from=-np.inf)
    ends = [0]
    for opt, xs in sets:
        opt = {**default, **opt}
        for name, v in opt.items():
            kw[name] += [v] * len(xs)
        xs = np.asarray(xs, float)
        # at low diffusivity and high conversion the gas leaves far above equilibrium: a little more heat
        extra = 1 + 0.09 * opt["flow"] / 1700 * xs**6 * max(1 / opt["f_d"] - 1.4, 0.0)
        kw["q"] += list(flux_for(gas, tube, opt["flow"], xs, opt["l_bare"]) * extra)
        ends.append(ends[-1] + len(xs))
    run = March(gas, tube, Cases(**kw), nr=nr, dz=dz, plug=plug).solve()
    return [run.curve(slice(i, j), last_cell) for i, j in zip(ends, ends[1:])], run


def fit_line(gas, tube, z, x_line, reading, flow=1700.0, l_bare=0.05, fit_d=True, start=(18.0e3, 0.8), nr=12):
    """Least-squares fit of the heat flux and one factor on the diffusivities to a drawn conversion line.

    Parameters
    ----------
    z, x_line : array_like
        Position from the start of the coat (m, on the axial steps) and conversion (fraction).
    reading : str
        ``"x_centre"`` (gas on the axis) or ``"x_cup"`` (mixed gas).
    fit_d : bool
        Fit the diffusivity factor too; otherwise it stays at ``start[1]``.

    Returns
    -------
    dict
        ``q`` (W/m2), ``f_d``, ``rms`` and ``max`` in points of conversion.
    """
    index = np.round((np.asarray(z) + l_bare) / 5e-3).astype(int) - 1
    n_par = 2 if fit_d else 1
    step = 1e-3

    def study(p):
        trial = np.vstack([p] + [p + step * e for e in np.eye(2)[:n_par]])
        run = March(gas, tube, Cases(flow, np.exp(trial[:, 0]), f_d=np.exp(trial[:, 1]), l_bare=l_bare), nr=nr).solve()
        x = getattr(run, reading)[index]
        res = (x[:, 0] - x_line) * 100
        slope = (x[:, 1:] - x[:, :1]) * 100 / step
        return res, slope, np.sqrt(np.mean(res**2))

    p = np.log(np.array(start))
    res, slope, rms = study(p)
    for _ in range(15):  # Gauss-Newton; a step that does not lower the rms is halved
        dp = np.zeros(2)
        dp[:n_par] = np.linalg.lstsq(slope, -res, rcond=None)[0]
        dp *= min(1.0, 0.25 / np.abs(dp).max())
        new = study(p + dp)
        while new[2] > rms and np.abs(dp).max() > 1e-4:
            dp /= 2
            new = study(p + dp)
        gain = rms - new[2]
        if gain > 0:
            p, (res, slope, rms) = p + dp, new
        if gain < 1e-4 * rms or np.abs(dp).max() < 1e-4:
            return dict(q=np.exp(p[0]), f_d=np.exp(p[1]), rms=rms, max=np.abs(res).max())
    raise RuntimeError("the line fit did not converge")


# ---------------------------------------------------------------------------------------------------------
# Studies: each returns a dictionary of results; a defect of the break table enters through ``Config``.
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Everything a study can be rerun with; the defaults are the page's baseline."""

    pressure: float = ATM + 5.0e3
    f_d: float = 1.0  # factor on every diffusivity, on top of the scan
    plug: bool = False  # flat velocity in the pymrm route
    last_cell: bool = False  # wall temperature read from the last cell
    sherwood: float = 48 / 11
    tube: Tube = Tube()
    equal_flux: bool = False  # additivity test at equal heat flux instead of equal conversion
    shift: int = 0  # thermocouple list shifted by this many places
    swap_ladders: bool = False
    z_run: tuple = (66, 132, 264)  # axial steps actually run for the three levels of the z ladder
    swap_readings: bool = False
    drop_from: float = 0.28  # start of the extra resistance, m from the start of the coat: the end of the full coat
    coat_drop: bool = True  # False: no extra resistance behind the full coat in the 36 cm study
    rival_data: str = "measured"  # or "gas": the gas gaps at 0.4 times the diffusivities
    top: float = 0.0  # added to the measured exit temperatures at 1700 Nml/min, half of it at 1020, K
    eye_factor: float = 1.0  # factor on the approach temperatures read from the thesis


FLOWS = (1700, 1020, 340)
# conversions near which the cases end; the curves are splines through them
NODES = {1700: (0.57, 0.6114, 0.68, 0.7242, 0.78, 0.8222, 0.87),
         1020: (0.60, 0.6288, 0.69, 0.7561, 0.8222, 0.88, 0.925, 0.945),
         340: (0.565, 0.6114, 0.67, 0.7242, 0.7756, 0.8222, 0.8648, 0.90, 0.9317, 0.9565, 0.97, 0.98)}
NODES_LOW = {1700: (0.57, 0.66, 0.7561, 0.84, 0.91, 0.97), 1020: (0.60, 0.68, 0.7561, 0.8222, 0.89, 0.94),
             340: (0.565, 0.65, 0.7532, 0.83, 0.90, 0.95)}
BAND = (0.8, 1.0, 1.2)  # factors on the diffusivities: the range scanned (CHOSEN)
RIVAL = (0.3, 0.4, 0.6, 0.8, 1.0, 1.2)


class Studies:
    """The page's studies for one gas-property table and the paper's data.

    Parameters
    ----------
    shomate, volumes : see :class:`Gas`
    data : dict of pandas.DataFrame
        ``measured`` (Fig. 3D points), ``lines`` (Fig. 3D lines), ``wall`` (thermocouples of Fig. 3A), ``line_a``
        (model lines of Fig. 3A), ``check`` (check table).
    """

    def __init__(self, shomate, volumes, data):
        self.shomate, self.volumes, self.data = shomate, volumes, data
        self._curves, self._gas, self._runs = {}, {}, {}

    def gas(self, cfg):
        """Gas properties at the pressure of ``cfg`` (kept within the run)."""
        if cfg.pressure not in self._gas:
            self._gas[cfg.pressure] = Gas(self.shomate, self.volumes, pressure=cfg.pressure)
        return self._gas[cfg.pressure]

    def _once(self, key, make):
        """Result of ``make()``, computed once per run for a given key."""
        if key not in self._runs:
            self._runs[key] = make()
        return self._runs[key]

    def curves(self, cfg, factors, flows=FLOWS):
        """Gap curves ``{(factor, flow): GapCurve}``; sets already solved in this run are reused."""
        key = lambda f, flow: (cfg.pressure, cfg.tube, cfg.plug, cfg.last_cell, round(f * cfg.f_d, 6), flow)  # noqa: E731
        todo = [(f, flow) for f in factors for flow in flows if key(f, flow) not in self._curves]
        if todo:
            sets = [(dict(flow=flow, f_d=f * cfg.f_d), (NODES if f * cfg.f_d > 0.75 else NODES_LOW)[flow])
                    for f, flow in todo]
            out, _ = gap_curves(self.gas(cfg), cfg.tube, sets, plug=cfg.plug, last_cell=cfg.last_cell)
            self._curves.update({key(*t): c for t, c in zip(todo, out)})
        return {(f, flow): self._curves[key(f, flow)] for f in factors for flow in flows}

    def measured(self, cfg):
        """Measured gap to equilibrium per flow, sorted by conversion.

        Columns: conversion, gap, gap with both bars taken low, gap with both bars taken high, bar on T (K),
        slope of the equilibrium line times the bar on X (K).
        """
        gas, out = self.gas(cfg), {}
        for flow in FLOWS:
            d = self.data["measured"]
            d = d[d["flow_Nml_min"] == flow].sort_values("X_percent")
            x, bx = d["X_percent"].to_numpy() / 100, d["half_bar_X"].to_numpy() / 100
            t = d["T_exit_C"].to_numpy() + KELVIN + cfg.top * {1700: 1.0, 1020: 0.5, 340: 0.0}[flow]
            bt = d["half_bar_T"].to_numpy()
            eq, eq_hi, eq_lo = (np.array([gas.t_eq(v) for v in xs]) for xs in (x, x + bx, x - bx))
            out[flow] = np.array([x, t - eq, t - bt - eq_hi, t + bt - eq_lo, bt, (eq_hi - eq_lo) / 2]).T
        return out

    @staticmethod
    def rise(meas, curves, hi, lo, x):
        """Measured rise, its value with all bars closing it, and the gas rise per factor, at conversion ``x``."""
        at = lambda flow, j: np.interp(x, meas[flow][:, 0], meas[flow][:, j])  # noqa: E731
        gas = {f: curves[f, hi].gap(x) - curves[f, lo].gap(x) for f in {k[0] for k in curves}}
        return at(hi, 1) - at(lo, 1), at(hi, 2) - at(lo, 3), gas

    # ---- studies ----
    def equilibrium(self, cfg):
        """Drawn equilibrium line of Fig. 3D against the computed one, 55 to 99.5 % conversion."""
        gas = self.gas(cfg)
        d = self.data["lines"]
        d = d[(d["line"] == "equilibrium") & d["X_percent"].between(55, 99.5)]
        dev = [100 * gas.equilibrium(t + KELVIN)[0] - x for x, t in zip(d["X_percent"], d["T_C"])]
        return dict(eq_line_gap=np.abs(dev).max(), eq_line_points=len(dev))

    def shares(self, cfg, table=True):
        """The rise with flow at equal conversion, measured and by gas diffusion; S1 and S2."""
        meas = self.measured(cfg)
        cur = self.curves(cfg, BAND, FLOWS if table else (1700, 340))
        r = {"meas": meas}
        x0 = meas[1700][1, 0]
        x_hi = meas[1020][1, 0]
        x_all = [*meas[1700][:, 0], *meas[1020][:3, 0]]
        x_low = sorted(v for v in x_all if v <= x_hi + 1e-12)

        def share(x, factor=1.0, corner=False):
            m, m_low, gas = self.rise(meas, cur, 1700, 340, x)
            return gas[factor] / (m_low if corner else m)

        r["share"] = share
        for tag, x in (("61", x_low[0]), ("63", x_low[1]), ("72", x0), ("76", x_hi), ("82", meas[1020][2, 0]),
                       ("85", meas[1700][2, 0])):
            m, _, gas = self.rise(meas, cur, 1700, 340, x)
            r.update({f"rise_meas_{tag}": m, f"rise_gas_{tag}": gas[1.0], f"share_{tag}": share(x),
                      f"share_{tag}_low_d": share(x, 0.8), f"share_{tag}_high_d": share(x, 1.2),
                      f"corner_{tag}": share(x, 0.8, True)})
        scan = np.linspace(x_low[0], x_hi, 151)
        r["s1_largest"] = max(share(scan).max(), max(share(np.array(x_low))))
        r["s2_largest"] = max(share(scan, 0.8, True).max(), max(share(np.array(x_low), 0.8, True)))
        r["share_smallest"] = share(scan).min()
        r["gap_meas_72"], r["gap_gas_72"] = meas[1700][1, 1], cur[1.0, 1700].gap(x0)
        if table:
            rows = []
            for hi, lo in ((1700, 340), (1020, 340), (1700, 1020)):
                xs = sorted({*meas[hi][:, 0], *meas[lo][:, 0], *(meas[1020][:, 0] if hi == 1700 else ())})
                for x in xs:
                    if all(meas[f][0, 0] - 1e-12 <= x <= meas[f][-1, 0] + 1e-12 for f in (hi, lo)):
                        m, m_low, g = self.rise(meas, cur, hi, lo, x)
                        rows.append((hi, lo, x, m, g[1.0], g[1.0] / m, g[0.8] / m, g[1.2] / m, g[0.8] / m_low))
            r["rows"] = rows = np.array(rows)
            low = rows[:, 2] <= x_hi + 1e-12
            for tag, hi, lo in (("mid_low", 1020, 340), ("high_mid", 1700, 1020)):
                s = rows[low & (rows[:, 0] == hi) & (rows[:, 1] == lo)]
                r.update({f"{tag}_min": s[:, 5].min(), f"{tag}_max": s[:, 5].max(), f"{tag}_corner": s[:, 8].max()})
            r["points"] = [(f, p[0], p[1], p[4], p[5], *(float(cur[k, f].gap(p[0])) for k in (1.0, 0.8, 1.2)))
                           for f in FLOWS for p in meas[f]]
            r["curves"] = cur
            for name, level, args in (("x_third", 1 / 3, (1.0, False)), ("x_corner_half", 1 / 2, (0.8, True)),
                                      ("x_low_d_half", 1 / 2, (0.8, False))):
                root = find_roots(lambda x: float(share(x, *args)) - level, x_low[0], meas[1700][2, 0])["roots"]
                if len(root) != 1:
                    raise RuntimeError(f"{name}: {len(root)} roots")
                r[name] = root[0]
        return r

    def _gap_of_factor(self, cfg, points):
        """Function ``f -> gas gaps at the points`` for one factor ``f`` on the diffusivities."""
        cur = self.curves(cfg, RIVAL)
        ln_f = np.log(RIVAL)
        table = np.array([[np.log(cur[f, flow].gap(x)) for f in RIVAL] for flow, x in points])
        spline = CubicSpline(ln_f, table, axis=1)
        return lambda f: np.exp(spline(np.log(f)))

    def rival(self, cfg):
        """All of the gap is gas diffusion: one factor on the diffusivities refitted (S3)."""
        meas = self.measured(cfg)
        r = {}
        for tag, top, flows in (("83", 0.83, FLOWS), ("90", 0.90, FLOWS), ("two", 0.83, (1700, 340))):
            pts = [(f, *p) for f in flows for p in meas[f] if p[0] < top]
            model = self._gap_of_factor(cfg, [(p[0], p[1]) for p in pts])
            y, bar, bar_x = (np.array([p[j] for p in pts]) for j in (2, 5, 6))
            if cfg.rival_data == "gas":
                y = model(0.4)
            for kind in ("", "_shift"):
                def cost(f, sig=bar):
                    d = model(f) - y
                    b = (d / sig**2).sum() / (1 / sig**2).sum() if kind else 0.0
                    return d - b, b, sig
                chi = lambda f, sig=bar: np.sqrt(np.mean((cost(f, sig)[0] / sig) ** 2))  # noqa: E731
                f, edge = _minimum(chi, RIVAL[0], RIVAL[-1])
                d, b, _ = cost(f)
                r.update({f"rival_{tag}{kind}_f": f, f"rival_{tag}{kind}_chi": chi(f), f"rival_{tag}{kind}_offset": -b,
                          f"rival_{tag}{kind}_rms": np.sqrt(np.mean(d**2)), f"rival_{tag}{kind}_edge": edge,
                          f"rival_{tag}{kind}_n": len(pts)})
                if not kind:
                    wide = np.hypot(bar, bar_x)
                    f2, _ = _minimum(lambda v: chi(v, wide), RIVAL[0], RIVAL[-1])
                    r[f"rival_{tag}_chi_wide"], r[f"rival_{tag}_f_wide"] = chi(f2, wide), f2
                    r[f"rival_{tag}_chi_as_is"] = chi(1.0)
                    r[f"rival_{tag}_residuals"] = [(p[0], p[1], v) for p, v in zip(pts, d)]
        # factors on D at which the share of the rise reaches one third and one half
        for tag, x in (("72", meas[1700][1, 0]), ("76", meas[1020][1, 0])):
            gap = self._gap_of_factor(cfg, [(1700, x), (340, x)])
            rise = self.rise(meas, self.curves(cfg, (1.0,)), 1700, 340, x)[0]
            for name, level in ((f"f_half_{tag}", 0.5), (f"f_third_{tag}", 1 / 3)):
                root = find_roots(lambda f: float(-np.diff(gap(f))[0]) / rise - level, RIVAL[0], RIVAL[-1])["roots"]
                if len(root) != 1:
                    raise RuntimeError(f"{name}: {len(root)} roots")
                r[name] = root[0]
        return r

    def split(self, cfg):
        """Is the split additive? A catalyst-side drop of 25 and 50 K added at 1700 Nml/min (S4)."""
        gas, x = self.gas(cfg), self.data["measured"].query("flow_Nml_min == 1700")["X_percent"].sort_values().iloc[1] / 100
        drops = (0.0, 25.0, 50.0)
        near = (0.69, 0.7242, 0.76, 0.80)
        cur, _ = gap_curves(gas, cfg.tube, [(dict(flow=1700, f_d=cfg.f_d, drop=c), near) for c in drops])
        part = np.array([float(c.gap(x)) for c in cur])
        total = part + np.array(drops) * np.array([float(c.n1(x)) for c in cur]) / March.RATE
        if cfg.equal_flux:  # the same heat flux: the conversion falls, the reference temperature stays
            q = float(cur[0].q(x))
            run = March(gas, cfg.tube, Cases(1700, np.full(3, q), drop=drops)).solve()
            part = run.t_wall[-1] - np.array(drops) * run.n1[-1] / March.RATE - gas.t_eq(x)
        return dict(split_change=np.abs(part - part[0]).max(), split_gas=part, split_total=total)

    def residual(self, cfg):
        """Gas part at the thermocouple with an extra resistance behind the full coat, at the second conversion.

        The tube is 32 cm long (the full coat and 4 cm of residual layer up to the last thermocouple). A
        catalyst-side drop, uniform from ``cfg.drop_from`` on, is fitted at 1700 and at 340 Nml/min so that the
        calculated total gap equals the measured one.
        """
        gas, meas = self.gas(cfg), self.measured(cfg)
        x = meas[1700][1, 0]
        tube = replace(cfg.tube, l_coat=0.32)
        flows = (1700, 340)
        target = np.array([np.interp(x, meas[f][:, 0], meas[f][:, 1]) for f in flows])

        def solve(drops):
            cur, _ = gap_curves(gas, tube, [(dict(flow=f, f_d=cfg.f_d, drop=d, drop_from=cfg.drop_from),
                                             (0.71, 0.76, 0.82)) for f, d in zip(flows, drops)], nr=12)
            part = np.array([float(c.gap(x)) for c in cur])
            flux = np.array([float(c.n1(x)) for c in cur])
            return part, part + drops * flux / March.RATE, flux

        d0, d1 = np.array([66.0, 20.0]), np.array([76.0, 21.0])  # first trial drops, K
        miss0 = solve(d0)[1] - target
        for _ in range(8):
            part, total, flux = solve(d1)
            miss1 = total - target
            if np.abs(miss1).max() < 1e-3:
                break
            slope = (miss1 - miss0) / (d1 - d0)
            d0, miss0, d1 = d1, miss1, d1 - miss1 / slope
        else:
            raise RuntimeError("the fit of the extra resistance did not converge")
        rise = part[0] - part[1]
        return dict(residual_gas_1700=part[0], residual_gas_340=part[1], residual_rise=rise,
                    residual_share=rise / (target[0] - target[1]), residual_drop_1700=d1[0],
                    residual_drop_340=d1[1], residual_flux_1700=flux[0])

    def coat(self, cfg):
        """Measured gap and gas part at 36 cm, inside the full coat, in the run of Fig. 3A (1700 Nml/min, 85.0 %).

        The 32 cm tube with the catalyst-side drop behind the full coat. Drop and heat flux are chosen so that
        the tube ends at the third measured conversion with the measured exit temperature; the conversion at
        36 cm then follows from the heat balance. Diffusivities as they are, 0.8 and 1.2 times.
        """
        gas, meas = self.gas(cfg), self.measured(cfg)
        x_end, target = meas[1700][2, 0], meas[1700][2, 1]
        tube = replace(cfg.tube, l_coat=0.32)
        f_d = cfg.f_d * np.array([1.0, 0.8, 1.2])

        def solve(drops):
            cur, _ = gap_curves(gas, tube, [(dict(flow=1700, f_d=f, drop=d, drop_from=cfg.drop_from),
                                             (0.83, 0.88, 0.93)) for f, d in zip(f_d, drops)], nr=12)
            total = np.array([float(c.gap(x_end)) + d * float(c.n1(x_end)) / March.RATE for c, d in zip(cur, drops)])
            return total - target, np.array([float(c.q(x_end)) for c in cur])

        d1 = np.zeros(3)
        if cfg.coat_drop:
            d0, d1 = np.full(3, 70.0), np.full(3, 85.0)  # first trial drops, K
            miss0, _ = solve(d0)
            for _ in range(8):
                miss1, q = solve(d1)
                if np.abs(miss1).max() < 1e-2:
                    break
                d0, miss0, d1 = d1, miss1, d1 - miss1 * (d1 - d0) / (miss1 - miss0)
            else:
                raise RuntimeError("the fit of the drop behind the coat did not converge")
        else:
            _, q = solve(d1)
        run = March(gas, tube, Cases(1700, q, f_d=f_d, drop=d1, drop_from=cfg.drop_from), nr=12).solve()
        k = int(np.argmin(np.abs(run.z - 0.25)))  # 36 cm: the coat starts at 11 cm
        w = self.data["wall"]
        t_meas = w["T_wall_C"].to_numpy()[np.abs(w["z_cm"] - 36.0).to_numpy().argmin()] + KELVIN
        t_eq = np.array([gas.t_eq(v) for v in run.x_cup[k]])
        gap, part = t_meas - t_eq, run.t_wall[k] - t_eq
        return dict(coat_gap=gap[0], coat_gas=part[0], coat_share=part[0] / gap[0],
                    coat_share_low_d=part[1] / gap[1], coat_share_high_d=part[2] / gap[2], coat_drop_fit=d1[0],
                    coat_x=run.x_cup[k, 0])

    def position(self, cfg):
        """The 1700 Nml/min, 85 % point of Fig. 3D against the thermocouples of Fig. 3A."""
        t = self.data["measured"].query("flow_Nml_min == 1700")["T_exit_C"].max()
        w = self.data["wall"]
        read = lambda z: w["T_wall_C"].to_numpy()[np.abs(w["z_cm"] - z).to_numpy().argmin() + cfg.shift]  # noqa: E731
        la = self.data["line_a"]  # the authors' model, drawn in Fig. 3A; the lines are sampled every 0.5 cm
        eq = lambda z: la["T_equilibrium_C"].to_numpy()[np.abs(la["z_cm"] - z).to_numpy().argmin() + cfg.shift]  # noqa: E731
        eq_rise = eq(43) - eq(39)
        return dict(pos_43=abs(t - read(43)), pos_39=t - read(39), eq_rise_4cm=eq_rise, gap_meas_85=self.measured(cfg)[1700][2, 1])

    def by_eye(self, cfg):
        """Measured gaps against the approach temperatures read by eye from Fig. 6.2 of the thesis."""
        meas, d, out = self.measured(cfg), self.data["eye"], []
        for r in d[d["quantity"] == "approach_K"].itertuples():
            m = meas[r.flow_Nml_min]
            k = np.abs(m[:, 0] - r.X_percent / 100).argmin()
            read = r.value * cfg.eye_factor
            out.append((r.flow_Nml_min, 100 * m[k, 0], m[k, 1], read, read - m[k, 1]))
        e = np.array(out)
        x = meas[1700][1, 0]
        lo, hi = (e[e[:, 0] == f] for f in (340, 1700))
        rise = hi[np.abs(hi[:, 1] / 100 - x).argmin(), 3] - np.interp(100 * x, lo[:, 1], lo[:, 3])
        used = e[e[:, 1] < 83]
        t = d[d["quantity"] == "last_thermocouple_C"]
        last = []
        for r in t.itertuples():
            m = meas[r.flow_Nml_min]
            k = np.abs(m[:, 0] - r.X_percent / 100).argmin()
            last.append((r.flow_Nml_min, 100 * m[k, 0], m[k, 1] + self.gas(cfg).t_eq(m[k, 0]) - KELVIN, r.value))
        return dict(eye_last=last, eye_last_worst=max(abs(v[3] - v[2]) for v in last), eye=out, eye_worst=np.abs(e[:, 4]).max(), eye_used=np.abs(used[:, 4]).max(), eye_rise_72=rise)

    def balance(self, cfg):
        """Largest relative gaps of the carbon and the enthalpy balance of one march at the three flows."""
        q = flux_for(self.gas(cfg), cfg.tube, FLOWS, 0.7242)
        carbon, heat = March(self.gas(cfg), cfg.tube, Cases(FLOWS, q)).solve().balances()
        return dict(carbon=np.abs(carbon).max(), heat=np.abs(heat).max())

    def line_a(self, cfg):
        """The conversion line of Fig. 3A as gas on the axis or as mixed gas, heat flux and D refitted in both."""
        gas, d = self.gas(cfg), self.data["line_a"]
        d = d[d["z_cm"].between(11.5, 39.0)]
        z, x = (d["z_cm"].to_numpy() - 11.0) / 100, d["X_model_percent"].to_numpy() / 100
        start = {"x_centre": (18.3e3, 0.75), "x_cup": (16.5e3, 0.3)}  # each found by a scan of heat flux and factor
        fit = lambda reading: self._once(  # noqa: E731
            ("line", cfg.pressure, cfg.tube, reading), lambda: fit_line(gas, cfg.tube, z, x, reading, start=start[reading]))
        a, b = (fit(n) for n in (("x_cup", "x_centre") if cfg.swap_readings else ("x_centre", "x_cup")))
        return dict(line_centre=a["rms"], line_cup=b["rms"], line_centre_f=a["f_d"], line_cup_f=b["f_d"],
                    line_centre_q=a["q"], line_points=len(z))

    ROUTE = ((1700, (0.58, 0.6114, 0.67, 0.7242, 0.78), ("61.1", "72.4")),
             (1020, (0.60, 0.6288, 0.69, 0.7561, 0.8222, 0.86), ("62.9", "75.6", "82.2")))

    def route(self, cfg):
        """Gas gap, flux and wall extent extrapolated in both grids, for the ``gas_*`` rows of the check table."""
        gas = self.gas(cfg)

        def solve(nr, dz):
            cur, _ = gap_curves(gas, cfg.tube, [(dict(flow=f, f_d=cfg.f_d), xs) for f, xs, _ in self.ROUTE],
                                nr=nr, dz=dz, plug=cfg.plug, last_cell=cfg.last_cell)
            out = {}
            for (flow, _, labels), c in zip(self.ROUTE, cur):
                d = self.data["measured"].query(f"flow_Nml_min == {flow}")["X_percent"].to_numpy()
                for lab in labels:
                    x = d[np.abs(d - float(lab)).argmin()] / 100
                    for name, fn in (("gap", c.gap), ("q", c.q), ("N1", c.n1)):
                        out[f"gas_{name}_{flow}_{lab}"] = float(fn(x))
            return out

        base, fine_r, fine_z = solve(20, 5e-3), solve(40, 5e-3), solve(20, 2.5e-3)
        # order 1 in z; the radial correction is added as the plain difference (it is 1e-4 of the gap)
        rows = {k: base[k] + (fine_r[k] - base[k]) + 2 * (fine_z[k] - base[k]) for k in base}
        ref = self.data["check"]
        gaps = [abs(v / ref[k] - 1) for k, v in rows.items() if k.startswith("gas_gap")]
        return dict(route_rows=rows, route_gap=max(gaps))

    def _ladder_gap(self, cfg, nr, nz):
        """Gas gap at 1700 Nml/min and the second conversion on ``nr`` radial cells and ``nz`` axial steps."""
        gas, x = self.gas(cfg), self.data["measured"].query("flow_Nml_min == 1700")["X_percent"].sort_values().iloc[1] / 100
        length = cfg.tube.l_coat + 0.05
        _, run = self._once(("ladder", cfg.pressure, cfg.tube, cfg.plug, cfg.f_d, nr, nz), lambda: gap_curves(
            gas, cfg.tube, [(dict(flow=1700, f_d=cfg.f_d), (0.70, 0.7242, 0.75))], nr=nr, dz=length / nz, plug=cfg.plug))
        return float(run.curve(slice(None), cfg.last_cell).gap(x))

    def radial(self, cfg):
        """Ladder in r of the gas gap, self-convergence on 10, 20 and 40 cells."""
        r = observed_orders(lambda n: self._ladder_gap(cfg, n, 66), (10, 20, 40))
        return dict(order_r=r["orders"][0], ladder_r=r["values"], radial_spread=np.ptp(r["values"]) / r["values"][-1])

    def orders(self, cfg):
        """Ladders in z and in r of the gas gap, self-convergence."""
        z = observed_orders(lambda n: self._ladder_gap(cfg, 20, dict(zip((66, 132, 264), cfg.z_run))[n]), (66, 132, 264))
        out = dict(order_z=z["orders"][0], ladder_z=z["values"], limit_z=float(z["extrapolated"]),
                   grid_error=abs(z["values"][0] / float(z["extrapolated"]) - 1), **self.radial(cfg))
        if cfg.swap_ladders:
            out["order_z"], out["order_r"] = out["order_r"], out["order_z"]
        return out

    def linear(self, cfg):
        """The radial operators alone against the exact laminar value 11/24, and the expansion of their error."""
        cells = (5, 6, 7, 8, 9, 10, 11, 12, 14, 20, 40, 80, 160, 320)
        lin = dict(zip(cells, graetz_errors(cells, cfg.plug)))
        h = 1 / np.array(cells)
        expansion = h**2 / 24 - 3 * h**3 / 8 + h**4 / 6 + h**6 / 12
        return dict(lin_cells=min(lin, key=lambda n: abs(lin[n]) if n <= 20 else np.inf),
                    lin_order_80=np.log2(lin[40] / lin[80]), lin_order_160=np.log2(lin[80] / lin[160]),
                    lin_order_320=np.log2(lin[160] / lin[320]), lin_errors=lin,
                    lin_expansion_gap=np.abs(np.array(list(lin.values())) - expansion).max())

    def film(self, cfg):
        """The film estimate against the tube model, at the points and for the rise with flow."""
        gas, cur, meas = self.gas(cfg), self.curves(cfg, (1.0,)), self.measured(cfg)
        x1, x2, x3 = meas[1700][:, 0]
        y1, y2 = meas[1020][:2, 0]
        est = lambda flow, x: film_gap(gas, cfg.tube, flow, x, cfg.sherwood)  # noqa: E731
        err = lambda flow, x: est(flow, x) / float(cur[1.0, flow].gap(x)) - 1  # noqa: E731
        four = [err(1700, x1), err(1020, y1), err(1700, x2), err(1020, y2)]
        rise = lambda x: ((est(1700, x) - est(340, x))  # noqa: E731
                          / float(cur[1.0, 1700].gap(x) - cur[1.0, 340].gap(x)) - 1)
        scan = [(f, x, err(f, x)) for f in FLOWS for x in np.linspace(max(x1, meas[f][0, 0]), y2, 4)]
        return dict(film_worst=np.abs(four).max(), film_errors=four, film_error_85=err(1700, x3), film_scan=scan,
                    film_scan_worst=max(abs(e[2]) for e in scan),
                    film_rise_61=rise(x1), film_rise_72=rise(x2), film_rise_85=rise(x3))

    def film_limits(self, cfg):
        """Where the film estimate is off: a longer bare wall on this tube, and a wider tube at 5 bar."""
        gas, x = self.gas(cfg), self.measured(cfg)[1700][1, 0]
        gas5 = Gas(self.shomate, self.volumes, pressure=5.0e5, feed=(0.24, 0.72, 0.04, 0.0, 0.0))
        tube5 = Tube(d_outer=10e-3, wall=0.5e-3, coat=50e-6, l_coat=0.60)
        cur5, _ = self._once(("film5bar",), lambda: gap_curves(
            gas5, tube5, [(dict(flow=6000, l_bare=0.10), (0.51, 0.55, 0.59))], nr=12, dz=1e-2))
        return dict(film_low_5bar=1 - film_gap(gas5, tube5, 6000, 0.55, cfg.sherwood) / float(cur5[0].gap(0.55)))

    def sensitivity(self, cfg):
        """Gas part of the rise 340 to 1700 at the second conversion for the other choices of the page."""
        gas, meas = self.gas(cfg), self.measured(cfg)
        x = meas[1700][1, 0]
        m = meas[1700][1, 1] - np.interp(x, meas[340][:, 0], meas[340][:, 1])
        near = (0.70, 0.7242, 0.75)
        options = [("baseline", {}), ("bare heated wall 1 cm", dict(l_bare=0.01)), ("bare heated wall 10 cm", dict(l_bare=0.10)),
                   ("Lewis number 0.5", dict(lewis=0.5)), ("Lewis number 2", dict(lewis=2.0)),
                   ("heat flux rising 10 %", dict(tilt=0.1)), ("heat flux falling 10 %", dict(tilt=-0.1)),
                   ("heat flux rising 20 %", dict(tilt=0.2)), ("heat flux falling 20 %", dict(tilt=-0.2))]
        long = replace(cfg.tube, l_coat=0.32)
        out = []
        for tube, opts in ((cfg.tube, options), (long, [("active length 32 cm", {})])):
            cur, _ = self._once(("sens", cfg.pressure, tube), lambda: gap_curves(
                gas, tube, [(dict(flow=f, **o), near) for _, o in opts for f in (1700, 340)], nr=12))
            for j, (name, _) in enumerate(opts):
                hi, lo = (float(cur[2 * j + k].gap(x)) for k in (0, 1))
                out.append((name, hi, lo, hi - lo, (hi - lo) / m))
        s = [o[4] for o in out]
        r = dict(sens=out, sens_min=min(s), sens_max=max(s))
        bare10 = next(o[1] for o in out if o[0] == "bare heated wall 10 cm")  # its gas gap at 1700 Nml/min
        r["film_bare10"] = film_gap(gas, cfg.tube, 1700, x, cfg.sherwood) / bare10 - 1
        low = meas[1700][1, 2] - np.interp(x, meas[340][:, 0], meas[340][:, 3])  # all bars closing the rise
        combos = (("tilt", "heat flux rising 20 % and D ×0.8", dict(tilt=0.2)),
                  ("three", "the same and bare heated wall 1 cm", dict(tilt=0.2, l_bare=0.01)))
        cur, _ = self._once(("combo", cfg.pressure, cfg.tube), lambda: gap_curves(
            gas, cfg.tube, [(dict(flow=f, f_d=0.8, **o), near) for *_, o in combos for f in (1700, 340)], nr=12))
        r["combos"] = []
        for j, (tag, name, _) in enumerate(combos):
            rise = float(cur[2 * j].gap(x) - cur[2 * j + 1].gap(x))
            r.update({f"combo_{tag}": rise / m, f"combo_{tag}_bars": rise / low})
            r["combos"].append((name, rise, rise / m, rise / low))
        return r


def _minimum(fun, lo, hi, n=61):
    """Bounded minimum of ``fun`` on ``[lo, hi]`` (log scan, then golden section); also: is it at an end."""
    grid = np.geomspace(lo, hi, n)
    val = np.array([fun(v) for v in grid])
    turns = np.count_nonzero(np.diff(np.sign(np.diff(val))) != 0)
    if turns > 1:
        raise RuntimeError(f"{turns} turning points in the scan")
    k = int(val.argmin())
    if k in (0, n - 1):
        return grid[k], True
    sol = minimize_scalar(fun, bounds=(grid[k - 1], grid[k + 1]), method="bounded", options={"xatol": 1e-8})
    return sol.x, False
