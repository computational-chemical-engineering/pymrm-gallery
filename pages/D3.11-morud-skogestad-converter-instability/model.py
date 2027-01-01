"""Three-bed ammonia converter with a feed-effluent preheater (Morud and Skogestad, 1998).

One interface, two discretisations. A discretisation supplies the residual and the exact
Jacobian of the reactor that is open at the preheater; :class:`OpenReactor` closes the loop,
follows the upper steady state and finds the pressure below which it is unstable to small
disturbances and the pressure at which it disappears. :class:`Converter` is the finite-volume model with pymrm,
:class:`Collocation` a spectral second route. :func:`march_limits` treats zero dispersion with
an initial value solver.

The state of every model has the shape ``(points, 3 beds, 2 fields)`` with the fields T/100 K
and c (mass fraction of ammonia).
"""

from dataclasses import dataclass, replace

import numpy as np
import pymrm as mrm
from numpy.polynomial import legendre
from pymrm.checks import find_roots
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import fsolve, least_squares

TS = 100.0  # K, scale of the temperature unknown


@dataclass(frozen=True)
class Data:
    """Printed inputs (appendix p. 895, kinetics p. 890) and the constants the paper does not print."""

    cpg: float = 3500.0  # J/(kg K), gas
    cpc: float = 1100.0  # J/(kg K), catalyst
    dh: float = 2.7e6  # J/kg NH3, minus the heat of reaction
    rho: float = 2200.0  # kg/m3, catalyst bulk density
    volumes: tuple = (6.69, 9.63, 15.2)  # m3
    flows: tuple = (127.0, 58.0, 35.0, 32.0)  # t/h: preheater, quench 1, 2, 3
    feed: tuple = (0.0417, 0.2396, 0.7187)  # mole fractions NH3, N2, H2
    gamma: tuple = (5.6e-4, 4.6e-4, 3.3e-4)  # (bed lengths)^2/s
    eps: float = 0.629  # preheater efficiency
    ua: tuple = (536.0, 283.0)  # W/(m2 K), m2
    k1: float = 1.79e4  # Eq. 8
    k2: float = 2.57e16  # Eq. 9
    e1: float = 87090.0  # J/mol
    e2: float = 198464.0  # J/mol
    f: float = 4.75  # activity factor
    tf_c: float = 250.0  # deg C, feed
    gas_r: float = 8.314  # J/(mol K), CHOSEN
    zero_c: float = 273.15  # K, CHOSEN
    fixed_moles: bool = False  # True: total moles constant, the volume contraction left out

    @property
    def tf(self):
        """Feed temperature, K."""
        return self.tf_c + self.zero_c

    @property
    def bed_flow(self):
        """Gas flow through each bed, kg/s."""
        return np.cumsum(self.flows)[1:] / 3.6

    @property
    def mix(self):
        """Fraction of each bed's inlet flow that comes from upstream (the rest is quench)."""
        total = np.cumsum(self.flows)
        return total[:3] / total[1:]

    @property
    def a(self):
        """Catalyst mass over gas flow of each bed, s."""
        return np.array(self.volumes) * self.rho / self.bed_flow

    @property
    def tau(self):
        """Transit time 1/u of the temperature wave through each bed (Eq. 5), s."""
        return self.a * self.cpc / self.cpg

    @property
    def rise(self):
        """Temperature rise per unit mass fraction, K."""
        return self.dh / self.cpg

    @property
    def molar_mass(self):
        """Mean molar mass of the feed, kg/kmol."""
        return float(np.dot(self.feed, (17.0, 28.0, 2.0)))

    @property
    def c0(self):
        """Ammonia mass fraction of the feed."""
        return 17.0 * self.feed[0] / self.molar_mass

    @property
    def ntu(self):
        """Transfer units of the preheater."""
        return self.ua[0] * self.ua[1] / (self.flows[0] / 3.6 * self.cpg)

    @property
    def eps_from_ntu(self):
        """Preheater efficiency from the printed U, A and flows (appendix formula)."""
        c = self.flows[0] / sum(self.flows)
        e = np.exp(-self.ntu * (1 - c))
        return (1 - e) / (1 - c * e)


def closing(data=Data()):
    """Return the inputs with R = 8.31, 0 C = 273 K and the efficiency from the printed U and A."""
    return replace(data, gas_r=8.31, zero_c=273.0, eps=data.eps_from_ntu)


def rate(temp, c, p, d):
    """Rate of Eqs. 7 to 9 in kg NH3/(kg cat s), with its derivatives.

    Parameters
    ----------
    temp, c : numpy.ndarray
        Temperature in K and ammonia mass fraction.
    p : float
        Pressure, bar.
    d : Data
        Inputs.

    Returns
    -------
    tuple
        ``r, dr/dT, dr/dc, dr/dp``.
    """
    x = (c - d.c0) / 17.0
    mol = d.molar_mass
    n1, n2, n3 = d.feed[0] / mol + x, d.feed[1] / mol - x / 2, d.feed[2] / mol - 1.5 * x
    if np.min(n1) <= 0 or np.min(n3) <= 0 or np.min(temp) <= 0:
        raise FloatingPointError("composition outside the physical range")  # newton shortens its step
    s = 1 / mol if d.fixed_moles else n1 + n2 + n3
    v = 0.0 if d.fixed_moles else 1.0  # -ds/dx
    unit = d.f * 34.0 / (d.rho * 3600.0)
    q, h = p / s, np.sqrt(n3)
    fwd = unit * d.k1 * np.exp(-d.e1 / (d.gas_r * temp)) * q * np.sqrt(q) * n2 * n3 * h / n1
    rev = unit * d.k2 * np.exp(-d.e2 / (d.gas_r * temp)) / np.sqrt(q) * n1 / (n3 * h)
    dt = (fwd * d.e1 - rev * d.e2) / (d.gas_r * temp**2)
    dc = (fwd * (1.5 * v / s - 0.5 / n2 - 2.25 / n3 - 1 / n1) - rev * (1 / n1 + 2.25 / n3 - 0.5 * v / s)) / 17.0
    return fwd - rev, dt, dc, (1.5 * fwd + 0.5 * rev) / p


class SolveError(RuntimeError):
    """A steady state or a limit was not found."""


def one_root(fun, lo, hi, n_scan, xtol=1e-11):
    """Return the only root of ``fun`` on ``[lo, hi]``; raise when there is none or more than one."""
    found = find_roots(fun, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(found["roots"]) != 1 or len(found["failed"]):
        raise SolveError(f"{len(found['roots'])} roots, failed at {found['failed']} on [{lo}, {hi}]")
    return found["roots"][0]


class OpenReactor:
    """Steady states, linear response and limits, given ``open_system`` of a discretisation.

    ``open_system(y, p, ti)`` returns the residual ``R`` of the reactor with a fixed
    preheater outlet temperature ``ti``, its Jacobian ``K`` and its derivative ``r_p`` with
    respect to the pressure and ``b`` with respect to ``ti``. ``out`` is the row that reads the outlet temperature from ``y``, and ``mass`` the
    coefficient of the time derivatives (zero for algebraic rows).
    """

    def __init__(self, data, z):
        self.d, self.z = data, z
        self.shape = (z.size, 3, 2)
        self.size = 6 * z.size
        self.states = []

    # ---- helpers for the discretisations
    def inlet_matrices(self, out_t, out_c):
        """Return the linear map from the state to the inlet values of T and c, and its constant part.

        ``out_t`` and ``out_c`` hold one row per bed that reads the bed outlet.
        """
        d, mix = self.d, self.d.mix
        m_t, m_c = np.zeros((3, self.size)), np.zeros((3, self.size))
        m_t[1:] = mix[1:, None] * out_t[:2]
        m_c[1:] = mix[1:, None] * out_c[:2]
        return m_t, m_c, (1 - mix) * d.tf, (1 - mix) * d.c0 + np.array([mix[0], 0, 0]) * d.c0

    def preheat(self, to):
        """Eq. 6: preheater outlet temperature from the reactor outlet temperature, K."""
        return self.d.eps * to + (1 - self.d.eps) * self.d.tf

    def first_guess(self, p, ti, steps=100):
        """Profiles from an explicit march without dispersion, for one or more pressures ``p``."""
        d = self.d
        p = np.atleast_1d(np.asarray(p, float))
        temp, c = np.full(p.size, float(ti)), np.full(p.size, d.c0)
        y = np.empty((p.size,) + self.shape)
        fine = np.linspace(0, 1, steps + 1)
        for b in range(3):
            temp = d.mix[b] * temp + (1 - d.mix[b]) * d.tf
            c = d.mix[b] * c + (1 - d.mix[b]) * d.c0
            prof = [(temp, c)]
            for _ in range(steps):
                dc = d.a[b] / steps * rate(temp, c, p, d)[0]
                temp, c = temp + d.rise * dc, c + dc
                prof.append((temp, c))
            prof = np.array(prof)
            for k in range(p.size):
                y[k, :, b, 0] = np.interp(self.z, fine, prof[:, 0, k]) / TS
                y[k, :, b, 1] = np.interp(self.z, fine, prof[:, 1, k])
        return y

    @staticmethod
    def solve(fun, guess):
        """Solve with ``pymrm.newton`` and check its success flag."""
        sol = mrm.newton(fun, guess, tol=1e-9, damping="monotone", stagnation=True, maxfev=60)
        if not sol.success:
            raise SolveError(sol.message)
        return sol.x

    # ---- steady states
    def open_state(self, p, ti, guess=None):
        """Steady state of the reactor alone at pressure ``p`` and preheater outlet ``ti``."""
        y0 = self.first_guess(p, ti)[0] if guess is None else guess
        return self.solve(lambda y: self.open_system(y, p, ti)[:2], y0)

    def closed_state(self, p, guess):
        """Steady state with the preheater at pressure ``p``."""
        def fun(y):
            ti = self.preheat(float(self.out @ y.ravel()) * TS)
            res, jac, _, b = self.open_system(y, p, ti)
            return res, jac + self.d.eps * TS * np.outer(b, self.out)
        return self.solve(fun, guess)

    def branch(self, ti):
        """Closed-loop steady state whose preheater outlet is ``ti``: returns ``y, p``.

        The pressure is an unknown, so the branch is single valued through its turning point.
        """
        d, n = self.d, self.size
        to = (ti - (1 - d.eps) * d.tf) / d.eps

        def fun(u):
            res, jac, r_p, _ = self.open_system(u[:n].reshape(self.shape), u[n] * TS, ti)
            full = np.zeros((n + 1, n + 1))
            full[:n, :n], full[:n, n], full[n, :n] = jac, r_p * TS, self.out
            return np.append(res.ravel(), self.out @ u[:n] - to / TS), full

        if self.states:
            u0 = min(self.states, key=lambda s: abs(s[0] - ti))[1]
        else:
            tries = np.linspace(100.0, 300.0, 41)  # start from the pressure that comes nearest
            y = self.first_guess(tries, ti)
            k = int(np.argmin(np.abs(y[:, -1, 2, 0] * TS - to)))
            u0 = np.append(y[k].ravel(), tries[k] / TS)
        u = self.solve(fun, u0)
        self.states.append((ti, u))
        return u[:n].reshape(self.shape), float(u[n]) * TS

    def upper(self, p, span=(676.0, 698.0)):
        """Upper steady state at pressure ``p`` on the part of the branch above its turning point."""
        ti = one_root(lambda t: self.branch(t)[1] - p, *span, 6)
        return self.branch(ti)[0], ti

    # ---- linear response
    def matrices(self, y, p):
        """Jacobian and input vector of the open reactor at a steady state of the closed loop."""
        _, jac, _, b = self.open_system(y, p, self.preheat(float(self.out @ y.ravel()) * TS))
        return jac, b

    def gain(self, y, p, s, jac=None):
        """Transfer function g(s) from the preheater outlet to the reactor outlet, reactor alone."""
        k, b = self.matrices(y, p) if jac is None else jac
        return -TS * self.out @ np.linalg.solve(k - s * np.diag(self.mass), b.astype(complex))

    def reduced(self, y, p, eps=None):
        """Dynamic matrix, input and output of the temperatures, algebraic rows eliminated."""
        eps = self.d.eps if eps is None else eps
        k, b_in = self.matrices(y, p)
        k = k + eps * TS * np.outer(b_in, self.out)
        dyn = self.mass > 0
        alg = ~dyn
        inv = np.linalg.solve(k[np.ix_(alg, alg)], np.c_[k[np.ix_(alg, dyn)], b_in[alg]])
        a = (k[np.ix_(dyn, dyn)] - k[np.ix_(dyn, alg)] @ inv[:, :-1]) / self.mass[dyn, None]
        b = (b_in[dyn] - k[np.ix_(dyn, alg)] @ inv[:, -1]) / self.mass[dyn]
        c = self.out[dyn] - self.out[alg] @ inv[:, :-1]
        return a, b, c * TS

    def leading(self, y, p):
        """Rightmost complex eigenvalue (imaginary part above 0.005 1/s) with the preheater."""
        lam = np.linalg.eigvals(self.reduced(y, p)[0])
        lam = lam[lam.imag > 5e-3]
        return complex(lam[np.argmax(lam.real)])

    def critical_gain(self, y, p):
        """Critical gain k* = 1/g(i w) at the largest positive real crossing, w in 0.01 to 0.026 1/s."""
        jac = self.matrices(y, p)
        found = find_roots(lambda w: self.gain(y, p, 1j * w, jac).imag, 0.01, 0.026, n_scan=17, xtol=1e-15)
        return 1 / max(self.gain(y, p, 1j * w, jac).real for w in found["roots"])

    # ---- limits
    def fold(self, span=(650.0, 698.0), n_scan=12):
        """Pressure at which the upper steady state disappears: eps g(0) = 1."""
        def fun(ti):
            y, p = self.branch(ti)
            return self.d.eps * self.gain(y, p, 0.0).real - 1
        ti = one_root(fun, *span, n_scan)
        return self.branch(ti)[1], ti

    def hopf(self, span, n_scan=8):
        """Pressure at which a complex pair of eigenvalues crosses the imaginary axis."""
        ti = one_root(lambda t: self.leading(*self.branch(t)).real, *span, n_scan)
        y, p = self.branch(ti)
        return p, ti, self.leading(y, p).imag

    def limits(self, near=None):
        """Both limits: dictionary with ``hopf``, ``fold``, ``gap``, ``omega`` and outlet temperatures.

        ``near`` is a result of a neighbouring case; the search then covers 5 K around its
        two inlet temperatures instead of the whole range.
        """
        if near is None:
            fold, tif = self.fold()
            hopf, tih, omega = self.hopf((tif, 698.0))
        else:
            fold, tif = self.fold((near["ti_fold"] - 5, near["ti_fold"] + 5), 3)
            hopf, tih, omega = self.hopf((near["ti_hopf"] - 5, near["ti_hopf"] + 5), 3)
        to = [(t - (1 - self.d.eps) * self.d.tf) / self.d.eps for t in (tih, tif)]
        return dict(hopf=hopf, fold=fold, gap=hopf - fold, omega=omega, ti_hopf=tih, ti_fold=tif,
                    to_hopf=to[0], to_fold=to[1])


class Converter(OpenReactor):
    """Finite volumes with pymrm.

    Parameters
    ----------
    data : Data
        Inputs.
    n : int
        Cells per bed.
    limiter, limiter_c : callable or None
        TVD limiter for T and for c; ``None`` is first-order upwind. ``limiter_c`` defaults
        to ``limiter``.
    disp : float or tuple
        Multiplier of the printed dispersion coefficients (one per bed when a tuple); 0
        leaves the dispersive flux out.
    theta : float
        Composition in the rate of a cell: 0 the cell's own (Eq. 3 as printed), 1 that of
        the upstream cell. Values above 0 need first-order upwind.
    """

    def __init__(self, data=Data(), n=40, limiter=mrm.vanleer, disp=1.0, theta=0.0, limiter_c="same"):
        z_f = np.linspace(0.0, 1.0, n + 1)
        super().__init__(data, 0.5 * (z_f[1:] + z_f[:-1]))
        self.n, self.theta = n, theta
        limiter_c = limiter if limiter_c == "same" else limiter_c
        shape, sd = (n, 3), ((1, 3), None)
        inv_pe = (data.tau * np.array(data.gamma) * np.broadcast_to(disp, 3))[None, :]
        # T, inlet: T - (1/Pe) dT/dz = T_in, with dT/dn = -dT/dz; outlet: dT/dz = 0
        out = {"a": 1.0, "b": 0.0, "d": 0.0} if inv_pe.any() else {"outflow": True}
        bc_t = ({"a": inv_pe, "b": 1.0, "d": 1.0}, out)
        # c, inlet: c = c_in; outlet: convection only
        bc_c = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"outflow": True})
        self.flux_t = self._convection(shape, z_f, bc_t, sd, limiter)
        self.flux_c = self._convection(shape, z_f, bc_c, sd, limiter_c)
        self.div = mrm.construct_div(shape, z_f, nu=0)  # flat bed: nu = 0
        self.grad = None
        if inv_pe.any():
            g, g_in, _ = mrm.construct_grad(shape, z_f, self.z, bc=bc_t, shapes_d=sd)
            w = np.tile(inv_pe.ravel(), n + 1)[:, None]
            self.grad = (w * g.toarray(), w * g_in.toarray())
        self.div = self.div.toarray()
        self.mass = np.stack(np.broadcast_arrays(data.tau, np.zeros(3)), -1)
        self.mass = np.broadcast_to(self.mass, self.shape).ravel().copy()
        # outlet rows: the convective flux through the last face, linear in the cells next to it
        rows = []
        for k, flux in enumerate((self.flux_t, self.flux_c)):
            _, jac, _ = flux(np.ones(shape), np.ones((1, 3)))
            row = np.zeros((3,) + self.shape)
            row[..., k] = jac[-3:].reshape(3, n, 3)
            rows.append(row.reshape(3, -1))
        self.out = rows[0][2]
        self.m_t, self.m_c, self.t_const, self.c_const = self.inlet_matrices(*rows)
        # first-order upwind and no dispersion: the operators are constant, so the linear part is too
        self.linear = None
        if limiter is None and limiter_c is None:
            y0 = np.zeros(self.shape)
            self.linear = (*self._transport(y0, 0.0), self.flux_c.up)

    def _convection(self, shape, z_f, bc, sd, limiter):
        """Return ``flux(field, inlet) -> flux, d flux/d field, d flux/d inlet`` (dense)."""
        if limiter is None:
            conv, conv_in, _ = mrm.construct_convflux_upwind(shape, z_f, self.z, bc=bc, v=1.0, shapes_d=sd)
            conv, conv_in = conv.toarray(), conv_in.toarray()

            def flux(q, q_in):
                return conv @ q.ravel() + conv_in @ q_in.ravel(), conv, conv_in
            flux.up = (conv[:-3], conv_in[:-3])
            return flux
        tvd = mrm.ConvFluxTVD(shape, z_f, self.z, bc=bc, tvd_limiter=limiter, shapes_d=sd)

        def flux(q, q_in):
            f, jac, jac_in, _ = tvd(q, 1.0, d=(q_in, None))
            return np.asarray(f).ravel(), jac.toarray(), jac_in.toarray()
        return flux

    def _transport(self, y, ti):
        """Transport part of the residual (T row in units of 100 K), its Jacobian and d/d ti."""
        n3 = 3 * self.n
        yf = y.ravel()
        t_in = (self.m_t @ yf) + (self.t_const + np.array([self.d.mix[0] * ti, 0, 0])) / TS
        c_in = (self.m_c @ yf) + self.c_const
        res, jac, b = np.empty((n3, 2)), np.zeros((n3, 2, n3, 2)), np.zeros((n3, 2))
        for k, (flux, q_in, m) in enumerate(((self.flux_t, t_in, self.m_t), (self.flux_c, c_in, self.m_c))):
            q = y[..., k]
            f, j, j_in = flux(q, q_in[None, :])
            if k == 0 and self.grad:
                f = f - self.grad[0] @ q.ravel() - self.grad[1] @ q_in
                j, j_in = j - self.grad[0], j_in - self.grad[1]
            res[:, k] = -self.div @ f
            jac[:, k, :, k] = -self.div @ j
            div_in = self.div @ j_in
            jac[:, k] -= (div_in @ m).reshape(n3, n3, 2)
            if k == 0:
                b[:, 0] = -div_in[:, 0] * self.d.mix[0] / TS
        return res, jac, b.ravel()

    def open_system(self, y, p, ti):
        """Residual, Jacobian and derivatives to the pressure and to ``ti``, reactor alone."""
        d, n3 = self.d, 3 * self.n
        if self.linear:
            r0, j0, b, up = self.linear
            res = r0 + (j0.reshape(self.size, -1) @ y.ravel()).reshape(n3, 2) + (b * ti).reshape(n3, 2)
            jac = j0.copy()
        else:
            res, jac, b = self._transport(y, ti)
        t, c = y[..., 0].ravel() * TS, y[..., 1].ravel()
        a = np.tile(d.a, self.n)
        i = np.arange(n3)
        if self.theta:
            up, up_in = up
            c_up = np.zeros((n3, self.size))
            c_up.reshape(n3, n3, 2)[..., 1] = up
            c_up += up_in @ self.m_c
            c_rate = (1 - self.theta) * c + self.theta * (c_up @ y.ravel() + up_in @ self.c_const)
        else:
            c_rate = c
        r, r_t, r_c, r_p = rate(t, c_rate, p, d)
        out_p = np.empty((n3, 2))
        for k, w in ((0, d.rise / TS), (1, 1.0)):
            res[:, k] += w * a * r
            jac[i, k, i, 0] += w * a * r_t * TS
            jac[i, k, i, 1] += w * a * r_c * (1 - self.theta)
            if self.theta:
                jac[:, k] += (w * a * r_c * self.theta)[:, None, None] * c_up.reshape(n3, n3, 2)
            out_p[:, k] = w * a * r_p
        return res.reshape(self.shape), jac.reshape(self.size, self.size), out_p.ravel(), b

    def heat_balance(self, y, p, ti, read="face"):
        """Largest change over a bed of (T flux) - rise * (c flux), K: zero by construction.

        ``read="cell"`` takes the outlet from the last cell instead of the last face.
        """
        yf = y.ravel()
        t_in = (self.m_t @ yf) * TS + self.t_const + np.array([self.d.mix[0] * ti, 0, 0])
        c_in = self.m_c @ yf + self.c_const
        if read == "face":
            t_out = self.flux_t(y[..., 0], t_in[None, :] / TS)[0][-3:] * TS
            c_out = self.flux_c(y[..., 1], c_in[None, :])[0][-3:]
        else:
            t_out, c_out = y[-1, :, 0] * TS, y[-1, :, 1]
        return float(np.abs((t_out - t_in) - self.d.rise * (c_out - c_in)).max())

    # ---- time
    def simulate(self, y, schedule, dt=2.0):
        """March in time with the two-step backward formula; the composition stays algebraic.

        Used with first-order upwind (the ten-cell scheme) and with ``central`` (the
        resolved model); with the van Leer limiter newton can fail in a time step.

        Parameters
        ----------
        y : numpy.ndarray
            Initial state.
        schedule : sequence of (float, float)
            End time (s) and pressure (bar) of each period; every period starts with one
            step of the one-step backward formula.
        dt : float
            Time step, s.

        Returns
        -------
        tuple
            Times (s) and outlet temperatures (K).
        """
        times, to = [0.0], [float(self.out @ y.ravel()) * TS]
        t = 0.0
        eye = np.diag(self.mass)
        for t_end, p in schedule:
            old = None
            for _ in range(int(round((t_end - t) / dt))):
                w, past = (1.0, y) if old is None else (1.5, 2.0 * y - 0.5 * old)

                def fun(u, w=w, past=past, p=p):
                    ti = self.preheat(float(self.out @ u.ravel()) * TS)
                    res, jac, _, b = self.open_system(u, p, ti)
                    dudt = self.mass.reshape(self.shape) * (w * u - past) / dt
                    return res - dudt, jac + self.d.eps * TS * np.outer(b, self.out) - (w / dt) * eye
                guess = y if old is None else 2.0 * y - old
                sol = mrm.newton(fun, guess, tol=1e-8, damping="none")
                if not sol.success:
                    raise SolveError(f"time step at {t:.0f} s: {sol.message}")
                old, y = y, sol.x
                t += dt
                times.append(t)
                to.append(float(self.out @ y.ravel()) * TS)
        return np.array(times), np.array(to)


class Collocation(OpenReactor):
    """Second route: Legendre-Gauss-Lobatto collocation of Eqs. 1 and 2, ``n + 1`` nodes per bed."""

    def __init__(self, data=Data(), n=28, disp=1.0):
        inner = legendre.Legendre.basis(n).deriv().roots().real
        x = np.concatenate([[-1.0], np.sort(inner), [1.0]])
        super().__init__(data, 0.5 * (x + 1))
        m = n + 1
        pn = legendre.legval(x, np.eye(m)[n])
        gap = x[:, None] - x[None, :] + np.eye(m)
        dx = pn[:, None] / pn[None, :] / gap
        dx -= np.diag(dx.sum(1))  # rows of a differentiation matrix sum to zero
        dz = 2 * dx
        inv_pe = data.tau * np.array(data.gamma) * disp
        n3 = 3 * m
        lin = np.zeros((m, 3, 2, m, 3, 2))
        end = np.zeros((2, 3, m, 3, 2))
        for b in range(3):
            lt = inv_pe[b] * dz @ dz - dz
            lt[0] = inv_pe[b] * dz[0] - np.eye(m)[0]  # 0 = T_in - T + (1/Pe) dT/dz
            lt[-1] = -dz[-1]  # dT/dz = 0
            lc = -dz
            lc[0] = -np.eye(m)[0]  # c = c_in
            lin[:, b, 0, :, b, 0], lin[:, b, 1, :, b, 1] = lt, lc
            end[0, b, -1, b, 0] = end[1, b, -1, b, 1] = 1.0
        rows = end.reshape(2, 3, self.size)
        self.out = rows[0, 2]
        m_t, m_c, t_const, c_const = self.inlet_matrices(*rows)
        lin = lin.reshape(m, 3, 2, self.size)
        lin[0, :, 0] += m_t
        lin[0, :, 1] += m_c
        self.lin = lin.reshape(self.size, self.size)
        self.const = np.zeros(self.shape)
        self.const[0, :, 0], self.const[0, :, 1] = t_const / TS, c_const
        b = np.zeros(self.shape)
        b[0, 0, 0] = data.mix[0] / TS
        self.b = b.ravel()
        react = np.ones(self.shape)
        react[0], react[-1, :, 0] = 0.0, 0.0  # boundary rows carry no reaction
        self.react = react.reshape(n3, 2)
        mass = np.zeros(self.shape)
        mass[1:-1, :, 0] = data.tau
        self.mass = mass.ravel()

    def open_system(self, y, p, ti):
        """Residual, Jacobian and derivatives to the pressure and to ``ti``, reactor alone."""
        d = self.d
        n3 = self.size // 2
        a, i = np.tile(d.a, self.z.size), np.arange(n3)
        r, r_t, r_c, r_p = rate(y[..., 0].ravel() * TS, y[..., 1].ravel(), p, d)
        res = (self.lin @ y.ravel() + self.const.ravel() + self.b * ti).reshape(n3, 2)
        jac = self.lin.copy().reshape(n3, 2, n3, 2)
        out_p = np.empty((n3, 2))
        for k, w in ((0, d.rise / TS), (1, 1.0)):
            wa = w * a * self.react[:, k]
            res[:, k] += wa * r
            jac[i, k, i, 0] += wa * r_t * TS
            jac[i, k, i, 1] += wa * r_c
            out_p[:, k] = wa * r_p
        return res.reshape(self.shape), jac.reshape(self.size, self.size), out_p.ravel(), self.b


def march(ti, p, s, d):
    """Outlet temperature and g(s) without dispersion: DOP853 through the three beds."""
    temp, c, t1, c1 = ti, d.c0, 1.0 + 0j, 0j
    for b in range(3):
        m = d.mix[b]
        temp, c = m * temp + (1 - m) * d.tf, m * c + (1 - m) * d.c0

        def fun(_, u, b=b):
            r, r_t, r_c, _ = rate(u[0].real, u[1].real, p, d)
            r1 = d.a[b] * (r_t * u[2] + r_c * u[3])
            return np.array([d.rise * d.a[b] * r, d.a[b] * r, d.rise * r1 - s * d.tau[b] * u[2], r1])
        sol = solve_ivp(fun, (0, 1), np.array([temp, c, m * t1, m * c1], complex), method="DOP853",
                        rtol=1e-11, atol=1e-13)
        if sol.status != 0:
            raise SolveError(sol.message)
        temp, c, t1, c1 = sol.y[0, -1].real, sol.y[1, -1].real, sol.y[2, -1], sol.y[3, -1]
    return temp, t1


def march_limits(d, start):
    """Both limits without dispersion; ``start`` is a finite-volume result used as first guess."""
    def close(ti, p, s):
        to, g = march(ti, p, s, d)
        return (d.eps * to + (1 - d.eps) * d.tf - ti) / 10, d.eps * g - 1

    def osc(q):
        e, g = close(q[0] * 100, q[1] * 100, 1j * q[2] / 100)
        return [e, g.real, g.imag]

    def ext(q):
        e, g = close(q[0] * 100, q[1] * 100, 0.0)
        return [e, g.real]
    out = []
    for fun, x0 in ((osc, [start["ti_hopf"] / 100, start["hopf"] / 100, start["omega"] * 100]),
                    (ext, [start["ti_fold"] / 100, start["fold"] / 100])):
        x, _, _, msg = fsolve(fun, x0, xtol=1e-12, full_output=True)
        if np.abs(fun(x)).max() > 1e-7:
            raise SolveError(msg)
        out.append(x)
    return dict(hopf=out[0][1] * 100, omega=out[0][2] / 100, fold=out[1][1] * 100,
                gap=(out[0][1] - out[1][1]) * 100)


def bvp_hopf(route, start, eps=None):
    """Third route for the first limit: the critical problem solved by ``scipy.integrate.solve_bvp``.

    The nine functions per bed are T, the flux T - T'/Pe, c and the real and imaginary parts
    of their linear response at frequency w; p and w are the unknown parameters. ``route`` is
    a :class:`Collocation` and ``start`` its limits, used as the first guess.
    ``eps`` replaces the preheater efficiency in this route only (for the break table).
    """
    d = route.d
    eps = d.eps if eps is None else eps
    inv_pe = d.tau * np.array(d.gamma)
    y, p0 = route.branch(start["ti_hopf"])
    jac, b = route.matrices(y, p0)
    lin = np.linalg.solve(jac - 1j * start["omega"] * np.diag(route.mass), -b.astype(complex))
    lin = (lin / (TS * route.out @ lin)).reshape(route.shape)
    spl = [CubicSpline(route.z, v) for v in (y, lin.real, lin.imag)]
    guess = np.empty((9, 3, route.z.size))
    for k, sp in enumerate(spl):
        guess[3 * k] = sp(route.z)[..., 0].T
        guess[3 * k + 1] = (sp(route.z)[..., 0] - inv_pe * sp(route.z, 1)[..., 0]).T
        guess[3 * k + 2] = sp(route.z)[..., 1].T

    def fun(_, u, q):
        u = u.reshape(9, 3, -1)
        o = np.empty_like(u)
        a, tau, pe = d.a[:, None], d.tau[:, None], 1 / inv_pe[:, None]
        r, r_t, r_c, _ = rate(u[0] * TS, u[2], q[0] * TS, d)
        o[1], o[2] = d.rise / TS * a * r, a * r
        for k in (3, 6):
            r1 = a * (r_t * TS * u[k] + r_c * u[k + 2])
            o[k + 1], o[k + 2] = d.rise / TS * r1, r1
        w = q[1] / TS
        o[4] += w * tau * u[6]
        o[7] -= w * tau * u[3]
        for k in (0, 3, 6):
            o[k] = pe * (u[k] - u[k + 1])
        return o.reshape(27, -1)

    def ends(lo, hi, _):
        lo, hi = lo.reshape(9, 3), hi.reshape(9, 3)
        res = []
        for k, tf, c0 in ((0, d.tf / TS, d.c0), (3, 0.0, 0.0), (6, 0.0, 0.0)):
            t_up = np.append(eps * hi[k, 2] + (1 - eps) * tf, hi[k, :2])
            c_up = np.append(c0, hi[k + 2, :2])
            res += [lo[k + 1] - d.mix * t_up - (1 - d.mix) * tf, lo[k + 2] - d.mix * c_up - (1 - d.mix) * c0,
                    hi[k] - hi[k + 1]]
        return np.concatenate([*res, [hi[3, 2] * TS - 1, hi[6, 2]]])
    sol = solve_bvp(fun, ends, route.z, guess.reshape(27, -1), p=[p0 / TS, start["omega"] * TS], tol=1e-6,
                    max_nodes=20000)
    if sol.status != 0:
        raise SolveError(sol.message)
    return float(sol.p[0]) * TS, float(sol.p[1]) / TS


# ---- studies: each takes the choices it depends on as arguments, so a defect is one argument
def resolved(d=Data(), n=40, near=None, **kw):
    """Limits of Eqs. 1 and 2 by finite volumes."""
    return Converter(d, n, **kw).limits(near)


def printed_scheme(d=Data(), n=10, theta=0.0, limiter=None, near=None):
    """Limits of Eqs. 3 and 4: ``n`` upwind cells per bed, no explicit dispersion."""
    return Converter(d, n, limiter=limiter, disp=0.0, theta=theta).limits(near)


def feed_limit(make, d=Data(), p=200.0, span=(228.0, 250.0)):
    """Feed temperature (deg C) at which the upper steady state at ``p`` starts to oscillate.

    ``make(data)`` builds the reactor; the state is followed down from the feed temperature of ``d``.
    """
    known = [(d.tf_c, make(d).upper(p)[0])]

    def fun(tf_c):
        reactor = make(replace(d, tf_c=tf_c))
        y = reactor.closed_state(p, min(known, key=lambda s: abs(s[0] - tf_c))[1])
        known.append((tf_c, y))
        return reactor.leading(y, p).real
    # scan from the known side
    for t in np.linspace(d.tf_c, span[0], 8):
        fun(float(t))
    return one_root(fun, *span, 8, 1e-10)


def dispersion_at(p, d=Data(), n=72):
    """Multiplier of the printed dispersion at which the first limit equals ``p``."""
    y = Collocation(d, n, 0.085).upper(p)[0]

    def fun(mult):
        reactor = Collocation(d, n, mult)
        return reactor.leading(reactor.closed_state(p, y), p).real
    return one_root(fun, 0.05, 0.12, 4, 1e-10)


def dispersion_without_margin(d=Data(), n=28):
    """Multiplier of the printed dispersion at which the two limits coincide."""
    def fun(mult):
        reactor = Collocation(d, n, mult)
        p, ti = reactor.fold()
        return reactor.leading(reactor.branch(ti)[0], p).real
    return one_root(fun, 1.6, 2.4, 4, 1e-9)


def refit_activity(target, start, n, disp, d=Data(), steps=8):
    """Activity factor that holds the first limit at ``target``; returns factor and limits."""
    f = d.f * (start["hopf"] / target) ** 1.5
    lnf, miss = [np.log(d.f)], [start["hopf"] - target]
    for _ in range(steps):
        reactor = Converter(replace(d, f=f), n, disp=disp)
        p, _, _ = reactor.hopf((674.0, 692.0), 5)
        lnf.append(np.log(f))
        miss.append(p - target)
        if abs(miss[-1]) < 1e-5:
            return f, reactor.limits()
        f = float(np.exp(lnf[-1] - miss[-1] * (lnf[-1] - lnf[-2]) / (miss[-1] - miss[-2])))
    raise SolveError("activity not found")


def refit_constant(name, target, start, d=Data(), steps=3):
    """One constant of ``Data`` that holds the first limit at ``target`` bar without dispersion.

    ``start`` is the finite-volume result without dispersion, used as first guess; the target is
    approached from its first limit in ``steps`` continuation points.

    Returns
    -------
    tuple
        The constant, the second limit and the margin (bar).
    """
    base = getattr(d, name)

    def loop(ti, p, s, scale):
        e = replace(d, **{name: base * scale})
        to, g = march(ti * 100, p, s, e)
        return (e.eps * to + (1 - e.eps) * e.tf - ti * 100) / 10, e.eps * g - 1

    def osc(q, p):
        r, g = loop(q[0], p, 1j * q[1] / 100, q[2])
        return [r, g.real, g.imag]

    def ext(q, scale):
        r, g = loop(q[0], q[1] * 100, 0.0, scale)
        return [r, g.real]
    x = [start["ti_hopf"] / 100, start["omega"] * 100, 1.0]
    u = [start["ti_fold"] / 100, start["fold"] / 100]
    for p in np.linspace(start["hopf"], target, steps):
        x, _, _, msg = fsolve(osc, x, args=(p,), xtol=1e-11, full_output=True)
        u, _, _, msg2 = fsolve(ext, u, args=(x[2],), xtol=1e-11, full_output=True)
        if max(np.abs(osc(x, p)).max(), np.abs(ext(u, x[2])).max()) > 1e-7:
            raise SolveError(msg + msg2)
    return float(base * x[2]), float(u[1] * 100), float(target - u[1] * 100)


def unstable(reactor, lim, p_max=300.0):
    """Largest number of eigenvalues with a positive real part on the upper branch.

    ``lim`` holds the two limits that divide the branch. Returns a dictionary with the count
    ``between`` them, the count ``above`` the first one, and ``p_last``, the highest pressure
    (bar, at most ``p_max``) of the states scanned.
    """
    count = {"between": 0, "above": 0, "p_last": 0.0}
    for ti in np.r_[np.linspace(lim["ti_fold"], lim["ti_hopf"], 6)[1:-1], np.linspace(lim["ti_hopf"] + 0.2, 720.0, 25)]:
        y, p = reactor.branch(ti)
        if p > p_max:
            break
        n = int(np.sum(np.linalg.eigvals(reactor.reduced(y, p)[0]).real > 0))
        key = "between" if ti < lim["ti_hopf"] else "above"
        count[key], count["p_last"] = max(count[key], n), p
    return count


def half_units(d=Data(), dh=0.05e6):
    """The printed inputs moved by half a unit of their last digit: ``name -> (data up, data down)``."""
    def scalar(name, h):
        return tuple(replace(d, **{name: getattr(d, name) + s * h}) for s in (1, -1))

    def entry(name, i, h):
        v = getattr(d, name)
        return tuple(replace(d, **{name: tuple(x + s * h * (j == i) for j, x in enumerate(v))}) for s in (1, -1))
    out = {"heat of reaction": scalar("dh", dh), "activity factor": scalar("f", 0.005),
           "k1": scalar("k1", 0.005e4), "k-1": scalar("k2", 0.005e16), "preheater efficiency": scalar("eps", 5e-4),
           "dispersion, all beds": tuple(replace(d, gamma=tuple(g + s * 0.05e-4 for g in d.gamma)) for s in (1, -1))}
    for i, h in enumerate((0.005, 0.005, 0.05)):
        out[f"volume, bed {i + 1}"] = entry("volumes", i, h)
    for i, name in enumerate(("NH3", "N2", "H2")):
        out[f"feed fraction {name}"] = entry("feed", i, 5e-5)
    for i, name in enumerate(("preheater flow", "quench 1", "quench 2", "quench 3")):
        out[name] = entry("flows", i, 0.5)
    return out


def other_half_units(d=Data(), cpg=50.0):
    """As :func:`half_units` for the other six inputs; 3500, 1100, 2200 and 87090 end in zeros that do not count."""
    half = {"feed temperature": ("tf_c", 0.5), "E1": ("e1", 5.0), "E-1": ("e2", 0.5),
            "gas heat capacity": ("cpg", cpg), "catalyst heat capacity": ("cpc", 50.0), "bulk density": ("rho", 50.0)}
    return {k: tuple(replace(d, **{name: getattr(d, name) + s * h}) for s in (1, -1)) for k, (name, h) in half.items()}


def rounding(base, d=Data(), n=20, dh=0.05e6, only=None, pairs=None):
    """Change of the first limit and of the margin for each half unit, by collocation.

    ``base`` holds the limits for the printed inputs on the same nodes; ``only`` restricts
    the inputs to the names it lists. ``pairs`` replaces the inputs of :func:`half_units`.
    """
    out = {}
    for name, pair in (half_units(d, dh) if pairs is None else pairs).items():
        if only and name not in only:
            continue
        res = [Collocation(q, n).limits(base) for q in pair]
        out[name] = [(r["hopf"] - base["hopf"], r["gap"] - base["gap"]) for r in res]
    return out


# the seven numbers of the linear analysis with one unit of their last printed digit (pp. 891, 892)
PRINTED = (("Re, 200 bar", -0.0017, 1e-4), ("Im, 200 bar", 0.0183, 1e-4), ("Re, 170 bar", 0.0002, 1e-4),
           ("Im, 170 bar", 0.0148, 1e-4), ("g(0), 172 bar", 0.218, 1e-3), ("k*, 172 bar", 0.629, 1e-3),
           ("k*, 170 bar", 0.591, 1e-3))


def linear_numbers(reactor, y200=None):
    """The seven printed numbers for one model, and its steady states at 200, 172 and 170 bar."""
    y = {200: reactor.upper(200.0)[0] if y200 is None else reactor.closed_state(200.0, y200)}
    for p, q in ((185, 200), (178, 185), (172, 178), (170, 172)):
        y[p] = reactor.closed_state(float(p), y[q])
    l2, l1 = reactor.leading(y[200], 200.0), reactor.leading(y[170], 170.0)
    val = np.array([l2.real, l2.imag, l1.real, l1.imag, reactor.gain(y[172], 172.0, 0.0).real,
                    reactor.critical_gain(y[172], 172.0), reactor.critical_gain(y[170], 170.0)])
    return val, y


def misses(val):
    """Distance to the printed numbers in units of their last digit."""
    return np.array([(v - q) / u for v, (_, q, u) in zip(val, PRINTED)])


def at_nodes(reactor, y, z):
    """Temperature (deg C) at the positions ``z`` (bed lengths) of the ten nodes per bed of Fig. 6.

    A cell of the ten-cell scheme is one node. In the resolved model a node is a cell face:
    the mean of the two cells beside it, or the outlet face of the bed.
    """
    node = np.rint(np.asarray(z) * 10).astype(int) - 1
    bed, j = node // 10, node % 10
    k = (j + 1) * reactor.z.size // 10
    t = y[..., 0] * TS - reactor.d.zero_c
    if reactor.z.size == 10:
        return t[j, bed]
    last = k == reactor.z.size
    mid = 0.5 * (t[k - 1, bed] + t[np.minimum(k, reactor.z.size - 1), bed])
    return np.where(last, 1.125 * t[-1, bed] - 0.125 * t[-2, bed], mid)


def step_minimum(reactor, y, p):
    """Time and depth of the first minimum of the outlet after a unit step in the preheater outlet."""
    a, b, c = reactor.reduced(y, p, eps=0.0)

    def slope(t):
        return float(c @ expm(a * t) @ b)
    t = one_root(slope, 100.0, 400.0, 13, 1e-9)
    return t, float(c @ np.linalg.solve(a, expm(a * t) @ b - b))


def characteristic(reactor, p, ti_c):
    """Outlet temperature (deg C) of the reactor alone against the preheater outlet (deg C)."""
    out, y = [], None
    for t in ti_c:
        ti = t + reactor.d.zero_c
        y = reactor.open_state(p, ti, y)
        out.append(float(reactor.out @ y.ravel()) * TS - reactor.d.zero_c)
    return np.array(out)


def operating_points(reactor, p, ti_c):
    """Preheater outlet temperatures (deg C) at which the two characteristics of Fig. 5 cross."""
    y = {}
    for t in ti_c:
        y[t] = reactor.open_state(p, t + reactor.d.zero_c, y[max(y)] if y else None)

    def fun(t):
        u = reactor.open_state(p, t + reactor.d.zero_c, y[min(y, key=lambda s: abs(s - t))])
        return reactor.preheat(float(reactor.out @ u.ravel()) * TS) - t - reactor.d.zero_c
    return find_roots(fun, ti_c[0], ti_c[-1], n_scan=len(ti_c), xtol=1e-9)["roots"]


def cycle(d, theta=1.0, p=150.0, dt=2.0, back=False):
    """Pressure steps of Fig. 3 in the ten-cell scheme: 200 bar, 170 bar for 20 min, then ``p``."""
    reactor = Converter(d, 10, limiter=None, disp=0.0, theta=theta)
    schedule = [(1200.0, 170.0), (7200.0, p)] + ([(9000.0, 200.0)] if back else [])
    t, to = reactor.simulate(reactor.upper(200.0)[0], schedule, dt)
    return t, to - d.zero_c


def central(c_c, x_c, x_d):
    """Limiter of ``ConvFluxTVD`` that gives the linear central face value of a uniform grid.

    In normalized variables the face value is ``c_c + (x_d - x_c) / (1 - x_c) * (1 - c_c)``.
    It is second order and not monotone, so it suits the smooth profiles of the cycle
    runs; the van Leer limiter switches between two formulas, which can stop newton in
    a time step.
    """
    return (x_d - x_c) / (1.0 - x_c) * (1.0 - c_c)


def swing(p, cold, grid=(20, 5.0), march=(9000.0, 1500.0), d=Data()):
    """Outlet swing of the resolved model after a start ``cold`` K below its ignited steady state.

    The model has the printed dispersion and the ``central`` scheme. The bed temperatures
    start ``cold`` K below the steady state at ``p`` bar and the pressure stays at ``p``.

    Parameters
    ----------
    p, cold : float
        Pressure (bar) and size of the starting disturbance (K).
    grid : tuple of (int, float)
        Cells per bed and time step (s).
    march : tuple of float
        Duration of the march and length of the window (s).
    d : Data
        Inputs.

    Returns
    -------
    tuple of float
        Maximum minus minimum of the outlet temperature (K) over the last window of the
        march, and the same over the window before it. A ratio of the two just below one
        can still be a slow decay: then lengthen ``march``.
    """
    (n, dt), (t_end, window) = grid, march
    reactor = Converter(d, n, limiter=central)
    y = reactor.upper(p)[0].copy()
    y[..., 0] -= cold / TS
    t, to = reactor.simulate(y, [(t_end, p)], dt)
    last, before = ((t >= t_end - k * window) & (t <= t_end - (k - 1) * window) for k in (1, 2))
    return float(np.ptp(to[last])), float(np.ptp(to[before]))


def scaled_margin(flow_factor, gamma_factor, d=Data(), keep_ua=False):
    """Margin (bar) between the two limits of the resolved model with scaled flows and dispersion.

    Parameters
    ----------
    flow_factor : float
        Multiplier of all four flows.
    gamma_factor : float
        Multiplier of the three dispersion coefficients.
    d : Data
        Inputs.
    keep_ua : bool
        True: the preheater keeps its printed U and A, so its efficiency follows the flows;
        False: the efficiency stays as it is in ``d``.
    """
    scaled = replace(d, flows=tuple(flow_factor * f for f in d.flows), gamma=tuple(gamma_factor * g for g in d.gamma))
    if keep_ua:
        scaled = replace(scaled, eps=scaled.eps_from_ntu)
    return resolved(scaled)["gap"]


def cycle_features(t, to, window=(5000.0, 7200.0)):
    """Period, minimum and maximum in the window, from a cubic spline through the steps.

    The period is the mean distance of the upward crossings of the middle level; it is nan
    when there are fewer than two.
    """
    keep = (t >= window[0]) & (t <= window[1])
    sp = CubicSpline(t[keep], to[keep])
    turn = sp.derivative().roots(extrapolate=False)
    val = np.concatenate([sp(turn), sp(np.array(window))])
    lo, hi = float(val.min()), float(val.max())
    cross = sp.solve(0.5 * (lo + hi), extrapolate=False)
    up = cross[sp(cross, 1) > 0]
    return float(np.diff(up).mean()) if up.size > 1 else np.nan, lo, hi


def refit(theta, fig6, d=Data(), max_nfev=60, wide=4.0):
    """Refit k1, k-1, E1, the heat of reaction and the efficiency to the printed numbers and Fig. 6.

    Weights: half a printed unit for the seven numbers, the reading errors 0.5 and 1 K for
    Fig. 6 at 200 and 170 bar. ``wide`` scales the bounds of the search. Returns the changes, the misses in printed units and the rms on Fig. 6.
    """
    base = Converter(d, 10, limiter=None, disp=0.0, theta=theta)
    y0 = base.upper(200.0)[0]

    def data(x):
        e1 = d.e1 + 1000 * x[2]  # k1 is held at 700 K when E1 changes
        return replace(d, k1=d.k1 * np.exp(x[0] / 10 + (e1 - d.e1) / (d.gas_r * 700)), e1=e1,
                       k2=d.k2 * np.exp(x[1] / 10), dh=d.dh * (1 + x[3] / 100), eps=d.eps + x[4] / 100)

    def parts(x):
        reactor = Converter(data(x), 10, limiter=None, disp=0.0, theta=theta)
        val, y = linear_numbers(reactor, y0)
        return misses(val), [at_nodes(reactor, y[p], z) - t for p, z, t in fig6]

    def fun(x):
        try:
            q, (r2, r1) = parts(x)
        except (SolveError, ValueError):
            return np.full(7 + sum(len(z) for _, z, _ in fig6), 50.0)
        return np.concatenate([2 * q, r2 / 0.5, r1])
    lim = np.array([3.0, 3.0, 15.0, 10.0, 3.0])
    sol = least_squares(fun, np.zeros(5), x_scale=[0.3, 0.3, 1, 1, 0.2], diff_step=1e-4, max_nfev=max_nfev,
                        bounds=(-wide * lim, wide * lim))
    q, res = parts(sol.x)
    return sol.x, q, [float(np.sqrt(np.mean(r**2))) for r in res], bool(np.any(np.abs(sol.x) > 0.99 * wide * lim))


def check_rows(base, col):
    """All names of ``data/check_values.csv`` from the functions of this module.

    ``base`` holds the finite-volume case without dispersion (first guess of the march) and
    ``col`` the collocation limits on 36 intervals.
    """
    d, cl = Data(), closing()
    v = dict(gas_molar_mass=d.molar_mass, feed_mass_fraction_NH3=d.c0, wave_transit_time=d.tau.sum(),
             NTU=d.ntu, eps_computed=d.eps_from_ntu, rate_600K_feed_200bar=float(rate(600.0, d.c0, 200.0, d)[0]),
             rate_750K_c020_170bar=float(rate(750.0, 0.2, 170.0, d)[0]))
    for b in range(3):
        v[f"u_bed{b + 1}"], v[f"u_dz_half_bed{b + 1}"] = 1 / d.tau[b], 0.05 / d.tau[b]
    route = Collocation(d, 36)
    v.update(pde_hopf_p=col["hopf"], pde_hopf_omega=col["omega"], pde_hopf_To_K=col["to_hopf"],
             pde_fold_p=col["fold"], pde_fold_To_K=col["to_fold"], pde_gap=col["gap"])
    val, y = linear_numbers(route)
    v.update(pde_To_K_200=route.out @ y[200].ravel() * TS, pde_To_K_170=route.out @ y[170].ravel() * TS,
             pde_lambda_re_200=val[0], pde_lambda_im_200=val[1], pde_lambda_re_170=val[2],
             pde_lambda_im_170=val[3], pde_g0_172=val[4], pde_kstar_172=val[5])
    for mult, n in ((0.1, 60), (0.2, 48), (0.5, 36), (1.5, 28)):
        r = Collocation(d, n, mult).limits()
        v[f"gam{mult}_hopf_p"], v[f"gam{mult}_fold_p"] = r["hopf"], r["fold"]
    r = march_limits(d, base)
    v.update(gam0_hopf_p=r["hopf"], gam0_hopf_omega=r["omega"], gam0_fold_p=r["fold"])
    v["pde_hopf_Tf_C_200bar"] = feed_limit(Collocation, d)
    v["gam_mult_hopf_200"], v["gam_mult_gap_zero"] = dispersion_at(200.0), dispersion_without_margin()
    for n in (10, 20, 40, 80):
        r = printed_scheme(d, n)
        v[f"cells{n}_hopf_p"], v[f"cells{n}_fold_p"] = r["hopf"], r["fold"]
    for tag, q in (("up", d), ("upclose", cl)):
        reactor = Converter(q, 10, limiter=None, disp=0.0, theta=1.0)
        r = reactor.limits()
        val, y = linear_numbers(reactor)
        v.update({f"{tag}_hopf_p": r["hopf"], f"{tag}_hopf_omega": r["omega"], f"{tag}_fold_p": r["fold"],
                  f"{tag}_lambda_re_200": val[0], f"{tag}_lambda_im_200": val[1], f"{tag}_lambda_re_170": val[2],
                  f"{tag}_lambda_im_170": val[3], f"{tag}_g0_172": val[4], f"{tag}_kstar_172": val[5],
                  f"{tag}_kstar_170": val[6]})
        for j in (1, 10, 20, 30):
            v[f"{tag}_T_K_200_cell{j}"] = y[200][(j - 1) % 10, (j - 1) // 10, 0] * TS
    v["upclose_hopf_Tf_C_200bar"] = feed_limit(
        lambda q: Converter(q, 10, limiter=None, disp=0.0, theta=1.0), cl)
    period, lo, hi = cycle_features(*cycle(cl))
    v.update(upclose_cycle150_period=period, upclose_cycle150_min_C=lo, upclose_cycle150_max_C=hi)
    return {k: float(x) for k, x in v.items()}


def extrema(t, to, kind):
    """Times (s) and values of the local maxima (``kind="peak"``) or minima of a sampled curve."""
    sp = CubicSpline(t, to)
    turn = sp.derivative().roots(extrapolate=False)
    keep = turn[sp(turn, 2) < 0] if kind == "peak" else turn[sp(turn, 2) > 0]
    return keep, sp(keep)


def against_fig3(t, to, fig3, window=(5000.0, 7200.0)):
    """Compare a simulated cycle with the digitised extrema of Fig. 3 in ``window`` (s).

    Each digitised extremum is paired with the simulated one nearest in time. A curve that
    has gone out has no extrema there; its highest and lowest values are then used.

    Returns
    -------
    dict
        Period and mean peak spacing of the figure (s), relative period difference, and the
        absolute deviations (K) of the peaks and of the troughs.
    """
    period, lo, hi = cycle_features(t, to, window)
    out = {"period": period, "low": lo, "high": hi}
    for kind, flat in (("peak", hi), ("trough", lo)):
        ts, vs = fig3[kind]
        keep = (ts >= window[0]) & (ts <= window[1])
        ts, vs = ts[keep], vs[keep]
        if np.isfinite(period):
            tm, vm = extrema(t[t > window[0] - 600], to[t > window[0] - 600], kind)
            model = np.array([vm[np.argmin(np.abs(tm - q))] for q in ts])
        else:
            model = np.full(ts.size, flat)
        out[kind] = np.abs(model - vs)
        if kind == "peak":
            out["fig_period"] = float(np.diff(ts).mean())
    out["period_rel"] = abs(period / out["fig_period"] - 1)
    return out
