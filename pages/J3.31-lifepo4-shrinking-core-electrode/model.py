"""Srinivasan and Newman (2004): particles with a moving phase boundary, alone and in a porous electrode.

Three particle objects share one interface, ``step(hist, coef, istar) -> (state, theta_s, dtheta_s/distar)``:

``ShellParticles``   the resolved front of Eqs. 2 to 10 on a grid that moves with the front
``QuasiSteadyShell`` the same front with a pseudo-steady shell, one equation per particle
``SolidSolution``    delta = 0, one phase in the whole sphere

``Electrode`` is a porous electrode with separator that takes any of the three, so that a comparison of
particle models changes one thing. The particle step is nested in the electrode's ``pymrm.newton`` with its
exact derivative. Dimensionless groups are those of Appendix A: theta = c/c_max, xi = r/r_o,
tau = t D/r_o^2, Istar = i_n r_o/(D c_max F), delta = c_eq/c_max. Nothing here loads data or plots.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
from scipy.special import erfc
from pymrm import (BlockLayout, construct_boundary_value_matrices, construct_div,
                   construct_grad, newton)
from pymrm.checks import check_jacobian, find_roots

FARADAY = 96487.0   # C/eq, printed (List of Symbols, p. A1528)
R_GAS = 8.314       # J/(mol K), CHOSEN (not printed)
XI_END = 0.01       # core radius at which the core counts as gone (p. A1520)
RATES = (0.26, 0.65, 1.3, 2.6, 3.8, 6.5)   # mA/cm2, labels of Figs. 4a and 5
BETWEEN = (0.3, 0.35)   # mA/cm2, around the largest effect of the pseudo-steady shell
FINE = dict(grid=(24, 10), dv_max=0.0125)   # runs with D x 1000: they end on a steep potential


# ---------------------------------------------------------------------- closed forms
def u0(J, power=3):
    """Charge taken up at constant current with a pseudo-steady shell, 1 - (J/(1 + J))^3 (Subramanian et al. 2000, Eq. 36)."""
    return 1.0 - (J / (1.0 + J)) ** power


def u1(J, inventory=True):
    """First correction, U = U0 + (1 - delta) U1; ``inventory=False`` leaves out what the shell still holds."""
    x = J / (1.0 + J)                                   # core radius at the end of discharge
    if inventory:
        return (1.0 + 2.0 * J) / (1.0 + J) ** 3
    return (1.0 + 2.0 * J) / (1.0 + J) ** 3 + shell_deficit(J, x)


def shell_deficit(J, x):
    """Integral of 3 xi^2 (1 - phi) over the shell, phi = J (1/x - 1/xi): room left in the shell at the end."""
    return (1.0 - J / x) * (1.0 - x ** 3) + 1.5 * J * (1.0 - x ** 2)


def j_of_u(u):
    """Inverse of :func:`u0`."""
    x = (1.0 - u) ** (1.0 / 3.0)
    return x / (1.0 - x)


def _tan_roots(n):
    return np.array([brentq(lambda z: np.sin(z) - z * np.cos(z), k * np.pi + 1e-9, (k + 0.5) * np.pi - 1e-12)
                     for k in range(1, n + 1)])


LAM = _tan_roots(400)


def solid_surface(tau):
    """theta(1)/Istar of a solid solution at constant current: eigenfunction series, first image below tau = 5e-3."""
    if tau < 5e-3:
        return np.exp(tau) * (2.0 - erfc(np.sqrt(tau))) - 1.0
    return 3.0 * tau + 0.2 - 2.0 * np.sum(np.exp(-LAM ** 2 * tau) / LAM ** 2)


def solid_utilisation(istar):
    """Utilisation 3 tau Istar of a solid solution when its surface is full (series route)."""
    res = find_roots(lambda t: istar * solid_surface(t) - 1.0, 1e-9, 1.0 / (3.0 * istar) + 1.0, n_scan=80,
                     log=True, xtol=1e-17)
    if len(res["roots"]) != 1:
        raise RuntimeError(res["message"])
    return 3.0 * res["roots"][0] * istar


def ocp(s):
    """Equilibrium potential of Eq. 11 in V against Li, ``s`` = c_s/c_max at the surface."""
    return (3.114559 + 4.438792 * np.arctan(-71.7352 * s + 70.85337)
            - 4.240252 * np.arctan(-68.5605 * s + 67.730082))


def docp(s):
    """Derivative of :func:`ocp`."""
    a, b = -71.7352 * s + 70.85337, -68.5605 * s + 67.730082
    return -4.438792 * 71.7352 / (1 + a * a) + 4.240252 * 68.5605 / (1 + b * b)


# ---------------------------------------------------------------------- particles
def bdf(h, h_prev, first):
    """BDF2 coefficients (new, old, older) for a step ``h`` after ``h_prev``; backward Euler where ``first``."""
    w = np.where(first, 0.0, h / np.where(first, 1.0, h_prev))
    return np.array([(1 + 2 * w) / ((1 + w) * h), -(1 + w) / h, w * w / ((1 + w) * h)])


class ShellParticles:
    """A stack of spheres with a resolved shell and a moving front (Eqs. 2 to 10, A-1 to A-4).

    The shell xi_i < xi < 1 is mapped on 0 < x < 1 by x = (xi - xi_i)/(1 - xi_i) (Eq. 6) and divided in ``nr``
    cells that move with the front. Each cell balances its content V theta: the flux through a face is
    diffusion plus the sweep of the moving face, and the sweep uses the same time difference as the cell
    volume, so that lithium is conserved to round-off. pymrm supplies the gradient and the divergence in x
    (nu = 0: the area xi^2 moves with the grid and is multiplied in here).

    Parameters
    ----------
    nr : int
        Cells in the shell.
    delta : float or array
        c_eq/c_max, one per particle or one for all.
    s0 : float
        Thickness of the shell at the start, in particle radii (CHOSEN 1e-3).
    surface : {"face", "last_cell"}
        Surface concentration from the face, or from the last cell centre (defect).
    sweep : float
        Factor on the sweep flux of the moving faces (1; anything else is a defect).
    front : {"three", "two"}
        Gradient at the front from pymrm's three-point formula, or from the first cell only.
    """

    def __init__(self, nr=10, delta=0.9525, s0=1e-3, surface="face", sweep=1.0, front="three"):
        self.nr, self.s0, self.sweep = nr, s0, sweep
        self.delta = delta
        xf = np.linspace(0.0, 1.0, nr + 1)
        # x = 0: theta = delta (front); x = 1: dtheta/dx = (1 - xi_i) Istar (outward normal +x); values enter via shapes_d
        bc = ({"a": 0.0, "b": 1.0, "d": 1.0}, {"a": 1.0, "b": 0.0, "d": 1.0})
        G, g0, _ = construct_grad((nr,), xf, bc=bc, shapes_d=((1,), (1,)))
        B, b1 = construct_boundary_value_matrices((nr,), xf, bc=bc[1], bound_id=1, shape_d=(1,))
        # one shell has nr + 1 unknowns: small dense blocks, solved as a stack
        self.G, self.g0 = G.toarray(), g0.toarray()[:, 0]
        self.D = construct_div((nr,), xf, nu=0).toarray() / nr       # times the cell width: a difference of face values
        self.B, self.b1 = B.toarray()[0], float(b1.toarray()[0, 0])
        if front == "two":
            self.G[0], self.g0[0] = 2.0 * nr * np.eye(nr)[0], -2.0 * nr
        if surface == "last_cell":
            self.B, self.b1 = np.eye(nr)[-1], 0.0
        self.M = np.zeros((nr + 1, nr))                              # face values of theta: mean of the two cells
        for f in range(1, nr):
            self.M[f, f - 1:f + 1] = 0.5
        self.xf = xf

    def initial(self, n):
        """Start shells of thickness ``s0`` at theta = delta."""
        d = np.broadcast_to(np.asarray(self.delta, float), (n,))
        return self._pack(np.repeat(d[:, None], self.nr, 1), np.full(n, 1.0 - self.s0), np.ones(n, bool))

    def _pack(self, theta, xi, core):
        rf3 = (xi[:, None] + self.xf * (1.0 - xi[:, None])) ** 3 / 3.0
        return {"theta": theta, "xi": xi, "core": core, "rf3": rf3, "m": np.diff(rf3, axis=1) * theta}

    def content(self, state):
        """Mean c/c_max of each particle; the core holds none (c_o = 0)."""
        return 3.0 * state["m"].sum(1)

    def take(self, state, p):
        """State of the particles ``p``."""
        return {k: v[p] for k, v in state.items()}

    def step(self, hist, coef, istar, guess=None):
        """One implicit step at flux ``istar``; ``coef`` from :func:`bdf` in units of tau, shape (3, n)."""
        n, nr = len(istar), self.nr
        d = np.broadcast_to(np.asarray(self.delta, float), (n,))
        a0 = coef[0][:, None]
        old, older = hist
        Hm = coef[1][:, None] * old["m"] + coef[2][:, None] * older["m"]
        Hs = coef[1][:, None] * old["rf3"] + coef[2][:, None] * older["rf3"]
        g = old if guess is None else guess
        th, xi, core = g["theta"].copy(), g["xi"].copy(), old["core"].copy()
        xi[~core] = XI_END
        om = 1.0 - self.xf
        jac = np.empty((n, nr + 1, nr + 1))
        res = np.empty((n, nr + 1))
        idx, on = np.arange(nr), np.arange(1, nr)
        for _ in range(60):
            w = (1.0 - xi)[:, None]
            r = xi[:, None] + self.xf * w
            r2 = r * r
            V, dV = np.diff(r2 * r, axis=1) / 3.0, np.diff(r2 * om, axis=1)
            gx = th @ self.G.T + d[:, None] * self.g0                # dtheta/dx on the faces
            S = a0 * r2 * r / 3.0 + Hs                               # volume swept by each face per unit tau
            dS = a0 * r2 * om
            S, dS = self.sweep * S, self.sweep * dS
            tf = th @ self.M.T
            A = r2 / w
            dA = 2.0 * r * om / w + r2 / w ** 2
            flux = A * gx + S * tf
            # A-3: what diffuses into the front is swept up by it, so the front face passes nothing on
            lack = np.where(core, 1.0 - self.sweep, 0.0)             # zero unless the sweep is a defect
            flux[:, 0], flux[:, -1] = lack * A[:, 0] * gx[:, 0], istar
            res[:, :nr] = a0 * V * th + Hm - flux @ self.D.T
            K = A[:, :, None] * self.G
            K[:, on, on - 1] += 0.5 * S[:, 1:-1]                     # the entries of M
            K[:, on, on] += 0.5 * S[:, 1:-1]
            q = dA * gx + dS * tf
            K[:, 0], K[:, -1] = (lack * A[:, 0])[:, None] * self.G[0], 0.0
            q[:, 0], q[:, -1] = lack * dA[:, 0] * gx[:, 0], 0.0
            jac[:, :nr, :nr] = K[:, :-1] - K[:, 1:]                  # -D K: D takes differences of face values
            jac[:, idx, idx] += a0 * V
            jac[:, :nr, nr] = a0 * dV * th - q @ self.D.T
            # front, A-3 times xi_i^2: delta d(xi_i^3/3)/dtau + xi_i^2 dtheta/dxi = 0; frozen once the core is gone
            front = a0[:, 0] * xi ** 3 / 3.0 + Hs[:, 0]
            res[:, nr] = np.where(core, d * front + A[:, 0] * gx[:, 0], 0.0)
            jac[:, nr, :nr] = np.where(core[:, None], A[:, :1] * self.G[0], 0.0)
            jac[:, nr, nr] = np.where(core, d * a0[:, 0] * xi ** 2 + dA[:, 0] * gx[:, 0], 1.0)
            rhs = np.zeros((n, nr + 1, 2))
            rhs[:, :, 0] = res
            rhs[:, nr - 1, 1] = -self.D[-1, -1]                      # d residual/d istar
            sol = np.linalg.solve(jac, rhs)
            dz, dzi = sol[:, :, 0], -sol[:, :, 1]
            th = th - dz[:, :nr]
            new = np.maximum(xi - dz[:, nr], 0.5 * xi)
            gone = core & (new < XI_END)
            core = core & ~gone
            xi = np.where(core, new, XI_END)
            if not gone.any() and np.abs(dz).max() < 1e-9:
                break
        else:
            raise FloatingPointError("particle step did not converge")
        w = 1.0 - xi
        ths = th @ self.B + self.b1 * w * istar
        dths = dzi[:, :nr] @ self.B + self.b1 * (w - istar * dzi[:, nr])
        return self._pack(th, xi, core), ths, dths


class QuasiSteadyShell:
    """The front with a pseudo-steady shell: count d(xi_i^3)/dtau = -3 Istar, theta_s = delta + Istar (1/xi_i - 1).

    ``count`` is the c/c_max at which the shell behind the front counts. With 1, the default, it counts as full and all
    charge moves the front, as in the closed form :func:`u0`; with ``delta`` it is the paper's front balance, Eq. 4.
    A particle whose core holds less than ``v_full`` of its volume counts as full from the next step on and
    takes no more current. ``planar=True`` uses the resistance of a planar shell, 1 - xi_i, in place of
    1/xi_i - 1 (defect).
    """

    def __init__(self, delta=0.9525, s0=1e-3, planar=False, v_full=1e-4, count=1.0):
        self.delta, self.s0, self.planar, self.v_full, self.count = delta, s0, planar, v_full, count

    def initial(self, n):
        """Start shells of thickness ``s0``."""
        return {"v": np.full(n, (1.0 - self.s0) ** 3)}

    def content(self, state):
        """Mean c/c_max of each particle, ``count`` (1 - xi_i^3)."""
        return self.count * (1.0 - state["v"])

    def take(self, state, p):
        """State of the particles ``p``."""
        return {"v": state["v"][p]}

    def step(self, hist, coef, istar, guess=None):
        """One implicit step at flux ``istar``."""
        full = self.full(hist[0])
        v = -(coef[1] * hist[0]["v"] + coef[2] * hist[1]["v"] + 3.0 * istar / self.count) / coef[0]
        v = np.where(full, hist[0]["v"], v)
        if np.any(v <= 0.0):
            raise FloatingPointError("core consumed in the pseudo-steady shell")
        xi, dv = np.cbrt(v), -3.0 / coef[0] / self.count
        if self.planar:
            R, dR = 1.0 - xi, -xi / (3.0 * v)
        else:
            R, dR = 1.0 / xi - 1.0, -1.0 / (3.0 * v * xi)
        th, dth = self.delta + istar * R, R + istar * dR * dv
        return {"v": v}, np.where(full, self.delta, th), np.where(full, 0.0, dth)

    def full(self, state):
        """Particles that count as full."""
        return state["v"] < self.v_full


class SolidSolution:
    """One phase in the whole sphere (delta = 0): spherical finite volumes, nu = 2.

    ``surface="last_cell"`` takes the surface concentration from the last cell centre (defect).
    """

    def __init__(self, nr=40, surface="face"):
        self.nr = nr
        xf = np.linspace(0.0, 1.0, nr + 1)
        # xi = 0: no flux; xi = 1: dtheta/dxi = Istar (outward normal +xi)
        bc = ({"a": 1.0, "b": 0.0, "d": 0.0}, {"a": 1.0, "b": 0.0, "d": 1.0})
        G, _, g1 = construct_grad((nr,), xf, bc=bc, shapes_d=((1,), (1,)))
        Div = construct_div((nr,), xf, nu=2)
        B, b1 = construct_boundary_value_matrices((nr,), xf, bc=bc[1], bound_id=1, shape_d=(1,))
        self.A, self.b = (Div @ G).toarray(), (Div @ g1).toarray()[:, 0]
        self.B, self.b1 = B.toarray()[0], float(b1.toarray()[0, 0])
        self.vol = np.diff(xf ** 3)
        if surface == "last_cell":
            self.B, self.b1 = np.eye(nr)[-1], 0.0

    def initial(self, n):
        """Empty particles."""
        return {"theta": np.zeros((n, self.nr))}

    def content(self, state):
        """Mean c/c_max."""
        return state["theta"] @ self.vol

    def take(self, state, p):
        """State of the particles ``p``."""
        return {"theta": state["theta"][p]}

    def step(self, hist, coef, istar, guess=None):
        """One implicit step at flux ``istar`` (linear)."""
        H = coef[1][:, None] * hist[0]["theta"] + coef[2][:, None] * hist[1]["theta"]
        J = coef[0][:, None, None] * np.eye(self.nr) - self.A
        rhs = np.stack([istar[:, None] * self.b - H, np.broadcast_to(self.b, H.shape)], axis=2)
        sol = np.linalg.solve(J, rhs)
        th = sol[:, :, 0]
        return {"theta": th}, th @ self.B + self.b1 * istar, sol[:, :, 1] @ self.B + self.b1


def _schedule(u_start, u_scale, n):
    """Charges U_k, k = 0, 1, ...: steps proportional to U at first and constant later, smooth in k.

    ln(U/u_start) + 4 (U - u_start)/u_scale = k K/n, with K the value at U = u_scale.
    """
    f = lambda u: np.log(u / u_start) + 4.0 * (u - u_start) / u_scale
    K = f(u_scale)
    u, out = u_start, [u_start]
    for k in range(1, 4 * n):
        for _ in range(50):
            du = (f(u) - k * K / n) / (1.0 / u + 4.0 / u_scale)
            u = u - du if du < u else 0.5 * u
            if abs(du) < 1e-15:
                break
        out.append(u)
        if u > 1.5:
            break
    return np.array(out)


def discharge_particle(particle, istar, n=200, u_scale=None, marks=(), level=1.0, record=False,
                       charges=None):
    """Discharge one particle at constant ``istar`` until theta(1) reaches ``level``.

    The charge U = 3 tau Istar (mean concentration) is the time variable. Steps that end a phase, at the
    disappearance of the core, at a requested charge in ``marks`` and at the end, are solved for their size by
    ``pymrm.checks.find_roots``, so none of these is interpolated. The charge step follows :func:`_schedule`
    with ``n`` steps, or steps through the given ``charges``.

    Returns
    -------
    dict
        ``U``, ``xi`` (0 without core) at the end, ``U_core`` (nan if the core survives), ``marks`` (list of
        (U, xi, theta_s, state)), ``gap`` = content - U, and the histories ``us``, ``ths`` with ``record``.
    """
    I = np.array([float(istar)])
    st = particle.initial(1)
    u = float(particle.content(st)[0])
    front = "core" in st
    grid = _schedule(max(u, 1e-3), 0.9 if u_scale is None else u_scale, n)
    grid = grid if u > 0.0 else np.concatenate([[0.0], grid])
    if charges is not None:
        grid = u + np.asarray(charges)
    offset = u
    todo = sorted(marks)
    hist, hp, first = [st, st], 1.0, True
    out = {"marks": [], "U_core": np.nan, "us": [u], "ths": [np.nan]}

    def take(h, guess=None):
        c = bdf(np.array([h / (3.0 * I[0])]), np.array([hp / (3.0 * I[0])]), np.array([first]))
        if front and guess is None and not first and hist[0]["core"][0] == hist[1]["core"][0]:
            old, older = hist                                   # start Newton from the last two states, extrapolated
            xi = old["xi"] + h / hp * (old["xi"] - older["xi"])
            if xi[0] > max(XI_END, 0.5 * old["xi"][0]) or not old["core"][0]:
                guess = {"theta": old["theta"] + h / hp * (old["theta"] - older["theta"]), "xi": xi}
        return particle.step(hist, c, I, guess)

    def solve(fun, h):
        res = find_roots(fun, 1e-9 * h, h, n_scan=2, xtol=1e-14)
        if len(res["roots"]) != 1:
            raise RuntimeError("event step: " + res["message"])
        return float(res["roots"][0])

    k, restart = 1, []
    while True:
        while grid[k] <= u * (1 + 1e-12) + 1e-15:
            k += 1
        h = grid[k] - u
        if restart:
            h = min(h, restart.pop(0))
        if todo and u + h >= todo[0] - 1e-13:
            h = todo[0] - u
        new, ths, _ = take(h)
        lost = front and bool(hist[0]["core"][0]) and not bool(new["core"][0])
        if ths[0] >= level:
            h = solve(lambda s: float(take(s)[1][0]) - level, h)
            new, ths, _ = take(h)
            lost = False
            u += h
            break
        if lost:                                            # land on xi_i = XI_END, then restart the time scheme
            def core_radius(s):
                q = take(s)[0]
                return float(q["xi"][0]) - XI_END if q["core"][0] else -XI_END
            h = solve(core_radius, h) * (1 + 1e-13)
            new, ths, _ = take(h)
            if new["core"][0]:
                new = dict(new, core=np.array([False]), xi=np.array([XI_END]))
            out["U_core"], out["ths_core"] = u + h, float(ths[0])
        u += h
        hist, hp, first = [new, hist[0]], h, False
        if record:
            out["us"].append(u)
            out["ths"].append(float(ths[0]))
        if lost:
            base = grid[k] - grid[k - 1]
            first, restart = True, [base * 2.0 ** (j - 6) for j in range(7)]
        if todo and abs(u - todo[0]) < 1e-12:
            out["marks"].append((todo.pop(0), float(new["xi"][0]) if front else np.nan, float(ths[0]), new))
    out.update(U=u, state=new, gap=float(particle.content(new)[0]) - u, steps=k)
    if front:
        out["xi"] = float(new["xi"][0]) if new["core"][0] else 0.0
    if record:
        out["us"].append(u)
        out["ths"].append(float(ths[0]))
    out["start"] = offset
    return out


def charges_to_full(c=0.04, floor=1e-5):
    """Charges whose steps shrink toward U = 1, where a small core vanishes with a steep front."""
    v = [0.0]
    while v[-1] < 1.5:
        v.append(v[-1] + max(c * min(v[-1] + 1e-3, abs(1.0 - v[-1])), floor if v[-1] < 1.001 else 1e-2))
    return np.array(v)


def extrapolated(delta, J, nr=20, n=100, levels=3, marks=(), **kw):
    """End of discharge of the resolved front, extrapolated from ``levels`` grids that double cells and steps.

    Both errors are second order, so cells and steps are refined together and one table removes h^2, then h^3.
    Returns U, xi and, for each mark, xi and theta_s, with the last correction as error estimate.
    """
    E = 1.0 - delta
    rows = []
    for k in range(levels):
        p = ShellParticles(nr * 2 ** k, delta, **kw)
        r = discharge_particle(p, J * E, n * 2 ** k, u_scale=min(0.98, u0(J) + E * u1(J)), marks=marks)
        rows.append([r["U"], r["xi"], r["U_core"]] + [q for m in r["marks"] for q in m[1:3]])
    T = np.array(rows)
    for p in range(2, 1 + levels):
        last = T[-1]
        T = (2 ** p * T[1:] - T[:-1]) / (2 ** p - 1)
    v = T[0]
    return {"U": v[0], "xi": v[1], "U_core": v[2], "marks": v[3:].reshape(-1, 2), "err": np.abs(v - last),
            "raw": np.array(rows)}


# ---------------------------------------------------------------------- the electrode
@dataclass(frozen=True)
class Params:
    """Table I (p. A1521), the text values, and the page's readings and choices (SI units)."""

    L: float = 62e-6            # m, electrode thickness, Table I
    eps: float = 0.25           # -, porosity, Table I
    eps_a: float = 0.3407       # -, volume fraction of active material, Table I
    c0: float = 1000.0          # mol/m3, initial salt concentration, Table I (1 M)
    L_s: float = 25e-6          # m, separator, Table I
    eps_s: float = 0.37         # -, separator porosity, CHOSEN (not printed)
    r_o: float = 52e-9          # m, average particle radius, Table I
    sizes: tuple = (1 / 1.2, 1.8)   # radii in units of r_o, Table I; (1.0,) is one size
    D: float = 8e-18            # m2/s, diffusivity in the particles, Table I
    i0_ref: float = 3.14e-2     # A/m2, Table I read in A/cm2 (the page's reading)
    i0_factor: float = 1.0      # 2 normalises i0 to i0_ref at 50 % SOC
    sigma: float = 5e-3         # S/m, matrix conductivity, Table I
    sigma_brug: float = 1.5     # sigma (1 - eps)^1.5 (the page's reading); 0 leaves it uncorrected
    Rc: float = 0.0065          # ohm m2, contact resistance, Table I
    c_max: float = 20950.0      # mol/m3, p. A1521
    delta: float = 0.9525       # -, c_eq/c_max, p. A1520
    t_plus: float = 0.4         # -, transference number, p. A1528
    brug: float = 1.5           # -, Bruggeman exponent of the electrolyte, p. A1521
    T: float = 298.15           # K, CHOSEN (not printed)
    q_max: float = 156.0        # mAh/g, p. A1518
    liquid: bool = True         # False removes every drop in the electrolyte

    @property
    def sigma_eff(self):
        """Effective matrix conductivity, S/m."""
        return self.sigma * (1.0 - self.eps) ** self.sigma_brug

    @property
    def radii(self):
        """Particle radii, m."""
        return np.array(self.sizes) * self.r_o

    @property
    def shares(self):
        """Volume shares of the sizes: same volume and same surface as particles of r_o (p. A1522)."""
        if len(self.sizes) == 1:
            return np.array([1.0])
        a, b = self.sizes
        x = (1.0 - 1.0 / b) / (1.0 / a - 1.0 / b)
        return np.array([x, 1.0 - x])

    @property
    def charge(self):
        """Full charge per electrode area, C/m2."""
        return self.c_max * FARADAY * self.eps_a * self.L

    def mean_flux(self, i_mA):
        """Reaction current of a uniform reaction, A/m2 of particle surface, at ``i_mA`` mA/cm2."""
        return 10.0 * i_mA * self.r_o / (3.0 * self.eps_a * self.L)

    def istar(self, i_mA, D=None):
        """Dimensionless current of one average particle under a uniform reaction."""
        return self.mean_flux(i_mA) * self.r_o / ((self.D if D is None else D) * self.c_max * FARADAY)

    def d_by_hand(self, i_mA, q, window=None):
        """Diffusivity (m2/s) from a capacity ``q`` in mAh/g through the closed form, one size, uniform reaction."""
        window = 1.0 - self.delta if window is None else window
        return self.istar(i_mA, D=1.0) / (window * j_of_u(q / self.q_max))


def kappa(c):
    """Conductivity of the electrolyte, S/m, ``c`` in mol/L, and its derivative (p. A1528)."""
    return (0.0911 + 1.9101 * c - 1.052 * c ** 2 + 0.1554 * c ** 3,
            1.9101 - 2 * 1.052 * c + 3 * 0.1554 * c ** 2)


def d_salt(c):
    """Diffusivity of the salt, m2/s, ``c`` in mol/L, and its derivative (p. A1528)."""
    d = 5.34e-10 * np.exp(-0.65 * c)
    return d, -0.65 * d


class Electrode:
    """Porous electrode with separator; x = 0 at the outer face of the separator, the collector at the other end.

    Unknowns: the reaction current of each size in each electrode cell (in units of the mean), phi_s and phi_e
    in V, and c/c0. The Jacobian is exact; with fewer than 100 unknowns it is kept dense.

    Parameters
    ----------
    P : Params
    particle : ShellParticles or QuasiSteadyShell, optional
        Default the resolved front with 10 cells. A single ``delta`` of the particle must equal ``P.delta``.
    nx, ns : int
        Cells in the electrode and in the separator.
    collector : {"face", "cell"}
        "cell" reads phi_s at the last cell centre instead of the collector face (defect).
    """

    def __init__(self, P=None, particle=None, nx=12, ns=3, collector="face"):
        self.P = P = Params() if P is None else P
        self.particle = ShellParticles(10, P.delta) if particle is None else particle
        own = getattr(self.particle, "delta", None)
        if own is not None and np.ndim(own) == 0 and own != P.delta:
            raise ValueError(f"the particle has delta = {own}, the electrode Params.delta = {P.delta}: "
                             "build the particle with delta=P.delta")
        self.nx, self.ns, self.collector = nx, ns, collector
        n = self.n = nx + ns
        self.ne = ne = ns                                        # first electrode cell
        xf = np.concatenate([np.linspace(0, P.L_s, ns + 1), P.L_s + np.linspace(0, P.L, nx + 1)[1:]])
        self.dx = np.diff(xf)
        self.xc = 0.5 * (xf[1:] + xf[:-1])
        self.eps = np.where(np.arange(n) < ns, P.eps_s, P.eps)
        zero = {"a": 1.0, "b": 0.0, "d": 0.0}                    # boundary fluxes are known and set on the faces
        self.Ge = construct_grad((n,), xf, bc=(zero, zero))[0].toarray()
        self.De = construct_div((n,), xf, nu=0).toarray()        # nu = 0: slab
        self.Gs = construct_grad((nx,), xf[ns:], bc=(zero, zero))[0].toarray()
        self.Ds = construct_div((nx,), xf[ns:], nu=0).toarray()
        self.K = len(P.sizes)
        self.a = 3.0 * P.eps_a * P.shares / P.radii              # 1/m, surface per volume of each size
        self.layout = BlockLayout({"j": (nx, self.K), "phis": (nx, 1), "phie": (n, 1), "salt": (n, 1)}, axis=None)
        self.ix = {k: self.layout.index(k).ravel() for k in ("j", "phis", "phie", "salt")}
        self.rr = np.tile(P.radii, nx)
        self.weight = np.tile(P.shares, nx) / nx                 # share of each particle group in the capacity
        self.beta = 2.0 * (1.0 - P.t_plus) * R_GAS * P.T / FARADAY   # ideal salt, CHOSEN
        self.held = 0

    def _face(self, k, dk):
        """Distance-weighted harmonic face means of cell values and their derivatives with respect to both cells."""
        w = self.dx
        den = w[:-1] / k[:-1] + w[1:] / k[1:]
        f = (w[:-1] + w[1:]) / den
        return f, f / den * w[:-1] / k[:-1] ** 2 * dk[:-1], f / den * w[1:] / k[1:] ** 2 * dk[1:]

    def _flux_block(self, kf, dl, dr, grad):
        """d(-k grad)/dc on the faces from the dependence of k on c."""
        out = np.zeros((self.n + 1, self.n))
        i = np.arange(self.n - 1)
        out[i + 1, i] = -dl * grad[1:-1]
        out[i + 1, i + 1] = -dr * grad[1:-1]
        return out

    def residual(self, z, hist, coef_tau, coef_t, salt_hist, I, memo):
        """Residual and exact Jacobian; ``memo`` keeps the particle states of the last evaluation."""
        P, ix, L, nx, ns = self.P, self.ix, self.layout, self.nx, self.ns
        jm = I / (self.a.sum() * P.L)
        j = L.view(z, "j") * jm
        ps, pe, c = z[ix["phis"]], z[ix["phie"]], z[ix["salt"]]
        if np.any(c <= 0.0):
            raise FloatingPointError("salt exhausted")
        scale = self.rr / (P.D * P.c_max * FARADAY)              # Istar per unit reaction current
        st, th, dth = self.particle.step(hist, coef_tau, j.ravel() * scale, memo.get("state"))
        memo["state"], memo["theta"] = st, th
        if np.any(th >= 1.0):
            raise FloatingPointError("a particle surface is full")
        g = np.zeros(L.size)
        J = np.zeros((L.size, L.size))
        aj = j @ self.a
        daj = np.zeros((nx, nx * self.K))
        for k in range(self.K):
            daj[np.arange(nx), np.arange(nx) * self.K + k] = self.a[k] * jm
        # matrix: d i_s/dx = a j, i_s = -sigma dphi_s/dx; i_s = 0 at the separator, I at the collector
        q = P.L / I
        isf = -P.sigma_eff * (self.Gs @ ps)
        isf[0], isf[-1] = 0.0, I
        g[ix["phis"]] = q * (self.Ds @ isf - aj)
        GG = -P.sigma_eff * self.Gs
        GG[0] = GG[-1] = 0.0
        J[np.ix_(ix["phis"], ix["phis"])] = q * (self.Ds @ GG)
        J[np.ix_(ix["phis"], ix["j"])] = -q * daj
        full, dfull = np.zeros(self.n), np.zeros((self.n, nx * self.K))
        full[ns:], dfull[ns:] = aj, daj
        if P.liquid:
            por = self.eps ** P.brug
            # electrolyte current: d i_e/dx = -a j; i_e = I at the outer separator face, 0 at the collector
            k, dk = kappa(c)
            k, dk = k * por, dk * por
            kf, kl, kr = self._face(k, dk)
            kf = np.concatenate([[0.0], kf, [0.0]])
            lnc = np.log(c)
            drive = self.Ge @ (pe - self.beta * lnc)
            ie = -kf * drive
            ie[0] = I
            g[ix["phie"]] = q * (self.De @ ie + full)
            Jpe = -kf[:, None] * self.Ge
            Jc = self._flux_block(kf, kl, kr, drive) - Jpe * self.beta / c
            J[np.ix_(ix["phie"], ix["phie"])] = q * (self.De @ Jpe)
            J[np.ix_(ix["phie"], ix["salt"])] = q * (self.De @ Jc)
            J[np.ix_(ix["phie"], ix["j"])] = q * dfull
            # salt: eps dc/dt = -dN/dx - (1 - t+) a j/F; N = (1 - t+) I/F at the outer separator face
            d, dd = d_salt(c)
            d, dd = d * por, dd * por
            df, dl, dr = self._face(d, dd)
            df = np.concatenate([[0.0], df, [0.0]])
            gc = P.c0 * (self.Ge @ c)
            N = -df * gc
            n_in = (1.0 - P.t_plus) * I / FARADAY
            N[0] = n_in
            s = P.L / n_in
            g[ix["salt"]] = s * (self.eps * P.c0 * (coef_t[0] * c + salt_hist) + self.De @ N
                                 + (1.0 - P.t_plus) * full / FARADAY)
            Js = self.De @ (-P.c0 * df[:, None] * self.Ge + self._flux_block(df, dl, dr, gc))
            Js[np.diag_indices(self.n)] += self.eps * P.c0 * coef_t[0]
            J[np.ix_(ix["salt"], ix["salt"])] = s * Js
            J[np.ix_(ix["salt"], ix["j"])] = s * (1.0 - P.t_plus) * dfull / FARADAY
            # the charge rows add up to an identity; the first one gives way to phi_e = 0 at the outer face
            h = 0.5 * self.dx[0]
            cf = c[0] + h * n_in / (d[0] * P.c0)
            dcf = 1.0 - h * n_in / (d[0] ** 2 * P.c0) * dd[0]
            r0, s0 = ix["phie"][0], ix["salt"][0]
            g[r0] = pe[0] + h * I / k[0] - self.beta * (lnc[0] - np.log(cf))
            J[r0] = 0.0
            J[r0, r0] = 1.0
            J[r0, s0] = -h * I * dk[0] / k[0] ** 2 - self.beta * (1.0 / c[0] - dcf / cf)
        else:
            g[ix["phie"]], g[ix["salt"]] = pe, c - 1.0
            J[ix["phie"], ix["phie"]] = J[ix["salt"], ix["salt"]] = 1.0
        # kinetics, transfer coefficient 0.5, solved for the overpotential: smooth as theta_s -> 1
        rt = 2.0 * R_GAS * P.T / FARADAY
        cel = np.repeat(c[ns:], self.K)
        i0 = P.i0_ref * P.i0_factor * np.sqrt(cel * th * (1.0 - th))
        y = j.ravel() / (2.0 * i0)
        wy = rt / np.sqrt(1.0 + y * y)
        cell = np.repeat(np.arange(nx), self.K)
        g[ix["j"]] = ps[cell] - pe[ns:][cell] - ocp(th) + rt * np.arcsinh(y)
        dth_j = dth * scale * jm
        diag = (-docp(th) - wy * y * 0.5 * (1.0 - 2.0 * th) / (th * (1.0 - th))) * dth_j + wy * jm / (2.0 * i0)
        J[ix["j"], ix["j"]] = diag
        J[ix["j"], ix["phis"][cell]] = 1.0
        J[ix["j"], ix["phie"][ns:][cell]] = -1.0
        J[ix["j"], ix["salt"][ns:][cell]] = -wy * y * 0.5 / cel
        if "v" in hist[0]:                                       # full pseudo-steady particles: no reaction current
            full = ix["j"][self.particle.full(hist[0])]
            g[full], J[full] = z[full], 0.0
            J[full, full] = 1.0
        return g, J

    def _flux_at(self, level, hist, coef, guess):
        """Flux (Istar) at which each particle surface reaches ``level`` in this step."""
        if "v" in hist[0]:                                       # pseudo-steady: theta_s rises with the flux, bisection
            lo = np.zeros_like(guess)
            hi = top = -(coef[1] * hist[0]["v"] + coef[2] * hist[1]["v"]) / 3.0 * self.particle.count
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                low = self.particle.step(hist, coef, mid)[1] < level
                lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
            return np.minimum(lo, top * (1.0 - 1e-15))
        x, st = guess.copy(), None
        for _ in range(8):
            st, th, dth = self.particle.step(hist, coef, x, st)
            x = x + (level - th) / dth
            if np.abs(level - th).max() < 1e-11:
                break
        return x

    def step(self, hist, h, I, tol=1e-10):
        """One implicit step of ``h`` seconds at current density ``I`` in A/m2; ``hist`` = (new, old, h_prev, first) states."""
        P = self.P
        new, old, hp, first = hist
        r2 = self.rr ** 2 / P.D
        ct = bdf(h, hp, first)
        cp = bdf(h / r2, hp / r2, np.full(len(r2), first))
        parts = (new["p"], old["p"])
        if "v" in new["p"]:                                      # BDF2 must not extrapolate a core below zero volume
            ahead = -(cp[1] * new["p"]["v"] + cp[2] * old["p"]["v"]) / cp[0]
            if np.any((ahead <= 0.25 * new["p"]["v"]) & ~self.particle.full(new["p"])):
                raise FloatingPointError("step too long for a vanishing core")
        z0 = new["z"].copy()
        jm = I / (self.a.sum() * P.L)
        unit = self.rr / (P.D * P.c_max * FARADAY) * jm
        bounds = None
        quasi = "v" in new["p"]
        if quasi or new["theta"].max() > 0.5 * (1.0 + P.delta):
            # theta_s < 1 bounds the flux of every particle; both limits are a few particle solves
            j0 = z0[self.ix["j"]] * unit
            top = self._flux_at(1.0, parts, cp, j0) / unit
            hi = np.full(z0.size, np.inf)
            hi[self.ix["j"]] = top
            bounds = (np.full(z0.size, -np.inf), hi)
            if quasi:
                # start from the surface value of the last step
                hi[self.ix["j"][self.particle.full(new["p"])]] = np.inf
                z0[self.ix["j"]] = self._flux_at(np.minimum(new["theta"], 1.0 - 1e-9), parts, cp, j0) / unit
                z0[self.ix["j"][self.particle.full(new["p"])]] = 0.0
            else:                                                # keep the distance of theta_s to 1, or less
                room = np.abs(top) * np.minimum(1.0, 1.0 - new["theta"])
                z0[self.ix["j"]] = np.minimum(z0[self.ix["j"]], top - 0.5 * room)
        hs = ct[1] * new["z"][self.ix["salt"]] + ct[2] * old["z"][self.ix["salt"]]
        memo = {}
        with np.errstate(invalid="ignore"):                      # a trial state past c_max is nan and is rejected
            sol = newton(self.residual, z0, args=(parts, cp, ct, hs, I, memo), tol=tol, maxfev=40, bounds=bounds,
                         damping="guarded", scale=1.0, stagnation=True)
        if not sol.success:
            raise FloatingPointError(sol.message)
        self.held += sum(int(q["clipped"]) for q in sol.history)
        st, th, _ = self.particle.step(parts, cp, sol.x[self.ix["j"]] * unit, memo["state"])
        if np.any(th >= 1.0):
            raise FloatingPointError("a particle surface is full")
        return {"z": sol.x, "p": st, "theta": th}

    def start(self, I):
        """State before the current ``I`` (A/m2) is switched on: start shells, uniform salt."""
        P, ix = self.P, self.ix
        z = np.zeros(self.layout.size)
        z[ix["j"]], z[ix["salt"]] = 1.0, 1.0
        z[ix["phis"]] = ocp(P.delta) - 2 * R_GAS * P.T / FARADAY * np.arcsinh(P.mean_flux(I / 10) / (2 * P.i0_ref * 0.2))
        p = self.particle.initial(self.nx * self.K)
        return {"z": z, "p": p, "theta": np.full(self.nx * self.K, P.delta)}

    def voltage(self, s, I):
        """Cell potential in V at current density ``I`` in A/m2: phi_s at the collector face minus the contact drop."""
        v = s["z"][self.ix["phis"]][-1] - I * self.P.Rc
        if self.collector == "face":
            v -= 0.5 * self.dx[-1] * I / self.P.sigma_eff
        return float(v)

    def content(self, s):
        """Utilisation of the electrode from the particle contents."""
        return float(self.weight @ self.particle.content(s["p"]))

    def discharge(self, i_mA, levels=(2.5,), marks=(), u_stop=1.0, du_max=0.02, dv_max=0.05, du_min=1e-6,
                  du_first=1e-5, grow=1.5):
        """Constant-current discharge at ``i_mA`` mA/cm2 down to the lowest potential in ``levels``.

        Steps are BDF2 with at most ``du_max`` of the full charge and ``dv_max`` V. The capacity at each level
        (mAh/g) comes from a last step solved for its size, not from interpolation. When the particles cannot
        take the current any more before a level is reached, its capacity is the last converged one and
        ``ended`` says ``"full"``.
        """
        P, I = self.P, 10.0 * i_mA
        sec = P.charge / I
        s = self.start(I)
        u0_ = self.content(s)
        u, hist, du = u0_, (s, s, 1.0, True), du_first
        out = {"q": [], "V": [], "cap": {}, "marks": [], "ended": "V", "steps": 0, "salt_min": 1.0}
        levels, marks = sorted(levels, reverse=True), sorted(marks)
        self.held, v_old, new = 0, None, s
        while u < u_stop - 1e-12 and levels:
            h = min(du, u_stop - u)
            if marks and u + h > marks[0] - 1e-12:
                h = marks[0] - u
            try:
                new = self.step(hist, h * sec, I)
                v = self.voltage(new, I)
                ok = v_old is None or abs(v - v_old) <= dv_max or v < levels[-1]
                if v_old is not None and v < levels[-1] and v_old - v > 2 * dv_max:
                    ok = False
            except (FloatingPointError, ValueError):
                ok = False
            if not ok:
                du = 0.5 * h
                if du < du_min:
                    out["ended"] = "full"
                    break
                continue
            try:
                while levels and v <= levels[0]:
                    lv, x = levels[0], 0.0                       # x = 0: below the level from the start
                    if v_old is not None:
                        res = find_roots(lambda x: self.voltage(self.step(hist, x * sec, I), I) - lv, 1e-3 * h, h,
                                         n_scan=2, xtol=1e-9)
                        if len(res["roots"]) != 1:
                            raise ValueError(f"level {lv}: " + res["message"])
                        x = res["roots"][0]
                    out["cap"][lv] = P.q_max * (u + x)
                    levels.pop(0)
            except (FloatingPointError, ValueError):             # a trial step of the root search failed
                du = 0.5 * h
                if du < du_min:
                    out["ended"] = "full"
                    break
                continue
            u += h
            hist = (new, hist[0], h * sec, False)
            out["q"].append(P.q_max * u)
            out["V"].append(v)
            out["steps"] += 1
            out["salt_min"] = min(out["salt_min"], float(new["z"][self.ix["salt"]].min()))
            if marks and abs(u - marks[0]) < 1e-12:
                marks.pop(0)
                out["marks"].append((u, new))
            du = min(grow * h if v_old is None or abs(v - v_old) < 0.5 * dv_max else h, du_max)
            v_old = v
        for lv in levels:
            out["cap"][lv] = P.q_max * u
        out.update(q=np.array(out["q"]), V=np.array(out["V"]), state=hist[0], held=self.held, u=u,
                   gap=self.content(hist[0]) - u, theta_max=float(hist[0]["theta"].max()))
        return out


def start_potential(P, i_mA, n=200):
    """Potential at t = 0+ from the boundary value problem in x (scipy ``solve_bvp``), theta_s = delta, uniform salt.

    Independent of the finite volumes: eta' = (I - i_s)/kappa - i_s/sigma, i_s' = a j, one mean surface area.
    Returns V and the overpotential at the separator side.
    """
    I = 10.0 * i_mA
    k = kappa(1.0)[0]
    ke, ks = k * P.eps ** P.brug, k * P.eps_s ** P.brug
    a = 3.0 * P.eps_a / P.r_o
    i0 = P.i0_ref * P.i0_factor * np.sqrt(P.delta * (1.0 - P.delta))
    b = 0.5 * FARADAY / (R_GAS * P.T)
    L = P.L

    def f(x, y):
        return np.vstack([L * I * ((1.0 - y[1]) / ke - y[1] / P.sigma_eff),
                          L * a * 2.0 * i0 * np.sinh(-b * y[0]) / I, L * I * (1.0 - y[1]) / ke])
    x = np.linspace(0.0, 1.0, n)
    guess = np.vstack([np.full(n, -np.arcsinh(I / (a * L * 2.0 * i0)) / b), x, 0.0 * x])
    s = solve_bvp(f, lambda p, q: np.array([p[1], q[1] - 1.0, p[2]]), x, guess, tol=1e-9, max_nodes=100000)
    if not s.success:
        raise RuntimeError(s.message)
    phie_L = -I * P.L_s / ks - s.y[2, -1]
    return float(s.y[0, -1] + phie_L + ocp(P.delta) - I * P.Rc), float(s.y[0, 0])


# ---------------------------------------------------------------------- studies of the page
@dataclass(frozen=True)
class Config:
    """One configuration of the page: parameters, grids and the defects of the break table."""

    P: Params = Params()
    nx: int = 12
    nr: int = 10
    surface: str = "face"        # particle surface value
    front: str = "three"         # gradient at the front
    sweep: float = 1.0           # factor on the sweep flux
    collector: str = "face"      # potential read at the collector face
    planar: bool = False         # planar shell resistance in the pseudo-steady route only
    eq4_full: bool = False       # the shell counts as full in the paper's front balance too
    power: int = 3               # exponent of the closed form
    inventory: bool = True       # the first correction counts what the shell still holds
    e_fig2: float = 0.01         # 1 - delta of the solid lines of Fig. A2
    fronts: str = "resolved"     # fronts compared with Fig. A1: "resolved" or "pseudo"
    delta_ratio: float = 0.9525  # delta of the front in the comparison with the solid solution
    hand_window: float = 0.0475  # 1 - delta in the diffusivity by hand (1 takes c_max for c_max - c_eq)
    closed_data: bool = False    # measured capacities replaced by the closed form
    one_sizes: tuple = (1.0,)    # sizes of the one-size electrode
    fv_rc: float = 1.0           # factor on the contact resistance in the finite volumes only
    alt_brug: float = 0.0        # exponent of the conductivity correction in the rejected reading
    both: bool = False           # ohmic resistances changed as well where the diffusivity is raised
    shell_rates: tuple = tuple(sorted(RATES + BETWEEN))   # currents of the comparison with the pseudo-steady shell
    line_shift: float = 0.0      # V, added to the digitised lines of Fig. 5
    coarse: tuple = (12, 10)     # the production grid that is compared with (24, 20)


class Runs:
    """Electrode discharges, each computed once per page run."""

    def __init__(self, ends):
        self.ends = ends         # end potential of each line of Fig. 5
        self.store = {}
        self.count = 0

    def __call__(self, cfg, i_mA, P=None, quasi=False, count=1.0, levels=None, marks=(), grid=None, **kw):
        """Discharge ``P`` (default ``cfg.P``) at ``i_mA`` with the particle model named by ``quasi`` (its shell counts at ``count``)."""
        P = cfg.P if P is None else P
        nx, nr = (cfg.nx, cfg.nr) if grid is None else grid
        levels = tuple(sorted({2.5, self.ends.get(i_mA, 2.5)}) if levels is None else levels)
        planar = cfg.planar and quasi
        key = (P, i_mA, quasi, planar, count, levels, marks, nx, nr, cfg.sweep, cfg.front, cfg.surface, cfg.collector,
               tuple(sorted(kw.items())))
        if key not in self.store:
            part = (QuasiSteadyShell(P.delta, planar=planar, count=count) if quasi
                    else ShellParticles(nr, P.delta, surface=cfg.surface, sweep=cfg.sweep, front=cfg.front))
            self.store[key] = Electrode(P, part, nx=nx, ns=max(3, nx // 4),
                                        collector=cfg.collector).discharge(i_mA, levels=levels, marks=marks, **kw)
            self.count += 1
        return self.store[key]


def no_ohm(P):
    """Both ohmic resistances of the solid removed: matrix conductivity x 1000 and no contact resistance."""
    return replace(P, sigma=1e3 * P.sigma, Rc=0.0)


def lines_fig5(cfg, D):
    """The digitised lines of Fig. 5, shifted by ``cfg.line_shift`` (defect of the break table)."""
    f = D["fig5"]
    return f if cfg.line_shift == 0.0 else f.assign(V_model_line=f.V_model_line + cfg.line_shift)


def orders(e):
    """Observed orders of errors on grids that double."""
    e = np.abs(np.asarray(e))
    return np.log2(e[:-1] / e[1:])


def study_order(cfg, D, runs):
    """C1: error of the utilisation at the test condition T against the check value."""
    ref, I = D["cv"]["U_d0.9525_J1"], 0.0475
    part = lambda nr: ShellParticles(nr, 0.9525, surface=cfg.surface, front=cfg.front, sweep=cfg.sweep)
    e1 = [discharge_particle(part(nr), I, charges=1e-3 * np.arange(1600))["U"] - ref for nr in (10, 20, 40)]
    fine = {n: np.array([discharge_particle(part(nr), I, n, u_scale=0.9)["U"] for nr in (10, 20, 40, 80)])
            for n in (400, 800, 1600)}
    lim = [(4.0 * fine[b] - fine[a]) / 3.0 - ref for a, b in ((400, 800), (800, 1600))]
    o1, o = orders(e1), orders(lim[1])
    return {"c1_planned_10_20": o1[0], "c1_planned_20_40": o1[1],
            "c1_planned_met": bool(np.all((o1 >= 1.8) & (o1 <= 2.2))),
            "c1_order_last": o[-1], "c1_order_step": abs(orders(lim[0])[-1] - o[-1]),
            "c1_err80": abs(lim[1][-1]),
            "_e1": np.array(e1), "_e": lim[1], "_o": o}


def fig_a1_profiles(sweep=1.0):
    """Profiles of Fig. A1 (delta = 0.9, Istar = 0.03) at its five charges on 80 cells."""
    return discharge_particle(ShellParticles(80, 0.9, sweep=sweep), 0.03, 400, u_scale=0.98,
                              marks=[3 * t for t in (0.15, 0.24, 0.3, 0.321, 0.33)])


def study_figA(cfg, D, runs):
    """C2, C3: Appendix A against the digitised lines of Figs. A1 and A2."""
    tau = (0.15, 0.24, 0.3, 0.321, 0.33)
    m = D["A1run"]
    a1 = D["figA1"]
    fr = a1[a1.xi == "front"].set_index("tau_Istar").theta_or_front_radius
    mod = {t: (m["marks"][k, 0] if cfg.fronts == "resolved" else max(1.0 - 3.0 * t, 0.0) ** (1 / 3))
           for k, t in enumerate(tau[:4])}
    R = {"c2_front_gap": max(abs(mod[t] - fr[t]) for t in tau[:4]), "_fronts": [(t, mod[t], fr[t]) for t in tau[:4]]}
    gaps = []
    r = D["A1profiles"] if cfg.sweep == 1.0 else fig_a1_profiles(cfg.sweep)
    for k, t in enumerate(tau):
        st = r["marks"][k][3]
        rf = np.cbrt(3.0 * st["rf3"][0])
        pts = a1[(a1.tau_Istar == t) & (a1.xi != "front")]
        gaps += list(np.interp(pts.xi.astype(float), 0.5 * (rf[1:] + rf[:-1]), st["theta"][0]) - pts.theta_or_front_radius)
    R["a1_profile_gap"], R["_a1_n"] = float(np.max(np.abs(gaps))), len(gaps)
    a2 = D["figA2"]
    ut, co = a2[a2.quantity == "utilisation"], a2[a2.quantity == "core"]
    J = ut.Istar.to_numpy() / cfg.e_fig2
    R["c3_max"] = float(np.max(np.abs(ut.value / u0(J, cfg.power) - 1.0)))
    J = co.Istar.to_numpy() / cfg.e_fig2
    R["a2_core_closed"] = float(np.max(np.abs(co.value - J / (1.0 + J))))
    key = ("core of Fig. A2", cfg.e_fig2)                        # independent of the sweep flux and the fronts
    if key not in runs.store:
        runs.store[key] = np.array([extrapolated(1.0 - cfg.e_fig2, i / cfg.e_fig2, nr=10, levels=2)["xi"] for i in co.Istar])
    R["a2_core_gap"] = float(np.max(np.abs(co.value - runs.store[key])))
    R["_c3_n"], R["_core_n"] = len(ut), len(co)
    return R


def study_dashed(cfg, D, runs):
    """The dashed lines of Fig. A2 (hand reads): the resolved front at delta = 0.9 and the solid solution."""
    out = []
    for q in D["figA2d"].itertuples():
        if q.delta == 0:
            v = solid_utilisation(q.Istar * cfg.e_fig2 / 0.01)
        else:
            r = extrapolated(0.9, q.Istar / 0.1 * cfg.e_fig2 / 0.01, nr=10, levels=2)
            v = r["U"] if q.quantity == "utilisation" else r["xi"]
        out.append((q.delta, q.quantity, q.Istar, q.value, float(v)))
    rel = lambda d: max(abs(o[4] / o[3] - 1.0) for o in out if o[0] == d and o[1] == "utilisation")
    # straight log-log segment between the series values at Istar = 1 and 10, at the reads that lie between them
    ends = np.log([solid_utilisation(1.0), solid_utilisation(10.0)])
    seg = [(o[2], o[3], float(np.exp(np.interp(np.log10(o[2] * cfg.e_fig2 / 0.01), (0.0, 1.0), ends))))
           for o in out if o[0] == 0 and 1.0 < o[2] < 10.0]
    return {"a2_segments": max(abs(b / a - 1.0) for _, a, b in seg), "_seg": seg,
            "a2_dashed_09": rel(0.9), "a2_dashed_0": rel(0.0), "_dashed": out,
            "a2_dashed_core": max(abs(o[4] - o[3]) for o in out if o[1] == "core")}


def study_closed(cfg, D, runs):
    """C4, C5: error of the closed form and the first correction, against the resolved front."""
    R = {}
    for d in (0.99, 0.9525, 0.9):
        J, U = D["scan"][d]
        err = u0(J, cfg.power) / U - 1.0
        worst = np.max(np.abs(err))
        if cfg.power == 3:
            worst = max(worst, abs(D["worst"][d][0]))
        R[f"c4_worst_{d:g}"] = float(worst)
    g = [(D["near"][E] - u0(1.0)) / E for E in (0.01, 0.005)]
    lim = 2.0 * g[1] - g[0]
    R.update(c5_limit=lim, c5_gap=abs(lim - u1(1.0, cfg.inventory)))
    J, U = D["scan"][0.9525]
    R["first_correction_worst"] = float(np.max(np.abs((u0(J, cfg.power) + 0.0475 * u1(J, cfg.inventory)) / U - 1.0)))
    R["surface_quasi"] = 0.9 + 0.03 * (1.0 / (1.0 - 3 * 0.321) ** (1 / 3) - 1.0) * (1.0 if cfg.power == 3 else 1.1)
    return R


def study_ratio(cfg, D, runs):
    """C6: current at 80 % of the charge, solid solution over front, equal diffusivity."""
    d = cfg.delta_ratio
    if d == 0.9525:
        front = D["I80"]
    else:
        front = (1.0 - d) * find_roots(lambda J: extrapolated(d, J, levels=2)["U"] - 0.8, 1.0, 2.0, n_scan=2,
                                       xtol=1e-5)["roots"][0]
    s = D["I80_solid"]
    return {"c6_ratio": s / front, "c6_closed": s / (j_of_u(0.8) * (1.0 - d)),
            "c6_limit": np.pi / (4.0 * (1.0 - d)), "c6_same_range": front / (1.0 - d) / s}


def study_solid(cfg, D, runs):
    """The finite volumes of ``SolidSolution`` against the eigenfunction series at the current that fills 80 %."""
    i = D["I80_solid"]
    u = [discharge_particle(SolidSolution(n, surface=cfg.surface), i, 200)["U"] for n in (20, 40, 80)]
    return {"solid_fv": abs(u[-1] - 0.8), "_solid": u}


def study_hand(cfg, D, runs):
    """C7 and the closed-form part of C8: diffusivity by hand and one size on four measured capacities."""
    P, q = cfg.P, D["ends"]
    h = [P.d_by_hand(1.3, x, cfg.hand_window) for x in (129.0, 130.0, 131.0)]
    R = {"c7_low": min(h) * 1e18, "c7_high": max(h) * 1e18, "c7_130": h[1] * 1e18}
    i = np.array([0.26, 0.65, 1.3, 2.6])
    m = np.array([q[k] for k in i])
    if cfg.closed_data:
        m = 156.0 * u0(0.9 * i)
    from scipy.optimize import minimize_scalar
    f = lambda ls: np.sqrt(np.mean((156.0 * u0(np.exp(ls) * i) - m) ** 2))
    grid = np.linspace(-4.0, 3.0, 57)
    v = np.array([f(g) for g in grid])
    if np.sum(np.diff(np.sign(np.diff(v))) != 0) != 1:
        raise RuntimeError("the scale of J has more than one extreme")
    b = int(np.sum(np.diff(v) < 0))
    s = minimize_scalar(f, bounds=(grid[b - 1], grid[b + 1]), method="bounded", options=dict(xatol=1e-10))
    R.update(c8_closed_rms=s.fun, c8_closed_D=P.istar(1.0, D=1.0) / (cfg.hand_window * np.exp(s.x)) * 1e18)
    # one particle: the resolved front makes the charge, the closed form reads the diffusivity back, over the true one
    for J, U in zip(*D["scan"][0.9525]):
        if J in (0.5, 1.0):
            R[f"hand_ratio_J{J:g}"] = J * 0.0475 / (cfg.hand_window * j_of_u(u0(J) if cfg.closed_data else U))
    R["_hand"] = [P.d_by_hand(k, q[k], cfg.hand_window) * 1e18 for k in i]
    return R


def study_onesize(cfg, D, runs):
    """C8 in the electrode, and the one-size lines of Fig. 4b (hand reads of their ends)."""
    i = (0.26, 0.65, 1.3, 2.6)
    m = np.array([D["ends"][k] for k in i])
    rms, ends = {}, {q.i_mA_cm2: q for q in D["fig4b"].itertuples()}
    lev = lambda k, d: tuple(sorted({2.5, ends[k].V_model_line})) if d == 5e-18 and k in ends else None
    for d in (5e-18, 5.5e-18, 8e-18) if len(cfg.one_sizes) == 1 else (5.5e-18, 8e-18):
        P1 = replace(cfg.P, sizes=cfg.one_sizes, D=d)
        rms[d] = float(np.sqrt(np.mean([(runs(cfg, k, P1, levels=lev(k, d))["cap"][2.5] - q) ** 2 for k, q in zip(i, m)])))
    two = [runs(cfg, k, cfg.P if len(cfg.one_sizes) == 1 else replace(cfg.P, sizes=(1.0,)))["cap"][2.5] for k in i]
    P1 = replace(cfg.P, sizes=cfg.one_sizes, D=5e-18)
    f4 = [runs(cfg, k, P1, levels=lev(k, 5e-18))["cap"][q.V_model_line] - q.q_mAh_g for k, q in ends.items()]
    return {"c8_electrode_rms": rms[5.5e-18], "c8_best_rms": min(rms.values()), "c8_two_rms":
            float(np.sqrt(np.mean((np.array(two) - m) ** 2))), "fig4b_gap": float(np.max(np.abs(f4))),
            "_rms": rms, "_fig4b": f4}


def study_unit(cfg, D, runs):
    """C9: start potential at 0.26 mA/cm2 with Table I's exchange current as printed and no ohmic resistance."""
    P = cfg.P
    v = [start_potential(replace(no_ohm(P), i0_ref=P.i0_ref * 1e-4, i0_factor=k), 0.26)[0] for k in (1.0, 2.0)]
    # kinetic drop (mV) at the mean rate of 2.6 mA/cm2 and theta_s = delta, in the page's unit
    kin = [2e3 * R_GAS * P.T / FARADAY * np.arcsinh(P.mean_flux(2.6) / (2.0 * k * P.i0_ref * np.sqrt(P.delta * (1.0 - P.delta))))
           for k in (1.0, 2.0)]
    return {"c9_max": max(v), "c9_plain": v[0], "c9_normalised": v[1], "kinetic_plain": kin[0], "kinetic_normalised": kin[1]}


def score(runs, cfg, P, D, rates=RATES):
    """Capacity error at each line's end potential (mAh/g) and rms (mV) up to 80 % of its end, Fig. 5."""
    dq, dv = {}, {}
    f = lines_fig5(cfg, D)
    for i in rates:
        r = runs(cfg, i, P)
        end = D["line_ends"][i]
        dq[i] = r["cap"][end[1]] - end[0]
        g = f[(f.i_mA_cm2 == i) & (f.q_mAh_g <= 0.8 * end[0]) & (f.q_mAh_g < r["q"][-1])]
        if len(g):
            dv[i] = 1e3 * float(np.sqrt(np.mean((np.interp(g.q_mAh_g, r["q"], r["V"]) - g.V_model_line) ** 2)))
    return dq, dv


def plateau_rms(dv, D):
    """Root mean square over the points of the lines at 0.65 to 3.8 mA/cm2, mV."""
    n = {i: int(np.sum((D["fig5"].i_mA_cm2 == i) & (D["fig5"].q_mAh_g <= 0.8 * D["line_ends"][i][0]))) for i in RATES}
    k = (0.65, 1.3, 2.6, 3.8)
    return float(np.sqrt(sum(n[i] * dv[i] ** 2 for i in k) / sum(n[i] for i in k)))


def refit_contact(runs, cfg, P, D):
    """rms (mV) on the same points after the contact resistance is refitted, and its factor; the drop is linear in it."""
    f, d, I = lines_fig5(cfg, D), [], []
    for i in (0.65, 1.3, 2.6, 3.8):
        r = runs(cfg, i, P)
        g = f[(f.i_mA_cm2 == i) & (f.q_mAh_g <= 0.8 * D["line_ends"][i][0])]
        d.append(np.interp(g.q_mAh_g, r["q"], r["V"]) - g.V_model_line)
        I.append(np.full(len(g), 10.0 * i))
    d, I = np.concatenate(d), np.concatenate(I)
    rc = (I @ d) / (I @ I)
    return 1e3 * float(np.sqrt(np.mean((d - rc * I) ** 2))), 1.0 + rc / P.Rc


def study_fig5(cfg, D, runs):
    """C10: the electrode against the six model lines of Fig. 5 and against the measured symbols."""
    dq, dv = score(runs, cfg, cfg.P, D)
    s = D["symbols"]
    g, own = [], []
    for i in RATES:
        r = runs(cfg, i, cfg.P)
        k = s[(s.i_mA_cm2 == i) & (s.q_mAh_g <= min(D["line_ends"][i][0], r["q"][-1]))]
        f = lines_fig5(cfg, D)
        f = f[f.i_mA_cm2 == i].sort_values("q_mAh_g")
        g.append((np.interp(k.q_mAh_g, r["q"], r["V"]) - k.V).to_numpy())
        own.append((np.interp(k.q_mAh_g, f.q_mAh_g, f.V_model_line) - k.V).to_numpy())
    mv = lambda a: 1e3 * float(np.sqrt(np.mean(np.concatenate(a) ** 2)))
    cap = {i: runs(cfg, i, cfg.P)["cap"][2.5] for i in RATES}
    R = {f"cap_{i:g}": cap[i] for i in RATES}
    R.update(c10_max=max(abs(v) for v in dq.values()), c10_plateau=plateau_rms(dv, D), loss_26=156.0 - cap[2.6],
             meas_cap_gap=max(abs(cap[i] - D["ends"][i]) for i in RATES),
             meas_rms=mv(g), meas_rms_line=mv(own), meas_n=sum(len(v) for v in g),
             _dq=dq, _dv=dv, _sym={i: (mv([a]), mv([b]), len(a)) for i, a, b in zip(RATES, g, own)})
    return R


def study_shell(cfg, D, runs):
    """C11: capacity at 2.5 V with the resolved front minus the pseudo-steady shell, six currents and two near the largest."""
    g = {i: runs(cfg, i)["cap"][2.5] - runs(cfg, i, quasi=True)["cap"][2.5] for i in cfg.shell_rates}
    return {"c11_max": max(abs(v) for v in g.values()), "_gap": g, **{f"c11_{i:g}": g[i] for i in g}}


def study_count(cfg, D, runs):
    """The same with the shell counted at c_eq, as in the paper's front balance (Eq. 4), at two currents."""
    n = 1.0 if cfg.eq4_full else cfg.P.delta
    return {f"count_eq_{i:g}": runs(cfg, i)["cap"][2.5] - runs(cfg, i, quasi=True, count=n)["cap"][2.5] for i in (0.3, 2.6)}


def halved(P):
    """Both ohmic resistances of the solid halved: matrix conductivity x 2, contact resistance / 2."""
    return replace(P, sigma=2.0 * P.sigma, Rc=0.5 * P.Rc)


def study_equal(cfg, D, runs):
    """Capacity won back by equal factors of 2: diffusivity x 2 against both ohmic resistances / 2, at 2.5 and 2.634 V."""
    P, V = cfg.P, (2.5, 2.634)

    def gains(Q, i):
        fast = replace(halved(Q) if cfg.both else Q, D=2.0 * Q.D)
        base, *c = [runs(cfg, i, X, levels=V)["cap"] for X in (Q, fast, halved(Q))]
        return [[x[v] - base[v] for v in V] for x in c]          # [diffusivity, resistances][level]
    g = {i: gains(P, i) for i in (2.6, 3.8, 6.5)}
    lead = {i: [a - b for a, b in zip(*g[i])] for i in g}        # diffusivity minus resistances
    base = lambda i: runs(cfg, i, P, levels=V)["cap"][2.5]
    small = {i: runs(cfg, i, replace(P, r_o=P.r_o / np.sqrt(2.0)), levels=V)["cap"][2.5] - base(i) for i in (2.6, 6.5)}
    R = {"eq_radius_2.6": small[2.6], "eq_radius_6.5": small[6.5], "eq_lead_2.6": lead[2.6][0], "eq_lead_3.8": lead[3.8][0],
         "eq_lead_6.5": -lead[6.5][0], "eq_tie_3.8": abs(lead[3.8][1]), "_equal": g,
         "_both": {i: runs(cfg, i, halved(replace(P, D=2.0 * P.D)), levels=V)["cap"][2.5] - base(i) for i in g}}
    R["eq_diffusion_after_6.5"] = R["_both"][6.5] - g[6.5][1][0]  # diffusivity x 2 with the resistances already halved
    for i in (2.6, 6.5):
        R[f"eq_diffusion_{i}"], R[f"eq_ohmic_{i}"] = g[i][0][0], g[i][1][0]
    if P == Params():                                            # the same order with half the exchange current density
        h = {i: gains(replace(P, i0_ref=0.5 * P.i0_ref), i) for i in (2.6, 6.5)}
        R.update(_half=h, eq_half_i0=min(h[2.6][0][0] - h[2.6][1][0], h[6.5][1][0] - h[6.5][0][0]))
    return R


def study_turn(cfg, D, runs):
    """Lead of the diffusivity x 2 over both ohmic resistances / 2 at two currents around the turn, 2.5 V."""
    P, R = cfg.P, {}
    for i in (4.5, 4.7):
        fast = replace(halved(P) if cfg.both else P, D=2.0 * P.D)
        R[f"turn_{i:g}"] = runs(cfg, i, fast)["cap"][2.5] - runs(cfg, i, halved(P))["cap"][2.5]
    return R


def study_low(cfg, D, runs):
    """Capacity won back at 2.5 V by halving both ohmic resistances at two lower currents."""
    return {f"low_ohmic_{i:g}": runs(cfg, i, halved(cfg.P))["cap"][2.5] - runs(cfg, i)["cap"][2.5] for i in (0.65, 1.3)}


def study_split(cfg, D, runs):
    """C12: capacities at 2.6 mA/cm2 with one cause of loss removed, and Fig. 7c."""
    P = cfg.P
    fast = replace(no_ohm(P) if cfg.both else P, D=1e3 * P.D)
    r7 = runs(cfg, 2.6, fast, levels=(2.5, 2.634), **FINE)
    q = {("base", 2.6): runs(cfg, 2.6, P)["cap"][2.5], ("fast", 2.6): r7["cap"][2.5],
         ("free", 2.6): runs(cfg, 2.6, no_ohm(P))["cap"][2.5], ("free", 6.5): runs(cfg, 6.5, no_ohm(P))["cap"][2.5]}
    q["contact", 2.6] = runs(cfg, 2.6, replace(P, Rc=0.0), levels=(2.5,))["cap"][2.5]
    q["matrix", 2.6] = runs(cfg, 2.6, replace(P, sigma=1e3 * P.sigma), levels=(2.5,))["cap"][2.5]
    a, b = q["fast", 2.6] - q["base", 2.6], q["free", 2.6] - q["base", 2.6]
    at = lambda V, qq: float(np.interp(-2.634, -np.asarray(V), qq))     # charge at 2.634 V, the end of that line
    f5 = D["fig5"][D["fig5"].i_mA_cm2 == 2.6].sort_values("q_mAh_g")
    f5 = f5[f5.q_mAh_g > 60]
    own = 146.0 - at(f5.V_model_line, f5.q_mAh_g)
    ra, rb = runs(cfg, 2.6, P), runs(cfg, 2.6, no_ohm(P))
    ohm = at(rb["V"], rb["q"]) - at(ra["V"], ra["q"])
    f7 = D["fig7"]
    line = f7[f7.q_mAh_g <= 120]
    return {"c12_ratio": a / b, "c12_diffusion": a, "c12_ohmic": b,
            "c13_free": q["free", 6.5], "single_contact": q["contact", 2.6],
            "single_matrix": q["matrix", 2.6],
            "fig7_recovery": own, "fig7_ratio": own / ohm, "ohm_2634": ohm,
            "ratio_2634": (r7["cap"][2.634] - at(ra["V"], ra["q"])) / ohm, "fig7_end": r7["cap"][2.634] - 146.0,
            "fig7_rms": 1e3 * float(np.sqrt(np.mean((np.interp(line.q_mAh_g, r7["q"], r7["V"]) - line.V_model_line) ** 2))),
            "_q": q, "_ended": r7["ended"]}


def study_start(cfg, D, runs):
    """C14: potential of the first instant, finite volumes against the boundary value problem, 2.6 mA/cm2."""
    P = cfg.P
    ref = start_potential(P, 2.6)[0]
    gap = []
    for nx in (10, 20, 40):
        e = Electrode(replace(P, Rc=cfg.fv_rc * P.Rc), nx=nx, ns=max(3, nx // 4), collector=cfg.collector)
        s = e.start(26.0)
        gap.append(1e3 * abs(e.voltage(e.step((s, s, 1.0, True), 1e-7 * P.charge / 26.0, 26.0), 26.0) - ref))
    return {"c14_last": gap[-1], "c14_ratio_max": max(gap[1] / gap[0], gap[2] / gap[1]),
            "start_26": ref, "_start_gap": gap}


def study_balance(cfg, D, runs):
    """C15: charge taken up minus charge passed, one particle and the electrode; Newton's round-off."""
    a = discharge_particle(ShellParticles(20, 0.9525, sweep=cfg.sweep), 0.0475, 100)["gap"]
    b = runs(cfg, 2.6)["gap"]
    return {"c15_particle": abs(a), "c15_electrode": abs(b)}


def study_grid(cfg, D, runs):
    """Capacities and pseudo-steady gaps on the production grid against 24 cells and 20 shells; the run with D x 1000."""
    d = []
    for i in (0.26, 2.6, 6.5):
        a, b = runs(cfg, i, grid=cfg.coarse)["cap"][2.5], runs(cfg, i, grid=(24, 20))["cap"][2.5]
        d.append(abs(a - b))
        if i == 0.26:
            w = [v - runs(cfg, i, quasi=True, grid=g)["cap"][2.5] for v, g in ((a, cfg.coarse), (b, (24, 20)))]
    fast, V = replace(cfg.P, D=1e3 * cfg.P.D), (2.5, 2.634)       # steps four times longer and half the cells
    n = runs(cfg, 2.6, fast, levels=V, grid=cfg.coarse)["cap"][2.5] - runs(cfg, 2.6, fast, levels=V, **FINE)["cap"][2.5]
    return {"grid_cap": max(d), "c11_grid": abs(w[1] - w[0]), "c12_numerics": abs(n)}


def fluxes(run, e, P, x, mark=0):
    """Flux of the small and the large particles at ``x`` (um) in 1e-7 mol/(m2 s) at a mark of a run."""
    z = run["marks"][mark][1]["z"]
    jm = 26.0 / (e.a.sum() * P.L)
    j = e.layout.view(z, "j") * jm / FARADAY * 1e7
    xc = (e.xc[e.ne:] - P.L_s) * 1e6
    return [np.interp(x, xc, j[:, k]) for k in range(e.K)]


def fig6_rms(cfg, P, D, runs):
    """Root mean square gaps to Fig. 6 at 2.6 mA/cm2, large and small particles, in 1e-7 mol/(m2 s).

    First the digitised lines at 2.2 mAh/g, then the hand reads of the lines at 20, 40, 60 and 80 mAh/g.
    """
    qs = (2.2, 20.0, 40.0, 60.0, 80.0)
    r = runs(cfg, 2.6, P, levels=(1.5,), marks=tuple(q / 156.0 for q in qs), grid=(24, 10), u_stop=80.0 / 156.0 + 1e-3)
    e = Electrode(P, nx=24, ns=6)
    out = {}
    for k, q in enumerate(qs):
        f = D["fig6b"] if k else D["fig6"]
        for m, size in ((1, "large"), (0, "small")):
            g = f[(f["size"] == size) & (f.q_mAh_g == q)]
            gap = np.nan if k >= len(r["marks"]) else fluxes(r, e, P, g.x_um.to_numpy(float), k)[m] - g["minus_flux_1e-7_mol_m2_s"]
            out.setdefault((k > 0, size), []).append(np.atleast_1d(gap))
    rms = lambda v: float(np.sqrt(np.mean(np.concatenate(v) ** 2)))
    return tuple(rms(out[k, size]) for k in (False, True) for size in ("large", "small"))


READINGS = (("A: sigma corrected, i0 in A/cm2", {}),
            ("i0 normalised at 50 % SOC", dict(i0_factor=2.0)),
            ("sigma uncorrected", dict(sigma_brug="alt")),
            ("i0 x 0.5", dict(i0_ref=0.5 * 3.14e-2)),
            ("i0 in A/m2 as printed", dict(i0_ref=3.14e-6)),
            ("no drop in the electrolyte", dict(liquid=False)))


def reading(cfg, name):
    """Parameters of one named reading."""
    kw = dict(dict(READINGS)[name])
    if kw.get("sigma_brug") == "alt":
        kw["sigma_brug"] = cfg.alt_brug
    return replace(cfg.P, **kw)


def study_readings(cfg, D, runs):
    """Every reading of an unprinted step on Fig. 5, one change per row, and on Fig. 6."""
    T = {}
    used = ("A: sigma corrected, i0 in A/cm2", "i0 normalised at 50 % SOC", "sigma uncorrected")
    for name, _ in READINGS:
        if cfg.P != Params() and name not in used[::2]:               # a break row needs the claimed readings only
            continue
        P = reading(cfg, name)
        dq, dv = score(runs, cfg, P, D)
        T[name] = (dq, dv, plateau_rms(dv, D) if all(i in dv for i in (0.65, 1.3, 2.6, 3.8)) else np.nan)
    rc = {name: refit_contact(runs, cfg, reading(cfg, name), D) for name in T if name in (*used[:2], "i0 x 0.5")}
    R = {"contact_" + k: rc[n][0] for k, n in (("plain", used[0]), ("normalised", used[1]), ("half", "i0 x 0.5")) if n in rc}
    six = {}
    A = cfg.P
    for name, P in (("A", A), ("A, i0 x 0.5", replace(A, i0_ref=0.5 * A.i0_ref)),
                    ("A, i0 x 0.1", replace(A, i0_ref=0.1 * A.i0_ref)),
                    ("i0 in A/m2 as printed", replace(A, i0_ref=1e-4 * A.i0_ref)),
                    ("i0 normalised", replace(A, i0_factor=2.0)),
                    ("sigma uncorrected", replace(A, sigma_brug=cfg.alt_brug)),
                    ("sigma uncorrected, i0 x 0.1", replace(A, sigma_brug=cfg.alt_brug, i0_ref=0.1 * A.i0_ref)),
                    ("no drop in the electrolyte", replace(A, liquid=False))):
        if cfg.P != Params() and name in ("i0 normalised", "no drop in the electrolyte", "A, i0 x 0.1", "sigma uncorrected, i0 x 0.1"):
            continue
        six[name] = fig6_rms(cfg, P, D, runs)
    unc = [v[0] for k, v in six.items() if k.startswith("sigma unc")]
    cor = [six[k][0] for k in ("A", "A, i0 x 0.5", "A, i0 x 0.1", "i0 in A/m2 as printed") if k in six]
    if used[1] in T:
        R["plateau_normalised"] = T[used[1]][2]
    return {**R, "_rc": rc, "plateau_uncorrected": T["sigma uncorrected"][2],
            "c10_uncorrected": max(abs(v) for v in T["sigma uncorrected"][0].values()),
            "fig6_A": six["A"][0], "fig6_half": six["A, i0 x 0.5"][0], "fig6_printed": six["i0 in A/m2 as printed"][0],
            "fig6_A_later": six["A"][2], "fig6_printed_later": six["i0 in A/m2 as printed"][2],
            "fig6_half_later": six["A, i0 x 0.5"][2],
            "fig6_sigma_margin": min(unc) / max(cor), "_T": T, "_six": six}


def refit(cfg, D, brug):
    """Refit i0 and Rc on the plateaus of Fig. 5; the contact drop is linear and is projected out.

    Returns the factors on i0 and Rc, the conductivity and the rms in mV.
    """
    from scipy.optimize import least_squares
    f, k = D["fig5"], (0.65, 1.3, 2.6, 3.8)
    pts = {i: f[(f.i_mA_cm2 == i) & (f.q_mAh_g <= 0.8 * D["line_ends"][i][0])] for i in k}
    I = np.concatenate([np.full(len(pts[i]), 10.0 * i) for i in k])
    base, contact = replace(cfg.P, sigma_brug=brug), {}

    def misfit(z):
        P = replace(base, i0_ref=base.i0_ref * np.exp(z[0]))
        d = []
        for i in k:
            r = Electrode(P, ShellParticles(8, P.delta), nx=cfg.nx).discharge(
                i, levels=(1.5,), u_stop=0.82 * D["line_ends"][i][0] / 156.0, du_max=0.03, du_first=1e-4, grow=1.8)
            d.append(np.interp(pts[i].q_mAh_g, r["q"], r["V"]) - pts[i].V_model_line)
        d = np.concatenate(d)
        rc = (I @ d) / (I @ I)
        contact[float(z[0])] = rc
        return 1e3 * (d - rc * I)
    s = least_squares(misfit, [0.0], diff_step=0.03, xtol=1e-2, ftol=1e-2, max_nfev=6)
    return {"i0": float(np.exp(s.x[0])), "Rc": 1.0 + contact[float(s.x[0])] / base.Rc,
            "sigma": base.sigma_eff, "rms": float(np.sqrt(np.mean(s.fun ** 2)))}


def study_refit(cfg, D, runs):
    """The exchange current density and the contact resistance refitted for each reading of sigma."""
    def fit(brug):
        key = ("refit", replace(cfg.P, sigma_brug=brug))
        if key not in runs.store:
            runs.store[key] = refit(cfg, D, brug)
        return runs.store[key]
    a, b = fit(cfg.P.sigma_brug), fit(cfg.alt_brug)
    return {"refit_corrected": a["rms"], "refit_uncorrected": b["rms"], "_refit": (a, b)}


def study_ragone(cfg, D, runs):
    """Energy at given power against the lines of Fig. 8 (hand reads), 1.3 to 3.8 mA/cm2 and no resistance to 6.5."""
    P = cfg.P
    mass = P.eps_a * P.L * 3.6e6                                 # g/m2, density 3.6 g/cm3 (p. A1519)
    out = []
    for line, Q, rates in (("present cell", P, (1.3, 2.6, 3.8)), ("no ohmic resistance", no_ohm(P), (1.3, 2.6, 6.5))):
        g = D["fig8"][D["fig8"].line == line]
        for i in rates:
            r = runs(cfg, i, Q, )
            cap = r["cap"][2.5]
            k = r["q"] < cap
            q, V = np.r_[0.0, r["q"][k], cap], np.r_[r["V"][0], r["V"][k], 2.5]
            E = np.trapezoid(V, q) * mass * 1e-3
            pw = E * 10.0 * i / (cap * mass * 1e-3)
            fig = float(np.exp(np.interp(np.log(pw), np.log(g.power_W_m2), np.log(g.energy_Wh_m2))))
            out.append((line, i, pw, E, fig))
    return {"fig8_rel": max(abs(o[3] / o[4] - 1.0) for o in out), "_ragone": out}


STUDIES = {"order": study_order, "figA": study_figA, "dashed": study_dashed, "closed": study_closed,
           "ratio": study_ratio, "solid": study_solid, "hand": study_hand, "onesize": study_onesize, "unit": study_unit, "fig5": study_fig5,
           "shell": study_shell, "count": study_count, "equal": study_equal, "turn": study_turn, "low": study_low, "split": study_split, "start": study_start, "balance": study_balance,
           "grid": study_grid, "readings": study_readings, "refit": study_refit,
           "ragone": study_ragone}


def run_studies(cfg, names, D, runs, times=None):
    """Run the named studies and merge their results."""
    import time
    out = {}
    for n in names:
        t = time.time()
        out.update(STUDIES[n](cfg, D, runs))
        if times is not None:
            times[n] = time.time() - t
    return out


def particle_tables():
    """Everything the page needs from the resolved front alone: the check rows and the tables behind the studies."""
    cv, T = {}, {"scan": {}, "worst": {}, "near": {}}
    from scipy.optimize import minimize_scalar
    Js = (0.15, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0)
    for J in (0.5, 1.0, 3.0, 10.0):
        cv[f"U0_J{J:g}"], cv[f"U1_J{J:g}"] = u0(J), u1(J)
    for d in (0.99, 0.9525, 0.9):
        U = []
        for J in Js:
            # a small core needs small charge steps; a large one is smooth
            n = 100 if not 0.2 < J < 0.7 else 400 if d > 0.98 and J < 0.4 else 200
            r = extrapolated(d, J, nr=10 if J >= 2 else 20, n=n)
            U.append(r["U"])
            cv[f"U_d{d:g}_J{J:g}"], cv[f"xi_d{d:g}_J{J:g}"] = r["U"], r["xi"]
        T["scan"][d] = (np.array(Js), np.array(U))
        err = 1.0 - u0(np.array(Js)) / np.array(U)                # signed: the start shell turns it at large J
        if np.sum(np.diff(np.sign(np.diff(err))) != 0) != 1:
            raise RuntimeError("the error of the closed form has more than one extreme in the scan")
        k = int(np.sum(np.diff(err) > 0))
        f = lambda lj: -abs(u0(np.exp(lj)) / extrapolated(d, np.exp(lj), levels=2, n=200)["U"] - 1.0)
        m = minimize_scalar(f, bounds=(np.log(Js[k - 1]), np.log(Js[k + 1])), method="bounded", options=dict(xatol=5e-3))
        T["worst"][d] = (float(m.fun), float(np.exp(m.x)))
        cv[f"worst_err_d{d:g}"], cv[f"worst_J_d{d:g}"] = T["worst"][d]

        def core(lj):
            J = np.exp(lj)
            r = discharge_particle(ShellParticles(20, d), J * (1 - d), charges=charges_to_full())
            return r["xi"] if np.isnan(r["U_core"]) else (r["ths_core"] - 1.0) / (1 - d)
        cv[f"J_core_gone_d{d:g}"] = np.exp(find_roots(core, np.log(0.02), np.log(0.6), n_scan=6, xtol=1e-3)["roots"][0])
    for E in (0.01, 0.005):
        T["near"][E] = extrapolated(1.0 - E, 1.0)["U"]
        cv[f"gap_over_E_J1_E{E:g}"] = (T["near"][E] - u0(1.0)) / E
    tau = (0.15, 0.24, 0.3, 0.321, 0.33)
    a = T["A1run"] = extrapolated(0.9, 0.3, nr=40, n=800, marks=[3 * t for t in tau])
    for k, t in enumerate(tau):
        cv[f"A1_front_{t:g}"], cv[f"A1_surface_{t:g}"] = a["marks"][k]
    cv["A1_tauI_core_gone"] = a["U_core"] / 3.0
    T["A1profiles"] = fig_a1_profiles()
    for I in (0.0686, 0.1, 1.0, 10.0, 55.0):
        cv[f"U_solid_I{I:g}"] = solid_utilisation(I)
    T["I80_solid"] = find_roots(lambda I: solid_utilisation(I) - 0.8, 0.1, 5.0, n_scan=8, xtol=1e-12)["roots"][0]
    T["I80"] = 0.0475 * find_roots(lambda J: extrapolated(0.9525, J)["U"] - 0.8, 1.2, 1.7, n_scan=2, xtol=1e-6)["roots"][0]
    cv.update(I80_solid=T["I80_solid"], I80_front_closed=j_of_u(0.8) * 0.0475, I80_front_resolved=T["I80"],
              I80_ratio_resolved=T["I80_solid"] / T["I80"], highI_ratio_limit=np.pi / (4 * 0.0475))
    P = Params()
    cv.update({"Q_area_mAh_cm2": P.charge / 3.6e4, "cmax_from_156mAhg_3.6gcm3": 156 * 3.6 * 3.6 / FARADAY * 1e6,
               "Istar_2.6": P.istar(2.6), "J_2.6": P.istar(2.6) / (1 - P.delta), "volume_share_small": P.shares[0]})
    for i, q in ((0.26, 148.0), (0.65, 140.0), (1.3, 130.0), (2.6, 107.0)):
        cv[f"D_by_hand_{i:g}"] = P.d_by_hand(i, q)
    cv["D_by_hand_1.3_line128"] = P.d_by_hand(1.3, 128.0)
    rt, s, j = 2 * R_GAS * P.T / FARADAY, np.sqrt(P.delta * (1 - P.delta)), P.mean_flux(2.6)
    cv.update({"OCP_delta": ocp(P.delta), "OCP_1": ocp(1.0), "mean_in_2.6": j, "mean_flux_2.6_1e-7": j / FARADAY * 1e7,
               "eta_Am2_printed_ref": rt * np.arcsinh(j / 6.28e-6), "eta_Am2_printed_front": rt * np.arcsinh(j / 6.28e-6 / s),
               "eta_Acm2_ref": rt * np.arcsinh(j / 6.28e-2), "eta_Acm2_front": rt * np.arcsinh(j / 6.28e-2 / s),
               "contact_drop_2.6": 26.0 * P.Rc})
    return cv, T


def jacobian_check(e, I):
    """``pymrm.checks.check_jacobian`` of the electrode with its nested particles, at a perturbed later state."""
    s0 = e.start(I)
    h = 1e-5 * e.P.charge / I
    s1 = e.step((s0, s0, 1.0, True), h, I)
    s2 = e.step((s1, s0, h, False), 50 * h, I)
    r2 = e.rr ** 2 / e.P.D
    ct, cp = bdf(2000 * h, 50 * h, False), bdf(2000 * h / r2, 50 * h / r2, np.zeros(len(r2), bool))
    z = s2["z"] * (1.0 + 0.02 * np.random.default_rng(0).standard_normal(len(s2["z"])))
    hs = ct[1] * s2["z"][e.ix["salt"]] + ct[2] * s1["z"][e.ix["salt"]]
    return check_jacobian(lambda q: e.residual(q, (s2["p"], s1["p"]), cp, ct, hs, I, {}), z)
