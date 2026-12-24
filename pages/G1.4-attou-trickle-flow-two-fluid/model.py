"""Attou, Boyer and Ferschneider (1999) two-fluid model of cocurrent trickle flow.

Equations as printed in Chem. Eng. Sci. 54 (1999) 785-802: interaction forces Eqs 8b, 9c, Ergun-type
coefficients Eqs 10, 11c-d, 12a-c, 13a-b, and the momentum balances of Eq. 14 (pp. 790-793). ``z`` points
down, along the flow; ``alpha`` is the gas fraction of the void volume and ``beta_tot = 1 - alpha``.

Fully developed (du/dz = 0), Eq. 14 gives two algebraic equations in ``alpha`` and ``dp/dz``:

* gas:    ``dp/dz = dG(alpha) = rho_G g - (f_GL + f_i) / alpha``
* liquid: ``dp/dz = dL(alpha) = (f_GL - f_LS) / (1 - alpha) + rho_L g``

whose difference ``F = dG - dL`` is one equation in ``alpha``. Along the bed, ``p`` changes, the gas
expands at constant mass flux, and ``alpha(z)`` follows the closure at the local pressure: a DAE in ``p`` and
``alpha`` that :class:`AxialBed` solves as one pymrm Newton system and by ``solve_ivp``.

Classes and functions
---------------------
Gas, Liquid, Bed, Closure
    Properties and options (the readings of the j_G = 0 case are ``READINGS``).
gas_density, gas_viscosity, ergun_coefficients
    Ideal gas (A99 p. 787); gas viscosity linear in pressure between Table 2's 1 and 100 bar values of
    Wammes and Westerterp (1991) (CHOSEN); Eq. 10.
Cond
    Operating points as arrays (one entry per point).
forces, residual, dF_dalpha
    The closure terms, ``F``, and its derivative by complex step.
solve_sweep
    Every point of a sweep at once: a scan gives each point's trickle-branch bracket, ``pymrm.newton``
    solves the whole sweep as one system (field shape ``(n, 1)``, ``NumJac`` pointwise), and ``brentq`` in
    the same bracket is the second route.
fold
    Fold of the trickle branch at j_G = 0 (``F = 0`` and ``dF/dalpha = 0``): the root in ``Re`` of the
    minimum of ``F``, the minimum located as the root of ``dF/dalpha``, both by ``pymrm.checks.find_roots``.
relaxation_length
    Length over which the dropped inertia terms of Eq. 14 relax (linearised, shape factors ``gamma_L`` and ``gamma_G``).
AxialBed
    The axial profile ``p(z), alpha(z)`` over a bed: pymrm finite volumes and a ``solve_ivp`` route.
"""
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from pymrm import BlockLayout, NumJac, compute_boundary_values, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots

__all__ = ["R_GAS", "G", "T_REF", "Gas", "Liquid", "Bed", "Closure", "READINGS", "gas_density",
           "gas_viscosity", "ergun_coefficients", "Cond", "forces", "residual", "dF_dalpha", "solve_sweep",
           "fold", "relaxation_length", "AxialBed"]

R_GAS = 8.314462618      # J/(mol K), CHOSEN (A99 p. 801 writes R per kg; R/M is the same)
G = 9.81                 # m/s2, CHOSEN
T_REF = 293.15           # K, CHOSEN (W91c Table 2 is "at 293 K"; A99 prints no temperature)
P_BAR = 1e5              # Pa per bar


@dataclass(frozen=True)
class Gas:
    """A gas: molar mass (kg/mol) and viscosity at 1 and 100 bar (Pa s)."""
    name: str
    molar_mass: float
    mu_1bar: float
    mu_100bar: float


@dataclass(frozen=True)
class Liquid:
    """A liquid: density (kg/m3) and viscosity (Pa s)."""
    name: str
    rho: float
    mu: float


@dataclass(frozen=True)
class Bed:
    """A packed bed: porosity ``eps`` (-) and particle diameter ``d_p`` (m)."""
    eps: float
    d_p: float


@dataclass(frozen=True)
class Closure:
    """Options of the closure.

    Attributes
    ----------
    fgl : bool
        Gas-liquid drag ``f_GL`` (Eq. 12a) on. ``False`` is the same closure with ``f_GL`` removed.
    gas_weight : bool
        Keep ``rho_G g`` in the gas balance.
    jr_square : bool
        ``True``: the quadratic term of Eq. 12a with ``j_r**2`` as printed; ``False``: ``|j_r| j_r``.
    rho_fgl : float or None
        Gas density used inside ``f_GL`` only (``None``: the local gas density).
    """
    fgl: bool = True
    gas_weight: bool = True
    jr_square: bool = True
    rho_fgl: float | None = None


# the readings of the stagnant-gas case (j_G = 0): a, the text of p. 793 (no gas force, gas weight dropped);
# b, f_GL removed, gas hydrostatic kept; c, Eq. 14 as printed; d, |j_r| j_r in Eq. 12a
READINGS = {"a": Closure(fgl=False, gas_weight=False), "b": Closure(fgl=False), "c": Closure(),
            "d": Closure(jr_square=False)}


def gas_density(p, gas, T=T_REF):
    """Ideal-gas density ``p M / (R T)`` (kg/m3), A99 p. 787."""
    return np.asarray(p) * gas.molar_mass / (R_GAS * T)


def gas_viscosity(p, gas):
    """Gas viscosity (Pa s), linear in pressure between the Table 2 values at 1 and 100 bar (CHOSEN)."""
    return gas.mu_1bar + (gas.mu_100bar - gas.mu_1bar) * (np.asarray(p) / P_BAR - 1.0) / 99.0


def ergun_coefficients(bed):
    """``A = 180 (1-eps)^2 / (eps^3 d_p^2)`` (1/m2) and ``B = 1.8 (1-eps) / (eps^3 d_p)`` (1/m), Eq. 10."""
    e, d = bed.eps, bed.d_p
    return 180.0 * (1 - e) ** 2 / (e ** 3 * d ** 2), 1.8 * (1 - e) / (e ** 3 * d)


@dataclass(frozen=True)
class Cond:
    """Operating points, one entry per point (arrays of equal length).

    Attributes
    ----------
    jG, jL : numpy.ndarray
        Superficial gas and liquid velocities (m/s).
    rhoG, muG : numpy.ndarray
        Gas density (kg/m3) and viscosity (Pa s).
    rhoL, muL : numpy.ndarray
        Liquid density (kg/m3) and viscosity (Pa s).
    eps, d_p : numpy.ndarray
        Bed porosity (-) and particle diameter (m).
    """
    jG: np.ndarray
    jL: np.ndarray
    rhoG: np.ndarray
    muG: np.ndarray
    rhoL: np.ndarray
    muL: np.ndarray
    eps: np.ndarray
    d_p: np.ndarray

    @staticmethod
    # codehealth: allow params -- operating point (superficial velocities, pressure, temperature) plus the fluids and bed it applies to
    def make(jG, jL, p, gas, liquid, bed, T=T_REF, rhoG=None, muG=None):
        """Points at pressure ``p`` (Pa) for one gas, liquid and bed; arrays broadcast."""
        jG, jL, p = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (jG, jL, p)))
        rG = gas_density(p, gas, T) if rhoG is None else np.broadcast_to(rhoG, p.shape)
        mG = gas_viscosity(p, gas) if muG is None else np.broadcast_to(muG, p.shape)
        one = np.ones_like(p)
        return Cond(jG.copy(), jL.copy(), np.array(rG, float), np.array(mG, float), liquid.rho * one,
                    liquid.mu * one, bed.eps * one, bed.d_p * one)

    @property
    def n(self):
        return self.jG.size

    def col(self):
        """The same points as column arrays, to broadcast against a row of ``alpha`` values."""
        return Cond(*(getattr(self, f)[:, None] for f in self.__dataclass_fields__))

    def take(self, idx):
        """A subset of the points."""
        return Cond(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))

    def concat(self, other):
        """These points followed by ``other``'s."""
        return Cond(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in self.__dataclass_fields__))


def forces(alpha, c, cl=Closure()):
    """Closure terms at gas fraction ``alpha`` (Eqs 11c-d, 12a-c, 13a-b and the two balances of Eq. 14).

    Parameters
    ----------
    alpha : array_like
        Gas fraction of the void volume; may be complex (complex-step derivative).
    c : Cond
        Operating points, broadcast against ``alpha``.
    cl : Closure
        Options.

    Returns
    -------
    dict
        ``f_GL``, ``f_i``, ``f_LS`` (Pa/m, per unit void volume), ``j_r`` (m/s), ``dG`` and ``dL`` (the
        pressure gradient from the gas and the liquid balance, Pa/m) and ``F = dG - dL``.
    """
    e, d = c.eps, c.d_p
    s = 1.0 - alpha
    ae = alpha * e
    A_GL = 180.0 * (1 - ae) ** 2 / (alpha ** 3 * e ** 3 * d ** 2) * ((1 - e) / (1 - ae)) ** (2.0 / 3.0)
    B_GL = 1.8 * (1 - ae) / (alpha ** 3 * e ** 3 * d) * ((1 - e) / (1 - ae)) ** (1.0 / 3.0)
    A_LS = 180.0 * (1 - e) ** 2 / (s ** 3 * e ** 3 * d ** 2)
    B_LS = 1.8 * (1 - e) / (s ** 3 * e ** 3 * d)
    j_r = c.jG - alpha / s * c.jL                                   # Eq. 12b
    jr2 = j_r ** 2 if cl.jr_square else np.where(np.real(j_r) < 0, -j_r ** 2, j_r ** 2)
    rho_gl = c.rhoG if cl.rho_fgl is None else cl.rho_fgl
    f_GL = alpha * (A_GL * c.muG * j_r + B_GL * rho_gl * jr2) * (1.0 if cl.fgl else 0.0)   # Eq. 12a
    f_i = alpha * (A_GL * c.muG * c.jG + B_GL * c.rhoG * c.jG ** 2)                          # Eqs 13a-b
    f_LS = A_LS * c.muL * c.jL + B_LS * c.rhoL * c.jL ** 2                                   # Eq. 11c
    dG = (c.rhoG * G if cl.gas_weight else 0.0) - (f_GL + f_i) / alpha
    dL = (f_GL - f_LS) / s + c.rhoL * G
    return {"f_GL": f_GL, "f_i": f_i, "f_LS": f_LS, "j_r": j_r, "dG": dG, "dL": dL, "F": dG - dL}


def residual(alpha, c, cl=Closure()):
    """``F(alpha) = dG - dL`` (Pa/m); its roots are the fully developed states."""
    return forces(alpha, c, cl)["F"]


def dF_dalpha(alpha, c, cl=Closure(), h=1e-30):
    """``dF/dalpha`` by complex step (exact to round-off)."""
    return np.imag(residual(np.asarray(alpha, float) + 1j * h, c, cl)) / h


# codehealth: allow params -- solver settings and the second route's switch and defect, all with defaults
def solve_sweep(c, cl=Closure(), n_scan=2001, tol=1e-12, brentq_shift=0.0, second_route=True):
    """Trickle-branch root of every point of a sweep.

    A scan of ``F`` on ``n_scan`` points of ``alpha`` in ``(1e-4, 1 - 1e-4)`` counts the sign changes of each
    point and brackets its largest root (the trickle branch). ``pymrm.newton`` solves all points with a root
    as one system, field shape ``(n, 1)``, Jacobian by ``NumJac`` (pointwise, diagonal), residual
    ``F / (rho_L g)``, iterates bounded to each bracket. ``brentq`` in the same bracket is the second route.

    Parameters
    ----------
    c : Cond
        The points.
    cl : Closure
        Options.
    n_scan : int
        Scan points.
    tol : float
        Newton step tolerance; ``alpha`` is of order one.
    brentq_shift : float
        Relative change of ``j_L`` in the ``brentq`` route only (a break-table defect; 0 in the baseline).
    second_route : bool
        Run the ``brentq`` route (``alpha_brentq`` and ``gap`` are ``nan`` otherwise).

    Returns
    -------
    dict
        ``alpha`` (``nan`` where there is no root), ``n_roots`` per point, ``alpha_brentq``, ``gap`` (largest
        ``|alpha_newton - alpha_brentq|``), ``nit`` (Newton iterations).
    """
    a = np.linspace(1e-4, 1 - 1e-4, n_scan)
    Fs = residual(a[None, :], c.col(), cl)
    sc = np.signbit(Fs[:, :-1]) != np.signbit(Fs[:, 1:])
    n_roots = sc.sum(axis=1)
    has = n_roots > 0
    k = n_scan - 2 - np.argmax(sc[:, ::-1], axis=1)
    lo, hi = a[k], a[k + 1]
    alpha = np.full(c.n, np.nan)
    idx = np.flatnonzero(has)
    nit = _newton_sweep(c.take(idx), cl, lo[idx], hi[idx], tol, alpha, idx) if idx.size else 0
    alpha_b = np.full(c.n, np.nan)
    if idx.size and second_route:
        _brentq_route(c.take(idx), cl, lo[idx], hi[idx], brentq_shift, alpha_b, idx)
    gap = float(np.max(np.abs(alpha[idx] - alpha_b[idx]))) if idx.size and second_route else np.nan
    return {"alpha": alpha, "n_roots": n_roots, "alpha_brentq": alpha_b, "gap": gap, "nit": nit}


# codehealth: allow params -- the bracketed points, their closure, bracket, tolerance and output slot
def _newton_sweep(cs, cl, lo, hi, tol, out, idx):
    """``pymrm.newton`` on all bracketed points at once, field shape ``(n, 1)``; writes ``out[idx]``."""
    ci = cs.col()
    shape = (idx.size, 1)
    nj = NumJac(shape)                                  # pointwise closure: diagonal Jacobian
    scale = ci.rhoL * G

    def fun(x):
        g, jac = nj(lambda y: residual(y, ci, cl) / scale, x.reshape(shape))
        return g.reshape(shape), jac
    res = newton(fun, hi.reshape(shape), tol=tol, maxfev=60, stagnation=True,
                 bounds=(lo.reshape(shape), hi.reshape(shape)))
    if not res.success:
        raise RuntimeError(f"sweep newton did not converge: status {res.status}, {res.message}")
    out[idx] = np.asarray(res.x).ravel()
    return int(res.nit)


# codehealth: allow params -- the bracketed points, their closure, bracket, route-only defect and output slot
def _brentq_route(cs, cl, lo, hi, brentq_shift, out, idx):
    """Second route: ``brentq`` point by point in the scan bracket; writes ``out[idx]``."""
    cb = replace(cs, jL=cs.jL * (1.0 + brentq_shift))
    for m, i in enumerate(idx):
        one = cb.take([m])
        if brentq_shift != 0.0:                        # the defect row moves the root out of the bracket
            out[i] = _brentq_wide(one, cl, lo[m], hi[m])
            continue
        # a sign change of F brackets exactly this root on the scan; brentq refines inside it
        out[i] = brentq(lambda x: float(residual(np.array([x]), one, cl)[0]), lo[m], hi[m],
                        xtol=1e-15, rtol=4 * np.finfo(float).eps)

def _brentq_wide(one, cl, lo, hi):
    """``brentq`` on a bracket widened until ``F`` changes sign (the defect row moves the root)."""
    f = lambda x: float(residual(np.array([x]), one, cl)[0])   # noqa: E731
    w = hi - lo
    for _ in range(60):
        if np.sign(f(lo)) != np.sign(f(hi)):
            return brentq(f, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        if lo <= 1e-6 and hi >= 1 - 1e-9:
            break
        w *= 2.0
        lo, hi = max(lo - w, 1e-6), min(hi + w, 1 - 1e-9)
    return np.nan


def gradient_star(alpha, c, cl=Closure()):
    """``-dp/dz / (rho_L g)`` from the gas balance at ``alpha`` (the total pressure gradient)."""
    return -forces(alpha, c, cl)["dG"] / (c.rhoL * G)


def fold(cond_at_Re, cl=Closure(), Re_lo=1.0, Re_hi=300.0):
    """Fold of the trickle branch at j_G = 0.

    Call it with ``j_G`` = 0 only; it raises for a gas flow. A small gas flow does not remove the fold (water and
    nitrogen, 0.3 and 6 MPa: three roots remain at ``j_G`` 1e-4 m/s, one root at 0.001 and 0.01 m/s for ``Re_L`` 5 to 70).
    A fold outside ``(Re_lo, Re_hi)`` is not found and the call raises, so widen the range for a liquid or particle whose fold lies below 1 or above 300.

    ``F`` tends to ``+inf`` at both ends of ``(0, 1)`` under readings c and d, so it has two roots or none;
    they merge where the minimum of ``F`` is zero. The minimum is the root of ``dF/dalpha`` on
    ``(1e-6, 1 - 1e-6)`` and the fold is the root in ``Re`` of ``F`` at that minimum, both located by
    ``pymrm.checks.find_roots``, which must return exactly one root each.

    Parameters
    ----------
    cond_at_Re : callable
        ``Re -> Cond`` with one point.
    cl : Closure
        Options (readings c or d).
    Re_lo, Re_hi : float
        Range of ``Re`` (log scan).

    Returns
    -------
    dict
        ``Re`` (the fold), ``beta_tot`` (``1 - alpha`` at the fold), ``alpha_min`` (callable: location of
        the minimum of ``F`` at a given ``Re``).
    """
    def alpha_min(Re):
        c = cond_at_Re(Re)
        r = find_roots(lambda a: float(dF_dalpha(np.array([a]), c, cl)[0]), 1e-6, 1 - 1e-6, n_scan=64,
                       xtol=1e-14)
        if len(r["roots"]) != 1:
            raise ValueError(f"dF/dalpha has {len(r['roots'])} roots at Re {Re:g}: {r['message']}")
        return r["roots"][0]

    def F_min(Re):
        return float(residual(np.array([alpha_min(Re)]), cond_at_Re(Re), cl)[0])

    r = find_roots(F_min, Re_lo, Re_hi, n_scan=24, log=True, xtol=1e-12)
    if len(r["roots"]) != 1:
        raise ValueError(f"the minimum of F changes sign {len(r['roots'])} times: {r['message']}")
    Re_f = r["roots"][0]
    return {"Re": Re_f, "beta_tot": 1.0 - alpha_min(Re_f), "alpha_min": alpha_min}


# codehealth: allow params -- state, condition, closure and the inertia shape factor of one physical evaluation
def relaxation_length(alpha, c, cl=Closure(), gamma_L=4.0 / 3.0, gamma_G=1.0, p=None):
    """Relaxation length (m) of the inertia terms of Eq. 14 at a fully developed state.

    With ``rho_G alpha u_G`` and ``j_L`` constant and an ideal isothermal gas, Eq. 14 gives
    ``alpha' = alpha (1 - alpha) (dL - dG) / D``, ``D = alpha (1 - M^2) gamma_L rho_L j_L^2 / (1 - alpha)^2 +
    gamma_G rho_G u_G^2 (1 - alpha)``, ``M^2 = gamma_G rho_G u_G^2 / p``. Linearised at the root,
    ``lambda = -alpha (1 - alpha) F'(alpha) / D``; the length is ``1 / |lambda|``. The defaults are the shape
    factors of A99 p. 790: 4/3 for a laminar liquid film, 1 for a fully turbulent gas.

    Returns
    -------
    tuple
        ``(length, lambda)``.
    """
    u_G = c.jG / alpha
    M2 = gamma_G * c.rhoG * u_G ** 2 / p
    D = alpha * (1 - M2) * gamma_L * c.rhoL * c.jL ** 2 / (1 - alpha) ** 2 + gamma_G * c.rhoG * u_G ** 2 * (1 - alpha)
    lam = -alpha * (1 - alpha) * dF_dalpha(alpha, c, cl) / D
    return 1.0 / np.abs(lam), lam


class AxialBed:
    """Axial profile of the fully developed closure over a bed with gas expansion.

    Unknowns ``P(z) = p / p_in`` and ``alpha(z)``: ``dP/dz = dG(alpha, p) / p_in`` and ``F(alpha, p) = 0``,
    ``P(0) = 1``. The gas mass flux ``G_G = rho_G(p_in) j_G,in`` and ``j_L`` are constant; ``j_G(p) =
    G_G / rho_G(p)`` and ``mu_G(p)`` follow the local pressure.

    Parameters
    ----------
    jG_in, jL : float
        Inlet superficial gas velocity and liquid velocity (m/s).
    p_in : float
        Inlet pressure (Pa).
    gas, liquid, bed : Gas, Liquid, Bed
    H : float
        Bed height (m).
    T : float
        Temperature (K).
    frozen_rho : bool
        Gas density, gas velocity and viscosity held at their inlet values in both routes.
    closure : Closure
        Closure options.
    """

    # codehealth: allow params -- inlet operating point, fluids, bed, bed height and closure of one axial problem
    def __init__(self, jG_in, jL, p_in, gas, liquid, bed, H=2.5, T=T_REF, frozen_rho=False, closure=Closure()):
        self.jG_in, self.jL, self.p_in = jG_in, jL, p_in
        self.gas, self.liquid, self.bed, self.H, self.T = gas, liquid, bed, H, T
        self.frozen_rho = frozen_rho
        self.closure = closure
        self.G_G = float(gas_density(p_in, gas, T)) * jG_in

    def cond(self, p, frozen=None):
        """Points at pressures ``p`` (Pa): ``j_G``, ``rho_G``, ``mu_G`` local (inlet values when frozen)."""
        frozen = self.frozen_rho if frozen is None else frozen
        p = np.atleast_1d(np.asarray(p, float))
        pe = np.full_like(p, self.p_in) if frozen else p
        rho = gas_density(pe, self.gas, self.T)
        return Cond.make(self.G_G / rho, self.jL, pe, self.gas, self.liquid, self.bed, self.T)

    def alpha_at(self, p, frozen=None):
        """Closure root at pressures ``p`` (one root on (0, 1) required)."""
        sw = solve_sweep(self.cond(p, frozen), self.closure, second_route=False)
        if np.any(sw["n_roots"] != 1):
            raise ValueError(f"closure root count {sw['n_roots']} along the bed")
        return sw["alpha"]

    def inlet_gradient(self):
        """``-dp/dz / (rho_L g)`` at the inlet."""
        c = self.cond(self.p_in)
        return float(gradient_star(self.alpha_at(self.p_in), c, self.closure)[0])

    # ---- pymrm route -------------------------------------------------------------------------------------
    def operators(self, n):
        """Upwind operator (unit velocity, inlet value P = 1, outflow outlet) and divergence, assembled once."""
        x_f = np.linspace(0.0, self.H, n + 1)
        x_c = 0.5 * (x_f[1:] + x_f[:-1])
        bc = ({"a": 0, "b": 1, "d": 1.0}, {"outflow": True})    # inlet face: P = 1 (p = p_in); outlet: outflow
        conv, conv_bc = construct_convflux_upwind((n, 1), x_f, x_c, bc, v=1.0)
        div = construct_div((n, 1), x_f, nu=0)                    # nu = 0: Cartesian (bed height)
        A = div @ conv
        b = np.asarray((div @ conv_bc).todense()).ravel()
        layout = BlockLayout.from_fields(["P", "alpha"], (n,))  # (n, 2) state; the operator acts on P only
        return {"n": n, "x_f": x_f, "x_c": x_c, "bc": bc, "A": A, "b": b,
                "A2": sp.csc_array(layout.place(A, "P", "P")), "numjac": NumJac((n, 2))}

    def _source(self, y, frozen, src_factor):
        """Pointwise part on the ``(n, 2)`` layout: ``-dG / p_in`` (field 0) and ``F / (rho_L g)`` (field 1)."""
        P, a = y[:, 0], y[:, 1]
        c = self.cond(P * self.p_in, frozen)
        f = forces(a, c, self.closure)
        out = np.empty_like(y)
        out[:, 0] = -f["dG"] / self.p_in * src_factor
        out[:, 1] = f["F"] / (self.liquid.rho * G)
        return out

    # codehealth: allow params -- grid size, tolerance, reusable operators and the route-only break-table defects
    def fv_solve(self, n, fv_frozen=False, src_factor_c=0.0, src_power=0.5, ops=None, tol=1e-12):
        """Solve the ``(n, 2)`` system ``A P + b - dG/p_in = 0``, ``F = 0`` with one ``newton``.

        Parameters
        ----------
        n : int
            Cells.
        fv_frozen : bool
            Gas density frozen at the inlet in this route only (a break-table defect).
        src_factor_c, src_power : float
            Source multiplied by ``1 + src_factor_c / n**src_power`` in this route only (a defect).

        Returns
        -------
        dict
            ``P_out`` (outlet face value), ``bedmean`` (``(p_in - p_out) / (H rho_L g)``), ``alpha`` profile,
            ``nit``, ``tele`` (telescoping gap ``|sum dz S - (P_out - 1)|``), ``ops``.
        """
        ops = self.operators(n) if ops is None else ops
        frozen = self.frozen_rho or fv_frozen
        sf = 1.0 + src_factor_c / n ** src_power
        a0 = self.alpha_at(self.p_in, frozen)[0]
        y0 = np.column_stack([np.ones(n), np.full(n, a0)])
        lin_b = np.column_stack([ops["b"], np.zeros(n)])

        def fun(y):
            y = y.reshape(n, 2)
            s, jac = ops["numjac"](lambda v: self._source(v, frozen, sf), y)
            g = (ops["A2"] @ y.reshape(-1)).reshape(n, 2) + lin_b + s
            return g, ops["A2"] + jac
        res = newton(fun, y0, tol=tol, maxfev=40, stagnation=True)
        if not res.success:
            raise RuntimeError(f"axial newton did not converge (n = {n}): status {res.status}, {res.message}")
        y = np.asarray(res.x).reshape(n, 2)
        P = y[:, :1]
        _, _, P_out, _ = compute_boundary_values(P, ops["x_f"], ops["x_c"], ops["bc"])
        P_out = float(np.ravel(P_out)[0])
        S = -self._source(y, frozen, sf)[:, 0]
        tele = abs(float(np.sum(np.diff(ops["x_f"]) * S)) - (P_out - 1.0))
        return {"P_out": P_out, "bedmean": (1.0 - P_out) * self.p_in / (self.H * self.liquid.rho * G),
                "alpha": y[:, 1], "nit": int(res.nit), "tele": tele, "ops": ops}

    # ---- solve_ivp route ---------------------------------------------------------------------------------
    def ivp_solve(self, method="DOP853", rtol=1e-12, atol=1e-14, H_scale=1.0):
        """``dP/dz = dG(alpha(p), p) / p_in`` with ``alpha`` by ``brentq`` on ``F`` at each evaluation.

        ``F`` has exactly one root on ``(0, 1)`` at these conditions (scan of :func:`solve_sweep` at the inlet
        and the outlet), and ``F`` runs from ``-inf`` to ``+inf`` across it, so ``brentq`` on
        ``(1e-6, 1 - 1e-9)`` returns that root.

        Returns
        -------
        dict
            ``P_out``, ``bedmean``, ``nfev``.
        """
        frozen = self.frozen_rho

        def rhs(z, P):
            c = self.cond(P[0] * self.p_in, frozen)
            a = brentq(lambda x: float(residual(np.array([x]), c, self.closure)[0]), 1e-6, 1 - 1e-9, xtol=1e-15,
                       rtol=4 * np.finfo(float).eps)
            return [float(forces(np.array([a]), c, self.closure)["dG"][0]) / self.p_in]
        H = self.H * H_scale
        sol = solve_ivp(rhs, (0.0, H), [1.0], method=method, rtol=rtol, atol=atol)
        if sol.status != 0:
            raise RuntimeError(f"solve_ivp ({method}) failed: {sol.message}")
        P_out = float(sol.y[0, -1])
        self.alpha_at(P_out * self.p_in, frozen)      # one root at the outlet too
        return {"P_out": P_out, "bedmean": (1.0 - P_out) * self.p_in / (self.H * self.liquid.rho * G),
                "nfev": int(sol.nfev)}
