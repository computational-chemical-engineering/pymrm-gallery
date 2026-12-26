"""Closed forms and statistics for page A4.8 (the Carty and Schrodt Stefan tube).

Taylor and Krishna (1993), Multicomponent Mass Transfer, Example 2.1.1 and Example 8.6.1:
acetone(1), methanol(2) and air(3) in a Stefan tube, air stagnant (N3 = 0). Units are SI:
mol, m, s, K, Pa. Numpy and scipy only; roots come from ``pymrm.checks.find_roots`` where a
scalar crossing is wanted, and from ``scipy.optimize.root`` (residual checked) for the two
unknown fluxes.

Every published constant sits in one dictionary (:func:`make_par`) that every function takes,
so a break row per constant is one call.

Contents
--------
make_par, c_total
    The parameter dictionary and the total concentration c_t = P / (R T).
phi_matrix, ms_fluxes, ms_profile, ms_dprofile, ms_profile_aug
    Exact matrix solution, Eqs 8.3.4-8.3.14 (E4, E5), and the augmented form E6 that also
    holds when [Phi] is singular (friction removed).
ms_shoot
    The Maxwell-Stefan ODEs of Example 2.1.1 (E1) by shooting: the second route.
eff_fluxes, eff_profile, eff_dprofile, wilke_deff
    Effective diffusivity method, Eqs 8.6.2-8.6.8 with the Stefan bootstrap (E9-E11).
nofric_fluxes, nofric_profile, binary_profile, linear_profile
    Friction-free limit (E8), binary Stefan diffusion per vapour (E13), no convection (E12).
max_sep
    Largest difference of two profiles, as a root of the analytic derivative difference.
Points, load_points, residuals, rms, paired_t, series_means, closure
    Statistics on the digitised points (E17).
ratio_fingerprint, ratio_ols_t
    The acetone/methanol ratio against z and its weighted slope (E15, E17); the equal-weight slope
    over its residual standard error.
half_units
    Distance of a number from a printed string in half-units of its last digit.
"""
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import root
from pymrm.checks import find_roots

R_GAS = 8.314462618        # J/(mol K), CODATA 2018; the book prints no c_t and no R in the examples
SPECIES = ("acetone", "methanol", "air")


def make_par(printed):
    """Parameter dictionary from the printed strings of the examples.

    Parameters
    ----------
    printed : mapping
        ``item -> printed string`` (``taylor-krishna-1993-printed.csv``).

    Returns
    -------
    dict
        ``P`` [Pa], ``T`` [K], ``L`` [m], ``y0`` and ``yd`` (interface and top compositions of
        species 1 and 2), ``D`` (3 x 3 symmetric Maxwell-Stefan diffusivities, m2/s), ``R``.
    """
    f = lambda k: float(printed[k])
    d = np.zeros((3, 3))
    d[0, 1] = d[1, 0] = f("D12") * 1e-6      # mm2/s -> m2/s
    d[0, 2] = d[2, 0] = f("D13") * 1e-6
    d[1, 2] = d[2, 1] = f("D23") * 1e-6
    return dict(P=f("P_kPa") * 1e3, T=f("T_K"), L=f("l_m"),
                y0=np.array([f("x1_0"), f("x2_0")]), yd=np.array([f("y1_top"), f("y2_top")]),
                D=d, R=R_GAS)


def c_total(p):
    """Total molar concentration of the ideal gas, c_t = P / (R T) [mol/m3]."""
    return p["P"] / (p["R"] * p["T"])


def with_d(p, i, j, factor):
    """Copy of ``p`` with the pair diffusivity (i, j) multiplied by ``factor``."""
    d = p["D"].copy()
    d[i, j] *= factor
    d[j, i] *= factor
    return dict(p, D=d)


def inv_d(p, inv12=None):
    """Matrix of 1/D_ij with a zero diagonal; ``inv12`` overrides 1/D_12 (0 removes the friction)."""
    with np.errstate(divide="ignore"):
        inv = np.where(p["D"] > 0, 1.0 / p["D"], 0.0)
    if inv12 is not None:
        inv[0, 1] = inv[1, 0] = inv12
    return inv


# ---------------------------------------------------------------- Maxwell-Stefan, exact (E4-E6)
def phi_matrix(n12, p, inv12=None):
    """``[Phi]`` and ``(phi)`` of Eqs 8.3.4-8.3.6 for the fluxes ``(N1, N2)``, air stagnant.

    Returns
    -------
    (ndarray (2, 2), ndarray (2,))
        ``Phi_ii = sum_{k != i} N_k l / (c_t D_ik)`` over the three species,
        ``Phi_ij = -N_i l (1/D_ij - 1/D_i3) / c_t`` and ``phi_i = -N_i l / (c_t D_i3)``.
    """
    inv = inv_d(p, inv12)
    n = np.array([n12[0], n12[1], 0.0])
    s = p["L"] / c_total(p)
    phi = np.zeros((2, 2))
    ph = np.zeros(2)
    for i in range(2):
        # Eq 8.3.4: N_i/(c_t k_in) + sum over the other independent species k of N_k/(c_t k_ik);
        # the air term (k = n) carries N_n = 0.
        phi[i, i] = s * (n[i] * inv[i, 2] + sum(n[k] * inv[i, k] for k in range(2) if k != i))
        for j in range(2):
            if j != i:
                phi[i, j] = -s * n[i] * (inv[i, j] - inv[i, 2])
        ph[i] = -s * n[i] * inv[i, 2]
    return phi, ph


def _ms_profile_aug(n12, eta, p, inv12=None):
    """E6 without the end-composition check; the flux search of ``ms_fluxes`` uses it."""
    phi, ph = phi_matrix(n12, p, inv12)
    m = np.zeros((3, 3))
    m[:2, :2], m[:2, 2] = phi, ph
    y = (expm(m * eta) @ np.r_[p["y0"], 1.0])[:2]
    return np.array([y[0], y[1], 1.0 - y.sum()])


def ms_profile_aug(n12, eta, p, inv12=None):
    """E6: ``(y; 1)(eta) = exp([[Phi, phi], [0, 0]] eta) (y0; 1)``; valid when [Phi] is singular.

    The profile starts from ``y0`` and does not know the top composition. It raises a ``ValueError``
    when it does not reach ``p["yd"]`` at ``eta = 1`` (tolerance 1e-6): the fluxes then belong to
    another friction, and ``inv12`` must be the value that was passed to ``ms_fluxes``.
    """
    end = _ms_profile_aug(n12, 1.0, p, inv12)[:2]
    if np.abs(end - p["yd"]).max() > 1e-6:
        raise ValueError(f"the profile ends at {end} instead of the top composition {p['yd']}: the fluxes do "
                         "not belong to this friction; pass the same inv12 that ms_fluxes used (0.0 for none)")
    return _ms_profile_aug(n12, eta, p, inv12)


def ms_profile(n12, eta, p, inv12=None):
    """E5, Eq 8.3.12: ``y - y0 = [exp(Phi eta) - I][exp(Phi) - I]^-1 (y_delta - y0)``; ``(y1, y2, y3)``."""
    phi, _ = phi_matrix(n12, p, inv12)
    a = np.linalg.solve(expm(phi) - np.eye(2), p["yd"] - p["y0"])
    y = p["y0"] + (expm(phi * eta) - np.eye(2)) @ a
    return np.array([y[0], y[1], 1.0 - y.sum()])


def ms_dprofile(n12, eta, p, inv12=None):
    """Eq 8.3.14: ``dy/d eta = [Phi][exp(Phi eta)][exp(Phi) - I]^-1 (y_delta - y0)``; ``(y1', y2', y3')``."""
    phi, _ = phi_matrix(n12, p, inv12)
    a = np.linalg.solve(expm(phi) - np.eye(2), p["yd"] - p["y0"])
    g = phi @ expm(phi * eta) @ a
    return np.array([g[0], g[1], -g.sum()])


def _solve2(res, guess):
    """Two unknown fluxes (scaled by 1e-3) by ``scipy.optimize.root``; the residual is judged, not the flag."""
    sol = root(lambda v: res(v * 1e-3), np.asarray(guess) * 1e3, method="hybr", options=dict(xtol=1e-15))
    n = sol.x * 1e-3
    r = np.abs(res(n)).max()
    if not r < 1e-6:      # the baseline reaches 1e-15; a large 1/D_12 conditions exp(Phi) worse (break rows only)
        raise RuntimeError(f"flux solve did not converge: residual {r:.1e} ({sol.message})")
    return n


def ms_fluxes(p, inv12=None, guess=(1.8e-3, 3.1e-3), form="e5"):
    """Fluxes ``(N1, N2)`` that carry the interface composition to the top composition.

    ``form="e5"`` solves Eq 8.3.11, ``y_delta - y0 = [exp(Phi) - I] (y0 + [Phi]^-1 (phi))``;
    ``"e6"`` imposes the top condition on the augmented exponential, which also holds when [Phi]
    is singular.
    """
    if form == "e6":
        res = lambda n: _ms_profile_aug(n, 1.0, p, inv12)[:2] - p["yd"]
    else:
        def res(n):
            phi, ph = phi_matrix(n, p, inv12)
            return (expm(phi) - np.eye(2)) @ (p["y0"] + np.linalg.solve(phi, ph)) - (p["yd"] - p["y0"])
    return _solve2(res, guess)


def ms_shoot(p, inv12=None, guess=(1.8e-3, 3.1e-3), rtol=1e-12):
    """Second route: the ODEs of Example 2.1.1 integrated from z = 0 and shot on ``(N1, N2)``.

    ``dx_i/dz = sum_j (x_i N_j - x_j N_i) / (c_t D_ij)`` with DOP853. Returns the fluxes and the
    dense solution ``sol(z)`` for the independent fractions.
    """
    inv = inv_d(p, inv12)
    ct = c_total(p)

    def integ(n12):
        n = np.array([n12[0], n12[1], 0.0])

        def rhs(_z, y):
            x = np.array([y[0], y[1], 1.0 - y[0] - y[1]])
            return [sum((x[i] * n[j] - x[j] * n[i]) * inv[i, j] for j in range(3) if j != i) / ct
                    for i in range(2)]
        s = solve_ivp(rhs, (0.0, p["L"]), p["y0"], method="DOP853", rtol=rtol,
                      atol=1e-3 * rtol, dense_output=True)
        if s.status != 0:
            raise RuntimeError(f"shooting integration failed: {s.message}")
        return s
    n = _solve2(lambda v: integ(v).y[:, -1] - p["yd"], guess)
    return n, integ(n)


# ---------------------------------------------------------------- effective diffusivity (E9-E11)
def wilke_deff(x, p):
    """Wilke effective diffusivities, Eq 6.1.14, of species 1 and 2 at composition ``x`` (3,) [m2/s]."""
    d = p["D"]
    return np.array([(1.0 - x[i]) / sum(x[j] / d[i, j] for j in range(3) if j != i) for i in range(2)])


def eff_fluxes(deff, p, bootstrap="interface"):
    """Effective diffusivity method, Eqs 8.6.3-8.6.8, air stagnant.

    ``N_i = J_i + y_i N_t`` with ``J_i = c_t k_i Xi_i (y_i0 - y_i,top)``, ``Phi_i = N_t l / (c_t D_i)``
    and ``N_t = N_1 + N_2`` (``N_3 = 0``), a scalar root in ``N_t``. ``bootstrap="interface"``
    evaluates the convective term at the interface composition (Eq 8.6.4 is "at eta = 0");
    ``"top"`` evaluates it at the top composition.

    Returns
    -------
    (ndarray (2,), float)
        ``(N1, N2)`` and ``N_t``.
    """
    ct, ll = c_total(p), p["L"]
    ybs = p["y0"] if bootstrap == "interface" else p["yd"]

    def nvec(nt):
        out = []
        for i in range(2):
            ph = nt * ll / (ct * deff[i])
            out.append(ct * deff[i] / ll * ph / np.expm1(ph) * (p["y0"][i] - p["yd"][i]) + ybs[i] * nt)
        return np.array(out)
    r = find_roots(lambda s: nvec(s * 1e-3).sum() / 1e-3 - s, 1e-3, 1e2, n_scan=200, xtol=1e-13)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"effective-diffusivity total flux: {len(r['roots'])} roots ({r['message']})")
    nt = r["roots"][0] * 1e-3
    return nvec(nt), nt


def eff_profile(nt, deff, eta, p):
    """Eq 8.6.2 for species 1 and 2 (``Phi_i = N_t l / (c_t D_i)``); air by closure; ``(y1, y2, y3)``."""
    ct, ll = c_total(p), p["L"]
    y = [p["y0"][i] + (p["yd"][i] - p["y0"][i]) * np.expm1(nt * ll / (ct * deff[i]) * eta)
         / np.expm1(nt * ll / (ct * deff[i])) for i in range(2)]
    return np.array([y[0], y[1], 1.0 - y[0] - y[1]])


def eff_dprofile(nt, deff, eta, p):
    """``dy/d eta`` of Eq 8.6.2; ``(y1', y2', y3')``."""
    ct, ll = c_total(p), p["L"]
    g = []
    for i in range(2):
        ph = nt * ll / (ct * deff[i])
        g.append((p["yd"][i] - p["y0"][i]) * ph * np.exp(ph * eta) / np.expm1(ph))
    return np.array([g[0], g[1], -g[0] - g[1]])


def eff_shoot(deff, p, nt_guess=(1.8e-3, 3.3e-3), rtol=1e-12):
    """Second route for the effective route: ``N_i = -c_t D_i dy_i/dz + y_i N_t`` shot on ``(N1, N2)``."""
    ct = c_total(p)

    def integ(n12):
        nt = n12[0] + n12[1]
        s = solve_ivp(lambda _z, y: [(y[i] * nt - n12[i]) / (ct * deff[i]) for i in range(2)],
                      (0.0, p["L"]), p["y0"], method="DOP853", rtol=rtol, atol=1e-3 * rtol)
        if s.status != 0:
            raise RuntimeError(f"shooting integration failed: {s.message}")
        return s
    return _solve2(lambda v: integ(v).y[:, -1] - p["yd"], nt_guess)


# ---------------------------------------------------------------- friction-free, binary, linear (E8, E12, E13)
def _require_zero_top(p):
    """The friction-free and binary closed forms assume zero vapour fractions at the top."""
    if np.any(np.asarray(p["yd"]) != 0.0):
        raise ValueError("this route assumes zero vapour fractions at the top of the tube; for another top "
                         "composition use n = ms_fluxes(p, inv12=0.0, form='e6') with "
                         "ms_profile_aug(n, eta, p, inv12=0.0)")


def nofric_fluxes(p):
    """E8: with ``1/D_12 = 0``, ``N_i = (c_t D_i3 / l) y_i0 ln(1/y30) / (1 - y30)`` (top air fraction 1)."""
    _require_zero_top(p)
    y30 = 1.0 - p["y0"].sum()
    return np.array([c_total(p) * p["D"][i, 2] / p["L"] * p["y0"][i] * np.log(1.0 / y30) / (1.0 - y30)
                     for i in range(2)])


def nofric_profile(eta, p):
    """E8: ``y_i = y_i0 (1 - y3(eta)) / (1 - y30)``, ``y3 = y30^(1 - eta)``: the ratio y1/y2 stays y10/y20."""
    _require_zero_top(p)
    y30 = 1.0 - p["y0"].sum()
    y3 = y30 ** (1.0 - eta)
    return np.array([p["y0"][0] * (1 - y3) / (1 - y30), p["y0"][1] * (1 - y3) / (1 - y30), y3])


def nofric_dprofile(eta, p):
    """``dy/d eta`` of E8."""
    _require_zero_top(p)
    y30 = 1.0 - p["y0"].sum()
    g = np.log(1.0 / y30) * y30 ** (1.0 - eta)
    return np.array([-p["y0"][0] * g / (1 - y30), -p["y0"][1] * g / (1 - y30), g])


def binary_profile(eta, p):
    """E13: each vapour with only its own Stefan flux, ``1 - y_i = (1 - y_i0)^(1 - eta)`` (top y_i = 0)."""
    _require_zero_top(p)
    y = [1.0 - (1.0 - p["y0"][i]) ** (1.0 - eta) for i in range(2)]
    return np.array([y[0], y[1], 1.0 - y[0] - y[1]])


def binary_fluxes(p):
    """E13, Eq 8.2.19 per vapour: ``N_i = c_t (D_i3 / l) ln[(1 - y_i,top)/(1 - y_i0)]``."""
    return np.array([c_total(p) * p["D"][i, 2] / p["L"] * np.log((1 - p["yd"][i]) / (1 - p["y0"][i]))
                     for i in range(2)])


def linear_profile(eta, p):
    """E12: constant diffusivity and no convective term: linear profiles (the profiles of Eq 8.6.11)."""
    y = [p["y0"][i] + (p["yd"][i] - p["y0"][i]) * eta for i in range(2)]
    return np.array([y[0], y[1], 1.0 - y[0] - y[1]])


def linear_fluxes(p):
    """Linear route, constant ``D_i3`` and no convective term: ``N_i = c_t D_i3 (y_i0 - y_i,top) / l``.

    The profiles are those of Eq 8.6.11; its ``D_i,eff`` is defined by the molar flux (Eq 6.1.2) and contains
    the convection, so these fluxes are not those of Eq 8.6.11.
    """
    return np.array([c_total(p) * p["D"][i, 2] / p["L"] * (p["y0"][i] - p["yd"][i]) for i in range(2)])


def max_sep(f, df, k, n_scan=961):
    """Largest ``|f(eta)[k]|`` over ``[0, 1]`` for a difference ``f`` that vanishes at both ends.

    Every root of the analytic derivative ``df(eta)[k]`` is bracketed on a scan of the whole window
    and refined (``find_roots``); the root with the largest ``|f|`` is kept (at most three roots).

    Returns
    -------
    (float, float)
        The maximum and its position ``eta``.
    """
    r = find_roots(lambda e: df(e)[k], 0.0, 1.0, n_scan=n_scan, xtol=1e-15)
    if not 1 <= len(r["roots"]) <= 3:
        raise RuntimeError(f"max_sep: {len(r['roots'])} stationary points ({r['message']})")
    es = max(r["roots"], key=lambda e: abs(f(e)[k]))
    return abs(f(es)[k]), es


# ---------------------------------------------------------------- the points (E17)
@dataclass
class Points:
    """Digitised data points (role ``data``): position [m], species index, mole fraction, reading error."""
    z: np.ndarray
    k: np.ndarray
    x: np.ndarray
    u: np.ndarray
    station: np.ndarray


def load_points(df, reading="fig25", air_shift=0.0, z_from_top=False, length=0.238, u_const=None,
                fill_air=False, drop_incomplete=False):
    """Points of the CSV with ``role == data``.

    Parameters
    ----------
    df : DataFrame
        The dataset with columns station, species, z_m, x, z_m_fig811, x_fig811, x_read_err, role.
    reading : {"fig25", "fig811"}
        Which of the two independent readings of the same markers to use.
    air_shift : float, optional
        Added to every air mole fraction (a loader argument: a triangle read at the bounding-box
        centre instead of its area centroid sits higher).
    z_from_top : bool, optional
        Measure z from the tube top instead of the liquid surface (an injected defect).
    length : float, optional
        Path length for ``z_from_top`` [m].
    u_const : float, optional
        Replace every reading error by this constant (an injected defect).
    fill_air : bool, optional
        Add the missing air marker of a station as ``1 - x1 - x2`` (an injected defect).
    drop_incomplete : bool, optional
        Keep only the stations that have all three markers.
    """
    d = df[df["role"] == "data"]
    zc, xc = ("z_m", "x") if reading == "fig25" else ("z_m_fig811", "x_fig811")
    z = d[zc].to_numpy(float)
    k = np.array([SPECIES.index(s) for s in d["species"]])
    x = d[xc].to_numpy(float) + np.where(k == 2, air_shift, 0.0)
    u = d["x_read_err"].to_numpy(float) if u_const is None else np.full(len(z), float(u_const))
    st = d["station"].to_numpy(int)
    if fill_air:
        for s in sorted(set(st)):
            m = st == s
            if m.sum() == 2:
                z, k, x, u, st = (np.append(z, z[m].mean()), np.append(k, 2), np.append(x, 1.0 - x[m].sum()),
                                  np.append(u, u[m].max()), np.append(st, s))
    if drop_incomplete:
        keep = np.array([np.sum(st == s) == 3 for s in st])
        z, k, x, u, st = z[keep], k[keep], x[keep], u[keep], st[keep]
    return Points(z=(length - z) if z_from_top else z, k=k, x=x, u=u, station=st)


def residuals(route, pts, length):
    """``x_data - x_route(z/l)`` for every point; ``route(eta)`` returns ``(y1, y2, y3)``."""
    return np.array([x - route(z / length)[k] for z, k, x in zip(pts.z, pts.k, pts.x)])


def rms(r):
    """Root-mean-square of ``r``."""
    return float(np.sqrt(np.mean(np.asarray(r) ** 2)))


def series_t(r_route, r_ref, k):
    """t of the series means of ``r_route^2 - r_ref^2`` with the species series ``k`` as the unit.

    The three series are the units of scatter (the points of one series are correlated); the
    degrees of freedom are the number of series minus one.
    """
    dd = r_route ** 2 - r_ref ** 2
    m = np.array([dd[k == i].mean() for i in np.unique(k)])
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))


def station_t(r_route, r_ref, station):
    """t of the mean ``r_route^2 - r_ref^2`` with the measuring station as the unit.

    The points of one station share a position, so their squared-residual differences are averaged per
    station first; the degrees of freedom are the number of stations minus one.
    """
    dd = r_route ** 2 - r_ref ** 2
    m = np.array([dd[station == s].mean() for s in np.unique(station)])
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m))))


def paired_t(r_route, r_ref):
    """Paired t of ``r_route^2 - r_ref^2`` at point level (the points are not independent: see the page)."""
    dd = r_route ** 2 - r_ref ** 2
    return float(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))))


def series_means(r_route, r_ref, k):
    """Mean of ``r_route^2 - r_ref^2`` over each species' series."""
    dd = r_route ** 2 - r_ref ** 2
    return np.array([dd[k == i].mean() for i in range(3)])


def closure(pts):
    """Sum of the three mole fractions at every station that has all three: ``(sums, stations)``."""
    st = sorted(set(pts.station))
    sums, used = [], []
    for s in st:
        m = pts.station == s
        if m.sum() == 3:
            sums.append(pts.x[m].sum())
            used.append(s)
    return np.array(sums), used


def ratio_fingerprint(pts, ratio_fns, length, scale_se=True):
    """Acetone/methanol ratio against z (E15, E17): weighted least-squares slope of every route.

    The ratio of each station's acetone and methanol points is regressed on the station position
    (mean z of the two markers) with weights ``1/u_r^2``,
    ``u_r = r sqrt((u1/x1)^2 + (u2/x2)^2)``. The slope's standard error is the reading-only
    one times ``sqrt(chi2 / (n - 2))`` when that factor exceeds 1 and ``scale_se`` is true.

    Parameters
    ----------
    ratio_fns : dict
        ``name -> f(eta)`` returning the route's acetone/methanol ratio.

    Returns
    -------
    dict
        ``slope``, ``chi2``, ``dof``, ``se_read``, ``se`` (the one used), ``t`` (slope over ``se``),
        ``t_read`` (slope over ``se_read``), ``n`` (stations) and ``route`` (name -> slope).
    """
    zr, rr, ur = [], [], []
    for s in sorted(set(pts.station)):
        a = (pts.station == s) & (pts.k == 0)
        m = (pts.station == s) & (pts.k == 1)
        if not (a.any() and m.any()):
            continue
        xa, xm = pts.x[a][0], pts.x[m][0]
        zr.append(0.5 * (pts.z[a][0] + pts.z[m][0]))
        rr.append(xa / xm)
        ur.append(xa / xm * np.hypot(pts.u[a][0] / xa, pts.u[m][0] / xm))
    zr, rr, ur = map(np.array, (zr, rr, ur))
    w = 1.0 / ur ** 2
    a_mat = np.c_[np.ones_like(zr), zr]
    cov = np.linalg.inv(a_mat.T @ (w[:, None] * a_mat))
    b = cov @ a_mat.T @ (w * rr)
    chi2 = float(np.sum(w * (rr - a_mat @ b) ** 2))
    dof = len(zr) - 2
    se_read = float(np.sqrt(cov[1, 1]))
    se = se_read * (np.sqrt(max(1.0, chi2 / dof)) if scale_se else 1.0)
    route = {nm: float((cov @ a_mat.T @ (w * np.array([f(z / length) for z in zr])))[1])
             for nm, f in ratio_fns.items()}
    return dict(slope=float(b[1]), chi2=chi2, dof=dof, se_read=se_read, se=se, t=float(b[1] / se),
                t_read=float(b[1] / se_read), n=len(zr), route=route, z=zr, r=rr, u=ur)


def ratio_ols_t(z, r):
    """Equal-weight least-squares slope of ``r`` on ``z`` over its residual standard error."""
    z, r = np.asarray(z, float), np.asarray(r, float)
    sxx = np.sum((z - z.mean()) ** 2)
    slope = np.sum((z - z.mean()) * (r - r.mean())) / sxx
    resid = r - r.mean() - slope * (z - z.mean())
    se = np.sqrt(np.sum(resid ** 2) / (len(z) - 2) / sxx)
    return float(slope / se)


def half_units(x, printed):
    """Distance of ``x`` from a printed string in half-units of its last digit."""
    d = Decimal(printed)
    unit = float(Decimal(1).scaleb(d.as_tuple().exponent))
    return (x - float(printed)) / (0.5 * unit)


# ---------------------------------------------------------------- the six routes, side by side
ROUTE_NAMES = ("ms", "nofric", "eff", "wilke", "binary", "linear")


def route_set(p, eff_bootstrap="interface", wilke_at="mean"):
    """The six routes of the page at the parameters ``p``, plus ``wilke_interface``.

    ``ms`` Maxwell-Stefan (E5); ``nofric`` Maxwell-Stefan without acetone-methanol friction (E8);
    ``eff`` Example 8.6.1 (dilute effective diffusivities D_i3, E9, E10); ``wilke`` the same route
    with Wilke diffusivities (Eq 6.1.14, derived for one species moving through stagnant ones) evaluated at
    ``wilke_at``: ``"mean"``, the arithmetic mean of the interface and top compositions (the "suitably
    averaged composition" of p. 205), or ``"interface"`` (E11); ``wilke_interface`` is always the
    interface evaluation; ``binary`` each vapour with only its own Stefan flux (E13); ``linear`` no
    convection in the profile (E12). ``nofric`` and ``binary`` assume zero vapour fractions at the top and
    raise ``ValueError`` otherwise.

    Returns
    -------
    dict
        ``name -> dict(profile=f(eta) -> (y1, y2, y3), dprofile=f(eta), N=(N1, N2))``.
    """
    n_ms = ms_fluxes(p)
    deff = np.array([p["D"][0, 2], p["D"][1, 2]])
    n_eff, nt_eff = eff_fluxes(deff, p, eff_bootstrap)
    x_int = np.array([p["y0"][0], p["y0"][1], 1.0 - p["y0"].sum()])
    x_top = np.array([p["yd"][0], p["yd"][1], 1.0 - p["yd"].sum()])
    if wilke_at not in ("mean", "interface"):
        raise ValueError(f"wilke_at must be 'mean' or 'interface', not {wilke_at!r}")
    dwi = wilke_deff(x_int, p)
    n_wi, nt_wi = eff_fluxes(dwi, p, eff_bootstrap)
    if wilke_at == "interface":
        dw, n_w, nt_w = dwi, n_wi, nt_wi
    else:
        dw = wilke_deff(0.5 * (x_int + x_top), p)
        n_w, nt_w = eff_fluxes(dw, p, eff_bootstrap)
    lin = lambda e: linear_profile(e, p)
    dlin = lambda e: np.array([p["yd"][0] - p["y0"][0], p["yd"][1] - p["y0"][1],
                               -(p["yd"] - p["y0"]).sum()])
    # d/d eta of 1 - (1 - y0)^(1 - eta) is (1 - y0)^(1 - eta) ln(1 - y0); air by closure
    dbin = lambda e: np.array([(1 - p["y0"][0]) ** (1 - e) * np.log(1 - p["y0"][0]),
                               (1 - p["y0"][1]) ** (1 - e) * np.log(1 - p["y0"][1]),
                               -(1 - p["y0"][0]) ** (1 - e) * np.log(1 - p["y0"][0])
                               - (1 - p["y0"][1]) ** (1 - e) * np.log(1 - p["y0"][1])])
    return dict(
        ms=dict(profile=lambda e: ms_profile(n_ms, e, p), dprofile=lambda e: ms_dprofile(n_ms, e, p), N=n_ms),
        nofric=dict(profile=lambda e: nofric_profile(e, p), dprofile=lambda e: nofric_dprofile(e, p),
                    N=nofric_fluxes(p)),
        eff=dict(profile=lambda e: eff_profile(nt_eff, deff, e, p), dprofile=lambda e: eff_dprofile(nt_eff, deff, e, p),
                 N=n_eff, nt=nt_eff, deff=deff),
        wilke=dict(profile=lambda e: eff_profile(nt_w, dw, e, p), dprofile=lambda e: eff_dprofile(nt_w, dw, e, p),
                   N=n_w, nt=nt_w, deff=dw),
        wilke_interface=dict(profile=lambda e: eff_profile(nt_wi, dwi, e, p),
                             dprofile=lambda e: eff_dprofile(nt_wi, dwi, e, p), N=n_wi, nt=nt_wi, deff=dwi),
        binary=dict(profile=lambda e: binary_profile(e, p), dprofile=dbin, N=binary_fluxes(p)),
        linear=dict(profile=lin, dprofile=dlin, N=linear_fluxes(p)),
    )


def verdicts(res, ms_name="ms", t_min=3.0, gap_factor=3.0, sign_floor=1e-12):
    """Route verdicts by the page's rule.

    A route FAILS when its paired t is at least ``t_min``, all three series means of
    ``r^2 - r_ms^2`` are positive (strictly: above ``sign_floor``, so a mean at round-off is not positive), and its rms exceeds the Maxwell-Stefan rms by at least
    ``gap_factor (D_read + D_D)``; otherwise it is NOT SEPARABLE.

    Parameters
    ----------
    res : dict
        ``name -> dict(rms, t, means (3,), dd)`` with ``dd`` the route's own largest rms change
        under +-10 % in one pair diffusivity, plus ``res["_read"]`` (reading-error rms) and
        ``res["_dd_ms"]`` (the same for Maxwell-Stefan).

    Returns
    -------
    dict
        ``name -> dict(label, margin, scores)``: three normalised criteria (each 1 at its
        threshold, the third 0) and the distance to flipping the label.
    """
    out = {}
    for nm, r in res.items():
        if nm.startswith("_") or nm == ms_name:
            continue
        dd = max(r["dd"], res["_dd_ms"])
        s = np.array([r["t"] / t_min, (r["rms"] - res[ms_name]["rms"]) / (gap_factor * (res["_read"] + dd)),
                      np.min(r["means"]) / np.mean(np.abs(r["means"]))])
        thr = np.array([1.0, 1.0, 0.0])
        met = np.array([s[0] >= 1.0, s[1] >= 1.0, np.min(r["means"]) > sign_floor])
        dist = np.abs(s - thr)
        # FAILS needs all three: it flips when the nearest criterion flips. NOT SEPARABLE needs one
        # unmet: it flips only when every unmet criterion flips.
        margin = float(dist.min() if met.all() else dist[~met].max())
        out[nm] = dict(label="FAILS" if met.all() else "NOT SEPARABLE", margin=margin, scores=s)
    return out
