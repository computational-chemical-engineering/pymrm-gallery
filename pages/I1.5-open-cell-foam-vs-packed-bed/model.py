"""Open-cell foam against a bed of spheres: correlations, equal-duty comparison and the dispersed bed.

Everything is dimensionless except the geometry and the air properties. ``u`` is always the
superficial velocity, ``Re`` is formed with the characteristic length of the support (strut diameter
``dS`` for foam, sphere diameter ``dp`` for the bed), and ``N = km SV L / u`` is the number of
transfer units. A bed is named by its Sherwood line: ``T2`` (Table 2 of Giani et al.), ``FB``
(Froment, De Wilde and Bischoff), ``BSL`` (Bird, Stewart and Lightfoot), ``WF`` (Wakao and
Funazkri), and ``T2area`` (Table 2's constants with the Reynolds number ``G/(SV mu)``).
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import eye_array
from scipy.sparse.linalg import spsolve

from pymrm import (compute_boundary_values, construct_convflux_upwind, construct_div,
                   construct_grad)
from pymrm.checks import find_roots

R_GAS = 8.314462618
P_ATM = 101325.0


@dataclass(frozen=True)
class Duty:
    """What foam and bed share, and the constants of the comparison.

    Attributes
    ----------
    eta : float
        Conversion of both reactors.
    Sc : float
        Schmidt number of the gas.
    eps_f, eps_b : float
        Void fraction of the foam and of the bed.
    E0 : float or None
        Stagnant term of ``eps Dax/D = E0 + 0.5 Sc Re`` for a dispersed bed; ``None`` is plug flow.
    foam_sh, foam_friction : float
        Factors on the foam's Sherwood number and friction factor.
    ergun_eps : bool
        ``False`` leaves the factor ``(1 - eps)/eps^3`` out of the bed friction (a defect).
    t2_on_area : bool
        ``True`` reads Table 2's bed Reynolds number as ``G/(SV mu)``.
    """

    eta: float = 0.99
    Sc: float = 0.75
    eps_f: float = 0.95
    eps_b: float = 0.40
    E0: float | None = 20.0
    foam_sh: float = 1.0
    foam_friction: float = 1.0
    ergun_eps: bool = True
    t2_on_area: bool = False


# ---------------------------------------------------------------- foam geometry (Eqs. 2 to 8)
def strut(a, eps):
    """Strut diameter of a cubic cell of size ``a`` (Eq. 5)."""
    return a * np.sqrt(4 * (1 - eps) / (3 * np.pi))


def area(a, eps, eq8=False):
    """Area per bed volume of a cubic cell (Eq. 7), or by the packed-bed model (Eq. 8)."""
    return 4 * eps / a if eq8 else 2 / a * np.sqrt(3 * np.pi * (1 - eps))


def strut_prism(a, b, eps):
    """Strut diameter of a prism ``a x a x b`` with four shared struts per edge direction."""
    return np.sqrt(4 * (1 - eps) * a**2 * b / (np.pi * (2 * a + b)))


# ---------------------------------------------------------------- Sherwood numbers and friction
def sh_foam(Re, Sc):
    """Eq. 10 of Giani et al., on the strut diameter."""
    return 1.1 * Re**0.43 * Sc**(1 / 3)


def sh_table2(Re, Sc):
    """Packed bed of Table 2 (0.01 < Re < 1000, switch at 50)."""
    return np.where(Re < 50, 0.91 * Re**0.49, 0.61 * Re**0.59) * Sc**(1 / 3)


def sh_bed(Re, Sc, line, eps_b=0.40):
    """Sherwood number of a bed of spheres on ``dp``; ``Re`` on ``dp`` and superficial velocity."""
    Re = np.asarray(Re, float)
    if line == "T2":
        return sh_table2(Re, Sc)
    if line == "T2area":                       # length 1/SV = dp/(6 (1 - eps)) in Re and Sh
        m = 6 * (1 - eps_b)
        return m * sh_table2(Re / m, Sc)
    if line == "FB":                           # Sh = jD Re Sc^(1/3), Eqs. 3.2.1-6a and 6b
        return np.where(Re < 190, 1.66 * Re**0.49, 0.983 * Re**0.59) * Sc**(1 / 3)
    if line == "BSL":                          # Eqs. 14.5-2 and 14.5-4, spheres
        r = Re / (1 - eps_b)
        return (2.19 * r**(-2 / 3) + 0.78 * r**-0.381) * Re * Sc**(1 / 3)
    if line == "WF":
        return 2 + 1.1 * Sc**(1 / 3) * Re**0.6
    raise ValueError(line)


def sh_sphere(Re, Sc):
    """One sphere alone in the stream (Ranz-Marshall)."""
    return 2 + 0.6 * np.sqrt(Re) * Sc**(1 / 3)


def two_f_foam(Re, eps):
    """``2 f`` of Eq. 18 for foam (Table 2; Eqs. 14 to 16)."""
    G = 2 * np.sqrt((1 - eps) / (3 * np.pi))
    return 2 * (0.87 + 13.56 / Re) * (1 - G)**-4 * G / 4


def two_f_bed(Re, eps, with_eps=True):
    """``2 f`` of Eq. 18 for spheres (Table 2, Ergun)."""
    return ((1 - eps) / eps**3 if with_eps else 1.0) * (1.75 + 150 * (1 - eps) / Re)


def index_foam(Re, duty=Duty()):
    """Tradeoff index of the foam, Eq. 19."""
    return (4 * (1 - duty.eps_f) * duty.foam_sh * sh_foam(Re, duty.Sc)
            / (duty.foam_friction * two_f_foam(Re, duty.eps_f) * Re * duty.Sc))


def index_bed(Re, line, duty=Duty()):
    """Tradeoff index of the bed, Eq. 19, plug flow."""
    line = "T2area" if line == "T2" and duty.t2_on_area else line
    return (6 * (1 - duty.eps_b) * sh_bed(Re, duty.Sc, line, duty.eps_b)
            / (two_f_bed(Re, duty.eps_b, duty.ergun_eps) * Re * duty.Sc))


# ---------------------------------------------------------------- the dispersed bed
def slip_closed(N, Pe):
    """``1 - eta`` of a closed vessel with first-order uptake (Danckwerts 1953)."""
    q = np.sqrt(1 + 4 * N / Pe)
    return (4 * q * np.exp(Pe * (1 - q) / 2)
            / ((1 + q)**2 - (1 - q)**2 * np.exp(-q * Pe)))


# codehealth: allow params -- the two groups plus solver switches
def slip_pymrm(N, Pe, n=400, inlet="flux", compensate=False, profile=False):
    """``1 - eta`` from finite volumes: ``-(1/Pe) c'' + c' + N c = 0`` on ``0 < x < 1``.

    Parameters
    ----------
    N, Pe : float
        Transfer units and Peclet number ``u L/(eps Dax)`` on the superficial velocity.
    n : int
        Cells of the uniform grid.
    inlet : {"flux", "value"}
        Danckwerts' flux balance, or the inlet value set to the feed (a defect).
    compensate : bool
        Subtract the upwind scheme's numerical diffusion ``h/2`` inside the bed (a defect of order).
    profile : bool
        Return ``(x_c, c, c_in, c_out)`` instead of ``c_out``.
    """
    shape, x_f = (n, 1), np.linspace(0, 1, n + 1)
    x_c = 0.5 * (x_f[1:] + x_f[:-1])
    bc = ({"a": 1 / Pe, "b": 1, "d": 1} if inlet == "flux"     # inlet, n = -x: c - (1/Pe) dc/dx = 1
          else {"a": 0, "b": 1, "d": 1},                       # inlet: c = 1
          {"a": 1, "b": 0, "d": 0})                            # outlet: dc/dx = 0
    grad, grad_bc = construct_grad(shape, x_f, x_c, bc)
    conv, conv_bc = construct_convflux_upwind(shape, x_f, x_c, bc, v=1.0)
    div = construct_div(shape, x_f, nu=0)                      # Cartesian
    diff = 1 / Pe - (0.5 / n if compensate else 0.0)
    jac = div @ (conv - diff * grad) + N * eye_array(n, format="csc")
    rhs = -(div @ (conv_bc - diff * grad_bc)).toarray().ravel()
    c = spsolve(jac, rhs).reshape(shape)
    left, _, right, _ = compute_boundary_values(c, x_f, x_c, bc)
    if profile:
        return x_c, c[:, 0], float(left.ravel()[0]), float(right.ravel()[0])
    return float(right.ravel()[0])


def slip_richardson(N, Pe, n=400, inlet="flux"):
    """First-order Richardson value from ``n`` and ``2 n`` cells."""
    return 2 * slip_pymrm(N, Pe, 2 * n, inlet) - slip_pymrm(N, Pe, n, inlet)


# codehealth: allow params -- the arguments of find_roots
def one_root(f, lo, hi, n_scan=16, log=True, xtol=1e-12):
    """The single root of ``f`` on ``[lo, hi]``; raises when there is none or more than one."""
    r = find_roots(f, lo, hi, n_scan=n_scan, log=log, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"{len(r['roots'])} roots on [{lo}, {hi}]: {r['message']}")
    return r["roots"][0]


def units_needed(eta, Pe_per_N, slip=slip_closed, n_scan=12):
    """Transfer units for conversion ``eta`` when ``Pe = Pe_per_N * N`` (a bed of growing depth)."""
    lo, hi = -np.log(1 - eta) * (1 - 1e-9), eta / (1 - eta) * (1 + 1e-9)   # plug flow, mixed vessel
    return one_root(lambda N: slip(N, Pe_per_N * N) / (1 - eta) - 1, lo, hi, n_scan)


def units_at_pe(eta, Pe, slip=slip_closed):
    """Transfer units for conversion ``eta`` at a fixed ``Pe``."""
    lo, hi = -np.log(1 - eta) * (1 - 1e-9), eta / (1 - eta) * (1 + 1e-9)
    return one_root(lambda N: slip(N, Pe) / (1 - eta) - 1, lo, hi, 12, xtol=1e-13)


# ---------------------------------------------------------------- equal gas, flow, area and pressure drop
# codehealth: allow params -- the duty is one dataclass already
def compare(Re, line, dispersed=False, duty=Duty(), slip=slip_closed, n_scan=12, dp_ratio=None):
    """Bed of spheres that does the foam's duty with the foam's pressure drop.

    Same gas, volumetric flow, area per volume, conversion and pressure drop. The foam is in plug
    flow (Eq. 17). The unknown is ``x = u_bed/u_foam``; for a dispersed bed the depth is a second,
    nested root, because ``Pe`` grows with the depth. ``dp_ratio`` is ``dp/dS``; ``None`` takes the
    value that gives the bed the foam's area per volume, a number drops that condition.

    Returns
    -------
    dict
        ``volume`` and ``frontal`` (bed over foam), ``N`` and ``depth`` (transfer units and particle
        diameters of the bed), ``Re`` and ``Pe`` of the bed.
    """
    line = "T2area" if line == "T2" and duty.t2_on_area else line
    Nf = -np.log(1 - duty.eta)
    equal_sv = 6 * (1 - duty.eps_b) / (4 * (1 - duty.eps_f))               # dp/dS at equal SV
    dp_dS = equal_sv if dp_ratio is None else dp_ratio
    drop_f = Nf / index_foam(Re, duty)                                    # dP/(rho u_foam^2)

    def bed(x):
        Rb = x * dp_dS * Re
        sh = float(sh_bed(Rb, duty.Sc, line, duty.eps_b))
        depth_per_N = Rb * duty.Sc / (6 * (1 - duty.eps_b) * sh)          # L/dp per transfer unit
        if not dispersed or duty.E0 is None:
            return Rb, sh, depth_per_N, Nf, np.inf
        pe_dp = Rb * duty.Sc / (duty.E0 + 0.5 * duty.Sc * Rb)             # u dp/(eps Dax)
        N = units_needed(duty.eta, pe_dp * depth_per_N, slip, n_scan)
        return Rb, sh, depth_per_N, N, pe_dp * depth_per_N * N

    def gap(x):
        Rb, _, _, N, _ = bed(x)
        return np.log(x**2 * N / index_bed(Rb, line, duty) / drop_f)

    x = one_root(gap, 0.05, 2.0, n_scan)
    Rb, sh, depth_per_N, N, Pe = bed(x)
    km_ratio = duty.foam_sh * sh_foam(Re, duty.Sc) * dp_dS * (dp_dS / equal_sv) / sh   # (km SV) foam/bed
    return {"volume": N / Nf * km_ratio, "frontal": 1 / x, "N": N, "depth": depth_per_N * N,
            "Re": Rb, "Pe": Pe}


# ---------------------------------------------------------------- data on beds, put back to plug flow
# codehealth: allow params -- independent physical inputs
def plug_flow_factor(Re, Sh, Sc, depth, eps_b=0.40, E0=20.0):
    """``Sh'/Sh``: the plug-flow reading of a bed ``depth`` particles deep over its dispersed reading."""
    N = 6 * (1 - eps_b) * Sh * depth / (Sc * Re)
    Pe = depth * Re * Sc / (E0 + 0.5 * Re * Sc)
    return -np.log(slip_closed(N, Pe)) / N


# ---------------------------------------------------------------- air (CHOSEN laws) and Eq. 10 with dimensions
def viscosity(T):
    """Air, Sutherland's law, Pa s."""
    return 1.716e-5 * (T / 273.15)**1.5 * (273.15 + 110.4) / (T + 110.4)


def density(T):
    """Air at 1 atm, ideal gas, kg/m3."""
    return P_ATM * 0.02896 / (R_GAS * T)


def diffusivity(T, factor=1.0):
    """CO in air at 1 atm, m2/s."""
    return factor * 2.00e-5 * (T / 298.15)**1.75


# codehealth: allow params -- independent physical inputs
def km_sv(Q, T, dS, SV, factor=1.0, tube=9e-3):
    """``km SV`` (1/s) of Eq. 10 for a flow ``Q`` (m3/s) as given and gas properties at ``T``.

    ``factor`` multiplies the diffusivity.
    """
    u, D = Q / (np.pi / 4 * tube**2), diffusivity(T, factor)
    nu = viscosity(T) / density(T)
    return SV * sh_foam(u * dS / nu, nu / D) * D / dS


def re_largest(dS, T, flow=10000.0, tube=9e-3):
    """Strut Reynolds number at a feed ``flow`` (cm3/min, 273 K and 1 atm) and gas temperature ``T``."""
    G = density(273.0) * flow * 1e-6 / 60 / (np.pi / 4 * tube**2)
    return G * dS / viscosity(T)


RES = (10.0, 20.0, 30.0, 50.0, 76.0)
VARIANTS = (("T2", False, "T2"), ("T2area", False, "T2area"), ("FB", False, "FB"),
            ("BSL", False, "BSL"), ("WF", False, "WF"), ("WF_disp", True, "WF"))


def check_table(samples, slip=slip_closed):
    """Every row of ``data/check_values.csv``; ``samples`` is Table 1 as ``{name: (a_mm, eps)}``."""
    d, out = Duty(), {}
    for Pe, tag in ((0.5, "0p5"), (2, "2"), (7, "7"), (20, "20"), (100, "100")):
        for eta in (0.96, 0.80):
            out[f"N_{eta * 100:.0f}_Pe{tag}"] = units_at_pe(eta, Pe)
    for s, dS in (("A", 0.66e-3), ("B", 0.82e-3)):
        for tc in (300, 450):
            out[f"Re_max_{s}_{tc}C"] = re_largest(dS, tc + 273.15)
    out["Re_max_B_0C"] = re_largest(0.82e-3, 273.15)
    for s, (a, eps) in samples.items():
        out[f"dS_mm_{s}"], out[f"SV_{s}"] = strut(a, eps), area(a * 1e-3, eps)
    a, eps = samples["F"]
    out["dS_mm_F_prism"] = strut_prism(a, 3.3, eps)
    out["SV_F_prism"] = 4 * (1 - eps) / (out["dS_mm_F_prism"] * 1e-3)
    for Re in (10.0, 30.0, 76.0, 190.0):
        out[f"I_foam_{Re:g}"] = index_foam(Re, d)
        for line in ("T2", "FB", "WF"):
            out[f"I_bed_{line}_{Re:g}"] = index_bed(Re, line, d)
            out[f"foam_over_bed_equalSV_{line}_{Re:g}"] = index_foam(Re, d) / index_bed(18 * Re, line, d)
    out["dpSV_0p37"], out["dpSV_0p4"] = 6 * (1 - 0.37), 6 * (1 - 0.4)
    out["dpSV_0p37_pow0p51"], out["dpSV_0p37_pow0p41"] = (6 * (1 - 0.37))**0.51, (6 * (1 - 0.37))**0.41
    for tag, disp, line in VARIANTS:
        for Re in RES:
            r = compare(Re, line, disp, d, slip)
            out[f"V_bed_over_foam_{tag}_{Re:g}"] = r["volume"]
            out[f"frontal_bed_over_foam_{tag}_{Re:g}"] = r["frontal"]
            if disp:
                out[f"N_bed_{tag}_{Re:g}"], out[f"depth_over_dp_{tag}_{Re:g}"] = r["N"], r["depth"]
    return out


# ---------------------------------------------------------------- the page's studies, one configuration each
@dataclass(frozen=True)
class Config:
    """The page's settings; a break row changes one of them.

    ``inlet`` acts in the pymrm route only. ``route`` is the solver of the dispersed bed in the
    volume table (``pymrm`` or ``closed``). ``data_factor`` multiplies the measured Sherwood numbers
    and ``data_depths`` are the bed depths (particles) used to put them back to plug flow.
    ``line_T`` replaces the drawn lines of Fig. 10 by Eq. 10 with the gas properties at that
    temperature, ``d_factor`` multiplies the CO diffusivity and ``depth`` (m) is that of foam E.
    ``fig7_shift`` is added to the conversions of Fig. 7 (points).
    """

    duty: Duty = Duty()
    route: str = "pymrm"
    inlet: str = "flux"
    sv_eq8: bool = False
    f_cube: bool = False
    re_on_pore: bool = False
    data_factor: float = 1.0
    data_depths: tuple = (1, 2, 5, 10)
    line_T: float | None = None
    fig7_shift: float = 0.0
    compensate: bool = False
    d_factor: float = 1.0
    depth: float = 6e-3
    fig14_line: str = "T2"
    dH: float = 283.0e3
    sphere_sc: float = 0.75


STANDARD = ("FB", "BSL", "WF_disp")
RE_STEP = 10.65           # foam Re just past the step of the Table 2 row (bed Re 50 at eps 0.95 and 0.40)
PE_CASES = tuple((eta, Pe) for Pe in (0.5, 2.0, 7.0, 20.0, 100.0) for eta in (0.96, 0.80))
RE_SCAN = np.unique(np.r_[np.geomspace(10, 76, 41), RES, RE_STEP])
RE_DATA = 20.0            # foam Re from which the paper shows friction points (Fig. 13, read by eye)


# codehealth: allow params -- a thin loop over compare
def table(duty, variants=VARIANTS, Res=RES, slip=slip_closed, n_scan=12):
    """``{tag: [compare(...) for Re in Res]}``."""
    return {t: [compare(Re, line, disp, duty, slip, n_scan) for Re in Res] for t, disp, line in variants}


def study_geometry(cfg, data):
    """Table 1: printed cells reached by Eqs. 5 and 7 within the rounding of ``a`` and ``eps``."""
    hit, rows = 0, []
    for s, (a, eps, dS, SV) in data["table1"].items():
        cor = [(a + i, eps + j) for i in (-0.05, 0.05) for j in (-5e-4, 5e-4)]
        if s == "F":
            f = (lambda x, e: strut(x, e)) if cfg.f_cube else (lambda x, e: strut_prism(x, 3.3, e))
            rows.append((s, dS, f(a, eps), SV, 4 * (1 - eps) / f(a, eps) * 1e3))
            out_f = f(a, eps)
            w = [strut_prism(x, b, e) for x, e in cor for b in (3.25, 3.35)]
            continue
        d, S = [strut(*c) for c in cor], [area(c[0] * 1e-3, c[1], cfg.sv_eq8) for c in cor]
        hit += int(min(d) <= dS + 5e-3 and max(d) >= dS - 5e-3) + int(min(S) <= SV + 0.5 and max(S) >= SV - 0.5)
        rows.append((s, dS, strut(a, eps), SV, area(a * 1e-3, eps, cfg.sv_eq8)))
    return {"c14_cells": int(hit), "c14_F_dS": out_f, "c14_F_lo": min(w), "c14_F_hi": max(w), "geometry": rows}


def study_volume(cfg, data):
    """Bed over foam at equal duty: the main table, the shares and the scan over foam Re 10 to 76."""
    d = cfg.duty
    slip = slip_closed if cfg.route == "closed" else (lambda N, Pe: slip_richardson(N, Pe, 800, cfg.inlet))
    tab = table(d, [v for v in VARIANTS if v[0] != "WF_disp"])
    tab.update(table(d, VARIANTS[-1:], slip=slip, n_scan=12 if cfg.route == "closed" else 6))
    out = {"table": tab}
    if cfg.route == "pymrm":
        ref = table(d, VARIANTS[-1:])["WF_disp"]
        out["c5_V_gap"] = max(abs(a["volume"] / b["volume"] - 1) for a, b in zip(tab["WF_disp"], ref))
        out["c5_V_tab"] = max(abs(a["volume"] / v - 1) for a, v in zip(tab["WF_disp"], data["check_V_WF"]))
    for t, rows in tab.items():
        for Re, r in zip(RES, rows):
            out[f"V_{t}_{Re:g}"] = r["volume"]
    for Re, r in zip(RES, tab["WF_disp"]):
        out[f"N_bed_{Re:g}"] = r["N"]
        out[f"N_ratio_{Re:g}"] = r["N"] / -np.log(1 - d.eta)
        out[f"depth_WF_{Re:g}"] = r["depth"]
    main = ("T2",) + STANDARD
    out["depth_min"] = min(r["depth"] for t in main for r in tab[t])
    out["depth_max"] = max(r["depth"] for t in main for r in tab[t])
    out["bed_re_min"] = min(r["Re"] for t in main for r in tab[t])
    out["bed_re_max"] = max(r["Re"] for t in main for r in tab[t])
    out["bed_pe_min"], out["bed_pe_max"] = tab["WF_disp"][0]["Pe"], tab["WF_disp"][-1]["Pe"]
    share = {t: np.array([a["volume"] / b["volume"] for a, b in zip(tab[t], tab["T2"])]) for t in STANDARD}
    out["share"] = share
    out["n1_share_min"] = min(s.min() for s in share.values())
    out["n1_share_max"] = max(s.max() for s in share.values())
    out["share_T2area_min"] = min(a["volume"] / b["volume"] for a, b in zip(tab["T2area"], tab["T2"]))
    out["n2_V_min"] = min(r["volume"] for t in STANDARD for r in tab[t])
    out["n4_N_ratio"] = out["N_ratio_10"]
    out.update(scan_ranges(d))
    return out


def scan_ranges(duty):
    """Extremes of the four main rows over ``RE_SCAN``, closed form."""
    main = ("T2",) + STANDARD
    sc = table(duty, [v for v in VARIANTS if v[0] in main], RE_SCAN)
    V = {t: np.array([r["volume"] for r in sc[t]]) for t in main}
    A = {t: np.array([r["frontal"] for r in sc[t]]) for t in main}
    return {"scan": sc, "scan_T2_min": V["T2"].min(), "scan_T2_max": V["T2"].max(),
            "scan_std_min": min(V[t].min() for t in STANDARD), "scan_std_max": max(V[t].max() for t in STANDARD),
            "scan_share_min": min((V[t] / V["T2"]).min() for t in STANDARD),
            "scan_share_max": max((V[t] / V["T2"]).max() for t in STANDARD),
            "front_T2_min": A["T2"].min(), "front_T2_max": A["T2"].max(),
            "front_std_min": min(A[t].min() for t in STANDARD), "front_std_max": max(A[t].max() for t in STANDARD)}


def study_foams(cfg, data):
    """The paper's foams A to E and the foam of Fig. 14, foam Re 20 to 76, and the shares of A to E at Re 10."""
    d0, main = cfg.duty, ("T2",) + STANDARD
    foams = {s: data["table1"][s][1] for s in "ABCDE"}
    Re = RE_SCAN[RE_SCAN >= RE_DATA]
    V, A, ratio, low = [], [], [], {}
    for name, eps in [*foams.items(), ("Fig. 14", d0.eps_f)]:
        d = Duty(**{**d0.__dict__, "eps_f": eps})
        t = table(d, [v for v in VARIANTS if v[0] in main], Re)
        for k in STANDARD:
            V += [r["volume"] for r in t[k]]
            A += [r["frontal"] for r in t[k]]
            ratio += [b["volume"] / r["volume"] for r, b in zip(t[k], t["T2"])]
        if name in foams:
            t10 = table(d, [v for v in VARIANTS if v[0] in ("T2", "WF_disp")], RES[:1])
            low[name] = t10["WF_disp"][0]["volume"] / t10["T2"][0]["volume"]
    std10 = [r["volume"] for k in STANDARD for r in table(d0, [v for v in VARIANTS if v[0] == k], RES[:1])[k]]
    out = {"foams_V_min": min(V), "foams_V_max": max(V), "foams_front_min": min(A), "foams_front_max": max(A),
           "foams_ratio_min": min(ratio), "foams_ratio_max": max(ratio),
           "foams_share_min": 1 / max(ratio), "foams_share_max": 1 / min(ratio),
           "share10": low, "share10_min": min(low.values()), "share10_max": max(low.values()),
           "std10_min": min(std10), "std10_max": max(std10)}
    out.update({f"share10_{k}": v for k, v in low.items()})
    return out


def study_spheres(cfg, data):
    """Sphere size (``dp/dS``) at which the FB and BSL beds have the foam's volume, without equal area."""
    d, size, front = cfg.duty, [], []
    for line in ("FB", "BSL"):
        for Re in RES[1:]:
            r = one_root(lambda q: np.log(compare(Re, line, False, d, dp_ratio=q)["volume"]), 3.0, 30.0, 8)
            size.append(r)
            front.append(compare(Re, line, False, d, dp_ratio=r)["frontal"])
    return {"equal_dp_min": min(size), "equal_dp_max": max(size), "equal_front_min": min(front),
            "equal_front_max": max(front), "dp_equal_sv": 6 * (1 - d.eps_b) / (4 * (1 - d.eps_f))}


def study_pairing(cfg, data):
    """The plug-flow lines run with a dispersed bed, and Table 2's line with the same dispersion."""
    out = {}
    for E0 in (20.0, 0.28):
        d = Duty(**{**cfg.duty.__dict__, "E0": None if cfg.duty.E0 is None else E0})
        t = table(d, (("T2", True, "T2"), ("FB", True, "FB"), ("BSL", True, "BSL"), ("WF", True, "WF")))
        out[f"pair_{E0:g}"] = {k: [r["volume"] for r in v] for k, v in t.items()}
    out["pair_FB_max"] = max(out["pair_20"]["FB"])
    # Wakao and Funazkri's line goes with its own dispersion only
    same = [(p, k) for p in ("pair_20", "pair_0.28") for k in ("FB", "BSL")] + [("pair_20", "WF")]
    s = [a / b for p, k in same for a, b in zip(out[p][k], out[p]["T2"])]
    out["pair_share_min"], out["pair_share_max"] = min(s), max(s)
    return out


def study_corners(cfg, data):
    """Share of Table 2's volume ratio when the CHOSEN inputs move: 32 corners, five Re."""
    d0, res = cfg.duty, []
    axes = dict(Sc=(0.7, 0.9), eps_b=(0.37, 0.43), eps_f=(0.93, 0.95), foam_friction=(0.8, 1.35), foam_sh=(0.9, 1.3))
    names = list(axes)
    for k in range(2**len(names)):
        ch = {n: axes[n][(k >> i) & 1] for i, n in enumerate(names)}
        t = table(Duty(**{**d0.__dict__, **ch}), [v for v in VARIANTS if v[0] in ("T2",) + STANDARD])
        for s in STANDARD:
            res += [(r["volume"] / b["volume"], r["volume"], b["volume"], s, Re, ch)
                    for r, b, Re in zip(t[s], t["T2"], RES)]
    low = [r for r in res if r[3] == "WF_disp" and r[4] == RES[0]]
    rest = [r for r in res if not (r[3] == "WF_disp" and r[4] == RES[0])]
    return {"corner_n": 2**len(names), "corner_rest_min": min(r[0] for r in rest), "corner_rest_max": max(r[0] for r in rest),
           "corner_low_min": min(r[0] for r in low), "corner_low_max": max(r[0] for r in low),
           "corner_V_min": min(r[1] for r in res)}


def study_flip(cfg, data):
    """Foam void fraction at which the WF share at foam Re 10 reaches 0.75, and the effect of the conversion."""
    d0, out = cfg.duty, {}

    def share_low(eps_f):
        d = Duty(**{**d0.__dict__, "eps_f": eps_f})
        t = table(d, [v for v in VARIANTS if v[0] in ("T2", "WF_disp")], RES[:1])
        return t["WF_disp"][0]["volume"] / t["T2"][0]["volume"]

    out["flip_eps_f"] = one_root(lambda e: share_low(e) - 0.75, 0.88, 0.96, 12, log=False)
    for eta in (0.90, 0.999):
        v = [r["volume"] for r in table(Duty(**{**d0.__dict__, "eta": eta}), VARIANTS[-1:])["WF_disp"]]
        out[f"V_WF_eta{eta:g}_10"], out[f"V_WF_eta{eta:g}_76"] = v[0], v[-1]
    for tag, factor in (("low", 0.7), ("high", 1.35)):       # friction on either side of Eq. 16, foam Re 10
        d = Duty(**{**d0.__dict__, "foam_friction": factor * d0.foam_friction})
        out[f"V_WF_10_ff_{tag}"] = table(d, VARIANTS[-1:], RES[:1])["WF_disp"][0]["volume"]
    return out


def study_routes(cfg, data):
    """pymrm against the closed form: gap of the extrapolated outlet and two kinds of order."""
    beds = [compare(Re, "WF", True, cfg.duty) for Re in RES] if cfg.duty.E0 is not None else []
    cases = [(units_at_pe(eta, Pe), Pe) for eta, Pe in PE_CASES] + [(b["N"], b["Pe"]) for b in beds]
    rows = []
    for N, Pe in cases:
        ex, v = slip_closed(N, Pe), [slip_pymrm(N, Pe, n, cfg.inlet, cfg.compensate) for n in (200, 400, 800)]
        e = np.abs(np.array(v) - ex)
        rows.append((N, Pe, ex, 2 * v[2] - v[1] - ex, np.log2(e[0] / e[1]), np.log2(e[1] / e[2]),
                     np.log2(abs((v[0] - v[1]) / (v[1] - v[2])))))
    gap = max(abs(r[3]) for r in rows)
    V = {n: max(abs(compare(b_re, "WF", True, cfg.duty, lambda N, Pe: slip_richardson(N, Pe, n, cfg.inlet), 6)["volume"]
                    / b["volume"] - 1) for b_re, b in zip(RES, beds)) for n in (400, 800)} if beds else {400: np.nan, 800: np.nan}
    return {"routes": rows, "c5_gap": gap, "c5_rel_gap": max(abs(r[3] / r[2]) for r in rows),
            "c6_order_min": min(min(r[4:6]) for r in rows), "c6_order_max": max(max(r[4:6]) for r in rows),
            "c6_self_min": min(r[6] for r in rows), "c6_self_max": max(r[6] for r in rows), "V_gap_factor": V[400] / V[800]}


def study_data(cfg, data):
    """The bed lines against the gas-phase points of Wakao and Funazkri's Fig. 2 (Sc 0.6)."""
    Re, Sh = data["beds"][0], data["beds"][1] * cfg.data_factor
    first = "T2area" if cfg.duty.t2_on_area else "T2"
    out, score = {}, {}
    for t, line in (("T2", first), ("T2area", "T2area"), ("FB", "FB"), ("BSL", "BSL"), ("WF", "WF")):
        q = np.log(Sh / sh_bed(Re, 0.6, line))
        score[t] = (float(np.exp(q.mean())), float(np.sqrt((q**2).mean())), int((q > 0).sum()), float(q.std()))
        out[f"mean_{t}"], out[f"rms_{t}"] = score[t][:2]
    q = Sh / sh_bed(Re, 0.6, first)
    out.update(score=score, n_points=len(Re), n3_ratios=q, n3_above=int((q > 1).sum()), n3_mean=score["T2"][0],
               n3_least=float(q.min()), above_T2area=score["T2area"][2], rms_T2_scaled=score["T2"][3])
    hi = Re >= 50
    gm = lambda v: float(np.exp(np.log(v).mean()))      # noqa: E731
    back, by_line = [], {k: [] for k in ("FB", "BSL", "T2area", "low")}
    for L in cfg.data_depths:
        z0 = Sh * plug_flow_factor(Re, Sh, 0.6, L, E0=20.0)
        z = z0 / sh_bed(Re, 0.6, first)
        back.append((L, gm(z[hi]), int((z[hi] > 1).sum()), int((z > 1).sum())))
        for k in ("FB", "BSL", "T2area"):
            by_line[k].append(gm((z0 / sh_bed(Re, 0.6, k))[hi]))
        by_line["low"].append(gm(z[~hi]))
    for k, v in by_line.items():
        out[f"back_{k}_min"], out[f"back_{k}_max"] = min(v), max(v)
    out["back_low_n"] = int((~hi).sum())
    out.update(back=back, back_n=int(hi.sum()), back_mean_min=min(b[1] for b in back), back_mean_max=max(b[1] for b in back),
               back_above_min=min(b[2] for b in back), back_above_max=max(b[2] for b in back),
               back_all_min=min(b[3] for b in back), back_all_max=max(b[3] for b in back))
    out["one_sphere_Re"] = one_root(lambda R: float(sh_bed(R, cfg.sphere_sc, first)) / sh_sphere(R, cfg.sphere_sc) - 1,
                                    10.0, 1000.0, 64) if first == "T2" else np.nan
    m = 6 * (1 - 0.37) if not cfg.duty.t2_on_area else 1.0
    out.update(conv_low=0.91 * m**0.51, conv_high=0.61 * m**0.41, conv_switch=50 * m)
    dev = (100 * (out["conv_low"] / 1.66 - 1), 100 * (out["conv_high"] / 0.983 - 1))      # against Froment et al.
    out.update(conv_dev_lo=min(dev), conv_dev_hi=max(dev), conv_dev_switch=100 * abs(out["conv_switch"] / 190 - 1))
    return out


def study_index(cfg, data):
    """Eq. 19: foam over bed at equal Re and at equal velocity and area, and the drawn bed of Fig. 14."""
    d, k = cfg.duty, 6 * (1 - cfg.duty.eps_b) / (4 * (1 - cfg.duty.eps_f))
    Re, out = np.geomspace(10, 76, 201), {}
    Ru = np.geomspace(10, 1000 / 18, 201)                 # bed Re up to 1000, the end of Table 2's range
    f = lambda R, l, s: index_foam(R, d) / index_bed(s * R, l, d)      # noqa: E731
    for line in ("T2", "FB", "BSL", "WF"):
        for tag, R, s in (("sameRe", Re, 1.0), ("sameu", Ru, k)):
            v = f(R, line, s)
            out[f"idx_{tag}_{line}_min"], out[f"idx_{tag}_{line}_max"] = v.min(), v.max()
    out["c16_min"] = min(v for n, v in out.items() if n.endswith("_min"))
    out["c16_three"] = min(v for n, v in out.items() if n.endswith("_min") and "_WF_" not in n and n.startswith("idx_"))
    r = data["fig14"][1] / index_bed(data["fig14"][0], cfg.fig14_line, d)
    out.update(c15_spread=r.max() / r.min(), c15_lo=r.min(), c15_hi=r.max(), c15_n=len(r))
    return out


def _property_temperature(cfg, dS, Q, target):
    """Gas temperature (K) at which Eq. 10, with ``u`` from ``Q``, gives ``km SV = target``."""
    return one_root(lambda T: km_sv(Q * 1e-5, T, dS * 1e-3, target[1], cfg.d_factor) / target[0] - 1, 200.0, 1400.0, 24)


def study_fig10(cfg, data):
    """The lines drawn as Eq. 10 in Fig. 10 against the points of Fig. 8, foams D and E."""
    ratio, Ts, band = [], [], []
    for s in ("E", "D"):
        _, _, dS, SV = data["table1"][s]
        (Q, line), (q8, km) = data["fig10"][s], data["fig8"][s]
        ok = q8 >= 0.985 * Q.min()                          # the drawn lines start near 9 on the abscissa
        drawn = np.exp(np.interp(np.log(q8[ok]), np.log(Q), np.log(line)))
        if cfg.line_T is not None:
            drawn = km_sv(q8[ok] * 1e-5, cfg.line_T, dS * 1e-3, SV, cfg.d_factor)
        ratio += [(s, a, b) for a, b in zip(q8[ok], drawn / (km[ok] * SV))]
        Ts += [_property_temperature(cfg, dS, a, (b, SV)) for a, b in zip(Q, line)]
        band += [_property_temperature(cfg, dS, a, (b * SV, SV)) for a, b in zip(q8, km)]
    v = np.array([r[2] for r in ratio])
    out = dict(fig10=ratio, n5_min=v.min(), n5_max=v.max(), n5_n=len(v), line_T_min=min(Ts), line_T_max=max(Ts),
               point_T_min=min(band), point_T_max=max(band))
    # foam E: transfer units of Eq. 10 with one temperature (350 C) throughout, against Fig. 8
    _, _, dS, SV = data["table1"]["E"]
    bed = np.pi / 4 * 9e-3**2 * cfg.depth
    for flow, k in ((3000, 0), (6000, 3)):                  # the eight points of a foam are 3000, 4000, .. cm3/min
        T = 623.15
        Q = density(273.0) / density(T) * flow * 1e-6 / 60
        out[f"N_eq10_{flow}"] = km_sv(Q, T, dS * 1e-3, SV, cfg.d_factor) * bed / Q
        out[f"N_fig8_{flow}"] = data["fig8"]["E"][1][k] * SV * bed / (data["fig8"]["E"][0][k] * 1e-5)
        out[f"conv_fig8_{flow}"] = 100 * (1 - np.exp(-out[f"N_fig8_{flow}"]))
    return out


def study_foam(cfg, data):
    """Range of the foam data, the two plateaus of Fig. 7 and the heat of combustion."""
    k = 4.7 / 0.82 if cfg.re_on_pore else 1.0
    out = {"c13_cold": re_largest(0.82e-3, 273.15) * k, "c13_300C": re_largest(0.82e-3, 573.15) * k,
           "c13_fig9": data["fig9"][0].max() * (4.3 / 0.66 if cfg.re_on_pore else 1.0),
           "adiabatic_K": 0.03 * cfg.dH / 30.5}
    for Q, m in data["fig7"].items():
        out[f"fig7_{Q}"] = m + cfg.fig7_shift
        out[f"N_fig7_{Q}"] = -np.log(1 - out[f"fig7_{Q}"] / 100)
    out["b_fig7"] = 1 + np.log2(out["N_fig7_6000"] / out["N_fig7_3000"])      # N ~ u^(b - 1), u doubled
    return out


STUDIES = {"geometry": study_geometry, "volume": study_volume, "foams": study_foams, "spheres": study_spheres, "pairing": study_pairing, "corners": study_corners, "flip": study_flip,
           "routes": study_routes, "data": study_data, "index": study_index, "fig10": study_fig10,
           "foam": study_foam}


def run(cfg, only, data):
    """Results of the named studies under one configuration."""
    out = {}
    for name in only:
        out.update(STUDIES[name](cfg, data))
    return out


def load_page_data(load, page, bed_page="A3.4-wakao-funazkri"):
    """The page's data sets as arrays; ``load`` is ``gallery_utils.load_data``."""
    t1 = load("giani-2005-table1.csv", page=page)
    f8, f9 = load("giani-2005-fig8-km.csv", page=page), load("giani-2005-fig9-sh-re.csv", page=page)
    f10, f14 = load("giani-2005-fig10-lines.csv", page=page), load("giani-2005-fig14-index.csv", page=page)
    f7 = load("giani-2005-fig7-plateaus.csv", page=page)
    b = load("wakao-funazkri-1978-fig2.csv", page=bed_page).drop_duplicates("marker_id")
    q, k = "Q_inlet_1e-5_m3_s", "km_SV_1_s"
    s = f14[f14.support == "spheres_eps0.4"]
    check = load("check_values.csv", page=page).set_index("name")["value"]
    return {
        "check_V_WF": [float(check[f"V_bed_over_foam_WF_disp_{Re:g}"]) for Re in RES],
        "table1": {r.sample_: (r.a_mm, r.eps_pct / 100, r.dS_mm, r.SV_m2_m3)
                   for r in t1.rename(columns={"sample": "sample_"}).itertuples()},
        "fig8": {n: (g[q].to_numpy(), g.km_m_s.to_numpy()) for n, g in f8.groupby("sample")},
        "fig8_n": len(f8), "fig9": (f9.Re.to_numpy(), f9.Sh_over_Sc13.to_numpy()),
        "fig10": {n: (g[q].to_numpy(), g[k].to_numpy()) for n, g in f10.groupby("sample")},
        "fig14": (s.Re.to_numpy(), s["index"].to_numpy()),
        "fig7": {n: g.conversion_pct.mean() for n, g in f7.groupby("flow_cm3_min_STP")},
        "beds": (b.Re.to_numpy(), b.Sh.to_numpy()), "beds_low_fit": int((~b.recentred.astype(bool)).sum()),
    }
