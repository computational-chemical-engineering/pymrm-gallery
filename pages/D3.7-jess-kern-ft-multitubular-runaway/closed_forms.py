"""Closed forms and Post et al.'s Table 4 arithmetic for gallery page D3.7.

Everything here is numpy arithmetic; roots come from ``pymrm.checks.find_roots``. Units are SI:
mol, m, s, kg, J, K. Rates are per kg of catalyst and per mol of H2 (Jess and Kern
2009, eqs 13-15), concentrations in mol/m3 of gas.

Contents
--------
PAR
    Table 1 of Jess and Kern (2009) and the constants of their eqs 5, 6, 10-15.
u_wall, u_overall, h_wall, biot_wall, u_bi_corrected
    The wall in series (eqs 25-27) and the lumped 1-D coefficient.
k_ft, k_m, k_s, k_hw, K_hw
    Rate constants of eqs 5, 6, 13-15.
inlet
    Inlet concentrations (reading A3, or the local ideal-gas alternative).
one_root
    The single root of a function on a bracket, by ``find_roots``.
xco_isothermal_ft
    The isothermal FT-only limit (E17) by partial fractions.
D_app_jk, rho_p_implied, scale_post
    Jess and Kern's pellet diffusivity on gas-phase concentrations, per volume of pellet
    (E15), the pellet density their eqs 5, 8, 11 and 13 imply, and the rescaling of
    eqs 13-15 to another pellet diffusivity (E16).
eta_sphere, post_phi, post_dm, post_D, fit_D
    Post et al. (1989) eqs 8, 9 and Table 5, and a least-squares refit of D.
"""

import math

import numpy as np
from pymrm.checks import find_roots

TK = 273.15

# Jess and Kern (2009), Table 1 (p. 1169, "all values at 24 bar and 240 C"), the kinetics
# of eqs 13-15 (p. 1166), the heats of eqs 1-3 (p. 1164) and eqs 10-12 (pp. 1165-1166).
PAR = dict(
    u_s=0.55,            # m/s, superficial gas velocity
    rho_mol=563.0,       # mol/m3, total molar gas concentration (feed)
    p=24.0e5,            # Pa, total pressure
    L=12.0,              # m, tube length
    d_in=0.046,          # m, internal tube diameter d_R
    d_ex=0.056,          # m, external tube diameter
    rho_b=790.0,         # kg/m3, bulk density, Fe catalyst
    y_H2=0.666,          # inlet H2 fraction, rest CO
    lam_rad=6.3,         # W/(m K), effective radial conductivity
    c_p=30.0,            # J/(mol K), gas heat capacity
    a_int=900.0,         # W/(m2 K), bed to internal wall
    lam_wall=50.0,       # W/(m K), steel
    a_ex=1600.0,         # W/(m2 K), wall to boiling water
    R=8.314,             # J/(mol K), reading A5 (no value printed)
    dH=(152.0e3, 206.0e3, 41.0e3),   # J per mol of reaction, eqs 1-3 (magnitudes)
    nu_H2=(2.0, 3.0, 1.0),           # mol H2 per mol of reaction (FT, M consume; S forms)
    k0=(5.1, 27.3, 155.0),           # m3/(kg s), eqs 13-15
    E=(52000.0, 70000.0, 70000.0),   # J/mol, eqs 13-15
    K_w=1.6,                          # water inhibition of eq 13
    k0_hw=1.2e7, E_hw=109000.0,       # eq 5
    K0_hw=0.2, dE_hw=8800.0,          # eq 6, "8.800" read as 8800 J/mol (A2)
    D_mol=4.0e-8, eps_tau=0.3, H_c=20000.0,   # eqs 10-12: m2/s, -, Pa m3/mol
    Vp_A=0.5e-3,                      # m, particle volume over external surface (p. 1166, Fig. 1)
    D_post=1.2e-9,                    # m2/s, Post et al. Table 4 footnote; per volume of catalyst BED
)


def one_root(f, lo, hi, n_scan=16, xtol=1e-12):
    """The single root of ``f`` on ``[lo, hi]`` by ``find_roots``; raises unless exactly one."""
    out = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"expected one root on [{lo}, {hi}]: {out['message']}")
    return out["roots"][0]


def u_wall(par=PAR):
    """Wall plus boiling-side transmittance U_wall of eq 26 (W/(m2 K))."""
    d_wall = par.get("wall_frac", 0.5) * (par["d_ex"] - par["d_in"])   # reading A7: half
    return 1.0 / (d_wall / par["lam_wall"] + 1.0 / par["a_ex"])


def u_overall(par=PAR, bed_divisor=8.0, with_wall=True):
    """Overall transmittance of eq 27 (W/(m2 K)); ``bed_divisor`` is the 8 of d_R/(8 lambda).

    ``with_wall=False`` drops 1/U_wall from the sum.
    """
    return 1.0 / (par["d_in"] / (bed_divisor * par["lam_rad"]) + 1.0 / par["a_int"]
                  + (1.0 / u_wall(par) if with_wall else 0.0))


def h_wall(par=PAR, with_wall=True):
    """Bed-to-coolant coefficient of eqs 25 and 26 in series (W/(m2 K)).

    ``with_wall=False`` drops U_wall from the series (h = alpha_W,int).
    """
    return 1.0 / (1.0 / par["a_int"] + (1.0 / u_wall(par) if with_wall else 0.0))


def biot_wall(par=PAR):
    """Wall Biot number h_w R / lambda_rad."""
    return h_wall(par) * 0.5 * par["d_in"] / par["lam_rad"]


def u_bi_corrected(par=PAR, biot="inner"):
    """A Biot-corrected lumped coefficient, 1/U = 1/a_int + R/(3 lam) (Bi+3)/(Bi+4) + 1/U_wall.

    A lumped coefficient of the same kind as eq 27, with a bed resistance that depends on
    a Biot number. ``biot="inner"`` takes Bi = a_int R / lam (the inner wall coefficient
    alone); ``biot="wall"`` takes Bi = h_w R / lam (``biot_wall``), the Biot number of the
    coefficient through which the 2-D bed loses its heat. The page has not traced the
    formula to its first source.
    """
    R_t = 0.5 * par["d_in"]
    bi = biot_wall(par) if biot == "wall" else par["a_int"] * R_t / par["lam_rad"]
    return 1.0 / (1.0 / par["a_int"] + R_t / (3.0 * par["lam_rad"]) * (bi + 3.0) / (bi + 4.0)
                  + 1.0 / u_wall(par))


def _k(i, T, par):
    return par["k0"][i] * np.exp(-par["E"][i] / (par["R"] * T))


def k_ft(T, par=PAR):
    """Effective FT rate constant of eq 13 (m3/(kg s))."""
    return _k(0, T, par)


def k_m(T, par=PAR):
    """Effective methanation rate constant of eq 14 (m3/(kg s))."""
    return _k(1, T, par)


def k_s(T, par=PAR):
    """Effective shift rate constant of eq 15 (m3/(kg s))."""
    return _k(2, T, par)


def k_hw(T, par=PAR):
    """Intrinsic Hougen-Watson rate constant of eq 5 (m3/(kg s))."""
    return par["k0_hw"] * np.exp(-par["E_hw"] / (par["R"] * T))


def K_hw(T, par=PAR):
    """Water-inhibition coefficient of eq 6 (reading A2)."""
    return par["K0_hw"] * np.exp(par["dE_hw"] / (par["R"] * T))


def heat_per_h2(par=PAR, basis="per_H2"):
    """Heats of reaction (J) per mol of H2 converted by each rate (reading A1).

    ``basis="per_reaction"`` returns the heats of eqs 1-3 per mol of reaction, the
    literal reading of eq 22.
    """
    dH = np.asarray(par["dH"], dtype=float)
    return dH / np.asarray(par["nu_H2"]) if basis == "per_H2" else dH


def inlet(par=PAR, T_in=None, local=False):
    """Inlet concentrations (H2, CO) in mol/m3.

    Reading A3: the constant rho_mol of Table 1. ``local=True`` uses p/(R T_in).
    """
    rho = par["p"] / (par["R"] * T_in) if local else par["rho_mol"]
    return par["y_H2"] * rho, (1.0 - par["y_H2"]) * rho


def tau_L(par=PAR):
    """Modified residence time rho_b L / u_s (kg s/m3)."""
    return par["rho_b"] * par["L"] / par["u_s"]


def dT_ad_ft(par=PAR):
    """Adiabatic rise for complete H2 conversion by FT alone at constant rho_mol (K)."""
    return heat_per_h2(par)[0] * par["y_H2"] / par["c_p"]


def xco_isothermal_ft(T, par=PAR, length=None):
    """CO conversion of the isothermal FT-only tube (E17), by partial fractions.

    With xi the CO converted, k_FT tau_L/2 = -(1/2) ln(1 - 2 xi/b)
    + 1.6 [-A ln(1 - xi/a) - (B/2) ln(1 - 2 xi/b)], a = c_CO,in, b = c_H2,in,
    A = a/(b - 2a), B = b/(2a - b); evaluated with log1p and root-found by ``find_roots``.
    """
    b, a = inlet(par)
    A, B = a / (b - 2.0 * a), b / (2.0 * a - b)
    K = par["K_w"]
    tau = par["rho_b"] * (par["L"] if length is None else length) / par["u_s"]
    target = k_ft(T, par) * tau / 2.0

    def F(xi):
        l1, l2 = math.log1p(-xi / a), math.log1p(-2.0 * xi / b)
        return -0.5 * l2 + K * (-A * l1 - 0.5 * B * l2) - target
    return one_root(F, 0.0, 0.99 * a, xtol=1e-15) / a


def D_app_jk(T, par=PAR):
    """Jess and Kern's apparent pellet diffusivity, eps/tau D_mol R T / H (m2/s, E15).

    On gas-phase concentrations and per volume of pellet. Post et al.'s D is per volume
    of catalyst bed: multiply this value by rho_b/rho_p before comparing the two.
    """
    return par["eps_tau"] * par["D_mol"] * par["R"] * T / par["H_c"]


def rho_p_implied(T, par=PAR):
    """Pellet density (kg/m3) that eqs 5, 8, 11 and 13 of Jess and Kern imply at ``T`` (K).

    eta = k_ft/k_hw = tanh(phi)/phi gives phi, and eq 11 gives rho_p. The density is
    inferred; it is not a printed value.
    """
    eta = float(k_ft(T, par) / k_hw(T, par))
    phi = one_root(lambda x: math.tanh(x) - eta * x, 0.5, 50.0)
    return phi**2 * D_app_jk(T, par) / (par["Vp_A"]**2 * float(k_hw(T, par)))


def scale_post(T, par, D):
    """Factor on eqs 13-15 for a pellet with diffusivity ``D``, sqrt(D / D_app,JK(T)) (E16).

    ``D`` is required: per volume of pellet, on gas-phase concentrations. Post et al.'s
    printed value ``par["D_post"]`` is per volume of bed: divide it by rho_b/rho_p first.
    """
    return np.sqrt(D / D_app_jk(T, par))


def eta_sphere(phi):
    """Post eq 8: eta = (3/phi) (1/tanh(phi) - 1/phi), series below phi = 1e-3."""
    phi = np.asarray(phi, dtype=float)
    small = phi < 1e-3
    p = np.where(small, 1.0, phi)
    return np.where(small, 1.0 - phi**2 / 15.0, 3.0 / p * (1.0 / np.tanh(p) - 1.0 / p))


def post_phi(d_mm, k0_1e4, D=1.2e-9):
    """Post's Thiele modulus (R^2 k0/D)^(1/2) from Table 4 units (mm, 1e-4 m3/(m3 s))."""
    R = 0.5e-3 * np.asarray(d_mm, dtype=float)
    return R * np.sqrt(1e-4 * np.asarray(k0_1e4, dtype=float) / D)


def post_dm(T=500.0, X=1.0, M=300.0, mu_cp=0.6, V_o=14.3):
    """Wilke and Chang as printed in Post's Table 5 (m2/s; mu in cP, V_o in cm3/mol)."""
    return 7.4e-12 * T * (X * M) ** 0.5 / (mu_cp * V_o**0.6)


def post_D(tau, T=500.0, eps=0.40, H=5e-5, R=8.3144):
    """Post eq 9: D = D_m (eps/tau) R T H (m2/s, gas basis, per volume of catalyst bed); R as in Post's Notation."""
    return post_dm(T) * eps / tau * R * T * H


def fit_D(d_mm, k0_1e4, eta, D0=1.2e-9):
    """Least-squares D of ln(eta) = ln(eta_sphere(phi(D))) over the given rows.

    Returns ``(D, se_lnD)``: the fitted D (m2/s) and the residual-based standard
    error of ln D (Gauss-Newton, one parameter).
    """
    eta = np.asarray(eta, dtype=float)

    def res(lnD):
        return np.log(eta_sphere(post_phi(d_mm, k0_1e4, math.exp(lnD)))) - np.log(eta)

    def dres(lnD, h=1e-6):
        return (res(lnD + h) - res(lnD - h)) / (2 * h)
    # the normal equation sum(res * dres) = 0 is a root in ln D
    lnD = one_root(lambda x: float(res(x) @ dres(x)), math.log(D0) - 3, math.log(D0) + 3,
                   xtol=1e-13)
    r, J = res(lnD), dres(lnD)
    s2 = float(r @ r) / (len(r) - 1)
    return math.exp(lnD), math.sqrt(s2 / float(J @ J))
