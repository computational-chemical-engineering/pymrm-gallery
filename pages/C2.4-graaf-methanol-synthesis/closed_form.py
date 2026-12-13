"""Second routes of page C2.4: each recomputes a result of ``model.py`` another way.

Contents
--------
half_units
    Distance of a value from a printed entry in half-units of the entry's last digit.
rates_factored
    Eqs 43-45 written as ``k K f^a (1 - Q/K)/D``, against the printed form.
kp_power_form
    ``10**b * (10**(1/T))**a``, against ``10**(a/T + b)``.
equilibrium_route1
    Equilibrium of a feed with the shift condition solved in closed form (a quadratic in its extent for a given
    methanol extent) and one root search in the methanol extent (``find_roots``).
dratio_dlnphi, peak_by_derivative
    d(Q2/Kp2)/d ln(phi_v/W) of a spinning basket by implicit differentiation (complex step), and the Fig. 3 maximum
    as its root.
matched_point_newton
    A Table 6 matched point as one Newton solve in the extents and ln(phi_v/W) together.
shomate_entropy, rrho_entropy, RRHO
    Gas entropy from Shomate coefficients and from the rigid-rotor harmonic-oscillator model.
"""

from __future__ import annotations

import numpy as np

from pymrm.checks import find_roots

import model as M

# CODATA 2018 constants for the entropy routes (they combine R with h and k_B); c in cm/s
R_SI, H_PL, C_CM, K_B, N_A = 8.314462618, 6.62607015e-34, 2.99792458e10, 1.380649e-23, 6.02214076e23
P_ATM = 101325.0
# Page choice (A7): rotational constant B (cm^-1), symmetry number, vibrational wavenumbers (cm^-1), molar mass
# (g/mol); experimental values listed by NIST CCCBDB (not on disk).
RRHO = {"CO": dict(M=28.0101, B=1.93128, sigma=1, nus=(2143.27,)),
        "CO2": dict(M=44.0095, B=0.39021, sigma=2, nus=(667.4, 667.4, 1333.0, 2349.1))}


def half_units(printed, value):
    """``|value - printed| / (half a unit of the printed entry's last digit)``; ``printed`` is a string."""
    s = printed.strip().lower()
    mant, _, ex = s.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    unit = 10.0 ** (-dec + (int(ex) if ex else 0))
    return abs(value - float(s)) / (0.5 * unit)


def rates_factored(kin, f, T):
    """Eqs 43-45 as ``k K f^a (1 - Q_j/Kp_j)/D``: the same rates through the approach to equilibrium."""
    c = kin.constants(T)
    q = kin.approach(f, T)
    f_co, f_co2, f_h2, _, f_w = np.moveaxis(np.asarray(f), -1, 0)
    den = (1.0 + c["K_CO"] * f_co + c["K_CO2"] * f_co2) * (np.sqrt(f_h2) + c["K_H2O_sqrtK_H2"] * f_w)
    fwd = np.stack([c["k_A3"] * c["K_CO"] * f_co * f_h2 ** 1.5, c["k_B2"] * c["K_CO2"] * f_co2 * f_h2,
                    c["k_C3"] * c["K_CO2"] * f_co2 * f_h2 ** 1.5], axis=-1)
    return kin.activity * fwd * (1.0 - q) / den[..., None]


def kp_power_form(T, ab):
    """``10**b * (10**(1/T))**a`` for ``ab = (a, b)``: the log10 correlation evaluated another way."""
    a, b = ab
    return 10.0 ** b * (10.0 ** (1.0 / T)) ** a


def equilibrium_route1(y_in, T, p_bar, kin):
    """Equilibrium of reactions A and B for a feed (ideal gas): closed-form shift, root search in x_A.

    For a methanol extent ``x_A`` the shift condition is a quadratic in the shift extent ``x_B``
    (stable root formula); ``ln(Q1/Kp1) = 0`` is then one root in ``x_A`` (``find_roots``, exactly one).

    Returns ``(y, x_A, x_B)``.
    """
    kp1, kp2, _ = kin.equilibrium(T)
    a, b, c = y_in[0], y_in[1], y_in[2]

    def xb(xa):
        cp = c - 2.0 * xa
        qa, qb, qc = 1.0 - kp2, (a - xa) + kp2 * (b + cp), -kp2 * b * cp
        q = -0.5 * (qb + np.copysign(np.sqrt(qb * qb - 4.0 * qa * qc), qb))
        ok = [x for x in (q / qa, qc / q) if -1e-15 <= x <= min(b, cp)]
        if len(ok) != 1:
            raise ValueError("no unique admissible shift extent")
        return ok[0]

    def moles(xa):
        x = xb(xa)
        return np.array([a - xa + x, b - x, c - 2.0 * xa - x, xa, x]), x

    def g(xa):
        n, _ = moles(xa)
        nt = 1.0 - 2.0 * xa
        return np.log(n[3] * nt * nt / (n[0] * n[2] ** 2 * p_bar ** 2)) - np.log(kp1)

    def feasible(xa):
        try:
            n, _ = moles(xa)
        except ValueError:
            return False
        return bool(np.all(n[:3] > 0))

    lo, hi = 1e-12, a + b + 1e-9                     # carbon bounds the methanol extent
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    out = find_roots(g, 1e-12, lo, n_scan=64, xtol=1e-17)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"equilibrium route 1: {out['message']}")
    xa = out["roots"][0]
    n, x = moles(xa)
    return n / (1.0 - 2.0 * xa), xa, x


def _cjac(fun, x, h=1e-30):
    x = np.asarray(x, float)
    cols = [np.imag(fun(x + 1j * h * e)) / h for e in np.eye(x.size)]
    return np.array(cols).T


def dratio_dlnphi(sb, phi):
    """d(Q2/Kp2)/d ln(phi_v/W) of the basket ``sb`` at ``phi`` by implicit differentiation (complex step)."""
    u = sb.solve(phi)
    jac = _cjac(lambda uu: sb.residual(uu, phi), u)
    h = 1e-30
    dres = np.imag(sb.residual(u.astype(complex), phi * np.exp(1j * h))) / h
    du = np.linalg.solve(jac, -dres)

    def q2(uu):
        y = sb.outlet(uu * sb.z_scale)
        return y[0] * y[4] / (y[1] * y[2])

    grad = np.array([np.imag(q2(u + 1j * h * e)) / h for e in np.eye(3)])
    return float(grad @ du) / sb.kin.equilibrium(sb.T)[1]


def peak_by_derivative(sb, bracket):
    """The maximum of Q2/Kp2 as the root of its derivative in ln(phi) inside ``bracket`` (exactly one root)."""
    out = find_roots(lambda x: dratio_dlnphi(sb, float(np.exp(x))), float(np.log(bracket[0])),
                     float(np.log(bracket[1])), n_scan=8, xtol=1e-14)
    if len(out["roots"]) != 1:
        raise RuntimeError(f"peak by derivative: {out['message']}")
    phi = float(np.exp(out["roots"][0]))
    return phi, sb.ratio(phi)


def matched_point_newton(sb, q2_target, phi_guess):
    """phi_v/W where the outlet Q2 equals ``q2_target``: Newton in (scaled extents, ln phi) from ``phi_guess``."""
    def fun(v):
        u, lnphi = v[:3], v[3]
        y = sb.outlet(u * sb.z_scale)
        return np.append(sb.residual(u, np.exp(lnphi)), y[0] * y[4] / (y[1] * y[2]) / q2_target - 1.0)

    u0 = sb.solve(phi_guess * 1.05)
    v, _ = M._checked_newton(fun, np.append(u0, np.log(phi_guess * 1.05)), "matched point (4 x 4)", 1e-13,
                             stagnation=True)
    return float(np.exp(v[3]))


def shomate_entropy(row, T, p_pa=P_ATM):
    """Gas entropy (J/(mol K)) at ``T`` from a Shomate row (strings A..G, standard state 1 bar), at ``p_pa``."""
    A, B, C, D, E, _, G = (float(row[k]) for k in "ABCDEFG")
    t = T / 1000.0
    s_bar = A * np.log(t) + B * t + C * t * t / 2 + D * t ** 3 / 3 - E / (2 * t * t) + G
    return s_bar - R_SI * np.log(p_pa / 1e5)


def rrho_entropy(M_gmol, B, sigma, nus, T, p_pa=P_ATM):
    """Ideal-gas entropy (J/(mol K)) of a linear molecule: translation, rigid rotor, harmonic vibrations."""
    m = M_gmol * 1e-3 / N_A
    lam = (2 * np.pi * m * K_B * T / H_PL ** 2) ** 1.5 * K_B * T / p_pa
    s = R_SI * (np.log(lam) + 2.5) + R_SI * (np.log(K_B * T / (sigma * H_PL * C_CM * B)) + 1.0)
    for nu in nus:
        x = H_PL * C_CM * nu / (K_B * T)
        s += R_SI * (x / np.expm1(x) - np.log(-np.expm1(-x)))
    return s
