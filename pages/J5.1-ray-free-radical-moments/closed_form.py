"""Closed forms and symbolic checks for page J5.1 (numpy, scipy, fractions, sympy; no pymrm, no plotting, no data loading).

Ray's constant-condition averages (eqs 208-209) as a function of the chain-stopping probability and the combination
share, their exact-rational limit for long chains, the page's closed form of the same function (G7), the long-chain closed form of the accumulated polydispersity of a
batch without combination (G9) and the sympy re-derivations of eqs 192-194 and 203-207.

Defects enter through arguments: ``half`` is the factor on the combination term of eq 185 (Ray's eqs 198, 203 and 204
carry 1/2, eq 185 as printed has none), ``drop_f1`` leaves the term dF/ds out of eq 206, ``mu_w_printed`` is eq 200
as printed, ``power`` is the exponent of the monomer fraction in the closed form of G9.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
from scipy.special import expi

__all__ = ["dead_mun", "dead_muw", "pdi_inst", "growing_pdi", "pdi_g7", "lch_limit_and_slope", "two_level_pdi",
           "g9_pdi", "sympy_checks"]


def dead_mun(alpha, beta, half=0.5):
    """Number-average chain length of the dead polymer formed at one instant, eq 208 (n >= 2).

    Parameters
    ----------
    alpha : float or ndarray
        Probability of propagation, eq 190.
    beta : float or ndarray
        Combination share of the chain-stopping events, ``k_tc P / (k_fs S + k_f M_1 + (k_tc + k_td) P)``.
    half : float, optional
        Factor on the combination term (1/2 in eqs 198 and 204; 1 is eq 185 as printed).
    """
    A, B = 1 - beta, 2 * half * beta
    return (A * alpha * (2 - alpha) + B) / ((1 - alpha) * (A * alpha + B / 2))


def dead_muw(alpha, beta, half=0.5, drop_f1=False):
    """Weight-average chain length of the dead polymer formed at one instant, eq 209 (lambda2 / lambda1).

    ``drop_f1=True`` leaves out the term dF/ds of eq 206, which removes the leading 1.
    """
    A, B = 1 - beta, 2 * half * beta
    lead = 0 if drop_f1 else 1
    return lead + (2 * alpha * A + B * (2 * alpha + 1)) / ((1 - alpha) * (A * alpha * (2 - alpha) + B))


def pdi_inst(alpha, beta, half=0.5, drop_f1=False):
    """Polydispersity ``mu_w / mu_n`` of the dead polymer formed at one instant (eqs 208 and 209).

    Works on floats, arrays and ``fractions.Fraction`` alike.
    """
    return dead_muw(alpha, beta, half, drop_f1) / dead_mun(alpha, beta, half)


def growing_pdi(alpha, mu_w_printed=False):
    """Polydispersity of the growing polymer, eq 201; ``mu_w_printed=True`` uses eq 200 as printed (lambda1/lambda0)."""
    return 1.0 if mu_w_printed else 1.0 + alpha


def pdi_g7(eps, beta):
    """Closed form G7 of ``pdi_inst`` with ``eps = 1 - alpha`` (derived with sympy from eqs 208 and 209)."""
    N = (beta**2 * (1 - 2 * eps + eps**3 + 2 * eps**4)
         + beta * (-3 * eps + 10 * eps**2 - 3 * eps**3 - 4 * eps**4)
         + 2 * eps * (1 - eps) ** 2 * (3 + eps))
    return 2.0 - N / (2.0 * (1.0 - eps**2 * (1.0 - beta)) ** 2)


def lch_limit_and_slope(beta, half=0.5, drop_f1=False, h=Fraction(1, 10**6)):
    """Long-chain limit of ``pdi_inst`` and its slope in ``eps = 1 - alpha``, by exact rational arithmetic.

    The function is evaluated in ``fractions.Fraction`` at ``eps = h, 2h, 3h, 4h`` and the cubic through the four
    values is evaluated at ``eps = 0``, value and slope. No rounding enters the four values.

    Returns
    -------
    tuple of float
        ``(limit, slope)``.
    """
    beta, half, h = Fraction(beta), Fraction(half), Fraction(h)
    es = [k * h for k in (1, 2, 3, 4)]
    fs = [pdi_inst(1 - e, beta, half, drop_f1) for e in es]
    # Lagrange cubic through (es, fs): value and derivative at 0
    val, slope = Fraction(0), Fraction(0)
    for i, (ei, f) in enumerate(zip(es, fs)):
        den, w0, w1 = Fraction(1), Fraction(1), Fraction(0)
        for j, ej in enumerate(es):
            if j != i:
                den *= ei - ej
                w0 *= -ej
        for j in range(4):
            if j != i:
                term = Fraction(1)
                for k in range(4):
                    if k not in (i, j):
                        term *= -es[k]
                w1 += term
        val += f * w0 / den
        slope += f * w1 / den
    return float(val), float(slope)


def two_level_pdi(alpha1, alpha2):
    """Accumulated polydispersity of dead polymer made without combination (beta = 0) at two constant conditions.

    Each condition contributes half of the polymerised monomer units (lambda1 equal). The number-average chain
    length is the ratio of the summed moments, so the result is not an average of the two polydispersities.
    """
    out = []
    for a in (alpha1, alpha2):
        mun, muw = dead_mun(a, 0.0), dead_muw(a, 0.0)
        out.append((0.5 / mun, 0.5, 0.5 * muw))
    l0, l1, l2 = (sum(o[k] for o in out) for k in range(3))
    return (l2 / l1) / (l1 / l0)


def g9_pdi(kap, tau, power=2):
    """Long-chain closed form of the accumulated polydispersity of a batch without combination or transfer (G9).

    ``2 kap^2 (1 - exp(-tau)) I / X^2`` with ``I = int_0^tau m^power dtau'`` and ``m = exp(2 kap (exp(-tau/2) - 1))``;
    ``power = 2`` is the derived form, equal to ``2 <nu> <1/nu> `` over the monomer converted, ``X = 1 - m(tau)``.
    """
    c = 2.0 * kap * power
    p = np.exp(-0.5 * tau)
    integral = 2.0 * np.exp(-c) * (expi(c) - expi(c * p))
    X = 1.0 - np.exp(2.0 * kap * (p - 1.0))
    return 2.0 * kap**2 * (1.0 - np.exp(-tau)) * integral / X**2


def sympy_checks(half=0.5):
    """Re-derive eqs 192-194 and 203-207 symbolically; return how many residuals do not simplify to zero.

    Parameters
    ----------
    half : float, optional
        Factor on the combination term of the dead-polymer balance (1/2 as in eqs 198, 203 and 204; 1 is eq 185 as
        printed). The residuals are taken against the printed eqs 204, 205 and 207.

    Returns
    -------
    dict
        ``nonzero`` and ``total`` residual counts, ``seconds`` and the list ``names`` of residual labels.
    """
    import sympy as sp

    t0 = time.perf_counter()
    P, al, s, kp, M1, kt, kd, A, kc = sp.symbols("P alpha s k_p M_1 k_t k_d A k_c", positive=True)
    n = sp.symbols("n", integer=True, positive=True)
    kfs_f, kc_P = sp.symbols("kf kcP", positive=True)   # k_fs S + k_f M_1, and the combination term k_tc P
    kt_ = sp.symbols("kt_total", positive=True)           # k_tc + k_td
    names, res = [], []

    def add(name, expr):
        names.append(name)
        res.append(sp.simplify(sp.together(expr)))

    # eqs 181-183 under the QSSA (eq 186): P_n = alpha P_(n-1) from eq 182, P_1 = (1 - alpha) P from eq 181
    den = kp * M1 + kfs_f + kt_ * P
    alpha_expr = kp * M1 / den
    Pn1, Pn = sp.symbols("Pn1 Pn", positive=True)
    add("eq 182 at QSSA gives eq 189", (kp * M1 * (Pn1 - Pn) - kfs_f * Pn - kt_ * P * Pn).subs(Pn, alpha_expr * Pn1))
    P1 = (1 - alpha_expr) * P
    add("eq 181 at QSSA gives eq 188", kt_ * P**2 - kp * P1 * M1 + kfs_f * (P - P1) - kt_ * P * P1)
    # eq 193 solves eq 192, and its series is eq 194
    G = (1 - al) * P * s / (1 - al * s)
    add("eq 193 solves eq 192", G - (s * (1 - al) * P + al * s * G))
    ser = sp.series(G, s, 0, 7).removeO()
    for k in range(1, 7):
        add(f"eq 193 coefficient of s^{k} is eq 194", ser.coeff(s, k) - (1 - al) * P * al ** (k - 1))
    # eqs 203-207 with eq 193; A = k_fs S + k_f M_1 + k_td P, B = k_tc P, combination coefficient half * k_tc
    Fd = A * (G - s * (1 - al) * P) + sp.Rational(half) * kc * G**2
    B = kc * P
    d0 = Fd.subs(s, 1)
    d1 = sp.diff(Fd, s).subs(s, 1)
    d2s = sp.diff(Fd, s, 2).subs(s, 1)
    add("eq 204", d0 - (A * al * P + sp.Rational(1, 2) * B * P))
    add("eq 205", d1 - P / (1 - al) * (A * al * (2 - al) + B))
    add("eq 207", d2s - P / (1 - al) ** 2 * (2 * al * A + B * (2 * al + 1)))
    # the page's closed form G7 against eqs 208 and 209
    eps, be = sp.symbols("eps beta", positive=True)
    a_ = 1 - eps
    Aa, Bb = 1 - be, be
    mun = (Aa * a_ * (2 - a_) + Bb) / ((1 - a_) * (Aa * a_ + Bb / 2))
    muw = 1 + (2 * a_ * Aa + Bb * (2 * a_ + 1)) / ((1 - a_) * (Aa * a_ * (2 - a_) + Bb))
    Nn = (be**2 * (1 - 2 * eps + eps**3 + 2 * eps**4) + be * (-3 * eps + 10 * eps**2 - 3 * eps**3 - 4 * eps**4)
          + 2 * eps * (1 - eps) ** 2 * (3 + eps))
    g7 = 2 - Nn / (2 * (1 - eps**2 * (1 - be)) ** 2)
    add("G7 equals eqs 208 and 209", muw / mun - g7)
    # 2 - PDI = N / (2 (1 - eps^2 (1 - beta))^2): N is a quadratic in beta with positive leading coefficient and a negative
    # discriminant for 0 < eps < 1, so N > 0 and PDI < 2 for every alpha in (0, 1) and every beta (not only on a grid)
    c2 = sp.Poly(Nn, be).coeff_monomial(be**2)
    c1 = sp.Poly(Nn, be).coeff_monomial(be)
    c0 = sp.Poly(Nn, be).coeff_monomial(1)
    disc = sp.expand(c1**2 - 4 * c2 * c0)
    add("discriminant of N in beta factorises", disc - eps * (eps - 24) * (eps - 1) ** 4)
    add("leading coefficient of N has no root in [0, 1]", sp.Poly(c2, eps).count_roots(0, 1) + (0 if c2.subs(eps, 0) > 0 else 1))
    add("discriminant of N has no root in (0, 1)", sp.Poly(eps - 24, eps).count_roots(0, 1))
    lim = sp.limit(sp.simplify(muw / mun), eps, 0)
    add("limit of eqs 208 and 209 for long chains", lim - (2 - be**2 / 2))
    nonzero = sum(1 for r in res if r != 0)
    return {"nonzero": nonzero, "total": len(res), "seconds": time.perf_counter() - t0, "names": names}
