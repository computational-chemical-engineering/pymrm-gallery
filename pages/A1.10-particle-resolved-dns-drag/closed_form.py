"""Closed forms for page A1.10: the printed drag laws, their conversions and the closed-form limits of the bed balance.

numpy only; no pymrm, no data loading, no plotting. Normalisation (Beetstra et al. 2007, eq. 1; Tang et al. 2015, p. 690):
``F = F_d / (3 pi mu d U)`` with ``F_d = (1 - phi) F_(g->s)`` the drag force, ``U`` the superficial velocity and
``Re = rho_g U d / mu`` (eq. 2). The drag laws are vectorised in ``phi`` and ``Re`` (Re > 0); ``n_rz`` takes one ``Re_t`` at a time. The keyword arguments with a default
are the printed constants; a break row of the page changes one of them and calls the same function.
"""
from __future__ import annotations

import numpy as np

__all__ = ["f_stokes", "f_koch_sangani", "alpha16", "f17", "f17_phi0_printed", "alpha_inf", "alpha7", "df8", "f_ergun", "f_sn", "f_white", "f_tl", "f_dallavalle",
           "f_wenyu", "f21_tang", "f43_tenneti", "n_rz", "re_stokes_closed", "re_inertial_closed", "n0_stokes",
           "n_inf", "wy_index", "hkl_from_hill", "RZ_CONSTS"]


def f_stokes(phi, c=10.0):
    """Eq. 6 as printed in eqs. 17 and 21: ``10 phi/(1 - phi)^2 + (1 - phi)^2 (1 + 1.5 sqrt(phi))``.

    Parameters
    ----------
    phi : float or array
        Solids volume fraction.
    c : float
        The 10 (= 180/18) of the first term.
    """
    return c * phi / (1 - phi) ** 2 + (1 - phi) ** 2 * (1 + 1.5 * np.sqrt(phi))


def f_koch_sangani(phi, c1=17.14, d1=0.681):
    """Koch and Sangani (1999) eq. 26, Stokes-flow drag of a fixed random array for ``phi < 0.4``, times ``1 - phi`` (this normalisation).

    Parameters
    ----------
    phi : float or array
        Solids volume fraction.
    c1, d1 : float
        The 17.14 of the numerator and the 0.681 of the denominator, as printed.
    """
    num = 1 + 3 * np.sqrt(phi / 2) + 135 / 64 * phi * np.log(phi) + c1 * phi
    return (1 - phi) * num / (1 + d1 * phi - 8.48 * phi ** 2 + 8.16 * phi ** 3)


def alpha16(phi, Re, a0=0.413, term3=3.0):
    """Beetstra eq. 16, the form-drag coefficient ``alpha(phi, Re)``; ``F = F(phi, 0) + alpha Re`` (eq. 3).

    Parameters
    ----------
    phi, Re : float or array
        Solids volume fraction and particle Reynolds number (superficial basis).
    a0 : float
        The 0.413 prefactor.
    term3 : float
        The 3 in ``3 phi (1 - phi)``.
    """
    return a0 / (24 * (1 - phi) ** 2) * ((1 / (1 - phi) + term3 * phi * (1 - phi) + 8.4 * Re ** -0.343)
                                         / (1 + 10 ** (3 * phi) * Re ** (-(1 + 4 * phi) / 2)))


def f17(phi, Re, a0=0.413, term3=3.0, stokes_c=10.0):
    """Beetstra eq. 17 (printed again as eq. 21 on p. 499): eq. 6 plus ``alpha16 Re``."""
    return f_stokes(phi, stokes_c) + alpha16(phi, Re, a0, term3) * Re


def f17_phi0_printed(Re, exact=True):
    """The phi = 0 limit as printed on p. 498, with the coefficient 0.413 * 8.4 / 24 (exact) or its printed rounding 0.145."""
    c = 0.413 * 8.4 / 24 if exact else 0.145
    return 1 + (c * Re ** 0.657 + 0.413 / 24 * Re) / (1 + Re ** -0.5)


def alpha_inf(phi, a0=0.413):
    """Limit of eq. 16 as Re goes to infinity (derived by the page): ``a0/24 (1 + 3 phi (1 - phi)^2)/(1 - phi)^3``."""
    return a0 / 24 * (1 + 3 * phi * (1 - phi) ** 2) / (1 - phi) ** 3


def df8(phi):
    """Beetstra eq. 8: ``(6 phi - 10 phi^2)/(1 - phi)^2``."""
    return (6 * phi - 10 * phi ** 2) / (1 - phi) ** 2


def alpha7(phi, Re=None, with_df=True):
    """Beetstra eq. 7 (Hill, Koch and Ladd in this normalisation); the ``dF/Re`` term only when ``Re`` is given."""
    a = 0.03365 * (1 - phi) + 0.106 * phi * (1 - phi) + 0.0116 / (1 - phi) ** 4
    if Re is None or not with_df:
        return a
    return a + df8(phi) / Re


def hkl_from_hill(phi, converted=True):
    """Hill, Koch and Ladd eq. (7), ``F3 = 0.0673 + 0.212 c + 0.0232/(1 - c)^5``, as the ``alpha`` of Beetstra's normalisation.

    The conversion (derived by the page from Hill et al. eqs. 3 and 4) is ``alpha_B = (1 - phi) F3 / 2`` (``F_B = (1 - phi) F_H``,
    ``Re_B = 2 Re_H``). With ``converted=False`` the F3 is used as it stands.
    """
    f3 = 0.0673 + 0.212 * phi + 0.0232 / (1 - phi) ** 5
    return (1 - phi) * f3 / 2 if converted else f3


def f_ergun(phi, Re, a=150.0, b=1.75):
    """Ergun in Beetstra's eqs. 3 and 5: ``(a phi + b Re)/(18 (1 - phi)^2)``."""
    return (a * phi + b * Re) / (18 * (1 - phi) ** 2)


def f_sn(Re):
    """Table 1, Schiller and Nauman, both printed branches: ``1 + 0.15 Re^0.687`` below 1000, ``(0.44/24) Re`` above."""
    Re = np.asarray(Re, dtype=float)
    return np.where(Re < 1e3, 1 + 0.15 * np.abs(Re) ** 0.687, 0.44 / 24 * Re)


def f_white(Re):
    """Table 1, White: ``1 + 0.25 Re^0.5/(1 + Re^-0.5) + (0.4/24) Re``."""
    return 1 + 0.25 * Re ** 0.5 / (1 + Re ** -0.5) + 0.4 / 24 * Re


def f_tl(Re, c=16300.0):
    """Table 1, Turton and Levenspiel: ``1 + 0.173 Re^0.657 + (0.413/24) Re/(1 + c Re^-1.09)`` with ``c = 16300``."""
    return 1 + 0.173 * Re ** 0.657 + 0.413 / 24 * Re / (1 + c * Re ** -1.09)


def f_dallavalle(Re):
    """Table 1, Dallavalle: ``1 + 0.2624 Re^0.5 + (0.413/24) Re``."""
    return 1 + 0.2624 * Re ** 0.5 + 0.413 / 24 * Re


def f_wenyu(phi, Re, beta=3.7, sign=-1.0):
    """Eq. 4 with a constant ``beta`` and Schiller and Nauman for ``F(0, Re)`` (as Beetstra describes Wen and Yu, p. 492).

    ``F = F(0, Re) (1 - phi)^(sign beta)``; the sign ``-1`` is eq. 4.
    """
    return f_sn(Re) * (1 - phi) ** (sign * beta)


def f21_tang(phi, Re):
    """Tang et al. eq. 21, in the normalisation of Beetstra's eq. 1 (their ``F_d``)."""
    return f_stokes(phi) + (0.11 * phi * (1 + phi) - 0.00456 / (1 - phi) ** 4
                            + (0.169 * (1 - phi) + 0.0644 / (1 - phi) ** 4) * Re ** -0.343) * Re


def f43_tenneti(phi, Re, convert=True):
    """Tenneti, Garg and Subramaniam eq. 43 (total force), times ``1 - phi`` to Beetstra's normalisation when ``convert``."""
    ft = (f_sn(Re) / (1 - phi) ** 3 + 5.81 * phi / (1 - phi) ** 3 + 0.48 * phi ** (1 / 3) / (1 - phi) ** 4
          + phi ** 3 * Re * (0.95 + 0.61 * phi ** 3 / (1 - phi) ** 2))
    return (1 - phi) * ft if convert else ft


# The printed constants of Richardson and Zaki's eqs. 33 to 36 (reprint p. S94): index 4.65 below Re_t = 0.2 (eq. 33),
# 4.35 Re_t^-0.03 up to 1 (eq. 35), 4.45 Re_t^-0.1 up to 500 (eq. 36), 2.39 above (eq. 34).
RZ_CONSTS = dict(n_viscous=4.65, c_mid=4.35, e_mid=-0.03, c_high=4.45, e_high=-0.1, n_turb=2.39)


def n_rz(Re_t, reading="n", consts=RZ_CONSTS):
    """Richardson and Zaki index at d/D -> 0, eqs. 33 to 36 (reprint p. S94); ``reading="n+1"`` adds one unit of index.

    Parameters
    ----------
    Re_t : float
        Reynolds number of the single particle at its terminal velocity.
    reading : str
        ``"n"`` (the index of V_c/V_i = eps^n) or ``"n+1"`` (a deliberately wrong reading, used by a break row).
    consts : dict
        The six printed constants (``RZ_CONSTS``): 4.65 of eq. 33, 4.35 and -0.03 of eq. 35, 4.45 and -0.1 of eq. 36, 2.39 of eq. 34.
    """
    if Re_t < 0.2:
        n = consts["n_viscous"]
    elif Re_t < 1:
        n = consts["c_mid"] * Re_t ** consts["e_mid"]
    elif Re_t < 500:
        n = consts["c_high"] * Re_t ** consts["e_high"]
    else:
        n = consts["n_turb"]
    return n + (1.0 if reading == "n+1" else 0.0)


def re_stokes_closed(phi, A18, drop_voidage=False):
    """Viscous limit of the bed balance (derived): ``Re = (1 - phi) (Ar/18)/F(phi, 0)``; ``A18 = Ar/18``.

    ``drop_voidage=True`` omits the ``1 - phi``.
    """
    return (1.0 if drop_voidage else (1 - phi)) * A18 / f_stokes(phi)


def re_inertial_closed(phi, A18, a0=0.413):
    """Inertial limit of the bed balance with eq. 16 at Re -> infinity (derived): ``sqrt((1 - phi) (Ar/18)/alpha_inf)``."""
    return np.sqrt((1 - phi) * A18 / alpha_inf(phi, a0))


def n0_stokes(phi, c=10.0):
    """Richardson-Zaki index of the viscous limit (derived): ``1 - ln F(phi, 0)/ln(1 - phi)``."""
    return 1 - np.log(f_stokes(phi, c)) / np.log(1 - phi)


def n_inf(phi, term3=3.0):
    """Richardson-Zaki index of the inertial limit of eq. 17 (derived): ``2 - ln(1 + 3 phi (1 - phi)^2)/(2 ln(1 - phi))``."""
    return 2 - np.log(1 + term3 * phi * (1 - phi) ** 2) / (2 * np.log(1 - phi))


def wy_index(beta, s, sign=-1.0):
    """Index of ``F = c Re^s (1 - phi)^(sign beta)`` in the bed balance (derived): ``(1 + beta)/(1 + s)``.

    ``sign = -1`` is eq. 4; ``s = 0`` gives ``beta = n - 1`` and ``s = 1`` gives ``beta = 2 n - 1`` (Beetstra p. 492).
    """
    return (1 - sign * beta) / (1 + s)
