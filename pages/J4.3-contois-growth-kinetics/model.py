"""Contois (1959): the chemostat tables, the A-ratio test and the eq. (11)/(12) marches.

Functions only: no plotting and no data loading. The page (index.py) loads the
transcribed tables with ``gallery_utils.load_data`` and passes them in.

Symbols follow the paper: R specific growth rate (1/h), Pe equilibrium population
density (optical-density units), Se equilibrium concentration of the limiting
nutrient (mM), S0 its feed concentration (mM), cS0 the population density at R = 0.
Eq. (7), the linearisation every fit uses, is ``1/R = 1/R_m + (A/R_m)(1/Se)``.
"""

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import f as f_dist, t as t_dist

from pymrm import NumJac, newton
from pymrm.checks import find_roots, observed_orders

HALF_UNIT = 0.005        # half a unit of the last printed digit of every table entry
PAIRS = {"pair2": ("2A", "2B"), "pair3": ("3A", "3B")}


# ----------------------------------------------------------------------------- tables
def numeric_tables(raw):
    """Numeric copy of the transcribed Tables 1-3.

    Parameters
    ----------
    raw : pandas.DataFrame
        The CSV read with ``dtype=str`` (printed digits kept).

    Returns
    -------
    pandas.DataFrame
        The same rows with float columns ``R``, ``Pe``, ``dP`` (cS0 - Pe), ``Se``
        (nan where the paper prints a dash), ``S0``, ``cS0`` (Pe of the culture's
        R = 0 row) and ``Se_eq2`` = S0 (cS0 - Pe)/cS0, eq. (2).
    """
    d = raw.copy()
    d["R"] = d["R_per_h"].astype(float)
    d["Pe"] = d["Pe_OD"].astype(float)
    d["dP"] = d["cS0_minus_Pe_OD"].astype(float)
    d["Se"] = d["Se_mM"].astype(float)
    d["S0"] = d["S0_mM"].astype(float)
    cs0 = {c: float(g.loc[g.R == 0.0, "Pe"].iloc[0]) for c, g in d.groupby("culture")}
    d["cS0"] = d["culture"].map(cs0)
    d["Se_eq2"] = d["S0"] * d["dP"] / d["cS0"]
    return d


def column_identity(d):
    """Pe + (cS0 - Pe) against cS0, in hundredths (exact integer arithmetic).

    Returns
    -------
    dict
        ``sumgap_rows_nonzero`` (rows whose printed sum differs from cS0) and
        ``sumgap_max_over_allowance`` (largest gap over 0.015, the half units of
        the three rounded entries combined).
    """
    h = lambda col: np.rint(d[col].to_numpy() * 100).astype(int)  # noqa: E731
    gap = np.abs(h("Pe") + h("dP") - h("cS0"))
    return {"sumgap_rows_nonzero": int(np.count_nonzero(gap)),
            "sumgap_max_over_allowance": float(gap.max() / 100 / (3 * HALF_UNIT))}


def eq2_allowance(S0, cS0, dP):
    """Rounding allowance of Se = S0 dP / cS0 against a printed Se.

    Half a unit of each of the four printed entries (S0, cS0, cS0 - Pe and Se),
    propagated to first order: 0.005 (|dSe/dS0| + |dSe/dcS0| + |dSe/d dP| + 1).
    """
    return HALF_UNIT * (dP / cS0 + S0 * dP / cS0 ** 2 + S0 / cS0 + 1.0)


def eq2_check(d, cultures=("1A", "1B", "2A", "2B")):
    """Tables 1-2: does every printed Se follow from eq. (2) within rounding?"""
    g = d[d.culture.isin(cultures) & (d.R > 0)]
    dev = np.abs(g.Se_eq2 - g.Se).to_numpy()
    ratio = dev / eq2_allowance(g.S0, g.cS0, g.dP).to_numpy()
    return {"se_eq2_rows_checked": int(len(g)),
            "se_eq2_rows_within_rounding": int(np.count_nonzero(ratio <= 1.0)),
            "se_eq2_max_over_allowance": float(ratio.max()),
            "se_eq2_ratio": ratio}


def table3_eq2_gap(d):
    """Largest |measured Se - eq. (2) Se| over Table 3's rows that print a Se (mM)."""
    g = d[(d.table == "3") & d.Se.notna()]
    return float(np.abs(g.Se - g.Se_eq2).max())


# ----------------------------------------------------------------------------- fits
def ols(X, y):
    """Ordinary least squares with the classical covariance.

    Returns
    -------
    tuple
        ``(beta, rss, cov)``; ``cov = rss/(n - p) (X^T X)^-1``.
    """
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    rss = float(res @ res)
    n, p = X.shape
    cov = rss / (n - p) * np.linalg.inv(X.T @ X)
    return beta, rss, cov


def culture_rows(d, c, se="measured", drop=None):
    """Rows of one culture used in a fit: R > 0 and a Se present.

    ``se="eq2"`` takes Se from eq. (2) instead of the printed column (which, for
    Table 3, is a chemical analysis); ``drop`` is a row number left out.
    """
    g = d[(d.culture == c) & (d.R > 0)]
    if se == "eq2":
        g = g.assign(Se=g.Se_eq2)
    g = g[g.Se.notna()]
    if drop is not None:
        g = g[g.row.astype(int) != drop]
    return g


def separate_line(d, c, se="measured", direction="y_on_x"):
    """Eq. (7) fitted to one culture: 1/R on 1/Se.

    Returns
    -------
    dict
        ``int`` (1/R_m), ``slope`` (A/R_m), ``A`` = slope/int, ``Rc`` = 1/(int +
        slope/S0) (eq. 6 from the culture's own line) and ``Rc_inv_relse``, the
        relative standard error of 1/Rc from the line's covariance.
    """
    g = culture_rows(d, c, se)
    S0 = float(g.S0.iloc[0])
    one = np.ones(len(g))
    if direction == "x_on_y":            # 1/Se on 1/R, then solved for 1/R
        (a0, a1), _, _ = ols(np.column_stack([one, 1.0 / g.R.to_numpy()]), 1.0 / g.Se.to_numpy())
        return {"int": float(-a0 / a1), "slope": float(1.0 / a1), "A": float(-1.0 / a0)}
    X = np.column_stack([one, 1.0 / g.Se.to_numpy()])
    beta, rss, cov = ols(X, 1.0 / g.R.to_numpy())
    v = np.array([1.0, 1.0 / S0])
    inv_rc = float(v @ beta)
    return {"int": float(beta[0]), "slope": float(beta[1]), "A": float(beta[1] / beta[0]),
            "Rc": 1.0 / inv_rc, "Rc_inv_relse": float(np.sqrt(v @ cov @ v)) / inv_rc,
            "rss": rss, "n": len(g)}


def _pair_xy(d, c1, c2, se, drop, S0_override):
    def rows(c):
        return culture_rows(d, c, se, drop[1] if drop is not None and drop[0] == c else None)
    g1, g2 = rows(c1), rows(c2)
    S0 = [float(g1.S0.iloc[0]), float(g2.S0.iloc[0])]
    if S0_override:
        S0 = [S0_override.get(c1, S0[0]), S0_override.get(c2, S0[1])]
    k = np.r_[np.zeros(len(g1)), np.ones(len(g2))]
    x = 1.0 / np.r_[g1.Se.to_numpy(), g2.Se.to_numpy()]
    y = 1.0 / np.r_[g1.R.to_numpy(), g2.R.to_numpy()]
    pe = np.r_[g1.Pe.to_numpy(), g2.Pe.to_numpy()]
    return k, x, y, pe, np.array(S0), (g1, g2)


def pair_test(d, c1, c2, se="measured", drop=None, S0_override=None, slopes_printed=None,
              common_intercept=True, weighted=False):
    """Eq. (7) on a pair of cultures that differ only in S0: the A-ratio test.

    Models, all least squares of 1/R (ordinary, or weighted with ``weighted=True``):

    * ``m3``: common intercept 1/R_m, one slope A_i/R_m per culture (what Fig. 4
      draws: both dashed lines of a panel meet the y-axis at one point);
    * ``monod``: common intercept and common slope (A independent of S0);
    * ``contois9``: eq. (9), slope b S0_i/R_m;
    * ``contois10``: eq. (10), 1/R on Pe/Se.

    Parameters
    ----------
    d : pandas.DataFrame
        From :func:`numeric_tables`.
    c1, c2 : str
        Low-feed and high-feed culture.
    se : {"measured", "eq2"}
        Which Se column.
    common_intercept : bool
        False fits each culture its own intercept (four parameters; a break row).
    drop : tuple (culture, row) or None
        One row left out (leave-one-out).
    S0_override : dict or None
        Feed concentrations to use instead of the printed ones (a break row).
    slopes_printed : dict or None
        Printed slopes (p. 47), for the over-printed ratios.
    weighted : bool
        True multiplies every squared residual of 1/R by R^2, the weight for a
        constant relative error in R (d(1/R) = -(dR/R)/R).

    Returns
    -------
    dict
        Every quantity under the check-value names without the pair suffix. The Fieller
        limits are nan when the slope of the low-feed culture does not differ
        significantly from zero, and with ``common_intercept=False``.
    """
    k, x, y, pe, S0, (g1, g2) = _pair_xy(d, c1, c2, se, drop, S0_override)
    n = len(y)
    one = np.ones(n)
    s0v = np.where(k == 0, S0[0], S0[1])
    if weighted:                           # each row of the regression times R
        w = 1.0 / y
        one, x, y = w * one, w * x, w * y
    if common_intercept:
        X3 = np.column_stack([one, x * (k == 0), x * (k == 1)])
        b3, rss3, cov3 = ols(X3, y)
        i1 = i2 = b3[0]
        s1, s2 = b3[1], b3[2]
        r = float(s2 / s1)
        grad = np.array([0.0, -s2 / s1 ** 2, 1.0 / s1])
        # Fieller interval of r = s2/s1: roots of (s1^2 - t^2 v11) r^2 - 2 (s1 s2 - t^2 v12) r
        # + (s2^2 - t^2 v22) = 0, exact for equal, independent Gaussian errors in the fitted 1/R
        tq = float(t_dist.ppf(0.975, n - 3))
        v11, v22, v12 = cov3[1, 1], cov3[2, 2], cov3[1, 2]
        qa = s1 ** 2 - tq ** 2 * v11
        qb = s1 * s2 - tq ** 2 * v12
        qc = s2 ** 2 - tq ** 2 * v22
        disc = qb ** 2 - qa * qc
        if qa > 0 and disc > 0:
            fl, fh = (qb - np.sqrt(disc)) / qa, (qb + np.sqrt(disc)) / qa
        else:                  # slope 1 not significant: the region is unbounded, no interval
            fl = fh = float("nan")
        # Fig. 5's form: 1/R on Pe/Se, one common intercept, one slope per culture
        X10 = np.column_stack([one, pe * x * (k == 0), pe * x * (k == 1)])
        rss10_3 = ols(X10, y)[1]
    else:
        fl = fh = rss10_3 = float("nan")
        X3 = np.column_stack([1.0 * (k == 0), 1.0 * (k == 1), x * (k == 0), x * (k == 1)])
        b3, rss3, cov3 = ols(X3, y)
        i1, i2, s1, s2 = b3
        r = float((s2 / i2) / (s1 / i1))
        grad = r * np.array([1.0 / i1, -1.0 / i2, -1.0 / s1, 1.0 / s2])
    se_r = float(np.sqrt(grad @ cov3 @ grad))
    rho = float(S0[1] / S0[0])
    bm, rssm, _ = ols(np.column_stack([one, x]), y)
    b9, rss9, _ = ols(np.column_stack([one, s0v * x]), y)
    _, rss10, _ = ols(np.column_stack([one, pe * x]), y)
    dof = n - X3.shape[1]
    F10 = (rss10 - rss10_3) / (rss10_3 / dof)
    q = X3.shape[1] - 2                    # parameters the submodels drop
    F_m = (rssm - rss3) / q / (rss3 / dof)
    F_9 = (rss9 - rss3) / q / (rss3 / dof)
    out = {"S0_ratio": rho, "m3_int": float(i1), "m3_slope_1": float(s1),
           "m3_slope_2": float(s2), "m3_rss": rss3, "A_ratio": r, "A_ratio_se": se_r,
           "A_ratio_fieller_lo": float(fl), "A_ratio_fieller_hi": float(fh),
           "F_contois10_pooled": F10,
           "p_contois10_pooled": float(f_dist.sf(F10, 1, dof)),
           "A_ratio_z_from_S0_ratio": (rho - r) / se_r, "A_ratio_z_from_one": (r - 1) / se_r,
           "novick_a_over_bS0low": (rho - r) / (r - 1), "rss_monod": rssm,
           "rss_contois9": rss9, "rss_contois10": rss10, "F_monod_vs_m3": F_m,
           "p_monod_vs_m3": float(f_dist.sf(F_m, q, dof)), "F_contois9_vs_m3": F_9,
           "p_contois9_vs_m3": float(f_dist.sf(F_9, q, dof)), "n": n,
           "Rc_ratio_m3": float((i1 + s1 / S0[0]) / (i2 + s2 / S0[1])),
           "Rc_ratio_monod": float((bm[0] + bm[1] / S0[0]) / (bm[0] + bm[1] / S0[1])),
           "b_contois9": float(b9[1] / b9[0]), "int_monod": float(bm[0]),
           "slope_monod": float(bm[1]), "int_contois9": float(b9[0]),
           "slope_contois9": float(b9[1])}
    if slopes_printed:
        out["m3_slope_1_over_printed"] = float(s1 / slopes_printed[c1])
        out["m3_slope_2_over_printed"] = float(s2 / slopes_printed[c2])
        out["printed_slope_ratio"] = slopes_printed[c2] / slopes_printed[c1]
    return out


def monod_free_Rm_p(d, c1, c2, se="measured", drop=None, proportional=False):
    """Monod's A-common test when each culture keeps its own R_m (four parameters).

    The restricted model is 1/R = i_g (1 + A/S_e) with one intercept i_g per culture and one
    A common to the pair (``proportional=True`` tests eq. (8) instead: A of the high-feed
    culture is S0_2/S0_1 times that of the low-feed one); for a given A it is linear in the i_g, so the residual sum is
    minimised over A by a scan of ln A followed by a bounded refinement. It is tested against
    two separate lines, F(1, n - 4).

    Returns
    -------
    float
        The p value.
    """
    k, x, y, _, S0, _ = _pair_xy(d, c1, c2, se, drop, None)
    n = len(y)
    X4 = np.column_stack([1.0 * (k == 0), 1.0 * (k == 1), x * (k == 0), x * (k == 1)])
    rss4 = ols(X4, y)[1]
    if proportional:
        x = x * np.where(k == 0, 1.0, S0[1] / S0[0])

    def rss(lnA):
        z = 1.0 + np.exp(lnA) * x
        return ols(np.column_stack([(k == 0) * z, (k == 1) * z]), y)[1]
    grid = np.linspace(np.log(1e-3), np.log(200.0), 400)
    vals = np.array([rss(g) for g in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best = minimize_scalar(rss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    rss_r = min(float(best.fun), float(vals[i]))
    F = (rss_r - rss4) / (rss4 / (n - 4))
    return float(f_dist.sf(F, 1, n - 4))


def interval_coverage(rho, r_true, weighted, sd_R=0.02, sd_P=0.0, constant_in_inverse=False,
                      n_sets=3000, seed=1959):
    """Share of synthetic pairs whose 95 % Fieller interval of A2/A1 holds the true ratio.

    Each set is a pair of cultures with six steady states each, at 0.95, 0.8, 0.65, 0.5,
    0.35 and 0.2 of the culture's washout rate, from Monod's law with R_m = 1 1/h common to
    the pair, feeds 5 and 5 rho mM, A = 0.5 and 0.5 r_true mM and a yield of 0.4. The fit is
    the common-R_m fit of :func:`pair_test`, solved for all sets at once.

    Parameters
    ----------
    rho, r_true : float
        Feed ratio and true A ratio.
    weighted : bool
        Squared residuals of 1/R times R^2 (R as measured), or unweighted.
    sd_R : float
        Relative standard deviation of the Gaussian error in R.
    sd_P : float
        Relative standard deviation of the error in P and in cS0; when it is not zero, S_e is
        computed from them by eq. (2). Sets with an S_e at or below zero are left out.
    constant_in_inverse : bool
        True gives 1/R one constant error (sd_R at R = 0.5 1/h) in place of the relative one.

    Returns
    -------
    float
        The coverage, over the sets kept.
    """
    rng = np.random.default_rng(seed)
    k = np.repeat([0, 1], 6)
    S0 = np.array([5.0, 5.0 * rho])[k]
    A = np.array([0.5, 0.5 * r_true])[k]
    R = np.tile([0.95, 0.8, 0.65, 0.5, 0.35, 0.2], 2) * S0 / (A + S0)
    S = A * R / (1.0 - R)
    e = rng.standard_normal((n_sets, 12))
    y = 1.0 / R + sd_R / 0.5 * e if constant_in_inverse else 1.0 / (R * (1.0 + sd_R * e))
    Se = np.broadcast_to(S, y.shape)
    if sd_P > 0:
        P = 0.4 * (S0 - S) * (1.0 + sd_P * rng.standard_normal(y.shape))
        cS0 = 0.4 * S0 * (1.0 + sd_P * rng.standard_normal((n_sets, 2)))[:, k]
        Se = S0 * (cS0 - P) / cS0
        keep = (Se > 0).all(axis=1)
        y, Se = y[keep], Se[keep]
    X = np.stack([np.ones_like(y), (k == 0) / Se, (k == 1) / Se], axis=-1)
    if weighted:
        X, y = X / y[..., None], np.ones_like(y)
    G = np.linalg.inv(np.swapaxes(X, 1, 2) @ X)
    beta = (G @ (np.swapaxes(X, 1, 2) @ y[..., None]))[..., 0]
    s2 = np.sum((y - (X @ beta[..., None])[..., 0]) ** 2, axis=1) / (12 - 3)
    # r_true is in the interval when s2 - r_true s1 is within t standard errors of zero
    var = s2 * (G[:, 2, 2] - 2 * r_true * G[:, 1, 2] + r_true ** 2 * G[:, 1, 1])
    dist = np.abs(beta[:, 2] - r_true * beta[:, 1])
    return float(np.mean(dist <= t_dist.ppf(0.975, 12 - 3) * np.sqrt(var)))


def slowest_fall(P_start, D_before, D_after, t):
    """Lowest density eq. (12) allows a time t after a step up in dilution rate from steady state.

    On cS + P = cS0, eq. (2), R of eq. (12) rises when P falls, so R stays at or above
    D_before and eq. (3) gives P(t) >= P_start exp(-(D_after - D_before) t). Monod's law
    obeys the same bound.
    """
    return P_start * np.exp(-(D_after - D_before) * np.asarray(t, dtype=float))


def loo_pvalues(d, c1, c2, se="measured"):
    """Monod and eq. (9) p values (against the common-R_m fit) with each row of the pair left out."""
    pm, p9 = [], []
    for c in (c1, c2):
        for row in culture_rows(d, c, se).row.astype(int):
            t = pair_test(d, c1, c2, se, drop=(c, row))
            pm.append(t["p_monod_vs_m3"])
            p9.append(t["p_contois9_vs_m3"])
    return np.array(pm), np.array(p9)


def loo_ratios(d, c1, c2, se="measured"):
    """A ratio of the common-intercept fit with each row of the pair left out in turn."""
    out = []
    for c in (c1, c2):
        for row in culture_rows(d, c, se).row.astype(int):
            out.append(pair_test(d, c1, c2, se, drop=(c, row))["A_ratio"])
    return np.array(out)


def rspace_pair(d, c1, c2, mode="rel", se="measured"):
    """Eq. (5) fitted in R-space, R = R_m Se/(A + Se), with R_m common to the pair.

    ``mode="rel"`` minimises sum ((R - R_model)/R)^2, the stated 2 % relative error
    of R (p. 42); ``mode="abs"`` minimises sum (R - R_model)^2. Parameters are
    fitted in logarithms with ``least_squares`` (trust region, analytic Jacobian,
    tolerances 1e-15), then polished by four Gauss-Newton steps so that the
    parameters, not only the residual sum, converge to round-off.

    Returns
    -------
    dict
        ``A_ratio`` of the three-parameter fit, ``F``/``p`` of the Monod (A common)
        and eq. (9) (A_i = b S0_i) submodels against it.
    """
    g1, g2 = culture_rows(d, c1, se), culture_rows(d, c2, se)
    k = np.r_[np.zeros(len(g1)), np.ones(len(g2))].astype(int)
    Se = np.r_[g1.Se.to_numpy(), g2.Se.to_numpy()]
    R = np.r_[g1.R.to_numpy(), g2.R.to_numpy()]
    S0 = np.array([float(g1.S0.iloc[0]), float(g2.S0.iloc[0])])
    w = 1.0 / R if mode == "rel" else np.ones_like(R)

    def fit(G, scale, q0):
        """Fit R_m = e^q0 and A = scale e^(G q[1:]); least_squares, then Gauss-Newton polish."""
        def parts(q):
            A = scale * np.exp(G @ q[1:])
            m = np.exp(q[0]) * Se / (A + Se)
            jac = np.column_stack([-w * m, (w * m * A / (A + Se))[:, None] * G])
            return w * (R - m), jac

        sol = least_squares(lambda q: parts(q)[0], q0, jac=lambda q: parts(q)[1], method="trf",
                            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=20000)
        if not sol.success:
            raise RuntimeError(f"R-space fit failed: {sol.message}")
        q = sol.x
        for _ in range(4):        # Gauss-Newton steps: the parameters to round-off, not sqrt(ftol)
            r, jac = parts(q)
            q = q + np.linalg.lstsq(jac, -r, rcond=None)[0]
        r, jac = parts(q)
        return q, float(r @ r)

    lin = pair_test(d, c1, c2, se)
    rm0 = 1.0 / lin["m3_int"]
    A0 = np.log([lin["m3_slope_1"] * rm0, lin["m3_slope_2"] * rm0])
    one = np.ones((len(R), 1))
    q3, rss3 = fit(np.column_stack([k == 0, k == 1]).astype(float), 1.0,
                   np.r_[np.log(rm0), A0])
    _, rssm = fit(one, 1.0, np.r_[np.log(rm0), A0.mean()])
    _, rss9 = fit(one, S0[k], np.r_[np.log(rm0), np.log(lin["b_contois9"])])
    dof = len(R) - 3
    F_m = (rssm - rss3) / (rss3 / dof)
    F_9 = (rss9 - rss3) / (rss3 / dof)
    return {"A_ratio": float(np.exp(q3[2] - q3[1])), "F_monod": F_m,
            "p_monod": float(f_dist.sf(F_m, 1, dof)), "F_contois9": F_9,
            "p_contois9": float(f_dist.sf(F_9, 1, dof)), "rss_m3": rss3,
            "resid_sd": float(np.sqrt(rss3 / dof))}


# ----------------------------------------------------------------------------- laws
def contois_constants(Rm, b):
    """Eq. (10)'s constants from eq. (9)'s: u_m = R_m/(1 + b), beta = cB = b/(1 + b)."""
    return Rm / (1.0 + b), b / (1.0 + b)


def rate_eq11(s, Rm, b):
    """Eq. (11), R = R_m S/(b S0 + S), with s = S/S0."""
    return Rm * s / (b + s)


def rate_eq12(s, p, um, beta):
    """Eq. (12), R = u_m S/(B P + S), with s = S/S0, p = P/(cS0) and beta = cB."""
    return um * s / (beta * p + s)


def batch_time_closed(p0, p1, Rm, b):
    """Time for eq. (11) with eq. (1) to grow from p0 to p1 = P/(cS0), partial fractions."""
    Np = 1.0 + p0
    L = np.log(p1 / p0)
    return (L + b / Np * (L - np.log((Np - p1) / (Np - p0)))) / Rm


def chemostat_pstar(D, um, beta):
    """Steady density p* on the invariant line s + p = 1 (eq. 12 with R = D)."""
    return (um - D) / (um - D + D * beta)


def chemostat_time_closed(pa, pb, D, um, beta):
    """Time from p = pa to p = pb on the invariant line at dilution rate D (closed form)."""
    m = um - D + D * beta
    ps = (um - D) / m
    return (np.log(pb / pa) / ps
            - (1.0 + (beta - 1.0) * ps) / ps * np.log((ps - pb) / (ps - pa))) / m


def root_unique(f, lo, hi, what, n_scan=64):
    """The single root of ``f`` on [lo, hi] by ``find_roots``; raises otherwise."""
    r = find_roots(f, lo, hi, n_scan=n_scan)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"{what}: {len(r['roots'])} roots on [{lo}, {hi}] ({r['message']})")
    return r["roots"][0]


# ----------------------------------------------------------------------------- marches
def march(nt, t_end, y0, rate, D=0.0, yield_factor=1.0, tol=1e-14, theta=1.0):
    """Backward Euler on (s, p) with ``newton`` and ``NumJac((1, 2))``.

    ``dp/dt = p (R - D)`` (eq. 3 in p = P/cS0) and ``ds/dt = D (1 - s) - Y R p``
    (the substrate balance implied by the yield of eq. 1, Y = 1 as printed;
    ``yield_factor`` is a break row). With Y = 1 the balances give
    s + p = 1 + (s0 + p0 - 1) e^{-Dt}. The scheme keeps s + p = 1 to round-off when the
    start has it. From any other start backward Euler gives
    1 + (s0 + p0 - 1)/(1 + D dt)^i after i steps, which is first order in dt.

    Parameters
    ----------
    nt : int
        Steps over [0, t_end]; observations at ``(i + 1) dt``.
    t_end : float
        End time (h).
    y0 : array_like, shape (2,)
        Initial (s, p).
    rate : callable
        ``rate(s, p)``, the specific growth rate (1/h).
    D : float
        Dilution rate (1/h); 0 is a batch culture.
    yield_factor : float
        Y in the substrate balance.
    tol : float
        newton step tolerance (absolute, with ``stagnation=True``).
    theta : float
        1 is backward Euler; 1/2 is the trapezoidal rule (second order, a break row).

    Returns
    -------
    t, y : ndarray
        Times (nt + 1,) and states (nt + 1, 2), the initial state included.
    """
    dt = t_end / nt
    jac = NumJac((1, 2))          # one point, the 2 fields coupled in full (last axis)
    eye = sp.eye_array(2, format="csc") / dt

    def src(c):
        s, p = c[..., 0:1], c[..., 1:2]
        R = rate(s, p)
        return np.concatenate([D * (1.0 - s) - yield_factor * R * p, p * (R - D)], axis=-1)

    y = np.empty((nt + 1, 2))
    y[0] = y0
    for i in range(nt):
        y_old = y[i].reshape((1, 2))
        f_old = (1.0 - theta) * src(y_old)

        def resid(c, y_old=y_old, f_old=f_old):
            s_, js = jac(src, c.reshape((1, 2)))
            r = (c.reshape((1, 2)) - y_old) / dt - theta * s_ - f_old
            return r.reshape((-1, 1)), eye - theta * js

        sol = newton(resid, y_old.copy(), tol=tol, stagnation=True, maxfev=50)
        if not sol.success:
            raise RuntimeError(f"step {i} of {nt}: newton failed ({sol.message})")
        y[i + 1] = sol.x.reshape(2)
    return np.linspace(0.0, t_end, nt + 1), y


def event_time(t, v, target, what):
    """Time at which the step values ``v`` cross ``target``: the root of a cubic interpolant.

    Returns
    -------
    tuple
        ``(t_event, dv/dt at t_event)``, the slope from the same interpolant.
    """
    cs = CubicSpline(t, v)
    te = root_unique(lambda tt: float(cs(tt)) - target, float(t[0]), float(t[-1]), what,
                     n_scan=256)
    return te, float(cs(te, 1))


# ----------------------------------------------------------------------------- studies
CULTURES = ("1A", "1B", "2A", "2B", "3A", "3B")
FIT_CULTURES = ("2A", "2B", "3A", "3B")


def monod_p_at_scale(d, scale, c1="2A", c2="2B", alpha=0.05):
    """Pair-2 F-test p of Monod minus ``alpha`` with culture ``c2``'s Se multiplied by ``scale``.

    A yield coefficient c wrong by a factor 1/scale moves every eq. (2) Se of that
    culture by ``scale``; Tables 1-2 compute Se that way.
    """
    dd = d.copy()
    dd.loc[dd.culture == c2, "Se"] *= scale
    return pair_test(dd, c1, c2)["p_monod_vs_m3"] - alpha


def analyse_tables(raw, slopes_printed, se3="measured", common_intercept=True,
                   direction="y_on_x", scale_window=(0.7, 1.5), weighted=True):
    """Every table-derived result of the page, from the transcribed tables.

    Parameters
    ----------
    raw : pandas.DataFrame
        The transcription, read with ``dtype=str``.
    slopes_printed : dict
        The four slopes printed on p. 47, by culture.
    se3 : {"measured", "eq2"}
        Se column of Table 3 for every pair-3 route (a break row uses "eq2").
    common_intercept : bool
        The common-intercept (common R_m) fit of each pair; False is a break row.
    direction : {"y_on_x", "x_on_y"}
        Regression direction of the separate lines (1/R on 1/Se, or the reverse).
    scale_window : tuple
        Range of the Se scale factor searched for the pair-2 Monod p = 0.05 root.
    weighted : bool
        Weights of the second route (``w_`` keys), R^2 on the squared residuals of 1/R;
        False is a break row.

    Returns
    -------
    dict
        Scalars under the page's claim names, plus the lists the counts use
        (keys ending in ``_list``).
    """
    d = numeric_tables(raw)
    out = {"n_rows_total": len(d), "n_rows_growing": int((d.R > 0).sum())}
    out.update(column_identity(d))
    e = eq2_check(d)
    out["se_eq2_rows_checked"] = e["se_eq2_rows_checked"]
    out["se_eq2_max_over_allowance"] = e["se_eq2_max_over_allowance"]
    out["se_eq2_ratio_list"] = list(e["se_eq2_ratio"])
    out["t3_max_abs_Se_measured_minus_eq2"] = table3_eq2_gap(d)

    sep = {c: separate_line(d, c, se3 if c[0] == "3" else "measured") for c in CULTURES}
    for c in FIT_CULTURES:
        sd = separate_line(d, c, se3 if c[0] == "3" else "measured", direction=direction)
        out[f"sep_int_{c}"], out[f"sep_slope_{c}"] = sd["int"], sd["slope"]
        out[f"sep_slope_{c}_over_printed"] = sd["slope"] / slopes_printed[c]
        out[f"sep_slope_{c}_dev"] = sd["slope"] / slopes_printed[c] - 1.0
    for c in FIT_CULTURES:
        sr = separate_line(d, c, se3 if c[0] == "3" else "measured", direction="x_on_y")
        out[f"sep_slope_rev_{c}"] = sr["slope"]
        out[f"sep_rev_dev_{c}"] = sr["slope"] / slopes_printed[c] - 1.0
    out["sep_rev_dev_maxabs"] = max(abs(out[f"sep_rev_dev_{c}"]) for c in FIT_CULTURES)
    out["sep_dev_maxabs"] = max(abs(out[f"sep_slope_{c}_dev"]) for c in FIT_CULTURES)
    out["sep_slope_3B_eq2_Se"] = separate_line(d, "3B", "eq2", direction=direction)["slope"]
    for c in CULTURES:
        out[f"Rc_{c}"] = sep[c]["Rc"]
        out[f"Rc_inv_relse_{c}"] = sep[c]["Rc_inv_relse"]

    p_monod, p_c9, p_c10, r_over_rho = [], [], [], []
    for pr, (c1, c2) in PAIRS.items():
        se = se3 if pr == "pair3" else "measured"
        t = pair_test(d, c1, c2, se, slopes_printed=slopes_printed,
                      common_intercept=common_intercept)
        for k in ("S0_ratio", "printed_slope_ratio", "m3_int", "A_ratio", "A_ratio_se",
                  "A_ratio_z_from_S0_ratio", "A_ratio_z_from_one", "novick_a_over_bS0low",
                  "F_monod_vs_m3", "p_monod_vs_m3", "F_contois9_vs_m3", "p_contois9_vs_m3",
                  "Rc_ratio_m3", "Rc_ratio_monod", "m3_rss", "rss_monod", "rss_contois9",
                  "rss_contois10", "A_ratio_fieller_lo", "A_ratio_fieller_hi",
                  "F_contois10_pooled", "p_contois10_pooled"):
            out[f"{k}_{pr}"] = t[k]
        out[f"novick_lo_{pr}"] = (t["S0_ratio"] - t["A_ratio_fieller_hi"]) / (t["A_ratio_fieller_hi"] - 1.0)
        out[f"novick_hi_{pr}"] = (t["S0_ratio"] - t["A_ratio_fieller_lo"]) / (t["A_ratio_fieller_lo"] - 1.0)
        p_c10.append(t["p_contois10_pooled"])
        out[f"m3_slope_{c1}"], out[f"m3_slope_{c2}"] = t["m3_slope_1"], t["m3_slope_2"]
        out[f"m3_slope_{c1}_over_printed"] = t["m3_slope_1_over_printed"]
        out[f"m3_slope_{c2}_over_printed"] = t["m3_slope_2_over_printed"]
        out[f"m3_slope_{c1}_dev"] = t["m3_slope_1_over_printed"] - 1.0
        out[f"m3_slope_{c2}_dev"] = t["m3_slope_2_over_printed"] - 1.0
        loo = loo_ratios(d, c1, c2, se)
        out[f"p_monod_free_Rm_{pr}"] = monod_free_Rm_p(d, c1, c2, se)
        out[f"p_contois8_free_Rm_{pr}"] = monod_free_Rm_p(d, c1, c2, se, proportional=True)
        v = pair_test(d, c1, c2, se, weighted=weighted)
        out[f"w_A_ratio_{pr}"] = v["A_ratio"]
        out[f"w_fieller_lo_{pr}"], out[f"w_fieller_hi_{pr}"] = v["A_ratio_fieller_lo"], v["A_ratio_fieller_hi"]
        out[f"w_p_monod_{pr}"], out[f"w_p_contois9_{pr}"] = v["p_monod_vs_m3"], v["p_contois9_vs_m3"]
        for end, other in (("lo", "hi"), ("hi", "lo")):
            f_ = v[f"A_ratio_fieller_{other}"]
            out[f"w_novick_{end}_{pr}"] = (v["S0_ratio"] - f_) / (f_ - 1.0)
        out[f"loo_p_monod_list_{pr}"], out[f"loo_p_contois9_list_{pr}"] = loo_pvalues(d, c1, c2, se)
        out[f"loo_A_ratio_min_{pr}"], out[f"loo_A_ratio_max_{pr}"] = float(loo.min()), float(loo.max())
        out[f"loo_over_rho_{pr}_list"] = list(loo / t["S0_ratio"])
        out[f"loo_A_ratio_count_below_S0_ratio_{pr}"] = int(np.sum(loo < t["S0_ratio"]))
        out[f"A_ratio_separate_lines_{pr}"] = sep[c2]["A"] / sep[c1]["A"]
        obs = sep[c2]["Rc"] / sep[c1]["Rc"]
        relse = float(np.hypot(sep[c1]["Rc_inv_relse"], sep[c2]["Rc_inv_relse"]))
        out[f"Rc_ratio_obs_{pr}"], out[f"Rc_ratio_obs_relse_{pr}"] = obs, relse
        out[f"Rc_z_monod_{pr}"] = float(np.log(t["Rc_ratio_monod"] / obs) / relse)
        out[f"Rc_z_eq8_{pr}"] = float(np.log(1.0 / obs) / relse)
        p_monod.append(t["p_monod_vs_m3"])
        p_c9.append(t["p_contois9_vs_m3"])
        r_over_rho += [t["printed_slope_ratio"] / t["S0_ratio"], t["A_ratio"] / t["S0_ratio"],
                       out[f"A_ratio_separate_lines_{pr}"] / t["S0_ratio"]]
        for mode in ("rel", "abs"):
            q = rspace_pair(d, c1, c2, mode, se)
            if mode == "rel":
                out[f"resid_sd_rel_{pr}"] = q["resid_sd"]
            out[f"A_ratio_nls_{mode}_{pr}"] = q["A_ratio"]
            out[f"nls_{mode}_F_monod_vs_m3_{pr}"] = q["F_monod"]
            out[f"nls_{mode}_F_contois9_vs_m3_{pr}"] = q["F_contois9"]
            out[f"nls_{mode}_p_monod_vs_m3_{pr}"] = q["p_monod"]
            out[f"nls_{mode}_p_contois9_vs_m3_{pr}"] = q["p_contois9"]
            p_monod.append(q["p_monod"])
            p_c9.append(q["p_contois9"])
            r_over_rho.append(q["A_ratio"] / t["S0_ratio"])
    out["p_monod_list"], out["p_contois9_list"] = p_monod, p_c9
    out["p_contois10_list"] = p_c10
    out["p_monod_free_Rm_list"] = [out[f"p_monod_free_Rm_{pr}"] for pr in PAIRS]
    out["p_contois8_free_Rm_list"] = [out[f"p_contois8_free_Rm_{pr}"] for pr in PAIRS]
    out["r_over_rho_list"] = r_over_rho
    out["m3_dev_maxabs"] = max(abs(out[f"m3_slope_{c}_dev"]) for c in FIT_CULTURES)
    out["A_ratio_pair3_eq2_Se"] = pair_test(d, "3A", "3B", "eq2")["A_ratio"]
    out["monod_p05_Se_scale_2B"] = root_unique(lambda f: monod_p_at_scale(d, f), *scale_window,
                                               "pair-2 Monod p = 0.05 against the 2B Se scale")
    return out


def closed_forms(printed, b=None):
    """The p. 49 batch example and the chemostat constants, closed forms only.

    Parameters
    ----------
    printed : dict
        Printed numbers by name (``batch_*``).
    b : float or None
        Overrides the printed b (a break row).
    """
    Rm = printed["batch_Rm"]
    b = printed["batch_b"] if b is None else b
    p0 = printed["batch_P0"] / printed["batch_cS0"]
    p1 = printed["batch_P1"] / printed["batch_cS0"]
    R0, R1 = rate_eq11(1.0, Rm, b), rate_eq11(1.0 + p0 - p1, Rm, b)
    R0_eq2 = rate_eq11(1.0 - p0, Rm, b)
    t = batch_time_closed(p0, p1, Rm, b)
    t_exp = np.log(p1 / p0) / R0
    um, beta = contois_constants(Rm, b)
    half = 0.0005                                    # half a unit of 0.001
    return {"batch_R0": R0, "batch_R_at_1e8": R1, "batch_R0_eq2_closure": R0_eq2,
            "batch_R0_halfunits_from_printed": abs(R0 - printed["batch_R0"]) / half,
            "batch_R0_eq2_closure_halfunits_from_printed": abs(R0_eq2 - printed["batch_R0"]) / half,
            "batch_R_at_1e8_halfunits_from_printed": abs(R1 - printed["batch_R1"]) / half,
            "batch_t_1e6_to_1e8_h": t, "batch_t_pure_exponential_h": t_exp,
            "batch_t_over_exponential": t / t_exp, "batch_t_excess_rel": t / t_exp - 1.0,
            "batch_truncation_matches": int(np.floor(R0 * 1000 + 1e-9) / 1000 == printed["batch_R0"])
            + int(np.floor(R1 * 1000 + 1e-9) / 1000 == printed["batch_R1"]),
            "chemostat_um_washout_D": um, "chemostat_beta_cB": beta,
            "Rm": Rm, "b": b, "p0": p0, "p1": p1}


def chemostat_roots(Rm, b, D_values, beta=None):
    """Steady densities of eq. (12) on the invariant line, by ``find_roots``.

    Each p*(D) is the single root on [0, 1] of R(1 - p, p) - D. The washout rate is the
    closed form u_m (eq. 12 at s = 1, p = 0). ``beta`` overrides cB (a break row).
    """
    um, beta0 = contois_constants(Rm, b)
    beta = beta0 if beta is None else beta
    ps = {D: root_unique(lambda p, D=D: rate_eq12(1.0 - p, p, um, beta) - D, 0.0, 1.0,
                         f"p* at D = {D}") for D in D_values}
    return ps


def batch_event(nt, cf, t_end=14.0, yield_factor=1.0, tol=1e-14, theta=1.0):
    """The p. 49 batch example marched with eq. (11): time to reach p1, and the slope of ln p there."""
    Rm, b = cf["Rm"], cf["b"]
    t, y = march(nt, t_end, [1.0, cf["p0"]], lambda s, p: rate_eq11(s, Rm, b),
                 yield_factor=yield_factor, tol=tol, theta=theta)
    return event_time(t, np.log(y[:, 1]), np.log(cf["p1"]), "batch event")


def chemostat_event(nt, cf, D0, D1, target_factor=1.01, t_end=40.0, yield_factor=1.0,
                    tol=1e-14, theta=1.0, beta=None):
    """Step of the dilution rate from D0 to D1 with eq. (12): time until p = 1.01 p*(D1).

    Starts from the root-found steady state at D0 on the invariant line s + p = 1.

    Returns
    -------
    tuple
        ``(t_event, dp/dt at t_event, max |s + p - 1| over the march)``.
    """
    um, beta0 = contois_constants(cf["Rm"], cf["b"])
    beta = beta0 if beta is None else beta
    ps = chemostat_roots(cf["Rm"], cf["b"], (D0, D1), beta=beta)
    t, y = march(nt, t_end, [1.0 - ps[D0], ps[D0]], lambda s, p: rate_eq12(s, p, um, beta),
                 D=D1, yield_factor=yield_factor, tol=tol, theta=theta)
    te, slope = event_time(t, y[:, 1], target_factor * ps[D1], "chemostat event")
    return te, slope, float(np.abs(y.sum(axis=1) - 1.0).max())


def ladder_study(event, ladder, ref, tol):
    """Observed orders of an event time on a dt ladder, with its round-off margin.

    Parameters
    ----------
    event : callable
        ``event(nt) -> (t_event, slope, ...)``.
    ladder : sequence of int
        Step counts with a constant ratio 2.
    ref : float
        Closed-form event time.
    tol : float
        newton tolerance of the marches.

    Returns
    -------
    dict
        ``orders`` from successive differences (``pymrm.checks.observed_orders``),
        ``margin`` = finest successive difference over the time error that the
        newton tolerance or round-off can cause, n max(tol, eps)/|slope|,
        ``rich_gap`` = |(2 t_fine - t_coarse)/ref - 1| (first-order Richardson),
        ``finest_rel`` and the values.
    """
    runs = {n: event(n) for n in ladder}
    vals = {n: runs[n][0] for n in ladder}
    oo = observed_orders(lambda n: vals[n], ladder)
    nf, nc = ladder[-1], ladder[-2]
    floor = nf * max(tol, np.finfo(float).eps) / abs(runs[nf][1])
    return {"orders": [float(o) for o in oo["orders"]], "values": vals, "runs": runs,
            "margin": abs(vals[nf] - vals[nc]) / floor,
            "rich_gap": abs((2.0 * vals[nf] - vals[nc]) / ref - 1.0),
            "finest_rel": abs(vals[nf] / ref - 1.0)}
