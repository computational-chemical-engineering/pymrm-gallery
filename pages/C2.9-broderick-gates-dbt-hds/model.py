"""Rate laws, regression and plug-flow check for page C2.9 (Broderick and Gates, 1981).

Dibenzothiophene (DBT) hydrogenolysis (HDS, eqs 1-6 of Table 5) and hydrogenation (HYD,
eqs 7-10 of Table 6) over sulfided CoO-MoO3/gamma-Al2O3, AIChE J. 27, 663-673 (1981).
Units as in the paper: concentrations in kmol/m3, rates in kmol/(kg cat s), k in
m6/(kmol kg cat s), adsorption constants in m3/kmol, energies in J/kmol.

No data loading and no plotting here: the page loads the printed tables and passes
numbers in.
"""

import numpy as np
from scipy import sparse, stats
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from pymrm import construct_coefficient_matrix, newton

R_GAS = 8314.462618          # J/(kmol K)
HDS_EQS = (1, 2, 3, 4, 5, 6)
HYD_EQS = (7, 8, 9, 10)
NAMES = {1: ("k", "KD", "KS"), 2: ("k", "KD", "KH", "KS"), 3: ("k", "KD", "KH", "KS"),
         4: ("k", "KD", "KH", "KS"), 5: ("k", "KD", "KH", "KS"), 6: ("k", "KD", "KH", "KS"),
         7: ("k", "KD"), 8: ("k", "KD", "KH"), 9: ("k", "KD", "KH"), 10: ("k", "KD", "KH")}


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def rate(eq, p, CD, CH, CS, *, plus10=True, power3=2.0, half5=True):
    """Rate of eq ``eq`` (1-6 HDS, 7-10 HYD) with constants ``p`` (dict, SI units).

    Parameters
    ----------
    eq : int
        Equation number of Tables 5 and 6.
    p : dict
        ``k``, ``KD`` and, where the form has them, ``KH``, ``KS``. Values may be arrays
        or complex (complex-step derivatives).
    CD, CH, CS : float or array
        DBT, H2 and H2S concentrations (kmol/m3).
    plus10 : bool
        Eq 10 with ``1 +`` (True, the reading of the page) or the printed ``1 x``.
    power3 : float
        Exponent of the adsorption group of eq 3 (2 in the paper).
    half5 : bool
        Eq 5 with the printed half power on K_H2S C_H2S (True) or with the first power.

    Returns
    -------
    array
        Rate in kmol/(kg cat s).
    """
    D_, H_, S_ = p["KD"] * CD, p.get("KH", 0.0) * CH, p.get("KS", 0.0) * CS
    lead10 = (1 + np.sqrt(D_)) if plus10 else (1 * np.sqrt(D_))
    h2s5 = np.sqrt(S_) if half5 else S_
    den = {1: lambda: (1 + D_ + S_) ** 2,
           2: lambda: (1 + D_ + S_ + H_) ** 2,
           3: lambda: (1 + D_ + S_) ** power3 * (1 + H_),
           4: lambda: (1 + D_ + S_) ** 2 * (1 + np.sqrt(H_)) ** 2,
           5: lambda: (1 + D_ + h2s5) ** 2 * (1 + H_),
           6: lambda: (1 + D_ + H_) ** 2 * (1 + np.sqrt(S_)) ** 2,
           7: lambda: 1 + D_,
           8: lambda: (1 + D_) * (1 + H_),
           9: lambda: 1 + D_ + H_,
           10: lambda: lead10 ** 2 * (1 + H_)}
    if eq in den:
        return p["k"] * CD * CH / den[eq]()
    raise ValueError(f"no equation {eq}")


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def drate_dp(eq, p, CD, CH, CS, **kw):
    """Derivatives of ``rate`` with respect to the constants in ``NAMES[eq]``, by complex
    step (exact to round-off). Returns an array (n_rows, n_par)."""
    cols = []
    for n in NAMES[eq]:
        h = 1e-30 * abs(p[n])
        q = dict(p)
        q[n] = p[n] + 1j * h
        cols.append(np.imag(rate(eq, q, CD, CH, CS, **kw)) / h)
    return np.column_stack(cols)


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def jac_analytic(eq, p, CD, CH, CS, power3=2.0):
    """Analytic d rate / d constants for eqs 3 and 7 (E11 of the page)."""
    r = rate(eq, p, CD, CH, CS, power3=power3)
    if eq == 3:
        D1 = 1 + p["KD"] * CD + p["KS"] * CS
        return np.column_stack([r / p["k"], -power3 * CD * r / D1,
                                -CH * r / (1 + p["KH"] * CH), -power3 * CS * r / D1])
    if eq == 7:
        return np.column_stack([r / p["k"], -CD * r / (1 + p["KD"] * CD)])
    raise ValueError("analytic Jacobian only for eqs 3 and 7")


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def ssr(eq, p, CD, CH, CS, r_obs, **kw):
    """Unweighted sum of squares, the paper's phi (E4)."""
    return float(np.sum((r_obs - rate(eq, p, CD, CH, CS, **kw)) ** 2))


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def refit(eq, CD, CH, CS, r_obs, p0, *, w=None, start=1.0, **kw):
    """Nonlinear least squares of eq ``eq`` (unweighted unless ``w``), from ``start`` times
    ``p0``. Unknowns are scaled by ``p0`` (order one); the residual by the rms rate.

    Returns
    -------
    dict
        ``p`` (SI), ``ssr`` (unweighted), ``chi2`` (weighted sum, equals ssr when w is
        None), ``J`` (d rate / d p, SI, unweighted), ``N``, ``nfev``.
    """
    names = NAMES[eq]
    sc = np.array([p0[n] for n in names], dtype=float)
    wt = np.ones_like(r_obs) if w is None else np.asarray(w, dtype=float)
    rs = np.sqrt(np.mean((wt * r_obs) ** 2))

    def fun(x):
        return wt * (rate(eq, dict(zip(names, x * sc)), CD, CH, CS, **kw) - r_obs) / rs

    def jac(x):
        return wt[:, None] * drate_dp(eq, dict(zip(names, x * sc)), CD, CH, CS, **kw) * sc / rs

    sol = least_squares(fun, np.full(len(names), float(start)), jac=jac, method="lm",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
    if not sol.success:
        raise RuntimeError(f"refit of eq {eq} failed: {sol.message}")
    p = dict(zip(names, sol.x * sc))
    res = rate(eq, p, CD, CH, CS, **kw) - r_obs
    return {"p": p, "ssr": float(np.sum(res ** 2)), "chi2": float(np.sum((wt * res) ** 2)),
            "J": drate_dp(eq, p, CD, CH, CS, **kw), "N": len(r_obs), "nfev": sol.nfev}


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def intervals(J, ssr_value, N, *, s2_dof=True, level=0.95):
    """Linearised intervals at a least-squares optimum (E11).

    ``marginal`` = t(1 - a/2, N - p) [s^2 (J'J)^-1]_ii^(1/2), ``conditional`` = t (s^2 /
    (J'J)_ii)^(1/2), with s^2 = SSR/(N - p) (``s2_dof`` False: SSR/N). Also returns the
    correlation matrix, t and the degrees of freedom.
    """
    npar = J.shape[1]
    dof = N - npar
    s2 = ssr_value / (dof if s2_dof else N)
    JTJ = J.T @ J
    dsc = 1.0 / np.sqrt(np.abs(np.diag(JTJ)))          # column scaling: cond is unit-free
    if not np.all(np.isfinite(JTJ)) or np.linalg.cond(JTJ * np.outer(dsc, dsc)) > 1e12:
        nan = np.full(npar, np.nan)          # constants not identifiable: no interval
        return {"marginal": nan, "conditional": nan, "corr": np.full((npar, npar), np.nan),
                "t": float(stats.t.ppf(0.5 + level / 2, dof)), "dof": dof}
    cov = s2 * np.linalg.inv(JTJ)
    t = stats.t.ppf(0.5 + level / 2, dof)
    sd = np.sqrt(np.diag(cov))
    return {"marginal": t * sd, "conditional": t * np.sqrt(s2 / np.diag(JTJ)),
            "corr": cov / np.outer(sd, sd), "t": float(t), "dof": dof}


def h2s_series_fit(C, S, sig, maximum):
    """Fit a three-constant curve to the selectivity against the H2S concentration.

    ``S0 + (Smax - S0) C/(C + K)`` (``maximum`` True) or ``S0 + a ln(1 + C/K)`` (False), by
    least squares on ln S weighted by ``1/sig``, all constants (and Smax - S0) >= 0.

    Returns
    -------
    dict
        ``chi2`` at the optimum and ``p`` = (S0, Smax - S0 or a, K).
    """
    def curve(p):
        g = C / (C + p[2]) if maximum else np.log1p(C / p[2])
        return p[0] + p[1] * g

    def fun(x):
        return np.log(curve(x * sc) / S) / sig

    sc = np.array([0.5 * S.min(), S.max(), 0.03])
    sol = least_squares(fun, np.ones(3), bounds=(1e-12, 1e4), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return {"chi2": float(2 * sol.cost), "p": sol.x * sc}


def line_fit(x, y):
    """Least-squares line y = a + b x with standard errors; returns b, a, se_b, se_a, dof."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xm = x.mean()
    Sxx = np.sum((x - xm) ** 2)
    b = np.sum((x - xm) * (y - y.mean())) / Sxx
    a = y.mean() - b * xm
    s2 = np.sum((y - a - b * x) ** 2) / (n - 2)
    return b, a, np.sqrt(s2 / Sxx), np.sqrt(s2 * (1 / n + xm ** 2 / Sxx)), n - 2


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def summary_rates(T, CD, CH, CS, s, R=R_GAS):
    """Summary forms (p. 672): eq 3 with k' = k/(K_DBT K_H2) and eq 7 with k'K_H2 = k/K_DBT.

    ``s`` holds ``kp3_A, kp3_E, KD3_A, KD3_q, KH_A, KH_q, KS_A, KS_q, k7_A, k7_E, KD7_A,
    KD7_q``; K = A exp(q/RT), k = A exp(-E/RT). Returns (r3, r7)."""
    RT = R * T
    kp = s["kp3_A"] * np.exp(-s["kp3_E"] / RT)
    KD = s["KD3_A"] * np.exp(s["KD3_q"] / RT)
    KH = s["KH_A"] * np.exp(s["KH_q"] / RT)
    KS = s["KS_A"] * np.exp(s["KS_q"] / RT)
    k7 = s["k7_A"] * np.exp(-s["k7_E"] / RT)
    KD7 = s["KD7_A"] * np.exp(s["KD7_q"] / RT)
    r3 = kp * KD * KH * CD * CH / ((1 + KD * CD + KS * CS) ** 2 * (1 + KH * CH))
    r7 = k7 * KD7 * CD * CH / (1 + KD7 * CD)
    return r3, r7


# codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
def summary_eapp(T, CD, CH, CS, s, R=R_GAS):
    """Analytic apparent activation energies of the Summary forms (E7) and the additive
    terms of E_app,3 - E_app,7 (an identity of this parametrisation, not a cause)."""
    RT = R * T
    xD = s["KD3_A"] * np.exp(s["KD3_q"] / RT) * CD
    xH = s["KH_A"] * np.exp(s["KH_q"] / RT) * CH
    xS = s["KS_A"] * np.exp(s["KS_q"] / RT) * CS
    xD7 = s["KD7_A"] * np.exp(s["KD7_q"] / RT) * CD
    D = 1 + xD + xS
    terms = {"Ediff": s["kp3_E"] - s["k7_E"],
             "DBT3": -s["KD3_q"] + 2 * s["KD3_q"] * xD / D,
             "H2S3": 2 * s["KS_q"] * xS / D,
             "H23": -s["KH_q"] / (1 + xH),
             "DBT7": s["KD7_q"] / (1 + xD7)}
    E3 = s["kp3_E"] - s["KD3_q"] - s["KH_q"] + 2 * (s["KD3_q"] * xD + s["KS_q"] * xS) / D \
        + s["KH_q"] * xH / (1 + xH)
    E7 = s["k7_E"] - s["KD7_q"] / (1 + xD7)
    return E3, E7, terms


def secant_closed_form_eq7(X, K, CD0):
    """E13: secant over inlet HYD rate of eq 7 alone at constant C_H2."""
    return X * (1 + K * CD0) / (-np.log1p(-X) + K * CD0 * X)


class PlugFlowCheck:
    """Isothermal piston flow in DBT conversion X with eqs 3 and 7 (E12 of the page).

    Unknowns per row (spatial axis first, fields last): C_H2/C_H2,0, C_H2S/C_H2S,0,
    Q_BP/C_DBT,0, Q_HYD/C_DBT,0 and s/s_ref with s_ref = C_DBT,0 X_end/(r3 + r7) at the
    inlet (pitfall P7: every unknown of order one). Each step solves the implicit
    trapezoidal (or implicit Euler) equations of all rows at once with ``pymrm.newton``.

    Parameters
    ----------
    p3, p7 : dict
        Constants of eqs 3 and 7 (values may be arrays over rows).
    CD0, CH0, CS0 : array
        Feed concentrations (kmol/m3), one per row.
    nH, fS : float or array
        H2 used and H2S released per HYD event: (2, 0) case a, (5, 1) case b.
    h2s_bed : bool
        False removes H2S production in the bed (a break row).
    hds : bool
        False switches eq 3 off (the closed-form check E13, with nH = 0).
    """

    NF = 5

    # codehealth: allow params -- rate-law inputs (constants, three concentrations, options)
    def __init__(self, p3, p7, CD0, CH0, CS0, *, nH=2.0, fS=0.0, h2s_bed=True, hds=True,
                 power3=2.0):
        self.p3, self.p7 = p3, p7
        self.CD0, self.CH0, self.CS0 = (np.atleast_1d(np.asarray(v, float)) for v in (CD0, CH0, CS0))
        self.nH, self.fS, self.h2s, self.hds, self.power3 = nH, fS, float(h2s_bed), float(hds), power3
        self.n = len(self.CD0)
        self.r3in, self.r7in = self._rates(0.0, self.CH0, self.CS0)

    def _rates(self, X, CH, CS):
        CD = self.CD0 * (1 - X)
        r3 = self.hds * rate(3, self.p3, CD, CH, CS, power3=self.power3)
        r7 = rate(7, self.p7, CD, CH, 0.0)
        return r3, r7

    def _rhs(self, X, Y, sref):
        CH, CS = Y[:, 0] * self.CH0, Y[:, 1] * self.CS0
        r3, r7 = self._rates(X, CH, CS)
        w = self.CD0 / (r3 + r7)
        return np.column_stack([-(2 * r3 + self.nH * r7) * w / self.CH0,
                                self.h2s * (r3 + self.fS * r7) * w / self.CS0,
                                r3 * w / self.CD0, r7 * w / self.CD0, w / sref])

    def _drhs(self, X, Y, sref):
        """d rhs / d Y per row by complex step: array (n, 5, 5); only the columns of
        C_H2 and C_H2S are nonzero."""
        out = np.zeros((self.n, self.NF, self.NF))
        for j in range(2):
            Yc = Y.astype(complex)
            Yc[:, j] += 1j * 1e-30
            out[:, :, j] = np.imag(self._rhs(X, Yc, sref)) / 1e-30
        return out

    def march(self, X_end, N, scheme="trapezoid", tol=1e-12):
        """March from X = 0 to ``X_end`` in ``N`` equal steps; returns secant over inlet
        ratios ``HDS``, ``HYD``, ``S`` (arrays over rows) and the Newton iteration count.

        Raises ``ValueError`` when the feed C_H2 is not above ``max(2, nH) X_end`` times the
        feed C_DBT (0 in place of 2 with ``hds=False``), and when the hydrogen is used up at the
        end of a step."""
        n, nf = self.n, self.NF
        h2_use = np.maximum(2.0 * self.hds, self.nH) * X_end * self.CD0
        if np.any(self.CH0 <= h2_use):
            raise ValueError(
                "hydrogen runs out: the feed C_H2 must exceed max(2, nH) X C_DBT,0 "
                f"= {np.max(h2_use / self.CH0):.3g} times the feed C_H2 for the largest row")
        sref = self.CD0 * X_end / (self.r3in + self.r7in)
        h = X_end / N
        theta = 0.5 if scheme == "trapezoid" else 1.0
        Y = np.zeros((n, nf))
        Y[:, 0] = Y[:, 1] = 1.0
        eye = sparse.eye_array(n * nf, format="csc")
        iters = 0
        for i in range(N):
            X0, X1 = i * h, (i + 1) * h
            F0 = self._rhs(X0, Y, sref)
            Yold = Y.copy()

            def fun(y, X1=X1, F0=F0, Yold=Yold):
                y = y.reshape(n, nf)
                g = y - Yold - h * ((1 - theta) * F0 + theta * self._rhs(X1, y, sref))
                # field coupling within each row: block diagonal, (n, 5) rows by (n, 5) columns
                dF = construct_coefficient_matrix(self._drhs(X1, y, sref),
                                                  shape=((n, nf, 1), (n, 1, nf)))
                return g.ravel(), eye - h * theta * dF

            res = newton(fun, (Yold + h * F0).ravel(), tol=tol)
            if not res.success:
                raise RuntimeError(f"newton failed at step {i}: {res.message}")
            iters += res.nit if hasattr(res, "nit") else 0
            Y = np.asarray(res.x).reshape(n, nf)
            if np.any(Y[:, 0] <= 0):
                raise ValueError(f"hydrogen runs out in the bed before X = {X1:.3g}")
        s = Y[:, 4] * sref
        qbp, qhy = Y[:, 2] * self.CD0, Y[:, 3] * self.CD0
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {"HDS": qbp / s / self.r3in, "HYD": qhy / s / self.r7in,
                   "S": (qhy / qbp) / (self.r7in / self.r3in)}
        out["iterations"] = iters
        return out

    def ivp(self, X_end, rtol):
        """The same equations by ``solve_ivp`` Radau (second route; shares the rhs, does not
        check the hydrogen)."""
        sref = self.CD0 * X_end / (self.r3in + self.r7in)
        y0 = np.zeros((self.n, self.NF))
        y0[:, 0] = y0[:, 1] = 1.0
        sol = solve_ivp(lambda X, y: self._rhs(X, y.reshape(self.n, self.NF), sref).ravel(),
                        (0.0, X_end), y0.ravel(), method="Radau", rtol=rtol, atol=rtol * 1e-3)
        if sol.status != 0:
            raise RuntimeError(sol.message)
        Y = sol.y[:, -1].reshape(self.n, self.NF)
        s = Y[:, 4] * sref
        qbp, qhy = Y[:, 2] * self.CD0, Y[:, 3] * self.CD0
        return {"HDS": qbp / s / self.r3in, "HYD": qhy / s / self.r7in,
                "S": (qhy / qbp) / (self.r7in / self.r3in)}


class PlugFlowCheckEq5(PlugFlowCheck):
    """``PlugFlowCheck`` with eq 5 in place of eq 3; ``p3`` holds the constants of eq 5.

    ``hds=False`` switches eq 5 off; ``power3`` belongs to eq 3 and is refused here."""

    # codehealth: allow params -- passes the arguments of PlugFlowCheck through
    def __init__(self, *args, half5=True, **kwargs):
        if "power3" in kwargs:
            raise TypeError("power3 is the exponent of eq 3; eq 5 does not use it")
        self.half5 = half5
        super().__init__(*args, **kwargs)

    def _rates(self, X, CH, CS):
        CD = self.CD0 * (1 - X)
        return (self.hds * rate(5, self.p3, CD, CH, CS, half5=self.half5),
                rate(7, self.p7, CD, CH, 0.0))
