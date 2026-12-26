"""Kato and Wen's (1969) bubble assemblage model: compartment cascade, continuum limit and emulsion flow.

CGS units throughout, as in the paper (lengths cm, velocities cm/s, k and F_0 in 1/s). The published model is
a cascade of compartments one bubble diameter high (eqs 7-23 of the paper); with a first-order reaction the
exit concentration is a closed product. Its continuum limit is an exponential of an integral. The page's
extension gives the emulsion gas a superficial velocity u_e; for u_e < 0 that is a two-point problem with a
recirculation loop, solved here by finite volumes in pymrm (``ContinuumBed``) and by scipy ``solve_bvp``
(``x_ue_bvp``).

``rise_velocity`` and ``cloud_radius_exact`` are copied from page E1.2 (Davidson bubble), model.py, so that
this page imports nothing from another page.
"""

import math

import numpy as np
from scipy.integrate import quad, solve_bvp
from scipy.optimize import linprog
from scipy.sparse import bmat, csc_array, diags_array, kron
from scipy.sparse.linalg import splu
from pymrm import ConvFluxTVD, compute_boundary_values, construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots

G = 980.0        # cm/s^2, CHOSEN (not printed)
EPS_MF = 0.5     # CHOSEN (not printed); cancels in eqs 11-12, enters through u_mf/eps_mf


# --- copied from page E1.2 (Davidson bubble), model.py -------------------------------------------------------
def rise_velocity(d_b, c_ubr=0.711, g=G):
    """Single-bubble rise velocity ``c_ubr (g d_b)^(1/2)`` (Kato and Wen's eq 17 form) [cm/s].

    Parameters
    ----------
    d_b : float or numpy.ndarray
        Bubble diameter [cm].
    c_ubr : float, optional
        The printed coefficient 0.711.
    g : float, optional
        Gravitational acceleration [cm/s^2].
    """
    return c_ubr * np.sqrt(g * d_b)


def cloud_radius_exact(u_f, u_br, nu=2):
    """Closed-form cloud radius ratio R_c/R (Davidson), or nan when no cloud exists.

    Parameters
    ----------
    u_f : float
        Interstitial gas velocity in the emulsion, ``u_mf / eps_mf``.
    u_br : float
        Bubble rise velocity.
    nu : int, optional
        2 spherical, 1 circular.
    """
    if u_br <= u_f:
        return np.nan
    return ((u_br + nu * u_f) / (u_br - u_f)) ** (1.0 / (nu + 1))
# --------------------------------------------------------------------------------------------------------------


def check_slope(m, c_db=1.4):
    """Raise ``ValueError`` unless the growth slope m = c_db rho_p d_p u/u_mf is below 2.

    Eq 15 has a positive bubble-size ratio q = (2 + m)/(2 - m) only for m < 2; at and above 2 no march exists.
    """
    if np.any(np.asarray(m) >= 2.0):
        raise ValueError(f"m = {c_db:g} rho_p d_p u/u_mf = {np.max(m):.4g} is not below 2: eq 15 has no positive solution")


def check_reading_a(p, who):
    """Raise ``ValueError`` when ``p`` is a reading-E bed state (``bed_state(first_only=True)``).

    The continuum limit and the pymrm model hold D_0 = Delta h_1 (1 - m/2) fixed and have no first compartment
    of their own: they solve reading A only.
    """
    if "dh1" in p:
        raise ValueError(f"{who} solves reading A only; this bed state is reading E (first_only=True). "
                         "Pass bed_state(..., first_only=False) with dh1 = D_0/(1 - m/2) instead")


# codehealth: allow params -- one condition, its u/u_mf and Delta h_1, two CHOSEN values (eps_mf, g) and the printed constants each break row reaches
def bed_state(c, r, dh1=1.0, eps=EPS_MF, g=G, c11=11.0, cap=None, eq12_div=2.0, c_db=1.4, c_ub=0.711,
              first_only=False):
    """Bed state per unit area for one operating condition (eqs 7-12; p. 1359 for D_0).

    Parameters
    ----------
    c : dict
        ``dp`` [cm], ``rho`` [g/cm^3], ``umf`` [cm/s], ``Lmf`` [cm], ``k`` [1/s].
    r : float
        u/u_mf.
    dh1 : float or numpy.ndarray
        Height of the first compartment [cm]; D_0 = dh1 (1 - m/2).
    eps : float
        eps_mf (CHOSEN), enters through a = u_mf/eps_mf only.
    g : float
        Gravitational acceleration [cm/s^2].
    c11 : float
        Coefficient of eq 14, F_0 = c11/D_B [cm/s].
    cap : float or None
        Reading C: bubble size (and the mean of eq 10) capped at this diameter.
    eq12_div : float
        The 2 in the denominator of eq 12 (defect injection).
    c_db, c_ub : float
        Printed 1.4 (eq 7) and 0.711 (eq 8).
    first_only : bool
        Reading E: only the first compartment has height and bubble size ``dh1``; D_0 = 0 (eq 6 above the
        first compartment and in eq 10's mean bubble size). ``cascade(reading="E")`` reads ``p["dh1"]``.

    Returns
    -------
    dict
    """
    u = r * c["umf"]
    m = c_db * c["rho"] * c["dp"] * r
    check_slope(m, c_db)
    D0 = np.asarray(dh1, dtype=float) * (1.0 - m / 2.0)
    if first_only:
        D0 = np.zeros_like(D0)
    Dbar = m * c["Lmf"] / 2.0 + D0
    if cap is not None:
        Dbar = np.minimum(Dbar, cap)
    L = c["Lmf"] * (1.0 + (u - c["umf"]) / (c_ub * np.sqrt(g * Dbar)))
    out = dict(u=u, umf=c["umf"], m=m, D0=D0, Dbar=Dbar, L=L, Lmf=c["Lmf"], k=c["k"], a=c["umf"] / eps,
               d0=(L - c["Lmf"]) / L, Ltop=2.0 * L - c["Lmf"], g=g, c11=c11, cap=cap, eq12_div=eq12_div,
               c_ub=c_ub, q=(2.0 + m) / (2.0 - m))
    if first_only:
        out["dh1"] = np.asarray(dh1, dtype=float)
    if np.ndim(D0) == 0:
        out = {k_: (float(v) if isinstance(v, np.ndarray) else v) for k_, v in out.items()}
    return out


def delta(p, h):
    """Bubble gas fraction: eq 11 (h <= L_mf) and eq 12 above, as 1 - delta = (1 - eps)/(1 - eps_mf), at most 1."""
    h = np.asarray(h, dtype=float)
    up = p["d0"] + p["Lmf"] * (h - p["Lmf"]) / (p["eq12_div"] * p["L"] * (p["L"] - p["Lmf"]))
    return np.minimum(1.0, np.where(h <= p["Lmf"], p["d0"], up))


def bubble_size(p, h):
    """Eq 7 with the porous-plate D_0, capped at ``p['cap']`` under reading C [cm]."""
    D = p["m"] * np.asarray(h, dtype=float) + p["D0"]
    return D if p["cap"] is None else np.minimum(D, p["cap"])


def fractions(p, d, D):
    """Cloud and emulsion fractions per unit bed volume (eqs 17-19), the cloud capped at 1 - delta (CHOSEN).

    Raises when u_b <= u_mf/eps_mf (the paper excludes that range, p. 1355).
    """
    ub = rise_velocity(D, p["c_ub"], p["g"])
    if np.any(ub <= p["a"]):
        raise ValueError("u_b <= u_mf/eps_mf: the model does not apply (p. 1355)")
    phc = np.minimum(d * 3.0 * p["a"] / (ub - p["a"]), 1.0 - d)
    return phc, 1.0 - d - phc


def coefficients(p, h, xs=1.0):
    """Local delta, D_B, cloud and emulsion fractions and K' = c11 delta/D_B (times ``xs``) at heights h."""
    d, D = delta(p, h), bubble_size(p, h)
    phc, phe = fractions(p, d, D)
    return d, D, phc, phe, xs * p["c11"] * d / D


def rate(p, h):
    """Continuum loss rate r(h) [1/s] of the bubble-phase reactant at u_e = 0 (emulsion eliminated)."""
    d, D, phc, phe, K = coefficients(p, h)
    k = p["k"]
    with np.errstate(divide="ignore"):
        return k * phc + k * phe / (1.0 + k * phe / K)     # = K k phi_e/(K + k phi_e); K = inf: piston


def cloud_cap_height(p):
    """Height where the cloud fills the emulsion, the root of delta (u_b + 2a)/(u_b - a) = 1 (a kink of r).

    Returns 0 when the cap holds from the distributor; raises unless exactly one root.
    """
    def f(h):
        d, D = delta(p, h), bubble_size(p, h)
        ub = rise_velocity(D, p["c_ub"], p["g"])
        return float(d * (ub + 2.0 * p["a"]) / (ub - p["a"]) - 1.0)
    if f(0.0) >= 0.0:
        return 0.0
    res = find_roots(f, 0.0, p["Ltop"], n_scan=64, xtol=1e-14)
    if len(res["roots"]) != 1:
        raise ValueError(f"cloud cap: {res['message']}")
    return res["roots"][0]


def breakpoints(p):
    """Kinks of r(h): 0, L_mf, the cloud cap, the wall height under reading C, L_top (sorted, unique)."""
    pts = [0.0, p["Lmf"], cloud_cap_height(p), p["Ltop"]]
    if p["cap"] is not None:
        pts.append((p["cap"] - p["D0"]) / p["m"])
    return sorted({x for x in pts if 0.0 <= x <= p["Ltop"]})


def integral(p, f, epsrel=1e-13):
    """Quadrature of f over [0, L_top], one ``quad`` per segment between kinks."""
    b = breakpoints(p)
    return sum(quad(lambda h: float(f(h)), lo, hi, epsabs=0.0, epsrel=epsrel, limit=200)[0]
               for lo, hi in zip(b[:-1], b[1:]) if hi > lo)


def x_continuum(p):
    """Conversion of the continuum limit, 1 - exp(-int r dh/u), and the exponent (reading A only)."""
    check_slope(p["m"])
    check_reading_a(p, "x_continuum")
    ln_c = -integral(p, lambda h: rate(p, h)) / p["u"]
    return -math.expm1(ln_c), ln_c


# codehealth: allow params -- the bed state, the staging and three reading or defect switches of the printed procedure
def cascade(p, s=1, reading="A", plug=False, exchange_on="bubble", cloud_exp=1.0 / 3.0, cloud_replace=True,
            keep=False):
    """Compartment cascade at u_e = 0 (eqs 15-23, Table 5), vectorised over an array of D_0.

    Parameters
    ----------
    p : dict
        ``bed_state``; ``D0`` (and what depends on it) may be arrays.
    s : float
        Staging family (page construction): compartment height D_n/s with D_n the midpoint bubble size;
        s = 1 is Kato and Wen's.
    reading : {"A", "B", "E", "F"}
        E: first compartment ``p["dh1"]`` high with bubble size ``p["dh1"]``, later ones D_n = m h/(1 - m/2)
        (``bed_state(first_only=True)``). A: delta at the compartment midpoint, last compartment truncated at L_top (CHOSEN). B: delta_0 for
        every compartment starting below L_mf, the last compartment whole. F: compartment height = cloud
        diameter (Appendix).
    plug : bool
        Plug-flow compartments, exp(-R_n) in place of 1/(1 + R_n) (defect injection).
    exchange_on : {"bubble", "bubble_phase"}
        Volume F_on acts on: bubble gas (eq 21) or bubble plus cloud (defect injection).
    cloud_exp, cloud_replace : float, bool
        Reading F's cloud-diameter exponent and whether D_Bn is the midpoint formula (defect injection).
    keep : bool
        Also return the per-compartment arrays (scalar D_0 only).

    Returns
    -------
    dict
        ``x``, ``ln_c``, ``n`` (compartments), ``n_dense`` (ending at or below L_mf), ``ntu`` (sum K/u),
        ``k_ratio`` (K/(11 delta) over untruncated compartments, max and min), and the arrays when kept.
    """
    check_slope(p["m"])
    D0 = np.atleast_1d(np.asarray(p["D0"], dtype=float))
    Ltop = np.broadcast_to(p["Ltop"], D0.shape)
    shape = D0.shape
    h = np.zeros(shape)
    ln_c, ntu = np.zeros(shape), np.zeros(shape)
    n, n_dense = np.zeros(shape, int), np.zeros(shape, int)
    active = np.ones(shape, bool)
    kmax, kmin = -np.inf, np.inf
    rows = []
    dh1_e = np.broadcast_to(np.asarray(p["dh1"], dtype=float), shape) if reading == "E" else None
    pp = dict(p, D0=D0, d0=np.broadcast_to(p["d0"], shape), L=np.broadcast_to(p["L"], shape))
    m, k, u, a = p["m"], p["k"], p["u"], p["a"]
    err = np.seterr(divide="ignore", invalid="ignore")   # finished entries carry zeros; masked below
    while active.any():
        Dn = (m * h + D0) / (1.0 - m / (2.0 * s))
        if reading == "E":
            Dn = np.where(n == 0, dh1_e, Dn)
        if p["cap"] is not None:
            Dn = np.minimum(Dn, p["cap"])
        if reading == "F":
            ub = rise_velocity(Dn, p["c_ub"], p["g"])
            ratio = (ub + 2.0 * a) / (ub - a)
            dh = Dn * ratio ** cloud_exp
            if not cloud_replace:   # eqs 17-18 keep the compartment height in place of D_Bn
                Dn = dh
        else:
            dh = Dn / s
        last = h + dh >= Ltop * (1.0 - 1e-15)
        if reading != "B":
            dh = np.where(last, Ltop - h, dh)
        mid = h + dh / 2.0
        d = delta(pp, mid)
        if reading == "B":
            d = np.where(h < p["Lmf"], pp["d0"], d)
        phc, phe = fractions(p, d, Dn)
        K = p["c11"] * d * dh / Dn                    # F'_on V_bn = F_on x bubble gas volume (eq 21)
        if exchange_on == "bubble_phase":             # defect: F_on on V_bn (bubble plus cloud, eq 18)
            ubn = rise_velocity(Dn, p["c_ub"], p["g"])
            K = K * (ubn + 2.0 * a) / (ubn - a)
        Vc, Ve = phc * dh, phe * dh
        R = (k * Vc + K * k * Ve / (K + k * Ve)) / u
        step = R if plug else np.log1p(R)
        ln_c -= np.where(active, step, 0.0)
        ntu += np.where(active, K / u, 0.0)
        n += active
        n_dense += active & (h + dh <= p["Lmf"] * (1.0 + 1e-14))
        full = active & ~last & (d > 0)
        if full.any():
            kr = (K / (11.0 * d))[full]
            kmax, kmin = max(kmax, kr.max()), min(kmin, kr.min())
        if keep:
            rows.append(dict(h0=float(h[0]), dh=float(dh[0]), D=float(Dn[0]), delta=float(d[0]),
                             K_over_u=float(K[0] / u), R=float(R[0]), phc=float(phc[0]), phe=float(phe[0])))
        h = h + np.where(active, dh, 0.0)
        active &= ~last
    np.seterr(**err)
    sq = (lambda v: float(v[0])) if np.ndim(p["D0"]) == 0 else (lambda v: v)
    sqi = (lambda v: int(v[0])) if np.ndim(p["D0"]) == 0 else (lambda v: v)
    out = dict(x=sq(-np.expm1(ln_c)), ln_c=sq(ln_c), n=sqi(n), n_dense=sqi(n_dense), ntu=sq(ntu),
               k_ratio_max=kmax, k_ratio_min=kmin)
    if keep:
        out["rows"] = rows
    return out


# --- Table 4 audit (eq 7 against Cooke et al.'s bubble diameters as Kato and Wen print them) -------------------
# codehealth: allow params -- the printed inputs of eq 7 (u, u_mf, n_0) and its two constants (g, exponent)
def eq7_D0(u, umf, n0, g=G, expo=0.4):
    """Eq 7's perforated-plate D_0 = (6G/pi)^expo / g^(expo/2), G = (u - u_mf)/n_0 [cm]."""
    G_ = (u - umf) / n0
    return (6.0 * G_ / math.pi) ** expo / g ** (expo / 2.0)


def t4_lp(groups, objective, half=0.05):
    """Exact LP over A = 1.4 rho_p d_p (one value) and one intercept per group.

    Parameters
    ----------
    groups : list of (r, [(h, D_cal), ...])
        u/u_mf of each group and its rows; every D_B cal within +-half of its printed value.
    objective : (str, int, int)
        ("A" or "I", group index, +1 to maximise or -1 to minimise).

    Returns
    -------
    float or None
        The optimum, or None when the rows are infeasible.
    """
    nv = 1 + len(groups)
    A_ub, b_ub = [], []
    for gi, (r, rows) in enumerate(groups):
        for h, D in rows:
            row = np.zeros(nv)
            row[0], row[1 + gi] = r * h, 1.0
            A_ub += [row, -row]
            b_ub += [D + half, -(D - half)]
    kind, gi, sense = objective
    cvec = np.zeros(nv)
    cvec[0 if kind == "A" else 1 + gi] = -sense
    res = linprog(cvec, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(None, None)] * nv, method="highs")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"linprog: {res.message}")
    return float(res.x[0] if kind == "A" else res.x[1 + gi])


# --- Continuum model with an emulsion velocity, finite volumes in pymrm ----------------------------------------
def linear_upwind(normalized_c_c, normalized_x_c, normalized_x_d):
    """Unlimited linear-upwind correction in normalized-variable space (second order; defect injection).

    The face value is the linear extrapolation from the two upwind cells, linear in the state.
    """
    return normalized_c_c * (normalized_x_d / normalized_x_c - 1.0)


linear_upwind.derivative = lambda c, xc, xd: (xd / xc - 1.0) * np.ones_like(c)


# codehealth: allow params -- bed state, cell count and the CHOSEN grid rules (base, minimum per segment, one defect switch)
def xi_faces(p, n, base=100, min_cells=4, freeze_first=False):
    """Faces uniform in xi = ln(D_B/D_0) on [0, L_mf], [L_mf, h_cap], [h_cap, L_top] (CHOSEN grid).

    Cell counts are in proportion to each segment's xi-length at ``base`` cells (at least ``min_cells``
    each) and scaled by n/base, so the ladder n = base 2^j is nested. ``freeze_first`` keeps the first segment
    [0, L_mf] at its ``base``-cell faces on every level (defect injection: an error that does not refine).
    """
    m, D0 = p["m"], p["D0"]
    seg = [0.0, p["Lmf"], cloud_cap_height(p), p["Ltop"]]
    seg = sorted(set(seg))
    xi = np.log((m * np.array(seg) + D0) / D0)
    lens = np.diff(xi)
    cnt = np.maximum(min_cells, np.round(base * lens / lens.sum())).astype(int)
    cnt[np.argmax(cnt)] += base - cnt.sum()
    cnt = cnt * n // base
    if cnt.sum() != n:
        raise ValueError("n must be base times a power of two")
    xf = [np.array([0.0])]
    for x0, x1, c_ in zip(xi[:-1], xi[1:], cnt):
        xf.append(D0 * np.expm1(np.linspace(x0, x1, c_ + 1)[1:]) / m)
    f = np.concatenate(xf)
    f[-1] = p["Ltop"]
    if freeze_first and n > base:
        j = n // base
        f = np.concatenate([f[:cnt[0] + 1:j], f[cnt[0] + 1:]])
    return f


def _unit(i, j):
    """2 x 2 matrix with a one at (i, j): places a per-cell field on the (n, 2) layout through kron."""
    E = np.zeros((2, 2))
    E[i, j] = 1.0
    return E


class ContinuumBed:
    """Bubble and emulsion phases along the height, finite volumes, one sparse solve.

    The state is ``C`` of shape ``(n, 2)``: height first, then (bubble phase, emulsion). The bubble phase
    (bubble plus cloud) moves up at u - u_e, the emulsion at u_e (both superficial, CHOSEN closure). Per unit
    volume they exchange K'(C_b - C_e) with K' = 11 delta/D_B and react at k phi_c C_b and k phi_e C_e. At
    u_e = 0 the emulsion rows are algebraic. At u_e < 0 the emulsion enters at the top with the gas leaving
    there and leaves at the distributor into the bubble inlet: two inlet unknowns (bottom, top) enter through
    ``shapes_d`` with two mixing rows (the loop of page E2.1).

    Parameters
    ----------
    p : dict
        ``bed_state`` (scalar D_0).
    n : int
        Number of cells (100 times a power of two).
    ue_rel : float
        u_e/u_mf.
    exchange_scale : float
        Multiplies K' (defect injection, this route only).
    exchange_asym : float
        Multiplies K' in the emulsion rows only (defect injection: breaks the balance).
    freeze_first : bool
        Passed to ``xi_faces`` (defect injection).
    tvd : bool
        Linear-upwind (second-order) fluxes for the bubble phase through ``ConvFluxTVD`` with an unlimited
        limiter, solved by ``newton`` (defect injection: raises the order).
    """

    # codehealth: allow params -- bed state, cells, u_e and four defect switches of this route
    def __init__(self, p, n, ue_rel=0.0, exchange_scale=1.0, exchange_asym=1.0, tvd=False, freeze_first=False):
        check_slope(p["m"])
        check_reading_a(p, "ContinuumBed")
        self.p, self.tvd = p, tvd
        self.ue = ue_rel * p["umf"]
        self.vb, self.ve = p["u"] - self.ue, self.ue
        if self.vb <= 0.0:
            raise ValueError("bubble phase must move up")
        self.x_f = xi_faces(p, n, freeze_first=freeze_first)
        self.n = n = len(self.x_f) - 1
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        self.dz = np.diff(self.x_f)
        d, D, self.phc, self.phe, K = coefficients(p, self.x_c, exchange_scale)
        self.K = K
        k = p["k"]
        # per-cell 2x2 source blocks: rows (bubble, emulsion), columns (C_b, C_e); kron puts each coefficient
        # field on its (row, column) position of the (n, 2) layout
        blocks = {(0, 0): -K - k * self.phc, (0, 1): K,
                  (1, 0): exchange_asym * K, (1, 1): -exchange_asym * K - k * self.phe}
        self.S = sum(kron(diags_array(v, format="csc"), csc_array(_unit(i, j)), format="csc")
                     for (i, j), v in blocks.items())
        self._build_operators()

    def _build_operators(self):
        n, N = self.n, 2 * self.n
        self.div = construct_div((n, 1), self.x_f, nu=0, axis=0)      # nu = 0: constant cross-section
        inlet = {"a": 0.0, "b": 1.0, "d": 1.0}    # C = C_inlet; d = 1 multiplies the inlet unknown (shapes_d)
        out = {"outflow": True}                   # material leaves; the face carries the cell value
        T = csc_array((N, N))
        self.col_in, self.col_top = np.zeros((n, 2)), np.zeros((n, 2))
        self.bc = [None, None]
        for kph, v in enumerate((self.vb, self.ve)):
            if v == 0.0:
                continue                          # u_e = 0: emulsion rows algebraic
            if v > 0:
                bc, shapes_d = (inlet, out), ((1,), None)     # enters at h = 0: C(0) = C_in
            else:
                bc, shapes_d = (out, inlet), (None, (1,))     # enters at h = L_top: C(L_top) = C_top
            conv, b0, b1 = construct_convflux_upwind((n, 1), self.x_f, self.x_c, bc=bc, v=v, axis=0,
                                                     shapes_d=shapes_d)
            E = np.zeros((2, 2))
            E[kph, kph] = 1.0
            T_k = kron(self.div @ conv, csc_array(E), format="csc")
            if kph == 0:
                self.T_b = T_k                    # bubble convection alone (replaced under tvd)
            T = T + T_k
            col = (self.div @ (b0 if v > 0 else b1)).toarray().ravel()
            (self.col_in if v > 0 else self.col_top)[:, kph] = col
            self.bc[kph] = bc
        self.T = T
        if self.tvd:
            self.tvd_b = ConvFluxTVD((n, 1), self.x_f, self.x_c, bc=self.bc[0], tvd_limiter=linear_upwind, axis=0,
                                     shapes_d=((1,), None))

    def _system(self):
        """Linear system over [C (2n), C_in, C_top]: transport - sources, and the two inlet rows."""
        n, N, p = self.n, 2 * self.n, self.p
        M = self.T - self.S
        cin = csc_array(self.col_in.reshape(N, 1))
        ctop = csc_array(self.col_top.reshape(N, 1))
        r_in, r_top = np.zeros((1, N)), np.zeros((1, N))
        rhs = np.zeros(N + 2)
        if self.ve < 0:     # loop: (u - u_e) C_in = u * 1 + |u_e| C_e(0); C_top = C_b(L_top)
            r_in[0, 1] = -abs(self.ve)
            a_in, rhs[N] = self.vb, p["u"]
            r_top[0, N - 2] = -1.0
            a_top = 1.0
        else:               # both inlets carry the feed; no top inlet
            a_in, rhs[N] = 1.0, 1.0
            a_top, rhs[N + 1] = 1.0, 0.0
        K = bmat([[M, cin, ctop],
                  [csc_array(r_in), csc_array([[a_in]]), None],
                  [csc_array(r_top), None, csc_array([[a_top]])]], format="csc")
        return K, rhs

    def solve(self):
        """Solve and return ``ContinuumSolution``."""
        K, rhs = self._system()
        if not self.tvd:
            x = splu(K).solve(rhs)
            self.nit = 0
        else:
            n, N = self.n, 2 * self.n
            x0 = splu(K).solve(rhs)       # the upwind solution as the initial guess
            zc, zr, z1 = csc_array((N, 1)), csc_array((1, N)), csc_array((1, 1))

            def embed(A, col):
                """(N + 2)-square system matrix with A on the state block and col in the C_in column."""
                return bmat([[A, col, zc], [zr, z1, z1], [zr, z1, z1]], format="csc")
            colb = csc_array((self.col_in * [1.0, 0.0]).reshape(N, 1))
            K_lin = K - embed(self.T_b, colb)       # K without the upwind bubble convection
            Eb = csc_array(_unit(0, 0))

            def fun(xx):
                C = xx[:N].reshape(n, 2)
                flux, jac, jl, _ = self.tvd_b(C[:, :1], self.vb, d=(xx[N:N + 1], None))
                res = K_lin @ xx - rhs
                res[0:N:2] += (self.div @ flux).ravel()
                Jb = embed(kron(self.div @ jac, Eb, format="csc"),
                           csc_array(kron(self.div @ jl, csc_array([[1.0], [0.0]]), format="csc")))
                return res, K_lin + Jb

            sol = newton(fun, x0, tol=1e-12, maxfev=20)
            if not sol.success:
                raise RuntimeError(f"newton: {sol.message}")
            x, self.nit = sol.x, sol.nit
        return ContinuumSolution(self, x)


class ContinuumSolution:
    """Result of ``ContinuumBed.solve``: profiles, exit concentration from the outlet faces, balance."""

    def __init__(self, bed, x):
        n, N, p = bed.n, 2 * bed.n, bed.p
        self.bed, self.C, self.c_in, self.c_top = bed, x[:N].reshape(n, 2), float(x[N]), float(x[N + 1])
        inlet, out = bed.bc[0]
        _, _, top_b, _ = compute_boundary_values(self.C[:, :1], bed.x_f, bed.x_c, ({**inlet, "d": self.c_in}, out))
        self.cb_top = float(np.ravel(top_b)[0])
        if bed.ve > 0:
            inlet_e, out_e = bed.bc[1]
            _, _, top_e, _ = compute_boundary_values(self.C[:, 1:], bed.x_f, bed.x_c, ({**inlet_e, "d": 1.0}, out_e))
            self.c_out = (bed.vb * self.cb_top + bed.ve * float(np.ravel(top_e)[0])) / p["u"]
        else:
            self.c_out = self.cb_top
        self.x = 1.0 - self.c_out

    def companion(self):
        """|u (1 - C_out) - k sum(phi_c C_b + phi_e C_e) dh| / (u (1 - C_out)), from the same cell values."""
        b, p = self.bed, self.bed.p
        consumed = p["k"] * float(((b.phc * self.C[:, 0] + b.phe * self.C[:, 1]) * b.dz).sum())
        lost = p["u"] * (1.0 - self.c_out)
        return abs(lost - consumed) / lost


# codehealth: allow params -- bed state, u_e, solver tolerance, a one-route defect and the initial mesh size
def x_ue_bvp(p, ue_rel, tol=1e-9, exchange_scale=1.0, nodes=400):
    """The continuum model with emulsion velocity by scipy ``solve_bvp`` (independent route).

    Returns
    -------
    float
        Conversion; raises unless the solver reports status 0.
    """
    check_slope(p["m"])
    check_reading_a(p, "x_ue_bvp")
    ue = ue_rel * p["umf"]
    vb, k = p["u"] - ue, p["k"]
    Ltop = p["Ltop"]

    def fun(h, y):
        d, D, phc, phe, K = coefficients(p, h, exchange_scale)
        ex = K * (y[0] - y[1])
        return np.vstack([(-ex - k * phc * y[0]) / vb, (ex - k * phe * y[1]) / ue])

    def bc(ya, yb):
        if ue > 0:
            return np.array([ya[0] - 1.0, ya[1] - 1.0])
        return np.array([vb * ya[0] - p["u"] - abs(ue) * ya[1], yb[1] - yb[0]])

    h = np.unique(np.concatenate([np.linspace(0.0, Ltop, nodes), np.array(breakpoints(p))]))
    cb = np.exp(-np.concatenate([[0.0], np.cumsum(np.diff(h) * rate(p, 0.5 * (h[1:] + h[:-1])))]) / p["u"])
    d, D, phc, phe, K = coefficients(p, h, exchange_scale)
    ce = K * cb / (K + k * phe)
    sol = solve_bvp(fun, bc, h, np.vstack([cb, ce]), tol=tol, max_nodes=2_000_000)
    if sol.status != 0:
        raise RuntimeError(f"solve_bvp: {sol.message}")
    yb = sol.y[:, -1]
    c_out = (vb * yb[0] + ue * yb[1]) / p["u"] if ue > 0 else yb[0]
    return 1.0 - c_out
