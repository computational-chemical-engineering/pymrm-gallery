"""Thompson, Bi and Grace (1999) generalized bubbling/turbulent (GBT) fluidized-bed model, first and second order.

Equations as numbered in M. L. Thompson, H. Bi and J. R. Grace, Chem. Eng. Sci. 54 (1999) 2175-2185:
two pseudo-phases L and H, each axially dispersed (eqs 2, 3), Danckwerts inlet (eq 4) and zero-gradient outlet
(eq 5), outlet mixing (eq 1), the parameter averaging of eqs 27-30 with the probability of turbulent flow P_T(U),
and the closures of eqs 31-38. The single-phase limit (ADPFR, eqs 14-16) has a closed form.

Units are SI (m, s, kg, Pa s); concentrations are normalised by C_IN = 1, conversions are fractions.

Reaction (CHOSEN reading A): the rate per unit volume of phase j is k_r phi_j C (k_r per particle volume); reading B
uses k_r rho_S phi_j C and reading D k_r eps_j C. Every function takes the printed constants as one dictionary ``p``
(keys fkq, fPe, phiL0, fc, Dm, Dt, db, dp, Ms0, mu, rhos, rhog, g; Ht only for ``h_pe="Ht"``); its values may be numpy
arrays (rounding corners).

Routes: ``x_adpfr`` (Danckwerts closed form), ``two_phase_exact`` (the 4 x 4 linear system by eigenmodes, each mode
normalised at the end where it decays), ``TwoPhaseFV`` (pymrm, first order by one sparse solve, second order by
``pymrm.newton``) and ``two_phase_bvp`` (scipy ``solve_bvp``).
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy.sparse import csc_array, diags_array, eye_array, kron
from scipy.sparse.linalg import splu
from scipy.special import expit, gammainc, gammaln

from pymrm import (compute_boundary_values, construct_convflux_upwind, construct_div, construct_grad,
                   newton)




# codehealth: allow params -- printed constants, velocity, unprinted voidage and three documented reading switches
def closures(p, U, eps_mf, m=1.0, h_pe="bed", sc_sign=1.0):
    """Closures of eqs 31-37 and the bed height.

    Parameters
    ----------
    p : dict
        Printed constants (Table 2 and g), floats or broadcastable arrays. An optional key ``pe_mult`` multiplies
        the Peclet number everywhere (a defect for the break table; absent means 1).
    U : float or ndarray
        Superficial gas velocity [m/s].
    eps_mf : float or ndarray
        Voidage at minimum fluidization [-] (not printed; a page reading).
    m : float, optional
        Multiplier on the Peclet number of eq 37 (1 = as printed).
    h_pe : {"bed", "Ht", "Hmf"}, optional
        Which height enters the factor (H/D_t)^0.2854 of eq 37: the expanded bed height H (the paper's), the column
        height H_t (``p["Ht"]``, needed only for this reading), or the bed height at minimum fluidization
        phi H/(1 - eps_mf).
    sc_sign : float, optional
        Sign of the Sc exponent of eq 37 (+1 as printed; -1 is a defect).

    Returns
    -------
    dict
        Ar, nu (mu/(rho_G d_p)), Umf, ubinf (0.711 sqrt(g d_b)), eps, phi, Ac, phiH (phi H [m]), H [m], Sc, Pe, Dz
        [m2/s], Ub [m/s], kq [m/s], aI [1/m], Uc [m/s].
    """
    g = p["g"]
    Ar = p["dp"] ** 3 * p["rhog"] * (p["rhos"] - p["rhog"]) * g / p["mu"] ** 2       # Archimedes number
    nu = p["mu"] / (p["rhog"] * p["dp"])
    Umf = nu * (np.sqrt(27.2 ** 2 + 0.0408 * Ar) - 27.2)                            # eq 33
    ubinf = 0.711 * np.sqrt(g * p["db"])
    eps = 1.0 - (1.0 - eps_mf) / (1.0 + (U - Umf) / ubinf)                         # eq 32
    phi = 1.0 - eps
    Ac = np.pi * p["Dt"] ** 2 / 4.0
    phiH = (1.0 - p["fc"]) * p["Ms0"] / (p["rhos"] * Ac)                           # M_s = rho_S phi H A_c (p. 2179)
    H = phiH / phi
    Sc = p["mu"] / (p["rhog"] * p["Dm"])
    Hpe = p["Ht"] + 0.0 * H if h_pe == "Ht" else {"bed": H, "Hmf": phiH / (1.0 - eps_mf) + 0.0 * H}[h_pe]
    Pe = (m * p.get("pe_mult", 1.0) * p["fPe"] * Ar ** 0.32 * (p["Dt"] / p["dp"]) ** 0.02344 * Sc ** (-0.2317 * sc_sign)
          * (Hpe / p["Dt"]) ** 0.2854)                                               # eq 37
    Dz = U * H / Pe                                                                  # eq 37, Pe = U H / D_z
    Ub = (U - Umf) * (1.0 + ubinf / U)                                               # eq 34
    kq = p["fkq"] * (Umf / 3.0 + 2.0 * np.sqrt(p["Dm"] * eps_mf * Ub / (np.pi * p["db"])))   # eq 35
    aI = 6.0 / p["db"]                                                               # eq 36
    Uc = 0.57 * Ar ** 0.46 * nu                                                      # eq 31
    return dict(Ar=Ar, nu=nu, Umf=Umf, ubinf=ubinf, eps=eps, phi=phi, Ac=Ac, phiH=phiH, H=H, Sc=Sc, Pe=Pe, Dz=Dz,
                Ub=Ub, kq=kq, aI=aI, Uc=Uc)


def pt_gamma(U, mean=0.485, sd=0.2):
    """P_T(U) as the gamma CDF with the given mean and standard deviation (eqs 39, 40; regularised, no overflow)."""
    k = (mean / sd) ** 2
    theta = sd ** 2 / mean
    return gammainc(k, np.asarray(U, float) / theta)


def gamma_pdf(U, mean=0.485, sd=0.2):
    """Gamma density of U_c with the given mean and standard deviation, in log form [s/m]."""
    k = (mean / sd) ** 2
    theta = sd ** 2 / mean
    return np.exp((k - 1.0) * np.log(U) - U / theta - gammaln(k) - k * np.log(theta))


def pt_logistic(U, mean=0.485, sd=0.2):
    """Logistic P_T(U) with the given mean and the gamma's standard deviation (a sigmoid reading; expit, no overflow)."""
    s = sd * np.sqrt(3.0) / np.pi
    return expit((np.asarray(U, float) - mean) / s)


# codehealth: allow params -- the operating point (k_r, U, eps_mf, P_T) and three documented reading switches
def phases(p, kr, U, eps_mf, PT, m=1.0, rate="A", split="eq34"):
    """Phase parameters of eqs 27-30 and the allocation (eqs 7-13) at one velocity.

    Parameters
    ----------
    p : dict
        Printed constants.
    kr : float
        Rate constant k_r [1/s].
    U : float
        Superficial gas velocity [m/s].
    eps_mf : float
        Voidage at minimum fluidization.
    PT : float
        Probability of turbulent flow (0: G2PB, 1: ADPFR limit).
    m : float, optional
        Multiplier on eq 37's Peclet number.
    rate : {"A", "B", "D"}, optional
        Reaction basis (A CHOSEN: k_r phi_j; B: k_r rho_S phi_j; D: k_r eps_j).
    split : {"eq34", "Umf"}, optional
        L-phase gas velocity in the bubbling limit of eq 27: U_b of eq 34 (as printed), or the value that the gas
        balance gives with the dense phase at U_mf, (U - psi_H U_mf)/psi_L (not printed; eq 34 stays in eq 35).

    Returns
    -------
    dict
        Closures under ``c`` and uL, DL, phiL, psiL, psiH, phiH, uH, DH, epsL, epsH, KL, KH [1/s], rL, rH [1/s],
        qL, qH, H.
    """
    c = closures(p, U, eps_mf, m)
    DL = (1.0 - PT) * p["Dm"] + PT * c["Dz"]                                    # eq 28
    phiL = (1.0 - PT) * p["phiL0"] + PT * c["phi"]                              # eq 29
    psiL = (c["eps"] - eps_mf) / (1.0 - p["phiL0"] - eps_mf)                    # eq 30
    psiH = 1.0 - psiL                                                           # eq 7
    if split not in ("eq34", "Umf"):
        raise ValueError(f"unknown split reading {split!r}")
    uLB = c["Ub"] if split == "eq34" else (U - psiH * c["Umf"]) / psiL          # bubbling limit of u_L
    uL = (1.0 - PT) * uLB + PT * U                                              # eq 27
    phiH = (c["phi"] - psiL * phiL) / psiH                                      # solids volume balance
    uH = (U - psiL * uL) / psiH                                                 # gas flow balance (q_L + q_H = 1)
    epsL, epsH = 1.0 - phiL, 1.0 - phiH
    KL = c["kq"] * c["aI"] * epsL                                               # k_q a_I eps_L, eq 2
    KH = psiL / psiH * KL                                                       # eq 3
    if rate == "A":
        rL, rH = kr * phiL, kr * phiH
    elif rate == "B":
        rL, rH = kr * p["rhos"] * phiL, kr * p["rhos"] * phiH
    elif rate == "D":
        rL, rH = kr * epsL, kr * epsH
    else:
        raise ValueError(f"unknown rate reading {rate!r}")
    qL = psiL * uL / U                                                          # eq 9
    return dict(c=c, uL=uL, DL=DL, phiL=phiL, psiL=psiL, psiH=psiH, phiH=phiH, uH=uH, DH=c["Dz"], epsL=epsL,
                epsH=epsH, KL=KL, KH=KH, rL=rL, rH=rH, qL=qL, qH=1.0 - qL, H=c["H"])


# codehealth: allow params -- the operating point and the reading switches of closures()
def x_adpfr(p, kr, U, eps_mf, m=1.0, h_pe="bed", sc_sign=1.0):
    """Exit conversion of the ADPFR (eqs 14-16), first order, reading A: Danckwerts closed form.

    Written so that no exponential overflows: X = 1 - 4a exp(Pe(1 - a)/2) / ((1 + a)^2 - (1 - a)^2 exp(-a Pe)),
    a = sqrt(1 + 4 Da/Pe), Da = k_r phi H / U. Vectorised over arrays in ``p``, ``kr`` and ``eps_mf``.
    """
    c = closures(p, U, eps_mf, m, h_pe, sc_sign)
    return x_danckwerts(kr * c["phiH"] / U, c["Pe"])


def x_danckwerts(Da, Pe):
    """Danckwerts closed form X(Da, Pe) of a first-order axially dispersed plug flow (fraction)."""
    a = np.sqrt(1.0 + 4.0 * Da / Pe)
    return 1.0 - 4.0 * a * np.exp(0.5 * Pe * (1.0 - a)) / ((1.0 + a) ** 2 - (1.0 - a) ** 2 * np.exp(-a * Pe))


def _system_matrix(ph, kh_scale=1.0):
    """y' = A y for y = (C_L, C_L', C_H, C_H'), first order (eqs 2, 3)."""
    uL, DL, uH, DH, KL, KH = ph["uL"], ph["DL"], ph["uH"], ph["DH"], ph["KL"], ph["KH"] * kh_scale
    A = np.zeros((4, 4))
    A[0, 1] = 1.0
    A[1, 0], A[1, 1], A[1, 2] = (ph["rL"] + KL) / DL, uL / DL, -KL / DL
    A[2, 3] = 1.0
    A[3, 0], A[3, 2], A[3, 3] = -KH / DH, (ph["rH"] + KH) / DH, uH / DH
    return A


def two_phase_exact(ph, kh_scale=1.0):
    """Exact first-order solution of eqs 1-5 by eigenmodes.

    Each mode exp(lambda z) is normalised at the end where it decays (z = H for Re lambda > 0, else z = 0), so
    nothing overflows at |lambda| H of order 3e4 (the L-phase outlet layer when P_T = 0).

    Parameters
    ----------
    ph : dict
        Output of ``phases``.
    kh_scale : float, optional
        Factor on K_H (defect injection; 1 is the model).

    Returns
    -------
    dict
        ``X`` (exit conversion, eq 1), ``CL_H``, ``CH_H`` (outlet values), ``lam`` (eigenvalues [1/m]) and
        ``profile(z) -> (C_L, C_H)``.
    """
    H = ph["H"]
    lam, V = np.linalg.eig(_system_matrix(ph, kh_scale))
    zref = np.where(lam.real > 0.0, H, 0.0)

    def modes(z):
        z = np.atleast_1d(np.asarray(z, float))
        return V[None, :, :] * np.exp(lam[None, :] * (z[:, None] - zref[None, :]))[:, None, :]

    Y0, YH = modes(0.0)[0], modes(H)[0]
    M = np.array([ph["uL"] * Y0[0] - ph["DL"] * Y0[1],      # eq 4, L: u (C - C_IN) = D C'
                  ph["uH"] * Y0[2] - ph["DH"] * Y0[3],      # eq 4, H
                  YH[1], YH[3]])                            # eq 5: C' = 0 at z = H
    coef = np.linalg.solve(M, np.array([ph["uL"], ph["uH"], 0.0, 0.0], complex))
    yH = (YH @ coef).real
    X = 1.0 - (ph["qL"] * yH[0] + ph["qH"] * yH[2])          # eq 1

    def profile(z):
        y = (modes(z) @ coef).real
        return y[:, 0], y[:, 2]

    return dict(X=X, CL_H=yH[0], CH_H=yH[2], lam=lam, profile=profile)


class TwoPhaseFV:
    """Eqs 2-5 on a uniform cell grid with pymrm, state ``C`` of shape ``(n, 2)`` (height first, then L and H).

    Per phase: ``construct_convflux_upwind`` with the phase velocity (either sign), ``construct_div`` (``nu=0``,
    constant cross-section) of the face flux u C - D dC/dz with ``construct_grad``. Exchange and reaction are a
    per-cell 2 x 2 block. Inlet (eq 4) at z = 0 for both phases as the Robin condition u C - D dC/dz = u C_IN, so the
    face carries the total flux u C_IN for either sign of u; outlet (eq 5) dC/dz = 0 at z = H.

    Parameters
    ----------
    ph : dict
        Output of ``phases``.
    n : int
        Number of cells.
    inlet : {"danckwerts", "dirichlet"}, optional
        "dirichlet" (C = C_IN at z = 0) is a defect for the break table.
    exch_sqrt : float, optional
        Grid-dependent factor (1 + exch_sqrt / sqrt(n)) on K_L and K_H (defect; 0 is the model).
    rate2_scale : float, optional
        Factor on the second-order rate in this route only (defect; 1 is the model).
    single : bool, optional
        Solve the first-order system in single precision (defect; False is the model).
    """

    # codehealth: allow params -- phase parameters, grid size and four defect switches for the break table
    def __init__(self, ph, n, inlet="danckwerts", exch_sqrt=0.0, rate2_scale=1.0, single=False):
        self.ph, self.n, self.rate2_scale, self.single = ph, n, rate2_scale, single
        H = ph["H"]
        self.x_f = np.linspace(0.0, H, n + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])
        self.h = np.diff(self.x_f)
        self.u = np.array([ph["uL"], ph["uH"]])
        self.D = np.array([ph["DL"], ph["DH"]])
        self.r = np.array([ph["rL"], ph["rH"]])
        self.psi = np.array([ph["psiL"], ph["psiH"]])
        fe = 1.0 + exch_sqrt / np.sqrt(n)
        KL, KH = ph["KL"] * fe, ph["KH"] * fe
        self.S = np.array([[KL, -KL], [-KH, KH]])                     # exchange, sink form
        div = construct_div((n, 1), self.x_f, nu=0, axis=0)          # nu = 0: constant cross-section
        T = csc_array((2 * n, 2 * n))
        t = np.zeros((n, 2))
        self.bc = []
        for j in range(2):
            u, D = self.u[j], self.D[j]
            if inlet == "danckwerts":
                # z = 0, outward normal -z: D dC/dn + u C = u C_IN, i.e. u C - D dC/dz = u C_IN (eq 4, C_IN = 1)
                left = {"a": D, "b": u, "d": u * 1.0}
            else:
                left = {"a": 0.0, "b": 1.0, "d": 1.0}                     # C = C_IN (defect)
            right = {"a": 1.0, "b": 0.0, "d": 0.0}                        # z = H: dC/dz = 0 (eq 5)
            bc = (left, right)
            conv, conv_bc = construct_convflux_upwind((n, 1), self.x_f, self.x_c, bc, v=u, axis=0)
            grad, grad_bc = construct_grad((n, 1), self.x_f, self.x_c, bc, axis=0)
            E = csc_array(np.diag([1.0 - j, float(j)]))                  # selects phase j in the (n, 2) layout
            T = T + kron(div @ (conv - D * grad), E, format="csc")
            t[:, j] = (div @ (conv_bc - D * grad_bc)).toarray().ravel()
            self.bc.append(bc)
        self.T, self.t = T, t.ravel()
        self.lin = T + kron(eye_array(n, format="csc"), csc_array(self.S + np.diag(self.r)), format="csc")

    def solve(self):
        """First order: one sparse LU solve. Returns a ``FVSolution``."""
        lin = self.lin.astype(np.float32) if self.single else self.lin
        C = splu(lin).solve(-self.t.astype(lin.dtype)).astype(float).reshape(self.n, 2)
        return FVSolution(self, C, order=1, nit=0)

    def solve2(self, C0, tol=1e-10, maxfev=20):
        """Second order (rate r_j C_j^2, CHOSEN k_2 C_IN = k_r) by ``pymrm.newton`` with the exact Jacobian."""
        n = self.n
        TS = self.T + kron(eye_array(n, format="csc"), csc_array(self.S), format="csc")
        r2 = np.tile(self.r * self.rate2_scale, n)

        def fun(c):
            c = c.ravel()
            return TS @ c + self.t + r2 * c ** 2, TS + diags_array(2.0 * r2 * c, format="csc")

        res = newton(fun, np.asarray(C0, float).ravel(), tol=tol, maxfev=maxfev, stagnation=True)
        if not res.success:
            raise RuntimeError(f"newton did not converge: {res.message}")
        return FVSolution(self, res.x.reshape(n, 2), order=2, nit=int(res.nit))


class FVSolution:
    """Outlet values from ``compute_boundary_values`` under the solve's own bc, conversion and discrete balance."""

    def __init__(self, fv, C, order, nit):
        self.fv, self.C, self.order, self.nit = fv, C, order, nit
        out = []
        for j in range(2):
            vals = compute_boundary_values(C[:, j:j + 1], fv.x_f, fv.x_c, fv.bc[j])
            out.append(float(np.asarray(vals[2]).ravel()[0]))
        self.C_H = np.array(out)
        ph = fv.ph
        self.X = 1.0 - (ph["qL"] * out[0] + ph["qH"] * out[1])          # eq 1

    def companion(self):
        """|U(1 - C_out) - sum h (psi_L R_L + psi_H R_H)| / (U (1 - C_out)): the exchange cancels exactly."""
        fv, U = self.fv, self._U()
        rate = (fv.r * (fv.rate2_scale if self.order == 2 else 1.0))[None, :] * self.C ** self.order
        consumed = float(np.sum(fv.h[:, None] * fv.psi[None, :] * rate))
        return abs(U * self.X - consumed) / (U * self.X)

    def _U(self):
        ph = self.fv.ph
        return float(ph["psiL"] * ph["uL"] + ph["psiH"] * ph["uH"])


def two_phase_bvp(ph, order=1, tol=1e-8):
    """Eqs 1-5 by scipy ``solve_bvp`` (first or second order), a mesh refined geometrically into the L-phase outlet
    layer (width D_L/u_L). Returns the exit conversion; raises unless ``status == 0``."""
    H = ph["H"]
    uL, DL, uH, DH, KL, KH, rL, rH = (ph[k] for k in ("uL", "DL", "uH", "DH", "KL", "KH", "rL", "rH"))

    def f(z, y):
        CL, CH = y[0], y[2]
        return np.vstack([y[1], (uL * y[1] + rL * CL ** order + KL * (CL - CH)) / DL,
                          y[3], (uH * y[3] + rH * CH ** order - KH * (CL - CH)) / DH])

    def bc(ya, yb):
        return np.array([uL * (ya[0] - 1.0) - DL * ya[1], uH * (ya[2] - 1.0) - DH * ya[3], yb[1], yb[3]])

    layer = abs(DL / uL)
    zg = H - np.cumsum(np.geomspace(layer / 20.0, H / 50.0, 200))
    z = np.unique(np.concatenate([np.linspace(0.0, H, 201), zg[zg > 0.5 * H], [H]]))
    y0 = np.vstack([np.exp(-z), -np.exp(-z), np.exp(-z), -np.exp(-z)])
    sol = solve_bvp(f, bc, z, y0, tol=tol, max_nodes=500000)
    if sol.status != 0:
        raise RuntimeError(f"solve_bvp: {sol.message}")
    yH = sol.sol(H)
    return 1.0 - (ph["qL"] * yH[0] + ph["qH"] * yH[2])


# codehealth: allow params -- the operating point, the Peclet multiplier and the solver tolerance
def adpfr_bvp2(p, kr, U, eps_mf, m=1.0, tol=1e-10):
    """Second-order ADPFR (eqs 14-16 with rate k_r phi C^2) by scipy ``solve_bvp``; returns the exit conversion."""
    c = closures(p, U, eps_mf, m)
    H, Dz, rk = c["H"], c["Dz"], kr * c["phi"]
    sol = solve_bvp(lambda z, y: np.vstack([y[1], (U * y[1] + rk * y[0] ** 2) / Dz]),
                    lambda ya, yb: np.array([U * (ya[0] - 1.0) - Dz * ya[1], yb[1]]),
                    np.linspace(0.0, H, 401), np.vstack([np.full(401, 0.5), np.zeros(401)]), tol=tol,
                    max_nodes=200000)
    if sol.status != 0:
        raise RuntimeError(f"solve_bvp: {sol.message}")
    return 1.0 - float(sol.sol(H)[0])
