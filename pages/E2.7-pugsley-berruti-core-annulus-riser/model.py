"""Pugsley and Berruti (1996) core-annulus riser model, with the 1989 model of Berruti and Kalogerakis.

Fully developed zone (P96 eqs 1a, 1b, 3-10, 22-26) in closed form at a given core radius; the same quantities by
quadrature of the radial profiles (a second route); eq 11 of Patience and Chaouki as P96 prints it; the 1989
core-annulus model (B89 eqs 1-8) in closed form; the acceleration zone (P96 eqs 27-35) as a free-length problem,
solved by shooting (scipy DOP853 and a root on the length) and by pymrm finite volumes with the length as one extra
Newton unknown. SI units throughout. No plotting and no data loading.
"""
import itertools
import math

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar

from pymrm import construct_convflux_upwind, construct_div, newton
from pymrm.checks import find_roots

G = 9.81        # m/s2, CHOSEN (P96 lists g without a value)
RHO_G = 1.2     # kg/m3, CHOSEN (air at ambient); enters only g' = g (rho_s - rho_g)/rho_s under eq 30
MU_G = 1.8e-5   # Pa s, CHOSEN; cancels under eq 30
M_EXP = 5.0     # exponent m of eq 8 (P96 symbols list, p. 67)
EPS_B = 0.85    # base voidage held constant (P96 p. 67)


def j_closed():
    """J = int_0^1 2t (1 - t^5)/(1 - t^2) dt for m = 5, in closed form: 46/15 - 2 ln 2."""
    return 46.0 / 15.0 - 2.0 * math.log(2.0)


def j_quad(m=M_EXP):
    """J(m) = int_0^1 2t (1 - t^m)/(1 - t^2) dt by adaptive quadrature (the integrand tends to m at t = 1)."""
    return quad(lambda t: 2 * t * (1 - t ** m) / (1 - t * t) if t < 1 else m, 0, 1, epsabs=0, epsrel=1e-13)[0]


def ugc_of(U, phi, x, ugc):
    """Average core gas velocity under a reading of eq 6: 'div' U/phi (as printed), 'mul' U phi, 'none' U, 'x' U/x."""
    return {"div": U / phi, "mul": U * phi, "none": U, "x": U / x}[ugc]


def developed(U, Gs, rhos, Dt, Vt, x, eq="1b", basis="literal", ugc="div", m=M_EXP):
    """P96 fully developed zone at the core radius x = r_c/R, in closed form.

    Parameters
    ----------
    U, Gs, rhos, Dt, Vt : float
        Superficial gas velocity [m/s], net solids flux [kg/(m2 s)], particle density [kg/m3], riser diameter [m],
        terminal velocity [m/s].
    x : float
        Core radius over riser radius (printed, never solved: eq 17 needs the unprinted f_w). Below
        (2/(m + 2))^(1/m), 0.778 for m = 5, eq 9 gives no positive ``a`` and the function raises.
    eq : {'1b', '1a'}
        Slip-factor correlation (eq 1b: 5.6/Fr^2; eq 1a: 5.6/Fr).
        The paper proposes eq 1b for risers wider than 0.25 m at U_o below 5 m/s (p. 59).
    basis : {'literal', 'consistent'}
        G_c in eqs 24-26: 'literal' the core-area average of eq 8 ("in the same way" as eq 22), 'consistent' the
        core flux per unit riser area, the basis on which eq 25 is a mass balance.
        Only 'consistent' closes the mass balance; the default 'literal' is the basis that reproduces the printed
        0.33 m/s and, in a model of your own, overstates the annulus velocity and the downflow.
    ugc : {'div', 'mul', 'none', 'x'}
        Reading of eq 6 (see :func:`ugc_of`).
    m : float
        Exponent of eq 8.

    Returns
    -------
    dict
        phi, Fr, Frt, psi, eps, Vp, a, B, Ugc, V0, epsc, eps_rc, Gcr, Gc, Ga, epsa, Vpc, Vpa (downward magnitude).
        The state is not checked: ``Vpa`` must be positive, and ``epsa`` must lie below ``epsc`` and above the
        voidage of a settled bed.
    """
    if (m + 2.0) * x ** m <= 2.0:
        raise ValueError(f"r_c/R = {x:.4g}: eq 9 has no positive a at or below {(2.0 / (m + 2.0)) ** (1.0 / m):.4g}")
    phi = x * x
    Fr = U / math.sqrt(G * Dt)
    Frt = Vt / math.sqrt(G * Dt)
    psi = 1.0 + 5.6 / (Fr if eq == "1a" else Fr ** 2) + 0.47 * Frt ** 0.41      # eq 1a or 1b
    eps = U * rhos / (Gs * psi + U * rhos)                                        # eq 3
    Vp = Gs / (rhos * (1.0 - eps))                                                # eq 4
    a = (m + 2.0) / ((m + 2.0) * x ** m - 2.0)                                    # eq 9 inverted
    J = j_closed() if m == 5.0 else j_quad(m)
    B = Gs * a * x ** m * J / rhos                     # eqs 5, 8, 10, 22: 1 - eps_c = B / V0
    Ugc = ugc_of(U, phi, x, ugc)                                                  # eq 6
    b = 1.5 * Ugc + B - Vt                             # eq 7 with eps_c = 1 - B/V0: V0^2 - b V0 - Vt B = 0
    V0 = 0.5 * (b + math.sqrt(b * b + 4.0 * Vt * B))
    epsc = 1.0 - B / V0
    eps_rc = 1.0 - Gs * a * m * x ** m / (2.0 * rhos * V0)     # eq 10 at r = r_c (finite limit of 0/0)
    Gcr = Gs * (phi + 2.0 * phi * (1.0 - x ** m) / ((m + 2.0) * x ** m - 2.0))   # eq 8 over the core, per riser area
    Gc = Gcr / phi if basis == "literal" else Gcr
    epsa = (phi * epsc - eps) / (phi - 1.0)                                       # eq 23
    Vpc = Gc / (rhos * (1.0 - epsc) * phi)                                        # eq 24
    Ga = Gc - Gs                                                                  # eq 25
    Vpa = Ga / (rhos * (1.0 - epsa) * (1.0 - phi))                                # eq 26
    return dict(phi=phi, Fr=Fr, Frt=Frt, psi=psi, eps=eps, Vp=Vp, a=a, B=B, Ugc=Ugc, V0=V0, epsc=epsc,
                eps_rc=eps_rc, Gcr=Gcr, Gc=Gc, Ga=Ga, epsa=epsa, Vpc=Vpc, Vpa=Vpa, Gs=Gs, rhos=rhos, U=U, Vt=Vt)


def developed_quadrature(U, Gs, rhos, Dt, Vt, x, m=M_EXP, ugc="div", tol=1e-15, maxit=200):
    """The developed-zone core averages by quadrature of the radial profiles (second route, no closed form).

    G_c per riser area by quadrature of eq 8 over the core; eps_c and V0 by a fixed point on eqs 5, 7, 10 and 22,
    each average a quadrature of the local voidage. Returns Gcr, Gfull (eq 8 over the whole section), epsc, V0.
    """
    R = Dt / 2.0
    rc = x * R
    a = (m + 2.0) / ((m + 2.0) * x ** m - 2.0)

    def Gr(r):
        return Gs * (a * (1.0 - (r / R) ** m) + 1.0 - m * a / (m + 2.0))           # eq 8

    Gfull = quad(lambda r: 2 * r * Gr(r), 0, R, epsabs=0, epsrel=1e-13)[0] / R ** 2
    Gcr = quad(lambda r: 2 * r * Gr(r), 0, rc, epsabs=0, epsrel=1e-13)[0] / R ** 2
    Ugc = ugc_of(U, x * x, x, ugc)
    eps_avg = U * rhos / (Gs * (1.0 + 5.6 / (U / math.sqrt(G * Dt)) ** 2 + 0.47 * (Vt / math.sqrt(G * Dt)) ** 0.41)
                          + U * rhos)
    epsc = eps_avg
    for _ in range(maxit):
        V0 = 1.5 * Ugc / epsc - Vt                                                   # eq 7

        def eps_r(s):                                                                # eq 10 with eq 5, s = r/R
            return 1.0 - Gr(s * R) / (rhos * V0 * (1.0 - (s / x) ** 2))

        new = quad(lambda s: 2 * s * eps_r(s), 0, x * (1 - 1e-15), epsabs=0, epsrel=1e-13, limit=200)[0] / x ** 2
        done = abs(new - epsc) < tol
        epsc = new
        if done:
            break
    else:
        raise RuntimeError("fixed point on eqs 5, 7, 10, 22 did not converge")
    return dict(Gcr=Gcr, Gfull=Gfull, epsc=epsc, V0=1.5 * Ugc / epsc - Vt)


def corners(centres, halves):
    """Every rounding corner: each input at its printed value plus or minus half a unit (2^k dicts)."""
    keys = list(centres)
    for sg in itertools.product((-1, 1), repeat=len(keys)):
        yield {k: centres[k] + s * halves[k] for k, s in zip(keys, sg)}


def x11(U, Gs, rhos, Dt, expf=0.083):
    """Core radius r_c/R from eq 11 (Patience and Chaouki, as P96 prints it): phi_g = 1/(1 + 1.1 Fr (G_s/(rho_s U))^(0.083 Fr))."""
    Fr = U / math.sqrt(G * Dt)
    return math.sqrt(1.0 / (1.0 + 1.1 * Fr * (Gs / (rhos * U)) ** (expf * Fr)))


def b89(Gs, U, rhos, Ut, eps_avg, eps_mf, reading="A", frac=1.0):
    """Berruti and Kalogerakis (1989) eqs 1-8 at one height, in closed form.

    The annulus holds solids at frac (1 - eps_mf) moving down at U_t; reading 'A' takes eq 7 as printed, 'B' with the
    1/eps_c of eq 4. Returns epsc, x2 = (r_c/R)^2, x, W (downward annulus flux per riser area), ann = 1 - x2.
    """
    ha = frac * (1.0 - eps_mf)
    K = (Gs + rhos * Ut * (1.0 - eps_avg)) / (rhos * U)
    hc = K if reading == "A" else K / (1.0 + K)
    x2 = (ha - (1.0 - eps_avg)) / (ha - hc)                                          # eq 8
    W = rhos * Ut * (1.0 - x2) * ha                                                   # eq 6
    return dict(epsc=1.0 - hc, x2=x2, x=math.sqrt(x2), W=W, ann=1.0 - x2)


class AccelZone:
    """P96 acceleration zone (eqs 27-35) on xi = z/L, for one developed state.

    dV/dxi = L a(V_sl)/V, a = 3/4 C_d rho_g V_sl^2/(d_p rho_s) - g', V_sl = U_gc/eps'_c - V,
    eps'_c = 1 - G'_c(xi)/(rho_s V), G'_c from eqs 31-33, V(0) = G'_c(0)/(rho_s (1 - eps_b)); the free length L
    makes V(1) = V_pc - tol2 (Fig. 1). With C_d = K/Re_p^0.6 and K from eq 30 at the developed slip, a(V_sl) =
    g'[(V_sl/V_sl,dev)^1.4 - 1], so d_p and mu_g cancel; drag='eq28' takes C_d = 18.5/Re_p^0.6 instead.

    Parameters
    ----------
    d : dict
        Output of :func:`developed`.
    eps_b, rho_g, mu_g, d_p : float
        Base voidage, gas density and viscosity, particle diameter.
    drag : {'eq30', 'eq28'}
    vsd : float or None
        Slip at which eq 30 calibrates K (None: the developed slip, as printed).
    g : float
        Acceleration of gravity (the identity L g' = constant is tested by changing it).
    rho_buoy : float or None
        Gas density in the buoyancy terms (rho_s - rho_g) of eqs 27 and 30 (None: rho_g); 0 drops buoyancy.
    """

    def __init__(self, d, eps_b=EPS_B, rho_g=RHO_G, mu_g=MU_G, d_p=120e-6, drag="eq30", vsd=None, g=G,
                 rho_buoy=None):
        self.d = d
        self.eps_b, self.rho_g, self.mu_g, self.d_p, self.drag = eps_b, rho_g, mu_g, d_p, drag
        self.rhos, self.phi, self.Ugc = d["rhos"], d["phi"], d["Ugc"]
        rb = rho_g if rho_buoy is None else rho_buoy             # gas density in the buoyancy (rho_s - rho_g)
        self.gp = g * (self.rhos - rb) / self.rhos
        self.vsd = d["Ugc"] / d["epsc"] - d["Vpc"] if vsd is None else vsd
        Re_d = rho_g * self.vsd * d_p / mu_g
        self.K = 4 * g * (self.rhos - rb) * d_p * Re_d ** 0.6 / (3 * rho_g * self.vsd ** 2)     # eq 30
        self.Vpc = d["Vpc"]
        self.V00 = self.gcp(0.0) / (self.rhos * (1.0 - eps_b))

    def gcp(self, xi):
        """Core solids flux per unit core area, eqs 31-33."""
        d = self.d
        epsa_p = self.eps_b + (d["epsa"] - self.eps_b) * xi                       # eq 31
        return (d["Gs"] + d["Vpa"] * self.rhos * (1.0 - epsa_p) * (1.0 - self.phi)) / self.phi

    def accel(self, vsl):
        """Particle acceleration a(V_sl) of eq 27 and its derivative in V_sl."""
        Re_p = self.rho_g * vsl * self.d_p / self.mu_g
        with np.errstate(invalid="ignore", divide="ignore"):   # V_sl <= 0 (trial iterates only): nan, rejected
            Cd = (self.K if self.drag == "eq30" else 18.5) / Re_p ** 0.6            # eq 29 or eq 28
            drag = 0.75 * Cd * self.rho_g * vsl ** 2 / (self.d_p * self.rhos)
        return drag - self.gp, 1.4 * drag / vsl

    def rhs(self, xi, V, L):
        """dV/dxi and its derivative in V (eqs 27, 33, 35)."""
        g = self.gcp(xi)
        eps_c = 1.0 - g / (self.rhos * V)
        vsl = self.Ugc / eps_c - V
        a, da = self.accel(vsl)
        dvsl = -self.Ugc / eps_c ** 2 * g / (self.rhos * V ** 2) - 1.0
        return L * a / V, L * (da * dvsl / V - a / V ** 2)

    # ---------------------------------------------------------------- route A: shooting
    def solve_ivp(self, L):
        """V(xi) for a given length by DOP853 (rtol 1e-12, atol 1e-14)."""
        s = solve_ivp(lambda xi, y: [self.rhs(xi, y[0], L)[0]], (0.0, 1.0), [self.V00], method="DOP853",
                      rtol=1e-12, atol=1e-14, dense_output=True)
        if s.status != 0:
            raise RuntimeError(f"solve_ivp: {s.message}")
        return s

    def shoot(self, L):
        """V(1) - V_pc at length L."""
        return float(self.solve_ivp(L).y[0, -1] - self.Vpc)

    def length(self, tol2, guess=None, L0=0.005, grow=2.0, Lmax=50.0):
        """Free length with V(1) = V_pc - tol2: a bracket (within 2 % of guess, else by doubling L from L0), then
        exactly one root on it by find_roots."""
        f = lambda L: self.shoot(L) + tol2                                            # noqa: E731
        if guess is not None and f(0.98 * guess) < 0 < f(1.02 * guess):
            r = find_roots(f, 0.98 * guess, 1.02 * guess, n_scan=3, xtol=1e-14)
            if len(r["roots"]) == 1:
                return r["roots"][0]
        lo = L0
        if not f(lo) < 0:
            raise RuntimeError("V(1) already reaches V_pc - tol2 at the smallest length")
        hi = lo * grow
        while f(hi) < 0:
            lo, hi = hi, hi * grow
            if hi > Lmax:
                raise RuntimeError("no crossing below Lmax")
        r = find_roots(f, lo, hi, n_scan=3, xtol=1e-14)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"expected one crossing in [{lo}, {hi}]: {r['message']}")
        return r["roots"][0]

    def overshoot(self, L_root, Lmax=8.0, n_scan=16):
        """Largest V(1) - V_pc over L >= L_root: geometric scan of [L_root, Lmax], refined by a bounded maximum."""
        Ls = np.geomspace(L_root, Lmax, n_scan)
        f = np.array([self.shoot(L) for L in Ls])
        j = int(np.argmax(f))
        if j in (0, n_scan - 1):
            raise RuntimeError("the largest overshoot lies at an end of the scan")
        r = minimize_scalar(lambda L: -self.shoot(L), bounds=(Ls[j - 1], Ls[j + 1]), method="bounded",
                            options=dict(xatol=1e-9))
        return -r.fun, r.x

    # ---------------------------------------------------------------- route B: pymrm finite volumes
    def fv_operators(self, n, beta=0.0):
        """Upwind convection of V (unit velocity) and its divergence on n cells of xi in [0, 1].

        beta = 0: uniform cells; beta > 0: faces xi = (exp(beta s) - 1)/(exp(beta) - 1) at uniform s, cells
        clustered at the inlet, nested under halving.
        """
        s = np.linspace(0.0, 1.0, n + 1)
        xf = s if beta == 0.0 else np.expm1(beta * s) / np.expm1(beta)
        xc = 0.5 * (xf[1:] + xf[:-1])
        # inlet face: V = V(0) (Dirichlet value, the solids entering at the base voidage); outlet: outflow
        conv, conv_bc = construct_convflux_upwind((n, 1), xf, bc=({"a": 0, "b": 1, "d": self.V00},
                                                                  {"outflow": True}), v=1.0)
        div = construct_div((n, 1), xf, nu=0)                    # nu = 0: Cartesian (height)
        A = div @ conv
        rhs_bc = np.asarray((div @ conv_bc).todense()).ravel()
        out = conv[[n], :]                                        # outlet face flux row (upwind: the last cell)
        return dict(n=n, xc=xc, dx=np.diff(xf), A=A, bc=rhs_bc, out=out, out_bc=float(conv_bc[[n], :].toarray()[0, 0]))

    def fv_residual(self, y, ops, tol2, src_factor=1.0):
        """Residual and Jacobian of the bordered system in (V_1..V_n, L)."""
        n = ops["n"]
        V, L = y[:n], y[n]
        S, dS = self.rhs(ops["xc"], V, L)
        S, dS = S * src_factor, dS * src_factor
        r = np.empty(n + 1)
        r[:n] = ops["A"] @ V + ops["bc"] - S
        r[n] = (ops["out"] @ V)[0] + ops["out_bc"] - (self.Vpc - tol2)    # free-length row: V_out = V_pc - tol2
        Jv = ops["A"] - sp.diags_array(dS, format="csc")
        jac = sp.block_array([[Jv, sp.csc_array((-S / L).reshape(-1, 1))],
                              [ops["out"], None]], format="csc")
        return r, jac

    def fv_march(self, ops, L, src_factor=1.0):
        """The same upwind scheme at a fixed length, marched cell by cell (implicit Euler in xi): initial guess."""
        n = ops["n"]
        V = np.empty(n)
        prev = self.V00
        for i, xi in enumerate(ops["xc"]):
            h = ops["dx"][i]
            lo = self.gcp(xi) / self.rhos * (1 + 1e-12)                # eps'_c > 0
            g = lambda v: v - prev - h * src_factor * self.rhs(xi, v, L)[0]   # noqa: E731
            hi = (self.Ugc + self.gcp(xi) / self.rhos) * (1 - 1e-12)   # V_sl = 0 at V = U_gc + G'_c/rho_s
            r = find_roots(g, lo, hi, n_scan=2, xtol=1e-14)
            if len(r["roots"]) != 1:
                raise RuntimeError("implicit march: no unique cell value")
            prev = V[i] = r["roots"][0]
        return V

    def fv_solve(self, n, tol2, guess=None, src_factor=1.0, L_guess=1.0, beta=0.0):
        """Solve the bordered FV system on n cells; guess = (V on n cells, L) or None (march at L_guess).

        The result carries ``restarts``: the number of Newton starts beyond the first (the first is the guess, or the
        march at L_guess when there is none; a restart is the march at L_guess, then the continuation start).
        """
        ops = self.fv_operators(n, beta)
        fun = lambda y: self.fv_residual(y, ops, tol2, src_factor)                    # noqa: E731
        res, restarts = None, 0
        if guess is not None:
            try:
                res = newton(fun, np.append(guess[0], guess[1]), tol=1e-11, maxfev=60, stagnation=True)
            except RuntimeError:
                res = None
        if res is None or not res.success:
            restarts += guess is not None
            try:
                res = newton(fun, np.append(self.fv_march(ops, L_guess, src_factor), L_guess), tol=1e-11,
                             maxfev=60, stagnation=True)
            except RuntimeError:
                res = None
            if res is None or not res.success:
                restarts += 1
                # continuation: the length at which the marched outlet meets the end condition on this grid
                f = lambda L: self.fv_march(ops, L, src_factor)[-1] - (self.Vpc - tol2)   # noqa: E731
                lo = 1e-3
                while f(2 * lo) < 0:
                    lo *= 2
                    if lo > 50:
                        raise RuntimeError("marched outlet never meets the end condition")
                r = find_roots(f, lo, 2 * lo, n_scan=2, xtol=1e-10)
                if len(r["roots"]) != 1:
                    raise RuntimeError("continuation: no unique length")
                L1 = r["roots"][0]
                res = newton(fun, np.append(self.fv_march(ops, L1, src_factor), L1), tol=1e-11, maxfev=60,
                             stagnation=True)
        if not res.success:
            raise RuntimeError(f"newton on n = {n}: {res.message}")
        V, L = res.x[:n], res.x[n]
        S = self.rhs(ops["xc"], V, L)[0] * src_factor
        V_out = (ops["out"] @ V)[0] + ops["out_bc"]
        return dict(V=V, L=L, xc=ops["xc"], dx=ops["dx"], S=S, V_out=V_out, nit=res.nit if hasattr(res, "nit") else None, restarts=restarts)
