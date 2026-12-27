"""The engulfment (E) model of micromixing of Baldyga and Bourne (1989), page A2.9.

"I" is Part I (Chem. Eng. J. 42, 83-92), "II" is Part II (42, 93-101). All variables are
dimensionless: concentrations over c_B0, ages over 1/E. A feed part is integrated with
U = C_B - C_A as the independent variable, so it ends at U = 0 without an event.

Tuples used throughout:

- surroundings ``(A, Z, W, S)``: <C_A>, beta1 <C_A> + <C_R>, beta2 <C_A> + <C_T>, <C_S>;
- scheme ``(beta1, beta2, beta3)``: ``SIMPLE`` for A + B -> R, R + B -> S and ``FOUR`` for
  the four couplings of Part II, eqs. 3-22.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import mpmath as mp
import numpy as np
from pymrm import NumJac, newton
from pymrm.checks import find_roots, observed_orders
from scipy.integrate import odeint, quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

RTOL, ATOL = 1e-10, 1e-15
K1P, K1O, K2O, K2P = 10600.0, 700.0, 1.7, 8.0      # m3/(mol s), II p. 93
SIMPLE = (1.0, 0.0, 1.0)


def four_reactions(k1o=K1O):
    """(beta1, beta2, beta3) of II eqs. 6, 7 and 14 from the printed rate constants."""
    return K1P / (K1P + k1o), k1o / (K1P + k1o), K2P / K2O


FOUR = four_reactions()


# ------------------------------------------------------------------ rate and groups
def engulfment_coefficient(lifetime=12.0):
    """E (nu/eps)^(1/2) = ln 2 / 12 (I eqs. 10, 11); ``lifetime`` is tau_w (eps/nu)^(1/2)."""
    return math.log(2.0) / lifetime


def da_bar(M, Sc, a):
    """Da-bar from the mixing modulus M and the Schmidt number (I eq. 19)."""
    return 4.0 * M / Sc / engulfment_coefficient() / (1.0 + a)


# ------------------------------------------------------------------ one feed part
# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def _zone_rhs(y, U, A, Z, W, Da, b3, Z0, power):
    v = math.exp(y[0])
    g = max(1.0 - Z0 * v, 0.0)                      # 1 - X_B, II eqs. 33-38
    r = Da * U ** power
    rz, rw = r * y[1], r * b3 * y[2]
    d = -g * (A + U) - rz - rw                      # dU/dT, I eq. 38 and II eq. 15
    return [g / d, (g * (Z - y[1]) - rz) / d, (g * (W - y[2]) - rw) / d, (rz + rw) * v / d]


# codehealth: allow params -- each is one physical input of the part or one numerical setting
def zone_path(A, Z, W, Da, b3=1.0, Z0=0.0, rtol=RTOL, uend=None, power=1, u_grid=None):
    """Integrate one feed part from U = 1 to ``uend``; rows (ln v, Z, W, s) at the U values.

    v is the zone volume over its initial volume, s the amount of S formed per unit of B fed.
    ``uend`` is 0 without self-engulfment and 1e-9 with it (CHOSEN).
    """
    if uend is None:
        uend = 1e-9 if Z0 > 0 else 0.0
    U = [1.0, uend] if u_grid is None else u_grid
    y, info = odeint(_zone_rhs, [0.0] * 4, U, args=(A, Z, W, Da, b3, Z0, power), rtol=rtol,
                     atol=ATOL, full_output=True, mxstep=100000)
    if info["message"] != "Integration successful.":
        raise RuntimeError(info["message"])
    return y


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def zone(*args, **kw):
    """(v, Z, W, s) of one feed part when its B is used up; arguments of ``zone_path``."""
    lv, z, w, s = zone_path(*args, **kw)[-1]
    return math.exp(lv), z, w, s


def zone_volume_kummer(A, Z, Da, drop=0.0):
    """Zone volume at U = 0 from the closed form in Kummer functions (derived on the page).

    ``drop`` = 1 is a defect: Da B instead of Da (1 + B) in the argument.
    """
    mp.mp.dps = 40
    A, Z, Da = mp.mpf(A), mp.mpf(Z), mp.mpf(Da)
    B = A + Z
    q = 1 + Da * B
    root = mp.sqrt(q * q - 4 * A * Da)
    k = Da * (1 + B - drop)

    def solution(m, s):
        c = 2 * m - Da * B
        M0, M1 = mp.hyp1f1(m, c, -k * s), mp.hyp1f1(m + 1, c + 1, -k * s)
        return s ** m * M0, s ** m * (m / s * M0 - k * m / c * M1)

    m1, m2 = (q + root) / 2, (q - root) / 2
    (f1, d1), (f2, d2) = solution(m1, mp.mpf(1)), solution(m2, mp.mpf(1))
    C = -(d1 + Da * f1) / (d2 + Da * f2)

    def slope(x):
        s = mp.exp(-x)
        return solution(m1, s)[1] + C * solution(m2, s)[1]

    xs = [mp.log(1 + 1 / A) * mp.mpf(i) / 200 for i in range(1, 201)]
    g = [slope(x) for x in xs]
    i = next(i for i in range(199) if g[i] * g[i + 1] <= 0)
    return float(mp.exp(mp.findroot(slope, (xs[i], xs[i + 1]), solver="anderson", tol=1e-60)))


# ------------------------------------------------------------------ reactors
def fresh(F, scheme=SIMPLE, R0=0.0):
    """Surroundings before the first part: solution A, with R0 mol of R per mol of A."""
    return np.array([F, scheme[0] * F + R0 * F, scheme[1] * F, 0.0])


# codehealth: allow params -- the inputs of I eq. 29 and II eq. 42 plus numerical settings
@lru_cache(maxsize=None)
def feed_march(a, F, Da, sigma, scheme=SIMPLE, Z0=0.0, R0=0.0, rtol=RTOL, uend=None):
    """Semi-batch reactor in ``sigma`` feed parts; surroundings after 0, 1, ..., sigma parts."""
    env = fresh(F, scheme, R0)
    rows = [env]
    for j in range(1, sigma + 1):
        v, z, w, s = zone(env[0], env[1], env[2], Da, scheme[2], Z0, rtol, uend)
        end = np.array([0.0, z, w, ((v - 1.0) * env[3] + s) / v])
        tot = a * sigma + j
        env = (env * (tot - v) + v * end) / tot
        rows.append(env)
    return np.array(rows)


# codehealth: allow params -- the inputs of II eqs. 27-30 plus the defect of the break table
@lru_cache(maxsize=None)
def tank_march(a, F, Da, sigma, scheme=SIMPLE, ntau=10, drop_feed=False):
    """Stirred tank from start-up, II eqs. 25-30: rows at t/tau = 0, 1, ..., ntau.

    ``drop_feed`` = True is a defect: a' is left out of (phi - a' - e^T).
    """
    env = fresh(F, scheme)
    feed = a * env
    phi = sigma * (a + 1.0)
    out = 0.0 if drop_feed else a
    rows = [env]
    for j in range(1, ntau * sigma + 1):
        v, z, w, s = zone(env[0], env[1], env[2], Da, scheme[2])
        end = np.array([0.0, z, w, ((v - 1.0) * env[3] + s) / v])
        env = (env * (phi - out - v) + v * end + feed) / phi
        if j % sigma == 0:
            rows.append(env)
    return np.array(rows)


def selectivity(env, scheme=SIMPLE, R0=0.0):
    """(X_S, S_T) of II eqs. 21, 22 and 43; ``R0`` is the added R, diluted by the feed."""
    A, Z, W, S = env
    R, T = Z - scheme[0] * A - R0, W - scheme[1] * A
    return 2 * S / (R + T + 2 * S), T / (R + T)


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def semibatch(a, F, Dab, sigma, scheme=SIMPLE, **kw):
    """(X_S, S_T) of a semi-batch reactor with ``sigma`` feed parts."""
    return selectivity(feed_march(a, F, Dab * (1 + a), sigma, scheme, **kw)[-1], scheme)


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
@lru_cache(maxsize=None)
def batch(a, F, Dab, self_engulfment=1.0, rtol=RTOL):
    """X_S of a batch or plug flow reactor: one part, Z0 = 1/(1 + a) times the switch."""
    return 2 * zone(F, F, 0.0, Dab * (1 + a), 1.0, self_engulfment / (1.0 + a), rtol)[3]


@lru_cache(maxsize=None)
def tank_steady(a, F, Dab, rtol=RTOL):
    """(X_S, v) of the steady stirred tank, simple scheme: a scalar root, no sigma."""
    n = a * F

    def surroundings(X):
        A = (n - 1 + X / 2) / (a + 1)
        return A, A + (1 - X) / (a + 1)

    def gap(X):
        return 2 * zone(*surroundings(X), 0.0, Dab * (1 + a), rtol=rtol)[3] - X

    X = brentq(gap, 1e-10, 1 - 1e-10, xtol=1e-13)
    return X, zone(*surroundings(X), 0.0, Dab * (1 + a), rtol=rtol)[0]


def tank_steady_newton(a, F, Dab, scheme=FOUR):
    """Steady tank for the four reactions with ``pymrm.newton``; (X_S, S_T, result).

    ``Dab`` is Da-bar on k2o (II p. 94); with ``scheme=SIMPLE`` on k2.
    Unknowns (A, Z, W), each over its feed value, solve (a + v) <C> = v C_T + a C_feed.
    S follows from the same balance.
    """
    feed = fresh(F, scheme)
    Da = Dab * (1 + a)

    def part(x):
        env = x.ravel() * feed[:3]
        return env, zone(*env, Da, scheme[2])

    def balance(x):
        env, (v, z, w, _) = part(x)
        return (((a + v) * env - v * np.array([0.0, z, w])) / (a * feed[:3]) - 1.0).reshape(1, 3)

    jac = NumJac((1, 3))
    sol = newton(lambda x: jac(balance, x), np.full((1, 3), 0.5), tol=1e-10, maxfev=30)
    if not sol.success:
        raise RuntimeError(sol.message)
    env, (_, _, _, s) = part(sol.x)
    return (*selectivity([*env, s / (a + 1)], scheme), sol)


# ------------------------------------------------------------------ limit of many feed parts
def feed_rhs(a, Da, scheme=SIMPLE, dilute=True):
    """d[(a + th) <C>]/d(th), th the fraction of B fed; ``dilute`` = False leaves th out."""
    def rhs(th, y):
        A, Z, W, _ = y / (a + th if dilute else a)
        v, z, w, s = zone(A, Z, W, Da, scheme[2])
        return np.array([-(v - 1) * A, v * z - (v - 1) * Z, v * w - (v - 1) * W, s])
    return rhs


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
@lru_cache(maxsize=None)
def limit(a, F, Dab, scheme=SIMPLE, rtol=1e-9, dilute=True):
    """X_S for sigma to infinity: one more differential equation, in the feed (DOP853)."""
    s = solve_ivp(feed_rhs(a, Dab * (1 + a), scheme, dilute), (0, 1), a * fresh(F, scheme),
                  method="DOP853", rtol=rtol, atol=1e-12)
    if not s.success:
        raise RuntimeError(s.message)
    return selectivity(s.y[:, -1], scheme)[0]


@lru_cache(maxsize=None)
def midpoint_march(a, F, Dab, sigma):
    """A defect for the order claim: the same feed equation by the second-order midpoint rule."""
    rhs, y, h = feed_rhs(a, Dab * (1 + a)), a * fresh(F), 1.0 / sigma
    for j in range(sigma):
        y = y + h * rhs((j + 0.5) * h, y + h / 2 * rhs(j * h, y))
    return selectivity(y)[0]


# ------------------------------------------------------------------ parallel reactions
@lru_cache(maxsize=None)
def yield_q(a, Dab, sigma=None, power=1):
    """X_Q of II problem 6 (F = 1/a, c_B0 = c_C0); ``sigma`` None is the limit.

    ``power`` = 2 is a defect: the loss of C is second order in the fed reagent.
    """
    Da = Dab * (1 + a)
    if sigma is not None:
        return 1 - (a + 1) * feed_march(a, 1.0 / a, Da, sigma)[-1][1]

    def rhs(th, y):
        v, _, _, s = zone(y[0] / (a + th), y[1] / (a + th), 0.0, Da, power=power)
        return [-(v - 1) * y[0] / (a + th), -s]

    s = solve_ivp(rhs, (0, 1 - 1e-9), [1.0, 1.0], method="DOP853", rtol=1e-9, atol=1e-12)
    if not s.success:
        raise RuntimeError(s.message)
    return 1 - s.y[1, -1]


# ------------------------------------------------------------------ slopes for Da -> 0
def g0(A, two_a=1.0):
    """S formed per unit B and unit Da by one part at Da -> 0; ``two_a`` = 0 is a defect."""
    return (1 + 2 * A * two_a) * np.log1p(1 / A) - 2


def slope_semibatch(a, n, two_a=1.0):
    """X_S/Da-bar of the sigma-free semi-batch reactor for Da to 0."""
    f = lambda t: g0((n - t) / (a + t), two_a) / (a + t)
    return 2 * (1 + a) * n * quad(f, 0, 1, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def slope_tank(a, n, two_a=1.0):
    """X_S/Da-bar of the steady stirred tank for Da to 0."""
    return 2 * n * g0((n - 1) / (a + 1), two_a)


def slope_batch(a, n):
    """X_S/Da-bar of the batch reactor for Da to 0."""
    F = n / a
    f = lambda v: (v - 1) * (1 - F * (v - 1)) / (v * v * (1 - v / (1 + a)))
    return 2 * (1 + a) * F * quad(f, 1, 1 + 1 / F, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


def slope_q(a, two_a=1.0):
    """X_Q/Da-bar of the sigma-free semi-batch reactor for Da to 0 (t = 1 - x^2 at the end)."""
    f = lambda x: 2 * x * g0(x * x / (a + 1 - x * x), two_a) / (a + 1 - x * x)
    return (1 + a) * quad(f, 0, 1, epsabs=1e-13, epsrel=1e-12, limit=200)[0]


# ------------------------------------------------------------------ actual concentrations
def _five_part(env, Da, k, cb_end):
    """One part with finite k1: species A, B, R, T, S; ends at C_B = ``cb_end``."""
    def rhs(T, y):
        A, B, R, T_, S = y
        r1, r2, r3, r4 = Da * k[0] * A * B, Da * k[1] * A * B, Da * R * B, Da * k[2] * T_ * B
        d = env - y
        return d + np.array([-r1 - r2, -r1 - r2 - r3 - r4, r1 - r3, r2 - r4, r3 + r4])

    def done(T, y):
        return y[1] - cb_end
    done.terminal = True
    s = solve_ivp(rhs, (0, 40), [0, 1.0, 0, 0, 0], method="LSODA", rtol=1e-9, atol=1e-13,
                  events=done)
    if len(s.t_events[0]) != 1:
        raise RuntimeError("B is not used up")
    return s.y[:, -1], math.exp(s.t[-1])


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def semibatch_finite_k1(a, F, Dab, sigma, k1_factor=1.0, cb_end=1e-9, rates=None, zone_ratio=False):
    """(X_S, S_T) with the four printed rate constants, k1 times ``k1_factor``.

    ``Dab`` is Da-bar on k2o (II p. 94).
    ``rates`` = (k1p, k1o, k2p), each over k2o, replaces the printed constants.
    One pair A + B -> R, R + B -> S is ``rates=(k1/k2, 0, 0)``, with ``Dab`` on its k2.
    Raises RuntimeError ("B is not used up") when k1/k2 times Da-bar is too small (the limit
    also falls when A is in larger excess); a larger
    ``cb_end`` (1e-6) moves that limit down.
    The part ends at C_B = ``cb_end``; the last zones can then exceed the reactor contents.
    ``zone_ratio`` True returns the largest zone volume over the reactor contents as a third value.
    """
    env = np.array([F, 0.0, 0.0, 0.0, 0.0])
    k = (K1P / K2O * k1_factor, K1O / K2O * k1_factor, K2P / K2O) if rates is None else tuple(rates)
    worst = 0.0
    for j in range(1, sigma + 1):
        y, v = _five_part(env, Dab * (1 + a), k, cb_end)
        tot = a * sigma + j
        worst = max(worst, v / tot)
        env = (env * (tot - v) + v * y) / tot
    _, _, R, T, S = env
    out = 2 * S / (R + T + 2 * S), T / (R + T)
    return out + (worst,) if zone_ratio else out


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def time_to_use(A, Z, Da, Z0, left=0.01):
    """T at which the fraction ``left`` of the B of a part is unused (II eqs. 35, 38)."""
    def volume(T):
        e = math.exp(min(T, 600.0))
        return e / (1 - Z0 + Z0 * e)

    def rhs(T, y):
        g, q = 1.0 - Z0 * volume(T), Da * y[0] * y[1]
        return [g * (-A - y[0]) - q, g * (Z - y[1]) - q]

    def done(T, y):
        return y[0] * volume(T) - left
    done.terminal = True
    s = solve_ivp(rhs, (0, 3000), [1.0, 0.0], method="LSODA", rtol=1e-10, atol=1e-15, events=done)
    if len(s.t_events[0]) != 1:
        raise RuntimeError("the fraction is not reached")
    return s.t[-1]


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class Config:
    """Settings of the studies; every field but the defaults is a reading or a defect."""

    lifetime: float = 12.0            # vortex lifetime over (nu/eps)^(1/2)
    f_table2_a50: float = 0.021       # F of II Table 2 at a = 50 (the footnote prints 0.105)
    da_xss: str = "k2"                # Da-bar behind X_SS: on k2, or "k2o" as printed
    r0_rule: str = "diluted"          # R0 of II eq. 43: "diluted", "undiluted", "kept"
    uend_t3: float = 1e-9             # end of a part in II Table 3
    entry_1449: str = "0.1449"        # the stirred-tank entry of II Table 2
    p88_M: float = 100.0              # M behind Da-bar = 0.1358, I p. 88
    kummer_drop: float = 0.0
    two_a: float = 1.0
    midpoint: bool = False
    march_rtol: float = RTOL
    dilute: bool = True
    parts: int = 20                   # sigma whose error is scored
    parts_a: tuple = (10, 50)         # volume ratios at which it is scored
    parts_ref: int = 100              # the reference number of parts of the gap at a = 10
    da_c11: float = 0.1358
    parts_c11: tuple = (100, 200)
    drop_feed: bool = False
    newton_beta3: float = FOUR[2]
    batch_switch: float = 1.0         # self-engulfment in the batch reactor of the scan
    tank_backmixed: bool = True
    z0_factor: float = 1.0            # factor on Z0 in the batch reactor of II Table 2
    tau_E: float = 1000.0
    z0_short: float = 0.0148
    plug_parts: int = 20              # parts of the plug flow zone march that is scored against plug_ref
    plug_ref: int = 400               # reference number of parts of that gap
    a_high: float = 50.0
    loss_power: int = 1
    k1_factor: float = 1.0


C0 = Config()
N0 = 1.05                              # N_A0/N_B0 of most printed cases
TABLE2 = ((10, 0.0315), (10, 0.315), (50, 0.01358), (50, 0.1358))
SIGMA_CASES = ((50, 0.01358), (50, 0.1358), (10, 0.26))
PROBLEM1 = (("a", 10, 0.105, 0.026), ("b", 10, 0.105, 0.260), ("c", 50, 0.021, 0.260))


# ------------------------------------------------------------------ the printed results
def half_units(value, printed):
    """Distance in half units of the last printed digit: up to 1 the value rounds to the print."""
    digits = len(printed.split(".")[1])
    return abs(value - float(printed)) / (0.5 * 10.0 ** -digits)


def _xss_dabar(row, c):
    """Da-bar for an X_SS entry: on k2 as I eq. 19 or its printed values, or as printed (k2o)."""
    Dab = float(row.Da_bar)
    if c.da_xss == "k2o":
        return Dab
    if row.source == "II problem 1":
        return {0.026: 0.0315, 0.260: 0.315}[Dab]
    return da_bar({0.0406: 10, 0.0203: 5}[Dab], 1280, 10)


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def _printed_semibatch(row, a, F, Dab, c):
    if row.source == "II Table 3":
        Z0 = float(row.Z0)
        uend = c.uend_t3 if Z0 > 0 else None
        return selectivity(feed_march(a, F, 0.2927, int(row.sigma), Z0=Z0, uend=uend)[-1])[0]
    if row.source == "II Table 4":
        R0 = float(row.R0_A0)
        off = {"diluted": R0 * F * a / (a + 1), "undiluted": R0 * F, "kept": 0.0}[c.r0_rule]
        env = feed_march(a, F, Dab * (1 + a), int(row.sigma), R0=R0)[-1]
        return selectivity(env, R0=off)[0]
    if row.quantity == "X_SS":
        return semibatch(a, F, _xss_dabar(row, c), int(row.sigma))[0]
    if row.source == "II problem 1":
        return semibatch(a, F, Dab, int(row.sigma), FOUR)[int(row.quantity == "S_T")]
    return semibatch(a, F, Dab, int(row.sigma))[0]


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def _printed_tank(row, a, F, Dab, c):
    if row.quantity == "X_SS":
        return selectivity(tank_march(a, F, _xss_dabar(row, c) * (1 + a), int(row.sigma))[-1])[0]
    scheme = SIMPLE if row.source == "II Table 2" else FOUR
    rows = tank_march(a, F, Dab * (1 + a), int(row.sigma), scheme)
    return selectivity(rows[int(row.t_over_tau)], scheme)[int(row.quantity == "S_T")]


def printed_value(row, c=C0):
    """The page's value for one row of the table of printed results."""
    a, F, Dab = float(row.a), float(row.F), float(row.Da_bar or "nan")
    if row.source == "II Table 2" and a == 50:
        F = c.f_table2_a50
    if row.quantity == "X_Q":
        return yield_q(a, Dab, int(row.sigma))
    if row.reactor == "batch":
        return batch(a, F, Dab)
    return (_printed_tank if row.reactor == "tank" else _printed_semibatch)(row, a, F, Dab, c)


def printed_entry(row, c=C0):
    """The printed string; the entry 0.1449 can be read otherwise by the break table."""
    return c.entry_1449 if row.value == "0.1449" else row.value


def misses(c, table):
    """Distance of every printed result in ``table``, in half units of its last digit."""
    return np.array([half_units(printed_value(r, c), printed_entry(r, c))
                     for r in table.itertuples()])


def study_printed(c, table):
    """R3: every printed result that can be recomputed."""
    h = misses(c, table)
    src, q = table.source.to_numpy(), table.quantity.to_numpy()
    slip = table.value.to_numpy() == "0.1449"
    other = (q != "S_T") & ~slip
    xss, t3 = q == "X_SS", src == "II Table 3"
    return {"half_units": h, "c1_within_unit": int((h <= 2).sum()),
            "c1_rounded": int((h <= 1).sum()),
            "c1_margin": float(np.abs(h - 2).min()), "c2_slip": float(h[slip][0]),
            "c2_next": float(h[other].max()), "c3_xss": int((h[xss] <= 1).sum()),
            "c3_margin": float(np.abs(h[xss] - 1).min()),
            "c4_table3": int((h[t3] <= 2).sum()), "c4_margin": float(np.abs(h[t3] - 2).min())}


def study_rate(c):
    """R1: the rate, the groups and the value of M on p. 88 of Part I."""
    k = engulfment_coefficient(c.lifetime)
    D = da_bar(c.p88_M, 1000, 50)
    return {"c0_rate": k, "c5_dabar": D, "c5_xs": semibatch(50, 0.021, D, 20)[0]}


# ------------------------------------------------------------------ studies
PARTS = ((0.021, 0.021, 0.01358 * 51), (0.021, 0.021, 0.1358 * 51), (0.105, 0.105, 0.315 * 11),
         (0.0045454, 0.0954545, 0.315 * 11), (0.02, 0.02, 51.0))


def study_part(c):
    """R2: one feed part, integration against the closed form, and the B balance."""
    gap, bal = [], []
    for A, Z, Da in PARTS:
        v, _, _, s = zone(A, Z, 0.0, Da)
        gap.append(abs(v / zone_volume_kummer(A, Z, Da, c.kummer_drop) - 1))
        bal.append(abs(s - 1 + A * (v - 1)))
    return {"c6_gap": max(gap), "id_balance": max(bal), "part_gaps": gap}


def study_slopes(c):
    """R6: closed-form slopes for Da to 0 against the solver at Da-bar = 1e-4 and 1e-5."""
    gaps, gq = {}, {}
    for a in (10, 50):
        F = N0 / a
        ref = (slope_semibatch(a, N0, c.two_a), slope_batch(a, N0), slope_tank(a, N0, c.two_a))
        rq = slope_q(a, c.two_a)
        for D in (1e-4, 1e-5):
            X = (limit(a, F, D, rtol=1e-11), batch(a, F, D), tank_steady(a, F, D)[0])
            gaps[a, D] = [abs(x / D / r - 1) for x, r in zip(X, ref)]
            gq[a, D] = abs(yield_q(a, D) / D / rq - 1)
    order = [math.log10(u / v) for a in (10, 50) for u, v in zip(gaps[a, 1e-4], gaps[a, 1e-5])]
    return {"c7_gap": max(gaps[10, 1e-5] + gaps[50, 1e-5]), "c7_order_min": min(order),
            "c7_order_max": max(order), "c7_order_dev": max(abs(o - 1) for o in order),
            "c7_q_gap": max(gq[10, 1e-5], gq[50, 1e-5]),
            "slope_gaps": gaps, "slope_gaps_q": gq, "slope_orders": order}


def study_order(c):
    """R4: order in 1/sigma, and the sigma-free equation against extrapolation of the march."""
    out, last, gaps, noise = [], [], [], []
    for a, D in SIGMA_CASES:
        F = N0 / a

        def march(s, rtol=c.march_rtol):
            return midpoint_march(a, F, D, s) if c.midpoint else semibatch(a, F, D, s, rtol=rtol)[0]

        o = observed_orders(march, (50, 100, 200, 400))
        q, L = np.array(o["values"], float).ravel(), limit(a, F, D, dilute=c.dilute)
        r1 = 2 * q[1:] - q[:-1]
        gaps.append(abs((4 * r1[2] - r1[1]) / 3 - L))
        noise.append(abs(march(400, 1e-12) - q[3]) / abs(q[3] - q[2]))
        exact = np.log2((L - q[:-1]) / (L - q[1:]))
        last.append(float(o["orders"][-1]))
        out.append((a, D, L, list(np.ravel(o["orders"])), list(exact), L - q[1]))
    return {"c8_order_min": min(last), "c8_order_max": max(last), "c8_noise": max(noise),
            "c9_gap": max(gaps), "order_table": out}


@lru_cache(maxsize=None)
def parts_error(a, n, Dab, sigma):
    """X_S in the limit minus X_S with ``sigma`` parts."""
    return limit(a, n / a, Dab) - semibatch(a, n / a, Dab, sigma)[0]


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def _peak(a, n, sigma, bounds, xatol):
    m = minimize_scalar(lambda q: -parts_error(a, n, 10 ** q, sigma), bounds=bounds,
                        method="bounded", options={"xatol": xatol})
    return -m.fun, 10 ** m.x


def largest_error(a, n, sigma, xatol=1e-4):
    """Maximum of ``parts_error`` over Da-bar: a scan of 9 values, then a bounded search."""
    x = np.linspace(-3, 1, 9)
    e = np.array([parts_error(a, n, 10 ** q, sigma) for q in x])
    turns = int(np.sum(np.diff(np.sign(np.diff(e))) != 0))
    i = int(np.argmax(e))
    if turns != 1 or i in (0, len(x) - 1):
        raise RuntimeError("the scan does not show one interior maximum")
    return _peak(a, n, sigma, (x[i - 1], x[i + 1]), xatol)


def study_parts(c):
    """R4: the largest error of ``c.parts`` feed parts at a = 10 and 50."""
    out = {}
    for a in c.parts_a:
        out[f"c10_error_a{a}"], out[f"c10_da_a{a}"] = largest_error(a, N0, c.parts)
    if 10 in c.parts_a:
        D = out["c10_da_a10"]   # X_S with parts_ref parts minus X_S with parts, at the maximum of the error
        out["c10_gap100_a10"] = parts_error(10, N0, D, c.parts) - parts_error(10, N0, D, c.parts_ref)
    return out


def study_hundred(c):
    """R4: the error at 100 and 200 parts for the second row of I Table 2."""
    lo, hi = (parts_error(50, N0, c.da_c11, s) for s in c.parts_c11)
    return {"c11_error_100": lo, "c11_error_200": hi}


def study_tank(c):
    """R5: the steady tank does not contain sigma; four reactions by newton; zone volume."""
    X, _ = tank_steady(10, 0.105, 0.315)
    ends = {s: [selectivity(r)[0] for r in
                tank_march(10, 0.105, 0.315 * 11, s, ntau=25, drop_feed=c.drop_feed)[1:]]
            for s in (5, 20, 100)}
    long = selectivity(tank_march(10, 0.105, 0.26 * 11, 20, FOUR, ntau=25)[-1], FOUR)
    xs, st, sol = tank_steady_newton(10, 0.105, 0.26, (*FOUR[:2], c.newton_beta3))
    frac = [(tank_steady(a, N0 / a, D)[1] - 1) / (c.tau_E * (1 + a)) for a, D in TABLE2]
    return {"c12_gap": max(abs(e[-1] - X) for e in ends.values()), "tank_X": X, "tank_ends": ends,
            "c13_gap_xs": abs(xs - long[0]), "c13_gap_st": abs(st - long[1]), "c13_xs": xs,
            "c13_st": st, "newton_its": int(sol.nit), "c16_fraction": max(frac), "fractions": frac}


SCAN = tuple((a, n, D) for a in (5, 10, 50, 200) for n in (1.01, 1.05, 1.2, 2.0, 5.0)
             for D in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0) if n / a <= 0.5)


# codehealth: allow params -- each is one physical input of the printed model or a numerical setting
def three_reactors(a, n, D, switch=1.0, backmixed=True, rtol=RTOL):
    """X_S of tank, batch and sigma-free semi-batch; not ``backmixed``: tank fed fresh A only."""
    F = n / a
    tank = tank_steady(a, F, D, rtol)[0] if backmixed else batch(a, F, D, 0.0, rtol)
    return tank, batch(a, F, D, switch, rtol), limit(a, F, D)


def selectivity_in_age(A, Z, Da, Z0=0.0):
    """2 s of one part by a second route: Radau in the age T, with an event at C_B = 1e-11."""
    def rhs(T, y):
        v = math.exp(T) / (1 - Z0 + Z0 * math.exp(T))
        g, q = 1 - Z0 * v, Da * y[0] * y[1]
        return [g * (-A - y[0]) - q, g * (Z - y[1]) - q, q * v]

    def done(T, y):
        return y[0] - 1e-11
    done.terminal = True
    s = solve_ivp(rhs, (0, 60), [1.0, 0.0, 0.0], method="Radau", rtol=1e-11, atol=1e-15,
                  events=done)
    if len(s.t_events[0]) != 1:
        raise RuntimeError("B is not used up")
    return 2 * s.y[2, -1]


def tank_and_batch_in_age(a, n, D):
    """(tank, batch) X_S by ``selectivity_in_age``, the tank at its steady surroundings."""
    X, F, Da = tank_steady(a, n / a, D)[0], n / a, D * (1 + a)
    A = (n - 1 + X / 2) / (a + 1)
    return (selectivity_in_age(A, A + (1 - X) / (a + 1), Da),
            selectivity_in_age(F, F, Da, 1 / (1.0 + a)))


def tank_causes(a, n, Dab):
    """X_S of one part in the surroundings of the steady tank, split into its two ingredients.

    Returns (fresh A with the R of the tank, the A of the tank without R). The tank zones
    meet accumulated R and little A; each ingredient alone is applied to a part.
    """
    F, (X, _) = n / a, tank_steady(a, n / a, Dab)
    A, R, Da = (n - 1 + X / 2) / (a + 1), (1 - X) / (a + 1), Dab * (1 + a)
    return 2 * zone(F, F + R, 0.0, Da)[3], 2 * zone(A, A, 0.0, Da)[3]


def study_ranking(c):
    """R6: tank above batch above semi-batch on the scan of conditions."""
    X = np.array([three_reactors(*q, c.batch_switch, c.tank_backmixed) for q in SCAN])
    r1, r2 = X[:, 0] / X[:, 1], X[:, 1] / X[:, 2]
    return {"c14_tank_batch": int((r1 > 1).sum()), "c14_batch_semi": int((r2 > 1).sum()),
            "c14_both": min(int((r1 > 1).sum()), int((r2 > 1).sum())),
            "c14_ratio_tank": float(r1.min()), "c14_ratio_batch": float(r2.min()),
            "scan_X": X, "scan_at": (SCAN[int(r1.argmin())], SCAN[int(r2.argmin())]),
            "c14_margin_tank": float(np.abs(r1 - 1).min()),
            "c14_margin_batch": float(np.abs(r2 - 1).min())}


def study_self(c):
    """R6: self-engulfment in the batch reactor of II Table 2."""
    f = [batch(a, N0 / a, D, c.z0_factor) / batch(a, N0 / a, D, 0.0) for a, D in TABLE2]
    return {"c15_factor": min(f), "self_factors": f}


def plug_zone(a, Z0):
    """(parts with less A than B, A over B in the last zone, T for 99 % of B in the last part)."""
    env = feed_march(a, 0.06, 0.2927, 20, Z0=Z0)[:-1]
    supply = (1 - Z0) / Z0 * env[:, 0] if Z0 else np.full(20, np.inf)
    return int((supply < 1).sum()), supply[-1], time_to_use(env[-1, 0], env[-1, 1], 0.2927, Z0)


def study_plug(c):
    """R7: the plug flow zone of II Table 3 at a = 17.5."""
    n, supply, T = plug_zone(17.5, c.z0_short)
    xs = lambda sigma: selectivity(feed_march(17.5, 0.06, 0.2927, sigma, Z0=c.z0_short)[-1])[0]
    x20 = xs(20)
    gap = xs(c.plug_ref) - xs(c.plug_parts)
    tank = tank_steady(17.5, 0.06, 0.2927 / 18.5)[0]
    return {"c17_ratio": T / plug_zone(17.5, 0.0)[2], "c17_short": n, "c17_supply": supply,
            "c17_T": T, "c17_gap400": gap, "c17_vs_tank": x20 / tank,
            "c17_margin": float(np.abs((1 - c.z0_short) / c.z0_short * feed_march(
                17.5, 0.06, 0.2927, 20, Z0=c.z0_short)[:-1, 0] - 1).min())}


def study_parallel(c):
    """R8: volume ratio and approach to 0.5 for the two parallel reactions."""
    d = [0.5 - yield_q(10, D, power=c.loss_power) for D in (1e2, 1e3, 1e4)]
    ratio = lambda D: yield_q(c.a_high, D) / yield_q(10, D)
    x = find_roots(lambda q: ratio(10 ** q) - 1.1, -1.5, 1.0, n_scan=6, xtol=1e-6)["roots"]
    if len(x) != 1:
        raise RuntimeError("expected one crossing of the ratio 1.1")
    return {"c18_ratio": ratio(0.005), "c18_limit": slope_q(c.a_high) / slope_q(10),
            "c18_da": 10 ** x[0], "c19_slope": math.log10(d[2] / d[1]), "q_gaps": d}


def study_finite(c):
    """R9: actual concentrations with the printed rate constants, problem 1 of Part II."""
    inst = [semibatch(a, F, D, 20, FOUR) for _, a, F, D in PROBLEM1]
    fin = [semibatch_finite_k1(a, F, D, 20, c.k1_factor) for _, a, F, D in PROBLEM1]
    d = [x[0] - y[0] for x, y in zip(fin, inst)]
    return {"c20_min": min(d), "c20_max": max(d), "finite": fin, "instant": inst, "finite_shift": d}


STUDIES = {"rate": study_rate, "part": study_part, "slopes": study_slopes, "order": study_order,
           "parts": study_parts, "hundred": study_hundred,
           "tank": study_tank, "ranking": study_ranking,
           "self": study_self, "plug": study_plug, "parallel": study_parallel,
           "finite": study_finite}


def run(c, names, table=None):
    """Results of the named studies at configuration ``c``."""
    out = {}
    for name in names:
        out.update(study_printed(c, table) if name == "printed" else STUDIES[name](c))
    return out


# ------------------------------------------------------------------ check table
def _check_groups():
    k = engulfment_coefficient()
    out = {"E_coefficient": k, "E_at_1_W_per_kg_1e-6_m2_per_s": 1e3 * k, "tau_1000_over_E_s": 1 / k,
           "Da_problem4": 4 * 5.9 / 1396 / k, "k2_implied": K2O * da_bar(10, 1280, 10) / 0.0406,
           "diffusion_time_over_vortex_lifetime_Sc1000": 1000 / 48}
    for M, a in ((10, 50), (50, 50), (100, 50), (5, 10), (50, 10)):
        out[f"Dabar_M{M}_a{a}"] = da_bar(M, 1000, a)
    for M in (10, 5):
        out[f"Dabar_M{M}_Sc1280_a10"] = da_bar(M, 1280, 10)
    v, z, _, s = zone(0.021, 0.021, 0.0, 0.1358 * 51)
    out.update({"T_first_part_T": math.log(v), "T_first_part_v": v, "T_first_part_s": s,
                "T_first_part_CR": z})
    for tag, i in (("low", 0), ("a10", 2), ("poor", 3), ("high", 4)):
        A, Z, Da = PARTS[i]
        out[f"zone_v_{tag}"] = zone(A, Z, 0.0, Da)[0]
    return out


def _check_semibatch():
    out = {f"I_T2_Da{D}_sig{s}": semibatch(50, 0.021, D, s)[0]
           for D in (0.01358, 0.1358) for s in (10, 20, 30, 50, 100, 200)}
    out["I_p88_M50_XS"] = semibatch(50, 0.021, da_bar(50, 1000, 50), 20)[0]
    for tag, a, F, D in PROBLEM1:
        out[f"II_P1{tag}_XS"], out[f"II_P1{tag}_ST"] = semibatch(a, F, D, 20, FOUR)
        out[f"II_P1{tag}_XSS"] = semibatch(a, F, {0.026: 0.0315, 0.26: 0.315}[D], 20)[0]
        out[f"finite_k1_{tag}_XS"], out[f"finite_k1_{tag}_ST"] = semibatch_finite_k1(a, F, D, 20)
    for a in (20, 18.34, 17.5):
        for Z0 in (0, 0.0074, 0.0120, 0.0140, 0.0148):
            out[f"II_T3_a{a}_Z{Z0}"] = selectivity(feed_march(a, 0.06, 0.2927, 20, Z0=Z0)[-1])[0]
    for a in (10, 50):
        F = N0 / a
        for D in (0.001, 0.01, 0.1):
            for R0 in (0, 1, 5):
                env = feed_march(a, F, D * (1 + a), 100, R0=R0)[-1]
                out[f"II_T4_a{a}_Da{D}_R{R0}"] = selectivity(env, R0=R0 * F * a / (a + 1))[0]
        for D in (0.005, 0.05, 0.1, 0.2, 0.5, 5, 500):
            out[f"II_T5_a{a}_Da{D}"] = yield_q(a, D, 100)
    return out


def _check_tank():
    out = {}
    rows = tank_march(10, 0.105, 0.26 * 11, 20, FOUR)
    for i in (1, 2, 3, 5, 10):
        out[f"II_T1_XS_{i}"], out[f"II_T1_ST_{i}"] = selectivity(rows[i], FOUR)
    out["II_P2a_steady_XS"], out["II_P2a_steady_ST"], _ = tank_steady_newton(10, 0.105, 0.26)
    for tag, D in (("b", 0.026), ("c1", 0.0406), ("c2", 0.0203)):
        out[f"II_P2{tag}_XS"], out[f"II_P2{tag}_ST"] = selectivity(
            tank_march(10, 0.105, D * 11, 20, FOUR)[-1], FOUR)
    for tag, M in (("c1", 10), ("c2", 5)):
        env = tank_march(10, 0.105, da_bar(M, 1280, 10) * 11, 20)[-1]
        out[f"II_P2{tag}_XSS"] = selectivity(env)[0]
    for a, D in TABLE2:
        F, tag = N0 / a, f"a{a}_Da{D}"
        out[f"II_T2_BR_{tag}"] = batch(a, F, D)
        out[f"II_T2_SBR1_{tag}"] = semibatch(a, F, D, 1)[0]
        out[f"II_T2_SBR100_{tag}"] = semibatch(a, F, D, 100)[0]
        out[f"II_T2_CSTR_{tag}"] = selectivity(tank_march(a, F, D * (1 + a), 20)[-1])[0]
        X, v = tank_steady(a, F, D)
        out[f"CSTR_steady_{tag}"], out[f"CSTR_zone_fraction_{tag}"] = X, (v - 1) / 1000 / (1 + a)
    return out


def _check_limits():
    out = {f"XS_limit_a{a}_Da{D}": limit(a, N0 / a, D) for a, D in
           ((50, 0.01358), (50, 0.1358), (10, 0.0315), (10, 0.22), (10, 0.26), (50, 0.2125))}
    for a, D in ((10, 0.22), (50, 0.2125)):
        out[f"sigma20_error_a{a}_Da{D}"] = parts_error(a, N0, D, 20)
    out["II_P1b_limit_XS"] = limit(10, 0.105, 0.26, FOUR)
    out["rank_CSTR"], out["rank_BR"], out["rank_SBR"] = three_reactors(10, 2.0, 1.0)
    for a in (10, 50):
        for D in (0.005, 0.2):
            out[f"XQ_limit_a{a}_Da{D}"] = yield_q(a, D)
        out[f"slope_SBR_a{a}"], out[f"slope_CSTR_a{a}"] = slope_semibatch(a, N0), slope_tank(a, N0)
        out[f"slope_BR_a{a}"], out[f"slope_XQ_a{a}"] = slope_batch(a, N0), slope_q(a)
    return out


def check_rows():
    """The page's value for every row of ``data/check_values.csv``."""
    return {**_check_groups(), **_check_semibatch(), **_check_tank(), **_check_limits()}
