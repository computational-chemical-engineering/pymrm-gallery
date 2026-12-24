"""Batch transesterification of soybean oil with the constants of Noureddini and Zhu (1997).

Three reversible steps, triglyceride (TG) + methanol (A) = diglyceride (DG) + ester (E),
DG + A = MG + E and MG + A = GL + E (Eqs. 2 and 3 of the paper, p. 1459), in a well mixed isothermal
batch. Concentrations are scaled with the initial triglyceride concentration ``c0`` and time with
``theta = c0 t`` (mol min/L), so that neither ``c0`` nor the time unit enters the march.

pymrm supplies the Jacobian (`NumJac`), the nonlinear solve (`newton`) and `checks.find_roots`; the
BDF2 step weights are written out here. No plotting and no data loading.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from pymrm import NumJac, newton
from pymrm.checks import find_roots
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.sparse import eye_array
from scipy.stats import linregress

NAMES = ("k1", "k2", "k3", "k4", "k5", "k6")
PRINTED = np.ones(6)                                  # all six energies as Table 1 prints them
MINUS = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0])    # minus sign on both energies of the last step
ONLY5 = np.array([1.0, 1.0, 1.0, 1.0, -1.0, 1.0])
ONLY6 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
FIG5_SET = np.array([0.0393, 0.0892, 0.1305, 1.774, 0.4671, 0.0090])   # CHOSEN: one set that redraws Fig. 5
E5_FIG7 = 4668.0        # cal/mol, size of the slope of the k5 markers in Fig. 7
LAMBDA = 5.0            # stretching of the time grid
T_END = 90.0            # min, the length of the runs in the paper
K0 = 273.15


@dataclass(frozen=True)
class Config:
    """Every choice and every defect of the break table; the defaults are the page's.

    Parameters
    ----------
    R : float
        Gas constant, cal/(mol K) (CHOSEN, the paper prints none).
    c0, methanol : float
        Initial triglyceride (mol/L) and mol methanol per mol oil.
    target : float
        Ester yield whose time is compared.
    anchor : float
        Temperature (degC) at which the constants of Table 2 are taken to hold.
    minus : tuple
        Signs of the six energies in the case "with the minus signs".
    levels : tuple
        Time steps; the last two are extrapolated (second order).
    """

    R: float = 1.98720425864083
    c0: float = 0.82
    methanol: float = 6.0
    target: float = 0.70
    anchor: float = 50.0
    minus: tuple = tuple(MINUS.tolist())
    levels: tuple = (400, 800)
    scheme: str = "bdf2"            # "euler", "constant" (BDF2 weights of a constant step)
    k_scale: tuple = (1.0,) * 6     # factors on Table 2
    march_k4: float = 1.0           # factor on k4 in the march only
    root_invert_k2: bool = False    # K2 inverted in the equilibrium root only
    literal: bool = False           # d[TG]/dt as printed in Eq. 3
    # Table 1 and Figs. 6 and 7
    restore_signs: bool = False
    swap_first: bool = False        # the two columns of k1 at 6200 exchanged
    swap_last_step: bool = False    # the two columns of the last step exchanged
    k1_n1: float = 0.0              # another second-column entry for k1 at 6200
    log_base: float = 10.0
    reverse_T: bool = False
    # other studies
    half_unit: float = 0.0005
    fig5_from_oil: bool = False     # Fig. 5 started from pure oil at the first sample
    read_shift: float = 0.0         # points of conversion added to the readings of Figs. 2, 4 and 5
    use_lag: bool = True
    k7_scale: float = 1.0


def constants(T, k50, E, signs, cfg=Config()):
    """Rate constants at ``T`` (degC): ``k50 exp[-(s E/R)(1/T - 1/T_anchor)]`` (Eq. 4 with n = 0)."""
    x = 1.0 / (T + K0) - 1.0 / (cfg.anchor + K0)
    return np.asarray(k50) * np.exp(-np.asarray(signs) * np.asarray(E) / cfg.R * x)


# ----------------------------------------------------------------------------------------------- batch
def rates(u, k, literal=False):
    """Right-hand side of Eq. 3 for ``u`` of shape ``(n_case, n_s)``.

    Species last: TG, DG, MG, GL, E, A and, when ``k`` has eight columns, the extent of the overall
    ("shunt") reaction. ``literal`` uses the reverse term k2[DG][A] printed in d[TG]/dt.
    """
    TG, DG, MG, GL, E, A = u[:, :6].T
    r1 = k[:, 0] * TG * A - k[:, 1] * DG * E
    r2 = k[:, 2] * DG * A - k[:, 3] * MG * E
    r3 = k[:, 4] * MG * A - k[:, 5] * GL * E
    s = r1 + r2 + r3
    d = [-r1, r1 - r2, r2 - r3, r3, s, -s]
    if literal:
        d[0] = -k[:, 0] * TG * A + k[:, 1] * DG * A
    if k.shape[1] == 8:
        r7 = k[:, 6] * TG * A**3 - k[:, 7] * GL * E**3
        d = [d[0] - r7, d[1], d[2], d[3] + r7, s + 3 * r7, -s - 3 * r7, r7]
    return np.stack(d, axis=1)


def time_grid(end, n):
    """Grid of ``n`` steps on ``[0, end]``, finer at the start (nested under doubling of ``n``)."""
    return end * np.expm1(LAMBDA * np.linspace(0.0, 1.0, n + 1)) / np.expm1(LAMBDA)


class March:
    """One implicit march of many batches at once (BDF2 with variable steps, first step backward Euler).

    Parameters
    ----------
    k : array_like, shape (n_case, 6 or 8)
        Rate constants.
    theta : numpy.ndarray
        Time grid.
    methanol : float or array_like
        mol methanol per mol oil, for a start with pure oil.
    u0 : array_like, optional
        Start composition per case; default pure oil and methanol.
    """

    def __init__(self, k, theta, methanol=6.0, u0=None, scheme="bdf2", literal=False):
        self.k = np.atleast_2d(np.asarray(k, dtype=float))
        self.theta = theta
        self.literal = literal
        n, n_s = len(self.k), 6 if self.k.shape[1] == 6 else 7
        if u0 is None:
            u0 = np.zeros((n, n_s))
            u0[:, 0] = 1.0
            u0[:, 5] = methanol
        jac = NumJac((n, n_s))                         # reaction couples the species (last axis) only
        eye = eye_array(n * n_s, format="csc")
        u = np.empty((len(theta), n, n_s))
        u[0] = u0
        f = self.rhs
        for i in range(1, len(theta)):
            dt = theta[i] - theta[i - 1]
            if i == 1 or scheme == "euler":
                b, old = 1.0, u[i - 1]
            else:
                w = 1.0 if scheme == "constant" else dt / (theta[i - 1] - theta[i - 2])
                b = (1 + w) / (1 + 2 * w)
                old = u[i - 1] + w * w / (1 + 2 * w) * (u[i - 1] - u[i - 2])

            def residual(v, b=b, old=old, dt=dt):
                s, js = jac(f, v)
                return (v - old - b * dt * s).reshape(-1, 1), eye - b * dt * js

            r = newton(residual, u[i - 1], tol=1e-13, rtol=1e-13, maxfev=30, stagnation=True)
            if not r.success:
                raise RuntimeError(f"step {i}: {r.message}")
            u[i] = r.x.reshape(n, n_s)
        self.u = u
        self.f = np.array([f(v) for v in u])

    def rhs(self, v):
        """Rates of all cases at the state ``v``."""
        return rates(v, self.k, self.literal)

    def state(self, j):
        """Hermite interpolant in ``theta`` of the state of case ``j``."""
        return CubicHermiteSpline(self.theta, self.u[:, j], self.f[:, j], axis=0)

    def ester(self, j):
        """Hermite interpolant in ``theta`` of the ester concentration of case ``j``."""
        return CubicHermiteSpline(self.theta, self.u[:, j, 4], self.f[:, j, 4])

    def balance_error(self):
        """Largest drift of the glyceride sum and of ester plus methanol."""
        d1 = self.u[:, :, :4].sum(2)
        d2 = self.u[:, :, 4] + self.u[:, :, 5]
        return float(max(abs(d1 - d1[0]).max(), abs(d2 - d2[0]).max()))


def crossing(ester, end, target):
    """``theta`` at which the yield ``E/3`` passes ``target``; nan when it is not reached by ``end``."""
    r = find_roots(lambda th: float(ester(th)) / 3.0 - target, 0.0, end, n_scan=48, xtol=1e-13)["roots"]
    if len(r) > 1:
        raise RuntimeError(f"{len(r)} crossings of the yield {target}")
    return r[0] if r else np.nan


def extrapolate(values):
    """Limit of second-order values from the last two levels (step halved)."""
    a, b = np.asarray(values[-2]), np.asarray(values[-1])
    return b + (b - a) / 3.0


def ladder(cfg, k, methanol=None, end=None, u0=None):
    """March the cases ``k`` on every level of ``cfg``."""
    k = np.atleast_2d(np.asarray(k, dtype=float)).copy()
    k[:, 3] *= cfg.march_k4
    end = cfg.c0 * T_END if end is None else end
    m = cfg.methanol if methanol is None else methanol
    return [March(k, time_grid(end, n), m, u0, cfg.scheme, cfg.literal) for n in cfg.levels]


def times(sols, target, c0):
    """Times (min) to ``target`` for every case, extrapolated in the time step."""
    return extrapolate([[crossing(s.ester(j), s.theta[-1], target) for j in range(len(s.k))] for s in sols]) / c0


def equilibrium(k, methanol=6.0, invert_k2=False):
    """Equilibrium ester yield and glyceride fractions (TG, DG, MG, GL) from three ratios of constants.

    With ``rho = A/E`` the glycerides stand as ``1 : K1 rho : K1 K2 rho^2 : K1 K2 K3 rho^3``; one root in E.
    """
    K1, K2, K3 = k[0] / k[1], k[2] / k[3], k[4] / k[5]
    if invert_k2:
        K2 = 1.0 / K2

    def fractions(E):
        rho = (methanol - E) / E
        w = np.array([1.0, K1 * rho, K1 * K2 * rho**2, K1 * K2 * K3 * rho**3])
        return w / w.sum()

    r = find_roots(lambda E: E - fractions(E) @ np.array([0.0, 1.0, 2.0, 3.0]), 1e-6,
                   min(3.0, methanol) * (1 - 1e-12), xtol=1e-15)["roots"]
    if len(r) != 1:
        raise RuntimeError(f"{len(r)} equilibrium roots")
    return r[0] / 3.0, fractions(r[0])


# --------------------------------------------------------------------------------- function for reuse
def time_to_yield(T, target, k50, E, signs, methanol=6.0, c0=0.82, max_time=2000.0):
    """Time (min) to an ester yield from pure oil, for one temperature.

    Parameters
    ----------
    T : float
        Temperature, degC; 30 to 70 (the range of the measurements), otherwise a ValueError.
    target : float
        Ester yield, 0 to 1; a target at or above the equilibrium yield raises a ValueError.
    k50, E, signs : array_like
        Six constants at 50 degC (L/(mol min)), six energies as printed (cal/mol) and their signs. There
        is no default for the signs: `MINUS` follows p. 1462 of the paper, `PRINTED` follows Table 1.
    methanol, c0 : float
        mol methanol per mol oil and mol/L triglyceride at the start.
    max_time : float
        Longest batch tried, min; a longer time raises a RuntimeError.
    """
    if not 30.0 <= T <= 70.0:
        raise ValueError(f"{T} degC lies outside 30 to 70 degC, the range of the measurements")
    k = constants(T, k50, E, signs)
    y_eq = equilibrium(k, methanol)[0]
    if not 0.0 < target < y_eq:
        raise ValueError(f"target {target}: the equilibrium yield is {y_eq:.4f}")
    end = T_END
    while end <= max_time:
        t = times(ladder(Config(c0=c0, methanol=methanol, levels=(400, 800)), k, end=c0 * end), target, c0)[0]
        if np.isfinite(t):
            return float(t)
        end *= 3.0
    raise RuntimeError(f"the yield {target} is not reached in {max_time} min")


# --------------------------------------------------------------------------------------------- studies
def table1(cfg, data):
    """Table 1 against itself, the factors of p. 1462 and the markers of Figs. 6 and 7."""
    t = data["table1"]
    E = np.array([t[t.N_Re == n].E_n0_cal_mol for n in (6200, 12400)], dtype=float)     # (N_Re, constant)
    F = np.array([t[t.N_Re == n].E_n1_cal_mol for n in (6200, 12400)], dtype=float)
    if cfg.k1_n1:
        F[0, 0] = cfg.k1_n1
    if cfg.swap_first:
        E[0, 0], F[0, 0] = F[0, 0], E[0, 0]
    if cfg.swap_last_step:
        E[:, 4:], F[:, 4:] = F[:, 4:].copy(), E[:, 4:].copy()
    if cfg.restore_signs:
        E[:, 4:] *= -1
        F[:, 4:] *= -1
    d = E - F
    lo, hi = cfg.R * (30 + K0), cfg.R * (70 + K0)
    L = np.log(10.0)
    f = data["folds"]
    ln_f = np.log(f.factor.to_numpy(float)) * np.where(f.direction == "increase", 1.0, -1.0)
    fold_E = cfg.R * ln_f / (1 / (30 + K0) - 1 / (70 + K0))
    slope, se = np.empty((2, 6)), np.empty((2, 6))
    m = data["fig67"]
    for a, n in enumerate((6200, 12400)):
        for b, name in enumerate(NAMES):
            q = m[(m.N_Re == n) & (m.constant == name)].sort_values("T_C")
            T = q.T_C.to_numpy(float) + K0
            y = q.log10_k.to_numpy(float) * np.log(cfg.log_base)
            fit = linregress(1 / T, y[::-1] if cfg.reverse_T else y)
            slope[a, b], se[a, b] = -cfg.R * fit.slope, cfg.R * fit.stderr
    T5 = np.array([30, 40, 50, 60, 70.0]) + K0
    return dict(E=E, F=F, d=d, lo=lo, hi=hi, lo10=L * lo, hi10=L * hi, fold_E=fold_E, slope=slope, se=se,
                equal_weights=-cfg.R * np.polyfit(1 / T5, np.log(T5), 1)[0],
                off_n0=abs(abs(slope) / abs(E) - 1), off_n1=abs(abs(slope) / abs(F) - 1))


def inputs(cfg, data):
    """Table 2 (without shunt), the two energy columns for n = 0 and the constants read from Figs. 6 and 7."""
    k = data["table2"].without_shunt.to_numpy(float)[:6] * np.array(cfg.k_scale)
    t = data["table1"]
    E62, E124 = (t[t.N_Re == n].E_n0_cal_mol.to_numpy(float) for n in (6200, 12400))
    m = data["fig67"]
    own = {(fig, T): cfg.log_base ** m[(m.figure == fig) & (m.T_C == T)].sort_values("constant").log10_k.to_numpy(float)
           for fig in (6, 7) for T in (30, 40, 50, 60, 70)}
    E7 = E62.copy()
    E7[4] = E5_FIG7
    return dict(k50=k, E62=E62, E124=E124, E5fig7=E7, own=own)


def yields_at(sols, j, t, c0):
    """Ester yield of case ``j`` at the times ``t`` (min), extrapolated in the time step."""
    return extrapolate([s.ester(j)(c0 * np.asarray(t, dtype=float)) / 3.0 for s in sols])


def sign_study(cfg, data):
    """The batch at 50 C and at 30, 40, 60 and 70 C with both readings of the signs."""
    q = inputs(cfg, data)
    S = {"p": PRINTED, "m": np.array(cfg.minus), "only5": ONLY5, "only6": ONLY6}
    cases = [(50, "p")] + [(T, s) for T in (30, 40, 60, 70) for s in "pm"] + [(70, "only5"), (70, "only6")]
    k = {c: constants(c[0], q["k50"], q["E62"], S[c[1]], cfg) for c in cases}
    sols = ladder(cfg, [k[c] for c in cases])
    at = {c: j for j, c in enumerate(cases)}
    t = dict(zip(cases, times(sols, cfg.target, cfg.c0)))
    y = {c: equilibrium(k[c], cfg.methanol)[0] for c in cases}
    # a second target at 30 C, close to the equilibrium yield, needs a longer batch than 90 min
    slow = ladder(cfg, [k[30, "p"], k[30, "m"]], end=200.0 * cfg.c0)
    late = times(slow, 0.74, cfg.c0)
    # the target at which the two times to it at 30 C are equal
    top = min(0.745, min(y[30, "p"], y[30, "m"]) - 0.005)
    out = []
    for z in slow:
        a, b, end = z.ester(0), z.ester(1), z.theta[-1]
        r = find_roots(lambda Y: crossing(b, end, Y) - crossing(a, end, Y), 0.3, top, n_scan=30, xtol=1e-10)["roots"]
        out.append(r[0] if len(r) == 1 else np.nan)
    # Table 1, second column: k = A T exp(-E/RT) through the same constants at the anchor
    F62 = data["table1"][data["table1"].N_Re == 6200].E_n1_cal_mol.to_numpy(float)
    kn = [constants(70, q["k50"], F62, s, cfg) * (70 + K0) / (cfg.anchor + K0) for s in (PRINTED, np.array(cfg.minus))]
    t_n1 = times(ladder(cfg, kn), cfg.target, cfg.c0)
    return dict(cases=cases, at=at, k=k, sols=sols, t=t, y=y, late=late, order_change=float(extrapolate(out)), t_n1=t_n1,
                ratio={T: t[T, "m"] / t[T, "p"] for T in (30, 40, 60, 70)})


def target_scan(cfg, study, targets):
    """Ratio of the two times at 70 C for each target yield, and the target with the largest ratio."""
    a, b = study["at"][70, "p"], study["at"][70, "m"]
    out = []
    for s in study["sols"]:
        end, ea, eb = s.theta[-1], s.ester(a), s.ester(b)
        da, db = ea.derivative(), eb.derivative()

        def slope(Y):                                  # d ln(ratio)/dY, up to the factor 3
            ta, tb = crossing(ea, end, Y), crossing(eb, end, Y)
            return 1 / (tb * float(db(tb))) - 1 / (ta * float(da(ta)))

        r = find_roots(slope, 0.05, 0.85, n_scan=40, xtol=1e-10)["roots"]
        Y = r[0] if len(r) == 1 else np.nan
        out.append([crossing(eb, end, v) / crossing(ea, end, v) for v in (*targets, Y)] + [Y])
    v = extrapolate(out)
    return dict(ratio=v[:-2], max=float(v[-2]), at=float(v[-1]))


def equal_time(cfg, study):
    """Yield difference (minus signs less printed) at 5 min, and the time at which it vanishes, 70 C."""
    a, b = study["at"][70, "p"], study["at"][70, "m"]
    gap = float(yields_at(study["sols"], b, 5.0, cfg.c0) - yields_at(study["sols"], a, 5.0, cfg.c0))
    cross = []
    for s in study["sols"]:
        ea, eb = s.ester(a), s.ester(b)
        r = find_roots(lambda t: float(eb(cfg.c0 * t) - ea(cfg.c0 * t)), 0.5, T_END, n_scan=60)["roots"]
        cross.append(r[0] if len(r) == 1 else np.nan)
    return dict(gap5=gap, cross=float(extrapolate(cross)))


def mg_maximum(cfg, study, sign):
    """Time (min) and size of the largest monoglyceride fraction at 70 C."""
    j = study["at"][70, sign]
    out = []
    for s in study["sols"]:
        z = s.state(j)
        r = find_roots(lambda th: float(rates(z(th)[None, :], s.k[j:j + 1])[0, 2]), 0.05, 20.0)["roots"]
        if len(r) != 1:
            raise RuntimeError(f"{len(r)} extremes of MG")
        out.append((r[0] / cfg.c0, float(z(r[0])[2])))
    return extrapolate(out)


def alternatives(cfg, data):
    """Ratio of the times and difference of the equilibrium yields at 70 C for other sets of constants."""
    q = inputs(cfg, data)
    k3 = q["k50"].copy()
    k3[2] = 0.136
    sets = [(f"{a}_{e}", k, q[E], cfg.methanol) for a, k in (("T2", q["k50"]), ("fig5", FIG5_SET), ("fig6", q["own"][6, 50]), ("fig7", q["own"][7, 50]))
            for e, E in (("E6200", "E62"), ("E12400", "E124"), ("E5fig7", "E5fig7"))]
    sets += [("meoh5.4", q["k50"], q["E62"], cfg.methanol * 0.9), ("k3_0.136", k3, q["E62"], cfg.methanol)]
    k = [constants(70, k, E, s, cfg) for _, k, E, _ in sets for s in (PRINTED, np.array(cfg.minus))]
    m = np.repeat([s[3] for s in sets], 2)
    sols = ladder(cfg, k, methanol=m)
    t, t80 = times(sols, cfg.target, cfg.c0), times(sols, 0.8, cfg.c0)
    y = np.array([equilibrium(a, b)[0] for a, b in zip(k, m)])
    n = [s[0] for s in sets]
    return dict(names=n, ratio=dict(zip(n, t[1::2] / t[::2])), dy=dict(zip(n, y[1::2] - y[::2])), ratio80=dict(zip(n, t80[1::2] / t80[::2])))


def corners(cfg, data):
    """The 64 corners of the half units of Table 2: ratios, yield differences and yields at 50 C."""
    q = inputs(cfg, data)
    ks = [q["k50"] + cfg.half_unit * np.array(s) for s in product((-1, 1), repeat=6)]
    k = [constants(70, a, q["E62"], s, cfg) for a in ks for s in (PRINTED, np.array(cfg.minus))]
    sols = ladder(cfg, k)
    t, t80 = times(sols, cfg.target, cfg.c0), times(sols, 0.8, cfg.c0)
    y = np.array([equilibrium(a, cfg.methanol)[0] for a in k])
    return dict(ratio=t[1::2] / t[::2], ratio80=t80[1::2] / t80[::2], dy=y[1::2] - y[::2],
                y50=np.array([equilibrium(a, cfg.methanol)[0] for a in ks]))


def own_constants(cfg, data):
    """The markers of Figs. 6 and 7 at each temperature as constants, without an Arrhenius line."""
    q = inputs(cfg, data)
    keys = [(f, T) for f in (6, 7) for T in (30, 40, 50, 60, 70)]
    t = dict(zip(keys, times(ladder(cfg, [q["own"][c] for c in keys]), cfg.target, cfg.c0)))
    y = {c: equilibrium(q["own"][c], cfg.methanol)[0] for c in keys}
    rms, line = {}, {}
    for f, E in ((7, "E62"), (6, "E124")):             # each figure with the energies of its own N_Re
        for tag, s in (("p", PRINTED), ("m", np.array(cfg.minus))):
            line[f, tag] = [equilibrium(constants(T, q["k50"], q[E], s, cfg), cfg.methanol)[0] for T in (30, 40, 50, 60, 70)]
            e = [line[f, tag][i] - y[f, T] for i, T in enumerate((30, 40, 50, 60, 70)) if T != 50]
            rms[f, tag] = float(np.sqrt(np.mean(np.square(e))))
    return dict(t=t, y=y, rms=rms, line=line)


def conversions(cfg, data):
    """RMS (points) of the model on Figs. 3 and 4 for both readings, each run shifted by one lag.

    The lag runs from 0 to the time of the first sample (0.01 min steps, 0.02 for Fig. 3); the smallest
    RMS counts. The constants are Table 2 with the energies for N_Re = 6200. Also the times to the
    target yield: of the markers of Figs. 4 and 2 (linear between markers) and of the model with the lag.
    """
    q = inputs(cfg, data)
    out = {}
    runs = [(4, T) for T in (30, 40, 50, 60, 70)] + [(3, 60), (3, 70)]
    k = [constants(T, q["k50"], q["E62"], s, cfg) for _, T in runs for s in (PRINTED, np.array(cfg.minus))]
    sols = ladder(cfg, k)
    for i, (fig, T) in enumerate(runs):
        d = data[f"fig{fig}"]
        d = d[d.T_C == T]
        t, y = d.t_min.to_numpy(float), d.conversion_percent.to_numpy(float) + (cfg.read_shift if fig == 4 else 0.0)
        dl = 0.01 if fig == 4 else 0.02
        lags = np.arange(0.0, t[0] + dl / 2, dl) if cfg.use_lag else np.zeros(1)
        for j, tag in enumerate("pm"):
            tt = np.maximum(t[None, :] - lags[:, None], 0.0)
            v = 100 * yields_at(sols, 2 * i + j, tt, cfg.c0)
            e = np.sqrt(((v - y) ** 2).mean(axis=1))
            b = int(np.argmin(e))
            out[fig, T, tag] = dict(rms=float(e[b]), lag=float(lags[b]), last=float(v[b, -1] - y[-1]))
        if fig == 4:
            out["fig4", T] = float(np.interp(100 * cfg.target, y, t)) if y[-1] >= 100 * cfg.target else np.nan
            out["end4", T] = (float(t[-1]), float(y[-1]))
    model_t = times(sols, cfg.target, cfg.c0)
    for i, (fig, T) in enumerate(runs):
        if fig == 4:
            for j, tag in enumerate("pm"):
                out["lagged", T, tag] = float(model_t[2 * i + j]) + out[fig, T, tag]["lag"]
    d = data["fig2"]
    out["fig2"] = float(np.interp(100 * cfg.target, d.conversion_percent.to_numpy(float) + cfg.read_shift, d.t_min.to_numpy(float)))
    return out


def fig5(cfg, data):
    """RMS (mol/L) of several sets of constants on the drawn curves of Fig. 5, from the first sample on."""
    q = inputs(cfg, data)
    d, s = data["fig5"], data["fig5_start"].set_index("species").mol_L
    t = d.t_min.to_numpy(float) - 2.0
    C = d[["E", "GL", "TG", "DG", "MG"]].to_numpy(float)
    G = float(s[["TG", "DG", "MG", "GL"]].sum())
    k, k3, kf = q["k50"], q["k50"].copy(), FIG5_SET.copy()
    k3[2] = 0.136
    sets = [("Table 2, per minute", k, 1.0), ("Table 2, per second", 60 * k, 1.0), ("Table 2, per hour", k / 60, 1.0),
            ("Fig. 6 at 50 C", q["own"][6, 50], 1.0), ("Fig. 7 at 50 C", q["own"][7, 50], 1.0),
            ("Table 2, methanol 5.4", k, 0.9), ("Table 2, k3 = 0.136", k3, 1.0), ("Fig. 5 set", kf, 1.0)]
    u0 = np.zeros((len(sets), 6))
    for i, (_, _, a) in enumerate(sets):
        u0[i] = [s.TG, s.DG, s.MG, s.GL, s.E, a * cfg.methanol * G - s.E]
        if cfg.fig5_from_oil:
            u0[i] = [G, 0, 0, 0, 0, a * cfg.methanol * G]
    sols = ladder(cfg, [a[1] for a in sets], end=88.0, u0=u0)
    rms, ester = {}, {}
    for j, (name, _, _) in enumerate(sets):
        M = extrapolate([z.state(j)(t)[:, [4, 3, 0, 1, 2]] for z in sols])
        rms[name] = float(np.sqrt(((M - C) ** 2).mean()))
        ester[name] = float(M[-1, 0])
    # time to the target yield on the clock of Fig. 5: Table 2 from the first sample, and the drawn curves
    j = 0
    t_model = 2.0 + float(extrapolate([crossing(z.ester(j), 88.0, cfg.target * G) for z in sols]))
    y_drawn = C[:, 0] / 3 / C[:, 1:].sum(1) + cfg.read_shift / 100
    td = d.t_min.to_numpy(float)
    drawn_curve = PchipInterpolator(td, y_drawn)          # the digitised points are sparse here
    roots = find_roots(lambda x: float(drawn_curve(x)) - cfg.target, td[0], td[-1], n_scan=60)["roots"]
    t_drawn = float(roots[0]) if len(roots) == 1 else np.nan
    return dict(t70_model=t_model, t70_drawn=t_drawn, rms=rms, ester=ester, drawn=float(C[-1, 0]), drawn_yield=float(C[-1, 0] / 3 / C[-1, 1:].sum()), sols=sols, names=[a[0] for a in sets])


def shunt(cfg, data):
    """The overall ("shunt") reaction of Eq. 2 with the second column of Table 2, 50 C."""
    k = data["table2"].with_shunt.to_numpy(float).copy()
    k[6] *= cfg.k7_scale
    scaled = k.copy()
    scaled[6:] *= cfg.c0**2                             # fourth-order terms in the scaled concentrations
    a, b = ladder(cfg, scaled), ladder(cfg, k[:6])
    share, dy = [], []
    for p, r in zip(a, b):
        z = p.state(0)
        share.append([float(z(cfg.c0 * t)[6] / (1 - z(cfg.c0 * t)[0])) for t in (10, 30)])
        e, g = p.ester(0), r.ester(0)
        de, dg = e.derivative(), g.derivative()
        roots = find_roots(lambda th: float(de(th) - dg(th)), 0.05 * cfg.c0, cfg.c0 * T_END, n_scan=100)["roots"]
        dy.append(max(abs(float(e(th) - g(th))) / 3 for th in (*roots, cfg.c0 * T_END)))
    cs = [k[:6] + cfg.half_unit * np.array(s) for s in product((-1, 1), repeat=6)]
    return dict(share=extrapolate(share), dy=float(extrapolate(dy)), rate_ratio=k[6] * (cfg.methanol * cfg.c0) ** 2 / k[0],
                K=float(np.prod(k[:6:2] / k[1:6:2])), k78=k[6] / k[7], K_max=max(float(np.prod(c[::2] / c[1::2])) for c in cs))


def literal_sum(cfg, data):
    """Glyceride sum after 90 min at 50 C with d[TG]/dt as printed in Eq. 3 (1 when mass is conserved)."""
    k = inputs(cfg, data)["k50"]
    sols = [March(k, time_grid(cfg.c0 * T_END, n), cfg.methanol, None, cfg.scheme, True) for n in cfg.levels]
    return float(extrapolate([s.u[-1, 0, :4].sum() for s in sols]))


def validation(cfg, data):
    """Orders on three levels, limits, equilibrium by two routes and the balance error, 70 C."""
    levels = (*cfg.levels, 2 * cfg.levels[-1])
    q = inputs(cfg, data)
    k = [constants(70, q["k50"], q["E62"], s, cfg) for s in (PRINTED, np.array(cfg.minus))]
    kk = np.array(k)
    kk[:, 3] *= cfg.march_k4
    end = cfg.c0 * T_END
    sols = [March(kk, time_grid(end, n), cfg.methanol, None, cfg.scheme, cfg.literal) for n in levels]
    t = np.array([[crossing(s.ester(j), end, cfg.target) / cfg.c0 for j in (0, 1)] for s in sols])
    long = March(kk, time_grid(2500.0, 400), cfg.methanol, None, cfg.scheme, cfg.literal)
    eq = [equilibrium(a, cfg.methanol, cfg.root_invert_k2)[0] for a in k]

    return dict(t=t, orders=np.log2(abs((t[0] - t[1]) / (t[1] - t[2]))), limit=extrapolate(t), balance=max(s.balance_error() for s in sols),
                eq_gap=max(abs(long.u[-1, j, 4] / 3 - eq[j]) for j in (0, 1)))


def check_rows(cfg, data, base):
    """The page's value for every row of ``data/check_values.csv``; ``base`` holds the studies already run."""
    a, s, alt, co, sh = base["table1"], base["signs"], base["alternatives"], base["corners"], base["shunt"]
    q = inputs(cfg, data)
    v = {"T1_dE_step3_max": a["d"][:, 4:].max(), "T1_dE_step12_min": a["d"][:, :4].min(), "T1_RTmin": a["lo"], "T1_RTmax": a["hi"],
         "T1_ln10RTmin": a["lo10"], "T1_ln10RTmax": a["hi10"], "T1_RTw_equal_weights": a["equal_weights"]}
    d = abs(a["d"])
    v["T1_n_outside_RT"] = int(((d < a["lo"]) | (d > a["hi"])).sum())
    v["T1_n_inside_ln10RT"] = int(((d > a["lo10"]) & (d < a["hi10"])).sum())
    v.update({f"fold_E{i + 1}": x for i, x in enumerate(a["fold_E"])})
    E = q["E62"]
    v["dH3_printed"] = E[4] - E[5]
    v["dHtot_p"], v["dHtot_m"] = (float((g * E) @ np.array([1, -1, 1, -1, 1, -1])) for g in (PRINTED, MINUS))
    v["K_total"] = float(np.prod(q["k50"][::2] / q["k50"][1::2]))
    v["yeq_50"], w = equilibrium(q["k50"], cfg.methanol)
    v.update({f"xeq_{n}_50": x for n, x in zip(("TG", "DG", "MG", "GL"), w)})
    v.update({f"y_{t}min_50": x for t, x in zip((5, 10, 30, 90), yields_at(s["sols"], 0, (5, 10, 30, 90), cfg.c0))})
    t80 = dict(zip(s["cases"], times(s["sols"], 0.8, cfg.c0)))
    v["t80_50"], v["t70_50"] = t80[50, "p"], s["t"][50, "p"]
    for T in (30, 40, 60, 70):
        for g in "pm":
            v[f"yeq_{T}_{g}"] = s["y"][T, g]
            v[f"t70_{T}_{g}"] = s["t"][T, g]
        v[f"t70_ratio_{T}"] = s["ratio"][T]
    for T in (60, 70):
        v[f"t80_{T}_p"], v[f"t80_{T}_m"] = t80[T, "p"], t80[T, "m"]
        v[f"t80_ratio_{T}"] = t80[T, "m"] / t80[T, "p"]
    for g in "pm":
        v[f"tMGmax_70_{g}"], v[f"xMGmax_70_{g}"] = mg_maximum(cfg, s, g)
        v[f"t70_70_{g}"] = s["t"][70, g]
    for g in ("only5", "only6"):
        v[f"t70_70_{g}"], v[f"yeq_70_{g}"] = s["t"][70, g], s["y"][70, g]
    Y = (0.5, 0.6, 0.7, 0.85)
    v.update({f"ratio70_Y{round(100 * y)}": r for y, r in zip(Y, target_scan(cfg, s, Y)["ratio"])})
    for n, z in (("corner_ratio70", co["ratio80"]), ("corner_dyeq70", co["dy"]), ("corner_yeq50", co["y50"]), ("corner_ratio70_t70", co["ratio"])):
        v[n + "_min"], v[n + "_max"] = z.min(), z.max()
    for n in alt["names"][:12]:
        v[f"prod_t70ratio_{n}"], v[f"prod_dyeq_{n}"] = alt["ratio"][n], alt["dy"][n]
    for n in ("T2_E12400", "fig5_E6200", "fig6_E12400", "fig7_E6200", "T2_E5fig7"):
        v[f"alt_ratio70_{n}"], v[f"alt_dyeq70_{n}"] = alt["ratio80"][n], alt["dy"][n]
    for n in ("meoh5.4", "k3_0.136"):
        v[f"repair_t70ratio_{n}"] = alt["ratio"][n]
    v.update(shunt_k7A0sq_over_k1=sh["rate_ratio"], shunt_K123=sh["K"], shunt_k7_over_k8=sh["k78"], shunt_K123_corner_max=sh["K_max"],
             shunt_k7k8_corner_min=7.835e-5 / 1.585e-5, shunt_share_10min=sh["share"][0], shunt_share_30min=sh["share"][1], shunt_max_dy=sh["dy"])
    v["literal_eq3_glycerides_90min"] = base["literal"]
    return v
