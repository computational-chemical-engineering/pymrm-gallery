"""The studies of page I1.17: each returns numbers, takes its defect as an argument, and draws nothing."""

from dataclasses import replace

import numpy as np

import model as M

KEYS = [(h, r, s) for h, r in M.SETS for s in M.SCHEMES]
_K990 = np.exp(-60.0e3 / (M.R_GAS * 990.0))


def times(**factors):
    """A change that multiplies fields of a ``Case``."""
    return lambda c: replace(c, **{k: getattr(c, k) * f for k, f in factors.items()})


def put(**values):
    """A change that sets fields of a ``Case``."""
    return lambda c: replace(c, **values)


def rate_without_T(c):
    """The reduction rate constant fixed at its value at 990 K."""
    return replace(c, E_red=0.0, k_red=c.k_red * _K990)


SCAN = {
    "base": times(),
    "conductivity / 2": times(lam0=0.5, lam1=0.5, lam2=0.5),
    "conductivity x 2": times(lam0=2, lam1=2, lam2=2),
    "reduction rate / 1.5": times(k_red=1 / 1.5),
    "reduction rate x 3": times(k_red=3),
    "oxidation rate / 2": times(k_ox=0.5),
    "solid heat capacity + 10 %": times(cp_solid=1.1),
    "solid heat capacity - 10 %": times(cp_solid=0.9),
    "heat of oxidation - 5 %": times(q_ox=0.95),
    "heat of reduction + 20 %": times(q_red=1.2),
    "bed 0.75 m": put(L=0.75),
    "bed 2 m": put(L=2.0),
    "air flow x 2": put(G_air=2.0),
    "air flow / 2": put(G_air=0.5),
    "fuel flow / 2": put(G_fuel=0.05),
    "copper oxide 25 %": put(w_CuO=0.25),
    "feed 923 K": put(T_feed=923.0),
    "fuel stopped at 0.02": put(w_stop=0.02),
    "fuel stopped at 0.10": put(w_stop=0.10),
    "air stopped at 1150 K": put(T_stop=1150.0),
    "air stopped at 1100 K": put(T_stop=1100.0),
    "reduction rate without T effect": rate_without_T,
}


def cases(change=None, keys=KEYS):
    """The beds ``keys`` (heat data, rate law, scheme) with one change."""
    change = change or (lambda c: c)
    return [change(M.make(*k)) for k in keys]


def starts(keys, n, from_=None):
    """Starting states: the periodic state of another run where there is one, else an even bed."""
    if from_ is not None:
        return [M.resample(from_[k]["state"], n) for k in keys]
    return [M.warm(910.0, 1.0, n) if M.SCHEMES[k[2]][1] else M.warm(873.0, 1.0, n) for k in keys]


def cycles(change=None, keys=KEYS, n=100, fine=2.0, from_=None, **kw):
    """Periodic cycles of the beds ``keys``; a dict by key."""
    keys = list(keys)
    return dict(zip(keys, M.run_cycles(cases(change, keys), n, fine, start=starts(keys, n, from_), **kw)))


def pairs(keys=KEYS):
    """The (heat data, rate law) pairs in ``keys``."""
    return list(dict.fromkeys(k[:2] for k in keys))


def gains(B):
    """Points gained by mixing, per set: both, before the air only, after the air only."""
    out = {}
    for p in pairs(B):
        out[p] = {s: B[(*p, s)]["share"] - B[(*p, "none")]["share"] for s in M.SCHEMES if (*p, s) in B and s != "none"}
    return out


# --- single half cycles of the 2007 paper ------------------------------------------------------------------------
START_10B = {          # Fig. 10a, temperature above 873 K in units of 100 K along the bed
    "a": lambda x: 0 * x,
    "b": lambda x: np.clip(1 - x / 0.2, 0, None),
    "c": lambda x: 1.5 * np.clip(1 - x / 0.3, 0, None)}


def oxidations(runs, n=200, fine=1.0, t_end=2200.0):
    """Oxidise fully reduced beds with air and no stop rule.

    ``runs`` is a list of (Case, name of the starting profile). Returns per bed: the outlet record, the temperature at
    1000 s, the times at which the outlet falls through 1050 and 1000 K, and the late peak (after 1200 s).
    """
    cs = [c for c, _ in runs]
    x = (np.arange(n) + 0.5) / n
    u = np.zeros((len(cs), n, 3))
    for i, (_, name) in enumerate(runs):
        u[i, :, 1] = START_10B[name](x)
    b = M.Beds(cs, n)
    t, T, _ = b.half_cycle(u, True, M._clocks(cs, fine)[1], t_end=t_end)["rec"]
    out = []
    for i in range(len(cs)):
        late = t[:, i] > 1000
        fall = lambda v: float(np.interp(-v, -T[late, i], t[late, i]))     # noqa: E731, B023
        top = _vertex(t[t[:, i] > 1200, i], T[t[:, i] > 1200, i])
        out.append(dict(t=t[:, i], T=T[:, i], T1000=float(np.interp(1000, t[:, i], T[:, i])), t1050=fall(1050.0),
                        t1000=fall(1000.0), peak=top))
    return out


def _vertex(t, T):
    """Largest value of a record, refined with the parabola through its three highest neighbours."""
    k = int(np.argmax(T))
    if k in (0, len(T) - 1):
        return float(T[k])
    a = np.polyfit(t[k - 1:k + 2] - t[k], T[k - 1:k + 2], 2)
    return float(T[k] - a[1] ** 2 / (4 * a[0])) if a[0] < 0 else float(T[k])


def front_at(cs, t_end=240.0, n=200, fine=1.0):
    """The oxygen front in the bed at ``t_end``: places where the O2 mass fraction is 0.9, 0.5, 0.1 of the feed."""
    b = M.Beds(cs, n)
    u = b.half_cycle(np.zeros((len(cs), n, 3)), True, M._clocks(cs, fine)[1], t_end=t_end)["u"]
    out = []
    for i, c in enumerate(cs):
        fo, fn, _, _ = c.flows
        f = np.concatenate([[1.0], u[i, :, 0]]) * fo * M.M["O2"]
        w = f / (f + fn * M.M["N2"]) / c.w_O2
        out.append([float(np.interp(-v, -w, np.linspace(0, c.L, n + 1))) for v in (0.9, 0.5, 0.1)])
    return np.array(out)


FIT = ("q_ox", "cp_solid", "lam0", "k_ox")       # the four constants of set F that were fitted


def fit_check(target, n=200, fine=1.0):
    """Residuals of the fit of set F to Figs. 7a and 8 and the correction that one Newton step would still make.

    ``target`` = (plateau K, time at 1050 K, time at 1000 K, length of the O2 front from 0.9 to 0.1 in m). Also
    returns the records of the beds a (sets F and P), b and c (Fig. 10).
    """
    F, P = M.make("F", "Fig. 16"), M.make("P", "Fig. 16")
    moved = [replace(F, **{k: getattr(F, k) * 1.01}) for k in FIT]
    r = oxidations([(F, "a"), (P, "a"), (F, "b"), (F, "c"), (P, "b"), (P, "c")] + [(c, "a") for c in moved], n, fine)
    w = front_at([F, P] + moved, n=n, fine=fine)
    length = w[:, 2] - w[:, 0]
    y = lambda q, w_: np.array([q["T1000"], q["t1050"], q["t1000"], w_])     # noqa: E731
    y0 = y(r[0], length[0])
    J = np.array([(y(r[6 + k], length[2 + k]) - y0) / 0.01 for k in range(4)]).T
    correct = lambda goal: dict(zip(FIT, np.linalg.solve(J, np.asarray(goal) - y0)))     # noqa: E731
    return dict(value=y0, printed_heat=y(r[1], length[1]), step=correct(target), correct=correct, runs=r)


def reduction_from(T0, change=None, rate="Fig. 16", n=200, fine=0.5):
    """One fuel period of a fully oxidised bed that starts at ``T0`` (K): mean oxide left, methane front length (m)."""
    c = (change or (lambda q: q))(M.make("F", rate))
    b = M.Beds([c], n)
    u = b.half_cycle(M.warm(T0, 1.0, n)[None], False, M._clocks([c], fine)[0])["u"][0]
    f = np.concatenate([[1.0], u[:, 0]]) * M.M["CH4"]
    w = f / (f + (1 - np.concatenate([[1.0], u[:, 0]])) * (M.M["CO2"] + 2 * M.M["H2O"]))
    x9 = float(np.interp(-0.9, -w, np.linspace(0, c.L, n + 1)))
    return float(u[:, 2].mean()), c.L - x9


def jacobian_check(air, limiter="vanleer", steps=30, n=100, eps=1e-7, slope=1e-4, scale=1.0, eps_jac=1e-6):
    """The Jacobian against central differences, entry by entry, on a state in the middle of a half cycle.

    Returns the verdict of ``pymrm.checks.check_jacobian`` (random directions), the largest difference over all
    entries, the same over the energy rows of cells whose temperature differs by more than ``slope`` (in 100 K) from
    each neighbour that the limiter reads, and the number of such cells. ``scale`` multiplies the Jacobian (a defect).
    ``eps_jac`` is the step of the numerical Jacobian of the residual (``NumJac``). Also returned: the size ``entry`` of
    the entry at the largest difference, its ``field`` (0 gas, 1 temperature, 2 oxide) and the oxidised fraction
    ``X_cell`` of its cell.
    """
    from pymrm import checks
    c = M.make("P", "measured")
    b = M.Beds([c], n)
    b.gas(air)
    u = M.warm(873.0, 0.0 if air else 1.0, n)[None]
    for _ in range(steps):
        u = b.step(u, [2.0])[0]
    E, X = 0.99 * b.enthalpy(u[..., 1], u[..., 2]), u[..., 2]
    b = M.Beds([replace(c, limiter=limiter)], n)
    b.gas(air)
    b.op = {**b.op, "jac": M.mrm.NumJac((1, n, 3), eps_jac=eps_jac)}

    def fun(v):
        g, J = b._residual(v, E, X, np.ones((1, 1)))
        return g, scale * J

    v = u.ravel()
    J = fun(v)[1].toarray()
    D = np.empty_like(J)
    for j in range(v.size):
        d = np.zeros(v.size)
        d[j] = eps
        D[:, j] = (fun(v + d)[0] - fun(v - d)[0]) / (2 * eps)
    gap = np.abs(J - D).max(1).reshape(n, 3)
    jump = np.abs(np.diff(np.concatenate([[0.0], u[0, :, 1]])))
    steep = np.array([jump[max(i - 1, 0):i + 2].min() > slope for i in range(n)])
    steep[0] = False
    i, j = np.unravel_index(np.abs(J - D).argmax(), J.shape)
    return dict(ok=bool(checks.check_jacobian(fun, v)["ok"]), all=float(gap.max()), steep=float(gap[steep].max()),
                cells=int(steep.sum()), entry=float(abs(J[i, j])), field=int(j % 3), X_cell=float(u[0, j // 3, 2]))


# --- the measured breakthrough of 2010 ---------------------------------------------------------------------------
def lab_case(k, m):
    """The bed of N10: 12.5 % CuO, 920 kg/m3, 2.5 bar, 20 l_n/min of 4 % CH4 in N2 in a 30 mm tube, 923 K, 0.39 m."""
    flow = 20e-3 / 22.414e-3 / 60 / (np.pi / 4 * 0.03**2)
    g = flow * (0.04 * M.M["CH4"] + 0.96 * M.M["N2"])
    return replace(M.make("P", "measured"), L=0.39, rho_b=920.0, w_CuO=0.125, P=2.5e5, T_feed=923.15, G_fuel=g,
                   w_CH4=flow * 0.04 * M.M["CH4"] / g, k_red=float(k), m_oxide=float(m))


def lab_curves(ks, ms, shares, n=65, dt=4.0, t_end=430.0):
    """Outlet methane (volume %) against time for beds with rate constant, order and reducible share."""
    b = M.Beds([lab_case(k, m) for k, m in zip(ks, ms)], n)
    u = np.zeros((len(ks), n, 3))
    u[..., 2] = np.asarray(shares)[:, None]
    ramp = lambda t: dt * np.minimum(1.0, 0.1 + t / 20)     # noqa: E731
    t, _, phi = b.half_cycle(u, False, ramp, t_end=t_end)["rec"]
    F = 0.04 * phi
    return t[:, 0], 100 * F / (1 + 2 * (0.04 - F))


LAB_START = {0.0: (5300.0, 0.58), 0.5: (7650.0, 0.61), 1.0: (12600.0, 0.67), 1.5: (18200.0, 0.73), 2.0: (21500.0, 0.80)}


def lab_fit(runs, orders, zeros, iterations=12, n=65, dt=4.0):
    """Least squares on the measured methane curves: rate constant and reducible share for given orders in the oxide.

    ``runs`` is a list of arrays (t, volume %). ``zeros`` is the time between the start of the fuel and the first sample
    with CO2, s, one per order: it is known to one sample only (0 to 24 s). All fits and their finite-difference
    neighbours march as one batch; Levenberg-Marquardt from ``LAB_START``. Returns one dict per order.
    """
    m, shift = np.asarray(orders, float), np.asarray(zeros, float)
    N = len(m)
    z = np.array([(np.log(LAB_START[o][0]), min(0.95, LAB_START[o][1] + 0.005 * s)) for o, s in zip(m, shift)])
    t_all, y_all = np.concatenate([r[:, 0] for r in runs]), np.concatenate([r[:, 1] for r in runs])

    def evaluate(z_):
        Z = np.concatenate([z_, z_ + [0.01, 0], z_ + [0, 0.005]])
        t, y = lab_curves(np.exp(Z[:, 0]), np.tile(m, 3), Z[:, 1], n=n, dt=dt)
        at = np.array([np.interp(t_all + shift[j % N], t, y[:, j]) for j in range(3 * N)])
        jac = np.stack([(at[N:2 * N] - at[:N]) / 0.01, (at[2 * N:] - at[:N]) / 0.005], 2)
        return at[:N] - y_all, jac

    mu = np.full(N, 1e-3)
    res, jac = evaluate(z)
    cost = (res**2).sum(1)
    for _ in range(iterations):
        new = z.copy()
        for j in range(N):
            A = jac[j].T @ jac[j]
            new[j] -= np.linalg.solve(A + mu[j] * np.diag(np.diag(A)), jac[j].T @ res[j])
        new[:, 1] = np.clip(new[:, 1], 0.3, 0.99)
        r2, j2 = evaluate(new)
        c2 = (r2**2).sum(1)
        better = c2 < cost
        gone = np.max(np.where(better, (cost - c2) / cost, 0))
        for j in np.flatnonzero(better):
            z[j], res[j], jac[j], cost[j] = new[j], r2[j], j2[j], c2[j]
        mu = np.where(better, mu / 5, mu * 8)
        if gone < 3e-4:
            break
    return [dict(order=float(m[j]), zero=float(shift[j]), k=float(np.exp(z[j, 0])), share=float(z[j, 1]),
                 rms=float(np.sqrt(cost[j] / len(t_all)))) for j in range(N)]


def lab_fronts(M_act, conversion=0.79, q_ox=296.0e3, cp_solid=1.0, carbon=0.0):
    """Air through the bed of N10 by the front theory: velocities (m/s) and rise (K).

    ``M_act`` is the molar mass that turns 12.5 % of active material into moles; ``carbon`` is oxygen that burns
    deposited carbon, mol O2 per m3 of bed (it slows the front; its heat is not in the rise).
    """
    flow = 40e-3 / 22.414e-3 / 60 / (np.pi / 4 * 0.03**2)
    fo, fn = 0.2095 * flow, 0.7905 * flow
    a = 920 * 0.125 / M_act * conversion                 # mol of Cu per m3 that react
    C = cp_solid * (920 * 0.875 / M.M["Al2O3"] * M.CP["Al2O3"] + 920 * 0.125 / M.M["CuO"] * M.CP["CuO"])
    v = fo / (a / 2 + carbon)
    c_air = fo * M.CP["O2"] + fn * M.CP["N2"]
    q = q_ox - (2 * cp_solid * (M.CP["CuO"] - M.CP["Cu"]) - M.CP["O2"]) * (923.15 - M.T_REF)
    v0 = 2 * fo / a
    return dict(v_reaction=v, v_heat=c_air / C, rise=fo * q / (v0 * C - c_air), C=C)


# --- the price: steam --------------------------------------------------------------------------------------------
def fluidisation_flow(T, dp=2.0e-3, void=0.4, P=3.0e5, rho_s=3000.0):
    """Steam flow at incipient fluidisation, kg/(m2 s): Wen and Yu, and Ergun with the bed weight."""
    rho = P * M.M["H2O"] / (M.R_GAS * T)
    mu = 1.12e-5 * (T / 350) ** 1.5 * (350 + 1064) / (T + 1064)
    Ar = rho * (rho_s - rho) * 9.81 * dp**3 / mu**2
    a, b = 1.75 / void**3, 150 * (1 - void) / void**3
    return (np.sqrt(33.7**2 + 0.0408 * Ar) - 33.7) * mu / dp, (np.sqrt(b * b + 4 * a * Ar) - b) / (2 * a) * mu / dp


STEAM_HEAT = 2257e3 + 4190.0 * 80 + 2150.0 * (873.0 - 373.0)     # J/kg, from water at 20 C to steam at 873 K


def steam_price(gain, fuel_heat, heat=STEAM_HEAT, **kw):
    """Steam (kg per m2 and cycle) whose raising takes the heat of ``gain`` points, and the seconds it lasts."""
    kg = gain / 100 * fuel_heat / heat
    flow = np.array([fluidisation_flow(T, **kw) for T in (905.0, 1005.0)])
    return kg, kg / flow.max(), kg / flow.min()


def oxide_limit(P=3.0e5, y_O2=0.2095):
    """Temperature above which CuO gives off oxygen in air, 4 CuO = 2 Cu2O + O2, K (NIST Shomate enthalpy, entropy)."""
    from scipy.optimize import brentq
    # A to E, F (enthalpy), G (entropy)
    c = dict(CuO=(*M.SHOMATE["CuO"], -173.4272, 94.85128), O2=(*M.SHOMATE["O2"], -11.32468, 236.1663),
             Cu2O=(28.82153, 39.81603, 1.459388, -0.256110, 11.30291, -156.7167, 144.7999))

    def g(s, T):
        A, B, C, D, E, F, G = c[s]
        t = T / 1000
        h = 1e3 * (A * t + B * t**2 / 2 + C * t**3 / 3 + D * t**4 / 4 - E / t + F)
        return h - T * (A * np.log(t) + B * t + C * t**2 / 2 + D * t**3 / 3 - E / (2 * t**2) + G)

    f = lambda T: 2 * g("Cu2O", T) + g("O2", T) - 4 * g("CuO", T) + M.R_GAS * T * np.log(y_O2 * P / 1e5)     # noqa: E731
    return brentq(f, 1200.0, 1500.0)


# --- the batches behind the results and the break table ----------------------------------------------------------
def batch(items, n, from_, fine=2.0, **kw):
    """Periodic cycles of beds with different changes in one batch.

    ``items`` is a list of (label, change, key); the start is the periodic state of ``from_[key]``. Returns a dict
    label -> {key: budget}.
    """
    items = list(items)
    cs = [change(M.make(*k)) for _, change, k in items]
    out = {}
    for (label, _, k), q in zip(items, M.run_cycles(cs, n, fine, start=starts([k for _, _, k in items], n, from_), **kw)):
        out.setdefault(label, {})[k] = q
    return out


def redraw(from_, n=200, fine=(0.25, 2.0), cycles_=3):
    """The cycle of N07 section 4.4 (set F, rate of Fig. 16, mixed twice) on a fine grid.

    Two beds side by side: one from the feed temperature, fully oxidised (the first cycles), one from the periodic
    state of ``from_``. Returns the history of the first and the last cycle of the second.
    """
    k = ("F", "Fig. 16", "both")
    c = M.make(*k)
    a, b = M.run_cycles([c, c], n, fine, start=[M.warm(873.0, 1.0, n), M.resample(from_[k]["state"], n)],
                        cycles=cycles_)
    return a["history"], b


def same_distance(B, n=100):
    """The unmixed beds stopped as far below their own plateau as the beds mixed twice."""
    items = []
    for p in pairs(B):
        low = B[(*p, "none")]["plateau"] - (B[(*p, "both")]["plateau"] - 1200.0)
        items.append(("same distance", put(T_stop=float(low)), (*p, "none")))
    return batch(items, n, B)["same distance"]


def read_scan(table):
    """Gains and fractions of the gain per case of the stored scan (a data frame), base case included."""
    out = {}
    for (change, heat, rate), g in table.groupby(["change", "heat", "rate"], sort=False):
        s = g.set_index("scheme")["share"]
        gain = s["both"] - s["none"]
        one = {a: s[a] - s["none"] for a in ("before the air", "after the air")}
        prod, cool = g.set_index("scheme")["products"], g.set_index("scheme")["cooler"]
        out[change, heat, rate] = dict(gain=gain, before=one["before the air"], after=one["after the air"],
                                       fraction=max(one.values()) / gain, after_fraction=one["after the air"] / gain,
                                       margin=gain - max(one.values()),
                                       products_after=prod["after the air"] / prod["none"],
                                       products_before=prod["before the air"] / prod["none"],
                                       cooler_before=cool["before the air"] - cool["none"])
    return out


def additivity(g):
    """Sum of the two single gains over the gain of both mixings, per set (``g`` from ``gains``)."""
    return {p: (v["before the air"] + v["after the air"]) / v["both"] for p, v in g.items()}


def outlet_records(B, schemes=("before the air", "none"), n=100, fine=2.0):
    """The last cycle of the beds ``schemes`` of every set in ``B``, with outlet records; a dict by key."""
    keys = [(*p, s) for p in pairs(B) for s in schemes]
    return dict(zip(keys, M.run_cycles(cases(keys=keys), n, fine, start=[B[k]["state"] for k in keys], cycles=1, keep=True)))


def plateau_wait(record, T_stop=1200.0, band=10.0):
    """Seconds from the passage of the reaction front to an even outlet temperature, in the air period.

    The front passes when the outlet temperature rises through ``T_stop``; the hot period lasts until it falls below
    ``T_stop`` again; the outlet is even when it comes within ``band`` K of the highest temperature of that hot period.
    """
    t, T = np.asarray(record[0], float), np.asarray(record[1], float)
    up = np.flatnonzero((T[:-1] < T_stop) & (T[1:] >= T_stop))
    if not up.size:
        return float("nan")
    i = up[0]
    t1 = t[i] + (T_stop - T[i]) / (T[i + 1] - T[i]) * (t[i + 1] - t[i])
    down = np.flatnonzero(T[i + 1:] < T_stop)
    end = i + 1 + (down[0] if down.size else T.size - i - 1)
    hot = np.arange(i + 1, end)
    level = T[hot].max() - band
    k = hot[np.flatnonzero(T[hot] >= level)[0]]
    t2 = t[k - 1] + (level - T[k - 1]) / (T[k] - T[k - 1]) * (t[k] - t[k - 1])
    return float(t2 - t1)
