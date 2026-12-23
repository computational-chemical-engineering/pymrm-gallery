"""The equilibrium theory of Rhee, Aris and Amundson (1970), Phil. Trans. R. Soc. A 267, 419-455, as functions.

Equation numbers are the paper's. Dimensionless variables as in the paper: x = z/Z, tau = eps u t/Z (Eqs 1.4, 1.5),
phi_i = K_i c_i, D = 1 + sum phi_i (Eqs 3.1, 3.2), sigma = d tau/dx (Eq 4.1). Every study takes its defects as arguments,
so that a claim and its break-table row call the same function.

Second routes are inside the functions that need them: companion-matrix roots against ``find_roots`` on the same
polynomial, the inverse map (3.19) against the recurrence (7.5) and the transmission rule (9.24), the jump (7.8) against the
Rankine-Hugoniot relation (5.2), the fan state by (3.19) against (7.7), the shock paths (9.21), (9.8) against an ODE for the
Rankine-Hugoniot relation, Eq 9.22 against an ODE in omega_1.
"""
import math

import numpy as np
from scipy.integrate import quad, solve_ivp

from pymrm.checks import find_roots

EPS = 0.4          # bed void fraction (p. 438)
NCAP = 1.0         # N, mol per litre of adsorbent (p. 438)
TAU0 = 3.0         # length of the Example 5 pulse (p. 452)
GL_X, GL_W = np.polynomial.legendre.leggauss(8)


def one_root(f, lo, hi, what="root", xtol=1e-15):
    """The single root of the scalar ``f`` on [lo, hi] by ``pymrm.checks.find_roots``; raises unless there is exactly one."""
    roots = find_roots(f, lo, hi, n_scan=64, xtol=xtol)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"{what}: {len(roots)} roots on [{lo:.6g}, {hi:.6g}]")
    return float(roots[0])


def half_units(computed, printed):
    """Distance from a printed entry, in half-units of its last printed digit (``printed`` is the string as printed)."""
    dec = len(printed.split(".")[1]) if "." in printed else 0
    return abs(computed - float(printed)) / (0.5 * 10.0 ** (-dec))


def sigma_of(lam, D, eps=EPS):
    """Eq 4.2: the characteristic direction d tau/dx = eps + (1 - eps) Lambda/D^2."""
    return eps + (1.0 - eps) * lam / np.asarray(D) ** 2


class Langmuir:
    """Competitive Langmuir isotherm n_i = N K_i c_i/D (Eq 2.1) and the map between concentrations and omega, Eqs 3.13 and 3.19.

    ``K`` in strictly increasing order.
    """

    def __init__(self, K, N=NCAP, eps=EPS):
        self.K = np.asarray(K, float)
        self.N, self.eps = N, eps
        self.NK = N * self.K
        self.M = len(self.K)

    def n(self, c):
        c = np.asarray(c, float)
        return self.N * self.K * c / (1.0 + c @ self.K)[..., None]

    def f(self, c):
        """Eq 1.2: total concentration eps c + (1 - eps) n."""
        return self.eps * np.asarray(c, float) + (1.0 - self.eps) * self.n(c)

    def _poly(self, c):
        """Eq 3.13 times prod(N K_i - omega): prod (NK_i - w) - sum K_i n_i prod_{j != i}(NK_j - w)."""
        n = self.n(c)
        p = np.poly1d([1.0])
        for v in self.NK:
            p = p * np.poly1d([-1.0, v])
        q = np.poly1d([0.0])
        for i in range(self.M):
            t = np.poly1d([self.K[i] * n[i]])
            for j in range(self.M):
                if j != i:
                    t = t * np.poly1d([-1.0, self.NK[j]])
            q = q + t
        return p - q

    def omega(self, c):
        """All M roots of Eq 3.13 (companion matrix of the cleared polynomial), sorted."""
        r = np.roots(self._poly(c).coeffs)
        assert np.max(np.abs(r.imag)) < 1e-9, r
        return np.sort(r.real)

    def omega_bracket(self, c):
        """The same roots, one per bracket (N K_(k-1), N K_k) of Eq 3.14, by ``pymrm.checks.find_roots``.

        A root that sits on a pole (phi_k = 0) is the pole itself, taken exactly.
        """
        P = self._poly(c)
        br = [0.0] + list(self.NK)
        out = []
        for k in range(self.M):
            a, b = br[k], br[k + 1]
            scale = np.max(np.abs(P(np.linspace(a, b, 64))))
            if abs(P(b)) < 1e-10 * scale:
                out.append(b)
                continue
            if k > 0 and abs(P(a)) < 1e-10 * scale:
                a = a + 1e-9 * (b - a)
            out.append(one_root(P, a, b, f"omega bracket {k + 1}"))
        return np.array(out)

    def phi(self, w):
        """Eq 3.19: phi_i from omega (broadcasts over leading axes; omega on the last axis)."""
        w = np.asarray(w, float)
        out = np.empty(w.shape)
        for i in range(self.M):
            p = self.NK[i] / w[..., i] - 1.0
            for j in range(self.M):
                if j != i:
                    p = p * (self.NK[i] / w[..., j] - 1.0) / (self.K[i] / self.K[j] - 1.0)
            out[..., i] = p
        return out

    def D(self, w):
        return 1.0 + self.phi(w).sum(-1)

    def c(self, w):
        return self.phi(w) / self.K


# --------------------------------------------------------------------------------------------------------------------
# printed data
# --------------------------------------------------------------------------------------------------------------------
def examples_from_table(tbl):
    """Examples 1 to 5 as typed from the paper (strings as printed): ``{key: dict}`` with K, c_i, c_e, omega_i, omega_e."""
    out = {}
    for key in ("1", "2", "3", "4", "5"):
        rows = tbl[tbl["example"].astype(str) == key]
        if key == "5":
            rows = rows[rows["remark"].fillna("").str.startswith("for 0")]
        rows = rows.sort_values("m")
        out[key] = {
            "K": [float(v) for v in rows["K"]],
            "ci": [float(v) for v in rows["c_i"]],
            "ce": [float(v) for v in rows["c_e"]],
            "wi": [str(v) for v in rows["omega_i"]],
            "we": [str(v) for v in rows["omega_e"]],
            "ci_str": [str(v) for v in rows["c_i"]],
        }
    return out


# --------------------------------------------------------------------------------------------------------------------
# R1: the map onto omega against the printed tables and figure labels
# --------------------------------------------------------------------------------------------------------------------
def omega_of(S, c):
    """Roots of Eq 3.13, or N K for a state that is pure carrier (all c = 0): the trivial roots."""
    return S.NK.copy() if not np.any(c) else S.omega(c)


def r1_omega(ex, N=NCAP):
    """Omega of Examples 1 to 5 from the printed c, against the printed omega: counts, misses, and the root-finder gap."""
    nontriv, within, misses, gap = 0, 0, [], 0.0
    rows, hus, distinct = {}, [], {}
    for key in ("1", "2", "3", "4", "5"):
        e = ex[key]
        S = Langmuir(e["K"], N)
        for side in ("i", "e"):
            c = e["ci"] if side == "i" else e["ce"]
            pr = e["w" + side]
            if not np.any(c):
                wa = S.NK.copy()
            else:
                wa, wb = S.omega(c), S.omega_bracket(c)
                gap = max(gap, float(np.max(np.abs(wa - wb) / wb)))
            for k in range(S.M):
                if abs(wa[k] - S.NK[k]) < 1e-12 * S.NK[k]:
                    continue                                          # trivial entry: omega = N K (phi_k = 0)
                nontriv += 1
                hu = half_units(wa[k], pr[k])
                hus.append(hu)
                distinct[(tuple(e["K"]), tuple(c), k)] = hu            # Examples 2, 3 and 5 print the same state and roots once each
                within += hu <= 1.0
                if hu > 1.0:
                    misses.append((key, side, k + 1, pr[k], float(wa[k]), float(hu)))
                if key in ("1", "2", "4"):                            # Examples 3 and 5 repeat the numbers of Example 2
                    rows[f"R1_ex{key}_omega{side}_{k + 1}"] = float(wa[k])
    return {"rows": rows, "nontrivial": nontriv, "within": int(within), "misses": misses, "root_gap": gap, "hu": hus,
            "distinct_total": len(distinct), "distinct_within": int(sum(h <= 1.0 for h in distinct.values())), "distinct_hu": list(distinct.values())}


def omega_table(ex, N=NCAP):
    """One row per non-trivial printed omega of Examples 1 to 5: (example, side, m, printed, computed, half-units)."""
    out = []
    for key in ("1", "2", "3", "4", "5"):
        e = ex[key]
        S = Langmuir(e["K"], N)
        for side in ("i", "e"):
            c = e["ci"] if side == "i" else e["ce"]
            wa = omega_of(S, c)
            for k in range(S.M):
                if abs(wa[k] - S.NK[k]) < 1e-12 * S.NK[k]:
                    continue
                out.append((key, side, k + 1, e["w" + side][k], float(wa[k]), half_units(wa[k], e["w" + side][k])))
    return out


def r1_back_map(ex, N=NCAP):
    """Printed omega^i of Examples 1 and 4 mapped back by (3.19): the c^i they give and how many round to the printed c^i."""
    rows, rounds, total, hus = {}, 0, 0, []
    for key in ("1", "4"):
        e = ex[key]
        S = Langmuir(e["K"], N)
        wpr = np.array([float(v) for v in e["wi"]])
        cb = S.c(wpr)
        for k in range(S.M):
            if e["ci"][k] == 0.0:
                continue
            rows[f"R1_ex{key}_ci_from_printed_omega_{k + 1}"] = float(cb[k])
            total += 1
            hus.append(half_units(cb[k], e["ci_str"][k]))
            rounds += hus[-1] <= 1.0
    return {"rows": rows, "rounds": int(rounds), "total": total, "hu": hus}


def states(S, ci, ce, wi, we, swap=False):
    """Constant states (7.1): route A is (3.19) at the vertex, route B the recurrence (7.4)-(7.5).

    ``swap`` exchanges omega^e and omega^i in the recurrence (a defect: an exchange of the two roots' roles).
    """
    phii = S.K * np.asarray(ci, float)
    out = []
    for k in range(S.M + 1):
        w = np.concatenate([we[:k], wi[k:]])
        pa = S.phi(w)
        pb = phii.copy()
        for j in range(k):
            a, b = (we[j], wi[j]) if not swap else (wi[j], we[j])
            pb = pb * (1.0 - S.NK / a) / (1.0 - S.NK / b)
        out.append((pa, pb))
    return out


def r1_states(ex, N=NCAP, swap=False):
    """Plateau states of Examples 1 and 4 (Figs. 6, 8, 7): (3.19) against (7.5), the Fig. 6 and 8 labels, both readings."""
    e1, e4 = ex["1"], ex["4"]
    S3, S4 = Langmuir(e1["K"], N), Langmuir(e4["K"], N)
    st1 = states(S3, e1["ci"], e1["ce"], S3.omega(e1["ci"]), S3.omega(e1["ce"]), swap)
    st4 = states(S4, e4["ci"], e4["ce"], S4.omega(e4["ci"]), S4.omega(e4["ce"]), swap)
    rows = {
        "R1_ex1_state1_phi3": st1[1][0][2], "R1_ex1_state2_phi3": st1[2][0][2], "R1_ex1_state1_phi2": st1[1][0][1],
        "R1_ex4_state1_c3": st4[1][0][2] / S4.K[2], "R1_ex4_state2_c3": st4[2][0][2] / S4.K[2],
    }
    # (3.19) against (7.5) on the three plateaus of Example 1 (all three solutes present initially, so (7.5) has no 0 x infinity)
    gap = 0.0
    for pa, pb in st1:
        gap = max(gap, float(np.max(np.abs(pa - pb) / np.abs(pa))) if np.all(np.abs(pa) > 1e-14) else 0.0)
    # the same two Example 4 states from the printed omega (the printed omega^i and omega^e as the vertex)
    wpi = np.array([float(v) for v in e4["wi"]])
    wpe = np.array([float(v) for v in e4["we"]])
    printed_w = {}
    for k in (1, 2):
        w = np.concatenate([wpe[:k], wpi[k:]])
        printed_w[k] = S4.phi(w)[2] / S4.K[2]
        rows[f"R1_ex4_state{k}_c3_printed_omega"] = printed_w[k]
    # printed-c reading: the labelled states by the recurrence (7.5) (route B), whose swap is a defect of the break table
    labels_c = [(st1[1][1][2], "0.9"), (st1[2][1][2], "0.53"), (st4[1][1][2] / S4.K[2], "0.0145"), (st4[2][1][2] / S4.K[2], "0.077")]
    wi1, we1 = np.array([float(v) for v in e1["wi"]]), np.array([float(v) for v in e1["we"]])
    lab_w = [(S3.phi(np.concatenate([we1[:k], wi1[k:]]))[2], s) for k, s in ((1, "0.9"), (2, "0.53"))]
    lab_w += [(printed_w[1], "0.0145"), (printed_w[2], "0.077")]
    hc, hw = [half_units(v, s) for v, s in labels_c], [half_units(v, s) for v, s in lab_w]
    rows["R1_count_fig6_fig8_labels_printed_c"] = sum(h <= 1.0 for h in hc)
    rows["R1_count_fig6_fig8_labels_printed_omega"] = sum(h <= 1.0 for h in hw)
    return {"rows": {k: float(v) for k, v in rows.items()}, "gap": gap,
            "hu_c": hc, "hu_w": hw}


def _ray_values(printed, prefix):
    """The phi3 values of the labelled rays of one family, parsed from the label ids of the CSV; None is the head ray."""
    vals = sorted({float(k.split("_")[2]) for k in printed if k.startswith(prefix + "_phi3_")}, reverse=True)
    return [None] + vals


def _w_from_phi3(S, k, base, v, lo, hi):
    """omega_k such that phi_3 = v with the other omega fixed, by ``find_roots`` (exactly one root)."""
    def g(wk):
        w = np.array(base, float)
        w[k] = wk
        return S.phi(w)[2] - v
    return one_root(g, lo, hi, f"phi3 = {v}")


def r1_fig16(printed, N=NCAP, lower=False):
    """Example 5, Fig. 16 (p. 451): the transmitted states on the C(1) and C(2) rays and the two plateaus, labelled by phi.

    Route A is (3.19) at the transmitted omega; route B is the transmission rule (9.24). The labels counted against the
    printed ones are route B's. ``lower`` uses omega_(m)* for omega*_(m) in (9.24) (a defect).

    ``printed`` is ``{label_id: string}`` from data/rhee1970-fig-labels.csv.
    """
    S = Langmuir((5.0, 10.0, 15.0), N)
    wE = S.omega([0.05] * 3)
    O = S.NK.copy()
    wup3, wup2 = (wE[2], wE[1]) if lower else (O[2], O[1])      # omega*_(m) of the right side (lower = the defect)
    wlow3, wlow2 = (O[2], O[1]) if lower else (wE[2], wE[1])
    rows, labels, gap, ids = {}, [], 0.0, []
    for v in _ray_values(printed, "C1"):
        tag = "head" if v is None else f"phi3_{v:.2f}"
        w1 = wE[0] if v is None else _w_from_phi3(S, 0, wE, v, wE[0] * (1 + 1e-12), O[0] * (1 - 1e-12))
        wl, wm, wr = (np.array([w1, wE[1], wE[2]]), np.array([w1, wE[1], O[2]]), np.array([w1, O[1], O[2]]))
        pl = S.phi(wl)
        pm_b = pl * (1 - S.NK / wup3) / (1 - S.NK / wlow3)           # (9.24) across S(3)
        pr_b = S.phi(wm) * (1 - S.NK / wup2) / (1 - S.NK / wlow2)    # (9.24) across S(2)
        pm_a, pr_a = S.phi(wm), S.phi(wr)
        gap = max(gap, abs(pm_b[1] - pm_a[1]) / pm_a[1], abs(pr_b[0] - pr_a[0]) / pr_a[0])
        rows[f"R1_fig16_C1_{tag}_mid_phi2"] = pm_a[1]
        rows[f"R1_fig16_C1_{tag}_right_phi1"] = pr_a[0]
        labels += [(pm_b[1], printed[f"C1_{tag}_mid_phi2"]), (pr_b[0], printed[f"C1_{tag}_right_phi1"])]
        ids += [f"C1_{tag}_mid_phi2", f"C1_{tag}_right_phi1"]
    for v in _ray_values(printed, "C2"):
        tag = "head" if v is None else f"phi3_{v:.2f}"
        base = np.array([O[0], wE[1], wE[2]])
        w2 = wE[1] if v is None else _w_from_phi3(S, 1, base, v, wE[1] * (1 + 1e-12), O[1] * (1 - 1e-12))
        wl, wr = np.array([O[0], w2, wE[2]]), np.array([O[0], w2, O[2]])
        pr_b = S.phi(wl) * (1 - S.NK / wup3) / (1 - S.NK / wlow3)
        pr_a = S.phi(wr)
        gap = max(gap, abs(pr_b[1] - pr_a[1]) / pr_a[1])
        rows[f"R1_fig16_C2_{tag}_right_phi2"] = pr_a[1]
        labels.append((pr_b[1], printed[f"C2_{tag}_right_phi2"]))
        ids.append(f"C2_{tag}_right_phi2")
    p_a2a3 = S.phi([O[0], wE[1], wE[2]])[2]
    p_a3 = S.phi([O[0], O[1], wE[2]])[2]
    rows["R1_fig16_plateau_A2A3_phi3"], rows["R1_fig16_plateau_A3_phi3"] = p_a2a3, p_a3
    labels += [(p_a2a3, printed["plateau_A2A3_phi3"]), (p_a3, printed["plateau_A3_phi3"])]
    ids += ["plateau_A2A3_phi3", "plateau_A3_phi3"]
    hu = [half_units(v, s) for v, s in labels]
    rows["R1_count_fig16_labels"] = len(labels)
    rows["R1_count_fig16_labels_within_half_unit"] = int(sum(h <= 1.0 for h in hu))
    return {"rows": {k: float(v) for k, v in rows.items()}, "gap": float(gap), "half_units": hu,
            "ids": ids, "values": [float(v) for v, _ in labels], "within": int(sum(h <= 1.0 for h in hu)), "total": len(labels), "max_half_units": float(max(hu))}


def r1_wave_types(ex, N=NCAP, reverse=False):
    """Eqs 7.6 and 7.8: a (k)-wave is a shock where omega^e < omega^i and a centred simple wave where omega^e > omega^i.

    Counted against the printed types of the waves of Examples 1 to 4 (Fig. 5 and the text of p. 438-440).
    """
    printed_types = {"1": "SCC", "2": "SSS", "3": "CCC", "4": "CSCS"}
    agree, total = 0, 0
    for key, tp in printed_types.items():
        e = ex[key]
        S = Langmuir(e["K"], N)
        wi, we = omega_of(S, e["ci"]), omega_of(S, e["ce"])
        if reverse:
            rule = "".join("C" if we[k] < wi[k] else "S" for k in range(S.M))
        else:
            rule = "".join("S" if we[k] < wi[k] else "C" for k in range(S.M))
        agree += sum(a == b for a, b in zip(rule, tp))
        total += len(tp)
    return {"agree": agree, "total": total}


# --------------------------------------------------------------------------------------------------------------------
# R2: Riemann problems of Examples 2 and 3
# --------------------------------------------------------------------------------------------------------------------
def r2_exact(jump="hugoniot", fan_sign=+1, ruthven_voidage=True, N=NCAP):
    """Examples 2 and 3: shock speeds (7.8) against (5.2), fan edges (7.6), mid-fan states by (3.19) and by (7.7), Ruthven (8.15).

    ``jump="swapped"`` uses omega^i/D^r in place of omega^i/D^(k) in (7.8); ``fan_sign=-1`` is Eq 7.7 as printed; ``ruthven_voidage=False`` drops the
    factor (1 - eps) of Eq 8.15 (the defects of the break table).
    """
    S = Langmuir((5.0, 10.0, 15.0), N)
    wE = S.omega([0.05] * 3)
    O = S.NK.copy()
    rows, g_shock, g_fan, g_ruth = {}, 0.0, 0.0, 0.0
    w = O.copy()
    for k in range(3):
        wl = w.copy()
        wl[k] = wE[k]
        Dl, Dr = S.D(wl), S.D(w)
        s78 = EPS + (1 - EPS) * w[k] / (Dl if jump == "hugoniot" else Dr)
        cl, cr = S.c(wl), S.c(w)
        s52 = (S.f(cl)[k] - S.f(cr)[k]) / (cl[k] - cr[k])
        g_shock = max(g_shock, abs(s78 - s52) / s78)
        rows[f"R2_ex2_sigma_shock{k + 1}"] = s78
        if k < 2:
            for j in range(k + 1):
                rows[f"R2_ex2_state{k + 1}_c{j + 1}"] = cl[j]
        w = wl
    w = wE.copy()
    for k in range(3):
        wl = w.copy()
        wl[k] = O[k]
        A = w[k] * S.D(w)
        s_head, s_tail = sigma_of(A, S.D(w)), sigma_of(A, S.D(wl))
        rows[f"R2_ex3_sigma_head{k + 1}"], rows[f"R2_ex3_sigma_tail{k + 1}"] = s_head, s_tail
        smid = 0.5 * (s_head + s_tail)
        Dm = math.sqrt((1 - EPS) * A / (smid - EPS))
        wm = w.copy()
        wm[k] = A / Dm
        pa = S.phi(wm)
        cI = S.c(w)
        JI = S.K * S.n(cI) / (S.NK - w[k])
        pb = S.phi(w) + fan_sign * JI * (Dm - S.D(w))       # (7.7) with "+" (J on the initial side), "-" as printed
        for m in range(3):
            if abs(pa[m]) > 1e-14:
                rows[f"R2_ex3_fan{k + 1}_mid_phi{m + 1}"] = pa[m]
                g_fan = max(g_fan, abs(pa[m] - pb[m]) / abs(pa[m]))
        if k == 2:
            c0 = cI[2]
            beta = 1.0 / (1.0 + S.K[2] * c0)
            fac = (1 - EPS) if ruthven_voidage else 1.0
            xi_tau = fac * S.N * S.K[2] / (smid - EPS)       # Ruthven's xi/tau_R in Rhee's variables
            c_ru = c0 * beta / (1 - beta) * (math.sqrt(xi_tau) - 1.0)
            rows["R2_ex3_fan3_mid_c3_ruthven815"] = pa[2] / S.K[2]
            g_ruth = abs(c_ru - pa[2] / S.K[2]) / (pa[2] / S.K[2])
        w = wl
    return {"rows": {k: float(v) for k, v in rows.items()}, "gap_shock": g_shock, "gap_fan": g_fan, "gap_ruthven": g_ruth}


class Riemann:
    """Exact solutions of Examples 2 (three shocks) and 3 (three centred fans) as c(s), s = tau/x, and their cell averages."""

    def __init__(self, kind, K=(5.0, 10.0, 15.0), N=NCAP):
        self.kind = kind
        self.S = S = Langmuir(K, N)
        self.wE = wE = S.omega([0.05] * 3)
        O = self.O = S.NK.copy()
        if kind == "ex2":
            w3 = np.array([wE[0], wE[1], O[2]])
            w2 = np.array([wE[0], O[1], O[2]])
            self.s_sh = [EPS + (1 - EPS) * O[2] / S.D(wE), EPS + (1 - EPS) * O[1] / S.D(w3), EPS + (1 - EPS) * O[0] / S.D(w2)]
            self.states = [S.c(wE), S.c(w3), S.c(w2), np.zeros(3)]
            self.edges_s = sorted(self.s_sh)                # ascending in s: S(1), S(2), S(3)
        else:
            self.fans, self.plat = [], []
            w = wE.copy()
            self.plat.append(w.copy())
            for k in range(3):
                wl = w.copy()
                wl[k] = O[k]
                A = w[k] * S.D(w)
                self.fans.append((k, A, sigma_of(A, S.D(w)), sigma_of(A, S.D(wl)), w.copy()))
                w = wl
                self.plat.append(w.copy())
            self.edges_s = sorted([f[2] for f in self.fans] + [f[3] for f in self.fans])

    def state(self, s):
        """Concentrations (len(s), 3) at s = tau/x."""
        s = np.atleast_1d(np.asarray(s, float))
        S = self.S
        if self.kind == "ex2":
            c = np.zeros((len(s), 3))
            # S(3) has the largest sigma, so the feed state sits at the largest s = tau/x
            sS3, sS2, sS1 = self.s_sh[0], self.s_sh[1], self.s_sh[2]
            c[s >= sS3] = self.states[0]
            c[(s >= sS2) & (s < sS3)] = self.states[1]
            c[(s >= sS1) & (s < sS2)] = self.states[2]
            return c
        # elution: below the head of C(1) the initial feed state, then plateaus and fans in order of s
        c = np.empty((len(s), 3))
        c[:] = S.c(self.plat[0])
        for k, A, sh, st, wbase in self.fans:
            inside = (s >= sh) & (s <= st)
            D = np.sqrt((1 - EPS) * A / np.maximum(s[inside] - EPS, 1e-300))
            w = np.tile(wbase, (inside.sum(), 1))
            w[:, k] = A / D
            c[inside] = S.c(w)
            after = s > st
            c[after] = S.c(self.plat[k + 1])
        return c

    def cell_average(self, edges, tau):
        """Exact cell averages (n, 3) at tau on ``edges`` by 8-point Gauss-Legendre per smooth piece."""
        xb = np.array([tau / s for s in self.edges_s])
        xb = xb[(xb > edges[0]) & (xb < edges[-1])]
        pts = np.unique(np.concatenate([edges, xb]))
        a, b = pts[:-1], pts[1:]
        xg = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * GL_X[None, :]
        vals = self.state((tau / xg).ravel()).reshape(len(a), 8, 3)
        piece = 0.5 * (b - a)[:, None] * np.einsum("pqm,q->pm", vals, GL_W)
        cell = np.searchsorted(edges, 0.5 * (a + b)) - 1
        out = np.zeros((len(edges) - 1, 3))
        np.add.at(out, cell, piece)
        return out / np.diff(edges)[:, None]


# --------------------------------------------------------------------------------------------------------------------
# R3: Example 5, the closed-form shock paths
# --------------------------------------------------------------------------------------------------------------------
class Example5:
    """The three-solute pulse of Example 5 (p. 452): the S(3) path by (9.21) and (9.8), the A3 profile, and the S(2) path by (9.22).

    ``tau0`` is the pulse length (3 in the paper). ``lower`` uses omega_(m)* for omega*_(m) in (9.16) and (9.21) of the S(3) path and in
    Eq 9.22 of the separation of A1 and A2 (a defect; for 9.22 it enters route A only, so that the ODE route stays the reference).
    The solution is self-similar: every position and time scales with tau0.
    """

    def __init__(self, tau0=TAU0, lower=False, N=NCAP):
        S = self.S = Langmuir((5.0, 10.0, 15.0), N)
        self.tau0 = tau0
        wE = self.wE = S.omega([0.05] * 3)
        O = self.O = S.NK.copy()
        ws3 = wE[2] if lower else O[2]          # omega*_(3) of S(3): the right-side root (the defect uses the left one)
        ws2 = O[1]                                # omega*_(2) of S(2), as used by the speed (9.16) in both routes of the separation
        self.ws2_a = wE[1] if lower else O[1]      # omega*_(2) as used by Eq 9.22 only (the defect moves route A alone)
        self.ws3, self.ws2 = ws3, ws2
        self.DE = S.D(wE)
        self.DA2A3 = S.D([O[0], wE[1], wE[2]])
        self.DA3 = S.D([O[0], O[1], wE[2]])
        self.A1, self.A2, self.A3 = wE[0] * self.DE, wE[1] * self.DA2A3, wE[2] * self.DA3
        DE, D23, D3 = self.DE, self.DA2A3, self.DA3
        self.s0 = EPS + (1 - EPS) * ws3 / DE
        self.x0 = tau0 / (self.s0 - sigma_of(self.A1, DE))
        self.t0 = self.s0 * self.x0
        a1 = self.A1 / ws3
        self.p1 = lambda D: self.x0 * (D * (DE - a1) / (DE * (D - a1))) ** 2                    # (9.21), k = 1, m = 3
        self.xa = float(self.p1(D23))
        self.ta = tau0 + float(sigma_of(self.A1, D23)) * self.xa
        self.s2 = EPS + (1 - EPS) * ws3 / D23
        self.x2 = (self.ta - self.s2 * self.xa - tau0) / (float(sigma_of(self.A2, D23)) - self.s2)
        self.t2 = tau0 + float(sigma_of(self.A2, D23)) * self.x2
        a2 = self.A2 / ws3
        self.p3 = lambda D: self.x2 * (D * (D23 - a2) / (D23 * (D - a2))) ** 2                  # (9.21), k = 2, m = 3
        self.xg = float(self.p3(D3))
        self.tg = tau0 + float(sigma_of(self.A2, D3)) * self.xg
        self.s4 = EPS + (1 - EPS) * ws3 / D3
        self.x6 = (self.tg - self.s4 * self.xg - tau0) / (float(sigma_of(self.A3, D3)) - self.s4)
        self.t6 = tau0 + float(sigma_of(self.A3, D3)) * self.x6
        self.p5 = lambda D: self.x6 * ((1 - 1 / D3) / (1 - 1 / D)) ** 2                          # (9.8), D^r = 1
        self.sig_c2_tail = float(sigma_of(self.A2, D3))

    def _bisect(self, g, lo, hi):
        return one_root(g, lo, hi, "bracket")

    def front(self, t):
        """Position of S(3) at tau = t (closed forms of the six segments)."""
        tau0, S = self.tau0, self.S
        if t <= self.t0:
            return t / self.s0
        if t <= self.ta:
            D = self._bisect(lambda D: tau0 + sigma_of(self.A1, D) * self.p1(D) - t, self.DA2A3, self.DE)
            return float(self.p1(D))
        if t <= self.t2:
            return self.xa + (t - self.ta) / self.s2
        if t <= self.tg:
            D = self._bisect(lambda D: tau0 + sigma_of(self.A2, D) * self.p3(D) - t, self.DA3, self.DA2A3)
            return float(self.p3(D))
        if t <= self.t6:
            return self.xg + (t - self.tg) / self.s4
        D = self._bisect(lambda D: tau0 + sigma_of(self.A3, D) * self.p5(D) - t, 1.0 + 1e-13, self.DA3)
        return float(self.p5(D))

    def c3_state(self, s):
        """A3 concentration at s = (tau - tau0)/x on the fans centred at (0, tau0), left of S(3) (vectorised)."""
        s = np.atleast_1d(np.asarray(s, float))
        S, wE, O = self.S, self.wE, self.O
        sg = lambda A, D: float(sigma_of(A, D))
        out = np.full(len(s), 0.05)
        c_a3 = S.c([O[0], O[1], wE[2]])[2]
        c_a2a3 = S.c([O[0], wE[1], wE[2]])[2]
        c3fan = (s >= sg(self.A3, self.DA3)) & (s < sg(self.A3, 1.0))
        D = np.sqrt((1 - EPS) * self.A3 / np.maximum(s[c3fan] - EPS, 1e-300))
        out[c3fan] = S.c(np.stack([np.full(D.shape, O[0]), np.full(D.shape, O[1]), self.A3 / D], axis=-1))[..., 2]
        out[s >= sg(self.A3, 1.0)] = 0.0
        out[(s >= sg(self.A2, self.DA3)) & (s < sg(self.A3, self.DA3))] = c_a3
        c2fan = (s >= sg(self.A2, self.DA2A3)) & (s < sg(self.A2, self.DA3))
        D = np.sqrt((1 - EPS) * self.A2 / np.maximum(s[c2fan] - EPS, 1e-300))
        out[c2fan] = S.c(np.stack([np.full(D.shape, O[0]), self.A2 / D, np.full(D.shape, wE[2])], axis=-1))[..., 2]
        out[(s >= sg(self.A1, self.DA2A3)) & (s < sg(self.A2, self.DA2A3))] = c_a2a3
        c1fan = (s >= sg(self.A1, self.DE)) & (s < sg(self.A1, self.DA2A3))
        D = np.sqrt((1 - EPS) * self.A1 / np.maximum(s[c1fan] - EPS, 1e-300))
        out[c1fan] = S.c(np.stack([self.A1 / D, np.full(D.shape, wE[1]), np.full(D.shape, wE[2])], axis=-1))[..., 2]
        return out

    def _breaks_s(self):
        sg = lambda A, D: float(sigma_of(A, D))
        return [sg(self.A3, 1.0), sg(self.A3, self.DA3), sg(self.A2, self.DA3), sg(self.A2, self.DA2A3),
                sg(self.A1, self.DA2A3), sg(self.A1, self.DE)]

    def c3_cell_average(self, edges, t):
        """Exact cell averages of c_3 at tau = t > tau0 on ``edges`` (the profile is zero ahead of S(3))."""
        xf = self.front(t)
        xb = np.array([(t - self.tau0) / s for s in self._breaks_s()] + [xf])
        xb = xb[(xb > edges[0]) & (xb < edges[-1])]
        pts = np.unique(np.concatenate([edges, xb]))
        a, b = pts[:-1], pts[1:]
        xg = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * GL_X[None, :]
        vals = self.c3_state(((t - self.tau0) / xg).ravel()).reshape(len(a), 8)
        vals = np.where(xg >= xf, 0.0, vals)
        piece = 0.5 * (b - a) * (vals @ GL_W)
        cell = np.searchsorted(edges, 0.5 * (a + b)) - 1
        out = np.zeros(len(edges) - 1)
        np.add.at(out, cell, piece)
        return out / np.diff(edges)

    def c3_left(self, t):
        """c_3 just behind S(3) at tau = t."""
        xf = self.front(t)
        return float(self.c3_state([(t - self.tau0) / (xf * (1 - 1e-13))])[0])

    def a3_inventory(self, t=10.0):
        """Exact inventory of A3 per bed volume at tau = t: quadrature of f_3 of the exact (full) state."""
        S, wE, O = self.S, self.wE, self.O
        xf = self.front(t)

        def f3(xx):
            s = (t - self.tau0) / xx
            sg = lambda A, D: float(sigma_of(A, D))
            if xx >= xf or s >= sg(self.A3, 1.0):
                return 0.0
            if s >= sg(self.A3, self.DA3):
                D = math.sqrt((1 - EPS) * self.A3 / (s - EPS)); w = [O[0], O[1], self.A3 / D]
            elif s >= sg(self.A2, self.DA3):
                w = [O[0], O[1], wE[2]]
            elif s >= sg(self.A2, self.DA2A3):
                D = math.sqrt((1 - EPS) * self.A2 / (s - EPS)); w = [O[0], self.A2 / D, wE[2]]
            elif s >= sg(self.A1, self.DA2A3):
                w = [O[0], wE[1], wE[2]]
            else:
                D = math.sqrt((1 - EPS) * self.A1 / (s - EPS)); w = [self.A1 / D, wE[1], wE[2]]
            return float(S.f(S.c(w))[2])

        brk = sorted([xf] + [(t - self.tau0) / s for s in self._breaks_s()])
        pts = [1e-12] + [b for b in brk if 0 < b <= xf]
        return sum(quad(f3, a, b, epsabs=1e-15, epsrel=1e-13, limit=200)[0] for a, b in zip(pts[:-1], pts[1:]))

    # -- second route: the Rankine-Hugoniot ODE for S(3), with the left state read off the centred fan --------------------
    def _fan_w(self, k, base, x, t):
        S = self.S
        s = (t - self.tau0) / x
        A = base[k] * S.D(base)
        D = math.sqrt((1 - EPS) * A / (s - EPS))
        w = np.array(base, float)
        w[k] = A / D
        return w

    def _rh3(self, wl):
        S, O = self.S, self.O
        wr = wl.copy()
        wr[2] = O[2]
        cl, cr = S.c(wl), S.c(wr)
        return (S.f(cl)[2] - S.f(cr)[2]) / (cl[2] - cr[2])

    def _march(self, k, base, xs, ts, tail_sigma, xmax):
        O = self.O

        def rhs(x, y):
            s = (y[0] - self.tau0) / x
            w = np.array(base, float)
            if s >= tail_sigma:
                w[k] = O[k]
            else:
                w = self._fan_w(k, base, x, y[0])
            return [self._rh3(w)]

        def ev(x, y):
            return (y[0] - self.tau0) / x - tail_sigma
        ev.terminal, ev.direction = True, 1
        sol = solve_ivp(rhs, [xs * (1 + 1e-13), xmax], [ts], events=ev, rtol=1e-12, atol=1e-13, method="DOP853", dense_output=True)
        if sol.status != 1:
            raise RuntimeError("Rankine-Hugoniot march did not reach the tail of the fan")
        return float(sol.t_events[0][0]), float(sol.y_events[0][0][0]), sol

    def ode_route(self):
        """Event positions and times of the S(3) path from the Rankine-Hugoniot ODE (no closed form of Eqs 9.21 or 9.8)."""
        O, wE, S, tau0 = self.O, self.wE, self.S, self.tau0
        base1 = np.array(wE)
        xa, ta, sol1 = self._march(0, base1, self.x0, self.t0, float(sigma_of(self.A1, self.DA2A3)), tau0)
        x2 = (ta - self.s2 * xa - tau0) / (float(sigma_of(self.A2, self.DA2A3)) - self.s2)
        t2 = tau0 + float(sigma_of(self.A2, self.DA2A3)) * x2
        base2 = np.array([O[0], wE[1], wE[2]])
        xg, tg, sol3 = self._march(1, base2, x2, t2, self.sig_c2_tail, 8.0 * tau0 / 3.0)
        return {"xa": xa, "ta": ta, "x2": x2, "t2": t2, "xg": xg, "tg": tg, "sol1": sol1, "sol3": sol3}

    def front_ode(self, t, route=None):
        """S(3) position at tau = t from the ODE (valid up to tau = t6; later times need the absorption ODE)."""
        r = route or self.ode_route()
        if t <= self.t0:
            return t / self.s0
        if t <= r["ta"]:
            return self._bisect(lambda x: r["sol1"].sol(x)[0] - t, self.x0, r["xa"])
        if t <= r["t2"]:
            return r["xa"] + (t - r["ta"]) / self.s2
        if t <= r["tg"]:
            return self._bisect(lambda x: r["sol3"].sol(x)[0] - t, r["x2"], r["xg"])
        return r["xg"] + (t - r["tg"]) / self.s4

    def absorption_ode(self, t):
        """S(3) position at tau = t > t6 from the Rankine-Hugoniot ODE started at (x6, t6) (the absorption phase, Eq 9.8)."""
        O, wE = self.O, self.wE
        base = np.array([O[0], O[1], wE[2]])

        def rhs5(x, y):
            return [self._rh3(self._fan_w(2, base, x, y[0]))]
        sol5 = solve_ivp(rhs5, [self.x6 * (1 + 1e-13), 20.0 * self.tau0 / 3.0], [self.t6], rtol=1e-12, atol=1e-13, method="DOP853", dense_output=True)
        return self._bisect(lambda x: sol5.sol(x)[0] - t, self.x6 * (1 + 1e-12), 20.0 * self.tau0 / 3.0)

    # -- separation of A1 from A2: Eq 9.22 against an ODE in omega_1 -------------------------------------------------
    def beta(self):
        """(x_beta, tau_beta): S(2) meets the once-transmitted (1)-wave; Eq 9.22 with k = 1, m = 2 (route A) and an ODE (route B)."""
        S, wE, O, tau0 = self.S, self.wE, self.O, self.tau0
        ws2 = self.ws2
        wS2l = np.array([wE[0], wE[1], O[2]])
        DI = S.D(wS2l)
        AT = wE[0] * DI
        sS2 = EPS + (1 - EPS) * ws2 / DI

        def emission(w1):
            D3 = self.A1 / w1
            x = float(self.p1(D3))
            return x, tau0 + float(sigma_of(self.A1, D3)) * x

        sig_c = lambda D: float(sigma_of(AT, D))                       # (9.23)
        xh_e, th_e = emission(wE[0])
        xh = (th_e - sig_c(DI) * xh_e) / (sS2 - sig_c(DI))
        th = sS2 * xh

        def eta(D):
            xe, te = emission(AT / D)
            return te - th - sig_c(D) * (xe - xh)

        DII = S.D([O[0], wE[1], O[2]])
        aa = AT / self.ws2_a
        integ = quad(eta, DI, DII, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
        xs_rel = DII ** 2 / ((1 - EPS) * self.ws2_a * (DII - aa)) * (eta(DII) - integ / (DII - aa))
        xb_a = xh + xs_rel
        tb_a = th + eta(DII) + sig_c(DII) * xs_rel

        sr = lambda w1: EPS + (1 - EPS) * w1 / S.D([w1, wE[1], O[2]])
        ss2 = lambda w1: EPS + (1 - EPS) * ws2 / S.D([w1, wE[1], O[2]])

        def eta_w(w1):
            xe, te = emission(w1)
            return te - sr(w1) * xe

        def dd(g, w, h=1e-5):
            return (-g(w + 2 * h) + 8 * g(w + h) - 8 * g(w - h) + g(w - 2 * h)) / (12 * h)

        solb = solve_ivp(lambda w1, x: [(dd(eta_w, w1) + dd(sr, w1) * x[0]) / (ss2(w1) - sr(w1))],
                         [wE[0], O[0] - 2.5e-5], [xh], rtol=1e-12, atol=1e-13, method="DOP853", dense_output=True)
        xb_b = float(solb.y[0][-1])
        w_end = solb.t[-1]
        xb_b += (dd(eta_w, w_end, 1e-6) + dd(sr, w_end, 1e-6) * xb_b) / (ss2(w_end) - sr(w_end)) * (O[0] - w_end)
        tb_b = eta_w(O[0]) + sr(O[0]) * xb_b
        return {"x_a": xb_a, "t_a": tb_a, "x_b": xb_b, "t_b": tb_b, "xh": xh, "th": th}


def ex5_study(tau0=TAU0, lower=False):
    """Example 5: events by the closed forms against the ODE route, the verdict quantities and the A3 inventory at tau = 10 (R3)."""
    E = Example5(tau0, lower)
    ode = E.ode_route()
    be = E.beta()
    gap = lambda a, b: abs(a - b) / abs(a)
    inv = E.a3_inventory(10.0)
    out = {
        "x_gamma": E.xg, "tau_gamma": E.tg, "x_alpha": E.xa, "tau_alpha": E.ta,
        "x_beta": be["x_a"], "tau_beta": be["t_a"], "x_c1_s3": E.x0, "tau_c1_s3": E.t0, "x_c2_s3": E.x2, "tau_c2_s3": E.t2,
        "x_c3_s3": E.x6, "tau_c3_s3": E.t6,
        "sigma_s3_after_gamma": E.s4, "sigma_c2_tail": E.sig_c2_tail,
        "gap_gamma": max(gap(E.xg, ode["xg"]), gap(E.tg, ode["tg"])),
        "gap_alpha": max(gap(E.xa, ode["xa"]), gap(E.ta, ode["ta"])),
        "gap_beta": max(gap(be["x_a"], be["x_b"]), gap(be["t_a"], be["t_b"])),
        "inventory_gap": abs(inv - 0.05 * tau0) / (0.05 * tau0),
        "inventory": inv,
    }
    return E, ode, out


FRONT_TIMES = (10.0, 27.0, 27.5, 28.0, 28.5, 29.0, 29.5, 30.0, 90.0)
PRINTED_LENGTH = "4.7"          # the dimensionless column length of p. 453 ("about 4.7"), as a string; the page reads it from the page image


def check_rows(ex, printed, fv_rows, printed_length=PRINTED_LENGTH):
    """Every row of data/check_values.csv at the page's functions (the contract of ``assert_check_values``).

    Parameters
    ----------
    ex, printed : dict
        Printed examples and figure labels (``examples_from_table``; label_id -> string).
    fv_rows : dict
        The finite-volume rows (V_...) from the page's own march.
    """
    rows = {}
    o = r1_omega(ex)
    rows.update(o["rows"])
    rows["R1_count_omega_nontrivial"], rows["R1_count_omega_within_half_unit"] = o["nontrivial"], o["within"]
    b = r1_back_map(ex)
    rows.update(b["rows"])
    rows["R1_count_ci_from_printed_omega_round_to_printed"] = b["rounds"]
    rows.update(r1_states(ex)["rows"])
    rows.update(r1_fig16(printed)["rows"])
    rows["R1_count_wave_types_reproduced"] = r1_wave_types(ex)["agree"]
    rows.update(r2_exact()["rows"])
    E, ode, st = ex5_study()
    be = E.beta()
    rows.update({
        "R3_x_C1_meets_S3": E.x0, "R3_tau_C1_meets_S3": E.t0, "R3_x_alpha": E.xa, "R3_tau_alpha": E.ta,
        "R3_x_C2_meets_S3": E.x2, "R3_tau_C2_meets_S3": E.t2, "R3_x_gamma": E.xg, "R3_tau_gamma": E.tg,
        "R3_x_gamma_minus_printed_4p7": E.xg - float(printed_length), "R3_x_gamma_half_units_from_4p7": half_units(E.xg, printed_length),
        "R3_sigma_S3_after_gamma": E.s4, "R3_sigma_C2_tail": E.sig_c2_tail, "R3_x_C3_meets_S3": E.x6, "R3_tau_C3_meets_S3": E.t6,
        "R3_A3_inventory_tau10": E.a3_inventory(10.0),
        "R3_x_C1_meets_S2": be["xh"], "R3_tau_C1_meets_S2": be["th"], "R3_x_beta": be["x_a"], "R3_tau_beta": be["t_a"],
    })
    for t in FRONT_TIMES:
        rows[f"R3_front_tau{t:g}"] = E.front(t)
        rows[f"R3_c3_left_tau{t:g}"] = E.c3_left(t)
    rows.update(fv_rows)
    return rows
