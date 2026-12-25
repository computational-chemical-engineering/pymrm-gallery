# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# title: "Purge of a thermal-swing adsorber: what the temperature does in Ruthven's two-bed model"
# description: "In Ruthven's printed two-bed model, heating the purge multiplies the purge ratio by b(Td)/b(Ta) and leaves the best bed length where it was; the thermal-swing curves drawn in the book go below the floor that the mass balance of the printed equations sets."
# categories: [sec:J, struct:S4, struct:S7, tier:T1, data:tier6]
# date: 2026-12-23
# ---
#
# # Purge of a thermal-swing adsorber: what the temperature does in Ruthven's two-bed model
#
# **Catalog ID:** `J1.12` · **Structures:** `S4`, `S7` · **Tier:** T1
#
# Two beds take turns: one cleans the feed gas while a hot, clean purge gas, flowing the other way, removes what the
# other has adsorbed. **In the model of this cycle printed in Ruthven's book (1984), a hotter bed needs less purge in
# proportion to how strongly it still adsorbs: the smallest purge volume that keeps the product clean is multiplied by
# $b(T_d)/b(T_a)$, the ratio of the adsorption affinities at the purge and feed temperatures, at every bed length and
# cycle time.** The model keeps each bed at one temperature per step and leaves out the heat that the purge must
# bring, which can set a larger purge (p. 357). The mass balance alone gives a floor: with a clean purge and the
# book's Langmuir isotherm, with one capacity at both temperatures, the purge volume cannot fall below the same ratio
# times the fraction of the feed that is held back, for any rate law that drives the bed towards equilibrium. The
# three hot-purge curves in the book lie below this floor, by up to 1.3 <!-- claim: c5_factor_a -->, 2.8
# <!-- claim: c5_factor_b --> and 1.9 <!-- claim: c5_factor_c --> times (digitised from Fig. 11.8; the first is within
# the rounding of its labels), and the cause is not established.
#
# The scaling also needs one linear rate constant and negligible gas hold-up. Volumes are each at the temperature of
# their own step; $T_a$ is the temperature of the bed during adsorption and $T_d$ that during the purge. The curves
# are drawn from J. Chao's data; his thesis was not available.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.12-thermal-swing-purge-ratio"  # equals the page directory

import os, sys, urllib.request
from pathlib import Path
_shared = next((p / "shared" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "shared" / "gallery_bootstrap.py").is_file()), None)
if _shared is None:
    _shared = (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
               / "pymrm-gallery" / GALLERY_REF)
    _shared.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/computational-chemical-engineering/"
        f"pymrm-gallery/{GALLERY_REF}/shared/gallery_bootstrap.py",
        _shared / "gallery_bootstrap.py")
sys.path.insert(0, str(_shared))
sys.modules.pop("gallery_bootstrap", None)
from gallery_bootstrap import setup
setup(PAGE, PYMRM, GALLERY_REF);  # the semicolon stops the cell echoing the path

# %%
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, newton; here the checks.
# numba (installed with pymrm) compiles the second route.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def up(v, nd=2):
    """Upper bound in prose: rounded outward."""
    return float(np.ceil(v * 10 ** nd) / 10 ** nd)


def down(v, nd=2):
    """Lower bound in prose: rounded outward."""
    return float(np.floor(v * 10 ** nd) / 10 ** nd)


def say(text, **v):
    """Prose whose numbers (``<<name:fmt>>``) are written by code, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A favourable isotherm sharpens the front in adsorption and spreads it in desorption. With equal step times,
# equal flow and equal temperature the purge therefore cannot keep up, and "either the flow rate or the temperature"
# must "be higher during desorption than adsorption" (p. 343). The book gives the trade-off in words: "any defined
# degree of regeneration may be achieved either by a relatively low temperature rise coupled with a high purge
# flow rate or by a higher temperature rise with a smaller purge" (p. 343). Its conclusion from the drawn curves is
# that a hotter desorption step "has little effect on the utilization of the adsorbent but the purge requirement is
# dramatically reduced" (p. 351). This page asks how much, in the book's own model.

# %% [markdown]
# ## The published model
#
# Plug flow, constant velocity, isothermal steps of equal duration $t_c$, purge from the product end (pp. 347-348):
#
# $$v\frac{\partial c}{\partial z}+\frac{\partial c}{\partial t}+\frac{1-\epsilon}{\epsilon}\frac{\partial\bar q}{\partial t}=0\ (11.1),\quad
# \frac{\partial\bar q}{\partial t}=k(q^*-\bar q)\ (11.2),\quad \frac{q^*}{q_s}=\frac{bc}{1+bc}\ (11.3)$$
#
# Each step starts from the loading that the other one leaves; the inlet has $c=c_0$ in the feed step and $c=0$ in the
# purge step (11.4). One $k$ and one $q_s$ serve both temperatures: "the temperature dependence of the adsorption rate
# coefficient is neglected" (p. 347). The linear rate (11.2) is the book's "modified version of
# Chao's analysis" (p. 347).
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $\phi=c/c_0$, $\psi=\bar q/q_0^a$ | fluid and adsorbed phase | `phi_a`, `psi_a` (feed), `phi_d`, `psi_d` (purge) |
# | $\xi_a=\dfrac{kLq_0^a}{v_ac_0}\dfrac{1-\epsilon}{\epsilon}$, $\tau_c=kt_c$ | bed length, step duration | `xi`, `tauc` |
# | $\lambda_a=q_0^a/q_s$, $\gamma=\lambda_d/\lambda_a$ | curvature of the isotherm at $T_a$; size of the swing | `lam`, `gam` |
# | $R=v_d/v_a$ | purge ratio: volumes, each at the temperature of its own step | `R` |
#
# In $(\xi,\tau)$, with $\tau=k(t-z/v)$, the equations become, for the feed step and the purge step,
#
# $$\frac{\partial\phi}{\partial\xi}=-(\psi^*-\psi),\quad \psi^*=\frac{\phi}{1-\lambda_a+\lambda_a\phi};\qquad
# R\,\frac{\partial\phi}{\partial\xi'}=-(\psi^*-\psi),\quad \psi^*=\frac{\gamma\phi}{1-\gamma\lambda_a+\gamma\lambda_a\phi};\qquad
# \frac{\partial\psi}{\partial\tau}=\psi^*-\psi .$$
#
# **The number that matters.** Since $bc_0=\lambda/(1-\lambda)$ at each temperature, $\lambda_a$ and $\gamma$ fix the loss of affinity:
#
# $$B=\frac{b(T_d)}{b(T_a)}=\frac{\gamma(1-\lambda_a)}{1-\gamma\lambda_a}.$$
#
# **A misprint.** The text of p. 351 has $(1/\xi_a)(v_a/v_d)=1/\xi_d$. With the definitions of p. 348 it is
# $1/\xi_d=(1/\xi_a)(v_d/v_a)/\gamma$. The page uses the definitions; the left-hand side is the ordinate of Fig. 11.8.

# %% [markdown]
# ## Parameters and assumptions
#
# - From the book: $\lambda_a$ 0.8 with $\gamma$ 1, 0.8, 0.5, and $\lambda_a$ 0.2 with $\gamma$ 1, 0.5; $\tau_c$ 3.75, 7.5, 15 (Figs. 11.6 to 11.8).
# - **CHOSEN, breakthrough:** the feed step may end with $\phi=0.01$ at the outlet, once the cycle repeats. On pp. 347-351
#   the book gives no concentration for "just prevent breakthrough" (p. 350). The value is the same for every curve.
# - **CHOSEN, start of a step:** the fluid left in the bed is swept out ahead of the front $t=z/v$ and not counted (negligible gas hold-up);
#   $\psi$ is scaled with $q_0^a$ in both steps. One bed stands for two.
# - **CHOSEN, two other rate laws** to see what the result rests on: $k$ ten times larger in the hot step, and film
#   control, $k'(c-c^*(\bar q))$. They run on the second route only.

# %%
T = M.Bed(xi=15.0, tauc=7.5, lam=0.8)        # condition of Fig. 11.6, book p. 349
CONDITIONS = [(0.8, 15.0, 7.5), (0.8, 18.0, 7.5), (0.2, 30.0, 7.5)]      # (lambda_a, xi_a, tau_c), CHOSEN
for lam_, tc_, gam_ in M.THERMAL:
    print(f"lambda_a {lam_}, gamma {gam_}: b(Td)/b(Ta) = {M.affinity_ratio(lam_, gam_):.4f}")

# %% [markdown]
# ## The data
#
# The book has no table of results. Its Figs. 11.6 to 11.8 were digitised (tier 6). **They are calculated curves, not
# measurements**: Fig. 11.6 is "From Chao", Figs. 11.7 and 11.8 are "Calculated from data presented by Chao". Reading errors:
# 0.02 in $v_d/v_a$ (Fig. 11.7); 0.0006 in the ordinate of Fig. 11.8, 0.01 on its upper scale ($\lambda_a$ 0.8, $\gamma$ 0.5).
# Since the ordinate of Fig. 11.8 is $v_a/(\xi_a v_d)$, it gives $v_d/v_a$ a second time. Fig. 11.5 is a sketch without numbers and is not used; the driers of
# Figs. 11.10 to 11.13 are adiabatic (Fig. 11.12b: see Reuse).
# The caption of Fig. 11.8 prints $\lambda_d=0.2$ where the panel prints $\lambda_a=0.2$.
# The check values come from three scripts that share no code with this page.

# %%
FILES = [f"ruthven-1984-fig11-{i}.csv" for i in (6, 7, 8)]
FIG6, FIG7, FIG8 = (load_data(f, page=PAGE) for f in FILES)
for f in FILES + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# **Route 1, pymrm.** Both steps at all times form one periodic problem on (position, $\tau$) cells:
# `construct_convflux_upwind` and `construct_div` act along the bed and, for $\partial\psi/\partial\tau$, along $\tau$. The last $\tau$ cells of
# each step feed the first $\tau$ cells of the other. $\ln R$ is one more unknown, closed by $\phi_{out}(\tau_c)=0.01$. One `newton`
# call with the exact Jacobian and $\phi,\psi\ge0$ returns the repeating cycle and the purge ratio together. The scheme is first
# order; 25, 50 and 100 cells in each direction are extrapolated.
#
# **Route 2, independent.** The trapezoidal box scheme marches along the characteristics, cycle after cycle, until the profile
# repeats; `brentq` finds $\ln R$. It is second order.
#
# The box rows of the check table come from the same box scheme, so they guard the coding of route 2. Route 1 is the independent check of the numbers.

# %%
_t = time.time()
_c = M.PeriodicCycle(25, 25, T.xi, T.tauc, T.lam, 0.8)
_j = checks.check_jacobian(_c.residual, _c.start())
assert _j["ok"]
print(f"exact Jacobian against central differences: below 1e-4 (here {_j['max_rel_error']:.0e})")

computed = {}
for lam_, gam_ in ((0.8, 0.8), (0.8, 0.5), (0.2, 0.5)):
    computed[f"B_lam{lam_}_gam{gam_}"] = M.affinity_ratio(lam_, gam_)
for lam_, xis in ((0.8, (9, 12, 15, 20, 30)), (0.2, (8, 9))):
    for x_ in xis:
        computed[f"Req_lam{lam_}_xi{x_}"] = M.purge_equilibrium(x_, 7.5, lam_)
    for k_, v_ in M.optimum_equilibrium(7.5, lam_).items():
        computed[{"xi": "xi_opt", "dpsi": "dpsi_opt", "obj": "obj_opt", "R": "R_opt"}[k_] + f"_eq_lam{lam_}"] = v_
computed["psi_e_eq_lam0.8_xi15"] = np.sqrt((1 - 7.5 / 15) / 0.8)
_a, _b = (T.cycle(2.0, n) for n in (60, 120))                      # vd/va = 2.0 as printed on Fig. 11.6
_v = lambda q: dict(phi_end=q["phi_end"], leak=q["leak"], psi_e=q["psi_d"][0], mean_a=q["mean_a"], mean_d=q["mean_d"])   # noqa: E731
for k_ in _v(_a):
    computed[f"T_kf1_{k_}"] = (4 * _v(_b)[k_] - _v(_a)[k_]) / 3
for name_, bed_ in {"R_T": T, "R_T_gam0.8": replace(T, gam=0.8), "R_T_gam0.5": replace(T, gam=0.5),
                    "R_T_crit0.05": replace(T, crit=0.05), "R_T_crit0.002": replace(T, crit=0.002),
                    "R_lam0.2_xi25": M.Bed(25, 7.5, 0.2), "R_lam0.2_xi30": M.Bed(30, 7.5, 0.2),
                    "R_tc3.75_xi12.4": M.Bed(12.4, 3.75, 0.8), "R_tc15_xi30": M.Bed(30, 15, 0.8),
                    "R_lam0.2_tc15_xi60": M.Bed(60, 15, 0.2), "R_film_lam0.2_xi30": M.Bed(30, 7.5, 0.2, film=True)}.items():
    computed[name_] = bed_.R()
BEST_T = M.best_length(T, 14, 23)
computed["opt_tc7.5_xi"], computed["opt_tc7.5_obj"] = BEST_T
_film = replace(T, film=True)
for g_ in (0.8, 0.5):
    computed[f"ratio_film_xi15_gam{g_}"] = replace(_film, gam=g_).R() / (M.affinity_ratio(0.8, g_) * _film.R())
computed["ratio_kd10_xi15"] = replace(T, gam=0.8, kd=10.0).R() / (M.affinity_ratio(0.8, 0.8) * computed["R_T"])
CHECK = assert_check_values(computed, page=PAGE)
TIMES["check values"] = time.time() - _t

# %% [markdown]
# Each study is one function; the break table calls the same functions with one defect.

# %%
FV = {}


def fv(n, xi, tc, lam, gam, **kw):
    """Route 1 on n x n cells, solved once per run."""
    key = (n, xi, tc, lam, gam, *sorted(kw.items()))
    if key not in FV:
        FV[key] = M.PeriodicCycle(n, n, xi, tc, lam, gam, **kw).solve()
    return FV[key]


def study_similarity(**hot):
    """C1: largest |R(gam)/(B R(1)) - 1| at T on 50 x 50 cells; hot: changes in the gam < 1 runs only."""
    r1 = fv(50, 15.0, 7.5, 0.8, 1.0)["R"]
    return dict(c1_similarity=max(abs(fv(50, 15.0, 7.5, 0.8, g, **hot)["R"] / (M.affinity_ratio(0.8, g) * r1) - 1)
                                  for g in (0.8, 0.5)))


POINTS = [(15.0, 7.5, 0.8, 1.0), (15.0, 7.5, 0.8, 0.8), (15.0, 7.5, 0.8, 0.5), (30.0, 7.5, 0.2, 1.0), (60.0, 15.0, 0.2, 1.0)]


def study_routes(points=POINTS, extrapolate=True, show=False, **pymrm_only):
    """C2: largest relative gap in R between the two routes; pymrm_only: a defect in route 1 alone."""
    gaps = []
    for p in points:
        v = [fv(n, *p, **pymrm_only)["R"] for n in ((25, 50, 100) if extrapolate else (100,))]
        r1, r2 = (M.richardson1(v) if extrapolate else v[0]), M.Bed(*p).R()
        gaps.append(abs(r1 / r2 - 1))
        if show:
            o = checks.observed_orders(dict(zip((25, 50, 100), v)).get, (25, 50, 100))["orders"][0]
            print(f"  xi {p[0]:4.0f} tau_c {p[1]:4.1f} lambda_a {p[2]} gamma {p[3]}: pymrm {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}, "
                  f"order {o:.2f}, limit {r1:.4f}; route 2 {r2:.4f}; gap {gaps[-1]:.1e}")
    return dict(c2_route_gap=max(gaps))


def study_order(**defect):
    """C3: self-convergence order of route 2 at T from 60, 120, 240 intervals, and R there."""
    q = checks.observed_orders(lambda n: replace(T, **defect).root(n)[0], (60, 120, 240))
    return dict(c3_order=q["orders"][0], R_T=q["extrapolated"])


def study_laws(k_hot=10.0, film_k_hot=1.0, floor=M.affinity_ratio, show=False):
    """C5b and the limits of the similarity: three rate laws, three conditions, 100 intervals."""
    low, ratio = [], {"k hot": [], "film": []}
    for lam, xi, tc in CONDITIONS:
        for law, cold, hot in (("printed", {}, {}), ("k hot", {}, dict(kd=k_hot)), ("film", dict(film=True), dict(kd=film_k_hot))):
            bed = M.Bed(xi, tc, lam, **cold)
            r1 = bed.root(100)[0]
            for g in (0.8, 0.5):
                r, q = replace(bed, gam=g, **hot).root(100)
                low.append(r / (floor(lam, g) * (1 - q["leak"])))
                s = r / (M.affinity_ratio(lam, g) * r1)
                if law != "printed":
                    ratio[law].append(s)
                if show:
                    print(f"  lambda_a {lam} xi {xi:3.0f}  {law:8s} gamma {g}:  R {r:.4f}   R/(B R(1)) {s:.4f}   R/(B(1 - leak)) {low[-1]:.3f}")
    return dict(c5b_floor=min(low), khot_lo=min(ratio["k hot"]), khot_hi=max(ratio["k hot"]),
                film_lo=min(ratio["film"]), film_hi=max(ratio["film"]))


CAPACITY = {}


def study_capacity(qs=0.9, sigma=0.9, show=False):
    """The floor when q_s(Td)/q_s(Ta) = qs: R/(1 - leak) over B and over B(sigma - lambda_a)/(1 - lambda_a), at a condition off the figures (60 intervals)."""
    lam, B = 0.6, float(np.exp(-40e3 / 8.314 * (1 / 298 - 1 / 340)))       # b from a heat of adsorption of 40 kJ/mol, 298 and 340 K
    if qs not in CAPACITY:
        CAPACITY[qs] = M.Bed(60.0, 6.0, lam, B / (1 - lam + lam * B), qs=qs).root(60)
    r, q = CAPACITY[qs]
    over = r / (B * (1 - q["leak"]))
    out = dict(cap_over_B=over, cap_over_low=over * (1 - lam) / (sigma - lam))
    if show:
        print(f"  lambda_a {lam} xi  60  printed, q_s x {qs}, B {B:.4f}:  R {r:.4f}   R/(B(1 - leak)) {over:.3f}   "
              f"R/(B(sigma - lambda_a)/(1 - lambda_a)(1 - leak)) {out['cap_over_low']:.3f}")
    return out


def study_best(k_hot=1.0):
    """C6b: best bed length and 1/(xi R) there for gam 1, 0.8, 0.5 (lambda_a 0.8, tau_c 7.5)."""
    q = [BEST_T] + [M.best_length(replace(T, gam=g, kd=k_hot), 14, 23) for g in (0.8, 0.5)]
    x = [v[0] for v in q]
    return dict(c6b_spread=max(x) / min(x) - 1, xi_best=x[2], obj_best_1=q[0][1], obj_best_08=q[1][1], obj_best_05=q[2][1])


def study_cycle(divide=True, kf=1.0):
    """C14: maximum of 1/(xi R) at tau_c 15, 7.5, 3.75; divide=False leaves out the division by tau_c."""
    out, m = {}, []
    for tc, lo, hi in ((15.0, 22, 40), (7.5, 14, 23), (3.75, 9, 17)):
        x, v = M.best_length(M.Bed(xi=0, tauc=tc, lam=0.8, kf=kf), lo, hi) if (tc, kf) != (7.5, 1.0) else BEST_T
        m.append(v if divide else v * tc)
        out[f"cycle_obj_{tc:g}"], out[f"cycle_xi_{tc:g}"] = m[-1], x
    out["c14_rise"] = min(m[1] / m[0], m[2] / m[1])
    return out


FAST = {}


def study_limit(basis="b qs", e=None, slope_power=2):
    """C7, C9, C8: the closed form against Eq. 8.15, a bounded search and the finite-rate model with k x 4 and 16."""
    from scipy.optimize import minimize_scalar
    gap7 = max(abs(M.removed_by_purge(M.purge_equilibrium(x, 7.5, 0.8) * 7.5 / x, 0.8, basis) - 7.5 / x) for x in (12.0, 15.0))
    out, gap9 = {}, []
    for lam in (0.8, 0.2):
        xo = M.optimum_equilibrium(7.5, lam, None if e is None else e(lam))["xi"]
        m = minimize_scalar(lambda x: np.log(x * M.purge_equilibrium(x, 7.5, lam)), bounds=(7.5001, 7.5 / (1 - lam)),
                            method="bounded", options=dict(xatol=1e-10))
        gap9.append(abs(xo / m.x - 1))
        out[f"xi_eq_{lam}"] = xo
    r = []
    for x in (9.0, 12.0):
        r_eq = M.purge_equilibrium(x, 7.5, 0.8, slope_power)
        for kf, n in ((4, 200), (16, 400)):
            if (x, kf) not in FAST:
                FAST[x, kf] = M.Bed(x, 7.5, 0.8, kf=kf, tol=1e-8).R(n, 1.25 * M.purge_equilibrium(x, 7.5, 0.8) + 2 / kf)
        r.append((FAST[x, 16] - r_eq) / (FAST[x, 4] - r_eq))
    return dict(out, c7_gap=gap7, c9_gap=max(gap9), c8_lo=min(r), c8_hi=max(r))


# %%
FACTOR = {   # what each reading of the printed symbols makes of R(gam)/R(1), and so of the floor
    "gamma = b(Td)/b(Ta)": lambda l, g: g,
    "gamma = (1 - lambda_a)/(1 - lambda_d)": lambda l, g: (lambda d: d * (1 - l) / ((1 - d) * l))(1 - (1 - l) / g),
    "lambda_d = 0.2 in the right panel": lambda l, g: M.affinity_ratio(0.2 / g if l == 0.2 else l, g),
    "ordinate is gamma vd/va": lambda l, g: g * M.affinity_ratio(l, g),
}
TAG = ("a", "b", "c")                         # the three thermal conditions of M.THERMAL


def study_drawn(dgam=0.0, floor_test=M.THERMAL, gain=None, ordinate=None, rivals=FACTOR, **reading):
    """C4, C5, C6 and the rival readings on the DIGITISED curves. dgam shifts the printed labels gamma < 1."""
    d = M.DrawnCurves(FIG7, FIG8, **reading)
    Bk = {k: M.affinity_ratio(k[0], k[2] + (dgam if k[2] < 1 else 0)) for k in M.THERMAL + M.ISOTHERMAL}
    out = {"c5_worst": max(d.lowest(f, k, True) / Bk[k] for k in floor_test for f in (7, 8))}
    hot = {}
    for t, k in zip(TAG, M.THERMAL):
        x, y = d.curve[(8, *k)][0], d.ratio(8, k)
        out[f"c5_factor_{t}"] = Bk[k] / d.lowest(8, k)
        above = x[y >= Bk[k]]                                       # last digitised point at or above the floor
        out[f"c5_from_{t}"] = above.max() if above.size else x.min()
        iso = d.maximum((k[0], k[1], 1.0))
        top = d.maximum(k)
        out[f"gain_{t}"] = top[1] / iso[1] if gain is None else gain(k)
        out[f"gain_raw_{t}"] = top[2] / iso[2] if gain is None else gain(k)
        out[f"model_gain_{t}"] = 1 / Bk[k]
        out[f"xi_drawn_{t}"] = top[0]
        out[f"best_over_B_{t}"] = 1 / (top[0] * top[1] * Bk[k])      # drawn vd/va at the drawn best length over B
        cold = [d.ratio(f, (k[0], k[1], 1.0), M.SAMPLE[k]) for f in (7, 8)]
        hot[k] = [np.nanmedian((d.ratio(f, k, M.SAMPLE[k]) if ordinate is None else ordinate(c, k)) / c) for f, c in zip((7, 8), cold)]
        out[f"hot7_{t}"], out[f"hot8_{t}"] = hot[k]
    out["c5_factor_lo"] = min(out[f"c5_factor_{t}"] for t in TAG)
    out["xi_drawn_iso_08"], out["xi_drawn_iso_02"] = d.maximum((0.8, 7.5, 1.0))[0], d.maximum((0.2, 7.5, 1.0))[0]
    out["c6_margin"] = min(out[f"gain_{t}"] * Bk[k] ** 1.5 for t, k in zip(TAG, M.THERMAL))
    out["c6_margin_raw"] = min(out[f"gain_raw_{t}"] * Bk[k] ** 1.5 for t, k in zip(TAG, M.THERMAL))
    corner = {k: min(M.affinity_ratio(k[0] + a, k[2] + b) for a in (-0.05, 0.05) for b in (-0.05, 0.05)) for k in M.THERMAL}
    out["c5_corner_05"] = max(d.lowest(f, k, True) / corner[k] for k in M.THERMAL[1:] for f in (7, 8))
    single = min(M.affinity_ratio(0.8 + a, 0.8 + b) for a, b in ((-0.05, 0), (0.05, 0), (0, -0.05), (0, 0.05)))
    out["c5_single_08"] = max(d.lowest(f, M.THERMAL[0], True) for f in (7, 8)) / single
    out["c5_corner_08"] = min(d.lowest(f, M.THERMAL[0]) for f in (7, 8)) / corner[M.THERMAL[0]]
    m = [d.exponent(f, k, ordinate) for k in M.THERMAL for f in (7, 8)]
    if dgam:
        m = [q * np.log(M.affinity_ratio(k[0], k[2])) / np.log(Bk[k]) for q, k in zip(m, [k for k in M.THERMAL for _ in "78"])]
    out["c4_lo"], out["c4_hi"] = min(m), max(m)
    every = []                                                      # all digitised points instead of the CHOSEN abscissae
    for k in M.THERMAL:
        for f in (7, 8):
            x = d.curve[(f, *k)][0]
            iso = d.ratio(f, (k[0], k[1], 1.0), x)
            y = d.ratio(f, k, x) if ordinate is None else ordinate(iso, k)
            every.append(np.nanmedian(np.log(y / iso) / np.log(Bk[k])))
    out["c4_all_lo"] = min(every)
    gap = np.concatenate([np.abs(d.ratio(8, k, M.SAMPLE[k]) / d.ratio(7, k, M.SAMPLE[k]) - 1) for k in M.SAMPLE])
    out["gap_7_8_second"], out["gap_7_8"] = np.sort(gap[np.isfinite(gap)])[-2:]
    miss, clear = [], []
    for fun in rivals.values():
        v = np.array([fun(k[0], k[2] + dgam) for k in M.THERMAL])
        ok = v > 0
        drawn = np.array([hot[k] for k in M.THERMAL])
        miss.append(np.max((v[:, None] / drawn)[ok]))
        clear.append(np.min(np.array([d.lowest(8, k) for k in M.THERMAL])[ok] / v[ok]))
    out["rival_miss"], out["rival_clear"] = min(miss), max(clear)
    qs = []                                                         # qs(Td)/qs(Ta) that lowers the floor to the lowest drawn point
    for k in M.THERMAL:
        ld = k[0] * (k[2] + dgam)
        qs.append(k[0] * (1 + d.lowest(8, k) * (1 - ld) / ld))
    out.update({f"qs_{t}": q for t, q in zip(TAG, qs)})
    return out


def study_book(kf=1.0):
    """Drawn isothermal curves over the printed model (60 intervals), and the outlet of Fig. 11.6."""
    d, out = M.DrawnCurves(FIG7, FIG8), {}
    MODEL.setdefault(kf, {})
    for i, k in enumerate(M.ISOTHERMAL):
        r, g = [], None
        for x in M.SAMPLE[k][::-1]:
            g = M.Bed(float(x), k[1], k[0], kf=kf).root(60, g)[0]
            r.append(g)
        MODEL[kf][k] = np.array(r[::-1])
        for f in (7, 8):
            q = d.ratio(f, k, M.SAMPLE[k]) / MODEL[kf][k]
            out[f"book{f}_{i}_lo"], out[f"book{f}_{i}_hi"] = np.nanmin(q), np.nanmax(q)
    s = FIG6[(FIG6.step == "ads") & (FIG6.cycle == 6)].sort_values("x")
    c = replace(T, kf=kf).cycle(2.0, 120)
    out["fig6_x"], out["fig6_psi"] = float(s.x.iloc[-1]), float(s.psi.iloc[-1])
    out["fig6_model_psi"] = float(np.interp(out["fig6_x"], np.linspace(0, 1, 121), c["psi_a"]))
    out["fig6_model_phi"] = c["phi_end"]
    return out


CRITS = (0.2, 0.1, 0.05, 0.01, 0.002, 0.001)          # CHOSEN: breakthrough criteria tried besides 0.01
LEAK_AT = ((0.8, 15.0), (0.8, 19.0), (0.2, 30.0), (0.2, 70.0))          # (lambda_a, xi_a) at tau_c 7.5


def study_criterion(crits=CRITS, high=0.2, kf=1.0):
    """Drawn isothermal curves over the model for other criteria (60 intervals), and the mean leak at the highest one."""
    d, k = M.DrawnCurves(FIG7, FIG8), (0.2, 15.0, 1.0)
    q = [float(d.ratio(f, k, np.array([60.0]))[0]) / M.Bed(60.0, 15.0, 0.2, crit=c, kf=kf).root(60)[0] for c in crits for f in (7, 8)]
    k, r, g = (0.8, 7.5, 1.0), [], None
    for x in M.SAMPLE[k][::-1]:
        g = M.Bed(float(x), 7.5, 0.8, crit=high, kf=kf).root(60, g)[0]
        r.append(g)
    p = np.concatenate([d.ratio(f, k, M.SAMPLE[k]) / np.array(r[::-1]) for f in (7, 8)])
    leak = max(M.Bed(x, 7.5, lam, crit=high, kf=kf).root(60)[1]["leak"] for lam, x in LEAK_AT)
    return dict(crit_lo=min(q), crit_hi=max(q), crit02_lo=np.nanmin(p), crit02_hi=np.nanmax(p), leak02_max=leak)


# Fig. 11.12b (p. 355), 4A sieve at 1 atm: kg dry purge per kg dry air at 10, 40 and 75 % relative humidity, read by eye at 600 ppi
EYE = {100: (1.48, 4.7, 8.6), 200: (0.39, 1.41, 2.5), 300: (0.20, 0.565, 1.05)}


def study_drier(cold=100):
    """Factor by which the purge of the adiabatic drier falls up to 300 degC (EYE READING, about 5 %)."""
    q = [a / b for a, b in zip(EYE[cold], EYE[300])]
    return dict(drier_lo=min(q), drier_hi=max(q))


def study_product_purge(levels=(0.002, 0.005)):
    """R(gam)/(B R(1)) at T when the purge carries phi = level in all runs (60 and 120 intervals)."""
    out = {}
    for tag, p in zip(("lo", "hi"), levels):
        r1 = replace(T, phi_purge=p).R()
        for g in (0.8, 0.5):
            out[f"product_{tag}_{g}"] = replace(T, phi_purge=p, gam=g).R() / (M.affinity_ratio(0.8, g) * r1)
    return out


def study_cycles(tol=1e-10):
    """Cycles that route 2 needs from an empty bed at the purge ratio of the criterion (60 intervals)."""
    out = {}
    for tag, bed in (("short", T), ("long", M.Bed(40.0, 7.5, 0.8))):
        out[f"cycles_{tag}"] = replace(bed, tol=tol).cycle(bed.root(60)[0], 60)["cycles"]
    return out


MODEL, A = {}, {}
for name_, fun_ in (("similarity", study_similarity), ("routes", study_routes), ("order", study_order), ("laws", study_laws), ("capacity", study_capacity),
                    ("best", study_best), ("cycle", study_cycle), ("limit", study_limit), ("drawn", study_drawn),
                    ("book", study_book), ("criterion", study_criterion), ("drier", study_drier), ("product", study_product_purge),
                    ("cycles", study_cycles)):
    _t = time.time()
    A.update(fun_())
    TIMES[name_] = time.time() - _t
DRAWN = M.DrawnCurves(FIG7, FIG8)

# %% [markdown]
# ## Results

# %%
say("The three thermal-swing curves of the book have $(\\lambda_a,\\gamma)$ = (0.8, 0.8), (0.8, 0.5) and (0.2, 0.5) at $\\tau_c=7.5$, which makes $B$ = "
    "<<a:.3f>>, <<b:.3f>> and <<c:.3f>>. The limits and verdict rules below were written with planning values already known; they are not blind tests.",
    **{t: M.affinity_ratio(k[0], k[2]) for t, k in zip(TAG, M.THERMAL)})

# %% [markdown]
# ### R1. The purge ratio scales with the affinity, and the best bed length stays
#
# Put $\phi'=B\phi$ in the purge step. Because $\gamma/B=(1-\gamma\lambda_a)/(1-\lambda_a)$, the hot isotherm becomes the cold one,
# $\psi^*=\phi'/(1-\lambda_a+\lambda_a\phi')$, and the fluid balance becomes $(R/B)\,\partial\phi'/\partial\xi'=-(\psi^*-\psi)$. A clean purge enters with
# $\phi'=0$. So every loading profile and the outlet concentration depend on $R$ and $\gamma$ through $R/B$ only, and
#
# $$R(\gamma)=B\,R(1)\quad\text{at equal }\xi_a,\ \tau_c,\ \lambda_a\text{ and criterion.}$$
#
# The same steps work for any isotherm of the form $q^*=f(b(T)\,c)$ with one $q_s$, and for any rate that depends on $q^*(c)$ and $\bar q$
# with one constant. They fail when the rate sees the fluid directly (film control), when $k$ or $q_s$ changes with
# temperature, when the purge carries adsorbate, or when the gas held in the bed counts: with $\phi=\phi'/B$ its term in the purge
# step keeps a factor $1/B$ that the isothermal problem does not have.

# %%
say("In pymrm at the condition of Fig. 11.6 the two sides agree to better than 1e-8 (here <<g:.0e>>). This is an identity of the discrete equations too: it tests the "
    "algebra from the printed $\\gamma,\\lambda$ form to $B$, not the physics. Three rate laws on route 2, and a run in which $q_s$ too is lower when hot:", g=A["c1_similarity"])
study_laws(show=True)
study_capacity(show=True)
say("With $k$ ten times larger in the hot step the purge ratio is <<a:.2f>> to <<b:.2f>> times $B\\,R(1)$, and under film control <<c:.2f>> to <<d:.2f>> times.",
    a=A["khot_lo"], b=A["khot_hi"], c=A["film_lo"], d=A["film_hi"])
say("**The best bed length.** The book's objective is the useful load per unit of purge, $\\Delta\\bar\\psi\\,v_a/(\\tau_c v_d)=1/(\\xi_aR)$ (p. 351). At $\\lambda_a=0.8$, "
    "$\\tau_c=7.5$ its maximum lies at $\\xi_a=$ <<x:.1f>> for $\\gamma$ = 1, 0.8 and 0.5 (three searches, equal within 1e-3), with heights <<o1:.4f>>, <<o2:.4f>> and <<o3:.4f>>. "
    "The drawn maxima agree that the best length hardly moves: <<d1:.1f>>, <<da:.1f>> and <<db:.1f>> at $\\lambda_a=0.8$, <<d2:.1f>> and <<dc:.1f>> at $\\lambda_a=0.2$. "
    "At a fixed bed length the utilisation $\\tau_c/\\xi_a$ (p. 350) is only the mass balance without a leak, so no temperature can change it.",
    x=A["xi_best"], o1=A["obj_best_1"], o2=A["obj_best_08"], o3=A["obj_best_05"], d1=A["xi_drawn_iso_08"], da=A["xi_drawn_a"],
    db=A["xi_drawn_b"], d2=A["xi_drawn_iso_02"], dc=A["xi_drawn_c"])

# %% [markdown]
# ### R2. The floor, and the drawn curves
#
# **The floor.** Over a repeating cycle, what the feed brings and does not leak must leave with the purge:
# $1-\text{leak}=R\,\overline{\phi}_{purge\ out}$, with leak the mean outlet $\phi$ of the feed step. Purge gas can at most reach equilibrium with a loading $q_0^a$, which at $T_d$ means
# $\phi=1/B$. Hence
#
# $$\frac{v_d}{v_a}\ \ge\ \frac{b(T_d)}{b(T_a)}\,(1-\text{leak}).$$
#
# It needs one $q_s$ at both temperatures, a clean purge, the isotherm at $T_d$, a loading nowhere above $q_0^a$, no part of the bed hotter than $T_d$, and equal step times. It does not need $\xi_a$, $\tau_c$, $k$ or
# the rate law. If $q_s$ falls by a factor $\sigma=q_s(T_d)/q_s(T_a)$, replace $B$ by $B(\sigma-\lambda_a)/(1-\lambda_a)$ (for $\sigma>\lambda_a$; otherwise there is no such floor): the floor is lower.
#
# The book has the ingredients: for the isothermal case "the volume of purge always exceeds the volume of feed"
# (p. 387), and for the countercurrent analogue the purge effluent "has an upper limit" where "operating and equilibrium lines intersect" (p. 388).
# For straight equilibrium lines it also prints the limit, $(y_E/y_F)_{max}=K_{ads}/K_{des}$ at infinite reflux (Eq. 12.24, p. 389, in mole fractions: the inverse of the molar form under Reuse), and for
# adiabatic driers it estimates the purge per unit feed from the slope of an operating line (p. 353). This page carries that ratio over to
# the cyclic bed with a Langmuir isotherm, and adds the leak. The boundary in `J1.11` is the pressure-swing counterpart, by actual volume.

# %%
_cond = ["(0.8, 0.8)", "(0.8, 0.5)", "(0.2, 0.5)"]
say("In the model the floor holds for all three rate laws of the table above: the smallest $R/(B(1-\\text{leak}))$ is <<m:.2f>>. "
    "In the run with $\\sigma=0.9$ it is <<b:.2f>>, so $B$ is no floor there; against the lower floor $B(\\sigma-\\lambda_a)/(1-\\lambda_a)$ the same run gives <<l:.2f>>.",
    m=down(A["c5b_floor"]), b=A["cap_over_B"], l=A["cap_over_low"])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
_col = {1.0: "k", 0.8: "tab:blue", 0.5: "tab:red"}
for ax, lam_ in zip(axes, (0.8, 0.2)):
    iso_ = (lam_, 7.5, 1.0)
    for g_ in ((1.0, 0.8, 0.5) if lam_ == 0.8 else (1.0, 0.5)):
        B_ = M.affinity_ratio(lam_, g_)
        ax.plot(M.SAMPLE[iso_], B_ * MODEL[1.0][iso_], color=_col[g_], label=f"printed model, gamma {g_}")
        for f_, mk in ((7, "o"), (8, "x")):
            x_ = DRAWN.curve[(f_, lam_, 7.5, g_)][0]
            ax.plot(x_[::3], DRAWN.ratio(f_, (lam_, 7.5, g_))[::3], mk, color=_col[g_], ms=3.5, alpha=0.6)
        ax.axhline(B_, color=_col[g_], ls=":", lw=1)
    ax.set(yscale="log", xlabel="bed length xi_a", title=f"lambda_a = {lam_}, tau_c = 7.5")
    ax.legend(fontsize=8)
axes[0].set_ylabel("purge ratio vd/va")
fig.suptitle("Drawn curves (o Fig. 11.7, x Fig. 11.8, digitised), printed model, and floors B (dotted)", fontsize=10)
plt.tight_layout()
plt.show()

print("DIGITISED curves   lowest vd/va over B       mean leak needed     below B beyond xi_a")
print("(lambda_a, gamma)  Fig. 11.7   Fig. 11.8     (Fig. 11.8)          (Fig. 11.8)")
for t_, c_, k_ in zip(TAG, _cond, M.THERMAL):
    B_ = M.affinity_ratio(k_[0], k_[2])
    print(f"{c_:17s}  {DRAWN.lowest(7, k_) / B_:9.3f}   {1 / A[f'c5_factor_{t_}']:9.3f}     {100 * (1 - 1 / A[f'c5_factor_{t_}']):6.0f} %             {A[f'c5_from_{t_}']:.1f}")
say("**All three thermal-swing curves go below the floor in both figures.** With the reading error added in full, the lowest point of each curve is at most "
    "<<w:.2f>> of $B$ (limit CHOSEN: 0.9, a mean leak of 10 %). Such a leak does not fit \"just prevent breakthrough\" (p. 350). Rounding of the printed labels (half a unit in $\\lambda_a$ and $\\gamma$, both labels together) does "
    "not change this for the two $\\gamma=0.5$ curves (at most <<c5:.2f>> of the smallest $B$); it does for $\\gamma=0.8$, whose lowest point is <<c8:.2f>> times the smallest $B$ of its corners. One label alone does not lift that curve: with the reading error added "
    "its lowest points are at most <<c1:.2f>> times the smallest $B$ that one label gives. "
    "The factors in the opening come from Fig. 11.8, because 0.02 is a large part of the lowest readings in Fig. 11.7.",
    w=up(A["c5_worst"]), c5=up(A["c5_corner_05"]), c8=A["c5_corner_08"], c1=up(A["c5_single_08"]))
say("Relative to the book's own isothermal curves the thermal-swing curves fall about as the square of $B$: the median exponent per curve is <<l:.2f>> to <<h:.2f>> at the CHOSEN "
    "abscissae and at least <<e:.2f>> over all digitised points, where the printed model has 1.", l=A["c4_lo"], h=A["c4_hi"], e=down(A["c4_all_lo"]))

# %% [markdown]
# **Can another reading of the printed symbols explain it?** A reading helps only if it changes the fluid concentration in equilibrium with $q_0^a$ at
# $T_d$, the ordinate, the equal times or the leak. For the readings that give a number, the table has the factor by which each lets the swing multiply the
# isothermal purge ratio (it is also that reading's floor).

# %%
_f = lambda v: "impossible" if v <= 0 else f"{v:.3f}"   # noqa: E731
_lines = ["| reading | (0.8, 0.8) | (0.8, 0.5) | (0.2, 0.5) | against it |", "|---|---|---|---|---|",
          "| **drawn: median ratio to the isothermal curve, Fig. 11.7 / 11.8** | " + " | ".join(f"{A['hot7_' + t]:.3f} / {A['hot8_' + t]:.3f}" for t in TAG) + " | |",
          "| **drawn: lowest $v_d/v_a$, Fig. 11.8** | " + " | ".join(f"{DRAWN.lowest(8, k):.3f}" for k in M.THERMAL) + " | |",
          "| as printed, $B$ | " + " | ".join(f"{M.affinity_ratio(k[0], k[2]):.3f}" for k in M.THERMAL) + " | the numbers |"]
_why = ["definition on p. 348, and the numbers", "definition on p. 348; negative $\\lambda_d$ in the third case", "both panels print $\\lambda_a$; the first two cases do not change", "axis label, and the numbers"]
for (n_, fun_), w_ in zip(FACTOR.items(), _why):
    _lines.append(f"| {n_} | " + " | ".join(_f(fun_(k[0], k[2])) for k in M.THERMAL) + f" | {w_} |")
_lines += ["| purge volume counted at $T_a$ | " + " | ".join(f"needs $T_d/T_a$ = {A['c5_factor_' + t]:.2f}" for t in TAG) + " | only to reach the floor; plausibility (basis not printed) |",
           "| $q_s$ falls with temperature | " + " | ".join(f"needs $q_s$ ratio {A['qs_' + t]:.3f}" for t in TAG) + " | only to reach the floor; one $q_s$ is printed (11.3, p. 348) |",
           "| another rate law | floor stays | floor stays | floor stays | the floor needs no rate law |",
           "| gas hold-up counted | floor stays | floor stays | floor stays | the cycle balance is the same, as long as no loading exceeds $q_0^a$ |",
           "| a leak | " + " | ".join(f"needs {100 * (1 - 1 / A['c5_factor_' + t]):.0f} %" for t in TAG) + " | \"just prevent breakthrough\", p. 350 |"]
display(Markdown("\n".join(_lines)))
say("Each of the four readings with a factor misses a drawn median ratio by at least <<m:.1f>> times, and leaves at least one curve of Fig. 11.8 at <<c:.2f>> times its own floor or lower. "
    "Reading $\\gamma=q_0^d/q_0^a$ is the printed definition, since there is one $q_s$. The thermal-swing curves the book draws from Chao's data and the equations it prints do not agree; the cause is not established. "
    "For the curve with $\\gamma=0.8$ little is needed: a capacity <<q:.1f>> % lower when hot removes the finding.",
    q=100 * (1 - A["qs_a"]), m=down(A["rival_miss"], 1), c=up(A["rival_clear"]))

# %% [markdown]
# ### R3. Is the page's model the book's?
#
# The isothermal curves answer this without any swing.

# %%
_rows = ["| $\\lambda_a$ | $\\tau_c$ | Fig. 11.7 over model | Fig. 11.8 over model |", "|---|---|---|---|"]
for i_, k_ in enumerate(M.ISOTHERMAL):
    _rows.append(f"| {k_[0]} | {k_[1]:g} | " + " | ".join(f"{A[f'book{f}_{i_}_lo']:.2f} to {A[f'book{f}_{i_}_hi']:.2f}" for f in (7, 8)) + " |")
display(Markdown("\n".join(_rows)))
_ex = [tuple(k_[:2]) for k_ in M.ISOTHERMAL].index((0.2, 7.5))
say("Drawn (digitised) over computed $v_d/v_a$ at the CHOSEN abscissae, criterion $\\phi=0.01$. The two figures plot one quantity, yet they differ from each other by up to <<g2:.0f>> %, and by <<g:.0f>> % at one more point, "
    "the steep start of the curve for $\\lambda_a=0.2$, $\\gamma=1$. "
    "At the printed conditions of Fig. 11.6 the model ends the feed step with $\\phi=$ <<p:.2f>> at the outlet and a loading of <<q:.2f>> at $x=$ <<x:.2f>>, where the drawn steady curve reads <<d:.2f>>. "
    "So the printed equations do not redraw the isothermal curves either, with one exception: for $\\lambda_a=0.2$, $\\tau_c=7.5$ the curve of Fig. 11.7 is <<e0:.2f>> to <<e1:.2f>> times the computed one, but not that of Fig. 11.8. Cause not established. The comparison above between thermal and isothermal curves uses the book's own curves on both sides, and the floor uses none of them.",
    g=100 * A["gap_7_8"], g2=up(100 * A["gap_7_8_second"], 0), p=A["fig6_model_phi"], q=A["fig6_model_psi"], x=A["fig6_x"], d=A["fig6_psi"], e0=A[f"book7_{_ex}_lo"], e1=A[f"book7_{_ex}_hi"])
say("**The criterion.** None of six values of $\\phi$ from <<c0:g>> to <<c1:g>> repairs this. At $\\phi=0.2$ the drawn curves for $\\lambda_a=0.8$, $\\tau_c=7.5$ are <<a:.2f>> to <<b:.2f>> times the computed one, but at "
    "$\\xi_a=60$, $\\lambda_a=0.2$, $\\tau_c=15$ the drawn purge stays <<l:.1f>> to <<h:.1f>> times the computed one for all six. The floor verdict does not rest on the criterion: at $\\phi=0.2$ the mean leak in the "
    "model is at most <<k:.0f>> % at the four conditions tested ($\\tau_c=7.5$; $\\lambda_a=0.8$ with $\\xi_a$ 15 and 19, $\\lambda_a=0.2$ with $\\xi_a$ 30 and 70), while the lowest points of the three thermal-swing curves need "
    "<<n0:.0f>>, <<n1:.0f>> and <<n2:.0f>> %.",
    c0=min(CRITS), c1=max(CRITS), a=A["crit02_lo"], b=A["crit02_hi"], l=A["crit_lo"], h=A["crit_hi"], k=up(100 * A["leak02_max"], 0),
    **{f"n{i}": 100 * (1 - 1 / A["c5_factor_" + t]) for i, t in enumerate(TAG)})
say("**The savings at the best bed length.** From $\\gamma=1$ the maximum of Fig. 11.8, the useful load per unit of purge, rises <<a:.1f>>, <<b:.0f>> and <<c:.1f>> times (parabola through the digitised points within 15 % of the top; "
    "<<ra:.2f>>, <<rb:.1f>> and <<rc:.2f>> from the highest points themselves), where the printed equations give $1/B$ = <<ia:.2f>>, <<ib:.0f>> and <<ic:.2f>>. Each gain exceeds $B^{-1.5}$, midway between the first power and the square. "
    "The curves are below the floor there too: at its own best length the drawn $v_d/v_a$ is <<oa:.2f>>, <<ob:.2f>> and <<oc:.2f>> times $B$. For the first, half a unit in one of its labels is enough to lift it over the floor.",
    a=A["gain_a"], b=A["gain_b"], c=A["gain_c"], ra=A["gain_raw_a"], rb=A["gain_raw_b"], rc=A["gain_raw_c"],
    ia=A["model_gain_a"], ib=A["model_gain_b"], ic=A["model_gain_c"], oa=A["best_over_B_a"], ob=A["best_over_B_b"], oc=A["best_over_B_c"])

# %% [markdown]
# ### R4. Fast exchange: the purge ratio in closed form, and why a best bed length exists
#
# For $k\to\infty$ (equilibrium; plug flow and the clean purge kept) and a bed just full at the end of the feed step, the loading $\psi_e$ left at the feed end follows from
# $\tau_c/\xi_a=1-\lambda_a\psi_e^2$, and the purge that brings this loading there is
#
# $$R_{eq}=B\,\frac{\left(1-\sqrt{\lambda_a(1-s)}\right)^2}{s\,(1-\lambda_a)},\quad s=\frac{\tau_c}{\xi_a}\ge1-\lambda_a;\qquad R_{eq}=B\ \text{for longer beds.}$$
#
# With $e=\sqrt{1-\lambda_a}$, $1/(\xi_aR_{eq})$ is largest at $\xi_a=\tau_c(1+e)/(2e)$. A short bed needs a steeply rising purge, a long bed cannot go
# below $B$, and between them lies the maximum that the book reads from its curves (p. 351).

# %%
say("In that limit the best lengths are <<a:.2f>> ($\\lambda_a=0.8$) and <<b:.2f>> ($\\lambda_a=0.2$) at $\\tau_c=7.5$. At the finite rate of the book the maximum of $1/(\\xi_aR)$ rises from "
    "<<m1:.4f>> to <<m2:.4f>> to <<m3:.4f>> as $\\tau_c$ falls from 15 to 7.5 to 3.75 ($\\xi_a$ = <<x1:.1f>>, <<x2:.1f>>, <<x3:.1f>>; $\\lambda_a=0.8$, $\\gamma=1$): the book's statement that a rapid cycle is more efficient "
    "(p. 351) holds in its model for these three.",
    a=A["xi_eq_0.8"], b=A["xi_eq_0.2"], m1=A["cycle_obj_15"], m2=A["cycle_obj_7.5"], m3=A["cycle_obj_3.75"], x1=A["cycle_xi_15"], x2=A["cycle_xi_7.5"], x3=A["cycle_xi_3.75"])

# %% [markdown]
# ## Validation

# %%
print("purge ratio on 25, 50, 100 cells (self-convergence order), extrapolated, against route 2:")
study_routes(show=True)
_nit = [q["nit"] for q in FV.values()]
_bal = max(abs(q["balance"]) for q in FV.values())
_scan = checks.find_roots(lambda s: np.log(T.cycle(np.exp(s), 60)["phi_end"] / T.crit), np.log(1.2), np.log(8.0), n_scan=12)
assert len(_scan["roots"]) == 1 and not _scan["failed"]
say("- **Two routes.** The largest gap is <<g:.1e>> (limit 1e-2). The routes share the equations and the criterion; the unknowns, the scheme and the solver differ. Route 2 has order <<o:.3f>> at the condition of "
    "Fig. 11.6 (self-convergence on 60, 120, 240 intervals; window 1.95 to 2.15) and $R=$ <<r:.4f>> there. A scan of $v_d/v_a$ from 1.2 to 8 finds one root.\n"
    "- **The equilibrium limit.** The closed form removes what the feed brings when the book's Eq. 8.15 is integrated over the purge (gap less than 1e-10, here <<q:.0e>>), and a bounded search finds its "
    "maximum at the closed-form length (less than 1e-5, here <<b:.0e>>). With $k$ 16 times larger the finite-rate model lies <<l:.2f>> and <<h:.2f>> times as far above it as with $k$ 4 times larger "
    "($\\xi_a$ 9 and 12): first order in $1/k$ gives 0.25, and the window is 0.15 to 0.35.\n"
    "- **Identity (holds by construction).** The balance $1-\\text{leak}=R\\,\\overline{\\phi}_{purge\\ out}$, net of what enters with the purge, closes to less than 1e-9 in the pymrm solutions (here <<c:.0e>>).",
    g=A["c2_route_gap"], o=A["c3_order"], r=A["R_T"], q=A["c7_gap"], b=A["c9_gap"], l=A["c8_lo"], h=A["c8_hi"], c=_bal)
print(f"newton iterations per solve: {min(_nit)} to {max(_nit)}; cycles of route 2 from an empty bed to a profile that "
      f"returns within 1e-10: {A['cycles_short']} (xi_a 15, lambda_a 0.8, tau_c 7.5) and {A['cycles_long']} (40, 0.8, 7.5)")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
_q = fv(100, 15.0, 7.5, 0.8, 1.0)
_, _c2 = T.root(120)
_xc = (np.arange(100) + 0.5) / 100
axes[0].plot(np.linspace(0, 1, 121), _c2["psi_a"], "k", label="route 2, end of feed")
axes[0].plot(np.linspace(0, 1, 121), _c2["psi_d"], "k--", label="route 2, end of purge")
axes[0].plot(_xc[::4], _q["psi_a"][::4], "o", color="tab:orange", ms=4, label="pymrm, 100 cells, not extrapolated")
axes[0].plot(_xc[::4], _q["psi_d"][::4], "o", color="tab:orange", ms=4)
axes[0].set(xlabel="distance from the feed end / bed length", ylabel="loading psi", title="Repeating cycle, xi_a 15, lambda_a 0.8, gamma 1", xlim=(0, 1), ylim=(0, 1.05))
axes[0].legend(fontsize=8)
_x = np.linspace(8.0, 45.0, 200)
axes[1].plot(_x, [M.purge_equilibrium(x, 7.5, 0.8) for x in _x], "k", label="closed form, k infinite")
axes[1].plot([9, 12], [FAST[x, 16] for x in (9.0, 12.0)], "s", color="tab:green", label="k x 16")
axes[1].plot([9, 12], [FAST[x, 4] for x in (9.0, 12.0)], "^", color="tab:blue", label="k x 4")
axes[1].plot(M.SAMPLE[0.8, 7.5, 1.0], MODEL[1.0][0.8, 7.5, 1.0], color="tab:red", label="k as printed")
axes[1].set(xlabel="bed length xi_a", ylabel="purge ratio vd/va", title="lambda_a 0.8, tau_c 7.5, gamma 1", ylim=(0, 7))
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims
# fail. The tests of the message that could have failed are `c5_worst` and `c6_margin`; `c1_similarity`, `c6b_spread` and
# `c5b_floor` follow from the algebra and the cycle balance and test the derivation and the code.

# %%
CH = "chosen"
SPEC = {
    "c1_similarity": ("bound", dict(max=1e-8, basis="identity", note="R(gam) = B R(1) on 50 x 50 cells; tests the algebra")),
    "c2_route_gap": ("bound", dict(max=1e-2, basis=CH, note="pymrm extrapolated against route 2, 5 points")),
    "c3_order": ("bound", dict(min=1.95, max=2.15, basis="theory", note="self-convergence of route 2 at T")),
    "c4_lo": ("bound", dict(min=1.5, basis=CH, note="DIGITISED; nearer to 2 than to 1, lowest of 6 medians")),
    "c4_all_lo": ("bound", dict(min=1.5, basis=CH, note="DIGITISED; the same over all points")),
    "c5_worst": ("bound", dict(max=0.9, basis=CH, note="DIGITISED; lowest vd/va plus reading error over B, worst of 6; a 10 % leak")),
    "c5_corner_05": ("bound", dict(max=1.0, basis=CH, note="DIGITISED; gamma 0.5 curves against the smallest B of the label corners")),
    "c5_corner_08": ("bound", dict(min=1.0, basis=CH, note="DIGITISED; gamma 0.8 curve: rounding of the labels can lift it over the floor")),
    "c5_single_08": ("bound", dict(max=1.0, basis=CH, note="DIGITISED; gamma 0.8 curve plus reading error over the smallest B with one label moved")),
    "cap_over_B": ("bound", dict(max=1.0, basis="theory", note="q_s 10 % lower when hot: B is no floor")),
    "cap_over_low": ("bound", dict(min=1.0, basis="theory", note="the same run against B(sigma - lambda_a)/(1 - lambda_a)")),
    "c5b_floor": ("bound", dict(min=1.0, basis="theory", note="R/(B(1 - leak)), three rate laws, 18 runs")),
    "c6_margin": ("bound", dict(min=1.0, basis=CH, note="DIGITISED; gain over B^-1.5, smallest of 3")),
    "c6_margin_raw": ("bound", dict(min=1.0, basis=CH, note="DIGITISED; the same from the highest points")),
    "c6b_spread": ("bound", dict(max=1e-3, basis="identity", note="best bed length for gamma 1, 0.8, 0.5")),
    "c7_gap": ("bound", dict(max=1e-10, basis="tolerance", note="closed form against the integral of Eq. 8.15")),
    "c9_gap": ("bound", dict(max=1e-5, basis="tolerance", note="closed-form optimum against a bounded search")),
    "c8_lo": ("bound", dict(min=0.15, max=0.35, basis="theory", note="first order in 1/k: 0.25")),
    "c8_hi": ("bound", dict(min=0.15, max=0.35, basis="theory", note="first order in 1/k: 0.25")),
    "c14_rise": ("bound", dict(min=1.0, basis=CH, note="maximum of 1/(xi R), next shorter cycle over longer")),
    "rival_miss": ("bound", dict(min=1.5, basis=CH, note="DIGITISED; worst miss of the best of four readings")),
    "rival_clear": ("bound", dict(max=0.9, basis=CH, note="DIGITISED; lowest vd/va of Fig. 11.8 over the reading's own floor")),
}
_rtol = {**{k: 1e-3 for k in A if k.startswith(("book", "fig6_model", "khot", "film", "product", "crit", "leak02", "obj_best", "cycle_obj"))},
         **{k: 2e-3 for k in A if k.startswith(("xi_best", "cycle_xi"))}, "R_T": 1e-4, "cycles_short": 0.03, "cycles_long": 0.03}
_skip = {"c5_factor_lo", "obj_best_1", "fig6_x", "fig6_psi"}       # the first two repeat a claim, the others are rows of the CSV
for name_, v_ in A.items():
    if name_ in SPEC:
        kind_, opt_ = SPEC[name_]
        getattr(claims, kind_)(name_, v_, **opt_)
    elif name_ not in _skip:
        claims.value(name_, v_, rtol=_rtol.get(name_, 1e-6))
claims.bound("balance_identity", _bal, max=1e-9, basis="identity", structural=True, note="holds in the discrete equations for any inputs")
for text_, name_ in (("1.3", "c5_factor_a"), ("2.8", "c5_factor_b"), ("1.9", "c5_factor_c")):     # the numbers of the opening
    claims.says(text_, name_)

_T1 = [(15.0, 7.5, 0.8, 1.0)]
ROWS = [
    ("k twice as large in the hot step (pymrm)", lambda: study_similarity(kd=2.0)),
    ("purge with phi = 0.001 in the hot runs only (pymrm)", lambda: study_similarity(phi_purge=1e-3)),
    ("pymrm on 100 cells without extrapolation", lambda: study_routes(_T1, extrapolate=False)),
    ("purge with phi = 0.005 in the pymrm route only", lambda: study_routes(_T1, phi_purge=5e-3)),
    ("route 2 with backward Euler and upwind", lambda: study_order(theta=1.0)),
    ("k 5 % larger in route 2", lambda: study_order(kf=1.05)),
    ("floor computed with gamma instead of B", lambda: study_laws(floor=lambda l, g: g)),
    ("k 5 instead of 10 times larger when hot", lambda: study_laws(k_hot=5.0)),
    ("film coefficient twice as large when hot", lambda: study_laws(film_k_hot=2.0)),
    ("q_s not lowered in the run with a lower q_s", lambda: study_capacity(qs=1.0)),
    ("lower floor computed without the ratio of q_s", lambda: study_capacity(sigma=1.0)),
    ("best bed length with k ten times larger when hot", lambda: study_best(k_hot=10.0)),
    ("objective without its division by tau_c", lambda: study_cycle(divide=False)),
    ("best bed lengths with k 1.2 times larger", lambda: study_cycle(kf=1.2)),
    ("Eq. 8.15 read with q0/c0 instead of b qs", lambda: study_limit(basis="q0/c0")),
    ("e = 1 - lambda instead of its square root", lambda: study_limit(e=lambda l: 1 - l)),
    ("wave slope (1 - lambda psi) not squared", lambda: study_limit(slope_power=1)),
    ("floor test on the isothermal curves", lambda: study_drawn(floor_test=M.ISOTHERMAL)),
    ("gain set to the model's 1/B", lambda: study_drawn(gain=lambda k: 1 / M.affinity_ratio(k[0], k[2]))),
    ("drawn hot curve replaced by B times the isothermal one", lambda: study_drawn(ordinate=lambda iso, k: M.affinity_ratio(k[0], k[2]) * iso)),
    ("labels gamma 0.8, 0.5 read as 0.6, 0.3", lambda: study_drawn(dgam=-0.2)),
    ("ordinate of Fig. 11.8 four times too low", lambda: study_drawn(scale8=0.25)),
    ("ordinate of Fig. 11.8 twice too high", lambda: study_drawn(scale8=2.0)),
    ("parabola through the points within 40 %", lambda: study_drawn(window=0.4)),
    ("a reading with the factor B^2", lambda: study_drawn(rivals={**FACTOR, "B^2": lambda l, g: M.affinity_ratio(l, g) ** 2})),
    ("k 1.4 times larger in both steps", lambda: study_book(kf=1.4)),
    ("k 1.4 times larger in the runs with other criteria", lambda: study_criterion(kf=1.4)),
    ("sensitivity: criteria 0.005 to 0.1, highest 0.1", lambda: study_criterion((0.1, 0.05, 0.02, 0.01, 0.005), 0.1)),
    ("the 200 degC curve of the drier read as the 100 degC one", lambda: study_drier(200)),
    ("purge with phi = 0.003 and 0.006 instead of 0.002 and 0.005", lambda: study_product_purge((0.003, 0.006))),
    ("cycles stopped when the profile returns within 1e-6", lambda: study_cycles(tol=1e-6)),
]
claims.define_rows([r for r, _ in ROWS])
_t = time.time()
BREAK = {}
for row_, run_ in ROWS:
    q_ = run_()
    BREAK[row_] = [(n, q_[n]) for n in q_ if n in claims.metrics and claims.breaks(row_, n, float(q_[n]))]
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<60} failed  examples (claim: value with the defect)")
for row_, hit_ in BREAK.items():
    hit_ = sorted(hit_, key=lambda h: h[0] not in SPEC)
    print(f"{row_:<60} {len(hit_):6d}  " + "; ".join(f"{n}: {v:.3g}" for n, v in hit_[:4]))
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What pymrm adds
#
# The similarity and the floor are pencil and paper, not pymrm. pymrm supplies the transport operators along the bed and along $\tau$, `newton` with bounds and
# an exact Jacobian, and the checks. What this adds to the book is one solve that returns the repeating cycle and the purge ratio together.

# %%
say("No cycling is needed. Route 2, started from an empty bed, needs <<s>> cycles at $\\xi_a=15$ and <<l>> at $\\xi_a=40$ ($\\lambda_a=0.8$, $\\tau_c=7.5$) until the profile returns within 1e-10; "
    "a looser tolerance needs far fewer (the book counts about six for Fig. 11.6, p. 350, at $v_d/v_a=2$). "
    "These are counts of cycles, not computing times.", s=A["cycles_short"], l=A["cycles_long"])

# %% [markdown]
# ## Reuse
#
# - **Scale the purge with the affinity, inside the model** (clean purge, the whole bed at $T_d$ during the purge, heat not counted). Take $b(T)$ from your own isotherm. If it has the form $q^*=f(b(T)\,c)$ with one capacity and the rate is a linear driving force with
#   one $k$, the purge ratio at $T_d$ is $b(T_d)/b(T_a)$ times the isothermal one at equal bed, feed and step times. Do not read it from the $\gamma<1$ curves of Figs. 11.7 and 11.8.
#   Here $b$ is per unit concentration. For $b_p$ per unit partial pressure, $b(T_d)/b(T_a) = [b_p(T_d)/b_p(T_a)]\,T_d/T_a$; the purge ratio in moles at
#   equal pressure then scales with $b_p(T_d)/b_p(T_a)$ alone.
# - **A quick lower bound, for one $q_s$ and a clean purge:** purge volume at least feed volume times $b(T_d)/b(T_a)$ times the fraction removed, each volume at the temperature of its own step. In moles, at equal pressure, multiply by $T_a/T_d$ as well.
#   For any other isotherm use $c_0/c^*$ in place of $b(T_d)/b(T_a)$, with $c^*$ the concentration in equilibrium at $T_d$ with the loading $q_0^a$.

# %%
say("- **Where the scaling stops:** a $q_s$ or $k$ that changes with temperature, film control and gas hold-up (R1), and heat, which the model leaves out. The purge must also heat the bed: at atmospheric pressure the cycle is "
    "\"commonly thermally limited\" and the smallest purge \"may then be determined by the heat balance\" (p. 357). In Fig. 11.12b (p. 355, adiabatic equilibrium theory, heat balance included) the purge for water on 4A sieve at 1 atm falls <<l:.0f>> to <<h:.0f>> times "
    "from 100 to 300 °C (this page's eye reading at 10, 40 and 75 % relative humidity, error about 5 %), while the scaling alone would give <<s:.0f>> times in moles for a heat of adsorption of 50 kJ/mol (an example value, not from the book). "
    "For complete regeneration of an adiabatic bed the book also prints an end to the gain: the purge volume falls with the purge temperature up to the reversal temperature $T_R$ and not beyond it "
    "(p. 306; 122 °C for water on silica gel, 320 °C for water on 5A sieve, Table 11.3, p. 346). Desorption can also be the larger demand, commonly at elevated pressure: in a 4A pilot drier it took three to four times the purge "
    "needed for heat transfer (p. 357). The purge must meet both demands. The bound stays for another rate law; for a $q_s$ that is lower at $T_d$ it is the lower one of R2.",
    l=A["drier_lo"], h=A["drier_hi"], s=np.exp(50e3 / 8.314 * (1 / 373.15 - 1 / 573.15)))
say("- **Purge taken from the product** (\"common practice\", p. 343) changes the scaling little at the condition of Fig. 11.6: with $\\phi=0.002$ in the purge, $R(\\gamma)/(B\\,R(1))$ is "
    "<<a:.3f>> ($\\gamma=0.8$) and <<b:.3f>> (0.5); with $\\phi=0.005$, <<c:.3f>> and <<d:.3f>>.",
    a=A["product_lo_0.8"], b=A["product_lo_0.5"], c=A["product_hi_0.8"], d=A["product_hi_0.5"])

# %% [markdown]
# - **The book's own warning** (p. 351): "because of the simplifications introduced into the theoretical model, such conclusions cannot be expected to be quantitatively accurate".
# - **In code:** `Bed(xi, tauc, lam, gam).R()` gives the purge ratio by route 2; `PeriodicCycle(n, n, xi, tauc, lam, gam).solve()` by pymrm on one grid (extrapolate as above).
#   For short beds, where the purge ratio rises steeply, use `Bed`: there the extrapolated pymrm value can be several per cent high, and coarse grids can give no solution.
#   From your own $B$: $\gamma=B/(1-\lambda_a+\lambda_aB)$.
# - **Related pages:** `J1.11` (pressure swing), `J1.9` (Langmuir fronts), `J1.5` (one breakthrough with a linear driving force), `J1.1` (the isotherm), `I1.7` (another cyclic steady state found by Newton).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
