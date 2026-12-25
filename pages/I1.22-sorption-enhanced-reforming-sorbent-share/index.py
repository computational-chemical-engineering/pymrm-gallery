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
# title: "Ding and Alpay (2000): more catalyst, not more sorbent, for more hydrogen per CO2 held"
# description: "Steam reforming of methane over a catalyst mixed with a solid that takes up CO2: which part of the CO2 held stands for extra methane converted, and why catalyst raises that part while more sorbent only stretches the cycle."
# categories: [sec:I, struct:S4, struct:S7, struct:S10, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # Ding and Alpay (2000): more catalyst, not more sorbent, for more hydrogen per CO2 held
#
# **Catalog ID:** `I1.22` · **Structures:** `S4`, `S7`, `S10` · **Tier:** T1
#
# Ding and Alpay packed a small tube with a reforming catalyst and a *sorbent*, a solid (here a hydrotalcite) that takes up
# CO2. While the sorbent fills, more methane is converted than without it. The paper reports that gain as an enhancement of the
# conversion. This page rebuilds their model of the bed and keeps the account in moles: of all the CO2 that the sorbent holds, which
# part stands for extra methane, and what changes that part?

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.22-sorption-enhanced-reforming-sorbent-share"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_grad, construct_div, NumJac, newton and
# checks.find_roots; here checks.check_jacobian and checks.observed_orders.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Steam reforming makes hydrogen from methane, CH4 + 2 H2O = CO2 + 4 H2, but at 450 °C the equilibrium stops it at a conversion
# below one third. Taking CO2 out of the gas pulls the reaction further. The sorbent fills up, however, and must then be cleaned
# (regenerated), and that costs time, steam and pressure swings. So the useful figure for a process is the extra methane converted per
# CO2 held.
#
# The sorbent also takes up the CO2 that the reformer would have made without it. That part gives no extra hydrogen. It is not
# useless: it leaves the hydrogen purer. But it fills the bed.
#
# What the paper says about this. It measures and calculates the enhancement $E(t)$ of the conversion (Eq. 4). It concludes that a high
# space time (catalyst mass per methane fed) helps "overcoming kinetic limitation to reaction" (p. 3938), and that, to reach the same yield at a lower temperature than a
# reactor without sorbent, catalyst and sorbent must be selected "such that the kinetics of reaction and the capacity of the adsorbent are in accord" (p. 3936). It refers to Sheikh, Kershenbaum and
# Alpay (1998), Chem. Eng. Sci. 53, 2933-2939, for "analytical criteria for favourable catalyst and adsorbent combinations"; that paper was not read for this page. We
# searched the whole text of the paper for moles of CO2 held or of extra methane per filling and for a variation of the amount of sorbent, and found
# neither.

# %% [markdown]
# ## The published model
#
# **Reactions (Eqs. 1 to 3, p. 3930).** (I) CH4 + H2O = CO + 3 H2, (II) CH4 + 2 H2O = CO2 + 4 H2, (III) CO + H2O = CO2 + H2, with the rate law of
# Xu and Froment (1989), Eqs. 6a to 6d (p. 3932).
#
# **Gas and solid (Eqs. 5, 12, 13).** For species $i$ with concentration $C_i = y_i c$, total flux $N$ and load $q$ of the sorbent:
#
# $$\varepsilon_t\frac{\partial C_i}{\partial t} + \frac{\partial}{\partial z}\left(N y_i - D_z c\frac{\partial y_i}{\partial z}\right)
#  = \rho_{cat}\sum_j\nu_{ij}R_j - \rho_{ad}\frac{\partial q}{\partial t}\,[CO_2],\qquad
#  \frac{\partial q}{\partial t} = k(q^* - q),\quad q^* = \frac{m b p_{CO_2}}{1 + b p_{CO_2}}.$$
#
# **Heat (Eq. 8).** With $\rho_b$ all solids, wall coefficient $U_0$ and tube diameter $D_r$:
#
# $$(\rho_b C_{ps} + \varepsilon_t c C_{pg})\frac{\partial T}{\partial t} + C_{pg}N\frac{\partial T}{\partial z}
#  = \frac{\partial}{\partial z}\left(K_z\frac{\partial T}{\partial z}\right) - \rho_{ad}H_{ad}\frac{\partial q}{\partial t}
#  - \rho_{cat}\sum_j R_j\Delta H_j + \frac{4U_0}{D_r}(T_w - T).$$
#
# **Pressure (Eqs. 7, 14b, 14c)** is a fixed Ergun profile, so $c = P/(RT)$ is known and the total flux $N$ follows from $\sum y_i = 1$.
# The bed starts clean, at one temperature, with steam and hydrogen in the feed's H2O : CH4 ratio (Table 1, note a). At $z=0$ the feed enters with its flux (Eqs. 15a, 15b);
# at the outlet all gradients are zero (Eqs. 15d, 15e).
#
# **Read differently from the print, each with its reason.** Eq. 8 prints a plus sign before the reaction term; with the heats of Eqs. 1 to 3 (endothermic
# positive) that would heat the bed, and Fig. 5 shows it cooled, so the term is taken as heat released. Page 3932 prints
# $r_{H_2} = 3(R_I+R_{III})+(R_{II}+R_{III})$; Eqs. 1 to 3 give $3R_I+4R_{II}+R_{III}$, used here. The paper's rate constants $k_2$ and $k_3$ are $k_3$ and $k_2$ of Xu and Froment, who
# number the shift second.
#
# **The account (this page).** With $F$ the methane feed, $X$ and $X_0$ the conversion with and without uptake:
#
# $$\text{extra} = F\int_0^t (X - X_0)\,dt,\qquad \text{held} = \rho_{ad}\int q\,dV,\qquad \text{share} = \frac{\text{extra}}{\text{held}} .$$
#
# By the two carbon balances, held = extra + (CO and CO2 that the bed without uptake lets out and the other does not), up to the small difference of carbon in the pore gas.
#
# | symbol | meaning | code |
# |---|---|---|
# | $y_i$, $T$, $q$, $N$ | unknowns per cell | last axis of `Beds` |
# | $R_j$ | rates, Eqs. 6a to 6d | `Kinetics.rates` |
# | $U_0$ | wall coefficient, Eqs. 10 and 11 | `wall_coefficient` |
# | extra, held, share | the account | `account` |
# | limit of the share | infinitely fast reaction and uptake | `share_limit` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Table 2, p. 3933):** tube 12.7 mm by 0.22 m; catalyst 139.0 and sorbent 609.3 kg per m³ of bed; voidages 0.47 (bed) and 0.64 (total); $C_{pg}$ 42 J/(mol K),
# $C_{ps}$ 850 J/(kg K); isotherm $b = 2.36\times10^{-4}$ 1/Pa, $m = 0.65$ mol/kg, $H_{ad} = -17$ kJ/mol; particles of 0.357 mm. Base feed (caption of Fig. 2): 450 °C, 445.7 kPa,
# 6 steam per methane, 250 ml/min methane.
#
# **Two inputs that the paper leaves open, and that matter:**
#
# - *Catalyst.* Table 2 gives 3.87 g in the tube, the text 7.2 g (p. 3931), and the space times of the paper use the 7.2 g. Xu and Froment add that their rate coefficients "have to be
#   multiplied by a factor of 2.246" for fresh catalyst (their p. 94). The activity, a factor on all rates over the 3.87 g, is therefore 1 or up to (7.2/3.87) x 2.246 = 4.17 from printed numbers.
# - *Heat from the wall.* Eqs. 10 and 11 give about 102 W/(m² K) at this flow. The paper does not print the value that it used, and its own temperature curves ask for about 10 (section "The published curves").
#
# **CHOSEN by the page, because the paper prints no value:** the uptake constant $k$ = 0.2 1/s (its companion paper gives 0.1 for particles of 0.5 mm; scaled with the inverse square of the
# diameter), varied from 0.1 to 1; $D_z = 10^{-4}$ m²/s; wall, feed and start temperature equal to the printed temperature; equal heat capacity of the beds with and without uptake; reaction heats at 298 K as printed, although at 700 K they are 224, 187 and
# -37.5 kJ/mol; the equilibrium constants, from the correlations of page `C2.1`; ml(STP) at 0 °C and 1 atm; 700 K in the radiation terms of the bed conductivity; the isotherm of 673 K at 723 K; end times of 600 s, or 1200 s when beds with twice the sorbent
# are compared. The effect of the main ones is printed below. "Twice the catalyst" means twice the rates at the same heat capacity.
#
# **Assumptions of the paper:** no radial gradients, no resistance inside the catalyst, only CO2 is taken up.

# %%
KIN = M.Kinetics(load_data("xu-froment-1989-parameters.csv", page="C2.1-xu-froment-smr"))
BASE = M.Case()
RE, U_FLOW, U_STATIC, U_PRINTED = M.wall_coefficient(BASE.G)
CAT_TABLE = 1e3 * M.RHO_CAT * M.VOLUME
ACT = round(7.2 / CAT_TABLE * 2.246, 2)
print(f"catalyst from Table 2 {CAT_TABLE:.2f} g, sorbent {1e3 * M.RHO_SORB * M.VOLUME:.1f} g (text: 7.2 g and 14.8 g)")
print(f"activity from the printed numbers: 1 or {ACT}")
print(f"wall coefficient: Re_p {RE:.2f}; Eq. 10 {U_FLOW:.1f} + Eq. 11 {U_STATIC:.1f} = {U_PRINTED:.1f} W/(m2 K)")
print("equilibrium conversion of the base feed without uptake: "
      f"{100 * M.equilibrium(BASE.T, BASE.ratio, BASE.P)[0]:.1f} %")

# %% [markdown]
# ## The data
#
# The paper has no table of results. Figs. 2 to 9 were digitised (tier 4, DIGITISED). Figs. 2 and 3 hold the one run for which the CO2 curve is shown; the lines of Figs. 4 and 5 are
# the authors' **calculated** curves. The points of Figs. 6 to 9 (enhancement only, no CO2 curve) enter the check table and no statement of the page.
#
# The rate constants are read from page `C2.1`. That page finds for these rows: they belong to the partly deactivated reference catalyst; the factor 2.246 for fresh catalyst is a
# transcription that no data there test; and the equilibrium constants are not in Xu and Froment. All three matter here: the first two are the reason for the two activities, the third is listed under CHOSEN.
#
# The paper judges its own model as good: it speaks of "excellent agreement" between experiments and simulations on Fig. 2 (p. 3934). This page does not repeat that comparison.

# %%
FILES = ["ding-2000b-fig2.csv", "ding-2000b-fig3.csv", "ding-2000b-fig4.csv", "ding-2000b-fig5-lines.csv",
         "ding-2000b-figs6-9.csv", "check_values.csv"]
D2, D3, D4, D5, D69, CV = (load_data(f, page=PAGE) for f in FILES)
for f in FILES:
    print(cite_data(load_meta(f, page=PAGE)))
RUN = M.MeasuredRun(D2, D3)

# %% [markdown]
# ## PyMRM implementation
#
# `model.Beds` puts a *batch* of beds in one Newton system. The fields have the shape `(n_z, n_bed, 8)`: spatial axis first, then the beds, then the unknowns
# $y_1..y_5$, $T$, $q$, $N$. The beds do not touch each other, so the Jacobian stays block-sparse and a comparison of many beds costs one march in time.
#
# - `construct_convflux_upwind` gives the first-order upwind face values of $y$ and $T$; they are multiplied by the total flux $N$ at the faces, which is an unknown. Inlet: face value = feed.
#   Outlet: `{"outflow": True}`.
# - `construct_grad` and `construct_div` give dispersion and conduction, with zero gradients at both ends.
# - `NumJac((n_z, n_bed, 8))` differentiates what stays inside a cell: rates, uptake, wall heat and accumulation, 8 by 8 per cell. Transport enters with exact derivatives.
# - All operators are built once. The mole fractions, the temperature in units of 100 K and the flux over the feed flux are of order one.
#
# Time marching is the page's own SDIRK2 loop: both stages are implicit, so the algebraic equation for $N$ holds at each stage. The grid is stretched, with narrow cells at the inlet where the bed is coldest. Values are extrapolated from 30 and 60 cells
# (Richardson, first order) unless stated.
#
# **Check table first.** All rows of an independent table (plain NumPy and SciPy, other code) must be met before the first result.

# %%
_b = M.Beds([BASE, M.Case(U0=10.0, activity=ACT)], KIN, 10)
_s = _b.run(20.0)["x"]
JAC = check_jacobian(lambda u: _b.residual(u, 0.98 * _b.stored(_s), 0.5), 1.01 * _s, rtol=1e-2)["max_rel_error"]
assert JAC < 1e-2
print(f"check_jacobian: largest relative mismatch below 1e-2 (here {JAC:.1e})")
CHECK = list(M.CHECK_CASES.values())
C30, C60 = M.run_accounts(CHECK, KIN, 30), M.run_accounts(CHECK, KIN, 60)
FAST60 = M.run_accounts([M.FAST], KIN, 60)[0]
_dev = assert_check_values(M.check_rows(KIN, C30, C60, FAST60, RUN, D69), page=PAGE)
COND = dict(zip(M.CHECK_CASES, M.extrapolated(C30, C60)))

# %% [markdown]
# ## Results

# %%
# Four input sets (two wall coefficients, two activities), three uptake constants, and in each the bed as it is, with twice
# the sorbent (and its heat capacity, in both beds) and with twice the catalyst (twice the rates).
SETS = {(u, a): M.Case(U0=None if u > 100 else u, activity=a) for u in (round(U_PRINTED), 10) for a in (1.0, ACT)}
KS = (0.1, 0.2, 1.0)
GRID = {}
for s, c in SETS.items():
    for k in (0.05, *KS):
        GRID[s, k, "base"] = replace(c, k=k)
        GRID[s, k, "sorbent"] = replace(c, k=k).more(sorbent=2)
        if k in KS:
            GRID[s, k, "catalyst"] = replace(c, k=k).more(catalyst=2)
_c, _f = (M.run_accounts(list(GRID.values()), KIN, n, 1200.0) for n in (30, 60))
RES = dict(zip(GRID, M.extrapolated(_c, _f)))
KEYS = [(s, k) for s in SETS for k in KS]


def change(s, k, what, key="share"):
    """Relative change of ``key`` when the sorbent or the catalyst is doubled."""
    return RES[s, k, what][key] / RES[s, k, "base"][key] - 1


SHARE = {sk: RES[(*sk, "base")]["share"] for sk in KEYS}
SHARE5 = {sk: RES[(*sk, "base")]["share5"] for sk in KEYS}
D_SORB, D_CAT = ({sk: change(*sk, w) for sk in KEYS} for w in ("sorbent", "catalyst"))
EXTRA_RATIO = {sk: 1 + change(*sk, "sorbent", "extra") for sk in KEYS}
H2_RATIO = {sk: EXTRA_RATIO[sk] * RES[(*sk, "sorbent")]["H2_per_extra"] / RES[(*sk, "base")]["H2_per_extra"] for sk in KEYS}
LIMIT = M.share_limit(BASE.T, BASE.ratio, BASE.P)
assert min(RES[q]["loaded"] for q in RES) > 0.999          # every bed is full at the end
assert 0.13 <= min(SHARE.values()) and max(SHARE.values()) <= 0.34 and min(D_CAT.values()) >= 0.13
assert max(map(abs, D_SORB.values())) <= 0.04 and all(1.95 < v < 2.07 for v in H2_RATIO.values())

# %% [markdown]
# ### The message

# %%
say("**In sorption-enhanced reforming a solid takes up CO2 so that more methane turns into hydrogen, but it also takes up the CO2 that the reformer would have made without it. In a model of the bed of "
    "Ding and Alpay (2000) at 450 °C with six steam per methane, filled once from clean sorbent, only <<a:d>> to <<b:d>> % of the CO2 taken up stands for extra methane; the range covers catalyst mass "
    "and activity, wall heat transfer and uptake rate, which the paper does not settle. Twice the sorbent gives about twice the extra hydrogen and leaves this share the same within 4 %, while twice the catalyst raises it by "
    "<<c:d>> % or more. With an infinitely fast catalyst at constant temperature the share stops at <<d:.0f>> %, because the last methane converts only at CO2 pressures where the sorbent holds little.**",
    a=int(np.floor(100 * min(SHARE.values()))), b=int(np.ceil(100 * max(SHARE.values()))), c=int(np.floor(100 * min(D_CAT.values()))), d=100 * LIMIT)
say("The range does not span the choice of the rate law and of the equilibrium constants. In practice: **per CO2 that must be regenerated, catalyst counts and sorbent does not**, for beds in which uptake is fast against the filling "
    "time; more sorbent lengthens the cycle. One extra methane costs <<lo:.1f>> to <<hi:.1f>> CO2 to regenerate. The CO2 caught from the base conversion still purifies the hydrogen.",
    lo=1 / max(SHARE.values()), hi=1 / min(SHARE.values()))
_e = [100 * abs(RES[(*sk, "base")]["rule5"] / RES[(*sk, "base")]["share5"] - 1) for sk in KEYS]
say("**A rule for reading enhancement curves.** While no CO or CO2 leaves the bed, the share is $E/(1+E)$, with $E$ the ratio of the two conversions, each integrated from the start to the same time, minus 1 (not the paper's $E(t)$ at one moment). This is carbon "
    "bookkeeping for clean sorbent at the start, little carbon in the pore gas and one clock for both beds. At the time when 5 % of the steady CO2 flow slips through, it is <<a:.1f>> to <<b:.1f>> % (relative) below the calculated share in the twelve runs below.",
    a=min(_e), b=max(_e))

# %% [markdown]
# ### The base run in the bed

# %%
_two = dict(zip((f"{U_PRINTED:.0f} W/(m² K), activity 1", f"10 W/(m² K), activity {ACT}"),
                M.run_accounts([BASE, replace(BASE, U0=10.0, activity=ACT)], KIN, 60, keep=True)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
for x, (n, r) in zip(ax, _two.items()):
    t, a, b = r["t"], r["a"], r["b"]
    x.plot(t, a["X"], "C0", label="conversion with uptake")
    x.plot(t, b["X"], "C1", label="conversion without uptake")
    x.fill_between(t, b["X"], a["X"], color="C0", alpha=0.2, label="extra methane")
    x.plot(t, a["out"][:, 4], "C2--", label="CO2 leaving, with uptake")
    x.plot(t, b["out"][:, 4], "C3:", label="CO2 leaving, without uptake")
    x.fill_between(t, a["out"][:, 4], np.minimum(b["out"][:, 4], b["X"]), where=b["out"][:, 4] > a["out"][:, 4], color="C2", alpha=0.15, label="CO2 made anyway, held")
    x.axvline(r["t5"], color="0.5", lw=0.8)
    x.set(xlabel="time, s", xlim=(0, 300), ylim=(0, 0.8), title=f"wall {n}")
ax[0].set_ylabel("mol per mol of methane fed")
ax[1].legend(fontsize=8)
fig.suptitle("Base feed, 60 cells: the share is the blue area over blue plus green (blue counts negative after the curves cross)", fontsize=10)
fig.tight_layout()
plt.show()
_p, _l = (COND["printed"], RES[(10, ACT), 0.2, "base"])
say("With the printed constants (left) the bed holds <<h:.2f>> mmol CO2 and converts <<e:.2f>> mmol extra methane; with $U_0$ = 10 W/(m² K) and activity <<a:.2f>> (right) <<h2:.2f>> and <<e2:.2f>> mmol. Each extra methane brings <<r:.1f>> hydrogen, "
    "four by reaction (II) and a little more because the shift moves too. The grey line marks 5 % slip: the outlet carries 5 % of its final CO2 flow.",
    h=_p["held"], e=_p["extra"], a=ACT, h2=_l["held"], e2=_l["extra"], r=_p["H2_per_extra"])

# %% [markdown]
# ### More sorbent, more catalyst
#
# **Why the amount of sorbent hardly matters.** When uptake is fast and the pores hold little gas, everything the bed stores (CO2 on the solid, heat in the solid) is proportional to the
# sorbent mass, up to the small part of the catalyst. Twice the sorbent then runs through the same history at half the speed: twice the time, twice the extra methane, twice the CO2 held, the same share.
# That is an argument to check by hand; what the page calculates is how well it holds here.

# %%
print("share of the CO2 held that stands for extra methane; base feed, filled to the end")
print("  U0, activity     k, 1/s   share   sorbent x 2  catalyst x 2 |  stopped at 5 % slip: share, load reached, sorbent x 2, catalyst x 2 | E/(1+E) at 5 % slip")
for (u, a), k in KEYS:
    r = RES[(u, a), k, "base"]
    print(f"  {u:4d}, {a:4.2f}      {k:5.2f}   {r['share']:.3f}   {100 * D_SORB[(u, a), k]:+8.1f} %  {100 * D_CAT[(u, a), k]:+8.1f} %   |  "
          f"{r['share5']:.3f}  {100 * r['load5']:3.0f} %  {100 * change((u, a), k, 'sorbent', 'share5'):+6.1f} %  {100 * change((u, a), k, 'catalyst', 'share5'):+6.1f} %"
          f"              | {r['rule5']:.3f}")
SLOW = [replace(BASE, k=0.01), replace(BASE, k=0.01).more(sorbent=2)]
R_SLOW = M.run_accounts(SLOW, KIN, 30, 3000.0)
SLOW_CHANGE = R_SLOW[1]["share"] / R_SLOW[0]["share"] - 1
_s5, _c5 = ([change(*sk, w, "share5") for sk in KEYS] for w in ("sorbent", "catalyst"))
say("Shares run from <<a:.3f>> to <<b:.3f>>. Twice the sorbent changes them by <<c:.1f>> to <<d:+.1f>> %, twice the catalyst by <<e:+.1f>> to <<f:+.1f>> %; the extra hydrogen doubles (factor <<g:.2f>> to <<h:.2f>>) with the sorbent.",
    a=min(SHARE.values()), b=max(SHARE.values()), c=100 * min(D_SORB.values()), d=100 * max(D_SORB.values()), e=100 * min(D_CAT.values()), f=100 * max(D_CAT.values()),
    g=min(H2_RATIO.values()), h=max(H2_RATIO.values()))
say("**A second end point.** A real cycle stops when CO2 starts to slip. Stopped at 5 % slip the share is higher, <<a:.2f>> to <<b:.2f>>, with <<c:.0f>> to <<d:.0f>> % of the final load reached. The ranking stays: twice the sorbent changes this share by <<e:.1f>> to <<f:+.1f>> %, twice "
    "the catalyst by <<g:+.1f>> to <<h:+.1f>> %.",
    a=min(SHARE5.values()), b=max(SHARE5.values()), c=100 * min(RES[(*sk, 'base')]['load5'] for sk in KEYS), d=100 * max(RES[(*sk, 'base')]['load5'] for sk in KEYS),
    e=100 * min(_s5), f=100 * max(_s5), g=100 * min(_c5), h=100 * max(_c5))
_s05 = [change(s, 0.05, "sorbent") for s in SETS]
say("**Where the argument fails.** It needs fast uptake. At $k$ = 0.05 1/s twice the sorbent changes the share by up to <<a:+.1f>> %; at $k$ = 0.01 1/s (the value of the companion paper for the original pellets) by <<b:+.1f>> % with the printed constants (<<c:.3f>> to <<d:.3f>>, 30 cells).",
    a=100 * max(_s05), b=100 * SLOW_CHANGE, c=R_SLOW[0]["share"], d=R_SLOW[1]["share"])
_q = {s: [COND[n]["share"] for n in COND if n.startswith(s) and "act" not in n] for s in ("printed", "lines")}
say("**The paper's other feeds.** Over seven of its conditions (2 to 6 steam per methane, 308 to 721.5 kPa, space time 5.37 to 17.89 g h/mol) the share runs from <<a:.2f>> to <<b:.2f>> with the printed constants and from <<c:.2f>> to <<d:.2f>> with "
    "$U_0$ = 10 W/(m² K) and activity 4 ($k$ = 0.2 1/s). It rises with pressure and space time and falls with steam (at the levels computed), as the paper states for the enhancement (p. 3929).",
    a=min(_q["printed"]), b=max(_q["printed"]), c=min(_q["lines"]), d=max(_q["lines"]))
_far = [(n, w) for n in M.CONDITIONS if n not in ("", "s3") for w in ("base", "sorbent", "catalyst")]
_mult = {"base": {}, "sorbent": dict(sorbent=2), "catalyst": dict(catalyst=2)}
_r = dict(zip(_far, M.run_accounts([M.Case(activity=ACT, **M.CONDITIONS[n]).more(**_mult[w]) for n, w in _far], KIN, 30, 1800.0)))
FAR = {w: [_r[n, w]["share"] / _r[n, "base"]["share"] - 1 for n, v in _far if v == w] for w in ("sorbent", "catalyst")}
assert min(q["loaded"] for q in _r.values()) > 0.999 and max(map(abs, FAR["sorbent"])) < 0.04
say("In the input set where a second portion of catalyst helps least (printed wall coefficient, activity <<a:.2f>>), at the lowest steam ratio and at both ends of the pressures and space times, twice the sorbent changes the share by <<b:+.1f>> to <<c:+.1f>> % and twice the catalyst by "
    "<<d:+.1f>> to <<e:+.1f>> % (30 cells). So the ranking holds there too, but the gain from catalyst can be smaller than in the opening, which is for six steam per methane.",
    a=ACT, b=100 * min(FAR["sorbent"]), c=100 * max(FAR["sorbent"]), d=100 * min(FAR["catalyst"]), e=100 * max(FAR["catalyst"]))
for _s in ("printed", "lines"):
    _v = [COND[f"{_s}_{n}"]["share"] for n in ("p308", "s3", "p721", "tau5p37", "tau17p89", "s2")]
    assert _v[0] < _v[1] < _v[2] and _v[3] < _v[1] < _v[4] and _v[5] > _v[1] > COND[_s]["share"]

# %%
_ref = {"CHOSEN values": {}, "reaction heats at 700 K": dict(dH=(224e3, 187e3, -37.5e3)), "wall, feed and start at 735 K": dict(T=735.0),
          "dispersion x 3": dict(D_z=3e-4), "14.8 g sorbent (text)": dict(rho_sorb=14.8 / M.VOLUME / 1e3),
          "bed without uptake with the solids of the text": dict(rho_heat_bare=4 * 7.2 / M.VOLUME / 1e3)}
_cs = [replace(c, **kw) for kw in _ref.values() for c in (SETS[round(U_PRINTED), 1.0], SETS[10, ACT])]
SENS = M.run_accounts(_cs, KIN, 30)
print("effect of the CHOSEN inputs on the share (30 cells)       102, activity 1    10, activity 4.17")
for i, n in enumerate(_ref):
    print(f"  {n:<52} {SENS[2 * i]['share']:12.3f} {SENS[2 * i + 1]['share']:18.3f}")
say("The last row matters: the paper's bed without sorbent held silicon carbide, about three times the catalyst mass (p. 3931), and stores more heat. Beds that differ in stored heat differ in conversion while they cool, so the difference of two "
    "such beds is not only an effect of the uptake. The page compares beds of equal heat capacity.")

# %% [markdown]
# ### The limit for an infinitely fast catalyst
#
# Let reaction and uptake be at equilibrium everywhere, at one temperature and pressure, without dispersion. Then all states of the gas between the feed end and the clean end lie on one curve: the load $q$
# against $s$, the carbon still in the gas per methane fed. A state leaves the bed at a time proportional to $dq/ds$ on the lower convex envelope of that curve, as in the theory of chromatographic
# fronts, and the share follows without a bed simulation (`share_limit`). The capacity $m$ cancels; the affinity $b$ does not.

# %%
FAST_CASES = {"limit bed": M.FAST_PLUG, "activity 10": replace(M.FAST_PLUG, activity=10.0)}
_c, _f = (M.run_accounts(list(FAST_CASES.values()), KIN, n) for n in (60, 120))
FAST = dict(zip(FAST_CASES, (r["share"] for r in M.extrapolated(_c, _f))))
FEEDS = [(BASE.T, 6.0, 445.7)] + [(728.15, r, 445.72) for r in (2.0, 3.0, 4.0, 5.0, 6.0)] + [(730.65, 3.0, p) for p in (308.0, 583.68, 721.5)] + [(t + 273.15, 3.0, 445.72) for t in (428.0, 467.5)]
LIMITS = [M.share_limit(*f) for f in FEEDS]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")          # 600 C is outside the range of the isotherm, on purpose
    LIMIT_600, LIMIT_500 = M.share_limit(873.15), M.share_limit(773.15)
_a = {0.5: "printed_act0p5", 1: "printed", 2: "printed_act2", 8: "printed_act8", 16: "printed_act16"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
ax[0].semilogx(list(_a), [COND[n]["share"] for n in _a.values()], "o-", label="bed, printed constants")
ax[0].axhline(LIMIT, color="k", ls="--", label="limit: infinitely fast, 450 °C")
ax[0].axvspan(1, ACT, color="0.85", label="activity from printed numbers")
ax[0].set(xlabel="catalyst activity (1: 3.87 g, reference rates)", ylabel="share of the CO2 held", ylim=(0, 0.65), title="Catalyst raises the share")
ax[0].legend(fontsize=8)
_i = np.arange(len(SETS))
for j, (w, l) in enumerate((("base", "as it is"), ("sorbent", "twice the sorbent"), ("catalyst", "twice the catalyst"))):
    ax[1].bar(_i + 0.27 * (j - 1), [RES[s, 0.2, w]["share"] for s in SETS], 0.25, label=l)
ax[1].axhline(LIMIT, color="k", ls="--")
ax[1].set_xticks(_i, [f"{u} W/(m² K)\nactivity {a:g}" for u, a in SETS])
ax[1].set(ylabel="share of the CO2 held", ylim=(0, 0.8), title="Sorbent does not ($k$ = 0.2 1/s)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("The limit is <<a:.3f>> for the base feed and <<b:.2f>> to <<c:.2f>> for the paper's feeds. It belongs to a feed, a temperature, a pressure and an affinity: with the same isotherm it would be <<d:.2f>> at 600 °C, and with ten times the affinity <<e:.2f>> at 450 °C. "
    "A second route is the bed model itself with activity 1000, $k$ = 20 1/s, constant temperature and hardly any dispersion: <<f:.3f>> (60 and 120 cells, extrapolated).",
    a=LIMIT, b=min(LIMITS), c=max(LIMITS), d=LIMIT_600, e=M.share_limit(b=2.36e-3), f=FAST["limit bed"])

# %% [markdown]
# ### The measured run (Figs. 2 and 3, DIGITISED)

# %%
_shift = [(RUN.t1_fig2 - RUN.t1)[1:] * 60, (RUN.t0_fig2 - RUN.t0)[1:] * 60]
_f2 = (RUN.t0_fig2, RUN.t1_fig2)
_e0 = RUN.extra_pointwise()
_lost = RUN.F * (1 - RUN.X0) / 60                               # mmol of extra methane per second of clock shift
READINGS = {
    "meas_as_plotted": ("Fig. 3 as plotted", _e0, False),
    "meas_shift_7s": ("the same, clocks of the two runs 7 s apart", _e0 - 7 * _lost, False),
    "meas_shift_10s": ("the same, 10 s apart", _e0 - 10 * _lost, False),
    "meas_fig2_times": ("sample times of Fig. 2, CO2 of Fig. 3", RUN.extra(*_f2), False),
    "meas_fig2_all": ("sample times of Fig. 2, CO2 of Fig. 2(b)", RUN.extra(*_f2), True),
}
print("reading                                              extra, mmol   held, mmol   share")
MEAS = {}
for key, (n, e, gc) in READINGS.items():
    MEAS[key] = e / RUN.held(e, gc)
    print(f"  {n:<50} {e:8.2f}     {RUN.held(e, gc):8.2f}   {MEAS[key]:8.2f}")
assert round(min(MEAS.values()), 1) == 0.2 and round(max(MEAS.values()), 1) == 0.5
_st = D2[(D2.series == "measured") & (D2.t_min > 3.3)].groupby(["panel", "species"]).y_dry.mean()
_x2 = [_st[p, "CO2"] / (_st[p, "CO2"] + _st[p, "CH4"]) for p in ("a without", "b with")]
_sum = [sum(_st[p, s] for s in ("CH4", "CO2", "H2")) for p in ("a without", "b with")]
say("The one run with both curves (Figs. 2 and 3) gives a share between about 0.2 and 0.5 (<<lo:.2f>> to <<hi:.2f>> in the table). The range is wide because the paper's conversion counts methane that has not yet reached the detector: a difference of 7 s between the clocks of the two runs moves the share by "
    "<<d:.2f>>, and the paper plots the same samples at times that differ by <<a:.0f>> to <<b:.0f>> s between its two figures. The data contain the calculated values and do not choose among them.",
    lo=min(MEAS.values()), hi=max(MEAS.values()), d=MEAS["meas_as_plotted"] - MEAS["meas_shift_7s"], a=min(map(min, _shift)), b=max(map(max, _shift)))
say("How the numbers are made: extra = $F\\int(X-X_0)dt$ over the points of Fig. 3, less their mean difference over the last three points; the CO2 that the bed without sorbent lets out in the meantime = $X_0F$ (printed $X_0$ = 23.98 %) times the difference of the mean delays of the two CO2 curves. The definition of "
    "the conversion is not printed; that the first sample without sorbent reads <<x:.0f>> %, above the equilibrium of <<q:.0f>> %, fits methane still on its way being counted. The figures do not close either: the mean dry fractions after 3.3 min add up to <<s1:.2f>> and <<s2:.2f>>, and the mean steady CO2 and CH4 "
    "give a conversion of <<x1:.0f>> and <<x2:.0f>> % by reaction (II).", x=RUN.x0[1], q=100 * M.equilibrium(BASE.T, 6.0, 445.7)[0], s1=_sum[0], s2=_sum[1], x1=100 * _x2[0], x2=100 * _x2[1])

# %% [markdown]
# ### The published curves (Figs. 4 and 5, DIGITISED)

# %%
SET5 = {"printed": M.Case(T=735.0), "U0 10": M.Case(T=735.0, U0=10.0), "U0 10, activity": M.Case(T=735.0, U0=10.0, activity=ACT)}
_beds = list(SET5.values()) + [c.without() for c in SET5.values()]
B5 = M.Beds(_beds, KIN, 60)
R5 = B5.run(300.0, at=(20.0, 60.0, 120.0, 180.0, 300.0))
Z5 = np.r_[0.0, B5.z, M.L_R]
LINE4 = D4[(D4.series == "authors line") & (D4.t_min <= 5)]


def profile(name, t, run):
    """Temperature profile with the feed temperature at z = 0 and the outlet face."""
    T = R5["T_at"][float(t)][:, list(SET5).index(name) + (len(SET5) if run == "without" else 0)]
    return np.r_[735.0, T, T[-1]]


RMS = {}
for j, n in enumerate(SET5):
    for run in ("without", "with"):
        q = D5[D5.run == run]
        RMS[n, run] = float(np.sqrt(np.mean([(np.interp(w.z_m, Z5, profile(n, w.t_s, run)) - w.T_K) ** 2 for w in q.itertuples()])))
    _x = [np.interp(LINE4.t_min * 60, R5["t"], R5["X"][:, i]) for i in (j, j + len(SET5))]
    RMS[n, "fig4"] = float(np.sqrt(np.mean((100 * (_x[0] / _x[1] - 1) - LINE4.E_pct) ** 2)))
print("rms distance to the authors' calculated curves   Fig. 5 without, with uptake (K)   Fig. 4 to 5 min (points of E)")
for n in SET5:
    print(f"  {n:<20}                              {RMS[n, 'without']:6.1f}  {RMS[n, 'with']:6.1f}                    {RMS[n, 'fig4']:6.1f}")
LAST = D5[(D5.run == "without") & (D5.t_s == 300)]
Z_L, T_L = np.r_[0.0, LAST.z_m], np.r_[735.0, LAST.T_K]
U_NEED = {(x, lit): M.wall_from_profile(Z_L, T_L, x, literal=lit) for x in (0.204, 0.2398) for lit in (False, True)}
U_BACK = M.wall_from_profile(Z_L, np.interp(Z_L, Z5, profile("printed", 300, "without")), R5["X"][-1, len(SET5)])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
for x, n, lab in zip(ax, ("printed", "U0 10, activity"), (f"$U_0$ = {U_PRINTED:.0f} W/(m² K), activity 1", f"$U_0$ = 10 W/(m² K), activity {ACT}")):
    for i, t in enumerate((20, 60, 120, 300)):
        q = D5[(D5.run == "without") & (D5.t_s == t)]
        x.plot(q.z_m, q.T_K, "o", color=f"C{i}", ms=4)
        x.plot(Z5, profile(n, t, "without"), color=f"C{i}", label=f"{t} s")
    x.set(xlabel="distance from the inlet, m", title=lab)
ax[0].set_ylabel("temperature, K")
ax[1].legend(loc="lower right", title="bed without uptake\nlines: this page\npoints: Fig. 5", fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("With the constants of Table 2, the rates of Xu and Froment and the wall coefficient of Eqs. 10 and 11 (<<u:.0f>> W/(m² K) at this flow) our model does not return the calculated temperatures of Fig. 5: at 300 s the outlet is at <<t:.0f>> K, where the figure shows <<f:.0f>> K. A heat balance over the "
    "figure's own curve, without any kinetics, needs about <<lo:.0f>> to <<hi:.0f>> W/(m² K). The paper does not print the value it used, and we did not find the reason for the difference. We therefore repeat every result with $U_0$ = 10 W/(m² K); with <<a:.2f>> times the activity as well, the curves of Fig. 5 come "
    "back within 5 K (rms <<r0:.1f>> K without and <<r1:.1f>> K with uptake, against <<p0:.0f>> and <<p1:.0f>> K).",
    u=U_PRINTED, t=profile("printed", 300, "without")[-1], f=T_L[-1], lo=min(U_NEED.values()), hi=max(U_NEED.values()), a=ACT, r0=RMS["U0 10, activity", "without"], r1=RMS["U0 10, activity", "with"], p0=RMS["printed", "without"], p1=RMS["printed", "with"])
say("Both runs start at 735 K here, as Fig. 5 does (its caption says 450 °C). The heat balance takes a conversion of 20.4 to 23.98 % by reaction (II), gas heat with the mean flow or as the printed Eq. 8 has it, and a straight line from 735 K at the inlet to the first point. The same balance over the page's own profile "
    "with the printed constants returns <<b:.0f>> W/(m² K) for the <<u:.0f>> that went in. Eq. 10 is printed for Reynolds numbers of 20 to 7600 (p. 3933) and the run has <<re:.1f>>; the paper adds Eq. 11 for that reason. $U_0$ = 10 and activity <<a:.2f>> are a round value and a product of printed factors, not a fit.",
    b=U_BACK, u=U_PRINTED, re=RE, a=ACT)

# %% [markdown]
# ## Validation
#
# The check table holds three independent routes: nested roots for the equilibria, an ODE for the steady bed, and another finite-volume code for the dynamic bed. Its rows ending in `_n30` use the same grid and scheme as this page and guard the transcription only.
# Below: the order of the grid error, the carbon account, and the time steps. The limit against the bed model (above) is the test of the fast end by a route without a grid.

# %%
WALL = [BASE, replace(BASE, wall_defect=True)]
LADDER = {n: M.run_accounts(WALL, KIN, n) for n in (30, 60, 120)}
ORDERS = [observed_orders(lambda n, j=j: LADDER[n][j]["extra"], (30, 60, 120)) for j in (0, 1)]
ORDER, ORDER_BAD = (float(np.ravel(o["orders"])[-1]) for o in ORDERS)
_tight = M.run_accounts([BASE], KIN, 30, tol=1e-8)[0]["extra"]
_small = M.run_accounts([BASE], KIN, 30, dt0=0.025, grow=1.06, dt_max=4.0)[0]
_plug = M.plug_flow(BASE, KIN)[0]
_step = LADDER[60][0]["extra"] - LADDER[120][0]["extra"]
BAL = max(abs(RES[q]["balance"]) for q in RES)
print("extra methane, mmol, on 30, 60, 120 cells: " + ", ".join(f"{LADDER[n][0]['extra']:.4f}" for n in LADDER))
say("**Grid.** The extra methane converges with order <<o:.2f>> in the cell size (self-convergence on 30, 60 and 120 cells; first-order upwind gives 1). Extrapolated from 60 and 120 cells it is <<e:.4f>> mmol, from 30 and 60 cells <<e2:.4f>> mmol; the other code gives <<c:.4f>> mmol.",
    o=ORDER, e=2 * LADDER[120][0]["extra"] - LADDER[60][0]["extra"], e2=COND["printed"]["extra"], c=float(CV.set_index("name").value["printed_extra_mmol"]))
assert abs(_tight - LADDER[30][0]["extra"]) < 1e-3 * abs(_step)
say("**Solver and time steps.** A Newton tolerance of $10^{-8}$ instead of $10^{-5}$ moves the extra methane by less than a thousandth of the last grid difference. Half the time steps change the share by <<a:.3f>> % (30 cells).",
    a=100 * abs(_small["share"] / LADDER[30][0]["share"] - 1))
say("**Carbon account (an identity of the equations; it tests the coding).** Held minus extra minus the carbon oxides kept back is below 1 % of the CO2 held in every run (here at most <<b:.2f>> %). The rest is the trapezoid rule in time and carbon in the pore gas.", b=100 * BAL)
assert BAL < 1e-2
say("**Steady bed.** Plug flow without dispersion, by an ODE, gives a conversion of <<p:.4f>>; the bed model with dispersion <<x:.4f>>.", p=_plug, x=COND["printed"]["X_steady"])

# %% [markdown]
# ### Claims and break table
#
# The thresholds below were set with planning values from other codes known; they are not blind predictions. Each break row injects one defect or another input and must fail the claim.

# %%
RULE = {s: RES[s, 0.2, "base"]["rule5"] / RES[s, 0.2, "base"]["share5"] - 1 for s in SETS}
KNOCK = [replace(BASE, activity=a, k=20.0, isothermal=True) for a in (200.0, 400.0)]
R_KNOCK = [r["share"] for r in M.run_accounts(KNOCK, KIN, 30)]


def tag(s, k):
    return f"U{s[0]}_a{s[1]:g}_k{k:g}".replace(".", "p")


CHOSEN = dict(basis="chosen")
claims.bound("n1_order_extra", ORDER, min=0.9, max=1.1, basis="theory", note="extra methane, 30, 60, 120 cells; first-order upwind")
claims.bound("n2_share_min", min(SHARE.values()), min=0.12, **CHOSEN, note="base feed, four input sets, k 0.1 to 1 1/s")
claims.bound("n2_share_max", max(SHARE.values()), max=0.35, **CHOSEN, note="the same runs")
for sk in KEYS:
    claims.value(f"n2_share_{tag(*sk)}", SHARE[sk], rtol=0.02)
claims.value("n2_share5_min", min(SHARE5.values()), rtol=0.02, note="stopped at 5 % slip")
claims.value("n2_share5_max", max(SHARE5.values()), rtol=0.02, note="stopped at 5 % slip")
claims.bound("n3_sorbent_change", max(map(abs, D_SORB.values())), max=0.04, **CHOSEN, note="relative change of the share, sorbent x 2, twelve runs")
claims.bound("n3_hydrogen_ratio_min", min(H2_RATIO.values()), min=1.9, **CHOSEN, note="extra hydrogen, sorbent x 2")
claims.bound("n3_hydrogen_ratio_max", max(H2_RATIO.values()), max=2.1, **CHOSEN, note="extra hydrogen, sorbent x 2")
claims.bound("n4_catalyst_change", min(D_CAT.values()), min=0.10, **CHOSEN, note="relative change of the share, catalyst x 2, twelve runs")
claims.bound("n4_far_catalyst_change", min(FAR["catalyst"]), min=0.05, **CHOSEN, note="activity 4.17, five other feeds, 30 cells")
claims.value("n5_limit", LIMIT, rtol=1e-3)
claims.value("n5_limit_feeds_min", min(LIMITS), rtol=1e-3)
claims.value("n5_limit_feeds_max", max(LIMITS), rtol=1e-3)
claims.value("n5_limit_600C", LIMIT_600, rtol=1e-3, note="same isotherm, outside its range")
claims.bound("n5_bed_against_limit", abs(FAST["limit bed"] / LIMIT - 1), max=0.03, **CHOSEN, note="activity 1000, k 20 1/s, isothermal, 60 and 120 cells")
claims.bound("n6_rule_gap", max(map(abs, RULE.values())), max=0.08, **CHOSEN, note="E/(1+E) over the share at 5 % slip, four input sets")
claims.bound("n7_wall_max", max(U_NEED.values()), max=20.0, **CHOSEN, note="W/(m2 K), heat balance over DIGITISED Fig. 5, X 0.204 to 0.2398")
claims.value("n7_wall_min", min(U_NEED.values()), rtol=0.01)
for _r in ("without", "with"):
    claims.value(f"fig5_rms_printed_{_r}", RMS["printed", _r], rtol=0.05, unit="K")
    claims.bound(f"fig5_rms_U10_{_r}", RMS["U0 10, activity", _r], max=5.0, **CHOSEN, note="K, DIGITISED model lines of Fig. 5")
for key, v in MEAS.items():
    claims.value(key, v, rtol=1e-3, note="score of a reading, DIGITISED")

ROWS = ["wall term times 1 - sqrt(dz/L)", "activity 0.5", "activity 200, k 20 1/s, isothermal", "catalyst doubled in every run", "uptake constant 0.01 1/s",
        "catalyst doubled where the sorbent should be", "activity 200 to 400, k 20 1/s, isothermal", "affinity b x 10", "500 C instead of 600 C",
        "activity 10 instead of 1000 in the bed", "heat balance over the page's profile with printed constants", "wall coefficient 10 in the printed set, activity 1",
        "wall coefficient of Eqs. 10 and 11 in the redrawn set", "steady conversion 0.20 instead of 0.2398"]
claims.define_rows(ROWS)
_n = iter(ROWS)
claims.breaks(next(_n), "n1_order_extra", ORDER_BAD)
claims.breaks(next(_n), "n2_share_min", COND["printed_act0p5"]["share"])
claims.breaks(next(_n), "n2_share_max", R_KNOCK[0])
_r = next(_n)
for sk in KEYS:
    claims.breaks(_r, f"n2_share_{tag(*sk)}", RES[(*sk, "catalyst")]["share"])
claims.breaks(_r, "n2_share5_min", min(RES[(*sk, "catalyst")]["share5"] for sk in KEYS))
claims.breaks(_r, "n2_share5_max", max(RES[(*sk, "catalyst")]["share5"] for sk in KEYS))
_r = next(_n)
claims.breaks(_r, "n3_sorbent_change", abs(SLOW_CHANGE))
claims.breaks(_r, "n3_hydrogen_ratio_max", R_SLOW[1]["extra"] * R_SLOW[1]["H2_per_extra"] / R_SLOW[0]["extra"] / R_SLOW[0]["H2_per_extra"])
claims.breaks(_r, "n6_rule_gap", abs(R_SLOW[0]["rule5"] / R_SLOW[0]["share5"] - 1))
_r = next(_n)
_h = [(1 + change(*sk, "catalyst", "extra")) * RES[(*sk, "catalyst")]["H2_per_extra"] / RES[(*sk, "base")]["H2_per_extra"] for sk in KEYS]
claims.breaks(_r, "n3_hydrogen_ratio_min", min(_h))
claims.breaks(_r, "n3_sorbent_change", max(D_CAT.values()))
_r = next(_n)
for name in ("n4_catalyst_change", "n4_far_catalyst_change"):
    claims.breaks(_r, name, R_KNOCK[1] / R_KNOCK[0] - 1)
_r = next(_n)
claims.breaks(_r, "n5_limit", M.share_limit(b=2.36e-3))
_b10 = [M.share_limit(*f, b=2.36e-3) for f in FEEDS]
claims.breaks(_r, "n5_limit_feeds_min", min(_b10))
claims.breaks(_r, "n5_limit_feeds_max", max(_b10))
claims.breaks(next(_n), "n5_limit_600C", LIMIT_500)
claims.breaks(next(_n), "n5_bed_against_limit", abs(FAST["activity 10"] / LIMIT - 1))
_r = next(_n)
claims.breaks(_r, "n7_wall_max", U_BACK)
claims.breaks(_r, "n7_wall_min", U_BACK)
_r = next(_n)
_t = next(_n)
for w in ("without", "with"):
    claims.breaks(_r, f"fig5_rms_printed_{w}", RMS["U0 10", w])
    claims.breaks(_t, f"fig5_rms_U10_{w}", RMS["printed", w])
_r = next(_n)
_run = M.MeasuredRun(D2, D3)
_run.X0 = 0.20
_miss = _run.F * (1 - _run.X0) / 60
for key, e, gc in (("meas_as_plotted", _e0, False), ("meas_shift_7s", _e0 - 7 * _miss, False), ("meas_shift_10s", _e0 - 10 * _miss, False),
                   ("meas_fig2_times", _run.extra(*_f2), False), ("meas_fig2_all", _run.extra(*_f2), True)):
    claims.breaks(_r, key, e / _run.held(e, gc))

# %%
print("defect or other input -> value of the claim it fails")
for r, name, x in (("activity 0.5", "n2_share_min", COND["printed_act0p5"]["share"]), ("fast and isothermal", "n2_share_max", R_KNOCK[0]),
                   ("uptake 0.01 1/s", "n3_sorbent_change", abs(SLOW_CHANGE)), ("uptake 0.01 1/s", "n6_rule_gap", abs(R_SLOW[0]["rule5"] / R_SLOW[0]["share5"] - 1)),
                   ("activity 200 to 400", "n4_catalyst_change", R_KNOCK[1] / R_KNOCK[0] - 1), ("activity 10", "n5_bed_against_limit", abs(FAST["activity 10"] / LIMIT - 1)),
                   ("wall term defect", "n1_order_extra", ORDER_BAD), ("own profile", "n7_wall_max", U_BACK), ("sorbent -> catalyst", "n3_hydrogen_ratio_min", min(_h))):
    print(f"  {r:<22} {name:<24} {x:8.3f}   (claim: {claims[name]:.3f})")

# %% [markdown]
# ## What pymrm adds
#
# The paper solved these equations with gPROMS; pymrm solves them again, and that by itself is a reproduction. pymrm carries the whole bed: upwind convection with an unknown total flux, dispersion, conduction, the cell-local Jacobian and Newton's method, with many beds in one system.
# The time stepping, the account in moles and the limit are the page's own. Next to the sibling pages, `I1.9` treats sorption-enhanced reforming as a batch equilibrium with a given CO2 removal, `J1.5` and `I1.30` fill a sorbent without a reaction, `C2.1` and `D3.1` react without a sorbent, and `H1.3` and `H1.6` remove
# hydrogen steadily. This page has a reaction and a sorbent that fills in one transient bed, and keeps the account of the CO2 held.

# %% [markdown]
# ## Reuse
#
# - **Your own bed:** `bed_share(kin, catalyst_g, sorbent_g, F_CH4, ratio, T, P, U0, k, t_end)` returns the extra methane and the CO2 held (mmol) and the share for one filling in the paper's tube. It stops with an error when the bed is not full at `t_end`, for fewer than two steam per
#   methane and for masses or rates that are not positive, and warns outside 673 to 753 K, where the companion paper measured the isotherm. Twice the sorbent needs twice the end time.
# - **The limit:** `share_limit(T, ratio, P, b)`. It assumes one temperature and one pressure; a real bed cools.
# - **Another sorbent:** pass its `m` and `b`. A larger affinity `b` raises the limit, a larger `m` does not; this page did not look at how hard such a sorbent is to clean.
#
# Both functions on a case that is not in the paper, 4 steam per methane at 470 °C, with the 7.2 g of catalyst and 14.8 g of sorbent of the text:

# %%
_new = dict(F_CH4=M.F_BASE, ratio=4.0, T=743.15, P=445.7, U0=None, k=0.2)
NEW = {n: M.bed_share(KIN, c, s, t_end=te, **_new) for n, c, s, te in
       (("7.2 g catalyst, 14.8 g sorbent", 7.2, 14.8, 600.0), ("twice the sorbent", 7.2, 29.6, 1200.0), ("twice the catalyst", 14.4, 14.8, 600.0))}
for n, r in NEW.items():
    print(f"  {n:<32} extra {r['extra']:.2f} mmol, held {r['held']:.2f} mmol, share {r['share']:.3f}, stopped at 5 % slip {r['share5']:.3f}")
print(f"  limit for this feed              share {M.share_limit(743.15, 4.0, 445.7):.3f}")
try:
    M.bed_share(KIN, 7.2, 14.8, t_end=60.0, **_new)
except ValueError as err:
    print(f"  t_end = 60 s stops with: {err}")

# %% [markdown]
# **What the page does not know.** It fills clean sorbent once: no regeneration, no repeated cycles, in which the sorbent does not start clean. It has no radial temperature profile, no aging, and steam does not compete for the sorbent except through the constants of a wet isotherm. The rate law was
# measured on another nickel catalyst. The numbers hold for this tube and these constants; run your own.
#
# **Related pages:** `I1.9` (equilibrium with a given CO2 removal), `C2.1` (the rate law), `D3.1` (an industrial reformer tube), `J1.5` and `I1.30` (filling a sorbent), `H1.3` and `H1.6` (taking out hydrogen instead), `I1.8` (a solid that takes part in cycles).

# %%
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
