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
# title: "After Ding and Alpay (2000): catalyst, not sorbent, raises the extra hydrogen per CO2 held in sorption-enhanced reforming"
# description: "Steam reforming of methane over a catalyst mixed with a solid that takes up CO2: which part of the CO2 held stands for extra methane converted, and how catalyst and sorbent change that part."
# categories: [sec:I, struct:S4, struct:S7, struct:S10, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # After Ding and Alpay (2000): catalyst, not sorbent, raises the extra hydrogen per CO2 held in sorption-enhanced reforming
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
GALLERY_REF = "gallery-2026.12.27.2"  # replaced by the release tag at publication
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
from pymrm.checks import check_jacobian, find_roots, observed_orders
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

# %%
say("Steam reforming makes hydrogen from methane, CH4 + 2 H2O = CO2 + 4 H2, but at 450 °C, 446 kPa and six steam per methane the equilibrium stops it at <<x:.0f>> %. Taking CO2 out of the gas pulls the reaction further. "
    "The sorbent fills up, however, and must then be cleaned (regenerated), and that costs time, steam and pressure swings. So the useful figure for a process is the extra methane converted per CO2 held.",
    x=100 * M.equilibrium(723.15, 6.0, 445.7)[0])

# %% [markdown]
# The sorbent also takes up the CO2 that the reformer would have made without it. That part gives no extra hydrogen. It is not
# useless: it leaves the hydrogen purer. But it fills the bed.
#
# What the paper says about this. It measures and calculates the enhancement $E(t)$ of the conversion (Eq. 4). It concludes that a high
# space time (catalyst mass per methane fed) helps "overcoming kinetic limitation to reaction" (p. 3938), and that, to reach the same yield at a lower temperature than a
# reactor without sorbent, catalyst and sorbent must be selected "such that the kinetics of reaction and the capacity of the adsorbent are in accord" (p. 3936). In words it also argues that at a low
# space time "the reaction kinetics dictate a low production rate of CO2" and the advantages of in situ separation "will not be realised" (p. 3935), and that at high temperature "further enhancement of
# conversion is difficult due to the relatively low adsorption affinity" (p. 3936). The catalyst result gives an account in moles of the first argument. The limit bears on the second in part: at 450 °C a larger affinity raises it, at 600 °C the conversion without sorbent sets it. It refers to Sheikh, Kershenbaum and
# Alpay (1998), "Analytical basis for separation enhanced reaction in continuous flow processes", Chem. Eng. Sci. 53(16), 2933-2939, doi `10.1016/s0009-2509(98)00113-4`, for "analytical criteria for favourable
# catalyst and adsorbent combinations". That paper treats a well-mixed reactor in steady flow at constant temperature, with fluid and sorbent in equilibrium. The conversion rises when only the product is adsorbed, and also when the product is adsorbed more
# than the reactant if the backward reaction is fast enough; it cannot rise for an irreversible reaction (pp. 2935-2936). The criteria give the enhancement of the conversion; the share of the product taken up that stands for extra conversion, and a bed that fills in time, are not in it.
#
# We searched the whole text of Ding and Alpay (2000) for moles of CO2 held or of extra methane per filling and for a variation of the amount of sorbent, and found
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
# **Heat (Eq. 8, with the flow term as the page reads it).** With $\rho_b$ all solids, wall coefficient $U_0$ and tube diameter $D_r$:
#
# $$(\rho_b C_{ps} + \varepsilon_t c C_{pg})\frac{\partial T}{\partial t} + C_{pg}N\frac{\partial T}{\partial z}
#  = \frac{\partial}{\partial z}\left(K_z\frac{\partial T}{\partial z}\right) - \rho_{ad}H_{ad}\frac{\partial q}{\partial t}
#  - \rho_{cat}\sum_j R_j\Delta H_j + \frac{4U_0}{D_r}(T_w - T).$$
#
# **Pressure (Eqs. 7, 14b, 14c)** is a fixed Ergun profile, so $c = P/(RT)$ is known and the total flux $N$ follows from $\sum y_i = 1$.
# The bed starts clean, at one temperature, with steam and hydrogen in the feed's H2O : CH4 ratio (Table 1, note a). At $z=0$ the feed enters with its flux (Eqs. 15a, 15b);
# at the outlet all gradients are zero (Eqs. 15d, 15e).
#
# **Conflicts in the print, and how they are read.** (a) Eq. 8 has a plus sign before the reaction term; the notation (p. 3938) lists $H_{R}$ as "reaction heat" without a sign convention. With the heats as printed in Eqs. 1 to 3
# (endothermic positive) the term would heat the bed, so it is read as heat released, which is what Fig. 5 shows. (b) Page 3932 prints
# $r_{H_2} = 3(R_I+R_{III})+(R_{II}+R_{III})$, which equals $3R_I+R_{II}+4R_{III}$; the stoichiometry of Eqs. 1 to 3 gives $3R_I+4R_{II}+R_{III}$, used here. The printed form matches the numbering of Xu and Froment, who
# number the shift second; the paper's $k_2$ and $k_3$ are $k_3$ and $k_2$ of Xu and Froment. (c) Eq. 8 prints the flow term as $\partial(\rho_g u C_{pg}T)/\partial z$, with $C_{pg}$ in J/(mol K) and $\rho_g$ in mol/m³ (pp. 3938 and 3939);
# for a constant $C_{pg}$ that takes $C_{pg}T$ out of the heat balance for every mole of gas that the reaction makes. The page uses $C_{pg}N\,\partial T/\partial z$ (`printed_flow=False`), the form that the companion paper prints (its Eq. 3, p. 3464); the effect of the printed form on the share is computed in the section "The published curves".
# (d) The tube is 12.4 mm wide in the text (p. 3931) and 12.7 mm in Table 2, used here; the sorbent is 14.8 g in the text and 17.0 g from Table 2 (609.3 kg/m³), the catalyst 7.2 g and 3.87 g (next section). (e) Fig. 9 gives 445.5 °C in its caption and 457.5 °C in the text and in Table 1; the page uses 457.5 °C.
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

# %%
HEATS = M.reaction_heats(700.0)
say("**CHOSEN by the page, because the paper prints no value:** the uptake constant $k$ = 0.2 1/s (its companion paper gives 0.1 for particles of 0.5 mm; scaled with the inverse square of the diameter), varied from 0.1 to 1; "
    "$D_z = 10^{-4}$ m²/s (the paper names the correlation of Edwards and Richardson (1968) and prints no value, p. 3932); wall, feed and start temperature equal to the printed temperature (the paper takes the measured wall "
    "temperature at the middle point of the reactor as its characteristic temperature, p. 3932, and does not say which temperature its simulations use); equal heat capacity of the beds with and without uptake (tested below); "
    "the equilibrium constants, from the correlations of page `C2.1`; ml(STP) at 0 °C and 1 atm; "
    "700 K in the radiation terms of the bed conductivity; end times of 600 s, or 1200 s when beds with twice the sorbent are compared. The effect of the main ones is printed below. "
    "\"Twice the catalyst\" means twice the rates at the same heat capacity. "
    "**Taken as printed:** the isotherm constants of Table 2, which the companion gives for 673 K, and the reaction heats at 298 K (at 700 K they are <<a:.0f>>, <<b:.0f>> and <<c:.0f>> kJ/mol from the NIST heat capacities).", a=HEATS[0] / 1e3, b=HEATS[1] / 1e3, c=HEATS[2] / 1e3)

# %% [markdown]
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
# the authors' **calculated** curves. The points of Figs. 6 to 9 are enhancements without a CO2 curve; the section "The measured run" says what they give.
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
# Ways to add sorbent at k = 0.2: 10 % more sorbent by weight in place of catalyst (the same solids), twice the sorbent with the
# same catalyst and twice the wall exchange per volume (a longer tube that holds the same catalyst), and, for a break row, 10 % more sorbent without taking catalyst out.
SWAP = dict(rho_sorb=1.1 * M.RHO_SORB, rho_cat=M.RHO_CAT + M.RHO_SORB - 1.1 * M.RHO_SORB)
for s, c in SETS.items():
    GRID[s, 0.2, "swap"] = replace(c, **SWAP)
    GRID[s, 0.2, "long"] = replace(c, U0=2 * c.wall).more(sorbent=2)
    GRID[s, 0.2, "plus"] = replace(c, rho_sorb=SWAP["rho_sorb"])
_c, _f = (M.run_accounts(list(GRID.values()), KIN, n, 1200.0) for n in (30, 60))
RES = dict(zip(GRID, M.extrapolated(_c, _f)))
# The measured curves of Figs. 6 to 9: share from the table of enhancements, and the calculated share for the same feed (30 and 60 cells, extrapolated).
# One run is drawn in three of the figures: the curves are grouped into runs by their case (feed, steam ratio, pressure, temperature within the caption's 5 K).
CURVES = M.fig69_curves(D69)
_cc = [M.Case(activity=ACT, **q["case"]) for q in CURVES]
CALC69 = [r["share"] for r in M.extrapolated(M.run_accounts(_cc, KIN, 30, 1800.0), M.run_accounts(_cc, KIN, 60, 1800.0))]
MEAS69 = np.array([q["share_low"] for q in CURVES])
RUNS, GAP_ABOVE, GAP_BELOW = M.runs_against_model(D69, CALC69)
N_ABOVE, N_BELOW = int(np.sum(GAP_ABOVE > 0)), int(np.sum(GAP_BELOW > 0))
# The CHOSEN inputs and the comparison bed, for the four input sets (30 cells)
_SOLIDS_TEXT = 4 * 7.2 / M.VOLUME / 1e3                 # silicon carbide, about 1 : 3 by mass with the 7.2 g of catalyst (p. 3931)
_ref = {"CHOSEN values (equal heat capacity of the two beds)": {}, "reaction heats at 700 K (NIST)": dict(dH=HEATS), "wall, feed and start at 735 K": dict(T=735.0),
        "dispersion x 3": dict(D_z=3e-4), "14.8 g sorbent (text)": dict(rho_sorb=14.8 / M.VOLUME / 1e3),
        f"bed without uptake: solids of the text, {_SOLIDS_TEXT:.0f} kg/m3": dict(rho_heat_bare=_SOLIDS_TEXT),
        f"bed without uptake: solids of Table 2, catalyst only, {M.RHO_CAT:.0f} kg/m3": dict(rho_heat_bare=M.RHO_CAT)}
SENS = M.run_accounts([replace(c, **kw) for kw in _ref.values() for c in SETS.values()], KIN, 30)
REF_SHARE = {n: [SENS[4 * i + j]["share"] for j in range(4)] for i, n in enumerate(_ref)}
_rows = list(REF_SHARE.values())
UNEQUAL, HEATS_SHARE = _rows[-2] + _rows[-1], _rows[1]
KEYS = [(s, k) for s in SETS for k in KS]


def change(s, k, what, key="share"):
    """Relative change of ``key`` when the sorbent or the catalyst is doubled."""
    return RES[s, k, what][key] / RES[s, k, "base"][key] - 1


D_ADD = {w: {s: RES[s, 0.2, w]["share"] / RES[s, 0.2, "base"]["share"] - 1 for s in SETS} for w in ("swap", "long", "plus")}
SHARE = {sk: RES[(*sk, "base")]["share"] for sk in KEYS}
SHARE5 = {sk: RES[(*sk, "base")]["share5"] for sk in KEYS}
D_SORB, D_CAT = ({sk: change(*sk, w) for sk in KEYS} for w in ("sorbent", "catalyst"))
EXTRA_RATIO = {sk: 1 + change(*sk, "sorbent", "extra") for sk in KEYS}
H2_RATIO = {sk: EXTRA_RATIO[sk] * RES[(*sk, "sorbent")]["H2_per_extra"] / RES[(*sk, "base")]["H2_per_extra"] for sk in KEYS}
LIMIT = M.share_limit(BASE.T, BASE.ratio, BASE.P)
assert min(RES[q]["loaded"] for q in RES) > 0.999          # every bed is full at the end
assert max(D_ADD["swap"].values()) < 0 < min(D_ADD["long"].values())
assert 0.13 <= min(SHARE.values()) and max(SHARE.values()) <= 0.34 and min(D_CAT.values()) >= 0.13
assert max(map(abs, D_SORB.values())) <= 0.04 and all(1.95 < v < 2.07 for v in H2_RATIO.values())

# %% [markdown]
# ### The message

# %%
assert len(RUNS) < len(CURVES) and N_ABOVE > len(RUNS) / 2
say("In sorption-enhanced reforming a solid, the sorbent, takes up CO2 so that more methane turns into hydrogen. **In a model of the bed of Ding and Alpay (2000) at 450 °C with six steam per methane, "
    "<<a:d>> to <<b:d>> % of the CO2 taken up in one filling of clean sorbent stands for extra methane; the rest would have been made without the sorbent too.** "
    "The range covers the catalyst activity, the wall heat transfer and the uptake rate, which the paper does not settle, and the comparison is with a bed of the same heat capacity without uptake. "
    "Twice the catalyst raises this share by at least <<c:d>> % of its value, twice the sorbent in the same tube changes it by less than 4 %, and sorbent put in place of catalyst lowers it. "
    "With infinitely fast reaction and uptake at constant temperature the share would be <<d:.0f>> %. The paper's measured runs scatter around this model: for the same feed <<n:d>> of <<m:d>> give a clearly larger share and <<nb:d>> a clearly smaller one; the page does not settle why.",
    a=int(np.floor(100 * min(SHARE.values()))), b=int(np.ceil(100 * max(SHARE.values()))), c=int(np.floor(100 * min(D_CAT.values()))), d=100 * LIMIT,
    n=N_ABOVE, m=len(RUNS), nb=N_BELOW)
say("Clearly means by more than the reading error of Figs. 6 to 9. The model of this comparison has the wall coefficient of Eqs. 10 and 11 and the larger of the two activities.")
say("In practice: **per CO2 that must be regenerated, catalyst counts**. More sorbent lengthens the cycle; put in place of catalyst it lowers the share by <<a:.0f>> to <<b:.0f>> % (10 % more sorbent by weight in place of <<w:.0f>> % of the catalyst, the same solids), and in a longer tube "
    "that holds the same catalyst and twice the sorbent it raises the share by <<c:.0f>> to <<d:.0f>> %, because the wall area grows too ($k$ = 0.2 1/s, the four input sets). The range is for a comparison bed of equal heat capacity: with the solids "
    "that Table 2 prints for the bed without sorbent (catalyst only) or with the silicon carbide of the experiment, the difference of the two beds would be <<u1:.2f>> to <<u2:.2f>> (table below), because beds of unequal heat cool at unequal speed. "
    "The range does not span the rate law, the equilibrium constants or the reaction heats at 700 K (lowest share <<h:.3f>>, against <<h0:.3f>> with the printed heats). One extra methane costs <<lo:.1f>> to <<hi:.1f>> CO2 to regenerate. The CO2 caught from the base conversion still purifies the hydrogen.",
    a=-100 * max(D_ADD["swap"].values()), b=-100 * min(D_ADD["swap"].values()), c=100 * min(D_ADD["long"].values()), d=100 * max(D_ADD["long"].values()),
    u1=min(UNEQUAL), u2=max(UNEQUAL), h=min(HEATS_SHARE), h0=min(_rows[0]), w=100 * (M.RHO_CAT - SWAP["rho_cat"]) / M.RHO_CAT, lo=1 / max(SHARE.values()), hi=1 / min(SHARE.values()))
_e = [100 * abs(RES[(*sk, "base")]["rule5"] / RES[(*sk, "base")]["share5"] - 1) for sk in KEYS]
say("**A rule for reading enhancement curves.** While no CO or CO2 leaves the bed, the share is $E/(1+E)$, with $E$ the ratio of the two conversions, each integrated from the start to the same time, minus 1 (not the paper's $E(t)$ at one moment). This is carbon "
    "bookkeeping for clean sorbent at the start, little carbon in the pore gas and one clock for both beds. At the time when 5 % of the steady CO2 flow slips through, it is <<a:.1f>> to <<b:.1f>> % (relative) below the calculated share in the twelve runs below. "
    "It needs conversions that count only methane that has reacted. Whether the paper's curves do is not known: the first sample without sorbent reads <<x:.0f>> %, the equilibrium conversion is <<q:.0f>> %, and the definition of the conversion is not printed. On Fig. 3 up to <<t:.2f>> min, "
    "with the CO2 of the bed with sorbent at <<f:.0f>> % of its end level, the rule gives <<r:.2f>> where the account from Figs. 2 and 3 gives <<c:.2f>>, so do not use it on curves like these.",
    a=min(_e), b=max(_e), x=RUN.x0[1], q=100 * M.equilibrium(BASE.T, 6.0, 445.7)[0], t=RUN.t0[3], r=RUN.share_at(RUN.t0[3], rule=True), c=RUN.share_at(RUN.t0[3]),
    f=100 * float(np.interp(RUN.t0[3], *RUN.co2_with) / RUN.co2_with[1][-3:].mean()))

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
# **Why the amount of sorbent hardly matters, in the same tube.**

# %%
say("When uptake is fast and the pores hold little gas, everything the bed stores (CO2 on the solid, heat in the solid) is proportional to the sorbent mass, up to the catalyst, which is <<c:.0f>> % of the solids. "
    "With the time divided by the sorbent density as the clock every storage term keeps its size: twice the sorbent runs through the same history at half the speed: twice the time, twice the extra methane, twice the CO2 held, the same share. "
    "That is an argument to check by hand; what the page calculates is how well it holds here. The doubled bed keeps the volume and the wall of the tube. It is a thought experiment: <<s:.0f>> kg of solids per m³ of bed, where the companion paper "
    "packs 811 kg/m³ (its Table 1, p. 3466). A tube that takes the extra sorbent in more length also has more wall and more catalyst; the page computes two ways of adding sorbent below.",
    c=100 * M.RHO_CAT / (M.RHO_CAT + M.RHO_SORB), s=M.RHO_CAT + 2 * M.RHO_SORB)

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


def sorbent_change_at(k, t_end):
    """Relative change of the share when the sorbent is doubled, for the four input sets at uptake constant ``k`` (30 cells)."""
    runs = M.run_accounts([replace(c, k=k) for c in SETS.values()] + [replace(c, k=k).more(sorbent=2) for c in SETS.values()], KIN, 30, t_end)
    return [runs[len(SETS) + i]["share"] / runs[i]["share"] - 1 for i in range(len(SETS))]


SLOW4 = sorbent_change_at(0.01, 3000.0)
_s5, _c5 = ([change(*sk, w, "share5") for sk in KEYS] for w in ("sorbent", "catalyst"))
say("Shares run from <<a:.3f>> to <<b:.3f>>. Twice the sorbent changes them by <<c:.1f>> to <<d:+.1f>> %, twice the catalyst by <<e:+.1f>> to <<f:+.1f>> %; the extra hydrogen doubles (factor <<g:.2f>> to <<h:.2f>>) with the sorbent.",
    a=min(SHARE.values()), b=max(SHARE.values()), c=100 * min(D_SORB.values()), d=100 * max(D_SORB.values()), e=100 * min(D_CAT.values()), f=100 * max(D_CAT.values()),
    g=min(H2_RATIO.values()), h=max(H2_RATIO.values()))
say("**A second end point.** A real cycle stops when CO2 starts to slip. Stopped at 5 % slip the share is higher, <<a:.2f>> to <<b:.2f>>, with <<c:.0f>> to <<d:.0f>> % of the final load reached. The ranking stays: twice the sorbent changes this share by <<e:.1f>> to <<f:+.1f>> %, twice "
    "the catalyst by <<g:+.1f>> to <<h:+.1f>> %.",
    a=min(SHARE5.values()), b=max(SHARE5.values()), c=100 * min(RES[(*sk, 'base')]['load5'] for sk in KEYS), d=100 * max(RES[(*sk, 'base')]['load5'] for sk in KEYS),
    e=100 * min(_s5), f=100 * max(_s5), g=100 * min(_c5), h=100 * max(_c5))
_s05 = [change(s, 0.05, "sorbent") for s in SETS]
say("**Where the argument fails.** It needs fast uptake. At $k$ = 0.05 1/s twice the sorbent changes the share by up to <<a:+.1f>> %; at $k$ = 0.01 1/s (the companion paper fits 0.006 to 0.02 1/s for the original pellets) by <<b:+.1f>> to <<c:+.1f>> % over the four input sets (30 cells).",
    a=100 * max(_s05), b=100 * min(SLOW4), c=100 * max(SLOW4))
_far = [(n, w) for n in M.CONDITIONS if n not in ("", "s3") for w in ("base", "sorbent", "catalyst")]
_mult = {"base": {}, "sorbent": dict(sorbent=2), "catalyst": dict(catalyst=2)}
_r = dict(zip(_far, M.run_accounts([M.Case(activity=ACT, **M.CONDITIONS[n]).more(**_mult[w]) for n, w in _far], KIN, 30, 1800.0)))
FAR = {w: [_r[n, w]["share"] / _r[n, "base"]["share"] - 1 for n, v in _far if v == w] for w in ("sorbent", "catalyst")}
assert min(q["loaded"] for q in _r.values()) > 0.999 and max(map(abs, FAR["sorbent"])) < 0.04
_q5 = [_r[n, "base"]["share"] for n in M.CONDITIONS if n not in ("", "s3")]
_q = {s: [COND[n]["share"] for n in COND if n.startswith(s) and "act" not in n] for s in ("printed", "lines")}
say("**The paper's other feeds.** Over seven of its conditions (2 to 6 steam per methane, 308 to 721.5 kPa, space time 5.37 to 17.89 g h/mol) the share runs from <<a:.2f>> to <<b:.2f>> with the printed constants and from <<c:.2f>> to <<d:.2f>> with "
    "$U_0$ = 10 W/(m² K) and activity 4 ($k$ = 0.2 1/s), and from <<e:.2f>> to <<f:.2f>> with the wall coefficient of Eqs. 10 and 11 and activity <<g:.2f>> (five of the feeds, 30 cells). "
    "It rises with pressure and space time and falls with steam (at the levels computed), as the paper states for the enhancement (p. 3929).",
    a=min(_q["printed"]), b=max(_q["printed"]), c=min(_q["lines"]), d=max(_q["lines"]), e=min(_q5), f=max(_q5), g=ACT)
say("In the input set where a second portion of catalyst helps least (wall coefficient of Eqs. 10 and 11, activity <<a:.2f>>), at the lowest steam ratio and at both ends of the pressures and space times, twice the sorbent changes the share by <<b:+.1f>> to <<c:+.1f>> % and twice the catalyst by "
    "<<d:+.1f>> to <<e:+.1f>> % (30 cells). So the ranking holds there too, but the gain from catalyst can be smaller than in the opening, which is for six steam per methane.",
    a=ACT, b=100 * min(FAR["sorbent"]), c=100 * max(FAR["sorbent"]), d=100 * min(FAR["catalyst"]), e=100 * max(FAR["catalyst"]))
# Two observations of the paper that the model does not carry: particle size (Fig. 10) and the temperature of the highest enhancement (Fig. 8)
K_SMALL = 0.2 * (3.57 / 1.8) ** 2                       # particles of 0.18 mm (Table 2) against 0.357 mm, uptake constant with the inverse square of the diameter
_pk = M.run_accounts([M.Case(activity=ACT, k=k) for k in (0.2, K_SMALL)], KIN, 30, 600.0, keep=True)
DX_SMALL = 100 * float(np.max(np.abs(_pk[1]["a"]["X"] - _pk[0]["a"]["X"])))
TEMPS = (428.0, 436.0, 445.5, 452.0, 467.5)
_pt = M.run_accounts([M.Case(activity=ACT, ratio=3.0, T=t + 273.15, F=M.feed_of(M.TAU)) for t in TEMPS], KIN, 30, 600.0, keep=True)
PEAK = [100 * float(np.max((r["a"]["X"] / r["b"]["X"] - 1)[r["t"] > 30.0])) for r in _pt]
PEAK0 = [100 * float(np.max((r["a"]["X"] / r["b"]["X"] - 1)[r["t"] > 0.0])) for r in _pt]          # without the limit of 30 s
_f8 = D69[D69.figure == 8].groupby("level").E_pct.max()
say("Two observations of the paper are not in this model. For Fig. 10 the paper writes that the conversion with particles of 0.11 to 0.25 mm \"can be up to 20% higher\" than with 0.25 to 0.5 mm in the transient (p. 3937) and attributes it to mass transfer resistances inside "
    "the adsorbent particles; here a <<r:.1f>> times larger uptake constant (the inverse square of the particle diameter, Table 2) changes the conversion by at most <<d:.1f>> points. In Fig. 8 the enhancement is highest at <<t8:.1f>> °C; "
    "here the peak enhancement after the first 30 s rises with temperature from <<p1:.0f>> % at <<t1:.0f>> °C to <<p2:.0f>> % at <<t2:.1f>> °C, with the wall coefficient of Eqs. 10 and 11 and activity <<a:.2f>> "
    "(without that limit of 30 s it is <<q1:.0f>> to <<q2:.0f>> %).",
    r=K_SMALL / 0.2, d=DX_SMALL, t8=float(_f8.idxmax()), p1=PEAK[0], t1=TEMPS[0], p2=PEAK[-1], t2=TEMPS[-1], a=ACT, q1=min(PEAK0), q2=max(PEAK0))
for _s in ("printed", "lines"):
    _v = [COND[f"{_s}_{n}"]["share"] for n in ("p308", "s3", "p721", "tau5p37", "tau17p89", "s2")]
    assert _v[0] < _v[1] < _v[2] and _v[3] < _v[1] < _v[4] and _v[5] > _v[1] > COND[_s]["share"]

# %%
print("effect of the CHOSEN inputs on the share, k = 0.2 1/s, 30 cells: the four input sets (U0 in W/(m2 K), activity)")
print(f"  {'':<66}" + "".join(f"{u:>6d}, {a:<4.2f}" for u, a in SETS))
for n, v in REF_SHARE.items():
    print(f"  {n:<66}" + "".join(f"{x:12.3f}" for x in v))
say("The last two rows matter. The paper's bed without sorbent held silicon carbide, about three times the catalyst mass (p. 3931), and Table 2 prints for the bed without sorbent ($\\rho_{b(ad)}$ = 0) the catalyst alone, <<c:.0f>> kg/m³, against "
    "<<e:.0f>> kg/m³ of solids with sorbent. Neither Table 2 nor the notation gives the total density of Eq. 8. Beds that differ in stored heat differ in conversion while they cool, so the difference of two such beds is not only an effect of the uptake: the shares run from <<a:.2f>> to <<b:.2f>>, "
    "against <<a0:.2f>> to <<b0:.2f>> for equal beds. The page compares beds of equal heat capacity; the section \"The published curves\" shows that the authors' own calculated Fig. 5 for the bed without uptake goes with equal beds. "
    "With the reaction heats at 700 K the lowest share is <<h:.3f>>.",
    c=M.RHO_CAT, e=M.RHO_CAT + M.RHO_SORB, a=min(UNEQUAL), b=max(UNEQUAL), a0=min(_rows[0]), b0=max(_rows[0]), h=min(HEATS_SHARE))

# %% [markdown]
# ### The limit for an infinitely fast catalyst
#
# Let reaction and uptake be at equilibrium everywhere, at one temperature and pressure, without dispersion. Then all states of the gas between the feed end and the clean end lie on one curve: the load $q$
# against $s$, the carbon still in the gas per methane fed. A state leaves the bed at a time proportional to $dq/ds$ on the lower convex envelope of that curve, as in the theory of chromatographic
# fronts, and the share follows without a bed simulation (`share_limit`). The capacity $m$ cancels; the affinity $b$ does not. With a very large affinity the limit is one minus the equilibrium conversion without
# sorbent: that part of the CO2 is made anyway (values below).

# %%
FAST_CASES = {"limit bed": M.FAST_PLUG, "activity 10": replace(M.FAST_PLUG, activity=10.0),
              "not isothermal": replace(M.FAST_PLUG, isothermal=False), "not isothermal, U0 10": replace(M.FAST_PLUG, isothermal=False, U0=10.0)}
_c, _f = (M.run_accounts(list(FAST_CASES.values()), KIN, n) for n in (60, 120))
FAST = dict(zip(FAST_CASES, (r["share"] for r in M.extrapolated(_c, _f))))
FEEDS = [(BASE.T, 6.0, 445.7)] + [(728.15, r, 445.72) for r in (2.0, 3.0, 4.0, 5.0, 6.0)] + [(730.65, 3.0, p) for p in (308.0, 583.68, 721.5)] + [(t + 273.15, 3.0, 445.72) for t in (428.0, 467.5)]
LIMITS = [M.share_limit(*f) for f in FEEDS]
X_EQ = M.equilibrium(BASE.T, BASE.ratio, BASE.P)[0]
LIMIT_CAP, LIMIT_B1000, LIMIT_B10 = 1 - X_EQ, M.share_limit(b=2.36e-1), M.share_limit(b=2.36e-3)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")          # 600 C is outside the range of the isotherm, on purpose
    LIMIT_600, LIMIT_500, LIMIT_600_B = M.share_limit(873.15), M.share_limit(773.15), M.share_limit(873.15, b=2.36e-3)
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
say("The limit is <<a:.3f>> for the base feed and <<b:.2f>> to <<c:.2f>> for the paper's feeds. It belongs to a feed, a temperature, a pressure and an affinity. With ten times the affinity it is <<e:.2f>>, and it cannot pass one minus the equilibrium "
    "conversion without sorbent, <<g:.2f>> for the base feed (with 1000 times the affinity <<g2:.3f>>). At 600 °C that conversion is so high that the limit is <<d:.2f>>, and a larger affinity does not raise it (ten times the affinity: <<d2:.2f>>). "
    "Of the <<m:.0f>> points that the limit lacks to 100 %, <<q1:.0f>> are methane that reacts without sorbent too and <<q2:.0f>> are the isotherm. "
    "A second route is the bed model itself with activity 1000, $k$ = 20 1/s, constant temperature and hardly any dispersion: <<f:.3f>> (60 and 120 cells, extrapolated). The limit is for one temperature: the same bed without the constant temperature, "
    "with the wall coefficient of Eqs. 10 and 11, gives <<n1:.2f>> and with $U_0$ = 10 W/(m² K) <<n2:.2f>>.",
    a=LIMIT, b=min(LIMITS), c=max(LIMITS), d=LIMIT_600, d2=LIMIT_600_B, e=LIMIT_B10, g=LIMIT_CAP, g2=LIMIT_B1000, m=100 * (1 - LIMIT), q1=100 * X_EQ, q2=100 * (LIMIT_CAP - LIMIT),
    f=FAST["limit bed"], n1=FAST["not isothermal"], n2=FAST["not isothermal, U0 10"])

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
_a417 = [SHARE[sk] for sk in KEYS if sk[0][1] == ACT]
_a1 = [SHARE[sk] for sk in KEYS if sk[0][1] == 1.0]
assert min(MEAS.values()) < min(_a417) and max(_a417) < max(MEAS.values()) and max(_a1) < min(MEAS.values())


def _clock_shift(target):
    """Clock difference (s) between the two runs at which the measured share equals ``target`` (root of the share over the shift)."""
    roots = find_roots(lambda t: (lambda e: e / RUN.held(e))(_e0 - t * _lost) - target, 0.0, 20.0)["roots"]
    assert len(roots) == 1
    return roots[0]


SHIFT_NEEDED = (_clock_shift(max(_a1)), _clock_shift(min(_a1)))
_d = RUN.x1 - RUN.x0 - RUN.offset                                    # difference of the two conversions at the sample times, as in extra_pointwise
_d[0] = 0.0
BEFORE2 = M.area_to(RUN.t0, _d, RUN.t0[2]) / M.area_to(RUN.t0, _d, 9.2)
assert BEFORE2 > 0.5
TAU_GAS = M.EPS_T * M.VOLUME / (BASE.F * (1 + BASE.ratio) * M.R * BASE.T / (BASE.P * 1e3))
say("The one run with both curves (Figs. 2 and 3) gives a share between about 0.2 and 0.5 (<<lo:.2f>> to <<hi:.2f>> in the table). The range is wide because <<pre:.0f>> % of the extra methane lies before the second sample, so the clocks matter: a difference of 7 s between the clocks of the two runs moves the share by "
    "<<d:.2f>>, and the paper plots the same samples at times that differ by <<a:.0f>> to <<b:.0f>> s between its two figures. The paper calls the residence time of methane negligible, typically less than 0.2 s (p. 3931); "
    "in this page's model it is <<tg:.1f>> s (total voidage <<ev:.2f>>, the feed at <<tf:.0f>> °C and <<pf:.1f>> kPa). The shifts of 7 s and 10 s are CHOSEN. "
    "The calculated shares with activity <<ac:.2f>> (<<l4:.2f>> to <<h4:.2f>>) lie inside this range, those with activity 1 (<<l1:.2f>> to <<h1:.2f>>) below it. This does not settle the activity: a clock difference of <<s1:.1f>> to <<s2:.1f>> s "
    "between the runs instead of 10 s would reach them, and the paper's bed without sorbent held silicon carbide, which the calculation does not copy.",
    lo=min(MEAS.values()), hi=max(MEAS.values()), pre=100 * BEFORE2, d=MEAS["meas_as_plotted"] - MEAS["meas_shift_7s"], a=min(map(min, _shift)), b=max(map(max, _shift)), tg=TAU_GAS, ev=M.EPS_T, tf=BASE.T - 273.15, pf=BASE.P,
    ac=ACT, l4=min(_a417), h4=max(_a417), l1=min(_a1), h1=max(_a1), s1=SHIFT_NEEDED[0], s2=SHIFT_NEEDED[1])
ENDS = {}
for _fig, _key, (_a, _b), (_x, _m, _c) in ((7, "ratio", "12", ("r", "m", "c")), (9, "P", "34", ("p", "m", "c"))):
    _i = sorted((i for i, q in enumerate(CURVES) if q["figure"] == _fig), key=lambda i: CURVES[i]["case"][_key])
    for _n, _s, _j in ((_a, "1", _i[0]), (_b, "2", _i[-1])):
        ENDS |= {_x + _s: float(CURVES[_j]["case"][_key]), _m + _n: float(MEAS69[_j]), _c + _n: float(CALC69[_j])}
say("**The other measured curves.** Figs. 6 to 9 have no CO2 curve. Enhancement times the printed steady conversion, over the load of the isotherm on 14.8 g, gives a share of <<lo:.2f>> to <<hi:.2f>> for <<m:d>> curves. "
    "The enhancement is integrated over the first 5 min, with the conversion without sorbent taken as steady from the start and the whole bed as loaded at the outlet CO2 pressure. One run (<<ts:.1f>> g h/mol, ratio 3, 445.72 kPa) is drawn in three of the figures, "
    "so the <<m:d>> curves are <<r:d>> runs. A run counts as above when its measured share, made again with every enhancement point lowered by the reading error of the sidecar (<<e1:.0f>> points, <<e8:.0f>> in Fig. 8), still lies above the "
    "calculated share in every figure where it is drawn, and as below in the same way with the points raised. In <<n:d>> of the <<r:d>> runs the measured share is larger than the calculated one by more than the reading error "
    "and in <<nb:d>> it is smaller by more, against the model with the wall coefficient of Eqs. 10 and 11 and activity <<a:.2f>> (30 and 60 cells, extrapolated). The measured shares also change more with the feed: from the lowest to the highest steam ratio of Fig. 7 (<<r1:.0f>> to <<r2:.0f>>) they go from <<m1:.2f>> to <<m2:.2f>>, the calculated ones from <<c1:.2f>> to <<c2:.2f>>; "
    "from the lowest to the highest pressure of Fig. 9 (<<p1:.0f>> to <<p2:.0f>> kPa) from <<m3:.2f>> to <<m4:.2f>>, the calculated ones from <<c3:.2f>> to <<c4:.2f>>. The doubt about the clocks applies here too; why the shares differ is not established.",
    lo=MEAS69.min(), hi=MEAS69.max(), m=len(CURVES), r=len(RUNS), n=N_ABOVE, nb=N_BELOW, a=ACT, ts=M.TAU, e1=M.READING_ERROR, e8=M.READING_ERROR_FIG8, **ENDS)
say("How the numbers are made: extra = $F\\int(X-X_0)dt$ over the points of Fig. 3, less their mean difference over the last three points; the CO2 that the bed without sorbent lets out in the meantime = $X_0F$ (printed $X_0$ = 23.98 %) times the difference of the mean delays of the two CO2 curves. The definition of "
    "the conversion is not printed; the first sample without sorbent reads <<x:.0f>> %, above the equilibrium of <<q:.0f>> %. As digitised (reading error 0.01 per fraction), the mean dry fractions after 3.3 min add up to <<s1:.2f>> and <<s2:.2f>>, and the mean steady CO2 and CH4 "
    "give a conversion of <<x1:.0f>> and <<x2:.0f>> % by reaction (II), where the caption of Fig. 4 prints <<x0:.2f>> %.", x=RUN.x0[1], q=100 * M.equilibrium(BASE.T, 6.0, 445.7)[0], s1=_sum[0], s2=_sum[1], x1=100 * _x2[0], x2=100 * _x2[1], x0=100 * RUN.X0)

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


RMS, WORST = {}, {}
for j, n in enumerate(SET5):
    for run in ("without", "with"):
        q = D5[D5.run == run]
        _d = np.array([np.interp(w.z_m, Z5, profile(n, w.t_s, run)) - w.T_K for w in q.itertuples()])
        RMS[n, run] = float(np.sqrt(np.mean(_d**2)))
        _w = int(np.argmax(np.abs(_d)))
        WORST[n, run] = (float(abs(_d[_w])), float(q.z_m.iloc[_w]), float(q.t_s.iloc[_w]))
    _x = [np.interp(LINE4.t_min * 60, R5["t"], R5["X"][:, i]) for i in (j, j + len(SET5))]
    RMS[n, "fig4"] = float(np.sqrt(np.mean((100 * (_x[0] / _x[1] - 1) - LINE4.E_pct) ** 2)))
print("rms distance to the authors' calculated curves   Fig. 5 without, with uptake (K)   Fig. 4 to 5 min (points of E)")
for n in SET5:
    print(f"  {n:<20}                              {RMS[n, 'without']:6.1f}  {RMS[n, 'with']:6.1f}                    {RMS[n, 'fig4']:6.1f}")
# The bed without uptake of Fig. 5 (U0 10, activity 4.17) with the solids of an equal bed, of the text (silicon carbide) and of Table 2 (30 cells)
_bare = [replace(SET5["U0 10, activity"], rho_heat_bare=v).without() for v in (None, _SOLIDS_TEXT, M.RHO_CAT)]
B30 = M.Beds(_bare, KIN, 30)
R30 = B30.run(300.0, at=(20.0, 60.0, 120.0, 180.0, 300.0))
Z30 = np.r_[0.0, B30.z, M.L_R]


def rms_bare(j):
    """rms distance (K) of bare bed ``j`` to the authors' calculated temperatures of Fig. 5 without uptake."""
    q = D5[D5.run == "without"]
    return float(np.sqrt(np.mean([(np.interp(w.z_m, Z30, np.r_[735.0, R30["T_at"][float(w.t_s)][:, j], R30["T_at"][float(w.t_s)][-1, j]]) - w.T_K) ** 2
                                  for w in q.itertuples()])))


RMS_BARE = [rms_bare(j) for j in range(3)]
LAST = D5[(D5.run == "without") & (D5.t_s == 300)]
Z_L, T_L = np.r_[0.0, LAST.z_m], np.r_[735.0, LAST.T_K]
U_NEED = {(x, lit): M.wall_from_profile(Z_L, T_L, x, literal=lit) for x in (0.204, 0.2398) for lit in (False, True)}
U_BACK = M.wall_from_profile(Z_L, np.interp(Z_L, Z5, profile("printed", 300, "without")), R5["X"][-1, len(SET5)])
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1), sharey=True)
for x, n, lab in zip(ax, ("printed", "U0 10, activity"), (f"$U_0$ = {U_PRINTED:.0f} W/(m² K), activity 1", f"$U_0$ = 10 W/(m² K), activity {ACT}")):
    for i, t in enumerate((20, 60, 120, 300)):
        q = D5[(D5.run == "without") & (D5.t_s == t)]
        x.plot(q.z_m, q.T_K, "o", color=f"C{i}", ms=4)
        x.plot(Z5, profile(n, t, "without"), color=f"C{i}", label=f"{t} s")
    x.set(xlabel="distance from the inlet, m", title=lab)
ax[0].set_ylabel("temperature, K")
ax[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="bed without uptake\nlines: this page\npoints: Fig. 5", fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("With the constants of Table 2, the rates of Xu and Froment and the wall coefficient of Eqs. 10 and 11 (<<u:.0f>> W/(m² K) at this flow) our model does not return the calculated temperatures of Fig. 5: at 300 s the outlet is at <<t:.0f>> K, where the figure shows <<f:.0f>> K. A heat balance over the "
    "figure's own curve, without any kinetics, needs about <<lo:.0f>> to <<hi:.0f>> W/(m² K); Eqs. 10 and 11 give <<rlo:.0f>> to <<rhi:.0f>> times as much. The paper does not print the value it used, and we did not find the reason for the difference. We therefore repeat every result with $U_0$ = 10 W/(m² K); with <<a:.2f>> times the activity as well, the curves of Fig. 5 come "
    "back with an rms distance of <<r0:.1f>> K without and <<r1:.1f>> K with uptake (largest distance <<m:.1f>> K, at <<z:.2f>> m and <<tt:.0f>> s), against <<p0:.0f>> and <<p1:.0f>> K for the printed constants.",
    u=U_PRINTED, t=profile("printed", 300, "without")[-1], f=T_L[-1], lo=min(U_NEED.values()), hi=max(U_NEED.values()), rlo=U_PRINTED / max(U_NEED.values()), rhi=U_PRINTED / min(U_NEED.values()), a=ACT,
    r0=RMS["U0 10, activity", "without"], r1=RMS["U0 10, activity", "with"], m=max(WORST["U0 10, activity", w][0] for w in ("without", "with")),
    z=max((WORST["U0 10, activity", w] for w in ("without", "with")))[1], tt=max((WORST["U0 10, activity", w] for w in ("without", "with")))[2], p0=RMS["printed", "without"], p1=RMS["printed", "with"])
say("Both runs start at 735 K here, as Fig. 5 does (its caption says 450 °C). The heat balance takes a conversion of 20.4 to 23.98 % by reaction (II), gas heat with the mean flow or as the printed Eq. 8 has it, and a straight line from 735 K at the inlet to the first point. The same balance over the page's own profile "
    "with the printed constants returns <<b:.0f>> W/(m² K) for the <<u:.0f>> that went in. Eq. 10 is printed for Reynolds numbers of 20 to 7600 (p. 3933) and the run has <<re:.1f>>; the paper adds Eq. 11 for that reason. "
    "$U_0$ = 10 W/(m² K) is a round value inside the window that Fig. 5 asks for and <<a:.2f>> a product of printed factors; neither was optimised, and the agreement with Fig. 5 is therefore no independent test of the wall coefficient.",
    b=U_BACK, u=U_PRINTED, re=RE, a=ACT)
say("**The comparison bed against Fig. 5.** The authors' calculated temperatures for the bed without uptake are returned with an rms distance of <<r0:.1f>> K by a bed of the same heat capacity as the bed with sorbent, <<r1:.1f>> K by a bed with the solids of the text "
    "(silicon carbide, <<s1:.0f>> kg/m³) and <<r2:.1f>> K by one with the solids of Table 2 (catalyst only, <<s2:.0f>> kg/m³); 30 cells, $U_0$ = 10 W/(m² K), activity <<a:.2f>>. Their calculated bed without uptake cools like an equal bed.",
    r0=RMS_BARE[0], r1=RMS_BARE[1], r2=RMS_BARE[2], s1=_SOLIDS_TEXT, s2=M.RHO_CAT, a=ACT)
# Eq. 8 with the flow term as printed (30 cells, k = 0.2 1/s), the four input sets
FLOW = [r["share"] for r in M.run_accounts([replace(c, printed_flow=True) for c in SETS.values()], KIN, 30)]
print("share with the flow term of the page and as printed in Eq. 8, k = 0.2 1/s, 30 cells: input set (U0, activity), page, Eq. 8 as printed")
for (u, a), x, y in zip(SETS, REF_SHARE["CHOSEN values (equal heat capacity of the two beds)"], FLOW):
    print(f"  {u:4d}, {a:4.2f}   {x:.3f}   {y:.3f}")
say("**Eq. 8 as printed.** For a constant $C_{pg}$ the printed flow term $\\partial(\\rho_g u C_{pg}T)/\\partial z$ takes $C_{pg}T$ = <<c:.0f>> kJ out of the heat balance for every mole of gas that the reaction makes; the page has $C_{pg}N\\,\\partial T/\\partial z$. "
    "With the printed form the shares of the four input sets are <<a:.2f>> to <<b:.2f>> (pairs above), where the page gives <<a0:.2f>> to <<b0:.2f>>.",
    c=M.C_PG * BASE.T / 1e3, a=min(FLOW), b=max(FLOW), a0=min(REF_SHARE["CHOSEN values (equal heat capacity of the two beds)"]), b0=max(REF_SHARE["CHOSEN values (equal heat capacity of the two beds)"]))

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
claims.value("n3_slow_min", min(SLOW4), rtol=0.05, note="relative change of the share, sorbent x 2, k = 0.01 1/s, four input sets, 30 cells")
claims.value("n3_slow_max", max(SLOW4), rtol=0.05, note="the same runs")
claims.bound("n3_hydrogen_ratio_min", min(H2_RATIO.values()), min=1.9, **CHOSEN, note="extra hydrogen, sorbent x 2")
claims.bound("n3_hydrogen_ratio_max", max(H2_RATIO.values()), max=2.1, **CHOSEN, note="extra hydrogen, sorbent x 2")
claims.bound("n4_catalyst_change", min(D_CAT.values()), min=0.13, **CHOSEN, note="relative change of the share, catalyst x 2, twelve runs")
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
claims.bound("n8_swap_largest", max(D_ADD["swap"].values()), max=-0.10, **CHOSEN, note="relative change of the share, 10 % more sorbent in place of catalyst, k 0.2 1/s, four input sets")
claims.value("n9_long_min", min(D_ADD["long"].values()), rtol=0.05, note="twice the sorbent, same catalyst, wall exchange doubled; k 0.2 1/s, four input sets")
claims.value("n9_long_max", max(D_ADD["long"].values()), rtol=0.05, note="the same runs")
claims.value("n11_cap", LIMIT_CAP, rtol=1e-3, note="one minus the equilibrium conversion without sorbent, base feed")
claims.value("n11_missing_eq", 100 * X_EQ, rtol=0.02, unit="points", note="points that the limit lacks to 100 % because methane reacts without sorbent too")
claims.value("n11_missing_iso", 100 * (LIMIT_CAP - LIMIT), rtol=0.03, unit="points", note="points that the limit lacks to the cap, the isotherm")
claims.bound("n11_limit_large_b", abs(LIMIT_B1000 / LIMIT_CAP - 1), max=0.01, basis="theory", note="share_limit with 1000 times the affinity against one minus the equilibrium conversion")
claims.value("n12_meas_min", MEAS69.min(), rtol=0.01, note="DIGITISED, Figs. 6 to 9")
claims.value("n12_meas_max", MEAS69.max(), rtol=0.01, note="DIGITISED, Figs. 6 to 9")
claims.exact("n12_runs", len(RUNS), structural=True, note="runs of Figs. 6 to 9 with a steady conversion printed in the caption; curves with the same feed, steam ratio and pressure and temperatures within 5 K are one run")
claims.count("n12_above_clear", GAP_ABOVE, 0.0, min_margin=0.005, relative=False, note="runs whose measured share, with every enhancement point lowered by the reading error, lies above the calculated share in every figure where it is drawn; wall coefficient of Eqs. 10 and 11, activity 4.17, 30 and 60 cells")
claims.count("n12_below_clear", GAP_BELOW, 0.0, min_margin=0.005, relative=False, note="runs whose measured share, with every enhancement point raised by the reading error, lies below the calculated share in every figure where it is drawn")
claims.value("n13_unequal_min", min(UNEQUAL), rtol=0.02, note="bare bed with the solids of the text or of Table 2, four input sets, 30 cells")
claims.value("n13_unequal_max", max(UNEQUAL), rtol=0.02, note="the same runs")
claims.value("n13_heats_min", min(HEATS_SHARE), rtol=0.02, note="reaction heats at 700 K, four input sets, 30 cells")
claims.value("n13_rms_equal", RMS_BARE[0], rtol=0.05, unit="K", note="Fig. 5 without uptake, equal beds, 30 cells")
claims.value("n13_rms_sic", RMS_BARE[1], rtol=0.05, unit="K", note="Fig. 5 without uptake, bare bed with the solids of the text, 30 cells")
claims.value("n13_rms_cat", RMS_BARE[2], rtol=0.05, unit="K", note="Fig. 5 without uptake, bare bed with the solids of Table 2, 30 cells")
claims.value("n7_wall_printed", U_PRINTED, rtol=0.01, unit="W/(m2 K)")
claims.value("n7_ratio_min", U_PRINTED / max(U_NEED.values()), rtol=0.03, note="Eqs. 10 and 11 over the highest wall coefficient that Fig. 5 asks for")
claims.value("n7_ratio_max", U_PRINTED / min(U_NEED.values()), rtol=0.03, note="Eqs. 10 and 11 over the lowest wall coefficient that Fig. 5 asks for")
claims.value("n14_a417_min", min(_a417), rtol=0.02, note="calculated shares with activity 4.17, k 0.1 to 1 1/s, printed and 10 W/(m2 K) wall")
claims.value("n14_a417_max", max(_a417), rtol=0.02, note="the same")
claims.value("n14_a1_min", min(_a1), rtol=0.02, note="calculated shares with activity 1")
claims.value("n14_a1_max", max(_a1), rtol=0.02, note="the same")
claims.value("n14_shift_lo", SHIFT_NEEDED[0], rtol=0.05, unit="s", note="clock difference at which the measured share equals the highest share with activity 1")
claims.value("n14_shift_hi", SHIFT_NEEDED[1], rtol=0.05, unit="s", note="clock difference at which the measured share equals the lowest share with activity 1")

ROWS = ["wall term times 1 - sqrt(dz/L)", "activity 0.5", "activity 200, k 20 1/s, isothermal", "catalyst doubled in every run", "uptake constant 0.01 1/s",
        "catalyst doubled where the sorbent should be", "activity 200 to 400, k 20 1/s, isothermal", "affinity b x 10", "500 C instead of 600 C",
        "activity 10 instead of 1000 in the bed", "heat balance over the page's profile with printed constants", "wall coefficient 10 in the printed set, activity 1",
        "wall coefficient of Eqs. 10 and 11 in the redrawn set", "steady conversion 0.20 instead of 0.2398",
        "paper's E(t) at the moment of 5 % slip instead of the integrals", "equilibrium conversion at 500 C instead of 450 C", "sorbent added without taking catalyst out",
        "wall exchange not doubled with the doubled sorbent", "uptake constant 0.2 1/s in the slow-uptake runs", "sensitivity: sorbent mass 17.0 g of Table 2 in the measured shares of Figs. 6 to 9",
        "sensitivity: equal heat capacity of the two beds in the unequal rows", "sensitivity: reaction heats at 298 K instead of 700 K",
        "sensitivity: bare bed with the solids of the text in the Fig. 5 comparison", "sensitivity: equal beds in the Fig. 5 comparison"]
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
_c417 = [RES[(*sk, "catalyst")]["share"] for sk in KEYS if sk[0][1] == ACT]
_c1 = [RES[(*sk, "catalyst")]["share"] for sk in KEYS if sk[0][1] == 1.0]
claims.breaks(_r, "n14_a417_min", min(_c417))
claims.breaks(_r, "n14_a417_max", max(_c417))
claims.breaks(_r, "n14_a1_min", min(_c1))
claims.breaks(_r, "n14_a1_max", max(_c1))
claims.breaks(_r, "n14_shift_lo", _clock_shift(max(_c1)))
claims.breaks(_r, "n14_shift_hi", _clock_shift(min(_c1)))
_r = next(_n)
claims.breaks(_r, "n3_sorbent_change", abs(SLOW_CHANGE))
claims.breaks(_r, "n3_hydrogen_ratio_max", R_SLOW[1]["extra"] * R_SLOW[1]["H2_per_extra"] / R_SLOW[0]["extra"] / R_SLOW[0]["H2_per_extra"])
_r = next(_n)
_h = [(1 + change(*sk, "catalyst", "extra")) * RES[(*sk, "catalyst")]["H2_per_extra"] / RES[(*sk, "base")]["H2_per_extra"] for sk in KEYS]
claims.breaks(_r, "n3_hydrogen_ratio_min", min(_h))
claims.breaks(_r, "n3_sorbent_change", max(D_CAT.values()))
_r = next(_n)
for name in ("n4_catalyst_change", "n4_far_catalyst_change"):
    claims.breaks(_r, name, R_KNOCK[1] / R_KNOCK[0] - 1)
_r = next(_n)
claims.breaks(_r, "n5_limit", LIMIT_B10)
claims.breaks(_r, "n11_missing_iso", 100 * (LIMIT_CAP - LIMIT_B10))
claims.breaks(_r, "n11_limit_large_b", abs(LIMIT_B10 / LIMIT_CAP - 1))
_b10 = [M.share_limit(*f, b=2.36e-3) for f in FEEDS]
claims.breaks(_r, "n5_limit_feeds_min", min(_b10))
claims.breaks(_r, "n5_limit_feeds_max", max(_b10))
claims.breaks(next(_n), "n5_limit_600C", LIMIT_500)
claims.breaks(next(_n), "n5_bed_against_limit", abs(FAST["activity 10"] / LIMIT - 1))
_r = next(_n)
claims.breaks(_r, "n7_wall_max", U_BACK)
claims.breaks(_r, "n7_wall_min", U_BACK)
claims.breaks(_r, "n7_ratio_min", U_PRINTED / U_BACK)
claims.breaks(_r, "n7_ratio_max", U_PRINTED / U_BACK)
_r = next(_n)
claims.breaks(_r, "n7_wall_printed", M.Case(U0=10.0).wall)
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
claims.breaks(next(_n), "n6_rule_gap", max(abs(RES[s, 0.2, "base"]["rule5_moment"] / RES[s, 0.2, "base"]["share5"] - 1) for s in SETS))
_x500 = M.equilibrium(773.15, BASE.ratio, BASE.P)[0]
_r = next(_n)
claims.breaks(_r, "n11_cap", 1 - _x500)
claims.breaks(_r, "n11_missing_eq", 100 * _x500)
claims.breaks(next(_n), "n8_swap_largest", max(D_ADD["plus"].values()))
_r = next(_n)
claims.breaks(_r, "n9_long_min", min(D_SORB[s, 0.2] for s in SETS))
claims.breaks(_r, "n9_long_max", max(D_SORB[s, 0.2] for s in SETS))
_r = next(_n)
_fast4 = sorbent_change_at(0.2, 3000.0)
claims.breaks(_r, "n3_slow_min", min(_fast4))
claims.breaks(_r, "n3_slow_max", max(_fast4))
_r = next(_n)
_m17 = np.array([q["share_low"] for q in M.fig69_curves(D69, sorbent_g=1e3 * M.RHO_SORB * M.VOLUME)])
claims.breaks(_r, "n12_meas_min", _m17.min())
claims.breaks(_r, "n12_meas_max", _m17.max())
_, _ga, _gb = M.runs_against_model(D69, CALC69, sorbent_g=1e3 * M.RHO_SORB * M.VOLUME)
claims.breaks(_r, "n12_above_clear", int(np.sum(_ga > 0)))
claims.breaks(_r, "n12_below_clear", int(np.sum(_gb > 0)))
_r = next(_n)
claims.breaks(_r, "n13_unequal_min", min(_rows[0]))
claims.breaks(_r, "n13_unequal_max", max(_rows[0]))
claims.breaks(next(_n), "n13_heats_min", min(_rows[0]))
claims.breaks(next(_n), "n13_rms_equal", RMS_BARE[1])
_r = next(_n)
claims.breaks(_r, "n13_rms_sic", RMS_BARE[0])
claims.breaks(_r, "n13_rms_cat", RMS_BARE[0])

# %%
print("defect or other input -> value of the claim it fails")
for r, name, x in (("activity 0.5", "n2_share_min", COND["printed_act0p5"]["share"]), ("fast and isothermal", "n2_share_max", R_KNOCK[0]),
                   ("uptake 0.01 1/s", "n3_sorbent_change", abs(SLOW_CHANGE)), ("E(t) at one moment", "n6_rule_gap", max(abs(RES[s, 0.2, "base"]["rule5_moment"] / RES[s, 0.2, "base"]["share5"] - 1) for s in SETS)),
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
#   methane and for masses or rates that are not positive, and warns outside 673 to 753 K, where the companion paper measured the isotherm, and for a pressure or a methane feed outside the range of the paper's runs (a pressure in bar or a feed in mol/min lands there). Units: `F_CH4` in mol/s, `T` in K, `P` in kPa, `U0` in W/(m² K) (`None` for Eqs. 10 and 11), `k` in 1/s, `t_end` in s, `m` in mol/kg, `b` in 1/Pa. `activity` is 1 for the reference catalyst of Xu and Froment and 2.246 for their fresh one. "Not full" means that the outlet CO2 is below 99 % of the bed without uptake or that more than 0.5 % of the final
#   load is taken up in the last tenth of the time. Twice the sorbent needs twice the end time. The function does not check that the solids fit: the paper's 7.2 g of catalyst and 14.8 g of sorbent fill the tube.
# - **The limit:** `share_limit(T, ratio, P, b)`. It assumes one temperature and one pressure; a real bed cools. It stops with an error for fewer than two steam per methane.
# - **Another sorbent:** pass its `m` and `b`. A larger affinity `b` raises the limit up to one minus the equilibrium conversion without sorbent (printed in the section on the limit for the base feed; at 600 °C it raises nothing), a larger `m` does not; this page did not look at how hard such a sorbent is to clean.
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
