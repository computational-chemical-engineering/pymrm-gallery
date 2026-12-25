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
# title: "Coker, Freeman and Fleming (1998): stage count and dew point in a hollow-fibre module"
# description: "The paper computes a membrane module as a row of mixed stages and gives a rule for their number. For drying air the rule gives 100 stages, which is fine enough for the nitrogen purity but too coarse for the dew point: at a water permeance of 1,000 GPU they ask for 8 to 9 % more membrane area than plug flow to reach -40 °C (over ice, at the residue pressure)."
# categories: [sec:H, struct:S7, struct:S10, tier:T1, data:tier2, phase:gas]
# date: 2026-12-24
# ---
#
# # Coker, Freeman and Fleming (1998): stage count and dew point in a hollow-fibre module
#
# **Catalog ID:** `H2.2` · **Structures:** `S7` (two coupled 1-D streams), `S10` (bore pressure solved together with the flows) · **Tier:** T1
#
# **Coker, Freeman and Fleming (1998) compute a hollow-fibre membrane module as a row of mixed stages and give a
# rule for their number. For their air-drying runs the rule gives 100, which is fine enough for the nitrogen purity
# but too coarse for the dew point: at a water permeance of 1,000 GPU, without purge and with up to 10 % purge, those stages ask for 8
# to 9 % more membrane area than plug flow to reach a dew point of -40 °C (over ice, at the residue pressure), and for
# only 0.3 to 0.4 % more to reach 86 % nitrogen. The rule limits the change of mole fraction per stage, not of its
# logarithm, and for a trace component such as water the dew point follows the logarithm. The authors suggest a limit
# relative to the feed fraction themselves, which works if it is small; a second-order scheme needs far fewer cells. The
# comparison is between simulations, and plug flow is the ideal: concentration polarisation and uneven flow would make
# a real module wetter.**
#
# The areas are per unit of feed; per unit of dry product the extra area for -40 °C is about 10 %. The dew-point
# definition is the page's choice: over liquid water or at 1 bar the 8 to 9 % become 5.7 to 8.6 %, at 350 GPU 5.9 to
# 6.4 % (see Results). All other areas above are for a
# water permeance of 1,000 GPU (1 GPU = $3.346\times10^{-13}$ kmol/(m² s Pa)); the two computed dew points below are at exactly
# 86 % nitrogen. Simulations are compared with simulations: the paper prints no measurement and neither does this page.
#
# - At 86 % nitrogen without purge the dew point is -49 °C on 100 stages and -62 °C in plug flow.
# - The paper prints -41.6 °C without purge and -89.7 °C with 10 % purge at 86 % nitrogen (p. 1297). Both are nearer
#   to 100 stages than to plug flow, also when the purity is lower by the 0.5 points that the rounding of the label
#   allows; for the two values at 350 GPU that is not so (see Results). The first is 7.5 K off at exactly 86 %. On 100
#   stages a purity within the rounding of the label would remove that miss; the paper does not print the purity more
#   precisely, so the cause is not established.
# - The authors write that a smaller change per stage "never significantly changed the computed compositions, flow
#   rates, or pressures" (p. 1293). In mole fraction that holds here: over the runs of their Figure 10 the water
#   fraction differs by at most 8.0e-5 between 100 stages and plug flow. The dew point follows its logarithm.
# - They also name the other choice themselves: to set the change per stage "to a fraction of the feed composition
#   rather than an absolute number" (p. 1294).
# - Plug flow is an assumption of the paper (p. 1290), not a measured module. Mass-transfer limits and uneven shell
#   flow would make a real module wetter (p. 1297 says they lower the efficiency of removing water, and offers its runs
#   with a water permeance of 350 GPU as a rough guide).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H2.2-coker-hollow-fibre-stage-count"  # equals the page directory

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
import re
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A hollow-fibre module separates air because oxygen, carbon dioxide and above all water pass the fibre wall faster
# than nitrogen. The gas that stays behind, the residue, is dry and rich in nitrogen. Part of it can be led back along
# the other side of the wall as a purge, which carries the water away and dries the product further.
#
# Coker, Freeman and Fleming wanted a solver that copes with many components, counter-current flow and very high
# permeate recovery, a case in which their own tests with shooting methods did not converge (p. 1298). They cut the module into $N$ mixed
# stages and note that this is "formally equivalent to using first-order finite differences" (p. 1291). So $N$ is a
# grid, and the question of this page is what the grid costs: in nitrogen purity, in dew point and in membrane area.

# %% [markdown]
# ## The published model
#
# Stage $k=1$ is the residue end, $k=N$ the feed end. Residue flows $l_{j,k}=x_{j,k}L_k$ move towards $k=1$, permeate
# flows $v_{j,k}=y_{j,k}V_k$ towards $k=N$. Balance and permeation on each stage (Eqs. 6 to 8, p. 1292):
#
# $$l_{j,k+1}-l_{j,k}+v_{j,k-1}-v_{j,k}=0,\qquad
#   l_{j,k+1}-l_{j,k}=Q_j\,\Delta A\,(P_{L,k}x_{j,k}-P_V y_{j,k}).$$
#
# The feed runs through the bore and loses pressure by the Hagen-Poiseuille law (Eq. 21, p. 1293, in its bore-feed form):
#
# $$P_{L,k+1}-P_{L,k}=\frac{8\mu}{\pi R_i^4}\,\frac{L_k}{N_f}\,\frac{RT}{P_{L,k}}\,\Delta z .$$
#
# The number of stages follows from the largest value, over the gases, of Eq. 22 (p. 1293), "rounded up to the nearest 100 stages":
#
# $$N=\frac{A\,(1-x_{F_j}+\Delta x_{max})\,Q_jP_Fx_{F_j}}{F\,\Delta x_{max}},\qquad \Delta x_{max}=0.005 .$$
#
# At the feed end the residue flows are the feed and the pressure is $P_F$. At the residue end a fraction $s$ of the
# residue enters the permeate as purge: "A purge level of 10% implies that 10% of the residue gas exiting the module is
# introduced into the permeate stream" (p. 1295). The recovery $R'/F$ is the residue that is left after the purge has been
# taken out, over the feed; the page calls it the recovery.
#
# **The page's form.** With $z$ from the residue end (0) to the feed end (1), $u_j=l_j/(Fx_{F_j})$, $w_j=v_j/(Fx_{F_j})$,
# $p=P_L/P_F$, $g=P_V/P_F$, $U=\sum x_{F_j}u_j$ and $W=\sum x_{F_j}w_j$, plug flow is
#
# $$\frac{du_j}{dz}=\frac{dw_j}{dz}=a_j\left(\frac{p\,u_j}{U}-\frac{g\,w_j}{W}\right),\qquad \frac{dp}{dz}=\frac{KU}{p},
#   \qquad a_j=\frac{Q_jAP_F}{F},\quad K=\frac{8\mu RTLF}{\pi R_i^4N_fP_F^2},$$
#
# with $u_j(1)=p(1)=1$ and $w_j(0)=s\,u_j(0)$. First-order upwind fluxes on $N$ equal cells give back the stage equations
# above, term by term; $N\to\infty$ is the plug flow of the paper's assumption 5 (p. 1290).
#
# | symbol | meaning | code |
# |---|---|---|
# | $x_j$, $y_j$ | mole fraction in residue and permeate | `Outlet.x` |
# | $Q_j$ | permeance | `Air.q` |
# | $A$ | active membrane area | `Air.area` |
# | $s$ | purge fraction | `purge` |
# | $R'/F$ | recovery | `Outlet.recovery` |
# | $F/A$ | feed flow per area, m³(STP)/(m² h) | `Outlet.per_area` |
#
# **Two slips in print**, neither of them in the numbers used here: below Eq. 21 the length of a stage is given as
# $L/N_f$ (number of fibres) for $L/N$, and $V_k$ (or $L_k$) in Eq. 21 has to be the flow per fibre.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Tables 1 and 2, p. 1294).** Feed in the bore at 10 bar and 40 °C, permeate at 1 bar; 300,000 fibres,
# 300/150 µm outer/inner diameter, 1 m long with 0.1 m potted at each end, so 0.8 m active and 226 m². Feed mole fractions and
# permeances: N₂ 0.7841, 3.57 GPU; O₂ 0.2084, 20 GPU; CO₂ 0.0003, 60 GPU; H₂O 0.0072, 1,000 GPU, and 350 GPU in a second set of runs (p. 1297).
# The purge stream is taken from the residue product; "A purge level of 10% implies that 10% of the residue gas exiting
# the module is introduced into the permeate stream on the residue end of the module" (p. 1295).
#
# **Assumed by the paper (pp. 1290, 1291):** no pressure drop in the shell, no axial mixing, plug flow on both sides, all
# resistance in the wall, steady state. Temperature and permeances are constant, as in Tables 1 and 2.
#
# **CHOSEN by the page, because the paper does not print it:**
#
# - viscosity $2\times10^{-5}$ Pa s, the value of the paper's example on p. 1302 (its runs use a mixture rule);
# - the dew point is taken at the residue's own pressure, over ice below 0 °C, with the vapour pressures of
#   Murphy and Koop (2005), Q. J. R. Meteorol. Soc. 131, 1539-1565, Eqs. 7 (ice) and 10 (liquid). The paper states
#   neither formula, phase nor pressure. It does give the feed water as "saturation at 40°C and ten atmospheres total
#   pressure" (p. 1294), so it counts the feed at the module pressure too. Below 200 K the ice may be cubic (Murphy and Koop, p. 1546), which is worth less than 1 K here;
# - every threshold in a verdict below. The thresholds were set with planning values of the same quantities known, so
#   passing them is no blind test.
#
# At fixed nitrogen purity the water fraction depends on ratios of permeances, the pressure ratio, the purge and $N$, and weakly on
# the bore pressure drop. So the feed flows, which the paper does not print for these figures, are not needed.

# %%
AIR, C0 = M.Air(), M.BASE
S = M.Solver(AIR)
print(f"active area {AIR.area:.2f} m2; pressure ratio {AIR.p_feed / AIR.p_perm:g}")
cold = [230.0, 200.0, 167.0]
print("ice, Murphy-Koop over IAPWS R14-08 less 1, %:",
      ", ".join(f"{t:g} K {100 * (M.p_ice(t) / M.p_ice_iapws(t) - 1):.3f}" for t in cold))
# cubic ice: "3 to 11% higher" at 200 K (Murphy and Koop, p. 1546), scaled to 167 K as exp(dG/RT) with dG constant
t_dew = M.dew_point(M.p_ice(167.0)) - M.dew_point(M.p_ice(167.0) / 1.11 ** (200 / 167))
print(f"cubic instead of hexagonal ice at 167 K would lower the dew point by at most {t_dew:.2f} K")

# %% [markdown]
# ## The data
#
# The four dew points at 86 % nitrogen are printed in the text (p. 1297). The symbols of Figs. 6, 8 and 10 are
# DIGITISED from page scans; they are results of the paper's simulations, not measurements. Of Fig. 6 only the recovery $R'/F$ is
# used. Its other curve, $R''/F$, is drawn as $R'(1+s)/F$; with the purge as the paper defines it, it would be $R'/((1-s)F)$. The curves of Figs. 4, 5 and 9 (purity, recovery and oxygen for the same air case) are not compared here.

# %%
fig6, fig8, fig10 = (load_data(f"coker1998-fig{k}.csv", page=PAGE) for k in (6, 8, 10))
for k in (6, 8, 10):
    print(f"Fig. {k}:", cite_data(load_meta(f"coker1998-fig{k}.csv", page=PAGE)))
P6 = [(r.n2_purity_pct / 100, r.purge_pct / 100, 100 * r.recovery) for r in fig6[fig6.quantity == "R1"].itertuples()]
P8, P8_5BAR = ([(r.n2_purity_pct / 100, r.purge_pct / 100, r.recovery_pct)
                for r in fig8[fig8.feed_pressure_bar == b].itertuples()] for b in (10, 5))
P10 = [(float(r.water_permeance_gpu), r.n2_purity_pct / 100, r.purge_pct / 100, r.dew_point_c)
       for r in fig10.itertuples()]
print(f"points used: Fig. 6 {len(P6)}, Fig. 8 {len(P8)} at 10 bar and {len(P8_5BAR)} at 5 bar, Fig. 10 {len(P10)}")

# %% [markdown]
# ## PyMRM implementation
#
# One state of shape `(N, 9)` holds the four residue flows, the four permeate flows and the bore pressure, all scaled to
# order one. Residue and pressure move to $z=0$, permeate to $z=1$, so there are two convection operators, each with
# `{"outflow": True}` where its stream leaves:
#
# - `construct_convflux_upwind` on $N$ cells **is** the paper's model of $N$ stages;
# - `ConvFluxTVD` with the van Leer limiter on the same cells is a second-order scheme for plug flow.
#
# The purge is a constant coupling from the first residue cell to the first permeate cell. Permeation and friction get their
# exact Jacobian (`construct_coefficient_matrix` on 9 by 9 cell blocks), because the water flow falls to $10^{-8}$ of its feed value, too small for a differenced one. `newton` solves the whole
# module at once; the paper uses successive substitution. A secant search on the feed flow sets the nitrogen purity.
#
# The main functions are held against independent check values first (`data/check_values.csv`). The stage rows come from a march
# over the stages and the plug-flow rows from an integration, neither with pymrm. The rows for area, vapour pressure
# and Eq. 22 repeat the same formulas and guard the transcription only.

# %%
TAG = {(1000.0, 0.0): "1000_86_0", (1000.0, 0.10): "1000_86_10", (350.0, 0.0): "350_86_0", (350.0, 0.10): "350_86_10"}
ROWS30 = M.drying_runs(S)
BY = {(w, x, s): (a, b) for w, x, s, a, b, _ in ROWS30}


def check_rows():
    """The page's value for every row of data/check_values.csv."""
    cv = {"area_air_m2": AIR.area, "psat_liq_40C": M.p_liquid(313.15), "psat_liq_triple": M.p_liquid(273.16),
          "psat_ice_m41p6": M.p_ice(231.55), "psat_ice_m89p7": M.p_ice(183.45),
          "ice_IAPWS_table3_230K_Pa": M.p_ice_iapws(230.0), "ice_MK_C1_210K_Pa": M.p_ice(210.0),
          "ice_MK_C1_240K_Pa": M.p_ice(240.0), "eq22_max_over_fig10": max(r[5] for r in ROWS30)}
    for (w, s), tag in TAG.items():
        for name, o in zip(("f10_N100", "plug"), BY[w, 0.86, s]):
            cv[f"{name}_xw_{tag}"], cv[f"{name}_dew_{tag}"] = o.x[M.H2O], o.dew
            if w == 1000:
                cv[f"{name}_R1_{100 * s:.0f}"], cv[f"{name}_fa_{100 * s:.0f}"] = o.recovery, o.per_area
    for s in (0.0, 0.05, 0.10):
        o = BY[1000.0, 0.84, s][0]
        cv[f"f10_N100_xw_1000_84_{100 * s:.0f}"], cv[f"f10_N100_dew_1000_84_{100 * s:.0f}"] = o.x[M.H2O], o.dew
    for x in (0.90, 0.99):
        o = S.outlet(x)
        n = M.rule(AIR.eq22(o.feed, 1000.0).max())
        cv[f"f6_N100_R1_{100 * x:.0f}_0"] = o.recovery
        cv[f"f8_rule_R1_{100 * x:.0f}_0"] = S.outlet(x, n=n).recovery
    cv["plug_R1_99_0"] = S.outlet(0.99, 0.0, 1000.0, *C0.limit).recovery
    vac = replace(AIR, p_perm=0.0, bore_drop=False)
    x, cv["vac_R"] = M.vacuum_closed_form(vac, vac.feed(2.4))
    cv["vac_xw"], cv["vac_xN2"] = x[M.H2O], x[M.N2]
    cv["area_ratio_86N2_purge0"] = M.area_for_purity(S, C0, 0.0)
    for s in (0.0, 0.10):
        cv[f"area_ratio_dew-40_purge{100 * s:.0f}"] = M.area_for_dew(S, C0, -40.0, s)["ratio"]
    cv["purge_pct_dew-40_84N2_N100"], cv["purge_pct_dew-40_84N2_plug"] = M.purge_for_dew(S, C0)
    return cv


CHECK = assert_check_values(check_rows(), page=PAGE)

# %% [markdown]
# The studies below return a dictionary of claim values for one set of choices, so that a break row is the same study
# with one choice changed.

# %%
SHOWN = (0.0, 0.05, 0.10)


def study_dew(ch, sv):
    """Dew points at the four printed cases."""
    d = M.dew_misses(sv, M.PRINTED, ch)
    out = {"printed_nearer": int(np.sum(d["lead"] > 0)), "printed_lead_least": np.abs(d["lead"]).min(),
           "printed_rms_stages": d["rms_stages"], "printed_rms_plug": d["rms_plug"],
           "printed_rms_ratio": d["rms_plug"] / d["rms_stages"], "printed_worst_stages": np.abs(d["miss"][:, 0]).max()}
    for (w, _, s, _), (a, b) in zip(M.PRINTED, d["dew"]):
        out[f"dew_stages_{w:.0f}_{100 * s:.0f}"], out[f"dew_plug_{w:.0f}_{100 * s:.0f}"] = a, b
    return out


def study_flip(ch, sv):
    """How far below the label (points of N2) the verdict on each printed value turns."""
    f = {f"flip_{w:.0f}_{100 * s:.0f}": -M.label_flip(sv, ch, w, x, s, t) for w, x, s, t in M.PRINTED}
    return {**f, "flip_nearest": min(f.values()), "flip_farthest": max(f.values())}


def study_other(ch, sv):
    """The four printed dew points against another number of stages."""
    d = M.dew_misses(sv, M.PRINTED, replace(ch, stages=ch.other_stages))
    return {"printed_nearer_800": int(np.sum(d["lead"] > 0)), "printed_rms_800": d["rms_stages"]}


def _excess(ch, sv, name):
    """Extra area, %, for -40 C with one choice of the dew point or the water permeance changed."""
    return {f"excess_{name}_{100 * s:.0f}": 100 * (M.area_for_dew(sv, ch, -40, s)["ratio"] - 1) for s in (0.0, 0.10)}


def study_liquid(ch, sv):
    """Dew point over supercooled water."""
    return _excess(replace(ch, liquid=ch.alt_liquid), sv, "liquid")


def study_bar(ch, sv):
    """Dew point taken at 1 bar, over ice."""
    return _excess(replace(ch, dew_pressure=ch.alt_pressure), sv, "bar")


def study_gpu(ch, sv):
    """A water permeance of 350 GPU."""
    return _excess(replace(ch, water=ch.alt_water), sv, "gpu350")


def study_far(ch, sv):
    """Distance of the dew point from plug flow, K, at a large number of stages, no purge and 10 % purge."""
    return {f"far_{100 * s:.0f}": sv.outlet(0.86, s, 1000.0, ch.far_stages).dew - LIMIT[s].dew for s in (0.0, 0.10)}


def study_ntu(ch, sv):
    """Stages that Eq. 22 itself asks for per transfer unit of water (permeate at zero pressure)."""
    x = sv.air.x[M.H2O]
    return {"stages_per_ntu": x * (1 - x + ch.dx) / ch.dx}


def study_area(ch, sv):
    """Extra membrane area, %, with the rule's stages."""
    out = {f"excess_n2_{100 * s:.0f}": 100 * (M.area_for_purity(sv, ch, s) - 1) for s in SHOWN}
    out["excess_n2_largest"] = max(out.values())
    out["excess_n2_99"] = 100 * (M.area_for_purity(sv, replace(ch, major=0.99), 0.0) - 1)
    for dew in (40, 60):
        for s in SHOWN:
            r = M.area_for_dew(sv, ch, -dew, s)
            out[f"excess_dew{dew}_{100 * s:.0f}"] = 100 * (r["ratio"] - 1)
            if dew == 40:
                out[f"product_dew40_{100 * s:.0f}"] = 100 * (r["per_product"] - 1)
    out["excess_dew40_least"] = min(out[f"excess_dew40_{100 * s:.0f}"] for s in SHOWN)
    return out


def study_n2(ch, sv):
    """Extra membrane area for the nitrogen purity alone, without and with purge."""
    e = [100 * (M.area_for_purity(sv, ch, s) - 1) for s in SHOWN]
    return {"excess_n2_0": e[0], "excess_n2_5": e[1], "excess_n2_10": e[2], "excess_n2_largest": max(e)}


def study_purge(ch, sv):
    """Purge, %, for -40 C at 84 % nitrogen."""
    return dict(zip(("purge_stages", "purge_plug"), M.purge_for_dew(sv, ch)))


def study_fig10(ch, sv):
    """The 28 symbols and the 30 runs of Fig. 10."""
    d, runs = M.dew_misses(sv, P10, ch), M.drying_runs(sv, ch)
    shift = [a.dew - b.dew for _, _, _, a, b, _ in runs]
    return {"fig10_nearer": int(np.sum(d["lead"] > 0)), "fig10_lead_least": np.abs(d["lead"]).min(),
            "fig10_dry": int(np.sum(d["miss"][:, 0] < 0)), "fig10_dry_least": np.abs(d["miss"][:, 0]).min(),
            "fig10_dry_clear": int(np.sum(d["miss"][:, 0] < -ch.read_error)),
            "fig10_clear_margin": np.abs(d["miss"][:, 0] + ch.read_error).min(),
            "fig10_rms_stages": d["rms_stages"], "fig10_rms_plug": d["rms_plug"],
            "xw_shift_max": max(abs(a.x[M.H2O] - b.x[M.H2O]) for _, _, _, a, b, _ in runs),
            "dew_shift_least": min(shift), "dew_shift_most": max(shift)}


def study_rule(ch, sv):
    """Eq. 22 over the 30 runs."""
    return {"eq22_max": max(r[5] for r in M.drying_runs(sv, ch))}


def study_recovery(ch, sv):
    """Recoveries of Figs. 6 and 8 at 10 bar."""
    other = {"hundred": "rule", "rule": "hundred"}

    def worst(points, choice):
        return np.abs(M.recovery_misses(sv, points, choice, ch)[0]).max()

    return {"fig6_miss": worst(P6, ch.fig6), "fig6_miss_rule": worst(P6, other[ch.fig6]),
            "fig8_miss": worst(P8, ch.fig8), "fig8_miss_hundred": worst(P8, other[ch.fig8])}


def study_common(ch, sv):
    """The case that Figs. 6 and 8 share: difference of the two drawn recoveries, points."""
    a, b = (next(r for x, s, r in pts if s == 0 and x == ch.common) for pts in (P6, P8))
    return {"common_case_gap": b - a}


def study_5bar(ch, sv):
    """The 5 bar rows of Fig. 8 with either stage number."""
    return {f"fig8_5bar_rms_{c}": M.rms(M.recovery_misses(sv, P8_5BAR, c, ch)[0]) for c in ("hundred", "rule")}


def study_routes(ch, sv):
    """pymrm against the integration, plug flow."""
    return {"route_gap": np.abs(M.route_gap(sv, ch)[0]).max()}


NS = (100, 200, 400, 800, 1600, 3200)
LIMIT = {s: M.plug_flow_ode(AIR, BY[1000.0, 0.86, s][0], 0.86, s) for s in (0.0, 0.10)}


def study_order(ch, sv):
    """Order of ln x_w on 800, 1,600 and 3,200 cells, 10 % purge: from differences and against the integration."""
    y = M.ladder(sv, NS[3:], ch.order_scheme, 0.10)[0]
    return {"order_stages": M.order_self(y)[0], "order_stages_exact": M.order_exact(y, np.log(LIMIT[0.10].x[M.H2O]))[-1]}


def study_doubling(ch, sv):
    """Change of ln x_w from the rule's stages to twice as many."""
    return {f"doubling_{100 * s:.0f}": np.diff(M.ladder(sv, (ch.stages, 2 * ch.stages), "stages", s)[0])[0] for s in (0.0, 0.10)}


def study_vacuum(ch, sv):
    """The closed form at zero permeate pressure."""
    y, ref = M.vacuum_ladder(ch)
    order = M.order_exact(y, ref)
    return {"vacuum_error": abs(np.expm1(y[-1] - ref)), "vacuum_order_min": min(order), "vacuum_order_max": max(order)}


def study_fraction_gap(ch, sv):
    """Dew point above plug flow, K, at 10 % purge, with the relative limit of Eq. 22 at two fractions."""
    ref = LIMIT[0.10].dew
    return {f"fraction_gap_{name}": M.fraction_rule(sv, replace(ch, fraction=f))[1] - ref
            for name, f in (("coarse", ch.fraction_coarse), ("fine", ch.fraction))}


def study_fraction(ch, sv):
    """Eq. 22 with a fraction of the feed composition."""
    return dict(zip(("fraction_stages", "fraction_dew"), M.fraction_rule(sv, ch)))


def run(ch, sv, *studies):
    """Several studies merged into one dictionary."""
    out = {}
    for f in studies:
        out.update(f(ch, sv))
    return out


ATM10, BAR5 = replace(AIR, p_feed=10 * 101325.0), M.Solver(replace(AIR, p_feed=5e5))
B = run(C0, S, study_dew, study_flip, study_area, study_purge, study_fig10, study_rule, study_recovery, study_common,
        study_routes, study_order, study_doubling, study_vacuum, study_fraction, study_other, study_liquid, study_bar,
        study_gpu, study_far, study_ntu, study_fraction_gap)
B.update(study_5bar(C0, BAR5), bore_atm=10 * M.bore_pressure(ATM10), balance=S.imbalance,
         still_profile=max(M.still_profile(n, q) for n, q in ((3200, "stages"), (400, "vanleer"))))
assert S.restarts == 0 and BAR5.restarts == 0, "a Newton solve needed a restart"
print(f"no Newton solve needed a restart (here {S.count + BAR5.count} solves, at most {max(S.newton_max, BAR5.newton_max)} iterations)")
SHIFT = np.array([a.dew - b.dew for _, _, _, a, b, _ in ROWS30]).reshape(2, 3, 5)   # permeance, purity, purge
assert (np.diff(SHIFT, axis=1) > 0).all() and (SHIFT[0] > SHIFT[1]).all()

# %% [markdown]
# ## Results
#
# ### The dew point against the purge

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True, layout="constrained")
COL = {0.82: "#0072B2", 0.84: "#D55E00", 0.86: "#009E73"}
for ax, w in zip(axes, M.WATERS):
    for x in M.PURITIES:
        for i, style in enumerate(("--", "-")):
            ax.plot([100 * s for s in M.PURGES], [BY[w, x, s][i].dew for s in M.PURGES], style, color=COL[x])
        pts = [(100 * s, t) for wi, xi, s, t in P10 if wi == w and xi == x]
        ax.plot(*zip(*pts), "o", color=COL[x], mfc="none", ms=6)
        ax.plot([], [], "-", color=COL[x], label=f"{100 * x:.0f} % N$_2$")
    ax.plot(*zip(*[(100 * s, t) for wi, _, s, t in M.PRINTED if wi == w]), "k*", ms=11)
    ax.set(xlabel="purge, % of the residue", title=f"water permeance {w:,.0f} GPU")
axes[0].set_ylabel("dew point of the residue, °C")
axes[0].plot([], [], "k--", label="100 stages")
axes[0].plot([], [], "k-", label="plug flow")
axes[0].plot([], [], "ko", mfc="none", label="Fig. 10 (digitised)")
axes[0].plot([], [], "k*", ms=10, label="printed, p. 1297")
axes[0].legend(fontsize=8, loc="lower left");

# %%
say("""Going from 100 stages to plug flow lowers the dew point by <<lo:.1f>> to <<hi:.1f>> K over the 30 runs of Fig. 10.
The shift grows with purity at every purge, and it is smaller at 350 GPU than at 1,000 GPU. The rule itself gives 100
stages for every run: the largest value of Eq. 22 is <<eq:.1f>> (water), so the minimum of 100 applies.

| 86 % N₂ | printed, °C | 100 stages, °C | plug flow, °C |
|---|---|---|---|
""" + "\n".join(f"| {w:,.0f} GPU, {100 * s:.0f} % purge | {t} | {B[f'dew_stages_{w:.0f}_{100 * s:.0f}']:.1f} | "
               f"{B[f'dew_plug_{w:.0f}_{100 * s:.0f}']:.1f} |" for w, _, s, t in M.PRINTED) + """

At exactly 86 % nitrogen, 100 stages is nearer than plug flow at <<n>> of 4 printed values (rms <<a:.1f>> against
<<b:.1f>> K). This does not select 100: 800 stages are also nearer than plug flow at <<n8>> of the four (rms
<<r8:.1f>> K). **For two of the four, that verdict rests on the last digit of the label.** It turns when the true purity is
lower than the label by <<f1:.2f>> to <<f2:.2f>> points, while a label of "86 %" leaves room for 0.5: it holds for the two
values at 1,000 GPU and is open for the two at 350 GPU. Of the 28 readable symbols of Fig. 10, 100 stages is nearer at
<<m>> (rms <<c:.1f>> against <<d:.1f>> K), but too dry at <<dry>> (<<clear>> by more than the <<err>> K reading error). The
paper prints no stage number for the figure, only that "Most simulation results were obtained using N = 100, the
minimum value" (p. 1293). These values are nearer to that than to plug flow and do not prove it.

The 8 to 9 % of the opening are for 1,000 GPU and a dew point over ice at the residue pressure. Over liquid water they
are <<l0:.1f>> and <<l1:.1f>> %, with the dew point taken at 1 bar <<p0:.1f>> and <<p1:.1f>> %, at 350 GPU <<g0:.1f>> and
<<g1:.1f>> % (0 and 10 % purge; each changes one thing).""",
    lo=B["dew_shift_least"], hi=B["dew_shift_most"], eq=B["eq22_max"], n=B["printed_nearer"], a=B["printed_rms_stages"],
    b=B["printed_rms_plug"], f1=B["flip_nearest"], f2=B["flip_farthest"], m=B["fig10_nearer"],
    c=B["fig10_rms_stages"], d=B["fig10_rms_plug"], dry=B["fig10_dry"], clear=B["fig10_dry_clear"], err=C0.read_error,
    n8=B["printed_nearer_800"], r8=B["printed_rms_800"], l0=B["excess_liquid_0"], l1=B["excess_liquid_10"],
    p0=B["excess_bar_0"], p1=B["excess_bar_10"], g0=B["excess_gpu350_0"], g1=B["excess_gpu350_10"])

# %% [markdown]
# The same scores under the choices the page had to make. Each row changes one thing.

# %%
READ = (("baseline", C0), ("dew point over liquid water everywhere", replace(C0, liquid=True)),
        ("purge as a fraction of the product", replace(C0, purge_left=True)),
        ("purity 0.25 points below the label", replace(C0, label=-0.0025)),
        ("purity 0.5 points below the label", replace(C0, label=-0.005)))
lines = ["| choice | printed values: rms 100 stages / plug flow, K | nearer to 100 stages | Fig. 10: rms, K | nearer |", "|---|---|---|---|---|"]
for name, ch in READ:
    d4, d28 = M.dew_misses(S, M.PRINTED, ch), M.dew_misses(S, P10, ch)
    lines.append(f"| {name} | {d4['rms_stages']:.1f} / {d4['rms_plug']:.1f} | {np.sum(d4['lead'] > 0)} of 4 | "
                 f"{d28['rms_stages']:.1f} / {d28['rms_plug']:.1f} | {np.sum(d28['lead'] > 0)} of {len(P10)} |")
display(Markdown("\n".join(lines)))

# %% [markdown]
# ### What the stages cost
#
# Kelvins and purity points cannot be compared with each other; membrane area can. The table gives the extra area per unit of
# feed that 100 stages ask for, relative to plug flow, to reach the same target at 1,000 GPU.

# %%
cell = "| {} | " + " | ".join("{:.2f}" for _ in SHOWN) + " |"
say("\n".join(["| target | no purge | 5 % purge | 10 % purge |", "|---|---|---|---|",
               cell.format("86 % nitrogen, extra area %", *(B[f"excess_n2_{100 * s:.0f}"] for s in SHOWN)),
               cell.format("dew point -40 °C, extra area %", *(B[f"excess_dew40_{100 * s:.0f}"] for s in SHOWN)),
               cell.format("dew point -60 °C, extra area %", *(B[f"excess_dew60_{100 * s:.0f}"] for s in SHOWN))]) + """

At a fixed dew point the two models end at different nitrogen purities, so their recoveries differ too. Per unit of
dry product instead of feed, the extra area for -40 °C is <<p0:.1f>>, <<p5:.1f>> and <<p10:.1f>> %.

In terms of purge: for -40 °C at 84 % nitrogen, 100 stages ask for <<s:.1f>> % purge and plug flow for <<q:.1f>> %.

The nitrogen purity is affected too when it is high: at 99 % nitrogen without purge, 100 stages would ask for <<h:.1f>> % more area. There the
rule gives <<n99>> stages.""", n99=M.rule(AIR.eq22(S.outlet(0.99).feed, 1000.0).max()), p0=B["product_dew40_0"], p5=B["product_dew40_5"], p10=B["product_dew40_10"],
    s=B["purge_stages"], q=B["purge_plug"], h=B["excess_n2_99"])

# %% [markdown]
# ### Why, and the cure

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for s, col in ((0.0, "#0072B2"), (0.10, "#D55E00")):
    lnx, rec = M.ladder(S, NS, "stages", s)
    vl, vr = M.ladder(S, (100,), "vanleer", s)
    a1.semilogx(NS, lnx, "o-", color=col, label=f"stages, {100 * s:.0f} % purge")
    a1.plot(100, vl[0], "s", color=col, mfc="none", ms=9, label="van Leer, 100 cells")
    a1.axhline(np.log(LIMIT[s].x[M.H2O]), color=col, ls=":")
    a2.semilogx(NS, 100 * (rec - LIMIT[s].recovery), "o-", color=col, label=f"stages, {100 * s:.0f} % purge")
    a2.plot(100, 100 * (vr[0] - LIMIT[s].recovery), "s", color=col, mfc="none", ms=9)
a1.set(xlabel="number of stages or cells", ylabel=r"$\ln x_w$ of the residue", title="water (dotted: plug flow by integration)")
a2.set(xlabel="number of stages or cells", ylabel="recovery less plug flow, points", title="recovery at 86 % nitrogen")
a1.legend(fontsize=8)
a2.legend(fontsize=8);

# %%
VL100 = max(abs(S.outlet(x, s, w, 100, "vanleer").dew - b.dew) for w, x, s, _, b, _ in ROWS30)
say("""Eq. 22 allows each stage to change a mole fraction by 0.005, estimated at the feed. Its number does grow with the
membrane area per feed (<<lo>> to <<hi>> stages at 95 to 99 % nitrogen without purge, table under Validation), and water sets it.
But a limit on the mole fraction is no limit on its logarithm: once the water fraction is below 0.005, a stage could remove
all that is left within that limit. Eq. 22 itself, before the rounding up to 100, asks for only <<ntu:.1f>> stages per
transfer unit of water (permeate at zero pressure). The shortfall of each stage against plug flow adds up in $\\ln x_w$, and
the dew point follows that logarithm. Doubling the
100 stages changes $\\ln x_w$ by <<d0:.2f>> without purge and by <<d10:.2f>> with 10 % purge: the test shows the problem at once.

Two changes remove the shift, which shows that the stage number causes it:

- **a relative rule**, the authors' own suggestion (p. 1294): with 1 % of each feed fraction as the change per stage (the
  1 % is CHOSEN), Eq. 22 gives <<n:,>> stages at 10 % purge, and the dew point is <<t:.1f>> °C against <<p:.1f>> °C in plug flow,
  <<fine:.2f>> K above it. The limit has to be small: with 10 % of each feed fraction the dew point stays <<coarse:.1f>> K above;
- **a second-order flux** on the same 100 cells: van Leer fluxes in pymrm come within <<v:.2f>> K of their own 400-cell result in all 30 runs.""",
    lo=M.rule(AIR.eq22(S.outlet(0.95).feed, 1000.0).max()), hi=M.rule(AIR.eq22(S.outlet(0.99).feed, 1000.0).max()),
    ntu=B["stages_per_ntu"], d0=B["doubling_0"], d10=B["doubling_10"], n=B["fraction_stages"], t=B["fraction_dew"], p=LIMIT[0.10].dew,
    fine=B["fraction_gap_fine"], coarse=B["fraction_gap_coarse"],
    v=np.ceil(100 * VL100) / 100)

# %% [markdown]
# ## Validation
#
# **Recovery against the paper's figures.** The two figures point to different stage numbers; the paper prints none for
# either, and no feed pressure in the caption of Fig. 6 or where it discusses it (10 bar of Table 1 assumed).

# %%
lines = ["| N₂, % | stages by the rule | Fig. 6: largest miss with 100 / with the rule, points | Fig. 8, 10 bar: with 100 / with the rule |",
         "|---|---|---|---|"]
for x in (0.90, 0.95, 0.98, 0.99):
    m = {(k, c): M.recovery_misses(S, [p for p in pts if p[0] == x], c) for k, pts in ((6, P6), (8, P8)) for c in ("hundred", "rule")}
    ns = sorted({int(n) for k in (6, 8) for n in m[k, "rule"][1]})
    lines.append(f"| {100 * x:.0f} | {', '.join(map(str, ns))} | " + " | ".join(
        " / ".join(f"{np.abs(m[k, c][0]).max():.2f}" for c in ("hundred", "rule")) for k in (6, 8)) + " |")
display(Markdown("\n".join(lines)))
say("""Fig. 6 follows 100 stages at every purity (within <<a:.2f>> points over <<n6>> symbols), also where the rule gives 200 or 300.
Fig. 8 at 10 bar follows the rule (within <<b:.2f>> points over <<n8>> symbols). With the stage numbers exchanged the largest misses are <<c:.2f>> and
<<d:.2f>> points. The two figures share the case of 99 % nitrogen without purge, and there the drawn recoveries differ by
<<g:.2f>> points; the symbols can be read to about 0.1. The 5 bar symbols of Fig. 8 do not decide (rms <<e:.2f>> points
with 100 stages, <<f:.2f>> with the rule).

The paper also prints a bore pressure of 8.7 atm at the residue end for 5 % permeate recovery at 10 atm (p. 1296). The page
finds <<h:.1f>> atm with the CHOSEN viscosity. The difference is not explained.""",
    a=np.ceil(100 * B["fig6_miss"]) / 100, b=np.ceil(100 * B["fig8_miss"]) / 100, c=B["fig6_miss_rule"], d=B["fig8_miss_hundred"],
    n6=len(P6), n8=len(P8), g=B["common_case_gap"], e=B["fig8_5bar_rms_hundred"], f=B["fig8_5bar_rms_rule"], h=B["bore_atm"])

# %% [markdown]
# **The plug-flow limit by a second route.** `plug_flow_ode` integrates the differential equations from the residue end
# with an adaptive Runge-Kutta method and searches the residue state that meets the feed. It shares the parameters and the
# vapour-pressure formula with the pymrm route, and no discretisation. The window for the gap is 0.02 K.
#
# **Orders.** On 800, 1,600 and 3,200 stages the logarithm of the water fraction must converge at first order; the window is
# 0.90 to 1.05 for the order from successive differences. With a permeate at zero pressure the module has a closed form,
# $l_j=Fx_{F_j}e^{-Q_jt}$ with $t$ set by the area. There the van Leer fluxes on 100, 200 and 400 cells must
# approach it at an order between 1.9 and 2.1, against the exact value.

# %%
gaps, _ = M.route_gap(S)
print("van Leer on 400 cells less integration, K:", ", ".join(f"{g:+.3f}" for g in gaps))
for s in (0.0, 0.10):
    y, _ = M.ladder(S, NS, "stages", s)
    print(f"stages, {100 * s:.0f} % purge: order from differences {np.round(M.order_self(y), 3)}, "
          f"against the integration {np.round(M.order_exact(y, np.log(LIMIT[s].x[M.H2O])), 3)}")
y, ref = M.vacuum_ladder(C0)
print(f"zero permeate pressure, van Leer: error of ln x_w {", ".join(f"{e:.2e}" for e in y - ref)}, order against the closed form "
      f"{np.round(M.order_exact(y, ref), 3)}, from differences {np.round(M.order_self(y), 3)}")
say("""The two routes agree within 0.02 K at the four printed cases (here <<g:.4f>> K at most). The order of the stages is
<<o:.3f>> from differences and <<oe:.3f>> against the integration; on coarser grids it is lower, as the
printed lists show. With all permeances zero the residue flows stay at one within 1e-12 (here <<r:.0e>>), so round-off does not enter
these orders. Feed less product less permeate closes within 1e-12 for each gas (here <<i:.0e>>). That is an identity: it
holds by construction and tests only that the purge is booked on both sides.""",
    g=B["route_gap"], o=B["order_stages"], oe=B["order_stages_exact"], r=B["still_profile"], i=B["balance"])

# %% [markdown]
# ### Claims and break table

# %%
def V(rtol=1e-4):
    return {"rtol": rtol}


CH = "chosen"
SPEC = [
    ("dew_shift_least", "value", V()), ("dew_shift_most", "value", V()), ("eq22_max", "bound",
     {"max": 100.0, "basis": CH, "note": "Eq. 22 over the 30 runs of Fig. 10 against the paper's minimum of 100 stages"}),
    *((f"dew_{r}_{t}", "value", V()) for r in ("stages", "plug") for t in ("1000_0", "1000_10", "350_0", "350_10")),
    ("printed_nearer", "exact", {"margin": B["printed_lead_least"], "min_margin": 0.5, "note": "of 4, at exactly 86 % N2; margin in K"}),
    ("printed_rms_stages", "value", V()), ("printed_rms_plug", "value", V()),
    ("printed_rms_ratio", "bound", {"min": 2.0, "basis": CH, "note": "rms plug flow over rms 100 stages, four printed dew points"}),
    ("printed_worst_stages", "value", V()),
    *((f"flip_{t}", "value", V(1e-3)) for t in ("1000_0", "1000_10", "350_0", "350_10", "nearest", "farthest")),
    ("fig10_nearer", "exact", {"margin": B["fig10_lead_least"], "min_margin": 0.05, "note": "of 28 DIGITISED symbols; margin in K"}),
    ("fig10_dry", "exact", {"margin": B["fig10_dry_least"], "min_margin": 0.001, "note": "of 28, model drier than the symbol; margin in K"}),
    ("fig10_rms_stages", "value", V()), ("fig10_rms_plug", "value", V()), ("xw_shift_max", "value", V()),
    *((f"excess_n2_{t}", "value", V(1e-3)) for t in ("0", "5", "10", "99")),
    ("excess_n2_largest", "bound", {"max": 1.0, "basis": CH, "note": "extra area, %, for 86 % N2 at 0, 5 and 10 % purge"}),
    *((f"excess_dew{d}_{t}", "value", V(1e-3)) for d in (40, 60) for t in ("0", "5", "10")),
    ("excess_dew40_least", "bound", {"min": 5.0, "basis": CH, "note": "extra area, %, for -40 C at 0, 5 and 10 % purge"}),
    *((f"product_dew40_{t}", "value", V(1e-3)) for t in ("0", "5", "10")),
    ("purge_stages", "value", V()), ("purge_plug", "value", V()),
    ("printed_nearer_800", "exact", {}), ("printed_rms_800", "value", V()),
    *((f"excess_{n}_{t}", "value", V(1e-3)) for n in ("liquid", "bar", "gpu350") for t in ("0", "10")),
    ("far_0", "value", V(1e-3)), ("far_10", "value", V(1e-3)), ("stages_per_ntu", "value", V()),
    ("fig10_dry_clear", "exact", {"margin": B["fig10_clear_margin"], "min_margin": 0.01, "note": "of 28, drier by more than the 0.35 K reading error; margin in K"}),
    ("doubling_0", "value", V()), ("doubling_10", "value", V()),
    ("fraction_stages", "exact", {}), ("fraction_dew", "value", V()),
    ("fraction_gap_coarse", "value", V(1e-3)), ("fraction_gap_fine", "value", V(1e-3)),
    ("fig6_miss", "bound", {"max": 0.20, "basis": CH, "note": "points of recovery, 100 stages, 20 DIGITISED symbols"}),
    ("fig8_miss", "bound", {"max": 0.25, "basis": CH, "note": "points of recovery, rule's stages, 16 DIGITISED symbols at 10 bar"}),
    ("fig6_miss_rule", "value", V()), ("fig8_miss_hundred", "value", V()), ("common_case_gap", "value", V()),
    ("fig8_5bar_rms_hundred", "value", V()), ("fig8_5bar_rms_rule", "value", V()), ("bore_atm", "value", V()),
    ("route_gap", "bound", {"max": 0.02, "basis": CH, "note": "K, van Leer on 400 cells against the integration, four cases"}),
    ("order_stages", "bound", {"min": 0.90, "max": 1.05, "basis": "theory", "note": "successive differences, 800 to 3,200 stages, 10 % purge"}),
    ("order_stages_exact", "value", V(1e-3)),
    ("vacuum_error", "bound", {"max": 1e-3, "basis": CH, "note": "relative error of x_w against the closed form, 400 cells"}),
    ("vacuum_order_min", "bound", {"min": 1.9, "max": 2.1, "basis": "theory", "note": "against the closed form"}),
    ("vacuum_order_max", "bound", {"min": 1.9, "max": 2.1, "basis": "theory", "note": "against the closed form"}),
    ("still_profile", "bound", {"max": 1e-12, "basis": "identity", "note": "round-off companion of the orders"}),
    ("balance", "bound", {"max": 1e-12, "basis": "identity", "note": "largest component imbalance over all solves"}),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, B[name], **opt)

# %%
UP1600 = (1600, "stages")


def lost_purge():
    """Balance when the purge leaves the product and never reaches the permeate."""
    sv = M.Solver(replace(AIR, purge_returned=False))
    sv.outlet(0.86, 0.10)
    return {"balance": sv.imbalance}


def vanleer_order():
    """The order study with van Leer fluxes, warm-started from the stage solution on its own coarsest grid."""
    sv = M.Solver(AIR)
    sv.outlet(0.86, 0.10, 1000.0, NS[3])
    out = study_order(replace(C0, order_scheme="vanleer"), sv)
    assert sv.restarts == 0, "a Newton solve needed a restart"
    return out


ROWS = [  # (label, study with the defect)
    ("800 stages in place of 100", lambda: run(replace(C0, stages=800), S, study_dew, study_flip, study_area, study_purge, study_doubling)),
    ("sensitivity: 400 stages in place of 800", lambda: run(replace(C0, other_stages=400), S, study_other)),
    ("sensitivity: 3,200 stages in place of 1,600", lambda: run(replace(C0, far_stages=3200), S, study_far)),
    ("ice in place of liquid water in the liquid-water variant", lambda: run(replace(C0, alt_liquid=False), S, study_liquid)),
    ("residue pressure in place of 1 bar in the 1 bar variant", lambda: run(replace(C0, alt_pressure=0.0), S, study_bar)),
    ("1,000 GPU in place of 350 in the 350 GPU variant", lambda: run(replace(C0, alt_water=1000.0), S, study_gpu)),
    ("1,600 stages taken for plug flow", lambda: run(replace(C0, limit=UP1600), S, study_dew, study_purge, study_routes)),
    ("30 stages in place of 100, nitrogen only", lambda: run(replace(C0, stages=30), S, study_n2)),
    ("sensitivity: purity 0.75 points below the label (800 stages leave the count at 4)",
     lambda: run(replace(C0, label=-0.0075), S, study_dew, study_other)),
    ("purity 0.5 points below the label, Fig. 10", lambda: run(replace(C0, label=-0.005), S, study_fig10)),
    ("change per stage 0.0005 in Eq. 22", lambda: run(replace(C0, dx=5e-4), S, study_rule, study_ntu)),
    ("the two stage numbers exchanged between Figs. 6 and 8", lambda: run(replace(C0, fig6="rule", fig8="hundred"), S, study_recovery)),
    ("purge as a fraction of the product, recoveries", lambda: {**study_recovery(replace(C0, purge_left=True), S),
                                                               **study_5bar(replace(C0, purge_left=True), BAR5)}),
    ("Figs. 6 and 8 compared at 90 % nitrogen", lambda: run(replace(C0, common=0.90), S, study_common)),
    ("9 % purge for 10 % in the integration only", lambda: run(replace(C0, ode_purge=0.09), S, study_routes)),
    ("van Leer fluxes in the first-order ladder", vanleer_order),
    ("upwind fluxes in the closed-form ladder", lambda: run(replace(C0, vacuum_scheme="stages"), S, study_vacuum)),
    ("water at 990 GPU in the closed-form ladder only", lambda: run(replace(C0, vacuum_water=990.0), S, study_vacuum)),
    ("10 % of the feed fraction per stage in place of 1 %", lambda: run(replace(C0, fraction=0.10), S, study_fraction, study_fraction_gap)),
    ("sensitivity: 5 % in place of 10 % in the coarse relative limit",
     lambda: run(replace(C0, fraction_coarse=0.05), S, study_fraction_gap)),
    ("viscosity 3e-5 Pa s in the bore pressure", lambda: {"bore_atm": 10 * M.bore_pressure(replace(ATM10, mu=3e-5))}),
    ("permeance 0.001 GPU for zero in the companion", lambda: {"still_profile": M.still_profile(3200, "stages", 1e-3)}),
    ("purge taken from the product and lost", lost_purge),
]
claims.define_rows([label for label, _ in ROWS])
lines = ["| defect | claims it fails |", "|---|---|"]
for label, study in ROWS:
    hit = [k for k, v in study().items() if k in claims.metrics and claims.breaks(label, k, v)]
    lines.append(f"| {label} | {', '.join(hit) or 'none'} |")
display(Markdown("\n".join(lines)))
assert S.restarts == 0 and BAR5.restarts == 0, "a Newton solve needed a restart"
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# Little that is new in kind. pymrm's upwind operator on $N$ cells is the paper's stage model, the same equations, solved here as one Newton
# system instead of by successive substitution. The gain is that a second-order flux is one changed line
# (`ConvFluxTVD` in place of `construct_convflux_upwind`), so the same 100 cells give the plug-flow dew point. An
# ordinary boundary value solver finds that limit too: the integration used as the second route above does it with scipy alone.
#
# What the page adds to the paper is the size of the effect of the stage number on the dew point, the purge and the
# membrane area. That few stages are inaccurate (p. 1293), and that a relative change per stage is the alternative for
# such mixtures (p. 1294), is in the paper. That first-order differences smear a steep profile is textbook knowledge.

# %% [markdown]
# ## Reuse
#
# For another module, change the fields of `Air` (feed composition, dry permeances, pressures, geometry) and call
# `Solver(air).outlet(purity, purge, water, n, scheme)`. The model needs four gases in the order main product, second
# gas, carbon dioxide, trace gas; the names do not matter, the feed fractions do.
#
# - Judge the grid on the component you design for. Run `scheme="vanleer"` with 100 and 200 cells and compare $\ln x$ of
#   the trace gas. A van Leer solve can fail to converge, and `outlet` then raises `RuntimeError`. Then call the same
#   `Solver` first with `scheme="stages"` at the same purity and number of cells; the van Leer solve starts from that
#   profile. If it still fails, as on a coarse grid at high purity, use more cells. If the stages fail too, the first feed
#   flow may be too far off (0.75 m³(STP)/(m² h), chosen for this air case): on a new `Solver`, set
#   `solver.last[water] = (air.feed(guess), None)` before the first call.
# - With a stage model only, double $N$ until $\ln x$ of the trace gas changes by less than your tolerance. Convergence is
#   first order, so the error that remains is about as large as the last change (see the note below). The recovery
#   changes far less and does not warn you.
# - `outlet` takes the purity of the main product. For a wanted dew point, search it, with `brentq` of `scipy.optimize`
#   and two purities `lo` and `hi` that bracket the answer:
#   `brentq(lambda p: solver.outlet(p, purge, water, 100, "vanleer").dew - target, lo, hi)`. Keep `hi` so low that the
#   dew point stays above about -160 °C; below that `dew` raises `ValueError`, and `x[3]` still gives the water fraction.
# - `plug_flow_ode` gives an independent value for plug flow. Start it from a stage solution.
# - Plug flow is the ideal. A finer grid makes the computed module smaller; put the margin for mass transfer and uneven
#   flow in explicitly.

# %%
say("""Here 1,600 stages are still <<a:.1f>> and <<b:.1f>> K from plug flow (0 and 10 % purge).""", a=B["far_0"], b=B["far_10"])

# %% [markdown]
# Not in the model: concentration polarisation, uneven shell flow, permeances that depend on pressure or humidity.
#
# Related pages: `H1.4` and `H1.5` (membrane reactors, two coupled streams with reaction), `H1.7` (transport through one dense
# wall), `H1.8` (permeability against selectivity).

# %%
for literal, name in (("0.3", "excess_n2_0"), ("0.4", "excess_n2_5"), ("0.4", "excess_n2_10"), ("8", "excess_dew40_0"), ("9", "excess_dew40_10"),
                      ("10", "product_dew40_0"), ("10", "product_dew40_10"),
                      ("5.7", "excess_bar_0"), ("8.6", "excess_liquid_10"), ("5.9", "excess_gpu350_0"), ("6.4", "excess_gpu350_10"),
                      ("-49", "dew_stages_1000_0"), ("-62", "dew_plug_1000_0"), ("7.5", "printed_worst_stages"),
                      ("8.0e-5", "xw_shift_max")):
    claims.says(literal, name)
claims.report();
