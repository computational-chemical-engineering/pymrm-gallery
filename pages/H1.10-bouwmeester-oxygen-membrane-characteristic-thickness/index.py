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
# title: "Surface exchange against Wagner diffusion in an oxide membrane (Bouwmeester, Kruidhof and Burggraaf 1994)"
# description: "The characteristic thickness L_c of a mixed-conducting oxide membrane is the small-gradient limit of the thickness at which surface exchange halves the Wagner flux. At the pressure ratio of the experiment it is compared with, that thickness depends on where the exchange rate is taken: at the gas pressure of each face, at the pressure in the solid surface, or averaged over ln P between the two (the page's choice, not the paper's). Of these three, the averaged rate comes closest to the two thicknesses the paper estimated from experiments, and stays below both."
# categories: [sec:H, struct:S3, tier:T1, data:tier2]
# date: 2026-12-21
# ---
#
# # Surface exchange against Wagner diffusion in an oxide membrane (Bouwmeester, Kruidhof and Burggraaf 1994)
#
# **Catalog ID:** `H1.10` · **Structures:** `S3` · **Tier:** T1
#
# The thickness at which the exchange of oxygen at the two surfaces halves the flux through a dense oxide membrane
# marks the change from control by diffusion to control by the surfaces: below it a thinner membrane still passes more
# oxygen, but each further halving of the thickness raises the flux by a smaller factor. Bouwmeester, Kruidhof and
# Burggraaf (1994) calculate it as $L_c$ for a small pressure difference, here taken at the 1e5 Pa of the feed (at 10
# Pa their $L_c$ is about 30 times larger), and compare it with thicknesses estimated from experiments on
# erbia-stabilised bismuth oxide (BE25) between pure oxygen and helium with about 10 Pa of oxygen. **At such a large
# pressure ratio the half-flux thickness depends on where at each surface the exchange rate is taken: 42 $L_c$ at the
# pressure of the gas, 1.9 $L_c$ at the pressure in the solid and 3.5 $L_c$ averaged over ln P between the two,
# against 3.8 and 4.2 $L_c$ from the experiments at 650 and 800 °C.** The averaged rate is the page's choice, not the
# paper's. It gives thicknesses 8 % and 16 % below those from the experiments, for which the paper prints no
# uncertainty; another average gives another thickness. With the average over ln P, and also with the rate at the
# pressure in the solid, the flux depends more strongly on the feed pressure as the membrane gets thinner, the
# direction that the paper reports (p. 189); with the rate at the gas pressure it depends less strongly.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.30.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H1.10-bouwmeester-oxygen-membrane-characteristic-thickness"  # equals the page directory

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
# Imports. pymrm: construct_grad (wall unknowns through shapes_d), construct_div and newton (model.MembraneFV),
# checks.observed_orders (the cell ladder) and checks.find_roots (the crossings). numpy and scipy: the table
# algebra, the Kirchhoff closed form (brentq) and the second general route (solve_bvp).
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# In a mixed ionic-electronic conductor, oxide ions and electronic carriers carry opposing currents under an
# oxygen chemical-potential gradient, so a dense membrane passes oxygen with no external circuit. Wagner's theory
# gives the bulk flux. Bouwmeester et al. (the paper below) add an interfacial zone at each face, where oxygen is
# exchanged between gas and solid, and call the thickness at which bulk and surfaces share the driving force
# equally the characteristic thickness. In the thin, surface-controlled limit, the flux approaches the
# surface-only flux as the membrane gets thinner.
#
# The paper derives $L_c$ for small gradients and says so. Its surface law is the Onsager form:
#
# > "The Onsager equation that has been adopted for the surface reaction is valid only at conditions near to
# > equilibrium and disregards non-linear effects that may occur at high oxygen potential gradients." (p. 187)
#
# > "It should be reemphasized that the use of eqs. (6) and (8) to calculate L<sub>c</sub> is valid only for
# > small P<sub>O2</sub> gradients across the ceramic membrane," (p. 188)
#
# For BE25 it then compares $L_c$ with half-flux thicknesses estimated from experiments at a large gradient:
#
# > "The experimental thickness at which the oxygen flux is half of that expected if diffusion would act
# > exclusively, imposing opposite sides of disc specimens to pure oxygen and helium (P<sub>O2</sub> ≈ 10 Pa) at
# > 650 and 800°C, was estimated to be 0.16 cm and 0.09 cm, respectively. Note that these values are intermediate
# > between the calculated L<sub>c</sub> values given in table 1." (p. 189)
#
# and concludes: "The L<sub>c</sub> values for erbia-stabilized bismuth oxide (BE25) and calcia-stabilized zirconia
# (CSZ) are in good agreement with empirical results." (p. 193) It also reports how the order of the flux in the oxygen
# pressure changes with thickness, 1/4 for thick BE25 membranes:
#
# > "The experimental order increases gradually with decreasing specimen thickness (or temperature) due to the change
# > from diffusion-control to surface-control." (p. 189)
#
# **The question.** What do the printed numbers decide, and what does the paper's own Eq. (3), solved at the
# experiment's gradient, say about that comparison? The paper does not state where the exchange rate $j^0_{ex}$ is
# evaluated when the two faces see very different pressures, so the page shows five readings side by side, says which
# it takes as baseline (A, CHOSEN, not the paper's) and tests each against the experiment's thicknesses and against
# the observed trend of the order.

# %% [markdown]
# ## The published model
#
# Journal pages; the PDF page is the journal page minus 184. Primes denote the feed (high pressure) side, double
# primes the permeate side.
#
# | eq. | page | relation | in the code |
# |---|---|---|---|
# | (3) | 187 | $J = -j^{0\prime}_{ex}\,\Delta\mu'/RT = -\overline{t_{el}t_{ion}\sigma_{total}}\,\Delta\mu^{bulk}/(4^2F^2L) = -j^{0\prime\prime}_{ex}\,\Delta\mu''/RT$ | `kirchhoff`, `MembraneFV.residual` |
# | (4) | 188 | $j^0_{ex} = \tfrac12 k c_i$ | Table 2 break row |
# | (5) | 188 | $\Delta\mu^{bulk} = \Delta\mu' + \Delta\mu''$ defines $L_c$ | |
# | (6) | 188 | $L_c = \dfrac{RT}{8F^2}\,\dfrac{t_{el}t_{ion}\sigma_{total}}{j^0_{ex}}$ | `lc_eq6` |
# | (8) | 188 | $L_c = D_i/k = D^*/k = 1/h$ when correlation effects can be neglected | `studies.table2` |
# | (9) | 189 | BE25: $\sigma_{el} \propto P_{O_2}^{1/4}$, $j^0_{ex} \propto P_{O_2}^{5/8}$ | `Case.a`, `Case.m` |
# | (10) | 189 | CSZ: $\sigma_{el} \propto P_{O_2}^{1/4}$, $j^0_{ex} \propto P_{O_2}^{1/2}$ | row pairs |
# | (13) | 191 | $j_{O_2} = (\beta/L)\,[P'^n_{O_2} - P''^n_{O_2}]$ | `studies.figures` |
#
# Eq. (6) follows from Eq. (3) with Eq. (5), taking the face exchange rates as equal and dropping the bulk averaging
# "since only small P<sub>O2</sub> gradients are assumed" (p. 188). Eq. (8) follows from Eqs (4), (6) and (7) with $t_{el} = 1$; the $\tfrac12$ of Eq. (4), the 8
# of Eq. (6) and $z_i^2 = 4$ cancel exactly. The paper gives the exponents of Eq. (9) "From the rate equations used in modelling
# the experimental data" (p. 189) and cites [12] for comparison with a direct isotope-exchange measurement of the surface exchange rate; they are not measured in this paper.
#
# **The finite-gradient model (the page's; Eq. 3 with Eq. 9).** With $s = \ln(P/P_{ref})$, $P_{ref}$ = 1e5 Pa,
# $\mu = RT\ln P$ and $t_{el}t_{ion}\sigma_{total} = t_{ion}\sigma_{el}$ (exact), the bulk flux is
# $J = -K\sigma(s)\,ds/dx$ with constant $K = RT/(16F^2)$ and $\sigma(s) = \sigma_r e^{as}$ for the plane membrane. The surface laws are $J = j^{0\prime}(s_{g1} - s_1)$ at $x = 0$ and $J = j^{0\prime\prime}(s_2 - s_{g2})$
# at $x = L$, with $s_1, s_2$ the solid's surface values and $s_{g1}, s_{g2}$ the gases. With the Kirchhoff
# potential $\Phi(s) = (\sigma_r/a)e^{as}$ the bulk gives exactly $JL/K = \Phi(s_1) - \Phi(s_2)$, so $J$ is one
# scalar root. The Wagner flux without surfaces is $J_W = K(\Phi(s_{g1}) - \Phi(s_{g2}))/L$, and the half-flux
# thickness $L_{1/2}$ is where $J = J_W/2$. Eq. (6) at $P_{ref}$ is $L_c = 2K\sigma_r/j_r$.
#
# **Where $j^0_{ex}$ sits at a finite gradient (five readings).** The paper derives Eq. (6) where "j<sup>0</sup>′<sub>ex</sub>
# ≈ j<sup>0</sup>″<sub>ex</sub>" (p. 188). Eq. (3) gives each face its own rate, $j^{0\prime}_{ex}$ and
# $j^{0\prime\prime}_{ex}$ ("Single and double primes refer to the high and low pressure side", p. 187), but the paper does
# not state whether a rate belongs to the gas or to the solid side of its face:
#
# - **A** (CHOSEN gas-pressure reading of Eqs 3 and 9, the baseline of the pymrm runs and of figure 1): each face at its
#   own gas, $j^{0\prime} = j^0(P')$, $j^{0\prime\prime} = j^0(P'')$. Its order of the flux in the feed pressure falls
#   for thinner membranes, against the paper's observation (R5);
# - **B**: each face at its solid surface value, $J = j^0(s_1)(s_{g1} - s_1)$. This feed law is not monotone in
#   $s_1$: it peaks at $s_1 = s_{g1} - 1/m$. The page keeps the branch connected to equilibrium,
#   $s_{g1} - 1/m \le s_1 \le s_{g1}$ (CHOSEN), down to the smallest thickness on that branch, printed in R3;
# - **E** (the page's choice, not printed in the paper): each face with the rate averaged over $\ln P$ between its gas
#   and its solid surface, $J = (j_r/m)(P_{gas}^m - P_{solid}^m)$ at the feed face (pressures over $P_{ref}$) and
#   $J = (j_r/m)(P_{solid}^m - P_{gas}^m)$ at the permeate face. It has the small-gradient limit $L_c$, lies between A
#   and B and has no second branch.
#
# Two limiting cases give both faces one rate, which Eq. (3) does not have at a finite gradient: **C**, both faces at
# $j^0(P')$, and **D**, both at $j^0(P'')$.

# %% [markdown]
# ## Parameters and assumptions
#
# - BE25 at 650 and 800 °C, $\sigma_{el}$ and $j^0_{ex}$ from the 1e5 Pa rows of Table 1 (CHOSEN anchor of the power
#   laws; the 1e1 Pa $\sigma_{el}$ cells are exactly the anchor times $(10^{-4})^{1/4}$), $t_{ion}$ as printed. The paper
#   calculates the BE25 $L_c$ "using data obtained from permeability measurements" (p. 189), and says that the exchange
#   rate so obtained agrees with the one measured by isotopic exchange [12] (not consulted), so this
#   $L_c$ is built from permeation data and not from a separate measurement of $j^0_{ex}$;
# - $P'$ = 1e5 Pa (pure oxygen), $P''$ = 10 Pa (printed "≈ 10 Pa") with a scan over 5 to 20 Pa (CHOSEN);
# - $R$ and $F$ from CODATA, $T$ = t + 273.15 (CHOSEN; the paper prints none of them);
# - the measured thicknesses are compared through the rounding corners of their printed digits and of the Table 1
#   inputs of $L_c$ (CHOSEN): how they were estimated and their uncertainty are not printed;
# - verdict thresholds: a factor of 1.5 below and 5 above the measured window for the nearest readings, and a half
#   for the surface-only bound (CHOSEN);
# - steady, isothermal, one-dimensional plane membrane; the Onsager surface law of Eq. (3) at any gradient (the
#   paper restricts it to near equilibrium, p. 187).

# %%
_t = time.time()
T1 = load_data("bouwmeester-1994-table1.csv", page=PAGE, dtype=str)
T2 = load_data("bouwmeester-1994-table2.csv", page=PAGE, dtype=str)
T3 = load_data("bouwmeester-1994-table3.csv", page=PAGE, dtype=str)
TV = load_data("bouwmeester-1994-text-values.csv", page=PAGE, dtype=str)
FIG3 = load_data("bouwmeester-1994-fig3-points.csv", page=PAGE)
FIG4 = load_data("bouwmeester-1994-fig4-points.csv", page=PAGE)
P = S.printed(T1, T2, T3, TV)
display(T1)
TIMES["data"] = time.time() - _t

# %% [markdown]
# ## The data
#
# - `data/bouwmeester-1994-table1.csv`, `-table2.csv`, `-table3.csv`: Tables 1-3 (pp. 189, 190, 192) read from the
#   page images, as strings. The BT40 800 °C $j^0_{ex}$ is marked "Extrapolated value" in the paper.
# - `data/bouwmeester-1994-text-values.csv`: the half-flux thicknesses and the permeate pressure (p. 189), Dou et
#   al.'s CSZ value as the paper cites it (p. 189), the 900 °C range of p. 190 and the activation energy range
#   (p. 192). The paper prints no flux value for BE25, CSZ or BT40.
# - `data/bouwmeester-1994-fig3-points.csv`, `-fig4-points.csv`: **digitised** points of Figs. 3 and 4 (p. 192),
#   measured perovskite fluxes; read at 600 ppi to about ±2 px (sidecars: ±0.0015 atm^n and ±0.0012e-7 mol cm-2
#   s-1 at most). They serve the check of R6 only.
# - `data/check_values.csv`: independent check values (numpy and scipy, not this page's code) at one test
#   condition: BE25, 650 °C, reading A, $L$ = 0.16 cm.
#
# Dou et al. [11], the BE25 work [12], Ishigaki et al. [28], Mizusaki et al. [32], Wagner and Tuller [10] are cited
# as the paper cites them; none was consulted.

# %%
for f_ in ("bouwmeester-1994-table1.csv", "bouwmeester-1994-table2.csv", "bouwmeester-1994-table3.csv",
           "bouwmeester-1994-text-values.csv", "bouwmeester-1994-fig3-points.csv",
           "bouwmeester-1994-fig4-points.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# `model.MembraneFV` solves Eq. (3) with Eq. (9) at a finite gradient as one Newton system. The unknowns are
# $u = [s_1, s_1 \ldots s_n, s_2]$: $n$ cells of $s$ on a uniform grid over $[0, L]$ (layout `(n, 1)`) and the
# solid's two surface values as wall unknowns.
#
# - `construct_grad((n, 1), x_f, None, bc, shapes_d=((1, 1), (1, 1)))` with the Dirichlet dictionary
#   `{"a": 0, "b": 1, "d": 1}` at both ends ($s(0) = s_1$, $s(L) = s_2$); through `shapes_d` the wall values are
#   unknowns multiplying constant matrices, so no operator changes during the solve;
# - face flux $J_f = -K\sigma_f\,ds/dx$, with $\sigma_f$ the arithmetic mean of the two cells' $\sigma$ (CHOSEN)
#   and, at a wall, $\sigma$ of the wall value; `construct_div(..., nu=0)` (plane membrane) gives the cell balances;
# - two surface rows: face 0 flux $= j^{0\prime}(s_{g1} - s_1)$ and face $n$ flux $= j^{0\prime\prime}(s_2 - s_{g2})$;
# - exact Jacobian (no `NumJac`), operators assembled once; `newton` undamped from the linear profile between the
#   gas values, a damped restart only if that fails (counted, and asserted to be zero at baseline).
#
# The closed form (`model.kirchhoff`, brentq) gives every $J(L)$ curve, limit and reading; `scipy.solve_bvp`
# (`model.bvp_flux`) is the second general route; pymrm solves at $L$ = 1 cm (the convergence ladder) and at 0.16 cm (the profile).

# %%
_t = time.time()
BASE = S.run_all(P, S.C0, FIG3, FIG4)
TIMES["studies"] = time.time() - _t
_t = time.time()
CV = S.check_rows(P, BASE, FIG3, FIG4)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t
print(f"{len(_dev)} of {len(load_data('check_values.csv', page=PAGE))} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
print(f"Newton per grid at the convergence point (650 C, L = {S.L_CONV} cm, reading A): "
      + ", ".join(f"n = {n}: {k}" for n, k in BASE["fv_nits"].items())
      + f"; at the test point (L = {S.L_TEST} cm, n = 640): {BASE['fv_test_nit']}; restarts {BASE['fv_restarts']}")
assert BASE["fv_restarts"] == 0, "a baseline pymrm solve needed a restart"
assert BASE["readings_ordered"], "readings not ordered C < B < A < D over the P'' scan"

# %% [markdown]
# ## Results
#
# ### R1 and R2: Tables 1 and 2 recomputed

# %%
B = BASE
claims.count("t1_n_within", B["t1_overlaps"], 0.0, min_margin=0.1, relative=False,
             note="Table 1 rows whose Eq. (6) corner interval meets the printed L_c's rounding interval")
claims.value("t1_min_overlap", B["t1_min_overlap_halfunits"], unit="half units")
claims.exact("t1_n_round", B["t1_n_round_to_print"])
claims.value("t1_Lc_CSZ_1e5", B["t1_Lc_CSZ_1230_1e5"], unit="cm")
claims.count("t1_pair_n_within", B["t1_pair_overlaps"], 0.0, min_margin=0.05, relative=False,
             note="1e1 Pa j0 cells against the 1e5 Pa cells times (1e-4)^m")
claims.exact("t1_sigma_pair_n_exact", B["t1_sigma_pair_n_exact"])
claims.count("t2_n_within", B["t2_overlaps"], 0.0, min_margin=0.1, relative=False,
             note="Table 2 rows whose Eq. (8) corner interval meets the printed L_c's rounding interval")
claims.exact("t2_outside_rows", B["t2_outside_rows"])
claims.value("t2_LaCoO3_overlap", B["t2_LaCoO3_700_overlap_halfunits"], unit="half units")
claims.value("t2_LaCoO3_Dk", B["t2_LaCoO3_700_Dk"], unit="cm")
claims.exact("t2_n_round", B["t2_n_round_to_print"])
claims.exact("t2_900_min_um", B["t2_900_min_um"])
claims.exact("t2_900_max_um", B["t2_900_max_um"])
say("**Table 1 (p. 189).** Eq. (6) over the rounding corners of $T$, $t_{ion}$ (where not printed as 1),"
    " $\\sigma_{el}$ and $j^0_{ex}$ meets the rounding interval of the printed $L_c$ in <<n>> of <<N>> rows; the"
    " tightest overlap is <<o:.2f>> half units of the printed digit (CSZ, 1e5 Pa), and <<r>> of the <<N>> centre"
    " values lie within half a unit of the print. The CSZ 1e5 Pa row gives <<csz:.4f>> cm by Eq. (6): within its"
    " corners of the printed <<cszp>>, and of Dou et al.'s <<dou>> cm, which \"corresponds to the standard state"
    " P<sub>O2</sub> = 100 kPa\" (p. 189), but its centre rounds to <<csz:.3f>>.",
    n=B["t1_n_within_corners"], N=B["t1_n_rows"], o=B["t1_min_overlap_halfunits"], r=B["t1_n_round_to_print"],
    csz=B["t1_Lc_CSZ_1230_1e5"], cszp=T1[(T1.material == "CSZ") & (T1.P_Pa == "1e5")].Lc_cm.iloc[0],
    dou=P["tv"].loc["Lc_Dou_CSZ_1230", "value"])
say("**Row pairs.** The 1e1 Pa $\\sigma_{el}$ cells are the 1e5 Pa cells times $(10^{-4})^{1/4}$ exactly in"
    " <<s>> of 3 pairs, and the 1e1 Pa $j^0_{ex}$ cells follow $(10^{-4})^m$ (Eq. 9 with $m$ = 5/8 for BE25, Eq."
    " 10 with 1/2 for CSZ) within rounding corners in <<p>> of 3; BE25 at 800 °C only just, with an overlap of"
    " <<e:.3f>> half units.", s=B["t1_sigma_pair_n_exact"], p=B["t1_pair_n_within"],
    e=B["t1_pair_BE25_800_overlap_halfunits"])
say("**Table 2 (p. 190).** $D^*/k$ over the rounding corners of the one-digit $D^*$ and $k$ (half a unit of a"
    " leading 1 is half the value) meets the printed $L_c$ in <<n>> of <<N>> rows, and <<r>> of <<N>> centre values"
    " lie within half a unit of the print. The one row outside is <<lab>>: $D^*/k$ = <<dk>> cm against the"
    " printed <<lcp>>, an overlap of <<o:.2f>> half units (a gap). Which cell is wrong cannot be decided from the paper (the row is"
    " Ishigaki et al.'s [28], not consulted). Over the <<k>> polycrystalline oxides at 900 °C other than"
    " La<sub>0.5</sub>Sr<sub>0.5</sub>MnO<sub>3</sub>, $D^*/k$ ranges from <<lo:.0f>> µm to <<hi:.0f>> µm, the"
    " range the paper states (p. 190).",
    n=B["t2_n_within_corners"], N=B["t2_n_rows"], r=B["t2_n_round_to_print"],
    lab=B["t2_outside_rows"].replace("-d", "").replace(" C", " °C"),
    dk=f"{B['t2_LaCoO3_700_Dk']:.0e}".replace("e-0", "e-"),
    lcp=T2[(T2.material == "LaCoO3-d") & (T2.T_C == "700")].Lc_cm.iloc[0],
    o=B["t2_LaCoO3_700_overlap_halfunits"], k=B["t2_900_n_oxides"], lo=B["t2_900_min_um"],
    hi=B["t2_900_max_um"])

# %% [markdown]
# ### R3: the three-zone model of Eq. (3) at a finite gradient (Kirchhoff route)

# %%
for k_ in ("Lc_650", "Lc_800"):
    claims.value(k_, B[k_], unit="cm")
for L_ in (0.01, 0.1, 1, 10):
    claims.value(f"curve_L{L_}", B[f"curve_J_over_JW_A_L{L_}"])
claims.value("test_J_over_JW", B["test_J_over_JW_A"])
claims.value("test_bulk_share", B["test_bulk_share_dmu"])
claims.value("test_P_s1", B["test_P_s1_Pa"], unit="Pa")
claims.value("test_P_s2", B["test_P_s2_Pa"], unit="Pa")
claims.bound("limit_thin", B["limit_thin_J_over_Jtop_L1e-4"], min=0.9999, basis="theory",
             note="thin limit: J independent of L, equal to the surface-only flux")
claims.bound("limit_thick", B["limit_thick_J_over_JW_L1e3"], min=0.995, basis="theory",
             note="thick limit: J = J_W, Wagner")
claims.value("B_Lmin_over_Lc", B["B_Lmin_over_Lc"],
             note="reading B, 650 C: smallest thickness on the kept branch s1 in [s_g1 - 1/m, s_g1], over L_c")
claims.value("B_J_over_JW_at_Lmin", B["B_J_over_JW_at_Lmin"],
             note="reading B, 650 C: flux at the end of the kept branch over the Wagner flux there")
say("At 650 °C and 800 °C Eq. (6) gives $L_c$ = <<a:.5f>> cm and <<b:.5f>> cm (1e5 Pa anchors). Under reading A at"
    " 650 °C, $J/J_W$ rises from <<c1:.4f>> at $L$ = 0.01 cm through <<c2:.4f>> (0.1 cm) and <<c3:.3f>> (1 cm) to"
    " <<c4:.3f>> at 10 cm. The paper's two limits hold: at $L$ = 1e-4 cm the flux is <<th:.6f>> of the surface-only"
    " flux of the two faces in series (thin: independent of $L$), and at 1e3 cm <<tk:.5f>> of $J_W$ (thick: Wagner,"
    " $\\propto 1/L$).", a=B["Lc_650"], b=B["Lc_800"], c1=B["curve_J_over_JW_A_L0.01"],
    c2=B["curve_J_over_JW_A_L0.1"], c3=B["curve_J_over_JW_A_L1"], c4=B["curve_J_over_JW_A_L10"],
    th=B["limit_thin_J_over_Jtop_L1e-4"], tk=B["limit_thick_J_over_JW_L1e3"])
say("Reading B has no solution on the kept branch below $L$ = <<lb:.4f>> cm (<<lr:.3f>> $L_c$) at 650 °C; its curve"
    " stops there. The flux at that end is <<fr:.3f>> of $J_W$, under a half, and the half-flux thickness of B"
    " (<<lh:.3f>> $L_c$, R5) lies above the end, on the kept branch.", lb=B["B_Lmin_650_cm"],
    lr=B["B_Lmin_over_Lc"], fr=B["B_J_over_JW_at_Lmin"], lh=B["Lhalf_over_Lc_B_650"])
say("At the measured 650 °C thickness, <<lm>> cm (reading A), the flux is <<j:.4f>> of $J_W$: the solid's surface"
    " pressures are <<p1:.0f>> Pa and <<p2:.0f>> Pa against gases at 1e5 and 10 Pa, and the bulk takes <<sh:.4f>> of"
    " the drop in $\\ln P$. This is the model's result under reading A, not a flux the paper reports.",
    lm=P["meas"][650], j=B["test_J_over_JW_A"], p1=B["test_P_s1_Pa"], p2=B["test_P_s2_Pa"], sh=B["test_bulk_share_dmu"])

# %%
_t = time.time()
c650 = S.case(P, S.C0, 650)
Ls = np.geomspace(1e-4, 1e3, 70)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for r_, st in zip(M.ALL_READINGS, ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)))):
    cr = replace(c650, reading=r_)
    ok = [L for L in Ls if r_ != "B" or L > B["B_Lmin_650_cm"]]
    ax[0].loglog(ok, [M.kirchhoff(cr, L)["J"] for L in ok], ls=st, label=f"reading {r_}")
ax[0].loglog(Ls, M.j_wagner(c650, Ls), "k", lw=0.8, label="$J_W$ (no surface)")
ax[0].axvline(B["Lc_650"], color="0.5", lw=0.8)
ax[0].axvline(float(P["meas"][650]), color="r", lw=0.8)
ax[0].text(B["Lc_650"], 2e-12, " $L_c$", color="0.4")
ax[0].text(float(P["meas"][650]), 2e-12, " measured", color="r")
ax[0].set(xlabel="L (cm)", ylabel="J (mol O$_2$ cm$^{-2}$ s$^{-1}$)", ylim=(1e-12, 1e-6),
          title="BE25, 650 °C, P' = 1e5 Pa, P'' = 10 Pa")
ax[0].legend(fontsize=8)
sol = BASE["fv_test_sol"]
fv = M.MembraneFV(c650, S.L_TEST, 640)
xs = np.linspace(0, S.L_TEST, 200)
ax[1].semilogy(xs, M.P_REF * np.exp(M.kirchhoff_profile(c650, S.L_TEST, xs)), "k", lw=2, label="Kirchhoff")
ax[1].semilogy(fv.x_c[::40], M.P_REF * np.exp(sol["s"][::40]), "o", ms=4, label="pymrm, n = 640 (every 40th)")
ax[1].semilogy([0, S.L_TEST], [c650.P1, c650.P2], "s", color="r", label="gas pressures")
ax[1].set(xlabel="x (cm)", ylabel="P$_{O_2}$ in the solid (Pa)", title=f"profile at L = {S.L_TEST} cm, reading A")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("Reading A is the baseline of this figure and of the pymrm runs. Its order of the flux in the feed pressure falls"
    " from <<a0:.2f>> to <<a1:.2f>> as $L$ goes from <<l0:g>> to <<l1:g>> $L_c$ (R5), against the paper's observation that"
    " the order increases for thinner membranes.", a0=B["order_A_thick"], a1=B["order_A_thin"], l0=S.ORDER_L[0],
    l1=S.ORDER_L[-1])
TIMES["figure 1"] = time.time() - _t

# %% [markdown]
# Left: the flux against thickness for the five readings, with the Wagner flux. Right: the oxygen pressure in the
# solid at the measured thickness under reading A; most of the drop sits at the two faces, the permeate face above
# all, where $j^0_{ex}$ is that of 10 Pa.
#
# ### R3, continued: the characteristic thickness is the small-gradient limit of the half-flux thickness

# %%
claims.bound("small_limit", B["small_limit_gap"], max=1e-6, basis="identity",
             note="L_1/2 / L_c -> 1 as Delta -> 0 (evaluated at Delta = 1e-7, where the slope term is 1.9e-8)")
claims.bound("small_slope", B["small_slope_richardson"], min=0.1874, max=0.1876, basis="theory",
             note="(m - a)/2 = 3/16 for BE25, first-order Richardson on Delta = 0.02, 0.01")
claims.value("small_Delta10", B["small_Delta10"])
claims.value("small_P2_over_P1", B["small_P2_over_P1_at_10pct"])
assert B["small_limit_gap_E"] < 1e-6, "reading E has another small-gradient limit than L_c"
say("As $\\Delta = \\ln(P'/P'') \\to 0$, $L_{1/2}/L_c \\to 1$ (here <<g:.1e>> from 1 at $\\Delta$ = 1e-7): Eq. (6) is"
    " the common limit of the half-flux thickness of Eq. (3): as $\\Delta \\to 0$ the five readings have the same face"
    " exchange rates. This is an identity of the model class, not a test of the paper's data. Under reading A, to first order"
    " $L_{1/2}/L_c = 1 + (m - a)\\Delta/2$: the permeate $j^{0\\prime\\prime} = j_r e^{-m\\Delta}$ raises the surface"
    " resistance of the two faces by the fraction $m\\Delta/2$, and the fall of $\\sigma$ lowers the mean bulk"
    " conductance by $a\\Delta/2$. The secants $(L_{1/2}/L_c - 1)/\\Delta$ at $\\Delta$ = 0.04, 0.02, 0.01 are"
    " <<f0:.5f>>, <<f1:.5f>>, <<f2:.5f>>, and their Richardson limit is <<sl:.6f>> against $(m - a)/2$ = 3/16 for"
    " BE25 (reading A; under reading C only the second term remains). The departure reaches 10 % at"
    " $\\Delta$ = <<d:.4f>>, $P''/P'$ = <<r:.4f>> (a tenth is a CHOSEN mark; the"
    " paper gives no range for its small gradients). The experiment's ratio is about $10^{-4}$.", g=B["small_limit_gap"], f0=B["small_slope_secants"][0],
    f1=B["small_slope_secants"][1], f2=B["small_slope_secants"][2], sl=B["small_slope_richardson"],
    d=B["small_Delta10"], r=B["small_P2_over_P1_at_10pct"])

# %% [markdown]
# ### R5: the half-flux thickness at the experiment's gradient, five readings
#
# The paper's validity statements bear directly on this section: the Onsager surface law is "valid only at
# conditions near to equilibrium" (p. 187), and Eqs (6) and (8) are "valid only for small P<sub>O2</sub> gradients"
# (p. 188). The comparison of p. 189 is made at $P''/P' \approx 10^{-4}$.

# %%
for r_ in M.ALL_READINGS:
    claims.value(f"Lhalf_over_Lc_{r_}", B[f"Lhalf_over_Lc_{r_}_650"])
claims.value("Lhalf_E_650_cm", B["Lhalf_E_650_cm"], unit="cm")
claims.value("Lhalf_E_800_cm", B["Lhalf_E_800_cm"], unit="cm")
claims.value("E_below_meas_650", B["E_below_meas_650"], unit="%",
             note="reading E at P'' = 10 Pa, 100 (1 - L_1/2 / measured thickness) at 650 C")
claims.value("E_below_meas_800", B["E_below_meas_800"], unit="%", note="as E_below_meas_650, at 800 C")
claims.value("factor_E_below", B["factor_E_below_window"],
             note="reading E over P'' 5-20 Pa: lower end of the measured window over the largest E thickness")
claims.value("Lhalf_A_650_cm", B["Lhalf_A_650"], unit="cm")
claims.value("Lhalf_A_800_cm", B["Lhalf_A_800"], unit="cm")
claims.value("Lhalf_A_cells", B["Lhalf_over_Lc_A_cells_650"])
claims.value("LhalfA_over_printed_Lc_1e1", B["LhalfA_650_over_Lc_1e1_printed"])
claims.value("spread_D_over_C", B["readings_spread_D_over_C"])
claims.value("spread_A_over_B", B["readings_spread_A_over_B"],
             note="the step the paper leaves open, gas or solid side of each face: reading A over reading B")
claims.bound("spread_identity", B["spread_identity_gap"], max=1e-12, basis="identity", structural=True,
             note="D/C = (P'/P'')^m for any sigma(P): both readings have equal j0 at both faces")
claims.bound("T_identity", B["T_identity_gap"], max=1e-12, basis="identity", structural=True,
             note="L_1/2/L_c depends only on a, m, Delta and the reading: K, sigma_r and j_r cancel")
claims.value("meas_ratio_650", B["meas_ratio_650"])
claims.value("meas_ratio_800", B["meas_ratio_800"])
claims.value("win_lo", B["win_lo"])
claims.value("win_hi", B["win_hi"])
claims.bound("meas_overlap", B["meas_ratio_overlap"], min=0.0, basis="chosen",
             note="the corner intervals of 0.16/L_c(650) and 0.09/L_c(800) must overlap to form one window")
claims.bound("factor_B_below", B["factor_B_below_worst"], min=1.5, basis="chosen",
             note="reading B, the nearest below, at least a factor 1.5 below the window over P'' 5-20 Pa")
claims.bound("factor_A_above", B["factor_A_above_worst"], min=5.0, basis="chosen",
             note="reading A, the nearest above, at least a factor 5 above the window over P'' 5-20 Pa")
claims.bound("factor_B_below_own", B["factor_B_below_own"], min=1.5, basis="chosen",
             note="as factor_B_below, against the union of the two temperatures' own corner intervals")
claims.bound("factor_A_above_own", B["factor_A_above_own"], min=5.0, basis="chosen",
             note="as factor_A_above, against the union of the two temperatures' own corner intervals")
claims.value("pstar_lo", B["pstar_lo_Pa"], unit="Pa",
             note="650 C: pressure P* of one j0 at both faces for which L_1/2 reaches the upper end of the window")
claims.value("pstar_hi", B["pstar_hi_Pa"], unit="Pa",
             note="650 C: pressure P* of one j0 at both faces for which L_1/2 reaches the lower end of the window")
claims.exact("bracket", B["bracket_labels"])
sc = B["scan"]
say("**The measured window.** <<l6>> cm is <<m6:.3f>> $L_c$ at 650 °C and <<l8>> cm is <<m8:.3f>> $L_c$ at 800 °C."
    " The paper states neither how these thicknesses were estimated nor their uncertainty, so the page forms the"
    " window from the rounding corners of their printed digits and of the Table 1 inputs of $L_c$ (CHOSEN). The"
    " two corner intervals overlap (by <<ov:.3f>>) in <<lo:.4f>> to <<hi:.4f>> $L_c$.",
    l6=P["meas"][650], l8=P["meas"][800], m6=B["meas_ratio_650"], m8=B["meas_ratio_800"], ov=B["meas_ratio_overlap"], lo=B["win_lo"], hi=B["win_hi"])
say("**The five readings** at $P''$ = 10 Pa give $L_{1/2}/L_c$ = <<A:.2f>> (A, CHOSEN baseline), <<Bv:.3f>> (B),"
    " <<C:.3f>> (C), <<D:.1f>> (D) and <<Ev:.3f>> (E, the averaged rate), the same at both temperatures (an identity of the model class: $K$, $\\sigma_r$"
    " and $j_r$ cancel; equal within 1e-12 (here <<ti:.0e>>)). The spread $D/C$ = <<sp:.2f>> is $(P'/P'')^m$ exactly, an identity:"
    " it is the width between the two limiting cases C and D. The step the paper leaves open, the gas or the solid side of"
    " each face, moves the half-flux thickness by a factor <<ab:.0f>> (A over B). Over $P''$ from 5 to 20 Pa the"
    " readings span A <<a0:.1f>> to <<a1:.1f>>, B <<b0:.3f>> to <<b1:.3f>>, C <<c0:.3f>> to <<c1:.3f>>, D <<d0:.1f>> to"
    " <<d1:.1f>>, E <<e0:.3f>> to <<e1:.3f>>.", A=B["Lhalf_over_Lc_A_650"], Bv=B["Lhalf_over_Lc_B_650"], C=B["Lhalf_over_Lc_C_650"],
    D=B["Lhalf_over_Lc_D_650"], Ev=B["Lhalf_over_Lc_E_650"], ab=B["readings_spread_A_over_B"],
    ti=B["T_identity_gap"], sp=B["readings_spread_D_over_C"], e0=sc["E"].min(), e1=sc["E"].max(),
    a0=sc["A"].min(), a1=sc["A"].max(), b0=sc["B"].min(), b1=sc["B"].max(), c0=sc["C"].min(), c1=sc["C"].max(),
    d0=sc["D"].min(), d1=sc["D"].max())
say("**Readings A to D do not give the measured thicknesses, and the averaged rate E stays below them.** Over the whole scan the readings keep the order C < B < E < A < D;"
    " B, the nearest below, stays a factor <<fb:.3f>> or more under the window's lower end, and A, the nearest above,"
    " a factor <<fa:.2f>> or more over its upper end (thresholds 1.5 and 5, CHOSEN). Reading A in centimetres:"
    " <<la:.3f>> cm at 650 °C and <<lb:.3f>> cm at 800 °C against the measured <<l6>> and <<l8>> cm. Anchoring reading A"
    " on both printed $j^0_{ex}$ cells instead of the 1e5 Pa cell and $m$ gives <<ac:.1f>> $L_c$ (650 °C), so the"
    " anchor does not change this. The paper's own words for the comparison, \"intermediate between the calculated"
    " L<sub>c</sub> values given in table 1\", hold for the measurement and for readings B and E at both temperatures;"
    " A and D lie above the 1e1 Pa $L_c$ (reading A at 650 °C is <<ap:.3f>> times the printed <<p1>> cm) and C below the"
    " 1e5 Pa value. Reading E gives <<e6:.3f>> cm at 650 °C and <<e8:.3f>> cm at 800 °C, <<p6:.0f>> % and <<p8:.0f>> % below the"
    " measured <<l6>> and <<l8>> cm at $P''$ = 10 Pa, and over $P''$ from 5 to 20 Pa it stays a factor <<fe:.3f>> or more"
    " below the window. The thresholds 1.5 and 5 are not met by E, so the page does not place it with B and A, and does not"
    " call it agreement: it is outside the window, and the averaged rate is the page's choice. The paper does not say at which side of a face"
    " the rate is taken, but it reports that the order in oxygen, 1/4 for thick BE25 membranes, \"increases gradually"
    " with decreasing specimen thickness\" (p. 189); the table below shows the order under each reading."
    " Tables 1 and 2 use the small-gradient expressions common to the five readings. The reported thick-membrane"
    " order of 1/4 (pp. 188 to 189) is the conductivity exponent in the Wagner limit, and the paper fits Figs. 3"
    " and 4 with the bulk expression in Eq. (13), which has no surface term.",
    l6=P["meas"][650], l8=P["meas"][800], p1=P["anchors"][650]["Lc_1e1"],
    fb=B["factor_B_below_worst"], fa=B["factor_A_above_worst"], la=B["Lhalf_A_650"], lb=B["Lhalf_A_800"],
    ac=B["Lhalf_over_Lc_A_cells_650"], ap=B["LhalfA_650_over_Lc_1e1_printed"], e6=B["Lhalf_E_650_cm"],
    e8=B["Lhalf_E_800_cm"], p6=B["E_below_meas_650"], p8=B["E_below_meas_800"], fe=B["factor_E_below_window"])
say("**Against each temperature's own corner interval** (their union, <<ol:.4f>> to <<oh:.4f>> $L_c$) B stays a"
    " factor <<fbo:.3f>> below and A a factor <<fao:.2f>> above, margins of <<mb:.3f>> and <<ma:.2f>> over the"
    " thresholds 1.5 and 5; the overlap window above gives <<fb:.3f>> and <<fa:.2f>>, the largest.",
    ol=B["own_lo"], oh=B["own_hi"], fbo=B["factor_B_below_own"], fao=B["factor_A_above_own"],
    mb=B["factor_B_below_own"] - 1.5, ma=B["factor_A_above_own"] - 5.0, fb=B["factor_B_below_worst"],
    fa=B["factor_A_above_worst"])
say("**One exchange rate at one pressure.** The readings are a discrete set, and the verdicts on A to D are over that set."
    " Where $j^0$ is evaluated at a single pressure $P^*$ at both faces, $L_{1/2}$ scales as $1/j^0(P^*)$ (the"
    " identity behind the $D/C$ spread), so $L_{1/2}/L_c$ runs monotonically from C ($P^* = P'$) to D ($P^* = P''$),"
    " and it enters the window of <<wl:.3f>> to <<wh:.3f>> $L_c$ for $P^*$ between <<plo:.0f>> and <<phi:.0f>> Pa at"
    " 650 °C. The paper names no such pressure, and the page does not claim that one is right.",
    wl=B["win_lo"], wh=B["win_hi"], plo=B["pstar_lo_Pa"], phi=B["pstar_hi_Pa"])
print("bracket [L_c(1e5 Pa), L_c(1e1 Pa)] by Eq. (6) with Eq. (9):", B["bracket_labels"])

# %% [markdown]
# ### R5, continued: the order of the flux in the feed pressure
#
# The paper reports an order of 1/4 for thick BE25 membranes that rises as the specimen gets thinner (p. 189). Each
# reading gives a flux $J(P')$ at $P''$ = 10 Pa and a thickness $L$ (in units of $L_c$ at 1e5 Pa); the order $n$ is the one
# of the best fit $J = \beta\,(P'^n - P''^n)$ (Eq. 13, $\beta$ free, least squares on the relative error) over the feed
# pressures $P'$ = 5000 to 100000 Pa, 8 points in geometric progression (CHOSEN).

# %%
claims.value("order_A_thick", B["order_A_thick"], note=f"order of J in P', reading A, L = {S.ORDER_L[0]:g} L_c")
claims.value("order_A_thin", B["order_A_thin"], note=f"as order_A_thick, L = {S.ORDER_L[-1]:g} L_c")
claims.value("order_E_thick", B["order_E_thick"], note=f"order of J in P', reading E, L = {S.ORDER_L[0]:g} L_c")
claims.value("order_E_thin", B["order_E_thin"], note=f"as order_E_thick, L = {S.ORDER_L[-1]:g} L_c")
ORD = {r_: [S.flux_order(P, S.C0, r_, x_) for x_ in S.ORDER_L] for r_ in M.ALL_READINGS}
print("order of J in P' (fit of J = beta (P'^n - P''^n), P'' = 10 Pa, P' = 5e3 to 1e5 Pa); 'none': no solution on the kept branch")
print(f"{'L / L_c':>10}" + "".join(f"{x_:>9g}" for x_ in S.ORDER_L))
for r_ in M.ALL_READINGS:
    print(f"{'reading ' + r_:>10}" + "".join(f"{'none':>9}" if not np.isfinite(v_) else f"{v_:9.3f}" for v_ in ORD[r_]))
assert ORD["A"][-1] < ORD["A"][0] and ORD["E"][-1] > ORD["E"][0], "order trend of A or E changed"
assert np.all(np.diff([v_ for v_ in ORD["B"] if np.isfinite(v_)]) > 0) and np.all(np.diff(ORD["C"]) > 0) \
    and ORD["D"][-1] < ORD["D"][0], "order trend of B, C or D changed"
say("Under reading A the order falls from <<a0:.2f>> to <<a1:.2f>> as $L$ goes from <<l0:g>> to <<l1:g>> $L_c$, against the"
    " paper's rise; under E it rises from <<e0:.2f>> to <<e1:.2f>>. Reading B rises where it has a solution, C rises, D falls like A."
    " The paper's sentence excludes a falling order; it does not show that E is the reading that gives the rise."
    " The paper also finds an order close to 1/2 for BT40 (p. 189), whose permeation it calls surface controlled (p. 190); with the"
    " surfaces alone the order is near 0 under A and equals $m$ under E. The paper prints no $m$ for BT40.",
    a0=B["order_A_thick"], a1=B["order_A_thin"], e0=B["order_E_thick"], e1=B["order_E_thin"], l0=S.ORDER_L[0], l1=S.ORDER_L[-1])

# %% [markdown]
# ### R5, continued: the two surfaces alone, under reading A

# %%
claims.value("bound_650", B["bound_ratio_650"])
claims.value("bound_800", B["bound_ratio_800"])
claims.value("bound_650_cell", B["bound_ratio_650_cell"])
claims.value("bound_800_cell", B["bound_ratio_800_cell"])
claims.bound("bound_worst", B["bound_ratio_worst_corners_P2_5_20"], max=0.5, basis="chosen",
             note="the surface-only flux stays below half of J_W/2 over the corners and P'' 5-20 Pa")
claims.value("bound_worst_T", B["bound_ratio_worst_with_T_corners"])
claims.value("bound_P2_root", B["bound_P2_root_650_Pa"], unit="Pa")
say("Even with no bulk resistance at all, the two faces of reading A in series pass only <<b6:.3f>> (650 °C) and"
    " <<b8:.3f>> (800 °C) of the half flux $J_W/2$ at the measured thicknesses (<<c6:.3f>> and <<c8:.3f>> with the"
    " printed 1e1 Pa $j^0_{ex}$ cells). Over the rounding corners of $\\sigma_{el}$, $j^0_{ex}$ and the thicknesses"
    " and $P''$ from 5 to 20 Pa the largest is <<w:.4f>> (<<wt:.4f>> with the half units of $T$ added), below the"
    " CHOSEN threshold of a half. At 650 °C the ratio reaches 1 at $P''$ = <<pr:.1f>> Pa, a root"
    " between 10 Pa and $P'$. Under reading A the surface-only ceiling is below half the computed BE25 Wagner flux at the reported"
    " thicknesses and tested pressures. The bound uses the page's finite-gradient extension of Eq. (3), whose surface law the paper"
    " limits to near equilibrium (\"valid only at conditions near to equilibrium\", p. 187); it is not a statement about BE25 itself.", b6=B["bound_ratio_650"], b8=B["bound_ratio_800"],
    c6=B["bound_ratio_650_cell"], c8=B["bound_ratio_800_cell"], w=B["bound_ratio_worst_corners_P2_5_20"],
    wt=B["bound_ratio_worst_with_T_corners"], pr=B["bound_P2_root_650_Pa"])

# %%
_t = time.time()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for r_, mk in zip(M.ALL_READINGS, ("o", "s", "^", "v", "D")):
    ax[0].semilogy(S.P2_SCAN, sc[r_], mk + "-", ms=3, label=f"reading {r_}")
ax[0].axhspan(B["win_lo"], B["win_hi"], color="r", alpha=0.25, label="measured, corners")
ax[0].axhline(1.0, color="0.5", lw=0.8)
ax[0].set(xlabel="P'' (Pa)", ylabel="$L_{1/2}/L_c$", title="half-flux thickness, BE25 (both temperatures)")
ax[0].legend(fontsize=8)
for f_, pts, row in (("Fig. 3", FIG3, "Fig. 3"), ("Fig. 4", FIG4, "Fig. 4")):
    t3r = T3[T3.figure == row].iloc[0]
    xx = np.linspace(min(0, pts.x_atm_n.min()), max(0, pts.x_atm_n.max()), 10)
    ax[1].plot(pts.x_atm_n, pts.j_1e7_mol_cm2_s, "o", ms=4, label=f"{f_} (digitised)")
    ax[1].plot(xx, float(t3r.beta_1e10) * 1e-3 / float(t3r.L_cm) * xx, "-", lw=0.8,
               label=f"Table 3, beta/L, {t3r.T_C} °C")
ax[1].set(xlabel="P'$^n$ - P''$^n$ (atm$^n$)", ylabel="j (1e-7 mol cm$^{-2}$ s$^{-1}$)", title="Eq. (13), perovskites")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()
TIMES["figure 2"] = time.time() - _t

# %% [markdown]
# Left: $L_{1/2}/L_c$ under the five readings across the permeate range, against the measured window (red band).
# Right: the digitised perovskite points of Figs. 3 and 4 with the Table 3 lines of Eq. (13).
#
# ### R6: Figs. 3-4 against Table 3 (digitised)

# %%
claims.bound("fig3_gap", B["fig3_gap_over_printed_pm"], min=-1.0, max=1.0, basis="chosen",
             note="LS slope through the origin of the digitised points within the printed +- / L of beta / L")
claims.bound("fig4_gap", B["fig4_gap_over_printed_pm"], min=-1.0, max=1.0, basis="chosen",
             note="as fig3_gap")
claims.value("Ea_apparent", B["t3_Ea_apparent_kJ_mol_0.05cm"], unit="kJ/mol")
_r3, _r4 = (T3[T3.figure == f_].iloc[0] for f_ in ("Fig. 3", "Fig. 4"))
say("The least-squares slope through the origin of the <<n3>> digitised points of Fig. 3 (read to about ±2 px,"
    " sidecar) differs from Table 3's $\\beta/L$ (<<L3>> cm, <<T3>> °C) by <<g3:.3f>> of the printed ± (divided by"
    " $L$), and for the <<n4>> points of Fig. 4 (<<L4>> cm, <<T4>> °C) by <<g4:.3f>>, both within the printed ±."
    " The two digitised slopes thus agree with $\\beta/L$ to within the printed ± divided by $L$, using Table 3's $\\beta$"
    " as in Eq. (13). Nothing about perovskite permeation beyond this is claimed.",
    n3=B["fig3_n_points"], g3=B["fig3_gap_over_printed_pm"], n4=B["fig4_n_points"], L3=_r3.L_cm, T3=_r3.T_C,
    L4=_r4.L_cm, T4=_r4.T_C,
    g4=B["fig4_gap_over_printed_pm"])

# %% [markdown]
# ## Validation
#
# **The pymrm route against the closed form** (650 °C, $L$ = 1 cm, reading A, a CHOSEN point where the bulk takes
# a visible share of the drop): the ladder of uniform grids from 20 to 1280 cells. The closed form is exact for this
# power-law $\sigma$, so it is a second route, not the same equations solved twice; it shares with pymrm only the
# model (Eq. 3 with Eq. 9 and reading A). `solve_bvp` is a second general route at the test point.

# %%
claims.bound("fv_J_orders_min", B["fv_J_orders_min"], min=1.9, max=2.1, basis="theory",
             note="observed orders of J on the triples from (40, 80, 160) to (320, 640, 1280)")
claims.bound("fv_J_orders_max", B["fv_J_orders_max"], min=1.9, max=2.1, basis="theory", note="as fv_J_orders_min")
claims.bound("fv_prof_orders_min", B["fv_prof_orders_min"], min=1.9, max=2.1, basis="theory",
             note="orders of the largest cell-centre error of s against the Kirchhoff profile, pairs from n = 40")
claims.bound("fv_prof_orders_max", B["fv_prof_orders_max"], min=1.9, max=2.1, basis="theory",
             note="as fv_prof_orders_min")
claims.bound("fv_richardson", B["fv_richardson_gap"], max=1e-9, basis="theory",
             note="Richardson (320, 640) of J against the closed form, relative")
claims.bound("fv_face_spread", B["fv_spread_max"], max=1e-10, basis="identity", structural=True,
             note="the conservative scheme carries one flux through every face: the spread is the solve's residual")
claims.bound("fv_a0", B["fv_a0_gap"], max=1e-12, basis="identity",
             note="round-off companion a = 0: the exact profile is linear and the scheme holds it")
claims.bound("fv_finest_over_roundoff", B["fv_finest_over_a0"], min=1e3, basis="theory",
             note="finest relative difference of J at least 1e3 times the round-off companion")
claims.bound("bvp_gap", B["bvp_gap"], max=1e-7, basis="tolerance", note="solve_bvp tol 1e-10, bc_tol 1e-13")
claims.bound("fvE_richardson", B["fvE_richardson_gap"], max=2e-9, basis="theory",
             note="reading E, 650 C, L = 0.16 cm: Richardson (320, 640) of J from pymrm against the closed form, relative")
print(f"{'n':>6} {'J (mol cm-2 s-1)':>22} {'max |s - s_exact|':>18} {'Newton its':>10}")
for n_ in S.LADDER:
    e_ = B["fv_errs"].get(n_, np.nan)
    print(f"{n_:6d} {B['fv_J'][n_]:22.9e} {e_:18.3e} {B['fv_nits'][n_]:10d}")
print(f"closed form J = {B['fv_exact_J']:.9e}")
say("Observed orders of $J$ on the four triples from (40, 80, 160): <<o>>; orders of the largest profile error"
    " against the closed form, pairs from $n$ = 40: <<p>> (theory: 2). The relative gap between the Richardson extrapolation of $J$ from (320, 640)"
    " and the closed form is within 1e-9 (here <<r:.1e>>; with (640, 1280) <<r2:.1e>>). On the tested grids, the relative spread of"
    " face fluxes is within 1e-10 (here <<s:.0e>>). The round-off companion with $a$ = 0 ($\\sigma$ constant, exact"
    " profile linear) agrees within 1e-12 (here <<z:.0e>>), and the finest difference of $J$ is more than 1e3 times"
    " that round-off level (here <<q:.0e>>), so the orders are not fitted to noise. `solve_bvp` at the test point agrees with the closed"
    " form within 1e-7 (here <<b:.0e>>). The pymrm solve under reading E (surface balances with the averaged rate,"
    " at the test thickness) agrees with its closed form after Richardson from (320, 640) within 2e-9 (here <<re:.1e>>).",
    o=", ".join(f"{v:.3f}" for v in B["fv_J_orders"]), p=", ".join(f"{v:.3f}" for v in B["fv_prof_orders"]),
    r=B["fv_richardson_gap"], r2=B["fv_richardson_gap_1280"], s=B["fv_spread_max"],
    z=B["fv_a0_gap"], q=B["fv_finest_over_a0"], b=B["bvp_gap"], re=B["fvE_richardson_gap"])

# %% [markdown]
# Further checks: the independent check table (numpy and scipy, not this page's code) agrees row by row before any
# claim is registered; the thin and thick limits of R3; the small-gradient limit and slope; the two identities of
# R5 (temperature independence of $L_{1/2}/L_c$ and $D/C = (P'/P'')^m$), labelled as identities.
#
# ### The break table
#
# Each row injects one defect through a configuration field, everywhere that field enters, and reruns every study.
# A row that applies a defect to one route only says so in its label.

# %%
ROWS = [
    ("Eq. (6) with 16 F^2 for 8 F^2", replace(S.C0, f2=16.0)),
    ("temperature in degC in RT", replace(S.C0, kelvin=0.0)),
    ("BE25 j0 exponent 1/2 (Eq. 10's) for 5/8, every reading", replace(S.C0, m=0.5)),
    ("BE25 sigma_el exponent 1/2 for 1/4", replace(S.C0, a=0.5)),
    ("Eq. (4)'s 1/2 carried into Eq. (8)", replace(S.C0, eq8_half=True)),
    ("small-gradient slope under reading C", replace(S.C0, slope_reading="C")),
    ("surface-only reference flux of the feed face only", replace(S.C0, jtop_faces=1)),
    ("Wagner flux with the arithmetic mean of sigma at the two gases", replace(S.C0, jw_mean="arithmetic")),
    ("pymrm route only: face sigma of the left cell", replace(S.C0, fv_face="left")),
    ("pymrm route only: sigma doubled", replace(S.C0, fv_sigma=2.0)),
    ("solve_bvp route only: j0 doubled in both boundary rows", replace(S.C0, bvp_j0=2.0)),
    ("permeate at 5e4 Pa for 10 Pa", replace(S.C0, P2=5e4)),
    ("reading B with m = 1", replace(S.C0, m_B=1.0)),
    ("reading A with m = a", replace(S.C0, m_A=0.25)),
    ("surface-only bound under reading C", replace(S.C0, bound_reading="C")),
    ("measured thickness against L_c of the other temperature", replace(S.C0, T_swap=True)),
    ("Eq. (13) without 1/L", replace(S.C0, fig_over_L=False)),
]
KEY = {  # claim name -> result key (count claims count their overlaps above 0)
    "t1_n_within": "t1_n_within_corners", "t1_min_overlap": "t1_min_overlap_halfunits", "t1_n_round": "t1_n_round_to_print",
    "t1_Lc_CSZ_1e5": "t1_Lc_CSZ_1230_1e5", "t1_pair_n_within": "t1_pair_n_within",
    "t1_sigma_pair_n_exact": "t1_sigma_pair_n_exact", "t2_n_within": "t2_n_within_corners",
    "t2_outside_rows": "t2_outside_rows", "t2_LaCoO3_overlap": "t2_LaCoO3_700_overlap_halfunits",
    "t2_LaCoO3_Dk": "t2_LaCoO3_700_Dk",
    "t2_n_round": "t2_n_round_to_print", "t2_900_min_um": "t2_900_min_um", "t2_900_max_um": "t2_900_max_um",
    "Lc_650": "Lc_650", "Lc_800": "Lc_800", "curve_L0.01": "curve_J_over_JW_A_L0.01",
    "curve_L0.1": "curve_J_over_JW_A_L0.1", "curve_L1": "curve_J_over_JW_A_L1", "curve_L10": "curve_J_over_JW_A_L10",
    "test_J_over_JW": "test_J_over_JW_A", "test_bulk_share": "test_bulk_share_dmu", "test_P_s1": "test_P_s1_Pa",
    "test_P_s2": "test_P_s2_Pa", "limit_thin": "limit_thin_J_over_Jtop_L1e-4", "limit_thick": "limit_thick_J_over_JW_L1e3",
    "small_limit": "small_limit_gap", "small_slope": "small_slope_richardson", "small_Delta10": "small_Delta10",
    "small_P2_over_P1": "small_P2_over_P1_at_10pct", "Lhalf_over_Lc_A": "Lhalf_over_Lc_A_650",
    "Lhalf_over_Lc_B": "Lhalf_over_Lc_B_650", "Lhalf_over_Lc_C": "Lhalf_over_Lc_C_650",
    "Lhalf_over_Lc_D": "Lhalf_over_Lc_D_650", "Lhalf_A_650_cm": "Lhalf_A_650", "Lhalf_A_800_cm": "Lhalf_A_800",
    "Lhalf_A_cells": "Lhalf_over_Lc_A_cells_650", "LhalfA_over_printed_Lc_1e1": "LhalfA_650_over_Lc_1e1_printed",
    "spread_D_over_C": "readings_spread_D_over_C", "spread_A_over_B": "readings_spread_A_over_B", "spread_identity": "spread_identity_gap",
    "T_identity": "T_identity_gap", "meas_ratio_650": "meas_ratio_650", "meas_ratio_800": "meas_ratio_800",
    "win_lo": "win_lo", "win_hi": "win_hi", "meas_overlap": "meas_ratio_overlap",
    "factor_B_below": "factor_B_below_worst", "factor_A_above": "factor_A_above_worst", "bracket": "bracket_labels",
    "factor_B_below_own": "factor_B_below_own", "factor_A_above_own": "factor_A_above_own",
    "pstar_lo": "pstar_lo_Pa", "pstar_hi": "pstar_hi_Pa", "B_Lmin_over_Lc": "B_Lmin_over_Lc",
    "B_J_over_JW_at_Lmin": "B_J_over_JW_at_Lmin",
    "bound_650": "bound_ratio_650", "bound_800": "bound_ratio_800", "bound_650_cell": "bound_ratio_650_cell",
    "bound_800_cell": "bound_ratio_800_cell", "bound_worst": "bound_ratio_worst_corners_P2_5_20",
    "bound_worst_T": "bound_ratio_worst_with_T_corners", "bound_P2_root": "bound_P2_root_650_Pa",
    "fig3_gap": "fig3_gap_over_printed_pm", "fig4_gap": "fig4_gap_over_printed_pm",
    "Ea_apparent": "t3_Ea_apparent_kJ_mol_0.05cm", "fv_J_orders_min": "fv_J_orders_min",
    "fv_J_orders_max": "fv_J_orders_max", "fv_prof_orders_min": "fv_prof_orders_min",
    "fv_prof_orders_max": "fv_prof_orders_max", "fv_richardson": "fv_richardson_gap", "fv_face_spread": "fv_spread_max",
    "fv_a0": "fv_a0_gap", "fv_finest_over_roundoff": "fv_finest_over_a0", "bvp_gap": "bvp_gap",
    "Lhalf_over_Lc_E": "Lhalf_over_Lc_E_650", "Lhalf_E_650_cm": "Lhalf_E_650_cm", "Lhalf_E_800_cm": "Lhalf_E_800_cm",
    "E_below_meas_650": "E_below_meas_650", "E_below_meas_800": "E_below_meas_800",
    "factor_E_below": "factor_E_below_window", "order_A_thick": "order_A_thick", "order_A_thin": "order_A_thin",
    "order_E_thick": "order_E_thick", "order_E_thin": "order_E_thin", "fvE_richardson": "fvE_richardson_gap",
}
assert set(KEY) == set(claims.metrics), sorted(set(KEY) ^ set(claims.metrics))
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, T_ROW = [], {}
for row, cfg in ROWS:
    _tr = time.time()
    Mb = S.run_all(P, cfg, FIG3, FIG4)
    for name, key in KEY.items():
        x_ = Mb[key]
        if not isinstance(x_, str) and not np.isfinite(x_):
            continue           # a quantity the defect leaves undefined (one root becomes none); other claims move
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<64} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:64]:<64} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
_moved_struct = sorted(k_ for k_ in claims.metrics if k_ in _caught and claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; structural claims moved by a row: {', '.join(_moved_struct) or 'none'}")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper or its experiment is wrong: the paper derives $L_c$ for small
# gradients and says so (p. 188). Which reading of $j^0_{ex}$ at a finite gradient is right. That BE25 is surface
# limited at 0.16 cm. Any flux as the paper's: the paper prints none for BE25. Any temperature dependence. Anything
# about perovskite permeation beyond the Table 3 check of R6. That the Table 2 miss is a misprint of a named cell.

# %% [markdown]
# ## What pymrm adds
#
# R1, R2 and R6 are table algebra and a least-squares slope; pymrm adds nothing there. For this power-law $\sigma$
# Kirchhoff integration reduces the bulk problem to one scalar flux equation (with implicit surface values under reading B),
# and it gives the R3 and R5 verdicts; pymrm is not needed for any of them. pymrm solves the nonlinear finite-gradient problem itself: a pressure-dependent
# conductivity with two wall values constrained by surface flux balances in one Newton system (`construct_grad` with
# `shapes_d`, `construct_div`, `newton` with the exact Jacobian), matching the closed form at second order, and it
# gives the profile in the solid. The finite-volume formulation does not use the Kirchhoff integral;
# the page tests it under readings A and E with the power-law conductivity. A reading-B solve, with $j^0$ at the solid
# surface value, is not shown. `H1.1` has a surface step at both faces of a palladium wall in closed form, and `H1.2` solves nonlinear surface steps at both faces of palladium
# with the wall values as unknowns in one Newton system. This page uses the same construction for an oxide, with a
# conductivity that depends on the pressure. Its small-gradient limit is the paper's own $L_c$.

# %% [markdown]
# ## Reuse

# %%
_cs = lambda p2: replace(c650, P1=2.1e4, P2=p2, reading="A")      # BE25, 650 °C, air feed (2.1e4 Pa), reading A
_jj = [M.kirchhoff(_cs(p2_), 0.16)["J"] for p2_ in (10.0, 100.0, 1000.0)]
assert _jj[0] < _jj[1] < _jj[2], "reading A no longer rises with the permeate pressure"
_jE = [M.kirchhoff(replace(_cs(p2_), reading="E"), 0.16)["J"] for p2_ in (10.0, 100.0, 1000.0)]
assert _jE[0] > _jE[1] > _jE[2], "reading E no longer falls with the permeate pressure"
say("- `model.Case` holds one membrane; for another oxide set `T_C`, `sigma_r`, `j_r` and the exponents `a` and `m`,"
    " whose defaults are those of BE25 (Eq. 10 gives $m$ = 1/2 for CSZ). `t_ion` is one constant over the whole thickness: use it only"
    " where it is close to 1. Otherwise set `t_ion` = 1 and let `sigma_r` and `a` describe the product $t_{el}t_{ion}\\sigma_{total}$ of"
    " Eq. (3) between the two pressures as a power law, which fails where the product has a minimum between them."
    " Take $L_c$ from `lc_eq6` with the product at the pressure itself, not from `lc_case`. Set `P1`, `P2` and `reading` too: their defaults are 1e5 Pa, 10 Pa and reading A. `sigma_r` and `j_r` belong to `P_REF` = 1e5 Pa:"
    " convert a value given at another pressure $P$ with $(10^5/P)^a$ and $(10^5/P)^m$ first. `lc_case` gives $L_c$ at 1e5 Pa;"
    " for an air feed call `lc_eq6` with the values at the feed pressure. Do not use reading A to choose a sweep gas: it"
    " takes the permeate rate at the gas pressure, so in this range the flux rises with the permeate pressure (BE25, 650 °C, 0.16 cm,"
    " air feed: <<j0:.2e>>, <<j1:.2e>> and <<j2:.2e>> mol cm$^{-2}$ s$^{-1}$ at 10, 100 and 1000 Pa, a factor <<f:.1f>> from 10 to"
    " 1000 Pa), while it falls under reading E (<<e0:.2e>>, <<e1:.2e>> and <<e2:.2e>>). The exchange rate also depends on the gas mixture"
    " \"even at the same oxygen partial pressure\" and on the sample (p. 188).",
    j0=_jj[0], j1=_jj[1], j2=_jj[2], f=_jj[2] / _jj[0], e0=_jE[0], e1=_jE[1], e2=_jE[2])

# %% [markdown]
# - `kirchhoff` and `l_half` give the flux and half-flux thickness for the power-law cases used here, on the retained
#   branch under reading B. `j_top` gives the surface-only flux for fixed face exchange rates (and under E).
# - `MembraneFV(case, L, n)` is the general route as this page checks it, under readings A and E with the power-law
#   conductivity. Another conductivity needs a change in `Case.sigma` and in the Jacobian line of `residual`, and the page
#   does not check that. Under reading B the wall entries of the Jacobian assume the power law of `Case.j0`, and the page does
#   not check that route.
# - `lc_eq6` and the corner helpers (`corner_range`, `overlap_half_units`) recompute any printed table of Eq. (6) or
#   Eq. (8) against its rounding.
# - Related: `H1.1` (surface steps at both faces of a palladium wall in closed form), `H1.2` (surface steps at both faces of a palladium membrane with the wall values as unknowns), `H1.7` (solution-diffusion), `B1.1` and `J3.4` (diffusion against a
#   surface or reaction resistance in a solid, the same structure).

# %%
# The numbers typed in the opening above are those of the claims (the opening is markdown, so it cannot compute them).
_open = (f"{B['Lhalf_over_Lc_A_650']:.0f} {B['Lhalf_over_Lc_B_650']:.1f} {B['Lhalf_over_Lc_E_650']:.1f} "
         f"{B['meas_ratio_650']:.1f} {B['meas_ratio_800']:.1f} {B['E_below_meas_650']:.0f} {B['E_below_meas_800']:.0f}")
assert _open == "42 1.9 3.5 3.8 4.2 8 16", _open

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
