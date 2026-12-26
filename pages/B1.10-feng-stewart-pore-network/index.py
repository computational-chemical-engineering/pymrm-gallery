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
# title: "Feng and Stewart (1973): pore radii fitted to diffusion can leave the permeability open"
# description: "The constants printed for 18 samples: what permeability each diffusion fit implies, what range the diffusion fluxes allow, and how that range depends on the lowest pressure of the runs."
# categories: [sec:B, struct:S9, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # Feng and Stewart (1973): pore radii fitted to diffusion can leave the permeability open
#
# **Catalog ID:** `B1.10` · **Structures:** `S9` · **Tier:** T2
#
# **Diffusion measured at equal pressure can leave open how easily gas flows through the same porous solid: unless the
# runs reach low enough pressures, the diffusion flux tells how much wide pore there is but hardly how wide it is, and
# flow depends on that width squared. For 17 of the 18 samples of Feng and Stewart (1973), pore distributions that keep
# the computed helium flux within 2 % of the paper's two-radius fit differ in permeability by a factor of 23 to 147 if
# pores up to 12 000 Å are allowed, and still 8.9 to 136 if the pores wider than the radius printed at 97.7 % of the
# pore volume, all taken as straight along the flux, hold no more than the other 2.3 %. Only for the sample measured from 0.001 atm is it 1.3, or 1.9 with pores up to
# twice its largest printed radius. So measure a flow: the paper, too, fits a permeability only where runs with a pressure
# gradient were available.**
#
# **How low.** At the pressure p\* the lighter gas has equal Knudsen and molecular diffusivity in a pore: for helium and
# nitrogen near room temperature about 800 atm over the radius in angstrom. With pores up to 12 000 Å, runs from a tenth
# of p\* of the widest (0.007 atm) to the paper's highest pressure leave a factor up to 5.1; 0.007 to 0.07 atm alone
# leaves up to 2033. A few pores wider than the limit can carry much of the flow unseen.
#
# **The printed fits.** Read as real pores, two radii imply 6.5 to 78 times the permeability of one radius in the 14
# samples whose runs all lie above p\* of the wider fitted radius, and 1.1 to 5.3 times in the other 4 (partly algebra:
# the two-radius permeability and p\* both contain that radius). In 10 of the 14 the paper's F-test rejects the single radius. Agreement is no proof: in 3 of
# the 4 the range with pores up to 12 000 Å is 56 to 147. The 14 and 4 are no rule: with one pore limit for all samples
# the ranges do not split this way.
#
# **Harshaw**, the only sample with printed permeabilities (0.77 to 0.84, 10⁻⁶ g cm s⁻² atm⁻¹, fitted to runs that include
# a pressure gradient): two radii imply 0.84 against 0.82 printed, the single radius 0.05 against 0.77.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B1.10-feng-stewart-pore-network"  # equals the page directory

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
# Imports. pymrm is used in model.py: the plate with a pressure difference, observed_orders and find_roots.
import contextlib
import io
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
say = lambda text: display(Markdown(text))      # prose whose numbers are written by code
up = lambda x, n: f"{np.ceil(x * 10**n) / 10**n:.{n}f}"        # bounds in prose are rounded outward
down = lambda x, n: f"{np.floor(x * 10**n) / 10**n:.{n}f}"

# %% [markdown]
# ## Background
#
# Two things move a gas through a porous solid. A difference in composition drives diffusion: in narrow pores the molecules
# collide mainly with the wall (Knudsen), in wide pores with each other (molecular). A difference in pressure drives viscous
# flow. A solid is often characterised by a diffusion experiment, with two gases at equal pressure on the two sides of a
# pellet, and the constants fitted to it are then at hand when a flow has to be computed.
#
# Feng and Stewart extend the flux model of Mason and Evans (1969) to a network of pores with a wide range of radii. They fit
# three simplified forms to helium-nitrogen fluxes from the literature and recommend the form with two lumped pore radii "for
# accurate work" (p. 146). This page asks what the radii fitted to diffusion say about the permeability of the same solid.
#
# **What the paper already says.** At equal pressure the permeability term of its working equations is zero. The paper keeps
# the permeability as a separate constant: it can be written as an integral over the pore distribution, but is "better obtained by
# fitting (11) to mass flux measurements" (p. 144). It fitted one for Harshaw, "since tests with pressure gradient were
# available" (Table II, note b, p. 145). That flow weighs a pore by the square of its radius and Knudsen diffusion by
# the radius is textbook knowledge (Froment, De Wilde and Bischoff 2011, p. 233, give $r^2/8$ for a long cylinder), and so is the comparison of the two diffusivities. The page adds the numbers for the 18
# samples and the comparison with the lowest pressure; these are not in the paper. It is not a correction of the paper.

# %% [markdown]
# ## The published model
#
# **One pore (Eqs. 2 to 4, 7, p. 143).** In a pore of radius $r$ the viscous flux is $-c_i\,(r^2/8\mu)\,dp/dl$, and the diffusion
# fluxes follow from
#
# $$\frac{dc_i}{dl} = -\frac{N_i}{D_{iK}(r)} + \sum_j\frac{N_j x_i - N_i x_j}{D_{ij}},\qquad
#   D_{iK} = 9.7\times10^{-5}\,r\sqrt{T/M_i}\quad(r\text{ in Å, }D\text{ in cm}^2/\text{s}),$$
#
# in matrix form $[N] = -[F(r)]^{-1}[dc/dl]$.
#
# **The network (Eqs. 10, 11, p. 144).** The pores are assumed to be thoroughly cross-linked, so that neighbouring pores hold nearly the same gas.
# Summing over all pores gives a viscous term with the permeability $\beta$ and a diffusion term weighted by the
# tortuosity-corrected void fraction $\kappa(r)\,d\epsilon(r)$. Comparing the two equations term by term gives
#
# $$\beta = \int\frac{r^2}{8}\,\kappa(r)\,d\epsilon(r).$$
#
# The paper does not write this line out.
#
# **Working forms (Eqs. 13 to 16, pp. 144-145).** For $m$ lumped radii, with a surface diffusivity $D_s$ for each species,
#
# $$[N_z] = -[c]\,\frac{\beta}{\mu}\frac{dp}{dz} - \sum_{k=1}^{m}W_k\,[F(r_k)]^{-1}\left[\frac{dc}{dz}\right]
#   - [D_s]\left[\frac{dc}{dz}\right].$$
#
# Eq. 13 is $m=1$ (with $W_1 = \epsilon\kappa$), Eq. 15 with $m=2$ is the recommended form. A third fit takes its two radii from the
# measured pore distribution, at 67.6 and 97.7 per cent of the pore volume (Eq. 16), and fits only $W_1$ and $W_2$. Eq. 14, the
# integral over the whole measured distribution, is "the least accurate" (p. 145) and is not used here: the paper prints five points of each
# distribution (three quartiles and the two radii of Eq. 16), and none for the widest 2.3 per cent of the pore volume.
#
# **What the page derives.**
#
# - *Implied permeability.* The $W_k$ and $r_k$ "may be regarded as lumped contributions" to the tortuosity-corrected
#   distribution (p. 145). Read as real pores they imply $\beta = \sum_k W_k r_k^2/8$. This reading is the page's.
# - *Flux at equal pressure.* With $dp/dz=0$ the sum of the equations of a pore gives $N_{N_2}/N_{He} = -\sqrt{M_{He}/M_{N_2}}$, and
#   the helium flux is a closed form,
#   $N_{He}L/c = \sum_k W_k\,g(r_k,p)$ with $g = \frac{D}{a}\ln\frac{1+q-a\,x_L}{1+q-a\,x_0}$, $D = D_{He,N_2}(p)$, $q = D/D_{He,K}(r)$,
#   $a = 1-\sqrt{M_{He}/M_{N_2}}$, and $x_0$, $x_L$ the helium fractions at the two faces.
# - *The pressure $p^*$.* $D_{He,K}(r) = D_{He,N_2}(p^*)$, so $q = 1$ at $p = p^*$ and $p^* \propto 1/r$. The page takes $r = r_2$, the
#   wider radius of Eq. 15.
# - *Why the lowest pressure matters.* Far above $p^*$ the flux through a pore does not depend on its radius, so it says how much
#   wide pore there is, but not how wide. Far below $p^*$ the flux is
#   $\sum W_kD_{K,k} - \left(1+\sqrt{M_{He}/M_{N_2}}\right)\frac{p}{2\,pD}\sum W_kD_{K,k}^2 + \dots$ (pure gases at the faces, $pD$ the product of pressure and
#   $D_{He,N_2}$), and $D_K^2\propto r^2$: the first effect of pressure carries the same sum as the permeability. This is checked under Validation. The effect is small
#   far below $p^*$, so runs must reach from well below $p^*$ up to it: at $10^{-3}p^*$ alone the first correction is at most
#   $\left(1+\sqrt{M_{He}/M_{N_2}}\right)/2\times10^{-3}$ of the flux, below 0.1 %.
#
# | symbol | meaning | code |
# |---|---|---|
# | $W_k, r_k$ | weights and radii of a fit | `Sample.fits["one"]`, `["two"]`, `["pct"]` |
# | $\beta$ | permeability, g cm s⁻² atm⁻¹ | `implied_beta` |
# | $g$ | flux of a unit weight at equal pressure | `Gas.unit_flux` |
# | $p^*$ | equal Knudsen and molecular diffusivity | `Gas.p_star` |
# | $N = -A\,dc/dz$ | Eq. 15 solved for the fluxes | `Gas.matrix` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed and used:** the constants of the three fits, the pressure ranges, the standard errors and largest deviations.
#
# **Not printed in the paper:** any single flux, the temperature, the gas compositions at the two faces, the pellet lengths,
# and the values of the viscosity and diffusivity (only their source, Hirschfelder et al. 1954, not consulted here).
# Every flux on this page is therefore a **computed flux** of a **printed fit**. "Measured" refers only to the runs behind Table III.
#
# **CHOSEN by the page:** 298.15 K; pure helium and pure nitrogen at the faces; ideal gas; κ = 1 (straight pores) in the pore volume check; viscosity and diffusivity from Bird,
# Stewart and Lightfoot (2002: Eqs. 1.4-14 to 1.4-16, 17.3-12, Tables E.1 and E.2; Eqs. 1.4-15 and 1.4-16 are Wilke's
# mixture formula of 1950, which the paper names too), kinetic theory with the force constants printed there;
# for the ranges a flux window of ±2 %, 10 pressures spaced evenly in the logarithm, and pores from 5 Å (1 Å for Corning, whose $r_1$ is 2 Å) up to twice the largest printed radius of the sample; for the plate a
# pressure difference of 5 % at the geometric mean of the pressure range, helium on the high-pressure side, no surface diffusion; and the value 1.1 of
# $p_{low}/p^*$ that divides the samples. The implied permeabilities use none of the gas properties.

# %%
GAS = M.Gas()
print(f"298.15 K: p D(He-N2) = {GAS.pD:.6f} cm2 atm/s, viscosity He {GAS.muA:.4e}, N2 {GAS.muB:.4e} g/(cm s)")
print(f"p* x radius (atm A): {GAS.p_star(1.0):.0f} at 298 K, " + ", ".join(f"{M.Gas(replace(M.C0, T=T)).p_star(1.0):.0f} at {T:.0f} K" for T in (273.15, 323.15)))

# %% [markdown]
# ## The data
#
# Tables I to III of the paper, transcribed as printed (tier 2). Table I (pp. 144-145) holds the constants, Table III (p. 146) the pressure
# ranges and misfits of the helium fluxes, Table II (p. 145) the misfits of helium and nitrogen fluxes for Cadle's four solids. From Table II the page uses
# one window, for Harshaw. The paper has no figure.
#
# Points to know before using these numbers:
#
# - **18 samples are 16 batches**: G-3B(2) and (2R), and G-35(3) and (3R), are from the same batches (Table I, note c). "Solid 1" is the name of
#   two different samples (Cunningham, Foster), so the page names samples by experimenter and solid.
# - For Cadle's four solids Table I prints the constants of Table II, which "correspond, within their uncertainty, to the values used in Table III"
#   (note b). The Harshaw constants come from a joint fit that includes the runs with a pressure gradient.
# - For BASF and G52 the fitted $r_2$ of Eq. 15 equals the percentile radius of Eq. 16 to the last digit (2919 and 6340 Å); for Harshaw the two are 2542 and 2563 Å.
# - Some entries do not go together: Zn-0103T has 444 Å at 67.6 per cent of the volume, below its 676 Å at 25 per cent; for Foster's Solid 2
#   $\epsilon\kappa$ and $W_1+W_2$ exceed the void fraction 0.16; for Corning $W_1+W_2$ exceeds 0.326, with $r_1$ = 2 Å, no longer large
#   relative to a molecule. The page uses the values as printed.
# - Not used in the computations: Eq. 14, the quartile radii, and the surface diffusivities except that of Harshaw in the
#   validation plate. The F-test flags of Table III (note c: with 95 % confidence one radius is not enough) enter only the
#   counts in the text.

# %%
TAB = {i: load_data(f"feng-stewart-1973-table{i}.csv", page=PAGE, dtype=str, keep_default_na=False) for i in (1, 2, 3)}
for f in [f"feng-stewart-1973-table{i}.csv" for i in (1, 2, 3)] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
S = M.samples(TAB[1], TAB[3])
_h = TAB[2].set_index("solid").loc["Harshaw"]
assert M.HARSHAW_TABLE_II == (float(_h.He_15_min_pct) / 100, float(_h.He_15_max_pct) / 100)
print(f"{len(S)} samples, {sum(s.flag for s in S.values())} with note c of Table III; printed permeability: "
      + "; ".join(f"{n} {', '.join(f'{1e6 * b:.2f}' for b in (s.beta['one'], s.beta14, s.beta['two'], s.beta['pct']))} (1e-6; Eqs. 13, 14, 15, 15 with 16)"
                  for n, s in S.items() if np.isfinite(s.beta["two"])))

# %%
GAPS = M.flux_gaps(S)
_g3, _g35 = GAPS["Haynes G-3B(2R)"], GAPS["Haynes G-35(3R)"]
_others = [n.split(" ", 1)[1] for n, v in GAPS.items() if v["outside"] and not n.startswith("Cadle") and n not in ("Haynes G-3B(2R)", "Haynes G-35(3R)")]
_dev = lambda s: 100 * max(abs(d) for d in s.dev13 + s.dev)
say(f"**Two printed fits that do not agree with Table III.** For G-3B(2R) both fits are printed within {_dev(S['Haynes G-3B(2R)']):.1f} % of the measured helium flux, "
    f"but at 298 K their printed constants give fluxes {-100 * _g3['first']:.0f} % apart at 1 atm. For G-35(3R) they are {-100 * _g35['first']:.0f} % apart where the printed deviations "
    f"allow {100 * _g35['allowed']:.0f} %. {', '.join(_others[:-1])} and {_others[-1]} exceed the allowed difference by less at some pressures of their runs. The cause is not established. "
    "Cadle's four solids are left out of this comparison, because Table I prints other constants for them (note b). "
    f"The Harshaw permeability that this page computes from the two radii is not the entry of Table I for Eq. 14 ({1e6 * S['Cadle Harshaw'].beta14:.2f}), which is a separate fit.")

# %% [markdown]
# ## PyMRM implementation
#
# The implied permeabilities and the fluxes at equal pressure are closed forms, and the ranges of R2 are linear programmes (SciPy, HiGHS).
# pymrm solves the case that has no closed form: a plate with different pressures on its two sides, where composition and pressure are
# coupled (`Plate` in `model.py`).
#
# - **Unknowns** $c_{He}$ and $c_{N_2}$ in `n` cells, shape `(n, 2)`, divided by the total concentration at $z=0$. The pressure is $RT(c_{He}+c_{N_2})$.
# - **Boundary conditions**: fixed concentrations at both faces, `{"a": 0, "b": 1, "d": c_i}` in `construct_grad`. The outward normal plays no part because $a = 0$.
# - **Operators** built once: `construct_grad` and `construct_div` (`nu=0`, flat plate), `construct_boundary_value_matrices` for the two outer faces, and the
#   mean of the two neighbouring cells on the inner faces.
# - **Flux** on every face: $N = -A\,dc/dz$, with one 2 x 2 inverse of $[F(r_k)]$ per pore radius plus the viscous term. Its derivative comes from `NumJac` with
#   `axes_diagonals=[0]`, because the flux itself reads the two neighbouring cells.
# - `newton` solves $\nabla\cdot N = 0$; the fluxes at `n` = 160 and 320 are extrapolated (second order).
#
# Fluxes are $N L$, because the pellet length is not printed. Before any result, every row of an independent check table must agree within its tolerance. Its rows for the
# 18 samples come from another code (interior-point linear programmes, plates by shooting); its first rows are the planning script's closed forms, simplex programmes and plate root-finding.

# %%
_t = time.time()
R1, R2, R3 = M.study_implied(S), M.study_range(S), M.study_plate(S)
_cv = M.check_rows(S, R1, R2, R3)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(_cv, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
TIMES["results and check"] = time.time() - _t
_t = time.time()
STUDIES = ("implied", "range", "plate", "windows", "readings", "scan", "moment", "numerics", "change", "flips", "bounds",
           "common", "advice", "c46")
B = M.run(S, M.C0, STUDIES)
assert max(B["k1_gap_he"], B["k1_gap_n2"], B["k2_gap"]) < 1e-7, "stop rule: route gap"
TIMES["studies"] = time.time() - _t
ORDER = sorted(S, key=lambda n: R1["x"][n])
LOW = R1["low"]
COL = {n: "tab:blue" if n in LOW else "tab:red" for n in S}

# %% [markdown]
# ## Results
#
# ### R1. The permeability that each printed fit implies

# %%
print(f"{'sample':<22}{'p_low/p*':>9}{'one radius':>12}{'two radii':>12}{'Eq. 16 radii':>13}{'two/one':>9}{'largest/smallest':>18}   (1e-6 g cm s-2 atm-1)")
for n in ORDER:
    b = R1["beta"][n]
    print(f"{n:<22}{R1['x'][n]:9.3f}" + "".join(f"{1e6 * b[k]:{w}.4g}" for k, w in (("one", 12), ("two", 12), ("pct", 13))) + f"{R1['ratio'][n]:9.2f}{R1['spread'][n]:18.2f}")

# %%
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.axvspan(B["x_low_max"], B["x_high_min"], color="0.9", label="no sample")
for sel, lab in ((LOW, "lowest pressure below p*"), ([n for n in S if n not in LOW], "lowest pressure above p*")):
    ax.loglog([R1["x"][n] for n in sel], [R1["ratio"][n] for n in sel], "o", color=COL[sel[0]], label=lab)
_shift = {"Haynes G-35(3)": (5, -11), "Haynes T-126": (5, 3), "Haynes G-35(3R)": (-62, 2), "Haynes G-3B(2)": (6, 4), "Haynes G-3B(2R)": (6, -9),
          "Haynes C-20": (-38, 5), "Cadle Harshaw": (-46, -8), "Haynes Al-1404T": (-4, -21), "Haynes Zn-0103T": (6, -3), "Haynes C-46": (6, -3), "Cadle BASF": (-2, -11), "Foster Solid 1": (4, 5)}
for n in S:
    ax.annotate(n.split(" ", 1)[1] if "Solid" not in n else n, (R1["x"][n], R1["ratio"][n]), textcoords="offset points", xytext=_shift.get(n, (5, 4)), fontsize=7)
ax.set_xlabel("lowest pressure of the runs / p* of the widest fitted pore")
ax.set_ylabel("implied permeability,\ntwo radii / one radius")
ax.set_xlim(0.006, 40)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("What two printed diffusion fits of the same sample imply for flow", fontsize=10)
plt.show()

# %%
say(f"**In {B['n_low']} samples the runs start at or below $p^*$ ($p_{{low}}/p^*$ at most {up(B['x_low_max'], 3)}), and the two printed fits imply permeabilities "
    f"{B['ratio_min']:.2f} to {B['ratio_low_max']:.2f} times apart. In the other {B['n_high']} they start above it (at least {down(B['x_high_min'], 3)}), and the fits are "
    f"{B['ratio_high_min']:.2f} to {B['ratio_max']:.1f} times apart.** No sample lies between. The margin is thin: {B['ratio_low_max']:.2f} (Corning) against "
    f"{B['ratio_high_min']:.2f} (G-35(3)); when every printed constant moves by half a unit of its last digit, {B['corner_low_max']:.2f} against {B['corner_high_min']:.2f}. "
    f"With the third printed fit included, the largest over the smallest is at most {up(B['spread_low_max'], 2)} in the four and at least {down(B['spread_high_min'], 2)} in the fourteen; "
    f"half a unit of rounding in the printed constants removes that gap ({up(B['spread_corner_low_max'], 2)} against {down(B['spread_corner_high_min'], 2)}).\n\n"
    f"This is partly algebra. The two-radius permeability contains $r_2^2$ and $p^*$ contains $1/r_2$, and {sum(s.p[0] == 1 for s in S.values())} of the 18 samples start at 1 atm, so for them the test "
    f"only asks whether $r_2$ is wider than {B['pstar_r']:.0f} Å. Only Cunningham's Solid 1 separates pressure from radius: it has the wide $r_2$ of {S['Cunningham Solid 1'].r_wide:.0f} Å, but runs from "
    f"{S['Cunningham Solid 1'].p[0]:g} atm, and its fits agree within a factor {R1['ratio']['Cunningham Solid 1']:.2f}. R2 does not use the implied permeabilities, but its pore limit is twice the largest printed radius of each sample, so the printed radii still enter. R3 weighs the same two permeabilities in a flow.\n\n"
    f"**Harshaw.** Two radii imply {B['beta_har_two']:.3f} against {1e6 * S['Cadle Harshaw'].beta['two']:.2f} printed (×10⁻⁶), a ratio of {B['k7_two']:.3f}; the Eq. 16 radii {B['beta_har_pct']:.3f} against "
    f"{1e6 * S['Cadle Harshaw'].beta['pct']:.2f}; one radius {B['beta_har_one']:.3f} against {1e6 * S['Cadle Harshaw'].beta['one']:.2f}. The good agreement of the first is one sample, and its constants were fitted together "
    "with the runs that have a pressure gradient.")

# %% [markdown]
# ### R2. The range that the diffusion fluxes allow
#
# Drop the lumping and ask: which permeabilities belong to *any* set of pores, up to a largest radius and without using the pore volumes of Table I, whose computed helium flux stays within ±2 % of
# that of the printed two-radius fit over the pressure range of the runs? The weights enter the flux and the permeability linearly, so the smallest and the
# largest permeability are two linear programmes per sample. The same window for every sample keeps the comparison to one change.
# **The upper end depends on the largest pore allowed**, here twice the largest printed radius of the sample.

# %%
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1]})
for i, n in enumerate(ORDER):
    b0 = R1["beta"][n]["two"]
    ax.plot(np.array(R2["range"][n]) / b0, [i, i], "-", lw=5, color=COL[n], alpha=0.5, solid_capstyle="butt")
    ax.plot(R1["beta"][n]["one"] / b0, i, "k<", ms=5, label="one radius" if i == 0 else None)
    ax.plot(1, i, "ko", ms=4, label="two radii" if i == 0 else None)
    ax.plot(R1["beta"][n]["pct"] / b0, i, "kx", ms=5, label="Eq. 16 radii" if i == 0 else None)
ax.set_xscale("log")
ax.set_yticks(range(len(ORDER)), [f"{n}  ({R1['x'][n]:.2g})" for n in ORDER], fontsize=7.5)
ax.set_xlabel("permeability / that implied by the two-radius fit")
ax.set_title("Range allowed by the fluxes within 2 %\n(in brackets: lowest pressure / p*)", fontsize=9.5)
ax.legend(fontsize=7.5, loc="lower left")
for n, c in (("Cunningham Solid 1", "tab:blue"), ("Cadle Harshaw", "tab:red")):
    f = np.geomspace(0.01, 10, 13)
    p = f * GAS.p_star(S[n].r_wide)
    p = p[p < 0.7 * S[n].p[1]]
    r = [M.sample_range(S[n], replace(M.C0, p_low=((n, q),))) for q in p]
    ax2.loglog(p / GAS.p_star(S[n].r_wide), [b / a for a, b in r], "-", color=c, label=n)
    ax2.plot(R1["x"][n], R2["span"][n], "o", color=c)
ax2.axvline(1, color="0.5", ls=":")
ax2.set_xlabel("lowest pressure / p*")
ax2.set_ylabel("largest / smallest permeability")
ax2.set_title("One change: the lowest pressure\n(circles: the runs of the paper)", fontsize=9.5)
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
WIN = M.study_windows(S)
KAPPA3 = M.study_volume(S, replace(M.C0, kappa_wide=1 / 3))   # the pore volume check for an isotropic solid
READ = {k: M.study_range(S, replace(M.C0, **v)) for k, v in M.READINGS.items()}
print("largest/smallest permeability: largest of the four samples | smallest of the fourteen")
print(f"{'flux window':<34}" + "".join(f"{f'pores to {f:g} x r_max':>24}" for f in M.R_FACTORS))
for w, lab in (("1 %", "+-1 %"), ("2 %", "+-2 %"), ("5 %", "+-5 %"), ("s", "+- standard error (Table III)"), ("own", "largest deviations (Table III)")):
    print(f"{lab:<34}" + "".join(f"{a:12.2f} |{b:7.2f}{'  no' if a >= b else '    '}" for a, b in (WIN[w, f] for f in M.R_FACTORS)))
COMMON = M.study_common_split(S)
print("\none pore limit for all samples (Angstrom): largest of the four samples | smallest of the fourteen")
print(f"{'flux window':<34}" + "".join(f"{f'pores to {lim:.0f}':>24}" for lim in M.LIMITS))
for w, lab in (("1 %", "+-1 %"), ("2 %", "+-2 %"), ("5 %", "+-5 %"), ("s", "+- standard error (Table III)"), ("own", "largest deviations (Table III)")):
    print(f"{lab:<34}" + "".join(f"{a:12.2f} |{b:7.2f}{'  no' if a >= b else '    '}" for a, b in (COMMON[w, lim] for lim in M.LIMITS)))
_q = M.study_range(S, replace(M.C0, r_limit=M.C0.common_limit))["span"]
COMMON_LOW = sorted(_q[n] for n in LOW)
print("\nother readings, window +-2 %, pores to 2 x r_max")
for k, q in READ.items():
    print(f"{k:<34}{q['k5_low_max']:12.2f} |{q['k5_high_min']:7.2f}")

# %%
OVER = [(n, M.over_volume(t)) for n, t in S.items() if M.over_volume(t) > 1]
assert [n for n, _ in OVER] == ["Foster Solid 1", "Haynes C-46", "Haynes Zn-0103T"]
say(f"**The range spans a factor {B['span_min']:.2f} to {B['span_low_max']:.2f} in the four samples that start at or below $p^*$ and {B['span_high_min']:.1f} to {B['span_max']:.0f} in the other fourteen.** "
    f"Changing only the lowest pressure moves a sample across. Cunningham's Solid 1 goes from {R2['span']['Cunningham Solid 1']:.2f} to {B['cun_0.1']:.1f} when its runs start at 0.1 atm and to "
    f"{B['cun_0.3']:.0f} from 0.3 atm; Harshaw goes from {R2['span']['Cadle Harshaw']:.1f} to {B['har_0.1']:.2f} when its runs start at 0.1 atm and to {B['har_0.01']:.2f} from 0.01 atm.\n\n"
    f"**Where the split fails.** With each sample's own largest deviations from Table III and no pore wider than the largest printed radius, the four reach {B['own1_low_max']:.2f} and the fourteen start at "
    f"{B['own1_high_min']:.2f}: no split. The same happens with the standard error as window ({B['s1_low_max']:.2f} against {B['s1_high_min']:.2f}). It fails in {B['n_window_fail']} of the {len(WIN)} "
    f"combinations of the table, both with the smallest pore limit; with these windows the samples differ in two things, the pressure and the scatter of their data. Of the {len(READ)} other readings (temperature, faces, reference fit, "
    f"number of pressures, pore limit) {B['n_read_split']} split. The closest call is the pore limit: with twice $r_2$ of Eq. 15 instead of twice the largest radius of the three fits, {B['r2_low_max']:.2f} "
    f"against {B['r2_high_min']:.2f}; the rule > 8 of the table below then fails, the split does not. "
    f"All {len(WIN)} tie the largest pore to the sample's own radii. With one limit of {M.C0.common_limit:.0f} Å for all samples there is no split: "
    f"{', '.join(f'{v:.1f}' if v < 10 else f'{v:.0f}' for v in COMMON_LOW[:-1])} and {COMMON_LOW[-1]:.0f} in the four against {B['common_high_min']:.1f} to {B['common_high_max']:.0f} in the fourteen; "
    f"none of the {len(COMMON)} combinations of window and limit splits.\n\n"
    f"**The pore volume as a check.** The opening also gives the ranges with the pores above the 97.7 % radius held to {100 * M.BEYOND:.1f} % of the pore volume. "
    f"Their weight is then at most κ times {100 * M.BEYOND:.1f} % of the void fraction, with κ = 1 for straight pores along the flux. With κ = 1/3, the paper's value for isotropic solids without dead ends (p. 144), "
    f"the ranges are {KAPPA3['volume_min']:.1f} to {KAPPA3['volume_max']:.0f}. Cunningham's Solid 1 is left out: its 97.7 % radius is wider than {M.C0.common_limit:.0f} Å. "
    f"In {', '.join(n for n, _ in OVER[:-1])} and {OVER[-1][0]} the printed two-radius fit itself puts {', '.join(f'{v:.1f}' for _, v in OVER[:-1])} and {OVER[-1][1]:.1f} times "
    "that much above this radius, so the volume is a check and not a truth.\n\n"
    f"**The fits against the range.** The one-radius permeability lies outside the range in {B['n_one_outside']} of the 18 samples. This follows from the fluxes: a fit whose computed flux stayed within 2 % would be inside, "
    "so in these samples the two printed fits give helium fluxes more than 2 % apart somewhere in the pressure range.\n\n"
    f"**Harshaw in numbers** (10⁻⁶ g cm s⁻² atm⁻¹). Within ±2 % and with pores up to {2 * S['Cadle Harshaw'].r_max:.0f} Å: {B['har_min']:.2f} to {B['har_max']:.2f}. With its own deviations of Table III "
    f"(+2.0, -2.3 %) and pores up to 10 000 Å: {B['k8_min']:.3f} to {B['k8_max']:.2f}; with runs from 0.1 atm {B['k8_min_01']:.3f} to {B['k8_max_01']:.2f}, from 0.01 atm {B['k8_min_001']:.3f} to {B['k8_max_001']:.2f}. "
    f"With the wider helium deviations of Table II (+10.2, -6.4 %), the fit its constants come from, and pores up to {2 * S['Cadle Harshaw'].r_max:.0f} Å: {B['har_wide_min']:.3f} to {B['har_wide_max']:.2f}. "
    "The printed 0.82 lies inside all of them.")

# %% [markdown]
# ### R3. A plate with a pressure difference
#
# How soon does the open permeability matter? The two-radius fit of each sample goes through a plate twice: once with its own implied permeability, once with
# that of the one-radius fit. **Only the permeability changes**; radii, weights and gas are the same. The pressure on the helium side is 5 % above that on the nitrogen
# side, which is at the geometric mean of the sample's pressure range.

# %%
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
for sel, lab in ((LOW, "lowest pressure below p*"), ([n for n in S if n not in LOW], "lowest pressure above p*")):
    ax.semilogx([R1["x"][n] for n in sel], [R3["plate"][n] for n in sel], "o", color=COL[sel[0]], label=lab)
for n in ("Haynes C-46", "Haynes Zn-0103T", "Foster Solid 1", "Cadle G52"):
    ax.annotate(n, (R1["x"][n], R3["plate"][n]), textcoords="offset points", xytext=(-8, 5), ha="right", fontsize=7.5)
ax.axhline(1, color="0.5", ls=":")
ax.set_xlabel("lowest pressure / p*")
ax.set_ylabel("helium flux, permeability of\ntwo radii / of one radius")
ax.set_title("Pressure difference 5 %, geometric mean pressure", fontsize=9.5)
ax.legend(fontsize=8, loc="upper left")
_H = S["Cadle Harshaw"]
_p = np.sqrt(_H.p[0] * _H.p[1])
_x = np.linspace(0, 0.1, 9)
_n0 = GAS.flux(_H.fits["two"], _p) * _p / (M.RG * GAS.T)
for k, lab, ls in (("two", "two radii", "-"), ("one", "one radius", "--")):
    N = np.array([M.plate_fluxes(GAS, _H.fits["two"], M.implied_beta(_H.fits[k]), 0.0, _p * (1 + d), _p, n=80) for d in _x]) / _n0
    ax2.plot(100 * _x, N[:, 0], "tab:red", ls=ls, label=f"helium, permeability of {lab}")
    ax2.plot(100 * _x, -N[:, 1], "tab:gray", ls=ls, label=f"nitrogen (opposite), {lab}")
ax2.set_xlabel("pressure difference (% of the pressure at the nitrogen side)")
ax2.set_ylabel("flux / helium flux at equal pressure")
ax2.set_title(f"Harshaw, two-radius fit, {_p:.2f} atm", fontsize=9.5)
ax2.legend(fontsize=7.5)
plt.tight_layout()
plt.show()

# %%
_small = min((n for n in S if n not in LOW), key=R3["plate"].get)
_big = max(LOW, key=R1["ratio"].get)
assert (_small, _big) == ("Haynes G-3B(2R)", "Haynes Corning")
assert GAPS[_small]["outside"] and GAPS[_big]["outside"]
say(f"**A pressure difference of 5 % makes the choice of permeability worth at most {up(100 * (B['plate_low_max'] - 1), 2)} % of the helium flux in the four samples, and {100 * (B['plate_high_min'] - 1):.1f} % "
    f"to a factor {B['plate_max']:.2f} in the fourteen.** The effect grows with the pressure difference; the smallest of the fourteen (G-3B(2R)) reaches 4 % at a difference of {100 * B['flip_dp']:.2f} %. "
    f"The smallest factor of the fourteen belongs to {_small.split(' ', 1)[1]} and the largest permeability ratio of the four to {_big.split(' ', 1)[1]}, whose printed fits do not agree with Table III (The data). "
    f"The plates are at different pressures: Cunningham's is at {B['cun_plate_p']:.3f} atm, and at 5 atm its factor is {B['cun_plate_5']:.2f}, inside the range of the fourteen. "
    "These are computed plates: the paper does not print the size of the pressure gradients in its Harshaw runs.")

# %% [markdown]
# ## Validation
#
# - **Two routes for the plate.** The fluxes of the finite-volume plate against collocation (`solve_bvp`) for Harshaw with all its printed constants, and for the 36 plates of R3.
#   Both call the same flux law (`Gas.matrix`); that law is tested by the check table, whose plates come from other codes.
# - **Closed form.** At equal pressure the plate must give the closed form for each of the 18 samples.
# - **Order.** From three successive grids (self-convergence) and against the collocation value. The window [1.9, 2.1] applies to the first.
# - **Low-pressure limit.** The first pressure correction of the flux, read at $10^{-3}p^*$, must give the implied permeability.
# - **The check table.** The closed-form rows are arithmetic on the printed numbers and guard the transcription. The ranges and plate ratios of the 18 samples come from an
#   independent code.

# %%
say(f"Route gap for Harshaw at 10 atm with 0.1 atm difference below 1e-7 (here {B['k1_gap_he']:.1e} helium, {B['k1_gap_n2']:.1e} nitrogen); the same at 1 and 65 atm (here {B['k1_gap_siblings']:.1e}) "
    f"and for the 36 plates of R3 (here {B['k1_gap_plates']:.1e}, the largest, C-46). "
    f"That largest gap is the grid error of the extrapolation from 160 and 320 cells: from 320 and 640 cells it is below 3e-8 (here {B['k1_gap_c46_fine']:.1e}). "
    f"Closed form at equal pressure: below 1e-7 (here {B['k2_gap']:.1e}).\n\n"
    f"Orders on 80 to 640 cells: {B['k3_order_min']:.4f} to {B['k3_order_max']:.4f} from successive differences, {B['k3_ref_min']:.4f} to {B['k3_ref_max']:.4f} against the collocation value. "
    f"The flux is uniform along the plate to a small part of the finest difference (below 1e-3, here {B['k3_roundoff']:.0e}), so the orders do not measure round-off. "
    f"Low-pressure limit: within 0.2 % of the implied permeability for all 18 samples (here {100 * B['moment_gap']:.3f} %).")

# %% [markdown]
# ### Claims and break table
#
# **Every rule was set with the planning values known.** The rules guard the page against a change; they are not predictions that passed a test. The dividing value 1.1 is
# natural only in its size: 1 is equal diffusivities, and Foster's Solid 2 sits just below it at 298 K.

# %%
V = lambda rtol, note=None: dict(rtol=rtol, note=note)
CH = "chosen"
SET = "set with the planning value known"
SPEC = [  # name, kind, options
    ("k1_gap_he", "bound", dict(max=1e-7, basis="tolerance", note="Harshaw, 10 atm, 0.1 atm difference")),
    ("k1_gap_n2", "bound", dict(max=1e-7, basis="tolerance")),
    ("k1_gap_siblings", "bound", dict(max=1e-7, basis="tolerance", note="1 and 65 atm")),
    ("k1_gap_plates", "bound", dict(max=1e-7, basis="tolerance", note="the 36 plates of R3")),
    ("k2_gap", "bound", dict(max=1e-7, basis="tolerance", note="18 samples at equal pressure")),
    ("k3_order_min", "bound", dict(min=1.9, max=2.1, basis="theory")),
    ("k3_order_max", "bound", dict(min=1.9, max=2.1, basis="theory")),
    ("k3_ref_min", "value", V(1e-2)), ("k3_ref_max", "value", V(1e-2)),
    ("k3_roundoff", "bound", dict(max=1e-3, basis="identity", structural=True, note="a converged steady flux is the same on every face")),
    ("k4_low_max", "bound", dict(max=6, basis=CH, note=SET)), ("k4_high_min", "bound", dict(min=6, basis=CH, note=SET)),
    ("k5_low_max", "bound", dict(max=5, basis=CH, note=SET)), ("k5_high_min", "bound", dict(min=8, basis=CH, note=SET)),
    ("k6_low_max", "bound", dict(max=1.02, basis=CH, note=SET)), ("k6_high_min", "bound", dict(min=1.04, basis=CH, note=SET)),
    ("k7_two", "bound", dict(min=0.95, max=1.05, basis=CH, note=SET)), ("k7_one", "bound", dict(max=0.1, basis=CH, note=SET)), ("k7_pct", "value", V(1e-6)),
    *[(k + t, "value", V(2e-3)) for t in ("", "_01", "_001") for k in ("k8_min", "k8_max")],
    ("k1_gap_c46_fine", "bound", dict(max=3e-8, basis="tolerance", note="C-46 plates, 320 and 640 cells")),
    *[(k, "value", V(2e-3)) for k in ("common_cun", "common_wide_min", "common_low_max", "common_low_wide_min", "common_high_min", "common_high_max",
                                     "synth_span", "synth_low", "synth_high", "scan01_common_max",
                                     "volume_min", "volume_max", "narrow_max", "missed_low", "missed_high", "p_tenth", "p_widest")],
    *[(k, "exact", {}) for k in ("n_common_wide", "n_common_low_wide", "n_common_fail", "n_ten", "n_ftest_high", "n_noflag_high", "n_gap_outside")],
    *[(k, "value", V(1e-5)) for k in ("spread_corner_low_max", "spread_corner_high_min", "ratio_noflag_min", "ratio_noflag_max", "gap_g3b", "gap_g35",
                                     "allow_g35", "cun_plate_p", "cun_plate_5", "flip_T_lo", "flip_T_hi")],
    ("n_low", "exact", dict(margin=min(1 - B["x_low_max"] / 1.1, B["x_high_min"] / 1.1 - 1), min_margin=0.05)), ("n_high", "exact", {}),
    *[(k, "value", V(1e-6)) for k in ("x_low_max", "x_high_min", "pstar_r", "pstar_r_273", "pstar_r_323", "ratio_min", "ratio_low_max", "ratio_high_min", "ratio_max",
                                     "corner_low_max", "corner_high_min", "spread_low_max", "spread_high_min", "beta_har_two", "beta_har_one", "beta_har_pct")],
    ("n_one_radius", "exact", {}),
    *[(k, "value", V(2e-3)) for k in ("span_min", "span_low_max", "span_high_min", "span_max", "cun_0.1", "cun_0.3", "har_0.1", "har_0.01", "har_min", "har_max", "har_wide_min",
                                     "har_wide_max", "own1_low_max", "own1_high_min", "s1_low_max", "s1_high_min", "read_ratio_min", "r2_low_max", "r2_high_min", "scan1_r2_max", "scan1_min", "scan1_max",
                                     "scan01_min", "scan01_max", "other01_max")],
    ("n_window_fail", "exact", {}), ("n_read_split", "exact", {}), ("n_one_outside", "exact", {}),
    *[(k, "value", V(1e-5)) for k in ("plate_low_max", "plate_high_min", "plate_max", "flip_T", "flip_dp")],
    ("moment_gap", "bound", dict(max=2e-3, basis="theory", note="first correction read at p*/1000")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, B[name], **opt)

# the numbers of the opening
for lit, name in (("17", "n_common_wide"), ("23", "common_wide_min"), ("147", "common_low_max"), ("8.9", "volume_min"), ("136", "volume_max"), ("1.3", "common_cun"),
                  ("1.9", "span_min"), ("8e2", "pstar_r"), ("0.007", "p_tenth"), ("0.07", "p_widest"), ("5.1", "scan01_common_max"), ("2033", "narrow_max"),
                  ("6.5", "ratio_high_min"), ("78", "ratio_max"), ("14", "n_high"), ("1.1", "ratio_min"), ("5.3", "ratio_low_max"), ("4", "n_low"),
                  ("10", "n_ftest_high"), ("3", "n_common_low_wide"), ("56", "common_low_wide_min"), ("0.84", "beta_har_two"), ("0.05", "beta_har_one")):
    claims.says(lit, name)
assert R2["span"]["Cunningham Solid 1"] == B["span_min"]   # the 1.9 of the opening is Cunningham's

# %%
C0 = M.C0
CUN, HAR = "Cunningham Solid 1", "Cadle Harshaw"
ROWS = [  # label, configuration, studies rerun, other arguments
    ("viscous flow left out in the pymrm route only", replace(C0, viscous=0.0), ("numerics",), {}),
    ("flux ratio M_A/M_B instead of its square root, closed form only", replace(C0, graham=1.0), ("numerics", "moment"), {}),
    ("left-cell concentration on the faces of the plate", replace(C0, face="left"), ("numerics", "c46"), {}),
    ("Cunningham Solid 1 taken from 1 atm", replace(C0, p_low=((CUN, 1.0),), regroup=True), ("implied", "range", "common"), {}),
    ("Harshaw taken from 0.3 atm", replace(C0, p_low=((HAR, 0.3),), regroup=True), ("implied",), {}),
    ("Cunningham Solid 1 from 0.3 atm, group kept", replace(C0, p_low=((CUN, 0.3),)), ("range", "windows", "readings"), {}),
    ("Harshaw from 0.1 atm, group kept", replace(C0, p_low=((HAR, 0.1),)), ("range", "windows", "readings"), {}),
    ("sensitivity: flux window +-5 % instead of +-2 %", replace(C0, window=(-0.05, 0.05)), ("range", "change", "scan", "common", "advice"), {}),
    ("sensitivity: pores to 3 x instead of 2 x the largest radius", replace(C0, r_factor=3.0), ("range", "scan"), {}),
    ("sensitivity: one pore limit of 20 000 A instead of 12 000 A", replace(C0, common_limit=2e4), ("common", "advice"), {}),
    ("sensitivity: dividing value of p_low/p* 0.1 instead of 1.1", replace(C0, split=0.1), ("common", "implied"), {}),
    ("Eq. 15 deviations left out of the allowed difference", replace(C0, band15=0.0), ("implied",), {}),
    ("pressure difference 0.5 % instead of 5 %", replace(C0, dp=0.005), ("plate",), {}),
    ("plate at the highest pressure instead of the mean", replace(C0, at="high"), ("plate",), {}),
    ("r^2/4 instead of r^2/8", replace(C0, geometry=1 / 4), ("implied", "plate"), {}),
    ("sum W r instead of sum W r^2", replace(C0, power=1.0), ("implied",), {}),
    ("Eq. 4 with 9.0e-5 instead of 9.7e-5", replace(C0, knudsen=9.0e-5), ("implied", "flips"), {}),
    ("773 K instead of 298 K", replace(C0, T=773.15), ("implied",), {}),
    ("Harshaw bounds with the lowest pressure 0.01 atm throughout", C0, ("bounds",), dict(p_low=0.01)),
    ("Harshaw bounds with twice the printed deviations", C0, ("bounds",), dict(widen=2.0)),
    ("low-pressure limit read at p*/10", C0, ("moment",), dict(f=0.1)),
]
claims.define_rows([r[0] for r in ROWS])
_t = time.time()
print(f"{'injected change':<66}{'failed':>7}  examples (claim: value with the change)")
for label, cfg, names, kw in ROWS:
    hit = [(k, x) for k, x in M.run(S, cfg, names, **kw).items() if k in claims.metrics and claims.breaks(label, k, x)]
    _first = sorted(hit, key=lambda h: not h[0].startswith("k"))[:3]
    print(f"{label:<66}{len(hit):7d}  " + "; ".join(f"{k}: {x:.4g}" for k, x in _first))
TIMES["break table"] = time.time() - _t
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
X273, X323 = ([f([x[n] for n in S if (n in LOW) == g]) for f, g in ((max, True), (min, False))] for x in (M.groups(S, replace(C0, T=T))[0] for T in (273.15, 323.15)))
say("| claim | rule | value | margin |\n|---|---|---|---|\n"
    f"| K4 two over one implied permeability, largest of the four | < 6 | {B['k4_low_max']:.3f} | {100 * (1 - B['k4_low_max'] / 6):.0f} % |\n"
    f"| K4 smallest of the fourteen | > 6 | {B['k4_high_min']:.3f} | {100 * (B['k4_high_min'] / 6 - 1):.0f} % |\n"
    f"| K5 range at ±2 %, largest of the four | < 5 | {B['k5_low_max']:.3f} | {100 * (1 - B['k5_low_max'] / 5):.0f} % |\n"
    f"| K5 smallest of the fourteen | > 8 | {B['k5_high_min']:.2f} | {100 * (B['k5_high_min'] / 8 - 1):.0f} % |\n"
    f"| K6 plate, largest of the four | < 1.02 | {B['k6_low_max']:.4f} | {100 * (1.02 - B['k6_low_max']):.1f} points |\n"
    f"| K6 smallest of the fourteen | > 1.04 | {B['k6_high_min']:.4f} | {100 * (B['k6_high_min'] - 1.04):.1f} points |\n"
    f"| K7 Harshaw implied over printed, two radii | within 5 % of 1 | {B['k7_two']:.3f} | {100 * (0.05 - abs(B['k7_two'] - 1)):.1f} points |\n"
    f"| K7 one radius | < 0.1 | {B['k7_one']:.3f} | {0.1 - B['k7_one']:.3f} |\n\n"
    f"K4 is partly algebra (R1), and its margin is thin. K5 does not use the implied permeabilities, but its pore limit and its reference flux come from the printed radii; K6 uses the same two as K4, weighed against the diffusion flux. At 273 and 323 K the samples fall on the same "
    f"sides of 1.1 as at 298 K (at 273 K the four reach {up(X273[0], 3)}, the fourteen start at {down(X273[1], 3)}; at 323 K {up(X323[0], 3)} and {down(X323[1], 3)}). Foster's Solid 2 starts exactly at $p^*$ at {B['flip_T']:.0f} K, so with 1 as the "
    "dividing value it would change sides below that temperature. With 1.1 the two groups stay the same for any assumed temperature from "
    f"{up(B['flip_T_lo'], 0)} to {down(B['flip_T_hi'], 0)} K.")

# %% [markdown]
# **What the page does not claim.** That the split is a law: it is a pattern in 18 printed fits, with a physical reason. That two radii underestimate or overestimate a flow. That the
# implied permeability of any sample other than Harshaw is right or wrong: none is printed. That any flux, temperature or composition here is the paper's.

# %% [markdown]
# ## What pymrm adds
#
# Little for the main message: the implied permeabilities and the fluxes at equal pressure are closed forms, and the ranges are linear programmes in SciPy. pymrm solves the coupled composition and pressure profiles of R3, and its
# `checks.observed_orders` and `checks.find_roots` give the orders and the two crossings. The paper prints the constants and misfits; the implied permeabilities, the ranges, the
# comparison with the lowest pressure and the plates are computed on this page.

# %% [markdown]
# ## Reuse

# %%
OTHER = {k: (M.Gas(replace(C0, **v)).p_star(1.0), M.scan_p_star(S, replace(C0, **v), 1.0), M.scan_p_star(S, replace(C0, **v), 0.1)) for k, v in {"He and N2, 298 K": {}, **M.OTHER_GASES}.items()}
print("range (largest/smallest permeability, fluxes within 2 %, pores to twice the largest printed radius) of the 18 samples")
print(f"{'gas pair':<22}{'p* x radius (atm A)':>20}{'runs from p*':>18}{'runs from p*/10':>18}")
for k, (q, a, b) in OTHER.items():
    print(f"{k:<22}{q:20.0f}{f'{a.min():.2f} to {a.max():.1f}':>18}{f'{b.min():.2f} to {b.max():.2f}':>18}")
ADV = M.study_advice(S)
# fluxes of a printed fit reached without wide pores (raises when no distribution up to 620 A fits within the window)
ZN = next(s for n, s in S.items() if "Zn-0103T" in n)
M.beta_range(GAS, ZN.fits["two"], np.geomspace(*ZN.p, C0.n_p), C0.window, 5.0, 620.0, C0.n_r)
# runs from p*/10 to p* of 12 000 A alone, per sample
NARROW = sorted(b / a for a, b in (M.sample_range(replace(s, p=(B["p_tenth"], B["p_widest"])), replace(C0, r_limit=C0.common_limit, p_low=()), GAS) for s in S.values()))
# the synthetic solid with the runs kept up to 20 atm
SYN20 = np.array(M.beta_range(GAS, M.SYNTHETIC, np.geomspace(0.1 * GAS.p_star(M.SYNTHETIC[1].max()), 20.0, C0.n_p), C0.window, 5.0, M.SYNTHETIC[1].max(), C0.n_r)) / M.implied_beta(M.SYNTHETIC, C0)
say(f"- **Have diffusion data and need a flow? Compare the lowest pressure of the runs with $p^*$ of the widest pore that the solid can hold**, from a measured pore distribution; "
    f"the wider fitted radius does not replace it: for Zn-0103T pores no wider than 620 Å give the fluxes of the fit with {ZN.fits['two'][1].max():.0f} Å within 2 %. "
    "`Gas(Config(T=..., pair=(light, heavy))).p_star(r)` gives $p^*$ for the pairs in the table above; name the lighter gas first. "
    f"The product of $p^*$ and the radius is {B['pstar_r_273']:.0f} to {B['pstar_r_323']:.0f} atm Å for helium and nitrogen from 273 to 323 K, but very different for other gases or temperatures: compute it, do not reuse the 800.\n"
    f"- **Without a measured pore distribution, use the wider radius of a two-radius fit, not the radius of a one-radius fit.** With the radius of the one-radius fit, {B['n_one_radius']} of the {B['n_high']} samples that start above $p^*$ would pass the test.\n"
    f"- **Passing is not enough.** If no flow can be measured, extend the diffusion runs down to a tenth of that $p^*$, and keep the runs at the higher pressures. If no pore is wider than twice the largest printed radius, "
    f"runs from a tenth of $p^*$ of the wider fitted radius leave at ±2 % at most a factor {up(B['scan01_max'], 2)} for these 18 samples, and at most {up(B['other01_max'], 2)} for the other gases in the table; "
    f"runs from $p^*$ itself leave up to {up(B['scan1_max'], 1)} (up to {up(B['scan1_r2_max'], 1)} when no pore may be wider than twice $r_2$), and fluxes known to ±5 % leave up to "
    f"{M.scan_p_star(S, replace(C0, window=(-0.05, 0.05)), 0.1).max():.1f} at a tenth of $p^*$. With one widest pore of {M.C0.common_limit:.0f} Å for all samples and runs from a tenth of its $p^*$ to the highest pressure of the paper, "
    f"the factor is at most {up(B['scan01_common_max'], 1)}; runs from a tenth of its $p^*$ to that $p^*$ alone leave up to {B['narrow_max']:.0f}, in three samples (Corning, Haldor Topsoe, Foster's Solid 2) whose fitted pores are then all far below their own $p^*$; the other {len(NARROW) - 3} samples leave at most {up(NARROW[-4], 1)}. A small amount of wider pores can carry much of the flow and little of the diffusion, and the range does not show it.\n"
    f"- **The range tried on a synthetic solid** of three pore sizes up to {M.SYNTHETIC[1].max():.0f} Å, with runs from a tenth of $p^*$ of its widest pore up to $p^*$, that radius as the limit and fluxes within ±2 %: "
    f"the range is {B['synth_low']:.2f} to {B['synth_high']:.2f} times the true permeability, a factor {B['synth_span']:.1f}; with the runs kept up to 20 atm, as advised, {SYN20[0]:.2f} to {SYN20[1]:.2f}. "
    f"The truth lies inside because the limit is right. With a further weight of {M.MISSED[0]:g} at {M.MISSED[1]:.0f} Å, which that limit misses, the range is "
    f"{B['missed_low']:.2f} to {B['missed_high']:.2f} times the true permeability, although the fluxes still fit within 2 %.\n"
    "- **Your own sample:** `beta_range(gas, (W, r), pressures, window, r_min, r_max)` gives the range for any fit. Set `r_max` from what you know of the solid; the upper end follows it.\n"
    "- **A plate with a pressure difference:** `plate_fluxes(gas, (W, r), beta, Ds, p0, pL)` returns both fluxes times the thickness.\n"
    "- **Related pages:** `A4.3` (the dusty gas model with one pore size and viscous flow), `A4.4` (Knudsen and molecular diffusion in one pore size), `A4.2` (Maxwell-Stefan diffusion without walls), "
    "`B1.9` (a formula that predicts pellet diffusion from the porosities, on helium-nitrogen fluxes), `B1.13` (reaction in designed pore networks).")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
