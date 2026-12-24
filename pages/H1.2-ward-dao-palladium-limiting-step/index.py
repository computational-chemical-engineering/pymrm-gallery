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
# title: "Which step limits hydrogen permeation through palladium (Ward and Dao 1999)"
# description: "Seven permeation steps in series, with the rate laws and parameters of the printed model. Eq. (31) taken at each surface's own coverage, as the paper says it was, reproduces the fluxes of Figs. 5a, 5b and 7; two other readings miss them by 22 times the chosen tolerance or more. The diffusion and desorption limits cross, and the apparent pressure exponent can fall below or rise above 0.5."
# categories: [sec:H, struct:S3, tier:T1, data:tier4]
# date: 2026-12-21
# ---
#
# # Which step limits hydrogen permeation through palladium (Ward and Dao 1999)
#
# **Catalog ID:** `H1.2` · **Structures:** `S3` · **Tier:** T1
#
# Ward and Dao (1999) describe hydrogen permeation through a palladium membrane as seven steps in series and ask which
# one limits. **Rebuilt from the printed equations, with the surface exchange rate taken at each surface's own coverage
# as the paper says, the model reproduces the plotted fluxes; the two other readings that we tried miss them by 22 times
# the chosen tolerance or more.** For a clean 1 um membrane at 1 atm against vacuum, diffusion limits above about 528 K
# and desorption below it; the paper says about 525 K. That temperature rests on a desorption energy chosen to agree
# with permeation data and lies just below the range of the diffusion data. Four of the paper's 34 plotted downstream
# coverages are not reproduced.
#
# The seven steps are a gas film, dissociative adsorption, surface-to-bulk exchange, diffusion through the metal,
# bulk-to-surface exchange, recombinative desorption and a second gas film. Ward and Dao take or estimate the rate
# constants from surface-science and membrane literature ($E_d$ = 10 kcal/mol H was chosen because it agreed better with
# permeation data, p. 215) and solve the steady chain in a spreadsheet. They report no measurements of their own; Fig. 4
# compares their model with literature data, which this page does not use.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H1.2-ward-dao-palladium-limiting-step"  # equals the page directory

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
# checks.find_roots (the half-flux temperatures). numpy and scipy: route A (brentq), the fits.
import contextlib
import io
import math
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
# For hydrogen permeation through palladium, diffusion through the metal with the dissolved hydrogen in equilibrium
# with the gas at both faces gives the textbook Sieverts flux $J \propto P_1^{0.5} - P_2^{0.5}$.
# In thin membranes, at low temperatures or behind a gas-phase resistance another step can limit and the flux departs
# from that law. Ward and Dao built the whole series of steps to see which one takes over where.
# The comparisons with Ward and Dao use the paper's own plotted model (digitised, labelled DIGITISED) and its text
# statements. The page says nothing about real palladium and nothing about the
# literature data of the paper's Fig. 4.
#
# Sibling pages: `H1.1` lumps the surface into one exchange step in series with the wall, which moves the exponent
# from 0.5 toward 1; `H1.7` is linear solution-diffusion. Here adsorption, desorption and both surface-bulk
# exchanges are resolved, and the exponent can move either way.

# %% [markdown]
# ## The published model
#
# One flux $J$ (mol H cm$^{-2}$ s$^{-1}$, atoms) passes every step in series (pp. 213-217):
#
# | step | rate law (paper's equation) | code |
# |---|---|---|
# | gas film, each side | $J = 2h(C - C_s)$, $C = P/RT$ (1) | `_chain` (h1, h2) |
# | adsorption | $2 S_0 G(\theta)\Gamma$, $\Gamma = C_s (RT/2\pi M)^{0.5}$ (2, 3, 6) | `Case.ads` |
# | desorption | $2 k_d N_s^2 \theta F(\theta)$, $k_d = k_0 e^{-2E_d/RT}$ (8-12, $z = 4$) | `Case.des` |
# | surface to bulk, net | $N_s N_b[\nu_d\theta(1-X) - \beta_d X(1-\theta)]$ (13, 14, 18, 19) | `Case.s2b` |
# | bulk diffusion | $J = D N_b (X_1 - X_2)/\Delta z$, $D = D_0 e^{-E_{diff}/RT}$ (16, 17) | `MembraneFV`, `_chain` |
#
# The quasi-chemical pair functions are Eq. (5) for $\theta_{00}$ and Eq. (11) for $F$, with $G = [1 +
# K(1/\theta_{00} - 1)]^{-1}$ (Eq. 6). The pre-exponential $\nu_0$ of the surface-to-bulk step comes from Eq. (31),
#
# $$\frac{\beta_0}{\nu_0} = \frac{10.154}{T^{0.25}}\left(\frac{G(\theta)\,\theta}{F(\theta)(1-\theta)^2}\right)^{0.5},$$
#
# which is derived by matching the dilute-bulk equilibrium relation to Sieverts' law with
# $K_s = 351.6\,e^{-1007/T}$ atm$^{0.5}$ (Eq. 30). The paper solves the chain sequentially: "the equations were set up such that the difference
# between the forward and reverse rate equaled the trial value of the steady-state H flux" (p. 218), then searches
# the flux that meets the downstream pressure.
#
# **The ambiguous step.** Eq. (31) depends on coverage, and the paper says that "the value of $\nu_0$ was
# determined using Eq. (31) as a function of $\theta$ for the particular surface" (p. 217). Three readings are
# tested: **L**, the bracket at each face's own coverage, as the paper states (U and Z are tested beside it
# because U fits the retained points of Fig. 11's surface-to-bulk curve); **U**, the bracket set to 1; **Z**, the
# bracket at $\theta \to 0$, whose square root equals $e^{w/(2RT)}$.

# %% [markdown]
# ## Parameters and assumptions
#
# Table 1 (p. 218) and the text values (pp. 213-217) are loaded below as printed. CHOSEN, each with its reason:
#
# - $R$ = 8.314462618/4.184 cal/(mol K) in every Arrhenius factor (the paper prints no $R$; this value gives the
#   351.6 of Eq. 30), $M$ = 2.01588 g/mol for H$_2$, and $w/kT$ read as $w/RT$ (w is printed per mole);
# - $K_s$ from the printed right-hand side of Eq. (30) and the constant 10.154 of Eq. (31) as printed, so that the
#   model is the paper's (both are discussed under misprints);
# - $N_s$ = 2.8e-9 mol/cm$^2$ from Table 1, not the p. 215 formula value (Fig. 9b decides it, below);
# - $E_d$ = 10 kcal/mol, so $E_A$ = 13.3 kcal/mol, as the paper uses "for all further calculations" (p. 220);
#   $E_d$ = 12 only for the regime-map comparison of Figs. 3 and 5a;
# - comparisons at the nominal temperature of each plotted symbol, inferred from its position: the top axes of Figs. 5a,
#   5b and 8 print 973, 773, 673, 573, 473 and 373 K and those of Figs. 3 and 4 print 973, 873, 773, 673, 573 and 473 K,
#   the temperatures between them (for example 450, 510 and 520 K) are not printed; digitised points with a correlation peak below 0.4 are excluded;
# - the local exponent $d\ln J/d\ln P_1$ by central differences in $\ln P$, $h = 10^{-3}$, Richardson over $h$
#   and $h/2$.

# %%
T1 = load_data("ward-dao-1999-table1.csv", page=PAGE, dtype=str).set_index("parameter")
TV = load_data("ward-dao-1999-text-values.csv", page=PAGE, dtype=str).set_index("name")
DATA = {k: load_data(f"ward-dao-1999-{k}-points.csv", page=PAGE)
        for k in ("fig5a", "fig5b", "fig7", "fig9b", "fig10b", "fig11")}
DATA["text"] = TV
ERR = {k: load_meta(f"ward-dao-1999-{k}-points.csv", page=PAGE)["acquisition"]["estimated_error"].split(",")[0]
       for k in ("fig5a", "fig5b", "fig7", "fig9b", "fig10b", "fig11")}
print(T1[["value", "unit"]].to_string())
# the page's parameter set is model.P0; it must equal Table 1 as printed
for sym, attr, scale in (("k0", "k0", 1.0), ("beta0", "beta0", 1.0), ("D0", "D0", 1.0), ("Nb", "Nb", 1.0),
                         ("Ns", "Ns", 1.0), ("EB", "EB", 1e-3), ("Ediff", "Ediff", 1e-3)):
    assert float(T1.loc[sym, "low"]) == getattr(M.P0, attr) * scale, sym
assert float(T1.loc["Ed", "low"]) == M.P0.Ed * 1e-3 and float(T1.loc["Ed", "high"]) == S.C0.ed_alt * 1e-3
for name, val in (("K_precursor", M.P0.K), ("S0", M.P0.S0), ("Ks0", M.P0.Ks0), ("KsT", M.P0.KsT),
                  ("C31", M.P0.C31), ("h", S.H_FILM)):
    assert float(TV.loc[name, "value"]) == val, name
assert float(TV.loc["w", "value"]) * 1e3 == M.P0.w


def tv(name):
    """A printed text value (as printed)."""
    return TV.loc[name, "value"]


# %% [markdown]
# ## The data
#
# The paper reports no measurements of its own. Its plotted model points (Figs. 5a, 5b, 7, 9b, 10b) and the Fig. 11 limit
# curves are DIGITISED from 300 ppi renders by template matching; each file's sidecar gives the method, the
# reading error and the exclusion rule. They are model output, not measurements, and they test whether the rebuilt
# model reproduces the selected plotted points and curves. Table 1 and the text values are read from the page images. The check values are
# computed by a separate script (numpy and scipy, not this page's code) from the same equations. Figs. 3, 6, 8, 9a and
# 10a are model output too and are not scored here.
#
# The first search for the symbols started from the rebuilt model's own values. A second reading without a model value
# confirms Figs. 5a, 5b, 7 and 9b; in Fig. 10b it moved four symbols, and the file holds the new values. Fig. 11 was read
# once, in a window around the closed forms.

# %%
for f_ in ("ward-dao-1999-table1.csv", "ward-dao-1999-text-values.csv", "ward-dao-1999-fig5a-points.csv",
           "ward-dao-1999-fig5b-points.csv", "ward-dao-1999-fig7-points.csv", "ward-dao-1999-fig9b-points.csv",
           "ward-dao-1999-fig10b-points.csv", "ward-dao-1999-fig11-points.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# Two routes solve the same steady model with the gas films omitted.
#
# - **Route A** (`model.solve_chain`) is the paper's sequential calculation: for a trial flux, the upstream film,
#   $\theta_1$, $X_1$, $X_2$, $\theta_2$ and the downstream gas follow in turn, and `brentq` finds the flux that
#   meets the downstream pressure. Every coverage root is taken in $\phi = \ln(\theta/(1-\theta))$, so a coverage
#   near 1 keeps its digits, and the pair functions are written without cancellation at either end.
# - **Route B** (`model.MembraneFV`) is one Newton system for both nonlinear surface closures, their coverages
#   and the bulk. Unknowns $[\phi_1, x_{w1}, x_1 \ldots x_n, x_{w2}, \phi_2]$ with $x = X K_s(T)$ (order one), the
#   bulk on $n$ cells (layout `(n, 1)`); rows scaled by the Sieverts flux.
#   `construct_grad((n, 1), x_f, None, bc, shapes_d=((1, 1), (1, 1)))` with the Dirichlet dictionary
#   `{"a": 0, "b": 1, "d": 1}` at both ends ($X(0) = x_{w1}/K_s$, $X(L) = x_{w2}/K_s$): through `shapes_d` the
#   wall values are unknowns multiplying constant matrices. `construct_div(..., nu=0)` (plane membrane) gives the
#   cell balances. The bulk rows are linear and assembled once; the four surface rows are differentiated by
#   complex step, exact to round-off. `newton` runs undamped from local closures (gas-equilibrium $\theta_1$, a
#   trial flux, a linear profile), with no outer flux search; a damped restart would be counted.
#
# Because $D$ does not depend on $X$ (Eq. 17), the bulk profile is linear and a cell-centred finite-volume grid
# represents it exactly. On the tested grids, the numerical gap between routes B and A is on the reported round-off
# scale. That agreement is an IDENTITY of this model, not a test of accuracy.
#
# The independent check table is asserted row by row before any claim.

# %%
_t = time.time()
BASE = S.run(S.C0, DATA)
TIMES["studies"] = time.time() - _t
CV = S.check_rows(BASE)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
N_CV = len(load_data("check_values.csv", page=PAGE))
print(f"{len(_dev)} of {N_CV} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
assert BASE["newton_restarts"] == 0, "a baseline pymrm solve needed a restart"
assert np.isfinite(BASE["R_flip_Tstar_window"]), "525 K does not leave the T* window for any R of the interval"
print(f"Newton iterations per route-B solve on every grid: {BASE['newton_its_min']} to {BASE['newton_its_max']}; "
      f"restarts {BASE['newton_restarts']}")
print("route B against route A (T, L um, n: round-off scale n^2 eps X1/(X1 - X2) (here relative gap) | iterations | restarts)")
for T_, L_, n_, g_, b_, it_, rs_ in BASE["routes_rows"]:
    print(f"  {T_:.0f} K, {L_ * 1e4:g} um, n = {n_:3d}: {b_:.1e} (here {g_:.1e}) | {it_} | {rs_}")

# %% [markdown]
# ## Results
#
# ### R1: the printed constants and what they imply

# %%
B = BASE
say("Eq. (21) gives $\\Gamma_{j0}$ = <<g:.5g>> s$^{-1}$ against the printed " + tv("Gamma_j0") + " (<<gh:.3f>> "
    "half units of the last printed digit), and Eq. (22) with $(1 - \\theta) \\to 1$ gives $\\beta_0$ = <<b:.4g>> "
    "against Table 1's " + T1.loc["beta0", "value"] + " (<<bh:.3f>> half units). $E_A = E_d + E_B - 2.0$ = <<ea:g>> "
    "kcal/mol at $E_d$ = 10, as printed (p. 216).",
    g=B["Gamma_j0_per_s_Eq21"], gh=B["c1_gj0_halfunits"], b=B["beta0_from_Eq22"], bh=B["c1_beta0_halfunits"],
    ea=B["EA_kcal_Ed10"])
say("**Eq. (30) is internally inconsistent (an identity on printed digits).** $1007 = 2000/R$ needs $R$ in "
    "(<<a:.5f>>, <<b:.5f>>], while $351.6 = \\exp(11.65/R)$ needs $R$ in (<<c:.5f>>, <<d:.5f>>]: the intervals are "
    "disjoint by <<gap:.2e>> cal/(mol K), so no single $R$ gives both numbers. The page uses 351.6 exp(-1007/T) as "
    "printed. The Eq. (31) constant recomputed from Eqs. (23) and (30) with $M$ = 2.01588 and CODATA $R$ is "
    "<<c31:.5g>>; with $M$ = 2 and $K_{s0} = \\exp(11.65/1.987)$ it is <<c31b:.5g>>, the printed "
    + tv("C31") + ".",
    a=B["c2_R_1007_lo"], b=B["c2_R_1007_hi"], c=B["c2_R_3516_lo"], d=B["c2_R_3516_hi"], gap=B["c2_gap"],
    c31=B["C31_recomputed_Eq23_Eq30"], c31b=B["C31_with_M2_R1p987"])
say("Eq. (3) gives a bombardment rate at 1 atm of <<g3:.3f>> mol H$_2$ cm$^{-2}$ s$^{-1}$ at 373 K, <<g6:.3f>> at "
    "673 K and <<g9:.3f>> at 973 K; the text's \"approximately " + tv("Gamma_text") + " mol H$_2$/cm$^2$ s\" (p. 224, "
    "again p. 227) is not what Eq. (3) gives at 673 K: Fig. 11 plots $2\\Gamma$ with the $2\\pi$ ($2\\Gamma$ = <<g3x:.3f>> at "
    "373 K, twice <<g3:.3f>>), and the printed \"about 3\" follows without the $2\\pi$ (<<g6n:.3f>> at 673 K) or as the atomic "
    "rate $2\\Gamma$ at the cold end. Eq. (35) at the paper's example "
    "(10$^{-3}$ mol H cm$^{-2}$ s$^{-1}$, 673 K) gives <<h1:.2f>> and <<h2:.2f>> cm/s, the printed "
    + tv("h1_crit") + " and " + tv("h2_crit") + ". The support's \"h≈" + tv("h_support") + " cm/s\" (p. 223) "
    "is reproduced with its \"viscous H$_2$ flow\" counted in mol H$_2$, as printed (<<hs2:.2f>>; <<hs1:.2f>> in mol H, "
    "the unit of the Eq. (35) example).",
    g3=B["Gamma_1atm_373K_molH2"], g6=B["Gamma_1atm_673K_molH2"], g9=B["Gamma_1atm_973K_molH2"],
    g6n=B["Gamma_673K_no2pi"], g3x=2.0 * B["Gamma_1atm_373K_molH2"], h1=B["h1_Eq35_cm_s"], h2=B["h2_Eq35_cm_s"], hs2=B["h_support_molH2_cm_s"],
    hs1=B["h_support_molH_cm_s"])
_d973 = B["fig9b_973_digitised"]
say("**$N_s$.** At 973 K and 1 atm the upstream coverage at gas equilibrium is <<tp:.5f>> with Table 1's "
    "$N_s$ = " + T1.loc["Ns", "value"] + " and <<tf:.5f>> with the p. 215 formula value <<nsf:.4e>>; Fig. 9b's "
    "symbol reads <<d:.4f>> (DIGITISED; " + ERR["fig9b"] + "), so Fig. 9b at 973 K selects Table 1's value by <<m:.4f>> in coverage and it is "
    "used. With the formula value and the printed 10.154 reading L scores <<f7:.4f>> on Fig. 7, which misses the "
    "threshold (<<t7:g>>), and <<f5:.4f>> on Fig. 5a (threshold <<t5:g>>). The printed 10.154 itself matches Table 1's $N_s$: "
    "computed as in R1 with $M$ = 2, the formula value would give <<cf:.2f>>.", cf=B["C31_with_M2_R1p987_Ns_formula"], f7=B["fig7_score_Ns_formula"],
    t7=S.THRESH["fig7"], f5=B["fig5a_score_Ns_formula"], t5=S.THRESH["fig5a"], tp=B["theta1_eq_973K_1atm"], tf=B["theta1_eq_973K_1atm_Ns_formula"], nsf=B["Ns_from_Nb_formula"],
    d=_d973, m=B["ns_margin"])

# %% [markdown]
# ### R2: which step limits, from closed-form limit fluxes (Fig. 11)
#
# Fig. 11 plots five forward-process fluxes "under the hypothetical state where it is rate limiting" (p. 227).
# The five closed forms in `model.limits` are $N_sN_b\beta_d$ for bulk-to-surface exchange, $2\Gamma$ for adsorption
# at 1 atm and perfect sticking, $N_sN_b\nu_d$ for surface-to-bulk exchange at $\theta_1 = 1$ and $X_1 = 0$, $J_S$
# for diffusion with Sieverts equilibrium at both faces (1 um) and $2k_dN_s^2$ for desorption at $\theta_2 = 1$,
# where the pair function is 1. The paper reads "a switch from diffusion-limited to
# desorption-limited permeation at about 525 K for a 1 µm membrane" (p. 227) off these curves. The crossing of the
# desorption and diffusion limits is a closed form in $T$ (`model.t_star`).

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.4))
Tg = np.linspace(373.0, 973.0, 61)
LIM = [M.limits(M.Case(T)) for T in Tg]
f11 = DATA["fig11"]
for key, lab, mk in (("bulk_to_surface", "bulk to surface", "o"), ("adsorption", "adsorption", "D"),
                     ("surface_to_bulk_U", "surface to bulk (reading U)", "s"), ("diffusion_1um", "diffusion, 1 um", "^"),
                     ("desorption", "desorption", "v")):
    line, = ax.semilogy(Tg, [lim[key] for lim in LIM], label=lab)
    d = f11[(f11["series"] == key.replace("_U", "")) & (f11["ncc"] >= S.NCC_MIN)]
    ax.semilogy(d["T_nominal_K"], d["rate_digitised_molH_cm2_s"], mk, mfc="none", color=line.get_color())
ax.semilogy(Tg, [lim["surface_to_bulk_L"] for lim in LIM], ":", color="0.4", label="surface to bulk, reading L at theta = 1")
ax.axvline(B["Tstar_1um_Ed10"], color="0.6", lw=0.8)
ax.set(xlabel="T (K)", ylabel="rate-limited flux (mol H cm$^{-2}$ s$^{-1}$)",
       title="Fig. 11: closed forms (lines) against DIGITISED points (symbols)")
ax.legend(fontsize=7)
plt.show()

say("Over the <<n:d>> digitised Fig. 11 points kept, the closed forms meet the plotted curves to <<sc:.3f>> decade at "
    "most over all five curves (DIGITISED; " + ERR["fig11"] + "), with the surface-to-bulk curve taken under reading U: "
    "that curve alone is met to <<su:.3f>> decade, the other four to <<so:.3f>>. The surface-to-bulk curve "
    "matches the bracket of Eq. (31) set to 1: under reading Z it misses by up to <<z:.3f>> decade, and reading L "
    "at $\\theta_1 = 1$ (bracket $e/K$, $\\beta_0/\\nu_0$ = <<r1:.3f>> at 373 K, limit <<l:.3e>> against <<u:.3e>>) "
    "by up to <<lsc:.3f>>.",
    n=B["fig11_n_points"], sc=B["fig11_score"], su=B["fig11_s2b_U"], so=B["fig11_others"], z=B["fig11_s2b_Z"], r1=B["ratio_theta1_373K"],
    l=B["F11_surface_to_bulk_Ltheta1_373K"], u=B["F11_surface_to_bulk_U_373K"], lsc=B["fig11_s2b_L"])
say("**The diffusion and desorption limits cross at $T^*$ = <<ts:.1f>> K for 1 um**, <<dt:.1f>> K above the printed "
    "\"about " + tv("T_switch_1um") + " K\". Over the <<nc:d>> rounding corners of the seven printed inputs of $T^*$ "
    "($k_0$, $N_s$, $D_0$, $N_b$, 351.6, 1007, $E_{diff}$, each at half a unit of its last printed digit; $E_d$ = 10 "
    "taken as exact) $T^*$ runs from <<lo:.2f>> to <<hi:.2f>> K: " + tv("T_switch_1um") + " K lies inside by "
    "<<m:.2f>> K, close to the corner where the inputs round the favourable way. The margin depends on the CHOSEN $R$: "
    "at the low end of the interval that 1007 needs ($R$ = <<rlo:.5f>>) the window starts at <<lo2:.2f>> K and "
    "525 K is outside by <<m2:.2f>> K, and the window leaves 525 K below $R$ = <<rf:.5f>>. \"About 525 K\" is a reading "
    "off Fig. 11, and the comparison is no sharper than that. For 10 and 100 um the crossing is at <<t10:.1f>> and <<t100:.1f>> K. "
    "All three lie below 533 K, the lower end of the range for which the paper says its diffusion parameters were "
    "determined (260 to 640 °C, p. 216). They also rest on $E_d$ = 10 kcal/mol H, which the paper chose because it agreed better with "
    "permeation data (p. 215); with its first value, 12, the crossing for 1 um is at <<t12:.1f>> K. "
    "In the full model $J/J_S$ = <<jr:.3f>> at $T^*$ (1 um), and $J/J_S$ = 1/2 at $T_{1/2}$ = <<th:.1f>> K, a "
    "companion computed by root finding on the full model. The critical thickness at which the two limits are "
    "equal (p. 227) is <<z5:.3f>> um at 573 K and <<z6:.4f>> um at 673 K.",
    t12=B["Tstar_1um_Ed12"], ts=B["Tstar_1um_Ed10"], dt=B["Tstar_minus_525"], nc=B["n_corners"], lo=B["Tstar_1um_corner_min"],
    hi=B["Tstar_1um_corner_max"], m=B["c3_margin"], rlo=B["c2_R_1007_lo"], lo2=B["Tstar_1um_corner_min_R_low"],
    m2=-B["c3_margin_R_low"], rf=B["R_flip_Tstar_window"], t10=B["Tstar_10um_Ed10"], t100=B["Tstar_100um_Ed10"],
    jr=B["J_over_JS_at_Tstar_1um"], th=B["T_half_1um_Ed10"], z5=B["dzstar_cm_573K"] * 1e4,
    z6=B["dzstar_cm_673K"] * 1e4)
say("Raising $E_d$ from 10 to 12 kcal/mol moves the crossing up by <<a:.1f>>, <<b:.1f>> and <<c:.1f>> K for 1, 10 "
    "and 100 um, inside the CHOSEN band of 70 to 130 K for the paper's \"roughly " + tv("dT_shift") + " K\" (p. 220; "
    "closest edge <<m:.1f>> K away). The full-model half-flux temperature moves by <<ha:.1f>>, <<hb:.1f>> and "
    "<<hc:.1f>> K.",
    a=B["dTstar_1um"], b=B["dTstar_10um"], c=B["dTstar_100um"], m=B["c4_band_margin"], ha=B["dT_half_1um"],
    hb=B["dT_half_10um"], hc=B["dT_half_100um"])

# %% [markdown]
# ### R3: the coupled model by two routes
#
# The table printed under "PyMRM implementation" lists route B against route A at five points (573 K and 373 K at
# 1 um, 973 K at 100 um, 473 K and 673 K at 10 um) on grids of 2 to 64 cells and once at 256.

# %%
say("The relative gap on the 2-to-64-cell ladder stays below 1e-9 (here <<g:.1e>>; an IDENTITY: the linear bulk is "
    "exact on any grid), at 256 cells below 1e-8 (here <<g2:.1e>>), and it never exceeds 10 times (here <<r:.2f>>) "
    "the round-off scale $n^2\\epsilon X_1/(X_1 - X_2)$ printed beside each row. At 373 K and 1 um "
    "the gap on 64 and 256 cells changes by under 1e-6 (here <<tc:.1e>>) when the Newton tolerance goes from 1e-12 to "
    "1e-13, consistent with the reported round-off scale. Newton took <<i0:d>> to <<i1:d>> iterations on every grid, 256 cells "
    "included, from the local closures and needed no restart. At the test condition (573 K, 1 um, $P_1$ = 1 atm, "
    "$P_2$ = 0) $J$ = <<j:.6e>> mol H cm$^{-2}$ s$^{-1}$, <<jr:.4f>> of the Sieverts flux, with $\\theta_1$ = "
    "<<t1:.5f>>, $\\theta_2$ = <<t2:.4f>> and local exponent <<n:.4f>>.",
    g=B["route_gap_max"], g2=B["route_gap_256_max"], r=B["route_gap_over_roundoff_max"], i0=B["newton_its_min"],
    i1=B["newton_its_max"], tc=B["route_gap_tol_change"], j=B["test_J"], jr=B["test_J_over_JS"], t1=B["test_theta1"], t2=B["test_theta2"],
    n=B["test_n_local"])

# %% [markdown]
# ### R4: the rebuilt model against the paper's plotted model and its text
#
# Each reading of Eq. (31) is scored on the five coupled-model figures (nominal temperatures, points
# with ncc of 0.4 or more): the largest absolute difference in $\log_{10} J$ (Figs. 5a, 5b), in $J$ as a fraction of
# the frame height 1.5e-4 (Fig. 7) and in coverage (Figs. 9b, 10b). The thresholds were
# chosen when these scores were already known, so they describe the agreement and are not a blind test.

# %%
print(f"{'figure (points)':<18}{'threshold':>10}{'L':>10}{'U':>10}{'Z':>10}")
for f_ in S.FIGS:
    print(f"{f_ + ' (' + str(B[f_ + '_n']) + ')':<18}{S.THRESH[f_]:>10.3f}"
          + "".join(f"{B[f'{f_}_score_{r}']:>10.4f}" for r in M.READINGS))
print(f"{'beta0/nu0 range':<28}" + "".join(f"{B[f'ratio_min_{r}']:>5.2f}-{B[f'ratio_max_{r}']:<4.2f}"
                                           for r in M.READINGS))

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
Tc = np.linspace(373.0, 973.0, 13)
for ax, key, kw, title in ((axs[0], "fig5a", {}, "Fig. 5a: no films"), (axs[1], "fig5b", {"h2": S.H_FILM},
                                                                          "Fig. 5b: h = 5 cm/s on the low side")):
    d = DATA[key]
    for (L_, mk) in ((1e-4, "s"), (1e-3, "^"), (1e-2, "o")):
        line, = ax.semilogy(1.0 / Tc, [M.solve_chain(M.Case(T), L_, 1.0, **kw)["J"] for T in Tc],
                            label=f"{L_ * 1e4:g} um, reading L")
        ax.semilogy(1.0 / Tc, [M.solve_chain(M.Case(T, reading="U"), L_, 1.0, **kw)["J"] for T in Tc], ":",
                    color=line.get_color())
        dd = d[(d["thickness_um"] == L_ * 1e4) & (d["ncc"] >= S.NCC_MIN)]
        ax.semilogy(1.0 / dd["T_nominal_K"], dd["J_digitised_molH_cm2_s"], mk, mfc="none", color=line.get_color())
    ax.set(xlabel="1/T (1/K)", ylabel="J (mol H cm$^{-2}$ s$^{-1}$)", title=title)
axs[0].legend(fontsize=7, title="dotted: reading U", title_fontsize=7)
fig.suptitle("Rebuilt model (lines) against the paper's DIGITISED model points (symbols)", fontsize=9)
plt.tight_layout()
plt.show()

_pass = B["readings_passing"]
say("**Of the three readings tested, only reading <<p>>, which is what the paper says it used (p. 217), reproduces the "
    "plotted fluxes (Figs. 5a, 5b and 7) within the chosen thresholds;** it is CHOSEN for the coupled model. "
    "Its margins to the thresholds are <<m5a:.4f>> (Fig. 5a), <<m5b:.4f>> (Fig. 5b) and <<m7:.4f>> (Fig. 7). Readings U and "
    "Z miss these three by <<fac:.1f>> times the thresholds or more. At the digitised instead of the nominal "
    "temperatures reading L scores <<t5a:.4f>> and <<t5b:.4f>> on Figs. 5a and 5b, and U and Z miss by <<ft:.1f>> times or "
    "more. With the p. 215 formula value of $N_s$ they miss by <<fn:.1f>> times or more, but then reading L misses "
    "Fig. 7 (R1). The upstream coverage (Fig. 9b) does not separate the readings (scores <<a:.4f>>, <<b:.4f>>, "
    "<<c:.4f>> for L, U, Z).",
    p=_pass, fac=B["rejected_min_factor"], m5a=B["fig5a_margin"], m5b=B["fig5b_margin"], m7=B["fig7_margin"],
    t5a=B["fig5a_score_Tdig"], t5b=B["fig5b_score_Tdig"], fn=B["rejected_min_factor_Ns_formula"],
    ft=B["rejected_min_factor_Tdig"], a=B["fig9b_score_L"], b=B["fig9b_score_U"], c=B["fig9b_score_Z"])
say("**The downstream coverage (Fig. 10b) is reproduced for <<nw:d>> of <<n:d>> symbols.** These lie within <<rest:.4f>> of "
    "reading L. The other <<nm:d>>, all at $P_1$ = 1 atm, stand free on their curves and miss it by <<d1:.3f>> (10 um, 473 K), "
    "<<d2:.3f>>, <<d3:.3f>> and <<d4:.3f>> (100 um; 420, 450 and 473 K), where the chosen threshold is <<th:g>>. The page "
    "takes $P_2$ = 0 exactly. The paper searched the flux until $P_2$ was within 8e-6 atm of its target (p. 218); a $P_2$ of "
    "<<pa:.1e>> to <<pb:.1e>> atm would give these four coverages and change the flux by <<dj:.2f>> % at most. That "
    "this is the reason is a possibility, not established.",
    nw=B["fig10b_n_within"], n=B["fig10b_n"], nm=B["fig10b_n_miss"], rest=B["fig10b_rest_max"], d1=B["fig10b_dev_10um_473"],
    d2=B["fig10b_dev_100um_420"], d3=B["fig10b_dev_100um_450"], d4=B["fig10b_dev_100um_473"], th=S.THRESH["fig10b"],
    pa=B["fig10b_P2_min"], pb=B["fig10b_P2_max"], dj=100.0 * B["fig10b_P2_dJ"])
say("The paper's \"ratio ranged from about " + tv("ratio_lo") + " to " + tv("ratio_hi") + "\" (p. 217) is <<rl:.3f>> to "
    "<<rh:.3f>> under L over every solve of these figures (within the CHOSEN 10 % band at both ends), <<ul:.3f>> to "
    "<<uh:.3f>> under U and <<zl:.3f>> to <<zh:.3f>> under Z. Of the three readings tested, U matches the retained points "
    "of Fig. 11's surface-to-bulk curve within the digitisation error (R2).",
    rl=B["ratio_min"], rh=B["ratio_max"], ul=B["ratio_min_U"], uh=B["ratio_max_U"], zl=B["ratio_min_Z"],
    zh=B["ratio_max_Z"])
say("Text statements of p. 224 on the model (373 to 973 K by 25 K): at $P_1$ = 1 atm the largest $X_1$ is <<x:.5f>> "
    "(1 um over the scan, 10 and 100 um at 373 K; the largest at the cold end), under the printed \"below " + tv("X1_max_1atm") + "\"; at "
    "$P_1$ = 10 atm, $P_2$ = 4.67544 atm the smallest $\\theta_1$ is <<t:.5f>> (10 um over the scan, 1 and 100 um at 973 K; the smallest at the hot end), above the printed "
    + tv("theta1_min_10atm") + ". The text's \"$X_1$ approaches 0.1 at low temperature (400 K)\" is loose rather "
    "than a mismatch: the model gives <<x4:.4f>> at 400 K and <<x3:.4f>> at 373 K (10 um).",
    x=B["X1_max_all"], t=B["theta1_10atm_min"], x4=B["X1_400K_10atm_P2_4p67544_10um"],
    x3=B["X1_373K_10atm_P2_4p67544_10um"])

# %% [markdown]
# ### R5: the apparent pressure exponent
#
# The paper states: "At temperatures where the permeation is desorption limited the pressure exponent approaches
# zero, while values between 0 and 0.5 are obtained at intermediate temperatures" and "external mass transfer leads
# to exponents larger than 0.5, and the effects are especially strong on the low partial pressure side" (p. 220).
# Fig. 7 (p. 222; 673 K, 10 um, $P_2$ = 0) prints three power-law fits whose fitting procedure is unspecified; the paper does not state how they were
# fitted. The page compares the local derivative at 1 atm, least squares on $J$ at the plotted
# pressures, and a straight line in log-log at the same pressures.

# %%
print(f"{'case':<6}{'printed':>9}{'local, 1 atm':>16}{'least squares J':>18}{'log-log':>12}")
for s_, key in (("none", "n_none"), ("h1", "n_h1"), ("h2", "n_h2")):
    print(f"{s_:<6}{tv(key):>9}" + "".join(f"{B[f'F7_n_{r}_{s_}']:>9.4f} ({B[f'F7_dn_{r}_{s_}']:+.4f})"
                                            for r in ("local_1atm", "nls", "loglog")))
print("(in brackets: computed minus printed)")

# %%
say("None of the three methods shown reproduces all three printed exponents. Under each method the exponent with "
    "no film is below 0.5, the high-side film is above 0.5 and the low-side film is higher still "
    "(closest margin <<m:.4f>>). At 1 atm the three fluxes are <<j0:.4e>>, <<j1:.4e>> and <<j2:.4e>> mol H "
    "cm$^{-2}$ s$^{-1}$ (readings U and Z would give <<ju:.3e>> and <<jz:.3e>> without films).",
    m=B["c11_order_margin"], j0=B["F7_J_1atm_none"], j1=B["F7_J_1atm_h1"], j2=B["F7_J_1atm_h2"],
    ju=B["F7_J_1atm_none_reading_U"], jz=B["F7_J_1atm_none_reading_Z"])
say("**Desorption control at high coverage drives the exponent toward 0**: at 1 um and 1 atm the local exponent is <<a:.5f>> at "
    "473 K (desorption limited), <<b:.4f>> at $T^*$ = <<ts:.1f>> K and <<c:.4f>> at 973 K. **A gas film pushes it "
    "above 0.5** (Fig. 7, above). **At very low upstream pressure it approaches 1.** The paper states the "
    "limit: adsorption-limited permeation is linear in the upstream pressure (p. 228), and adsorption \"could become rate "
    "limiting under conditions of very low upstream partial pressure\" (p. 227). The values are the rebuilt model's: at 673 K and 1 um the local exponent is "
    "<<e6:.4f>> at $P_1$ = 1e-6 atm and <<e8:.4f>> at 1e-8 atm, closer to 1 at the lower pressure. At 1e-8 atm "
    "$J$ is <<jo:.2f>> of the bare-surface adsorption rate $2 \\Gamma$ evaluated at $P_1$ with unit sticking, $\\theta_1$ is <<t1:.2f>> of its gas-equilibrium value and "
    "$\\theta_2$ is <<t2:.2f>> of $\\theta_1$. The paper's figures show no case at these pressures (Fig. 7 plots $P_1$ from 0 to 3 atm, its other figures use 1 or 10 atm).",
    a=B["n_local_1um_473K"], b=B["n_local_1um_Tstar"], ts=B["Tstar_1um_Ed10"], c=B["n_local_1um_973K"],
    e6=B["n_local_1um_673K_P1_1e-06"], e8=B["n_local_1um_673K_P1_1e-08"], jo=B["lowP_J_over_ads"],
    t1=B["lowP_theta1_over_eq"], t2=B["lowP_theta2_over_theta1"])
say("**Langmuir against quasi-chemical surface kinetics.** The paper writes that values \"except surface coverage were "
    "typically identical for at least the first three significant figures\" (p. 226). Over 373 to 973 K by 100 K at "
    "1 atm the largest relative flux change is <<a:.2e>> (1 um), <<b:.2e>> (10 um) and <<c:.2e>> (100 um). This "
    "is reported for the page's scan only; \"typically\" is not given a verdict.",
    a=B["Langmuir_max_rel_dJ_1um"], b=B["Langmuir_max_rel_dJ_10um"], c=B["Langmuir_max_rel_dJ_100um"])

# %% [markdown]
# ## Validation
#
# - The independent check table (numpy and scipy, not this page's code) agrees row by row before any claim.
# - Route B (pymrm) against route A (the paper's chain) at five points on seven grids: an IDENTITY for this linear
#   bulk, shown with its round-off scale, not a test of accuracy.
# - The closed-form limits against Fig. 11 and the T* window against the printed rounding.
# - The break table below: a named defect injected through the configuration moves each non-structural claim, and
#   each row reruns its selected studies. A row that applies a defect to one route only says so in its label.

# %%
SPEC = [  # (claim name, result key, kind, options)
    ("gamma_j0", "Gamma_j0_per_s_Eq21", "value", dict(rtol=1e-6)),
    ("beta0_eq22", "beta0_from_Eq22", "value", dict(rtol=1e-6)),
    ("c1_gamma_j0_halfunits", "c1_gj0_halfunits", "bound", dict(max=1.0, basis="chosen", note="half a unit of 2.3e13")),
    ("c1_beta0_halfunits", "c1_beta0_halfunits", "bound", dict(max=1.0, basis="chosen", note="half a unit of 6.8e13")),
    ("EA_Ed10", "EA_kcal_Ed10", "exact", dict(structural=True, note="Ed + EB - 2.0 on printed numbers (Eq. 15)")),
    ("c2_gap", "c2_gap", "bound", dict(min=0.0, basis="identity", note="R intervals of Eq. 30's two numbers disjoint")),
    ("c2_R_1007_lo", "c2_R_1007_lo", "value", dict(rtol=1e-9)),
    ("c2_R_1007_hi", "c2_R_1007_hi", "value", dict(rtol=1e-9)),
    ("c2_R_3516_lo", "c2_R_3516_lo", "value", dict(rtol=1e-9)),
    ("c2_R_3516_hi", "c2_R_3516_hi", "value", dict(rtol=1e-9)),
    ("c31_recomputed", "C31_recomputed_Eq23_Eq30", "value", dict(rtol=1e-6)),
    ("c31_M2", "C31_with_M2_R1p987", "value", dict(rtol=1e-6)),
    ("c31_M2_Ns_formula", "C31_with_M2_R1p987_Ns_formula", "value", dict(rtol=1e-6)),
    ("gamma_373", "Gamma_1atm_373K_molH2", "value", dict(rtol=1e-6)),
    ("gamma_673", "Gamma_1atm_673K_molH2", "value", dict(rtol=1e-6)),
    ("gamma_973", "Gamma_1atm_973K_molH2", "value", dict(rtol=1e-6)),
    ("gamma_673_no2pi", "Gamma_673K_no2pi", "value", dict(rtol=1e-6)),
    ("h1_eq35", "h1_Eq35_cm_s", "value", dict(rtol=1e-6)),
    ("h2_eq35", "h2_Eq35_cm_s", "value", dict(rtol=1e-6)),
    ("h_support_molH2", "h_support_molH2_cm_s", "value", dict(rtol=1e-6)),
    ("h_support_molH", "h_support_molH_cm_s", "value", dict(rtol=1e-6)),
    ("theta1_eq_973_Ns_printed", "theta1_eq_973K_1atm", "value", dict(rtol=1e-6)),
    ("theta1_eq_973_Ns_formula", "theta1_eq_973K_1atm_Ns_formula", "value", dict(rtol=1e-6)),
    ("Ns_formula", "Ns_from_Nb_formula", "exact", dict(structural=True, note="Nb^(2/3)/N_A^(1/3), printed inputs")),
    ("ns_margin", "ns_margin", "bound", dict(min=1e-3, basis="chosen", note="printed Ns closer to Fig. 9b at 973 K by 2 px or more")),
    ("tstar_1um", "Tstar_1um_Ed10", "value", dict(rtol=1e-6)),
    ("tstar_10um", "Tstar_10um_Ed10", "value", dict(rtol=1e-6)),
    ("tstar_100um", "Tstar_100um_Ed10", "value", dict(rtol=1e-6)),
    ("tstar_1um_Ed12", "Tstar_1um_Ed12", "value", dict(rtol=1e-6)),
    ("tstar_minus_525", "Tstar_minus_525", "value", dict(rtol=1e-6)),
    ("tstar_corner_min", "Tstar_1um_corner_min", "value", dict(rtol=1e-6)),
    ("tstar_corner_max", "Tstar_1um_corner_max", "value", dict(rtol=1e-6)),
    ("c3_margin", "c3_margin", "bound", dict(min=0.0, basis="chosen", note="525 K inside the corner window of T*")),
    ("tstar_corner_min_R_low", "Tstar_1um_corner_min_R_low", "value", dict(rtol=1e-6)),
    ("c3_margin_R_low", "c3_margin_R_low", "value", dict(rtol=1e-6)),
    ("R_flip_Tstar_window", "R_flip_Tstar_window", "value", dict(rtol=1e-6)),
    ("n_corners", "n_corners", "exact", dict(structural=True, note="2^7 corners, a count of the construction")),
    ("dtstar_1um", "dTstar_1um", "value", dict(rtol=1e-6)),
    ("dtstar_10um", "dTstar_10um", "value", dict(rtol=1e-6)),
    ("dtstar_100um", "dTstar_100um", "value", dict(rtol=1e-6)),
    ("c4_band_margin", "c4_band_margin", "bound", dict(min=0.0, basis="chosen", note="dT* in [70, 130] K at 1, 10, 100 um")),
    ("t_half_1um", "T_half_1um_Ed10", "value", dict(rtol=1e-6)),
    ("dt_half_1um", "dT_half_1um", "value", dict(rtol=1e-6)),
    ("dt_half_10um", "dT_half_10um", "value", dict(rtol=1e-6)),
    ("dt_half_100um", "dT_half_100um", "value", dict(rtol=1e-6)),
    ("j_over_js_at_tstar", "J_over_JS_at_Tstar_1um", "value", dict(rtol=1e-6)),
    ("dzstar_573", "dzstar_cm_573K", "value", dict(rtol=1e-6)),
    ("dzstar_673", "dzstar_cm_673K", "value", dict(rtol=1e-6)),
    ("fig11_score", "fig11_score", "bound", dict(max=0.035, basis="chosen", note="2 px reading band, decades")),
    ("fig11_s2b_U", "fig11_s2b_U", "value", dict(rtol=1e-6)),
    ("fig11_s2b_Z", "fig11_s2b_Z", "value", dict(rtol=1e-6)),
    ("fig11_s2b_L", "fig11_s2b_L", "value", dict(rtol=1e-6)),
    ("fig11_n_points", "fig11_n_points", "exact", dict(structural=True, note="points of the file with ncc >= 0.4")),
    ("ratio_theta1_373", "ratio_theta1_373K", "value", dict(rtol=1e-6)),
    ("s2b_limit_L_373", "F11_surface_to_bulk_Ltheta1_373K", "value", dict(rtol=1e-6)),
    ("s2b_limit_U_373", "F11_surface_to_bulk_U_373K", "value", dict(rtol=1e-6)),
    ("route_gap_max", "route_gap_max", "bound", dict(max=1e-9, basis="identity", note="linear bulk: FV exact; n = 2..64")),
    ("route_gap_256", "route_gap_256_max", "bound", dict(max=1e-8, basis="theory", note="round-off grows as n^2")),
    ("route_gap_over_roundoff", "route_gap_over_roundoff_max", "bound", dict(max=10.0, basis="theory", note="gap / (n^2 eps X1/(X1-X2))")),
    ("newton_restarts", "newton_restarts", "exact", dict(structural=True, note="a count; asserted 0 at baseline")),
    ("newton_its_max", "newton_its_max", "bound", dict(max=30, basis="chosen", structural=True, note="a count of iterations")),
    ("newton_its_min", "newton_its_min", "exact", dict(structural=True, note="a count of iterations")),
    ("test_J", "test_J", "value", dict(rtol=1e-6)),
    ("test_J_over_JS", "test_J_over_JS", "value", dict(rtol=1e-6)),
    ("test_theta1", "test_theta1", "value", dict(rtol=1e-6)),
    ("test_theta2", "test_theta2", "value", dict(rtol=1e-6)),
    ("test_n_local", "test_n_local", "value", dict(rtol=1e-6)),
    ("readings_passing", "readings_passing", "exact", {}),
    ("rejected_min_factor", "rejected_min_factor", "value", dict(rtol=1e-6)),
    ("rejected_min_factor_Ns_formula", "rejected_min_factor_Ns_formula", "value", dict(rtol=1e-6)),
    ("rejected_min_factor_Tdig", "rejected_min_factor_Tdig", "value", dict(rtol=1e-6)),
    ("fig7_score_Ns_formula", "fig7_score_Ns_formula", "value", dict(rtol=1e-6)),
    ("fig5a_score_Ns_formula", "fig5a_score_Ns_formula", "value", dict(rtol=1e-6)),
    ("fig5a_score_Tdig", "fig5a_score_Tdig", "value", dict(rtol=1e-6)),
    ("fig5b_score_Tdig", "fig5b_score_Tdig", "value", dict(rtol=1e-6)),
    ("fig10b_n_within", "fig10b_n_within", "exact", {}),
    ("fig10b_n_miss", "fig10b_n_miss", "exact", {}),
    ("fig10b_rest_max", "fig10b_rest_max", "value", dict(rtol=1e-6)),
    ("fig10b_dev_10um_473", "fig10b_dev_10um_473", "value", dict(rtol=1e-6)),
    ("fig10b_dev_100um_420", "fig10b_dev_100um_420", "value", dict(rtol=1e-6)),
    ("fig10b_dev_100um_450", "fig10b_dev_100um_450", "value", dict(rtol=1e-6)),
    ("fig10b_dev_100um_473", "fig10b_dev_100um_473", "value", dict(rtol=1e-6)),
    ("fig10b_P2_min", "fig10b_P2_min", "value", dict(rtol=1e-5)),
    ("fig10b_P2_max", "fig10b_P2_max", "value", dict(rtol=1e-5)),
    ("fig10b_P2_dJ", "fig10b_P2_dJ", "value", dict(rtol=1e-5)),
    ("ratio_min", "ratio_min", "value", dict(rtol=1e-6)),
    ("ratio_max", "ratio_max", "value", dict(rtol=1e-6)),
    ("ratio_lo_band", "ratio_lo_band", "bound", dict(max=0.1, basis="chosen", note="10 % band on 'about 2'")),
    ("ratio_hi_band", "ratio_hi_band", "bound", dict(max=0.1, basis="chosen", note="10 % band on '7.5'")),
    ("X1_max", "X1_max_all", "bound", dict(max=0.03, basis="chosen", note="the printed 'below 0.03'")),
    ("theta1_10atm_min", "theta1_10atm_min", "bound", dict(min=0.90, basis="chosen", note="the printed 'above 0.90'")),
    ("X1_400_10atm", "X1_400K_10atm_P2_4p67544_10um", "value", dict(rtol=1e-6)),
    ("X1_373_10atm", "X1_373K_10atm_P2_4p67544_10um", "value", dict(rtol=1e-6)),
    ("c11_order_margin", "c11_order_margin", "bound", dict(min=0.0, basis="chosen", note="n_none < 0.5 < n_h1 < n_h2, all rules")),
    ("n_473", "n_local_1um_473K", "bound", dict(max=0.01, basis="chosen", note="desorption limited: toward 0")),
    ("c10_tstar_margin", "c10_Tstar_margin", "bound", dict(min=0.0, basis="chosen", note="0 < n(T*) < 0.5")),
    ("n_tstar", "n_local_1um_Tstar", "value", dict(rtol=1e-6)),
    ("n_973", "n_local_1um_973K", "value", dict(rtol=1e-6)),
    ("n_673_P1e-8", "n_local_1um_673K_P1_1e-08", "bound", dict(min=0.9, basis="chosen", note="toward 1, the limit stated on p. 228")),
    ("n_673_P1e-6", "n_local_1um_673K_P1_1e-06", "value", dict(rtol=1e-6)),
    ("lowP_J_over_ads", "lowP_J_over_ads", "value", dict(rtol=1e-6)),
    ("lowP_theta1_over_eq", "lowP_theta1_over_eq", "value", dict(rtol=1e-6)),
    ("lowP_theta2_over_theta1", "lowP_theta2_over_theta1", "value", dict(rtol=1e-6)),
    ("F7_J_none_U", "F7_J_1atm_none_reading_U", "value", dict(rtol=1e-6)),
    ("F7_J_none_Z", "F7_J_1atm_none_reading_Z", "value", dict(rtol=1e-6)),
]
for f_ in S.FIGS:
    if f_ != "fig10b":      # Fig. 10b has four symbols beyond its threshold: stated one by one above
        SPEC.append((f"{f_}_score", f"{f_}_score", "bound", dict(max=S.THRESH[f_], basis="chosen", note="C8 threshold")))
    SPEC.append((f"{f_}_n", f"{f_}_n", "exact", dict(structural=True, note="points of the file with ncc >= 0.4")))
    for r in ("U", "Z"):
        SPEC.append((f"{f_}_score_{r}", f"{f_}_score_{r}", "value", dict(rtol=1e-6)))
for f_ in S.FLUX_FIGS:
    SPEC.append((f"{f_}_margin", f"{f_}_margin", "value", dict(rtol=1e-6)))
for r in ("U", "Z"):
    SPEC += [(f"ratio_min_{r}", f"ratio_min_{r}", "value", dict(rtol=1e-6)),
             (f"ratio_max_{r}", f"ratio_max_{r}", "value", dict(rtol=1e-6))]
for s_ in ("none", "h1", "h2"):
    SPEC.append((f"F7_J_{s_}", f"F7_J_1atm_{s_}", "value", dict(rtol=1e-6)))
    for r in ("local_1atm", "nls", "loglog"):
        SPEC.append((f"F7_n_{r}_{s_}", f"F7_n_{r}_{s_}", "value", dict(rtol=1e-6)))
        SPEC.append((f"F7_dn_{r}_{s_}", f"F7_dn_{r}_{s_}", "value", dict(rtol=1e-4)))
for _, tag in S.THICK:
    SPEC.append((f"langmuir_{tag}", f"Langmuir_max_rel_dJ_{tag}", "value", dict(rtol=1e-6)))
SPEC.append(("n_check_rows", None, "exact", dict(structural=True, note="rows of data/check_values.csv met")))


def register(name, key, kind, opt):
    x = len(_dev) if key is None else B[key]
    if kind == "value":
        claims.value(name, float(x), **opt)
    elif kind == "bound":
        claims.bound(name, float(x), **opt)
    else:
        claims.exact(name, x if isinstance(x, str) else (int(x) if float(x).is_integer() else float(x)), **opt)


for spec in SPEC:
    register(*spec)


def P(**kw):
    return replace(S.C0, p=replace(S.C0.p, **kw))


ALL_R = ("figures",)
ROWS = [  # (label, configuration, studies rerun)
    ("alpha = 1/6 in Eq. (20)", replace(S.C0, alpha_den=6.0), ("constants",)),
    ("1007 read as 1006 in the R interval of Eq. (30)", replace(S.C0, KsT_interval=1006.0), ("constants", "regime")),
    ("351.6 read as 351.5 in the R interval of Eq. (30)", replace(S.C0, Ks0_interval=351.5), ("constants",)),
    ("Eq. (3) without the 2 pi (reading L only on the figures)", P(two_pi=False),
     ("constants", "figures", "testpoint")),
    ("Ns from the p. 215 formula (reading L only on the figures)", P(Ns=B["Ns_from_Nb_formula"]),
     ("constants", "regime", "figures")),
    ("D0 of Table 1 one per cent high in the T* window", P(D0=1.01 * S.C0.p.D0), ("regime",)),
    ("Gamma times 1e6 (a pressure-unit slip)", P(gamma_factor=1e6), ("constants", "exponents")),
    ("Eq. (35) example with J counted in mol H2", replace(S.C0, eq35_J_per_H2=True), ("constants",)),
    ("Ed = 12 for 10 kcal/mol", P(Ed=12000.0), ("regime", "thalf", "testpoint")),
    ("second Ed of the map 11 for 12 kcal/mol", replace(S.C0, ed_alt=11000.0), ("regime", "thalf", "testpoint")),
    ("Fig. 11 surface-to-bulk curve under reading Z", replace(S.C0, fig11_reading="Z"), ("regime",)),
    ("Eq. (31) without its T^-0.25, every reading", P(c31_texp=0.0), ("regime", "figures", "testpoint", "text")),
    ("reading U for the coupled model", replace(S.C0, reading="U"), ("figures", "testpoint", "text")),
    ("route B only: wall gradient over a full cell", replace(S.C0, fv_wall=0.5), ("routes",)),
    ("route B only: reading Z", replace(S.C0, fv_reading="Z"), ("routes",)),
    ("P1 = 5 for 10 atm in the high-pressure case", replace(S.C0, p1_hi=5.0), ("text",)),
    ("Ed = 8 kcal/mol in the exponent study", P(Ed=8000.0), ("exponents",)),
    ("low-side film h = 5 cm/s in the exponent map", replace(S.C0, exp_film_h2=5.0), ("exponents",)),
    ("Fig. 7 films on the swapped sides", replace(S.C0, films_swapped=True), ("exponents",)),
    ("Langmuir route only: S0 = 0.01", replace(S.C0, lang_S0=0.01), ("langmuir",)),
]
ONLY_L = {"Eq. (3) without the 2 pi (reading L only on the figures)",
          "Ns from the p. 215 formula (reading L only on the figures)"}
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    if row in ONLY_L or row == "reading U for the coupled model":
        cfg = replace(cfg, readings=(cfg.reading,))
    Rb = S.run(cfg, DATA, only)
    for name, key, kind, opt in SPEC:
        if key is None or opt.get("structural") or key not in Rb:
            continue
        x_ = Rb[key]
        if not isinstance(x_, str) and not np.isfinite(x_):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<64} {'claims failed':>13}")
for r_, _, _ in ROWS:
    print(f"{r_[:64]:<64} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural claims (no row can move them): counts of the data files, of the corner set and of the check "
      "table, the Newton counts of C7 (a precondition, asserted), EA and the Ns formula value (arithmetic on printed "
      "numbers)")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper is wrong beyond the misprints listed in the README. Anything
# about real palladium or about the literature data of the paper's Fig. 4. Which fit produced the Fig. 7
# exponents. That pymrm improves on the paper's accuracy. That reading L is the only possible reading: it is the only
# one of the three tested that reproduces the plotted fluxes, and it misses four symbols of Fig. 10b.

# %% [markdown]
# ## What pymrm adds
#
# One monolithic Newton system for both nonlinear surface closures, their coverages and the bulk, started from
# local closures with no outer flux search (`construct_grad` with `shapes_d` wall unknowns, `construct_div` with
# `nu = 0`, `newton`). Because $D$ is constant here the bulk is linear, the finite-volume grid is exact and the grid
# adds nothing: route B equals route A to round-off, an identity. The comparisons with the paper's coupled-model points and limit curves are decided by route A
# (the paper's sequential chain) and the closed forms. What the pymrm formulation carries, and this page does not
# use, is the same system with a concentration-dependent $D$, where the bulk is no longer linear, or a non-planar
# geometry, where the profile is no longer a straight line.

# %% [markdown]
# ## Reuse
#
# - Units: cm, s, mol, atm, K and cal/mol; thickness in cm, films in cm/s, fluxes in mol H cm$^{-2}$ s$^{-1}$.
# - `model.Params` holds the rate-law parameters; `model.Case(T, params, reading)` sets one temperature. Change the
#   parameters for another estimate of the rate constants. `Ed`, `EB`, `Ediff` and `D0` can be changed alone. After a
#   change of `k0`, `Ns`, `S0`, `M` or `Ks0` also recompute `C31`, and after a change of `KsT` recompute `dEA`, with the
#   two formulas in the docstring of `Params`; otherwise a thick membrane no longer gives the Sieverts flux.
# - `solve_chain(case, L, P1, P2, h1, h2)` is the paper's sequential solution with films, for $P_1 > P_2$ (it raises an
#   error otherwise); `limits(case, L)` gives the Fig. 11 closed forms at 1 atm (1 um unless `L` is given) and
#   `t_star(L, params)` the diffusion-desorption crossing.
# - `MembraneFV(case, L, n)` is the monolithic pymrm system without gas films. For a concentration-dependent diffusivity
#   replace the constant face flux by a face coefficient times the gradient, differentiate it in `residual`, and use the
#   same flux in `solve`, which computes `J` from `self.Jf`.
# - Related: `H1.1` (Sieverts permeation with a lumped surface step), `H1.3`, `H1.6`, `H1.7` (solution-diffusion).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
