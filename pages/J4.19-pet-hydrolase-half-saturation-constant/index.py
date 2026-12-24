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
# title: "Arnling Bååth et al. (2022): what the half-saturation constant of a PET hydrolase counts"
# description: "Two enzymes that break down PET plastic, with the enzyme bound to the solid kept in the balance: at the published conditions and without surfactant the half-saturation constant of the cutinase TfC counts mostly binding sites, and the authors' surfactant law fits their digitised rates better when the bound enzyme is subtracted."
# categories: [sec:J, struct:S10, tier:T3, data:tier4]
# date: 2026-12-23
# ---
#
# # Arnling Bååth et al. (2022): what the half-saturation constant of a PET hydrolase counts
#
# **Catalog ID:** `J4.19` · **Structures:** `S10` · **Tier:** T3
#
# **When more and more enzyme is added to a fixed amount of solid (an inverse Michaelis-Menten experiment), the dose that
# gives half of the highest rate, the half-saturation constant, is the sum of two parts: the enzyme that fills half of the
# binding sites, and the enzyme that must stay free in the water to keep them half filled. Only the second part, the binding
# constant, measures how tightly the enzyme binds, so the dose tells the affinity only when the sites are few compared with
# that constant. For the enzyme TfC on PET powder without surfactant they are not: the sites that Arnling Bååth et al.
# measured by adsorption, with infinitely tight binding, already give 89 nM, where they print 77 ± 15 nM. Once the enzyme on
# the solid is subtracted from the dose, the rates still agree with their conclusion that a surfactant weakens the binding
# of TfC, but the binding constant at 20 µM of surfactant comes out at 14 to 39 nM (same series of experiments, one fitted
# number of sites for all surfactant levels), where their half-saturation constant is 138 ± 27 nM. For their second enzyme,
# LCC, the same calculation fails: the sites from the fit of its isotherm, with infinitely tight binding, would already give
# 431 nM, where they print 86 ± 25 nM, and the cause is not established.**
#
# The paper itself calls the constant "not a true binding constant". At 40 and 60 µM of surfactant their law is the closer one.
#
# When the rate equation holds is treated in earlier work: the paper refers for the "validity, and limitations"
# of the approach to two papers that share authors with it (its refs 51 and 52). A tanh curve, which has no enzyme balance in it,
# fits almost as well, and the 22 nM of the authors' own adsorption measurement is higher than the rates allow in this law.
# Their volcano plot (rate against this constant) is not tested here. The law used here for TfC makes
# the binding constant proportional to the surfactant, so it cannot change the order of the points; the value of about 140 nM that the paper gives for the
# optimum contains, for TfC, half of its sites, 75 nM.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J4.19-pet-hydrolase-half-saturation-constant"  # equals the page directory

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
# Imports. pymrm (in model.py): newton with NumJac for the two balances per dose,
# checks.check_jacobian and checks.find_roots. numpy and scipy: the closed form and the fits.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers ``<<name:format>>`` are written by code, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# An enzyme that attacks a solid works on the surface. Its kinetics can be measured in two ways: raise the amount of solid at a
# fixed, low dose of enzyme (the conventional Michaelis-Menten experiment), or raise the enzyme dose on a fixed amount of solid until
# the surface is full. The second is the *inverse* Michaelis-Menten experiment. Arnling Bååth, Jensen, Borch, Westh and Kari (2022) do both, for two
# enzymes that hydrolyse poly(ethylene terephthalate) (PET), the cutinase TfC and the leaf-branch compost cutinase LCC, and add the
# surfactant CTAB (cetyltrimethylammonium bromide) in steps. The maximal rate first rises and then falls with CTAB.
# They plot it against the half-saturation constant of the inverse experiment, which they use "as a descriptor of
# binding strength", and read the volcano shape as the Sabatier principle: binding of intermediate strength is best.
#
# They also write that the constant is "not a true binding constant" and gives "some ranking of substrate interaction strength", that the rate
# equation holds "Under the condition of enzyme excess", and that other effects of the surfactant "cannot be ruled out by the current experiments". This page takes up the
# second of these: it compares the sites on the solid with the doses, and keeps the bound enzyme in the balance.

# %% [markdown]
# ## The published model
#
# With $E_0$ the total enzyme, $S_0^*$ the PET load in g/L and $\Gamma_{max}$ the density of sites in mol/g (Eqs. 1 to 6 of the paper):
#
# $$\Gamma = \Gamma_{max}\frac{E_{free}}{K_D + E_{free}}\;(1), \qquad S_0 = \Gamma_{max}S_0^*\;(2), \qquad
#   {}^{inv}v = \frac{{}^{inv}V_{max}E_0}{E_0 + {}^{inv}K_M}\;(3), \qquad {}^{inv}V_{max} = k_{cat}\Gamma_{max}S_0^*\;(4),$$
#
# $${}^{conv}v = \frac{{}^{conv}V_{max}S_0^*}{S_0^* + {}^{conv}K_M}\;(5), \qquad {}^{conv}V_{max} = k_{cat}E_0\;(6).$$
#
# **Surfactant.** The supporting information (its Eq. S1) lets the constant rise linearly with the CTAB concentration $c$,
# $K_{M,app} = K_M(1 + c/K)$, as for a competitive inhibitor, and fits all levels together with one maximal rate per level. That is two constants for
# the family of curves: the intercept $K_M$ and a slope.
#
# **The balance kept.** Eq. 3 uses the total dose as if it were free. With $N = \Gamma_{max}S_0^*$ the concentration of sites and
# $b$ that of bound enzyme, the isotherm (1) and the enzyme balance are two algebraic equations per dose,
#
# $$E_{free} + b = E_0, \qquad E_{free}\,(N - b) = K\,b, \qquad v = V_{max}\,b/N,$$
#
# with the closed form $b = 2E_0N/\big(E_0+N+K+\sqrt{(E_0-N)^2+K^2+2K(E_0+N)}\big)$. Eq. 3 is its limit for $N \ll K$. Half of the sites are
# covered at $E_0 = N/2 + K$: half of the sites must be filled, whatever the affinity. The surfactant enters as $K = s\,c$. The law then has two constants, $N$ and
# $s$, as many as the authors' law.
#
# The question when Eq. 3 holds is treated in earlier work. According to its abstract, Andersen, Kari, Borch and Westh (2018, ref. 51 of the paper; three of them are authors
# here) solve a kinetic model for an enzyme on a solid in closed form, "for any admissible values of initial conditions", and it merges with the conventional and
# the reverse Michaelis-Menten equation "when these are valid". Neither that paper nor Kari et al. (2017, ref. 52) was read for this page.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed in the paper: $K_D$ = 22 ± 1.9 nM and $\Gamma_{max}$ = 15 ± 0.025 nmol/g for TfC, 260 ± 54 nM and 40 ± 4.1 nmol/g for LCC (adsorption on 50 g/L
# PET, 50 °C, no CTAB); ${}^{inv}K_M$ = 77 ± 15 nM for TfC without CTAB and 86 ± 25 nM for LCC without CTAB (Table S1A). The inverse series has 10 g/L of PET, the conventional series 0.1 µM
# enzyme. The text gives doses of 0 to 1 µM of enzyme and 0 to 20 g/L of PET; Fig. 2 shows 0.031 to 0.75 µM and 2 to 15 g/L,
# and the page uses the figure; the case "with a 1 uM dose" below covers the difference in the enzyme dose. The site densities
# 0.6 nmol/g lower and 0.9 nmol/g higher in the same table are CHOSEN.
#
# Assumed by this page, not printed: the site density measured at 50 g/L also holds at 10 g/L (same powder, buffer and temperature, but other
# shaking and contact time); the rate follows the covered sites; one kind of site; all enzyme is active; binding is at steady state.
#
# CHOSEN by this page: unweighted squares, each curve with its own maximal rate; markers of Fig. 2 that are at least half visible; a floor of
# $10^{-6}$ µM for $K$ where the law gives zero; all thresholds of the claims. **The thresholds were set with the values already known from the planning runs**, so a passed claim
# records a result; it is not a blind test.

# %% [markdown]
# ## The data
#
# The paper was read in the text of the journal version and its supporting information; the figures were read on the bioRxiv preprint. All
# rates are DIGITISED from Fig. 2, the maximal rates from Fig. 3 and the isotherm from Fig. 5. The reading script contains no model; its
# colour masks were corrected after a first look at the fits. The fitted constants of the paper are copied from its Table S1.
#
# Not used: Fig. 4 (stability and a soluble substrate), Fig. S3 (control), Fig. S4 (activity against CTAB), Figs. S1 and S2
# (constants of the single fits and their correlation), Fig. 6 (maximal rates against the constants of Table S1A), and the
# conventional constants and, apart from LCC without CTAB, the LCC constants of Table S1.

# %%
RATES = load_data("baath2022-fig2-rates.csv", page=PAGE)
VMAX = load_data("baath2022-fig3-vmax.csv", page=PAGE)
ISO = load_data("baath2022-fig5-isotherm.csv", page=PAGE)
S1 = load_data("baath2022-table-s1-tfc.csv", page=PAGE)
for name in ("baath2022-fig2-rates", "baath2022-fig3-vmax", "baath2022-fig5-isotherm", "baath2022-table-s1-tfc"):
    print(cite_data(load_meta(name + ".csv", page=PAGE)))
S1A, S1B = (S1[S1.fit == k].set_index("CTAB_uM") for k in ("global", "local"))
n_used = sum(len(x) for _, x, _ in M.curves(RATES))
n_read = sum(len(x) for _, x, _ in M.curves(RATES, share=0.25))
print(f"\nTfC, inverse series: {n_used} rates at least half visible, {n_read} at least a quarter visible, "
      f"of {len(M.LEVELS)} x {len(M.DOSES)} = {len(M.LEVELS) * len(M.DOSES)}")

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds the closed form, the fits and one function per result. pymrm solves the two balances of every dose with `newton`,
# in unknowns divided by the site concentration; `NumJac` with shape `(doses, 2)` couples the two unknowns of a dose. The fits use the closed
# form, and the Newton solution checks it. Before the first result, the closed form, the returned constants and the fits of part B meet a table of check values
# computed by other code.

# %%
C0 = M.Config()
A = M.constant_study(C0)
FIT = M.printed_fit_study(RATES, VMAX, C0)
B = M.law_study(RATES, C0)
R = M.rival_study(RATES, C0)
Z = M.buffer_study(RATES, ISO, C0)
BOTH = M.both_study(RATES, C0)
L = M.lcc_study(RATES, C0)
CONF = M.conflict_study(RATES, C0)
NOISE = M.noise_study(RATES, C0)
E = M.load_study(C0)
LIM = M.limit_study(C0)
NEW = M.newton_study(RATES, B["fits"]["site, K = s c"], C0)


def check_quantities():
    """Every row of data/check_values.csv from the page's functions."""
    q = {}
    d8 = np.append(M.DOSES, 1.0)
    for e in ("TfC", "LCC"):
        g, k = M.PRINTED[e]
        n = g * 0.01
        q |= {f"sites_uM_{e}": n, f"half_saturation_uM_{e}": M.dose_for_coverage(0.5, n, k),
              f"KH_titration_uM_{e}": M.returned_constant(g, 0.0), f"KH_printed_Kd_uM_{e}": M.returned_constant(g, k),
              f"KH_titration_with_1uM_dose_{e}": M.returned_constant(g, 0.0, doses=d8),
              f"bound_fraction_lowest_dose_{e}": M.bound(M.DOSES[0], n, k) / M.DOSES[0]}
    km, err = M.PRINTED["KM"]
    q |= {"KH_titration_relative_weights_TfC": M.returned_constant(15.0, 0.0, relative=True),
          "KH_break_gamma_25": M.returned_constant(25.0, 0.0),
          "KH_titration_minus_printed_in_errors_TfC": (M.returned_constant(15.0, 0.0) - km) / err,
          "KH_printed_Kd_minus_printed_in_errors_TfC": (M.returned_constant(15.0, 0.022) - km) / err}
    v = VMAX[(VMAX.enzyme == "TfC") & (VMAX.analysis == "inv")].set_index("CTAB_uM").Vmax_specific
    for tag, f in (("all", FIT["fit"]), ("share05", B["fits"]["authors"])):
        q |= {f"global_K0_uM_TfC_{tag}": f.p[0], f"global_K0_se_uM_TfC_{tag}": f.se[0],
              f"global_Ki_uM_TfC_{tag}": f.p[0] / f.p[1], f"global_n_TfC_{tag}": f.n,
              f"global_max_V_dev_TfC_{tag}": max(abs(a / v[c] - 1) for a, c in zip(f.amplitude, M.LEVELS))}
    q |= {"rising_sse_one_KM_TfC": R["fits"]["rising"]["one constant"].sse, "rising_points_TfC": R["fits"]["rising"]["authors"].n}
    for load in (10, 200):
        s = M.load_study(replace(C0, load=float(load)))
        q |= {f"E90_sites_uM_at_{load}": s["dose90"], f"E90_ratio_to_hyperbola_at_{load}": s["c9_ratio"]}
    table = replace(C0, floor=1e-12)  # the floor used by the check table
    for tag, key in (("0to20", M.RISING), ("all", M.LEVELS)):
        for name, law in (("authors_law", "authors"), ("site_law_K_linear", "site, K = s c"),
                                 ("site_law_one_K", "site, one K"), ("tanh", "tanh"),
                                 ("site_law_N_linear", "site, K = 0, sites rise")):
            f = M.fit(law, M.curves(RATES, levels=key), table)
            q |= {f"sse_{name}_{tag}": f.sse, f"par1_nM_{name}_{tag}": 1e3 * f.p[0], f"par2_{name}_{tag}": 1e3 * f.p[1]}
    return q


assert_check_values(check_quantities(), page=PAGE);

# %% [markdown]
# The rows for the closed form and for the doses are independent of this page's code. The rows of the fits are minima
# of the same sums of squares on the same digitised rates: they guard the transcription and the optimiser, not the physics.

# %% [markdown]
# ## Results
#
# ### A. The sites against the doses, and the constant they imply

# %%
print("TfC, 10 g/L PET. Half-saturation constant (nM) that Eq. 3 returns when fitted, unweighted, to exact rates of the balance\n")
print(f"{'case':<38}{'K = 0':>8}{'errors from 77':>16}{'K = 22 nM':>12}{'errors from 77':>16}")
km_, er_ = M.PRINTED["KM"]
for n_, v_ in A["tight"].items():
    w_ = A["weak"][n_]
    print(f"{n_:<38}{1e3 * v_:8.1f}{abs(v_ - km_) / er_:16.2f}{1e3 * w_:12.1f}{abs(w_ - km_) / er_:16.2f}")
rel0 = M.returned_constant(15.0, 0.0, relative=True)
print(f"\nrelative weights instead, seven doses: {1e3 * rel0:.1f} nM, {abs(rel0 - km_) / er_:.1f} printed errors from 77")
print(f"against the printed fit of this curve alone, {S1B.KM_nM[0]} +- {S1B.KM_err_nM[0]} nM (Table S1B): "
      f"K = 0 {A['local_tight']:.2f} errors, K = 22 nM {A['local_weak']:.2f} errors")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
x_ = np.linspace(0, 0.8, 400)
c_, xd, yd = M.curves(RATES, levels=(0,))[0]
for k_, lab, st in ((C0.floor, "balance, K = 0", "C0-"), (0.022, "balance, K = 22 nM (isotherm)", "C1--")):
    s_, v_ = M._residual(M.bound(xd, 0.15, k_) / 0.15, yd, False)
    ax[0].plot(1e3 * x_, v_ * M.bound(x_, 0.15, k_) / 0.15, st, label=lab)
ax[0].plot(1e3 * x_, S1A.Vmax_nmol_g_s[0] * x_ / (0.077 + x_), "C3:", label="Eq. 3 with Table S1A")
ax[0].plot(1e3 * xd, yd, "ko", label="TfC, no CTAB (DIGITISED)")
ax[0].axvline(150, color="grey", lw=1)
ax[0].text(155, 0.08, "sites, 150 nM", color="grey")
ax[0].set(xlabel="total enzyme (nM)", ylabel="rate (nmol/(g s))", title="Doses on both sides of the site concentration")
ax[0].legend(fontsize=8)
g_ = np.linspace(4, 25, 60)
for k_, st in ((0.0, "C0-"), (0.022, "C1--")):
    ax[1].plot(g_, [1e3 * M.returned_constant(v, k_) for v in g_], st, label=f"K = {1e3 * k_:.0f} nM")
ax[1].axhspan(62, 92, color="C3", alpha=0.15, label="printed, 77 ± 15 nM (all levels)")
ax[1].axhspan(47, 83, facecolor="none", edgecolor="grey", hatch="//", alpha=0.4, label="printed, 65 ± 18 nM (this curve)")
ax[1].axvline(15, color="grey", lw=1)
ax[1].set(xlabel="site density (nmol/g)", ylabel="constant returned by Eq. 3 (nM)", title="The constant follows the site density")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say(r"""With the printed 15 nmol/g the solid offers <<sites_nM:.0f>> nM of sites, in the middle of the doses. At the lowest dose
<<low:.0%>> of the enzyme is bound, even with the $K_D$ of 22 nM. Half coverage takes <<h0:.0f>> nM of bound enzyme at any affinity. A fit of Eq. 3 to perfectly tight binding
returns **<<tight_nM:.1f>> nM**, <<e0:.2f>> printed errors from 77 nM and <<local_tight:.2f>> from the 65 nM of the same curve fitted alone. The $K_D$ of the isotherm
gives <<weak_nM:.1f>> nM, <<c2_errors:.2f>> and <<local_weak:.2f>> errors away. So a constant of this size is what the number of sites alone predicts, and
it does not separate a small binding constant from zero. With one input changed at a time, the largest distance between tight binding and 77 nM is <<c1_max_errors:.2f>> errors.
The first comparison is not quite like for like: 77 nM is the intercept of a fit to all eight CTAB levels.
The returned constant is not exactly $N/2+K$, here <<half_sites_nM:.0f>> nM, because Eq. 3 is fitted to seven doses of a curve of another shape.
The verdict flips at a site density of <<flip_density:.1f>> nmol/g, where tight binding returns 77 nM plus two printed errors: <<flip_above:.0%>> above the
printed density, which was measured at 50 g/L and is assumed here at 10 g/L.""",
    low=A["bound_share_low"], h0=A["sites_nM"] / 2, e0=A["away"]["seven doses, 10 g/L, printed density"], **{k: v for k, v in A.items() if np.isscalar(v)})

# %% [markdown]
# Relative weights would break this agreement. They are not used, because the next table shows that an unweighted fit returns the printed constants and
# a relative one does not. The supporting information names the global fit; no regression weights were found in it.

# %%
FREL = M.printed_fit_study(RATES, VMAX, replace(C0, relative=True))
print("Eq. S1 fitted to the digitised TfC rates (all readable markers) against Table S1A\n")
print(f"{'CTAB uM':>8}{'KM printed':>14}{'KM refit':>10}{'Vmax printed':>14}{'Vmax refit':>12}{'relative weights: KM':>23}{'Vmax':>7}")
f_, g_ = FIT["fit"], FREL["fit"]
for i_, c_ in enumerate(M.LEVELS):
    print(f"{c_:8d}{S1A.KM_nM[c_]:8.0f} +-{S1A.KM_err_nM[c_]:3.0f}{1e3 * (f_.p[0] + f_.p[1] * c_):10.1f}{S1A.Vmax_nmol_g_s[c_]:14.1f}"
          f"{f_.amplitude[i_]:12.2f}{1e3 * (g_.p[0] + g_.p[1] * c_):23.1f}{g_.amplitude[i_]:7.2f}")
print(f"\nlargest gap to the maximal rates of Fig. 3: unweighted {FIT['c3_vmax_gap']:.1%}, relative weights {FREL['c3_vmax_gap']:.1%}; "
      f"standard error of the refitted intercept {1e3 * f_.se[0]:.0f} nM (printed 15)")

# %% [markdown]
# ### B. The surfactant law with the bound enzyme subtracted
#
# Each law gets one maximal rate per CTAB level, as in the paper. "Two constants" counts what is shared by all levels.

# %%
NAMES = [("authors", "authors: KM = K0 + s c", 2), ("site, K = s c", "balance: one N, K = s c", 2),
         ("site, one K", "balance: one N, one K", 2), ("site, K = 0, sites rise", "balance: K = 0, N rises with c", 2),
         ("tanh", "tanh(E/k), k rises with c", 2), ("1 - exp", "1 - exp(-E/k), k rises with c", 2),
         ("site, K = 0", "balance: one N, K = 0", 1), ("one constant", "Eq. 3, one KM", 1)]
print("TfC inverse rates (DIGITISED), sum of squares in (nmol/(g s))^2; constants in nM and nM per uM CTAB\n")
print(f"{'law':<32}{'constants':>10}{'0-20 uM':>10}{'fitted':>18}{'all levels':>12}{'fitted':>18}")
for k_, n_, m_ in NAMES:
    u_, w_ = R["fits"]["rising"][k_], R["fits"]["all"][k_]
    t_ = [", ".join(f"{1e3 * v:.2f}" for v in q.p) for q in (u_, w_)]
    print(f"{n_:<32}{m_:10d}{u_.sse:10.3f}{t_[0]:>18}{w_.sse:12.3f}{t_[1]:>18}")
print(f"rates: {R['fits']['rising']['authors'].n} (0-20 uM), {R['fits']['all']['authors'].n} (all levels)")

# %%
own, aut = B["fits"]["site, K = s c"], B["fits"]["authors"]
fig, ax = plt.subplots(2, 4, figsize=(12.5, 5.6), sharex=True)
for a_, (c_, xd, yd), va, vs in zip(ax.flat, M.curves(RATES), aut.amplitude, own.amplitude):
    a_.plot(1e3 * x_, va * x_ / (aut.p[0] + aut.p[1] * c_ + x_), "C3--", label="authors' law")
    a_.plot(1e3 * x_, vs * M.bound(x_, own.p[0], max(own.p[1] * c_, C0.floor)) / own.p[0], "C0-", label="bound enzyme subtracted")
    a_.plot(1e3 * xd, yd, "ko", ms=4, label="Fig. 2B (DIGITISED)")
    a_.set_title(f"{c_} µM CTAB", fontsize=9)
    a_.set_ylim(0, None)
ax[0, 0].legend(fontsize=7)
fig.supxlabel("total enzyme (nM)", fontsize=10)
fig.supylabel("rate (nmol/(g s))", fontsize=10)
fig.suptitle("TfC: two constants for all levels in both laws, one maximal rate per level", fontsize=11)
fig.tight_layout()
plt.show()

# %%
say(r"""Over all eight levels the balance leaves **<<share_left:.0%>> of the squared error** of the authors' law (ratio <<c4_ratio:.2f>>), with the same number of
constants. It returns $N$ = <<n_nM:.0f>> nM or **<<density:.1f>> nmol/g** (95 % interval <<density_lo:.1f>> to <<density_hi:.1f>>), <<c5_gap:.1%>> from the
printed 15 nmol/g, which the fit did not use, and $K$ = <<slope:.2f>> nM per µM CTAB (<<slope_lo:.1f>> to <<slope_hi:.1f>>): <<K20_nM:.0f>> nM at 20 µM and <<K60_nM:.0f>> nM at 60 µM.

**The surfactant does weaken the binding in this law, as the authors conclude.** One binding constant for all levels leaves <<c6_ratio:.2f>> times the squared error, and no effect
of CTAB is rejected (F = <<F_no_effect:.0f>>, limit <<crit:.1f>>). The binding constant without surfactant stays below <<K0_upper_nM:.1f>> nM (95 %, for $K = K_0 + s\,c$). Over the data rules of the next table $K$ is <<K20_lo:.0f>> to <<K20_hi:.0f>> nM at 20 µM
and <<K60_lo:.0f>> to <<K60_hi:.0f>> nM at 60 µM, where this law fits worst; the fit to both series in part C gives <<K20_both_nM:.0f>> and <<K60_both_nM:.0f>> nM.

**What the rates do not decide.** A tanh curve without any enzyme balance leaves only <<tanh_ratio_all:.2f>> times the squared error of the balance. On 0 to 20 µM CTAB, binding that stays infinitely
tight on a number of sites that grows with the surfactant does nearly as well as weaker binding (<<more_sites_rising:.2f>> times); the levels of 40 and 60 µM separate the two
(<<more_sites_all:.2f>> times), where, the supporting information says, the two parameters of a fit to one level are strongly correlated because the rates are
far from saturation. So the shape agrees with a balance of bound enzyme; it does not prove one.""",
    n_nM=1e3 * own.p[0], **{k: v for k, v in (B | R | BOTH).items() if np.isscalar(v)})

# %%
print("The comparison under other rules for the data (two constants each)\n")
print(f"{'rule':<34}{'authors/balance':>16}{'nmol/g':>9}{'K at 20 uM':>12}{'K at 60 uM (nM)':>17}")
for n_ in B["rule_ratio"]:
    s_ = B["rule_slope"][n_]
    print(f"{n_:<34}{B['rule_ratio'][n_]:16.2f}{B['rule_density'][n_]:9.1f}{20 * s_:12.1f}{60 * s_:17.1f}"
          + ("  (extrapolated)" if n_ in ("0 to 20 uM CTAB", "without 60 uM CTAB") else ""))


def rms_share(law, shape):
    f = B["fits"][law]
    return [np.sqrt(np.mean((v * shape(f.p, c, x) - y) ** 2)) / y.max() for v, (c, x, y) in zip(f.amplitude, M.curves(RATES))]


ra = rms_share("authors", lambda p, c, x: x / (p[0] + p[1] * c + x))
rs = rms_share("site, K = s c", lambda p, c, x: M.bound(x, p[0], max(p[1] * c, C0.floor)) / p[0])
print("\nroot mean square miss per level, share of the largest rate of the level")
print("CTAB uM       " + "".join(f"{c:8d}" for c in M.LEVELS))
print("authors' law  " + "".join(f"{v:8.1%}" for v in ra))
print("balance       " + "".join(f"{v:8.1%}" for v in rs))
worse = [c for c, a, b in zip(M.LEVELS, ra, rs) if b > a]
print(f"levels where the authors' law is closer: {worse}")
print(f"\nrate per enzyme molecule at 125 nM over that at 31 nM (both markers at least half visible): "
      + ", ".join(f"{v:.2f} at {c} uM" for c, v in Z["per_enzyme"].items()))
print("the authors' law (Table S1A) gives  " + ", ".join(
    f"{(S1A.KM_nM[c] + 31.25) / (S1A.KM_nM[c] + 125):.2f} at {c} uM" for c in Z["per_enzyme"]))

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.3))
c_ = np.array(M.LEVELS)
ax.errorbar(c_, S1A.KM_nM, yerr=S1A.KM_err_nM, fmt="C3s", capsize=3, label="half-saturation constant, Table S1A")
cc = np.linspace(0, 60, 50)
ax.fill_between(cc, B["slope_lo"] * cc, B["slope_hi"] * cc, color="C0", alpha=0.2)
ax.plot(cc, B["slope"] * cc, "C0-", label="binding constant K, bound enzyme subtracted (95 %)")
ax.plot(cc, 500 * own.p[0] + B["slope"] * cc, "C0:", label="half of the sites + K: dose at half coverage")
ax.plot(0, 22, "k^", label="$K_D$ of the isotherm")
ax.set(xlabel="CTAB (µM)", ylabel="constant (nM)", title="TfC: the same trend on two scales")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say(r"""When the authors' law is fitted to the exact rates of the balance, it returns <<echo_K0:.0f>> nM and a slope of <<echo_slope:.1f>> nM per µM, against
<<r0:.0f>> ± <<r0e:.0f>> nM and <<r1:.1f>> ± <<r1e:.1f>> from the digitised rates. The balance thus reproduces the size of their constant; its rise with CTAB comes out smaller, by about one standard error.
The two returned constants lie well inside the joint 95 % region of the digitised fit (F = <<jf:.2f>>, limit <<jl:.2f>>); at 60 µM they give <<k60:.0f>> nM
against the printed 258 ± 51 nM.""",
    echo_K0=B["echo_K0"], echo_slope=B["echo_slope"], jf=B["joint_F"], jl=B["joint_limit"], k60=B["echo_K60"], r0=1e3 * FIT["fit"].p[0], r0e=1e3 * FIT["fit"].se[0],
    r1=1e3 * FIT["fit"].p[1], r1e=1e3 * FIT["fit"].se[1])

# %% [markdown]
# ### C. The same constants at another load

# %%
one, two = BOTH["one"], BOTH["two"]
low_ = {s: 15 * s for s in (2, 4, 6)}
say(r"""**The conventional series.** The balance describes both series of TfC with one set of three constants (site density, $K_0$ and slope); Eqs. 3 and 5 are
fitted by the authors with four. With every curve scaled by its largest rate, the balance leaves <<c7_ratio:.2f>> times the squared error of the four;
with markers at least a quarter visible it is <<c7_25:.2f>> and at least three quarters <<c7_75:.2f>>. The paper also prints ${}^{inv}K_M = {}^{conv}K_M\Gamma_{max}$,
which would leave three constants; against that form the balance leaves <<c7_three:.2f>> times. The two descriptions are about equally good. The balance
gives <<density_both:.1f>> nmol/g. On the conventional curves alone it is the worse one, <<conv_ratio:.2f>> times. Each curve keeps its own maximal rate,
so this tests shapes, not the level of the rates. The conventional series is itself not in excess of solid at low load: 2, 4 and 6 g/L offer
<<a:.0f>>, <<b:.0f>> and <<c:.0f>> nM of sites for 100 nM of enzyme.""", a=low_[2], b=low_[4], c=low_[6],
    **{k: BOTH[k] for k in ("c7_ratio", "c7_25", "c7_75", "c7_three", "density_both", "conv_ratio")})

print("Enzyme for 90 % coverage of the TfC sites (uM)\n")
print(f"{'PET g/L':>8}{'balance, K = 0':>16}{'balance, K = 22 nM':>20}{'9 x 77 nM':>11}{'ratios':>14}")
for s_ in (10.0, 50.0, 200.0):
    e_ = M.load_study(replace(C0, load=s_))
    print(f"{s_:8.0f}{e_['dose90_tight']:16.3f}{e_['dose90']:20.3f}{e_['nine']:11.3f}{e_['c9_ratio_tight']:8.2f}{e_['c9_ratio']:6.2f}")
say(r"""**Coverage at a high load.** Eq. 3 with a constant taken at 10 g/L gives 90 % coverage at nine times that constant, at any load. The balance needs 0.9 $N$ + 9 $K$, which grows with the load.
At 200 g/L that is <<t:.1f>> to <<d:.1f>> µM, <<rt:.1f>> to <<rd:.1f>> times the nine-fold constant. The authors limit Eq. 3 to enzyme excess and do not
make this extrapolation; it is a warning for users of the constant.""", t=E["dose90_tight"], d=E["dose90"], rt=E["c9_ratio_tight"], rd=E["c9_ratio"])

# %% [markdown]
# ### Limits

# %%
print("LCC, inverse rates: 0.75 over 0.375 uM")
print("  coverage from the printed isotherm (40 nmol/g, 260 nM): " + f"{L['c8_isotherm_rise']:.2f}")
print("  measured (DIGITISED): " + ", ".join(f"{v:.2f} at {c} uM CTAB" for c, v in L["rise"].items()))
print("  miss of the printed isotherm, own maximal rate: " + ", ".join(f"{v:.0%}" for v in L["miss"].values()))
say(r"""**LCC.** The calculation of part A fails for LCC. Its 40 nmol/g amounts to <<sites:.0f>> nM of sites, for which tight binding returns <<tight:.1f>> nM;
the paper prints 86 ± 25 nM (Table S1A), <<errs:.1f>> printed errors lower and less than half of the site concentration, which this balance cannot give at any
affinity with these doses. With the density free, the balance leaves less squared error than the authors' law (<<ratio:.1f>> times less, on the rates at
0 to 10 µM CTAB), but at <<dens:.1f>> nmol/g (<<dens16:.1f>> on 1 to 6 µM). In this balance the LCC rates count fewer sites than the adsorption does;
cause not established. With the printed $K_D$ of 260 nM the isotherm also predicts a rate that rises <<iso:.2f>> times between 0.375 and 0.75 µM of enzyme,
while the measured ones at 1 to 6 µM CTAB fall, to at most <<meas:.2f>> of their value.

**The isotherm's own $K_D$.** A refit of Fig. 5 without the two TfC points of negative free enzyme gives <<g:.2f>> ± <<ge:.2f>> nmol/g and <<k:.1f>> ± <<ke:.1f>> nM, the printed
values (the printed ± 0.025 nmol/g is smaller than the refit's error). The rates do not agree with that 22 nM: with 15 nmol/g, the curve without CTAB misses by <<mi:.1%>> of its maximum at 22 nM, by <<mt:.1%>> at $K = 0$,
and by <<mh:.1%>> with the best Eq. 3. In the law of part B, 22 nM without surfactant gives F = <<Fi:.0f>>. The curve without CTAB on its own is less strict: with sites and maximal rate both free it allows up to <<ka:.0f>> nM (95 %);
it has <<nb>> readable markers and none at 125 nM, close to the site concentration. Most of the conflict comes from the curves at 1 to 10 µM CTAB:
without them the same law gives F = <<Fw:.1f>> (limit <<Fwl:.1f>>). In an unweighted fit with a free binding constant at every level those curves give at most
<<fk:.1f>> nM, and 22 nM without surfactant gives F = <<Ff:.1f>> (limit <<Ffl:.1f>>); why they do is not established.

**The data.** The rates are read from a figure, the paper's replicates are not used as weights, and the authors' law is the closer one at <<w>> µM CTAB.
Tried once: random errors of <<sd:.2f>> nmol/(g s) on every rate (40 draws) move the ratio of the squared errors from <<r_lo:.1f>> to <<r_hi:.1f>>, the density
from <<d_lo:.1f>> to <<d_hi:.1f>> nmol/g and $K$ at 20 µM from <<k_lo:.0f>> to <<k_hi:.0f>> nM.
Why the maximal rate rises and then falls with CTAB is outside this page.""", iso=L["c8_isotherm_rise"], meas=L["c8_measured_rise"], g=Z["iso_density"], ge=Z["iso_density_se"],
    k=Z["iso_K_nM"], ke=Z["iso_K_se"], mi=Z["miss_isotherm"], mt=Z["miss_tight"], mh=Z["miss_hyperbola"], Fi=B["F_isotherm"], ka=Z["K_alone_nM"], nb=Z["n_buffer"], w=" and ".join(map(str, worse)),
    sites=L["lcc_sites_nM"], tight=L["lcc_tight_nM"], errs=L["lcc_errors"], ratio=L["lcc_ratio"], dens=L["lcc_density"], dens16=L["lcc_density16"],
    Fw=CONF["F_without_low"], Fwl=CONF["F_without_low_limit"], fk=CONF["free_K_low_max"], Ff=CONF["F_free"], Ffl=CONF["F_free_limit"], sd=C0.noise,
    r_lo=NOISE["noise_ratio_lo"], r_hi=NOISE["noise_ratio_hi"], d_lo=NOISE["noise_density_lo"], d_hi=NOISE["noise_density_hi"],
    k_lo=NOISE["noise_K20_lo"], k_hi=NOISE["noise_K20_hi"])

# %% [markdown]
# ## Validation
#
# - **Check table:** all rows met above, before the first result.
# - **Newton against the closed form**, for the printed constants and for every rate of the fitted law.
# - **Jacobian** of the two balances against central differences.
# - **Identities**, true by construction and with their round-off printed: half coverage at $N/2 + K$, and 90 % coverage at $0.9N + 9K$.
# - **The floor** of $10^{-6}$ µM for $K$ without surfactant, against $10^{-12}$ µM.

# %%
print(f"newton against the closed form, {NEW['solves']} doses: largest gap below 1e-9 of the sites (here {NEW['newton_gap']:.1e})")
print(f"Jacobian: relative mismatch below 1e-6 (here {NEW['jac_error']:.1e})")
print(f"identities, half and 90 % coverage: gaps below 1e-12 (here {A['half_gap']:.1e}, {E['cover_gap']:.1e})")
print(f"floor on K: relative change of the sum of squares below 1e-5 (here {B['floor_effect']:.1e})")
print("\nWhere the fitted constant exceeds the binding constant by 20 % (doses spaced as in the inverse series)")
print(f"{'highest dose / K':>17}{'sites / K':>11}{'fitted constant / sites':>25}{'highest dose / sites':>22}")
for t_, n_ in LIM["sites_over_K"].items():
    print(f"{t_:17.0f}{n_:11.3f}{LIM['constant_over_sites'][t_]:25.2f}{LIM['dose_over_sites'][t_]:22.1f}")
print(f"TfC here: 77 nM / 150 nM = {77 / A['sites_nM']:.2f}")

# %% [markdown]
# ### Claims and break table
#
# Every threshold below was set with the planning values known. Each row of the break table injects one defect and runs the same function again.

# %%
VAL = {k: v for d in (A, FIT, B, R, Z, BOTH, L, E, LIM, NEW, CONF, NOISE) for k, v in d.items() if np.isscalar(v)}
CH = "threshold set with the planning value known"
BOUNDS = {"c1_max_errors": dict(max=2), "c2_errors": dict(min=2), "c3_K0_errors": dict(max=1), "c3_vmax_gap": dict(max=0.08),
          "c4_ratio": dict(min=2), "c4_min_ratio": dict(min=2), "c5_gap": dict(max=0.2), "c6_ratio": dict(min=1.5),
          "c7_ratio": dict(max=1), "c8_isotherm_rise": dict(min=1.3), "c8_measured_rise": dict(max=1),
          "c9_ratio": dict(min=2), "c9_ratio_tight": dict(min=2)}
for n_, kw in BOUNDS.items():
    claims.bound(n_, VAL[n_], basis="chosen", note=CH + ("; base rule only" if n_ == "c7_ratio" else ""), **kw)
for n_, top, basis in (("newton_gap", 1e-9, "tolerance"), ("jac_error", 1e-6, "tolerance"), ("floor_effect", 1e-5, "tolerance"),
                       ("half_gap", 1e-12, "identity"), ("cover_gap", 1e-12, "identity")):
    claims.bound(n_, VAL[n_], max=top, basis=basis)
VALUES = ["sites_nM", "tight_nM", "weak_nM", "local_tight", "local_weak", "bound_share_low", "c3_K0_nM", "share_left", "density", "density_lo", "density_hi",
          "slope", "slope_lo", "slope_hi", "K20_nM", "K60_nM", "K20_lo", "K20_hi", "K60_lo", "K60_hi", "K0_upper_nM", "F_no_effect", "F_isotherm",
          "echo_K0", "echo_slope", "tanh_ratio_all", "rising_ratio", "more_sites_rising", "more_sites_all", "miss_isotherm", "miss_tight", "miss_hyperbola", "K_alone_nM",
          "iso_density", "iso_K_nM", "per_enzyme_20", "per_enzyme_60", "density_both", "conv_ratio", "miss_min", "miss_max", "dose90", "dose90_tight",
          "limit_need", "limit_dose_lo", "limit_dose_hi", "flip_density", "flip_above", "half_sites_nM",
          "lcc_sites_nM", "lcc_tight_nM", "lcc_errors", "lcc_density", "lcc_density16", "lcc_ratio", "K20_both_nM", "K60_both_nM",
          "K20_both_25", "K20_both_75", "c7_25", "c7_75", "c7_three", "share_left_scaled", "echo_K60", "joint_F", "F_free",
          "free_K_low_max", "F_without_low", "noise_ratio_lo", "noise_ratio_hi", "noise_density_lo", "noise_density_hi",
          "noise_K20_lo", "noise_K20_hi"]
for n_ in VALUES:
    claims.value(n_, VAL[n_], rtol=1e-3)

rows = [
    ("site density 25 nmol/g", dict(gamma=25.0), "A Z"),
    ("dissociation constant of the isotherm set to 0", dict(kd=0.0), "A Z B- CONF"),
    ("fits with relative weights", dict(relative=True), "A FIT Z CONF"),
    ("bound enzyme not subtracted", dict(subtract=False), "A B- R E LIM L CONF NOISE"),
    ("doses of the inverse series halved", dict(dose_factor=0.5), "B Z CONF"),
    ("CTAB labels in reverse order", dict(reverse=True), "B-"),
    ("conventional series with 0.2 uM enzyme", dict(conv_dose=0.2), "BOTH"),
    ("LCC predicted with the TfC isotherm", dict(lcc="TfC"), "L"),
    ("LCC rise read from 0.125 to 0.75 uM", dict(lcc_pair=(0.125, 0.75)), "L"),
    ("PET load 10 instead of 200 g/L", dict(load=10.0), "E"),
    ("binding constant 1 % high in the Newton route only", dict(newton_k=1.01), "NEW"),
    ("Jacobian 1 % off", dict(jac_factor=1.01), "NEW"),
    ("floor on K of 1 nM", dict(floor=1e-3), "B-"),
    ("isotherm refit with the points of negative free enzyme", dict(negative_free=True), "Z"),
    ("rate per enzyme compared at 0.25 instead of 0.125 uM", dict(enzyme_pair=(0.03125, 0.25)), "Z"),
]
claims.define_rows([r[0] for r in rows])
FUN = {"A": lambda q: M.constant_study(q), "FIT": lambda q: M.printed_fit_study(RATES, VMAX, q), "B": lambda q: M.law_study(RATES, q),
       "B-": lambda q: M.law_study(RATES, q, edges=False), "R": lambda q: M.rival_study(RATES, q), "Z": lambda q: M.buffer_study(RATES, ISO, q),
       "BOTH": lambda q: M.both_study(RATES, q), "L": lambda q: M.lcc_study(RATES, q), "E": M.load_study, "LIM": M.limit_study,
       "NEW": lambda q: M.newton_study(RATES, own, q),
       "CONF": lambda q: M.conflict_study(RATES, q), "NOISE": lambda q: M.noise_study(RATES, q)}
caught = {}
print(f"{'injected defect':<56}{'fails':>6}  examples (claim: value with the defect)")
for label, change, parts in rows:
    q_ = replace(C0, **change)
    got = {k: v for p_ in parts.split() for k, v in FUN[p_](q_).items() if np.isscalar(v) and k in claims.metrics}
    hit = [k for k, v in got.items() if claims.breaks(label, k, v)]
    for k in hit:
        caught.setdefault(k, []).append(label)
    first = sorted(hit, key=lambda k: k not in BOUNDS)[:3]
    print(f"{label:<56}{len(hit):6d}  " + "; ".join(f"{k}: {got[k]:.3g}" for k in first))
open_ = sorted(set(claims.metrics) - set(caught))
print(f"\n{len(claims.metrics)} claims, not failed by any row: {', '.join(open_) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# the numbers written in the opening
for text, n_ in (("89.", "tight_nM"), ("14.", "K20_lo"), ("39.", "K20_hi"), ("431.", "lcc_tight_nM"), ("75.", "half_sites_nM")):
    claims.says(text, n_)

# %% [markdown]
# ## What pymrm adds
#
# Very little. The finding is algebra and least squares in NumPy and SciPy. pymrm supplies `newton` with `NumJac` for the two balances per dose, which
# agrees with the closed form, and the checks `check_jacobian` and `find_roots`. The Newton route becomes useful when a closed form is missing, for
# example with two kinds of sites or two enzymes that compete for them.
#
# Compared with the paper, the page adds the sites set against the doses, the constant that Eq. 3 returns for tight binding, and the fit of the surfactant law with the bound
# enzyme subtracted. A closed-form model for any initial condition is in Andersen et al. (2018, from its
# abstract), and for the limits of Eq. 3 the paper refers to its refs 51 and 52.

# %% [markdown]
# ## Reuse

# %%
say(r"""- **Before you read a half-saturation constant as an affinity, compare it with the sites on the solid** (density times load). The fitted constant is within 20 % of the
  binding constant when it is at least <<need:.0f>> times the site concentration, for one kind of site, unweighted fits and a highest dose between 1 and 24 times the binding constant. When the doses go further, less is
  enough (table under Validation). The ratio of the highest dose to the sites does not decide it: the 20 % point falls anywhere between <<lo:.0f>> and <<hi:.0f>>.
- **If the constant is smaller than that, keep the bound enzyme in the balance.** `bound(dose, sites, k)` in `model.py` gives it. The law
  `"site, K = s c"` of this page sets the binding constant to zero without surfactant; that suits TfC here and gives wrong sites for an enzyme that binds
  less tightly. For your own curves, given as (surfactant, dose, rate) with doses in µM, pass the law with its own constant, `fit(K0_LAW, curves)`
  (`fit("site, one K", curves)` for one curve). It returns the sites, the binding constant without surfactant and its rise (`p`), with rough standard errors (`se`). Look at these: a few
  per cent of error in the rates leaves the binding constant uncertain, and the sites cannot be found when they are few compared with it. The highest dose must exceed
  the sites, and the starts in `K0_LAW` must be near your values. Compare the constant with what tight binding returns at your own doses,
  `returned_constant(density, 0.0, load, doses)`: when they are close, as for TfC, expect an upper limit of the binding constant, not a value; when the
  constant is far below, as for LCC, this balance with that density does not describe the rates, and the constant does not tell why.
- **Do not carry the constant to another load.** The dose for a coverage $\theta$ is $\theta N + K\theta/(1-\theta)$ (`dose_for_coverage`).
- **Related pages:** `J4.6` (what the Michaelis constant of a dissolved substrate hides), `J1.1` (the Langmuir isotherm), `J4.2` (a rate that falls at high substrate concentration), `B3.1` (a solid
  that is consumed from the outside).""", need=np.ceil(LIM["limit_need"]), lo=LIM["limit_dose_lo"], hi=LIM["limit_dose_hi"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
