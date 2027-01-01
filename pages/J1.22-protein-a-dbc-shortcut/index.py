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
# title: "Perez-Almodovar and Carta (2009): what the protein A capacity shortcut leaves out"
# description: "Fitting the two-parameter shortcut that sizes a protein A capture column to the two-site model of Part I: the slow binding sites account for about three quarters of the capacity deficit the authors report."
# categories: [sec:J, struct:S4, struct:S5, struct:S8, struct:S12, tier:T2, data:tier0]
# date: 2026-12-26
# ---
#
# # What the protein A capacity shortcut leaves out
#
# **Catalog ID:** `J1.22` · **Structures:** `S4`, `S5`, `S8`, `S12` · **Tier:** T2
#
# Perez-Almodovar and Carta size a protein A capture column with a two-parameter correlation for
# the dynamic binding capacity (Part II, Eqs. 9 to 11), and its fit returns an equilibrium
# capacity of 38 mg/cm3 and an effective diffusivity of 5.8e-8 cm2/s, both below the 46 mg/cm3
# and 8.0e-8 cm2/s Part I measures independently. This page rebuilds the column with a resolved
# sphere in every axial cell, fits the same correlation to the capacity curve of Part I's
# two-site particle, and finds that the slow binding sites account for about three quarters of
# that 8 mg/cm3 capacity deficit, quoted as a window over the basis of the authors' own
# EBC-to-q_m conversion. The measurement is made inside the validity window Part II p. 8352
# gives for the shortcut, IgG above about 1 mg/cm3 and residence times below about 5 min, and it
# says nothing outside that window. A simpler account of the same deficit is printed beside it:
# the fast-site capacity Part I measures, 0.83 x 46 = 38.18 mg/cm3, reaches the authors' fitted
# 38 with no solve at all. The page also separates the three terms the shortcut leaves out and
# measures how faithful it is to the closed-form solution it approximates.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.22-protein-a-dbc-shortcut"  # equals the page directory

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
import dataclasses as dc

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm.checks import check_jacobian, find_roots, observed_orders

import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])

# %% [markdown]
# ## Background
#
# Protein A resins capture an antibody from a clarified feed in a single pass. What a designer
# needs is not the equilibrium capacity but the **dynamic** binding capacity (DBC): the antibody
# loaded per cm3 of column when the outlet reaches a chosen fraction of the feed, here 10 %. The
# DBC falls as the column is run faster, because the antibody has less time to reach the inside
# of a 57 um particle.
#
# Part I of Perez-Almodovar and Carta measures the equilibrium and the kinetics of one such resin
# and fits three particle models to them: a shrinking core, ordinary pore diffusion with a local
# Langmuir equilibrium, and a heterogeneous model with two populations of sites, 83 % of the
# capacity on a fast population and 17 % on a slow one. The third is the page's reference row.
# Part II turns the same physics into a design tool: a
# two-parameter correlation (its Eqs. 9 to 11) that gives the DBC from the equilibrium capacity
# and a single dimensionless group, with no film term and no kinetics.
#
# Part II then fits that correlation to its own measurements and reports (p. 8353) that the
# capacity and diffusivity it returns are "both lower than the true values determined in Part I
# of this work". It also states, on p. 8352, why that should happen: the shortcut applies "when
# the time scale of the load step is sufficiently short that adsorption on slow binding sites can
# be neglected", which it places at IgG concentrations above about 1 mg/cm3 and residence times
# below about 5 min. The page's question is how large that effect is.

# %% [markdown]
# ## The published model
#
# Journal page = PDF page + 8338 for Part I, + 8347 for Part II. Units are the paper's: cm, s,
# mg/cm3; `q` is per cm3 of particle, `C` per cm3 of liquid, DBC and EBC per cm3 of column.
#
# | equation | where | in the code |
# |---|---|---|
# | $q^{\ast} = q_m K C/(1+KC)$ | I Eq. 2, p. 8341 | `model.qstar` |
# | $Sh = (1.09/\varepsilon)\,Re^{0.33} Sc^{0.33}$ | I Eq. 4, p. 8342 (as read; see below) | `model.film_coefficient` |
# | $(\varepsilon_p + dq^{\ast}/dC)\,\partial_t C = D_e r^{-2}\partial_r (r^2 \partial_r C)$ | I Eq. 6 with 6a, 6b, p. 8343 | `Column(two_site=False)` |
# | $\varepsilon_p \partial_t C = D_e \nabla^2 C - \partial_t q_1 - \partial_t q_2$, $\partial_t q_i = k_i[(q_{m,i}-q_i)C - q_i/K]$ | I Eqs. 8-10, p. 8343 | `Column(two_site=True)` |
# | $\varepsilon\,\partial_t C + u\,\partial_z C + (1-\varepsilon)(3/r_p) J = 0$ | I p. 8345 | `Column.rhs` |
# | $\Phi,\ \eta,\ \tau_1 = 1-\eta/n$, and the pre-pattern Eqs. 13-15 | I Eqs. 12-15, pp. 8344-8345 | `model.tau1_exact` |
# | $n = 60(1-\varepsilon)D_e/d_p^2 \cdot L/u$, $r = 10 D_e/(k_f d_p)$ | I Eq. 17, with r the ratio of Eqs. 17 and 18, p. 8345; II Eq. 11 | `model.n_pore`, `model.r_ratio` |
# | $DBC = EBC\,(0.36n - 0.061n^2 + 0.0042n^3)$, $n<2.5$; $EBC(1-1.03/n)$, $n>2.5$ | II Eq. 9, p. 8353 | `model.eq9_bracket` |
# | $EBC = \varepsilon C_F + (1-\varepsilon) q_m$ | II Eq. 10, p. 8353 | `model.ebc` |
# | $P = \eta_E DBC/[(DBC/C_F)(L/u_{Load}) + \sum CV\,(L/u_E) + t_{Clean}]$ | II Eq. 7, p. 8352 | `model.productivity` |
#
# **Derived, not printed.** $DBC = \varepsilon C_F + (1-\varepsilon)\,q_F\,\tau_1(X)$ follows from
# Part I Eq. 16; the paper does not print it. Eq. 16 carries $q_F$, the capacity in equilibrium
# with the feed. The page takes $q_F = q_m$ (**CHOSEN**: the closed form assumes a rectangular
# isotherm, and Part I p. 8344 says the Fig. 7 predictions use the true isotherm capacity). The
# other reading, $q^{\ast}(C_F)$, is scored in the break table, where it moves one verdict.
#
# **A reading, not a transcription.** Eq. 4 prints its Schmidt group as
# $(\rho/(\eta D_0))^{0.33}$, which is not dimensionless, so the equation cannot be evaluated as
# printed. The page reads the group inverted, $Sc = \eta/(\rho D_0)$, so that
# $Re\,Sc = d_p u/D_0$ and Eq. 4 becomes the Wilson-Geankoplis packed-bed correlation. The
# evidence is the dimensional impossibility of the printed form and nothing else: the $Sh = 27$
# and $k_f = 1.8\times10^{-3}$ cm/s of Part I p. 8344 come from the correlation of Armenante and
# Kirwan for a stirred vessel, not from Eq. 4, and are no evidence for this reading. How much the
# reading matters is measured below, run by run.
#
# **The onset of the constant pattern.** Eq. 14 at $Y_0 = 1$ gives $n\tau_1 = 5/2 + r$, which with
# Eq. 12 puts the onset at $n = 5/2 + r + \eta(X,r)$. That is an identity of Eqs. 12 and 14. The
# paper prints no onset condition, and Part II's switch at $n = 2.5$ is the branch switch of the
# correlation it cites, not a claim by the authors that 2.5 is where the pattern forms.

# %% [markdown]
# ## Parameters and assumptions
#
# Every value is printed in Part I unless the row says otherwise.
#
# | symbol | value | where |
# |---|---|---|
# | $q_m$ | 46 ± 1 mg/cm3 particle | p. 8341 |
# | $K$ | 72 ± 4 cm3/mg | p. 8341 |
# | $D_e$ | 8.0 ± 0.3 × 10⁻⁸ cm2/s | p. 8342 |
# | $D_0$ | 3.7 × 10⁻⁷ cm2/s | p. 8342 |
# | $d_p$ | 57 ± 6 um (volume average) | p. 8340 |
# | $\varepsilon_p$ | 0.621 ± 0.001, written 0.62 | p. 8341 |
# | $k_1$, $k_2$ | 10 and 2.0 × 10⁻⁴ cm3/(mg s) | p. 8344 and Table 1 |
# | $q_{m2}/q_m$ | 0.17 at every batch concentration | Table 1 |
# | $\varepsilon$ (column) | 0.35 | Part II p. 8353 |
# | column | 0.5 cm i.d., L = 2.0 to 5.7 cm | p. 8340 |
#
# Assumptions, all the paper's: no axial dispersion; $u$ superficial (Part I Nomenclature,
# p. 8347); the same $K$ on both site populations, so that Eqs. 9 and 10 give back the Langmuir
# isotherm at equilibrium; $q_{m1} = 0.83\,q_m$ and $q_{m2} = 0.17\,q_m$ at every condition.
#
# Part I Table 1 fits **batch uptake** at four initial concentrations $C_0$ = 0.2, 0.5, 1.0 and
# 2.0 mg/cm3 (p. 8344), not column runs. Its per-fit capacities and diffusivities drift (34 to 41
# mg/cm3 and 8.7 to 7.0 × 10⁻⁸ cm2/s in the pore diffusion column, 31 to 40 and 8.5 to 6.2 in
# the shrinking core column) with that batch concentration. The page uses the single
# independent pair $q_m$ = 46 and $D_e$ = 8.0 × 10⁻⁸ instead, and reads the drift as the same
# phenomenon seen per batch concentration.
#
# Part I p. 8346 reports the same effect in other laboratories' data, on other commercial
# protein A adsorbents, and states the mechanism in words. Its "these authors" are McCue et al.
# and Hahn et al., not the authors of Part I: "Moreover, similarly to our observations, attempts
# by these authors [McCue et al., Hahn et al.] to predict the breakthrough curve with ordinary
# pore diffusion without kinetic resistance required using binding capacities lower than the
# true equilibrium values and could only match the early rising portion of the experimental
# breakthrough curve".
#
# Six works cited by the two papers are not on disk (Weber and Chakravorti 1974; Teo and Ruthven
# 1986; LeVan and Carta in Perry's; Stone et al. 2009; Armenante and Kirwan 1989; and Carta,
# Ubiera and Pabst 2005, the origin of Eq. 9). Nothing on this page rests on any of them: each is
# cited as the origin of a result the two papers reprint in full.

# %%
BASE = M.Config()                      # C_F 2.1 mg/cm3, L 2.0 cm, L/u 1 min, the Part I set
RUNS = {"7a": M.Config(CF=2.1, L=5.5).at_flow(0.2),     # Fig. 7a: 0.2 cm3/min
        "7b": M.Config(CF=2.1, L=2.0).at_flow(4.0),     # Fig. 7b: 4 cm3/min
        "8a": M.Config(CF=0.2, L=5.7).at_flow(1.0),     # Fig. 8a: 1 cm3/min, C_F 0.2 mg/cm3
        "8b": M.Config(CF=2.1, L=2.0).at_flow(0.2)}     # Fig. 8b: 0.2 cm3/min
NZ, NR = 60, 24
LADDER = (30, 60, 120)
LU7 = np.array([0.1, 0.2, 0.35, 0.6, 1.0, 1.5, 1.96]) * 60.0   # residence times of every Eq. 9 fit
FIG9 = M.Config(CF=2.0, eps=0.39)      # Part II Fig. 9 caption
PAPER_QM, PAPER_DE, PAPER_EBC = 38.0, 5.8e-8, 25.0             # Part II p. 8353, the authors' fit
TRUE_QM, TRUE_DE = 46.0, 8.0e-8                                # Part I, the independent values

# %% [markdown]
# ## The data
#
# **No figure of either paper is digitised for this page, and no point-by-point comparison with a
# published curve is made.** The page compares models with each other and with the paper's own
# closed form, and every quantity it states is computed here. Nothing is read off a drawn curve.
#
# The one dataset is `check_values.csv`: 86 independent values for the page's own functions,
# computed from the printed equations by a second route that contains no pymrm and none of this
# page's code. The page asserts every row before its first result, so a wrong function stops the
# page instead of reaching a claim.
#
# Four of its rows (`poly_worst_deficit_pct`, `poly_worst_deficit_at_n`, `fig9_opt_Lu_min`,
# `fig9_opt_DBC_over_EBC`) carry a relative tolerance of 1e-6: each is the location of an
# extreme, or a value read at one, and a bounded search places such a point to about 1e-8 while
# the objective itself is flat to round-off there. The tolerances the file carries, counted over
# all 86 rows: 50 at 1e-11, three more at 1e-9 or 1e-5, those four at 1e-6, seven at 5e-3, and
# the remaining 22 spread between 2e-3 and 0.32. The nine at 0.05 and above are the three weak
# guards named under the check below, the two rms residuals of the Eq. 9 fits, the three observed
# orders and `De_gap_slow_site_frac`.

# %%
display(Markdown(cite_data(load_meta("check_values.csv", page=PAGE))))

# %% [markdown]
# ## PyMRM implementation
#
# One layout for the whole model, `(n_z, n_r, n_c)` with the fields last: the liquid between the
# particles is `(n_z, 1)`, the particle in every axial cell is `(n_z, n_r, 1)` for pore diffusion
# and `(n_z, n_r, 3)` for the two-site model, whose fields are the pore concentration and the two
# site loadings. Every unknown is scaled, $x = C/C_F$ and $y_i = q_i/q_m$, so that all of them
# are of order one.
#
# * **Axial.** `construct_convflux_upwind` with `v = u` and `construct_div(nu=0)` (Cartesian). The
#   inlet is `{"a": 0, "b": 1, "d": 1}`, i.e. $x = x_{feed}$, with the feed an external unknown
#   through `shapes_d`; the outlet is a zero slope. No axial dispersion, as in the paper.
# * **Particle.** `construct_div(nu=2)` (spheres) and `construct_grad` on faces graded as
#   $r_{face} = r_p s^{1/2}$, which puts the cells where the front is. The surface condition is
#   $D_e\,\partial C/\partial r + k_f C = k_f C_b$ with the **outward** normal $n = +r$, written
#   as `{"a": De/kf, "b": 1, "d": 1}` with the bulk value the external unknown; the centre is a
#   zero slope. The two site fields do not diffuse: their face diffusivity is zero.
# * **Operators are assembled once** in `Column._build_operators`, never inside a time step.
# * **Jacobian.** `NumJac((n_z, n_r, 3))` supplies the two-site source block. That stencil couples
#   the last axis in full, which is exactly right for a source that is pointwise in space and
#   whose last axis is the field index; no `axes_diagonals`, because the Laplacian coupling
#   arrives analytically through `construct_div`. The pore-diffusion particle instead uses the
#   exact derivative of its Langmuir storage, whose curvature is large enough that a fixed
#   perturbation would cost four digits (see `Column.storage_jacobian`).
# * **Time.** Both particle models are explicit ODEs once the stored amount is differentiated, so
#   the march is a stiff BDF on that right-hand side with the analytic sparse Jacobian assembled
#   from the pymrm operators, at `rtol` 1e-8 and `atol` 1e-10. Breakthrough times are roots of a
#   monotone cubic through the outlet curve, found with `checks.find_roots`, never the nearest
#   time step.

# %%
_probe = M.Column(BASE, n_z=12, n_r=6, two_site=True)
JAC = check_jacobian(lambda y: (_probe.rhs(0.0, y), _probe.jacobian(0.0, y)),
                     0.3 * np.random.default_rng(0).random(_probe.nb + _probe.np_))
print("check_jacobian on the two-site column:", JAC["ok"], f"{JAC['max_rel_error']:.2e}")

# %% [markdown]
# ### The check values
#
# Every row below is computed by this page's own functions and compared with the independent
# table before any result is stated.
#
# Five of the 86 rows carry a tolerance loose enough to need a reason, and the table after the
# check prints each of them with its tolerance and this page's deviation.
#
# Three are **weak guards**. `pct_full_over_sc_Lu1min`, `pct_nohold_over_sc_Lu1min` and
# `De_gap_shortcut_bias_frac` are each a difference of two nearly equal numbers, so the tolerance
# they can carry is the propagated tolerance of their inputs, not the tolerance of the difference:
# the 3e-3 the table allows `dbc_full_Lu1min_richardson` is already +-0.304 on a value of 1.222,
# and the 2e-2 it allows `apparent_De_oneSite` is +-0.066 on a value of 0.3346. Those three rows
# catch a sign, a factor or a swapped parameter. They do not catch a difference between two
# discretisations, and this page's own deviation against the check route, printed beside them, is
# an example of exactly what they cannot catch.
#
# The other two are `fit_rms_twosite` and `fit_rms_oneSite`, both at 0.2, and they are the rms
# residuals of the two Eq. 9 fits the finding rests on, not harmless corners of the page. An rms
# over seven residence times moves with the grid the curve was computed on, and these two sit
# further from the check route than any other row of the table. What the fits return is held much
# more tightly: the rows carrying their fitted q_m and D_e allow 0.01 to 0.03, and the claims
# built on these quantities are judged by their own verdict windows, tighter again.

# %%
CACHE = {}


def run(cfg, n_z=NZ, n_r=NR, two_site=False, levels=(0.1,), reach=1.6, n_steps=400, tag=""):
    """One column solve, cached inside this run so no condition is integrated twice."""
    key = (tag, n_z, n_r, two_site, levels, reach, n_steps)
    if key not in CACHE:
        CACHE[key] = M.breakthrough(cfg, n_z, n_r, two_site, levels=levels, reach=reach,
                                    n_steps=n_steps)
    return CACHE[key]


VARIANT = {"full": (BASE, False),                             # finite K, with the pore liquid
           "nohold": (dc.replace(BASE, hold=False), False),   # the pore liquid left out
           "hb": (BASE, True)}                                # the two-site kinetics


def variant_dbc(name, n_z=NZ, n_r=NR, cfg=None, tag=None):
    """DBC at 10 % breakthrough of one model variant, mg/cm3 column."""
    cfg0, two = VARIANT[name]
    return run(cfg if cfg is not None else cfg0, n_z=n_z, n_r=n_r, two_site=two,
               tag=tag or name)["dbc"]


C = {}
C["eta_X10_r0"] = float(M.eta(0.1, 0.0))
C["const_5pi_over_2sqrt3"] = float(5 * np.pi / (2 * np.sqrt(3.0)))
C["n_cp_onset_X10_r0"] = float(M.n_cp_onset(0.1, 0.0))
C["dn_cp_onset_per_r"] = float(M.n_cp_onset(0.1, 1.0) - M.n_cp_onset(0.1, 0.0))
for n, tag in ((1, "n1"), (5, "n5"), (2.5, "n2p5")):
    C[f"tau10_{tag}_r0"] = M.tau1_exact(0.1, n, 0.0)
for n, tag in ((1, "n1"), (5, "n5")):
    C[f"eq9_over_exact_{tag}"] = float(M.eq9_bracket(n)) / M.tau1_exact(0.1, n, 0.0)
C["eq9_jump_at_2p5_pct"] = float(M.eq9_cp(2.5) / M.eq9_poly(2.5) - 1) * 100


def deficit(n):
    """How far Eq. 9's bracket falls below the exact tau_1 at X = 0.1 and r = 0, per cent."""
    return (1.0 - float(M.eq9_bracket(n)) / M.tau1_exact(0.1, n, 0.0)) * 100


def excess(n):
    """The same quantity with the opposite sign, for the branch that runs high."""
    return -deficit(n)


SCAN_EDGE = M.bounded_extreme(deficit, 0.25, 2.4999, maximum=True)
C["poly_worst_deficit_pct"] = SCAN_EDGE["value"]
C["poly_worst_deficit_at_n"] = SCAN_EDGE["x"]
C["cp_branch_worst_excess_pct"] = M.bounded_extreme(excess, 2.5, 24.0, maximum=True)["value"]

for tag, cfg in RUNS.items():
    C[f"n_pore_{tag}"] = M.n_pore(cfg)
    C[f"r_pore_over_film_{tag}"] = M.r_ratio(cfg)
    C[f"kf_eq4_{tag}"] = M.film_coefficient(cfg)
    C[f"Lu_seconds_{tag}"] = cfg.residence_time
    for lev, nm in ((0.1, "X10"), (0.5, "X50"), (0.95, "X95")):
        C[f"t_sc_{nm}_{tag}"] = float(M.closed_form_curve(cfg, [lev])[0])
    C[f"t95_over_t50_sc_{tag}"] = C[f"t_sc_X95_{tag}"] / C[f"t_sc_X50_{tag}"]
    C[f"dbc_sc_{tag}"] = M.dbc_closed_form(cfg)

C["film_effect_on_tau10_pct_7a"] = (
    M.tau1_exact(0.1, M.n_pore(RUNS["7a"]), M.r_ratio(RUNS["7a"]))
    / M.tau1_exact(0.1, M.n_pore(RUNS["7a"]), 0.0) - 1) * 100
C["dbc_sc_Lu1min"] = M.dbc_closed_form(BASE)
C["sc_pde_X_at_theta10_n1_r0p1"] = M.shrinking_core_pde(1.0, 0.1, M.tau1_exact(0.1, 1.0, 0.1),
                                                        1500, 1500)


def n_fig9(lu_min, de=PAPER_DE):
    """Part II Eq. 11 at the Fig. 9 porosity."""
    return 60.0 * (1 - FIG9.eps) * de / FIG9.dp ** 2 * (lu_min * 60.0)


OPT = M.bounded_extreme(lambda lu: M.productivity(lu, PAPER_EBC, PAPER_DE, FIG9), 0.2, 6.0,
                        maximum=True)
C["fig9_opt_Lu_min"] = OPT["x"]
C["fig9_opt_P"] = OPT["value"]
C["fig9_opt_DBC_over_EBC"] = float(M.eq9_bracket(n_fig9(OPT["x"])))
C["fig9_n_at_1p1min"] = n_fig9(1.1)
C["fig9_DBC_at_6min"] = float(M.eq9_dbc(n_fig9(6.0), PAPER_EBC))

# %%
LIM, ORDER, AT60 = {}, {}, {}
for name in VARIANT:
    vals = [variant_dbc(name, n_z=n) for n in LADDER]
    study = observed_orders(lambda n, _n=name: variant_dbc(_n, n_z=int(n)), LADDER)
    AT60[name] = vals[1]
    LIM[name] = 2.0 * vals[2] - vals[1]       # first-order (upwind) Richardson from n_z 60 and 120
    ORDER[name] = float(np.asarray(study["orders"]).ravel()[-1])
    C[f"dbc_{name}_Lu1min_nz60"] = AT60[name]
    C[f"dbc_{name}_Lu1min_richardson"] = LIM[name]
    C[f"order_{name}_Lu1min"] = ORDER[name]
C["ratio_hb_over_full_lim"] = LIM["hb"] / LIM["full"]
C["ratio_nohold_over_full_lim"] = LIM["nohold"] / LIM["full"]
C["pct_full_over_sc_Lu1min"] = (LIM["full"] / C["dbc_sc_Lu1min"] - 1) * 100
C["pct_nohold_over_sc_Lu1min"] = (LIM["nohold"] / C["dbc_sc_Lu1min"] - 1) * 100

# %%
def curve(cfg0, two_site, tag, n_z=NZ):
    """DBC over the seven residence times of every Eq. 9 fit, at n_r = 24."""
    return np.array([run(cfg0.at_residence_time(float(s)), n_z=n_z, two_site=two_site,
                         tag=f"{tag}{s:.1f}")["dbc"] for s in LU7])


D_TWO = curve(BASE, True, "two")
D_ONE = curve(BASE.one_site(), True, "one")
D_RECT = M.closed_form_dbc_curve(BASE, LU7)
FIT_TWO = M.fit_eq9(LU7, D_TWO, BASE)
FIT_ONE = M.fit_eq9(LU7, D_ONE, BASE)
FIT_RECT = M.fit_eq9(LU7, D_RECT, BASE)
C["apparent_EBC_twosite"] = FIT_TWO["ebc"]
C["apparent_qm_twosite"] = FIT_TWO["qm"]
C["apparent_De_twosite"] = FIT_TWO["de"]
C["apparent_qm_oneSite"] = FIT_ONE["qm"]
C["apparent_De_oneSite"] = FIT_ONE["de"]
C["apparent_qm_rect_closedform"] = FIT_RECT["qm"]
C["apparent_De_rect_closedform"] = FIT_RECT["de"]
C["fit_rms_twosite"] = FIT_TWO["rms"]
C["fit_rms_oneSite"] = FIT_ONE["rms"]
C["qm_gap_slow_site_frac"] = (FIT_ONE["qm"] - FIT_TWO["qm"]) / (TRUE_QM - PAPER_QM)
C["De_gap_slow_site_frac"] = (FIT_ONE["de"] - FIT_TWO["de"]) / (TRUE_DE - PAPER_DE)
C["De_gap_shortcut_bias_frac"] = (TRUE_DE - FIT_ONE["de"]) / (TRUE_DE - PAPER_DE)

# The same two fits on the coarser axial grid, so that the share can be quoted with the grid
# error it carries. The column scheme is first-order upwind, so the limit of two levels a factor
# two apart is fine + (fine - coarse); `order` is an argument so the break row can assume the
# wrong one.
FIT_TWO_30 = M.fit_eq9(LU7, curve(BASE, True, "two", n_z=LADDER[0]), BASE)
FIT_ONE_30 = M.fit_eq9(LU7, curve(BASE.one_site(), True, "one", n_z=LADDER[0]), BASE)


def share_grid(order=1.0):
    """The share of the 46-to-38 deficit at n_z = 30, at n_z = 60 and at the Richardson limit."""
    lim = [f["qm"] + (f["qm"] - c["qm"]) / (2.0 ** order - 1.0)
           for c, f in ((FIT_ONE_30, FIT_ONE), (FIT_TWO_30, FIT_TWO))]
    return ((FIT_ONE_30["qm"] - FIT_TWO_30["qm"]) / (TRUE_QM - PAPER_QM),
            C["qm_gap_slow_site_frac"],
            (lim[0] - lim[1]) / (TRUE_QM - PAPER_QM))


SHARE_GRID = share_grid()
SHARE_GRID_SPAN = max(SHARE_GRID) - min(SHARE_GRID)

# %%
TAIL_7A = run(RUNS["7a"], two_site=True, levels=(0.5, 0.95), reach=2.2, n_steps=600, tag="tail7a")
TAIL_7B = run(RUNS["7b"], two_site=True, levels=(0.5, 0.85), reach=2.5, n_steps=600, tag="tail7b")
C["t50_hb_7a"] = TAIL_7A["times"][0.5]
C["t95_over_t50_hb_7a"] = TAIL_7A["times"][0.95] / TAIL_7A["times"][0.5]
C["t50_hb_7b"] = TAIL_7B["times"][0.5]
C["t85_over_t50_hb_7b"] = TAIL_7B["times"][0.85] / TAIL_7B["times"][0.5]
DEV = assert_check_values(C, page=PAGE)
WEAK = ["pct_full_over_sc_Lu1min", "pct_nohold_over_sc_Lu1min", "De_gap_shortcut_bias_frac"]
LOOSE = ["fit_rms_twosite", "fit_rms_oneSite"]
ROLE = dict.fromkeys(WEAK, "weak guard: a difference of two nearly equal numbers")
ROLE.update(dict.fromkeys(LOOSE, "rms of an Eq. 9 fit over seven residence times"))
_RT = load_data("check_values.csv", page=PAGE).set_index("name")["rtol"]
WORST = max(DEV, key=lambda k: abs(DEV[k]))
display(Markdown(
    "The five rows of the table with the loosest tolerance, each with that tolerance and this "
    "page's deviation against the check route:\n\n"
    "| row | this page | rtol | what it is | deviation against the check route |\n"
    "|---|---|---|---|---|\n"
    + "\n".join(f"| `{k}` | {C[k]:.5f} | {float(_RT[k]):g} | {ROLE[k]} | {DEV[k]:+.1e} |"
                for k in WEAK + LOOSE)
    + f"\n\nThe largest deviation over all {len(DEV)} rows is `{WORST}`, at {DEV[WORST]:+.1e}."))

# %% [markdown]
# ## Results
#
# ### R1 The four runs the paper names: a transcription check
#
# This table is **not** a comparison with the published figures: no figure is digitised, and the
# page states nothing about the shape of a drawn curve. It checks that the parameters, the
# residence times and the film reading were transcribed correctly, by putting the closed form of
# Eqs. 12 to 15 on the four conditions the paper names.

# %%
display(Markdown(
    "| run | C_F | L (cm) | L/u (s) | n | r | k_f (cm/s) | t50 closed form (s) | t95/t50 |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
    + "\n".join(
        f"| {t} | {c.CF} | {c.L} | {c.residence_time:.1f} | {M.n_pore(c):.3f} | "
        f"{M.r_ratio(c):.4f} | {M.film_coefficient(c):.3e} | {C[f't_sc_X50_{t}']:.1f} | "
        f"{C[f't95_over_t50_sc_{t}']:.3f} |" for t, c in RUNS.items())))
display(Markdown(
    f"Part I p. 8344 prints the two residence times 323 s and 5.9 s; the page computes "
    f"{C['Lu_seconds_7a']:.1f} s and {C['Lu_seconds_7b']:.2f} s from the printed flow rates and "
    f"the printed 0.5 cm bore, with $u$ superficial, so the transcription of the flow, the bore "
    f"and the definition of the residence time are all consistent with what is printed. Two "
    f"misprints are carried but used by no claim: Fig. 8b's caption prints "
    f"\"0.2 cm3/min (u = 1200 cm/h)\", and 0.2 cm3/min in a 0.5 cm bore is "
    f"{0.2 / 60.0 / (0.25 * np.pi * 0.25) * 3600:.0f} cm/h, so the flow rate is right and the "
    f"velocity is the misprint, and p. 8340 packs these columns at 1200 cm/h, which is the "
    f"number the caption repeats; and Part I's text calls the 0.2 mg/cm3 column \"5.6-cm\" where "
    f"Fig. 8a and p. 8340 say 5.7 cm. The page states the discrepancy rather than resolving it, "
    f"and its run 8a uses L = {RUNS['8a'].L} cm, the caption's value."))

# %% [markdown]
# ### R2 The shortcut against the solution it approximates
#
# Eq. 9's bracket is compared with the exact $\tau_1(X=0.1)$ of Eqs. 12 to 15 at $r = 0$, over the
# range of $n$ the paper's own runs cover. Both extremes below come from a bounded search that
# scans first and asserts a single turning point; neither is a scan sample.

# %%
# Part I p. 8344 names 323 and 5.9 s as the largest and smallest residence times used in that
# work; n depends on the residence time alone, so these two fix the range of the papers' runs.
N_LO, N_HI = M.n_pore(BASE.at_residence_time(5.9)), M.n_pore(BASE.at_residence_time(323.0))
POLY_WORST = M.bounded_extreme(deficit, N_LO, 2.4999, maximum=True)
POLY_BEST = M.bounded_extreme(deficit, N_LO, 2.4999, maximum=False)
CP_WORST = M.bounded_extreme(excess, 2.5, N_HI, maximum=True)
ONSET_X50 = M.n_cp_onset(0.5, 0.0)
X_ONSET_2P5 = find_roots(lambda x: M.n_cp_onset(x, 0.0) - 2.5, 0.01, 0.99, n_scan=40)["roots"]
ns = np.linspace(0.3, 32.0, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(ns, [-deficit(n) for n in ns], lw=1.6)
ax.axvline(2.5, color="0.5", lw=1, ls="--")
ax.axvspan(N_LO, N_HI, color="C1", alpha=0.10)
ax.set_xlabel("n = 60 (1-eps) De/dp^2 . L/u")
ax.set_ylabel("Eq. 9 / exact - 1  (%)")
ax.set_title("Part II Eq. 9 against Part I Eqs. 12-15 (shaded: the paper's own n)")
plt.show()
display(Markdown(
    f"At $\\varepsilon$ = 0.35 and $D_e$ = 8.0e-8 the residence times 5.9 and 323 s that Part I "
    f"p. 8344 names as the smallest and largest used in that work give "
    f"n = {N_LO:.3f} to {N_HI:.2f}, and the page's own run 7b is n = {C['n_pore_7b']:.3f}. Over "
    f"that range the polynomial branch is low, by {POLY_WORST['value']:.2f} % at the low end "
    f"(n = {POLY_WORST['x']:.3f}) and least, {POLY_BEST['value']:.2f} %, at an interior minimum at "
    f"n = {POLY_BEST['x']:.3f}. Outside the range the deficit keeps growing as n falls: "
    f"{deficit(0.05):.2f} % at n = 0.05. Above the switch the constant-pattern branch is high by "
    f"at most {CP_WORST['value']:.3f} % (at n = {CP_WORST['x']:.2f}), which is the rounding of "
    f"{C['eta_X10_r0']:.4f} to the printed 1.03. The two branches differ by "
    f"{C['eq9_jump_at_2p5_pct']:.3f} % at n = 2.5, where the exact solution is smooth. "
    f"The constant pattern at X = 0.1 is not reached until n = {C['n_cp_onset_X10_r0']:.4f} + "
    f"{C['dn_cp_onset_per_r']:.4f} r; at X = 0.5 the onset is {ONSET_X50:.4f}, and it equals 2.5 "
    f"at X = {X_ONSET_2P5[0]:.6f}. The paper prints no onset condition, so none of this is "
    f"attributed to the authors."))

# %% [markdown]
# ### R3 The three refinements, one at a time
#
# Each line adds exactly one term to the line above it, at the same condition (C_F = 2.1 mg/cm3,
# L = 2.0 cm, L/u = 1 min, 10 % breakthrough) and, for the three computed rows, on the same grid
# ladder, so the discretisation error largely cancels in the ratios.

# %%
STEPS = [("rectangular shrinking core, closed form", C["dbc_sc_Lu1min"], None),
         ("pore diffusion, finite K, no pore liquid", LIM["nohold"], C["pct_nohold_over_sc_Lu1min"]),
         ("pore diffusion, finite K, with pore liquid", LIM["full"],
          (LIM["full"] / LIM["nohold"] - 1) * 100),
         ("two-site kinetics (Eqs. 8-10)", LIM["hb"], (LIM["hb"] / LIM["full"] - 1) * 100)]
FINITE_K_PCT, PORE_LIQUID_PCT, SLOW_SITE_PCT = STEPS[1][2], STEPS[2][2], STEPS[3][2]
display(Markdown("| model | DBC (mg/cm3) | change from the line above |\n|---|---|---|\n"
                 + "\n".join(f"| {n} | {v:.3f} | "
                             + ("reference |" if d is None else f"{d:+.2f} % |")
                             for n, v, d in STEPS)))
display(Markdown(
    f"The three computed rows are Richardson limits of a first-order upwind ladder over "
    f"n_z = 60 and 120 at n_r = 24; by self-convergence over n_z = 30, 60 and 120 the three give "
    f"observed orders {ORDER['full']:.3f} with the pore liquid, {ORDER['nohold']:.3f} without it "
    f"and {ORDER['hb']:.3f} for the two-site row. Part II calls the neglect "
    f"of the slow sites *conservative*, so that real capacities should exceed what the shortcut "
    f"predicts. The row above does not contradict that: it evaluates Eq. 9 at the true "
    f"q_m = {TRUE_QM:.0f}, which is not how Part II uses it, since Part II fits EBC to its own "
    f"measurements and gets a value well below the true one."))

# %% [markdown]
# ### R4 The apparent parameters the shortcut returns
#
# Eq. 9's two parameters, EBC and $D_e$, are fitted to a capacity curve computed here, with
# nothing else adjusted. The curves are at seven residence times, L/u = 0.1, 0.2, 0.35, 0.6, 1.0,
# 1.5 and 1.96 min, on the n_z = 60, n_r = 24 grid, not at the Richardson limit. Three curves,
# one thing changed at a time.

# %%
FITS = [("two-site kinetics (Eqs. 8-10)", FIT_TWO["qm"], FIT_TWO["de"], FIT_TWO["rms"]),
        ("the same with the slow site removed (q_m2 = 0)", FIT_ONE["qm"], FIT_ONE["de"],
         FIT_ONE["rms"]),
        ("the exact rectangular closed form", FIT_RECT["qm"], FIT_RECT["de"], FIT_RECT["rms"]),
        ("the paper's own fit to its measurements", PAPER_QM, PAPER_DE, None),
        ("the independently measured values (Part I)", TRUE_QM, TRUE_DE, None)]
display(Markdown("| curve fitted | apparent q_m (mg/cm3) | apparent D_e (cm2/s) | rms (mg/cm3) |\n"
                 "|---|---|---|---|\n"
                 + "\n".join(f"| {n} | {q:.2f} | {d:.3g} | "
                             + ("- |" if r is None else f"{r:.3f} |") for n, q, d, r in FITS)))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
lu_fine = np.linspace(4.0, 130.0, 160)
for label, data, fit, mark in (("two-site model", D_TWO, FIT_TWO, "o"),
                               ("slow site removed", D_ONE, FIT_ONE, "s"),
                               ("rectangular closed form", D_RECT, FIT_RECT, "^")):
    p = ax.plot(LU7 / 60.0, data, mark, ms=5, label=label)[0]
    n_fine = 60.0 * (1 - BASE.eps) * fit["de"] / BASE.dp ** 2 * lu_fine
    ax.plot(lu_fine / 60.0, M.eq9_dbc(n_fine, fit["ebc"]), "-", lw=1.2, color=p.get_color())
ax.set_xlabel("residence time L/u (min)")
ax.set_ylabel("DBC at 10 % breakthrough (mg/cm3)")
ax.set_title("points: computed here; lines: Eq. 9 fitted to them")
ax.legend(fontsize=8)
plt.show()

# %%
EBC_BASIS = {"38 mg/cm3 as printed": PAPER_QM,
             "EBC 25 through Eq. 10 at C_F = 2.1": M.qm_from_ebc(25.0, BASE),
             "EBC 25 at C_F = 1": M.qm_from_ebc(25.0, dc.replace(BASE, CF=1.0)),
             "EBC 25 at C_F = 0": M.qm_from_ebc(25.0, dc.replace(BASE, CF=0.0)),
             "EBC 25.5 at C_F = 2.1 (rounding corner)": M.qm_from_ebc(25.5, BASE),
             "EBC 24.5 at C_F = 2.1 (rounding corner)": M.qm_from_ebc(24.5, BASE)}
SHARES = {k: (FIT_ONE["qm"] - FIT_TWO["qm"]) / (TRUE_QM - v) for k, v in EBC_BASIS.items()}
SHARE_LO, SHARE_HI = min(SHARES.values()), max(SHARES.values())
FAST_SITE_QM = (1.0 - BASE.frac2) * TRUE_QM
# The feed concentration at which Eq. 10 with EBC = 25 returns exactly 37.5, the largest C_F
# whose implied q_m still rounds to the printed 38.
CF_ROUNDS_TO_38 = (25.0 - 37.5 * (1.0 - BASE.eps)) / BASE.eps
display(Markdown(
    "| basis of the paper's 38 | q_m it implies | deficit 46 - q_m | share the slow site covers |\n"
    "|---|---|---|---|\n"
    + "\n".join(f"| {k} | {v:.2f} | {TRUE_QM - v:.2f} | {SHARES[k]:.3f} |"
                for k, v in EBC_BASIS.items())))
display(Markdown(
    f"**The fitted parameter is EBC, not q_m.** Part II p. 8353 prints \"the corresponding fitted "
    f"values, EBC = 25 mg/cm3 (corresponding to q_m = 38 mg/cm3) and D_e = 5.8 x 10^-8 cm2/s\", so "
    f"the 38 exists only through Eq. 10 with an assumed eps and C_F, and the paper's own "
    f"25-to-38 conversion is consistent with C_F below about {CF_ROUNDS_TO_38:.1f}, where Eq. 10 "
    f"returns {M.qm_from_ebc(25.0, dc.replace(BASE, CF=CF_ROUNDS_TO_38)):.2f} and still rounds to "
    f"38, and not with this page's 2.1. The "
    f"numerator of the share, {FIT_ONE['qm'] - FIT_TWO['qm']:.3f} mg/cm3, is basis free, because "
    f"both fits use the same C_F; the denominator is not. The share is therefore quoted as a "
    f"window, **{SHARE_LO:.2f} to {SHARE_HI:.2f}**, over the C_F basis and the rounding of the "
    f"printed EBC.\n\n"
    f"**The two fits are not over the same experiments.** Part II fitted Eq. 9 to the DBC data "
    f"of its Fig. 7, p. 8353, measured in Part I at C_F = 1, 2.1 and 4.0 mg/cm3 on columns of "
    f"L = 2.0, 4.9 and 5.5 cm, out to residence times above 5 min. This page fits one feed "
    f"concentration, one bed height and the seven residence times above, "
    f"{LU7[0] / 60.0:.1f} to {LU7[-1] / 60.0:.2f} min. Both are Eq. 9 least-squares fitted to a "
    f"DBC-against-L/u curve, so the comparison holds, but the long residence times left out here "
    f"are where the slow site has the most time to load, which makes the omitted region the one "
    f"most favourable to the effect this page measures.\n\n"
    f"**What the axial grid does to it, beside that window.** Repeating both fits on the coarser "
    f"axial grid gives q_m = {FIT_TWO_30['qm']:.3f} and {FIT_ONE_30['qm']:.3f} mg/cm3 at "
    f"n_z = {LADDER[0]}, against {FIT_TWO['qm']:.3f} and {FIT_ONE['qm']:.3f} at n_z = {NZ}, so "
    f"the share reads {SHARE_GRID[0]:.3f}, {SHARE_GRID[1]:.3f} and {SHARE_GRID[2]:.3f} at "
    f"n_z = {LADDER[0]}, at n_z = {NZ} and at the first-order Richardson limit of the two. "
    f"Refining the grid therefore moves the share by {SHARE_GRID_SPAN:.3f}, an order less than "
    f"the {SHARE_HI - SHARE_LO:.2f} the EBC-to-q_m basis alone allows, which is why the window "
    f"above and not the grid is what the share is quoted over."))
display(Markdown(
    f"**The rival, with no solve at all.** Part I p. 8344 states that \"the distribution of "
    f"binding sites is 83 % fast and 17 % slow\", so the fast-site capacity is "
    f"0.83 x 46 = {FAST_SITE_QM:.2f} mg/cm3, which is the paper's fitted 38 to within "
    f"{abs(FAST_SITE_QM - PAPER_QM):.2f} mg/cm3, or "
    f"{100 * (TRUE_QM - FAST_SITE_QM) / (TRUE_QM - PAPER_QM):.0f} % of the same 46-to-38 deficit. "
    f"The computed two-site fit lands {FIT_TWO['qm'] - FAST_SITE_QM:+.2f} mg/cm3 above it on this "
    f"grid. The page claims the computed decomposition and not the rival, for one reason that can "
    f"be checked: the rival is an equilibrium coincidence that would give the same apparent "
    f"capacity at every residence time, while the computed capacity curve is bent by the slow "
    f"site, and the two differ by a margin the grid does not close."))

# %% [markdown]
# ### R5 Productivity
#
# Part II Eq. 7 with the Fig. 9 caption values (C_F = 2, eta_E = 1, CV 4/4/3, L/u_E = 1 min,
# eps = 0.39, t_Clean = 20 min) and the paper's own fitted pair, EBC = 25 mg/cm3 and
# D_e = 5.8e-8 cm2/s. That pair is pinned by print, not read off the plot: the printed n = 4.3 at
# L/u = 1.1 min needs D_e = 5.8e-8 at eps = 0.39.

# %%
OPT_TWO = M.bounded_extreme(
    lambda lu: M.productivity(lu, FIT_TWO["ebc"], FIT_TWO["de"], FIG9), 0.2, 6.0, maximum=True)
OPT_CLEAN60 = M.bounded_extreme(
    lambda lu: M.productivity(lu, PAPER_EBC, PAPER_DE, FIG9, t_clean_min=60.0), 0.2, 6.0,
    maximum=True)
display(Markdown(
    f"The optimum sits at L/u = {C['fig9_opt_Lu_min']:.3f} min with P = {C['fig9_opt_P']:.2f} "
    f"mg/(cm3 h) and DBC/EBC = {C['fig9_opt_DBC_over_EBC']:.3f}. Part II p. 8353 reads its Fig. 9 "
    f"as \"about 1 min\" with DBC/EBC \"about 0.8\", and its abstract gives 1 to 1.5 min and "
    f"70-80 %; the computed n at the printed 1.1 min is {C['fig9_n_at_1p1min']:.4f} against the "
    f"printed 4.3, and with D_e = 8.0e-8 it would be {n_fig9(1.1, TRUE_DE):.2f}. Redone with the "
    f"two-site model's own fitted pair the optimum moves to {OPT_TWO['x']:.3f} min and P to "
    f"{OPT_TWO['value']:.2f} mg/(cm3 h), so the optimum is far less sensitive to the model than "
    f"the capacity read at it. The optimum clears the lower edge of the abstract's range by only "
    f"{C['fig9_opt_Lu_min'] - 1.0:.3f} min, and raising t_Clean from 20 to 60 min moves it to "
    f"{OPT_CLEAN60['x']:.3f} min, so that margin is not robust to the cleaning time. Part II's "
    f"design example quotes about 27 mg/(cm3 h), but for a *compressed* column at eps = 0.325 and "
    f"explicitly as an increase over the Fig. 9 case, so it is not used here as a check."))

# %% [markdown]
# ### R6 The tail
#
# The slow site is largely a tail effect, which the 10 % point only partly sees.

# %%
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
for ax, tail, tag in ((axs[0], TAIL_7A, "7a"), (axs[1], TAIL_7B, "7b")):
    xs = np.linspace(0.02, 0.97, 60)
    ax.plot(tail["t"], tail["x"], lw=1.6, label="two-site model")
    ax.plot(M.closed_form_curve(RUNS[tag], xs), xs, "--", lw=1.2, label="rectangular closed form")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("C/C_F")
    ax.set_title(f"run {tag}: L/u = {RUNS[tag].residence_time:.1f} s")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
display(Markdown(
    f"At the {RUNS['7a'].residence_time:.0f} s residence time of run 7a the two-site curve has "
    f"t95/t50 = {C['t95_over_t50_hb_7a']:.3f} against {C['t95_over_t50_sc_7a']:.3f} for the "
    f"rectangular closed form. At the {RUNS['7b'].residence_time:.1f} s of run 7b the closed form "
    f"alone already gives t95/t50 = {C['t95_over_t50_sc_7b']:.2f}, so a strongly drawn-out curve "
    f"there is not by itself evidence of heterogeneity; the two-site model's t85/t50 is "
    f"{C['t85_over_t50_hb_7b']:.3f}."))

# %% [markdown]
# ### A secondary result: the apparent diffusivity, under both readings of Eq. 4
#
# This is **not** part of the capacity statement and is not merged with it. Unlike the capacity,
# the apparent diffusivity depends on how Eq. 4 is read, and the decomposition changes sign
# between the readings. It is computed on the cheap closed-form route only.

# %%
DE_READING = {}
for reading, label in (("reading1", "Schmidt group inverted (the page's reading)"),
                       ("literal", "Eq. 4 taken literally, water at 25 C"),
                       ("none", "no film resistance at all")):
    cfg = dc.replace(BASE, film=reading)
    DE_READING[reading] = dict(M.fit_eq9(LU7, M.closed_form_dbc_curve(cfg, LU7), cfg), label=label)
QM_SPREAD = (max(v["qm"] for v in DE_READING.values())
             - min(v["qm"] for v in DE_READING.values()))
TAU_SHIFT = {t: 100 * (M.tau1_exact(0.1, M.n_pore(c), M.r_ratio(dc.replace(c, film="literal")))
                       / M.tau1_exact(0.1, M.n_pore(c), M.r_ratio(c)) - 1) for t, c in RUNS.items()}
display(Markdown("| k_f from | apparent EBC | apparent D_e (cm2/s) | apparent q_m |\n|---|---|---|---|\n"
                 + "\n".join(f"| {v['label']} | {v['ebc']:.3f} | {v['de']:.4e} | {v['qm']:.3f} |"
                             for v in DE_READING.values())))
display(Markdown(
    f"The capacity is almost untouched by the reading ({QM_SPREAD:.3f} mg/cm3 across the three "
    f"rows); the diffusivity moves "
    f"{100 * (DE_READING['literal']['de'] / DE_READING['reading1']['de'] - 1):.1f} %. On the "
    f"two-site route the shortcut's own share of the 8.0-to-5.8e-8 gap is "
    f"{C['De_gap_shortcut_bias_frac']:.3f} and the slow site's is {C['De_gap_slow_site_frac']:.3f}, "
    f"leaving {1 - C['De_gap_shortcut_bias_frac'] - C['De_gap_slow_site_frac']:.3f} unaccounted. "
    f"Removing the film from the closed-form route alone turns the shortcut's share negative, so "
    f"this decomposition is not structural and its window fails under the literal reading of a "
    f"formula whose printed form cannot be evaluated. The printed uncertainty on D_e alone, "
    f"8.0 ± 0.3e-8, already spreads the share from "
    f"{(8.3e-8 - FIT_ONE['de']) / (8.3e-8 - PAPER_DE):.3f} to "
    f"{(7.7e-8 - FIT_ONE['de']) / (7.7e-8 - PAPER_DE):.3f}."))
display(Markdown(
    f"**Where the reading of Eq. 4 is exposed.** Between the page's reading and the printed form "
    f"taken literally in cgs, tau_1(X = 0.1) moves by "
    + ", ".join(f"{v:+.2f} % on run {t}" for t, v in TAU_SHIFT.items())
    + f". Run 7b, whose n = {C['n_pore_7b']:.3f} puts it deep in the pre-pattern branch where the "
    f"dependence on r is exponential, is an order more sensitive than the other three. The "
    f"exposure of the reading is run 7b and the diffusivity statement, not the capacity headline, "
    f"whose q_m moves by {QM_SPREAD:.3f} mg/cm3 across the readings."))

# %% [markdown]
# ## Validation

# %%
# V1  One particle in a bath against the exact uptake of Part I Eq. 14. That limit removes exactly
#     one resistance, the liquid held in the pores, and keeps the film and the shell diffusion.
YS = np.array([0.2, 0.4, 0.6, 0.8])
P_CFG = dc.replace(BASE, K=7.2e5, hold=False)      # K raised so that q*(C_F)/q_m is 1 to 7e-7
THETA = M.theta_eq14(YS, M.r_ratio(P_CFG))
P_ERR = {n: float(np.max(np.abs(M.Particle(P_CFG, n).uptake(THETA) - YS))) for n in (12, 24, 48)}
P_SELF = observed_orders(lambda n: M.Particle(P_CFG, int(n)).uptake(THETA), (12, 24, 48))
P_ORDER_SELF = float(np.asarray(P_SELF["orders"]).ravel()[-1])
P_ORDER_REF = float(np.log2(P_ERR[24] / P_ERR[48]))
P_WITH_HOLD = float(np.max(np.abs(
    M.Particle(dc.replace(P_CFG, hold=True), 48).uptake(THETA) - YS)))
display(Markdown(
    f"**V1, the particle against an exact solution.** With the pore liquid removed, which is the "
    f"one resistance Eq. 14 drops, the pymrm particle reaches Eq. 14's uptake with a largest "
    f"error over four saturations of {P_ERR[12]:.2e}, {P_ERR[24]:.2e} and {P_ERR[48]:.2e} at "
    f"n_r = 12, 24 and 48, falling by {P_ERR[24] / P_ERR[48]:.2f} on the last doubling. Two "
    f"definitions of the order: against this exact reference it is {P_ORDER_REF:.2f}, and by "
    f"self-convergence from the same three levels {P_ORDER_SELF:.2f}. This scores "
    f"`construct_div(nu=2)`, the graded faces and the film boundary condition in one go. Keeping "
    f"the pore liquid, as the page's own particle does, leaves a gap of {P_WITH_HOLD:.2e} that "
    f"does **not** fall with n_r: that is the size of the term Eq. 14 leaves out, not a "
    f"discretisation error."))

# %%
# V2 mass balance, V3 grid convergence, V4 the closed form against a second route
MB = max(abs(run(c0, two_site=t, tag=n)["mass_balance"]) for n, (c0, t) in VARIANT.items())
NR48 = run(BASE, n_r=48, two_site=True, tag="hb_nr48")["dbc"]
SC_PDE = C["sc_pde_X_at_theta10_n1_r0p1"]
SC_PDE_COARSE = M.shrinking_core_pde(1.0, 0.1, M.tau1_exact(0.1, 1.0, 0.1), 750, 750)
display(Markdown(
    f"**V2, the overall balance.** Over the whole of each of the three runs, fed minus left minus "
    f"held closes to {MB:.1e} of what was fed. That is the integrator's own tolerance level, not "
    f"a physical statement; it is printed rather than pinned at zero, because CI does not compare "
    f"metrics below 1e-12.\n\n"
    f"**V3, the grids.** The axial ladder n_z = 30, 60, 120 at n_r = 24 gives observed orders "
    f"{ORDER['full']:.3f} with the pore liquid, {ORDER['nohold']:.3f} without it and "
    f"{ORDER['hb']:.3f} for the two-site column, by self-convergence, which "
    f"is what first-order upwind gives. Its Richardson limit for the pore-diffusion column, "
    f"{LIM['full']:.3f} mg/cm3, sits {C['pct_full_over_sc_Lu1min']:+.2f} % from the closed form of "
    f"Eqs. 12 to 15, an independent route; the two differ by the finite Langmuir constant and the "
    f"pore liquid, which R3 separates and which account for "
    f"{FINITE_K_PCT + PORE_LIQUID_PCT:+.2f} % between them. At n_z = 60 the two-site DBC is "
    f"{100 * (AT60['hb'] / LIM['hb'] - 1):.2f} % below its limit, which is why R4 names its grid. "
    f"Doubling the particle grid to n_r = 48 moves the two-site DBC by "
    f"{abs(NR48 / AT60['hb'] - 1):.1e} relative, so the particle grid is converged.\n\n"
    f"**V4, the closed form against a second route.** Integrating the shrinking-core column "
    f"equations directly on a nu-theta grid, with no closed form anywhere in the route, gives "
    f"X = {SC_PDE:.9f} where Eqs. 12 to 15 give 0.1 exactly, at n = 1 and r = 0.1; halving the "
    f"grid gives {SC_PDE_COARSE:.9f}, so the error falls by about "
    f"{abs(SC_PDE_COARSE - 0.1) / abs(SC_PDE - 0.1):.1f} per doubling. This is what licenses the "
    f"closed form as the reference of R2 and R3."))

# %% [markdown]
# ## Claims and the break table
#
# Every number above is registered here with a defect that moves it. Four claims are labelled
# structural because no input of the page can move them: `eq9_jump_at_2p5_pct` is arithmetic of
# the two printed polynomials at n = 2.5, `n_cp_onset_X10_r0` is an identity of Eqs. 12 and 14,
# `column_order_nz` is the order of the upwind scheme itself, and `jacobian_max_rel_error`
# compares the analytic Jacobian with central differences of the same assembled operators, so
# any change of the model moves both sides together and only the difference step is left.
#
# **Every verdict window here was fixed before the run, and all but three were written with a
# planning agent's own values already known.** The three that were not are `particle_error_nr48`,
# `mass_balance_rel` and `productivity_opt_Lu_min`, the last of them the paper's own abstract
# range. `qm_gap_frac_grid_span` is of a different kind: it is a tolerance of +-20 % around a
# measured grid spread, so it guards that spread against a change rather than stating a prior
# expectation. A window that is missed is recorded as a miss, never widened.
#
# **Which rows guard only the transcription.** The check table's column rows come from the same
# kind of finite-volume scheme as this page, so they guard the transcription of the parameters
# and the equations, not the discretisation. The independent routes are the closed form of
# Eqs. 12 to 15 (R2, R3), the direct nu-theta integration (V4) and Eq. 14 (V1).

# %%
claims.define_rows([
    "Eq. 9's 1.03 replaced by the unrounded 1.0325641",
    "the constant-pattern branch used below n = 2.5",
    "the onset read at X = 0.1 instead of X = 0.5",
    "K raised from 72 to 7200 (a nearly rectangular isotherm)",
    "q_F = q*(C_F) instead of q_m in the DBC reference",
    "eps_p lowered from 0.62 to 1e-3 in both members of the ratio",
    "the slow site removed (q_m2 = 0) from the two-site column",
    "the slow site removed (q_m2 = 0) from the fitted curve",
    "the slow site kept but made fast (k_2 from 2.0e-4 to 2.0e-2)",
    "the film left out of the closed-form route",
    "t_Clean raised from 20 to 60 min",
    "the integrator's rtol loosened from 1e-8 to 1e-4",
    "the film left out of the particle but kept in Eq. 14",
    "a uniform particle grid instead of the graded one",
    "Eq. 9's 1.03 mistyped as 1.00",
    "the cleaning step left out of Eq. 7 (t_Clean = 0)",
    "the pore liquid kept in the particle while Eq. 14 omits it",
    "the Richardson limit of the two fits taken at second order instead of the measured first",
])

BK = {}
BK["cp_below"] = M.bounded_extreme(
    lambda n: (1.0 - float(M.eq9_bracket(n, poly_below=False)) / M.tau1_exact(0.1, n, 0.0)) * 100,
    N_LO, 2.4999, maximum=True)["value"]
BK["unrounded"] = M.bounded_extreme(
    lambda n: (float(1.0 - C["eta_X10_r0"] / n) / M.tau1_exact(0.1, n, 0.0) - 1) * 100,
    2.5, N_HI, maximum=True)["value"]
BK["cp_1p00"] = M.bounded_extreme(                      # 1.03 mistyped as 1.00
    lambda n: (float(1.0 - 1.00 / n) / M.tau1_exact(0.1, n, 0.0) - 1) * 100,
    2.5, N_HI, maximum=True)["value"]
BK["onset_x10"] = C["n_cp_onset_X10_r0"]
BIG_K = dc.replace(BASE, K=7200.0, hold=False)
BK["bigK"] = (variant_dbc("nohold", cfg=BIG_K, tag="nohold_bigK")
              / M.dbc_closed_form(BIG_K) - 1) * 100
BK["qF_feed"] = (LIM["nohold"] / M.dbc_closed_form(BASE, q_feed=M.qstar(BASE.CF, BASE)) - 1) * 100
BK["eps_p_small"] = (variant_dbc("full", cfg=dc.replace(BASE, eps_p=1e-3), tag="full_epsp")
                     / variant_dbc("nohold", cfg=dc.replace(BASE, eps_p=1e-3, hold=False),
                                   tag="nohold_epsp") - 1) * 100
# The claim divides two Richardson limits, so the row does too: the same ladder, the same
# extrapolation, only the slow site removed.
NOSLOW = [variant_dbc("hb", n_z=n, cfg=BASE.one_site(), tag="hb_noslow") for n in LADDER[1:]]
BK["no_slow_col"] = ((2.0 * NOSLOW[1] - NOSLOW[0]) / LIM["full"] - 1) * 100
BK["fast_slow"] = M.fit_eq9(LU7, curve(BASE.fast_slow_site(2.0e-2), True, "fast"), BASE)
BK["fast_share"] = (FIT_ONE["qm"] - BK["fast_slow"]["qm"]) / (TRUE_QM - PAPER_QM)
SHARE_GRID_ORDER2 = share_grid(order=2.0)               # the upwind column is first order
BK["share_span_order2"] = max(SHARE_GRID_ORDER2) - min(SHARE_GRID_ORDER2)
BK["no_film_de"] = (TRUE_DE - DE_READING["none"]["de"]) / (TRUE_DE - PAPER_DE)
BK["clean60"] = OPT_CLEAN60["x"]
BK["noclean"] = M.bounded_extreme(                      # the cleaning step left out of Eq. 7
    lambda lu: M.productivity(lu, PAPER_EBC, PAPER_DE, FIG9, t_clean_min=0.0), 0.2, 6.0,
    maximum=True)["x"]
BK["loose"] = M.breakthrough(BASE, NZ, NR, False, tol=(1e-4, 1e-6))
BK["loose_mb"] = abs(BK["loose"]["mass_balance"])
BK["no_slow_tail"] = run(RUNS["7a"].one_site(), two_site=True, levels=(0.5, 0.95), reach=2.2,
                         n_steps=600, tag="tail7a_noslow")
BK["tail_ratio"] = BK["no_slow_tail"]["times"][0.95] / BK["no_slow_tail"]["times"][0.5]
BK["particle_nofilm"] = float(np.max(np.abs(
    M.Particle(dc.replace(P_CFG, film="none"), 48).uptake(THETA) - YS)))
BK["particle_uniform"] = {n: float(np.max(np.abs(
    M.Particle(P_CFG, n, graded=False).uptake(THETA) - YS))) for n in (24, 48)}
BK["particle_hold"] = {n: float(np.max(np.abs(          # the pore liquid Eq. 14 omits kept in
    M.Particle(dc.replace(P_CFG, hold=True), n).uptake(THETA) - YS))) for n in (24, 48)}

# %%
claims.bound("eq9_cp_branch_max_excess_pct", CP_WORST["value"], min=0.0, max=0.2, basis="theory",
             unit="%",
             note=f"largest excess of Eq. 9's constant-pattern branch over Eqs. 12-15 for "
                  f"2.5 < n <= {N_HI:.2f}, the n the papers' own runs cover, at r = 0")
claims.breaks("Eq. 9's 1.03 replaced by the unrounded 1.0325641",
              "eq9_cp_branch_max_excess_pct", BK["unrounded"])
claims.breaks("Eq. 9's 1.03 mistyped as 1.00", "eq9_cp_branch_max_excess_pct", BK["cp_1p00"])
claims.bound("eq9_poly_branch_max_deficit_pct", POLY_WORST["value"], min=1.0, max=3.0,
             basis="theory", unit="%",
             note=f"largest deficit of the polynomial branch over {N_LO:.2f} <= n < 2.5")
claims.breaks("the constant-pattern branch used below n = 2.5",
              "eq9_poly_branch_max_deficit_pct", BK["cp_below"])
claims.value("eq9_poly_branch_min_deficit_pct", POLY_BEST["value"], rtol=0.02, unit="%",
             note="interior minimum of the same deficit, from a bounded search over the same n")
claims.breaks("the constant-pattern branch used below n = 2.5",
              "eq9_poly_branch_min_deficit_pct", BK["cp_below"])
claims.bound("eq9_jump_at_2p5_pct", C["eq9_jump_at_2p5_pct"], min=0.5, max=0.7, basis="identity",
             structural=True, unit="%",
             note="arithmetic of the two printed polynomials at n = 2.5; no input of the page "
                  "enters it, while the exact solution is continuous there")
claims.bound("n_cp_onset_X10_r0", C["n_cp_onset_X10_r0"], min=2.5, max=4.0, basis="identity",
             structural=True,
             note="5/2 + r + eta(X, r), from Eq. 14 at Y0 = 1 with Eq. 12; above 2.5 for every "
                  "r >= 0 because eta(0.1, 0) is positive")
claims.value("n_cp_onset_X50_r0", ONSET_X50, rtol=1e-6,
             note="the same onset read at X = 0.5; it equals 2.5 at X = 0.566, not at X = 0.5")
claims.breaks("the onset read at X = 0.1 instead of X = 0.5", "n_cp_onset_X50_r0", BK["onset_x10"])

claims.value("dbc_finite_K_pct", FINITE_K_PCT, rtol=0.3 / abs(FINITE_K_PCT), unit="%",
             note="window [-1.3, -0.7] % fixed before the run; against the closed form with "
                  "q_F = q_m, which is CHOSEN")
claims.breaks("K raised from 72 to 7200 (a nearly rectangular isotherm)", "dbc_finite_K_pct",
              BK["bigK"])
claims.breaks("q_F = q*(C_F) instead of q_m in the DBC reference", "dbc_finite_K_pct",
              BK["qF_feed"])
claims.value("dbc_pore_liquid_pct", PORE_LIQUID_PCT, rtol=0.3 / abs(PORE_LIQUID_PCT), unit="%",
             note="window [1.9, 2.5] % fixed before the run")
claims.breaks("eps_p lowered from 0.62 to 1e-3 in both members of the ratio", "dbc_pore_liquid_pct",
              BK["eps_p_small"])
claims.value("dbc_slow_site_pct", SLOW_SITE_PCT, rtol=1.0 / abs(SLOW_SITE_PCT), unit="%",
             note="window [-15.9, -13.9] % fixed before the run, at L/u = 1 min")
claims.breaks("the slow site removed (q_m2 = 0) from the two-site column", "dbc_slow_site_pct",
              BK["no_slow_col"])

claims.value("apparent_qm_twosite", FIT_TWO["qm"], rtol=1.0 / FIT_TWO["qm"], unit="mg/cm3",
             note="window +-1.0 mg/cm3 fixed before the run; seven residence times at n_z = 60, "
                  "n_r = 24")
claims.breaks("the slow site removed (q_m2 = 0) from the fitted curve", "apparent_qm_twosite",
              FIT_ONE["qm"])
claims.value("apparent_De_twosite", FIT_TWO["de"], rtol=0.03, unit="cm2/s",
             note="window +-3 % fixed before the run, and below the measured 8.0e-8")
claims.breaks("the slow site removed (q_m2 = 0) from the fitted curve", "apparent_De_twosite",
              FIT_ONE["de"])
claims.bound("qm_gap_slow_site_frac", C["qm_gap_slow_site_frac"], min=0.65, max=0.9,
             basis="theory",
             note="share of the 46-to-38 capacity deficit the slow site accounts for, at the "
                  "printed basis 38; window fixed before the run, with no margin at its low end")
claims.breaks("the slow site kept but made fast (k_2 from 2.0e-4 to 2.0e-2)",
              "qm_gap_slow_site_frac", BK["fast_share"])
claims.value("qm_gap_frac_grid_span", SHARE_GRID_SPAN, rtol=0.2,
             note="spread of that share over n_z = 30, n_z = 60 and the first-order Richardson "
                  "limit of the two; a tolerance of +-20 % around the measured spread, which is "
                  "an order below the spread the EBC-to-q_m basis alone allows")
claims.breaks("the Richardson limit of the two fits taken at second order instead of the "
              "measured first", "qm_gap_frac_grid_span", BK["share_span_order2"])
claims.bound("De_gap_shortcut_bias_frac", C["De_gap_shortcut_bias_frac"], min=0.25, max=0.45,
             basis="theory",
             note="secondary result, kept apart from the capacity statement: not structural, and "
                  "its window fails under the literal reading of Eq. 4")
claims.breaks("the film left out of the closed-form route", "De_gap_shortcut_bias_frac",
              BK["no_film_de"])

claims.bound("t95_over_t50_twosite_7a", C["t95_over_t50_hb_7a"], min=1.5, max=2.0, basis="theory",
             note="window fixed before the run; run 7a, L/u = 324 s")
claims.breaks("the slow site removed (q_m2 = 0) from the two-site column",
              "t95_over_t50_twosite_7a", BK["tail_ratio"])
claims.bound("productivity_opt_Lu_min", C["fig9_opt_Lu_min"], min=1.0, max=1.5, basis="theory",
             unit="min",
             note="the paper's own abstract range, written before the run; the margin to the "
                  "lower edge is 0.07 min and t_Clean moves it")
claims.breaks("t_Clean raised from 20 to 60 min", "productivity_opt_Lu_min", BK["clean60"])
claims.breaks("the cleaning step left out of Eq. 7 (t_Clean = 0)", "productivity_opt_Lu_min",
              BK["noclean"])

claims.bound("mass_balance_rel", MB, min=0.0, max=1e-4, basis="tolerance",
             note="fed minus left minus held, over what was fed; a tolerance effect, printed "
                  "rather than pinned at zero")
claims.breaks("the integrator's rtol loosened from 1e-8 to 1e-4", "mass_balance_rel",
              BK["loose_mb"])
claims.bound("column_order_nz", ORDER["full"], min=0.85, max=1.15, basis="theory", structural=True,
             note="self-convergence over n_z = 30, 60, 120; first order is what upwind gives, and "
                  "no input of the page changes the order of the scheme")
claims.bound("particle_error_nr48", P_ERR[48], min=0.0, max=1e-2, basis="theory",
             note="largest error against Part I Eq. 14 at four saturations, n_r = 48, with the "
                  "pore liquid removed; window fixed before the run")
claims.breaks("the film left out of the particle but kept in Eq. 14", "particle_error_nr48",
              BK["particle_nofilm"])
claims.bound("particle_error_ratio_nr24_48", P_ERR[24] / P_ERR[48], min=1.7, max=100.0,
             basis="theory",
             note="fall of that error on the last doubling; window fixed before the run")
claims.breaks("a uniform particle grid instead of the graded one", "particle_error_ratio_nr24_48",
              BK["particle_uniform"][24] / BK["particle_uniform"][48])
claims.breaks("the pore liquid kept in the particle while Eq. 14 omits it",
              "particle_error_ratio_nr24_48",
              BK["particle_hold"][24] / BK["particle_hold"][48])
claims.bound("jacobian_max_rel_error", JAC["max_rel_error"], min=0.0, max=1e-5, basis="tolerance",
             structural=True,
             note="checks.check_jacobian on the two-site column: the analytic Jacobian against "
                  "central differences, a property of the assembled operators alone")

# %% [markdown]
# ## The message

# %%
display(Markdown(
    f"**Part II sizes a protein A capture column with a two-parameter shortcut (its Eqs. 9 to 11) "
    f"whose fit returns q_m = 38 mg/cm3 and D_e = 5.8e-8 cm2/s, \"both lower than the true values "
    f"determined in Part I of this work\" (p. 8353); p. 8352 states the cause, that the shortcut "
    f"holds \"when the time scale of the load step is sufficiently short that adsorption on slow "
    f"binding sites can be neglected\", at IgG above about 1 mg/cm3 and residence times below "
    f"about 5 min. This page measures the size of what the authors state, inside that window, at "
    f"C_F = 2.1 mg/cm3, L = 2.0 cm, eps = 0.35, 10 % breakthrough and the Part I parameter set. "
    f"The shortcut is faithful to the constant-pattern solution it approximates: over the n the "
    f"papers' own runs cover, {N_LO:.2f} to {N_HI:.1f}, it is {POLY_BEST['value']:.2f} to "
    f"{POLY_WORST['value']:.2f} % low below its switch at n = 2.5 and at most "
    f"{CP_WORST['value']:.2f} % high above it, with a {C['eq9_jump_at_2p5_pct']:.2f} % step at the "
    f"switch where the exact solution is smooth. At a 1 min residence time the slow site takes "
    f"{abs(SLOW_SITE_PCT):.1f} % off the capacity at 10 % breakthrough, where a finite Langmuir "
    f"constant takes {abs(FINITE_K_PCT):.1f} % and the liquid held in the pores gives "
    f"{PORE_LIQUID_PCT:.1f} % back, and fitting the shortcut to the two-site model's own capacity "
    f"curve over seven residence times, {LU7[0] / 60.0:.1f} to {LU7[-1] / 60.0:.2f} min, returns "
    f"an apparent q_m of {FIT_TWO['qm']:.1f} against {FIT_ONE['qm']:.1f} with the "
    f"slow site removed: about three quarters of the 8 mg/cm3 the authors report, "
    f"{SHARE_LO:.2f} to {SHARE_HI:.2f} over the basis of their own EBC-to-q_m conversion. "
    f"Refining the axial grid moves that share by {SHARE_GRID_SPAN:.3f}, reading "
    f"{SHARE_GRID[0]:.3f} at n_z = {LADDER[0]}, {SHARE_GRID[1]:.3f} at n_z = {NZ} and "
    f"{SHARE_GRID[2]:.3f} at the first-order Richardson limit of the two, an order less than the "
    f"{SHARE_HI - SHARE_LO:.2f} the basis alone allows. "
    f"The simplest account of the same 8 is printed beside it with no solve at all: "
    f"0.83 x 46 = {FAST_SITE_QM:.1f} mg/cm3, the fast-site capacity Part I measures, is the "
    f"paper's 38 to within {abs(FAST_SITE_QM - PAPER_QM):.1f}, and the page's two-site fit lands "
    f"{FIT_TWO['qm'] - FAST_SITE_QM:+.1f} above it; the page claims the computed decomposition, "
    f"which is a statement about a whole capacity curve rather than about one number.**"))

# %% [markdown]
# ## What pymrm adds
#
# The equations are the paper's and the closed form is the paper's. What pymrm supplies is the
# column: `construct_convflux_upwind`, `construct_div` with `nu = 0` along the axis and `nu = 2`
# in the particle, `construct_grad` with the film condition written on the outward normal, and
# `NumJac` for the two-site source, all assembled once. That is what makes the decomposition of
# R3 possible at a matched grid, because the same operators carry all three variants and only the
# term under test changes between them. `checks.observed_orders`, `checks.find_roots` and
# `checks.check_jacobian` supply the convergence study, the breakthrough times and the Jacobian
# check.
#
# The page does not improve the paper's model, and it does not validate that model against data:
# it has no data. What it adds is a measurement of the size of three terms the Part II shortcut
# drops, and of how much of the capacity gap the paper itself reports the slow sites of Part I
# account for.

# %% [markdown]
# ## Reuse
#
# Each piece of advice below was run in a scratch copy at parameters that are **not** this page's,
# a different adsorbent with $D_e$ = 2e-8 cm2/s, $d_p$ = 90 um and $q_m$ = 30 mg/cm3 in the same
# column and feed, and the numbers printed with it come from that run.

# %%
OTHER = dc.replace(BASE, De=2.0e-8, dp=90.0e-4, qm=30.0)
O_N1 = M.n_pore(OTHER)
O_N02 = M.n_pore(OTHER.at_residence_time(12.0))
O_SHORT = OTHER.at_residence_time(12.0)
O_QM_SPREAD = abs(M.qm_from_ebc(20.0, OTHER) - M.qm_from_ebc(20.0, dc.replace(OTHER, CF=0.0)))
O_TAIL = (float(M.closed_form_curve(O_SHORT, [0.95])[0])
          / float(M.closed_form_curve(O_SHORT, [0.5])[0]))
O_LONG = OTHER.at_residence_time(156.0)          # the same resin at n of about 1.5
O_TAIL_LONG = (float(M.closed_form_curve(O_LONG, [0.95])[0])
               / float(M.closed_form_curve(O_LONG, [0.5])[0]))
O_P = dc.replace(OTHER, K=7.2e5, hold=False)
O_THETA = M.theta_eq14(YS, M.r_ratio(O_P))
O_GRADED = float(np.max(np.abs(M.Particle(O_P, 24).uptake(O_THETA) - YS)))
O_UNIFORM = float(np.max(np.abs(M.Particle(O_P, 24, graded=False).uptake(O_THETA) - YS)))
display(Markdown(
    f"* **Use the shortcut inside its own n, and know which branch you are on.** On the scratch "
    f"adsorbent L/u = 1 min gives n = {O_N1:.3f} and Eq. 9's bracket is {deficit(O_N1):.2f} % "
    f"below the exact tau_1; at L/u = 0.2 min, n = {O_N02:.3f}, it is {deficit(O_N02):.2f} % "
    f"below, and the deficit keeps growing as n falls. Below n of about 0.1 the pre-pattern "
    f"branch of Eqs. 13 to 15 also needs care: the root in Y_0 has to be bracketed from well "
    f"below machine zero.\n"
    f"* **Fit EBC, and convert to q_m only with the eps and C_F you used.** On the scratch "
    f"adsorbent a single fitted EBC of 20 mg/cm3 converts to a q_m that differs by "
    f"{O_QM_SPREAD:.2f} mg/cm3 between C_F = 0 and C_F = 2.1. State the basis wherever the "
    f"capacity is quoted; this page's own share moves from {SHARE_LO:.2f} to {SHARE_HI:.2f} for "
    f"that reason alone.\n"
    f"* **Do not read a drawn-out breakthrough curve as evidence of heterogeneity: a long tail "
    f"comes from small n, not from a short clock.** The rectangular closed form alone is strongly "
    f"asymmetric wherever n is small, with no kinetics in the model at all. On the scratch "
    f"adsorbent at L/u = {O_SHORT.residence_time / 60.0:.1f} min, where n = {M.n_pore(O_SHORT):.2f}"
    f", it gives t95/t50 = {O_TAIL:.2f}; at L/u = {O_LONG.residence_time / 60.0:.1f} min, where "
    f"n = {M.n_pore(O_LONG):.2f}, the same form gives {O_TAIL_LONG:.2f}. Since "
    f"n = 60(1-eps) D_e (L/u)/d_p^2, a resin with a larger D_e or a smaller particle reaches the "
    f"symmetric end at the same clock, so read n before reading the tail.\n"
    f"* **Check whether a fitted capacity is simply the fast-site capacity before building a "
    f"kinetic account of it.** On this page the two are {abs(FAST_SITE_QM - PAPER_QM):.2f} mg/cm3 "
    f"apart on the paper's own numbers, which is the test: an equilibrium coincidence gives one "
    f"number at every residence time, a kinetic effect bends the curve.\n"
    f"* **Give the particle a graded grid.** On the scratch adsorbent the largest error against "
    f"Eq. 14 at n_r = 24 is {O_GRADED:.2e} on faces at r_p s^0.5 and {O_UNIFORM:.2e} on a uniform "
    f"grid, a factor {O_UNIFORM / O_GRADED:.1f}."))

# %% [markdown]
# Related pages by catalog ID: **J1.8** (the column with a resolved sphere and a film whose
# discretisation this page follows), **J1.7** (Rosen, the linear limit of the same operator),
# **J1.5** (LDF breakthrough), **J1.19** (SMA displacement), **J1.1** (the Langmuir isotherm) and
# **B3.1** (the shrinking core the closed form assumes).

# %%
claims.report();   # the semicolon keeps the notebook from echoing the payload
