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
# title: "Which printed rate law predicts a measured methanol tube fed with CO2 and hydrogen? (Slotboom et al., 2020)"
# description: "Seven published rate laws of methanol synthesis in the isothermal tubes of Slotboom et al., on 94 measured CO2/H2 runs that none of them was fitted to: scores for the conversion and for the share of the converted CO2 that becomes methanol, the temperature window in which the laws differ, and a calibration on two runs."
# categories: [sec:C, struct:S2, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Which printed rate law predicts a measured methanol tube fed with CO2 and hydrogen?
#
# **Catalog ID:** `C2.21` · **Structures:** `S2` · **Tier:** T1
#
# You feed CO2 and hydrogen to a methanol reactor and must choose a published rate law. Slotboom and co-workers (2020)
# print 94 measured runs of such tubes with one commercial catalyst (451 to 533 K, 20 to 50 bar), and this page puts
# seven published laws in the same tubes, none of them fitted to these runs. **The law of Seidel et al. (2018), with its
# corrigendum of 2020, gives the share of the converted CO2 that becomes methanol within 7 points (root mean square),
# close to a law that was fitted to these runs; the other six miss it by 10 to 23 points.** Below about 495 K the
# constants of Vanden Bussche and Froment (1996) and of Nestler et al. (2020) send about 60 % of the converted CO2 to
# CO, where 28 % was measured; from 513 K up they do about as well as Seidel's law. So check a law on the CO that it
# makes, not on the methanol yield, which is about as good for five of the laws; and fit one factor per reaction to two
# runs of your own reactor, because factors from another reactor with the same catalyst brought only part of the gain.
#
# This holds for this catalyst and these conditions. Each law comes with the catalyst it was measured on, so law and catalyst
# cannot be separated here. The two laboratories behind the runs differ by up to about 12 points at the same temperature and
# pressure (after a correction for flow and feed), so a difference of a few points between two laws means nothing.
#
# Mignard and Pritchard (2008) adjusted two activation energies of the 1996 constants to other data. The constants of 1996 as adjusted by them, with
# the prefactors of 1996, miss the methanol share by about 10 points instead of 23, but the conversion by 4.6 instead of 3.3 (section R2). They are listed beside the seven laws and not counted among them.
#
# **What was known.** Slotboom et al. already compare the laws with their original constants on 234 runs, 140 of them Seidel's
# own, by a weighted sum of squares: Seidel 8.68, Vanden Bussche 18.7, Graaf 43.7 (in units of 10⁴; Table 5, p. 10). They
# remark that the original Seidel law "was perfectly predicting their dataset, but not the data added in this work" (p. 11), and
# they put this down to the size of the data set behind a set of constants. Their own route is to refit. Mbatha et al. (2023) fitted these forms to twenty runs of their own on another catalyst and found
# that Seidel's form fits very well (Table 9, p. 22). Bisotti et al. (2022) compared Graaf's law, their refit of it and the law of
# Vanden Bussche and Froment with four industrial cases whose feeds contain CO; their refit did best. This page asks a narrower question:
# constants as published, without a fit, on the CO2/H2 runs alone, and scored on where the converted CO2 goes.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.21-printed-rate-laws-co2-methanol-tube"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, NumJac and newton; here checks.check_jacobian and
# checks.observed_orders. scipy (in model.py): LSODA as the second route and for the fits.
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
BLUE, RED, PURPLE, GREEN = "#0072B2", "#D55E00", "#8E5AA8", "#009E73"


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<([^<>:]+):([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


def table(head, rows):
    """A Markdown table from strings."""
    display(Markdown("\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                               + ["| " + " | ".join(r) + " |" for r in rows])))

# %% [markdown]
# ## Background
#
# Methanol is made from CO2 and hydrogen over a copper, zinc oxide and alumina catalyst. Two reactions compete for the CO2:
#
# - the methanol reaction, CO2 + 3 H2 = CH3OH + H2O;
# - the reverse water gas shift ("the shift" below), CO2 + H2 = CO + H2O, which uses CO2 and hydrogen and makes CO.
#
# Some laws add a third route, CO + 2 H2 = CH3OH. A rate law gives the speed of each reaction from the temperature and the
# partial pressures. Two numbers describe a run: the conversion $X$, the fraction of the CO2 that reacts, and $S$, the share of
# the converted CO2 that becomes methanol. The rest, $1-S$, leaves as CO. The methanol yield is the product $XS$.
#
# A law that makes too much CO can still give a fair yield when it converts more CO2 than it should. The CO matters to the
# plant: it must be recycled or it is lost, and it changes the heat released. So the page scores $X$, $S$ and the yield apart.

# %% [markdown]
# ## The published model
#
# **The tube.** Slotboom et al. (p. 8, Eq. 42) treat their reactors as isothermal tubes in plug flow at constant pressure. Per
# mole of feed, with $W$ the catalyst mass passed and $F_0$ the feed flow,
#
# $$\frac{dn_i}{d(W/F_0)} = \sum_j \nu_{ij}\, r_j(f_1, \ldots, f_6, T), \qquad f_i = p\,\frac{n_i}{\sum_k n_k},$$
#
# where $n_i$ is the moles of species $i$, $\nu_{ij}$ its stoichiometric number in reaction $j$, $r_j$ the rate in mol/(s kg)
# and $f_i$ the fugacity in bar, here the partial pressure (ideal gas).
#
# **The rate laws.** In all laws the driving force ends at the same equilibrium; they differ in the rest.
#
# - *Family of Graaf* (Graaf et al. 1988, Eqs. 43 to 45; Henkel's two sets and Nestler et al. 2020, Eqs. 8 and 9, without the CO
#   route), with $D = (1+K_1 f_{CO}+K_2 f_{CO_2})(f_{H_2}^{1/2}+K_3 f_{H_2O})$:
#   $r_{meth} = k_1K_2[f_{CO_2}f_{H_2}^{3/2}-f_{CH_3OH}f_{H_2O}/(f_{H_2}^{3/2}K_{p,meth})]/D$ and
#   $r_{shift} = k_2K_2[f_{CO_2}f_{H_2}-f_{H_2O}f_{CO}/K_{p,shift}]/D$.
# - *Vanden Bussche and Froment (1996)*, Eq. 3 and Table 2 (p. 6): $r_{meth} \propto \beta^3$ and $r_{shift} \propto \beta$, where
#   $\beta$ falls steeply with the water content.
# - *Seidel et al. (2018)*, simplified law: the methanol rate goes with $\phi^2$ and the shift with $\phi/(1-\phi)$, where $\phi$ is the share
#   of the copper sites that the gas keeps reduced. The corrigendum (2020) replaces the shift factor $\phi(1-\phi)$
#   of the 2018 paper by $\phi/(1-\phi)$, adds a term $-0.1$ to $\phi$, and gives the two energies in $\phi$ as ten times the
#   printed ones. It says that Slotboom et al. had pointed out that information was missing.
# - *Slotboom et al. (2020)*, six parameters, Table 9 (p. 14). It was fitted to data that include these runs. It is shown as a yardstick
#   and not ranked.
#
# `model.py` holds the full expressions and every constant with its table. The constants were read from page images. Henkel (2011) and
# Graaf et al. (1990) were not read: their constants come from Tables 2 and 6 of Nestler et al. (2020).

# %%
LAWS, FREE, SIX = M.LAWS, M.FREE, M.SIX
SHORT = {"seidel": "Seidel", "henkel_berty": "Henkel, Berty", "henkel_fixed": "Henkel, fixed bed", "graaf1988": "Graaf 1988",
         "graaf1990": "Graaf 1990", "nestler": "Nestler", "bussche": "Vanden Bussche", "slotboom": "Slotboom (fitted)"}
table(["law", "catalyst of its data", "range of its data", "largest CO2/(CO + CO2)", "constants from"],
      [[q.label, q.catalyst, "not read" if q.T_range is None else
        f"{q.T_range[0]:.0f} to {q.T_range[1]:.0f} K, {q.p_range[0]:g} to {q.p_range[1]:g} bar",
        "not read" if q.T_range is None else f"{q.co2_share_max:g}", q.source] for q in [*LAWS.values(), M.ADJUSTED]])

# %% [markdown]
# The ranges are those of the data behind the constants: Seidel et al. (p. 134), Vanden Bussche and Froment (p. 5), Graaf et al.
# (Table 5, p. 3190), Mignard and Pritchard (p. 485, who claim up to 75 bar after the adjustment), and for Henkel and for the data of Park et al. behind Nestler's set the bars in Fig. 1 of Nestler et al. (p. 4, read by eye). Nestler et al.
# say that Henkel's set probably misses the effect of much water, because he measured only up to the CO2 shares in the table (p. 4), so
# a feed without CO lies outside his data. They call their own law "a working base" (p. 5). The runs below use a sixth catalyst, Johnson Matthey CP-488.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Flow in mL/min at 293 K and 1 bar (Slotboom et al., p. 2); beds of 31.6 mm in 6.35 mm tubes (Ljubljana) and of 0.28 m in a
# 3 mm tube (Twente) (p. 7); the apparent density of each bed (Table E.10); 50 ppm at the inlet for a species that is absent from the
# feed (p. 8); $R$ = 8.314 J/(mol K).
#
# **CHOSEN by the page.**
#
# - Ideal gas and the equilibrium constants that Vanden Bussche and Froment print (p. 5, from Graaf et al. 1986) for all laws in the base case. The table
#   of variants repeats the scores with fugacity coefficients and with the constants of the Seidel corrigendum.
# - Catalyst mass = apparent density times bed volume.
# - Scores are unweighted root mean squares (rms) in points, that is in per cent of the CO2 fed for $X$ and the yields and in per
#   cent of the converted CO2 for $S$.
# - "Cold" is a nominal temperature up to 220 °C (493 K), "hot" is 240 °C (513 K) and above.
# - The thresholds of the claims were set with planning values known. For the 83 Ljubljana runs one limit was set before their scores were
#   known: 6 points in $S$ for Seidel's law, from the eleven Twente runs. It was missed (the table by laboratory below).

# %% [markdown]
# ## The data
#
# Table E.10 of the Supporting Information of Slotboom et al. (pp. 16, 17) lists the 94 runs, numbered 141 to 234: temperature, pressure, flow, feed and exit
# composition. Runs 141 to 223 were made in Ljubljana, 224 to 234 at the University of Twente, on the same commercial catalyst. The conversion and the methanol share follow from Eqs. 53
# and 54 of the paper, which need the contraction of the gas, $\gamma$. The page takes $\gamma = 1/(1+2y_{CH_3OH})$, exact for these reactions, for the
# Ljubljana runs, and the printed two-digit $\gamma$ for the Twente runs, where it returns the values drawn in Figs. 5 and 6 of the paper. The other
# choices are scored below.

# %%
D = load_data("slotboom-2020-si-table-e10.csv", page=PAGE)
print(cite_data(load_meta("slotboom-2020-si-table-e10.csv", page=PAGE)))
CRIT = load_data("nist-webbook-critical-constants.csv", page=PAGE).iloc[:, 1:].to_numpy(float).T
PAR = load_data("slotboom-2020-figs9-10-parity.csv", page=PAGE)
PHI = load_data("seidel-2018-fig2-phi.csv", page=PAGE)
BASKET = load_data("graaf-1988-fig4-feed6.csv", page=PAGE)
CURVE = load_data("slotboom-2020-fig5-graaf-refit.csv", page=PAGE)
N, TC = D["N"].to_numpy(), D["T_C"].to_numpy(float)
RUNS, MEAS = M.runs_from_table(D), M.measured(D)
TWENTE, COLD, HOT = N >= 224, TC < 221, TC > 235
MIDDLE = ~COLD & ~HOT


def balance(gamma_from):
    """Relative gaps of carbon, hydrogen and oxygen between exit and feed, for one source of the contraction."""
    g = 1 / (1 + 2 * D["CH3OH"] / 100) if gamma_from == "stoichiometric" else D["gamma"]
    o = {c: (D[c] * g).to_numpy() for c in ("CO2", "CO", "H2", "CH3OH", "H2O")}
    i = {c: D[c].to_numpy() for c in ("CO2_in", "CO_in", "H2_in")}
    return np.stack([(o["CO2"] + o["CO"] + o["CH3OH"]) / (i["CO2_in"] + i["CO_in"]),
                     (o["H2"] + 2 * o["CH3OH"] + o["H2O"]) / i["H2_in"],
                     (2 * o["CO2"] + o["CO"] + o["CH3OH"] + o["H2O"]) / (2 * i["CO2_in"] + i["CO_in"])], -1) - 1


GAP = balance("stoichiometric")
worst = np.abs(GAP).max(1)
print(f"runs: {len(D)}; Ljubljana {np.sum(~TWENTE)}, Twente {np.sum(TWENTE)}; cold {COLD.sum()}, middle {MIDDLE.sum()}, hot {HOT.sum()}")
print(f"{RUNS.T.min():.1f} to {RUNS.T.max():.1f} K, {RUNS.p.min():g} to {RUNS.p.max():g} bar, CO2 in the feed {D['CO2_in'].min():g} to {D['CO2_in'].max():g} %, "
      f"catalyst {1e3 * (RUNS.wf * M.molar_flow(D['flow_mL_min']))[~TWENTE].min():.2f} to {1e3 * (RUNS.wf * M.molar_flow(D['flow_mL_min'])).max():.2f} g")
print("element balances off by more than 1 % (CHOSEN limit): "
      + "; ".join(f"run {n}: C {100 * a:+.1f}, H {100 * b:+.1f}, O {100 * c:+.1f} %" for n, (a, b, c) in zip(N, GAP) if max(abs(a), abs(b), abs(c)) > 0.01))
print(f"largest gap of the 83 Ljubljana runs: {100 * worst[~TWENTE].max():.2f} %")

# %% [markdown]
# All rows whose element balance is off by more than 1 % are Twente runs, where the paper takes the conversion "by the gas composition and the
# total outlet gas flow" (p. 7) and the methanol share from the CO in the gas.
#
# **Other files.** The measured and calculated exit compositions of the parity plots (Figs. 9 and 10 of Slotboom et al.) and the
# $\phi$ values of Seidel et al., Fig. 2, were read from vector graphics. The rates in Fig. 4 of Graaf et al. (1988) were digitised from a
# scan. Page `C2.4` rebuilds that paper and does not digitise this figure; the authors did not use this feed to estimate their constants (p. 3191). The critical constants for
# the fugacity variant are from the NIST WebBook.

# %% [markdown]
# ## PyMRM implementation
#
# All tubes of one law are solved as one system: the unknowns have the shape (cells, runs, 5 species), with the catalyst mass passed as the
# only space coordinate. First-order upwind convection (`construct_convflux_upwind`, `construct_div`) is assembled once per set of runs, `NumJac`
# gives the Jacobian of the rates cell by cell, and `newton` solves all runs together. The inlet fixes the feed; the outlet is convection only. The
# faces lie at $(i/n)^4$, because the first products slow some of the laws within a very short piece of bed. The unknowns are moles per 1000 moles of feed, so that they are not small
# against the step of `NumJac`.
#
# An ordinary differential equation solver does the same job, and for the fits it is the handier tool: LSODA integrates all 94 tubes of a law
# in one call. The page uses it as the second route and for the fits and variants.

# %%
CACHE = {}


def tubes(law, runs=None, **kw):
    """(X, S) of all runs of a law by LSODA; the plain base case is kept."""
    law = LAWS.get(law, law) if isinstance(law, str) else law
    key = (law.key, "crit" in kw, kw.get("keq", M.keq_graaf).__name__, tuple(np.ravel(kw.get("factors", 1.0))))
    if runs is None and key in CACHE and CACHE[key][0] == law:
        return CACHE[key][1]
    r = RUNS if runs is None else runs
    out = M.xs(M.tubes_lsoda(law, r, rtol=1e-9, atol=1e-12, **kw), r.feed)
    if runs is None:
        CACHE[key] = (law, out)
    return out


BANKS = {n: M.TubeBank(RUNS, n) for n in (100, 200, 400)}



def ladder(law, banks=None):
    """(X, S) of all runs from pymrm on 100, 200 and 400 cells; each grid starts from the one before. Also the profile on 200 cells."""
    out, start, keep = {}, None, None
    for n, b in (banks or BANKS).items():
        out[n] = M.xs(b.solve(law, start=start), RUNS.feed)
        start = b.profile
        keep = start if n == 200 else keep
    return out, keep


LADDER, PROFILE = {}, {}
for k in LAWS:
    LADDER[k], PROFILE[k] = ladder(LAWS[k])
CALC = {k: 2 * v[400] - v[200] for k, v in LADDER.items()}                                      # first order: Richardson
route_gap = max(np.abs(CALC[k] - tubes(k)).max() for k in LAWS)
print(f"pymrm {BANKS[400].shape}: {len(LAWS)} laws, three grids each; largest gap of X or S to LSODA {route_gap:.1e}; "
      f"(here {time.time() - T_START:.0f} s)")

# %%
# Check values: written before the page by a program that shares no code with it (data/check_values.meta.yaml).
def phi_rms(law, T=518.15):
    """Rms gap between phi of a print of Seidel's law and Fig. 2 of the 2018 paper, runs 1 to 79 (compositions of the parity plot)."""
    y = PAR[PAR["marker"] == "circle"].iloc[:79]
    f = [y[f"y_exp_{s}"].to_numpy(float) for s in M.SPECIES]
    return float(np.sqrt(np.mean((M.reduced_share(law.c, f, T) - PHI["phi_fig2"].to_numpy(float)[:79]) ** 2)))


def tube_ratio(crit=CRIT, runs=RUNS):
    """Methanol fraction at the exit with the authors' own law, ours over the value of their Fig. 10, run by run."""
    n = M.tubes_lsoda(LAWS["slotboom"], runs, crit=crit, rtol=1e-9, atol=1e-12)
    return (n / n.sum(1, keepdims=True))[:, M.M] / theirs["y_model_CH3OH"].to_numpy(float)


def basket(law, dT=0.0):
    """Rms gap in S (points) for the 18 runs of Graaf's mixed reactor (Fig. 4 of the 1988 paper, digitised)."""
    q = BASKET.to_numpy()[:, :4].astype(float)
    n = len(q)
    feed = np.tile([0.115, M.TRACE, 0.885, M.TRACE, M.TRACE, 0.0], (n, 1))
    r = M.Runs(np.full(n, 483.5 + dT), q[:, 0], feed, M.R * 298.15 / (q[:, 1] * 1e-3 * 1.013e5))
    return float(M.rms(M.xs(M.tank(law, r), feed)[:, 1] - q[:, 2] / q[:, 3]))


theirs = PAR[PAR["marker"] != "circle"]           # drawn in the order of the runs: 82 triangles, 12 squares
ADJ = M.ADJUSTED
OTHERS = [M.SEIDEL_2018, M.SEIDEL_SI, ADJ, *M.REFITTED.values(), M.BISOTTI]
comp = {f"WF_run{n}": RUNS.wf[n - 141] for n in (141, 224, 234)}
for name, f in (("", M.keq_graaf), ("_corrigendum", M.keq_corrigendum)):
    comp[f"Keq_CO2_493{name}"], comp[f"Keq_RWGS_493{name}"] = f(493.0)
gas = 40 * np.array([0.22, 0.012, 0.71, 0.022, 0.036, 0.0])
for q in [*LAWS.values(), *OTHERS]:
    rc, rb, ra = q.rates(gas, 493.0)
    comp[f"rate_methanol_{q.key}"], comp[f"rate_shift_{q.key}"] = rc + ra, rb
    c, s = tubes(q), tubes(q, crit=CRIT)
    comp[f"rms_X_{q.key}"], comp[f"rms_S_{q.key}"], comp[f"rms_Y_{q.key}"] = M.score(c, MEAS)[:3]
    comp[f"rms_S_cold_{q.key}"], comp[f"rms_S_hot_{q.key}"] = (M.score(c, MEAS, k)[1] for k in (COLD, HOT))
    comp[f"CO_share_cold_{q.key}"] = 100 * (1 - c[COLD, 1].mean())
    comp[f"rms_X_srk_{q.key}"], comp[f"rms_S_srk_{q.key}"] = M.score(s, MEAS)[:2]
    comp[f"rms_S_hot_srk_{q.key}"] = M.score(s, MEAS, HOT)[1]
    if q.key in LAWS:
        for n in (141, 162, 188, 217, 224, 229, 232):
            comp[f"X_run{n}_{q.key}"], comp[f"S_run{n}_{q.key}"] = c[n - 141]
        comp[f"basket_rms_S_{q.key}"] = basket(q)
for n in (162, 231):
    i = n - 141
    comp[f"equilibrium_X_run{n}"], comp[f"equilibrium_S_run{n}"] = M.xs(M.equilibrium(RUNS.T[i], RUNS.p[i], RUNS.feed[i]), RUNS.feed[i])
comp["CO_share_cold_measured"] = 100 * (1 - MEAS[COLD, 1].mean())
comp["tube_ratio_min"], comp["tube_ratio_max"] = tube_ratio().min(), tube_ratio().max()
SEI = LAWS["seidel"]
for name, q in (("corrigendum", SEI), ("2018energies", M.SEIDEL_SI), ("2018print", M.SEIDEL_2018), ("no_offset", SEI.edited(offset=0.0))):
    comp[f"phi_rms_{name}"] = phi_rms(q)


def after_fit(law, factors, groups, pool):
    """Rms gap of both yields (points) over `pool` without the runs of the fit, for each set of factors; nan where there is none."""
    ok = np.isfinite(factors).all(1)
    out = np.full(len(groups), np.nan)
    pool = np.asarray(pool)
    f = np.repeat(factors[ok], len(pool), 0)
    q = tubes(law, RUNS.take(np.tile(pool, ok.sum())), factors=f).reshape(ok.sum(), len(pool), 2)
    for j, g in enumerate(np.flatnonzero(ok)):
        rest = ~np.isin(pool, groups[g])
        out[g] = M.yield_error(q[j][rest], MEAS[pool][rest])
    return out


LJ, TW = np.flatnonzero(~TWENTE), np.flatnonzero(TWENTE)
PAIRS = {"159_162": [18, 21], "171_175": [30, 34], "194_197": [53, 56], "225_229": [84, 88]}      # positions of these runs
FACT, FITTED = {}, {}
for k in FREE:
    FACT[k] = M.calibrate_groups(LAWS[k], RUNS, MEAS, list(PAIRS.values()))
    FITTED[k] = after_fit(LAWS[k], FACT[k], list(PAIRS.values()), LJ)
    if k in SIX:
        for j, name in ((0, "159_162"), (3, "225_229")):
            comp[f"factor_methanol_{name}_{k}"], comp[f"factor_shift_{name}_{k}"] = FACT[k][j]
            comp[f"yield_error_{name}_{k}"] = FITTED[k][j]
dev = assert_check_values(comp, page=PAGE)

# %% [markdown]
# The check values come from another program with its own transcription of the laws. The rows of single runs were computed there with Radau, one
# tube at a time; here they are met by the page's LSODA route, to which the pymrm solution is compared in the cell above. The scores and the fits come from LSODA in both programs, so there the
# check covers the transcription, the set-up of the runs and the fitting, not the integrator.

# %% [markdown]
# ## Results
#
# ### R1. Are these the authors' tubes, and which Seidel law is the right one?

# %%
ratio = tube_ratio()
map_gap = float(np.abs(theirs[[f"y_exp_{s}" for s in M.SPECIES]].to_numpy(float) - D[["CO2", "CO", "H2", "CH3OH", "H2O", "N2"]].to_numpy(float) / 100).max())
say("""With the authors' own law and fugacity coefficients the page's tubes give the methanol fraction that the authors calculated (their Fig. 10)
to a ratio of <<a:.3f>> to <<b:.3f>> over all 94 runs. The measured compositions drawn in Figs. 9 and 10 equal Table E.10 run by run (largest gap <<g:.0e>>).

The 2018 paper of Seidel et al. draws $\\phi$ for its own experiments (Fig. 2, p. 135). With the compositions of experiments 1 to 79 and a
temperature of 518 K (the middle of their range; the temperature of each run is not used) the prints of the law give:""",
    a=ratio.min(), b=ratio.max(), g=map_gap)
SEIDELS = [("corrigendum of 2020", SEI), ("sites of 2020, energies of 2018 (SI Table B.4 of Slotboom et al.)", M.SEIDEL_SI),
           ("energies of 2020 without the term -0.1", SEI.edited(offset=0.0)), ("print of 2018", M.SEIDEL_2018)]
table(["print of the law", "rms gap in $\\phi$, Fig. 2", "rms $X$, 94 runs", "rms $S$, 94 runs", "rms yield"],
      [[n, f"{phi_rms(q):.4f}"] + [f"{v:.2f}" for v in M.score(tubes(q), MEAS)[:3]] for n, q in SEIDELS])

# %% [markdown]
# So the calculations of 2018 used the corrigendum's constants, as its authors state ("The correct model equations used for all calculations"), and the
# corrigendum changes the result here: its site factors improve the methanol share, its energies the conversion. Slotboom et al. already had the corrected site
# factors from the author (p. 4), but their table of original constants lists the energies of the 2018 print.
#
# ### R2. The scoreboard

# %%
SC = {k: M.score(CALC[k], MEAS) for k in LAWS}
SRK = {k: M.score(tubes(k, crit=CRIT), MEAS) for k in LAWS}
SHOW, NAMES = {**CALC, "adjusted": tubes(ADJ)}, {**LAWS, "adjusted": ADJ}          # the adjusted set by LSODA
SC["adjusted"] = M.score(SHOW["adjusted"], MEAS)
SHORT["adjusted"] = "Vanden Bussche, adjusted"
order = sorted(FREE, key=lambda k: SC[k][1]) + ["adjusted", "slotboom"]
table(["law, rms in points over 94 runs", "conversion $X$", "methanol share $S$", "$S$, cold (35)", "$S$, middle (15)", "$S$, hot (44)", "methanol yield", "$S$ Ljubljana (83)", "$S$ Twente (11)",
       "mean CO share, cold runs"],
      [[NAMES[k].label] + [f"{v:.1f}" for v in (SC[k][0], SC[k][1], *(M.score(SHOW[k], MEAS, w)[1] for w in (COLD, MIDDLE, HOT)), SC[k][2],
                                             *(M.score(SHOW[k], MEAS, w)[1] for w in (~TWENTE, TWENTE)), 100 * (1 - SHOW[k][COLD, 1].mean()))] for k in order]
      + [["measured"] + [""] * 8 + [f"{100 * (1 - MEAS[COLD, 1].mean()):.1f}"]])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
nom = np.array([210, 220, 230, 240, 250, 260])
mean = lambda s: np.array([100 * s[~TWENTE & (TC == t)].mean() for t in nom])
a = ax[0]
a.axvspan(449, 495, color="0.93", zorder=0)
a.plot(RUNS.T[~TWENTE], 100 * MEAS[~TWENTE, 1], "o", ms=4, color="0.6", label="measured, Ljubljana (83)")
a.plot(RUNS.T[TWENTE], 100 * MEAS[TWENTE, 1], "D", ms=5, mfc="white", mec="0.2", label="measured, Twente (11)")
a.plot(nom + 273.15, mean(MEAS[:, 1]), "-", color="0.25", lw=2.5, label="mean of the measured")
for k, col, sty in (("seidel", BLUE, "-"), ("slotboom", GREEN, "--"), ("nestler", PURPLE, "-"), ("bussche", RED, "-")):
    a.plot(nom + 273.15, mean(CALC[k][:, 1]), sty, color=col, lw=2, marker="s", ms=4, label=SHORT[k])
a.set(xlabel="temperature, K", ylabel="share of the converted CO2 that becomes methanol, %", ylim=(0, 100), xlim=(449, 536),
      title="Lines: means over the Ljubljana runs")
a.legend(fontsize=8, loc="lower left", ncol=2)
a = ax[1]
col = {"seidel": BLUE, "slotboom": GREEN, "nestler": PURPLE, "bussche": RED}
for i, k in enumerate(order[::-1]):
    a.barh(i, SC[k][1], color=col.get(k, "0.65"), height=0.65, hatch={"slotboom": "//", "adjusted": ".."}.get(k), edgecolor="white")
    a.text(SC[k][1] + 0.3, i, f"{SC[k][1]:.1f}", va="center", fontsize=9)
a.set_yticks(range(len(order)), [SHORT[k] for k in order[::-1]])
a.set(xlabel="rms error of the methanol share, points", xlim=(0, 26), title="All 94 runs")
a.grid(axis="y", visible=False)
fig.tight_layout()
plt.show()

# %% [markdown]
# *Left: measured methanol share of all runs and, as lines, the mean over the 83 Ljubljana runs at each temperature, measured and
# calculated for the same runs. The shaded part, below 495 K, is where the constants of Vanden Bussche and Froment (1996) and of Nestler et al. (2020) make too much CO. Right:
# the scores. The two bars at the bottom are not among the seven laws: the constants of 1996 as adjusted in 2008 (dots) and the law fitted to these runs (stripes).*

# %%
cold = {k: 100 * (1 - CALC[k][COLD, 1].mean()) for k in LAWS}
over = {k: int(np.sum(MEAS[COLD, 1] - CALC[k][COLD, 1] > 0.15)) for k in ("bussche", "nestler")}
say("""**The split differs, the yield does not.** For five laws (Graaf's two sets, Seidel, Vanden Bussche, Nestler) the rms error of the methanol yield lies between <<y0:.1f>>
and <<y1:.1f>> points, against <<yf:.1f>> for the fitted law, while their error in the methanol share runs from <<s0:.1f>> to <<s1:.1f>> points.

**The window.** In the <<nc:d>> cold runs the constants of 1996 send <<vb:.0f>> % and those of Nestler et al. <<ne:.0f>> % of the converted CO2 to CO, against <<me:.1f>> % measured
(means over the runs); the methanol share is more than 15 points too low in <<ov:d>> and <<on:d>> of them. In the <<nh:d>> hot runs their errors are <<hv:.1f>> and <<hn:.1f>> points and
Seidel's <<hs:.1f>>. There the gas is closer to equilibrium, which is the same for all laws. At 503 K the errors lie in between (table).

**Compared with the paper.** On 234 runs and with weighted squares Slotboom et al. put the constants of 1996 before Graaf's of 1988 (Table 5). In the methanol share of the 94 runs
it is the other way round (<<s1:.1f>> against <<g:.1f>> points), so the order depends on what is scored and on which runs.""",
    y0=min(SC[k][2] for k in FREE), y1=sorted(SC[k][2] for k in FREE)[4], yf=SC["slotboom"][2], s0=SC["seidel"][1], s1=SC["bussche"][1], g=SC["graaf1988"][1],
    nc=int(COLD.sum()), nh=int(HOT.sum()), vb=cold["bussche"], ne=cold["nestler"], me=100 * (1 - MEAS[COLD, 1].mean()), ov=over["bussche"], on=over["nestler"],
    hv=M.score(CALC["bussche"], MEAS, HOT)[1], hn=M.score(CALC["nestler"], MEAS, HOT)[1], hs=M.score(CALC["seidel"], MEAS, HOT)[1])

# %%
def pivoted(T0=501.57):
    """The 1996 law with the two energies of 2008 changed about T0, so that both rate constants keep their fitted value there."""
    a, e = LAWS["bussche"].c["k5"]
    b, g = LAWS["bussche"].c["k1"]
    return LAWS["bussche"].edited(k5=(a * np.exp((e - 40000.0) / (M.R * T0)), 40000.0), k1=(b * np.exp((g + 98084.0) / (M.R * T0)), -98084.0))


lev = [M._arr(ADJ.c[n], 501.57) / M._arr(LAWS["bussche"].c[n], 501.57) for n in ("k5", "k1")]
SC_PIV = M.score(tubes(pivoted()), MEAS)
adj_cold = 100 * (1 - SHOW["adjusted"][COLD, 1].mean())
say("""**The adjusted constants of 1996.** Mignard and Pritchard (2008, p. 485) raised the energy in the methanol rate from 36,696 to 40,000 and that of the shift from 94,765 to 98,084 J/mol,
because the law did not match the data of Klier et al. (1982) at 225 and 235 °C. Here the adjusted set misses the methanol share by <<s:.1f>> points (cold runs <<sc:.1f>>, hot runs <<sh:.1f>>) and sends <<co:.0f>> % of the
converted CO2 to CO in the cold runs; its conversion is off by <<x:.1f>> points and on average <<b:.1f>> points too high.

Each new energy lies within the 95 % interval that the 1996 paper prints for it, the second one at its limit. That does not make the change small. The appendix does not mention the prefactors; with those of 1996 kept, as done here, the methanol
constant becomes <<m:.1f>> times and the shift constant <<w:.2f>> times as large at 501.57 K, where the 1996 paper gives their fitted values with intervals of about 7 and 2.4 % (Table 1, p. 6). If the same two energies are changed
around that temperature, so that the fitted values stay, the error in the methanol share is <<p:.1f>> points, against <<o:.1f>> without a change. So the gain comes from the changed level of the two rates.""",
    s=SC["adjusted"][1], sc=M.score(SHOW["adjusted"], MEAS, COLD)[1], sh=M.score(SHOW["adjusted"], MEAS, HOT)[1], co=adj_cold, x=SC["adjusted"][0], b=100 * (SHOW["adjusted"] - MEAS)[:, 0].mean(),
    m=lev[0], w=lev[1], p=SC_PIV[1], o=SC["bussche"][1])

# %% [markdown]
# ### R3. Each law inside its own range
#
# A law should be judged where its authors measured. The table keeps, for each law, the runs inside the temperature and pressure range of its data
# (within 0.5 K), and scores the law and Seidel's on the same runs. The CO2 share of the feed is not part of this selection.

# %%
rows, inside_n, own = [], {}, {}
for k in order:
    q = NAMES[k]
    if q.T_range is None or q.fitted_here:
        continue
    k_in = (RUNS.T >= q.T_range[0] - 0.5) & (RUNS.T <= q.T_range[1] + 0.5) & (RUNS.p >= q.p_range[0]) & (RUNS.p <= q.p_range[1])
    inside_n[k], own[k] = int(k_in.sum()), M.score(SHOW[k], MEAS, k_in)
    rows.append([q.label, f"{k_in.sum()}", f"{own[k][0]:.1f}", f"{own[k][1]:.1f}", f"{M.score(CALC['seidel'], MEAS, k_in)[1]:.1f}"])
table(["law", "runs inside", "rms $X$", "rms $S$", "rms $S$ of Seidel's law on these runs"], rows)

# %% [markdown]
# The set of 1996 covers nearly all runs (180 to 280 °C, 15 to 51 bar, feeds without CO included), so its error is not one of
# extrapolation in these variables. Why it differs, by the catalyst or by the law, is not established here. Statements about this law on this page are about the constants of the
# 1996 paper unless the adjusted set is named. Seidel's law, by contrast, is
# extrapolated in all cold runs: his data start at 503 K.
#
# ### R4. How far do the runs themselves agree?
#
# Both laboratories measured at 40 bar at the same five nominal temperatures, with different flows and feeds. To compare them, the fitted law serves
# as the ruler: the table lists the measured share minus the share of that law, Twente minus Ljubljana.

# %%
def lab_gap(law=None):
    """Difference of the methanol share between the laboratories at 40 bar (points), corrected with a law or raw."""
    d = MEAS[:, 1] - (0 if law is None else tubes(law)[:, 1])
    out = []
    for i in TW[RUNS.p[TW] == 40]:
        j = np.flatnonzero(~TWENTE & (RUNS.p == 40) & (np.abs(TC - TC[i]) < 1.0))
        if len(j) == 1:
            out.append((TC[j[0]], 100 * (d[i] - d[j[0]])))
    return np.array(out)


g_fit, g_raw = lab_gap("slotboom"), lab_gap()
table(["nominal temperature, °C"] + [f"{t:.0f}" for t in g_fit[:, 0]],
      [["Twente minus Ljubljana, corrected, points"] + [f"{v:+.1f}" for v in g_fit[:, 1]], ["raw difference, points"] + [f"{v:+.1f}" for v in g_raw[:, 1]]])

# %% [markdown]
# The sign changes with temperature and the size reaches about 12 points. So the table of scores does not rank laws that differ by a few points.
# Whether the disagreement comes from the measurement, the bed or the state of the catalyst is not established.
#
# ### R5. What the choices of the page change

# %%
VAR = [("base case", {}, {}, "base"), ("fugacity coefficients (SRK)", {}, {"crit": CRIT}, "base"), ("equilibrium constants of the corrigendum", {}, {"keq": M.keq_corrigendum}, "base"),
       ("both", {}, {"crit": CRIT, "keq": M.keq_corrigendum}, "base"), ("catalyst per flow + 10 %", {"wf": 1.1}, {}, "base"), ("catalyst per flow - 10 %", {"wf": 0.9}, {}, "base"),
       ("temperature + 3 K", {"dT": 3.0}, {}, "base"), ("temperature - 3 K", {"dT": -3.0}, {}, "base"), ("1 ppm CO in the feed", {"trace_co": 1e-6}, {}, "base"),
       ("500 ppm CO in the feed", {"trace_co": 5e-4}, {}, "base"), ("flow at 273.15 K", {"T_flow": 273.15}, {}, "base"), ("measured with the printed contraction", {}, {}, "printed"),
       ("measured with 1/(1 + 2y) for all runs", {}, {}, "stoichiometric"), ("measured with the carbon balance", {}, {}, "carbon")]


def variants(laws):
    """rms S of the laws in every variant (rows)."""
    out = []
    for _, change, kw, gamma in VAR:
        r = RUNS.varied(**change) if change else None
        m = M.measured(D, gamma)
        out.append([M.score(tubes(q, r, **kw), m)[1] for q in laws])
    return np.array(out)


VS = variants([LAWS[k] for k in FREE] + [ADJ])
table(["variant, rms $S$ in points"] + [SHORT[k] for k in (*FREE, "adjusted")], [[v[0]] + [f"{x:.1f}" for x in row] for v, row in zip(VAR, VS)])
first_by = (VS[:, 1:].min(1) - VS[:, 0])                       # lead of Seidel's law over the next one
SERIES = [np.arange(s - 141, e - 140) for s, e in ((141, 146), (147, 152), (153, 158), (159, 164), (165, 170), (171, 176), (177, 182), (183, 188), (189, 193),
                                                   (194, 199), (200, 205), (206, 211), (212, 217), (218, 223), (224, 231))]


def series_lead(seidel=SEI):
    """Lead of Seidel's law in rms S over the next law, for each temperature series."""
    c = [tubes(q)[:, 1] for q in (seidel, *(LAWS[k] for k in SIX), ADJ)]
    e = np.array([[M.rms(v[s] - MEAS[s, 1]) for v in c] for s in SERIES])
    return e[:, 1:].min(1) - e[:, 0]


lead = series_lead()
say("""Among the seven laws and the adjusted set, Seidel's law has the smallest error in the methanol share in <<n:d>> of <<m:d>> variants, by <<a:.1f>> to <<b:.1f>> points, and in <<k:d>> of the
<<l:d>> temperature series (lead by series below; a negative lead means that another set is closer).""",
    n=int((first_by > 0).sum()), m=len(VAR), a=first_by.min(), b=first_by.max(), k=int((lead > 0).sum()), l=len(SERIES))
print("lead by series (first run):", ", ".join(f"{N[s[0]]}: {v:+.1f}" for s, v in zip(SERIES, lead)))

# %% [markdown]
# ### R6. One factor per reaction, from two runs
#
# The simplest repair keeps the law and multiplies its methanol rates by one factor and its shift rate by another. Two runs give four measured
# numbers for the two factors. First, three pairs of Ljubljana runs (one at 210 °C, one at 240 or 250 °C, 50 bar) and one pair of the Twente
# tube (runs 225 and 229, 189 and 230 °C) are fitted, and each law is scored on the other Ljubljana runs. The score here is the rms error of both yields, methanol and CO.

# %%
PRINTED = {k: M.yield_error(tubes(k)[LJ], MEAS[LJ]) for k in FREE}
table(["rms of both yields, points", "as printed"] + ["runs " + p.replace("_", " and ") for p in PAIRS] + ["factors from 159 and 162", "factors from 225 and 229"],
      [[SHORT[k], f"{PRINTED[k]:.2f}"] + [f"{v:.2f}" for v in FITTED[k]] + [f"{FACT[k][j][0]:.2f}, {FACT[k][j][1]:.2f}" for j in (0, 3)] for k in FREE])
STARTS = [s[0] for s in SERIES[:-1]]
SCAN = {}
for hot in (230, 240, 260):
    groups = [[s, next(i for i in ser if TC[i] == hot)] for s, ser in zip(STARTS, SERIES)]
    for k in SIX:
        f = M.calibrate_groups(LAWS[k], RUNS, MEAS, groups)
        SCAN[hot, k] = (after_fit(LAWS[k], f, groups, LJ), after_fit(LAWS[k], f, groups, TW), f)
PRINTED_TW = {k: M.yield_error(tubes(k)[TW], MEAS[TW]) for k in FREE}
OWN_TW = M.calibrate_groups(LAWS["bussche"], RUNS, MEAS, [TW])


def tally(hot, column=0, ref=None):
    """Fits that do better than the printed constants, fits that leave a factor open, and the median error per law."""
    ref = PRINTED if ref is None else ref
    e = {k: SCAN[hot, k][column] for k in SIX}
    return (sum(int(np.sum(e[k] < ref[k])) for k in SIX), sum(int(np.isnan(e[k]).sum()) for k in SIX), {k: float(np.nanmedian(e[k])) for k in SIX})


b230, o230, m230 = tally(230)
b240, o240, m240 = tally(240)
b260, o260, m260 = tally(260)
bT, oT, mT = tally(240, 1, PRINTED_TW)
n_fit = len(STARTS) * len(SIX)
table(["median over 14 series, points", "as printed, Ljubljana", "fit at the lowest temperature and 230 °C", "same, 240 °C", "same, 260 °C", "as printed, Twente", "Ljubljana factors (240 °C) on the Twente runs"],
      [[SHORT[k], f"{PRINTED[k]:.2f}", f"{m230[k]:.2f}", f"{m240[k]:.2f}", f"{m260[k]:.2f}", f"{PRINTED_TW[k]:.2f}", f"{mT[k]:.2f}"] for k in SIX])
say("""**In the same reactor it works, with the right two runs.** Every temperature series of the Ljubljana data was used once: its lowest temperature (210 °C, in one
series 220 °C) with its run at 240 °C. For the six laws other than Seidel's, <<b:d>> of <<n:d>> such fits do better on the other 81 runs than the printed constants, and the medians
lie between <<m0:.1f>> and <<m1:.1f>> points, about where Seidel's law stands as printed (<<se:.2f>>). In <<o:d>> fits a factor stays open: these are series at the lowest flow, where the hotter run is close to equilibrium and holds
no rate. With 230 °C for the hotter run the count is <<b0:d>> of <<n:d>> with <<o0:d>> open fits, with 260 °C it falls to <<b2:d>>.

**From another reactor it works in part.** The Twente pair brings the six laws to <<t0:.1f>> to <<t1:.1f>> points on the Ljubljana runs, better than printed
(<<p0:.1f>> to <<p1:.1f>>) but for every law worse than each of the three pairs from the reactor itself (<<w0:.1f>> to <<w1:.1f>>). The catalyst is the same; why the factors differ is not established.""",
    b=b240, n=n_fit, m0=min(m240.values()), m1=max(m240.values()), se=PRINTED["seidel"], o=o240, b0=b230, o0=o230, b2=b260, t0=min(FITTED[k][3] for k in SIX), t1=max(FITTED[k][3] for k in SIX),
    p0=min(PRINTED[k] for k in SIX), p1=max(PRINTED[k] for k in SIX), w0=min(min(FITTED[k][:3]) for k in SIX), w1=max(max(FITTED[k][:3]) for k in SIX))

# %% [markdown]
# The pair of the Twente tube was picked in planning with the outcome known. The scan over all series was not.
#
# ### R7. Sets refitted by others, and a second reactor
#
# For this catalyst the refitted constants of the Supporting Information (Tables B.2 to B.4) are the practical alternative. They were fitted to 234 runs that include these
# 94, so their scores are no test. The last row is the set of Bisotti et al. (2022, Table 7); the data behind it are described in another paper of theirs that was not
# read, so it may or may not have seen these runs.

# %%
REF = {q.key: M.score(tubes(q), MEAS) for q in OTHERS[3:]}
table(["refitted set, rms in points", "$X$", "$S$", "$S$, cold", "$S$, hot", "methanol yield"],
      [[q.label] + [f"{v:.1f}" for v in (*REF[q.key][:2], M.score(tubes(q), MEAS, COLD)[1], M.score(tubes(q), MEAS, HOT)[1], REF[q.key][2])] for q in OTHERS[3:]])


def curve_gap(law, dT=0.0):
    """Rms gap (points) between the methanol share of a law in the tube of Fig. 5 and the curve that the paper draws there."""
    T = CURVE["T_K"].to_numpy(float) + dT
    n = len(T)
    feed = M.make_feed(np.full(n, 0.25), 0.0, 0.75)
    r = M.Runs(T, np.full(n, 40.0), feed, np.full(n, 1.54e-3 / M.molar_flow(100.0)))
    return float(M.rms(tubes(law, r, crit=CRIT)[:, 1] - CURVE["S"].to_numpy(float)))


GR = M.REFITTED["graaf_refit"]
GR_PRINT = GR.edited(k2=(3.590e10, -116900.0))
gap_b, gap_B = curve_gap(GR), curve_gap(GR_PRINT)
BAS = {k: comp[f"basket_rms_S_{k}"] for k in LAWS}
say("""**A misprint to know before you copy Table B.2.** It prints the energy of the shift constant twice: as B = -116900 J/mol and as b = 14380 K, which is
-119560 J/mol. With the second the page meets the refitted Graaf curve of Fig. 5 within <<b:.1f>> points of methanol share (rms), with the first it misses it by <<B:.1f>> points.

**A second reactor.** In Graaf's mixed reactor (483.5 K, 11.5 % CO2 in hydrogen, 18 digitised runs, another catalyst) the corrected Seidel law misses the methanol share by <<s:.0f>> points, the constants of 1996 by
<<v:.0f>> and those of Nestler et al. by <<n:.0f>>: the order of these three is the same, but Seidel's law is much less close than in the tubes, and Graaf's own set (<<g:.0f>> points) and Henkel's fixed-bed set (<<h:.0f>>) are closer.""",
    b=gap_b, B=gap_B, s=BAS["seidel"], v=BAS["bussche"], n=BAS["nestler"], g=BAS["graaf1988"], h=BAS["henkel_fixed"])

# %%
fig, a = plt.subplots(figsize=(7.2, 3.8))
z = np.linspace(0, 1, 201) ** 4
zc = 100 * 0.5 * (z[1:] + z[:-1])
i = 162 - 141
for k, col in (("seidel", BLUE), ("bussche", RED)):
    u = PROFILE[k][:, i] / 1000 / RUNS.feed[i, 0]
    a.plot(zc, 100 * u[:, M.M], "-", color=col, lw=2, label=f"{SHORT[k]}: CO2 to methanol")
    a.plot(zc, 100 * u[:, M.CO], "--", color=col, lw=2, label=f"{SHORT[k]}: CO2 to CO")
y = 100 * M.yields(MEAS[i])
a.plot(100, y[0], "o", color="k", ms=7, label="measured, methanol", clip_on=False)
a.plot(100, y[1], "D", mfc="white", mec="k", ms=7, label="measured, CO", clip_on=False)
a.set(xlabel="catalyst passed, % of the bed", ylabel="% of the CO2 fed", xlim=(0, 100), title="Run 162: 513 K, 50 bar (pymrm, 200 cells)")
a.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.03, 1))
fig.tight_layout()
plt.show()

# %% [markdown]
# *Along the bed of one hot run. With the constants of 1996 the CO reaches its largest amount early in the bed and is then partly used up again while methanol
# forms; with Seidel's law the maximum comes later and is lower. At the exit the two laws are close to each other, so an exit measurement at this condition hardly tells them apart.*

# %% [markdown]
# ## Validation
#
# - Order of convergence: for each law, the largest change of $X$ and of $S$ over the 94 runs between grids of 100, 200 and 400 cells. First order is expected of upwind convection.
# - The extrapolated pymrm solution against LSODA (the two share the rate functions, not the discretisation).
# - The rates themselves against the check values of a separate transcription (above).
# - At vanishing conversion the family of Graaf has the closed form $S_0 = 1/[1+k_2/(k_1 f_{H_2}^{1/2})]$ for a feed of CO2 and hydrogen.
# - A very long tube against the root of the two equilibrium equations, which contain no rate.
# - Element balances of the pymrm solution hold by construction and are labelled structural.

# %%
def ladder_orders(ladder):
    """Observed orders of X and S for one law from three grids, on the largest change over the runs, and the finest change."""
    d1, d2 = (np.abs(ladder[a] - ladder[b]).max(0) for a, b in ((100, 200), (200, 400)))
    return np.log2(d1 / d2), d2.min()


ORD = {k: ladder_orders(v) for k, v in LADDER.items()}
probe = observed_orders(lambda n: LADDER["seidel"][n][21, 1], (100, 200, 400))["orders"][0]
table(["law", "order of $X$", "order of $S$"], [[SHORT[k], f"{o[0]:.2f}", f"{o[1]:.2f}"] for k, (o, _) in ORD.items()])
i451 = 83                                                      # run 224, the coldest


def zero_conversion(k2=1.0):
    """Largest gap between the closed form S0 and the tube with 1e-4 of the catalyst, over the five sets of Graaf's form."""
    feed = np.array([[0.25, 0, 0.75, 0, 0, 0.0]])
    r = M.Runs(RUNS.T[[i451]], RUNS.p[[i451]], feed, 1e-4 * RUNS.wf[[i451]])
    gaps = []
    for k in ("graaf1988", "graaf1990", "henkel_berty", "henkel_fixed", "nestler"):
        c, T = LAWS[k].c, r.T[0]
        a, b = (M._arr(c[n], T) for n in ("k1", "k2"))
        s0 = 1 / (1 + k2 * b / (a * np.sqrt(c["unit"] * r.p[0] * 0.75)))
        gaps.append(abs(M.xs(M.tubes_lsoda(LAWS[k], r, atol=1e-16, rtol=1e-10), feed)[0, 1] - s0))
    return max(gaps)


def long_tube(keq=M.keq_graaf):
    """Largest gap in moles between tubes with 1e4 times the catalyst and the equilibrium roots, four runs, all laws."""
    k = [21, 61, 88, 91]
    r = RUNS.take(k).varied(wf=1e4)
    eq = np.array([M.equilibrium(r.T[j], r.p[j], r.feed[j], keq=keq) for j in range(len(k))])
    return max(np.abs(M.tubes_lsoda(q, r) - eq).max() for q in LAWS.values())


def jacobian_error(other=None):
    """Largest relative error of the Jacobian of the pymrm residual against central differences, all laws, 10 cells and 4 runs."""
    b = M.TubeBank(RUNS.take([0, 21, 76, 88]), 10)
    u = np.broadcast_to(b.inlet, b.shape) + np.array([-20.0, 9.0, -42.0, 11.0, 20.0]) * np.linspace(0.3, 1, 10)[:, None, None]
    f = (lambda q: lambda v: b.residual(v, q)) if other is None else (lambda q: lambda v: (b.residual(v, q)[0], b.residual(v, other)[1]))
    return max(check_jacobian(f(q), u.ravel())["max_rel_error"] for q in LAWS.values())


def atoms(bank, law):
    """Largest relative gap of C, H and O between exit and feed of the pymrm solution."""
    E = np.array([[1, 1, 0, 1, 0, 0], [0, 0, 2, 4, 2, 0], [2, 1, 0, 1, 1, 0]], float)
    return float(np.abs((bank.solve(law) @ E.T) / (RUNS.feed @ E.T) - 1).max())


s0_gap, eq_gap, jac_err, atom_gap = zero_conversion(), long_tube(), jacobian_error(), atoms(BANKS[100], SEI)
o_all = np.array([o for o, _ in ORD.values()])
finest = min(f for _, f in ORD.values())
print(f"orders {o_all.min():.3f} to {o_all.max():.3f}; order of S of run 162 with Seidel's law by checks.observed_orders {probe:.2f}")
print("pymrm against LSODA below 1e-5 (here %.1e); S0 below 1e-4 (here %.1e); long tube below 1e-5 (here %.1e); Jacobian below 2e-3 (here %.1e); "
      "elements below 1e-9 (here %.1e)" % (route_gap, s0_gap, eq_gap, jac_err, atom_gap))

# %%
# Claims. value: held to its tolerance by CI; bound and exact: checked here.
CH = "planning values were known when this limit was set"
hot_s = {(k, g): M.score(CALC[k] if g == "ideal" else tubes(k, crit=CRIT), MEAS, HOT)[1] for k in ("seidel", "nestler", "bussche") for g in ("ideal", "srk")}
claims.bound("k1_tube_ratio_min", ratio.min(), min=0.94, basis="chosen", note=CH)
claims.bound("k1_tube_ratio_max", ratio.max(), max=1.03, basis="chosen", note=CH)
claims.bound("k1_run_order_gap", map_gap, max=1e-4, basis="chosen", note="half a unit of the printed table is 5e-5")
claims.bound("k2_phi_rms", phi_rms(SEI), max=0.005, basis="chosen", note=CH)
for k in LAWS:
    for j, q in enumerate("XSY"):
        claims.value(f"k3_{q}_{k}", SC[k][j], rtol=0.005, unit="points")
claims.bound("k3_seidel_S_ideal", SC["seidel"][1], max=8.0, basis="chosen", note=CH)
claims.bound("k3_seidel_S_srk", SRK["seidel"][1], max=8.0, basis="chosen", note=CH)
claims.bound("k3_seidel_X_ideal", SC["seidel"][0], max=4.0, basis="chosen", note=CH)
claims.bound("k3_seidel_X_srk", SRK["seidel"][0], max=4.0, basis="chosen", note=CH)
claims.bound("k3_gap_ideal", min(SC[k][1] for k in SIX) - SC["seidel"][1], min=2.0, basis="chosen", note=CH)
claims.bound("k3_gap_srk", min(SRK[k][1] for k in SIX) - SRK["seidel"][1], min=2.0, basis="chosen", note=CH)
claims.bound("k3_yield_five_max", sorted(SC[k][2] for k in FREE)[4], max=3.0, basis="chosen", note=CH)
claims.count("k3_variants_seidel_first", first_by, 0.0, min_margin=0.5)
claims.count("k3_series_seidel_first", lead, 0.0, min_margin=0.05)
claims.bound("k4_share_bussche", cold["bussche"] / 100, min=0.50, basis="chosen", note=CH)
claims.bound("k4_share_nestler", cold["nestler"] / 100, min=0.50, basis="chosen", note=CH)
claims.bound("k4_share_measured", 1 - MEAS[COLD, 1].mean(), max=0.35, basis="chosen", note=CH)
for (k, g), v in hot_s.items():
    claims.bound(f"k4_hot_S_{k}_{g}", v, max=8.0, basis="chosen", note=CH)
claims.count("k4_low_bussche", MEAS[COLD, 1] - CALC["bussche"][COLD, 1], 0.15, min_margin=5e-4)
claims.count("k4_low_nestler", MEAS[COLD, 1] - CALC["nestler"][COLD, 1], 0.15, min_margin=5e-4)
for j, name in enumerate(("159_162", "171_175", "194_197")):
    claims.bound(f"k5_own_pair_{name}", max(FITTED[k][j] for k in SIX), max=2.6, basis="chosen", note=CH)
claims.bound("k5_printed_min", min(PRINTED[k] for k in SIX), min=3.0, basis="chosen", note=CH)
claims.value("k5_printed_max", max(PRINTED[k] for k in SIX), rtol=0.005, unit="points")
claims.value("k5_printed_seidel", PRINTED["seidel"], rtol=0.005, unit="points")
claims.bound("k5_other_reactor_loss", min(FITTED[k][3] - max(FITTED[k][:3]) for k in SIX), min=0.1, basis="chosen", note="set after the run: smallest loss of the Twente pair against the worst of the three Ljubljana pairs")
claims.bound("k5_other_reactor_gain", min(PRINTED[k] - FITTED[k][3] for k in SIX), min=0.1, basis="chosen", note="set after the run: smallest gain of the Twente pair over the printed constants")
claims.value("k5_other_reactor_max", max(FITTED[k][3] for k in SIX), rtol=0.01, unit="points")
claims.exact("k5_scan_better_230", b230)
claims.exact("k5_scan_better_240", b240)
claims.exact("k5_scan_better_260", b260)
claims.exact("k5_scan_open_240", o240)
claims.value("k5_scan_median_max", max(m240.values()), rtol=0.01, unit="points")
claims.value("r2_adjusted_S", SC["adjusted"][1], rtol=0.005, unit="points")
claims.value("r2_adjusted_X", SC["adjusted"][0], rtol=0.005, unit="points")
claims.value("r2_adjusted_share", adj_cold / 100, rtol=0.01, unit="fraction of the converted CO2")
claims.value("r2_adjusted_pivot_S", SC_PIV[1], rtol=0.005, unit="points")
claims.value("r2_adjusted_level_methanol", lev[0], rtol=0.01)
claims.value("r2_adjusted_level_shift", lev[1], rtol=0.01)
claims.value("r4_lab_gap", np.abs(g_fit[:, 1]).max(), rtol=0.01, unit="points")
claims.count("d_balance_rows", worst, 0.01, min_margin=0.01)
for q in OTHERS[3:]:
    claims.value(f"r7_S_{q.key}", REF[q.key][1], rtol=0.005, unit="points")
claims.bound("r7_curve_b", gap_b, max=1.5, basis="chosen", note=CH)
claims.bound("r7_curve_B", gap_B, min=8.0, basis="chosen", note=CH)
for k in ("seidel", "bussche", "nestler", "graaf1988", "henkel_fixed"):
    claims.value(f"r7_basket_{k}", BAS[k], rtol=0.02, unit="points")
claims.bound("v_order_dev", np.abs(o_all - 1).max(), max=0.05, basis="theory", note="first-order upwind; largest distance from 1 over eight laws, X and S")
claims.bound("v_order_signal", finest, min=1e-5, basis="tolerance", note="the finest change is at least 1e4 times the newton and LSODA tolerances (1e-9)")
claims.bound("v_route_gap", route_gap, max=1e-5, basis="tolerance", note="Richardson(200, 400) against LSODA")
claims.bound("v_zero_conversion", s0_gap, max=1e-4, basis="theory")
claims.bound("v_long_tube", eq_gap, max=1e-5, basis="tolerance")
claims.bound("v_jacobian", jac_err, max=2e-3, basis="tolerance", note="NumJac takes one-sided differences; four random directions per law")
claims.bound("v_elements", atom_gap, max=1e-9, basis="identity", structural=True)

# %% [markdown]
# **What the claims would catch.** Each row injects one defect and recomputes the claims it should move. Rows with another reading of the
# source (the 2018 print, the energies of 2018) are the competing readings themselves.

# %%
ROWS = {}


def row(label, **moved):
    """Declare a break row with the values that the claims take under it."""
    ROWS[label] = moved


warm = RUNS.varied(dT=3.0)
cw = {k: tubes(k, warm) for k in LAWS}
sw = {k: M.score(v, MEAS) for k, v in cw.items()}
row("every temperature 3 K high", **{f"k3_{q}_{k}": sw[k][j] for k in LAWS for j, q in enumerate("XSY")})
more = {k: M.score(tubes(k, RUNS.varied(wf=1.1)), MEAS) for k in LAWS}
row("catalyst per flow 10 % high", **{f"k3_{q}_{k}": more[k][j] for k in LAWS for j, q in enumerate("XSY")}, k1_tube_ratio_max=tube_ratio(runs=RUNS.varied(wf=1.1)).max())
row("ideal gas in the comparison with the authors' tubes", k1_tube_ratio_min=tube_ratio(crit=None).min())
row("runs of the parity plot shifted by one", k1_run_order_gap=float(np.abs(theirs["y_exp_CO2"].to_numpy(float)[1:] - D["CO2"].to_numpy(float)[:-1] / 100).max()))
row("Seidel's law with the energies of 2018", k2_phi_rms=phi_rms(M.SEIDEL_SI), k3_seidel_X_ideal=M.score(tubes(M.SEIDEL_SI), MEAS)[0],
    k3_seidel_X_srk=M.score(tubes(M.SEIDEL_SI, crit=CRIT), MEAS)[0])
s18, s18r = M.score(tubes(M.SEIDEL_2018), MEAS), M.score(tubes(M.SEIDEL_2018, crit=CRIT), MEAS)
e18 = M.yield_error(tubes(M.SEIDEL_2018)[LJ], MEAS[LJ])
v18, l18 = variants([M.SEIDEL_2018])[:, 0], series_lead(M.SEIDEL_2018)
row("Seidel's law as printed in 2018", k2_phi_rms=phi_rms(M.SEIDEL_2018), k3_seidel_S_ideal=s18[1], k3_seidel_S_srk=s18r[1], k3_gap_ideal=min(SC[k][1] for k in SIX) - s18[1],
    k3_gap_srk=min(SRK[k][1] for k in SIX) - s18r[1], k3_variants_seidel_first=int(np.sum(VS[:, 1:].min(1) > v18)), k3_series_seidel_first=int(np.sum(l18 > 0)),
    k5_printed_seidel=e18, k4_hot_S_seidel_ideal=M.score(tubes(M.SEIDEL_2018), MEAS, HOT)[1], k4_hot_S_seidel_srk=M.score(tubes(M.SEIDEL_2018, crit=CRIT), MEAS, HOT)[1])
slow = {k: tubes(k, factors=(1.0, 0.2)) for k in SIX}
wa = tubes(ADJ, warm)
row("adjusted constants, 3 K high", r2_adjusted_S=M.score(wa, MEAS)[1], r2_adjusted_X=M.score(wa, MEAS)[0], r2_adjusted_share=1 - wa[COLD, 1].mean(), r2_adjusted_pivot_S=M.score(tubes(pivoted(), warm), MEAS)[1])
wp = tubes(pivoted())
row("adjusted energies with the fitted values kept at 501.57 K", r2_adjusted_S=M.score(wp, MEAS)[1], r2_adjusted_share=1 - wp[COLD, 1].mean())
row("adjusted constants compared at 483 K for 501.57 K", **{f"r2_adjusted_level_{n}": M._arr(ADJ.c[c], 483.0) / M._arr(LAWS["bussche"].c[c], 483.0) for n, c in (("methanol", "k5"), ("shift", "k1"))})
row("shift five times slower", k4_share_bussche=1 - slow["bussche"][COLD, 1].mean(), k4_share_nestler=1 - slow["nestler"][COLD, 1].mean(),
    k4_low_bussche=int(np.sum(MEAS[COLD, 1] - slow["bussche"][COLD, 1] > 0.15)), k4_low_nestler=int(np.sum(MEAS[COLD, 1] - slow["nestler"][COLD, 1] > 0.15)),
    k5_printed_min=min(M.yield_error(v[LJ], MEAS[LJ]) for v in slow.values()),
    k4_hot_S_nestler_ideal=M.score(slow["nestler"], MEAS, HOT)[1], k4_hot_S_nestler_srk=M.score(tubes("nestler", crit=CRIT, factors=(1.0, 0.2)), MEAS, HOT)[1])
weak = {g: M.score(tubes("bussche", factors=(0.3, 1.0), **kw), MEAS, HOT)[1] for g, kw in (("ideal", {}), ("srk", {"crit": CRIT}))}
row("methanol rate of the 1996 constants 0.3 times as fast", k4_hot_S_bussche_ideal=weak["ideal"], k4_hot_S_bussche_srk=weak["srk"])
row("the cold window taken as all 94 runs", k4_share_measured=1 - MEAS[:, 1].mean())
half = {k: tubes(k, factors=(1.5, 1.0)) for k in SIX}
half_err = {k: M.yield_error(v[LJ], MEAS[LJ]) for k, v in half.items()}
row("methanol rates 1.5 times as fast", k3_yield_five_max=sorted([SC["seidel"][2]] + [M.score(half[k], MEAS)[2] for k in SIX])[4], k5_printed_max=max(half_err.values()))
one = {k: after_fit(LAWS[k], M.calibrate_groups(LAWS[k], RUNS, MEAS, list(PAIRS.values()), one=True), list(PAIRS.values()), LJ) for k in SIX}
row("one factor for both reactions", **{f"k5_own_pair_{n}": max(one[k][j] for k in SIX) for j, n in enumerate(("159_162", "171_175", "194_197"))},
    k5_other_reactor_max=max(one[k][3] for k in SIX), k5_other_reactor_gain=min(PRINTED[k] - one[k][3] for k in SIX))
row("the Twente pair replaced by the pair 159 and 162", k5_other_reactor_loss=min(FITTED[k][0] - max(FITTED[k][:3]) for k in SIX))
row("scan with the runs at 260 °C for those at 240 °C", k5_scan_better_230=b260, k5_scan_better_240=b260, k5_scan_median_max=max(m260.values()), k5_scan_open_240=o260)
row("scan with the runs at 240 °C for those at 260 °C", k5_scan_better_260=b240)
row("laboratories compared without a correction for flow and feed", r4_lab_gap=np.abs(g_raw[:, 1]).max())
row("element balances with the printed contraction", d_balance_rows=int(np.sum(np.abs(balance("printed")).max(1) > 0.01)))
row("refitted and mixed-reactor cases 3 K high", **{f"r7_S_{q.key}": M.score(tubes(q, warm), MEAS)[1] for q in OTHERS[3:]}, **{f"r7_basket_{k}": basket(LAWS[k], 3.0) for k in ("seidel", "graaf1988", "henkel_fixed")})
row("mixed reactor with the shift five times slower", **{f"r7_basket_{k}": basket(LAWS[k].edited(**({"k1": (0.2 * 1.22e10, -94765.0)} if k == "bussche" else {"k2": (0.2 * 24.701, -54970.0)}))) for k in ("bussche", "nestler")})
row("the two prints of the energy in Table B.2 exchanged", r7_curve_b=gap_B, r7_curve_B=gap_b)
uni = ladder(LAWS["bussche"], {n: M.TubeBank(RUNS, n, grade=1.0) for n in (100, 200, 400)})[0]
row("uniform grid", v_order_dev=np.abs(ladder_orders(uni)[0] - 1).max(), v_route_gap=np.abs(2 * uni[400] - uni[200] - tubes("bussche")).max())
tiny = {n: M.xs(M.TubeBank(RUNS.varied(wf=1e-4), n).solve(SEI), RUNS.feed)[:, 0] for n in (200, 400)}
row("tubes with 1e-4 of the catalyst", v_order_signal=np.abs(tiny[400] - tiny[200]).max())
row("LSODA tubes with 0.1 % more catalyst", v_route_gap=np.abs(CALC["bussche"] - tubes("bussche", RUNS.varied(wf=1.001))).max())
row("shift constant 10 % high in the closed form only", v_zero_conversion=zero_conversion(1.1))
row("equilibrium roots with the other printed constants", v_long_tube=long_tube(M.keq_corrigendum))
row("Jacobian of another law", v_jacobian=jacobian_error(M.SEIDEL_2018))

claims.define_rows(ROWS)
caught, lines = set(), []
for label, moved in ROWS.items():
    hit = [name for name, v in moved.items() if claims.breaks(label, name, v)]
    caught |= set(hit)
    show = [n for n in moved if not n.startswith("k3_") or n.startswith(("k3_S_", "k3_seidel", "k3_gap", "k3_var", "k3_ser", "k3_yield"))][:4]
    lines.append([label, f"{len(hit)} of {len(moved)}", "; ".join(f"`{n}` {claims[n]:.4g} to {moved[n]:.4g}" for n in show)])
table(["defect", "claims failed", "examples (value to value with the defect)"], lines)
left = [n for n in claims.metrics if n not in caught]
print("claims that no row fails:", ", ".join(left) or "none", "(v_elements is an identity)")

# %% [markdown]
# ## What pymrm adds
#
# A test, not a numerical method. pymrm solves the 94 tubes of a law as one sparse system with `newton`; an ordinary differential equation solver gives the same numbers, and
# the page uses one for the fits. The page puts printed laws side by side on printed runs they were not fitted to, splits the error into conversion and methanol share,
# and shows the temperature window, the effect of the corrigendum and how far a two-run calibration carries. That Seidel's constants come closest was known from the
# paper (see above); no search of the literature after 2020 was made beyond the two comparisons named at the top.

# %% [markdown]
# ## Reuse
#
# `predict` takes a law, a temperature, a pressure, a feed, a flow and a catalyst mass and returns the conversion, the methanol share and the yield of an isothermal tube. It warns when the condition lies outside the
# data behind the law. `calibrate` returns the two factors from your own runs, to be passed to `predict`.

# %%
import warnings

run = dict(T=492.6, p=40.0, co2=24.9, h2=75.09, co=0.005, flow_mol_s=M.molar_flow(98.41), catalyst_kg=776 * M.BED["Twente"])   # run 228
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    demo = {k: M.predict(k, **run) for k in ("seidel", "bussche")}
print("run 228, measured: X %.3f, S %.3f" % tuple(MEAS[228 - 141]))
for k, q in demo.items():
    print(f"{LAWS[k].label}: X {q['X'][0]:.3f}, S {q['S'][0]:.3f}, yield {q['Y'][0]:.4f}")
print("warning:", *(str(w.message) for w in seen))

two = [159 - 141, 162 - 141]                                    # your two runs: 210 and 240 °C
fac = M.calibrate(LAWS["bussche"], RUNS.take(two), MEAS[two])
q = M.predict("bussche", T=503.15, p=50, co2=22.99, h2=67.23, co=0.005, n2=9.77, flow_mol_s=M.molar_flow(65.77), catalyst_kg=860 * M.BED["Ljubljana"], factors=fac)
raw = M.predict("bussche", T=503.15, p=50, co2=22.99, h2=67.23, co=0.005, n2=9.77, flow_mol_s=M.molar_flow(65.77), catalyst_kg=860 * M.BED["Ljubljana"])
print(f"factors {fac[0]:.2f} (methanol) and {fac[1]:.3f} (shift); run 161 at 230 °C: S measured {MEAS[20, 1]:.3f}, printed constants {raw['S'][0]:.3f}, calibrated {q['S'][0]:.3f}")

# %% [markdown]
# - **Choosing.** For a feed of CO2 and hydrogen below about 495 K, compare the CO that a law makes with a measurement before you use it. A methanol yield alone does not show the difference.
# - **Copying constants.** Take the Seidel law from the corrigendum. State which constants of Vanden Bussche and Froment you use: those of 1996 and the set adjusted in 2008 (`model.ADJUSTED`) give different answers here. In Table B.2 of the Supporting Information use b = 14380 K for the shift. Table 7 of Nestler et al. prints
#   3.45338 for the constant 3453.38 of Vanden Bussche and Froment, and Table 7 of Bisotti et al. prints their methanol constant with the opposite sign in the exponent; go to Table 2 of the 1996 paper.
# - **Two calibration runs.** Take them in your own reactor, one at the low end of your temperatures and one 20 to 30 K higher, both well away from equilibrium (tested in R6 with the low run at 210 or 220 °C). `calibrate` raises when the runs do
#   not determine the factors. It works for the laws of the table; factors hide the cause, so do not carry them outside the range of your runs.
# - **A bed that is not isothermal** needs an energy balance and the pressure drop: page `D3.3` has a cooled methanol tube.
#
# **Related pages.** `C2.4` rebuilds Graaf's law of 1988 on its own data; here it misses the methanol share by about 15 points, because it makes too little CO in the mean. `C2.5` rebuilds the law of Vanden Bussche and
# Froment with its figures; here its constants of 1996 make too much CO below about 495 K. `D3.3` designs a cooled methanol tube on these two laws; its feed contains CO, which these runs do not test. `C2.19` fits a printed law on its own data.
#
# ## References
#
# - Slotboom, Y., Bos, M. J., Pieper, J., Vrieswijk, V., Likozar, B., Kersten, S. R. A. and Brilman, D. W. F. (2020). Chemical Engineering Journal 389, 124181, doi 10.1016/j.cej.2020.124181, with its Supporting Information (Tables B.2 to B.4, E.10).
# - Seidel, C., Jörke, A., Vollbrecht, B., Seidel-Morgenstern, A. and Kienle, A. (2018). Chemical Engineering Science 175, 130-138, doi 10.1016/j.ces.2017.09.043. Corrigendum: 223 (2020) 115724, doi 10.1016/j.ces.2020.115724.
# - Nestler, F., Schütze, A. R., Ouda, M., Hadrich, M. J., Schaadt, A., Bajohr, S. and Kolb, T. (2020). Chemical Engineering Journal 394, 124881, doi 10.1016/j.cej.2020.124881. Used also for the constants of Graaf et al. (1990) and Henkel (2011), which were not read.
# - Vanden Bussche, K. M. and Froment, G. F. (1996). Journal of Catalysis 161, 1-10, doi 10.1006/jcat.1996.0156.
# - Graaf, G. H., Stamhuis, E. J. and Beenackers, A. A. C. M. (1988). Chemical Engineering Science 43, 3185-3195, doi 10.1016/0009-2509(88)85127-3.
# - Bisotti, F., Fedeli, M., Prifti, K., Galeazzi, A., Dell'Angelo, A. and Manenti, F. (2022). Industrial & Engineering Chemistry Research 61, 2206-2226, doi 10.1021/acs.iecr.1c04476.
# - Mbatha, S. et al. (2023). Catalysts 13, 1349, doi 10.3390/catal13101349.
# - Mignard, D. and Pritchard, C. (2008). Chemical Engineering Research and Design 86, 473-487, doi 10.1016/j.cherd.2007.12.008. Klier et al. (1982) was not read.

# %%
# Numbers written in the fixed text of the notebook, README.md and meta.yaml, checked against their claims; then the claims report.
claims.exact("n_runs", len(D), structural=True, note="rows of Table E.10")
claims.value("o_six_min", min(SC[k][1] for k in SIX), rtol=0.005, unit="points")
claims.value("o_six_max", max(SC[k][1] for k in SIX), rtol=0.005, unit="points")
claims.value("o_share_two", 0.005 * (cold["bussche"] + cold["nestler"]), rtol=0.01, unit="fraction of the converted CO2")
claims.breaks("shift five times slower", "o_share_two", 0.5 * (ROWS["shift five times slower"]["k4_share_bussche"] + ROWS["shift five times slower"]["k4_share_nestler"]))
for label in ("every temperature 3 K high",):
    claims.breaks(label, "o_six_min", min(sw[k][1] for k in SIX))
    claims.breaks(label, "o_six_max", max(sw[k][1] for k in SIX))
for lit, name in (("94", "n_runs"), ("7", "k3_S_seidel"), ("10", "o_six_min"), ("23", "o_six_max"), ("60 %", "o_share_two"), ("28 %", "k4_share_measured"), ("12", "r4_lab_gap"), ("15", "k3_S_graaf1988"), ("10", "r2_adjusted_S"), ("4.6", "r2_adjusted_X"), ("3.3", "k3_X_bussche")):
    claims.says(lit, name)
print(f"run time of the page (here {time.time() - T_START:.0f} s)")
claims.report();   # the semicolon keeps the notebook from echoing the payload
