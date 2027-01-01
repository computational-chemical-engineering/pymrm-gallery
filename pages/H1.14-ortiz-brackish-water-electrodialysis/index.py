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
# title: "Ortiz et al. (2005): the batch times of their electrodialysis stack give a lower bound for the mass transfer coefficient, not its value"
# description: "Batch desalination of brackish water in a stack of 80 cell pairs, rebuilt from the paper: above 1e-4 m/s the batch times hardly depend on the fitted mass transfer coefficient, while the share of the limiting current that the model computes at the start changes almost in inverse proportion to it. The page derives a lower bound for the coefficient in closed form from a batch time, raises it with the measured current, and gives the mean current that the runs have shown."
# categories: [sec:H, struct:S1, struct:S2, struct:S10, tier:T2, data:tier4]
# date: 2026-12-26
# ---
#
# # Ortiz et al. (2005): the batch times of their electrodialysis stack give a lower bound for the mass transfer coefficient, not its value
#
# **Catalog ID:** `H1.14` · **Structures:** `S1`, `S2`, `S10` · **Tier:** T2
#
# Electrodialysis takes salt out of water with an electric current that runs through a stack of thin water channels
# between ion-exchange membranes. The *mass transfer coefficient* says how fast salt gets from the middle of a channel
# to the membrane. It sets the *limiting current*: the current at which the water at the membrane has no salt left.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H1.14-ortiz-brackish-water-electrodialysis"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, construct_grad, NumJac, newton, checks.observed_orders.
# scipy: splines in time, least_squares for the refits, solve_ivp for the full balances.
import contextlib
import io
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


def up(x, digits=1):
    """Round outward (up), for "within" and "at most"."""
    return np.ceil(x * 10 ** digits - 1e-9) / 10 ** digits


def e5(x):
    """A coefficient in units of 1e-5 m/s."""
    return 1e5 * x


# %% [markdown]
# ## Background
#
# A stack is a pile of *cell pairs*. Each pair has a membrane that lets through sodium ions (cation-exchange membrane), one
# that lets through chloride ions (anion-exchange membrane), and two water channels. Under a voltage the salt leaves every
# second channel, the *diluate*, and collects in the others, the *concentrate*. In a batch, both waters are pumped round
# between a tank and the stack until the diluate is fresh enough.
#
# In the water both ions carry the current, but each membrane passes one of them. The difference has to
# diffuse to the membrane, so the water at the diluate side of a membrane is fresher than the middle of the channel. In the
# model of this page more voltage brings no more salt above the limiting current. Ortiz et al. name water dissociation, pH variations
# and membrane degradation as processes that are avoided below it (p. 66). Designers therefore want to know how
# far below it a stack runs, and that needs the mass transfer coefficient $k_m$.
#
# Ortiz et al. (2005) write a complete model of a batch, measure four runs in a commercial stack, and fit $k_m$.
# They say that $k_m$ "has to be determined empirically" (p. 70). They take the runs to be
# below the limiting current because of the voltage: it was lower than 1.0 V per cell, the maximum that the manufacturer recommends, and
# "For this reason, the experiments were running below limiting current" (p. 66). This page asks what the measured batch times say about it.

# %% [markdown]
# ## The published model
#
# Each channel is one mixed vessel (an assumption that the paper states, p. 67) with steady flow in and out of its tank. With $q = Q/N$ the flow of one channel, $A$ the
# membrane area of one cell pair, $j = I/A$ the current density:
#
# | what | equation | in the paper |
# |---|---|---|
# | salt from diluate to concentrate, per area | $n = \dfrac{\phi j}{F} - \dfrac{D}{l}\left[(C^{wa}_c - C^{wa}_d) + (C^{wc}_c - C^{wc}_d)\right]$ | Eqs. 1, 2 |
# | mixed channel, steady | $q\,(C^0_d - C_d) = A\,n = q\,(C_c - C^0_c)$ | Eqs. 1, 2 without accumulation |
# | tanks | $V\,dC^0/dt = Q\,(C - C^0)$ | Eqs. 3, 4 |
# | voltage of the stack | $E = E_{el} + N\left\{ j\left[\dfrac{L}{\Lambda_d C_d} + \dfrac{L}{\Lambda_c C_c} + r_a + r_c\right] + E_{mem}\right\}$ | Eqs. 5 to 7, 9 |
# | conductivity of the water | $\Lambda = \Lambda_0 - (B_1\Lambda_0 + B_2)\sqrt{C}/(1 + B_0 u\sqrt{C})$ | Eq. 8 |
# | membrane potential | $E_{mem} = \dfrac{RT}{F}\ln\dfrac{\gamma C^{wc}_c\,\gamma C^{wa}_c}{\gamma C^{wc}_d\,\gamma C^{wa}_d}$ | Eq. 13 |
# | water at the membranes | $C^{wa} = C \mp \dfrac{\phi j}{F k_m}(1 - t^-)$, $\ C^{wc} = C \mp \dfrac{\phi j}{F k_m}(1 - t^+)$ (minus: diluate) | Eqs. 18 to 21 |
#
# Subscripts $d$, $c$: diluate, concentrate; superscripts $wa$, $wc$: at the anion and at the cation membrane; $0$: tank.
# $\phi$ is the *current efficiency*, the fraction of the current that moves salt. The second term of $n$ is *back diffusion*, salt that leaks
# back through the membranes. The two wall differences add up to $2\,[C_c - C_d + \phi j/(F k_m)]$ because $(1 - t^-) + (1 - t^+) = 1$.
#
# **Share of the limiting current.** The current is limited where $C^{wc}_d = 0$, at
# $j_{lim} = F k_m C_d/[\phi(1 - t^+)]$; the cation membrane comes first because $1 - t^+ = 0.6$ is larger than $1 - t^- = 0.4$.
# On this page the *share* is the local current density over this local limit, at the water that leaves the channel. In a mixed
# channel that is the water everywhere.
#
# **This page adds** the same equations for $n_c$ mixed cells in series. One cell is the paper; many cells are plug flow,
# $q\,dC_d/da = -n$, in which the water gets fresher on its way.

# %% [markdown]
# ## Parameters and assumptions
#
# | symbol | value | source |
# |---|---|---|
# | $N$, $A$, $L$ | 80 pairs, 0.055 m², 0.6 mm | Table 1; $A$ from p. 66 (550 cm²) |
# | $\phi$, $t^+$, $t^-$ | 0.92, 0.40, 0.60 | Table 1 |
# | $D$, $l$ (both membranes) | 3.28e-11 m²/s, 0.17 mm | Table 1 |
# | $r_a$, $r_c$ | 29, 24 Ω cm² | Table 1, measured by the authors in 0.01 M NaCl |
# | $k_m$ | 0.77e-3 m/s | Table 1, fitted by the authors |
# | $B_0$, $B_1$, $B_2$, $u$ | 0.3277, 0.2271, 54.164, 4 Å | Table 1; used with mol/L and S cm²/mol |
# | tanks (diluate, concentrate) | 0.3, 0.1 m³ | Table 1 |
# | electrode voltage $E_{el}$ | 1.5 V | p. 70 |
# | end of a run | 5.64 mol/m³ (200 ppm chloride) in the diluate tank | p. 72 |
# | $\Lambda_0$ | 0.01137 S m²/mol, NaCl at 20 °C | CHOSEN, not printed |
# | $\gamma$ | $\log_{10}\gamma = -0.5046\sqrt{C}/(1 + B_0 u\sqrt{C})$ | CHOSEN; the paper refers to a book |
#
# - Table 1 prints $A$ = 0.555 m²; p. 66 prints 550 cm² per cell, and the printed compartment volume over the gap gives 0.055 m². The page uses 0.055.
# - Eq. 5 as printed, with the printed signs of the voltages, would add the 1.5 V of the electrodes to the cells. The page subtracts it (CHOSEN); R1 shows both. The paper reports that values from -1 to -3 V of this voltage had no influence on its results (p. 70); R1 also gives the times with 1 V and with 3 V subtracted.
# - The channels are steady (CHOSEN); the Validation compares this with the full Eqs. 1 to 4.
# - The model has no water dissociation, so it says nothing about currents above the limit.

# %%
C0 = M.Case()
CFG = C0.cfg
print(f"flow over membrane area of one channel at 0.75 m3/h: {0.75 / 3600 / CFG.n_pairs / CFG.area:.3e} m/s")
print(f"compartment volume over gap: {CFG.v_cell / CFG.gap:.4f} m2; back diffusion D/l: {CFG.back_coefficient:.3e} m/s")

# %% [markdown]
# ## The data
#
# - **Table 2** (p. 73): measured and calculated charge, energy, time and final concentrate of the four runs.
# - **Fig. 6** (p. 72): chloride in both tanks, symbols (measured) and lines (the paper's model), DIGITISED from the 600 dpi figure.
#   The page scores the 46 free diluate symbols; one more symbol of run 4 touches the axis and is scored separately.
# - **Fig. 5** (p. 71): current density in run 1, symbols and line, DIGITISED.
# - Symbols on an axis or cut by the frame, among them the **starting waters**, were read one by one and have a file of their own. The paper says that 34.22 mM NaCl was used
#   in both tanks for all runs (p. 66); the starting values of Fig. 6 follow below the loading cell. The page starts from the figure.
#
# The charge, the energy and the concentrate follow in the model from the salt removed, so they do not separate the descriptions compared below; the page prints them and does not score them.

# %%
tab = load_data("ortiz2005-table2.csv", page=PAGE)
fig5 = load_data("ortiz2005-fig5-current.csv", page=PAGE)
fig6 = load_data("ortiz2005-fig6-chloride.csv", page=PAGE)
edge = load_data("ortiz2005-edge-symbols.csv", page=PAGE)
for f in ("ortiz2005-table2", "ortiz2005-fig5-current", "ortiz2005-fig6-chloride", "ortiz2005-edge-symbols", "check_values"):
    print(cite_data(load_meta(f + ".csv", page=PAGE)))


def symbols(run, stream, series="measured"):
    """Hours and ppm of one curve of Fig. 6."""
    d = fig6[(fig6.run == run) & (fig6.stream == stream) & (fig6.series == series)]
    return d.time_h.to_numpy(), d.chloride_ppm.to_numpy()


def on_axis(run, stream, hours=0.0):
    """Value of a symbol on an axis or cut by the frame."""
    return float(edge[(edge.run == run) & (edge.stream == stream) & (edge.time_h == hours)].value.iloc[0])


def drawn(run):
    """Diluate line of the paper from its start; run 3 without the part before 0.13 h, where the two lines cross."""
    t, c = symbols(run, "diluate", "drawn_line")
    k = t > (0.13 if run == 3 else 0.0)
    return np.r_[0.0, t[k]], np.r_[on_axis(run, "diluate"), c[k]]


TAB = {k: tab[k].to_numpy(float) for k in tab.columns}
RUNS = tuple(M.Run(v, q, on_axis(r, "diluate") / M.PPM, on_axis(r, "concentrate") / M.PPM)
             for r, v, q in zip(tab.run, TAB["voltage_V"], TAB["flow_m3_h"]))
m5 = fig5[fig5.series == "measured"]
DATA = M.Measured(tuple(symbols(r, "diluate") for r in (1, 2, 3, 4)),
                  (np.r_[0.0, m5.time_h, 2.0], 10 * np.r_[on_axis(1, "current"), m5.current_density_mA_cm2, on_axis(1, "current", 2.0)]))
PG = M.Page(RUNS, DATA, TAB, tuple(drawn(r) for r in (1, 2, 3, 4)), symbols(4, "concentrate", "drawn_line"), (3.0, on_axis(4, "diluate", 3.0)))
print("free diluate symbols per run:", [len(t) for t, _ in DATA.chloride], "; current symbols of run 1:", len(DATA.current[0]))
JM = float(DATA.current_at(0.0))      # measured current density at the start of run 1, A/m2 (Fig. 5)
say("P. 66 gives 34.22 mM NaCl (\"2000 ppm\"; <<n:.0f>> ppm chloride) for both tanks in all runs. Fig. 6 starts at <<d>> ppm in the diluate and at <<c>> ppm in the concentrate of runs 1 to 4; "
    "run 1 differs from the printed value by <<g:.1f>> %.",
    n=34.22 * M.PPM, d=", ".join(f"{on_axis(r, 'diluate'):.0f}" for r in (1, 2, 3, 4)), c=", ".join(f"{on_axis(r, 'concentrate'):.0f}" for r in (1, 2, 3, 4)),
    g=100 * abs(on_axis(1, "diluate") / (34.22 * M.PPM) - 1))

# %% [markdown]
# ## PyMRM implementation
#
# **One operator, two flow patterns.** `cells_in_series` holds $n_c$ mixed cells in series for all runs and 26 tank concentrations at once: shape
# (states, cells, 2 fields). `construct_convflux_upwind` with the tank water as an external inlet vector (`shapes_d`) and an `{"outflow": True}`
# outlet, and `construct_div`, are assembled once. With one cell this is the paper's mixed channel. Plug flow is the limit of many cells; the
# upwind cells converge to it at first order, so the page extrapolates from 10 and 20 cells.
#
# **The current is solved inside the source.** The voltage is the same everywhere, but the current density is not: in each cell it follows from its own voltage balance, an algebraic
# equation in $j$. `local_current` solves it with a bracketed Newton iteration in $w = -\ln(1 - \text{share})$. In that variable the salt left at the
# membrane, $C_d e^{-w}$, keeps its digits at a share of 0.999999. `NumJac` then differentiates the salt flux of a cell to its two concentrations, and `newton` solves the rest.
#
# **The batch is an integral.** With a steady channel, $dt = V\,dC/[Q\,(C - C_{out}(C))]$, so one solve at 26 tank concentrations and a cubic spline in $\ln C$ give the whole batch.
#
# For the mixed channel alone a short scipy script would do. pymrm earns its place with the cells in series and with the two-dimensional open channel of R6.

# %%
NAMES = ("published", "printed", "reading_claims", "plateau", "shares", "refitted_pair", "plug_fits", "joint", "survive", "with_last_symbol",
         "voltage", "scan", "current", "floors", "shown", "settle", "bound_check", "numerics", "solver", "open_slit")
_cv = load_data("check_values.csv", page=PAGE).set_index("name").value
SLIT_REF = {q: float(_cv[f"open_channel_removal_Q{q:g}"]) for q in (0.75, 0.5)}


def study(case, names):
    """Run the named studies of model.py for one Case."""
    out = {}
    for name in names:
        t0 = time.time()
        out.update(PG.open_slit(case, SLIT_REF) if name == "open_slit" else getattr(PG, name)(case))
        TIMES[name] = TIMES.get(name, 0.0) + time.time() - t0
    return out


with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(PG), page=PAGE)
_rt = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_rt)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_rt.name, _rt.rtol)):.2f})")
M.SOLVES.clear()
B = study(C0, NAMES)
BASE_SOLVES = list(M.SOLVES)
READ = PG.readings(C0)
print(f"{len(BASE_SOLVES)} newton solves for the results, {sum(not ok for _, ok, _ in BASE_SOLVES)} failed, at most {max(k for *_, k in BASE_SOLVES)} iterations")
assert B["c3_mixed"] < 0.03 and B["c7_A"] < 0.06 and B["c13_gap"] < 5e-4 and B["c18_plug_min"] > 3.38e-5, "stop rule"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**The batch times of this electrodialysis stack give a lower bound for its mass transfer coefficient, not its value, so they do not tell "
    "how close the water at the membranes is to running out of salt.** Ortiz et al. (2005) take the water in each channel as mixed and obtain 0.77e-3 m/s from their four "
    "measured runs. In their model, rebuilt with the printed inputs, every value from 1e-4 m/s upward gives the same four batch times within "
    "<<p:.1f>> %, but the water that leaves the channels at the start of the first run is at <<s1:.0f>> % of its limiting current with 1e-4 m/s and at <<s2:.0f>> % with 0.77e-3 m/s. "
    "Whatever the mixing of the water in the channels, the printed time of that run requires at least about <<f:.0f>>e-5 m/s. A share of a few per cent does not mean a large reserve: with the printed current "
    "efficiency the water of that run brings in salt for a mean current of at most about <<jc:.0f>> A/m² at the start, where <<jm:.1f>> were measured.",
    p=up(100 * ((1 + B["c3_mixed"]) * (1 + B["c3_beyond"]) - 1)), s1=100 * B["c7_low"], s2=100 * B["c7_A"], f=e5(B["c11_floor_run1"]), jc=B["c19_cap"], jm=JM)
say("The share is the local current over the local limit at the cation membrane, in the outlet water. The current measured near the end of the first run raises the bound to about <<g:.1f>>e-5 m/s if 92 % of it still carries salt "
    "(tested, not proven). With the same 92 % and one coefficient during the batch, the highest mean current at its start lies between <<j:.0f>> A/m², which carries the salt removed per pass, and about <<jc:.0f>> A/m², where the "
    "channels run out of salt; <<jm:.1f>> were measured at the highest recommended voltage. In plug flow the outlet reaches its limit at a lower mean current.",
    g=np.floor(10 * e5(B["c18_any_low"])) / 10, j=B["c19_shown_start"], jc=B["c19_cap"], jm=JM)
say("The fitted value remains a valid fit of these runs. Other values fit the times and the chloride as well. With the membrane resistance and a factor on the resistance of the water (a spacer takes up part of the "
    "channel) fitted too, 7e-5 and 0.77e-3 m/s give the same four times within <<t:.1f>> %, nearly the same chloride (rms deviation <<r1:.1f>> and <<r2:.1f>> ppm) "
    "and currents that deviate equally from the measured ones (rms <<ci:.1f>> %, against <<ca:.1f>> % with the printed inputs), and start run 1 at <<s1:.0f>> % and <<s2:.0f>> % of the limit, with membranes at <<m1:.2f>> and <<m2:.2f>> times the resistance that the authors measured. "
    "In plug flow the chloride curves give <<k:.1f>>e-5 m/s and fit as closely as the paper's own lines "
    "(<<rb:.0f>> against <<rp:.0f>> ppm), but if 92 % of the current carries salt and back diffusion is as printed, such a stack could not carry, at whatever voltage, the current measured at 1.84 and 2.0 h: "
    "it is <<a:.0f>> and <<b:.0f>> % short.",
    t=up(100 * B["c6_times"]), ci=100 * B["cur_rms_M_low"], ca=100 * B["cur_rms_A"], r1=B["c6_rms_low"], r2=B["c6_rms_high"], s1=100 * B["c6_share_low"], s2=100 * B["c6_share_high"], k=e5(B["c5_km"]),
    rb=B["c5_rms"], rp=B["paper_rms"], a=-100 * B["cur_top184_B"], b=-100 * B["cur_top200_B"], m1=B["c6_membranes_low"], m2=B["c6_membranes_high"])

# %% [markdown]
# ### R1. The published stack redrawn

# %%
rows = ""
for i in range(4):
    rows += fill("| <<r>> (<<v:.0f>> V, <<q:.2f>> m³/h) | <<m:.1f>> | <<c:.1f>> | <<t:.1f>> | <<d:+.1f>> % | <<ln:.1f>> | <<sy:.1f>> | <<sc:.2f>> |\n",
                 r=i + 1, v=RUNS[i].volts, q=RUNS[i].flow, m=TAB["time_measured_min"][i], c=TAB["time_calculated_min"][i], t=B[f"c1_time_run{i + 1}"],
                 d=100 * B[f"c1_dev_run{i + 1}"], ln=B[f"line_time_run{i + 1}"], sy=B[f"symbol_time_run{i + 1}"], sc=B[f"salt_per_charge_run{i + 1}"])
say("| run | measured, min | calculated in the paper | this page | this page against the paper's calculation | drawn line passes 200 ppm | symbols pass 200 ppm | salt removed over charge |\n"
    "|---|---|---|---|---|---|---|---|\n" + rows +
    "\nThe four calculated times come back within <<w:.1f>> % (the threshold was 10 %, set with planning values known). The rebuilt diluate curves lie <<l:.0f>> ppm rms from the drawn lines. "
    "The final concentrates of runs 1 to 3 agree within <<c2:.1f>> %; that is the salt balance of the two tanks and tests the starting waters, not the model.",
    w=up(100 * B["c1_worst"]), l=B["lines_rms_A"], c2=up(100 * B["c2_worst"]))
say("The paper compares model and measurement in Figs. 5 and 6 and in Table 2. This page compares its times with the calculated ones; for run 3 the table has 91.7 min measured and 103.2 min calculated, "
    "<<g:.1f>> % apart. Two values of run 4 are given in two ways: the calculated concentrate of run 4 is 3479.0 ppm in Table 2, "
    "<<cl:.0f>> on the drawn line of Fig. 6d and <<c4:.0f>> in the rebuilt model; and 80 V times the measured charge of run 4 is <<e4:.0f>> Wh/m³, where the table has 852.0. "
    "The last column of the table compares the salt lost in Fig. 6 with the measured charge. "
    "The current of Fig. 5 integrated over the measured time gives <<q5:.1f>> kC/m³, the table 38.1. None of these numbers enters the message.",
    g=100 * B["time_gap_run3"], cl=B["line_concentrate_run4"], c4=B["c2_run4_ppm"], e4=B["energy_run4"], q5=B["charge_fig5"])

# %%
rows = "".join(fill("| <<n>> | <<a:.1f>>, <<b:.1f>>, <<c:.1f>>, <<d:.1f>> | <<w:.1f>> % | <<l:.1f>> | <<j:.2f>> | <<p:.1f>> % | <<s:.2f>> / <<h:.3f>> |\n",
                    n=r["label"], **dict(zip("abcd", r["times"])), w=100 * np.max(np.abs(r["dev"])), l=r["lines"], j=r["j0"], p=100 * r["plateau"],
                    s=r["share_low"], h=r["share"]) for r in READ)
say("Steps that the paper leaves open, in its own model with 0.77e-3 m/s:\n\n"
    "| reading | times of runs 1 to 4, min | largest deviation from the calculated times | rms to the drawn lines, ppm | current at the start of run 1, mA/cm² | change of a time from 1e-2 to 1e-4 m/s | "
    "share at the start, 1e-4 / 0.77e-3 |\n|---|---|---|---|---|---|---|\n" + rows +
    "\nThe signs of Eq. 5 as printed redraw the lines better than the page's own choice, which subtracts the electrode voltage. The message does not depend on it: in the seven readings with 0.055 m² the times change by "
    "at most <<p:.1f>> %, and the share at 1e-4 m/s lies between <<s1:.2f>> and <<s2:.2f>>. Some verdicts do depend on it: in <<n10:.0f>> of the seven readings the time of run 3 deviates by more than the 10 % threshold "
    "(up to <<d3:.1f>> %), and with the signs as printed the current of run 1 deviates by up to <<w2:.1f>> % instead of <<w1:.1f>> %.",
    p=up(100 * B["read_plateau_max"]), s1=B["read_share_low_min"], s2=B["read_share_low_max"], n10=B["read_over10"], d3=100 * B["read_run3_max"],
    w1=100 * B["c10_A_worst"], w2=100 * B["c10_A_worst_printed"])

# %% [markdown]
# ### R2. The batch times against the coefficient

# %%
grid = np.geomspace(3e-5, 1e-2, 24)
curves = np.array([M.run_times(RUNS, replace(CFG, km=k), 1) for k in grid])
sh = np.array([[PG.start_share(replace(CFG, km=k), 1), PG.score(replace(CFG, km=k), 1)] for k in grid])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for i in range(4):
    ax[0].semilogx(grid, curves[:, i], color=f"C{i}", label=f"run {i + 1}")
    ax[0].axhline(TAB["time_measured_min"][i], color=f"C{i}", ls=":", lw=1)
ax[0].set(xlabel="mass transfer coefficient, m/s", ylabel="batch time, min", title="Batch times (dotted: measured)")
ax[1].loglog(grid, sh[:, 0], "k")
ax[1].set(xlabel="mass transfer coefficient, m/s", ylabel="share of the limiting current", title="Start of run 1")
for a in ax:
    a.axvline(0.77e-3, color="0.5", lw=1)
    a.axvline(B["c11_floor_run1"], color="r", lw=1, ls="--")
ax[0].legend(fontsize=8)
fig.suptitle("Mixed channels, printed inputs. Grey line: value of the paper; red dashed: lower bound from the time of run 1", fontsize=9)
plt.tight_layout()
plt.show()

# %%
say("From 1e-2 down to 1e-4 m/s the largest change of a batch time is <<m:.2f>> % in mixed channels, <<t:.2f>> % with two mixed cells and <<p:.2f>> % in plug flow; from 1e-2 up to 1 m/s "
    "it is <<b:.2f>> %. The deviation from the measured chloride has no minimum in the rebuilt model: over the seven values 5e-5, 7e-5, 1e-4, 2e-4, 7.7e-4, 3e-3 and 1e-2 m/s the rms falls at every step "
    "(<<r:.0f>> rises; <<lo:.1f>> ppm at 1e-4, <<a:.1f>> at 0.77e-3). The paper states \"In all cases, a $k_m$ value of 0.77 × 10⁻³ m s⁻¹ was obtained\" and calls it \"similar to values found in bibliography of other "
    "electrodialysis reactors\" (p. 70). Its reference 29 was not read for this page. The paper calculated it with all other parameters fixed, with \"a non-linear subroutine of parameter optimization\" (p. 70); no fit criterion and no error of $k_m$ were found in it.",
    m=100 * B["c3_mixed"], t=100 * B["c3_two"], p=100 * B["c3_plug"], b=100 * B["c3_beyond"], r=B["c4_rises"], lo=B["rms_low"], a=B["rms_A"])
say("The reason is a textbook one: far below the limiting current, $k_m$ enters mainly through the logarithm of the wall concentrations, a small part of the cell voltage. "
    "The share of the limiting current has $k_m$ in its denominator and changes almost in inverse proportion:\n\n"
    "| run 1, mixed channels, printed inputs | 1e-4 m/s | 0.77e-3 m/s |\n|---|---|---|\n"
    "| batch time, min | <<t1:.1f>> | <<t2:.1f>> |\n| share of the limiting current at the start | <<s1:.2f>> | <<s2:.3f>> |\n| the same at the end | <<e1:.2f>> | <<e2:.3f>> |\n"
    "| mean current over the highest mean current that this flow can carry, start | <<u1:.2f>> | <<u2:.2f>> |\n| the same at the end | <<v1:.2f>> | <<v2:.2f>> |\n\n"
    "**A share of <<sp:.0f>> % does not mean that <<inv:.0f>> times more current is possible.** With 0.77e-3 m/s the current at the start can rise to <<room:.1f>> times its value: then the channel runs out of salt. "
    "The last two rows show this second limit.",
    t1=B["c7_low_time"], t2=B["c7_A_time"], s1=B["c7_low"], s2=B["c7_A"], e1=B["c7_low_end"], e2=B["c7_A_end"], u1=B["c7_low_use"], u2=B["c7_A_use"],
    v1=B["c7_low_use_end"], v2=B["c7_A_use_end"], room=B["c7_A_room"], sp=100 * B["c7_A"], inv=1 / B["c7_A"])

# %% [markdown]
# ### R3. Other descriptions of the same runs
#
# The refits minimise the unweighted rms on the 46 chloride symbols of the diluate (CHOSEN). "Highest current" is the largest mean current that the channel
# can carry at whatever voltage, with the water at the cation membrane free of salt all along, against the measured current of run 1 at 1.84 and 2.0 h. The current
# is compared at equal tank concentration: Fig. 5 gives the current and Fig. 6a the chloride at the same times.

# %%
D = PG.descriptions(C0)
LAB = {"A": "mixed, printed inputs (paper)", "A low": "mixed, printed inputs, 1e-4 m/s", "M low": "mixed; membranes and spacer refitted",
       "M high": "mixed; membranes and spacer refitted", "B": "plug flow, printed inputs; $k_m$ fitted", "E": "plug flow; $k_m$ and membranes fitted",
       "F": "plug flow; membranes fitted", "G": "two mixed cells, no polarisation; nothing fitted"}
SCORES = {k: PG.score(*D[k]) for k in D}
rows = ""
for k, (cfg, mixing) in D.items():
    g = k.replace(" ", "_")
    r12 = M.run_times(RUNS, cfg, mixing)
    rows += fill("| <<n>> | <<km:.4g>> | <<mem:.2f>>, <<sp:.2f>> | <<r:.1f>> | <<c:.1f>> % | <<s:.3f>> | <<h1:+.0f>>, <<h2:+.0f>> % | <<v:+.1f>> % | <<st:+.1f>> % |\n",
                 n=LAB[k], km=e5(cfg.km), mem=cfg.membranes, sp=cfg.spacer, r=SCORES[k], c=100 * B["cur_rms_" + g], s=PG.start_share(cfg, mixing),
                 h1=100 * B["cur_top184_" + g], h2=100 * B["cur_top200_" + g], v=100 * (r12[0] / r12[1] - 1), st=100 * B["step_" + g])
say("| description | $k_m$, 1e-5 m/s | factors on membranes, water | chloride rms, ppm | current rms | share at the start of run 1 | highest current against measured | time of run 1 against run 2 | "
    "current, 60 to 80 V at the end water |\n|---|---|---|---|---|---|---|---|---|\n" + rows +
    "| the paper's drawn lines | | | <<p:.1f>> | | | | <<c:+.1f>> % | |\n| measured | | | | | | | <<m:+.1f>> % | |\n",
    p=B["paper_rms"], c=100 * B["c8_calculated"], m=100 * B["c8_measured"])
say("- **Two equal descriptions.** The two refitted mixed channels differ by at most <<t:.1f>> % in time, <<rr:.1f>> ppm in rms and less than 0.1 % in the current rms, and by a factor <<q:.1f>> in the share. "
    "The lower one comes out <<h1:.1f>> and <<h2:.1f>> % short of the measured current at the last two symbols, about the reading error of 2 %. They give <<a:.0f>> and <<b:.0f>> min for run 3; 91.7 were measured.\n"
    "- **Plug flow.** The chloride curves give <<k:.2f>>e-5 m/s, the four printed times alone <<kt:.2f>>e-5. Without polarisation (1e-2 m/s) the rms is <<h:.1f>> ppm. With the membranes fitted too, "
    "<<ke:.2f>>e-5 m/s gives <<re:.1f>> ppm, against <<rh:.1f>> at 0.77e-3 with membranes and spacer refitted. So **if** the flow were known to be plug flow, these curves would give a value. The paper takes mixed channels, and Figs. 5 and 6 "
    "do not settle the flow pattern.\n"
    "- **Run 3.** With the printed resistances and the electrode voltage subtracted (the page's sign), the conductivity chosen here and 1.5 V at the electrodes, the computed times of run 3 are <<l3:.1f>> min or more (the shortest: plug flow without polarisation). "
    "With the signs of Eq. 5 as printed the shortest is <<l3p:.1f>> min, and <<m3p:.1f>> min in mixed channels at 0.77e-3 m/s; 91.7 were measured. The page does not settle the difference, and the cause is not established.",
    t=up(100 * B["c6_times"]), rr=abs(B["c6_rms_low"] - B["c6_rms_high"]), q=B["c6_ratio"], h1=-100 * B["cur_top184_M_low"], h2=-100 * B["cur_top200_M_low"], a=B["c6_run3_low"], b=B["c6_run3_high"],
    k=e5(B["c5_km"]), kt=e5(B["c5_km_times"]), h=B["c5_rms_high"], ke=e5(B["e_km"]), re=B["e_rms"], rh=B["e_rms_high"], l3=np.floor(10 * B["run3_least"]) / 10, l3p=np.floor(10 * B["run3_printed_least"]) / 10, m3p=B["run3_printed_mixed"])

# %%
fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
hours = np.linspace(0, 3, 200)
for i, a in enumerate(ax.ravel()):
    t, c = DATA.chloride[i]
    end = t[-1] * 1.05
    h = hours[hours < end]
    a.plot(t, c, "ks", ms=4, label="measured (DIGITISED)")
    tl, cl = PG.lines[i]
    a.plot(tl[tl < end], cl[tl < end], color="0.6", lw=3, label="drawn in the paper")
    for k, st in (("A", "C0-"), ("M low", "C2-"), ("B", "C3--")):
        a.plot(h, M.batches(RUNS, *D[k])[i].ppm(h), st, lw=1.4, label={"A": "mixed, 0.77e-3 m/s", "M low": "mixed, 7e-5 m/s, refitted", "B": "plug flow, 3.4e-5 m/s"}[k])
    a.axhline(200, color="0.8", lw=1)
    a.set_title(f"run {i + 1}: {RUNS[i].volts:.0f} V, {RUNS[i].flow:.2f} m³/h", fontsize=10)
    a.set(xlabel="time, h", ylabel="chloride in the diluate, ppm")
ax[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
say("**Chloride and current together.** With membranes and spacer refitted to the four chloride curves and the current of run 1 (errors of 16 ppm and 4 % assumed, CHOSEN), the sum of squares over 54 points is "
    "<<a:.0f>>, <<b:.0f>> and <<c:.0f>> in mixed channels at 5.3e-5, 7e-5 and 0.77e-3 m/s, and <<d:.0f>> and <<e:.0f>> in plug flow at 3.38e-5 and 0.77e-3 m/s. The current favours mixed channels, and in mixed channels it "
    "hardly prefers one coefficient. It does not exclude plug flow: something that this model leaves out could change the last hour.",
    a=B["joint_mixed_53"], b=B["joint_mixed_70"], c=B["joint_mixed_770"], d=B["joint_plug_34"], e=B["joint_plug_770"])
rows = "".join(fill("| <<n>> | <<k>> | <<r:.1f>> |\n", n=n, k=("no finite value up to 1e-2 m/s" if B["surv_km_" + t] > 9e-3 else f"{e5(B['surv_km_' + t]):.2f}e-5 m/s"), r=B["surv_rms_" + t])
               for n, t in (("membrane resistance 10 % lower", "mem09"), ("membrane resistance 10 % higher", "mem11"), ("resistance of the water 13 % higher (spacer)", "spacer113"),
                            ("back diffusion 1.9 times the printed value", "back19"), ("current efficiency 0.86", "phi086")))
say("**How firm is the plug-flow value?** With one input changed and the membranes otherwise at the printed values, $k_m$ refitted:\n\n| change | $k_m$ | rms, ppm |\n|---|---|---|\n" + rows +
    "\nIn <<n:.0f>> of these 5 cases the finite value is gone. That is one more reason to use a lower bound. "
    "With the 47th symbol (run 4 at 3.0 h) the rms is <<a:.1f>> ppm for the paper's model and <<b:.1f>> for plug flow, the same order as without it.",
    n=B["surv_none"], a=B["rms47_A"], b=B["rms47_B"])

# %% [markdown]
# ### R4. A lower bound from a batch time
#
# The water at the cation membrane cannot have less than no salt, so everywhere $\phi j/F \le k_m C_d/(1 - t^+)$. Back diffusion only lowers the salt
# flux as long as the concentrate is the saltier water. So the salt leaves the channel at most as fast as in a first-order reaction with rate constant $k_m/(1 - t^+)$ per membrane area. For such a
# reaction no residence time distribution removes more in one pass than plug flow does. This gives $C_{out} \ge C\,e^{-K}$ with
# $K = k_m A/[(1 - t^+) q]$, in one mixed cell, in many, in plug flow or in parallel channels with unequal flows. The tank balance integrated over the batch then gives
#
# $$k_m \ \ge\ (1 - t^+)\,\frac{q}{A}\,\bigl[-\ln(1 - x)\bigr], \qquad x = \frac{V}{Q\,t}\,\ln\frac{C(0)}{C(t)} .$$
#
# $x$ is the mean fraction of the salt that one pass takes out. **Conditions:** ideal membranes, salt carries the current in the water, $t^+$ = 0.40, a steady channel, a concentrate that is not fresher than the diluate for most of the batch,
# and $k_m$ the mean over the channel and constant during the batch. The current efficiency cancels; membranes, water resistance and voltage do not enter.

# %%
rows = "".join(fill("| <<r>> | <<m:.1f>> | <<f:.2f>> |\n", r=i + 1, m=TAB["time_measured_min"][i], f=e5(B[f"c11_floor_run{i + 1}"])) for i in range(4))
VAR = {"flow 5 % higher": dict(flow=0.7875), "flow 5 % lower": dict(flow=0.7125), "diluate volume 3 % larger": dict(volume=0.309), "start 20 ppm lower": dict(c_start=1183 / M.PPM),
       "end 10 ppm higher": dict(c_end=M.C_END + 10 / M.PPM), "transport number 0.385": dict(t_plus=0.385), "time from the symbols of Fig. 6a": dict(minutes=B["symbol_time_run1"])}
STACK = dict(area=CFG.area, n_pairs=CFG.n_pairs, volume=CFG.v_dil, flow=0.75, t_plus=CFG.t_plus, phi=CFG.phi)
RUN1 = {**STACK, "c_start": RUNS[0].c_dil, "c_end": M.C_END, "minutes": TAB["time_measured_min"][0]}
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")      # a flow 5 % above 0.75 m3/h is outside the range of the runs, on purpose
    SENS = {k: M.floor_from_time(**{**RUN1, **v})["km"] for k, v in VAR.items()}
B["sens_low"], B["sens_high"] = min(SENS.values()), max(SENS.values())
say("| run | measured time, min | lower bound, 1e-5 m/s |\n|---|---|---|\n" + rows +
    "\nIf the coefficient is the same in all runs, as the paper finds (p. 70), the largest bound counts: <<f:.2f>>e-5 m/s from run 1, where <<x:.0f>> % of the salt leaves per pass. The value of the paper is <<q:.0f>> times that. "
    "With other inputs the bound of run 1 is: " + "; ".join(f"{k}: {e5(v):.2f}" for k, v in SENS.items()) + " (1e-5 m/s). \"About 3e-5\" is what the data allow. The bound is for the coefficient at the cation membrane; the same argument for the anion membrane alone gives <<an:.1f>>e-5.",
    f=e5(B["c11_floor_run1"]), x=100 * B["c11_removal"], q=B["c11_times_paper"], an=e5(B["c11_anion"]))
say("Applied to the computed batches of all eight descriptions of R3 (4 runs each, so <<n:.0f>> cases with known $k_m$), the bound is at most <<w:.2f>> times $k_m$. One description of R3 has a smaller coefficient than the bound: "
    "plug flow with the membranes fitted, <<ke:.2f>>e-5. There is no conflict: its run 1 lasts <<te:.1f>> min and not the measured 66.4. It fits the curves in ppm, where the early symbols weigh most, and misses the time that the bound uses.",
    n=B["c11_cases"], w=up(B["c11_worst"], 2), ke=e5(B["e_km"]), te=B["e_time_run1"])

# %% [markdown]
# ### R5. The measured current raises the bound
#
# Late in run 1 both the current (Fig. 5) and the chloride (Fig. 6a) are measured. The mean current over the channel obeys $\phi j/F \le k_m \langle C\rangle/(1 - t^+)$, so
# $k_m \ge (1 - t^+)\,\phi j/(F\langle C\rangle)$. The outlet follows from the fall of the salt in the tank, $C_{out} = C\,[1 - (V/Q)\,|d\ln C/dt|]$, with the slope of a line through the last four symbols of $\ln C$. What is $\langle C\rangle$?
#
# - **Mixed channel:** $\langle C\rangle = C_{out}$, with or without back diffusion.
# - **Plug flow at the limiting current all along:** without back diffusion $C$ falls exponentially and $\langle C\rangle$ is the logarithmic mean of $C$ and $C_{out}$. With back diffusion the fall of $\ln C$ slows
#   down along the channel, the mean is lower, and the bound with the logarithmic mean still holds.
# - **Plug flow with whatever distribution of the current:** only $C \le C(0)$ and the local limit are used. The largest mean then belongs to a channel in which $C$ stays at the inlet value and
#   falls exponentially at the end. This gives $K \ge \ln\dfrac{C}{C_{out}} + \dfrac{s - (C - C_{out})}{C}$ with $s = \phi j A/(F q)$, the salt that the current moves per volume of water. It is weaker, and equal to the other bound when $s = C - C_{out}$. It needs neither plug flow nor a channel at its limit all along. In $n$ mixed cells in series each cell takes out at most $K/n$ times its
#   own concentration, so $C_i \le C_{out}(1+K/n)^{n-i}$, and for parallel channels of unequal flow Jensen's inequality applies. Both are argued here, not proven; the test below computes them.
#
# **Back diffusion matters here.** With 92 % efficiency the measured current moves more salt at 1.84 and 2.0 h than one pass brings in. That is possible only because salt diffuses back into the diluate. So the bound may not assume that $s$ equals the
# salt removed, and none of the three forms does.

# %%
FL = M.current_floors(DATA, CFG)
say("| time of run 1, h | salt moved by the current over salt that enters | mixed channel | plug flow at the limit | plug flow, whatever distribution |\n|---|---|---|---|---|\n"
    "| 1.84 | <<c1:.2f>> | <<m1:.2f>> | <<p1:.2f>> | <<a1:.2f>> |\n| 2.0 | <<c2:.2f>> | <<m2:.2f>> | <<p2:.2f>> | <<a2:.2f>> |\n| larger of the two at the unfavourable end of the reading errors | | <<ml:.2f>> | <<pl:.2f>> | <<al:.2f>> |\n\n"
    "Lower bounds for $k_m$ in 1e-5 m/s, **if 92 % of the current carries salt**. The last row takes 3 ppm and 0.02 mA/cm² reading error in the unfavourable corner and 3, 4 or 5 symbols in the line. "
    "The first two bounds are proportional to that fraction; the third falls less. The paper calculated it \"at the beginning of the experiments, when concentrate and diluate solutions are similar and back-diffusion was negligible\" and took it as constant (p. 70). "
    "The plug-flow value of R3, <<k:.2f>>e-5, meets the bound at 2.0 h only if about <<phi:.0f>> % or less of the current carries salt (about <<phi2:.0f>> % for the third form).",
    c1=B["c18_carried_184"], c2=B["c18_carried_200"], m1=e5(B["c18_mixed_184"]), m2=e5(B["c18_mixed_200"]), p1=e5(B["c18_plug_184"]), p2=e5(B["c18_plug_200"]), a1=e5(B["c18_any_184"]), a2=e5(B["c18_any_200"]),
    ml=e5(B["c18_mixed_low"]), pl=e5(B["c18_plug_low"]), al=e5(B["c18_any_low"]), k=e5(B["c5_km"]), phi=np.round(100 * B["c18_phi_plug"]), phi2=np.round(100 * B["c18_phi_any"]))
say("Applied to computed channels with known $k_m$ (four values from 3e-5 to 0.77e-3 m/s, five waters, 20, 80 and 4000 V, back diffusion 0, 1 and 3 times the printed value, <<n:.0f>> cases per form in which salt is removed), the three bounds are at most "
    "<<b:.6f>> times $k_m$. They reach it at the limiting current without back diffusion: there the bound is the coefficient itself. "
    "The third form was also applied to computed mixed cells in series (2 and 4 cells, <<nc:.0f>> cases) and to channels of unequal flow in parallel (flows in the ratio 1 to 3, three cells each, <<nu:.0f>> cases): "
    "at most <<bc:.3f>> and <<bu:.3f>> times $k_m$.",
    n=B["bound_mixed_n"], b=max(B["bound_mixed"], B["bound_plug"], B["bound_any"]), nc=B["bound_cells_n"], nu=B["bound_unequal_n"], bc=B["bound_cells"], bu=B["bound_unequal"])

# %%
hs, ppm = DATA.chloride[0]
c1 = ppm / M.PPM
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ppm, DATA.current_at(hs) / 10, "ks", ms=5, label="measured (DIGITISED)")
cc = np.geomspace(1.6, RUNS[0].c_dil, 60)
for k, col in (("A", "C0"), ("M low", "C2"), ("B", "C3")):
    cfg, mixing = D[k]
    lab = {"A": "mixed, 0.77e-3", "M low": "mixed, 7e-5, refitted", "B": "plug flow, 3.4e-5"}[k]
    ax[0].loglog(M.PPM * cc, M.channel(cc, RUNS[0].concentrate(cc, cfg), 80.0, 0.75, cfg, mixing)["j"] / 10, col, label=lab)
    ax[0].loglog(M.PPM * cc, M.highest_current(cc, RUNS[0].concentrate(cc, cfg), 0.75, cfg, mixing) / 10, col, ls=":")
ax[0].set(xlabel="chloride in the diluate tank, ppm", ylabel="current density, mA/cm²", title="Run 1 at 80 V (dotted: highest possible)")
ax[0].legend(fontsize=8)
SC = M.step_scan()
SL = M.step_scan(flows=M.SLOW_FLOWS, seed=5)
ax[1].plot(100 * SC[0], SC[1], ".", ms=3, label="0.5 to 1.5 m³/h")
ax[1].plot(100 * SL[0], SL[1], "x", ms=3, color="C1", label="0.1 and 0.25 m³/h")
ax[1].axvline(5, color="r", lw=1, ls="--")
ax[1].set(xlabel="rise of the current from 60 to 80 V, %", ylabel="share of the limiting current at 80 V", title="Voltage step, random stacks (R7)")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R6. The scale: an open channel
#
# How large is 3e-5 m/s? The page computes a flat laminar channel of the printed gap without a spacer, in two dimensions, at its limiting current: parabolic flow, no salt at the cation membrane, and
# at the anion membrane an outward salt flux of $t^+/(1 - t^+)$ = 2/3 of that at the cation membrane. The only group is $D_{NaCl} A/(qL)$, so the length and the width of the channel,
# which the paper does not print, are not needed.

# %%
say("The open channel takes out at most <<a:.1f>> % of the salt per pass at 0.75 m³/h and <<b:.1f>> % at 0.50 m³/h. The measured time of run 1 needs <<x:.1f>> %. In the terms of R4 the open channel is worth <<k:.2f>>e-5 m/s, "
    "so the stack needs more than twice the coefficient of an open laminar channel (<<f:.1f>> times with the printed time of run 1, <<g:.1f>> with the time from the symbols). The paper reports turbulence promoters in the compartments (p. 70).",
    a=up(100 * B["slit_75"]), b=up(100 * B["slit_50"]), x=100 * B["c11_removal"], k=e5(B["slit_km"]), f=B["slit_factor"], g=B["c11_symbols"] / B["slit_km"])

# %% [markdown]
# ### R7. What a change of voltage tells

# %%
say("**Measured.** Run 1 (80 V) is <<m:.1f>> % shorter than run 2 (60 V); their starting waters differ by 2 %. The paper calculates <<c:.1f>> %, the rebuilt model <<a:.1f>> %, the refitted pair <<l:.1f>> % (7e-5) and <<h:.1f>> % (0.77e-3), plug flow "
    "<<b:.1f>> %. The measured value lies between the descriptions and picks no coefficient.",
    m=-100 * B["c8_measured"], c=-100 * B["c8_calculated"], a=-100 * B["c8_A"], l=-100 * B["c8_M_low"], h=-100 * B["c8_M_high"], b=-100 * B["c8_B"])
say("**Computed: a step from 60 to 80 V near the end of a batch** (5.64 mol/m³ in the diluate), last column of the table in R3. In the <<n1:.0f>> descriptions with a rise below 5 % the share at 80 V is above <<s:.2f>>. "
    "In the <<n2:.0f>> with a rise above 10 % it lies between <<lo:.3f>> and <<hi:.2f>>: a large rise says nothing about the distance to the limit.\n\n"
    "**Is that general?** The page draws 1200 random stacks around this one: $k_m$ 3e-5 to 1e-3 m/s, one, two or four cells or plug flow, membranes 0.25 to 1.2 times and water 1 to 1.6 times the printed resistance, efficiency 0.8 to 1, back diffusion "
    "0.5 to 2 times, flow 0.5, 0.75 and 1.5 m³/h, the same end water. In the <<f:.0f>> cases with a rise below 5 % the smallest share is <<q:.4f>>; the smallest rise of a stack below 99 % of the limit is <<r:.1f>> %. "
    "**With less flow or a thinner channel the test changes its meaning.** At 0.1 and 0.25 m³/h, below the recommended flow, <<g:.0f>> of 800 cases have a rise below 5 %, with shares down to <<w:.2f>>; with half the membrane gap at the flows above, <<tn:.0f>> of 1200 cases "
    "have one, with shares down to <<tw:.2f>>. There the channel can run out of salt before the water at the membrane does, so the same small rise can also mean that the flow has little salt left. What holds in all these cases: after a rise below 5 % the current is "
    "about <<u:.0f>> % or more of the highest that this flow can carry.",
    n1=B["c9_flat_n"], s=0.99, n2=B["c9_steep_n"], lo=B["c9_steep_min"], hi=B["c9_steep_max"], f=B["scan_flat"], q=np.floor(1e4 * B["scan_min_share"]) / 1e4, r=np.floor(1000 * B["scan_far_rise"]) / 10,
    g=B["slow_flat"], w=B["slow_min_share"], tn=B["thin_flat"], tw=B["thin_min_share"],
    u=10 * np.floor(10 * min(B["slow_min_use"], B["thin_min_use"], B["scan_min_use"])))

# %% [markdown]
# ## Validation
#
# - **Check values.** All rows of `check_values.csv` come from a script that shares no code with the page (scalar root finding, DOP853, Gauss quadrature, Chebyshev collocation for the open channel). The rows for the conductivity, the cell voltage, the removal
#   and the lower bound use the same formula and guard the transcription only.
# - **Plug flow by a second route:** Runge-Kutta steps in the membrane area, without pymrm. Both routes share `local_current` and the spline in time.
# - **Order in the number of cells**, both against that second route and from three levels.
# - **Steady channel** against the full Eqs. 1 to 4 with the volume of the compartments.
# - **Highest current:** the closed form against the solver at 4000 V, for one and two cells. **Open channel:** against the check values.
#
# All routes share the assumptions of the model: one transport number, one efficiency, membranes whose resistance does not depend on the concentration. No comparison here tests those.

# %%
say("- Plug flow, 10 and 20 cells extrapolated, against Runge-Kutta: largest deviation of 8 batch times (4 runs, 0.77e-3 and 3.4e-5 m/s) <<g:.1e>> (limit 5e-4).\n"
    "- Order from 10, 20 and 40 cells: <<a:.3f>> to <<b:.3f>> by self-convergence; <<c:.3f>> to <<d:.3f>> against the Runge-Kutta times (first order expected). The smallest change between the two finest levels is <<f:.1e>> of the time, far above the newton tolerance of 1e-9.\n"
    "- The full balances make the runs <<l:.2f>> to <<h:.2f>> % longer than the steady channel (limit 1 %).\n"
    "- Highest current, closed form against solver: below $10^{-9}$ relative (here <<t:.0e>>).\n"
    "- Mean current shown (R4, Reuse) against the highest mean current of the channel, in <<ns:.0f>> computed stacks (coefficients 3e-5, 1e-4 and 0.77e-3 m/s, mixed channels and plug flow, 0.1, 0.75 and 1.5 m³/h, "
    "gaps of 0.3 and 0.6 mm, runs at 40 and 80 V; 0.1 m³/h is below the range of the runs), at the start and at the end of the batch: between <<lo:.2f>> and <<hi:.2f>> of it (limit 1). "
    "Tested, not proven. A run at 40 V is far below its limit, so little current is shown for it.\n"
    "- Open channel, 80 and 160 cells per direction extrapolated: removal within <<s:.1e>> of the independent route (limit 1e-4); order from 40, 80 and 160 cells <<o1:.2f>> and <<o2:.2f>>.\n"
    "- Newton: <<z:.0f>> of the 12 base solves failed (3 values of $k_m$, 1, 2, 10 and 20 cells, 104 states each).",
    g=B["c13_gap"], a=B["c14_low"], b=B["c14_high"], c=B["c14_ref_low"], d=B["c14_ref_high"], f=B["c14_finest"], l=100 * B["c16_low"], h=100 * B["c16_high"], t=B["top_gap"], s=up(B["slit_gap"], 6),
    o1=B["slit_order_75"], o2=B["slit_order_50"], z=B["c17_failed"], ns=B["c19_cases"], lo=B["c19_least_over_highest"], hi=B["c19_over_highest"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. All thresholds were set with planning values of the results known, so they guard the results; they are no blind test. The break table changes one thing at a time and shows which claims fail.

# %%
CH = "chosen"


def bound(note, **k):
    """Keyword arguments of a bound with a CHOSEN limit."""
    return "bound", dict(basis=CH, note=note, **k)


SPEC = {
    "c1_worst": bound("largest deviation from the calculated times of Table 2", max=0.10),
    "c2_worst": bound("final concentrate, runs 1 to 3: salt balance of the tanks", max=0.015),
    "c3_mixed": bound("largest change of a batch time, 1e-2 to 1e-4 m/s, mixed", max=0.03),
    "c3_two": bound("the same, two cells", max=0.03), "c3_plug": bound("the same, plug flow", max=0.03),
    "c4_rises": ("exact", dict(margin=B["c4_margin"], min_margin=0.05, note="rises of the rms over 7 values of k_m, margin in ppm")),
    "c5_km": bound("plug flow, k_m fitted to the chloride symbols", min=3.0e-5, max=3.8e-5),
    "c5_ratio": bound("rms over that of the paper's lines, 46 symbols", max=1.05),
    "c6_times": bound("two refitted mixed channels: largest difference of a time", max=0.02),
    "c6_rms": bound("larger chloride rms of the two, ppm", max=25.0),
    "c6_current": bound("larger current rms of the two", max=0.09),
    "c6_ratio": bound("ratio of the shares at the start", min=8.0),
    "c7_A": bound("share at the start of run 1, 0.77e-3 m/s", max=0.06), "c7_low": bound("the same, 1e-4 m/s", min=0.28, max=0.36),
    "c8_A": bound("time of run 1 over run 2 minus 1, the paper's model", min=-0.18, max=-0.14), "c8_B": bound("the same, plug flow", min=-0.12, max=-0.08),
    "c9_flat_min": bound("smallest share among descriptions with a rise below 5 %", min=0.99),
    "c9_steep_min": bound("smallest share among those with a rise above 10 %", max=0.10), "c9_steep_max": bound("largest share among them", min=0.85),
    "scan_min_share": bound("the same over 1200 random stacks", min=0.99), "slow_min_use": bound("current over the highest possible, slow flow, rise below 5 %", min=0.90),
    "thin_min_use": bound("the same, half the membrane gap", min=0.90),
    "c10_A_worst": bound("current of run 1 at equal concentration, 8 points", max=0.06),
    "c10_B_least": bound("highest current in plug flow against measured, last two points", max=-0.10),
    "c11_floor_run1": bound("lower bound from the time of run 1, m/s", min=2.9e-5, max=3.1e-5),
    "c11_worst": ("bound", dict(max=1.0, basis="theory", note="lower bound over k_m, computed batches")),
    "bound_mixed": ("bound", dict(max=1 + 1e-6, basis="theory", note="lower bound from the current over k_m, mixed", structural=True)),
    "bound_plug": ("bound", dict(max=1 + 1e-6, basis="theory", note="the same, plug flow at the limit")),
    "bound_any": ("bound", dict(max=1 + 1e-6, basis="theory", note="the same, whatever distribution")),
    "bound_cells": ("bound", dict(max=1 + 1e-6, basis="theory", note="the same, whatever distribution, mixed cells in series")),
    "bound_unequal": ("bound", dict(max=1 + 1e-6, basis="theory", note="the same, whatever distribution, parallel channels of unequal flow")),
    "c19_over_highest": ("bound", dict(max=1.0, basis="theory", note="mean current shown over the highest mean current of the channel, computed stacks")),
    "c20_now_gap_min": ("bound", dict(min=0.0, basis="theory", note="reading directly after a voltage step minus the steady rise, random mixed stacks with a steady rise below 5 %")),
    "c20_now_median": bound("the same, median", min=0.2),
    "read_over10": ("exact", dict(note="of the 7 readings: time of run 3 more than 10 % from the calculated time")),
    "slit_75": bound("open channel, removal per pass at 0.75 m3/h; run 1 needs 0.65", max=0.40),
    "slit_gap": bound("extrapolated removal against the independent route", max=1e-4),
    "c13_gap": bound("extrapolated batch times against Runge-Kutta", max=5e-4),
    "c14_low": ("bound", dict(min=0.95, max=1.05, basis="theory", note="order in the number of cells, self-convergence")),
    "c14_high": ("bound", dict(min=0.95, max=1.05, basis="theory", note="the same, largest")),
    "c14_ref_low": ("bound", dict(min=0.95, max=1.05, basis="theory", note="order against Runge-Kutta")),
    "c14_ref_high": ("bound", dict(min=0.95, max=1.05, basis="theory", note="the same, largest")),
    "c16_high": bound("full balances against the steady channel", max=0.01),
    "c17_failed": ("exact", dict(note="failed newton solves of 12")),
    "c18_mixed_min": bound("lower bound from the current, mixed, m/s", min=5.28e-5), "c18_plug_min": bound("the same, plug flow at the limit", min=3.38e-5),
    "c18_any_min": bound("the same, whatever distribution", min=3.38e-5),
    "top_gap": ("bound", dict(max=1e-9, basis="tolerance", note="closed form of the highest current against the solver")),
    "surv_none": ("exact", dict(note="of 5 changes of an input, no finite k_m")),
}
VALUES = {1e-3: """c1_time_run1 c1_time_run2 c1_time_run3 c1_time_run4 c2_run4_ppm rms_A rms_low lines_rms_A 
 symbol_time_run1 symbol_time_run2 symbol_time_run3 symbol_time_run4 charge_fig5 line_concentrate_run4
 paper_rms read_sign_lines read_area_run1 read_plateau_max read_share_low_min read_share_low_max c7_A_end c7_A_use c7_A_use_end c7_A_room c7_low_end c7_low_use c7_low_use_end c7_low_time
 c5_rms_high f_rms g_rms run3_least c8_A_low c11_floor_run2 c11_floor_run3 c11_floor_run4 c11_times_paper c11_symbols c11_removal c11_anion c18_mixed_184 c18_mixed_200 c18_plug_184 c18_plug_200 c18_any_184
 c18_any_200 c19_shown_start c19_cap run3_printed_least run3_printed_mixed c18_mixed_low c18_plug_low c18_any_low c18_carried_184 c18_carried_200 c18_decay slit_50 slit_km slit_factor """,
          1e-2: """c3_beyond c5_rms c5_km_times c5_share e_km e_membranes e_rms e_rms_high e_time_run1 c6_share_low c6_share_high c6_rms_low c6_rms_high c6_run3_low c6_run3_high c6_membranes_low c6_membranes_high
 c6_spacer_low c6_spacer_high c8_M_low c8_M_high surv_km_mem09 surv_km_mem11 
 scan_far_rise slow_min_share thin_min_share cur_rms_A cur_rms_A_low cur_rms_M_low cur_rms_M_high cur_rms_B cur_rms_E cur_rms_F cur_rms_G 
 cur_top184_B cur_top200_B step_A step_A_low step_M_low step_M_high step_B step_F step_G c18_phi_plug c18_phi_any c10_A_worst_printed read_run3_max c16_low slit_order_75 slit_order_50"""}
for rt, names in VALUES.items():
    SPEC.update({n: ("value", dict(rtol=rt)) for n in names.split()})
SPEC["cur_top184_M_low"] = SPEC["cur_top200_M_low"] = ("value", dict(rtol=0.02, atol=1e-3))
SPEC["step_E"] = ("value", dict(rtol=0.05, atol=1e-5))
for name, (kind, opt) in SPEC.items():
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
WEAK = replace(CFG, membranes=0.7, spacer=0.7)
RAW = ("printed",)
ROWS = [  # (label, case, studies run again)
    ("plug flow in place of the mixed channel", replace(C0, mixing=M.PLUG), ("published", "voltage")),
    ("concentrate tank 0.11 m³", replace(C0, cfg=replace(CFG, v_conc=0.11)), ("published",)),
    ("lower end of the plateau 5e-5 m/s", replace(C0, k_low=5e-5), ("plateau", "shares", "voltage", "reading_claims")),
    ("upper end of the plateau 1e-3 m/s", replace(C0, k_high=1e-3), ("plateau", "plug_fits")),
    ("all resistances 30 % lower", replace(C0, cfg=WEAK), ("published", "plateau", "shares", "refitted_pair", "plug_fits", "voltage", "current", "reading_claims", "with_last_symbol", "floors")),
    ("plug flow with the printed $k_m$", replace(C0, k_plug=0.77e-3), ("plug_fits", "voltage", "current", "with_last_symbol")),
    ("the pair not refitted", replace(C0, pair_free=()), ("refitted_pair", "current")),
    ("4e-5 in place of 7e-5 m/s in the pair", replace(C0, k_pair=4e-5), ("refitted_pair", "current")),
    ("2e-4 in place of 7e-5 m/s in the pair", replace(C0, k_pair=2e-4), ("refitted_pair",)),
    ("the two coefficients exchanged", replace(C0, cfg=replace(CFG, km=1e-4), k_low=0.77e-3), ("shares",)),
    ("1e-4 m/s in every mixed description", replace(C0, cfg=replace(CFG, km=1e-4), k_high=1e-4), ("voltage",)),
    ("step from 75 to 80 V", replace(C0, step=(75.0, 80.0)), ("voltage", "scan")),
    ("share taken on the tank water", replace(C0, share_at="tank"), ("shares", "voltage")),
    ("water resistance 20 % higher", replace(C0, cfg=replace(CFG, spacer=1.2)), ("current",)),
    ("60 % of the current carries salt", replace(C0, cfg=replace(CFG, phi=0.60)), ("current", "plug_fits", "shown")),
    ("fall of the salt from the last two symbols", replace(C0, last=2), ("current",)),
    ("mixed-cell form used as the lower bound", replace(C0, floor_mixed=True), ("floors", "bound_check")),
    ("diluate tank 10 % larger in the bound", replace(C0, cfg=replace(CFG, v_dil=0.33)), ("floors",)),
    ("salt diffuses 4 times faster in the open channel", replace(C0, cfg=replace(CFG, d_salt=6.4e-9)), ("open_slit",)),
    ("equal fluxes at the two walls, page's route only", replace(C0, ratio_page=1.0), ("open_slit",)),
    ("20 cells without extrapolation", replace(C0, single=True), ("numerics",)),
    ("order taken of the extrapolated pairs", replace(C0, order_of="pairs"), ("numerics",)),
    ("compartments 10 times larger", replace(C0, volume=10.0), ("numerics",)),
    ("three newton iterations allowed", replace(C0, maxfev=3), ("solver",)),
    ("highest current taken at 80 V", replace(C0, limit_volts=80.0), ("solver",)),
    ("local limit at the tank water in place of the mean current shown", replace(C0, shown_local=True), ("shown",)),
    ("reading test with a step down from 80 to 60 V", replace(C0, step=(80.0, 60.0)), ("settle",)),
    ("chloride and current axes misread by 5 %", replace(C0, misread=1.05), RAW),
    ("membranes at 0.57 of the printed resistance", replace(C0, cfg=replace(CFG, membranes=0.57)), ("survive",)),
]
claims.define_rows([r for r, *_ in ROWS])
BASE_TIMES = dict(TIMES)
t0 = time.time()
BREAK = []
for row, case, names in ROWS:
    Db = study(case, names)
    for name, (kind, _) in SPEC.items():
        if name in Db:
            x = int(Db[name]) if kind == "exact" else float(Db[name])
            BREAK.append((row, name, x, claims.breaks(row, name, x)))
T_BREAK = time.time() - t0

# %%
print(f"{'defect or competing choice':<52} {'failed':>6}  examples (claim: value with the defect)")
for r, *_ in ROWS:
    hit = sorted(((m, x) for q, m, x, c in BREAK if q == r and c), key=lambda h: SPEC[h[0]][0] == "value")
    print(f"{r:<52} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:3]))
_caught = {m for _, m, _, c in BREAK if c}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims fail in at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; break table {T_BREAK:.1f}; " + ", ".join(f"{k} {v:.1f}" for k, v in BASE_TIMES.items() if v > 0.5) + ")")

# %% [markdown]
# `bound_mixed` is structural: in a mixed channel the bound divides the current by its own limit, so the ratio cannot pass 1.
#
# **What the page does not say.** That the fit of the paper fails, or what the coefficient of this stack is. That the stack ran at its limiting current, or that its channels are in plug flow. How far a
# coefficient of another stack lies above its lower bound. What causes the deviation of run 3 or the differences among the printed numbers. What happens above the limiting current.

# %% [markdown]
# ## What pymrm adds
#
# The paper has one mixed cell and fits one coefficient. With pymrm the same balance holds one cell, a few cells or, by extrapolation, plug flow, for all runs in one solve,
# with a current density that differs from cell to cell under one voltage; and the open channel is one sparse two-dimensional solve. The current balance, the integral over the batch, the refits and the
# lower bounds are NumPy and SciPy.
#
# New on this page, as far as the paper goes: how little the four times depend on $k_m$, the pair of equal descriptions, the lower bounds in closed form for this stack and the mean current that a batch time shows. That
# a cell far below its limiting current does not feel $k_m$ is textbook knowledge. No search was made for other derivations of the bounds.

# %% [markdown]
# ## Reuse

# %%
say(r"""**In practice:** if you fit a mass transfer coefficient to batch times and the times hardly change when you double it, report the lower bound. The bound is what the stack has shown, not what it can do:
0.77e-3 m/s is <<times:.0f>> times the bound for run 1 and fits the runs as well. For the highest mean current of the channel, take the mean current that the stack has shown, $F q C x/(\phi A)$: $q$ is the flow of one channel,
$A$ its membrane area, $C$ the water in the tank and $x$ the removal per pass that `floor_from_time` returns. It is the current that carries the salt which the stack was seen to remove per pass, scaled with the
concentration; back diffusion is left out, which lowers it. For run 1 this is <<j:.0f>> A/m² at the start, where <<jm:.1f>> were measured. In the computed stacks of the Validation it was never above the highest mean
current of the channel, so as an estimate of that highest mean current it errs on the low side. It is not the current at the voltage of the run: at the start of run 1 the stack carried <<jm:.1f>> A/m² at 80 V, the highest
recommended voltage, and <<j:.0f>> would need more. Size the membrane area on the current at the voltage that you will use. Staying below the shown current does not keep
the outlet below its limit: in plug flow the water at the outlet runs out of salt first, and that can happen at a mean current below the shown one. Near the end of a batch the measured current can
be the larger of the two; then the measured one is the better bound for the highest mean current. Log the current together with the concentration at the end of a batch, because that raises the bound as long
as you know which fraction of the current carries salt.

- **`floor_from_time`** takes the stack (area of a cell pair, number of pairs, tank volume, flow, transport number), the start and end concentration, the batch time and the current efficiency. It returns the bound for $k_m$, the
  removal per pass and the mean current that the stack has shown, at the starting and at the final concentration (`j_shown_start`, `j_shown_end`). The efficiency enters the current shown only.
- **`floor_from_current`** takes a measured current density, the tank concentration and its rate of fall. The fraction of the current that carries salt is an argument without a default. Take `mixing="plug"`, or `"plug, any current"` when you do not want to assume that
  the channel is at its limit all along; `"mixed"` only when you know that the channels are mixed.
- Both raise on a wrong input (a target above the start, a fraction outside 0 to 1, a negative flow, a time shorter than the flow allows) and warn outside the range of the source: 0.34 to 77 mol/m³ (p. 71) and the flow per membrane area of the four runs.
  They know nothing about ions other than Na⁺ and Cl⁻, leaking membranes, or a coefficient that changes with the salt.
- **Voltage step.** Near the end of a batch, raise the voltage from 60 to 80 V (0.75 to 1.0 V per cell pair) and read the current when the channels are steady again, about three residence times of a channel after the step
  (one is <<res:.0f>> s here at 0.75 m³/h, so wait about <<wait:.0f>> s), and before the water in the tank has changed much: at the end of run 1 the current also falls by about <<fall:.0f>> % per minute with the tank. Correct for it: divide the current that you read by the tank concentration then over that at the step. A reading directly after
  the step is higher, because the channels still hold the water of the lower voltage: in <<nn:.0f>> computed mixed channels with a steady rise below 5 % it was higher than the steady rise in every case, by <<med:.0f>> percentage points at the median.
  If the steady current rises by less than 5 %, the flow already gives nearly all the current it can, and more voltage does not help. In stacks like
  this one (gap 0.6 mm, 0.5 to 1.5 m³/h, ranges in R7) it means also that the water at the outlet of the channels is at its limiting current; with less flow or a thinner gap it need not. A larger rise says nothing about the distance to the limit.
  This is a computed test, not a measured one. A smaller step (75 to 80 V) fails, as the break table shows. Stay within the maximum voltage of the manufacturer, here 80 V (p. 71).
- **Another stack in the model:** change the fields of `Config`, make a `Run`, and call `batches((run,), cfg, mixing)[0].time()`; `mixing` is a number of cells or `M.PLUG`.

**Related pages.** `H2.2` compares mixed stages with plug flow in a gas module, where the number of stages is a grid to refine; here it is a property of the stack that the runs do not settle. `J3.26` has one voltage and a current along a channel. `H1.3` shows
what a length-averaged film coefficient misses along a laminar tube. `J3.52` desalinates with sodium-ion electrodes. `A2.4` is the tanks-in-series model, and `J3.21` another recirculating cell with leakage through a membrane. New here is a film coefficient
*fitted* to a stack: what it rests on, and what goes with it into the limiting current.
""", times=B["c11_times_paper"], j=B["c19_shown_start"], jm=JM, res=CFG.v_cell * CFG.n_pairs / 0.75 * 3600, wait=10 * np.round(0.3 * CFG.v_cell * CFG.n_pairs / 0.75 * 3600),
    fall=50 * (B["c20_fall_min"] + B["c20_fall_max"]), nn=B["c20_now_n"], med=100 * B["c20_now_median"])

# %%
# Another stack (CHOSEN): 20 cell pairs of 0.2 m2, 50 L of diluate at 0.60 m3/h, from 25 to 4 mol/m3 in 30 min
other = dict(area=0.2, n_pairs=20, volume=0.05, flow=0.60, t_plus=0.40, phi=0.90)
r = M.floor_from_time(**other, c_start=25.0, c_end=4.0, minutes=30.0)
print(f"from the time:    k_m >= {r['km']:.2e} m/s, {100 * r['removal']:.0f} % removed per pass, mean current shown {r['j_shown_start']:.1f} A/m2 "
      f"at the start and {r['j_shown_end']:.1f} at the end")
r = M.floor_from_current(j=15.0, c_tank=4.0, decay=3.5, **other, mixing="plug")
print(f"from the current: k_m >= {r['km']:.2e} m/s, outlet {r['c_out']:.2f} mol/m3, the current moves {r['carried']:.2f} times the salt that enters")
for wrong in (dict(c_end=30.0), dict(flow=-0.7), dict(phi=1.2), dict(minutes=4.0)):
    try:
        M.floor_from_time(**{**other, "c_start": 25.0, "c_end": 4.0, "minutes": 30.0, **wrong})
    except ValueError as err:
        print(wrong, "->", err)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
