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
# title: "LiPF6 electrolyte transport properties: how the pulse length shifts the reported transference number"
# description: "Landesfeind and Gasteiger (2019) get the transference number of LiPF6 electrolytes from a 15 min pulse in a lithium cell. A pymrm model of that cell gives the size of the finite-length effect that the same group described in 2017. A possible second effect that works the other way leaves the net error open."
# categories: [sec:J, struct:S4, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # LiPF6 electrolyte transport properties: how the pulse length shifts the reported transference number
#
# **Catalog ID:** `J3.20` · **Structures:** `S4` · **Tier:** T1
#
# The transference number $t_+$ is the share of the current that the lithium ions carry in an electrolyte of uniform
# concentration; battery models need it, and Landesfeind and Gasteiger (2019) tabulate it for LiPF6 electrolytes from
# the voltage that a 15 min current pulse leaves in a cell with two lithium electrodes. Their formula holds only while
# the concentration changes at the two electrodes do not meet; the same group had shown by simulation in 2017 that too
# long a pulse makes $t_+$ come out too high, and the 2019 paper checked its pulse by a length comparison and by the
# shape of the voltage curve. **In a model of the 2019 cell at 50 °C and 1 M, with the published diffusivity, an
# electrolyte with $t_+$ = 0.33 passes both checks and is still reported as 0.52 (solvent EC:DMC); at 20 °C this shift
# is 0.05.** The measured voltages that the paper prints (2 M, EC:EMC) fall faster than the model gives, and a possible
# second effect that would explain it lowers the reported $t_+$: in a fit it is about as large as the shift at 50 °C and
# much larger at 20 °C, where five values from other sources (20 to 25 °C) lie 0.04 to 0.25 above the fits of Table III.
# So the printed $t_+$ may be too high or too low: run a cell model with $t_+$ as printed, lower by the computed shift
# (at 1 M about 0.2 at 50 °C but only 0.05 at 20 °C) and higher by 0.2 (a chosen step), each time with the product of
# the thermodynamic factor TDF and $1-t_+$ as printed.
#
# *Terms.* The thermodynamic factor, $\mathrm{TDF}=1+d\ln f_\pm/d\ln c$, measures how far the salt is from ideal. The cell is a
# coin cell with two lithium foils and a porous separator of 500 µm; 4.8 is the tortuosity $\tau$ of that separator.
# EC, DMC and EMC are the carbonate solvents. "Recipe" means the evaluation of the voltage trace, Eqs. 3 to 14 of the paper.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.20-lipf6-electrolyte-transport-properties"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, compute_boundary_values,
# newton and the checks. scipy: a spline through the voltage trace and one bounded search.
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
    """Prose whose numbers are written by code, so they cannot drift: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A cell model of a lithium-ion battery needs four properties of the electrolyte: conductivity, salt diffusivity
# $D_\pm$, thermodynamic factor and $t_+$. The last two are hard to separate. Landesfeind and Gasteiger combine two
# experiments. A concentration cell gives $a=\mathrm{TDF}\,(1-t_+)$. A current pulse in a symmetric Li-Li cell gives
# $b=\mathrm{TDF}\,(1-t_+)^2$. Then $t_+=1-b/a$ and $\mathrm{TDF}=a^2/b$ (their Eqs. 9 to 14).
#
# The formula for $b$ assumes semi-infinite diffusion: during the pulse the two electrodes do not feel each other. The
# authors knew this and chose the pulse for it: its duration "is chosen to ensure that concentration gradients are only
# forming at the vicinity of the electrodes" (p. A3081). In 2017 the group had written that the pulse "has to be
# short enough to ensure that the semi-infinite boundary condition [...] is not violated" (Ehrl et al., part II, p. A2724)
# and had plotted the consequence (their Fig. 7). Their own 960 s pulses did not show the expected s-shape, "an indication for a violation
# of the semi-infinite diffusion boundary condition resulting from too long polarization times" (p. A2727), and they
# analysed the 360 s pulses only. The condition and the direction of the bias are therefore theirs.
#
# This page asks three things: how large is the effect in the cell and with the recipe of 2019, which length belongs in the comparison, and what do the
# measured curves say?

# %% [markdown]
# ## The published model
#
# **Salt balance** (2019 paper, Eq. 1, p. A3082), with the current constant across the separator ($\nabla\cdot i=0$):
#
# $$\varepsilon\frac{\partial c}{\partial t}=\frac{\partial}{\partial x}\left(\frac{\varepsilon}{\tau}D_\pm(c)\frac{\partial c}{\partial x}\right)-\frac{\partial}{\partial x}\left(\frac{t_+(c)\,i}{F}\right)$$
#
# The page writes it with the anion flux, which is zero at both electrodes because only Li⁺ reacts.
#
# **Voltage after the pulse** (Eq. 6, p. A3083, applied here to the two electrode faces):
# $U=\frac{2RT}{F}\int \mathrm{TDF}\,(1-t_+)\,\frac{dc}{c}$ from the cathode face to the anode face.
#
# **The recipe of 2019:**
#
# | step | printed | in `model.py` |
# |---|---|---|
# | late decay (Eq. 3, p. A3082) | $D^*\equiv D_\pm/\tau=\frac{l^2}{\pi^2}m_{ln}$, $m_{ln}$ the slope of $\ln U$ from 15 % of the time to the time where $U$ falls below 0.3 mV (p. A3086) | `evaluate`, `Recipe` |
# | $U(T_I)$ (p. A3087) | straight line in $1-\tau^*$, $\tau^*=\sqrt{T_I}/(\sqrt t+\sqrt{t-T_I})$, window of ±0.075, extrapolated to 0 | `fit_line`, `rest_of_x` |
# | $b$ (Eq. 11, p. A3083) | $b=\sqrt{D^*}\,\frac{\sqrt\pi}{8}\frac{F^2}{RT}A\,\varepsilon\,c_0\frac{U(T_I)}{I_p\sqrt{T_I}}$ | `b_factor` |
# | result (Eqs. 13, 14, p. A3087) | $t_+=1-b/a$, $\mathrm{TDF}=a^2/b$ | `evaluate` |
#
# Here $l$ is the separator thickness, $A$ the electrode area, $I_p$ the current, $T_I$ the pulse duration, and $t$ counts from the start of the pulse.
#
# **The recipe of the 2017 curve** (part II, Eqs. 25 and 26; the thermodynamic factor is given, p. A2721):
# $1-t_+=\sqrt{b/\mathrm{TDF}}$.
#
# **Closed form.** For small signals the finite cell has a series solution. With $\mathrm{Fo}=D^*T_I/l^2$ the voltage at the end of the
# pulse is the semi-infinite value times
#
# $$\rho(\mathrm{Fo})=\frac{1-\frac{8}{\pi^2}\sum_{n\ odd}\frac{1}{n^2}e^{-n^2\pi^2\mathrm{Fo}}}{4\sqrt{\mathrm{Fo}/\pi}}$$
#
# and with the straight-line reading of $U(T_I)$ a slightly larger $\rho_w$. The factor $a$ does not come from the pulse. So the recipe of
# 2019 reports $1-t_+$ too low by the factor $\rho_w$ and TDF too high by $1/\rho_w$; the recipe of 2017 has $\sqrt{\rho_w}$ in $1-t_+$.
# Since $\mathrm{Fo}=m_{ln}T_I/\pi^2$, neither $\tau$ nor $l$ enters the bias: the measured late decay fixes it.

# %% [markdown]
# ## Parameters and assumptions
#
# Every printed number was read from the page images. The property coefficients are in `model.py` (`D_P`, `TDF_P`, `T_P`).
#
# | quantity | 2019 cell | simulated 2017 cell |
# |---|---|---|
# | separator thickness | 500 µm (p. A3081) | 0.5 mm (part I, Table II, p. A831) |
# | porosity, tortuosity | 30 % (p. A3080), 4.8 ± 0.4 (p. A3082) | 0.55, 2.6 |
# | electrode area | 2.27 cm² (Table I, p. A3082) | 227 mm² |
# | pulse | 15 min; 300 µA at 0 to 40 °C, 500 µA at 50 °C (Table I) | 0.454 mA, 30 to 3000 s (part II, Fig. 7) |
# | $D_\pm$ | Eq. 18 with Table II (p. A3090), at the measured cell temperature (p. A3081) | $2.84\cdot10^{-4}e^{-0.45c}$ mm²/s |
# | $t_+$, TDF | single-temperature fits, Table III (p. A3095) | part I, Table II |
#
# CHOSEN by the page:
#
# - One dimension, isothermal, flat electrodes without SEI or double layer. The separator disc (19 mm) is wider than the electrode (17 mm, p. A3081); the salt in that rim is left out.
# - The windows of Fig. 6 (printed for 2.0 M in EC:EMC) serve for every concentration and solvent. The paper says that the centres lie close to 0.15 at 50 °C.
# - "With the pulse length taken out" means: $1-t_+$ is divided by one factor $q$ and TDF multiplied by it, at all concentrations, until the recipe applied to
#   the simulated trace returns the printed $t_+$. The product $a$ stays as measured. The function that does this is called `correct`; whether the result is nearer
#   to the truth is open (R4).
# - The rest lasts until $U$ is below 0.3 mV, in every cell of R3 within the 3 h 45 min of Table I.
# - Constants $F$ and $R$: CODATA. The 15 % start of the late range is counted from the current interrupt.
#
# The caption of Fig. 6 gives 300 µA for all temperatures, Table I gives 500 µA at 50 °C. The page uses Table I; Fo does not contain the current.

# %%
C0 = M.Config()     # the configuration of every study; a break row replaces fields
print(f"2019 cell: {M.LG_CELL}\n2017 cell: {M.E2_CELL}\ngrid: {C0.grid}")

# %% [markdown]
# ## The data
#
# - `ehrl-2017-fig7.csv`: the nine points of Fig. 7 of Ehrl et al. (2017), part II. DIGITISED, and the figure shows a
#   **simulation**, not a measurement.
# - `landesfeind-gasteiger-2019-fig6.csv` and `-fig6-windows.csv`: seven measured relaxation curves and the extrapolation windows. DIGITISED.
# - `landesfeind-gasteiger-2019-fig8-D.csv`: measured diffusivities, seven at 2 M in EC:EMC and one per solvent at 1 M and 50 °C. DIGITISED from the lines of the drawing.
# - `check_values.csv`: values from a second route (scipy, no code of this page), with the tolerance each must meet.
#
# The paper prints no table of pulse voltages. The measured $b$ and $D_\pm$ are plotted (Figs. 7 and 8), so $U(T_I)$ and $m_{ln}$ could be recovered by digitising
# them; the page did not do that and works from the printed fits.

# %%
_win = load_data("landesfeind-gasteiger-2019-fig6-windows.csv", page=PAGE)
_f6 = load_data("landesfeind-gasteiger-2019-fig6.csv", page=PAGE)
_f8 = load_data("landesfeind-gasteiger-2019-fig8-D.csv", page=PAGE)
_f7 = load_data("ehrl-2017-fig7.csv", page=PAGE)
_cv = load_data("check_values.csv", page=PAGE).set_index("name")
for _n in ("landesfeind-gasteiger-2019-fig6.csv", "landesfeind-gasteiger-2019-fig6-windows.csv", "landesfeind-gasteiger-2019-fig8-D.csv",
           "ehrl-2017-fig7.csv", "check_values.csv"):
    print(cite_data(load_meta(_n, page=PAGE)))
assert tuple(_f7.T_I_s) == M.FIG7_TI
_cells = ("DMC_1M_20C", "DMC_1M_50C", "EMC_1M_50C")
DATA = {
    "win": {int(r.temperature_C): (r.window_low, r.window_high) for r in _win.itertuples()},
    "fig6": {int(k): g[["one_minus_tau_star", "U_over_UTI"]].to_numpy(float) for k, g in _f6.groupby("temperature_C")},
    "fig8": {(r[1], r[2], int(r[3])): tuple(r[4:7]) for r in _f8.itertuples()},
    "fig7": _f7.t_plus.to_numpy(float),
    "check": _cv.value.to_dict(),
    "ladder_names": [f"{q}_{k}{u}" for q, u in (("U_end_of_pulse", "_mV"), ("c_anode_end_of_pulse", "_M"), ("b_ratio", "")) for k in _cells],
    # Second route for the 2017 curve at 300, 400, 500, 1000, 2000 and 3000 s: another finite-volume code with nodes on the electrode
    # faces and scipy's Radau, 4 digits (independent plan check of this page); first U at T_I, then the window
    "fig7_route2": (np.array([0.4780, 0.4830, 0.4897, 0.5313, 0.5959, 0.6343]), np.array([0.4775, 0.4821, 0.4883, 0.5280, 0.5911, 0.6290])),
}
_d = {k: DATA["fig8"][k, 1.0, 50][0] / (1e10 * float(M.d_lg(k, 1.0, M.CELL_T[50]))) - 1 for k in ("DMC", "EMC")}
say("At 1 M and 50 °C the plotted $D_\\pm$ is <<a:+.0f>> % (EC:DMC) and <<b:+.0f>> % (EC:EMC) from the fit of Table II.", a=100 * _d["DMC"], b=100 * _d["EMC"])

# %% [markdown]
# ## PyMRM implementation
#
# `PulseBatch` solves many cells in one Newton system; the unknown $c$ has the shape (cells along $x$, experiments).
#
# - Grid: finite volumes in $z=x/l$, clustered at both electrodes.
# - Boundary conditions: the anion flux is zero at both electrodes. `construct_grad` gets $dc/dn=0$ (outward normal) and the migration term is switched off at the two end
#   faces, so the total flux there is exactly zero. The concentration at the electrode follows afterwards from
#   $D^*\,dc/dx=-(1-t_+)\,i/(F\varepsilon)$ with `compute_boundary_values`.
# - `construct_grad`, `construct_div` (Cartesian, `nu=0`) and the matrix that averages to the faces (`construct_convflux_upwind` plus gradient times distance) are assembled once. The Jacobian adds the derivatives of $D$ and $t_+$ through `construct_coefficient_matrix`.
# - Time: BDF2 in $\sqrt{t}$, restarted at the interrupt in $\sqrt{t-T_I}$, because the face concentration starts linearly in these variables. The first step of each part is implicit Euler.
# - The electrolyte and the cell are arguments, so the 2017 and 2019 cells run through the same code.

# %%
_b = M.PulseBatch([M.lg_pulse(C0, s, 50, 1.0, DATA["win"]) for s in ("DMC", "EMC")], M.Grid())
_c = np.linspace(0.8, 1.2, 100).reshape(_b.shape)
_j = M.check_jacobian(lambda x: tuple(1e3 * v for v in _b.rate(x.reshape(_b.shape), 1)), _c)
assert _j["ok"]
print("Jacobian against central differences: ok, relative error below 1e-6 " + f"(here {_j['max_rel_error']:.1e})")
B = M.run(C0, None, DATA)
CHECK = assert_check_values(M.check_values(B["limit"], DATA["win"]), page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. The 2017 curve

# %%
fo7, direct, window, long, read, true7 = B["fig7"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
_o = np.argsort(M.FIG7_TI)
ax[0].plot(M.FIG7_TI, read, "k+", ms=10, mew=1.6, label="Ehrl et al. 2017, Fig. 7 (digitised simulation)")
ax[0].plot(M.FIG7_TI, direct, "C0.-", lw=1.4, label="this model, 2017 recipe")
ax[0].plot(M.FIG7_TI, long, "C3.--", lw=1.4, label="this model, 2019 recipe on the same pulses")
ax[0].axhline(true7, color="0.5", lw=1)
ax[0].set(xlabel="pulse time $T_I$ (s)", ylabel="reported $t_+$ (-)", title="Same cell, two recipes")
ax[0].legend(fontsize=8)
_g = np.geomspace(0.02, 1.0, 80)
ax[1].semilogx(_g, M.rho(_g), "k-", lw=1.4)
for _s, _mk, _cl in (("DMC", "o", "C0"), ("EMC", "s", "C1")):
    _x = np.array([B["place"][f"Fo_{_s}_{th}"] for th in (20, 30, 40, 50)])
    ax[1].plot(_x, M.rho(_x), _mk, color=_cl, label=f"2019, 1 M {M.SOLVENTS[_s]}, 20 to 50 °C")
for _T, _mk in ((360, "^"), (960, "v")):
    _x = B["place"][f"Fo_2017_1M_{_T}"]
    ax[1].plot(_x, M.rho(_x), "k" + _mk, label=f"2017, 1 M, {_T} s ({'used' if _T == 360 else 'not used'})")
ax[1].set(xlabel="Fo = $D^*T_I/l^2$ (-)", ylabel="$U(T_I)$ over semi-infinite value (-)", title="Where the pulses lie")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

say("The model reproduces all <<n>> points: the largest gap is <<a:.4f>> with $U$ taken at the end of the pulse and <<w:.4f>> with the window "
    "0.15 ± 0.075. The part II text says that for about 500 s the deviation is below 5 % (p. A2724); the model gives <<d:.1f>> %. **The same 500 s pulse in "
    "the 2019 recipe would give <<e:.1f>> %**, because it reads $U(T_I)$ from the window and $1-t_+=b/a$ carries the whole factor $\\rho_w$ and not its square root. At 3000 s the 2019 recipe "
    "would report <<l:.3f>> where the 2017 recipe reports <<m:.3f>> and the input is <<t:.3f>>.",
    n=len(read), a=B["c13_gap_direct"], w=B["c13_gap_window"], d=100 * B["c13_dev_500"], e=100 * B["c13_dev_500_2019"], l=B["c13_t_3000_2019"], m=direct[-1], t=true7)

# %% [markdown]
# ### R2. Where the 2019 pulses lie, and which length to compare

# %%
_p = B["place"]
say("At 1 M in EC:DMC the 15 min pulse has Fo = <<a:.2f>>, <<b:.2f>>, <<c:.2f>> and <<d:.2f>> at 20, 30, 40 and 50 °C. In the group's measured 2017 cell "
    "(another salt, LiClO4 in EC:DEC; $D=2.36\\cdot10^{-6}e^{-0.375c}$ cm²/s, part I, Eq. 18; tortuosity 2.5; 20 layers of 25 µm) the 360 s pulse that was used has <<e:.3f>> and the 960 s pulse that was "
    "not used has <<f:.2f>> at 1 M. So at 30 °C the 1 M pulse of 2019 is about as long, in this measure, as the one set aside in 2017, and at 40 and 50 °C it is longer.",
    a=_p["Fo_DMC_20"], b=_p["Fo_DMC_30"], c=_p["Fo_DMC_40"], d=_p["Fo_DMC_50"], e=_p["Fo_2017_1M_360"], f=_p["Fo_2017_1M_960"])
say("**The length.** The 2019 paper compares $\\sqrt{900\\,\\mathrm{s}\\times 8\\cdot10^{-6}\\,\\mathrm{cm^2/s}}\\approx 850$ µm with 500 µm × 4.8 ≈ 2500 µm (p. A3081). That diffusion length uses "
    "the free-electrolyte diffusivity. Eq. 3 of the same paper has $D^*=D_\\pm/\\tau$, so the distance that belongs with it is $l\\sqrt\\tau$ = <<l:.0f>> µm, and the changes at the two electrodes meet halfway, at <<h:.0f>> µm. "
    "The late decay gives a measure without any length: at 1 M and 50 °C in EC:DMC the pulse lasts <<k:.1f>> times the decay time $1/m_{ln}$, and in the linear cell the voltage has then reached "
    "<<s:.0f>> % of its steady value (<<v:.0f>> % at 20 °C). In numbers, at 1 M and 50 °C in EC:DMC, $\\rho$ would be <<r:.3f>> with $l\\tau$ and is <<q:.3f>> with $l\\sqrt\\tau$.",
    l=B["c18_length_um"], h=B["c18_length_um"] / 2, k=np.pi**2 * _p["Fo_DMC_50"], s=100 * B["c23_steady_50"], v=100 * B["c23_steady_20"], r=B["c18_rho_Ltau"], q=float(M.rho(_p["Fo_DMC_50"])))
_fo, _s, _r = B["shape"]
print("Fo      s-shape*   rho\n" + "\n".join(f"{a:.2f}    {b:.2f}       {c:.2f}" for a, b, c in zip(_fo, _s, _r)))
print(f"* steepest slope over the slope at 1 - tau* = {C0.x_early:.2f} (linear cell); 1.00 is a straight line")
say("**The s-shape test.** Both papers use the s-shape of $U$ against $1-\\tau^*$ as a check; the 2019 paper calls it \"a necessary requirement\" and finds it at every temperature for 2 M in EC:EMC (p. A3087). "
    "In the linear cell the s-shape fades gradually (table above). At Fo = 0.22, about the value of that experiment at 50 °C (<<f:.2f>>), the steepest slope is still <<s:.2f>> times the early one while $1-t_+$ is already <<e:.0f>> % too low "
    "with $U$ at $T_I$. The shape is present there and does not measure the bias.", f=_p["Fo_EMC_2M_50"], s=_s[1], e=100 * (1 - _r[1]))
_x9 = [M.s_shape(_p[f"Fo_2017_{c}M_960"])[0] for c in (1, 2)]
say("In the linear cell the group's measured 960 s pulses of 2017 (Fo <<a:.2f>> at 1 M and <<b:.2f>> at 2 M) would still show it, with ratios of <<c:.2f>> and <<d:.2f>>, while the measured curves do not "
    "(part II, Fig. 12, p. A2727); so its absence there is not explained by the length of the pulse alone.", a=_p["Fo_2017_1M_960"], b=_p["Fo_2017_2M_960"], c=_x9[0], d=_x9[1])
_sh = B["trace_shape"]
say("**Both checks in the model.** At 1 M and 50 °C in EC:DMC the diffusion length of the pulse, taken as the paper takes it, is <<l:.0f>> µm with the published diffusivity, far below 500 µm × 4.8. "
    "And the simulated voltage of the electrolyte that R3 finds, $t_+$ = <<t:.2f>>, has the s-shape: its slope against $1-\\tau^*$ rises to <<r:.2f>> times the slope at <<x0:.2f>>, at $1-\\tau^*$ = <<x:.2f>>, "
    "and then falls to <<z:.0f>> % of the steepest one. For the simulated 3000 s pulse, where part II finds no s-shape (p. A2724), the linear cell gives <<w:.2f>>. "
    "Part II had a second test for its simulated traces, no \"pronounced linear behavior\" against $\\sqrt{t-T_I}$ (p. A2724); it did not use it on measured ones, because the lithium surface disturbs them, and called the s-shape \"the best identifier\" (p. A2727). "
    "The papers judge the shape by eye; the slope ratio is the measure of this page. The measured 50 °C trace of Fig. 6, where the paper calls the step clearly visible, has a ratio of about 1.4 at 0.36 by the same measure (our reading of the digitised points).",
    l=1e6 * np.sqrt(900 * float(M.d_lg("DMC", 1.0, M.CELL_T[50]))), t=B["c7_t_DMC"], r=_sh[0], x0=C0.x_early, x=_sh[1], z=100 * _sh[2], w=_s[3])

# %% [markdown]
# ### R3. The 2019 set in the 2019 cell

# %%
keys, rep, new, q, lin, rise, _k = B["table"]
ix = {k: i for i, k in enumerate(keys)}
print("printed fit -> with the pulse length taken out        t+ and thermodynamic factor")
print(f"{'':12}" + "".join(f"{th:>14} C" for th in M.TEMPS))
for s in ("DMC", "EMC"):
    for c in (0.5, 1.0, 2.0):
        i = [ix[s, c, th] for th in M.TEMPS]
        print(f"{M.SOLVENTS[s]} {c:.1f} M" + "".join(f"  {rep[j, 0]:6.3f}->{new[j, 0]:6.3f}" for j in i) + "   t+")
        print(f"{'':12}" + "".join(f"  {rep[j, 1]:6.2f}->{new[j, 1]:6.2f}" for j in i) + "   TDF")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
for a, s in zip(ax, ("DMC", "EMC")):
    i = [ix[s, 1.0, th] for th in M.TEMPS]
    a.plot(M.TEMPS, rep[i, 0], "ko-", label="printed fit (Table III)")
    a.plot(M.TEMPS, new[i, 0], "C0s--", label="with the pulse length taken out")
    for j, (lab, th, val, _, _, same) in enumerate([v for v, w in zip(B["independent"], M.INDEPENDENT) if w[1] == s]):
        a.plot(th, val, "^vD<>"[j], color=f"C{j + 1}", mfc="none", label=lab.replace(" C", " °C"))
    a.set(xlabel="temperature (°C)", title=f"1 M LiPF6 in {M.SOLVENTS[s]}")
    a.legend(fontsize=7, loc="upper left")
ax[0].set_ylabel("$t_+$ (-)")
ax[0].set_ylim(-0.05, 0.82)
plt.tight_layout()
plt.show()

assert _k["rest_h"] < 3.75
print(f"longest rest simulated: {_k['rest_h']:.1f} h")
for s in ("DMC", "EMC"):      # the trends of the paper, with the pulse length taken out
    assert all(new[ix[s, c, 50], 0] > new[ix[s, c, 0], 0] for c in (0.5, 1.0, 2.0))
    assert all(new[ix[s, 0.5, th], 0] > new[ix[s, 2.0, th], 0] for th in M.TEMPS)
_u = [ix["DMC", 1.0, th] for th in (0, 50)]
print(f"rise of t+ from 0 to 50 C, 1 M EC:DMC: printed {np.diff(rep[_u, 0])[0]:.2f}, with the pulse length taken out {np.diff(new[_u, 0])[0]:.2f}")
_rep, _need, _t, _ = B["headline"]
say("**At 1 M and 50 °C the recipe reports <<a:.2f>> (EC:DMC) and <<b:.2f>> (EC:EMC) for electrolytes that have <<c:.2f>> and <<d:.2f>>.** The diffusivity comes back from Eq. 3 within <<e:.2f>> % at all 36 conditions, "
    "so only $b$ is affected. With the windows moved between centres of 0.10 and 0.25 and $D$ changed by ±15 %, all combinations, the fall of $t_+$ stays between <<lo:.2f>> and <<hi:.2f>>. "
    "At 20 °C the fall is <<f:.3f>> and <<g:.3f>>.", a=_rep[0], b=_rep[1], c=_need[0], d=_need[1], e=100 * B["c5_D_error"], lo=B["c7_fall_least"], hi=max(B["corners"][1]),
    f=rep[ix["DMC", 1.0, 20], 0] - new[ix["DMC", 1.0, 20], 0], g=rep[ix["EMC", 1.0, 20], 0] - new[ix["EMC", 1.0, 20], 0])
_bd = {k: [f * abs(v) for f, v in zip(M.T_BOUND[k], M.T_P[k[0]][k[1]])] for k in M.T_BOUND}
_tx = {k: "{:.2f}, {:.2f} and {:.2f}".format(*v) for k, v in _bd.items()}
_fall = {(s, th): rep[ix[s, 1.0, th], 0] - new[ix[s, 1.0, th], 0] for s in ("DMC", "EMC") for th in (20, 50)}
assert all(_fall[s, 50] > max(_bd[s, 50]) and _fall[s, 20] < max(_bd[s, 20]) for s in ("DMC", "EMC"))
assert sum(_bd["DMC", 50]) < _fall["DMC", 50] and sum(_bd["EMC", 50]) > _fall["EMC", 50]
say("*Against the scatter.* The printed 90 % bounds of the three constants of the $t_+$ fit are worth <<a>> (EC:DMC) and <<b>> (EC:EMC) at 1 M and 50 °C (Table III). The paper adds that systematic errors, for example from "
    "cell building, are not in its error analysis (p. A3091). The shift is larger than each of the bounds. Their correlation is not printed, so the band of the fit at 1 M is unknown; added up, those of EC:EMC (<<c:.2f>>) exceed the shift, "
    "those of EC:DMC (<<d:.2f>>) do not. At 20 °C the bounds are <<e>> and <<f>>, and the shift is smaller than the largest of them. The fits for EC:EMC are weaker (R² of $t_+$ from 0.293 at 0 °C to 0.906 at 50 °C), so EC:DMC carries the result.",
    a=_tx["DMC", 50], b=_tx["EMC", 50], c=sum(_bd["EMC", 50]), d=sum(_bd["DMC", 50]), e=_tx["DMC", 20], f=_tx["EMC", 20])
say("**A shorter pulse removes the effect in the model.** The same two electrolytes with a pulse of 2 min are reported with a shift of <<a:.4f>> at most; with 5 min the reported $t_+$ is up to <<b:.3f>> too high. "
    "The window moves with the pulse: at 50 °C it lies <<c:.0f>> to <<d:.0f>> s after the interrupt for a 15 min pulse and <<e:.0f>> to <<f:.0f>> s for a 2 min pulse; the 2019 cells were sampled every 3 s (Table I).",
    a=B["c7_short_shift"], b=B["c7_middle_shift"], **{k: float(M.rest_of_x(DATA["win"][50][j])) * T for k, j, T in (("c", 0, 900), ("d", 1, 900), ("e", 0, 120), ("f", 1, 120))})
say("**The thermodynamic factor.** The paper states that up to 2.0 M the TDF increases with temperature for all solvents (p. A3092). With the pulse length taken out the rise from 0 to 50 °C falls to at most <<r:.2f>> of the printed one in <<n>> of 6 cases (two solvents, 0.5, 1 and 2 M); "
    "for 2 M in EC:EMC it changes sign (<<x:.2f>> becomes <<y:.2f>>).", r=np.ceil(100 * B["c8_ratio_max"]) / 100, n=B["c8_count"], x=rise["EMC", 2.0][0], y=rise["EMC", 2.0][1])
_f = lambda s, th: 1 / q[ix[s, 1.0, th]]
say("**What it means for a cell model.** With the pulse length taken out $a$ is unchanged, but $(1-t_+)/D$, and with it the salt concentration difference at a given current, is larger by $1/q$: <<a:.2f>> and <<b:.2f>> at 50 °C, <<c:.2f>> and <<d:.2f>> at 30 °C, <<e:.2f>> and <<f:.2f>> at 20 °C (1 M, EC:DMC and EC:EMC).",
    a=_f("DMC", 50), b=_f("EMC", 50), c=_f("DMC", 30), d=_f("EMC", 30), e=_f("DMC", 20), f=_f("EMC", 20))
say("**The printed example and the measured points of the text.** For 1 M in EC:DMC at 40 °C the paper prints $a$ = 1.43 and $b$ = 0.75 (p. A3087), which give $t_+$ = <<a:.3f>>; the closed form turns this into <<b:.3f>>, and the TDF of <<c:.2f>> into <<d:.2f>>. "
    "The text also prints measured values at 1 M in EC:DMC. Their $D$ is <<e:.0f>> and <<f:.0f>> % above the fit at 20 and 30 °C (p. A3091), and with these $t_+$ goes from 0.27 to <<g:.2f>> and from 0.41 to <<h:.2f>> (p. A3092). "
    "These two diffusivities lie outside the ±15 % tried above, on the side of a larger shift.",
    a=1 - 0.75 / 1.43, b=B["c10_t"], c=1.43**2 / 0.75, d=B["c10_tdf"], e=100 * (B["measured"][0][1] - 1), f=100 * (B["measured"][1][1] - 1), g=B["c16_t_20"], h=B["c16_t_30"])

# %% [markdown]
# ### R4. What speaks against the shift, and what the model leaves out

# %%
print(f"{'independent value':<50}{'t+':>7}{'printed':>9}{'length out':>11}   closer")
for lab, th, val, pr, co, same in B["independent"]:
    print(f"{lab:<50}{val:7.3f}{pr:9.3f}{co:11.3f}   {'neither' if abs(pr - co) < 0.005 else 'printed' if abs(pr - val) < abs(co - val) else 'length out'}{'' if same else ' (another solvent mixture)'}")
print("length out: with the pulse length taken out. Lehnert et al.: constants fitted over all their concentrations, volume frame.")
print("2019 values between set points: mean of the two neighbouring fits (CHOSEN)")
_i = [ix["DMC", 1.0, t] for t in (20, 30)]
assert B["c22_printed_closer"] == B["c22_n"]
_emc20 = max(v[2] for v in B["independent"] if "EMC" in v[0] and v[1] == 20)
say("**Between 20 and 25 °C the printed value is closer to each of the <<s>> sources compared (<<m>> values, <<z>> of them simulated).** All <<m>> lie above the fits of Table III, by <<al:.2f>> to <<am:.2f>>. For 1 M in EC:EMC at 20 °C the text of the paper also gives 0.16 (measured) and 0.22 (its other fit, p. A3092); against these the largest distance is <<am1:.2f>> and <<am2:.2f>>. Two NMR sets that the paper quotes on the same page are not in this list: Feng et al. at room temperature in another mixture, about 0.25 to 0.3, at the level of the printed EC:DMC values, and Krachkovskiy et al. at 30 °C, about 0.31 to 0.34, below them. The paper itself calls the agreement with Nyman good within experimental error and its values slightly below that of Farkhondeh. Nyman's one measurement stands in the table in two frames of reference and counts once. The same holds for the thermodynamic factor: "
    "Farkhondeh et al. give 2.3 at 25 °C for EC:DMC (quoted on p. A3092), the printed fits <<a:.2f>>, with the pulse length taken out <<b:.2f>>. "
    "Taking the pulse length out is thus no improvement against any of the independent values at these temperatures. That fits a second effect that lowers the reported $t_+$ (below). At 35 °C the NMR value lies closer to the value with the pulse length taken out; NMR gives "
    "self-diffusion coefficients, not the same quantity. None of the values listed here was obtained at 50 °C, where the effect is largest. "
    "The 2019 paper itself finds \"no consistency in the literature\" on how $t_+$ depends on concentration and temperature (p. A3093).",
    am1=_emc20 - 0.16, am2=_emc20 - 0.22, al=B["c22_above_least"], am=B["c22_above_most"], s=B["c22_sources"], m=B["c22_n"], z=B["c22_simulated"], a=rep[_i, 1].mean(), b=new[_i, 1].mean())
_rows = B["fig6"]
_share = B["fig6_share"]
print("Fig. 6, 2 M EC:EMC: slope over intercept in the printed windows (semi-infinite: -1), finite cell with D of Table II and of Fig. 8e")
print("  T (C)   Fo (II)  Fo (8e)   measured   cell (II)  cell (8e)  points")
print("\n".join(f"  {a:4d}   {b:.3f}    {c:.3f}    {m:7.3f}    {k1:7.3f}    {k2:7.3f}     {n:3d}" for a, b, c, _, m, k1, k2, n, _ in _rows))
print("\nFIT: finite cell plus one decaying voltage. Share of the extrapolated U(T_I) in that voltage, and the share that would cancel the shift (negative: the straight line reads too high)")
print("  T (C)   Table II: fitted  cancels    Fig. 8e: fitted  cancels    cell alone, free scale and Fo: factor on Table II, rms")
print("\n".join(f"  {a:4d}            {b:6.3f}  {c:7.3f}            {d:6.3f}  {e:7.3f}       {g:.2f}  {h:.4f}" for a, b, c, d, e, _, _, g, h in _share))
say("**The measured traces relax faster than the finite cell**, in <<n>> of 7 windows and with either diffusivity, and at −10 °C too, where the cell length plays hardly any part ($\\rho$ = <<r:.4f>>, measured <<m:.2f>>, finite cell <<c:.2f>> with the fit of Table II). "
    "Between 20 and 50 °C the diffusivities measured at 2 M (Fig. 8e) are <<d1:.0f>> to <<d2:.0f>> % higher than that fit, and with them <<g1:.0f>> to <<g2:.0f>> % of the gap goes. The cause of the rest is not established.",
    n=B["c20_steeper"], r=_rows[0][3], m=B["c20_measured_m10"], c=B["c20_model_m10"], d1=100 * (B["fig6_d_ratio"][0] - 1), d2=100 * (B["fig6_d_ratio"][1] - 1), g1=100 * B["c24_gap_least"], g2=100 * B["c24_gap_most"])
_h, _e = _share[-1], B["fig6_ends"]
_h2 = next(v for v in _share if v[0] == 20)
_p2 = rep[ix["EMC", 2.0, 20], 0]
_q2 = 1 - (1 - _p2) * (1 - _h2[3]) / (1 - _h2[4]) - _p2          # 1 - t+ is proportional to U(T_I) / rho_w
_f8 = [v[7] * a[1] / a[2] for v, a in zip(_share, _rows) if v[0] >= 20]
say("**A second effect can be about as large.** An extra voltage that decays within minutes, for example from the lithium surface, would make the traces fall faster and would lower the reported $t_+$, against the effect of this page. "
    "The linear cell plus one such voltage, three constants FITTED per trace from the start of the window to $1-\\tau^*$ = 0.8, follows the seven traces within <<q:.3f>> (rms) with either diffusivity. "
    "At 50 °C, with the measured diffusivity, the fit gives that voltage <<a:.0f>> % of the extrapolated one, and <<b:.0f>> % would cancel the shift. At the two ends of the error bar of $D_\\pm$ it is <<c:.0f>> against <<d:.0f>> % and <<e:.0f>> against <<f:.0f>> %, "
    "and with the fit of Table II <<g:.0f>> against <<h:.0f>> %. At 20 °C it is <<a2:.0f>> against <<b2:.0f>> %: there the second effect would be much the larger one, and the printed $t_+$ of <<p2:.2f>> at 2 M would be too low by about <<q2:.2f>>. This is a possible reading, not a measurement: the fit separates an extra voltage only poorly from a larger diffusivity. The cell alone, with a free scale and a free Fo (<<u:.2f>> to <<v:.2f>> times the Table II value, <<u8:.2f>> to <<v8:.2f>> times the measured one between 20 and 50 °C), "
    "draws the same traces within <<w:.3f>> (rms); in that reading there is no second effect and the shift is larger. So the net error of the measured $t_+$, and even its sign, is open.",
    a2=100 * _h2[3], b2=100 * _h2[4], p2=_p2, q2=_q2, u8=min(_f8), v8=max(_f8), q=B["c25_rms"], a=100 * _h[3], b=100 * _h[4], c=100 * _e[0][0], d=100 * _e[0][1], e=100 * _e[1][0], f=100 * _e[1][1], g=100 * _h[1], h=100 * _h[2],
    u=min(v[7] for v in _share), v=max(v[7] for v in _share), w=B["c25_rms_free"])
say("Fig. 6 is for 2 M in EC:EMC. At 1 M and 50 °C in EC:DMC an extra voltage would have to be about <<s:.0f>> % of the extrapolated one, <<v:.0f>> mV, to cancel the shift. "
    "The authors suspect the re-forming SEI behind the deviations at short times and expect it to form \"more or less instantaneously at room temperatures and above\" but perhaps more slowly at low temperatures (p. A3087).",
    s=100 * B["c19_extra_share"], v=B["c19_extra_mV"])
_l = [i for i, k in enumerate(keys) if k[1] == 0.1]
say("**A witness at low concentration.** Valøen and Reimers found the temperature dependence of $t_+$ negligible at infinite dilution (p. A886). For 0.1 M in EC:DMC the printed $t_+$ rises by <<a:.2f>> between 10 and 50 °C; the values with the pulse length taken out spread over <<b:.3f>>, with TDF from <<e:.2f>> to <<f:.2f>> (printed <<g:.2f>> to <<h:.2f>>, 1 expected at infinite dilution). "
    "This is compatible with their idea and no proof: in these cells the concentration at the electrodes swings between <<c:.2f>> and <<d:.2f>> M, far beyond the 20 % that part II recommends (p. A2724).",
    a=B["c12_spread_reported"], b=B["c12_spread"], c=B["c12_c_low"], d=B["c12_c_high"], e=new[_l, 1].min(), f=new[_l, 1].max(), g=rep[_l, 1].min(), h=rep[_l, 1].max())

# %% [markdown]
# **Later work on the same electrolyte.** Lehnert et al. (2024, arXiv 2401.09173) polarised Li-Li cells with 0.5 M LiPF6 in EC:EMC and found responses that deviate in kind from the
# theory; they ascribe this to additional porous structures on the lithium electrodes and doubt that such cells give accurate parameters. A second preprint (2025, arXiv 2512.13225) gets $t_+$ from
# molecular simulation (−20 to 20 °C) and electrophoretic NMR (20 °C), without lithium electrodes, and sees no visible trend with temperature or concentration in the simulations. It names the 2019 set, and it holds porous lithium and
# surface layers on the electrodes, which change the measured voltage, probably responsible for the difference, not the length of the pulse. That could be the second effect fitted above. Which of the two causes is the larger one is not established here.
# A text search of the two preprints found no remark on the pulse length of 2019. Two web searches (24 December 2026) found no published correction of the 2019 set for it; that is not proof that there is none.

# %% [markdown]
# ### R5. The older sets

# %%
_n = M.nyman(1.0)
say("**Nyman et al. (2008)**, 25 °C, EC:EMC. Table 3 (p. 6364) gives the diffusivity \"with respect to the thermodynamic driving force\" (Table 1, p. 6360). Fick's law needs that value times TDF·$c_{tot}/c_0$·$(1-c\\bar V)$, by their own Table 1: "
    "<<a:.2f>>·10⁻¹⁰ becomes <<b:.2f>>·10⁻¹⁰ m²/s at 1 M. TDF·$c_{tot}/c_0$ alone is <<f:.2f>> at 1 M and <<g:.2f>> at 2 M with $c_{tot}=c_0+2c$, and <<h:.2f>> at 1 M with $c_{tot}=c_0+c$ (the paper does not say which). "
    "Table 3 prints −0.74678$c$ in the TDF; Fig. 9 (p. 6362) prints plus. With minus the TDF at 1 M is <<m:.3f>>, with plus <<p:.2f>>, so the page takes plus. $t_+$ is <<s:.2f>> against the solvent and <<r:.2f>> against the room. "
    "Their pulses last 60 s in the examples of Fig. 10, and a numerical cell model is fitted to them, so the formula discussed here is not used.",
    a=1e10 * _n["D_thermo"], b=1e10 * _n["D_fick"], f=_n["factor"], g=B["c2_factor_2M"], h=B["c2_factor_alt"], m=M.nyman(1.0, -1)["tdf"], p=_n["tdf"], s=_n["t_solvent"], r=_n["t_room"])
say("**Valøen and Reimers (2005)**, PC/EC/DMC: $t_+$ = 0.38 for all conditions, from Hittorf cells at 21 °C (p. A886). Their Eq. 14 prints ln[D], but the coefficients of Table II give a diffusivity of the size they report only as log₁₀ (<<a:.2f>>·10⁻⁶ cm²/s at 1 M and 25 °C; with ln, <<b:.1f>>·10⁻³). "
    "They also quote the criterion of Hafezi and Newman (2000, not read here): diffusion is semi-infinite as long as $\\sqrt{4Dt_i}<L/2$ (p. A888), that is Fo < 1/16. It is strict: at the limit $\\rho$ is still <<r:.4f>>. "
    "With $D^*$ it holds at <<n>> of the <<m>> points of the 2019 grid (three solvents, seven temperatures, six concentrations, including points that the authors discarded). For 1 M in EC:DMC at 50 °C it allows <<t:.0f>> s.",
    a=1e10 * M.valoen_d(1.0, 298.15), b=1e7 * M.valoen_d(1.0, 298.15, False), r=float(M.rho(1 / 16)), n=B["c11_count"], m=B["c11_n"], t=900 / 16 / _p["Fo_DMC_50"])

# %% [markdown]
# ## Validation

# %%
_lad = B["ladder"]
print("  n   U(T_I) (mV)                      b over input")
for k_, v_ in _lad.items():
    print(f"{50 * k_:4d}  " + "  ".join(f"{x:.5f}" for x in v_[:3]) + "    " + "  ".join(f"{x:.5f}" for x in v_[6:]))
say("**Refinement.** Cells and time steps are refined together (EC:DMC 20 °C, EC:DMC 50 °C, EC:EMC 50 °C). The orders of $U(T_I)$ from successive differences (self-convergence, three levels) are <<a:.2f>> to <<b:.2f>>. "
    "The limit from the two finest levels agrees with the independent scipy solution of the check table within $5\\cdot10^{-4}$ (here <<c:.0e>>). On the grid of the results (100 cells) $U(T_I)$ is off by <<d:.1e>> and $b$ by <<e:.1e>>, relative. "
    "The limit on this error of $U(T_I)$ (2e-4) was tightened after the page's own value was seen.",
    a=B["c3_order_min"], b=B["c3_order_max"], c=B["c3_rich_gap"], d=B["c3_grid_error"], e=B["c3_b_error"])
say("**Steady state.** A very long pulse ends at the concentrations that a quadrature of $D/(1-t_+)$ gives: gaps <<a:.1e>> and <<b:.1e>> M at anode and cathode.", a=B["c4_anode_gap"], b=B["c4_cathode_gap"])
say("**Closed form.** Over the 36 conditions the ratio $b$ over input in the nonlinear cell differs by at most <<a:.3f>> from $\\rho_w(\\mathrm{Fo})$. This tests the code and the size of the nonlinearity; it is no evidence about the electrolyte. At 0.1 M in EC:DMC the closed form gives a $t_+$ of <<b:.2f>> to <<c:.2f>> between 10 and 50 °C where the nonlinear cell gives <<d:.2f>> to <<e:.2f>>.",
    a=B["c6_gap"], b=B["dilute_linear"].min(), c=B["dilute_linear"].max(), d=new[_l, 0].min(), e=new[_l, 0].max())
say("**The 2017 curve by another code** (finite volumes with nodes on the faces, Radau): largest difference <<a:.4f>> at the six points from 300 s on.", a=B["c13_second_route"])
say("**Identities.** They hold by construction and test the coding only: the salt content changes by less than $10^{-12}$ (here <<s:.0e>>), and the recipe applied to the electrolyte with the pulse length taken out returns the printed $t_+$ within $10^{-5}$ (here <<c:.0e>>).", s=B["salt"], c=max(B["closure"], B["c7_closure"]))
say("Of the check table, the cell rows ($U(T_I)$, anode concentration, $b$ ratio) come from another discretisation and time integrator; the correlation, series and quadrature rows repeat the same formulas in other code and guard the transcription only.")

# %% [markdown]
# ### Claims and break table
#
# The thresholds were set with the planning values of these quantities known. Each break row injects one defect or one competing reading and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_tdf", "bound", dict(min=1.9, max=2.1, basis=CH, note="Nyman TDF at 1 M with the sign of Fig. 9")),
    ("c2_factor_1M", "bound", dict(min=2.1, basis=CH, note="TDF c_tot/c_0 at 1 M, c_tot = c_0 + 2c")),
    ("c2_factor_alt", "bound", dict(min=2.1, basis=CH, note="the same with c_tot = c_0 + c")),
    ("c2_factor_2M", "value", V(1e-6)),
    ("c3_order_min", "bound", dict(min=1.7, max=2.2, basis="theory", note="second order; self-convergence, three cells")),
    ("c3_order_max", "bound", dict(min=1.7, max=2.2, basis="theory", note="the same, largest")),
    ("c3_rich_gap", "bound", dict(max=5e-4, basis=CH, note="limit of U(T_I) against the scipy check rows")),
    ("c3_grid_error", "bound", dict(max=2e-4, basis=CH, note="U(T_I) on the grid of the results")),
    ("c3_b_error", "bound", dict(max=1e-3, basis=CH, note="b on the grid of the results")),
    ("c4_anode_gap", "bound", dict(max=1e-4, basis=CH, note="M; long pulse against quadrature")),
    ("c4_cathode_gap", "bound", dict(max=1e-4, basis=CH, note="M; long pulse against quadrature")),
    ("c5_D_error", "bound", dict(max=5e-3, basis=CH, note="D from Eq. 3 over the input, 36 conditions")),
    ("c6_gap", "bound", dict(max=0.03, basis=CH, note="b ratio against the closed form, 36 conditions")),
    ("c7_t_DMC", "value", V(1e-3)),
    ("c7_t_EMC", "value", V(1e-3)),
    ("c7_fall_DMC", "value", V(1e-3)),
    ("c7_reported_DMC", "value", V(1e-3)),
    ("c7_fall_least", "bound", dict(min=0.10, basis=CH, note="18 corners: two solvents, window centre 0.10 to 0.25, D within 15 %")),
    ("c7_short_shift", "bound", dict(max=2e-3, basis=CH, note="2 min pulse, both solvents")),
    ("c7_middle_shift", "value", V(1e-2)),
    ("c8_ratio_max", "bound", dict(max=0.5, basis=CH, note="rise of TDF with the pulse length taken out over the printed one, 0 to 50 C")),
    ("c8_count", "exact", dict(margin=B["c8_margin"], min_margin=0.05, note="of 6 cases with the rise at least halved")),
    ("c10_t", "bound", dict(min=0.30, max=0.35, basis=CH, note="printed example a = 1.43, b = 0.75")),
    ("c10_tdf", "value", V(1e-4)),
    ("c11_count", "exact", dict(margin=B["c11_margin"], min_margin=1e-3, note="of 126 grid points with Fo < 1/16")),
    ("c12_spread", "bound", dict(max=0.04, basis=CH, note="t+ at 0.1 M EC:DMC, 10 to 50 C; strongly nonlinear")),
    ("c12_spread_reported", "value", V(1e-6)),
    ("c12_c_low", "value", V(1e-2)),
    ("c12_c_high", "value", V(1e-2)),
    ("c13_gap_direct", "bound", dict(max=5e-3, basis=CH, note="DIGITISED Fig. 7, 9 points, U at T_I")),
    ("c13_gap_window", "bound", dict(max=5e-3, basis=CH, note="the same with the window")),
    ("c13_second_route", "bound", dict(max=1e-3, basis=CH, note="another code, 6 points, 4 digits")),
    ("c13_dev_500", "value", V(1e-2)),
    ("c13_dev_500_2019", "value", V(1e-2)),
    ("c13_t_3000_2019", "value", V(1e-3)),
    ("c14_Fo_DMC_50", "value", V(1e-6)),
    ("c14_Fo_DMC_20", "value", V(1e-6)),
    ("c14_Fo_2017_used", "value", V(1e-6)),
    ("c14_Fo_2017_left", "value", V(1e-6)),
    ("c15_shape_022", "value", V(1e-4)),
    ("c15_shape_cell", "bound", dict(min=1.25, basis=CH, note="s-shape of the simulated trace, 1 M EC:DMC 50 C; the 3000 s pulse without it: below 1.2")),
    ("c16_t_20", "value", V(1e-3)),
    ("c16_t_30", "value", V(1e-3)),
    ("c17_factor_50", "value", V(1e-3)),
    ("c17_factor_30", "value", V(1e-3)),
    ("c17_factor_20", "value", V(1e-3)),
    ("c18_length_um", "value", V(1e-6)),
    ("c18_rho_Ltau", "value", V(1e-4)),
    ("c19_extra_share", "value", V(5e-3)),
    ("c19_extra_mV", "value", V(5e-3)),
    ("c20_steeper", "exact", dict(margin=B["c20_margin"], min_margin=0.02, note="of 7 windows of DIGITISED Fig. 6, with either diffusivity")),
    ("c20_measured_m10", "value", V(1e-3)),
    ("c20_model_m10", "value", V(1e-3)),
    ("c21_shift_20_DMC", "value", V(5e-3)),
    ("c21_shift_20_EMC", "value", V(5e-3)),
    ("c22_printed_closer", "exact", dict(margin=B["c22_margin"], min_margin=0.01, note="of 5 independent values of t+ at 20 to 25 C, four sources")),
    ("c23_steady_50", "value", V(1e-4)),
    ("c24_gap_least", "bound", dict(min=0.35, basis=CH, note="part of the slope gap of Fig. 6 closed by the measured D, 20 to 50 C, least")),
    ("c24_gap_most", "bound", dict(max=0.75, basis=CH, note="the same, most")),
    ("c22_above_least", "value", dict(rtol=2e-2, note="the five values above the printed fit, least")), ("c22_above_most", "value", dict(rtol=1e-2, note="the same, most")),
    ("c25_share_20_over_needed", "bound", dict(min=3.0, basis=CH, note="as c25_share_over_needed, at 20 C")),
    ("c25_share_over_needed", "bound", dict(min=0.7, max=1.3, basis=CH, note="FITTED extra voltage over the one that cancels the shift, 2 M EC:EMC, 50 C, measured D")),
    ("c25_rms", "bound", dict(max=0.01, basis=CH, note="FIT with the extra voltage, seven traces, both D")),
    ("c25_rms_free", "bound", dict(max=0.015, basis=CH, note="FIT of the cell alone with a free scale and Fo, seven traces")),
    ("salt", "bound", dict(max=1e-12, basis="identity", structural=True, note="zero flux at both ends and a conservative scheme")),
    ("closure", "bound", dict(max=1e-5, basis="identity", structural=True, note="the correction is iterated until this holds")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("Nyman Table 3 with its printed minus sign", replace(C0, nyman_sign=-1), ("nyman",)),
    ("ideal solution, TDF = 1, in Nyman's conversion", replace(C0, nyman_tdf_one=True), ("nyman",)),
    ("electrode value taken from the first cell", replace(C0, face="cell"), ("ladder", "steady")),
    ("results taken from the 50-cell grid", replace(C0, result_level=1), ("ladder",)),
    ("quadrature route only: tortuosity left out", replace(C0, steady_tau=1.0), ("steady",)),
    ("late slope fitted from 0 to 15 % of the time", replace(C0, late=(0.0, 0.15)), ("table",)),
    ("closed form with D/tau^2, the length L tau", replace(C0, tau_power=2), ("table", "closed", "place")),
    ("pulse of 2 min instead of 15 min", replace(C0, T_I=120.0), ("headline", "corners")),
    ("the two shorter pulses of 10 and 2 min, not 2 and 5 min", replace(C0, short=600.0, middle=120.0), ("headline",)),
    ("electrolyte with t+ = 0.33 pulsed for 3000 s", replace(C0, forward=3000.0), ("headline",)),
    ("pulse length not taken out", replace(C0, corrected=False), ("table", "headline")),
    ("2017 curve evaluated with 1 - b/a", replace(C0, fig7_route="b/a"), ("fig7",)),
    ("2019 recipe replaced by the 2017 one on the 2017 pulses", replace(C0, fig7_long="given tdf"), ("fig7",)),
    ("criterion with D instead of D/tau", replace(C0, criterion_star=False), ("closed",)),
    ("Table II diffusivity 15 % higher", replace(C0, d_factor=1.15), ("closed", "place", "ladder")),
    ("measured points evaluated with the fitted D", replace(C0, d_measured=tuple(float(M.d_lg("DMC", 1.0, M.CELL_T[t])) for t in (20, 30))), ("closed",)),
    ("2017 cell with the tortuosity 2.6 of the simulation", replace(C0, e2_tau=2.6), ("place",)),
    ("early slope read at 0.20 instead of 0.10", replace(C0, x_early=0.20), ("shape",)),
    ("finite cell of Fig. 6 with three times the Fo", replace(C0, fig6_fo_factor=3.0), ("fig6",)),
    ("measured diffusivity of Fig. 8e read 20 % too high", replace(C0, fig6_d_factor=1.2), ("fig6",)),
    ("cell alone fitted to Fig. 6 without a free scale", replace(C0, fig6_scale=False), ("fig6",)),
    ("sensitivity: Table II instead of Fig. 8e in the trace fit", replace(C0, fig6_measured=False), ("fig6",)),
    ("independent values compared with fits 10 °C warmer", replace(C0, fit_shift=10), ("table",)),
    ("windows of Fig. 6 shifted by 0.05", replace(C0, fig6_shift=0.05), ("fig6",)),
    ("0.1 M cells without the 10 C point", replace(C0, low_temps=(20, 30, 40, 50)), ("table",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))

print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_open = sorted(set(claims.metrics) - {m_ for _, m_, _, c_ in BREAK if c_})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; failed by no row: {', '.join(_open) or 'none'} (identities)")
for _lit, _name in (("0.33", "c7_t_DMC"), ("0.52", "c7_reported_DMC"), ("0.05", "c21_shift_20_DMC"), ("0.2", "c7_fall_DMC")):
    claims.says(_lit, _name)     # the numbers of the opening
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That the published $t_+$ are too high, or that the ones with the pulse length taken out are the true ones: the net error, and its sign, is open (R4). That a measured $a$ or $D_\pm$ changes.
# That Fig. 6 is explained. Anything at −10 °C (the paper reports large errors there), at 0.1 M in EC:EMC (excluded by the authors) or about $t_+$ in EMC:FEC (not computed here). 3 M was left out of the table.
# The paper's trends remain, but weaker: with the pulse length taken out $t_+$ is higher at 50 °C than at 0 °C and lower at 2 M than at 0.5 M in every case of the table. At 1 M in EC:DMC its rise from 0 to 50 °C is about half the printed one.

# %% [markdown]
# ## What pymrm adds
#
# The nonlinear cell, for many experiments in one Newton solve, with the electrolyte and the cell as arguments. That allows the 2017 curve and the 2019 recipe to be tested with the same code.
# The size of the bias itself follows from the one-line series $\rho(\mathrm{Fo})$, without pymrm. The nonlinear cell shows how good the series is: close from 0.5 M up, and too low at 0.1 M (numbers under Validation).
# The condition, and the bias of $t_+$ with too long a pulse, are results of Ehrl et al. (2017). This page adds the size of the effect for the 2019 cell and recipe.

# %% [markdown]
# ## Reuse
#
# - **Before you evaluate a pulse**, call `pulse_bias(D, tau, L, T_I, window)`. It returns Fo and the factor $q$: a recipe with $t_+=1-b/a$ reports $1-t_+$ as $q$ times its input. You supply the diffusivity of the free
#   electrolyte in m²/s (your late decay gives $D^*=D_\pm/\tau$: multiply it by $\tau$, or pass $D^*$ with `tau=1`), the tortuosity, the distance between the electrodes in m, the pulse in s and your window. A diffusivity in cm²/s or a length in mm raises an error. A pulse below 20 s raises an error, which catches a time in minutes only up to 20 min.
# - **For your own electrolyte and cell**, build `Electrolyte(D, t, tdf, T)` from functions of the concentration in mol/L and `Cell(L, eps, tau, area)`, and call `correct([Pulse(el, cell, c0, current, T_I, window)])`. It returns the $t_+$ and TDF that the cell
#   model needs for the recipe to report yours. Use it instead of `pulse_bias` when the electrode concentrations change much: the closed form is for small signals (second line below, and the 0.1 M cells above). At 0.1 M and 0 °C the
#   cathode runs out of salt in the model, and `correct` stops with a Newton error.
# - **A shorter pulse** is the cleaner way, within limits: the voltage falls roughly with the square root of the pulse time, part II warns about the signal-to-noise ratio (p. A2727), and with a very short pulse the fit of the late decay, which starts at
#   15 % of the time to 0.3 mV, gives a wrong $D^*$ (third line below, "D error"). The window moves with the pulse (R3): for a 2 min pulse it lies within seconds of the interrupt, so sample faster than the 3 s of 2019
#   and check for the short-time deviations that the paper ascribes to the lithium surface film. Run your own pulse through `PulseBatch` and `evaluate` first.
# - **If you use the 2019 set in a cell model**, change $t_+$ and TDF together, so that $\mathrm{TDF}\,(1-t_+)$ stays as printed; $D_\pm$ and $\kappa$ stay too. At 30 °C or more run three cases: as printed; with
#   the pulse length taken out, that is $1-t_+$ divided by $q$ and TDF multiplied by $q$, with `Fo, q = pulse_bias(D, 4.8, 500e-6, 900., window)` and $D$ in m²/s from Table II; and with $t_+$ 0.2 higher (CHOSEN). At 20 to 25 °C
#   the other sources lie above the printed values, so there try the higher $t_+$ first. These are cases for a sensitivity study, not the limits of a band: the size and the sign of the net error are open (R4). The second case has the
#   larger salt depletion (by $1/q$, printed under R3), so check a limiting current with it.
# - **Nyman's diffusivity** needs the factor of R5 before it goes into Fick's law.
# - **Related pages:** `J3.17` and `J3.4` (cell models that take such properties as input), `J3.5` (single particle model with an electrolyte correction).

# %%
# Three experiments that are not in the papers, each run forward: known t+ in, reported t+ out, then with the pulse length taken out again
_own = [("250 um, tau 3, 5 min", M.Cell(250e-6, 0.4, 3.0, 1.5e-4), 1.0, 150e-6, 300.0, 3e-10),
        ("2019 cell, 2 mA", M.LG_CELL, 1.0, 2e-3, 900.0, 3e-10),
        ("2019 cell, 20 s", M.LG_CELL, 1.0, 300e-6, 20.0, 5e-10)]
print(f"{'cell and pulse':<22}{'Fo':>6}{'q closed':>10}{'q cell':>8}{'swing of c':>12}{'D error':>9}{'t+ in':>7}{'reported':>10}{'pulse_bias':>12}{'correct()':>11}")
for _lab, _cell, _c, _I, _T, _D in _own:
    _el = M.Electrolyte(lambda c, D=_D: D * np.exp(-0.5 * (c - 1)), lambda c: 0.40 - 0.05 * c, lambda c: 1 + 0.9 * c, 298.15)
    _pu = M.Pulse(_el, _cell, _c, _I, _T)
    _ba = M.PulseBatch([_pu], C0.grid)
    _o = _ba.solve()
    _e = M.evaluate(_ba, _o)
    _fo, _q = M.pulse_bias(float(_el.D(_c)), _cell.tau, _cell.L, _T)
    _back = M.correct([replace(_pu, el=_el.scaled(1 / _e["b_ratio"][0]))], C0.grid)["t"][0]     # starts from the reported set
    print(f"{_lab:<22}{_fo:6.3f}{_q:10.3f}{_e['b_ratio'][0]:8.3f}{(_o['faces'][0][0] - _o['faces'][1][0]) / _c:11.0%} {_e['D_ratio'][0] - 1:9.1%}"
          f"{float(_el.t(_c)):7.3f}{_e['t'][0]:10.3f}{1 - (1 - _e['t'][0]) / _q:12.3f}{_back:11.3f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
