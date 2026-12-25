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
# title: "Smith and Dmello (2016): a sodium-ion desalination cell, and what a faster reaction would save"
# description: "The two-dimensional porous-electrode model of a desalination cell with two sodium intercalation electrodes, rebuilt from the paper and its corrections: where the cell voltage goes, and why a faster reaction saves no more than the paper reports."
# categories: [sec:J, struct:S4, struct:S6, struct:S7, struct:S10, tier:T1, data:tier6]
# date: 2026-12-24
# ---
#
# # Smith and Dmello (2016): a sodium-ion desalination cell, and what a faster reaction would save
#
# **Catalog ID:** `J3.52` · **Structures:** `S4`, `S6`, `S7`, `S10` · **Tier:** T1
#
# **Smith and Dmello (2016) model a cell that desalts water with two sodium-ion battery electrodes. They name the slow
# reaction of NaTi2(PO4)3 as the cause of its high voltage loss, and report that a reaction ten times faster lowers that
# cell's energy by 9 %, 0.15 kWh per m3 of desalinated water (1 mm electrodes, 51 A/m2, full energy recovery; Table III,
# with two interchanged rate constants put right, as the text on p. A534 requires). This page computes why it is not
# more: the potential of NaTi2(PO4)3 hardly changes with its sodium content, so a faster reaction narrows the zone of
# current moving from inlet to outlet, and more than half of the reaction loss removed at 1 mm and 51 A/m2 returns as
# ohmic drop and at the membrane. With 0.5 mm electrodes at the same current this step saves 28 % in this model: half
# the particle surface makes the reaction loss larger, and the ohmic drop is smaller.**
#
# The reason is computed below by changing the slope of the potential (and with it the cut-off voltage). Parts of this are
# in print: the paper reports the moving zone in both cells with a membrane and that a tenfold faster reaction lowers the
# energy by "4-9%" (both p. A534), and Smith (2017) explains the zone by the membrane potential. This page adds the split
# of the voltage, the comparison of the two cells with fast reactions, the faster reaction in a thinner NaTi2(PO4)3
# electrode (the paper varies the thickness of the Na0.44MnO2 cell, Fig. 6), and the test of the slope. Table III lists
# the rate constants of NaTi2(PO4)3 in reverse order; the text on p. A534 requires the other order (see The data).
#
# At 51 A/m2 and with full energy recovery the NaTi2(PO4)3 cell needs 0.43 kWh per m3 more than the Na0.44MnO2 cell, and
# 0.37 of that drives the reaction (runs on a refined grid; the grid of this page gives 0.36 of 0.43). A second code with
# second-order schemes gives 0.38 of 0.44, so each number is good to about 0.01.
#
# All numbers here are model results; the paper has no measurement of a desalination cell, and it calls its findings
# "optimistic predictions" (p. A538).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.52-smith-dmello-na-ion-desalination"  # equals the page directory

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
# Imports. pymrm (in model.py): operators, BlockLayout, newton. numpy and scipy: closed forms and splines.
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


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
# The cell is a battery that desalts water. Both electrodes hold the same material, which takes up sodium from the water
# (**intercalation**) when current flows one way and gives it back when the current is reversed. Salt water flows along both electrodes. A
# membrane between them lets chloride through and blocks sodium. So one stream loses salt while the other gains it, and at the end of a
# step the current and the two streams are switched.
#
# Two materials are compared: Na$_{0.44}$MnO$_2$ (**NMO**) and NaTi$_2$(PO$_4$)$_3$ (**NTP**). They differ in the speed of the reaction, in
# capacity and particle surface (pp. A531, A532), and in the **equilibrium potential**, the voltage at which the material neither takes up nor releases sodium. That of NMO falls steadily as sodium
# goes in; that of NTP is nearly constant over most of its range.
#
# The paper asks how well such a cell desalts and how much energy it needs. It finds that the NTP cell loses more voltage and writes that this is "due to the low reaction
# rate-constant of NTP" (p. A534). This page asks why a faster reaction saves no more than the paper reports (p. A534), and when it saves more.

# %% [markdown]
# ## The published model
#
# Every electrode is a porous mixture of particles, carbon and water. At each point there are a salt concentration $c$, an ionic potential $\phi_e$ (the reduced electrochemical
# potential of Na$^+$), an electronic potential $\phi_s$ and the intercalated fraction $x$. Page numbers are those of the paper; Y17 is the
# authors' Comment, which corrects four relations and states that the results were computed with the correct ones.
#
# | balance | equation | source |
# |---|---|---|
# | overpotential | $\eta=\phi_s-\phi_e-\phi_{eq}(x)$ | p. A531 |
# | reaction | $i_n = 2 i_0\sinh\frac{F\eta}{2RT}$, $\;i_0=Fk\,c_{max}\,[c\,x(1-x)]^{1/2}$ | Eqs. 1, 2 |
# | sodium in the particles | $c_{max}\,\partial x/\partial t=-a\,i_n/F$ | Eq. 3 |
# | salt | $\varepsilon\,\partial c/\partial t+u_s\,\partial c/\partial y-\nabla\cdot(D\nabla c)=a\nu_s(1-t_+)\,i_n/F$ | Eq. 4 |
# | ionic current | $\nabla\cdot\mathbf i_e=a\nu_s i_n$, $\;\mathbf i_e=-\kappa\,[\nabla\phi_e-\frac{2RT}{F}(1-t_+)\nabla\ln c]$ | Eq. 5 |
# | electronic current | $\nabla\cdot(-\sigma_s\nabla\phi_s)=-a\nu_s i_n$ | Eq. 6 |
# | membrane | $\phi_{e,+}-\phi_{e,-}=\frac{2RT}{F}\ln\frac{c_+}{c_-}$ | Y17, Eq. 3 (sign corrected) |
# | energy per volume of desalinated water | $E_d=L\int V i\,dt\,/\,(u_{s,d}\,w\,\Delta t)$ | Y17 (factor $\varepsilon$ removed) |
# | removal by charge counting | $c_{out}=c_{in}\pm iL/(wFu_s)$ | Y17 (factor $\varepsilon$ removed) |
#
# The Comment also corrects the pore velocity: it is the superficial velocity divided by the porosity. The salt is held at $c_{in}$ at the inlet. No salt diffuses and no ionic current
# flows through the collectors and the outlet, and no ionic current through the inlet. The collectors have uniform potentials, $V$ and 0. $V$ follows from the constant total current. Each step ends at a
# cut-off voltage.
#
# **Where the voltage goes.** Multiply each current by the potential difference it crosses and add everything up. With $J=a\nu_s i_n$ and the membrane
# current $i_m$:
#
# $$V\,iL=\underbrace{\int J\phi_{eq}}_{\text{stored}}+\underbrace{\int J\eta}_{\text{reaction}}
# +\underbrace{\int\sigma_s|\nabla\phi_s|^2+\int\frac{|\mathbf i_e|^2}{\kappa}}_{\text{ohmic}}
# +\underbrace{\int i_m\frac{2RT}{F}\ln\frac{c_+}{c_-}dy}_{\text{membrane}}
# \;\underbrace{-\,\frac{2RT}{F}(1-t_+)\int\mathbf i_e\cdot\nabla\ln c}_{\text{concentration}}$$
#
# This split is worked out here and follows from Eqs. 1, 5 and 6 without further assumptions. The page takes the last two terms together, because both come from
# differences in salt.

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | NMO | NTP | page |
# |---|---|---|---|
# | terminal sodium concentration $c_{max}$, mol/m³ | 8,095 | 14,687 | A531 |
# | rate constant $k$, mol/(m² s) per (mol/m³)$^{1.5}$ | 2.12·10⁻¹¹ | 6.31·10⁻¹³ | A532 |
# | particle surface $a$, 1/m | 5.73·10⁶ | 2.14·10⁷ | A532 |
# | cut-off voltage, V | ±0.455 | ±0.200 | A534 |
#
# The authors fitted both rate constants to four polarization values of a battery cell (p. A533, Table I).
#
# Both cells: 298 K, $t_+=0.39$, $D_0=1.61\cdot10^{-9}$ m²/s, $D$ and $\kappa$ reduced by $\varepsilon^{1.5}$, $\sigma_s=100$ S/m (p. A532); electrodes 1 mm thick and 20 mm long,
# porosity 0.40, 50 vol% active material, 700 mol/m³ influent, 50 % water recovery (p. A533); 51 A/m² and a target removal of 68 % (p. A534).
#
# **Not printed, and what the page does:**
#
# - **Conductivity against salt.** The paper cites data and prints one value, 1.6 S/m at 700 mol/m³ in the electrode (p. A533). CHOSEN: $\kappa_0=\Lambda_0c/(1+b\sqrt c)$, with $\Lambda_0$ from
#   the printed $D_0$ and $t_+$ and $b$ from the printed value.
# - **Equilibrium potentials** are printed only as the curves of Fig. 2. CHOSEN: the digitised staircase averaged over windows of 0.01 to 0.02 in $x$, then a monotone cubic
#   interpolation.
# - **Salt flux at the membrane.** The paper imposes "null Na-ion transport" (p. A532). The current at the membrane is then carried by chloride alone, which fixes
#   $D\,\partial c/\partial n=\pm t_+i_m/F$ on its two faces. The authors' own validation profile (p. A533) has this slope.
# - **The number of cations per salt molecule** in $i_0$ is 1 for NaCl.
# - **Grid and time step.** The paper uses first-order steps in time and upwind convection (p. A533) and prints no grid. So does this page: 5 × 32 cells per electrode, steps up to
#   120 s, CHOSEN; the error is measured below.
#
# Concentration differences inside the particles are neglected, as in the paper (p. A532).

# %% [markdown]
# ## The data
#
# All data are the paper's own model results or inputs, not measurements: the potential curves of Fig. 2, the removals and utilisations of Figs. 5, 7 and 8 (DIGITISED from the vector
# graphics) and the numbers of Tables II and III. **Table III prints the rate constants of NTP in reverse order**: it lists 1.50 kWh/m³ at $6.31\cdot10^{-14}$ and 3.11 at $6.31\cdot10^{-12}$, while the text says that the energy *falls* by
# 4 to 9 % when $k$ rises tenfold (p. A534) and that the NTP cell fails at the low constant (p. A535). The page interchanges the two labels.

# %%
DATA = {k: load_data(f"smith-dmello-2016-{k}.csv", page=PAGE)
        for k in ("fig2-ocp-nmo", "fig2-ocp-ntp", "fig5", "fig7", "fig8", "tables2-3")}
REFINED = load_data("refined_runs.csv", page=PAGE)
OFFLINE = load_data("offline_shares.csv", page=PAGE)
LONG = load_data("offline_runs.csv", page=PAGE)
print(cite_data(load_meta("smith-dmello-2016-fig2-ocp-nmo.csv", page=PAGE)))
OCP = {"NMO": M.ocp(DATA["fig2-ocp-nmo"]), "NTP": M.ocp(DATA["fig2-ocp-ntp"])}
TILT = 8.0  # CHOSEN: the plateau of NTP made eight times steeper
OCP["NTP tilted"] = M.ocp(DATA["fig2-ocp-ntp"], slope=TILT)


def table_energy(cell, varied, value):
    """Printed energy (kWh/m3) and utilisation (%) of one row of Table II or III, labels as printed."""
    t = DATA["tables2-3"]
    r = t[(t.cell == cell) & (t.varied == varied) & np.isclose(t.value_as_printed, value, rtol=1e-6, atol=0)]
    assert len(r) == 1
    return float(r.energy_kWh_m3.iloc[0]), float(r.utilisation_percent.iloc[0])


K_VAR = "k_mol_m2_s"
PRINTED = {("NMO", 1): table_energy("NMO", K_VAR, 2.12e-11), ("NMO", 10): table_energy("NMO", K_VAR, 2.12e-10),
           ("NTP", 1): table_energy("NTP", K_VAR, 6.31e-13),
           ("NTP", 10): table_energy("NTP", K_VAR, 6.31e-14)}  # labels interchanged
PRINTED_AS_LABELLED = {**PRINTED, ("NTP", 10): table_energy("NTP", K_VAR, 6.31e-12)}

COL = {"NMO": "#1f6fb4", "NTP": "#c8501e", "NTP tilted": "#3a8f5c"}
q = np.linspace(0.02, 0.98, 400)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for name, label in (("NMO", "NMO"), ("NTP", "NTP"), ("NTP tilted", "NTP, plateau 8 times steeper (R4)")):
    ax.plot(q, OCP[name](q), color=COL[name], ls="--" if "tilted" in name else "-", label=label)
for name in ("NMO", "NTP"):
    d = DATA["fig2-ocp-" + name.lower()]
    ax.plot(d.iloc[::12, 0] / 100, d.iloc[::12, 1], ".", ms=4, color=COL[name], alpha=0.5)
    x0 = np.array(getattr(M, name).x_start)
    ax.plot(x0, OCP[name](x0), "o", color="k", ms=5)
ax.set(xlabel="intercalated fraction $x$", ylabel="potential, V against Ag/AgCl", ylim=(-1.1, 0.8),
       title="Equilibrium potentials (points: DIGITISED Fig. 2; black: start states)")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## PyMRM implementation
#
# Each field is an array of shape `(2, nx, ny)`: electrode, distance from the collector to the membrane, distance along the flow. No operator couples along the first axis, so no gradient
# can cross the membrane. `construct_grad`, `construct_div` and `construct_convflux_upwind` build the transport terms once. The membrane current and the
# cell voltage are unknowns; `shapes_d` turns them into columns of constant matrices. `BlockLayout` places salt, two potentials, the intercalated
# fraction, the membrane current and the voltage in one system, solved with an exact Jacobian by `newton` in every implicit Euler step. A Newton step may change
# a potential by at most 0.08 V, because the ends of the curves above are steep.
#
# The time step starts at 1/50 of its maximum after every switch and adapts to the change in voltage. The last step is cut so that the voltage ends on the cut-off. **Energy** is the trapezoidal sum of the
# voltage, the first step of a half cycle with its end value.

# %%
CASE = M.Case()
x_0 = M.NTP.x_start
V_TILT = float(OCP["NTP tilted"](x_0[1]) - OCP["NTP tilted"](x_0[0]))  # the paper's rule: the span between the start states
CELLS = {"NMO": dict(material=M.NMO, phi_eq=OCP["NMO"]), "NTP": dict(material=M.NTP, phi_eq=OCP["NTP"]),
         "NTP tilted": dict(material=M.NTP, phi_eq=OCP["NTP tilted"], V_cut=V_TILT)}
RUNS = {}


def run(cell, k=1, march=(), **options):
    """First cycle of a cell with the rate constant times ``k``; solved once per page run."""
    key = (cell, k, tuple(march), repr(sorted(options.items())))
    if key not in RUNS:
        RUNS[key] = M.DesalinationCell(**CELLS[cell], k_factor=float(k), **options).cycle(**dict(march))
    return RUNS[key]


R = {(c, k): run(c, k) for c in ("NMO", "NTP") for k in (1, 10, 1000)}
R.update({("NTP tilted", k): run("NTP tilted", k) for k in (1, 1000)})
LADDER = [run("NMO", ny=n) for n in (8, 16)] + [R["NMO", 1]]
THIN = {k: run("NTP", k, case=M.Case(w=5e-4)) for k in (1, 10)}
t_runs = time.time() - T_START

# %% [markdown]
# **Check values.** Before any result is shown, the page's functions meet a table of independent values. The closed-form rows were computed by other code. The rows `cell_`, `planner_` and `conv_` come from
# two other codes for the two-dimensional cell without pymrm. The first shares the scheme of this page (upwind, implicit Euler), so its rows (`cell_`, `planner_`) guard the coding only.
# The second uses second-order upwind convection and a second-order time step; its rows (`conv_`) also test the scheme. All three share the equations, the points of Fig. 2 and the
# conductivity law, which no row tests.
#
# Two `conv_` rows, the reaction parts, are tighter (3 %) than the error of the page's grid. They are compared with runs of the same `model.py`
# refined in all three directions together, made offline with `DesalinationCell(..., nx=20, ny=64).cycle(dt_max=15, dV=0.003)` and stored in
# `refined_runs.csv`. Other studies that are too long for this page run are stored in `offline_runs.csv`.

# %%
POINTS = M.removal_points(DATA["fig5"], DATA["fig7"], DATA["fig8"])


def printed_gap(table, half=(0, 0, 0, 0)):
    """Share of the printed energy gap that stays at ten times the rate constant; ``half``: shifts in half units."""
    e = [table[key][0] + 0.005 * h for key, h in zip((("NMO", 1), ("NTP", 1), ("NMO", 10), ("NTP", 10)), half)]
    return M.gap_left(*e)


def corners(table):
    """The same at all 16 rounding corners of the four printed energies."""
    v = [printed_gap(table, h) for h in np.array(np.meshgrid(*[(-1, 1)] * 4)).reshape(4, -1).T]
    return min(v), max(v)


def refined(cell, k):
    """One stored refined run as a dictionary with the keys of a page run."""
    r = REFINED[(REFINED.cell == cell) & (REFINED.k_factor == k)]
    assert len(r) == 1
    return {**r.iloc[0].to_dict(), "E": float(r.energy_kWh_m3.iloc[0])}


FINE = {(c, k): refined(c, k) for c in ("NMO", "NTP") for k in (1, 1000)}


def long_run(study, cell, k, **where):
    """One stored offline run of `offline_runs.csv`, chosen by its inputs."""
    r = LONG[(LONG.study == study) & (LONG.cell == cell) & (LONG.k_factor == k)]
    for column, value in where.items():
        r = r[r[column] == value] if isinstance(value, str) else r[np.isclose(r[column], value, rtol=1e-3, atol=0)]
    assert len(r) == 1
    return {**r.iloc[0].to_dict(), "E": float(r.energy_kWh_m3.iloc[0])}
lo, hi = corners(PRINTED)
computed = {**M.closed_form_rows(POINTS), "table3_gap_left_k10": printed_gap(PRINTED), "table3_gap_left_k10_lo": lo,
            "table3_gap_left_k10_hi": hi}
for c in ("NMO", "NTP"):
    computed.update({f"cell_{c}_removal": R[c, 1]["removal"], f"cell_{c}_discharge_time_h": R[c, 1]["t_h"],
                     f"conv_{c}_energy_kWh_m3": R[c, 1]["E"], f"conv_{c}_energy_k1000": R[c, 1000]["E"],
                     f"conv_{c}_reaction_part": FINE[c, 1]["reaction"],
                     f"planner_trapezoid_{c}_5x32": R[c, 1]["E"], f"planner_trapezoid_{c}_5x32_k1000": R[c, 1000]["E"]})
CHECK = load_data("check_values.csv", page=PAGE).set_index("name").value
assert_check_values(computed, page=PAGE)
print("\nreaction part, kWh/m3     page grid   refined   check row   page grid / row - 1   refined / row - 1")
for c in ("NMO", "NTP"):
    a, b, ref = R[c, 1]["reaction"], FINE[c, 1]["reaction"], CHECK[f"conv_{c}_reaction_part"]
    print(f"{c:<24} {a:10.4f} {b:9.4f} {ref:11.3f} {a / ref - 1:21.1%} {b / ref - 1:19.1%}")

# %% [markdown]
# ## Results
#
# All energies are those of the first discharge at 51 A/m², in kWh per m³ of desalinated water, with full recovery of the energy that the cell gives back. That is what Tables II and III print.
#
# ### R1. The first cycle against the paper

# %%
TABLE = []
for (c, k), (e_print, u_print) in PRINTED.items():
    r = R[c, k]
    TABLE.append((c, k, e_print, r["E"], r["E"] / e_print - 1, u_print, 100 * r["util"]))
print("cell   k times   E printed   E page    gap     utilisation printed   page")
for c, k, e_p, e, g_, u_p, u in TABLE:
    print(f"{c:<6} {k:6d} {e_p:11.2f} {e:8.2f} {g_:8.1%} {u_p:16.1f} % {u:9.1f} %")
CONV_MISS = {c: CHECK[f"conv_{c}_energy_kWh_m3"] / PRINTED[c, 1][0] - 1 for c in ("NMO", "NTP")}
drawn = {c: float(DATA["fig5"].query("quantity == 's' and cell == @c and 51 < i_A_m2 < 52").value.iloc[0]) for c in ("NMO", "NTP")}
say("The four energies that the page computes from Table III miss the printed values by at most <<worst:.1%>>, and every one is low. Against the converged values of the second code the misses at the "
    "printed rate constants are <<nmo:.1%>> (NMO) and <<ntp:.1%>> (NTP). The paper prints neither its grid nor its time step. With 16 instead of 32 cells "
    "along the flow (offline runs) the page meets all four within <<n16:.2f>> %, so a coarser grid in the paper may be the reason; this is not established. "
    "The salt removal on discharge is <<s1:.1f>> % (NMO) and <<s2:.1f>> % (NTP), against <<d1:.1f>> and <<d2:.1f>> % in Fig. 5b (DIGITISED).",
    worst=max(abs(t[4]) for t in TABLE), nmo=CONV_MISS["NMO"], ntp=CONV_MISS["NTP"], s1=100 * R["NMO", 1]["removal"],
    s2=100 * R["NTP", 1]["removal"], d1=drawn["NMO"], d2=drawn["NTP"],
    n16=np.ceil(1e4 * max(abs(long_run("ny16", c, k)["E"] / v[0] - 1) for (c, k), v in PRINTED.items())) / 100)  # rounded up


def fig5d_miss(cell, i, quantity="E"):
    """Offline run over the energy drawn in Fig. 5d at the current ``i``, minus one."""
    d = DATA["fig5"].query("quantity == @quantity and cell == @cell")
    d = d[np.isclose(d.i_A_m2, i, rtol=1e-3, atol=0)]
    assert len(d) == 1
    return long_run("fig5", cell, 1, i_A_m2=i)["E"] / float(d.value.iloc[0]) - 1


I_NMO, I_NTP = (6.382, 12.762, 25.519, 76.563), (6.231, 24.926, 74.75)  # A/m2, drawn currents of Fig. 5d run offline
print("Fig. 5d, offline runs over drawn (DIGITISED) minus one")
for c, currents in (("NMO", I_NMO), ("NTP", I_NTP)):
    print(f"  {c}: " + ", ".join(f"{i:.1f} A/m2 {fig5d_miss(c, i):+.1%}" for i in currents))
POL = {c: float(long_run("fig5a", c, 1).get("polarisation_V")) for c in ("NMO", "NTP")}
POL_DRAWN = {c: float(DATA["fig5"].query("quantity == 'pol' and cell == @c and 70 < i_A_m2 < 80").value.iloc[0]) for c in ("NMO", "NTP")}
print(f"polarisation at about 77 A/m2: page {1e3 * POL['NTP']:.0f} mV (NTP), {1e3 * POL['NMO']:.0f} mV (NMO); Fig. 5a {POL_DRAWN['NTP']:.0f} and {POL_DRAWN['NMO']:.0f} mV")
say("At the other currents compared (Fig. 5d, DIGITISED; offline runs of `model.py`) the NTP cell is within <<t:.0%>> (6, 25 and 75 A/m²), but the NMO cell is <<lo:.0f>> to <<hi:.0%>> low at 6 to 26 A/m² and <<h:.0%>> low at 77 A/m². "
    "There the paper's NMO cell needs more energy than its NTP cell and the page's does not. In the paper's polarisation (Fig. 5a) NTP stays above NMO at that current, as in the page's model. The cause is not established.",
    t=max(abs(fig5d_miss("NTP", i)) for i in I_NTP), lo=min(-100 * fig5d_miss("NMO", i) for i in I_NMO[:3]),
    hi=max(-fig5d_miss("NMO", i) for i in I_NMO[:3]), h=-fig5d_miss("NMO", I_NMO[3]))
UTIL_WINDOW = 100 * R["NTP", 1]["util"]
UTIL_PRINTED_CAPACITY = UTIL_WINDOW * M.areal_capacity(M.NTP) / 16.1
say("The utilisation of NTP is counted on <<cap:.1f>> mAh/cm², the charge between the two start states of Fig. 2. The paper prints 16.1 (p. A533); on that basis the "
    "page would find <<b:.1f>> %, further from the printed 69.3 % than its <<a:.1f>> %.", cap=M.areal_capacity(M.NTP), a=UTIL_WINDOW, b=UTIL_PRINTED_CAPACITY)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for ax, c in zip(axes, ("NMO", "NTP")):
    r = R[c, 1]
    t_c = r["charge"]["t"][-1] / 3600
    ax.plot(r["charge"]["t"] / 3600, r["charge"]["V"], color=COL[c], label="charge")
    ax.plot(t_c - r["discharge"]["t"] / 3600, r["discharge"]["V"], color=COL[c], ls="--", label="discharge (time runs back)")
    ax.set(title=f"{c} cell, 51 A/m²", xlabel="time, h")
    ax.legend(fontsize=8)
axes[0].set_ylabel("cell voltage, V")
plt.show()

# %% [markdown]
# ### R2. Where the voltage goes

# %%
KEYS = ("stored", "reaction", "ohmic")


def losses(r):
    """Stored, reaction, ohmic and membrane plus concentration parts of the energy."""
    return [r[k] for k in KEYS] + [r["membrane"] + r["concentration"]]


def derive(runs):
    """Differences between the two cells, from runs at the printed rate constants and 1000 times larger ones."""
    a, b, a_f, b_f = (runs[key] for key in (("NMO", 1), ("NTP", 1), ("NMO", 1000), ("NTP", 1000)))
    gap = b["E"] - a["E"]
    return {"gap": gap, "reaction": b["reaction"] - a["reaction"], "share": (b["reaction"] - a["reaction"]) / gap,
            "left": M.gap_left(a["E"], b["E"], a_f["E"], b_f["E"]), "returned_NTP": M.returned(b, b_f),
            "saved_NTP": M.saved(b, b_f)}


D_PAGE, D_FINE = derive(R), derive(FINE)
print("cell          k times   energy   stored  reaction   ohmic   membrane + concentration")
for (c, k), r in R.items():
    print(f"{c:<12} {k:8d} {r['E']:8.2f} " + " ".join(f"{v:8.3f}" for v in losses(r)))
print("\nrefined runs (offline, same model.py)")
for (c, k), r in FINE.items():
    print(f"{c:<12} {k:8g} {r['E']:8.2f} " + " ".join(f"{v:8.3f}" for v in losses(r)))
closing = max(r["closing"] for r in R.values())
print(f"\nsum of the parts against the cell voltage, {len(R)} runs: below 1e-8 V (here {closing:.0e})")
say("At the printed rate constants, 51 A/m² and full energy recovery, NTP needs <<gap:.2f>> kWh/m³ more than NMO, and <<re:.2f>> of that is reaction overpotential, a share of <<sh:.2f>>. The refined runs give "
    "<<gf:.2f>>, <<rf:.2f>> and <<sf:.2f>>. So the split agrees with the authors, who write that \"NTP cells show higher kinetic polarization due to its lower kinetic rate-constant\" (p. A536).",
    gap=D_PAGE["gap"], re=D_PAGE["reaction"], sh=D_PAGE["share"], gf=D_FINE["gap"], rf=D_FINE["reaction"], sf=D_FINE["share"])

BAR = [("NMO", 1), ("NMO", 1000), ("NTP", 1), ("NTP", 1000), ("NTP tilted", 1), ("NTP tilted", 1000)]
PART_COL = ("#b8b8b8", "#c8501e", "#e0b040", "#1f6fb4")
fig, ax = plt.subplots(figsize=(7.6, 3.8))
bottom = np.zeros(len(BAR))
for j, (label, col) in enumerate(zip(("stored", "reaction", "ohmic", "membrane + concentration"), PART_COL)):
    v = np.array([losses(R[key])[j] for key in BAR])
    ax.bar(range(len(BAR)), v, 0.65, bottom=bottom, color=col, label=label, edgecolor="white")
    bottom += v
ax.set_xticks(range(len(BAR)), [f"{c}\n$k$ × {k}" for c, k in BAR], fontsize=8)
ax.set(ylabel="energy, kWh/m³", ylim=(0, 2.05), title="A faster reaction removes the reaction loss; in NTP others grow")
ax.legend(ncol=4, fontsize=8, loc="upper center")
plt.show()

# %% [markdown]
# ### R3. What a faster reaction saves
#
# The rate constant is now ten and a thousand times larger in both cells. The paper prints the first case in Table III, and it writes that the energy of both cells "decreases by 4-9%", so that its results "are indicative of electroactive materials with facile intercalation kinetics" (p. A534). The comparison of the two cells is made here.

# %%
LEFT_10 = M.gap_left(R["NMO", 1]["E"], R["NTP", 1]["E"], R["NMO", 10]["E"], R["NTP", 10]["E"])
print("share of the energy difference between the cells that stays with a faster reaction")
print(f"  Table III, k x 10          {printed_gap(PRINTED):.2f}  ({lo:.2f} to {hi:.2f} at the rounding corners)")
print(f"  page, k x 10               {LEFT_10:.2f}")
print(f"  page, k x 1000             {D_PAGE['left']:.2f}")
print(f"  refined runs, k x 1000     {D_FINE['left']:.2f}")
print("\nchecked offline with the second code (k x 1000), not run on this page:")
for r in OFFLINE.itertuples():
    print(f"  {r.condition:<44} {r.share_left:.2f}")


def inputs_runs(kappa="page", salt=1.0):
    """The four runs (both cells, k x 1 and k x 1000) with one unprinted input changed, from the offline runs."""
    return {(c, k): long_run("inputs", c, k, kappa=kappa, membrane_salt=salt) for c in ("NMO", "NTP") for k in (1, 1000)}


INPUTS = {"conductivity independent of salt": inputs_runs("constant"), "conductivity halved": inputs_runs("0.5"),
          "conductivity doubled": inputs_runs("2"), "half the salt flux at the membrane": inputs_runs(salt=0.5)}
SHARE_IN = {name: M.gap_left(*(v[key]["E"] for key in (("NMO", 1), ("NTP", 1), ("NMO", 1000), ("NTP", 1000)))) for name, v in INPUTS.items()}
say("Two inputs that the paper does not print move the share at $k$ × 1000. With a conductivity independent of salt it is <<a:.2f>>, with the conductivity halved and doubled <<b:.2f>> and <<c:.2f>>, "
    "and with half the salt flux at the membrane <<d:.2f>> (offline runs). The last reading also spoils the drawn removal: <<r:.0%>> in NMO against <<dr:.1f>> % in Fig. 5b.",
    a=SHARE_IN["conductivity independent of salt"], b=SHARE_IN["conductivity halved"], c=SHARE_IN["conductivity doubled"],
    d=SHARE_IN["half the salt flux at the membrane"], r=INPUTS["half the salt flux at the membrane"]["NMO", 1]["removal"], dr=drawn["NMO"])
GATHER = {c: R[c, 1000]["gather"] / R[c, 1]["gather"] for c in CELLS}
say("In NTP the fast reaction removes <<rem:.2f>> kWh/m³ of reaction loss and saves only <<sav:.2f>>. The ohmic, membrane and concentration parts grow by <<ret:.0%>> of what was removed "
    "(refined runs: <<retf:.0%>>). The membrane current shows why: its maximum over its mean along the channel, averaged over the discharge, rises from <<g1:.1f>> to <<g2:.1f>> in NTP and only from <<h1:.2f>> to <<h2:.2f>> in NMO "
    "(refined runs for NTP: <<f1:.1f>> to <<f2:.1f>>). With a tenfold faster reaction <<r10:.0%>> of the reaction loss removed returns.",
    rem=R["NTP", 1]["reaction"] - R["NTP", 1000]["reaction"], sav=R["NTP", 1]["E"] - R["NTP", 1000]["E"], ret=D_PAGE["returned_NTP"],
    retf=D_FINE["returned_NTP"], g1=R["NTP", 1]["gather"], g2=R["NTP", 1000]["gather"], h1=R["NMO", 1]["gather"], h2=R["NMO", 1000]["gather"],
    f1=FINE["NTP", 1]["gather"], f2=FINE["NTP", 1000]["gather"], r10=M.returned(R["NTP", 1], R["NTP", 10]))
say("With electrodes 0.5 mm thick, a tenfold faster reaction saves <<p:.0%>> of the NTP cell's energy (<<e1:.2f>> to <<e2:.2f>> kWh/m³). The reaction loss there is <<r:.2f>> kWh/m³ against <<r1:.2f>> at 1 mm, and the ohmic drop <<o:.2f>> against <<o1:.2f>>.",
    p=1 - THIN[10]["E"] / THIN[1]["E"], e1=THIN[1]["E"], e2=THIN[10]["E"], r=THIN[1]["reaction"], r1=R["NTP", 1]["reaction"],
    o=THIN[1]["ohmic"], o1=R["NTP", 1]["ohmic"])


def surface_runs(w, k):
    """One stored run of the study of electrode thickness and particle surface (``k`` acts as the surface)."""
    if k in (1, 10):
        return R["NTP", k] if w == CASE.w else long_run("thin", "NTP", k)
    return long_run("surface", "NTP", k, w_m=w)


def surface_saved(w, k):
    """Share of the energy that a tenfold faster reaction saves, starting from ``k`` times the rate constant."""
    return 1 - surface_runs(w, 10 * k)["E"] / surface_runs(w, k)["E"]


say("With the thinner electrode <<t:.0%>> of the reaction loss removed returns. Its larger saving has two causes of about equal size. A 1 mm electrode with half the particle surface saves <<a:.0%>>, "
    "and a 0.5 mm electrode with the particle surface of the 1 mm one saves <<b:.0%>>, against <<c:.0%>> with neither change and <<d:.0%>> with both. The potential is the same in all four, so it is not the reason for the <<d:.0%>>.",
    t=M.returned(THIN[1], THIN[10]), a=surface_saved(1e-3, 0.5), b=surface_saved(5e-4, 2), c=surface_saved(1e-3, 1), d=surface_saved(5e-4, 1))

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
y_c = (np.arange(32) + 0.5) / 32 * CASE.L * 1e3
for ax, c in zip(axes, ("NMO", "NTP", "NTP tilted")):
    for part, shade in zip((0.25, 0.5, 0.75), (0.35, 0.65, 1.0)):
        for k, ls in ((1, "-"), (1000, "--")):
            h = R[c, k]["discharge"]
            j = int(np.argmin(np.abs(h["t"] / h["t"][-1] - part)))  # the stored step nearest to this part of the discharge
            ax.plot(y_c, h["i_m"][j], color=COL[c], alpha=shade, ls=ls, label=f"$k$ × {k}, {part:.0%}")
    ax.set(title={"NMO": "NMO", "NTP": "NTP", "NTP tilted": "NTP, plateau 8 times steeper"}[c], xlabel="distance from the inlet, mm")
axes[0].set_ylabel("membrane current / mean")
axes[1].legend(fontsize=7)
fig.suptitle("Membrane current at 25, 50 and 75 % of the discharge: a fast reaction sharpens the zone in NTP", y=1.02)
plt.show()

# %% [markdown]
# The paper reports that "a reaction zone propagates from the inlet to the outlet in the two cells having Na-blocking membranes" (p. A534). Smith
# (2017) names the membrane potential as its cause (manuscript p. 14), and writes for a stack with 17 membranes and parallel flow that "the high
# current density at the inlet is responsible for the higher polarization and lower capacity" (manuscript pp. 16-17). The zone and the voltage cost
# of gathered current are therefore in print. The paper also notes that electroactive material at the outlet of the NTP cell is "underutilized at the
# end of the charge cycle" (p. A534), and that a tenfold slower reaction leaves that cell with "less than 1% utilization" (p. A535). Page `J3.31`
# rebuilds a battery electrode with a flat potential.

# %% [markdown]
# ### R4. The cause: a steeper potential in the same electrode
#
# The two materials differ in more than one property, so the comparison above names no cause. Here the potential of NTP changes: between $x$ = 0.25 and 0.85 it falls eight times more steeply. Rate constant,
# capacity and start states stay. The cut-off voltage changes with it, by the paper's own rule, the difference between the potentials of the start states.

# %%
SLOPE = {}
for name in OCP:
    s_ = np.linspace(0.25, 0.85, 601)
    SLOPE[name] = -float(np.polyfit(s_, OCP[name](s_), 1)[0])
SAVED = {c: M.saved(R[c, 1], R[c, 1000]) for c in CELLS}
RETURNED = {c: M.returned(R[c, 1], R[c, 1000]) for c in CELLS}
print("cell          slope, V per unit x   reaction loss   saved at k x 1000   saved / loss   returned   current max/mean: k x 1, k x 1000")
for c in CELLS:
    a, b = R[c, 1], R[c, 1000]
    print(f"{c:<12} {SLOPE[c]:14.3f} {a['reaction']:20.2f} {a['E'] - b['E']:16.2f} {SAVED[c]:16.2f} {RETURNED[c]:11.2f} {a['gather']:18.2f} {b['gather']:10.2f}")
say("With the steeper plateau (<<s8:.2f>> V per unit of $x$ instead of <<s1:.3f>>, cut-off <<v:.3f>> V) the current gathers little more when the reaction is fast, and <<a:.0%>> of the reaction loss is saved instead of <<b:.0%>>. "
    "With 1 mm electrodes at 51 A/m² the nearly flat potential is therefore why a faster reaction saves so little. Thickness matters as well: see the runs with 0.5 mm. "
    "Offline controls separate the two changes: the steeper plateau with the old cut-off saves <<c1:.0%>> of the reaction loss, the printed plateau with the new cut-off <<c2:.0%>>. "
    "The page does not claim that the energy rises steadily as the potential gets flatter; only these two slopes were run here.",
    s8=SLOPE["NTP tilted"], s1=SLOPE["NTP"], v=V_TILT, a=SAVED["NTP tilted"], b=SAVED["NTP"],
    c1=M.saved(*(long_run("cutoff", "NTP", k, plateau_factor=TILT) for k in (1, 1000))),
    c2=M.saved(*(long_run("cutoff", "NTP", k, plateau_factor=1) for k in (1, 1000))))

# %% [markdown]
# ### R5. The limit of a perfectly flat potential, in closed form
#
# Take away the reaction loss, the ohmic drop, axial diffusion and the salt held in the pores. The voltage at every point where current flows is then the electrode potential plus the membrane potential $D(s)$, with $s$ the local enrichment. With a flat
# potential the current sits in one front, and all of it pays the membrane potential of the *outlet*, $D(s_{out})$. Spread evenly, it would pay the mean of $D$ from 0 to
# $s_{out}$, which is the thermodynamic minimum. If the potential of the cell changes linearly by $\Delta U$ over the full charge, with $\Delta U\le D(s_{out})$, one front costs $D(s_{out})-\Delta U/2$.

# %%
FRONT = {dU: (M.front_ratio(dU), M.front_march(dU, n=100)) for dU in (0.0, 0.02)}
D_OUT, D_MEAN = M.membrane_potential(CASE.target), M.membrane_potential_mean(CASE.target)
FRONT_GAP = max(abs(b / a - 1) for a, b in FRONT.values())
for dU, (a, b) in FRONT.items():
    print(f"dU = {1e3 * dU:3.0f} mV: closed form {a:.3f} times the minimum, marched on 100 cells {b:.3f}")
say("At 68 % removal and equal flows the front costs <<o:.1f>> mV against a mean of <<m:.1f>> mV, <<r:.2f>> times the minimum. This is not NTP's number: the potential of NTP bends steeply at the low-sodium end of its range, and the real cell has the losses left out here.",
    o=1e3 * D_OUT, m=1e3 * D_MEAN, r=D_OUT / D_MEAN)

# %% [markdown]
# ## Validation
#
# **Salt removal in closed form.** The paper observes that the removal falls short because the discharge begins "with residual concentrated solution from the charge process" (p. A537). A balance puts a number on it.
# Let $\tau=\varepsilon L/u_{s,d}$ be the residence time, $\Delta t$ the length of the step and $r$ the water recovery. If the mean enrichment of the pores at a switch is half that of the outlet, then
#
# $$s=0.68\left[1-\left(1+\frac{r}{1-r}\right)\frac{\tau}{2\,\Delta t}\right].$$

# %%
MISFIT = M.removal_misfit(POINTS)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for f_, mk in (("5b", "o"), ("7c", "s"), ("8c", "^")):
    pts = [(100 * s, 100 * M.removal_formula(tau, t, r)) for name, s, tau, t, r in POINTS if name == f_]
    ax.plot(*zip(*pts), mk, ms=5, label=f"Fig. {f_}")
ax.plot([42, 69], [42, 69], "k-", lw=0.8)
ax.set(xlabel="removal drawn in the paper, % (DIGITISED)", ylabel="closed form, %", title=f"{len(POINTS)} drawn removals")
ax.legend(fontsize=8)
plt.show()
U_95 = DATA["fig8"].query("quantity == 'utilisation' and influent == '700mM' and recovery_percent == 95").value
T_95 = float(U_95.iloc[0]) / 100 * M.areal_capacity(M.NMO) * 3.6e4 / CASE.i  # s, from the drawn utilisation
say("The largest gap over the <<n:d>> DIGITISED removals of Figs. 5b, 7c and 8c is <<m:.2f>> percentage points. The formula uses the drawn utilisation for $\\Delta t$ and has no fitted constant. The paper's text gives 30 % removal at 95 % recovery and 700 mM (p. A537); that point is not drawn. "
    "There the discharge lasts <<k:.1f>> residence times of the desalinated stream, less than the 19 that the slow concentrate stream needs to cross the cell; the assumption about the pores then fails, and the formula gives <<s95:.0f>> %.",
    n=len(POINTS), m=MISFIT, k=T_95 / CASE.tau, s95=100 * M.removal_formula(CASE.tau, T_95, 0.95))

# %%
# Convergence along the flow, Newton tolerance, Jacobian, salt balance
ORDER = checks.observed_orders(lambda n: {8: LADDER[0], 16: LADDER[1], 32: LADDER[2]}[n]["E"], (8, 16, 32))
small = dict(nx=3, ny=4)
TIGHT = (("tol", 1e-9), ("backward_tol", None))
TOL_MOVE = abs(run("NMO", march=TIGHT, **small)["E"] - run("NMO", **small)["E"])


def jacobian_error(factor=1.0):
    """Largest relative mismatch between the exact Jacobian and central differences, at a disturbed state."""
    cell = M.DesalinationCell(M.NMO, OCP["NMO"], nx=3, ny=4, defects={"jac_factor": factor})
    lay, y = cell.layout, cell.initial()
    y = y + 0.02 * np.random.default_rng(1).standard_normal(y.size)
    y[lay.index("im").ravel()] += 1.0
    y[lay.index("x").ravel()] = np.clip(y[lay.index("x").ravel()], 0.1, 0.9)
    old = np.ones(24), np.full(24, 0.5)
    return checks.check_jacobian(lambda z: cell.residual(z, old, 50.0, -1), y)["max_rel_error"]


JAC = jacobian_error()
SALT = max(r["salt_gap"] for r in R.values())
print("NMO, energy with 8, 16, 32 cells along the flow: " + ", ".join(f"{r['E']:.4f}" for r in LADDER))
print(f"observed order (self-convergence, three levels) {ORDER['orders'][0]:.2f}; extrapolated along the flow only {ORDER['extrapolated']:.3f}, second code {CHECK['conv_NMO_energy_kWh_m3']:.3f}")
print(f"Newton iterated until the step is below 1e-9: energy moves by less than 1e-6 (here {TOL_MOVE:.0e})")
print(f"Jacobian against central differences: below 1e-4 (here {JAC:.0e})")
print(f"salt balance of the discharge: charge/F = salt lost by the stream + salt lost by the pores, below 1e-10 (here {SALT:.0e})")
GRID = {f"{q_}_{c}": abs(R[c, 1][q_] / FINE[c, 1][q_] - 1) for q_ in ("E", "reaction") for c in ("NMO", "NTP")}
print("page grid against refined runs: " + ", ".join(f"{k_} {v:.1%}" for k_, v in GRID.items()))
NY64 = long_run("ny64", "NMO", 1)["E"]
say("In NMO the page's energy is close to the refined run because two errors cancel: refining the cells along the flow from 32 to 64 changes it by <<a:+.1%>>, and the rest of the refinement by <<b:+.1%>>.",
    a=NY64 / R["NMO", 1]["E"] - 1, b=FINE["NMO", 1]["E"] / NY64 - 1)
ROUTE = {(c, k): R[c, k]["E"] / CHECK[f"planner_trapezoid_{c}_5x32" + ("" if k == 1 else "_k1000")] - 1
         for c in ("NMO", "NTP") for k in (1, 1000)}
CONV = {(c, k): R[c, k]["E"] / CHECK[f"conv_{c}_energy_" + ("kWh_m3" if k == 1 else "k1000")] - 1
        for c in ("NMO", "NTP") for k in (1, 1000)}
RES_I = 102 * 5e-6  # 5e-6 C, A/m2
RES_SOLVED = M.reservoir_solve(CASE, RES_I)
RES_RATIO = M.reservoir_profile(CASE.L, CASE, RES_I, printed=True) / RES_SOLVED

# %% [markdown]
# The salt balance and the closing of the split are identities of the discrete equations: they hold at any grid and test the coding, not the physics.
#
# **Two printed numbers that need care.** First, the validation profile for a stationary reservoir (p. A533) is printed as $c_{in}\pm iy(L-0.5y)(1-t_+)/(2wFD_{eff})$. The steady form of Eq. 4 with an even source, $D_{eff}c''=\mp(1-t_+)i/(wF)$ with $c(0)=c_{in}$ and
# $c'(L)=0$, integrates to the same expression without the 2. The Comment does not list this one. Second, the abstract states that a cell desalinated by 63 % "while consuming only 50% more energy (0.74 kWh/m³) than thermodynamic minimum". The minimum used
# there, 0.49 (p. A535), belongs to the 68 % target.

# %%
EXCESS = 0.74 / M.minimum_energy(0.63)
EXCESS_LO = min(e / M.minimum_energy(s) for e in (0.735, 0.745) for s in (0.625, 0.635))
say("Reservoir profile: printed over solved with pymrm operators is <<a:.3f>> at the closed end. Minimum energy: <<m68:.2f>> kWh/m³ at 68 % and <<m63:.2f>> at 63 %, so 0.74 lies <<x:.0f>> % above the minimum for the water that was delivered (at least <<l:.0f>> % at the rounding corners).",
    a=RES_RATIO, m68=M.minimum_energy(0.68), m63=M.minimum_energy(0.63), x=100 * (EXCESS - 1), l=np.floor(100 * (EXCESS_LO - 1)))

# %% [markdown]
# **Readings that were rejected offline.** Four printed relations are corrected in the Comment (above). A salt flux of zero at the membrane is the page's own rejected reading; it is the first row of the break table. The printed condition
# $-\hat n\cdot\nabla\phi_e=0$ (p. A532) is not imposed as well, because together with the two flux conditions it would overdetermine the membrane.
#
# ### Claims and break table
#
# Each number above is registered with its check. Every threshold was set with the values known: those of the main verdicts with the planning values of the two other codes, the others (grid and route gaps, the steeper plateau, the offline and refined runs) after trial runs of this page. The break table injects one defect at a time.

# %%
def cell_claims(runs):
    """Claims that depend on the six runs of the two cells."""
    d = derive(runs)
    a, b, a_f, b_f = runs["NMO", 1], runs["NTP", 1], runs["NMO", 1000], runs["NTP", 1000]
    return {
        "E_NMO": a["E"], "E_NTP": b["E"], "E_NMO_k1000": a_f["E"], "E_NTP_k1000": b_f["E"],
        "reaction_NMO": a["reaction"], "reaction_NTP": b["reaction"], "gap": d["gap"], "reaction_gap": d["reaction"],
        "share_reaction": d["share"], "gap_left_k1000": d["left"], "returned_NTP": d["returned_NTP"], "saved_NTP": d["saved_NTP"],
        "gather_NTP": b_f["gather"] / b["gather"], "gather_NMO": a_f["gather"] / a["gather"],
        "gather_NTP_k1": b["gather"], "gather_NTP_k1000": b_f["gather"],
        "removal_NMO": a["removal"], "removal_NTP": b["removal"],
        "route_gap": max(abs(runs[c, k]["E"] / CHECK[f"planner_trapezoid_{c}_5x32" + ("" if k == 1 else "_k1000")] - 1)
                         for c in ("NMO", "NTP") for k in (1, 1000)),
        "scheme_gap": max(abs(runs[c, k]["E"] / CHECK[f"conv_{c}_energy_" + ("kWh_m3" if k == 1 else "k1000")] - 1)
                          for c in ("NMO", "NTP") for k in (1, 1000)),
        "grid_error_E": max(abs(runs[c, 1]["E"] / FINE[c, 1]["E"] - 1) for c in ("NMO", "NTP")),
        "grid_error_reaction": max(abs(runs[c, 1]["reaction"] / FINE[c, 1]["reaction"] - 1) for c in ("NMO", "NTP")),
        "salt_balance": max(runs[key]["salt_gap"] for key in runs),
        "saved_kWh_NTP": b["E"] - b_f["E"],
    }


def table_claims(table, runs=R):
    """Claims on Table III."""
    low, high = corners(table)
    return {"table3_left": printed_gap(table), "table3_left_lo": low, "table3_left_hi": high,
            "table3_gap_k1": table["NTP", 1][0] - table["NMO", 1][0],
            "table3_gap_k10": table["NTP", 10][0] - table["NMO", 10][0], "table3_worst": max(abs(runs[key]["E"] / v[0] - 1) for key, v in table.items()),
            "table3_saved_NTP": table["NTP", 1][0] - table["NTP", 10][0], "table3_saved_NTP_pct": 1 - table["NTP", 10][0] / table["NTP", 1][0]}


def front_claims(even=False, cost=0.5):
    """Closed form against the march; ``even`` spreads the current, ``cost`` is the factor on dU."""
    ratio = {dU: 1.0 if even else a + (0.5 - cost) * dU / D_MEAN for dU, (a, _) in FRONT.items()}
    return {"front_flat": ratio[0.0], "front_gap": max(abs(b / ratio[dU] - 1) for dU, (_, b) in FRONT.items())}


def flow_claims(printed=False):
    v = M.pore_velocity(CASE, printed)
    return {"pore_velocity_um_s": 1e6 * v, "residence_time_s": CASE.L / v}


def fine_claims(runs):
    d = derive(runs)
    return {"refined_gap": d["gap"], "refined_reaction_gap": d["reaction"], "refined_share": d["share"], "refined_left": d["left"], "refined_returned": d["returned_NTP"],
            "refined_gather_k1": runs["NTP", 1]["gather"], "refined_gather_k1000": runs["NTP", 1000]["gather"], "refined_saved_NTP": d["saved_NTP"]}


def thin_claims(w=5e-4, k=10):
    """Claims on the NTP cell with electrodes ``w`` thick: two runs, the second with ``k`` times the rate constant."""
    options = {} if w == CASE.w else {"case": M.Case(w=w)}  # 1 mm: the runs of the page
    a, b = run("NTP", 1, **options), run("NTP", k, **options)
    back = {} if k == 1 else {"thin_returned_NTP": M.returned(a, b)}  # with k = 1 nothing is removed
    return {**back, "thin_saved_pct": 1 - b["E"] / a["E"], "thin_reaction": a["reaction"], "thin_ohmic": a["ohmic"],
            "thin_reaction_ratio": a["reaction"] / R["NTP", 1]["reaction"], "thin_ohmic_ratio": a["ohmic"] / R["NTP", 1]["ohmic"]}


def tenfold_claims(cell="NTP"):
    """Where the loss goes when the rate constant is ten times larger (1 mm electrodes)."""
    a, b = R[cell, 1], R[cell, 10]
    return {"returned_NTP_k10": M.returned(a, b), "gather_NTP_k10": b["gather"] / a["gather"]}


def conv_claims(k="", swap=False):
    """Energy and reaction differences between the cells from the rows of the second code; ``k`` picks the energy rows."""
    low, high = ("NTP", "NMO") if swap else ("NMO", "NTP")
    suffix = "_k1000" if k else "_kWh_m3"
    return {"conv_gap": CHECK[f"conv_{high}_energy{suffix}"] - CHECK[f"conv_{low}_energy{suffix}"],
            "conv_reaction_gap": CHECK[f"conv_{high}_reaction_part"] - CHECK[f"conv_{low}_reaction_part"]}


def long_claims(ny=16, thin_k=100, quantity="E", cut_changed=False, kappa=("constant", "0.5", "2"), salt=0.5, ny_mid=64, swap=False):
    """Claims on the offline runs of `offline_runs.csv`; the arguments pick other runs or other drawn values."""
    a16 = {key: (R[key] if ny == 32 else long_run("ny16", *key)) for key in PRINTED}
    nmo, ntp = ("NTP", "NMO") if swap else ("NMO", "NTP")
    at = {"NMO": I_NMO[3], "NTP": I_NTP[2]}
    drawn_77 = {c: long_run("fig5", c, 1, i_A_m2=i)["E"] / (1 + fig5d_miss(c, i, quantity)) for c, i in at.items()}
    page_77 = {c: long_run("fig5", c, 1, i_A_m2=i)["E"] for c, i in at.items()}
    if cut_changed:  # steeper plateau with the new cut-off, printed plateau with the old one
        steep, flat = (R["NTP tilted", 1], R["NTP tilted", 1000]), (R["NTP", 1], R["NTP", 1000])
    else:
        steep = [long_run("cutoff", "NTP", k, plateau_factor=TILT) for k in (1, 1000)]
        flat = [long_run("cutoff", "NTP", k, plateau_factor=1) for k in (1, 1000)]
    names = ("inputs_left_constant", "inputs_left_half", "inputs_left_double")
    inputs = {name: (R if v == "page" else inputs_runs(v)) for name, v in zip(names, kappa)}
    inputs["inputs_left_salt"] = R if salt == 1.0 else inputs_runs(salt=salt)
    share = {name: M.gap_left(*(v[key]["E"] for key in (("NMO", 1), ("NTP", 1), ("NMO", 1000), ("NTP", 1000)))) for name, v in inputs.items()}
    mid = R["NMO", 1]["E"] if ny_mid == 32 else long_run("ny64", "NMO", 1)["E"]
    thin = [long_run("thin", "NTP", k)["E"] for k in (1, thin_k)]
    return {"table3_worst_ny16": max(abs(a16[key]["E"] / v[0] - 1) for key, v in PRINTED.items()),
            "thin_saved_kWh": thin[0] - thin[1],
            "fig5d_NMO_77": -fig5d_miss("NMO", I_NMO[3], quantity),
            "fig5d_NMO_low_min": min(-fig5d_miss("NMO", i, quantity) for i in I_NMO[:3]),
            "fig5d_NMO_low_max": max(-fig5d_miss("NMO", i, quantity) for i in I_NMO[:3]),
            "fig5d_NTP_worst": max(abs(fig5d_miss("NTP", i, quantity)) for i in I_NTP),
            "fig5d_order_page": page_77[ntp] / page_77[nmo], "fig5d_order_drawn": drawn_77[ntp] / drawn_77[nmo],
            "saved_steep_oldcut": M.saved(*steep), "saved_flat_newcut": M.saved(*flat), **share,
            "inputs_removal_salt": (R if salt == 1.0 else inputs_runs(salt=salt))["NMO", 1]["removal"],
            "grid_ny_NMO": mid / R["NMO", 1]["E"] - 1, "grid_rest_NMO": FINE["NMO", 1]["E"] / mid - 1}


def surface_claims(surface=True):
    """Claims on the two causes; ``surface`` False leaves the particle surface as it is in every run."""
    half, double = (0.5, 2) if surface else (1, 1)
    base, both = surface_saved(1e-3, 1), surface_saved(5e-4, 1)
    a, b = surface_saved(1e-3, half), surface_saved(5e-4, double)
    return {"surface_saved_half": a, "surface_saved_thin": b, "surface_reaction_half": surface_runs(1e-3, half)["reaction"],
            "surface_cause_balance": (a - base) / (b - base)}


def fig5a_claims(swap=False):
    """NTP over NMO polarisation at about 77 A/m2, page model and drawn; ``swap`` interchanges the cells."""
    low, high = ("NTP", "NMO") if swap else ("NMO", "NTP")
    return {"fig5a_order_page": POL[high] / POL[low], "fig5a_order_drawn": POL_DRAWN[high] / POL_DRAWN[low]}


def norec_claims(quantity="E0"):
    """Largest ratio of NTP to NMO energy at the currents of Fig. 5d drawn for both cells (nearest pairs)."""
    d = DATA["fig5"].query("quantity == @quantity")
    a, b = (d[d.cell == c].sort_values("i_A_m2").value.to_numpy() for c in ("NMO", "NTP"))
    n = min(len(a), len(b))
    return {"norec_ratio_max": float(np.max(b[:n] / a[:n]))}


B = {**thin_claims(), **surface_claims(), **fig5a_claims(), **tenfold_claims(), **conv_claims(), **long_claims(), **norec_claims(),
     **cell_claims({k: r for k, r in R.items() if k[0] != "NTP tilted"}), **table_claims(PRINTED), **front_claims(), **flow_claims(), **fine_claims(FINE),
     "split_closes": closing, "gap_left_k10": LEFT_10, "E_NMO_k10": R["NMO", 10]["E"], "E_NTP_k10": R["NTP", 10]["E"],
     "saved_tilted": SAVED["NTP tilted"], "gather_tilted": GATHER["NTP tilted"], "slope_NTP": SLOPE["NTP"], "slope_tilted": SLOPE["NTP tilted"],
     "util_gap_NTP": abs(UTIL_WINDOW - PRINTED["NTP", 1][1]), "removal_gap": MISFIT, "order_axial": ORDER["orders"][0],
     "newton_tolerance": TOL_MOVE, "jacobian": JAC, "reservoir_ratio": RES_RATIO, "excess_63": EXCESS, "excess_63_lo": EXCESS_LO,
     "offline_min": float(OFFLINE.share_left.min()), "offline_max": float(OFFLINE.share_left.max())}

V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("E_NMO", "value", V(0.01)), ("E_NTP", "value", V(0.005)), ("E_NMO_k10", "value", V(0.01)), ("E_NTP_k10", "value", V(0.01)),
    ("E_NMO_k1000", "value", V(0.01)), ("E_NTP_k1000", "value", V(0.01)),
    ("reaction_NMO", "value", V(0.02)), ("reaction_NTP", "value", V(0.02)), ("gap", "value", V(0.02)), ("reaction_gap", "value", V(0.02)),
    ("removal_NMO", "value", V(0.005)), ("removal_NTP", "value", V(0.003)),
    ("split_closes", "bound", dict(max=1e-8, basis="identity", note="V, all runs of the page grid")),
    ("share_reaction", "bound", dict(min=0.7, basis=CH, note="reaction part of the energy difference, first discharge, 51 A/m2")),
    ("table3_left", "value", V(1e-6)), ("table3_gap_k1", "value", V(1e-6)), ("table3_gap_k10", "value", V(1e-6)),
    ("table3_left_lo", "bound", dict(min=0.7, basis=CH, note="printed energies, lowest of 16 rounding corners")),
    ("table3_left_hi", "bound", dict(max=0.85, basis=CH, note="printed energies, highest of 16 rounding corners")),
    ("gap_left_k10", "value", V(0.02)),
    ("gap_left_k1000", "bound", dict(min=0.7, max=0.85, basis=CH, note="page grid")),
    ("returned_NTP", "bound", dict(min=0.5, basis=CH, note="rise of the other losses over the reaction loss removed")),
    ("saved_NTP", "value", V(0.03)), ("saved_tilted", "bound", dict(min=0.5, basis=CH, note="most of the reaction loss")),
    ("gather_NTP", "bound", dict(min=1.3, basis=CH, note="rise of max/mean membrane current, k x 1 to x 1000")),
    ("gather_NMO", "bound", dict(max=1.2, basis=CH, note="the same in NMO")),
    ("gather_tilted", "bound", dict(max=1.2, basis=CH, note="the same in NTP with the steeper plateau")),
    ("gather_NTP_k1", "value", V(0.02)), ("gather_NTP_k1000", "value", V(0.02)),
    ("slope_NTP", "value", V(0.01)), ("slope_tilted", "value", V(0.01)),
    ("table3_worst", "bound", dict(max=0.06, basis=CH, note="4 energies of Table III, NTP labels interchanged")),
    ("util_gap_NTP", "bound", dict(max=3.0, basis=CH, note="percentage points, on the charge between the start states")),
    ("pore_velocity_um_s", "bound", dict(min=55.5, max=56.5, basis=CH, note="rounds to the printed 56")),
    ("residence_time_s", "bound", dict(min=359.0, max=361.0, basis=CH, note="printed 360")),
    ("excess_63", "value", V(1e-6)), ("excess_63_lo", "bound", dict(min=1.7, basis=CH, note="lowest rounding corner")),
    ("front_flat", "value", V(1e-6)), ("front_gap", "bound", dict(max=0.02, basis=CH, note="closed form against the march, dU 0 and 20 mV")),
    ("removal_gap", "bound", dict(max=2.0, basis=CH, note="percentage points, 31 DIGITISED removals")),
    ("reservoir_ratio", "value", V(1e-6)),
    ("route_gap", "bound", dict(max=0.015, basis=CH, note="4 energies, code with the same scheme and grid")),
    ("scheme_gap", "bound", dict(max=0.02, basis=CH, note="4 energies, second-order code")),
    ("grid_error_E", "bound", dict(max=0.02, basis=CH, note="page grid against the refined runs")),
    ("grid_error_reaction", "bound", dict(max=0.06, basis=CH, note="page grid against the refined runs")),
    ("refined_gap", "value", V(1e-3)), ("refined_reaction_gap", "value", V(1e-3)), ("refined_share", "value", V(1e-3)),
    ("refined_left", "bound", dict(min=0.65, max=0.9, basis=CH, note="refined runs")), ("refined_returned", "value", V(1e-3)),
    ("offline_min", "bound", dict(min=0.65, basis=CH, note="4 variants run with the second code")),
    ("offline_max", "bound", dict(max=0.9, basis=CH, note="4 variants run with the second code")),
    ("order_axial", "bound", dict(min=0.8, max=1.3, basis=CH, note="upwind convection, self-convergence, 8-16-32 cells")),
    ("newton_tolerance", "bound", dict(max=1e-6, basis="tolerance", note="kWh/m3, 3 x 4 cells, page setting against a step below 1e-9")),
    ("jacobian", "bound", dict(max=1e-4, basis="tolerance", note="central differences")),
    ("salt_balance", "bound", dict(max=1e-10, basis="identity", note="relative to the charge, all runs")),
    ("saved_kWh_NTP", "value", V(0.03)), ("table3_saved_NTP", "value", V(1e-6)), ("table3_saved_NTP_pct", "value", V(1e-6)),
    ("thin_saved_pct", "value", V(0.02)), ("thin_reaction", "value", V(0.02)), ("thin_ohmic", "value", V(0.02)),
    ("thin_reaction_ratio", "bound", dict(min=1.3, basis=CH, note="reaction loss at 0.5 mm over that at 1 mm")),
    ("thin_ohmic_ratio", "bound", dict(max=0.6, basis=CH, note="ohmic loss at 0.5 mm over that at 1 mm")),
    ("returned_NTP_k10", "value", V(0.02)), ("thin_returned_NTP", "value", V(0.02)),
    ("surface_saved_half", "value", V(0.02)), ("surface_saved_thin", "value", V(0.02)), ("surface_reaction_half", "value", V(0.02)),
    ("surface_cause_balance", "bound", dict(min=0.75, max=1.33, basis=CH, note="gain from half the surface over gain from half the thickness")),
    ("fig5a_order_page", "bound", dict(min=1.0, basis=CH, note="NTP over NMO polarisation at about 77 A/m2, page model")),
    ("fig5a_order_drawn", "bound", dict(min=1.0, basis=CH, note="the same as drawn in Fig. 5a")),
    ("gather_NTP_k10", "bound", dict(min=1.1, basis=CH, note="rise of max/mean membrane current, k x 1 to x 10")),
    ("conv_gap", "value", V(1e-6)), ("conv_reaction_gap", "value", V(1e-6)),
    ("refined_gather_k1", "value", V(1e-3)), ("refined_gather_k1000", "value", V(1e-3)), ("refined_saved_NTP", "value", V(1e-3)),
    ("table3_worst_ny16", "value", V(0.02)), ("thin_saved_kWh", "value", V(0.02)),
    ("fig5d_NMO_77", "value", V(0.02)), ("fig5d_NMO_low_min", "value", V(0.02)), ("fig5d_NMO_low_max", "value", V(0.02)),
    ("fig5d_NTP_worst", "bound", dict(max=0.02, basis=CH, note="3 drawn currents")),
    ("fig5d_order_page", "bound", dict(min=1.0, basis=CH, note="NTP over NMO energy at about 77 A/m2, page model")),
    ("fig5d_order_drawn", "bound", dict(max=1.0, basis=CH, note="the same as drawn in Fig. 5d")),
    ("saved_steep_oldcut", "value", V(0.01)), ("saved_flat_newcut", "value", V(0.01)),
    ("inputs_left_constant", "value", V(0.005)), ("inputs_left_half", "value", V(0.005)), ("inputs_left_double", "value", V(0.005)),
    ("inputs_left_salt", "value", V(0.005)), ("inputs_removal_salt", "value", V(0.005)),
    ("grid_ny_NMO", "value", V(0.05)), ("grid_rest_NMO", "value", V(0.05)),
    ("norec_ratio_max", "bound", dict(max=0.999, basis=CH, note="below 1: NTP needs less without energy recovery")),
]
assert sorted(n for n, _, _ in SPEC) == sorted(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)

# %%
SIX = {k: r for k, r in R.items() if k[0] != "NTP tilted"}
TILTED = {**SIX, ("NTP", 1): R["NTP tilted", 1], ("NTP", 1000): R["NTP tilted", 1000]}


def end_sum(key):
    """A run whose energy is summed with the voltage at the end of each step."""
    cell = M.DesalinationCell(**CELLS[key[0]], k_factor=float(key[1]))
    return {**R[key], **M.measures(cell, R[key]["discharge"], end_values=True)}


def central_order():
    e = [run("NMO", ny=n, defects={"central": True})["E"] for n in (8, 16, 32)]
    return M.observed_order(*e)


def without(part):
    cell = M.DesalinationCell(**CELLS["NMO"])
    return M.measures(cell, R["NMO", 1]["discharge"], skip=(part,))["closing"]


LOOSE = (("tol", 0.3), ("backward_tol", None))
ROWS = [  # (label, function that returns the claims with the defect)
    ("no salt flux at the membrane, NMO at k x 1", lambda: cell_claims({**SIX, ("NMO", 1): run("NMO", defects={"membrane_salt": 0.0})})),
    ("plateau of NTP 8 times steeper in the NTP cell", lambda: {**cell_claims(TILTED), "slope_NTP": SLOPE["NTP tilted"]}),
    ("rate constants x 1000 in both base cells", lambda: cell_claims({**SIX, ("NMO", 1): R["NMO", 1000], ("NTP", 1): R["NTP", 1000],
                                                                    ("NMO", 1000): R["NMO", 1], ("NTP", 1000): R["NTP", 1]})),
    ("energy summed with the voltage at the end of each step", lambda: cell_claims({k: end_sum(k) for k in SIX})),
    ("NTP cell in the place of the NMO cell", lambda: cell_claims({**SIX, ("NMO", 1): R["NTP", 1], ("NMO", 1000): R["NTP", 1000], ("NTP", 1): R["NMO", 1], ("NTP", 1000): R["NMO", 1000]})),
    ("refined comparison with the rate constants x 1000 at k x 1", lambda: fine_claims({**FINE, ("NTP", 1): FINE["NTP", 1000], ("NTP", 1000): FINE["NTP", 1]})),
    ("refined runs of the two cells interchanged", lambda: fine_claims({("NMO", k): FINE["NTP", k] for k in (1, 1000)}
                                                                     | {("NTP", k): FINE["NMO", k] for k in (1, 1000)})),
    ("energy of NTP taken from the row for 1 S/m in Table III", lambda: table_claims({**PRINTED, ("NTP", 1): table_energy("NTP", "sigma_s_S_m", 1)})),
    ("Table III with its rate constants as printed", lambda: table_claims(PRINTED_AS_LABELLED)),
    ("the tenfold rate constant on both sides of Table III", lambda: {"table3_gap_k1": PRINTED["NTP", 10][0] - PRINTED["NMO", 10][0]}),
    ("k x 1 instead of k x 10", lambda: {"gap_left_k10": M.gap_left(*(R[c, 1]["E"] for c in ("NMO", "NTP", "NMO", "NTP"))),
                                          "E_NMO_k10": R["NMO", 1]["E"], "E_NTP_k10": R["NTP", 1]["E"]}),
    ("plateau slope of the paper in the steeper case", lambda: {"saved_tilted": SAVED["NTP"], "gather_tilted": GATHER["NTP"], "slope_tilted": SLOPE["NTP"]}),
    ("concentration term left out of the split", lambda: {"split_closes": without("concentration")}),
    ("utilisation on the printed 16.1 mAh/cm2", lambda: {"util_gap_NTP": abs(UTIL_PRINTED_CAPACITY - PRINTED["NTP", 1][1])}),
    ("pore velocity as porosity times superficial velocity (p. A534)", lambda: flow_claims(printed=True)),
    ("minimum energy taken at 68 % removal", lambda: {"excess_63": 0.74 / M.minimum_energy(0.68), "excess_63_lo": 0.735 / M.minimum_energy(0.685)}),
    ("current spread evenly along the channel", lambda: front_claims(even=True)),
    ("front without the credit dU/2", lambda: front_claims(cost=0.0)),
    ("removal without the factor for the water recovery", lambda: {"removal_gap": M.removal_misfit(POINTS, both=False)}),
    ("removal with the pores as rich as the outlet", lambda: {"removal_gap": M.removal_misfit(POINTS, share=1.0)}),
    ("printed reservoir profile against half the source", lambda: {"reservoir_ratio": M.reservoir_profile(CASE.L, CASE, RES_I, printed=True) / M.reservoir_solve(CASE, RES_I, source=0.5)}),
    ("steeper plateau added to the offline set", lambda: {"offline_min": min(B["offline_min"], cell_claims(TILTED)["gap_left_k1000"])}),
    ("Table III as printed added to the offline set", lambda: {"offline_max": max(B["offline_max"], printed_gap(PRINTED_AS_LABELLED))}),
    ("central instead of upwind convection", lambda: {"order_axial": central_order()}),
    ("Newton stopped at a step of 0.3", lambda: {"newton_tolerance": abs(run("NMO", march=LOOSE, **small)["E"] - run("NMO", march=TIGHT, **small)["E"])}),
    ("1 % error in one derivative of the Jacobian", lambda: {"jacobian": jacobian_error(1.01)}),
    ("thin runs without the tenfold rate constant", lambda: thin_claims(k=1)),
    ("1 mm electrodes in the thin runs (sensitivity)", lambda: thin_claims(w=1e-3)),
    ("NMO in the place of NTP at k x 10 (sensitivity)", lambda: tenfold_claims("NMO")),
    ("second code: energies at k x 1000 for k x 1", lambda: {"conv_gap": conv_claims(k="1000")["conv_gap"]}),
    ("second code: rows of the two cells interchanged", lambda: conv_claims(swap=True)),
    ("32 cells along the flow for the 16-cell and middle runs (sensitivity)", lambda: long_claims(ny=32, ny_mid=32)),
    ("thin electrode compared at k x 10 instead of k x 100 (sensitivity)", lambda: long_claims(thin_k=10)),
    ("Fig. 5d read without energy recovery (sensitivity)", lambda: long_claims(quantity="E0")),
    ("cells at 77 A/m2 interchanged", lambda: long_claims(swap=True)),
    ("cut-off changed together with the plateau (sensitivity)", lambda: long_claims(cut_changed=True)),
    ("page inputs in place of the changed inputs (sensitivity)", lambda: long_claims(kappa=("page",) * 3, salt=1.0)),
    ("energy with recovery in the place of without", lambda: norec_claims("E")),
    ("particle surface unchanged in the surface runs (sensitivity)", lambda: surface_claims(surface=False)),
    ("polarisation of the two cells interchanged", lambda: fig5a_claims(swap=True)),
]
claims.define_rows([r_ for r_, _ in ROWS])
BREAK = []
for row, study in ROWS:
    for name, value in study().items():
        BREAK.append((row, name, value, claims.breaks(row, name, value)))

# %%
print(f"{'injected defect':<66} {'failed':>6}  examples (claim: value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<66} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s, of which {t_runs:.0f} s for the first cycles)")

# %% [markdown]
# **What the page does not claim.** Anything about real NTP or NMO cells: all numbers are model results for one salinity and one water recovery, and unless stated for 51 A/m², 1 mm electrodes and full
# recovery of the energy that the cell gives back. Without that recovery the NTP cell needs less energy than the NMO cell at every current drawn for both in Fig. 5d. That NTP is the worse material in
# general. That the equations for the conductivity and the salt flux at the membrane are the ones the authors used: neither is printed.
#
# **Left out:** Table I, Figs. 1, 3, 4, 6 and 9, the polarisation panels of Figs. 5, 7 and 8 except Fig. 5a at about 77 A/m², the other energy panels except Fig. 5d,
# and in Fig. 5d the NTP points at 12 A/m² and from 100 A/m² up; a trial run at 100 A/m² was further from the drawn point than the currents compared. The rows of Table III with a tenfold *lower* rate constant
# and the rows of Table II for other electronic conductivities were not run.

# %% [markdown]
# ## What pymrm adds
#
# pymrm supplies the transport operators, `BlockLayout`, which places the six groups of unknowns, and `newton` with the exact Jacobian; `checks` supplies the Jacobian and order tests. The split of the voltage, the closed forms and the march of R5 are NumPy and SciPy. The model is the paper's.
# The page adds the split, the comparison of both cells with fast reactions, the faster reaction in a thinner NTP electrode, the test of the slope, and closed forms for the front and for the removal; none of these is in the two papers read for it.

# %% [markdown]
# ## Reuse

# %%
say("- **Before you look for a faster material, repeat the run with a faster reaction.** The difference between the two energies is what kinetics can save; the reaction part of the split "
    "overstates it (NTP, 51 A/m²: <<a:.2f>> against <<b:.2f>> kWh/m³ at 1 mm, <<c:.2f>> against <<d:.2f>> at 0.5 mm). `DesalinationCell(material, phi_eq, case, k_factor)` does both. "
    "Raise `k_factor` in steps (10, 30, 100) until the energy settles: at 1000 the solver can stop without convergence.",
    a=R["NTP", 1]["reaction"], b=R["NTP", 1]["E"] - R["NTP", 1000]["E"], c=THIN[1]["reaction"], d=THIN[1]["E"] - long_run("thin", "NTP", 100)["E"])

# %% [markdown]
# - **Another material:** make a `Material` and pass its equilibrium potential as a SciPy interpolator with a `derivative()`.
# - **Limits:** the class has equal flows in both electrodes (50 % water recovery), a membrane that blocks sodium completely, and no concentration differences inside the particles.
# - **Related pages:** `J3.10` (a flow battery with the same structures and dissolved reactants), `J3.32` (desalting by double layers, without a reaction), `J3.4` (the porous-electrode battery cell), `J3.31` (an electrode with a flat potential and a phase
#   boundary in the particles).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
for literal, name in (("0.37", "refined_reaction_gap"), ("0.43", "refined_gap"),
                      ("0.36", "reaction_gap"), ("0.43", "gap"), ("0.38", "conv_reaction_gap"), ("0.44", "conv_gap"),
                      ("0.15", "table3_saved_NTP"), ("9 %", "table3_saved_NTP_pct"), ("28 %", "thin_saved_pct")):
    claims.says(literal, name)
claims.report();   # the semicolon keeps the notebook from echoing the payload
