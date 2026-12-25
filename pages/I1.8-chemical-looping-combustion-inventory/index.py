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
# title: "Chemical-looping combustion: how much oxygen carrier do the fuel and air reactors need?"
# description: "Adanez and co-workers size a chemical-looping unit with a characteristic reactivity in which every particle enters each reactor at the mean conversion. The page checks the review's circulation numbers and reactivity table and solves the coupled fuel and air reactors. Under perfect mixing, the same kinetic law in both reactors and equal reduction and oxidation times, the symmetric cases studied need more carrier than the mean-inlet estimate, which the review calls a minimum."
# categories: [sec:I, struct:S7, struct:S11, tier:T1, data:tier2]
# date: 2026-12-21
# ---
#
# # Chemical-looping combustion: how much oxygen carrier do the fuel and air reactors need?
#
# **Catalog ID:** `I1.8` · **Structures:** `S7`, `S11` · **Tier:** T1
#
# In chemical-looping combustion a metal-oxide carrier brings oxygen from an air reactor to a fuel reactor, and the
# review of Adanez and co-workers (2012) estimates how much carrier each reactor needs as if every particle entered
# with the mean conversion. **In two perfectly mixed reactors the particles enter with a spread of conversions, and a
# carrier that reacts at a constant rate then needs 13.6 to 19.6 % more than this estimate (same rate law, equal
# conversion times and the same carrier mass in both reactors, conversion change across a reactor of 0.2 to 0.6).**
# For a shrinking core the excess depends on what is assumed for a particle that enters partly converted: 18.4 to
# 24.4 % if each visit starts on the curve of a fresh particle, as the review assumes (p. 262), and 35.5 to 61.8 % if
# its unconverted material is always one compact core. The review calls its estimate a minimum for another reason,
# the resistance to gas transfer in the bed, which it says can multiply the inventory by "a factor from 2 to 10" (p.
# 264).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.8-chemical-looping-combustion-inventory"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_div (the loop population balance), checks.find_roots
# and checks.observed_orders. numpy and scipy: Table 12 roots, the Eq. 66 quadrature, the exact loop
# (matrix exponential), the transfer operator and the Monte Carlo route.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta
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


# %% [markdown]
# ## Background
#
# A chemical-looping unit is two fluidised beds joined by the circulating carrier. The circulation must carry
# the oxygen the fuel needs, and each bed must hold enough carrier that, at its reaction rate, it takes up or
# gives off that oxygen. The review sizes the first with an oxygen balance per MWth of fuel (Section 2.1.3,
# pp. 220-224) and the second with a characteristic reactivity of each bed (Section 6.4, p. 262), which
# gives the dependence on the change of the oxidation degree across a reactor, $\Delta X_s$, and the mean
# conversion at its inlet for fixed carrier and operating parameters (Section 6.5.3, pp. 264-265, and
# Figs. 23-24).
#
# Inside one perfectly mixed bed the particles do not share one conversion. The review names three ways to
# treat that, "(1) homogeneous conversion of solid particles in the reactor, which has been used mainly in
# CFD models; (2) a population balance to the solid particles [339,340]; and (3) a residence time
# distribution of solids in the reactor [124,200,341]" (p. 262), and uses (3): an exponential residence-time
# distribution in each bed with every particle entering at the mean inlet conversion. But in a loop the inlet
# of one bed is the outlet of the other, a distribution, not a mean. The page asks how much that changes the
# inventory, which way, and whether the review's printed numbers and rules hold. The population balance is
# not new: Table 9 of the review (p. 252) lists a population balance with a fuel and an air reactor model (Xu et
# al. [340], not read here), so the coupled solve is not claimed as new; what the page computes is the size
# of the gap.

# %% [markdown]
# ## The published model
#
# **Circulation (Section 2.1.3).** Reaction (3) (p. 220), $\mathrm{C}_n\mathrm{H}_{2m}\mathrm{O}_p + d\,
# \mathrm{O}_2 \rightarrow n\,\mathrm{CO}_2 + m\,\mathrm{H_2O}$ with $d = n + m/2 - p/2$, is the sum of the
# reduction and the oxidation, so Table 2 (p. 224, reduction enthalpies per mol of fuel, oxidation per mol
# O$_2$) must satisfy Hess's law $\Delta H_c = \Delta H_{r,\mathrm{fuel}} + d\,\Delta H_{r,\mathrm{O_2}}$
# for every one of its rows. For 1 MWth and full gas conversion the circulation is Eq. 4 (p. 223)
#
# $$\dot m_{OC} = \frac{1}{R_{OC}\,\Delta X_s}\,\frac{2 d M_O}{\Delta H_c^0},$$
#
# with $R_{OC} = x_{OC} R_O$ (Eq. 6) and $R_O = (m_o - m_r)/m_o$ (Eq. 7); $\dot m_O = 2dM_O/\Delta H_c^0$ is
# the oxygen flow, in kg O s$^{-1}$ MWth$^{-1}$ in the Nomenclature (p. 268). Eq. 8 (p. 223) defines the
# oxygen-carrier to fuel ratio as $\phi = R_{OC}\dot m_{OC}/(\dot m_O M_O)$.
#
# **Characteristic reactivity (Section 6.4, p. 262).** The mean rate of oxygen transfer in reactor $j$ with a
# residence-time distribution $E(t)$ is Eq. 66, $(\overline{-r_O}) = R_{OC}\int_0^{\tau_c}
# (\mathrm{d}X_s/\mathrm{d}t)\,E(t)\,\mathrm{d}t$, written through Eq. 67 as $(\overline{-r_O}) =
# (\Phi_j/\delta)(-r_O)$ with $(-r_O)$ the rate at $X_s = 0$. The review states the rule for a particle that
# enters partly converted: "The variation of solids conversion proceeds from $X_s = 0$ at $t = 0$ to $X_s =
# 1-\bar X_{s,in}$ at $t = \tau_c$ [124,126]" (p. 262). **This per-visit rule is an assumption of the
# review:** every visit runs the conversion-time curve of a fresh particle from its start, stopped when the
# particle is fully converted. For the constant-rate law it is exact. For a shrinking core it is exact as long
# as the front stays in the shell that the other reactor has just formed, because that front starts again at the
# outer surface; deeper in it is an approximation. A single compact core of unconverted material (a rate that
# depends on $x$ only) is another assumption, compared in the Results. With perfect mixing, "Perfect mixing of
# solids was assumed" (p. 262), and $\kappa = t_m/\tau$, Table 12 gives $\Phi_j$ for three laws, $X = \bar X_{s,in}$, $\Delta = \Delta
# X_s$:
#
# | law $t/\tau$ | Table 12 (p. 262) | $\delta$ |
# |---|---|---|
# | $X_s$ | $\Phi = 1 - \exp\!\left(-\frac{1-X}{\Delta}\Phi\right)$ | 1 |
# | $1-(1-X_s)^{1/3}$ | $\Phi = 3\left[1 - X^{2/3}e^{-a}\right] - \frac{6\Delta}{\Phi}\left[1 - X^{1/3}e^{-a}\right] + \frac{6\Delta^2}{\Phi^2}\left[1 - e^{-a}\right]$, $a = \frac{1-X^{1/3}}{\Delta}\Phi$ | 3 |
# | $-\ln(1-X_s)$ | $\Phi = \frac{\Phi}{\Phi+\Delta}\left[1 - \exp\!\left(\frac{\Delta+\Phi}{\Delta}\ln X\right)\right]$ | 1 |
#
# Use the positive root for $0<\Delta X_s<1-X$; the printed row 2 expression is singular at $\Phi=0$. In the FR, $\bar X_{s,in} = 1 -
# \bar X_{o,inFR}$; in the AR, $\bar X_{s,in} = \bar X_{o,inFR} - \Delta X_s$.
#
# **Inventory (Section 6.5.3).** The review bases the inventory on the average reaction rate, "see Eq. (70)
# together with Table 12 and Fig. 21" (p. 264); no Eq. (70) is printed (the last numbered equation is 67, p. 262). The page derives
# it from Eq. 67, $(-r_O) = R_{OC}\delta/\tau_j$ and the oxygen balance $\dot m_O = m_j(\overline{-r_O})$:
# $m_j = \dot m_O\tau_j/(R_{OC}\Phi_j)$, so in units of $\dot m_O\tau_{red}/R_{OC}$ the total is
# $m_{tot}(x) = 1/\Phi_{FR}(1 - x) + \rho/\Phi_{AR}(x - \Delta X_s)$ with $x = \bar X_{o,inFR}$ and $\rho =
# \tau_{ox}/\tau_{red}$. Since $\Phi_j = \Delta X_s\,\tau_j/t_j$, the ratio of two inventories for the same reactor at fixed
# $\Delta X_s$, oxygen flow, carrier capacity and full-conversion time is the inverse ratio of their $\Phi_j$. Abad et al., Energy Fuels 21,
# 1843 (2007), the review's ref. [232], print the same relation for one reacting gas (their Eq. 14, p. 1850, which cites [124] among others).
#
# **The loop (the page's model of approach (2)).** With $x$ the oxidation degree, the per-visit rule moves a
# particle by a decrement $D = F(T/\tau)$ per visit, $T$ exponential with mean $t_j$, $F$ the fresh law:
# $x_{out} = \max(x_{in} - D, 0)$ in the FR and $\min(x_{in} + D, 1)$ in the AR. For the constant-rate law
# ($F(\theta) = \min(\theta, 1)$) this is a population balance in $x$ with constant growth: densities $g$
# (FR) and $h$ (AR) on $(0, 1)$, atoms $P_0$ (fully reduced, in the FR) and $P_1$ (fully oxidised, in the
# AR), $\mu_F = t_F/\tau_{red}$, $\mu_A = t_A/\tau_{ox}$:
#
# $$\frac{\mathrm{d}}{\mathrm{d}x}(-\mu_F g) + g - h = 0,\qquad \frac{\mathrm{d}}{\mathrm{d}x}(\mu_A h) + h -
# g = 0,$$
#
# with $\mu_F g(1) = P_1$, $P_0 = \mu_F g(0^+)$, $\mu_A h(0) = P_0$, $\int g + P_0 = 1$ (the AR
# normalisation $\int h + P_1 = 1$ follows). Then $\Delta X_s = \bar x_{in,F} - \bar x_{in,A}$ with $\bar
# x_{in,F} = \int x h + P_1$, $\bar x_{in,A} = \int x g$, and the loop's $\Phi_F = \Delta X_s/\mu_F$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\Delta X_s$ | change of oxidation degree across a reactor | `dX` |
# | $\bar X_{o,inFR}$, $\bar x_{in,F}$ | mean oxidation degree at the FR inlet | `x`, `xinF` |
# | $\Phi_j$ | characteristic reactivity, Table 12 root | `closure_phi(r, X, dX)` |
# | $\kappa$, $\mu$ | mean residence over full-conversion time (SCM, constant rate) | `kappa`, `mu_F`, `mu_A` |
# | $\rho$ | $\tau_{ox}/\tau_{red}$ | `rho` |
# | $g, h, P_0, P_1$ | loop densities and atoms | `LoopPBE.solve()` |

# %% [markdown]
# ## Parameters and assumptions
#
# Printed (read from the page images): Table 2 (p. 224), the text values of p. 223 (flows, riser limit,
# thresholds), $M_O$ (Nomenclature, p. 268), the $R_O$ of Fig. 4 that the text's oxide contents use and those
# that R1 checks against their formulas (p. 223), $\delta$ of Table 12 (p. 262) and Table 11's row for CuO on
# Al$_2$O$_3$ of ref. [200] (p. 261). The review gives no $\tau_{red}$, $\tau_{ox}$, $k_0$ or grain sizes for the carriers in Figs. 23-25.
# For the carrier of Fig. 24 its Table 11 (p. 260, 60 wt% NiO on Al$_2$O$_3$, refs. [124, 232]) names one model, the
# shrinking core in spherical grains, for the reduction gases and for O$_2$: Table 12 row 2 in both reactors. The page
# computes normalized inventories.
#
# Assumptions, with their origin:
#
# - perfect mixing of solids and an exponential residence-time distribution in each bed: the review's
#   (Table 12, p. 262);
# - the per-visit rule: the review's (p. 262), an assumption (see above);
# - the same kinetic law in both reactors and $\rho = \tau_{ox}/\tau_{red} = 1$ for the loop (R4, R5):
#   CHOSEN. Table 12 gives the reactivity for each of three alternative laws, and the review gives no $\rho$
#   for the Fig. 24 carrier;
# - $\Delta H_c$ from the NiO/Ni row of Table 2: CHOSEN (the rounding windows of all rows overlap for each tested fuel, C1);
# - the asymmetric test loops, the Fig. 24 bins, the scan grids, the Monte Carlo settings and the closure
#   optimiser's step: CHOSEN, listed in the next cell.

# %%
CHOSEN = [
    ("Delta H_c of reaction (3)", "Table 2 row NiO/Ni (C1 shows that the row rounding windows have a common overlap for each tested fuel)"),
    ("headline Delta X_s", f"{M.DXS}, inside the review's 'about 0.2-0.6' (p. 264)"),
    ("asymmetric constant-rate loops (mu_F, mu_A)", f"{M.ASYM}"),
    ("pymrm ladders", f"asymmetric N {M.C0.fv_levels}, symmetric N {M.C0.sym_levels}, headline N 200"),
    ("transfer-operator ladder", f"N {M.C0.op_levels}; roots and searches on N {M.C0.op_levels[0]}"),
    ("Monte Carlo", "particles {}, visits {}, burn-in {}, batches {}, seed {}".format(*M.C0.mc)),
    ("fixed kappa of the Monte Carlo comparison", ", ".join(v for v, _ in M.MC_KAPPAS)),
    ("split scan kappa_A/kappa_F at Delta X_s 0.4", f"{M.SPLIT_Q}"),
    ("Fig. 24 bins", "8 bins of width 0.1 from Delta X_s 0.2, bin means; log-rho search on [0.1, 10]"),
    ("closure optimum", "scan of 9 points, then the root of the central difference (step 1e-5)"),
    ("Table 12 root", "halving down from delta until the residual turns positive, then brentq"),
    ("rounding corners", "half a unit of the last printed digit"),
]
for k, v in CHOSEN:
    print(f"{k:<46} {v}")

# %% [markdown]
# ## The data
#
# All values are printed by the review or read from its figures; none is a measurement. Tier 2: Table 2 and
# the text values, transcribed from the page images. Tier 4, DIGITISED, model output and never data: the
# level curves of Fig. 21 (p. 262) and the dashed line and level crossings of Fig. 24 (p. 265), read by
# a script at 600 ppi (each sidecar names the method and the reading error). The check values come
# from a second route (numpy and scipy, not this page's code). No dataset is borrowed from another page.

# %%
FILES = ["adanez-2012-table2.csv", "adanez-2012-printed-values.csv", "adanez-2012-fig21-contours.csv",
         "adanez-2012-fig24-minimum-line.csv", "adanez-2012-fig24-level-crossings.csv", "check_values.csv"]
for f in FILES:
    meta = load_meta(f, page=PAGE)
    print(f"{f}: {meta['acquisition']['method']}; {meta['title']}")
DATA = M.prepare_data(load_data(FILES[0], page=PAGE, dtype=str), load_data(FILES[1], page=PAGE, dtype=str),
                      load_data(FILES[2], page=PAGE), load_data(FILES[3], page=PAGE),
                      load_data(FILES[4], page=PAGE), load_data(FILES[5], page=PAGE))

# %% [markdown]
# ## PyMRM implementation
#
# The constant-rate loop is one sparse linear system in pymrm (`model.LoopPBE`). Each reactor has `(n, 1)`
# cells on $x \in [0, 1]$, an internal coordinate, so `construct_div(..., nu=0)` (Cartesian). The FR density
# is convected with `construct_convflux_upwind` at $v = -\mu_F$ (oxygen leaves, $x$ falls), the AR density
# at $v = +\mu_A$. Boundary conditions with the outward normal:
#
# - FR inflow face $x = 1$ carries the AR atom: `{"a": 0, "b": 1, "d": -1/v}` with `shapes_d`, the atom
#   $P_1$ as the external unknown, so the face flux is $v \cdot P_1/\mu_F = -P_1$ (`d` is a coefficient);
# - FR outflow face $x = 0$: `{"outflow": True}`, and $P_0$ is the operator's own flux through that face;
# - AR inflow face $x = 0$ carries $P_0$ (flux $+P_0$), AR outflow face $x = 1$: `{"outflow": True}`.
#
# The exchange terms $g - h$ and $h - g$ couple the two densities; the FR normalisation $h\sum g + P_0 = 1$
# replaces the equation of $P_1$, and the AR normalisation is left as a check (C12). Unknowns
# $[g, h, P_0, P_1]$, operators assembled once, one `spsolve`: the problem is linear, so no Newton iteration
# and no numerical Jacobian. The exact solution of the same equations (a block matrix exponential) is the
# second route.
#
# Under the per-visit rule the shrinking-core loop uses a transfer operator in $x$, because the rate depends
# on the time spent in the visit and not on $x$. It runs outside pymrm, as a transfer operator on
# $x$ (exact cell weights of the decrement distribution, `model.transfer_loop`) and as a Monte Carlo of
# single particles (`model.mc_loop`). The cell below runs every study once and asserts the page's functions
# against the independent check table before any claim is registered.

# %%
_t = time.time()
B, CV = M.run(M.C0, DATA, times=TIMES)
CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} check values reproduced, largest relative deviation (here "
      f"{max(abs(v) for v in CHECK.values()):.1e}; study times "
      + ", ".join(f"{k} {v:.1f} s" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## Results

# %%
pct = lambda r: 100 * (r - 1)
K = B["kappas"]
say("**Main result. Under perfect mixing of solids, the same kinetic law in both reactors and $\\tau_{ox} = "
    "\\tau_{red}$, the symmetric loop needs <<a:.1f>> to <<b:.1f>> % more oxygen carrier "
    "than the review's mean-inlet closure for a constant-rate carrier over $\\Delta X_s$ <<lo:g>>-<<hi:g>> "
    "(search peak <<c:.2f>> % at $\\Delta X_s$ = <<d:.4f>>, pymrm checked against an exact solution), and "
    "<<e:.1f>> to <<f:.1f>> % for a shrinking-core carrier under the review's per-visit rule (transfer "
    "operator checked against Monte Carlo reference values). Under the stated Jensen hypotheses the "
    "closure's inventory is a lower bound on the loop inventory (Jensen's inequality, below). The review calls its inventory \"the minimum that could be necessary in a "
    "perfectly stirred reactor because this method does not consider the bubble-emulsion gas transfer "
    "resistance in the bed\" (p. 264); the loop gives a second reason, inside perfectly stirred reactors, and a smaller one: the review says "
    "that the gas transfer resistance can multiply the inventory by \"a factor from 2 to 10\" (p. 264).** "
    "The shrinking-core numbers hold under the review's per-visit rule; the next paragraph gives them for "
    "a rate that depends on the oxidation degree only.",
    a=pct(B["c14_min"]), b=pct(B["c14_max"]), lo=M.DXS[0], hi=M.DXS[-1], c=pct(B["c14_max"]),
    d=B["c14_argmax_dX"], e=B["h_scm_min_pct"], f=pct(B["op_at_argmax_ratio"]))
tg = ("0p2", "0p4", "0p6")
cq = {q: [B[f"cq_{q}_pct_{t}"] for t in tg] for q in ("dist", "rule", "tot")}
say("**A shrinking core whose unconverted material is always one compact core (rates $3x^{2/3}$ and $3(1-x)^{2/3}$ over the "
    "full-conversion time, the same $\\kappa$ in both reactors), at $\\Delta X_s$ = 0.2, 0.4 and 0.6.** The loop "
    "is solved by quadrature (`model.loop_quadrature`; its density times the rate is one flux, so the two balances "
    "reduce to one first-order equation). Against the mean-inlet closure of the same continuing core, the spread of "
    "the inlets adds <<d0:.1f>>, <<d1:.1f>> and <<d2:.1f>> % of inventory. That closure is itself <<r0:.1f>>, "
    "<<r1:.1f>> and <<r2:.1f>> % above the review's Table 12 row 2, which starts the fresh curve at every visit, so "
    "the loop needs <<t0:.1f>>, <<t1:.1f>> and <<t2:.1f>> % more than the review's inventory. A Monte Carlo of "
    "the same loop (<<nm>> particles) gives $\\Delta X_s$ at the $\\kappa$ of the 0.6 loop within 6e-4 of 0.6 in "
    "relative terms (here <<g:.1e>>, standard error <<se:.1e>>), and the quadrature with constant rates equals the "
    "exact loop to 1e-9 (here <<cg:.0e>>).",
    d0=cq["dist"][0], d1=cq["dist"][1], d2=cq["dist"][2], r0=cq["rule"][0], r1=cq["rule"][1],
    r2=cq["rule"][2], t0=cq["tot"][0], t1=cq["tot"][1], t2=cq["tot"][2], nm=M.C0.cq_mc[0],
    g=B["cq_mc_gap"], se=B["cq_mc_se"], cg=B["cq_const_gap"])


# %% [markdown]
# ### R1: circulation, Table 2 and the printed thresholds (arithmetic, no pymrm)

# %%
say("For the three gaseous fuels in Table 2, the rounding windows for $|\\Delta H_c|$ from all "
    "<<nr>> rows share a common part of <<a1:.3f>>-<<a2:.3f>> kJ/mol for CH$_4$, <<b1:.3f>>-<<b2:.3f>> for "
    "H$_2$ and <<c1:.3f>>-<<c2:.3f>> for CO (C1). For 1 MWth the fuel flows are <<n1:.4f>> mol/s CH$_4$, "
    "<<n2:.4f>> CO and <<n3:.4f>> H$_2$, and the oxygen flows <<m1:.2f>>, <<m2:.2f>> and <<m3:.2f>> g/s. The "
    "review prints \"1.25 mol CH4 s−1, 3.53 mol CO s−1, or 4.14 mol H2 s−1\" and \"80, 56, or 66 g/s of "
    "oxygen\" (p. 223): <<ok>> of <<nf>> printed flows are consistent with Table 2 within half a unit of their "
    "last digit (C2). The exception is the CO oxygen flow: Table 2 allows <<lo56:.3f>>-<<hi56:.3f>> g/s, while "
    "the printed 3.53 mol/s times the Nomenclature's $M_O$ gives <<ch:.2f>> g/s, which rounds to the printed "
    "value and provides a possible rounding explanation.",
    nr=len(DATA["table2"]), a1=B["c1_lo_CH4"], a2=B["c1_hi_CH4"], b1=B["c1_lo_H2"], b2=B["c1_hi_H2"],
    c1=B["c1_lo_CO"], c2=B["c1_hi_CO"], n1=B["n_CH4"], n2=B["n_CO"], n3=B["n_H2"], m1=B["mO_CH4"],
    m2=B["mO_CO"], m3=B["mO_H2"], ok=B["c2_n_ok"], nf=B["c2_n_flows"], lo56=CV["oxygen_flow_CO_corner_lo"],
    hi56=CV["oxygen_flow_CO_corner_hi"], ch=B["c2_chain"])
say("At the riser limit the review uses, \"16 kg/s MWth\" (p. 223), and $\\Delta X_s = 1$, Eq. 4 gives the "
    "smallest usable $R_{OC}$: <<r1:.3f>> % for CH$_4$, <<r2:.3f>> % for H$_2$ and <<r3:.3f>> % for CO. The "
    "review's \"oxygen transport capacity values lower than ≈ 0.4 % could not be used for CLC\" (p. 223) names "
    "no fuel; <<nr>> of <<nfu>> fuels (H$_2$ and CO) round to it at one decimal, CH$_4$ does not (C3). The "
    "smallest NiO and CuO contents are <<w1:.2f>> and <<w2:.2f>> wt% for CO, <<w3:.2f>> and <<w4:.2f>> for "
    "H$_2$, <<w5:.2f>> and <<w6:.2f>> for CH$_4$, so \"an amount of 2 wt% of NiO or CuO in the materials can be "
    "enough\" (p. 223) holds in <<nw>> of <<npair>> fuel-oxide pairs: for CO, for H$_2$ with NiO only, for "
    "CH$_4$ with neither. The rounded threshold and Fig. 4's $R_O$ give <<v1:.2f>> (NiO), "
    "<<v2:.2f>> (CuO), <<v3:.2f>> (Mn$_3$O$_4$) and <<v4:.2f>> wt% (Fe$_2$O$_3$). The review rounds its guidance "
    "to \"2 wt% of NiO or CuO\", \"Mn$_3$O$_4$ (> 6 wt%)\" and \"Fe$_2$O$_3$ (> 12 wt%)\" (p. 223). For CH$_4$ "
    "the calculated minima are <<w5:.2f>>, <<w6:.2f>>, <<w7:.2f>> and <<w8:.2f>> wt%.",
    r1=B["roc_CH4"], r2=B["roc_H2"], r3=B["roc_CO"], nr=B["c3_n_round"], nfu=len(M.FUELS),
    w1=B["wt_NiO_CO"], w2=B["wt_CuO_CO"], w3=B["wt_NiO_H2"], w4=B["wt_CuO_H2"], w5=B["wt_NiO_CH4"],
    w6=B["wt_CuO_CH4"], w7=B["wt_Mn3O4_CH4"], w8=B["wt_Fe2O3_CH4"], nw=B["c3_n_wt"], npair=B["c3_n_pairs"],
    v1=B["wt04_NiO"], v2=B["wt04_CuO"], v3=B["wt04_Mn3O4"], v4=B["wt04_Fe2O3"])
say("Two more discrepancies concern the reporting of oxygen transport capacity. Fig. 4's $R_O$ against the "
    "formulas (Eq. 7, standard atomic weights): Fig. 4 has <<nro>> couples; <<nh>> of them are printed one unit "
    "high in the last digit and the other <<nr0>> round to the printed value (Co$_3$O$_4$/CoO <<a:.5f>>, CuAl$_2$O$_4$/Cu·Al$_2$O$_3$ <<b:.5f>>, "
    "CuAlO$_2$/Cu·Al$_2$O$_3$ <<c:.5f>>, Fe$_2$O$_3$/Fe$_3$O$_4$ <<d:.5f>>, and <<e:.5f>> for the printed "
    "Fe$_2$O$_3$·Al$_2$O$_3$/FeAl$_2$O$_4$, which balances only as Fe$_2$O$_3$·2Al$_2$O$_3$/2FeAl$_2$O$_4$). "
    "Fe$_2$TiO$_5$/FeTiO$_3$ is balanced with one more TiO$_2$ (Fe$_2$TiO$_5$·TiO$_2$ to 2 FeTiO$_3$), as the Fe$_2$O$_3$·Al$_2$O$_3$ couple is. "
    "Of the five only Fe$_2$O$_3$/Fe$_3$O$_4$ enters the page, through the printed oxide content above. Table 11 "
    "(p. 261) gives \"R_O = 2.8%\" for 14 wt% CuO on Al$_2$O$_3$; 14 wt% times Fig. 4's CuO/Cu value is "
    "<<f:.2f>> %, so the entry is $R_{OC}$. Table 11 has the same slip on p. 260: \"R_o = 12.9%\" for 60 wt% NiO "
    "on bentonite [108]; 60 wt% times $R_O$ of NiO/Ni from Eq. 7 is <<g:.1f>> %, which is $R_{OC}$.",
    nh=B["m6_n_high"], nro=B["m6_n"], nr0=B["m6_n_round"], g=B["m5_roc_NiO"], a=B["ro_R_O_Co3O4"], b=B["ro_R_O_CuAl2O4"], c=B["ro_R_O_CuAlO2"],
    d=B["ro_R_O_Fe2O3"], e=B["ro_R_O_Fe2O3Al2O3"], f=B["m5_roc"])

# %% [markdown]
# Eq. 8 divides by $\dot m_O M_O$. With $\dot m_O$ in kg O s$^{-1}$ as the Nomenclature (p. 268) and the text
# ("80, 56, or 66 g/s of oxygen", p. 223) define it, $\phi$ is not dimensionless. The review's own words make
# it consistent: "the ratio between the molar oxygen flow transported by the oxygen carrier and the
# stoichiometric amount for complete combustion of the fuel" (p. 223), i.e. $\dot m_O$ molar, or $M_O$
# dropped with $\dot m_O$ as a mass flow. Then $\phi = 1/\Delta X_s$ at the circulation of Eq. 4. Keeping both
# divides by $M_O$ twice, which no reading supports.

# %% [markdown]
# ### R2: Table 12 versus Eq. 66 under the per-visit rule, and Fig. 21 versus row 2

# %%
say("At the <<n>> points tested (three per row, $\\bar X_{s,in}$ and $\\kappa$ CHOSEN) the positive root of "
    "each printed row of Table 12 agrees with the quadrature of Eq. 66 with an exponential residence-time "
    "distribution and the review's per-visit rule within 1e-10 (here <<d:.1e>>, C4). The quote \"When ΔXs is decreased from 1 to ∼0.5, the value of Φj approaches its maximum "
    "value, i.e. δ\" (p. 262) is qualitative; at a fresh inlet ($\\bar X_{o,inFR} = 1$) row 2 gives "
    "$\\Phi/\\delta$ = <<a:.3f>>, <<b:.3f>> and <<c:.3f>> at $\\Delta X_s$ = 0.5, 0.2 and 0.1 (C5), all below 1 "
    "and consistent with \"The value of characteristic reactivity, Φj, is limited between 0 and δ\" (p. 262). "
    "The <<nr>> DIGITISED reads of Fig. 21 lie within <<m:.4f>> in $\\Delta X_s$ of their row 2 level curves "
    "or the diagonal (window 0.010, fixed before the run, C6). Of the <<nl>> level reads, <<nin>> lie within "
    "the sidecar's reading error of <<err:.4f>>. The caption says \"Spherical geometry of particles or "
    "grains\".",
    n=len(M.T12_POINTS), d=B["c4_dev_max"], a=B["c5_fresh_0p5"], b=B["c5_fresh_0p2"], c=B["c5_fresh_0p1"],
    nr=B["c6_n_reads"], m=B["c6_maxdev"], nin=B["c6_n_within"], nl=B["c6_n_levels"], err=B["c6_read_err"])


def plot_fig21(data):
    """Fig. 21 reads against the level curves of Table 12 row 2."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    F = data["fig21"]
    for L in sorted(set(F[:, 1]) - {0.0}):
        xo = np.linspace(0.06, 0.98, 30)
        ax.plot([M.level_dX(2, L, x) for x in xo], xo, "-", lw=1, color="C0")
    ax.plot([0, 1], [0, 1], "k-", lw=1.5, label="$\\Delta X_s = \\bar X_{o,inFR}$")
    ax.plot(F[:, 2], F[:, 0], "o", ms=4, mfc="none", color="C3", label="Fig. 21, DIGITISED")
    ax.plot([], [], "-", color="C0", label="Table 12 row 2, levels of Fig. 21")
    ax.set(xlabel="$\\Delta X_s$", ylabel="$\\bar X_{o,inFR}$", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower right")
    plt.show()


plot_fig21(DATA)

# %% [markdown]
# ### R3: the closure inventory, the 0.5 + ΔXs/2 rule and the Fig. 24 reading
#
# **Identity.** For the same law in both reactors, substituting $x' = 1 + \Delta X_s - x$ swaps the two
# inlets ($1 - x' = x - \Delta X_s$ and $x' - \Delta X_s = 1 - x$), so $m_{tot}(1 + \Delta X_s - x;\rho) =
# \rho\, m_{tot}(x; 1/\rho)$. At $\rho = 1$ the total is symmetric about $x = 0.5 + \Delta X_s/2$, where the row 2 search finds
# the minimum at the three tested $\Delta X_s$. A minimizer at $\rho$ reflects to a minimizer at $1/\rho$, so
# $x_{opt}(\rho) + x_{opt}(1/\rho) = 1 + \Delta X_s$. The review's "For any value of ΔXs the minimum solids
# inventory is found at values around X̄o,outAR = 0.5+ΔXs/2" (p. 265) agrees with the row 2 optima tested at
# $\rho = 1$ (C7). C8 measures the penalty for using the rule at unequal reduction and oxidation times.

# %%
pen = [B[f"c8_pen_{d}_rho4.0".replace("0.", "0p")] for d in ("0.2", "0.4", "0.6")]
say("The optimum of the closure (Table 12 row 2 in both reactors) is $0.5 + \\Delta X_s/2$ within 1e-7 at "
    "$\\rho = 1$ and $x_{opt}(\\rho) + x_{opt}(1/\\rho) = 1 + \\Delta X_s$ within 2e-7 (here <<a:.0e>> and "
    "<<b:.0e>>; C7, an IDENTITY, not a test). Away from $\\rho = 1$ the rule costs <<p1:.3f>>, <<p2:.3f>> and "
    "<<p3:.3f>> % more inventory than the optimum at $\\rho$ = 4 and at 1/4 for $\\Delta X_s$ = 0.2, 0.4 and "
    "0.6 (C8; the identity makes the two equal). The largest sampled cost over [1/4, 4] is at an endpoint "
    "for <<ne>> of <<nd>> $\\Delta X_s$. READING of Fig. 24, whose $\\rho$ is not "
    "printed: with row 2 in both reactors, the model Table 11 (p. 260) gives for this carrier in CH$_4$ and in "
    "O$_2$, the closure optimum follows the DIGITISED dashed line, \"minimum "
    "solids inventory at a certain ΔXs value\" (p. 265), best at $\\hat\\rho$ = <<r:.3f>> (rms <<s:.5f>> over "
    "the <<nb>> bins, window 0.002; C9), against rms <<s1:.4f>> at $\\rho = 1$. With the line shifted by its "
    "dash thickness, <<sh>> in $\\bar X_{o,outAR}$, $\\hat\\rho$ is <<rlo:.2f>> to <<rhi:.2f>>, so "
    "$\\hat\\rho$ is a reading with that spread. Scaled to the printed 32 kg/MWth at $\\Delta X_s \\to "
    "0$, the closure at $\\hat\\rho$ crosses the printed levels where the figure does for <<ni>> of <<nc>> "
    "levels, within the rounding corners of the printed 32 widened by <<al>> in $\\Delta X_s$ for the "
    "reading (smallest margin <<mg:.4f>>; C10); without the widening <<no>> of the <<nc>> levels lie outside "
    "the corners (margins in the table below). The row 1 law fits the line better (rms <<sr1:.5f>>) but the same test "
    "accepts <<nr1>> of <<nc>> levels, the worst miss of the corners being <<ms:.4f>>. This is a reading of "
    "a figure: $\\hat\\rho$ is a fit to the Ni40Al-FG figure under the chosen kinetic laws.",
    a=max(B["c7_rule_dev"], 1e-16), b=max(B["c7_sum_dev"], 1e-16), p1=pen[0], p2=pen[1], p3=pen[2],
    ne=B["c8_n_end"], nd=len(M.DXS), r=B["c9_rho"], s=B["c9_rms"], nb=B["c9_n_bins"], s1=B["c9_rms_rho1"],
    ni=B["c10_n_in"], nc=B["c10_n"], mg=B["c10_margin"], sh=B["c9_shift"], rlo=B["c9_rho_lo"],
    rhi=B["c9_rho_hi"], al=B["c10_allow"], no=sum(r[-1] - B["c10_allow"] < 0 for r in B["c10_rows"]), sr1=B["c9_rms_row1"], nr1=B["c10_n_in_row1"], ms=B["c10_miss_row1"])


def plot_fig24(data, rho):
    """Fig. 24 dashed line (DIGITISED) against the closure optimum at rho-hat and at rho = 1."""
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    line = data["fig24_line"]
    ax.plot(line[:, 0], line[:, 1], ".", ms=1.5, color="0.6", label="Fig. 24 dashed line, DIGITISED")
    bins = M.fig24_bins(line, "mean")
    ax.plot(bins[:, 0], bins[:, 1], "s", color="k", ms=5, mfc="none", label="bin means (CHOSEN bins)")
    d = np.linspace(0.2, 0.95, 16)
    for r_, st in ((rho, "-"), (1.0, "--")):
        ax.plot(d, [M.closure_opt(v, r_)[0] for v in d], st, label=f"closure optimum, rho = {r_:.3f}")
    ax.plot(d, 0.5 + d / 2, ":", color="C3", label="0.5 + dX/2 (review, p. 265)")
    ax.set(xlabel="$\\Delta X_s$", ylabel="$\\bar X_{o,outAR}$ at the smallest inventory")
    ax.legend(fontsize=8)
    plt.show()


plot_fig24(DATA, B["c9_rho"])

# %% [markdown]
# ### R4: the loop with the constant-rate law, solved with pymrm (S7 + S11)

# %%
A, Bc = B["exact_A"], B["exact_B"]
say("Two asymmetric loops (CHOSEN): with $(\\mu_F, \\mu_A)$ = <<c1>> the loop runs at $\\Delta X_s$ = "
    "<<d1:.4f>>, and the loop needs <<f1:.4f>> times as much carrier "
    "in the FR and <<a1:.4f>> times as much in the AR as the closure at the same $\\Delta X_s$ and mean "
    "inlets; with <<c2>> those ratios are <<f2:.4f>> and <<a2:.4f>> "
    "at $\\Delta X_s$ = <<d2:.4f>> (pymrm, Richardson on N 1600 and 3200; C11, C13). Every ratio exceeds 1. "
    "In the symmetric loop ($\\mu_F = \\mu_A$) both densities are uniform and $P_0 = P_1 = \\Delta X_s$, so "
    "$\\Phi_{loop} = 1 - \\Delta X_s$ exactly, and the inventory ratio loop/closure is <<r1:.4f>>, <<r2:.4f>> and "
    "<<r3:.4f>> at $\\Delta X_s$ = 0.2, 0.4 and 0.6 (pymrm at N 200, exact here; C14). Over $\\Delta X_s$ "
    "0.05-0.9 a bounded search finds a peak ratio of <<mx:.5f>> at $\\Delta X_s$ = <<am:.4f>>. On 0.2-0.6 "
    "the scan of <<ns>> values has one interior peak and the smaller endpoint ratio is <<mn:.5f>> at "
    "$\\Delta X_s$ = <<ae:.1f>>. At fixed $\\Delta X_s$ (0.2 and 0.4, $\\rho = 1$), the split search "
    "returns the symmetric split to numerical precision (C14), with the inventory gap present in both cases.",
    c1=M.ASYM[0], d1=B["rich_A_dX"], f1=B["rich_A_ratio_FR"], a1=B["rich_A_ratio_AR"], c2=M.ASYM[1],
    d2=B["rich_B_dX"], f2=B["rich_B_ratio_FR"], a2=B["rich_B_ratio_AR"], r1=B["c14_ratio_0p2"],
    r2=B["c14_ratio_0p4"], r3=B["c14_ratio_0p6"], mx=B["c14_max"], am=B["c14_argmax_dX"], mn=B["c14_min"], ae=B["c14_argmin_dX"],
    ns=M.SCAN_N)

# %% [markdown]
# **Jensen bound (C13, a THEOREM, structural).** Hypotheses: the per-visit rule, so a visit's decrement $D$
# does not depend on the inlet state; the same residence-time distribution in the closure and the loop; the
# same $\Delta X_s$. Write $y = x$ in the FR and $y = 1 - x$ in the AR. Per visit $E[y_{in} - y_{out} \mid y_{in}] =
# G(y_{in})$ with $G(y) = \int_0^y P(D > s)\,\mathrm{d}s$, concave and increasing in $y$, and increasing with
# the mean residence time. In the loop $\Delta X_s = E\,G(y_{in}) \le G(\bar y_{in})$, so at the
# corresponding mean inlet the closure reaches the same $\Delta X_s$ with no longer a residence time in
# either reactor under these hypotheses. Thus closure inventory $\le$ loop inventory. Equality needs an
# inlet distribution concentrated where $G$ is linear. Under perfect mixing and the review's rule the loop's
# ratio is therefore at least 1; the size of the excess is what R4 and R5 compute.

# %%
def plot_loop(B):
    """pymrm densities of the first asymmetric loop, and the inventory ratio against Delta X_s."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    s = M.LoopPBE(800, *M.ASYM[0]).solve()
    x = (np.arange(800) + 0.5) / 800
    a1.plot(x, s["g"], label="FR density g")
    a1.plot(x, s["h"], label="AR density h")
    a1.set(xlabel="oxidation degree x", ylabel="density", title=f"(mu_F, mu_A) = {M.ASYM[0]}, N 800",
           yscale="log")
    a1.legend(fontsize=8)
    d = np.linspace(0.05, 0.9, 60)
    a2.plot(d, [M.ratio_sym_closed(v) for v in d], "-", label="constant rate, closed form")
    a2.plot(M.DXS, [B[f"c14_ratio_{v}".replace(".", "p")] for v in M.DXS], "o", label="constant rate, pymrm")
    ks = np.geomspace(B["kappas"]["at_dX0.2"] * 0.6, B["kappas"]["at_dX0.6"] * 1.2, 14)
    sc = [M.transfer_loop(2, 400, k, k) for k in ks]
    a2.plot([r["dX"] for r in sc], [r["ratio"] for r in sc], "-", label="shrinking core, operator N 400")
    mc = [B[f"mc_{t}_{q}"] for t in B["kappas"] for q in ("dX", "ratio")]
    a2.errorbar([v[0] for v in mc[0::2]], [v[0] for v in mc[1::2]], yerr=[6 * v[1] for v in mc[1::2]],
                fmt="s", ms=4, mfc="none", label="shrinking core, Monte Carlo (6 SE)")
    a2.axhline(1.0, color="k", lw=0.8)
    a2.set(xlabel="$\\Delta X_s$", ylabel="loop inventory / closure inventory", title="symmetric loop, rho = 1")
    a2.legend(fontsize=8)
    plt.show()


plot_loop(B)

# %% [markdown]
# ### R5: the loop with the shrinking-core law (Table 12 row 2, transfer operator and Monte Carlo)

# %%
se = max(B[f"mc_{t}_{q}"][1] for t in K for q in ("dX", "ratio"))
r1, r3 = B["op_at_dX0.2_ratio"], B["op_at_dX0.6_ratio"]
say("With the shrinking-core law in both reactors (symmetric, $\\kappa = t_F/\\tau_{red} = t_A/\\tau_{ox}$), "
    "the loop reaches $\\Delta X_s$ = 0.2, 0.4 and 0.6 at $\\kappa$ = <<k1:.5f>>, <<k2:.5f>> and <<k3:.5f>>, "
    "where it needs <<r1:.5f>>, <<r2:.5f>> and <<r3:.5f>> times as much carrier as the closure (transfer "
    "operator, N 1600). A bounded search on $[\\kappa(0.2), \\kappa(0.6)]$ estimates a peak ratio of "
    "<<mx:.5f>> at $\\Delta X_s$ = <<am:.4f>>. A scan of <<ns>> values of $\\kappa$ over that range (N 400) "
    "has one interior peak. The smaller endpoint ratio is <<mn:.5f>> at $\\Delta X_s$ = <<ed:.1f>>, against "
    "<<mo:.5f>> at $\\Delta X_s$ = <<eo:.1f>>. At "
    "$\\Delta X_s$ = 0.4 the total inventory over the split $\\kappa_A/\\kappa_F$ is smallest at 1 among the "
    "CHOSEN <<nq>> splits (total <<t1:.4f>> in units of $\\dot m_O\\tau_{red}/R_{OC}$, next larger by "
    "<<sm:.2%>>). The Monte Carlo route (seed <<seed>>, <<np>> particles, largest standard error for "
    "$\\Delta X_s$ and the ratio <<se:.1e>>) and the operator both agree with the independent reference "
    "windows. The check table's Monte Carlo rows accept <<n1>> of <<nn>> operator values and <<n2>> of <<nn>> "
    "Monte Carlo values, at a tolerance of 6 reference standard errors (C15).",
    k1=K["at_dX0.2"], k2=K["at_dX0.4"], k3=K["at_dX0.6"], r1=B["op_at_dX0.2_ratio"], r2=B["op_at_dX0.4_ratio"],
    r3=B["op_at_dX0.6_ratio"], mx=B["op_at_argmax_ratio"], am=B["op_at_argmax_dX"], mn=min(r1, r3), mo=max(r1, r3), ns=B["c15_scan_n"],
    ed=M.DXS[0] if r1 < r3 else M.DXS[-1], eo=M.DXS[-1] if r1 < r3 else M.DXS[0],
    nq=len(M.SPLIT_Q), t1=B["c15_split_q1"], sm=B["c15_split_margin"], seed=M.C0.mc[4], np=M.C0.mc[0],
    se=se, n1=B["c15_n_in"], n2=B["c15_mc_n_in"], nn=B["c15_n_rows"])

# %% [markdown]
# ### Readings of the ambiguous steps, side by side
#
# The table lists the evidence for each reading. The validation break table includes the continuation rule
# and Fig. 24 row 1 comparisons.
#
# | step | readings | score | verdict |
# |---|---|---|---|
# | how a partly converted particle reacts (Eq. 66) | per-visit rule (p. 262) against continuation on its own curve | C4, C6 under each rule (break table, row "continuation") | per-visit, decided by the source's own Table 12 and Fig. 21 |
# | "≈ 0.4 %" (p. 223) | CH$_4$, H$_2$ or CO threshold | C3 | H$_2$ or CO; not an error, no fuel is named |
# | Eq. 8 | $\dot m_O$ molar (the text) or mass (Nomenclature) | dimension | molar, or $M_O$ dropped |
# | "56" g/s (p. 223) | Table 2 or the rounded 3.53 mol/s | C2 | compatible with a rounding chain |
# | Fig. 24 law and $\rho$ | row 2 or row 1, $\hat\rho$ fitted, or $\rho = 1$ | C9, C10 (break table, rows "Fig. 24 ...") | row 2 (also the model of Table 11 for this carrier) at $\hat\rho$; $\hat\rho$ is a reading of a figure |

# %%
READINGS = {"continuation": replace(M.C0, rule="continuation"), "row 1": replace(M.C0, fig24_law=1)}
RB = {k: M.run(c, DATA, only=("t12", "fig21") if k == "continuation" else ("fig24",))[0]
      for k, c in READINGS.items()}
print("continuation reading: Table 12 over Eq. 66 minus 1 from "
      f"{RB['continuation']['c4_dev_lo']:+.3f} to {RB['continuation']['c4_dev_hi']:+.3f} at the "
      f"{RB['continuation']['c4_n_moved']} points of rows 2 and 3 with a partly converted inlet; Fig. 21: "
      f"{RB['continuation']['c6_n_unreach']} of {B['c6_n_levels']} level reads unreachable, the rest within "
      f"{RB['continuation']['c6_maxdev']:.3f}")
print(f"per-visit rule: {B['c4_dev_max']:.1e} (C4), Fig. 21 within {B['c6_maxdev']:.4f}")
print(f"Fig. 24, row 2 law: rho-hat {B['c9_rho']:.4f}, rms {B['c9_rms']:.5f}, crossings in window "
      f"{B['c10_n_in']} of {B['c10_n']}; row 1 law: rho-hat {RB['row 1']['c9_rho']:.4f}, rms "
      f"{RB['row 1']['c9_rms']:.5f}, crossings in window {RB['row 1']['c10_n_in']} of {RB['row 1']['c10_n']}")
print("Fig. 24 crossings (row 2 at rho-hat): level, read dX, predicted at 32, 32.5, 31.5, margin to the "
      "widened corners, margin to the corners")
for L, dXd, p0, plo, phi, m in B["c10_rows"]:
    print(f"  {L:5.0f} {dXd:.5f} {p0:.5f} {plo:.5f} {phi:.5f} {m:+.4f} {m - B['c10_allow']:+.5f}")

# %% [markdown]
# ## Validation
#
# - The independent check table (numpy and scipy, not this page's code) agrees row by row before any claim
#   (the cell under PyMRM implementation).
# - IDENTITIES, labelled so: the optimum $0.5 + \Delta X_s/2$ at $\rho = 1$ and its mirror at $1/\rho$ (C7),
#   the conservation of the scheme, the AR normalisation that the solve does not impose (C12), the symmetric
#   loop where upwind is exact (C11, C14 route gap).
# - The pymrm loop against the exact solution: observed orders of the first-order scheme on three grids and
#   Richardson extrapolation against the exact values (C11), windows fixed before the run (see the claims).
# - The transfer operator against independent Monte Carlo reference windows (C15), and its $\Delta X_s$ against
#   the closed form at $\kappa=0.25$ in the symmetric constant-rate loop, with agreement to roundoff.
# - The Jensen bound (C13) is a THEOREM under the hypotheses stated with it; no defect inside them can move it,
#   so it is structural. C11's rows move the ratios themselves.
# - The break table below: a named defect injected through the configuration moves each non-structural
#   claim. Rows marked "pymrm only", "operator only" or "Monte Carlo only" apply the defect to one route.

# %%
SPEC = [  # (claim name, result key, kind, options)
    ("t2_n_rows", "t2_n_rows", "exact", dict(structural=True, note="rows of Table 2 in the file")),
    ("c2_n_flows", "c2_n_flows", "exact", dict(structural=True, note="printed flows on p. 223")),
    ("c2_n_ok", "c2_n_ok", "exact", dict(margin="c2_margin", min_margin=1e-3,
                                         note="printed flows consistent with Table 2 (margin in half units)")),
    ("c2_chain", "c2_chain", "value", dict(rtol=1e-12)),
    ("c2_chain_margin", "c2_chain_margin", "bound", dict(min=0.0, basis="theory",
                                                         note="3.53 x M_O inside the half unit of 56")),
    ("c2_mO_CO_lo", "c2_mO_CO_lo", "value", dict(rtol=1e-9)),
    ("c2_mO_CO_hi", "c2_mO_CO_hi", "value", dict(rtol=1e-9)),
    ("c3_n_fuels", "c3_n_fuels", "exact", dict(structural=True, note="fuels")),
    ("c3_n_round", "c3_n_round", "exact", dict(margin="c3_margin", min_margin=1e-4,
                                               note="fuels whose R_OC,min rounds to 0.4 % (margin in %)")),
    ("c3_n_pairs", "c3_n_pairs", "exact", dict(structural=True, note="fuel x (NiO, CuO)")),
    ("c3_n_wt", "c3_n_wt", "exact", dict(margin="c3_wt_margin", min_margin=1e-3,
                                         note="pairs whose smallest content is at most 2 wt% (margin in wt%)")),
    ("c4_dev_max", "c4_dev_max", "bound", dict(max=1e-10, basis="theory",
                                               note="Table 12 root over Eq. 66 quadrature minus 1, 9 points")),
    ("c5_max_over_delta", "c5_max_over_delta", "bound", dict(max=1.0, basis="theory",
                                                             note="Phi/delta of row 2 on the 21-point scans")),
    ("c5_n_up", "c5_n_up", "exact", dict(structural=True, note="steps of the 21-point scans on which Phi of row 2 "
                                         "increases with the inlet oxidation degree; a property of row 2 that no "
                                         "input of the page can reverse")),
    ("c6_maxdev", "c6_maxdev", "bound", dict(max=0.010, basis="chosen", note="window fixed before the run, Fig. 21 reads")),
    ("c6_diagdev", "c6_diagdev", "bound", dict(max=0.002, basis="chosen", structural=True,
                                               note="diagonal reads: a check of the digitisation, no model")),
    ("c6_n_reads", "c6_n_reads", "exact", dict(structural=True, note="reads in the Fig. 21 file")),
    ("c6_n_levels", "c6_n_levels", "exact", dict(structural=True, note="level reads in the Fig. 21 file")),
    ("c6_n_unreach", "c6_n_unreach", "exact", dict(note="level reads no Delta X_s reaches (of the level reads)")),
    ("c7_rule_dev", "c7_rule_dev", "bound", dict(max=1e-7, basis="identity", note="x_opt(rho 1) - 0.5 - dX/2")),
    ("c7_sum_dev", "c7_sum_dev", "bound", dict(max=2e-7, basis="identity", note="x_opt(1/4) + x_opt(4) - 1 - dX")),
    ("c8_n_end", "c8_n_end", "exact", dict(structural=True, note="Delta X_s whose largest rule penalty on the "
                                           "21-point rho scan is at an end of [1/4, 4]; no input moves it")),
    ("c9_rho", "c9_rho", "value", dict(rtol=1e-4)),
    ("c9_rms", "c9_rms", "bound", dict(max=0.002, basis="chosen", note="window fixed before the run, 8 bins")),
    ("c9_rms_rho1", "c9_rms_rho1", "value", dict(rtol=1e-6)),
    ("c9_n_bins", "c9_n_bins", "exact", dict(structural=True, note="CHOSEN bins")),
    ("c10_n", "c10_n", "exact", dict(structural=True, note="level crossings read")),
    ("c10_n_in", "c10_n_in", "exact", dict(margin="c10_margin", min_margin=1e-4,
                                           note="crossings inside the 32 +- 0.5 corners widened by c10_allow")),
    ("c10_allow", "c10_allow", "value", dict(rtol=1e-9, note="CHOSEN widening of the corners, Delta X_s")),
    ("c9_rho_lo", "c9_rho_lo", "value", dict(rtol=1e-4, note="line read one dash thickness higher")),
    ("c9_rho_hi", "c9_rho_hi", "value", dict(rtol=1e-4, note="line read one dash thickness lower")),
    ("c9_shift", "c9_shift", "value", dict(rtol=1e-9, note="dash thickness of the dashed line, X_o,outAR")),
    ("c9_rms_row1", "c9_rms_row1", "value", dict(rtol=1e-6, note="row 1 law in both reactors")),
    ("c10_n_in_row1", "c10_n_in_row1", "exact", dict(margin="c10_margin_row1", min_margin=1e-4,
                                                     note="crossings inside the widened corners, row 1 law")),
    ("c10_miss_row1", "c10_miss_row1", "value", dict(rtol=1e-6, note="largest miss of the corners, row 1 law")),
    ("c6_n_within", "c6_n_within", "exact", dict(margin="c6_within_margin", min_margin=1e-4,
                                                 note="level reads within the sidecar reading error")),
    ("c6_read_err", "c6_read_err", "value", dict(rtol=1e-9, note="sidecar reading error of a level read")),
    ("c11_sym_gap", "c11_sym_gap", "bound", dict(max=1e-12, basis="identity",
                                                 note="symmetric loop, pymrm against the closed form, N 50-3200")),
    ("c12_cons", "c12_cons", "bound", dict(max=1e-12, basis="identity",
                                           note="AR normalisation, not imposed, every pymrm solve")),
    ("c13_jensen_margin", "c13_jensen_margin", "bound", dict(min=0.0, basis="theory", structural=True,
                                                             note="Jensen: smallest ratio minus 1, exact route")),
    ("c14_route_gap", "c14_route_gap", "bound", dict(max=1e-10, basis="identity",
                                                     note="pymrm and matrix exponential against the closed form")),
    ("c14_max", "c14_max", "value", dict(rtol=1e-9)),
    ("c14_argmax_dX", "c14_argmax_dX", "value", dict(rtol=2e-6)),
    ("c14_min", "c14_min", "value", dict(rtol=1e-7)),
    ("c14_split_dev", "c14_split_dev", "bound", dict(max=1e-5, basis="chosen",
                                                     note="loop's best split over the symmetric one minus 1")),
    ("c15_ladder_gap", "c15_ladder_gap", "bound", dict(max=3e-5, basis="chosen", note="operator N 800 vs 1600")),
    ("c15_n_rows", "c15_n_rows", "exact", dict(structural=True, note="Monte Carlo rows of the check table")),
    ("c15_n_in", "c15_n_in", "exact", dict(margin="c15_margin", min_margin=0.05,
                                           note="operator values inside the MC rows' rtol (margin / rtol)")),
    ("c15_mc_n_in", "c15_mc_n_in", "exact", dict(margin="c15_mc_margin", min_margin=0.05,
                                                 note="page's MC values inside the MC rows' rtol")),
    ("c15_companion", "c15_companion", "bound", dict(max=1e-12, basis="identity",
                                                     note="operator on the symmetric constant-rate loop")),
    ("c15_split_q", "c15_split_q", "exact", dict(margin="c15_split_margin", min_margin=1e-3,
                                                 note="split with the smallest total at Delta X_s 0.4")),
    ("c15_split_q1", "c15_split_q1", "value", dict(rtol=1e-6)),
    ("m6_n", "m6_n", "exact", dict(structural=True, note="Fig. 4 couples checked")),
    ("m6_n_high", "m6_n_high", "exact", dict(margin="m6_margin", min_margin=0.05,
                                             note="Fig. 4 R_O one unit high (margin in half units)")),
    ("m6_n_round", "m6_n_round", "exact", dict(margin="m6_margin", min_margin=0.05,
                                               note="Fig. 4 R_O that round to the printed value (margin in half units)")),
    ("m5_roc", "m5_roc", "value", dict(rtol=1e-9)),
    ("m5_roc_NiO", "m5_roc_NiO", "value", dict(rtol=1e-9)),
    ("h_cr_min_pct", "h_cr_min_pct", "value", dict(rtol=1e-7)),
    ("h_cr_max_pct", "h_cr_max_pct", "value", dict(rtol=1e-8)),
    ("h_scm_min_pct", "h_scm_min_pct", "value", dict(rtol=1e-5)),
    ("h_scm_max_pct", "h_scm_max_pct", "value", dict(rtol=1e-5)),
]
for q in ("dist", "rule", "tot"):
    SPEC += [(f"cq_{q}_pct_{t}", f"cq_{q}_pct_{t}", "value", dict(rtol=1e-6)) for t in ("0p2", "0p4", "0p6")]
SPEC += [("cq_mc_gap", "cq_mc_gap", "bound", dict(max=6e-4, basis="chosen", note="Delta X_s of the Monte Carlo at the "
                                                    "quadrature's kappa over the quadrature's, 0.6 loop (about three times the spread over 12 seeds)")),
         ("cq_const_gap", "cq_const_gap", "bound", dict(max=1e-9, basis="identity", note="quadrature with constant "
                                                         "rates against the exact loop, relative"))]
for f in M.FUELS:
    SPEC += [(f"c1_width_{f}", f"c1_width_{f}", "bound", dict(min=0.0, basis="theory",
                                                              note="Hess window over the 19 rows not empty")),
             (f"c1_lo_{f}", f"c1_lo_{f}", "value", dict(rtol=1e-9)), (f"c1_hi_{f}", f"c1_hi_{f}", "value",
                                                                       dict(rtol=1e-9)),
             (f"n_{f}", f"n_{f}", "value", dict(rtol=1e-9)), (f"mO_{f}", f"mO_{f}", "value", dict(rtol=1e-9)),
             (f"roc_{f}", f"roc_{f}", "value", dict(rtol=1e-9))]
    SPEC += [(f"wt_{o}_{f}", f"wt_{o}_{f}", "value", dict(rtol=1e-9)) for o in ("NiO", "CuO")]
SPEC += [(f"wt_{o}_CH4", f"wt_{o}_CH4", "value", dict(rtol=1e-9)) for o in ("Mn3O4", "Fe2O3")]
SPEC += [(f"wt04_{o}", f"wt04_{o}", "value", dict(rtol=1e-9)) for o in M.OXIDES]
SPEC += [(f"ro_{n}", f"ro_{n}", "value", dict(rtol=1e-9)) for n in M.RO_PRINTED.values()]
SPEC += [(f"c5_fresh_{t}", f"c5_fresh_{t}", "value", dict(rtol=1e-9)) for t in ("0p5", "0p2", "0p1")]
SPEC += [(f"c8_pen_{t}", f"c8_pen_{t}_rho4.0", "value", dict(rtol=1e-5)) for t in ("0p2", "0p4", "0p6")]
for c in "AB":
    for q in ("dX", "xinF", "P0", "ratio_FR"):
        SPEC += [(f"c11_order_{c}_{q}", f"c11_order_{c}_{q}", "bound",
                  dict(min=0.95, max=1.05, basis="theory", note="first-order upwind, N 800/1600/3200")),
                 (f"c11_rich_{c}_{q}", f"c11_rich_{c}_{q}", "bound",
                  dict(max=1e-5, basis="chosen", note="Richardson(1600, 3200) against the exact loop, relative"))]
    SPEC += [(f"rich_{c}_{q}", f"rich_{c}_{q}", "value", dict(rtol=1e-6)) for q in ("dX", "ratio_FR", "ratio_AR")]
SPEC += [(f"c14_ratio_{t}", f"c14_ratio_{t}", "value", dict(rtol=1e-9)) for t in ("0p2", "0p4", "0p6")]
SPEC += [(f"op_{t}_{q}", f"op_{t}_{q}", "value", dict(rtol=1e-6))
         for t in ("at_dX0.2", "at_dX0.4", "at_dX0.6", "at_argmax") for q in ("ratio", "dX")]



def register(name, key, kind, opt):
    """Register one claim from the baseline results."""
    opt = dict(opt)
    if kind == "value":
        claims.value(name, float(B[key]), **opt)
    elif kind == "bound":
        claims.bound(name, float(B[key]), **opt)
    else:
        if isinstance(opt.get("margin"), str):
            opt["margin"] = float(B[opt["margin"]])
        x = B[key]
        claims.exact(name, int(x) if float(x).is_integer() else float(x), **opt)


for spec in SPEC:
    register(*spec)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("d(CH4) = 1.5 in reaction (3)", replace(M.C0, d_override=(("CH4", 1.5),)), ("circ",)),
    ("d doubled for every fuel (O2 column read per mol O)", replace(M.C0, d_factor=2.0), ("circ",)),
    ("M_O = 32 g/mol (O2 for O)", replace(M.C0, M_O=32.0), ("circ",)),
    ("2 d M_O read as d M_O in Eq. 4", replace(M.C0, o_factor=1.0), ("circ",)),
    ("Fig. 4 R_O one unit high in the last digit", replace(M.C0, R_O_shift=1.0), ("circ",)),
    ("continuation rule in Eq. 66 and the Fig. 21 levels", READINGS["continuation"], ("t12", "fig21")),
    ("delta = 1 for Table 12 row 2", replace(M.C0, delta2=1.0), ("t12",)),
    ("closure with row 2 in the FR, row 1 in the AR", replace(M.C0, laws=(2, 1)), ("closure",)),
    ("Fig. 24 bins at their left edges", replace(M.C0, fig24_bin="left"), ("fig24",)),
    ("Fig. 24 corners not widened (0 instead of 0.004)", replace(M.C0, fig24_allow=0.0), ("fig24",)),
    ("Fig. 24 corners widened by 0.09", replace(M.C0, fig24_allow=0.09), ("fig24",)),
    ("Fig. 24 line shifted by 0.02 for the rho-hat range", replace(M.C0, fig24_shift=0.02), ("fig24",)),
    ("Fig. 21 reading error 0.0005 (the diagonal's)", replace(M.C0, fig21_err=0.0005), ("fig21",)),
    ("Fig. 24 read with row 1 in both reactors", READINGS["row 1"], ("fig24",)),
    ("pymrm only: AR atom fed into the middle FR cell", replace(M.C0, pbe_defect="atom_mid"), ("fv", "sym")),
    ("pymrm only: FR velocity mu_F (1 + N^-1/2)", replace(M.C0, pbe_defect="velocity"), ("fv", "sym")),
    ("pymrm only: P0 from an extrapolated face value", replace(M.C0, pbe_defect="a0_extrap"), ("fv", "sym")),
    ("rho = 2 in both split searches", replace(M.C0, split_rho=2.0), ("split", "op_split")),
    ("operator only: kappa_A = 1.05 kappa", replace(M.C0, op_kA_factor=1.05), ("op",)),
    ("operator only: cell-centre decrement weights", replace(M.C0, op_weights="midpoint"), ("op",)),
    ("Monte Carlo only: kappa_A = 1.05 kappa", replace(M.C0, mc_kA_factor=1.05), ("mc",)),
    ("continuing core, quadrature only: kappa_A = 1.05 kappa", replace(M.C0, cq_kA_factor=1.05), ("cont",)),
    ("continuing core closure under the per-visit rule", replace(M.C0, cq_rule="per_visit"), ("cont",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Rb = M.run(cfg, DATA, only)[0]
    for name, key, kind, opt in SPEC:
        if opt.get("structural") or key not in Rb or not np.isfinite(float(Rb[key])):
            continue
        BREAK.append((row, name, float(Rb[key]), claims.breaks(row, name, float(Rb[key]))))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, x_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, x_, c_))
print(f"{'injected defect':<55} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for m_, x_, c_ in by_row.get(r_, []) if c_]
    ex = "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:2])
    print(f"{r_[:55]:<55} {len(hit):6d}  {ex}")
_caught = {m_ for r_, m_, x_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural (no row can move them): the counts of inputs (rows, flows, fuels, pairs, reads, bins, "
      "crossings, couples, Monte Carlo rows), the Fig. 21 diagonal reads (a check of the digitisation), the "
      "monotonicity of Table 12 row 2, the end position of the largest rule penalty, and the Jensen bound "
      "(a theorem under its hypotheses)")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items())
      + ")")

# %% [markdown]
# **What the page does not claim.** That the review's inventories are wrong: under the stated Jensen hypotheses
# the mean-inlet closure gives a lower bound on the loop inventory, and the review calls its estimate a minimum
# because it omits bubble-emulsion gas transfer resistance (p. 264). That it reproduces the absolute
# inventories of Figs. 23 or 24: the review gives no $\tau_{red}$ or $\tau_{ox}$ for those carriers. That $\hat\rho$ is the kinetics of Ni40Al-FG: it is a reading of a figure.
# Anything about the factor for bubble-emulsion transfer, CFD, gas conversion or the work of any one author
# the review cites. That the population balance is new: the review cites it ([339, 340]). That the per-visit
# rule holds for a shrinking core beyond the newly formed shell: it is the review's assumption. That "Eq. (70)" was surely Eq. 67. That the loop numbers hold
# without perfect mixing, the same law in both reactors and $\tau_{ox} = \tau_{red}$. That "2 wt%" is wrong:
# no fuel is named.

# %% [markdown]
# ## What pymrm adds
#
# The coupled population balance of the two reactors: upwind convection in the oxidation degree
# (`construct_convflux_upwind`, `construct_div`), the boundary atoms as external unknowns through `shapes_d`
# and the outflow faces as `{"outflow": True}`, so the whole loop is one sparse linear solve whose atoms come
# from the operator's own face fluxes. For the constant-rate law an exact solution also exists (linear, with
# constant coefficients), which the page uses as the check. An exact solution by quadrature exists for every rate
# that depends on $x$ only and completes the conversion in a finite time (the constant rate and the shrinking core do;
# a first-order rate, zero in proportion to $x$, does not): the flux $u = \mu_F r_F g = \mu_A r_A h$ obeys $\mathrm{d}u/\mathrm{d}x = u\,[1/(\mu_F r_F) -
# 1/(\mu_A r_A)]$, with $P_0 = u(0)$, $P_1 = u(1)$ and $\int g + P_0 = 1$ (`model.loop_quadrature`). For this loop the
# pymrm solve is a second route, not the only one. Under the per-visit rule the shrinking-core loop uses a transfer operator in $x$, so
# R5 runs outside pymrm (transfer operator and Monte Carlo). The population balance itself is not new: the
# review cites it as approach (2) ([339, 340]). The circulation arithmetic (R1) and the Table 12 checks (R2,
# R3) use no pymrm.

# %% [markdown]
# ## Reuse
#
# - `model.LoopPBE(n, mu_F, mu_A).solve()`: the loop of two perfectly mixed reactors with growth that does
#   not depend on $x$; its `dX_F` and ratios are for that constant rate. For a rate that depends on the oxidation
#   degree take `model.loop_quadrature(rate_F, rate_A, mu_F, mu_A)`, exact for rates of $x$ only that complete the
#   conversion in a finite time (checked here against the exact constant-rate loop and, for a shrinking core, against a
#   Monte Carlo); for a first-order rate ($r = x$) it raises `ValueError`, because full conversion then takes an infinite
#   time.
# - `model.transfer_loop(r, n, kappa_F, kappa_A)`: the loop under the per-visit rule for Table 12 rows 1 and 2,
#   unequal residence times included; `model.mc_loop(r, kappa, ...)`: the same by Monte Carlo (`kappa_A_factor` for
#   unequal times). Use their `dX` and mean inlets; the `ratio` they return is for the FR alone and compares with the
#   closure of the same row `r`. For both reactors take `model.inventory_ratios(kappa_F, kappa_A, xinF, xinF - dX, dX,
#   law=r)`.
# - `model.closure_phi(r, X, dX)` and `model.closure_opt(dX, rho)`: Table 12 and the review's inventory.
# - Related: `B3.1` (the shrinking-core law of Table 12 row 2), `B3.2` (the grain model of the carriers of
#   Table 11), `J2.1` (a population balance with growth as upwind convection), `A2.8` (what a mean cannot tell
#   about a distribution), `I1.9` (sorption-enhanced reforming, another cyclic gas-solid process).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
