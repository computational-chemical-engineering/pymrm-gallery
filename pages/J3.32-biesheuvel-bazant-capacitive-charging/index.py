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
# title: "Biesheuvel and Bazant (2010): when a charging porous electrode runs short of salt"
# description: "Capacitive charging of a porous electrode whose double layers take salt out of the pores, against two transmission lines in which the salt stays constant, with and without conduction along the pore walls."
# categories: [sec:J, struct:S4, struct:S10, tier:T1, data:tier6]
# date: 2026-12-23
# ---
#
# # Biesheuvel and Bazant (2010): when a charging porous electrode runs short of salt
#
# **Catalog ID:** `J3.32` · **Structures:** `S4`, `S10` · **Tier:** T1
#
# **While it charges, a porous electrode takes salt out of its own pores, but it is often modelled as if the salt
# stayed at its initial concentration. Against the model of Biesheuvel and Bazant (2010), which follows the salt, a
# constant-salt model whose capacity grows with voltage overestimates the charge at any moment by about 12 %
# <!-- claim: a_rule_all --> at most in the cases run here (the final charge is the same), as long as the charged
# pore walls hold in the end less than a third as much salt as the pores did at the start. In their example with
# `10 mM` salt that means less than about 0.08 <!-- claim: rule_v --> V between the electrode and the solution. At
# the `0.26 V` of that example this constant-salt model gives twice the charge after one diffusion time, the time
# salt needs to diffuse through the electrode, and the classical one with a fixed capacity gives half of it. These
# are results of a model without ion crowding and without conduction along the pore walls, which both matter at
# `0.26 V`, and not predictions for a real electrode.**
#
# The `0.26 V` of the paper lies outside the assumptions of its model: the wall conductance that is left out
# grows to 18 <!-- claim: m_wall_ratio --> times that of the pore solution, and where the salt is lowest the
# Debye length is 0.58 <!-- claim: m_debye --> of the pore thickness. The rule can also end outside them: for
# `100 mM` salt in the same `25 nm` pores it allows 121 <!-- claim: rule_mv100 --> mV, where the formula puts
# 11 <!-- claim: rule_wall_molar100 --> M of counter-ions at the wall. The rule is for the capacity that grows
# with voltage; the classical line with a fixed capacity gives half of the charge at `0.26 V` after one
# diffusion time and misses `10 %` of the final charge from 41 <!-- claim: e18_10pct_mv --> mV on. With
# conduction along the pore walls in the model the largest error in the cases run is
# 11.6 % <!-- claim: b_rule_all -->, and at `0.26 V` after one diffusion time constant salt is
# 66 % <!-- claim: d_e20_wall --> too high and the classical line -60 % <!-- claim: d_e18_wall --> off. The
# group behind the rule is the Dukhin number, printed by Bazant, Thornton and Ajdari (2004, arXiv version).
#
# Four terms, in words. The **double layer** is the thin film of ions that gathers at a charged pore wall and
# balances the charge of the solid. It attracts more ions of one sign than it repels of the other, so it also
# takes up salt. How much salt the double layers **want** is the amount they hold at the end of charging, when
# the pores are back at the initial concentration; the rule compares it with the salt that the pores contain. A
# **transmission line** is the electrical picture of the pore: a row of resistors (the solution) with a
# capacitor (the double layer) at every step. **One diffusion time** is the time salt needs to diffuse through
# the electrode, its thickness squared over the diffusion coefficient in the pores. The paper gives no value for
# that coefficient, so all times on this page are in these units and not in seconds.
#
# The equations and figures are read from the repository copy of the paper (the authors' manuscript); page
# numbers are those of that copy. The two lines and the comparison in words are the paper's. The numbers behind
# the rule are computed by this page, and so are the runs with conduction along the pore walls, whose terms are
# those of Shocron and Suss (2017).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.32-biesheuvel-bazant-capacitive-charging"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, newton, compute_boundary_values and the checks.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
V_T = 25.693          # mV, k_B T/e at 25 C (CHOSEN; the paper says "room temperature", p. 8)
THIRD = 1 / 3


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift: ``<<name:fmt>>``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Porous carbon electrodes store charge in the double layers on their inner surface. The same process serves
# two purposes: energy storage (supercapacitors) and the removal of salt from water (capacitive deionisation).
# For low voltage the paper derives a linear diffusion equation for the potential, a transmission line "in
# series with the SDL 'resistor'" (p. 10; SDL is the stagnant diffusion layer in front of the electrode). A second
# line, Eq. 20, lets the capacity grow with voltage and still keeps the salt constant. In words the paper says when
# that fails: Eq. 20 "breaks down when the double layers adsorb a significant amount of neutral salt compared
# to that contained in the nearby bulk quasi-neutral solution" (p. 12). This page puts a number on "significant"
# for the charge of the electrode, by solving both.
#
# The sources also speak of voltages. For flat electrodes and particles the paper puts the transition "around
# 10 kT/e" (p. 5), and for the porous electrode it expects depletion before the voltage "much exceeds the thermal
# voltage" (p. 11). Bazant, Thornton and Ajdari bound the weakly nonlinear regime of a flat cell at
# an applied voltage of about $(1+\delta)\ln(L/\lambda_D)$ thermal voltages (Eq. 132, $\delta$ the Stern-layer thickness
# over the Debye length), and say that the applied voltage can be twice as large before the steady-state bulk
# concentration is significantly affected.

# %% [markdown]
# ## The published model
#
# Scales (pp. 6 to 9): $x$ over the electrode thickness $L_e$, $t$ over $L_e^2/D_e$, $c$ over the initial
# concentration, potential $\phi$ over $k_BT/e$; fluxes per open pore area. The electrode is held at $\phi_1<0$
# from $t=0$, and $D=\phi-\phi_1\ge 0$ is the voltage over the diffuse part of the double layer.
#
# **Double layer (Eqs. A12, A13).** Charge and salt per wall area, in the scaling of the Appendix; the sign is
# that of the counter-ions, positive here:
#
# $$q = 2\sqrt c\,\sinh(D/2),\qquad w = 4\sqrt c\,\sinh^2(D/4).$$
#
# **Electrode, $0<x<1$ (Eq. 14).** One number remains, $\epsilon=\lambda_D/h_p$: Debye length over pore
# thickness, with $h_p$ the pore volume over the pore area (Eq. 15):
#
# $$\epsilon\,\frac{\partial q}{\partial t} = \frac{\partial}{\partial x}\Big(c\,\frac{\partial\phi}{\partial x}\Big),
# \qquad \frac{\partial}{\partial t}(c+\epsilon w) = \frac{\partial^2 c}{\partial x^2}.$$
#
# **Diffusion layer, $-L<x<0$ (Eqs. 12, 13).** $\partial_t c = d\,\partial_x^2 c$ and a uniform current
# $-d\,c\,\partial_x\phi$. At $x=-L$: $c=1$, $\phi=0$. At $x=0$: $c$ and $\phi$ continuous, and the salt flux and
# current in the layer are $p$ times those in the pores (p. 9). At $x=1$ both fluxes are zero.
#
# **The two lines with constant salt.** Eq. 20 is the charge balance alone with $c=1$: capacity
# $\cosh(D/2)$, which grows with voltage. Eq. 18 is its low-voltage form with a fixed capacity, a Fourier series
# with $\lambda_n\tan\lambda_n = \mathrm{Bi}$, $\mathrm{Bi}=d/(pL)$ (Eq. 17).
#
# | Symbol | Meaning | In the code |
# |---|---|---|
# | $\epsilon$, $\phi_1$, $p$, $d$, $L$ | Eq. 15, voltage, porosity, $d_{sdl}$, layer thickness ratio | `Case(eps, phi1, p, d, L)` |
# | $\delta$ | Stern-layer thickness over Debye length (Eq. 6) | `Case.delta` |
# | $q$, $w$ | double-layer charge and salt | `charge`, `salt` |
# | Eqs. 12 to 14 | the full model | `Electrode` |
# | Eq. 20, Eq. 18 | the lines with variable and with fixed capacity | `ConstantSaltLine`, `linear_line` |
#
# **The group in the rule.** The salt that the charged double layers want over the salt in the pores is
#
# $$\alpha_s = \epsilon\,w(c{=}1) = 4\,\epsilon\,\sinh^2(D/4),$$
#
# with $D$ the final voltage over the diffuse layer. The group is not new. Bazant, Thornton and Ajdari (2004, read in the arXiv
# version cond-mat/0401118) print it as Eq. 127, $\alpha_s=(4\lambda_D/L)\sinh^2(ze\zeta_0/4kT)\ll1$, and note that it is
# the Dukhin number of their Eq. 8 without electro-osmosis: the conductivity of the double layers over that of
# the solution. Their $L$ is half the gap between two flat electrodes, the solution volume per electrode area;
# $h_p$ is the same quantity for a pore. The
# criterion that Biesheuvel and Bazant print, Eq. 21, is the companion for the short depletion at the wall of
# one flat electrode (Eq. 131 there), which the paper asks to hold "at the scale of a single pore" (p. 12). Eq. 14 averages over the
# pore, so the runs here cannot test a condition at pore scale.
#
# ### Conduction along the pore walls (not in the paper)
#
# The paper neglects transport of ions inside the double layers along the wall, and says so (pp. 5, 13, 18).
# When Eq. 21 is violated, "*surface conductivity* becomes comparable to the bulk conductivity" (p. 13).
# The page adds it. The resulting terms are those of Shocron and Suss (2017, J. Phys.: Condens. Matter 29,
# 084003, Eqs. 13 and 14, p. 3), who extended this model in the same way; they write that, to their knowledge,
# only Mirzadeh, Gibou and Squires (2014) had treated this transport in porous electrodes before. The same terms
# follow from:
#
# 1. Per pore volume the pores hold $n_\pm = c+\epsilon(w\pm q)$ cations and anions, the solution plus the
#    excess in the diffuse layers.
# 2. A thin layer in equilibrium has the same electrochemical potential $\mu_\pm=\ln c\pm\phi$ as the solution next to it.
# 3. With the same diffusivity everywhere, each flux is $j_\pm=-\tfrac12 n_\pm\,\partial_x\mu_\pm$; without excess
#    this is Eq. 1.
# 4. The sum is the salt flux: $\;-\big[(c+\epsilon w)\,\partial_x\ln c+\epsilon q\,\partial_x\phi\big]$.
# 5. The difference is the current: $\;-\big[(c+\epsilon w)\,\partial_x\phi+\epsilon q\,\partial_x\ln c\big]$.
#
# Storage does not change. Assumptions: layers thin and in equilibrium across the wall, equal and unchanged
# ion mobility, walls continuous along the pore, no flow. Real pores have walls in all directions, which the paper
# says may weaken the effect (pp. 5, 6), so the two models without and with these terms are two cases, not bounds. The
# co-ion content $c+\epsilon(w-q)$ turns negative for $c<4\epsilon^2$ at a strongly charged wall; a run with wall
# conduction stops there.
#
# In the closed cell of Shocron and Suss (their Fig. 3d) this wall transport slows the charging. What wall
# conduction does on this page therefore holds for a diffusion layer that ends in a solution of constant
# concentration and for walls that conduct without interruption: in their two-dimensional pore with micropores in
# the wall (Fig. 4a, p. 6), conduction along the wall between the micropores alone slows the charging, also with a
# diffusion layer in front.

# %% [markdown]
# ## Parameters and assumptions
#
# The paper computes one case (p. 13); the first table is printed there, the roots on p. 10. Assumptions of the paper:
# dilute solution without ion crowding (p. 3), equal ion diffusivities, thin double layers, concentration and
# potential that vary little over one pore (p. 6), no Faradaic reaction.

# %%
C0 = M.Case()         # eps = 0.121, phi_1 = -10, p = 0.5, d_sdl = 1, L_sdl = L_e, no Stern layer: p. 13
CW = replace(C0, wall=True)
K = M.constants(lambda_B=0.72e-9, C=10.0, p=0.5, a=2e7)   # 0.72 nm, 10 mM, porosity, m2/m3: p. 13
ROOTS = M.roots(C0.Bi, 3)
MARKS = (0.00125, 0.01, 0.1, 0.5, 1.0, 10.0)
EPS = (0.121, 0.0121, 0.00121)                # printed; ten and a hundred times smaller: CHOSEN
BIS = (20.0, 2.0, 0.2)                        # thin, printed and thick diffusion layer; 20 and 0.2 CHOSEN
print("quantity                         printed          recomputed from the inputs of p. 13")
print(f"Debye length (nm)                3.0              {K['lambda_D'] * 1e9:.4f}")
print(f"eps = lambda_D/h_p               0.121            {K['eps']:.5f}")
print(f"beta = 2 lambda_D/lambda_B       8.41             {K['beta']:.4f}")
print(f"roots of l tan l = Bi = {C0.Bi:g}        1.08 3.64 6.58   " + " ".join(f"{r:.4f}" for r in ROOTS))
print(f"voltage |phi_1| = 10             -                {10 * V_T:.0f} mV at 25 C")

# %% [markdown]
# CHOSEN by the page, because the paper has no value: 25 °C to turn $k_BT/e$ into millivolt; the two smaller
# pore ratios, the thin and the thick diffusion layer and the Stern layer of 0.1 Debye lengths, to see how far
# the rule holds; the charge as the quantity compared; 10 % as the error that defines a limit; one time per
# curve of the figures. The printed $\epsilon=0.121$ is used, not its unrounded value.

# %% [markdown]
# ## The data
#
# The paper has no measurements and no result table. Its results are model curves in Figs. 3 and 4 (p. 14), which are vector
# graphics; their points are DIGITISED from the path coordinates. The page scores Fig. 3a (potential) and Fig. 3b (salt), all 22
# curves, and the salt transport rate of Fig. 4b. It does not score the ion currents of Figs. 4a and 4b, which show
# the same run and agree less well; the differences are given below the figures. The digitised current profiles
# and the current curve are stored with the data. The times of the curves are not printed except
# for the first (about 0.00125, p. 14) and the range $0.001<t<0.5$. No statement in the opening uses a digitised number.
#
# Two further files hold check values computed by routes that share no code with this page.

# %%
FIG3 = load_data("biesheuvel2010-fig3-profiles.csv", page=PAGE)
FIG4B = load_data("biesheuvel2010-fig4b.csv", page=PAGE)
FIG4A = load_data("biesheuvel2010-fig4a-solid.csv", page=PAGE)
SALT = FIG4B[(FIG4B.series == "salt") & (FIG4B.t > 0.02)]
for f_ in ("biesheuvel2010-fig3-profiles.csv", "biesheuvel2010-fig4b.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
print(f"scored: {FIG3.curve.nunique()} curves with {len(FIG3)} points of c and of phi, {len(SALT)} points of the salt rate; "
      f"stored, not scored: {len(FIG4A)} points of Fig. 4a and {np.sum(FIG4B.series == 'current')} of the current in Fig. 4b")

# %% [markdown]
# ## PyMRM implementation
#
# `Electrode` in `model.py` solves both layers in one system.
#
# - **Grid.** `n` cells in the electrode and `n/2` in the diffusion layer, 40 times wider far from $x=0$ than
#   next to it, because the voltage step starts as a jump there.
# - **Coupling.** The concentration and the potential at $x=0$ are two extra unknowns without storage. They are
#   the Dirichlet values of both `construct_grad` operators (through `shapes_d`), and their two equations say
#   that salt flux and current are equal on both sides. With wall conduction each flux contains both gradients, so
#   the four Jacobian blocks are all filled.
# - **Conservation.** `construct_div` acts on $c+\epsilon w$ and $\epsilon q$ themselves, not on their time derivatives
#   written out, so both balances close to round-off.
# - **Time.** pymrm has no time integrator. The page uses a two-stage implicit Runge-Kutta scheme (SDIRK2,
#   second order, L-stable) with geometric steps; every stage is one `newton` solve with the exact Jacobian.
# - **The line of Eq. 20** is a separate, scalar solver; the diffusion layer is the Robin condition of Eq. 16.
#
# Grids: 40 cells and 15 steps per decade for the rule, a nested ladder of 40, 80 and 160 cells for the paper's case.

# %%
_s = time.time()
LAD = M.ladder(C0, MARKS)                                    # 40, 80, 160 cells; 20, 40, 80 steps per decade
FULL, FULL80 = LAD[2], LAD[1]
WALL = M.ladder(CW, MARKS, cells=(160,))[0]
LINE = M.ConstantSaltLine(C0, 160).march(FULL["t"])
LINE80 = M.ConstantSaltLine(C0, 80).march(FULL80["t"])
TIMES["paper's case"] = time.time() - _s

_s = time.time()
TH = {e: M.threshold(e) for e in (*EPS, 1.21e-5)}            # error 10 %, Bi = 2, no wall conduction
TH_B = {(e, b): M.threshold(e, Bi=b, start=(0.30, 0.45) if b > 1 else (1.2, 1.5)) for e in (0.121, 0.00121) for b in (20.0, 0.2)}
TH_S = {e: M.threshold(e, delta=0.1, start=(0.45, 0.65)) for e in (0.121, 0.0121)}
TH_W = {e: M.threshold(e, wall=True, start=(0.60, 0.85)) for e in EPS}
TIMES["limits"] = time.time() - _s

_s = time.time()
CASES = [(e, b, 0.0) for e in EPS for b in BIS] + [(e, 2.0, 0.1) for e in (0.121, 0.0121)]
GROUPS = (0.05, 0.15, THIRD)
RULE = {(g, e, b, d, w): M.line_error(M.step_case(g, e, b, d, wall=w))
        for g in GROUPS for e, b, d in CASES for w in (False, True)}
# further cases at one third: (eps, Bi, porosity, d_sdl); Bi = d_sdl/(porosity L) sets the thickness L
ADDED = ([(e, 6.0, 0.5, 1.0) for e in EPS] + [(0.00121, 2.0, p, 1.0) for p in (0.3, 0.9)]
         + [(e, 0.2, 0.5, 0.002) for e in EPS])
RULE_ADD = {(c, w): M.line_error(M.step_case(THIRD, c[0], c[1], wall=w, p=c[2], d=c[3]))
            for c in ADDED for w in (False, True)}
TIMES["rule"] = time.time() - _s

# %%
# Every function against the check values before the first result.
CHECK = {"lambda_D_nm": K["lambda_D"] * 1e9, "beta": K["beta"], "eps_from_inputs": K["eps"],
         "t_first_scaled": 0.00125 / 0.121, "q_eq": M.charge(1, 10), "w_eq": M.salt(1, 10),
         "Lambda_eq": M.salt(1, 10) / M.charge(1, 10), "chi_paper": M.salt_group(0.121, 10),
         "alpha_d_paper": M.salt_group(0.121, 10) / np.sqrt(np.pi * 0.121),
         "phi1_linear_10pct": M.one_root(lambda v: M.final_charge_ratio(v) - 0.9, 0.1, 10.0),
         **{f"lambda_{k}": r for k, r in enumerate(ROOTS)}, **M.paper_events(FULL, LINE, C0)}
for m in MARKS:
    q18, p18 = M.linear_line(m, [0.0], C0)
    CHECK |= {f"lin_q_t{m:g}": q18[0], f"lin_minus_phi0_t{m:g}": -p18[0, 0], f"const_q_t{m:g}": M.at(LINE["t"], LINE["q"], m)[0]}
    CHECK |= {f"full_{k}_t{m:g}": M.at(FULL["t"], FULL[k], m)[0] for k in ("q", "w", "c", "i", "js", "phi0", "phib", "c0", "cb")}
for tag, th in {"e121": TH[0.121], "e0121": TH[0.0121], "e00121": TH[0.00121], "limit_e0000121": TH[1.21e-5],
                "Bi20_e121": TH_B[0.121, 20.0], "Bi20_e00121": TH_B[0.00121, 20.0], "Bi02_e121": TH_B[0.121, 0.2],
                "Bi02_e00121": TH_B[0.00121, 0.2], "stern_e121": TH_S[0.121], "stern_e0121": TH_S[0.0121]}.items():
    CHECK |= {f"V10_{tag}": th["V"], f"chi10_{tag}": th["chi"], f"alphad10_{tag}": th["alpha_d"], f"t10_{tag}": th["t"], f"cmin10_{tag}": th["c"]}
for e in EPS:
    CHECK[f"err_at_alphad1_eps{e:g}"] = M.line_error(M.step_case(np.sqrt(np.pi * e), e))["max"]
    CHECK[f"err_at_chi03_eps{e:g}"] = RULE[THIRD, e, 2.0, 0.0, False]["max"]
DEV = assert_check_values(CHECK, page=PAGE)

_tag, _btag = {0.121: "e121", 0.0121: "e0121", 0.00121: "e00121"}, {20.0: "Bi20", 2.0: "Bi2", 0.2: "Bi02"}
CHECK_W = {"wall_cmin": 1 - M.extreme(WALL["t"][1:], 1 - WALL["cmin"][1:], single=False)[0]}
for (g, e, b, d, w), r in RULE.items():
    if g == THIRD:
        name = f"rule_{'wall' if w else 'nowall'}_{'stern' if d else _btag[b]}_{_tag[e]}"
        CHECK_W |= {name + "_max": r["max"], name + "_min": r["min"]}
CHECK_W |= {f"wall_{k}_t{m:g}": M.at(WALL["t"], WALL[k], m)[0] for k in "qwi" for m in (0.1, 1.0, 10.0)}
for e in EPS:
    for s_, th in (("nowall", TH[e]), ("wall", TH_W[e])):
        CHECK_W |= {f"{s_}_chi10_{_tag[e]}": th["chi"], f"{s_}_V10_{_tag[e]}": th["V"]}
DEV_W = assert_check_values(CHECK_W, "check_values_wall.csv", page=PAGE)

# %% [markdown]
# The first file comes from spectral elements with Radau time steps (NumPy and SciPy), the second from finite volumes
# with SciPy's BDF integrator, written separately from the equations with the wall terms in it. Both solve the same equations as this
# page, so they guard the numerics and the transcription, and not the assumptions. The time rows use the 160-cell
# run, the rows of the rule and the limits 40 cells. The wall terms are those of Shocron and Suss (2017, Eqs. 13 and 14).
# Their Fig. 3c, a published run with these terms, is compared under Validation.

# %% [markdown]
# ## Results
#
# ### The rule: how much salt may the double layers want?
#
# For each case the voltage is set so that the double layers want exactly one third of the salt in the pores.
# The table gives the largest error of the constant-salt line of Eq. 20 over all times, in the charge.

# %%
names = {20.0: "thin (Bi 20)", 2.0: "as the electrode (Bi 2)", 0.2: "thick (Bi 0.2)"}
print("double layers want 1/3 of the salt: error of the charge of Eq. 20, largest and (if below -0.1 %) lowest over time")
print(f"{'eps':>8} {'diffusion layer':<26}{'Stern':>6}{'|phi_1|':>9}{'mV':>6}{'without wall cond.':>20}{'with wall cond.':>20}")
for e, b, d in CASES:
    c_ = M.step_case(THIRD, e, b, d)
    t_ = [f"{100 * r['max']:+.1f} %" + (f" / {100 * r['min']:+.1f} %" if r["min"] < -1e-3 else "")
          for r in (RULE[THIRD, e, b, d, w] for w in (False, True))]
    print(f"{e:8g} {names[b]:<26}{d:6g}{-c_.phi1:9.2f}{-c_.phi1 * V_T:6.0f}{t_[0]:>20}{t_[1]:>20}")
print("further cases at 1/3, without Stern layer: largest error over time")
print(f"{'eps':>8} {'Bi':>5}{'porosity':>10}{'d_sdl':>7}{'salt layer / pores':>20}{'without wall cond.':>20}{'with wall cond.':>20}")
for c_ in ADDED:
    e, b, p_, d_ = c_
    print(f"{e:8g} {b:5g}{p_:10g}{d_:7g}{M.step_case(THIRD, e, b, p=p_, d=d_).L / p_:20.2f}"
          + "".join(f"{100 * RULE_ADD[c_, w]['max']:+18.1f} %" for w in (False, True)))
A_ALL = [RULE[g, e, b, d, False] for g in GROUPS for e, b, d in CASES]
B_ALL = [RULE[g, e, b, d, True] for g in GROUPS for e, b, d in CASES]
size = lambda r: max(r["max"], -r["min"])   # noqa: E731
A_MAX, B_MAX = max(map(size, A_ALL)), max(map(size, B_ALL))
B_LOW = min(r["min"] for r in B_ALL)
ALL_MAX = max(A_MAX, *(size(RULE_ADD[c, False]) for c in ADDED))
ALL_MAX_W = max(B_MAX, *(size(RULE_ADD[c, True]) for c in ADDED))
POR = [RULE_ADD[(0.00121, 2.0, p, 1.0), False]["max"] for p in (0.3, 0.9)]
# salt held in the diffusion layer over salt in the pores, L/p, over all cases
LP = [c_.L / c_.p for c_ in [M.step_case(THIRD, e, b, d) for e, b, d in CASES]
      + [M.step_case(THIRD, e, b, p=p_, d=d_) for e, b, p_, d_ in ADDED]]
W_REF = load_data("check_values_wall.csv", page=PAGE).set_index("name").value
ROUTE = max(abs(CHECK_W[n] / W_REF[n] - 1) for n in CHECK_W if n.startswith("rule_") and n.endswith("_max"))
A_THIRD = [RULE[THIRD, *c, False] for c in CASES]
B_THIRD = [RULE[THIRD, *c, True] for c in CASES]
SAFER = [size(a) - size(b) for a, b in zip(A_THIRD, B_THIRD)]
GROW = [size(RULE[g2, *c, w]) - size(RULE[g1, *c, w]) for c in CASES for w in (False, True) for g1, g2 in zip(GROUPS, GROUPS[1:])]
V3 = -M.step_case(THIRD).phi1
say("**Without wall conduction the line is at most <<a:.1f>> % too high** in the <<n:d>> cases of the first table, each at one third, at 0.15 and at 0.05. With wall "
    "conduction the largest error is <<b:.1f>> % and the lowest <<l:.1f>> %: for a thin diffusion layer the line can also be a little too low. "
    "The error is smaller with wall conduction in <<s:d>> of <<n:d>> cases at one third, and it grows from each of the three amounts to the next in <<g:d>> of <<gn:d>> steps. "
    "For the example of the paper, one third is reached at $|\\phi_1|$ = <<v:.2f>>, or <<mv:.0f>> mV. When a Stern layer is present "
    "(a layer without charge next to the wall), the voltage in the group is the part over the diffuse layer. With the further cases at one third "
    "the largest error is <<aa:.1f>> % without and <<bb:.1f>> % with wall conduction. The largest errors of the <<n:d>> cases at one third agree with the second "
    "check table, computed by another route, within <<rt:.1f>> % of their size.",
    aa=100 * ALL_MAX, bb=100 * ALL_MAX_W, rt=np.ceil(1000 * ROUTE) / 10,
    a=np.ceil(1000 * A_MAX) / 10, n=len(CASES), b=np.ceil(1000 * B_MAX) / 10, l=100 * B_LOW, s=int(np.sum(np.array(SAFER) > 0)),
    g=int(np.sum(np.array(GROW) > 0)), gn=len(GROW), v=V3, mv=V3 * V_T)
say("Turned round: the error reaches 10 % at <<v0:.2f>> (<<m0:.0f>> mV) in the paper's example, and at <<v1:.2f>> (<<m1:.0f>> mV) with wall conduction. "
    "There the double layers want <<c0:.2f>> and <<c1:.2f>> times the salt of the pores.", v0=TH[0.121]["V"], m0=TH[0.121]["V"] * V_T,
    v1=TH_W[0.121]["V"], m1=TH_W[0.121]["V"] * V_T, c0=TH[0.121]["chi"], c1=TH_W[0.121]["chi"])

# %%
fig, ax = plt.subplots(figsize=(6.6, 4.0))
gs = (0.05, 0.15, THIRD, 1.0)
EXTRA = {(e, w): M.line_error(M.step_case(1.0, e, wall=w)) for e in EPS for w in (False, True)}
for e, col in zip(EPS, ("C0", "C1", "C2")):
    for w, ls in ((False, "-"), (True, "--")):
        y = [100 * (EXTRA[e, w] if g == 1.0 else RULE[g, e, 2.0, 0.0, w])["max"] for g in gs]
        ax.loglog(gs, y, ls, color=col, marker="o" if not w else "s", ms=4, label=f"$\\epsilon$ = {e:g}, {'with' if w else 'no'} wall conduction")
ax.axvline(THIRD, color="0.4", lw=1)
ax.axhline(12, color="0.4", lw=1, ls=":")
ax.set(xlabel="salt wanted by the double layers / salt in the pores", ylabel="largest error of the charge, Eq. 20 (%)",
       title="Error of the constant-salt line, Bi = 2")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# Vertical line: one third. Dotted: 12 %. The points at 1 show how the error goes on beyond the rule.
#
# ### The paper's own case: 10 mM and 0.26 V
#
# Here the double layers want far more salt than the pores hold, so the case is outside the rule.

# %%
T3 = (0.1, 1.0, 10.0)
q18 = M.linear_line(T3, [0.0], C0)[0]
qf, qw, q20 = (M.at(h["t"], h["q"], T3) for h in (FULL, WALL, LINE))
ERR = {"18": q18 / qf - 1, "20": q20 / qf - 1, "18w": q18 / qw - 1, "20w": q20 / qw - 1}
print("charge, in units of Eq. A12                         t = 0.1     t = 1    t = 10")
for lab, v in (("model of the paper", qf), ("model with wall conduction", qw), ("Eq. 20, constant salt, variable capacity", q20), ("Eq. 18, constant salt, fixed capacity", q18)):
    print(f"  {lab:<46}" + "".join(f"{x:10.2f}" for x in v))
print("error of the lines (%)")
for lab, k in (("Eq. 18 against the paper's model", "18"), ("Eq. 20 against the paper's model", "20"),
               ("Eq. 18 against the model with wall conduction", "18w"), ("Eq. 20 against the model with wall conduction", "20w")):
    print(f"  {lab:<46}" + "".join(f"{100 * x:+10.1f}" for x in ERR[k]))
T5 = (0.00125, 0.01, 0.1, 1.0, 10.0)
E18 = M.linear_line(T5, [0.0], C0)[0] / M.at(FULL["t"], FULL["q"], T5) - 1
E20 = M.at(LINE["t"], LINE["q"], T5) / M.at(FULL["t"], FULL["q"], T5) - 1
PEAK, PEAK_W = (M.extreme(FULL["t"][1:], LINE["q"][1:] / h["q"][1:] - 1) for h in (FULL, WALL))
say("After one diffusion time the constant-salt line with variable capacity holds <<a:.2f>> times the charge of the paper's model, and the "
    "classical line <<b:.2f>> times. The two err to opposite sides at all <<n:d>> times checked from 0.00125 to 10. With wall conduction in the model the factors are <<c:.2f>> and <<d:.2f>>. "
    "Over time the factor of Eq. 20 peaks at <<pk:.2f>> near $t$ = <<tp:.1f>> (<<pkw:.2f>> near <<tpw:.1f>> with wall conduction).",
    pk=1 + PEAK[0], tp=PEAK[1], pkw=1 + PEAK_W[0], tpw=PEAK_W[1], a=1 + ERR["20"][1], b=1 + ERR["18"][1], n=len(T5), c=1 + ERR["20w"][1], d=1 + ERR["18w"][1])
CMIN = 1 - M.extreme(FULL["t"][1:], 1 - FULL["cmin"][1:])[0]
WR, COION, CMW = FULL["wall_ratio"].max(), FULL["coion"].min(), CHECK_W["wall_cmin"]
DEB = 0.121 / np.sqrt(CMIN)
say("**This case lies outside the assumptions of the model, so its numbers are results of the model.** In the run the wall conductance that is left out grows to <<wr:.0f>> times "
    "that of the pore solution (mean over the electrode at $t$ = 1: <<wm:.0f>>). The lowest concentration is <<c:.3f>>; there the Debye length is <<d:.2f>> of the pore thickness, not much "
    "smaller than it, and the co-ion content averaged over the pore, which cannot be negative, comes out as <<n:.4f>>. At the end the concentration at the wall would be <<cw:.0f>> M, "
    "far above what fits. At the voltage where the error is 10 % the same formula gives <<cx:.2f>> M. With wall conduction the salt falls less, to <<x:.3f>>, above the "
    "value of <<f:.3f>> at which the page would stop the run.",
    wr=WR, wm=M.at(FULL["t"], FULL["wall_mean"], 1.0)[0], c=CMIN, d=DEB, n=COION, cw=0.01 * np.exp(10), cx=0.01 * np.exp(TH[0.121]["V"]), x=CMW, f=M.wall_floor(0.121))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tt = FULL["t"][1:]
u = (tt > 1e-3)
for h, lab, st in ((FULL, "model of the paper", "k-"), (WALL, "with wall conduction", "k--"), (LINE, "Eq. 20: constant salt, variable capacity", "C3-")):
    ax[0].loglog(tt[u], h["q"][1:][u], st, label=lab)
ax[0].loglog(tt[u], M.linear_line(tt[u], [0.0], C0)[0], "C0-", label="Eq. 18: constant salt, fixed capacity")
ax[0].set(xlabel="time / diffusion time", ylabel="charge $\\int q\\,dx$", title="Charge at 10 mM and 0.26 V")
ax[0].legend(fontsize=7)
ax[1].semilogx(tt[u], FULL["c"][1:][u], "k-", label="mean, model of the paper")
ax[1].semilogx(tt[u], WALL["c"][1:][u], "k--", label="mean, with wall conduction")
ax[1].semilogx(tt[u], FULL["cmin"][1:][u], "C1-", label="lowest, model of the paper")
ax[1].set(xlabel="time / diffusion time", ylabel="salt concentration / initial", title="Salt left in the pores")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### The figures of the paper, rebuilt
#
# The page finds the time of each curve of Fig. 3b (salt) by least squares, one number per curve. Fig. 3a
# (potential) is then drawn at the same times without a further fit.

# %%
_s = time.time()
SCORE = M.curve_scores(C0, FIG3)
JS80 = lambda h: M.CubicSpline(np.log(h["t"][1:]), h["js"][1:])(np.log(SALT.t.to_numpy())) - SALT.rate.to_numpy()   # noqa: E731
RATE_RMS = float(np.sqrt(np.mean(JS80(FULL80) ** 2)))
TIMES["figures"] = time.time() - _s
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for k_, (tc, g) in enumerate(zip(SCORE["t"], (g for _, g in FIG3.groupby("curve")))):
    if k_ % 3 == 0:
        c_, p_ = SCORE["profiles"](tc)
        ax[0].plot(SCORE["x"], p_, "C0-", lw=1)
        ax[0].plot(g.x, g.phi, "k.", ms=3)
        ax[1].plot(SCORE["x"], c_, "C0-", lw=1)
        ax[1].plot(g.x, g.c, "k.", ms=3)
ax[0].set(xlabel="position $x$", ylabel="potential $\\phi$", title="Fig. 3a, every third curve")
ax[1].set(xlabel="position $x$", ylabel="concentration $c$", title="Fig. 3b, every third curve")
s_ = FULL80["t"] > 0.02
ax[2].plot(SALT.t, SALT.rate, "k.", ms=3, label="DIGITISED")
ax[2].plot(FULL80["t"][s_], FULL80["js"][s_], "C0-", lw=1, label="this page")
ax[2].set(xlabel="time $t$", ylabel="salt transport rate", title="Fig. 4b, salt transport rate", xlim=(0, 10))
ax[2].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("Points: DIGITISED. Over all <<n:d>> curves the rms difference is <<c:.5f>> in $c$ and <<p:.4f>> in $\\phi$ (the potential spans 10); for the salt rate at $t>0.02$ it is <<r:.4f>>. "
    "The fitted times run from <<a:.5f>> to <<b:.3f>>. The paper prints about 0.00125 for the first and 0.5 as the upper end. A fitted time is not a test; the potential and the salt rate are.",
    n=len(SCORE["t"]), c=SCORE["c_rms"], p=SCORE["phi_rms"], r=RATE_RMS, a=SCORE["t"][0], b=SCORE["t"][-1])

# %%
# The ion currents of Figs. 4a and 4b against this run (not scored).
I80 = M.CubicSpline(np.log(FULL80["t"][1:]), FULL80["i"][1:])
CUR = FIG4B[FIG4B.series == "current"]
REL = CUR.rate.to_numpy() / I80(np.log(CUR.t.to_numpy())) - 1
FIRST = FIG4A[(FIG4A.curve == 0) & (FIG4A.x == 0)].i_e.iloc[0]
say("In Fig. 4b the drawn current lies up to <<a:.1f>> % above the model for $0.3<t<1$ and within <<b:.1f>> % of it from $t=1.3$ on. In Fig. 4a "
    "the first curve starts at $x=0$ with a scaled current of <<c:.1f>>, where the model gives <<d:.1f>> at the time fitted to that curve "
    "from the salt profile: <<e:.0f>> % lower in the figure. The cause is not established, "
    "and a comparison with the journal version is still to be made.",
    a=100 * REL[(CUR.t > 0.3) & (CUR.t < 1)].max(), b=np.ceil(1000 * np.abs(REL[CUR.t >= 1.3]).max()) / 10,
    c=FIRST, d=float(I80(np.log(SCORE["t"][0]))), e=100 * (1 - FIRST / float(I80(np.log(SCORE["t"][0])))))

# %% [markdown]
# ### The classical line fails at a lower voltage

# %%
V18 = CHECK["phi1_linear_10pct"]
LOW3 = 1 - M.final_charge_ratio(V3)
say("The rule is for the line with a variable capacity only. The classical line with a fixed capacity already misses 10 % of the final charge at "
    "$|\\phi_1|$ = <<v:.2f>>, or <<m:.0f>> mV, and <<l:.0f>> % at the <<w:.0f>> mV where the rule ends for the paper's example. This follows from the closed form "
    "$|\\phi_1|/(2\\sinh(|\\phi_1|/2))$ and holds for any pore size, without a Stern layer.", v=V18, m=V18 * V_T, l=100 * LOW3, w=V3 * V_T)

# %% [markdown]
# ### Scope: thickness of the diffusion layer, pore size and Stern layer

# %%
print("limit for an error of 10 %            eps       |phi_1|   salt wanted / salt in the pores")
for lab, d_ in (("Bi 2", {(e,): TH[e] for e in TH}), ("Bi 20", {(e,): TH_B[e, 20.0] for e in (0.121, 0.00121)}),
                ("Bi 0.2", {(e,): TH_B[e, 0.2] for e in (0.121, 0.00121)}), ("Bi 2, Stern layer 0.1", {(e,): v for e, v in TH_S.items()}),
                ("Bi 2, wall conduction", {(e,): v for e, v in TH_W.items()})):
    for (e,), th in d_.items():
        print(f"  {lab:<32} {e:9.3g} {th['V']:10.3f} {th['chi']:12.3f}")


SCALE = abs(TH[0.00121]["chi"] / TH[1.21e-5]["chi"] - 1)
say("Of the three diffusion layers of the first table, the thick one (Bi 0.2, which holds 20 times the salt of the pores) gives the smallest error without wall conduction, and the highest limit at the two pore ratios where it was located. A Stern layer raises the limit in both cases run. "
    "The scaling with pore size is no result of the runs: for thin layers $\\epsilon q$ and $\\epsilon w$ both tend to $\\alpha_s\\sqrt c\\,e^{\\phi/2}$, $\\epsilon$ leaves Eq. 14, and for a given porosity and diffusion layer "
    "the error depends on $\\alpha_s$ alone, which is **exact in the limit of thin layers** and the reason to use the group of Bazant, Thornton and Ajdari. Bi alone does not fix the error, because the diffusion layer "
    "stores salt too: at Bi 2, $\\epsilon$ = 0.00121 and one third it is <<pa:.1f>> % at a porosity of 0.3 and <<pb:.1f>> % at 0.9. The runs only show how fast the limit is reached: from "
    "$\\epsilon$ = 0.00121 to a hundred times less the limit moves by <<s:.2f>> %.", s=100 * SCALE, pa=100 * POR[0], pb=100 * POR[1])

# %% [markdown]
# The two small values of $\epsilon$ test this scaling, not a material: their limits lie at voltages where the
# concentration at the wall would be far beyond that of a dilute solution, which the paper assumes (p. 3).

# %% [markdown]
# ## Validation

# %%
_s = time.time()
KEYS, TAB = ("q", "w", "i"), lambda h: np.array([M.at(h["t"], h[k], m)[0] for k in ("q", "w", "i") for m in T3])   # noqa: E731
REF = np.array([load_data("check_values.csv", page=PAGE).set_index("name").value[f"full_{k}_t{m:g}"] for k in KEYS for m in T3])


def orders(lad):
    """Observed orders of q, w and i at three times: from three grids alone, and against the check values."""
    a, b, c = map(TAB, lad)
    own = np.log2(np.abs((a - b) / (b - c)))
    ref = np.log2(np.abs(np.array([(a - REF) / (b - REF), (b - REF) / (c - REF)])))
    return own, ref, np.max(np.abs((c + (c - b) / 3) / REF - 1)), np.abs(c / b - 1)


OWN, OREF, LIMIT, FINE = orders(LAD)
GAP80 = np.max(np.abs(TAB(FULL80) / REF - 1))
floor = lambda **o: np.max(np.abs(TAB(M.ladder(C0, MARKS, cells=(80,), **o)[0]) / TAB(FULL80) - 1))   # noqa: E731
FLOOR = floor(tol=1e-11)
print("grid and time step refined together: 40, 80, 160 cells with 20, 40, 80 steps per decade")
print("  quantity    order from the three grids    order against the check values")
for j, (k, m) in enumerate((k, m) for k in KEYS for m in T3):
    print(f"  {k} at t = {m:<5g}{OWN[j]:16.3f}{OREF[0, j]:22.3f} {OREF[1, j]:.3f}")
print("  single points against the check values      80 cells     160 cells")
_tab = load_data("check_values.csv", page=PAGE).set_index("name").value
PTS = {n_: [abs(M.at(h["t"], h[k], m)[0] / _tab[n_] - 1) for h in (FULL80, FULL)] for n_, k, m in
       (("full_c_t0.5", "c", 0.5), ("full_cb_t0.5", "cb", 0.5), ("full_phi0_t1", "phi0", 1.0))}
for n_, (a_, b_) in PTS.items():
    print(f"    {n_:<38}{a_:12.1e}{b_:12.1e}")
PT_ORDER = [np.log2(a_ / b_) for a_, b_ in PTS.values()]
RATIO = np.min(np.abs(TAB(FULL) / TAB(FULL80) - 1)) / FLOOR
say("**Order.** From the three grids alone the orders of $q$, $w$ and $i$ run from <<a:.2f>> to <<b:.2f>>; this is the definition the window 1.8 to 2.3 applies to. Against the check values they run from <<c:.2f>> to <<d:.2f>>. "
    "The value extrapolated to zero cell size agrees with the spectral route within <<l:.0e>>. A tighter Newton tolerance changes the results on 80 cells by less than 1e-10 (here <<f:.0e>>), "
    "so round-off does not enter the orders.", a=OWN.min(), b=OWN.max(), c=OREF.min(), d=OREF.max(), l=1e-5 * np.ceil(LIMIT * 1e5), f=FLOOR)

LOWV = M.low_voltage_errors()
OLOW = np.log2(LOWV[:-1] / LOWV[1:])
say("**Low voltage.** At $\\phi_1=-0.01$ the full model gives the charge of Eq. 18, an exact solution, with a largest relative difference of <<a:.1e>>, <<b:.1e>> and <<c:.1e>> on the three grids for $10^{-3}<t\\le10$ (orders <<o1:.2f>> and <<o2:.2f>>, window 1.8 to 2.2).",
    a=LOWV[0], b=LOWV[1], c=LOWV[2], o1=OLOW[0], o2=OLOW[1])


def no_storage_gap(storage=0.0):
    """Largest relative gap of the charge between the full model with scaled salt storage and Eq. 20."""
    h = M.Electrode(replace(C0, salt_storage=storage), 80).march(FULL80["t"])
    return float(np.max(np.abs(h["q"][1:] / LINE80["q"][1:] - 1)))


def end_state(case=C0):
    """Relative gap of charge and salt after 2000 diffusion times to the closed forms A12 and A13 at c = 1."""
    h = M.Electrode(case, 40).march(M.time_grid(0.121, 2000.0, 10))
    return float(max(abs(h["q"][-1] / M.charge(1, 10) - 1), abs(h["w"][-1] / M.salt(1, 10) - 1)))


def jacobian_error(solve_wall=True):
    """Largest relative error of the Jacobian of the wall model against central differences at a random state."""
    e = M.Electrode(replace(CW, delta=0.1), 20)
    g = M.Electrode(replace(CW, delta=0.1, wall=solve_wall), 20)
    r = np.random.default_rng(0)
    y = np.concatenate([r.uniform(0.3, 1, e.N), r.uniform(-5, 0, e.ns), r.uniform(1, 6, e.N - e.ns)])
    known = e.storage(e.start())[0]
    return check_jacobian(lambda z: (e.residual(z, known, 0.01)[0], g.residual(z, known, 0.01)[1]), y)["max_rel_error"]


NOST, END, JAC = no_storage_gap(), end_state(), jacobian_error()
say("**Limit of Eq. 20.** With the salt storage of the double layers set to zero the full model and the separate solver of Eq. 20 give the same charge to below 1e-10 (here <<a:.0e>>): "
    "the salt uptake alone makes the difference between the two. **End state.** After 2000 diffusion times charge and salt equal <<q:.2f>> and <<w:.2f>>, the closed forms, to below 1e-6 (here <<b:.0e>>). "
    "**Jacobian** of the model with wall conduction and a Stern layer against central differences: error below 1e-6 (here <<c:.0e>>).",
    a=NOST, q=M.charge(1, 10), w=M.salt(1, 10), b=END, c=JAC)
balance = lambda h: (np.max(np.abs(h["passed_q"][1:] / h["stored_q"][1:] - 1)), np.max(np.abs(h["passed_s"] - h["stored_s"])))   # noqa: E731
BAL = np.max([balance(FULL), balance(WALL)], axis=0)
say("**Balances (identities that hold by construction).** Charge that entered against charge stored (Eq. 10): below 1e-10 relative (here <<a:.0e>>). The same for the salt of the electrode (Eq. 11): below 1e-10 (here <<b:.0e>>). "
    "They test the coding and say nothing about accuracy.", a=BAL[0], b=BAL[1])
TIMES["validation"] = time.time() - _s

# %% [markdown]
# **A published run with wall conduction.** Fig. 3c of Shocron and Suss (p. 5) shows the charge of an electrode
# behind a diffusion layer, with and without wall transport: $\epsilon$ = 0.1, $\phi_1$ = -7.5, equal porosity and
# diffusivity in both layers, $L$ = 0.05. Their time is scaled by $\epsilon L_e^2/D$. The values of the figure are
# read by eye, about 0.02.

# %%
FIG3C = M.Case(eps=0.1, phi1=-7.5, p=1.0, d=1.0, L=0.05)
EYE = {True: (0.33, 0.93), False: (0.23, 0.56)}   # read by eye from Fig. 3c: scaled time 1 and 10


def fig3c(wall, **kw):
    """Charge over its final value at scaled time 1 and 10 (t = 0.1 and 1) for the case of Fig. 3c."""
    case = replace(FIG3C, wall=wall, **kw)
    h = M.ladder(case, (0.1, 1.0), t_end=1.0, cells=(80,))[0]
    return M.at(h["t"], h["q"], (0.1, 1.0)) / M.charge(1.0, -case.phi1)


F3C = {w: fig3c(w) for w in (True, False)}
print("q/q_end                     scaled time 1: page  figure    scaled time 10: page  figure")
for w, lab in ((True, "with wall transport"), (False, "without wall transport")):
    print(f"  {lab:<30}{F3C[w][0]:12.3f}{EYE[w][0]:8.2f}{F3C[w][1]:23.3f}{EYE[w][1]:8.2f}")

# %% [markdown]
# ### Claims and break table
#
# Every number the page states is registered with its check. The bounds and windows were set with values from
# the planning runs known, so they are regression checks and not predictions. The break table injects
# one defect at a time, or one competing setting, and shows which claims then fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
signs = lambda a, b: int(np.sum((a < -1e-4) & (b > 1e-4)))   # noqa: E731
printed = lambda k: int(abs(k["eps"] - 0.121) < 0.0005) + int(abs(k["beta"] - 8.41) < 0.005)   # noqa: E731
rooted = lambda r: int(np.sum(np.round(r, 2) == [1.08, 3.64, 6.58]))   # noqa: E731

claims.value("c1_eps", K["eps"], **V(1e-6))
claims.value("c1_beta", K["beta"], **V(1e-6))
claims.exact("c1_printed", printed(K), note="of 2 printed constants (0.121, 8.41) reproduced")
claims.exact("c2_roots", rooted(ROOTS), note="of 3 printed roots reproduced")
claims.bound("c3_order_min", OLOW.min(), min=1.8, max=2.2, basis="theory", note="against Eq. 18, phi_1 = -0.01")
claims.bound("c3_order_max", OLOW.max(), min=1.8, max=2.2, basis="theory", note="against Eq. 18, phi_1 = -0.01")
claims.bound("c3_error", LOWV[2], max=5e-5, basis=CH, note="largest relative charge error, 160 cells")
claims.bound("c4_gap", GAP80, max=5e-4, basis=CH, note="q, w, i at t 0.1, 1, 10 against the spectral route, 80 cells")
claims.bound("c5_order_min", OWN.min(), min=1.8, max=2.3, basis="theory", note="three grids, q, w, i at t 0.1, 1, 10")
claims.bound("c5_order_max", OWN.max(), min=1.8, max=2.3, basis="theory", note="three grids, q, w, i at t 0.1, 1, 10")
claims.bound("c5_limit", LIMIT, max=5e-5, basis=CH, note="extrapolated value against the spectral route")
claims.bound("c5_roundoff", FLOOR, max=1e-10, basis="tolerance", note="change of q, w, i with Newton tol 1e-11")
claims.bound("c5_point_order", min(PT_ORDER), min=1.8, max=2.3, basis="theory", note="mean c, c(1) at t 0.5 and phi(0) at t 1, against the check values")
claims.bound("c6_c_rms", SCORE["c_rms"], max=0.001, basis=CH, note="DIGITISED Fig. 3b, 22 curves, one time each")
claims.bound("c6_phi_rms", SCORE["phi_rms"], max=0.01, basis=CH, note="DIGITISED Fig. 3a at the times of Fig. 3b")
claims.value("c6_t_first", SCORE["t"][0], **V(0.01))
claims.value("c6_t_last", SCORE["t"][-1], **V(0.005))
claims.bound("c7_rate_rms", RATE_RMS, max=0.005, basis=CH, note="DIGITISED Fig. 4b, salt transport rate, t > 0.02")
claims.exact("c9_sides", signs(E18, E20), margin=float(min(np.min(-E18), np.min(E20)) - 1e-4), min_margin=1e-3, note="of 5 times: Eq. 18 low and Eq. 20 high")
claims.bound("c9_no_storage", NOST, max=1e-10, basis="tolerance", note="full model without salt storage against Eq. 20")
claims.bound("a_rule", A_MAX, max=0.11, basis=CH, note="largest error of Eq. 20, 11 cases at group 0.05, 0.15 and 1/3")
claims.value("a_rule_max", A_MAX, **V(0.01))
claims.bound("a_rule_all", ALL_MAX, max=0.121, basis=CH, note="largest error of Eq. 20 over all cases; bound set after the runs")
claims.bound("b_rule_all", ALL_MAX_W, max=0.121, basis=CH, note="the same with wall conduction; bound set after the runs")
claims.value("a_porosity_03", POR[0], **V(0.01))
claims.value("a_porosity_09", POR[1], **V(0.01))
for w, s_ in ((True, "wall"), (False, "nowall")):
    for k_, t_ in enumerate((1, 10)):
        claims.bound(f"fig3c_{s_}_{t_}", F3C[w][k_], min=EYE[w][k_] - 0.02, max=EYE[w][k_] + 0.02, basis=CH,
                     note="Fig. 3c of Shocron and Suss, read by eye, about 0.02")
MV100 = M.voltage_limit(100.0, 25.0)[1]
claims.value("rule_mv100", MV100, **V(1e-6))
claims.value("rule_wall_molar100", 0.1 * np.exp(MV100 / V_T), **V(1e-6))
claims.value("a_rule_paper", RULE[THIRD, 0.121, 2.0, 0.0, False]["max"], **V(0.01))
claims.value("a_rule_least", min(size(r) for r in A_THIRD), **V(0.01))
claims.exact("a_grows", int(np.sum(np.array(GROW) > 0)), margin=float(min(GROW)), min_margin=5e-4, note="of 44 steps to a larger group: larger error")
claims.bound("b_rule_wall", B_MAX, max=0.11, basis=CH, note="the same with wall conduction, largest size of either sign")
claims.value("b_rule_wall_max", B_MAX, **V(0.01))
claims.value("b_rule_wall_low", B_LOW, **V(0.02))
claims.exact("b_safer", int(np.sum(np.array(SAFER) > 0)), margin=float(min(SAFER)), min_margin=2e-3, note="of 11 cases at 1/3: smaller error with wall conduction")
claims.bound("c_v10", TH[0.121]["V"], min=3.300, max=3.320, basis=CH, note="|phi_1| for 10 % error, eps 0.121, Bi 2")
claims.bound("c_v10_wall", TH_W[0.121]["V"], min=4.408, max=4.428, basis=CH, note="the same with wall conduction")
claims.value("c_chi10", TH[0.121]["chi"], **V(0.006))
claims.value("c_chi10_wall", TH_W[0.121]["chi"], **V(0.006))
claims.value("rule_mv", V3 * V_T, **V(1e-6))
claims.value("rule_v", V3 * V_T / 1000, **V(1e-6))
claims.bound("d_e18", ERR["18"][1], min=-0.513, max=-0.503, basis=CH, note="charge error at t = 1")
claims.bound("d_e20", ERR["20"][1], min=1.042, max=1.052, basis=CH, note="charge error at t = 1")
claims.bound("d_e18_wall", ERR["18w"][1], min=-0.605, max=-0.595, basis=CH, note="charge error at t = 1")
claims.bound("d_e20_wall", ERR["20w"][1], min=0.659, max=0.669, basis=CH, note="charge error at t = 1")
claims.value("m_wall_ratio", WR, **V(0.01))
claims.value("m_cmin", CMIN, **V(0.005))
claims.value("m_debye", DEB, **V(0.005))
claims.value("m_coion", COION, **V(0.05))
claims.value("m_cmin_wall", CMW, **V(0.005))
claims.value("e18_10pct_mv", V18 * V_T, **V(1e-6))
claims.value("e18_low_at_rule", LOW3, **V(1e-6))
claims.bound("e_scaling", SCALE, max=0.005, basis="theory", note="limit for eps 0.00121 against 1.21e-5: exact for thin layers")
claims.bound("v_end", END, max=1e-6, basis="theory", note="charge and salt after 2000 diffusion times against A12, A13")
claims.bound("v_jacobian", JAC, max=1e-6, basis=CH, note="check_jacobian, wall model with Stern layer")
claims.bound("c18_charge", BAL[0], max=1e-10, basis="identity", structural=True, note="conservative form")
claims.bound("c18_salt", BAL[1], max=1e-10, basis="identity", structural=True, note="conservative form");

# %%
_s = time.time()

def case_values(kw, cells=80):
    """The numbers of the paper's case with a defect in the full model, without and with wall conduction."""
    out = {}
    for w, s in ((False, ""), (True, "_wall")):
        h = M.ladder(replace(C0, wall=w, **kw), MARKS, t_end=20.0, cells=(cells,))[0]
        q = M.at(h["t"], h["q"], 1.0)[0]
        out |= {"d_e18" + s: q18[1] / q - 1, "d_e20" + s: q20[1] / q - 1, "m_cmin" + s: h["cmin"].min()}
        if not w:
            out |= {"m_wall_ratio": h["wall_ratio"].max(), "m_coion": h["coion"].min(), "m_debye": 0.121 / np.sqrt(h["cmin"].min())}
            a = M.at(h["t"], h["q"], T5)
            out["c9_sides"] = signs(M.linear_line(T5, [0.0], C0)[0] / a - 1, M.at(LINE["t"], LINE["q"], T5) / a - 1)
            out["c7_rate_rms"] = float(np.sqrt(np.mean(JS80(h) ** 2)))
    return out


def figures(kw):
    r = M.curve_scores(replace(C0, **kw), FIG3)
    return {"c6_c_rms": r["c_rms"], "c6_phi_rms": r["phi_rms"], "c6_t_first": r["t"][0], "c6_t_last": r["t"][-1]}


def euler():
    lad = M.ladder(replace(C0, scheme="euler"), MARKS, t_end=10.0)
    own = orders(lad)[0]
    ref = [np.log2(abs((M.at(lad[1]["t"], lad[1][k], m)[0] / _tab[n_] - 1) / (M.at(lad[2]["t"], lad[2][k], m)[0] / _tab[n_] - 1)))
           for n_, k, m in (("full_c_t0.5", "c", 0.5), ("full_cb_t0.5", "cb", 0.5), ("full_phi0_t1", "phi0", 1.0))]
    return {"c4_gap": np.max(np.abs(TAB(lad[1]) / REF - 1)), "c5_order_min": own.min(), "c5_order_max": own.max(), "c5_point_order": min(ref)}


def low():
    e = M.low_voltage_errors(-1.0)
    o = np.log2(e[:-1] / e[1:])
    return {"c3_order_min": o.min(), "c3_order_max": o.max(), "c3_error": e[2]}


def rule_values(cases, wall, group=THIRD, **kw):
    """Largest size, lowest and smallest error over ``cases`` with one changed setting."""
    r = [M.line_error(M.step_case(group, e, b, d, wall=wall, **kw)) for e, b, d in cases]
    return max(map(size, r)), min(x["min"] for x in r), min(map(size, r)), r


def group_one():
    top, _, _, r = rule_values([(e, 2.0, 0.0) for e in EPS], False, 1.0)
    mv = M.voltage_limit(100.0, 25.0, group=1.0)[1]
    return {"rule_mv100": mv, "rule_wall_molar100": 0.1 * np.exp(mv / V_T),
            "a_rule": top, "a_rule_max": top, "a_rule_paper": r[0]["max"], "a_rule_least": min(map(size, r)),
            "a_rule_all": top, "b_rule_all": max(size(EXTRA[e, True]) for e in EPS)}


def wrong_sign():
    top, lowest, _, r = rule_values(CASES, True, q_sign=-1.0)
    return {"b_rule_wall": top, "b_rule_wall_max": top, "b_rule_wall_low": lowest,
            "b_safer": int(np.sum(np.array([size(a) - size(b) for a, b in zip(A_THIRD, r)]) > 0)),
            **dict(zip(("fig3c_wall_1", "fig3c_wall_10"), fig3c(True, q_sign=-1.0)))}


def porosity_left():
    top = M.line_error(M.step_case(THIRD, 0.00121, 2.0))["max"]
    return {"a_porosity_03": top, "a_porosity_09": top}


def reversed_groups():
    d = [size(RULE[g2, *c, w]) - size(RULE[g1, *c, w]) for c in CASES for w in (False, True) for g1, g2 in ((0.05, 0.15), (0.15, 0.05))]
    return {"a_grows": int(np.sum(np.array(d) > 0))}


def half_storage_limits():
    a, b = (M.threshold(0.121, wall=w, start=(1.0, 1.4), salt_storage=0.5) for w in (False, True))
    return {"c_v10": a["V"], "c_chi10": a["chi"], "c_v10_wall": b["V"], "c_chi10_wall": b["chi"]}


def bjerrum():
    k = M.constants(lambda_B=0.70e-9)
    mv = M.voltage_limit(100.0, 25.0, lambda_B=0.70e-9)[1]
    return {"c1_eps": k["eps"], "c1_beta": k["beta"], "c1_printed": printed(k), "rule_mv100": mv,
            "rule_wall_molar100": 0.1 * np.exp(mv / V_T)}


def stern_closed():
    v = M.one_root(lambda s: M.final_charge_ratio(s, 0.1) - 0.9, 0.1, 9.0)
    return {"e18_10pct_mv": v * V_T, "e18_low_at_rule": 1 - M.final_charge_ratio(V3, 0.1), "rule_mv": -M.step_case(THIRD, delta=0.1).phi1 * V_T,
            "rule_v": -M.step_case(THIRD, delta=0.1).phi1 * V_T / 1000,
            "v_end": end_state(replace(C0, delta=0.1))}


ROWS = [
    ("sensitivity: Bjerrum length 0.70 nm instead of 0.72 nm", bjerrum),
    ("Bi = 1 instead of 2 in the roots", lambda: {"c2_roots": rooted(M.roots(1.0, 3))}),
    ("phi_1 = -1 compared with the low-voltage form", low),
    ("implicit Euler instead of SDIRK2", euler),
    ("diffusion layer 5 % thicker", lambda: {"c5_limit": orders(M.ladder(replace(C0, L=1.05), MARKS, t_end=10.0))[2]}),
    ("Newton stopped on a step of 0.1 without the residual test", lambda: {"c5_roundoff": floor(tol=0.1, backward_tol=None)}),
    ("eps = 0.115 instead of 0.121 in the full model", lambda: figures({"eps": 0.115}) | {"c7_rate_rms": case_values({"eps": 0.115})["c7_rate_rms"]}),
    ("Stern layer of 0.01 Debye lengths", lambda: figures({"delta": 0.01})),
    ("salt storage of the double layers halved", lambda: figures({"salt_storage": 0.5}) | case_values({"salt_storage": 0.5}) | half_storage_limits()
     | dict(zip(("fig3c_nowall_1", "fig3c_nowall_10"), fig3c(False, salt_storage=0.5)))),
    ("no salt storage in the full model", lambda: case_values({"salt_storage": 0.0})),
    ("1 % of the salt storage left in the comparison with Eq. 20", lambda: {"c9_no_storage": no_storage_gap(0.01)}),
    ("double layers want all of the salt, not a third (Bi 2)", group_one),
    ("sign of the charge reversed in the wall terms", wrong_sign),
    ("order of the last two groups reversed", reversed_groups),
    ("sensitivity: thin-layer scaling tested from eps 0.0121 instead of 0.00121",
     lambda: {"e_scaling": abs(TH[0.0121]["chi"] / TH[1.21e-5]["chi"] - 1)}),
    ("porosity of the two porosity cases left at 0.5", porosity_left),
    ("Stern layer of 0.1 Debye lengths in the closed forms", stern_closed),
    ("wall terms left out of the Jacobian", lambda: {"v_jacobian": jacobian_error(False)}),
]
claims.define_rows([r_ for r_, _ in ROWS])
BREAK = []
for row, study in ROWS:
    for name, x in study().items():
        BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing setting':<62} {'failed':>6}  claims (value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; the others: {', '.join(_open) or 'none'} (identities)")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That one third is a limit for a real electrode: the model has no ion crowding, no
# flow, no reactions, and only one geometry of the pore space. That Eq. 21 is wrong: it belongs to a smooth
# electrode and to the scale of one pore. That the two models without and with wall conduction bracket a real
# electrode. Anything about charging at constant current, or about measurements.
#
# Shocron and Suss (2020, EPL 130, 34003) compared volume-averaged models of this kind with two-dimensional pore
# models: for most pore shapes the integrated quantities, such as the salt stored, deviate little at times well
# above the pore diffusion time, but assuming a tortuosity of one can give significant errors when the pores are
# not slits. Local quantities, such as the salt concentration, can deviate more. On this page the tortuosity is part
# of the diffusion coefficient in the pores (p. 6 of the paper): it enters through the unit of time and through
# $d_{sdl}$, which the paper sets to 1.

# %% [markdown]
# ## What pymrm adds
#
# The gradient and divergence operators, with the values at the interface as external unknowns; `newton` for
# every implicit stage; face values at the current collector; and the checks `check_jacobian` and `find_roots`.
# pymrm has no time integrator, no double-layer model and no operator for wall conduction: the page writes these.
# Beyond the paper, the page adds the numerical limit of the constant-salt line, and runs with the wall terms of
# Shocron and Suss (2017). The criterion in words is the paper's, and the group is that of Bazant, Thornton and Ajdari.

# %% [markdown]
# ## Reuse
#
# **May I keep the salt constant?** Take the pore thickness as pore volume over pore area (half the radius of a
# cylindrical pore, p. 7) and find $\epsilon=\lambda_D/h_p$. In the runs of this page constant salt with the
# capacity that grows with voltage (Eq. 20) overestimates the charge at any moment by about 12 % <!-- claim: a_rule_all --> at most for a diffuse-layer voltage below $4\,\mathrm{arcsinh}\sqrt{1/(12\epsilon)}$ in units
# of $k_BT/e$. This is the voltage between one electrode and the solution, not that of a cell with two electrodes;
# with a Stern layer `voltage(D, delta)` gives the total. The cell below does this from laboratory units.

# %%
print("limit of the diffuse-layer voltage (mV, water at room temperature, 1:1 salt)")
PORES = (10.0, 25.0, 100.0)
print("  salt (mM)  " + "".join(f"h_p = {h:g} nm".rjust(26) for h in PORES))
for C_ in (10.0, 100.0, 500.0):
    cells_ = []
    for h_ in PORES:
        e_, mv_ = M.voltage_limit(C_, h_)
        wall_M = 1e-3 * C_ * np.exp(mv_ / V_T)      # counter-ions at the wall at that voltage
        cells_.append(f"{mv_:.0f} ({e_:.3f}, {wall_M:.2g} M)" if EPS[-1] <= e_ <= 0.1212 else f"- ({e_:.3f})")
    print(f"  {C_:9g}  " + "".join(c.rjust(26) for c in cells_))
print("in brackets: eps, and the concentration of counter-ions at the wall that the formula gives at the limit")
print("- : eps outside the range computed here, 0.00121 to 0.121")

# %% [markdown]
# - **Look at the concentration at the wall as well.** Where it comes out at several mol per litre or more, ions no longer fit as the
#   dilute theory assumes, and the voltage in the table is a limit of the model and not of the electrode.
# - **The rule is for a voltage step, blocking electrodes and the charge.** The range of the runs is printed below.
# - **At higher voltage** use `Electrode(Case(...))`, and run it with `wall=True` as well: if the two answers differ,
#   wall conduction decides, and this model does not settle it. There is an upper end: at a strongly charged wall the
#   equations of the paper cannot be marched below $c\approx\epsilon^2$ (salt at fixed charge then falls when $c$ rises),
#   and `newton` stops with an error. With `wall=True` the run ends without an error at $c<4\epsilon^2$: check
#   `complete` in the result. The paper's electrode is tried below.
# - **Do not use the classical line with a fixed capacity above about 40 mV** if the final charge matters to 10 %.
# - **Another electrode:** change `eps`, `phi1`, `p`, `d`, `L` and `delta` in `Case`.
# - **Related pages:** `J3.4` and `J3.5` (porous battery electrodes, where a reaction stores the charge), `J3.1` (the
#   kinetics of such a reaction).

# %%
# The range of the runs, and the upper end for the paper's electrode (runs to t = 10, 40 cells).
say("Diffusion layers with Bi from 0.2 to 20 holding <<lo:.2f>> to <<hi:.0f>> times the salt of the pores, and $\\epsilon$ from 0.00121 to "
    "0.121, were run, at porosities of 0.3, 0.5 and 0.9.", lo=min(LP), hi=max(LP))
for V_ in (12.0, 12.5):
    for w in (False, True):
        head = f"|phi_1| = {V_:g} ({V_ * V_T / 1000:.2f} V), {'with' if w else 'no'} wall conduction:"
        try:
            with np.errstate(invalid="ignore"):   # a failing Newton iterate reaches c < 0
                h = M.Electrode(M.Case(phi1=-V_, wall=w), 40).march(M.time_grid(0.121, 10.0, 15))
        except RuntimeError as err:
            print(f"{head} stops with an error ({str(err).split(':')[0]})")
        else:
            print(f"{head} complete = {h['complete']}, last time {h['t'][-1]:.2f}, lowest c {h['cmin'].min():.4f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
