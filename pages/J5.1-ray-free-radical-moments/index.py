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
# title: "Free-radical polymerisation (Ray, 1972): what the polydispersity band 1.5 to 2.0 means"
# description: "In Ray's (1972) equations for free-radical polymerisation, long chains formed at one moment have a polydispersity between about 1.5 and just under 2. The page works out the values in between from his equations and shows one batch without joining, with chosen parameters, in which the polymer collected over time exceeds 2 because chains made late are shorter than chains made early."
# categories: [sec:J, struct:S1, tier:T0, data:tier0, phase:liquid]
# date: 2026-12-14
# ---
#
# # Free-radical polymerisation (Ray, 1972): what the polydispersity band 1.5 to 2.0 means
#
# **Catalog ID:** `J5.1` · **Structures:** `S1` (an initial value problem in time that is explicit under the quasi-steady-state approximation, so the solve is a quadrature) · **Tier:** T0
#
# A polymer sample holds chains of many lengths; its polydispersity is the weight-average chain length divided by the number-average, and is 1 when all
# chains are equally long. **In Ray's (1972) equations for free-radical polymerisation, long chains formed at one moment have a polydispersity between
# about 1.5 (all growing chains stop by joining in pairs) and just under 2 (none do).** Ray states this range, and says that larger measured values must
# come from conditions that vary with time or from special phenomena such as the gel effect. This page works out the values in between from his equations
# ($2 - \beta^2/2$ for long chains, $\beta$ being the share of growing chains that stop by joining) and shows one batch without joining, with parameters chosen here, in
# which the polymer collected over time reaches 2.35 because chains made late are shorter than chains made early. Nothing here is a prediction for
# styrene: Ray prints no numerical rate constants for his example.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J5.1-ray-free-radical-moments"  # equals the page directory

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
# Imports. pymrm contributes checks only: find_roots (through page J5.3's single_root) and observed_orders; the solve is a quadrature.
import importlib.util
import math
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.optimize import brentq, minimize_scalar
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as D

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def page_module(page):
    """Import another page's model.py: from the checkout, else from GitHub at GALLERY_REF."""
    src = next((p / "pages" / page / "model.py" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "pages" / page / "model.py").is_file()), None)
    if src is None:
        src = _shared / f"{page}-model.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/computational-chemical-engineering/"
            f"pymrm-gallery/{GALLERY_REF}/pages/{page}/model.py", src)
    name = page.split("-")[0].replace(".", "_") + "_model"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look their module up while defining
    spec.loader.exec_module(mod)
    return mod


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


J53 = page_module("J5.3-chiu-gel-effect")
single_root = J53.single_root      # pymrm.checks.find_roots wrapper: raises unless exactly one root on [lo, hi]

# %% [markdown]
# ## Background
#
# **Source.** W. H. Ray, *On the mathematical modeling of polymerization reactors*, J. Macromol. Sci.-Revs. Macromol. Chem. **C8**(1), 1-56 (1972),
# doi 10.1080/15321797208068168, read from the page images (journal page = PDF page - 1). The free-radical material is section V.C (pp. 42-50): the
# mechanism of eq 178 (attributed on p. 42 to Hamielec, Hodgins and Tebbens, cited, not consulted), the quasi-steady-state approximation (QSSA)
# of eqs 186-190, the radical chain-length distribution of eq 194, the isothermal batch of eqs 195-197, the dead-polymer distribution of eq 198,
# the generating function and moments of eqs 202-207, and the constant-condition solution and end cases of eqs 208-216.
#
# **What Ray prints** (each statement attributed to its page):
#
# - the QSSA is introduced on p. 44 as "very good for this system" by citation of refs 89 and 90; Ray does not test it, and neither does this page;
# - the radical distribution is the "most probable" distribution (eq 194), with polydispersity $1 + \alpha$ (eq 201), "always approximately 2" for
#   long chains (p. 46);
# - eq 198 for the dead polymer "must be solved numerically" (p. 45), and the moments (eqs 204-207) "must be solved numerically along with Eq. (184)"
#   in general (p. 46); the special case of constant monomer and initiator concentration is eqs 208-211;
# - after the two end cases (long chains with no combination, eqs 212-213; long chains with only combination, eqs 214-216) the statement on p. 48:
#   "the dead polymer formed at any instant will have 1.5 $\le$ $\mu_w/\mu_n$ $\le$ 2.0 depending on the relative amounts of chain transfer,
#   disproportionation, and combination termination", and "Measured values of polydispersity larger than 2 must be due to variations in operating
#   conditions ... with time or special phenomena such as the gel effect". He prints the number and weight averages for any mixture of stopping steps at
#   constant conditions (eqs 208 and 209) and works out the polydispersity only for the two end cases (eqs 212 to 216);
# - Figs. 14 to 17 (p. 48 to p. 51), the weight distribution of styrene polymer after 1 h at varied temperature, initiator, monomer and solvent
#   concentration, "by solving numerically the differential equations (198)" (p. 49).
#
# **What Ray does not give for this example:** any numerical value of a rate constant or of the initiator efficiency, the base conditions of Figs. 14 to 17, a printed polydispersity for any plotted curve,
# the quotient $\mu_w/\mu_n$ for a mixture of stopping steps (eqs 208 and 209 print its two factors for any mixture at constant conditions; he works out the
# quotient only for the two end cases), any value for the polydispersity of accumulated dead polymer in the batch with depleting monomer and initiator, any free-radical result for a continuous reactor, and any validity test of the QSSA or of the long-chain
# hypothesis (LCH). Rebuilding Figs. 14 to 17 from Ray's account would require the missing numerical rate constants and base conditions. Section V.C gives no experimental comparison.
#
# **The question.** The two end cases give 2 (no combination, long chains) and 1.5 (only combination, long chains). What do Ray's own equations say
# in between, at finite chain length, and for the polymer accumulated in a batch in which monomer and initiator deplete?

# %% [markdown]
# ## The published model
#
# Notation as in Ray: $I$ initiator, $M_1$ monomer, $P_n$ growing and $M_n$ dead polymer of length $n$, $P=\sum P_n$, $\alpha$ the probability of
# propagation, $\lambda_k$ the moments of the dead polymer ($n \ge 2$; length-one "dead polymer" is the monomer symbol).
#
# | Ray's equation | content | page form |
# |---|---|---|
# | 178 | initiation, propagation, transfer to monomer and solvent, combination ($k_{tc}$), disproportionation ($k_{td}$) | groups $C_m, C_s, q$ below |
# | 179, 195 | $I = I_0 e^{-k_d t}$ | $I/I_0 = e^{-\tau} = p^2$, with $p = P/P_0 = e^{-\tau/2}$ |
# | 186, 187 | QSSA: $P = \{2 f k_d I/(k_{tc} + k_{td})\}^{1/2}$ | $P = P_0\,p$ |
# | 190 | $\alpha = k_p M_1/(k_p M_1 + k_{fs}S + k_f M_1 + (k_{tc}+k_{td})P)$ | `state()['alpha']` |
# | 194, 199-201 | $P_n = (1-\alpha)P\alpha^{n-1}$, $\mu_n = 1/(1-\alpha)$, $\mu_w/\mu_n = 1+\alpha$ | `closed_form.growing_pdi` |
# | 196, 197 | long-chain monomer balance and its integral | $m = \exp\{2\kappa(p-1)\}$ |
# | 198 | $dM_n/dt = [k_{fs}S + k_f M_1 + k_{td}P](1-\alpha)P\alpha^{n-1} + \tfrac12 k_{tc}P^2(1-\alpha)^2\alpha^{n-2}(n-1)$, $n \ge 2$ | `model.distribution` |
# | 203-207 | generating function of the dead polymer and its moments | `model.rates`, `model.moments` |
# | 208, 209 | constant-condition $\mu_n$ and $\mu_w$ | `closed_form.dead_mun`, `dead_muw`, `pdi_inst` |
#
# **Misprints and limits of the printed equations.** R1 gives numerical examples for eqs 185, 200 and 213. The break table has rows for eqs 185 and 200,
# and V7 gives the corrected monomer-balance residuals.
#
# - eq 185 (p. 44) has the combination term $k_{tc}\sum P_m P_{n-m}$ without the factor $\tfrac12$ that eqs 198, 203 and 204 carry; with eq 182's
#   loss of $(k_{tc}+k_{td})P P_n$ per radical, the term as printed would create twice the monomer units it removes. The page uses the $\tfrac12$;
# - eq 200 (p. 45) prints $\mu_w = \lambda_1/\lambda_0$; eq 66 (p. 18) defines $\mu_w = \lambda_2/\lambda_1$, and the right-hand side of eq 200 is that;
# - eq 204 (p. 46) lacks a plus sign between $k_{fs}S$ and $k_f M_1$; eq 209 (p. 47) has a closing bracket with no opening one; eq 211 (p. 47) prints $M$
#   for $M_1$;
# - eq 213 and the sentence after it ("The chain length distribution averages are therefore the same as for the growing polymer") state long-chain forms as equalities: for $n \ge 2$ the exact normalised distribution of eq 210
#   is $(1-\alpha)\alpha^{n-2}$ and the dead number average is the growing one plus 1; eq 216 is exact and marks its 1.5 as approximate ($(2+\alpha)/2 \approx 1.5$, short of 1.5 for every finite chain).

# %% [markdown]
# ## Parameters and assumptions
#
# Ray prints no numerical rate constants for this example, so the equations are evaluated in dimensionless groups (G1 to G6). **The input values for the
# groups below are CHOSEN by this page, with their reasons.** Time is $\tau = k_d t$; $P_0 = (2 f k_d I_0/(k_{tc}+k_{td}))^{1/2}$ (eq 187 at $I_0$);
# $p = P/P_0 = e^{-\tau/2}$ (eqs 179, 195); $m = M_1/M_{10} = \exp\{2\kappa(p-1)\}$ (eq 197).
#
# | group | meaning | values |
# |---|---|---|
# | $\nu_0 = k_p M_{10}/((k_{tc}+k_{td})P_0)$ | initial kinetic chain length | 1000 (CHOSEN: the order of a free-radical kinetic chain) |
# | $\kappa = k_p P_0/k_d$ | monomer conversion number; limiting conversion $1 - e^{-2\kappa}$ | 1 (TC), 2 (B0, B1) (CHOSEN: limiting conversion 0.865 and 0.982) |
# | $C_m = k_f/k_p$, $C_s = k_{fs}S/(k_p M_{10})$ | transfer to monomer and to solvent ($S$ constant, as Ray treats it) | $10^{-4}$ each at TC (CHOSEN: every term active), 0 at B0 and B1 |
# | $q = k_{tc}/(k_{tc}+k_{td})$ | combination share of radical-radical terminations | 0.5 (TC), 0 (B0), 1 (B1) |
# | $\tau_{end}$ | batch end | 2 (CHOSEN: 86 % of the initiator spent) |
#
# With stopping rates scaled by $k_p M_{10}$, let $a = C_s + C_m m + (1-q)p/\nu_0$ and $b = q p/\nu_0$ (G4). Then $a + b = m(1/\alpha - 1)$ with $1/\alpha - 1 = C_s/m + C_m +
# p/(\nu_0 m)$, and the share of growing chains stopped by combination is $\beta = b/(a+b)$ (G5, the CHOSEN abscissa of the blend test in R3). **Test condition TC** has every term active, **B0** is
# disproportionation only (the drift claim) and **B1** is combination only. Batches are named by their groups only; none is claimed to be styrene.
#
# **Also CHOSEN:** the instantaneous rows use $\alpha = 0.999$. The R3 grids use 400 log-spaced values of $1-\alpha$ from $10^{-7}$ to 0.999 and 1001 values of
# $\beta$. The time integration uses composite Simpson on uniform $\tau$ with 2048 intervals. The distribution is truncated at $N = 45000$ (about 45 times the
# largest growing-chain number average in the batch cases, which occurs at the start of B0 and B1) and includes its closed-form tail. The linear blend of the two printed band edges
# is a comparison this page chose; Ray proposes no blend. The thresholds are half a unit of the last printed digit (below), and the monomer-balance bound is 0.01.
#
# **Assumptions Ray makes and this page inherits, not tests:** the QSSA (eqs 186-190), the LCH in the monomer balance (eq 196: monomer consumed by
# initiation and transfer is dropped), constant solvent, isothermal operation, no transfer to polymer, no gel effect.

# %% [markdown]
# ## The data
#
# `data/ray-1972-printed.csv` holds the only printed numbers the page uses: the two edges of "1.5 $\le \mu_w/\mu_n \le$ 2.0" (p. 48), the "$\approx$ 1.5" of
# eq 216, the growing polymer's "approximately 2" (p. 46) and the "larger than 2" (p. 48), each kept as the printed string and read with `dtype=str`.
# Ray presents calculated batch distributions in Figs. 14-17, with numerical conditions in the legends. No figure values are digitised. `data/check_values.csv`
# holds 42 values computed by a second route (a script that uses numpy, scipy and exact rational arithmetic and shares no code with this page): the
# page's functions must reproduce them before the first claim is registered.

# %%
PR = load_data("ray-1972-printed.csv", page=PAGE, dtype=str).set_index("id")
print(cite_data(load_meta("ray-1972-printed.csv", page=PAGE)))


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s`` (0.05 for '1.5', 0.5 for '2')."""
    return 0.5 * 10.0 ** (-len(s.split(".")[1])) if "." in s else 0.5


LOWER_PRINTED, UPPER_PRINTED = float(PR.loc["N1_lower", "printed"]), float(PR.loc["N1_upper", "printed"])
LOWER = LOWER_PRINTED - half_unit(PR.loc["N1_lower", "printed"])        # 1.45: the low edge at Ray's printed precision
UPPER_HALF = UPPER_PRINTED + half_unit(PR.loc["N1_upper", "printed"])  # 2.05: the high edge at Ray's printed precision


def blend(beta):
    """Linear blend of the two printed edges (a comparison chosen by this page, not proposed by Ray): 2.0 at beta = 0, 1.5 at beta = 1."""
    return UPPER_PRINTED - (UPPER_PRINTED - LOWER_PRINTED) * beta


# Test conditions (CHOSEN, none printed) and numerics (CHOSEN)
TC = dict(nu0=1000.0, kap=1.0, Cm=1e-4, Cs=1e-4, q=0.5)
B0 = dict(nu0=1000.0, kap=2.0, Cm=0.0, Cs=0.0, q=0.0)
B1 = dict(B0, q=1.0)
CASES = (("tc", TC), ("b0", B0), ("b1", B1))
TAU_END = 2.0
ALPHA_INST = 0.999
N_PROD = 2048          # Simpson intervals
N_DIST = 45000         # chain lengths kept in the distribution route
EPS_GRID = np.logspace(-7, np.log10(0.999), 400)     # 1 - alpha
BETA_GRID = np.linspace(0.0, 1.0, 1001)
print(f"printed edges {LOWER_PRINTED} and {UPPER_PRINTED}; thresholds at the printed precision {LOWER:.2f} and {UPPER_HALF:.2f}")

# %% [markdown]
# ## PyMRM implementation
#
# **Nothing here is a PDE.** Under the QSSA the radical distribution is algebraic (eq 194), so every right-hand side of eqs 198 and 204-207 is an
# explicit function of $\tau$ and the "initial value problem" is a quadrature. All three routes to the dead-polymer state share the groups and state equations. The first two share the Simpson nodes and weights, the distribution
# and IVP routes share the geometric tail, and the Simpson and IVP moment calculations share the moment rates. The routes are (1) the moment equations integrated by composite
# Simpson on a uniform grid (`model.moments`, with `scipy.integrate.quad` as a second quadrature); (2) eq 198 for $2 \le n \le N$ on the same Simpson nodes, summed over $n$ and
# closed by the geometric tail (`model.distribution`); (3) the truncated distribution, tail and moments as one IVP for `scipy.integrate.solve_ivp` (DOP853, rtol $10^{-12}$).
# The instantaneous polydispersity at constant conditions is eqs 208 and 209 (`closed_form.pdi_inst`), with the page's closed form G7 and the
# exact-rational long-chain limit. Crossings are roots (`pymrm.checks.find_roots` through page J5.3's `single_root`, which raises unless it finds
# exactly one), orders come from `pymrm.checks.observed_orders`, and every defect of the break table enters through an argument of these functions.

# %%
# Study functions: each returns the numbers of one claim group; the break table calls them again with one defect argument.
DEFECT_NAMES = ("half", "drop_f1", "include_n1", "frozen")
QS = ("L0", "L1", "L2", "mun", "muw", "pdi")
NS_LADDER = (64, 128, 256, 512)


def check_dict(rule="simpson", n=N_PROD):
    """Every row of data/check_values.csv from the page's functions."""
    C = {}
    a = ALPHA_INST
    C["inst_growing_mun"] = 1.0 / (1.0 - a)
    C["inst_growing_pdi"] = cf.growing_pdi(a)
    for tag, beta in (("beta0", 0.0), ("beta05", 0.5), ("beta1", 1.0)):
        C[f"inst_dead_mun_{tag}"] = cf.dead_mun(a, beta)
        C[f"inst_dead_muw_{tag}"] = cf.dead_muw(a, beta)
        C[f"inst_dead_pdi_{tag}"] = cf.pdi_inst(a, beta)
    lim, slope = cf.lch_limit_and_slope(0.5)
    C["lch_pdi_beta05"], C["lch_slope_beta05"], C["lch_linear_gap_beta05"] = lim, slope, lim - blend(0.5)
    r = roots_study()
    C["alpha_min_switch"], C["alpha_lower_edge_printed"] = r["r3_alpha_s"], r["r3_alpha_c"]
    s_end, s_0 = D.state(TAU_END, TC), D.state(0.0, TC)
    C["tc_p_end"], C["tc_m_end"], C["tc_alpha_end"], C["tc_beta_end"] = (float(s_end[k]) for k in ("p", "m", "alpha", "beta"))
    C["tc_alpha_0"] = float(s_0["alpha"])
    m = {nm: D.moments(par, TAU_END, n, rule) for nm, par in CASES}
    for k in range(3):
        C[f"tc_lam{k}"] = m["tc"][f"L{k}"]
    C["tc_mun"], C["tc_muw"], C["tc_pdi"], C["tc_lam1_over_X_minus_1"] = (m["tc"][k] for k in ("mun", "muw", "pdi", "bal"))
    Mn = D.distribution(TC, TAU_END, N=2000)["Mn"]
    C["tc_M2"], C["tc_M500"], C["tc_M2000"] = Mn[0], Mn[498], Mn[1998]
    C["tc_frozen_pdi"] = D.moments(TC, TAU_END, n, rule, frozen=True)["pdi"]
    C["b0_X_end"] = m["b0"]["X"]
    C["b0_mun"], C["b0_muw"], C["b0_pdi"] = m["b0"]["mun"], m["b0"]["muw"], m["b0"]["pdi"]
    C["b0_frozen_pdi"] = D.moments(B0, TAU_END, n, rule, frozen=True)["pdi"]
    C["b0_pdi_lch"] = float(cf.g9_pdi(B0["kap"], TAU_END))
    t = single_root(lambda t_: D.moments(B0, t_, n, rule)["pdi"] - UPPER_HALF, 0.05, TAU_END, n_scan=64)
    C["b0_tau_star"], C["b0_X_star"] = t, 1.0 - math.exp(2.0 * B0["kap"] * (math.exp(-0.5 * t) - 1.0))
    C["b1_mun"], C["b1_pdi"] = m["b1"]["mun"], m["b1"]["pdi"]
    return C


def roots_study(half=0.5, drop_f1=False):
    """The two roots that bound the band: the low edge at Ray's printed precision and the switch of the minimum over beta."""
    out = {}
    for name, f, lo, hi in (
            ("r3_alpha_c", lambda al: cf.pdi_inst(al, 1.0, half, drop_f1) - LOWER, 0.5, 0.999),
            ("r3_alpha_s", lambda al: cf.pdi_inst(al, 0.0, half, drop_f1) - cf.pdi_inst(al, 1.0, half, drop_f1), 0.2, 0.99)):
        try:
            out[name] = single_root(f, lo, hi, n_scan=64)
        except ValueError:
            out[name] = float("nan")
    return out


def inst_study(half=0.5, drop_f1=False, mu_w_printed=False):
    """Numbers of the polymer formed at one instant, alpha = 0.999."""
    p = {b: cf.pdi_inst(ALPHA_INST, b, half, drop_f1) for b in (0.0, 0.5, 1.0)}
    return {"r3_pdi_b0": p[0.0], "r3_pdi_b05": p[0.5], "r3_pdi_b1": p[1.0],
            "r1_eq216_gap": float(PR.loc["N2_eq216", "printed"]) - p[1.0],
            "r1_m2_growing_pdi": cf.growing_pdi(ALPHA_INST, mu_w_printed)}


def lch_study(half=0.5, drop_f1=False):
    """Long-chain limit at beta = 0.5 by exact rationals, its slope, and the verdict on the two readings of 'depending on'."""
    lim, slope = cf.lch_limit_and_slope(0.5, half=half, drop_f1=drop_f1)
    gap = lim - blend(0.5)
    closed = abs(lim - (2.0 - 0.5**2 / 2.0))
    gap_events = lim - (2.0 - 0.5 / 3.0)  # the linear blend at e = b/(2-b) = 1/3, the share of termination events
    return {"r3_lch_limit": lim, "r3_lch_slope": slope, "r3_quad_gap": gap, "r3_quad_gap_events": gap_events, "r3_lch_closed_gap": closed,
            "verdict_quadratic": "QUADRATIC" if closed <= 1e-9 and gap >= 0.05 else "NOT DECIDED", "_margin": gap - 0.05}


def band_study(alpha_c, half=0.5, drop_f1=False, two_level=False):
    """PDI_inst on the 400 x 1001 grid: count at or above 2, margin to 2, count below the printed low edge for alpha >= alpha_c."""
    alpha = 1.0 - EPS_GRID
    F = cf.pdi_inst(alpha[:, None], BETA_GRID[None, :], half, drop_f1)
    jmax = F.argmax(axis=1)
    refined = np.empty(alpha.size)
    for i, (al, j) in enumerate(zip(alpha, jmax)):       # bounded maximisation over beta, refined from the scan
        lo, hi = BETA_GRID[max(j - 1, 0)], BETA_GRID[min(j + 1, BETA_GRID.size - 1)]
        res = minimize_scalar(lambda b_, al=al: -cf.pdi_inst(al, b_, half, drop_f1), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-12})
        refined[i] = max(-res.fun, F[i, j])
    vals = F.ravel()
    if two_level:           # accumulated polymer from two constant conditions, half the monomer at each: not one instant
        vals = np.append(vals, cf.two_level_pdi(0.999, 0.99))
    top = max(vals.max(), refined.max())
    low = F[alpha >= alpha_c].ravel()
    alpha_s = 2.0 - math.sqrt(2.0)
    interior = int(sum(1 for i in np.flatnonzero(alpha > alpha_s) if F[i].argmin() != BETA_GRID.size - 1))
    label = "BAND HOLDS" if (np.sum(vals >= UPPER_PRINTED) == 0 and np.sum(low < LOWER) == 0) else "BAND BROKEN"
    return {"r3_count_ge2": int(np.sum(vals >= UPPER_PRINTED)), "r3_max_gap_to_2": UPPER_PRINTED - top,
            "r3_lower_count": int(np.sum(low < LOWER)), "verdict_band": label, "_vals": vals, "_low": low,
            "_interior": interior, "_F": F, "_alpha": alpha,
            "r3_g7_gap": float(np.max(np.abs(F / cf.pdi_g7(EPS_GRID[:, None], BETA_GRID[None, :]) - 1.0)))}


def batch_study(half=0.5, drop_f1=False, frozen=False, q_b1=1.0, rule="simpson", n=N_PROD):
    """Accumulated dead polymer of the three batches, their frozen counterparts, the B1 maximum, the monomer balance and two verdicts."""
    kw = dict(half=half, drop_f1=drop_f1, rule=rule, n=n)
    par1 = dict(B0, q=q_b1)
    r = {nm: D.moments(par, TAU_END, frozen=frozen, **kw) for nm, par in (("tc", TC), ("b0", B0), ("b1", par1))}
    fr = {nm: D.moments(par, TAU_END, frozen=True, **kw)["pdi"] for nm, par in (("tc", TC), ("b0", B0))}
    taus = np.linspace(0.05, TAU_END, 64)
    pdi1 = lambda t: D.moments(par1, t, frozen=frozen, **kw)["pdi"]
    v = np.array([pdi1(t) for t in taus])
    j = int(v.argmax())
    res = minimize_scalar(lambda t: -pdi1(t), bounds=(taus[max(j - 1, 0)], taus[min(j + 1, taus.size - 1)]), method="bounded",
                          options={"xatol": 1e-10})
    b1_max = max(v[j], -res.fun)
    lifts = r["b0"]["pdi"] >= UPPER_HALF and fr["b0"] < UPPER_PRINTED
    return {"r4_b0_pdi": r["b0"]["pdi"], "r4_b0_kap1_pdi": D.moments(dict(B0, kap=TC["kap"]), TAU_END, frozen=frozen, **kw)["pdi"], "r4_tc_pdi": r["tc"]["pdi"], "r4_b1_pdi": r["b1"]["pdi"],
            "r4_b0_frozen": fr["b0"], "r4_tc_frozen": fr["tc"], "r4_b1_max": b1_max,
            "verdict_drift": "DRIFT LIFTS" if lifts else "NO LIFT", "verdict_b1": "B1 INSIDE" if b1_max <= UPPER_HALF else "B1 OUTSIDE",
            "v7_balance_tc": r["tc"]["bal"], "v7_balance_b1": r["b1"]["bal"],
            "v7_balance_max": max(abs(r[k]["bal"]) for k in r), "v7_balance_b0": r["b0"]["bal"],
            "_margin_drift": min(r["b0"]["pdi"] - UPPER_HALF, UPPER_PRINTED - fr["b0"]),
            "_margin_b1": UPPER_HALF - b1_max, "_b1_argmax_tau": float(taus[j])}


def tau_study(half=0.5, drop_f1=False, drop_f1_route1=False):
    """Time at which the accumulated polydispersity of B0 reaches the high edge at Ray's printed precision, by two routes."""
    d1 = drop_f1 or drop_f1_route1
    t1 = single_root(lambda t: D.moments(B0, t, half=half, drop_f1=d1)["pdi"] - UPPER_HALF, 0.05, TAU_END, n_scan=64)
    X = 1.0 - math.exp(2.0 * B0["kap"] * (math.exp(-0.5 * t1) - 1.0))
    t2 = brentq(lambda t: D.moments_quad(B0, t, half=half, drop_f1=drop_f1)["pdi"] - UPPER_HALF, 0.05, TAU_END, xtol=1e-14)
    return {"r4_tau_star": t1, "r4_X_star": X, "r4_tau_gap": abs(t1 - t2)}


def g9_study(power=2):
    """The long-chain closed form G9 and the order at which the exact value approaches it in 1/nu0."""
    g9 = float(cf.g9_pdi(B0["kap"], TAU_END, power=power))
    gap = lambda nu: D.moments(dict(B0, nu0=nu), TAU_END)["pdi"] - g9
    oo = observed_orders(gap, (1e3, 1e4, 1e5, 1e6))
    g = np.array(oo["values"], dtype=float)
    rich = (10.0 * g[-1] - g[-2]) / 9.0          # order-1 Richardson of PDI in 1/nu0, minus G9
    orders = np.array(oo["orders"], dtype=float)
    dev = float(np.max(np.abs(orders - 1.0))) if np.all(np.isfinite(orders)) else float("nan")
    return {"r4_g9": g9, "r4_g9_order_dev": dev, "r4_g9_richardson_gap": abs(rich), "_orders": orders, "_gaps": g}


def r2_study(half_dist=0.5, drop_f1=False, include_n1=False, N=N_DIST, tail=True):
    """Moments by eqs 204-207 against the distribution of eq 198 summed over n = 2..N plus the closed-form tail."""
    out = {}
    for nm, par in CASES:
        ref = D.moments(par, TAU_END, drop_f1=drop_f1, include_n1=include_n1)
        Lref = np.array([ref["L0"], ref["L1"], ref["L2"]])
        d = D.distribution(par, TAU_END, N=N, half=half_dist, tail=tail)
        out[f"r2_gap_{nm}"] = float(np.max(np.abs(d["at"][N]["L"] / Lref - 1.0)))
    return out


def v1_study(half=0.5, drop_f1=False):
    """Frozen batch (constant conditions) against eqs 208-210: polydispersity, number average and M_n at n = 2, 500, 2000."""
    gaps = []
    ns = np.array([2, 500, 2000])
    for par in (TC, B0):
        s0 = D.state(0.0, par, frozen=True)
        al, be = float(s0["alpha"]), float(s0["beta"])
        m = D.moments(par, TAU_END, frozen=True, half=half, drop_f1=drop_f1)
        gaps += [m["pdi"] / cf.pdi_inst(al, be) - 1.0, m["mun"] / cf.dead_mun(al, be) - 1.0]
        Mn = D.distribution(par, TAU_END, N=2000, frozen=True)["Mn"][ns - 2]
        gaps += list(Mn / D.frozen_distribution(par, TAU_END, ns) - 1.0)
    return {"v1_frozen_gap": float(np.max(np.abs(gaps)))}


def orders_study(rule="simpson"):
    """Observed orders of the three moments, two chain-length averages and polydispersity of TC and B0 on the 64, 128, 256, 512 ladder, against the window [3.9, 4.1]."""
    orders = []
    for par in (TC, B0):
        for q in QS:
            orders += list(observed_orders(lambda n, par=par, q=q: D.moments(par, TAU_END, n, rule)[q], NS_LADDER)["orders"])
    o = np.array(orders, dtype=float)
    return {"v3_orders_inside": int(np.sum((o >= 3.9) & (o <= 4.1))), "_orders": o,
            "_margin": float(np.min(np.minimum(o - 3.9, 4.1 - o)))}


def roundoff_study(ns=NS_LADDER):
    """Finest difference of the ladder over the forward-minus-reversed summation difference (floored at machine epsilon)."""
    ratios = []
    for par in (TC, B0):
        for q in QS:
            a, b = (D.moments(par, TAU_END, n)[q] for n in ns[-2:])
            f, r = (D.moments(par, TAU_END, ns[-1], order=o)[q] for o in ("forward", "reverse"))
            ratios.append(abs(b - a) / max(abs(f - r), np.finfo(float).eps * abs(b)))
    return {"v3_roundoff_ratio": float(np.min(ratios))}


def v4_study(rule="simpson"):
    """Largest deviation from a check value, in units of that row's rtol."""
    table = load_data("check_values.csv", page=PAGE)
    C = check_dict(rule)
    return {"v4_check_ratio": float(max(abs(C[r.name] / r.value - 1.0) / r.rtol for r in table.itertuples()))}


def v5_study(tail=True):
    """Truncated eq 198 at N = 2000, 5000, 10000 plus the closed-form tail against the moment route, B0."""
    d = D.distribution(B0, TAU_END, N=10000, record=(2000, 5000), tail=tail)
    ref = D.moments(B0, TAU_END)
    Lref = np.array([ref["L0"], ref["L1"], ref["L2"]])
    return {"v5_tail_gap": float(max(np.max(np.abs(d["at"][N]["L"] / Lref - 1.0)) for N in (2000, 5000, 10000)))}


def v6_study(half=0.5, drop_f1=False, N=15000):
    """The scipy solve_ivp route (eq 198 for n = 2..N, the tail sums and the moments as one IVP) against the Simpson moments."""
    gaps = []
    for nm, par in CASES:
        ref = D.moments(par, TAU_END)
        Lref = np.array([ref["L0"], ref["L1"], ref["L2"]])
        v = D.ivp_route(par, TAU_END, N=N, half=half, drop_f1=drop_f1)
        gaps += [np.max(np.abs(v["L"] / Lref - 1.0)), np.max(np.abs((v["trunc"] + v["tail"]) / Lref - 1.0))]
    return {"v6_ivp_gap": float(max(gaps))}


def sympy_study(half=0.5):
    r = cf.sympy_checks(half)
    return {"r1_sympy_nonzero": r["nonzero"], "_total": r["total"], "_seconds": r["seconds"]}


# %% [markdown]
# **Check values.** The page's functions must reproduce every row of `data/check_values.csv` before the first claim is registered.

# %%
T_CHECK = time.time()
CHECK = check_dict()
CHECK_DEV = assert_check_values(CHECK, page=PAGE)
print(f"worst relative deviation from a check value (here {max(abs(v) for v in CHECK_DEV.values()):.1e}); "
      f"check values (here {time.time() - T_CHECK:.1f} s)")

# %% [markdown]
# ## Results
#
# ### R1. What Ray prints and does not, and the equations re-derived
#
# Sympy verifies eqs 192-194 from eqs 181 and 182 under the QSSA, and eqs 204 (with the missing plus sign restored), 205 and 207 from eq 203 with eq 193.
# The page's closed form G7 of eqs 208 and 209 and its long-chain limit are checked the same way. The misprints of eq 185, eq 200 and the long-chain equalities are tested by a number.

# %%
T_SYMPY = time.time()
S1 = sympy_study()
S_INST = inst_study()
print(f"sympy: {S1['_total'] - S1['r1_sympy_nonzero']} of {S1['_total']} residuals simplify to exactly 0 ({S1['r1_sympy_nonzero']} do not); "
      f"time (here {S1['_seconds']:.1f} s)")
mun_dead0, mun_grow = cf.dead_mun(ALPHA_INST, 0.0), 1.0 / (1.0 - ALPHA_INST)
say("- **M1 (eq 185 without the 1/2).** With eq 185 as printed the fractional excess of monomer units in dead polymer over converted monomer, "
    "$\\Lambda_1/X - 1$, is <<a:.3f>> at TC and <<b:.3f>> at B1, against <<c:.2e>> and <<d:.2e>> with the 1/2 (V7).",
    a=batch_study(half=1.0)["v7_balance_tc"], b=batch_study(half=1.0)["v7_balance_b1"], c=CHECK["tc_lam1_over_X_minus_1"],
    d=batch_study()["v7_balance_b1"])
say("- **M2 (eq 200 printed as lambda1/lambda0).** The growing polymer would have $\\mu_w/\\mu_n$ = <<a:.0f>> at every chain length; eq 201 gives <<b:.3f>> at "
    "$\\alpha$ = <<c:.3f>>.", a=cf.growing_pdi(ALPHA_INST, True), b=S_INST["r1_m2_growing_pdi"], c=ALPHA_INST)
say("- **M6 (eq 213 and the sentence after it as equalities; eq 216 exact with an approximate 1.5).** At $\\beta$ = 0 the dead number average at $\\alpha$ = <<c:.3f>> is <<a:.1f>> against the growing "
    "<<b:.1f>>, i.e. the growing value plus 1; at $\\beta$ = 1 eq 216's \"approximately 1.5\" is $\\mu_w/\\mu_n$ = <<d:.4f>>, "
    "<<e:.1e>> short of 1.5.", a=mun_dead0, b=mun_grow, c=ALPHA_INST, d=S_INST["r3_pdi_b1"], e=S_INST["r1_eq216_gap"])

# %% [markdown]
# ### R2. Ray's two routes agree, and why
#
# Under the QSSA the radical distribution (eq 194) is exact, so the dead-moment hierarchy is closed at every order. With the plus sign
# restored in eq 204, eqs 204-207 follow exactly from eq 198 under the stated hypotheses (QSSA, no transfer to polymer). No closure is involved. The moment route sums over
# chain length before integrating in time. The eq 198 route integrates each chain length up to $N$ before summing, then adds the closed-form geometric tail.

# %%
T_R2 = time.time()
KEEP = {}
S_R2 = r2_study()
for nm, par in CASES:
    KEEP[nm] = D.distribution(par, TAU_END, N=N_DIST)
    KEEP[nm + "_L1"] = D.moments(par, TAU_END)["L1"]
print("moment route against eq 198 summed over n = 2..%d plus the tail, largest relative gap over Lambda0, 1, 2 (bound 1e-12):" % N_DIST)
for nm, _ in CASES:
    print(f"  {nm.upper()}: {S_R2['r2_gap_' + nm]:.1e}")
print(f"route times (here {time.time() - T_R2:.1f} s)")

# %%
# Weight fraction n M_n / Lambda1 against n at tau = 2 for B0 and B1 and their frozen counterparts: Ray's Figs. 14-17 axes with CHOSEN groups, not a reproduction.
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
nn = np.arange(2, 3001)
for ax, (nm, par, ttl) in zip(axs, (("b0", B0, "B0: disproportionation only"), ("b1", B1, "B1: combination only"))):
    wf = KEEP[nm]["n"] * KEEP[nm]["Mn"] / KEEP[nm + "_L1"]
    ax.plot(KEEP[nm]["n"][:2999], wf[:2999] * 1e4, label="batch, tau = 2")
    fm = D.frozen_distribution(par, TAU_END, nn)
    ax.plot(nn, nn * fm / (fm * nn).sum() * 1e4, "--", label="frozen conditions")
    ax.set(xlabel="chain length n", title=ttl)
    ax.legend()
axs[0].set_ylabel("weight fraction x 1e4 (n M_n / Lambda1)")
fig.suptitle("Same axes as Ray's Figs. 14-17 with CHOSEN groups: not a reproduction", fontsize=9)
plt.tight_layout()
plt.show()
mu_b0 = D.moments(B0, TAU_END)
say("At $\\tau$ = <<t:.0f>> the B0 distribution has $\\mu_n$ = <<a:.1f>> and $\\mu_w$ = <<b:.1f>>; the frozen B0 distribution is the most probable "
    "distribution of eq 213 (with the exact exponent n - 2) at the initial $\\alpha$.", t=TAU_END, a=mu_b0["mun"], b=mu_b0["muw"])

# %% [markdown]
# ### R3. The band at constant conditions
#
# At constant conditions $\mu_w/\mu_n$ of the polymer formed at one instant depends on $\alpha$ and $\beta$ only (eqs 208 and 209 are homogeneous of degree 0 in
# the stopping rates). Ray's two end cases are $\beta = 0$ and $\beta = 1$; the question is the range in between and the chain-length dependence.
# **Rules fixed before the run** (thresholds from half a unit of the last printed digit): BAND HOLDS iff no grid point has $\mu_w/\mu_n \ge 2$ and none with
# $\alpha \ge \alpha_c$ falls below 1.45, where $\alpha_c$ is the root at which the pure-combination edge $1 + \alpha/2$ reaches 1.45;
# QUADRATIC iff the exact long-chain limit at $\beta = 0.5$ equals $2 - \beta^2/2$ to $10^{-9}$ and lies at least 0.05 above the linear blend of Ray's two printed
# edges (a comparison CHOSEN by this page: Ray writes "depending on the relative amounts" and proposes no blend).

# %%
T_R3 = time.time()
ROOTS = roots_study()
S_BAND = band_study(ROOTS["r3_alpha_c"])
S_LCH = lch_study()
assert S_BAND["_interior"] == 0, "an interior minimum over beta above alpha_s: G7 would be wrong"
n_grid = S_BAND["_F"].size
say("- Over the <<n:d>> grid points ($1-\\alpha$ from 1e-7 to 0.999, 1001 values of $\\beta$) **<<c:d>> of <<n:d>>** have $\\mu_w/\\mu_n \\ge$ <<u:.1f>>; "
    "the largest value, refined by bounded maximisation over $\\beta$ from the scan, lies <<g:.2e>> below <<u:.1f>> (the scan maximum is at $1-\\alpha$ = <<e:.1e>>, $\\beta$ = <<b:.1f>>, "
    "the ends of the grid). The same holds for every $\\alpha$ and $\\beta$, not only on the grid: $2 - \\mu_w/\\mu_n = N/(2(1-\\epsilon^2(1-\\beta))^2)$ with $\\epsilon = 1-\\alpha$, and $N$ is a quadratic in $\\beta$ with a "
    "positive leading coefficient and the discriminant $\\epsilon(\\epsilon - 24)(\\epsilon - 1)^4 < 0$ for $0 < \\epsilon < 1$ (sympy, R1), so $N > 0$ and the polydispersity stays below 2 at every chain length.",
    n=n_grid, c=S_BAND["r3_count_ge2"], u=UPPER_PRINTED, g=S_BAND["r3_max_gap_to_2"], e=EPS_GRID[np.unravel_index(S_BAND["_F"].argmax(), S_BAND["_F"].shape)[0]],
    b=BETA_GRID[np.unravel_index(S_BAND["_F"].argmax(), S_BAND["_F"].shape)[1]])
say("- The low edge at Ray's printed precision is reached at $\\alpha_c$ = <<a:.6f>> (growing $\\mu_n$ = <<m:.1f>>): **<<c:d>> of <<n:d>>** grid points with "
    "$\\alpha \\ge \\alpha_c$ fall below <<lo:.2f>>. The two pure-case curves cross at $\\alpha_s = 2 - \\sqrt{2}$ = <<s:.6f>>. Among the "
    "<<k:d>> sampled $\\alpha$ values above it, **<<i:d>>** have a grid minimum away from $\\beta$ = 1.",
    a=ROOTS["r3_alpha_c"], m=1.0 / (1.0 - ROOTS["r3_alpha_c"]), c=S_BAND["r3_lower_count"], n=S_BAND["_low"].size, lo=LOWER,
    s=ROOTS["r3_alpha_s"], i=S_BAND["_interior"], k=int(np.sum(S_BAND["_alpha"] > 2 - math.sqrt(2))))
say("- **Verdict: <<v:s>>** (smallest margin to a threshold <<m:.1e>>).", v=S_BAND["verdict_band"],
    m=min(S_BAND["r3_max_gap_to_2"], float(np.min(S_BAND["_low"]) - LOWER)))
say("- Long chains at $\\beta$ = 0.5: exact-rational extrapolation gives <<l:.6f>> at $1-\\alpha$ = 0 (difference from $2 - \\beta^2/2$: <<c:.1e>>, bound 1e-9), with slope <<s:.6f>> in $1-\\alpha$ "
    "(sympy series: $-(3 - 3\\beta/2 - \\beta^2)$); the linear blend of the two printed edges gives <<b:.3f>>, so the gap is <<g:.3f>> = <<h:.1f>> half units in $\\beta$, the share of growing chains stopped by combination (the CHOSEN abscissa). "
    "Counted as a share of termination events (a combination counted once, $e = \\beta/(2-\\beta)$ = 1/3) the same limit lies <<ge:.3f>> from its blend, inside half a unit. Of the two tested blends, only the one linear in $\\beta$ gives a gap of at least half a unit. "
    "**Verdict: <<v:s>>**.", l=S_LCH["r3_lch_limit"], c=S_LCH["r3_lch_closed_gap"], s=S_LCH["r3_lch_slope"], b=blend(0.5),
    g=S_LCH["r3_quad_gap"], h=S_LCH["r3_quad_gap"] / half_unit(PR.loc["N1_lower", "printed"]), ge=S_LCH["r3_quad_gap_events"], v=S_LCH["verdict_quadratic"])
say("- At $\\alpha$ = <<a:.3f>>: $\\mu_w/\\mu_n$ = <<p0:.6f>> at $\\beta$ = 0, <<p5:.6f>> at 0.5 and <<p1:.4f>> at 1 (growing polymer: <<g:.3f>>).",
    a=ALPHA_INST, p0=S_INST["r3_pdi_b0"], p5=S_INST["r3_pdi_b05"], p1=S_INST["r3_pdi_b1"], g=S_INST["r1_m2_growing_pdi"])
print(f"R3 (here {time.time() - T_R3:.1f} s)")

# %%
# Polydispersity of the polymer formed at one instant against beta at four chain lengths, with the long-chain limit, the linear blend and the printed band.
fig, ax = plt.subplots(figsize=(6.2, 4.0))
bb = np.linspace(0.0, 1.0, 201)
ax.axhspan(LOWER_PRINTED - half_unit(PR.loc["N1_lower", "printed"]), UPPER_PRINTED + half_unit(PR.loc["N1_upper", "printed"]), color="0.9",
           label="printed band with half units")
for mu in (10, 30, 100, 1000):
    ax.plot(bb, cf.pdi_inst(1.0 - 1.0 / mu, bb), label=f"growing $\\mu_n$ = {mu}")
ax.plot(bb, 2.0 - bb**2 / 2.0, "k", lw=1.2, label="long-chain limit $2 - \\beta^2/2$")
ax.plot(bb, blend(bb), "k--", lw=1.0, label="linear blend of the printed edges")
ax.set(xlabel="combination share of chain stopping $\\beta$", ylabel="$\\mu_w/\\mu_n$ of dead polymer formed at one instant", ylim=(1.35, 2.15))
ax.legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R4. Drift in a batch by Ray's equations, with groups chosen here
#
# The batch of eqs 195-197 depletes monomer and initiator. $\alpha$ drifts in the chosen batches, and $\beta$ drifts in TC. For the accumulated dead polymer Ray prints no polydispersity (his
# Figs. 14-17 show distributions only). Ray's own batches are the styrene cases of Figs. 14 to 17; this page does not compute their polydispersity. **Rules fixed before the run:** DRIFT LIFTS iff the accumulated polydispersity of B0 at $\tau_{end}$ is at least the upper edge
# at Ray's printed precision (2.05) while the frozen value (constant conditions at the initial state, eqs 208 and 209) is below 2; B1 INSIDE iff the largest accumulated polydispersity
# found by the B1 scan on $[0.05, \tau_{end}]$ and its local refinement is at most 2.05.

# %%
T_R4 = time.time()
S_B = batch_study()
S_T = tau_study()
S_G9 = g9_study()
say("- **B0** (no combination): accumulated $\\mu_w/\\mu_n$ = <<a:.6f>> at $\\tau$ = <<t:.0f>>, against <<f:.6f>> at frozen conditions: **<<v:s>>**, margin <<m:.4f>> "
    "(smallest of the distances to 2.05 and to 2). It crosses 2.05 at $\\tau^*$ = <<ts:.6f>> (monomer conversion <<xs:.6f>>), the single root detected by the Simpson-route scan on "
    "[0.05, 2]. The root from `brentq` on adaptive `quad` agrees to <<g:.1e>>.",
    a=S_B["r4_b0_pdi"], t=TAU_END, f=S_B["r4_b0_frozen"], v=S_B["verdict_drift"], m=S_B["_margin_drift"], ts=S_T["r4_tau_star"],
    xs=S_T["r4_X_star"], g=S_T["r4_tau_gap"])
say("- With $\\kappa$ = <<k1:.0f>> instead of <<k2:.0f>> and all else equal the B0 batch ends at <<a:.4f>>: above 2, but inside the band at Ray's printed precision. "
    "How far drift lifts the polydispersity depends on the chosen $\\kappa$.", k1=TC["kap"], k2=B0["kap"], a=S_B["r4_b0_kap1_pdi"])
say("- **B1** (combination only): accumulated $\\mu_w/\\mu_n$ = <<a:.6f>> at $\\tau$ = <<t:.0f>>. The largest value found by the scan on $[0.05, \\tau_{end}]$ and local refinement is <<mx:.6f>>, "
    "with the scan maximum at $\\tau$ = <<ta:.2f>>. **<<v:s>>**, margin <<m:.4f>>.",
    a=S_B["r4_b1_pdi"], t=TAU_END, ta=S_B["_b1_argmax_tau"], mx=S_B["r4_b1_max"], v=S_B["verdict_b1"], m=S_B["_margin_b1"])
say("- **TC** (every term active): accumulated <<a:.6f>>, frozen <<f:.6f>>.", a=S_B["r4_tc_pdi"], f=S_B["r4_tc_frozen"])
say("- **Long-chain closed form (G9)** for $q = 0$, $C_m = C_s = 0$: $2\\kappa^2(1-e^{-\\tau})\\int_0^\\tau m^2 d\\tau'/X^2$ = <<g:.6f>> at B0 (equal to "
    "$2\\langle\\nu\\rangle\\langle 1/\\nu\\rangle$ over the converted monomer, hence at least 2 by the Cauchy-Schwarz inequality, with equality only for constant $\\nu$). "
    "The observed orders of approach in $1/\\nu_0$ are <<o1:.4f>> and <<o2:.4f>> (printed; the claim is the Richardson gap) on $\\nu_0$ = 1e3, 1e4, 1e5, 1e6. The order-1 Richardson "
    "extrapolation is <<r:.1e>> from G9 (the claimed gap). **Hypotheses of the inequality:** $q = 0$, no transfer to monomer or solvent, and the long-chain limit; at finite $\\nu_0$ it is not a theorem.",
    g=S_G9["r4_g9"], o1=S_G9["_orders"][0], o2=S_G9["_orders"][1], r=S_G9["r4_g9_richardson_gap"])
print(f"R4 (here {time.time() - T_R4:.1f} s)")

# %%
# Accumulated polydispersity against tau with the printed band, the frozen values, G9 and tau*.
taus = np.linspace(0.02, TAU_END, 120)
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.axhspan(LOWER, UPPER_HALF, color="0.9", label="printed band with half units")
for (nm, par), col in zip(CASES, ("C0", "C1", "C2")):
    ax.plot(taus, [D.moments(par, t, n=512)["pdi"] for t in taus], color=col, label=f"{nm.upper()}")
    if nm != "b1":
        ax.axhline(S_B[f"r4_{nm}_frozen"], color=col, ls=":", lw=1)
ax.axhline(S_G9["r4_g9"], color="C1", ls="--", lw=1, label="G9 (long chains, B0)")
ax.plot([S_T["r4_tau_star"]], [UPPER_HALF], "ko", ms=4, label="$\\tau^*$ (B0 reaches 2.05)")
ax.set(xlabel="$\\tau = k_d t$", ylabel="accumulated $\\mu_w/\\mu_n$ of dead polymer", ylim=(1.4, 2.5))
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# Each check could fail; the number is printed and every one is a claim with a break row.
#
# - **V1** frozen TC and B0 against eqs 208-210 ($\mu_n$, $\mu_w/\mu_n$ and $M_n$ at $n$ = 2, 500, 2000);
# - **V2** the sympy re-derivations of R1;
# - **V3** the orders of the Simpson ladder on 64, 128, 256, 512 intervals for the three moments, two chain-length averages and polydispersity of TC and B0, against the window [3.9, 4.1] fixed before the
#   run and applied to each order (a miss is recorded, never re-windowed), and a round-off companion (forward minus reversed summation at the finest level);
# - **V4** reproduction of the check values, using the production Simpson rule for the time-integrated quantities;
# - **V5** the closed-form tail of the truncated distribution;
# - **V6** the `solve_ivp` route;
# - **V7** the monomer balance $\Lambda_1/X - 1$ with $\Lambda_1$ the monomer units in dead polymer per initial monomer and $X$ eq 197's conversion.

# %%
T_VAL = time.time()
S_V1 = v1_study()
S_V3 = orders_study()
S_V3R = roundoff_study()
S_V5 = v5_study()
S_V6 = v6_study()
print(f"V1: largest relative gap to eqs 208-210 (here {S_V1['v1_frozen_gap']:.1e}; bound 1e-12)")
o = S_V3["_orders"]
print(f"V3: {S_V3['v3_orders_inside']} of {o.size} observed orders inside [3.9, 4.1]; range {o.min():.4f} to {o.max():.4f}; smallest distance to a window edge {S_V3['_margin']:.3f}")
print(f"V3 round-off companion: finest difference over the summation-order difference, smallest ratio (here {S_V3R['v3_roundoff_ratio']:.1e}; at least 100)")
print(f"V4: largest deviation from a check value in units of its rtol (here {max(abs(CHECK_DEV[k]) / float(r) for k, r in zip(load_data('check_values.csv', page=PAGE).name, load_data('check_values.csv', page=PAGE).rtol)):.2e}; at most 1)")
print(f"V5: tail closed form against the truncated gap at N = 2000, 5000, 10000, B0 (here {S_V5['v5_tail_gap']:.1e}; bound 1e-15)")
print(f"V6: solve_ivp route against the Simpson moments (here {S_V6['v6_ivp_gap']:.1e}; bound 1e-9)")
say("V7: $\\Lambda_1/X - 1$ = <<a:.2e>> (TC), <<b:.2e>> (B0), <<c:.2e>> (B1). The chosen bound is 0.01 = 10/$\\nu_0$. The residual compares the dead polymer counted from $n=2$ "
    "with the conversion from eq 196, which drops monomer consumed by initiation and transfer.", a=S_B["v7_balance_tc"], b=S_B["v7_balance_b0"], c=S_B["v7_balance_b1"])
print(f"validation (here {time.time() - T_VAL:.1f} s)")

# %%
# The G4 identity a + b = m (1/alpha - 1) at the Simpson nodes of every case (an identity of the page's groups, named structural), and eq 200's growing mu_n.
tau_n, _ = D.nodes(N_PROD, TAU_END)
G4 = max(float(np.max(np.abs(s_["a"] + s_["b"] - s_["m"] * (1.0 / s_["alpha"] - 1.0)))) for s_ in (D.state(tau_n, par) for _, par in CASES))
M6 = abs(cf.dead_mun(ALPHA_INST, 0.0) - (1.0 / (1.0 - ALPHA_INST) + 1.0))
print(f"G4 identity, largest residual over the nodes (here {G4:.1e}); dead minus growing number average at beta = 0 less 1 (here {M6:.1e})")

# %% [markdown]
# **What the page does not claim.** Anything about styrene or Hamielec's model (no constant is printed; the groups are CHOSEN and B1 is not styrene); that Figs. 14 to 17
# are reproduced (only the same axes, with CHOSEN groups); that the QSSA or the LCH hold (Ray asserts them, the QSSA by citation; page J5.3 tests a QSSA); anything about
# continuous, segregated or micromixed reactors; the gel effect (page J5.3); the most probable distribution as a topic (catalogue number J5.2, no page yet); that measured polydispersities above 2 come from
# drift in practice: only that in Ray's equations constant conditions cannot exceed 2 and an isothermal batch by his equations can, for the chosen groups; the Cauchy-Schwarz inequality without
# its hypotheses ($q = 0$, no transfer, long chains); that a closure is used or needed; molar masses.

# %% [markdown]
# ## Claims and the break table
#
# The reported results marked in the README and metadata are checked against claims. Each nonstructural claim fails under at least one break-table row. A row injects one defect
# through a call argument (the same function the claim uses) and reruns the studies that use it. Rows that act on one route only are named so; the other routes
# are unchanged. A claim no row can move is named structural.

# %%
# Register every claim (docs/claims-design.md): values, bounds with a basis, counts and labels with margins.
V = {}
for d_ in (S_INST, S_BAND, S_LCH, S_B, S_T, S_G9, S_R2, S_V1, S_V3, S_V3R, S_V5, S_V6, S1):
    V.update({k_: v_ for k_, v_ in d_.items() if not k_.startswith("_")})
V["r3_alpha_c"], V["r3_alpha_s"] = ROOTS["r3_alpha_c"], ROOTS["r3_alpha_s"]
V["v4_check_ratio"] = float(max(abs(CHECK_DEV[r.name]) / r.rtol for r in load_data("check_values.csv", page=PAGE).itertuples()))
RT = 1e-6

claims.exact("r1_sympy_nonzero", V["r1_sympy_nonzero"])
claims.value("r1_m2_growing_pdi", V["r1_m2_growing_pdi"], rtol=RT)
claims.value("r1_eq216_gap", V["r1_eq216_gap"], rtol=1e-3)
claims.bound("r1_m6_identity", M6, max=1e-9, basis="identity", structural=True)
claims.bound("g4_identity", G4, max=1e-15, basis="identity", structural=True)
for nm, _ in CASES:
    claims.bound(f"r2_gap_{nm}", V[f"r2_gap_{nm}"], max=1e-12, basis="tolerance",
                 note="two quadratures summed in opposite orders on the same nodes; round-off of 45000 chain lengths")
claims.count("r3_count_ge2", S_BAND["_vals"], UPPER_PRINTED, min_margin=5e-8)
claims.value("r3_max_gap_to_2", V["r3_max_gap_to_2"], rtol=1e-3)
claims.count("r3_lower_count", S_BAND["_low"], LOWER, min_margin=1e-5, above=False)
claims.exact("verdict_band", V["verdict_band"], margin=min(V["r3_max_gap_to_2"], float(np.min(S_BAND["_low"]) - LOWER)), min_margin=1e-8)
claims.value("r3_alpha_c", V["r3_alpha_c"], rtol=1e-9)
claims.value("r3_alpha_s", V["r3_alpha_s"], rtol=1e-9)
claims.value("r3_lch_limit", V["r3_lch_limit"], rtol=1e-9)
claims.value("r3_lch_slope", V["r3_lch_slope"], rtol=1e-6)
claims.value("r3_quad_gap", V["r3_quad_gap"], rtol=1e-6)
claims.value("r3_quad_gap_events", V["r3_quad_gap_events"], rtol=1e-6)
claims.exact("r3_grid_total", int(n_grid), structural=True, note="400 values of 1 - alpha times 1001 values of beta: the size of the grid, set by the grid definition")
claims.exact("r3_lower_total", int(S_BAND["_low"].size), structural=True, note="343 grid values of alpha at or above alpha_c times 1001 values of beta")
claims.bound("r3_lch_closed_gap", V["r3_lch_closed_gap"], max=1e-9, basis="tolerance", note="exact rational arithmetic, cubic extrapolation from 1e-6 to 4e-6")
claims.exact("verdict_quadratic", V["verdict_quadratic"], margin=S_LCH["_margin"], min_margin=0.01)
claims.bound("r3_g7_gap", V["r3_g7_gap"], max=1e-12, basis="tolerance", note="closed form G7 against eqs 208 and 209 on the 400 x 1001 grid, relative")
for tag in ("b0", "b05", "b1"):
    claims.value(f"r3_pdi_{tag}", V[f"r3_pdi_{tag}"], rtol=RT)
for k_ in ("r4_b0_pdi", "r4_b0_kap1_pdi", "r4_tc_pdi", "r4_b1_pdi", "r4_b0_frozen", "r4_tc_frozen", "r4_b1_max", "r4_tau_star", "r4_X_star", "r4_g9"):
    claims.value(k_, V[k_], rtol=RT)
claims.exact("verdict_drift", V["verdict_drift"], margin=S_B["_margin_drift"], min_margin=1e-3)
claims.exact("verdict_b1", V["verdict_b1"], margin=S_B["_margin_b1"], min_margin=0.05)
claims.bound("r4_tau_gap", V["r4_tau_gap"], max=1e-9, basis="tolerance", note="root of Simpson n = 2048 against brentq on adaptive quad")
claims.bound("r4_g9_richardson_gap", V["r4_g9_richardson_gap"], max=5e-9, basis="theory", note="order-1 Richardson of the 1/nu0 ladder leaves O(1/nu0^2)")
claims.bound("v1_frozen_gap", V["v1_frozen_gap"], max=1e-12, basis="tolerance", note="constant integrand: Simpson is exact to round-off")
claims.exact("v3_orders_inside", V["v3_orders_inside"], margin=S_V3["_margin"], min_margin=0.05)
claims.exact("v3_orders_total", int(S_V3["_orders"].size), structural=True, note="2 cases x 6 averages x 2 orders of the four-level ladder")
claims.bound("v3_roundoff_ratio", V["v3_roundoff_ratio"], min=100.0, basis="chosen",
             note="the finest ladder difference must exceed the forward-minus-reversed summation difference by 100 (floored at machine epsilon)")
claims.bound("v4_check_ratio", V["v4_check_ratio"], max=1.0, basis="tolerance", note="largest |deviation| / rtol over the 42 check values")
claims.bound("v5_tail_gap", V["v5_tail_gap"], max=1e-15, basis="tolerance", note="relative to the moment, three moments, N = 2000, 5000, 10000")
claims.bound("v6_ivp_gap", V["v6_ivp_gap"], max=1e-9, basis="tolerance", note="solve_ivp DOP853 rtol 1e-12 against Simpson n = 2048")
claims.value("v7_balance_tc", V["v7_balance_tc"], rtol=RT)
claims.value("v7_balance_b1", V["v7_balance_b1"], rtol=RT)
claims.bound("v7_balance_max", V["v7_balance_max"], max=0.01, basis="chosen", note="10/nu0: the O(1/nu) inconsistency of eq 196 (monomer consumed by initiation and transfer is dropped)")

# %%
# The break table: each row injects one defect through a call argument and reruns the studies that use it.
ALPHA_C0 = ROOTS["r3_alpha_c"]
DEFECTS = [
    ("eq 185 as printed in every function: the combination term without the 1/2 (half = 1)",
     [lambda: sympy_study(half=1.0), lambda: lch_study(half=1.0), lambda: inst_study(half=1.0),
      lambda: {"r3_g7_gap": band_study(ALPHA_C0, half=1.0)["r3_g7_gap"]}, lambda: batch_study(half=1.0)]),
    ("eq 206 without dF/ds in every function (drop_f1)",
     [lambda: inst_study(drop_f1=True), lambda: lch_study(drop_f1=True), lambda: roots_study(drop_f1=True), lambda: batch_study(drop_f1=True),
      lambda: tau_study(drop_f1=True), lambda: {"r3_g7_gap": band_study(ALPHA_C0, drop_f1=True)["r3_g7_gap"]}]),
    ("eq 206 without dF/ds in the grid only, alpha_c from the undefected root",
     [lambda: {k: v for k, v in band_study(ALPHA_C0, drop_f1=True).items() if k != "r3_g7_gap"}]),
    ("eq 198 route with the combination term unhalved (half = 1); other routes unchanged",
     [lambda: r2_study(half_dist=1.0), lambda: v6_study(half=1.0)]),
    ("moment route with eq 206 without dF/ds; other routes unchanged",
     [lambda: r2_study(drop_f1=True), lambda: v1_study(drop_f1=True), lambda: v6_study(drop_f1=True)]),
    ("moment route counting dead polymer of length one (include_n1); other routes unchanged", [lambda: r2_study(include_n1=True)]),
    ("eq 198 truncated without the closed-form tail (r2 at N = 5000)", [lambda: r2_study(N=5000, tail=False), lambda: v5_study(tail=False)]),
    ("trapezoid rule instead of Simpson", [lambda: orders_study(rule="trapezoid"), lambda: v4_study(rule="trapezoid")]),
    ("constant conditions in the batches (frozen)", [lambda: batch_study(frozen=True)]),
    ("B1 run with q = 0 (the B0 groups)", [lambda: batch_study(q_b1=0.0)]),
    ("G9 with the monomer fraction to the first power (power = 1)", [lambda: g9_study(power=1)]),
    ("two constant conditions mixed in one dead polymer (alpha 0.999 and 0.99, half the monomer each)",
     [lambda: {k: v for k, v in band_study(ALPHA_C0, two_level=True).items() if k != "r3_g7_gap"}]),
    ("eq 200 as printed (mu_w = lambda1/lambda0)", [lambda: inst_study(mu_w_printed=True)]),
    ("round-off companion on a 16384, 32768, 65536 ladder", [lambda: roundoff_study(ns=(16384, 32768, 65536))]),
    ("tau* with eq 206 without dF/ds in the Simpson route only", [lambda: tau_study(drop_f1_route1=True)]),
]


def run_row(parts):
    out, err = {}, []
    for fn in parts:
        try:
            with np.errstate(all="ignore"):
                out.update(fn())
        except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as e_:
            err.append(f"{type(e_).__name__}: {str(e_)[:80]}")
    return out, err


claims.define_rows([r_ for r_, _ in DEFECTS])
T_BREAK = time.time()
BREAK = []
for row, parts in DEFECTS:
    Mb, err = run_row(parts)
    for name, val in Mb.items():
        if name.startswith("_") or name not in claims.metrics or claims.metrics[name].get("structural"):
            continue
        BREAK.append((row, name, claims.breaks(row, name, val)))
    if err:
        print(f"  row '{row[:50]}' raised: {'; '.join(err)}")
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
T_BREAK = time.time() - T_BREAK

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, c_))
print(f"{'injected defect':<70} {'recorded':>8} {'failed':>7}  claims failed")
for r_, _ in DEFECTS:
    got = by_row.get(r_, [])
    print(f"{r_[:70]:<70} {len(got):8d} {sum(c_ for _, c_ in got):7d}  {', '.join(m_ for m_, c_ in got if c_)}")
_caught = {m_ for _, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims failed by at least one row; open: {', '.join(_open) or 'none'}")
print("claims no row can move (structural): " + ", ".join(k_ for k_, c_ in claims.metrics.items() if c_.get("structural")))
print(f"break table (here {T_BREAK:.0f} s); total run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# **Nothing to the solve.** The QSSA makes every right-hand side an explicit function of time, so the "initial value problem" is a quadrature, done by composite Simpson
# (CHOSEN for a clean fourth order) and checked by `scipy.integrate.quad` and `solve_ivp`. pymrm contributes the checks: `pymrm.checks.find_roots` (through page J5.3's
# `single_root`, which raises unless exactly one root is found) locates the band edge $\alpha_c$, the switch $\alpha_s$ and the crossing time $\tau^*$, and
# `pymrm.checks.observed_orders` gives the Simpson orders and the order in $1/\nu_0$ at which the exact value approaches the long-chain form. What the page adds to
# Ray is the quotient of his eqs 208 and 209 written as one formula in $\beta$ and chain length, the proof that it stays below 2, and the accumulated
# polydispersity of batches whose groups this page chose. Whether these results are already in the literature was not checked; Ray (p. 5) points to Bamford
# et al. (1958) and Peebles (1971) for compiled distributions, not consulted here.

# %% [markdown]
# ## Reuse
#
# `model.py` holds Ray's moment equations for any set of the groups $\nu_0, \kappa, C_m, C_s, q$ (`moments`, `distribution`, `ivp_route`) and the tail of the
# distribution beyond the last chain length (`geometric_tail`); `closed_form.py` holds the constant-condition averages and the exact long-chain limit. To adapt: pass other groups, or compute them from a rate-constant set
# (page J5.3 prints PMMA constants, and Ray attributes the mechanism to Hamielec, Hodgins and Tebbens (1967), not consulted here; whether that paper prints the constants behind Figs. 14 to 17 is not checked). The QSSA and the LCH are inherited.
#
# - Page J5.3's system drops the QSSA for the growing chains and has the gel effect: use it where those matter. It keeps the LCH in its monomer balance and has
#   no chain transfer, so it does not help for short chains.
# - For short chains, put the monomer used by initiation and by transfer to monomer back into the balance (Ray's eq 184). The monomer fraction is then a
#   numerical solution instead of eq 197: change `m` in `state` and `X` in `moments`, which both use eq 197. Stop before the monomer runs out: under eq 186
#   initiation goes on at a rate that does not depend on the monomer left.
# - `moments` returns as `bal` the monomer units in the dead chains divided by the converted monomer, less 1. With eq 184 in both places it goes to zero when
#   the dead chains of length one are counted too (`include_n1=True`; Ray's sums start at $n = 2$) and there is no transfer to solvent, which in Ray's eq 178
#   starts a chain of length one without using a monomer.
# - The termination constants here are defined by a radical loss of $(k_{tc}+k_{td})P^2$ (eq 183); double a tabulated value that is defined by $2k_tP^2$.
#
# Related pages: `J5.3` (bulk kinetics and the gel effect, imported for `single_root`) and `J5.6` (emulsion). [`J5.7`](../J5.7-wulkow-chain-length-closure/) treats the full distribution by a
# population balance. The catalogue number `J5.2` (the most probable distribution) has no page yet.
#
# ## References
#
# Ray, W. H. (1972). *On the mathematical modeling of polymerization reactors.* Journal of Macromolecular Science, Part C: Reviews in Macromolecular Chemistry
# **8**(1), 1-56, doi 10.1080/15321797208068168. Section V.C read from the page images; Fig. 14-17 legends not used.
#
# Not consulted: Hamielec, A. E., Hodgins, J. W. and Tebbens, K. (1967), AIChE J. 13, 1087 (the mechanism, as attributed by Ray; whether it prints the constants behind Figs. 14 to 17 is not checked); Flory (1936), J. Am. Chem. Soc. 58,
# 1877 (the most probable distribution); Ray (1969), Can. J. Chem. Eng. 47, 503 (the QSSA).

# %%
# Prose literals of README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r3_lch_limit": ["1.875"], "r3_grid_total": ["400400"], "r3_lch_slope": ["-2.000"], "r3_count_ge2": ["0"], "r3_max_gap_to_2": ["3.0e-07"],
    "r3_alpha_c": ["0.9000"], "r3_alpha_s": ["0.5858"], "r3_lower_count": ["0"], "r3_lower_total": ["343343"], "r4_b0_kap1_pdi": ["2.0158"], "r4_b0_pdi": ["2.35", "2.3526"], "r4_b0_frozen": ["1.9970"],
    "r4_tau_star": ["0.4440"], "r4_X_star": ["0.5491"], "r4_b1_pdi": ["1.7689"], "r4_tc_pdi": ["1.9438"], "r4_tc_frozen": ["1.9106"],
    "r3_pdi_b0": ["1.9970"], "r3_pdi_b05": ["1.8730"], "r3_pdi_b1": ["1.4995"], "r1_m2_growing_pdi": ["1.999"], "v3_orders_inside": ["24"],
    "v3_orders_total": ["24"], "v7_balance_tc": ["1.48e-03"], "v7_balance_b1": ["1.88e-03"], "r1_eq216_gap": ["5.0e-04"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says; total run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
