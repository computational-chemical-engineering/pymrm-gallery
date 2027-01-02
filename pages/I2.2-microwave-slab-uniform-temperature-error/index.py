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
# title: "Kriegsmann (1992): thermal runaway of a microwave-heated ceramic slab, and the error of taking its temperature as uniform"
# description: "A ceramic slab heated by a plane microwave has an S-shaped curve of temperature against power. The page solves heat conduction and the wave equation together and compares both critical powers with those of the model that takes the temperature as uniform."
# categories: [sec:I, struct:S3, tier:T2, data:tier6]
# date: 2027-01-01
# ---
#
# # Kriegsmann (1992): thermal runaway of a microwave-heated ceramic slab, and the error of taking its temperature as uniform
#
# **Catalog ID:** `I2.2` · **Structures:** `S3` · **Tier:** T2
#
# **Microwaves heat a ceramic slab until, at a certain power, its temperature jumps; it cools again only below a second, lower power. For a 1 cm slab
# with the constants of Gupta et al. (1999), a model that gives the whole slab one temperature puts the first power 4.9 % and the second 34 % too
# high.** The inside is hotter than the faces that lose the heat, and hotter ceramic absorbs more, so a slab with a temperature profile needs less
# power; at the second power, near 2200 K, radiation makes the difference large. Where radiation adds little to the heat loss, the second power can come
# out slightly too low instead, because hotter ceramic also weakens the wave. For these constants, dividing both powers by one plus a third of a Biot
# number that includes radiation leaves an error of at most 12 % between 0.1 and 8 cm; this compares two models and gives no design values.
#
# The *uniform model* is the one with a single temperature, the *full model* the one with a temperature profile. The **excess** is the power of the uniform model over that of the full model, minus one.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I2.2-microwave-slab-uniform-temperature-error"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix,
# newton and checks.find_roots; here checks.check_jacobian and checks.observed_orders.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
from model import Slab, SlabModel, compare, scan_means

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    out = re.sub(r"<<([^<>]+)>>", fill, text)
    display(Markdown(out))


# %% [markdown]
# ## Background
#
# Microwaves heat a ceramic where the electric field of the wave is. Cold ceramic absorbs little; as it warms it absorbs more, so it warms
# faster. Turn the power up slowly and the temperature creeps up, until at some power the surface can no longer
# carry the heat away and the temperature jumps, for the 1 cm slab of this page by more than two thousand kelvin. That jump is **thermal
# runaway**. The hot slab stays hot when the power is then turned down, until a much lower power is reached. Drawn
# as temperature against power the steady states form an **S-shaped curve**, and its two bends, the
# **turning points**, are the two critical powers: the **upper power** (the cold slab runs
# away) and the **lower power** (the hot slab cools again). Gupta et al. call them ignition and extinction.
#
# The **skin depth** is the distance over which the wave dies out in the material. With an absorption that rises
# exponentially, less and less of the wave reaches the inside of hot ceramic, and that bends the curve back at the
# top (Kriegsmann, p. 1964).
#
# Kriegsmann explained the S with one equation for one temperature, in steady state in two papers of 1991 that he
# cites (not consulted) and in time in 1992. He took the slab to be nearly
# insulated, "(i.e., the Biot number is small)" (p. 1961). The **Biot number** compares how easily heat leaves
# the surface with how easily it flows through the solid; when it is small, the solid has nearly one
# temperature. He names the error of this step, "a correction of order $\alpha$", with $\alpha$ the Biot number, and
# leaves its size open: "we do not carry out this process here" (both p. 1963).
#
# Gupta, Midha, Balakotaiah and Economou (1999) solved heat conduction and the wave equation together for such a
# slab and printed all their constants. This page does the same and compares both powers with those of the uniform model.
# In `B1.1`, `D2.1` and `D2.4` the heat source that runs away is a chemical reaction; here it is a wave, which the
# temperature itself weakens. In `I1.11` an electric current heats a thin metal tube wall, and nothing runs away.

# %% [markdown]
# **Who did what.** Spotz, Skamser and Johnson (1995) calculated the critical temperature for runaway as a function of the Biot number, by finite differences where the temperature gradients are large (abstract; the paper was not read). Kriegsmann and
# Varatharajah (1993), cited through Gupta et al. (1999) and not consulted, belongs, like the work of Spotz et al., to the models that Gupta et al. describe as having a constant field and a temperature profile (p. 4659; they count Spotz et al. also among the models with uniform field and temperature). Gupta et al. solved the full problem and state that the lumped model is an approximation "only in the limiting case
# of very small (and perhaps unrealistic) values of slab thickness" (p. 4665). The error of the two critical powers as a number was not found in the papers read. Spotz et al. may contain it: according to the abstract they treat both the limit of small temperature gradients and the case with large ones.

# %% [markdown]
# ## The published model
#
# A plane wave comes from the left and meets a slab of thickness $d$. Distance $x$ is scaled with $d$, time $t$
# with $d^2$ over the thermal diffusivity, the temperature is $v = T/T_0 - 1$ with $T_0$ that of the surroundings,
# and $u$ is the (complex) electric field over that of the incoming wave. Kriegsmann's equations are
#
# $$u'' + k_1^2\,[1 + i\,\nu f(v)]\,u = 0, \qquad u' + i k u = 2 i k \ (x=0), \qquad u' - i k u = 0 \ (x=1)
#   \qquad \text{(Eqs. 4a to 4c)}$$
#
# $$v_t = v'' + a\,p\,f(v)\,|u|^2, \qquad -v' + a L(v) = 0 \ (x=0), \qquad v' + a L(v) = 0 \ (x=1)
#   \qquad \text{(Eqs. 5a, 5c, 5d)}$$
#
# - $k$ and $k_1$ are the wave numbers in air and in the slab times $d$; $\nu$ is the loss tangent at $T_0$, a
#   measure of how well the cold material absorbs.
# - $f(v)$ is the absorption relative to that at $T_0$: $f = e^{\chi v}$ (Eq. 14), or a law that levels off,
#   $f = 1 + \sigma_1 e^{-\chi/v}$ (Eq. 15).
# - $a L(v)$ is the heat loss of one face, $L = v + \gamma[(1+v)^4 - 1]$: convection plus radiation.
# - $p$ is the dimensionless power, half the printed $p$ (see below).
#
# **The uniform model.** With one temperature $v_0$ in the whole slab, and the exact field for that
# temperature (Eqs. 9a to 9e), the heat balance is (Eqs. 10 and 13)
#
# $$\frac{1}{a}\frac{dv_0}{dt} = -2L(v_0) + p\,f(v_0)\int_0^1|u_0|^2dx, \qquad
#   \text{steady:}\quad p = \frac{2L(v_0)}{f(v_0)\int_0^1|u_0|^2dx}.$$
#
# The thermal conductivity does not appear in it, as he notes (p. 1963).
#
# **The Biot number in the equations.** With $x = x'/d$, Eqs. 3b and 3c give the coefficient $hd/K$ in the surface conditions, whereas the paper defines $\alpha = hd/2K$ and writes Eqs. 5c and 5d with $\alpha$ (p. 1962). Its $\alpha$ times its
# $p = \sigma_0 d E_0^2/(T_0 h)$ does give the source of Eq. 3a, so only the surface conditions differ, by a factor of 2; which was meant is not said in the paper. This page uses $a = hd/K$, as Gupta et al. (1999, Eq. 3) do, and half the printed $p$, $\sigma_0 d E_0^2/(2 T_0 h)$;
# $\gamma$ contains the $T_0^3$ that the printed $\beta = sed/2K$ lacks. Eqs. 4 to 13 then stand as printed, and only the conversion to $h$, $K$ and field strength depends on this choice.
#
# **Power in units.** Gupta et al. give the *applied power* $P = \tfrac12\omega\epsilon_1E_0^2$ in kW per cm³, with
# $E_0$ the strength of the incoming field and $\epsilon_1$ the permittivity of the slab. It is not the heat
# released in the slab, as they note (p. 4661). With half the printed $p$, $P = p\,hT_0/(d\,\nu)$.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $d$, $h$, $K$ | thickness, heat-transfer coefficient, conductivity | `Slab.d`, `.h`, `.K` |
# | $a = hd/K$ | Biot number on the full thickness | `Slab.a` |
# | $\gamma$ | radiation over convection, $e\sigma T_0^3/h$ | `Slab.g` |
# | $p$ | dimensionless power, half the printed $p$ | `SlabModel`, last unknown |
# | $\nu$, $\chi$ | loss tangent at $T_0$, temperature exponent of the absorption | `Slab.tan_d`, `.chi` |
# | $f$, $L$ | absorption, heat loss of one face | `Slab.absorb`, `.loss` |
# | $Bi_s$ | Biot number on half the thickness and the slope of the whole heat loss | `Slab.biot` |

# %% [markdown]
# ## Parameters and assumptions
#
# Kriegsmann prints none of the constants behind his figures, so those figures are not reproduced here. The
# constants are those of Table I of Gupta et al. (p. 4661). That table names no material.
#
# Assumptions, taken over from both papers and shared by both models of this page: a plane wave, one face irradiated, both faces lose heat
# alike, constant $h$, $K$ and permittivity, black-body surroundings at $T_0$, no melting, no cavity. No comparison
# on this page tests them. Kriegsmann says of conductivity, density and heat capacity: "Although these
# parameters depend upon the temperature, T, they are assumed constant in the following analysis" (p. 1962).
#
# CHOSEN by this page: the thicknesses, the Arrhenius constants ($\sigma_1$ = 1000, $\chi$ = 10), the
# still-air value $h$ = 10 W/(m² K), the two powers of the run in time, and every threshold in the claims, set
# with the results known, so that passing them is no blind test.

# %%
TABLE_I = Slab(
    d=0.01,            # m, thickness (this page's main case; Fig. 1 of Gupta et al. has 0.04)
    h=170.0,           # W/(m2 K), Table I
    K=10.0,            # W/(m K), Table I
    emissivity=0.7,    # -, Table I
    eps_r=10.0,        # -, relative permittivity, Table I
    freq=2.45e9,       # Hz, Table I
    tan_d=0.0012,      # -, loss modulus at T0, Table I
    T0=300.0,          # K, Table I
    chi=1.0,           # -, temperature exponent of the loss modulus, Table I
)
ARRHENIUS = dict(law="arrhenius", chi=10.0, sigma1=1000.0)     # CHOSEN
print(f"1 cm slab: hd/K = {TABLE_I.a:.3f}, radiation group = {TABLE_I.g:.5f}, k = {TABLE_I.k:.4f}, "
      f"k1 = {TABLE_I.k1:.4f}")
print(f"1 kW/cm3 of applied power is an incident flux of {TABLE_I.flux_per_power:.1f} W/cm2")

# %% [markdown]
# ## The data
#
# Read from figures of Gupta et al.: Figs. 1 and 5 (temperature against power), Fig. 4 (both powers against
# thickness) and Fig. 8 (both powers of a 1 cm slab against the loss tangent). They are
# **points of computed curves, not measurements**: they test whether this page solves the same equations. The reading error is taken as half the width of the drawn line.
#
# Fig. 7 is not used as a test of the powers: the loops drawn in it correspond to about 2.0 kW/cm³ in Fig. 4 of the same paper, and the
# caption gives 2.5. We read the loop ends of Fig. 6 in
# the same way; in Fig. 4 they lie at 5.0 to 5.1 kW/cm³, as the caption of Fig. 6 says (5).
#
# Not read: the profiles of Figs. 2 and 3, Figs. 9 to 11 (another frequency and permittivity), and Figs. 12 and 13
# (absorption that does not depend on temperature).

# %%
points = load_data("gupta-1999-turning-points.csv", page=PAGE)
fig8 = load_data("gupta-1999-fig8.csv", page=PAGE)
fig7 = load_data("gupta-1999-fig7.csv", page=PAGE)
fig4_lower = load_data("gupta-1999-fig4-lower.csv", page=PAGE)
for name in ("gupta-1999-turning-points.csv", "gupta-1999-fig4-lower.csv", "gupta-1999-fig8.csv", "gupta-1999-fig7.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
print(f"{len(points)} points of Figs. 1, 4 and 5; {len(fig4_lower)} of the lower curve of Fig. 4; {len(fig8)} of Fig. 8; {len(fig7)} ends of the curves in Fig. 7")

# %% [markdown]
# ## PyMRM implementation
#
# `SlabModel` in `model.py` holds the full model on $n$ equal cells.
#
# - **Unknowns.** `c[n, 3]` = ($v$, Re $u$, Im $u$) in the cells, the same three on both faces, and the power $p$.
# - **Operators.** `construct_grad` and `construct_div` on axis 0, `nu=0` (flat slab), built once. The face values
#   enter as external unknowns (`shapes_d`), because the condition of the field couples Re $u$ and Im $u$:
#   with the outward normal $n$ both faces read $\partial u/\partial n - i k u$ = source, where the source is $-2ik$ at
#   the irradiated face and 0 at the back. The heat condition is $\partial v/\partial n + aL(v) = 0$ on both.
# - **Turning points.** There the temperature has no single value for a given power. The *mean temperature* is
#   pinned instead and the power is solved for. The last column of the inverse Jacobian gives $dp/d\bar v$; its root, found with
#   `checks.find_roots`, is the turning point.
# - **Newton** with the exact Jacobian, checked once below. Each solve raises when it does not converge.
# - **Grids.** Second order, so the values of two or more grids are extrapolated to zero cell size.
#
# The uniform model (`uniform_power`) is Eq. 13 with the integral of $|u_0|^2$ in closed form; its turning points
# are the roots of the analytic derivative of its logarithm.

# %%
probe = SlabModel(TABLE_I, 40)
state = probe.start(2.0)
state = state * (1 + 0.1 * np.sin(np.arange(state.size)))      # away from any solution
jac_check = check_jacobian(lambda x: probe.residual(x, mean=2.0), state)
print(f"exact Jacobian against central differences: ok = {jac_check['ok']}, below 1e-6 "
      f"(here {jac_check['max_rel_error']:.0e})")
assert jac_check["ok"]

# %% [markdown]
# **All solves of the page**: 33 thicknesses, the searches for the extremes between them (100 and 200 cells; the value
# is then computed again on 200, 400 and 800), and the cases with other constants.

# %%
FINE, KEYS = (200, 400, 800), ("up", "lo")
CM = 0.01

solved = {}          # slab: both models, for every slab on which the page compares them


def both(slab, *args, **kw):
    """``compare``, with the answer kept in ``solved`` for the counts."""
    solved[slab] = compare(slab, *args, **kw)
    return solved[slab]


# 1. Table I against thickness: 0.1 cm and 0.25 to 8 cm in steps of 0.25 cm
nodes = np.r_[0.1, 0.25 * np.arange(1, 33)] * CM
scan = M.ThicknessScan(TABLE_I)
table = {d: scan.add(d) for d in nodes}
solved.update({replace(TABLE_I, d=d): pair for d, pair in table.items()})
edge = {d: both(replace(TABLE_I, d=d * CM), (100, 200)) for d in (0.05, 8.25)}   # one step beyond

# 2. extremes along the thickness: bounded searches between neighbouring nodes
excess, left = (lambda c: c.excess), (lambda c: c.left)
found = {
    "up excess max": scan.extremes(nodes, excess, "up", 1),
    "up left max": scan.extremes(nodes, left, "up", 1),
    "up left min": scan.extremes(nodes, left, "up", -1),
    "lo excess max": scan.extremes(nodes, excess, "lo", 1),
    "lo left max": scan.extremes(nodes, left, "lo", 1),
    "lo left min": scan.extremes(nodes, left, "lo", -1),
}
locus = sorted(scan.extremes(nodes, lambda c: c.full, "up", 1)
               + scan.extremes(nodes, lambda c: c.full, "up", -1))


def fine(d):
    """Both models at thickness d (m), limit of three grids."""
    return both(replace(TABLE_I, d=d), FINE)


top = {}                                   # name: (thickness, value), the largest or smallest
for name, hits in found.items():
    sense = 1 if name.endswith("max") else -1
    d = max(hits, key=lambda h: sense * h[1])[0]
    key, what = name.split()[:2]
    top[name] = (d, getattr(fine(d)[key], what))
locus = [(d, fine(d)["up"].full) for d, _ in locus]
locus, not_read = locus[:8], locus[8:]       # Fig. 4 was read at the first eight

# 3. eight thicknesses on three grids, with a few readings of the states
readings = {"centre": lambda m, x: m.centre(x),
            "rise": lambda m, x: m.hottest(x)[0] - m.profile(x)[1][0],
            "absorbed": lambda m, x: m.wave_balance(x)[0],
            "not_lost": lambda m, x: m.wave_balance(x)[1]}
LADDER = (0.1, 0.5, 1, 2, 3, 4, 6, 8)
ladder = {d: both(replace(TABLE_I, d=d * CM), FINE, readings=readings) for d in LADDER}
one = ladder[1]


# 4. other constants
def case(**change):
    """Both models for Table I with some constants changed."""
    return both(replace(TABLE_I, **change))


CHIS = (1.5, 2.0, 3.0)
chi_cases = {c: case(chi=c) for c in CHIS}
no_radiation = case(d=1.25 * CM, emissivity=0.0)
no_radiation_1cm = case(emissivity=0.0)
rule_cases = {"chi = 3, 1.5 cm": case(d=1.5 * CM, chi=3.0),
              "emissivity 0, 1.25 cm": no_radiation,
              "chi = 0.7, 4 cm": case(d=4 * CM, chi=0.7),
              "chi = 0.6, 4 cm": case(d=4 * CM, chi=0.6),
              "emissivity 0.5, 1.5 cm": case(d=1.5 * CM, emissivity=0.5),
              "chi = 3, emissivity 0.2, 1.3 cm": case(d=1.3 * CM, chi=3.0, emissivity=0.2)}
still_air = case(h=10.0)
arrhenius = case(**ARRHENIUS)
bare = case(h=10.0, emissivity=0.0)
made_up = both(Slab(d=0.006, h=25.0, K=4.0, emissivity=0.85, eps_r=8.0, tan_d=0.003, chi=1.4, T0=298.0),
               means=scan_means(8.0))                       # the MADE-UP slab of section Reuse
thin = both(replace(TABLE_I, d=1e-4), means=scan_means(12.0))
even = {d: both(replace(TABLE_I, d=d, field="even", **ARRHENIUS)) for d in (1e-4, 2e-4)}
print(f"{len(table)} thicknesses; {sum(len(v) for v in scan.known.values())} turning points in the scan and its "
      f"searches; {len(LADDER)} thicknesses on three grids")

# %% [markdown]
# **Check values.** Two tables computed without pymrm and without this page's code are compared first: 182 rows from
# Chebyshev collocation and closed forms, and 18 rows, mostly from an independent shooting method. Five rows
# (`Bi_hd_over_K_1cm`, `R_radiation`, `k_1cm`, `k1_1cm` and the flux factor) check only that the constants were copied correctly.

# %%
def slope_biot_left(pair, slope):
    """Excess left at both powers when the Biot number uses another slope."""
    biot = {k: float(pair[k].row["models"][0].slab.biot(pair[k].v, slope)) for k in KEYS}
    return {k: (1 + pair[k].excess) / (1 + biot[k] / 3) - 1 for k in KEYS}


WORD = {"up": "ign", "lo": "ext"}
got = {"Bi_hd_over_K_1cm": TABLE_I.a, "R_radiation": TABLE_I.g, "k_1cm": TABLE_I.k, "k1_1cm": TABLE_I.k1,
       "flux_W_cm2_per_kW_cm3": TABLE_I.flux_per_power, "1cm_h10_convective_half_Bi": 10.0 * CM / 10.0 / 2}
for b in (0.1, 1, 10):
    got[f"fk_delta_c_Bi_{b}"], e = M.fk_critical(b)
    got[f"fk_err_over_Bi_{b}"] = e / b


def fk_infinite():
    """Insulating solid, perfectly cooled faces: 1/z = tanh z, and 1/(e delta)."""
    z = find_roots(lambda z: 1 / z - np.tanh(z), 0.5, 3.0, xtol=1e-14)["roots"]
    assert len(z) == 1
    delta = 2 * z[0]**2 / np.cosh(z[0])**2
    return delta, 1 / (np.e * delta)


def fk_biot_at(excess_wanted, half=1.0):
    """Biot number at which the closed slab has the given excess."""
    r = find_roots(lambda b: M.fk_critical(b, half)[1] - excess_wanted, 0.01, 1.0, xtol=1e-13)["roots"]
    assert len(r) == 1
    return r[0]


got["fk_delta_c_Bi_inf"], got["fk_err_over_Bi_inf"] = fk_infinite()
got["fk_Bi_err_5pct"], got["fk_Bi_err_10pct"] = fk_biot_at(0.05), fk_biot_at(0.10)
for d, mm in ((1e-4, "0.1"), (2e-4, "0.2")):
    for k in KEYS:
        got[f"arr_uniform_err_over_Bs_{WORD[k]}_d{mm}mm"] = even[d][k].excess / even[d][k].biot
for d in LADDER:
    for k in KEYS:
        c, tag = ladder[d][k], f"{d}cm_{WORD[k]}_"
        got.update({tag + "full_kW_cm3": c.full, tag + "lumped_kW_cm3": c.uniform,
                    tag + "full_vmean": c.row["mean"], tag + "lumped_v": c.v, tag + "Bi_slope": c.biot,
                    tag + "overestimate": c.excess, tag + "left_after_correction": c.left})
for k in KEYS:
    c, tag = one[k], f"1cm_{WORD[k]}_"
    got.update({tag + "full_flux_W_cm2": c.full * TABLE_I.flux_per_power,
                tag + "Tmean_K": 300 * (1 + c.row["mean"]), tag + "Tmax_minus_Tface0_K": 300 * float(c.row["rise"]),
                tag + "left_convective_Bi": slope_biot_left(one, "convection")[k],
                tag + "left_secant_Bi": slope_biot_left(one, "secant")[k],
                f"4cm_{WORD[k]}_center_theta": float(ladder[4][k].row["centre"]),
                f"1cm_h10_{WORD[k]}_overestimate": still_air[k].excess,
                f"1cm_h10_{WORD[k]}_Bi_slope": still_air[k].biot, f"1cm_h10_{WORD[k]}_left": still_air[k].left,
                f"1cm_arr_{WORD[k]}_overestimate": arrhenius[k].excess,
                f"1cm_arr_{WORD[k]}_left": arrhenius[k].left})
for name, tag in (("up excess max", "ign_overestimate_max"), ("up left max", "ign_left_max"),
                  ("up left min", "ign_left_min"), ("lo excess max", "ext_overestimate_max"),
                  ("lo left max", "ext_left_max"), ("lo left min", "ext_left_min")):
    got[f"scan_{tag}_at_cm"], got[f"scan_{tag}"] = top[name][0] / CM, top[name][1]
for i, (d, p) in enumerate(locus, 1):
    got[f"ignlocus_extreme_{i}_cm"], got[f"ignlocus_extreme_{i}_kW_cm3"] = d / CM, p
checked = assert_check_values(got, page=PAGE)

got2 = {}
for tag, pair in (("e0_1.25cm", no_radiation), ("chi1.5_1cm", chi_cases[1.5]), ("chi2_1cm", chi_cases[2.0]),
                  ("chi3_1cm", chi_cases[3.0])):
    for k, w in zip(KEYS, ("upper", "lower")):
        got2[f"{tag}_{w}_full"], got2[f"{tag}_{w}_uniform"] = pair[k].full, pair[k].uniform
for k, w in zip(KEYS, ("upper", "lower")):
    got2[f"thin_0.1mm_{w}_excess_over_Bi_s"] = thin[k].excess / thin[k].biot
checked2 = assert_check_values(got2, "check_values_plancheck.csv", page=PAGE)

# %% [markdown]
# ## Results
#
# ### The two curves of a 1 cm slab
#
# The curves differ in whether the temperature may vary over the thickness. The field is computed in full in both.

# %%
model_1cm = SlabModel(TABLE_I, 200)
v_line = np.r_[0.02, np.arange(0.05, 8.95, 0.05)]
states_1cm, _ = model_1cm.curve(v_line)
p_line = np.array([model_1cm.power(x) for x in states_1cm])
assert max(p_line[v_line < 3]) <= one["up"].full * 1.001      # the curve bends where the root says
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(M.uniform_power(TABLE_I, v_line), 300 * (1 + v_line), "--", color="C1", lw=2, label="uniform model")
ax.plot(p_line, 300 * (1 + v_line), "-", color="C0", lw=2, label="full model (mean temperature)")
for k, xt, yt, name in (("up", 20.4, 480, "runs away"), ("lo", 4.9, 2070, "cools again")):
    c = one[k]
    ax.plot(c.full, 300 * (1 + c.row["mean"]), "o", color="C0", ms=8)
    ax.plot(c.uniform, 300 * (1 + c.v), "s", color="C1", ms=8)
    ax.annotate(f"{name}:\nfull {c.full:.1f}, uniform {c.uniform:.1f}\n({100 * c.excess:.1f} % too high)",
                (c.uniform, 300 * (1 + c.v)), (xt, yt), fontsize=9)
ax.set(xlabel="applied power, kW/cm³", ylabel="temperature, K", xlim=(0, 28), ylim=(250, 3100),
       title="1 cm slab, constants of Gupta et al. (1999), Table I")
ax.legend(loc="center right")
plt.show()


def jump(slab, pair, v):
    """Mean temperatures (K) on both sides of the jump at the upper power, full model."""
    model = SlabModel(slab, 200)
    states, _ = model.curve(v)
    p = np.array([model.power(x) for x in states])
    hot = v > pair["lo"].row["mean"]
    if p[-1] < pair["up"].full:
        raise RuntimeError("the curve ends below the upper power")
    return slab.T0 * (1 + pair["up"].row["mean"]), slab.T0 * (1 + np.interp(pair["up"].full, p[hot], v[hot]))


T_before, T_after = jump(TABLE_I, one, v_line)
print(f"jump of the full model at its upper power: from {T_before:.0f} to {T_after:.0f} K (mean temperature)\n")
print(f"{'1 cm slab':28s}{'upper power':>14s}{'lower power':>14s}")
for label, f in (("full model, kW/cm3", lambda c: f"{c.full:.3f}"),
                 ("uniform model, kW/cm3", lambda c: f"{c.uniform:.3f}"),
                 ("difference, kW/cm3", lambda c: f"{c.uniform - c.full:.3f}"),
                 ("excess of the uniform model", lambda c: f"{100 * c.excess:.2f} %"),
                 ("T, uniform model, K", lambda c: f"{300 * (1 + c.v):.0f}"),
                 ("mean T, full model, K", lambda c: f"{300 * (1 + c.row['mean']):.0f}"),
                 ("hottest above front face, K", lambda c: f"{300 * float(c.row['rise']):.1f}"),
                 ("incident flux, full, W/cm2", lambda c: f"{c.full * TABLE_I.flux_per_power:.0f}"),
                 ("Bi_s", lambda c: f"{c.biot:.3f}")):
    print(f"{label:28s}{f(one['up']):>14s}{f(one['lo']):>14s}")

# %% [markdown]
# At the lower power this slab is at about 2200 K. Both papers say that a slab on the hot branch may melt (Kriegsmann p. 1964, Gupta p. 4661), and $h$, $K$ and the
# permittivity are taken as constant up to that temperature.
#
# ### How much of the 34 % belongs to these constants
#
# The excess at the lower power depends strongly on how steeply the absorption rises with temperature, because a
# steeper rise puts the lower power at a lower temperature, where radiation counts for less. Gupta et al. (p. 4664) already say that this
# steepness "determines the ignition and extinction temperatures".

# %%
print("chi   T at the lower power, K   Bi_s there   excess, upper power   excess, lower power")
for chi, pair in {1.0: one, **chi_cases}.items():
    print(f"{chi:3.1f}   {300 * (1 + pair['lo'].v):23.0f}   {pair['lo'].biot:10.2f}   {100 * pair['up'].excess:17.1f} %   {100 * pair['lo'].excess:17.1f} %")


say("The 34 % is this large because of radiation: without it the same slab has an excess of <<r:.1f>> % at the lower power.",
    r=100 * no_radiation_1cm["lo"].excess)


def small_biot_slab(a, field_slab=TABLE_I):
    """Table I field of a 1 cm slab with h d/K = a and radiation group 1 (beta = alpha)."""
    h = a * field_slab.K / field_slab.d
    return replace(field_slab, h=h, emissivity=h / (M.SIGMA_SB * field_slab.T0**3))


k92 = both(small_biot_slab(2e-4), (100, 200))                         # alpha = hd/2K = 1e-4
k92_half = both(small_biot_slab(1e-4), (100, 200))                    # 1e-4 read as hd/K
say("Kriegsmann gives far smaller Biot numbers as typical: \"Typical values for α and β of a ceramic slab are of the order of "
    "~0.0001\" (p. 1962, β being the radiation counterpart of α = hd/2K, which is <<a:.3f>> for Table I at 1 cm). With both at 0.0001 "
    "and the other constants those of the 1 cm slab, the excess is <<u:.1f>> % and <<l:.1f>> % (upper and lower power). The Biot number of the "
    "whole loss, $Bi_s$, is then <<bu:.3f>> and <<bl:.2f>>: radiation at the critical temperature, not convection, sets it. "
    "With 0.0001 read as hd/K the excess is about half, <<hu:.1f>> % and <<hl:.1f>> %.",
    a=TABLE_I.a / 2, u=100 * k92["up"].excess, l=100 * k92["lo"].excess, bu=k92["up"].biot, bl=k92["lo"].biot,
    hu=100 * k92_half["up"].excess, hl=100 * k92_half["lo"].excess)

# %% [markdown]
# ### The full model against the figures of Gupta et al.
#
# The last column is the other reading of the Biot number, a loss
# built with $hd/2K$, for the same four points.

# %%
def reading_gaps(loss_scale=1.0):
    """Model minus drawn power at the four turning points of Figs. 1 and 5."""
    rows = points[points.figure != 4]
    need = {(4, "up"): None, (4, "lo"): None, (2, "up"): None, (3, "up"): None}
    for d in (2, 3, 4):
        pair = compare(replace(TABLE_I, d=d * CM, loss_scale=loss_scale)) if loss_scale != 1 else ladder[d]
        for k in KEYS:
            if (d, k) in need:
                need[d, k] = pair[k]
    out = []
    for r in rows.itertuples():
        kind, d = r.point.split(" d=")
        c = need[int(d.split()[0]), "up" if kind == "ignition" else "lo"]
        out.append((r, c, c.full - r.power_kW_cm3))
    return out


fig15, fig15_half = reading_gaps(), reading_gaps(0.5)
print("figure  point                drawn   half line   full model   gap     uniform   loss with hd/2K")
for (r, c, gap), (_, c2, _) in zip(fig15, fig15_half):
    print(f"{r.figure:>6}  {r.point:18s} {r.power_kW_cm3:7.3f}  {r.half_line_width_kW_cm3:8.3f}  {c.full:10.3f}  "
          f"{gap:+.3f}  {c.uniform:8.3f}  {c2.full:12.3f}")
gap_over_line = [abs(g) / (2 * r.half_line_width_kW_cm3) for r, _, g in fig15]
gap_over_half = [2 * q for q in gap_over_line]

ext = points[points.figure == 4].reset_index(drop=True)
ext_model = np.array([p for _, p in locus])
ext_gap = ext_model - ext.power_kW_cm3.to_numpy()
ext_ratio = abs(ext_gap) / ext.half_line_width_kW_cm3.to_numpy()
print("\nFig. 4, extremes of the upper power against thickness")
print("drawn at cm   computed at cm   drawn   half line   full model   gap     gap/half line")
for r, (d, p), g, q in zip(ext.itertuples(), locus, ext_gap, ext_ratio):
    print(f"{r.ordinate:11.2f}   {d / CM:14.2f}   {r.power_kW_cm3:6.3f}  {r.half_line_width_kW_cm3:8.3f}  {p:10.3f}  "
          f"{g:+.3f}   {q:8.2f}")
print("computed extreme that was not read in Fig. 4: " + ", ".join(f"{p:.3f} kW/cm3 at {d / CM:.2f} cm" for d, p in not_read))
drawn_high = ext.power_kW_cm3.to_numpy() / ext_model - 1
low4 = [table[min(table, key=lambda d: abs(d - t * CM))]["lo"] for t in fig4_lower.thickness_cm]
gap4 = {m: max(abs(getattr(c, m) - q) for c, q in zip(low4, fig4_lower.power_kW_cm3)) for m in ("full", "uniform")}
print("\nFig. 4, lower power at " + ", ".join(f"{t:g}" for t in fig4_lower.thickness_cm) + " cm, kW/cm3: drawn "
      + ", ".join(f"{q:.2f}" for q in fig4_lower.power_kW_cm3) + f" (half line {fig4_lower.half_line_width_kW_cm3.max():.2f}); full model "
      + ", ".join(f"{c.full:.2f}" for c in low4) + "; uniform model " + ", ".join(f"{c.uniform:.2f}" for c in low4))


def fig8_pairs():
    """Both models at the loss tangents of Fig. 8."""
    return [(r, case(tan_d=r.tan_d0)["lo" if r.point.startswith("lower") else "up"])
            for r in fig8.itertuples()]


f8 = fig8_pairs()
print("\nFig. 8, 1 cm slab")
print("point   tan d0    drawn   half line   full model   gap      uniform")
for r, c in f8:
    print(f"{r.point.split()[0]:6s}  {r.tan_d0:.4f}  {r.power_kW_cm3:6.3f}  {r.half_line_width_kW_cm3:8.3f}  {c.full:10.3f}  "
          f"{c.full - r.power_kW_cm3:+.3f}   {c.uniform:8.3f}")
lower8 = [(r, c) for r, c in f8 if r.point.startswith("lower")]
upper8 = [(r, c) for r, c in f8 if r.point.startswith("upper")]
gap8 = max(abs(c.full - r.power_kW_cm3) for r, c in lower8)
gap8_uniform = max(abs(c.uniform - r.power_kW_cm3) for r, c in lower8)
gap8_up = max(abs(c.full - r.power_kW_cm3) / r.half_line_width_kW_cm3 for r, c in upper8)
at_12 = next((r, c) for r, c in lower8 if r.tan_d0 == 0.0012)

# %%
say("At <<k>> of the four turning points of Figs. 1 and 5 the gap is within half the width of the drawn line; at the upper power of 3 cm it is "
    "<<o:.1f>> times that half width. "
    "Of the <<m>> extremes of Fig. 4, <<s>> do so too. The maxima at 4.8 and 6.7 cm are drawn "
    "<<a:.0f>> % and <<b:.0f>> % higher than computed here; the reason was not found. The four "
    "lower powers read from Fig. 4 differ from the full model by at most <<g:.3f>> kW/cm³ and from the uniform model by up to <<gu:.2f>>.", a=100 * drawn_high[5], b=100 * drawn_high[7],
    s=int(np.sum(ext_ratio < 1)), m=len(ext_ratio), g=np.ceil(1000 * gap4["full"]) / 1000, gu=gap4["uniform"], k=int(np.sum(np.array(gap_over_half) < 1)), o=max(gap_over_half))
say("Fig. 8 tests the 34 % directly: at the loss tangent of Table I the lower power is drawn at <<d:.1f>> kW/cm³. The full "
    "model gives <<f:.1f>> and the uniform model <<u:.1f>>. The nine lower powers differ from the full model by at most "
    "<<g:.3f>> kW/cm³.",
    d=at_12[0].power_kW_cm3, f=at_12[1].full, u=at_12[1].uniform, g=np.ceil(1000 * gap8) / 1000)
p7 = [both(replace(TABLE_I, d=d * CM), (100, 200))["up"].full for d in fig7.thickness_cm]
say("At the ends of the curves in Fig. 7 the full model gives <<c:.1f>> to <<e:.1f>> kW/cm³ and the curve of Fig. 4 is drawn at <<a:.1f>> to <<b:.1f>>.",
    a=fig7.fig4_power_kW_cm3.min(), b=fig7.fig4_power_kW_cm3.max(), c=min(p7), e=max(p7))

# %%
dense = np.linspace(0.1, 8.0, 400) * CM
for d in np.r_[0.12, 0.14, 0.16, 0.18, 0.2, 0.3, nodes[1:-1] / CM + 0.125] * CM:     # for a smooth drawn curve only
    for k in KEYS:
        scan.at(d, k)
known = sorted(scan.known["up"])
fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.2))
ax = axs[0]
ax.plot(dense / CM, [M.uniform_turning_points(replace(TABLE_I, d=d))[0][1] for d in dense], "--", color="C1",
        label="uniform model")
ax.plot([d / CM for d in known], [scan.known["up"][d].full for d in known], "-", color="C0", label="full model")
ax.plot(ext.ordinate, ext.power_kW_cm3, "ko", ms=6, mfc="none", label="Gupta et al., Fig. 4 (COMPUTED, digitised)")
ax.set(xlabel="slab thickness, cm", ylabel="upper power, kW/cm³", ylim=(0, 24), title="Upper power against thickness")
ax.legend(fontsize=8)
ax = axs[1]
t8 = [r.tan_d0 for r, _ in lower8]
ax.loglog(t8, [c.uniform for _, c in lower8], "--", color="C1", label="uniform model")
ax.loglog(t8, [c.full for _, c in lower8], "-", color="C0", label="full model")
ax.loglog(t8, [r.power_kW_cm3 for r, _ in lower8], "ko", ms=6, mfc="none", label="Gupta et al., Fig. 8 (COMPUTED, digitised)")
ax.set(xlabel="loss tangent at 300 K", ylabel="lower power, kW/cm³", title="Lower power of the 1 cm slab",
       yticks=[0.6, 1, 2, 3, 4, 6], yticklabels=["0.6", "1", "2", "3", "4", "6"])
ax.minorticks_off()
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Why the two models differ, and by how much
#
# In the slab the inside must be hotter than the faces, or no heat would flow to them. At the same face temperature, and so the same
# loss, the hotter inside absorbs more in the same field, so the full model needs less power. At the upper power this decides
# the sign. At the lower power a second effect works against it: hotter ceramic also weakens the wave in the slab.
# Without radiation at 1.25 cm the second effect is the larger one, and the uniform model comes out too low.
#
# **The size for a small Biot number.** Take a field that is the same at every depth (it may change with
# temperature), both faces alike, steady state, and $a \to 0$. The heat then appears evenly, and the temperature
# above the faces is $w = aL\,x(1-x)$ with mean $aL/6$. A rise $w$ of the mean raises the absorbed heat by the
# fraction $(\ln f I)'\,aL/6$, with $I$ the integral of $|u|^2$, and lowers the power needed by the same fraction. At a
# turning point of Eq. 13 $(\ln fI)' = L'/L$, so that
#
# $$\frac{p_{uniform}}{p_{full}} - 1 = \frac{a L'(v_c)}{6} = \frac{Bi_s}{3}, \qquad
#   Bi_s = \frac{(h + 4e\sigma T_c^3)\,(d/2)}{K}.$$
#
# $Bi_s$ takes half the thickness and the *slope of the whole heat loss*, radiation included, at the critical
# temperature $T_c$ of the uniform model. The shift of $v_c$ itself changes $p$ only at the next order.
# The one third is not a new constant: the mean of an evenly heated slab lies $q(d/2)/(3K)$ above its
# faces at a surface flux $q$, as in the lumped resistance $1/U = 1/h + (d/2)/(3K)$.
#
# The real field is not the same at every depth, and then the factor is another one, however small the Biot
# number. The table gives the ratio of excess to $Bi_s$, the last rows with $K$ = 1000 W/(m K). In the last
# two columns the field of the full model is held at that of a slab which has everywhere the mean temperature of its two faces.

# %%
small = {d: both(replace(TABLE_I, d=d * CM, K=1000.0), (100, 200)) for d in (1, 2, 3, 4)}
no_radiation_small = both(replace(TABLE_I, d=1.25 * CM, K=1000.0, emissivity=0.0), (100, 200))
split = {name: {"free": pair, "held": compare(replace(slab, K=1000.0, field="held"), (100, 200))} for name, pair, slab in (
    ("1cm", small[1], TABLE_I), ("no_radiation", no_radiation_small, replace(TABLE_I, d=1.25 * CM, emissivity=0.0)))}
split = {name: {f: {k: q[k].excess / q[k].biot for k in KEYS} for f, q in two_.items()} for name, two_ in split.items()}


def ratio_row(label, pair, held=None):
    """One line of the table: excess over Bi_s, and the same with the field held."""
    cells = [pair[k].excess / pair[k].biot for k in KEYS] + [held[k] for k in KEYS if held]
    print(f"{label:30s}" + "".join(f"{x:9.3f}" for x in cells))


print("excess / Bi_s                     upper    lower    upper    lower (field held)")
ratio_row("even field, 0.1 mm", even[1e-4])
ratio_row("Table I, 0.1 mm", thin)
for d in small:
    ratio_row(f"Table I, {d} cm, K=1000", small[d], split["1cm"]["held"] if d == 1 else None)
ratio_row("no radiation, 1.25 cm, K=1000", no_radiation_small, split["no_radiation"]["held"])
small_ratios = [p[k].excess / p[k].biot for p in small.values() for k in KEYS]


def fk_full(b, grids=(200, 400), **change):
    """Excess from the full solver for convection only, exp(v) and an even field."""
    slab = replace(Slab(emissivity=0.0, field="even", K=170.0 * 0.005 / b), **change)
    lump, full = M.uniform_turning_points(slab), M.full_turning_points(slab, grids)
    assert len(lump) == len(full) == 1          # this law has no lower power
    return lump[0][1] / full[0]["power"] - 1


FK = (0.1, 1.0, 10.0)
fk_gap = [abs((1 + fk_full(b)) / (1 + M.fk_critical(b)[1]) - 1) for b in FK]
print("\nClosed slab (Frank-Kamenetskii): Biot number, critical parameter, excess, excess/Biot number")
for b in FK:
    delta, e = M.fk_critical(b)
    print(f"{b:6.1f}  {delta:.5f}  {100 * e:7.2f} %  {e / b:.4f}")

fk_course = [M.fk_critical(b)[1] / b for b in np.geomspace(1e-3, 1e4, 200)]
assert np.all(np.diff(fk_course) > 0)          # the ratio rises over the whole range

# %%
say("At the lower power, letting the field respond to the temperature takes the ratio from <<a:.2f>> to <<b:.2f>> (Table I, 1 cm, K = 1000 W/(m K)) and from <<c:.2f>> to <<d:.2f>> "
    "(no radiation, 1.25 cm, the same K), where it turns the sign. At the upper power of these two slabs it changes the ratio by less than 0.001.",
    a=split["1cm"]["held"]["lo"], b=split["1cm"]["free"]["lo"], c=split["no_radiation"]["held"]["lo"], d=split["no_radiation"]["free"]["lo"])
say("For convection only, $f = e^v$ and an even field the critical state is known in closed form: the slab of Frank-Kamenetskii "
    "with a surface resistance (Thomas, 1958, \"On the thermal conduction equation for self-heating materials with surface cooling\", "
    "known by its title only). There the excess over the Biot number (half thickness) "
    "rises from one third to <<inf:.3f>> as the Biot number goes from 0 to infinity.", inf=got["fk_err_over_Bi_inf"])

# %% [markdown]
# ### From 0.1 to 8 cm, before and after the correction

# %%
print("every second thickness (the figure has all)")
print("          upper power                      lower power")
print("  d, cm   excess     left     Bi_s         excess     left     Bi_s")
for d in np.r_[nodes[0], nodes[2::2]]:
    u, l = table[d]["up"], table[d]["lo"]
    print(f"{d / CM:7.2f} {100 * u.excess:7.1f} % {100 * u.left:+7.1f} % {u.biot:7.2f}   {100 * l.excess:10.1f} % "
          f"{100 * l.left:+7.1f} % {l.biot:7.2f}")
worst = {k: max(abs(top[f"{k} left max"][1]), abs(top[f"{k} left min"][1]),
                *(abs(p[k].left) for p in table.values())) for k in KEYS}
least = min(c.excess for k in KEYS for c in scan.known[k].values())
steep = [d / CM for d, p in table.items() if p["lo"].biot > 1]
print("\none step beyond the range:")
for d, pair in edge.items():
    print(f"{d:7.2f} {100 * pair['up'].excess:7.1f} % {100 * pair['up'].left:+7.1f} %           {100 * pair['lo'].excess:10.1f} % "
          f"{100 * pair['lo'].left:+7.1f} %")

fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.2))
for ax, k, name in zip(axs, KEYS, ("upper power (the slab runs away)", "lower power (the slab cools again)")):
    ds = sorted(scan.known[k])
    ax.plot([d / CM for d in ds], [100 * scan.known[k][d].excess for d in ds], "--", color="C1", label="uniform model")
    ax.plot([d / CM for d in ds], [100 * scan.known[k][d].left for d in ds], "-", color="C2",
            label="divided by $1 + Bi_s/3$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="slab thickness, cm", ylabel="excess over the full model, %", title=name)
    ax.legend()
plt.tight_layout()
plt.show()

# %%
say("At all <<n>> thicknesses both powers of the uniform model are too high, by <<lo:.2f>> % at least (upper power, 0.1 cm). The largest excess "
    "between 0.1 and 8 cm is <<u:.0f>> % for the upper power (at <<ud:.1f>> cm) and <<l:.0f>> % for the lower (at <<ld:.1f>> cm). These "
    "are the largest of this range only: at 8.25 cm that of the upper power is larger again (<<e:.1f>> %). "
    "Divided by $1 + Bi_s/3$, the upper power is at most <<wu:.1f>> % off and the lower at most <<wl:.0f>> % (at <<wd:.2f>> cm).",
    n=len(table), lo=100 * least, u=100 * top["up excess max"][1], ud=top["up excess max"][0] / CM,
    l=100 * top["lo excess max"][1], ld=top["lo excess max"][0] / CM, e=100 * edge[8.25]["up"].excess,
    wu=np.ceil(1000 * worst["up"]) / 10, wl=np.ceil(100 * worst["lo"]), wd=top["lo left max"][0] / CM)

# %% [markdown]
# **Which Biot number.** Two other choices, both with half the thickness: convection only, and the heat loss
# divided by the temperature rise in place of its slope.

# %%
rival = {(d, s): slope_biot_left(ladder[d], s) for d in (1, 2, 3, 4, 8) for s in ("whole", "convection", "secant")}
print("left after the correction, upper / lower power, %")
print("  d, cm   slope of the whole loss     convection only        loss over rise")
for d in (1, 2, 3, 4, 8):
    print(f"{d:6d}  " + "   ".join(f"{100 * rival[d, s]['up']:+8.1f} /{100 * rival[d, s]['lo']:+7.1f}"
                                   for s in ("whole", "convection", "secant")))
say("At 1 cm and the lower power, convection alone leaves <<c:.0f>> % and loss over rise <<s:.0f>> %; the slope of the whole loss leaves "
    "<<w:.1f>> %. At the upper power the three choices differ by at most <<m:.1f>> percentage points, "
    "and the slope of the whole loss is the closest at <<q>> of the <<t>> thicknesses.",
    m=100 * max(np.ptp([rival[d, s_]["up"] for s_ in ("whole", "convection", "secant")]) for d in (1, 2, 3, 4, 8)) + 0.05,
    q=sum(min(("whole", "convection", "secant"), key=lambda s_: abs(rival[d, s_]["up"])) == "whole" for d in (1, 2, 3, 4, 8)), t=5,
    c=100 * rival[1, "convection"]["lo"], s=100 * rival[1, "secant"]["lo"], w=100 * rival[1, "whole"]["lo"])

# %% [markdown]
# ### Where the rule stops
#
# Other constants, each row differing from Table I as named.

# %%
cases = {"still air, h = 10, 1 cm": still_air, "Arrhenius law, 1 cm": arrhenius, **rule_cases}
print("                                 upper power             lower power")
print("case                             excess     left         excess     left     Bi_s")
for name, pair in cases.items():
    u, l = pair["up"], pair["lo"]
    print(f"{name:31s} {100 * u.excess:6.1f} % {100 * u.left:+7.1f} %    {100 * l.excess:9.1f} % {100 * l.left:+7.1f} % {l.biot:7.2f}")


def count_points(**change):
    """Number of turning points at 4 cm: uniform model (v to 40), full model (mean v to 20)."""
    slab = replace(TABLE_I, d=4 * CM, **change)
    return (len(M.uniform_turning_points(slab, 40.0, 801)),
            M.full_turning_points(slab, (100, 200), scan_means(20.0)))


n_uniform, full_05 = count_points(chi=0.5)
still_ratio = still_air["up"].excess / (10.0 * 0.005 / 10.0 / 3)
low = no_radiation["lo"]
weak = rule_cases["chi = 3, emissivity 0.2, 1.3 cm"]["lo"]          # radiation is a small part of the loss
weak_loss = replace(TABLE_I, emissivity=0.2).g * ((1 + weak.v)**4 - 1)        # by radiation; by convection it is v
weak_share = weak_loss / (weak.v + weak_loss)


def signs(results):
    """Slabs, those with radiation, and how often each power of the uniform model is too low."""
    hot = [pair for slab, pair in results.items() if slab.emissivity > 0]
    return {"slabs_compared": len(results), "slabs_radiating": len(hot),
            "slabs_lower_too_low": sum(pair["lo"].excess < 0 for pair in results.values()),
            "slabs_upper_too_low": sum(pair["up"].excess < 0 for pair in results.values()),
            "slabs_radiating_lower_too_low": sum(pair["lo"].excess < 0 for pair in hot)}


sign_count = signs(solved)
say("- **The lower power can also come out too low.** Without radiation at 1.25 cm the uniform model gives <<u:.3f>> kW/cm³ and the full model "
    "<<f:.3f>>, an excess of <<e:.1f>> %. It is also too low at K = 1000 W/(m K), so this is not an effect of a large Biot number: hotter ceramic weakens the "
    "wave, and here that outweighs its stronger absorption.\n"
    "- **In which slabs.** Of the <<n>> slabs solved with both models the lower power is too low in <<lo>>, and in <<rlo>> of the <<rad>> "
    "with radiation; the upper power in <<up>>. The slabs were chosen and most radiate strongly, so these counts are no frequency. The one with radiation has $\\chi$ = 3, emissivity 0.2 and 1.3 cm: there radiation is <<ws:.0f>> % of the heat "
    "loss at the lower power, and the excess is <<we:.1f>> %.\n"
    "- **The rule can make a small error larger.** Without radiation at 1.25 cm and at $\\chi$ = 3, 1.5 cm the lower power is further off after the correction "
    "(<<a:.1f>> % and <<b:.1f>> %) than before.\n"
    "- **It can leave more where $Bi_s$ is above 1.** At $\\chi$ = 0.7 and 4 cm ($Bi_s$ = <<bi:.1f>>) it takes the excess from <<x:.0f>> % to <<y:.0f>> %, and at "
    "$\\chi$ = 0.6 it leaves <<z:.0f>> %.\n"
    "- **It needs a turning point to correct.** At $\\chi$ = 0.5 and 4 cm the uniform model has <<nu>> turning points up to $v$ = 40, the full model <<m>> "
    "(<<p1:.2f>> and <<p2:.2f>> kW/cm³).\n"
    "- **Still air.** With $h$ = 10 W/(m² K) the convective Biot number is 0.005, yet the upper power is <<s:.1f>> % too "
    "high, <<r:.0f>> times a third of that number: most of $Bi_s$ here is the slope of the radiation loss.",
    n=sign_count["slabs_compared"], lo=sign_count["slabs_lower_too_low"], up=sign_count["slabs_upper_too_low"] or "none",
    rad=sign_count["slabs_radiating"], rlo=sign_count["slabs_radiating_lower_too_low"] or "none", z=100 * rule_cases["chi = 0.6, 4 cm"]["lo"].left,
    ws=100 * weak_share, we=100 * weak.excess,
    u=low.uniform, f=low.full, e=100 * low.excess, a=100 * low.left, b=100 * rule_cases["chi = 3, 1.5 cm"]["lo"].left,
    bi=rule_cases["chi = 0.7, 4 cm"]["lo"].biot, x=100 * rule_cases["chi = 0.7, 4 cm"]["lo"].excess,
    y=100 * rule_cases["chi = 0.7, 4 cm"]["lo"].left, nu="no" if n_uniform == 0 else n_uniform, m=len(full_05),
    p1=full_05[0]["power"], p2=full_05[1]["power"], s=100 * still_air["up"].excess, r=still_ratio)

# %% [markdown]
# ### What it means for cutting the power back
#
# A 4 cm slab sits on the hot branch at 1.2 kW/cm³. The power is cut to 0.8, between the two
# values of the lower power. Both models are marched in time from their own hot steady state.

# %%
SLAB4 = replace(TABLE_I, d=4 * CM)


def hot_state(model, power):
    """Steady state on the hot branch at a given power (kW/cm3)."""
    means = scan_means()
    states, slopes = model.curve(means)
    p = np.array([model.power(x) for x in states])
    i = [j for j in range(len(p) - 1) if slopes[j] > 0 and means[j] > 3 and p[j] <= power <= p[j + 1]]
    if len(i) != 1:
        raise RuntimeError("no single hot state")
    return model.solve(states[i[0]], power=power / model.slab.power_unit)


def cut_back(power, t_end=20.0, n=200, dt=0.02):
    """March both models from their hot state at 1.2 kW/cm3 after a cut to ``power``."""
    model = SlabModel(SLAB4, n)
    t, mean, last = model.march(hot_state(model, 1.2), power, t_end, dt)
    hot = find_roots(lambda v: float(M.uniform_power(SLAB4, v)) - 1.2, 0.02, 12.0, n_scan=241)["roots"]
    assert len(hot) == 3
    lump = M.uniform_march(SLAB4, hot[-1], power, t_end)
    return {"t": t, "full": mean, "uniform": lump.sol(t)[0], "last": last, "model": model}


cut = cut_back(0.8)
steady = hot_state(cut["model"], 0.8)
steady_gap = abs(cut["full"][-1] - cut["model"].mean(steady))
say("After the cut the uniform model cools to <<u:.0f>> K. The full model stays hot, at a mean of <<f:.0f>> K, and ends on the steady state "
    "of the same grid. The uniform model puts the lower power at <<pu:.2f>> kW/cm³, the full model at <<pf:.2f>>: whoever "
    "trusts the first stops turning the power down too early.", u=300 * (1 + cut["uniform"][-1]), f=300 * (1 + cut["full"][-1]),
    pu=ladder[4]["lo"].uniform, pf=ladder[4]["lo"].full)

# %% [markdown]
# ### Temperature and field inside the 1 cm slab

# %%
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
for k, color, name in (("up", "C0", "upper power"), ("lo", "C3", "lower power")):
    m, x = one[k].row["models"][-1], one[k].row["states"][-1]
    pos, v, sq = m.profile(x)
    axs[0].plot(pos, 300 * (v - v[0]), color=color, label=f"{name}, front face at {300 * (1 + v[0]):.0f} K")
    axs[1].plot(pos, sq, color=color, label=name)
axs[0].set(xlabel="depth / thickness", ylabel="temperature above the front face, K")
axs[1].set(xlabel="depth / thickness", ylabel="$|u|^2$, field squared over incoming")
for ax in axs:
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))        # above the axes, clear of the lines
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# - **Second route, same equations.** `collocation_turning_point` solves the whole problem with
#   `scipy.integrate.solve_bvp`, with the condition of a turning point added as equations. It shares with the page's model
#   only the functions for $f$ and $L$.
# - **Closed form.** The slab of Frank-Kamenetskii above.
# - **Waves.** What the slab absorbs must be the incoming wave less the reflected and the transmitted part. The
#   scheme does not enforce this.
# - **Order.** Errors against the collocation check value at 4 cm, and the order from successive grids without it.
# - **Round-off.** The same turning point reached from another starting state.

# %%
routes = {k: M.collocation_turning_point(TABLE_I, one[k].v, one[k].uniform) for k in KEYS}
pair_24 = compare(TABLE_I)                                        # grids 200 and 400
route_gap = {k: abs(pair_24[k].full / routes[k][0] - 1) for k in KEYS}
balance_gap = {k: abs(float(one[k].row["absorbed"]) - float(one[k].row["not_lost"])) for k in KEYS}

NS = (50, 100, 200, 400)
check = load_data("check_values.csv", page=PAGE).set_index("name").value


def order_study(d=4, **change):
    """Powers on four grids, orders against the check value and from successive grids."""
    rows = M.full_turning_points(replace(TABLE_I, d=d * CM, **change), NS)
    out = {}
    for k, r in zip(KEYS, rows):
        p = dict(zip(NS, r["powers"]))
        err = np.array([abs(p[n] / check[f"{d}cm_{WORD[k]}_full_kW_cm3"] - 1) for n in NS])
        own = observed_orders(lambda n: p[n], NS)
        out[k] = {"err": err, "orders": np.log2(err[:-1] / err[1:]), "own": np.array(own["orders"]),
                  "limit": r["power"]}
    return out


def over_roundoff(slab, means=None):
    """Error of the upper power on 400 cells over its change with the starting state."""
    r = M.full_turning_points(slab, (200, 400), means)[0]
    m, x = r["models"][1], r["states"][1]
    again = m.power(m.follow(m.start(m.mean(x) + 0.02)))
    return abs(m.power(x) / r["power"] - 1) / max(abs(again / m.power(x) - 1), 2.2e-16)


study = order_study()
print("4 cm                 n = 50      100       200       400     against check value   successive grids")
for k, name in zip(KEYS, ("upper", "lower")):
    s = study[k]
    print(f"{name} power, error " + " ".join(f"{e:.1e}" for e in s["err"]) + "   orders "
          + " ".join(f"{o:.2f}" for o in s["orders"]) + "    " + " ".join(f"{o:.2f}" for o in s["own"]))
above_noise = over_roundoff(SLAB4)
print(f"\npage against solve_bvp at 1 cm: below 1e-6 (here {route_gap['up']:.0e} and {route_gap['lo']:.0e})")
print(f"wave balance at 1 cm, gap below 1e-6 (here {balance_gap['up']:.0e} and {balance_gap['lo']:.0e}); absorbed part "
      f"{float(one['up'].row['absorbed']):.5f} and {float(one['lo'].row['absorbed']):.4f}")
print(f"closed slab against the full solver: below 1e-6 (here {max(fk_gap):.0e})")
print(f"error on 400 cells over round-off at 4 cm: above 1e3 (here {above_noise:.0e})")

# %% [markdown]
# ### Claims and break rows
#
# The numbers that carry the conclusions are registered with their check, and each has a *break row*: a
# defect put in on purpose, which must fail that check. The two counts of slabs (`slabs_compared`, `slabs_radiating`) have none: they are lengths of a list.

# %%
def two(name, pair, rule, **kw):
    """Register one claim for the upper and one for the lower power."""
    for k, w in zip(KEYS, ("upper", "lower")):
        getattr(claims, rule)(f"{name}_{w}", pair[k], **kw)


SET = "threshold CHOSEN with the results known"
# against the figures of Gupta et al.
claims.bound("figs15_gap_over_line", max(gap_over_line), max=1.0, basis="chosen",
             note="largest gap over the drawn line width, four turning points of Figs. 1 and 5")
claims.count("figs15_within_half_line", gap_over_half, 1.0, above=False, min_margin=0.05,
             note="of 4; the upper power at 3 cm lies outside")
claims.count("fig4_within_half_line", ext_ratio, 1.0, above=False, min_margin=0.03,
             note="of 8; the maxima at 4.8 and 6.7 cm are misses")
claims.value("fig4_drawn_high_4p8cm", drawn_high[5], rtol=0.03)
claims.value("fig4_drawn_high_6p7cm", drawn_high[7], rtol=0.03)
claims.bound("fig4_lower_gap", gap4["full"], max=0.025, unit="kW/cm3", basis="chosen", note="2, 3, 3.25 and 4 cm; " + SET)
claims.bound("fig8_lower_gap", gap8, max=0.025, unit="kW/cm3", basis="chosen", note="nine points; " + SET)
claims.bound("fig8_upper_gap_over_half_line", gap8_up, max=1.0, basis="chosen",
             note="four points of the upper-power curve, whose line is drawn aslant")
claims.bound("fig7_full_model_power", max(p7), min=1.8, max=2.2, unit="kW/cm3", basis="chosen",
             note="upper power at the five ends of the curves in Fig. 7; its caption gives 2.5")
claims.value("fig7_drawn_in_fig4", fig7.fig4_power_kW_cm3.mean(), rtol=0.05, unit="kW/cm3")
# the headline
claims.bound("excess_1cm_upper", one["up"].excess, min=0.04, max=0.06, basis="chosen", note=SET)
claims.bound("excess_1cm_lower", one["lo"].excess, min=0.30, max=0.40, basis="chosen", note=SET)
two("power_1cm_full", {k: one[k].full for k in KEYS}, "value", rtol=0.005, unit="kW/cm3")
two("power_1cm_uniform", {k: one[k].uniform for k in KEYS}, "value", rtol=0.005, unit="kW/cm3")
claims.value("T_lower_uniform_1cm", 300 * (1 + one["lo"].v), rtol=0.01, unit="K")
claims.value("front_face_to_hottest_lower", 300 * float(one["lo"].row["rise"]), rtol=0.01, unit="K")
claims.bound("jump_at_upper_power", T_after - T_before, min=2000.0, unit="K", basis="chosen",
             note="rise of the mean temperature, 1 cm, Table I")
for c in CHIS:
    two(f"excess_chi{c:g}", {k: chi_cases[c][k].excess for k in KEYS}, "value", rtol=0.02)
two("excess_biot_1e-4", {k: k92[k].excess for k in KEYS}, "value", rtol=0.02)
two("biot_s_1e-4", {k: k92[k].biot for k in KEYS}, "value", rtol=0.02, note="Bi_s at the critical temperatures of the same slab")
claims.value("excess_no_radiation_1cm_lower", no_radiation_1cm["lo"].excess, rtol=0.05, note="Table I at 1 cm with emissivity 0")
# thickness
claims.bound("smallest_excess_0p1_to_8cm", least, min=0.0, basis="chosen",
             note="both powers, 33 thicknesses and the searches between them, Table I")
claims.bound("lower_excess_no_radiation", no_radiation["lo"].excess, max=0.0, basis="chosen",
             note="emissivity 0, 1.25 cm: the uniform model is too low here")
claims.exact("slabs_compared", sign_count["slabs_compared"], structural=True, note="length of the list of slabs solved with both models")
claims.exact("slabs_radiating", sign_count["slabs_radiating"], structural=True, note="those of the list with an emissivity above 0")
for name in ("slabs_lower_too_low", "slabs_upper_too_low", "slabs_radiating_lower_too_low"):
    claims.exact(name, sign_count[name], note="slabs of the list with a negative excess")
claims.value("too_low_no_radiation", -no_radiation["lo"].excess, rtol=0.03, note="same case, as a shortfall")
claims.value("too_low_weak_radiation", -weak.excess, rtol=0.03, note="chi = 3, emissivity 0.2, 1.3 cm, as a shortfall")
claims.value("largest_excess_upper", top["up excess max"][1], rtol=0.01)
claims.value("largest_excess_lower", top["lo excess max"][1], rtol=0.01)
claims.bound("left_after_rule_upper", worst["up"], max=0.03, basis="chosen", note="0.1 to 8 cm, Table I; " + SET)
claims.bound("left_after_rule_lower", worst["lo"], max=0.12, basis="chosen", note="0.1 to 8 cm, Table I; " + SET)
claims.value("left_convection_only_1cm_lower", rival[1, "convection"]["lo"], rtol=0.02)
claims.value("left_loss_over_rise_1cm_lower", rival[1, "secant"]["lo"], rtol=0.02)
# one third
two("third_even_field", {k: abs(even[1e-4][k].excess / even[1e-4][k].biot - 1 / 3) for k in KEYS}, "bound",
    max=2e-3, basis="chosen", note="Arrhenius law with radiation, |u| = 1, 0.1 mm")
two("third_thin_slab", {k: abs(thin[k].excess / thin[k].biot - 1 / 3) for k in KEYS}, "bound",
    max=3e-3, basis="chosen", note="Table I with the field computed, 0.1 mm")
claims.value("small_biot_ratio_min", min(small_ratios), rtol=0.02, note="1 to 4 cm, K = 1000 W/(m K)")
claims.value("small_biot_ratio_max", max(small_ratios), rtol=0.02, note="1 to 4 cm, K = 1000 W/(m K)")
for name in split:
    for f in ("free", "held"):
        claims.value(f"split_{name}_field_{f}", split[name][f]["lo"], rtol=0.02,
                     note="lower power, excess over Bi_s at K = 1000 W/(m K); field " + ("computed" if f == "free" else "held"))
claims.bound("split_upper_change", max(abs(q["free"]["up"] - q["held"]["up"]) for q in split.values()), max=1e-3, basis="chosen",
             note="upper power: change of the ratio by the answer of the field, both slabs; " + SET)
claims.bound("closed_slab_gap", max(fk_gap), max=1e-6, basis="tolerance",
             note="full solver against the closed form at Biot numbers 0.1, 1 and 10")
claims.bound("closed_slab_ratio_min", M.fk_critical(0.1)[1] / 0.1, min=1 / 3, max=0.4188, basis="theory")
claims.bound("closed_slab_ratio_max", M.fk_critical(10.0)[1] / 10.0, min=1 / 3, max=0.4188, basis="theory")
# where the rule stops
chi3, chi07 = rule_cases["chi = 3, 1.5 cm"]["lo"], rule_cases["chi = 0.7, 4 cm"]["lo"]
claims.bound("rule_worsens_no_radiation", abs(low.left) - abs(low.excess), min=0.0, basis="chosen",
             note="size of the error after the rule less that before; positive is worse")
claims.bound("rule_worsens_chi3", abs(chi3.left) - abs(chi3.excess), min=0.0, basis="chosen",
             note="chi = 3, 1.5 cm; positive is worse")
claims.value("left_chi0p7_4cm_lower", chi07.left, rtol=0.02)
claims.value("excess_chi0p7_4cm_lower", chi07.excess, rtol=0.02)
claims.value("left_chi0p6_4cm_lower", rule_cases["chi = 0.6, 4 cm"]["lo"].left, rtol=0.02)
claims.exact("turning_points_uniform_chi0p5", n_uniform, note="4 cm, v up to 40")
claims.exact("turning_points_full_chi0p5", len(full_05), note="4 cm, mean v up to 20")
two("arrhenius_excess", {k: arrhenius[k].excess for k in KEYS}, "bound", min=0.0, basis="chosen",
    note="Arrhenius law, 1 cm: the uniform model is too high")
claims.bound("arrhenius_left", max(abs(arrhenius[k].left) for k in KEYS), max=0.05, basis="chosen", note=SET)
claims.bound("still_air_excess_over_convective_third", still_ratio, min=10.0, basis="chosen", note=SET)
claims.value("still_air_excess_upper", still_air["up"].excess, rtol=0.02)
# in time
claims.bound("cut_full_stays_hot", cut["full"][-1], min=5.0, basis="chosen", note="mean v at the end, 0.8 kW/cm3, 4 cm")
claims.bound("cut_uniform_cools", cut["uniform"][-1], max=1.0, basis="chosen", note="v at the end, 0.8 kW/cm3, 4 cm")
claims.bound("cut_end_against_steady", steady_gap, max=1e-6, basis="tolerance", note="same grid, n = 200")
# numerics
two("route_gap_1cm", route_gap, "bound", max=1e-6, basis="tolerance",
    note="finite volumes (200 and 400 cells, extrapolated) against solve_bvp")
two("wave_balance_gap_1cm", balance_gap, "bound", max=1e-6, basis="tolerance",
    note="absorbed part less (1 - reflected - transmitted), extrapolated")
all_orders = np.concatenate([study[k][s] for k in KEYS for s in ("orders", "own")])
claims.bound("order_min_4cm", all_orders.min(), min=1.9, max=2.1, basis="theory",
             note="50 to 400 cells: against the check value and from successive grids")
claims.bound("order_max_4cm", all_orders.max(), min=1.9, max=2.1, basis="theory",
             note="50 to 400 cells: against the check value and from successive grids")
claims.bound("error_over_roundoff_4cm", above_noise, min=1e3, basis="chosen",
             note="round-off companion of the orders: upper power on 400 cells")
print(f"{len(claims.metrics)} claims registered")

# the numbers typed in the opening and in the text
for text, name in (("4.9 %", "excess_1cm_upper"), ("34 %", "excess_1cm_lower"), ("2.2e3", "T_lower_uniform_1cm"),
                   ("at most 12 %", "left_after_rule_lower"), ("2.0", "fig7_drawn_in_fig4")):
    claims.says(text, name)

# %%
ROWS = {
    "half": "surface loss built with hd/2K",
    "lumped": "uniform model read as the full model",
    "K100": "conductivity 100 in place of 10 W/(m K)",
    "one": "uniform model loses heat at one face only",
    "rad": "radiation of Table I put back (emissivity 0.7)",
    "conv": "Biot number with convection only",
    "secant": "Biot number with loss over rise in place of the slope",
    "fullb": "full thickness in the Biot number of the closed slab",
    "source": "source times 1 + 1/n in the finite volumes only",
    "kback": "wave number doubled in the condition of the back face",
    "cut055": "power cut to 0.55 instead of 0.8 kW/cm3",
    "short": "run in time stopped at t = 1 instead of 20",
    "swap": "value of a model with hd/2K put in place of the reading of Fig. 4",
    "held": "field held in place of free",
    "free": "field free in place of held",
    "swapk": "lower power read in place of the upper",
    "cut11": "power cut to 1.1 instead of 0.8 kW/cm3",
    "norad": "no radiation in still air",
    "chi1": "chi = 1 in place of the changed value",
    "chi2": "chi = 2 in place of 1",
    "k05": "chi = 0.5 with conductivity 100 W/(m K)",
    "alpha": "Biot number 0.0001 read as hd/K",
    "eps": "relative permittivity 20 in place of 10",
    "noise": "slab of 0.1 mm, where the grid error is near round-off",
}
claims.define_rows(list(ROWS.values()))


def hit(row, name, value):
    claims.breaks(ROWS[row], name, value)


# loss with hd/2K: figures of Gupta et al. (the extremes at their own thicknesses)
q = [abs(g) / (2 * r.half_line_width_kW_cm3) for r, _, g in fig15_half]
hit("half", "figs15_gap_over_line", max(q))
hit("half", "figs15_within_half_line", int(np.sum(np.array(q) < 0.5)))
half_ext = np.array([compare(replace(TABLE_I, d=d, loss_scale=0.5), (100, 200))["up"].full for d, _ in locus])
drawn = ext.power_kW_cm3.to_numpy()
hit("half", "fig4_within_half_line", int(np.sum(abs(half_ext - drawn) < ext.half_line_width_kW_cm3.to_numpy())))
hit("half", "fig4_drawn_high_4p8cm", drawn[5] / half_ext[5] - 1)
hit("half", "fig4_drawn_high_6p7cm", drawn[7] / half_ext[7] - 1)
half7 = [compare(replace(TABLE_I, d=d * CM, loss_scale=0.5), (100, 200))["up"].full for d in fig7.thickness_cm]
hit("half", "fig7_full_model_power", max(half7))
hit("swap", "fig7_drawn_in_fig4", float(np.mean(half7)))
half_1 = compare(replace(TABLE_I, loss_scale=0.5))
for k, w in zip(KEYS, ("upper", "lower")):
    hit("half", f"power_1cm_full_{w}", half_1[k].full)
    hit("half", f"power_1cm_uniform_{w}", half_1[k].uniform)
hit("lumped", "fig4_lower_gap", gap4["uniform"])
hit("lumped", "fig8_lower_gap", gap8_uniform)
hit("lumped", "fig8_upper_gap_over_half_line",
    max(abs(c.uniform - r.power_kW_cm3) / r.half_line_width_kW_cm3 for r, c in upper8))

cool = compare(replace(TABLE_I, K=100.0), readings=readings)
for k, w in zip(KEYS, ("upper", "lower")):
    hit("K100", f"excess_1cm_{w}", cool[k].excess)
    d = top[f"{k} excess max"][0]
    hit("K100", f"largest_excess_{w}", compare(replace(TABLE_I, d=d, K=100.0), (100, 200))[k].excess)
hit("K100", "front_face_to_hottest_lower", 300 * float(cool["lo"].row["rise"]))

face_sign = []
for slab, pair in solved.items():
    wrong = M.uniform_turning_points(replace(slab, faces=1.0))
    if len(wrong) == 2:
        face_sign.append([p / pair[k].full - 1 for k, (_, p) in zip(KEYS, wrong)])
hit("one", "slabs_upper_too_low", sum(u < 0 for u, _ in face_sign))
hit("one", "slabs_radiating_lower_too_low", sum(l < 0 for _, l in face_sign))
one_face = []
for d, pair in table.items():
    wrong = M.uniform_turning_points(replace(TABLE_I, d=d, faces=1.0))
    one_face += [p / pair[k].full - 1 for k, (_, p) in zip(KEYS, wrong)]
hit("one", "smallest_excess_0p1_to_8cm", min(one_face))
wrong = M.uniform_turning_points(replace(TABLE_I, faces=1.0, **ARRHENIUS))
for k, w, (_, p) in zip(KEYS, ("upper", "lower"), wrong):
    hit("one", f"arrhenius_excess_{w}", p / arrhenius[k].full - 1)

with_rad = table[1.25 * CM]["lo"]
hit("rad", "excess_no_radiation_1cm_lower", one["lo"].excess)
put_back = {slab: (compare(replace(slab, emissivity=0.7)) if slab.emissivity == 0 else pair) for slab, pair in solved.items()}
hit("rad", "slabs_lower_too_low", signs(put_back)["slabs_lower_too_low"])
for name in split:
    hit("held", f"split_{name}_field_free", split[name]["held"]["lo"])
    hit("free", f"split_{name}_field_held", split[name]["free"]["lo"])
hit("swapk", "split_upper_change", max(abs(q["free"]["lo"] - q["held"]["lo"]) for q in split.values()))
hit("rad", "lower_excess_no_radiation", with_rad.excess)
hit("rad", "too_low_no_radiation", -with_rad.excess)
hit("rad", "too_low_weak_radiation", -compare(replace(TABLE_I, d=1.3 * CM, chi=3.0))["lo"].excess)
hit("rad", "rule_worsens_no_radiation", abs(with_rad.left) - abs(with_rad.excess))

hit("conv", "left_after_rule_upper", abs(rival[8, "convection"]["up"]))
hit("conv", "left_after_rule_lower", abs(rival[1, "convection"]["lo"]))
hit("conv", "left_loss_over_rise_1cm_lower", rival[1, "convection"]["lo"])
arr_conv = compare(replace(TABLE_I, **ARRHENIUS), slope="convection")
hit("conv", "arrhenius_left", max(abs(arr_conv[k].left) for k in KEYS))
hit("secant", "left_after_rule_lower", abs(rival[1, "secant"]["lo"]))
hit("secant", "left_convection_only_1cm_lower", rival[1, "secant"]["lo"])
for k, w in zip(KEYS, ("upper", "lower")):
    for name, pair, change in (("third_even_field", even[1e-4], dict(field="even", **ARRHENIUS)),
                               ("third_thin_slab", thin, {})):
        b = float(replace(TABLE_I, d=1e-4, **change).biot(pair[k].v, "secant"))
        hit("secant", f"{name}_{w}", abs(pair[k].excess / b - 1 / 3))
secant_ratios = [p[k].excess / float(replace(TABLE_I, d=d * CM, K=1000.0).biot(p[k].v, "secant"))
                 for d, p in small.items() for k in KEYS]
hit("secant", "small_biot_ratio_min", min(secant_ratios))
hit("secant", "small_biot_ratio_max", max(secant_ratios))

hit("fullb", "closed_slab_gap", max(abs((1 + fk_full(b, (100, 200))) / (1 + M.fk_critical(b, 2.0)[1]) - 1) for b in FK))
hit("fullb", "closed_slab_ratio_min", M.fk_critical(0.1)[1] / 0.2)
hit("fullb", "closed_slab_ratio_max", M.fk_critical(10.0)[1] / 20.0)

bad = compare(replace(TABLE_I, source_h=1.0))
bad_study = order_study(source_h=1.0)
for k, w in zip(KEYS, ("upper", "lower")):
    hit("source", f"route_gap_1cm_{w}", abs(bad[k].full / routes[k][0] - 1))
bad_orders = np.concatenate([bad_study[k][s] for k in KEYS for s in ("orders", "own")])
hit("source", "order_min_4cm", bad_orders.min())
hit("source", "order_max_4cm", bad_orders.max())
bad = compare(replace(TABLE_I, k_back=2.0), readings=readings)
for k, w in zip(KEYS, ("upper", "lower")):
    hit("kback", f"wave_balance_gap_1cm_{w}", abs(float(bad[k].row["absorbed"]) - float(bad[k].row["not_lost"])))

deep, shallow, short = cut_back(0.55), cut_back(1.1), cut_back(0.8, t_end=1.0)
hit("cut055", "cut_full_stays_hot", deep["full"][-1])
hit("short", "cut_end_against_steady", abs(short["full"][-1] - short["model"].mean(steady)))
hit("cut11", "cut_uniform_cools", shallow["uniform"][-1])
hit("norad", "still_air_excess_over_convective_third", bare["up"].excess / (10.0 * 0.005 / 10.0 / 3))
hit("norad", "still_air_excess_upper", bare["up"].excess)
for c in CHIS:
    for k, w in zip(KEYS, ("upper", "lower")):
        hit("chi1", f"excess_chi{c:g}_{w}", one[k].excess)
T_low, T_high = jump(replace(TABLE_I, chi=2.0), chi_cases[2.0], np.arange(0.05, 6.0, 0.05))
hit("chi2", "jump_at_upper_power", T_high - T_low)
hit("chi1", "rule_worsens_chi3", abs(table[1.5 * CM]["lo"].left) - abs(table[1.5 * CM]["lo"].excess))
hit("chi1", "left_chi0p7_4cm_lower", ladder[4]["lo"].left)
hit("chi1", "left_chi0p6_4cm_lower", ladder[4]["lo"].left)
hit("chi1", "excess_chi0p7_4cm_lower", ladder[4]["lo"].excess)
hit("chi1", "turning_points_uniform_chi0p5", len(M.uniform_turning_points(SLAB4, 40.0, 801)))
hit("k05", "turning_points_full_chi0p5", len(count_points(chi=0.5, K=100.0)[1]))
for k, w in zip(KEYS, ("upper", "lower")):
    hit("alpha", f"excess_biot_1e-4_{w}", k92_half[k].excess)
    hit("alpha", f"biot_s_1e-4_{w}", k92_half[k].biot)
hit("eps", "T_lower_uniform_1cm", 300 * (1 + M.uniform_turning_points(replace(TABLE_I, eps_r=20.0))[1][0]))
hit("noise", "error_over_roundoff_4cm", over_roundoff(replace(TABLE_I, d=1e-4), scan_means(12.0)))
print(f"{len(ROWS)} break rows in this cell; time so far (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# The uniform model is a few lines of NumPy, and `scipy.integrate.solve_bvp` solves the steady problem as well,
# as the validation shows. pymrm supplies the finite-volume operators with the face values as unknowns, Newton
# with the exact Jacobian, and the checks. The run in time uses the same residual with one extra term.
#
# About the physics, the page adds the error of the uniform temperature in the two critical powers, and which Biot number sets its
# size. In words, Kriegsmann gives the order of the error in the temperature (p. 1963), and Gupta et al. limit the lumped model to
# very thin slabs (p. 4665). The full solution and the S curve are those of Gupta et al.; the uniform model is Kriegsmann's.

# %% [markdown]
# ## Reuse
#
# **1. Your own slab.** `critical_powers` returns both powers of the uniform model, $Bi_s$ at each, and the corrected
# powers. It raises for impossible constants and when the uniform model does not have two turning points, and
# warns when $Bi_s$ is above 1 or a constant lies outside the cases solved on this page.
#
# For $Bi_s$ above about 1, or when the uniform model gives no turning point, solve the full model:
# `full_turning_points(slab)` does this; `compare(slab)` also gives the excess of the uniform model. By default both scan the mean temperature
# up to $v$ = 9 (or 12/$\chi$ when that is lower) and can miss the lower power: at 1 cm and $\chi$ = 0.6 they find the upper power only. With the field
# computed the turning points come in pairs, so an odd number means that the scan was too short (`full_turning_points` warns): pass `means=scan_means(14.0)`. For constants outside
# these cases, check one thickness with `compare`.

# %%
mine = Slab(d=0.006, h=25.0, K=4.0, emissivity=0.85, eps_r=8.0, tan_d=0.003, chi=1.4, T0=298.0)   # MADE UP


def ask(slab):
    """Call ``critical_powers`` and print the answer, its warnings or its refusal."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = M.critical_powers(slab)
        except ValueError as err:
            print("  refused:", err)
            return None
    for key, name in (("up", "runs away at "), ("lo", "cools again at")):
        r = out[key]
        print(f"  {name} {r['corrected']:.3f} kW/cm3 (uniform model {r['uniform']:.3f}, Bi_s {r['biot']:.2f}, "
              f"T {r['T']:.0f} K)")
    for w in caught:
        print("  warning:", w.message)
    return out


print("a slab with MADE-UP constants:")
answer = ask(mine)
truth = solved[mine]                                     # both models, from the cell with all solves
mine_left = {k: answer[k]["corrected"] / truth[k].full - 1 for k in KEYS}
print(f"  full model: {truth['up'].full:.3f} and {truth['lo'].full:.3f} kW/cm3; uniform model {100 * truth['up'].excess:+.1f} % and "
      f"{100 * truth['lo'].excess:+.1f} %, corrected {100 * mine_left['up']:+.1f} % and {100 * mine_left['lo']:+.1f} %")
print("Table I, 4 cm:")
ask(SLAB4)
print("Table I, 4 cm, chi = 0.5:")
ask(replace(SLAB4, chi=0.5))
print("negative conductivity:")
ask(replace(TABLE_I, K=-10.0))

claims.value("example_excess_lower", truth["lo"].excess, rtol=0.02)
claims.bound("example_left", max(abs(v) for v in mine_left.values()), max=0.05, basis="chosen",
             note="made-up slab: corrected against full model, both powers")
ROW = "made-up slab: corrected with convection only"
claims.define_rows([ROW])
conv_left = [(1 + truth[k].excess) / (1 + float(mine.biot(truth[k].v, "convection")) / 3) - 1 for k in KEYS]
claims.breaks(ROW, "example_left", max(map(abs, conv_left)))
claims.breaks(ROW, "example_excess_lower", conv_left[1]);

# %%
every = ([c for k in KEYS for c in scan.known[k].values()] + [pair[k] for pair in solved.values() for k in KEYS])
every = list({(c.row["models"][0].slab, c.v): c for c in every}.values())       # each slab and power once
below_1 = [abs(c.left) for c in every if c.biot < 1]
claims.bound("left_where_biot_below_1", max(below_1), max=0.10, basis="chosen",
             note="largest error after the rule over all slabs of this page with Bi_s below 1; threshold CHOSEN after the value was known")
ROW = "slabs with Bi_s above 1 counted too"
claims.define_rows([ROW])
claims.breaks(ROW, "left_where_biot_below_1", max(abs(c.left) for c in every))
say("For Table I $Bi_s$ at the lower power is above 1 at <<n>> of the <<m>> thicknesses, from <<d:.2f>> cm up, and at the upper power at none "
    "(largest <<u:.2f>>). Over the <<c>> powers of this page with $Bi_s$ below 1, most of them from the searches along the thickness, "
    "the correction left at most <<w:.1f>> %. The limit of 1 is CHOSEN, after these values were known, and is no guarantee.",
    c=len(below_1), w=np.ceil(1000 * max(below_1)) / 10,
    n=len(steep), m=len(table), d=min(steep), u=max(p["up"].biot for p in table.values()))

# %% [markdown]
# **2. Passing a turning point without arc length.** There a solver that is given the power fails,
# because two states merge. Pin one number that keeps growing along the curve, here the mean
# temperature, and let the power be an unknown, as in `SlabModel.residual`. The derivative $dp/d\bar v$ comes from
# one more solve with the same Jacobian, and its root is the turning point.
#
# **Limits**
#
# - The assumptions of both models (see Parameters), constant properties up to 2200 K among them.
# - Both faces lose heat alike; with one insulated face the half thickness in $Bi_s$ no longer holds.
# - The statements on size and sign hold for the slabs solved here; there is no theorem for the real field.
#
# **Related pages:** `B1.1` and `D2.4` (S-shaped curves with a reaction as the source), `D2.1` (runaway along a
# tube), `I1.11` (electric heating of a wall).

# %%
print(f"run time (here {time.time() - T_START:.0f} s)")

# %%
claims.report();
