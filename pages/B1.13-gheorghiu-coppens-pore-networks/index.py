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
# title: "Gheorghiu and Coppens (2004): optimal pore networks in a catalyst pellet, and what an equal effectiveness factor means"
# description: "First-order reaction and diffusion in a square catalyst pellet with a network of large pores: the effectiveness factor counts per amount of catalyst, so an equal value does not show an equally good network, and under strong diffusion limitation the amount of catalyst near the best yield is a loose choice."
# categories: [sec:B, struct:S6, tier:T2, data:tier6]
# date: 2026-12-23
# ---
#
# # Gheorghiu and Coppens (2004): optimal pore networks in a catalyst pellet, and what an equal effectiveness factor means
#
# **Catalog ID:** `B1.13` · **Structures:** `S6` · **Tier:** T2
#
# **Equal effectiveness factors do not show that two pore networks are equally good: the effectiveness factor is the rate per amount of catalyst (relative to a pellet without diffusion limitation), and two networks can hold different amounts.**
# Gheorghiu and Coppens (2004) report that their best self-similar pore network (a wide central pore with smaller copies of the whole pattern on both sides) has virtually the effectiveness factor of the best network of all, which yields about 15 % more from a pellet of the same size (molecular diffusion in the pores, 15 x 15 pores, Thiele modulus 100).
# Rebuilt here with half the pellet side as the length in that modulus, the best network yields 13 % more and holds more catalyst; re-optimised for the catalyst content of the self-similar one it still yields 12 % more, and then its effectiveness factor is higher by as much.
# The amount itself is a loose choice near the best yield: at this modulus a network re-optimised for 20 % less catalyst loses about 1 % of the yield.
# So compare shapes at equal catalyst content, for the contents you can use, and pellets of a given volume by their yield: the paper itself separates these two questions (p. 817).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B1.13-gheorghiu-coppens-pore-networks"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, checks.find_roots, checks.observed_orders.
# numpy and scipy: the face diffusivities, the linear solve, its adjoint and the optimiser.
import re
import time

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
NAMES = {"mol": "molecular", "mix": "both", "kn": "Knudsen"}
COLORS = {"best": "#1b6ca8", "ss": "#d1495b", "uni": "#5f6b6d"}
LABELS = {"best": "best network", "ss": "best self-similar", "uni": "best uniform"}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<(\w+):([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


def clock(name, start):
    """Add the time since ``start`` to the run-time table."""
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - start


# %% [markdown]
# ## Background
#
# A nanoporous catalyst such as a zeolite is active but slow to enter. Large pores drilled through the pellet bring the
# reactant inside and take away catalyst, so there is a best network. Gheorghiu and Coppens search for it: they
# let the width and position of all pores vary, maximise the "production of B in a catalyst pellet with a given
# constant volume" (p. 813), and compare the result with two simple families, a uniform grid and a self-similar
# ("fractal-like") network.
#
# They print two results side by side (p. 817). "For all considered transport mechanisms" the best networks have
# "a significantly higher yield than *both* fractal-like and uniform networks"; the one number given is ~15 %, for molecular diffusion. And "the effectiveness factor of the optimal
# fractal-like network is virtually indistinguishable from the one of the truly optimal network", from which they
# conclude that self-similar networks use catalyst and volume optimally "in the sense that they have virtually the highest activity
# per unit catalyst mass in a given volume". This page asks how both can hold at once, and what the second one tells a designer.
#
# Part of the answer is in the literature. The paper ties the effectiveness factor to the porosity: with molecular diffusion and 15 x 15 pores the best self-similar network has up to 25% more of it than the best uniform one, "although the yields of the two are almost identical" (p. 817), because it reaches its best yield "at a relatively higher porosity" (p. 818).
# For molecular diffusion the paper calls the optima "rather shallow" and
# gives numbers: "a 2% change in the position or size of the outermost channels can change production by as much as 10%, whereas a 50%
# change in the size of the central channel produces an insignificant 2% change in the overall yield" (p. 815). With Knudsen diffusion
# it calls them "less shallow" (p. 815).
# It also calls yield and effectiveness factor "equivalent" at equal porosity (p. 816). Johannessen, Wang and Coppens (2007) write that their
# effectiveness factor "is often insensitive to the decision variables" (p. 4247), and that in a strongly limited pellet the
# centre can be removed "without noticeable consequences on the yield" (p. 4252). **Their effectiveness factor is
# another quantity:** it divides by the volume of the whole pellet, pores included (their Eq. 1), so it measures the yield of a
# given volume and not the activity per catalyst mass. This page adds how much catalyst the shallowness is worth in the cases of the 2004 paper,
# and what that does to a comparison of effectiveness factors per catalyst mass.

# %% [markdown]
# ## The published model
#
# A square of side $L$ is crossed by straight pores in both directions. In the nanoporous blocks and in pore $i$ (Eq. 1, p. 813)
#
# $$D_e\nabla^2 c - k\rho c = 0, \qquad D_{0i}\nabla^2 c = 0, \qquad c = C_0 \text{ on the four sides},$$
#
# with $c$ and the flux continuous across the pore walls. The yield, the modulus and the pore diffusivity are (Eqs. 2 to 4, pp. 813 to 815)
#
# $$Y=\int_0^L\!\!\int_0^L k\rho(x,y)\,c\,dx\,dy,\qquad \phi^*=L\sqrt{k\rho/D_e},\qquad \frac1{D_{0i}}=\frac1{D_0}+\frac1{D_K (d_i/L)},$$
#
# where $\rho$ is zero in the pores, $D_0$ is the molecular diffusivity and $D_K$ the Knudsen diffusivity of a pore of width $L$. With porosity $\epsilon$ (the
# area fraction of the large pores), the effectiveness factor and the dimensionless yield are (Notation, p. 819)
#
# $$\eta=\frac{Y}{k\rho C_0(1-\epsilon)L^2},\qquad Y^*=\frac{Y}{D_eC_0} = \eta\,(1-\epsilon)\,\phi^{*2}.$$
#
# The last step follows from Eq. 3 and is an identity. **So the ratio of two yields is the ratio of the effectiveness factors times the ratio of the
# catalyst contents $1-\epsilon$.** At equal content the two ratios are the same number.
#
# | Symbol | Code | Meaning |
# |---|---|---|
# | $1-\epsilon$ | `catalyst(net)` | catalyst content, fraction of the pellet |
# | $d_i/L$, block widths | `net = (w, b)` | network, equal in both directions |
# | $L^2k\rho/D_e$ | `phi2` | reaction group on the full side |
# | $D_0/D_e$, $D_K/D_e$ | `D0`, `DK` | pore diffusivities |
# | $Y^*$, $\eta$ | `Y`, `eta` | yield, effectiveness factor |
#
# **Self-similar network.** Pore widths follow $d_n=d_0/\lambda^n$ (p. 816) for a network "constructed iteratively from downscaled copies of itself"
# (p. 816), with $2^n$ pores of width $d_n$ and equal blocks: 15 pores have 4 generations, 31 have 5. The uniform network has equal pores and the same blocks.

# %% [markdown]
# ## Parameters and assumptions
#
# The page uses the three laws of pore diffusion with the ratios of Fig. 1: molecular ($D_0/D_e=100$), Knudsen ($D_K/D_e=1000$)
# and both ($D_0/D_e=200$, $D_K/D_e=2000$). A statement below that names a law means it at these ratios.
#
# Four steps are not printed in the paper. Each is a choice of this page (CHOSEN) and is scored on the drawn figures below.
#
# | Step | CHOSEN | Why |
# |---|---|---|
# | length in Eqs. 3 and 4 | half the side | the curves of Figs. 4 and 5 follow with it, not with the full side; Fig. 6 follows with half the side in Eq. 4 only |
# | similarity ratio $\lambda$ | $2(1-\epsilon)^{-1/(2N)}$ for $N$ generations | each half beside the central pore is then an exact copy of the whole side |
# | diffusivity where two pores cross | that of the wider pore | the narrower one misses Fig. 4, the sum of the two widths misses Fig. 5 |
# | number of pores in Fig. 5 | 15 x 15 | 7 x 7 and 31 x 31 miss it (31 x 31 scored at a modulus of 100) |
#
# **From here on $\phi^*$ is the modulus on half the side**, $\phi^*=(L/2)\sqrt{k\rho/D_e}$. The length changes the numbers, so the main result is
# also given once on the full side. Johannessen et al. (2007) define their modulus on the half thickness of the pellet (Eq. 8, p. 4247).
#
# Other assumptions, all from the paper: two dimensions, isothermal first-order reaction, no flow in the pores, the nanoporous
# material as a uniform medium, and networks with the full symmetry of the square.

# %% [markdown]
# ## The data
#
# Everything measured on the figures is DIGITISED from the paper: computed curves (Figs. 4, 5, 6), drawings of the nine best 7 x 7 networks (Fig. 1) and the
# drawn insets of Figs. 4 and 6. None are measurements. The paper has no table, and prints no widths of the drawn networks. Not used: Figs. 2 and 3 (round
# pellets and branched pores, other geometries) and the numbers on the shallowness of p. 815 quoted above: the paper does not say for which modulus and number of pores they hold, nor of which length the 2 % is taken, so the page does not score them.

# %%
DATA = {n: load_data(f"gc2004-{n}.csv", page=PAGE) for n in ("fig1", "fig4", "fig5", "fig6", "insets")}
for n in DATA:
    print(f"{n:<7} {len(DATA[n]):4d} rows  {cite_data(load_meta(f'gc2004-{n}.csv', page=PAGE))}")

# %% [markdown]
# ## PyMRM implementation
#
# `Pellet` in `model.py` discretises one quarter of the square with a cell face on every pore wall. Three things are reusable:
#
# - **Operators.** In one direction `construct_grad` and `construct_div` act on a nonuniform grid. The boundary conditions use the outward normal: $c=1$ on the pellet side,
#   `{"a": 0, "b": 1, "d": 1}`, and $\partial c/\partial n=0$ on the mirror line, `{"a": 1, "b": 0, "d": 0}`. Both networks are the same, so the second direction is the transpose of the first,
#   and only the cells on one side of the diagonal are unknown.
# - **Faces.** The diffusivity jumps at a pore wall, so the face value is that of two half cells in series (harmonic). The arithmetic mean lowers the order of the
#   yield (break table).
# - **Gradient.** The problem is linear: one sparse factorisation gives $c$, and the same factorisation, transposed, gives the
#   adjoint field $\lambda_a$. Then the derivative of the yield to every pore and block size is $\partial Y/\partial p$ at fixed $c$ minus $\lambda_a\cdot\partial(\text{residual})/\partial p$ at
#   fixed $c$, whatever the number of sizes. Both are differences of explicit expressions; no solve is repeated.
#
# `optimise` feeds this gradient to L-BFGS-B on the logarithms of the 16 sizes of a 15 x 15 network (8 blocks, 8 pores on the half side). With `solid=` the blocks and
# the pores share fixed parts of the side, so the catalyst content is fixed and the shape is free. Yields are Richardson limits of three grids unless the text says otherwise.

# %%
_s = time.time()
C = {law: M.compare(law) for law in M.LAWS}
GAIN = {law: M.largest_gain_at_equal_porosity(law) for law in ("mol", "kn")}
FRONT = {law: M.Front(C[law]) for law in C}
clock("best networks, 15 x 15", _s)

_s = time.time()
SMALL = dict(eps_level=1, levels=(0.5, 1, 2), refine=False, with_uniform=False, ftol=1e-7)      # 31 pores: 190 cells on level 1
PORES = {(law, g): C[law] if g == 4 else M.compare(law, gen=g, **(SMALL if g == 5 else dict(eps_level=4, refine=4) if law == "mol" else {}))
         for law in ("mol", "kn") for g in (3, 4, 5)}
EQUAL = {law: M.equal_catalyst(C[law], FRONT[law]) for law in C}
CONTENT = {(law, loss, side): FRONT[law].content_at_loss(loss, *rng, n_scan=n)
           for law in C for loss, side, rng, n in ((0.01, "less", (0.70, 1.0), 4), (0.01, "more", (1.0, 1.30), 4),
                                                   (0.001, "less", (0.90, 1.0), 2), (0.001, "more", (1.0, 1.10), 2))}
UNI31 = {law: M.optimised_eta("uni", 5, law, 100.0, level=1, levels=(0.5, 1, 2)) for law in C}
PORES["mol", 5]["uni"] = UNI31["mol"]
U31 = {law: r["Y"] / C[law]["best"]["Y"] for law, r in UNI31.items()}
clock("fronts, numbers of pores", _s)

# Independent values, before the first result: finite elements (numpy and scipy, no pymrm, no code of this page).
_s = time.time()
PHI4 = 10 ** np.array([0.5, 0.8, 1.0, 1.35, 1.7, 2.0, 2.5])
CURVES4 = {(k, DK): M.eta_curve(net, (np.inf, DK), PHI4, levels=(0.5, 1, 2))
           for k, net in (("uni", M.uniform(0.58, 31)), ("ss", M.self_similar(0.58, 5))) for DK in (1e4, 1e3, 1e2)}
assert_check_values(M.check_rows(C, GAIN, {k: {DK: CURVES4[k, DK][[2, 5]] for DK in (1e4, 1e3, 1e2)} for k in ("uni", "ss")}), page=PAGE)
front_rows = {f"{law}_n1_catalyst_at_1pct_loss": CONTENT[law, 0.01, "less"] for law in C}
front_rows |= {f"{law}_n3_yield_ratio_equal_catalyst": EQUAL[law]["ratio"] for law in C}
front_rows |= {f"{law}_n4_uniform31_over_best15": U31[law] for law in C}
for g, n in ((3, 7), (5, 31)):
    c = PORES["mol", g]
    front_rows |= {f"mol_n2_{n}_yield_ratio": c["best"]["Y"] / c["ss"]["Y"], f"mol_n2_{n}_eta_ratio": c["ss"]["eta"] / c["best"]["eta"]}
assert_check_values(front_rows, name="check_values_front.csv", page=PAGE)
clock("check values", _s)

# %% [markdown]
# The check rows come from Galerkin finite elements with their own optimiser: another discretisation, which approaches the yield from above, and another gradient. They share
# with the page the geometry, the crossing rule and the symmetry. The ten geometry rows only guard the transcription. Twelve rows on the order of the pores are checked, but no statement of this page rests on them.

# %% [markdown]
# ## Results
#
# ### The drawn figures and the printed numbers
#
# First: does the model reproduce the paper? The scores are root-mean-square distances to the digitised curves in decades. One pixel is 0.0031 decades in Fig. 4, 0.0049 in Fig. 6 and 0.0020 in Fig. 5.

# %%
HALF, PRINTED, EQ4 = (True, True), (False, False), (False, True)
READINGS = {HALF: "half side in Eqs. 3 and 4", PRINTED: "full side, as printed", EQ4: "half side in Eq. 4 only"}
KIND = {"uni": "uniform", "ss": "fractal"}
PHI6 = 10 ** np.linspace(0.68, 3.27, 9)


def fig4(kind, half=HALF, phis=PHI4, levels=(0.5, 1, 2), known=None, **defect):
    """Deviations from the three curves of Fig. 4 (31 x 31 pores, porosity 0.58); ``known`` holds curves already computed."""
    net = M.uniform(0.58, 31) if kind == "uni" else M.self_similar(0.58, 5)
    t = DATA["fig4"][DATA["fig4"].network == KIND[kind]]
    dev, x, curves = [], [], {}
    for DK in (1e4, 1e3, 1e2):
        q = t[np.isclose(t.DK_over_De_label.astype(float), DK) & (t.phi_star < 1.01 * phis[-1])]
        curves[DK] = known[kind, DK] if known else M.eta_curve(net, (np.inf, DK), phis, half, levels, **defect)
        dev.append(M.deviations(phis, curves[DK], q.phi_star.values, q.eta.values))
        x.append(q.phi_star.values)
    dev, x = np.concatenate(dev), np.concatenate(x)
    return {"low": M.rms(dev[x < 100]), "all": M.rms(dev), "n_low": int(np.sum(x < 100)), "n": len(x), "curves": curves}


def fig6(kind, half=EQ4, phis=PHI6, levels=(1, 2, 4)):
    """Deviations from Fig. 6 (15 x 15 pores, porosity 0.5)."""
    net = M.uniform(0.5, 15) if kind == "uni" else M.self_similar(0.5, 4)
    t = DATA["fig6"][DATA["fig6"].network == KIND[kind]]
    y = M.eta_curve(net, (np.inf, 2e3), phis, half, levels) * 0.5 * phis ** 2
    x = t.phi_star.values
    dev = M.deviations(phis, y, x, t.Y_star.values)
    return {"low": M.rms(dev[x < 300]), "all": M.rms(dev), "n_low": int(np.sum(x < 300)), "n": len(x), "curve": y}


def fig5(gen=4, first=0):
    """Best uniform and self-similar network at the five moduli of Fig. 5 (from number ``first``), with the drawn values."""
    out, phis = {}, 10 ** np.array([0.5, 1.0, 1.5, 2.0, 2.5])[first:]
    for kind in ("uni", "ss"):
        read = DATA["fig5"][DATA["fig5"].network == KIND[kind]].eta.values[first:]
        rows = [M.optimised_eta(kind, gen, "kn", p) for p in phis]
        out[kind] = {"rows": rows, "read": read, "dev": np.array([np.log10(r["eta"] / v) for r, v in zip(rows, read)])}
    return out


_s = time.time()
F4 = {k: fig4(k, known=CURVES4) for k in KIND}
F6 = {k: fig6(k) for k in KIND}
F5 = fig5()
# the competing lengths and the narrower crossing are far off, so one grid is enough for them (its error is shown below)
ONE = dict(levels=(1,))
ALT4 = {(k, h): fig4(k, h, **ONE) for k in KIND for h in (PRINTED, EQ4)}
ALT6 = {(k, h): fig6(k, h, **ONE) for k in KIND for h in (PRINTED, HALF)}
CROSS = {"min": fig4("ss", cross="min", **ONE), "sum": fig4("ss", phis=10 ** np.linspace(0.5, 2.0, 5), cross="sum")}
ONE_GRID = max(np.abs(np.log10(M.eta_curve(M.uniform(0.58, 31), (np.inf, DK), PHI4[[2, 5]], levels=(1,)) / CURVES4["uni", DK][[2, 5]])).max() for DK in (1e4, 1e2))
F5_7 = fig5(gen=3, first=3)
SUM5 = np.log10(M.optimised_eta("uni", 4, "kn", 100.0, cross="sum")["eta"] / F5["uni"]["read"][3])
clock("Figs. 4, 5 and 6", _s)

print("rms distance in decades (Fig. 4: reads below phi* = 100, Fig. 6: below 300)")
print(f"{'reading':<28}{'Fig. 4 uniform':>16}{'self-similar':>14}{'Fig. 6 uniform':>16}{'self-similar':>14}")
for h in READINGS:
    a = [F4[k]["low"] if h == HALF else ALT4[k, h]["low"] for k in KIND]
    b = [F6[k]["low"] if h == EQ4 else ALT6[k, h]["low"] for k in KIND]
    print(f"{READINGS[h]:<28}{a[0]:16.4f}{a[1]:14.4f}{b[0]:16.4f}{b[1]:14.4f}")
print(f"all reads, chosen readings   Fig. 4: {F4['uni']['all']:.4f}, {F4['ss']['all']:.4f} ({F4['uni']['n']} and {F4['ss']['n']} reads)"
      f"   Fig. 6: {F6['uni']['all']:.4f}, {F6['ss']['all']:.4f} ({F6['uni']['n']} and {F6['ss']['n']} reads)")
print(f"Fig. 4 self-similar, crossing with the narrower pore {CROSS['min']['low']:.4f}, with the sum of the widths {CROSS['sum']['low']:.4f}")
print(f"error of one grid at phi* = 10 and 100, uniform network: {ONE_GRID:.4f} decades")
print("Fig. 5, log10(model/read) at phi* = 3.16, 10, 31.6, 100, 316 (7 x 7 pores: 100 and 316)")
for k in KIND:
    print(f"  {KIND[k]:<8} 15 x 15: " + " ".join(f"{v:8.4f}" for v in F5[k]["dev"]) + "    7 x 7: " + " ".join(f"{v:8.4f}" for v in F5_7[k]["dev"]))

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
FINE4, FINE6 = np.geomspace(PHI4[0], PHI4[-1], 60), np.geomspace(PHI6[0], PHI6[-1], 60)
for k, st in (("uni", "-"), ("ss", "--")):
    for DK, y in F4[k]["curves"].items():
        ax[0].loglog(FINE4, 10 ** M.CubicSpline(np.log10(PHI4), np.log10(y))(np.log10(FINE4)), st, color=COLORS[k], lw=1.3)
        t = DATA["fig4"][(DATA["fig4"].network == KIND[k]) & np.isclose(DATA["fig4"].DK_over_De_label.astype(float), DK)]
        ax[0].loglog(t.phi_star[::4 if k == "ss" else 1], t.eta[::4 if k == "ss" else 1], ".", ms=4, color=COLORS[k])
    ax[1].loglog(10 ** np.linspace(0.5, 2.5, 5), [r["eta"] for r in F5[k]["rows"]], st, color=COLORS[k], lw=1.3, label=f"{'uniform' if k == 'uni' else 'self-similar'}, page")
    ax[1].loglog(10 ** np.linspace(0.5, 2.5, 5), F5[k]["read"], "o", ms=5, mfc="none", color=COLORS[k], label="digitised")
    ax[2].loglog(FINE6, 10 ** M.CubicSpline(np.log10(PHI6), np.log10(F6[k]["curve"]))(np.log10(FINE6)), st, color=COLORS[k], lw=1.3)
    t = DATA["fig6"][DATA["fig6"].network == KIND[k]]
    ax[2].loglog(t.phi_star, t.Y_star, ".", ms=4, color=COLORS[k])
tri = DATA["fig5"][DATA["fig5"].network == "overall optimum"].iloc[0]
ax[1].loglog(tri.phi_star, tri.eta, "^", color=COLORS["best"], ms=8, label="overall optimum, digitised")
ax[1].loglog(100, C["kn"]["best"]["eta"], "+", color="k", ms=10, label="best network, page")
for a, title, yl in zip(ax, ("Fig. 4: 31 x 31, porosity 0.58, $D_K/D_e=10^4,10^3,10^2$", "Fig. 5: best networks, $D_K/D_e=10^3$", "Fig. 6: 15 x 15, porosity 0.5"),
                        (r"$\eta$", r"$\eta$", r"$Y^*$")):
    a.set(xlabel=r"$\phi^*$ (axis of the figure)", ylabel=yl)
    a.set_title(title, fontsize=10)
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
_s = time.time()
INSETS = {}
for lam in (None, 2.0):
    INSETS[lam] = []
    for f, e, g in ((4, 0.58, 5), (6, 0.5, 4)):
        for axis in "xy":
            t = DATA["insets"]
            t = t[(t.figure == f) & (t.network == "fractal") & (t.axis == axis)].iloc[1:-1]     # first and last run: frame
            INSETS[lam].append(M.inset_fit(M.self_similar(e, g, lam), t.start_px.values, t.end_px.values))


def drawn_optima(phi_used=lambda phi: phi):
    """Yield of the nine drawn 7 x 7 networks over the best network of the page, and over its best uniform one."""
    out = {}
    for (panel, phi), t in DATA["fig1"].groupby(["panel", "phi_star"]):
        law = {"a": "mol", "b": "kn", "c": "mix"}[panel]
        phi2, kw = M.case(law, phi_used({31.6: 10 ** 1.5}.get(phi, phi)))
        net = M.drawn_network(t.start.values, t.end.values, t.pixel.values)
        y = M.Pellet(*net, **kw).solve(phi2)["Y"]
        best = M.best_network([net, M.self_similar(0.6, 3)], phi2, kw, refine=False)["Y_coarse"]
        out[panel, phi] = (y / best, y / M.Pellet(*M.uniform(0.6, 7), **kw).solve(phi2)["Y"], float(min(net[0]) / t.pixel.values[0]))
    return out


DRAWN = drawn_optima()
clock("insets and drawn networks", _s)
print("insets, rms of the pore edges in pixels (Fig. 4 x, y; Fig. 6 x, y): "
      + "; ".join(f"{'strict self-similarity' if k is None else 'lambda = 2'}: " + ", ".join(f"{v:.2f}" for v in r) for k, r in INSETS.items()))
print("yield of the drawn 7 x 7 networks of Fig. 1 over the best 7 x 7 network found here")
for p, name in (("a", "molecular"), ("b", "Knudsen"), ("c", "both")):
    print(f"  {name:<10}" + "  ".join(f"phi* {phi:g}: {DRAWN[p, phi][0]:.4f}" for phi in (10.0, 31.6, 100.0)))

# %%
_s = time.time()
SERIES = {("mol", 100.0): C["mol"], ("mix", 100.0): C["mix"], ("kn", 100.0): C["kn"]}
for law, phi in (("mol", 10.0), ("mol", 10 ** 1.5), ("mix", 10.0), ("kn", 10.0), ("kn", 10 ** 1.5)):
    SERIES[law, phi] = M.compare(law, phi, n_random=2 if law == "kn" else 0, with_uniform=law == "mol", refine=False, eps_level=1)
SERIES["mol", 10 ** 2.25] = M.compare("mol", 10 ** 2.25)
KN31 = PORES["kn", 5]["ss"], UNI31["kn"]                                              # modulus 100
MOL31 = tuple(M.optimised_eta(k, 5, "mol", 10 ** 1.5, level=1, levels=(0.5, 1, 2)) for k in ("ss", "uni"))   # 31.6
clock("series over the modulus", _s)


def ratio(a, b, q):
    """Quantity ``q`` of result ``a`` over that of ``b``."""
    return a[q] / b[q]


m178 = SERIES["mol", 10 ** 2.25]
PRINTED_NUMBERS = [
    ("equal porosity 0.58, 31 x 31, molecular: gain in yield", "max. 5%, p. 816", GAIN["mol"]["gain"], f"largest, at phi* {GAIN['mol']['phi']:.0f}"),
    ("the same, Knudsen", "up to 40%, p. 817", GAIN["kn"]["gain"], f"largest, at phi* {GAIN['kn']['phi']:.0f}"),
    ("both optimised, 31 x 31, molecular: yield", "<5%, p. 817", ratio(*MOL31, "Y"), "at phi* 31.6"),
    ("the same, Knudsen, phi* 100", "~40%, p. 817", ratio(*KN31, "Y"), "at phi* 100"),
    ("both optimised, 15 x 15, molecular: eta", "up to 25%, p. 817", ratio(C["mol"]["ss"], C["mol"]["uni"], "eta"), f"at phi* 100; {ratio(m178['ss'], m178['uni'], 'eta'):.3f} at 178"),
    ("both optimised, 31 x 31, Knudsen: eta", "up to 120%, p. 817", ratio(*KN31, "eta"), "at phi* 100"),
    ("best over self-similar yield, 15 x 15, molecular", "~15%, p. 817", ratio(C["mol"]["best"], C["mol"]["ss"], "Y"), "at phi* 100"),
    ("best over uniform yield, the same", "~15%, p. 817", ratio(C["mol"]["best"], C["mol"]["uni"], "Y"), "at phi* 100"),
]
print(f"{'ratio (self-similar over uniform unless named)':<58}{'printed':<22}{'page':>7}")
for what, printed, v, note in PRINTED_NUMBERS:
    print(f"{what:<58}{printed:<22}{v:7.3f}  {note}")

# %%
miss = F5["ss"]["rows"][-1]


def self_similar_with_eta(eta, phi_star=10 ** 2.5):
    """Self-similar 15 x 15 Knudsen network with a given effectiveness factor: porosity, yield over the best."""
    phi2, kw = M.case("kn", phi_star)
    r = M.find_roots(lambda e: M.Pellet(*M.self_similar(e, 4), level=2, **kw).solve(phi2)["eta"] - eta, 0.6, 0.95, n_scan=8, xtol=1e-6)
    if len(r["roots"]) != 1:
        raise RuntimeError("no single root")
    e = r["roots"][0]
    return e, M.extrapolated(M.self_similar(e, 4), phi2, kw)["Y"]


E316, Y316 = self_similar_with_eta(F5["ss"]["read"][-1])
say("""The curves of Figs. 4 and 5 follow with half the side as length in both equations, those of Fig. 6 with half the side in Eq. 4
only; which length the authors had in mind is not printed. The insets fit strict self-similarity better than a ratio of 2. The rule that takes the sum of two crossing widths scores
<<s:.4f>> on the self-similar curves of Fig. 4, close to the <<m:.4f>> of the wider pore, so Fig. 4 does not decide between these two; at the uniform point of Fig. 5 at a modulus of 100 the sum misses by <<u:.3f>> decades and the wider pore by <<w:.3f>>.

The four gains in yield of the self-similar over the uniform network come out as printed. The ~15% comes out as <<g15:.1f>> % over the self-similar
and <<g15u:.1f>> % over the uniform network. The two "up to" values for the effectiveness factor depend on the range of the modulus, which the paper does not give.

The drawn 7 x 7 optima reach at least <<d:.3f>> of the best yield found here in seven of the nine panels, and none exceeds it. The two others (Knudsen, moduli 10 and 31.6) reach <<b1:.3f>> and
<<b2:.3f>>. The cause is not established: the Knudsen panel at 31.6 has no pore thinner than <<t32:.1f>> pixels, while the panels of the other laws with pores of <<ta:.1f>> and <<tc:.1f>> pixels
reach at least <<x:.3f>>; the Knudsen panel at 10 has a pore of <<t10:.1f>> pixels, so pixels are not excluded there.

**One point is missed.** At a modulus of 316 the best self-similar network has an effectiveness factor of <<e1:.3f>>, the digitised one is <<e2:.3f>>. A network with the digitised value has a porosity of
<<p2:.3f>> instead of <<p1:.3f>> and yields <<l:.1f>> % less. The cause is not established. 7 x 7 pores miss this modulus too, by <<a7:.2f>> (self-similar) and <<b7:.2f>> (uniform) decades. The point illustrates what follows: a small loss of yield goes with a large change of effectiveness factor.""",
    s=CROSS["sum"]["low"], u=abs(SUM5), w=abs(F5["uni"]["dev"][3]), m=F4["ss"]["low"], d=sorted(v[0] for v in DRAWN.values())[2], b1=DRAWN["b", 10.0][0], b2=DRAWN["b", 31.6][0],
    g15=100 * (ratio(C["mol"]["best"], C["mol"]["ss"], "Y") - 1), g15u=100 * (ratio(C["mol"]["best"], C["mol"]["uni"], "Y") - 1),
    t32=DRAWN["b", 31.6][2], t10=DRAWN["b", 10.0][2], ta=DRAWN["a", 10.0][2], tc=DRAWN["c", 10.0][2], x=min(DRAWN["a", 10.0][0], DRAWN["c", 10.0][0]),
    a7=abs(F5_7["ss"]["dev"][1]), b7=abs(F5_7["uni"]["dev"][1]),
    e1=miss["eta"], e2=F5["ss"]["read"][-1], p1=miss["eps"], p2=E316, l=100 * (1 - Y316 / miss["Y"]))

# %% [markdown]
# ### The best networks, and how sure they are
#
# "Best" means the best of the starts that were run.

# %%
N_RANDOM, SPREAD_W = {"mol": 4, "kn": 7}, 1.5
_s = time.time()


def wide_starts(law, n):
    """Coarse yields reached from ``n`` widely scattered starts, over the best yield known."""
    c = C[law]
    r = M.best_network(M.random_starts(c["nets"]["ss"], n, spread=SPREAD_W, seed=2), c["phi2"], c["kw"], refine=False, ftol=1e-7)
    return r["relative"] * r["Y_coarse"] / c["opt"]["Y_coarse"]


STARTS = {law: wide_starts(law, n) for law, n in N_RANDOM.items()}
clock("random starts", _s)
print("15 x 15 pores, phi* = 100")
print(f"{'law':<11}{'network':<20}{'porosity':>9}{'eta':>9}{'Y*':>10}{'best/this, yield':>18}{'this/best, eta':>16}{'order':>7}")
for law, c in C.items():
    for k in ("best", "ss", "uni"):
        r = c[k]
        print(f"{NAMES[law]:<11}{LABELS[k]:<20}{r['eps']:9.4f}{r['eta']:9.4f}{r['Y']:10.1f}{c['best']['Y'] / r['Y']:18.4f}{r['eta'] / c['best']['eta']:16.4f}{r['order']:7.2f}")
print("random starts: number within 0.1 % of the best yield, and the range reached (these depend on the machine's round-off)")
for law, v in STARTS.items():
    print(f"  {NAMES[law]:<10} (here {np.sum(v > 1 - 1e-3)} of {len(v)}, {v.min():.4f} to {v.max():.5f})")

# %%
fig, ax = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained")
for j, (law, c) in enumerate(C.items()):
    for i, k in enumerate(("best", "ss")):
        p = M.Pellet(*c["nets"][k], level=1, **c["kw"])
        p.solve(c["phi2"])
        q = np.block([[p.c, p.c[:, ::-1]], [p.c[::-1], p.c[::-1, ::-1]]])
        s = np.block([[p.solid, p.solid[:, ::-1]], [p.solid[::-1], p.solid[::-1, ::-1]]])
        x = np.concatenate([p.x_f, 1 - p.x_f[-2::-1]])
        im = ax[i, j].pcolormesh(x, x, np.where(s, q, np.nan), cmap="viridis", vmin=0, vmax=1)
        ax[i, j].set(aspect="equal", xticks=[], yticks=[])
        ax[i, j].set_facecolor("black")
        ax[i, j].grid(False)
        ax[i, j].set_title(f"{NAMES[law]}, {LABELS[k]}\nporosity {c[k]['eps']:.2f}, yield {c[k]['Y']:.0f}", fontsize=10)
fig.colorbar(im, ax=ax, label="$c/C_0$ in the nanoporous blocks (pores black)", shrink=0.7)
plt.show()

# %%
say("""The best networks start from the best self-similar and the best uniform network; those with 31 pores, the one on the full side, those at other $D_0/D_e$ and those
at moduli below 100 with both resistances and with Knudsen diffusion start from the self-similar one (the last with two random starts for Knudsen diffusion). As a check,
random networks were optimised too (<<a:d>> molecular, <<b:d>> Knudsen, none for both resistances), in which the logarithm of every size of the self-similar one is shifted by
normal noise with a standard deviation of <<s:.1f>> (a factor <<f:.1f>>); their yields are compared on the coarse grid.""", a=N_RANDOM["mol"], b=N_RANDOM["kn"], s=SPREAD_W, f=np.exp(SPREAD_W))

# %%
say("""The best network yields <<g1:.1f>> % more than the best self-similar one with molecular diffusion, <<g2:.1f>> % more with both resistances and <<g3:.1f>> % more with Knudsen diffusion.
The paper prints ~15% for the first. It gives no number for the other two, but calls the yield "significantly higher" "for all considered transport mechanisms"
(p. 817). Against the uniform network the page finds that too; against the self-similar one it does not, for Knudsen diffusion at a modulus of 100. This is the case of Fig. 5, the only figure of the paper
that draws the effectiveness factor of the overall optimum. This order of the three laws belongs to the modulus 100 and to these diffusivity ratios:
at a modulus of 10 the gaps are <<t1:.1f>>, <<t2:.1f>> and <<t3:.1f>> %, in the opposite order.

The optimum is one and the same from most wide starts with molecular diffusion. With Knudsen diffusion many of the wide starts end in poorer networks, so there the best of a few runs
is not safely the best network. All best porosities in the table are above 0.5. For many channels and molecular diffusion Johannessen et al. (2007) find an optimum below 0.5, and suggest that the finite number of channels, and in some cases Knudsen diffusion,
may be behind the higher values of the 2004 paper (p. 4249).""",
    g1=100 * (ratio(C["mol"]["best"], C["mol"]["ss"], "Y") - 1), g2=100 * (ratio(C["mix"]["best"], C["mix"]["ss"], "Y") - 1),
    g3=100 * (ratio(C["kn"]["best"], C["kn"]["ss"], "Y") - 1),
    **{f"t{i}": 100 * (ratio(SERIES[law, 10.0]["best"], SERIES[law, 10.0]["ss"], "Y") - 1) for i, law in enumerate(("mol", "mix", "kn"), 1)})

# %% [markdown]
# ### The yield against the catalyst content
#
# Now fix the catalyst content and optimise the shape of the network anew at each content. The upper envelope in the figure is the best that any network found here does with that much catalyst.

# %%
_s = time.time()
GRID = np.round(np.linspace(0.6, 1.4, 9), 10)
CURVES = {}
for law, c in C.items():
    f = FRONT[law]
    y = np.array([f.at(x) for x in GRID])
    M.one_maximum(y)                       # one hump over the whole range shown
    fine = np.linspace(0.55, 1.6, 22)
    CURVES[law] = {"best": (GRID, y), "loss80": 1 - f.at(0.8)}
    for k, make in (("ss", lambda e: M.self_similar(e, 4)), ("uni", lambda e: M.uniform(e, 15))):
        CURVES[law][k] = (fine, np.array([M.Pellet(*make(1 - x * f.s0), **c["kw"]).solve(c["phi2"])["Y"] / f.Y0 for x in fine]))
FLAT = {10.0: M.Front(SERIES["mol", 10.0]).content_at_loss(0.01, 0.8, 1.0), 10 ** 1.5: M.Front(SERIES["mol", 10 ** 1.5]).content_at_loss(0.01, 0.7, 1.0)}
FULL = M.compare("mol", half=PRINTED, with_uniform=False, refine=False, eps_level=1)
FULL_CONTENT = M.Front(FULL).content_at_loss(0.01, 0.7, 1.0)
LEVEL2 = dict(C["mol"], kw=dict(C["mol"]["kw"], level=2), opt={"coarse": C["mol"]["nets"]["best"]})
LOSS80_L2 = 1 - M.Front(LEVEL2).at(0.8)          # the same loss on the next grid
FLAT_D = {D: M.Front(M.compare((D, np.inf), with_uniform=False, refine=False, eps_level=1)).content_at_loss(0.01, 0.5, 1.0, 5) for D in (30.0, 300.0)}
clock("fronts, numbers of pores", _s)

fig, ax = plt.subplots(2, 3, figsize=(12.5, 7), sharex=True, sharey="row")
for j, law in enumerate(C):
    for k in ("best", "ss", "uni"):
        x, y = CURVES[law][k]
        o = np.argsort(x)
        ax[0, j].plot(x[o], y[o], "o-" if k == "best" else "-", ms=4, color=COLORS[k], label="best at this content" if k == "best" else ("self-similar" if k == "ss" else "uniform"))
        ax[1, j].plot(x[o], y[o] / x[o], "o-" if k == "best" else "-", ms=4, color=COLORS[k])
        x0 = (1 - C[law][k]["eps"]) / FRONT[law].s0
        ax[0, j].plot(x0, C[law][k]["Y"] / C[law]["best"]["Y"], "*", ms=13, color=COLORS[k], mec="k")
        ax[1, j].plot(x0, C[law][k]["Y"] / C[law]["best"]["Y"] / x0, "*", ms=13, color=COLORS[k], mec="k")
    ax[0, j].axvspan(CONTENT[law, 0.01, "less"], CONTENT[law, 0.01, "more"], color=COLORS["best"], alpha=0.12, lw=0)
    ax[1, j].axvspan(CONTENT[law, 0.01, "less"], CONTENT[law, 0.01, "more"], color=COLORS["best"], alpha=0.12, lw=0)
    ax[0, j].set_title(f"{NAMES[law]}" + (" resistances" if law == "mix" else " diffusion"), fontsize=11)
    ax[1, j].set_xlabel("catalyst content / that of the best network")
ax[0, 0].set_ylabel("yield / best yield")
ax[1, 0].set_ylabel("eff. factor / best network's")
ax[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("Near its best the yield is flat in the catalyst content, the effectiveness factor is not (15 x 15 pores, modulus 100). Stars: best of each family. Band: 1 % of yield.", fontsize=10)
fig.tight_layout()
plt.show()

print("catalyst content, over that of the best network, at a given loss of yield (re-optimised), and the effectiveness factor there")
for law in C:
    for loss in (0.001, 0.01):
        a, b = CONTENT[law, loss, "less"], CONTENT[law, loss, "more"]
        print(f"  {NAMES[law]:<10} loss {100 * loss:.1f} %: content {a:.3f} to {b:.3f}, effectiveness factor {(1 - loss) / b:.3f} to {(1 - loss) / a:.3f} of the best network's")

# %%
say("""**Near the best yield the catalyst content is a loose choice at this modulus.** With molecular diffusion a network re-optimised for 20 % less catalyst loses <<l:.1f>> % of the yield, and its effectiveness factor is
<<e:.2f>> times that of the best network. At a loss of exactly 1 % the content is <<a:.3f>> (molecular), <<b:.3f>> (both) and <<k:.3f>> (Knudsen) of that of the best network.

Contents and yields in this section are from the coarse grid, relative to the best network on the same grid. On the next grid 20 % less catalyst costs <<f2g:.2f>> % instead of <<l2:.2f>> %.

So the effectiveness factor of "the best network" is hardly a property of the optimum: networks within 0.1 % of the best yield have values from <<r1:.2f>> to <<r2:.2f>> times that of the best one (molecular).
The best self-similar network has <<s:.0f>> % less catalyst than the best network, so with almost the same effectiveness factor its yield is lower by about the same <<s:.0f>> % (the identity above).

**The flatness grows with the modulus** (molecular): 1 % of yield is worth <<f1:.0f>> % of the catalyst at a modulus of 10, <<f2:.0f>> % at 31.6 and <<f3:.0f>> % at 100. It falls with a faster pore: <<d30:.0f>> % at $D_0/D_e=30$ and <<d300:.0f>> % at 300, at a modulus of 100. *On the full side*, as Eq. 3 is printed, the case
of the paper is the same model at half the modulus: 1 % of yield is then worth <<g1:.0f>> % of the catalyst, the best network yields <<g2:.1f>> % more than the self-similar one, and the ratio of their effectiveness factors is <<g3:.3f>>.""",
    l=100 * CURVES["mol"]["loss80"], e=(1 - CURVES["mol"]["loss80"]) / 0.8, a=CONTENT["mol", 0.01, "less"], b=CONTENT["mix", 0.01, "less"], k=CONTENT["kn", 0.01, "less"],
    r1=0.999 / CONTENT["mol", 0.001, "more"], r2=0.999 / CONTENT["mol", 0.001, "less"], s=100 * (1 - (1 - C["mol"]["ss"]["eps"]) / (1 - C["mol"]["best"]["eps"])),
    f2g=100 * LOSS80_L2, l2=100 * CURVES["mol"]["loss80"], d30=100 * (1 - FLAT_D[30.0]), d300=100 * (1 - FLAT_D[300.0]),
    f1=100 * (1 - FLAT[10.0]), f2=100 * (1 - FLAT[10 ** 1.5]), f3=100 * (1 - CONTENT["mol", 0.01, "less"]),
    g1=100 * (1 - FULL_CONTENT), g2=100 * (ratio(FULL["best"], FULL["ss"], "Y") - 1), g3=ratio(FULL["ss"], FULL["best"], "eta"))

# %% [markdown]
# ### At equal catalyst content
#
# The paper means activity per unit catalyst mass, and says so (p. 817). That measure has no maximum of its own: it tends to 1 as the pellet is emptied. So it needs a reference with the same catalyst
# content. The table gives the best self-similar network that reference.

# %%
print("best network at the catalyst content of the best self-similar one, over that self-similar network")
for law in C:
    print(f"  {NAMES[law]:<10} yield ratio {EQUAL[law]['ratio']:.4f}, effectiveness factor ratio {EQUAL[law]['eta_ratio']:.4f} (the same number, by the identity);"
          f"  each at its own content: {ratio(C[law]['best'], C[law]['ss'], 'eta'):.4f}")
say("""At equal content the best network does <<a:.1f>> % better than the self-similar one with molecular diffusion, <<b:.1f>> % with both resistances and <<c:.1f>> % with Knudsen diffusion, in yield and in effectiveness factor alike.
The almost equal effectiveness factors of the two optima do not show this difference. With Knudsen diffusion at this ratio the self-similar network is close to the best by either measure.""",
    a=100 * (EQUAL["mol"]["ratio"] - 1), b=100 * (EQUAL["mix"]["ratio"] - 1), c=100 * (EQUAL["kn"]["ratio"] - 1))

# %% [markdown]
# ### The number of pores

# %%
print("phi* = 100")
print(f"{'law':<11}{'pores':>7}{'best/self-similar, yield':>26}{'self-similar/best, eta':>24}{'porosity best':>15}{'self-similar':>14}")
for (law, g), c in sorted(PORES.items(), key=lambda q: (q[0][0] != "mol", q[0][1])):
    print(f"{NAMES[law]:<11}{2 ** g - 1:7d}{ratio(c['best'], c['ss'], 'Y'):26.2f}{ratio(c['ss'], c['best'], 'eta'):24.2f}{c['best']['eps']:15.2f}{c['ss']['eps']:14.2f}")
print("best uniform 31 x 31 over best 15 x 15 network, yield: " + ", ".join(f"{NAMES[law]} {v:.3f}" for law, v in U31.items()))
say("""The Knudsen network with <<n:d>> pores comes from one start; its effectiveness factor ratio is uncertain by some per cent.""", n=2 ** 5 - 1)
say("""With molecular diffusion the ratio of the two effectiveness factors falls from <<a:.2f>> (7 pores) through <<b:.2f>> (15) to <<c:.2f>> (31), while the yield gap stays between <<lo:.0f>> and <<hi:.0f>> %. The equality at 15 pores is a crossing, not a property of self-similar networks.

**All these comparisons hold at a fixed number of pores**, as in the paper ("with the same number of pores", p. 817). With molecular diffusion a plain uniform grid of 31 x 31 pores yields <<u:.0f>> % more than the best
network of 15 x 15. With both resistances and with Knudsen diffusion it yields <<v:.0f>> and <<w:.0f>> % less, because narrow pores then conduct less. Johannessen et al. (2007) give the general result for molecular diffusion in pellets without corners, and in squares when only the skin contributes to the yield (p. 4252): with many
straight channels the best network needs no branches, and channels of constant diameter do almost as well. They explain why the 2004 paper and a later study of the square (Wang et al., not read here) differ by the "limited number of channels" of the 2004 paper, which "accentuate finite-size effects, in particular, the role played by corners and edges" (p. 4246).
The page tests neither the general result nor the explanation: its pores cross, and 31 per side is far from the many channels meant (about 1000 at this modulus, p. 4248). At 31 x 31 pores the best network still yields <<n31:.0f>> % more than the best uniform grid.""",
    n31=100 * (ratio(PORES["mol", 5]["best"], PORES["mol", 5]["uni"], "Y") - 1),
    a=ratio(PORES["mol", 3]["ss"], PORES["mol", 3]["best"], "eta"), b=ratio(C["mol"]["ss"], C["mol"]["best"], "eta"), c=ratio(PORES["mol", 5]["ss"], PORES["mol", 5]["best"], "eta"),
    lo=100 * (min(ratio(PORES["mol", g]["best"], PORES["mol", g]["ss"], "Y") for g in (3, 4, 5)) - 1), hi=100 * (max(ratio(PORES["mol", g]["best"], PORES["mol", g]["ss"], "Y") for g in (3, 4, 5)) - 1),
    u=100 * (U31["mol"] - 1), v=100 * (1 - U31["mix"]), w=100 * (1 - U31["kn"]))

# %% [markdown]
# ## Validation
#
# Two limits with a closed form, the balance, the gradient, and the grid.
#
# - **Solid square.** Pores of the same diffusivity as the blocks and a porosity of $10^{-6}$ leave a homogeneous square with a known series.
# - **Infinitely fast pores.** Every block then sees $C_0$ on its sides, and the effectiveness factor is that series on one block.
# - **Balance.** The flux through the sides equals the reaction. It holds by construction of the finite volumes, so it is an identity and shows only that the solve is accurate.
# - **Gradient.** Adjoint against central differences of the full solve, at a random network with distinct pore widths. Where two crossing pores are equally wide the yield has a kink with
#   Knudsen diffusion and with both resistances, because the wider pore sets the crossing; there the two differ. The self-similar and uniform starts are such networks.
# - **Grid.** The order from three grids (self-convergence), and the Richardson limit against the finite elements, which are the independent route. The orders stay below 2; the flux is weakly singular at the corners of the blocks, and
#   the page did not test whether that is the reason.

# %%
LEVELS = (1, 2, 4)


def limits(eps_solid=1e-6, D0_fast=1e9):
    """Relative gap of the Richardson limits to the two closed forms (the worse of two moduli for the solid square)."""
    solid = max(abs(M.extrapolated(M.uniform(eps_solid, 1), p2, {"D0": 1.0}, (2, 4, 8))["Y"] / (p2 * (1 - eps_solid)) / M.solid_square_eta(p2) - 1) for p2 in (10.0, 100.0))
    net = M.self_similar(0.81, 4)
    fast = abs(M.extrapolated(net, 4e4, {"D0": D0_fast})["Y"] / (4e4 * M.catalyst(net)) / M.solid_square_eta(4e4 * net[1][0] ** 2) - 1)
    return {"c14_solid": solid, "c14_fast": fast}


CHECK = load_data("check_values.csv", page=PAGE).set_index("name").value


def grid_study(laws=tuple(C), **defect):
    """Orders, Richardson limits against the finite elements, flux balance and round-off on the three grids."""
    out, orders, flux, noise = {}, [], 0.0, 0.0
    for law in laws:
        c = C[law]
        for k, net in c["nets"].items():
            s = [M.Pellet(*net, level=q, **c["kw"], **defect).solve(c["phi2"]) for q in LEVELS]
            y = [v["Y"] for v in s]
            r = M.observed_orders(lambda q: y[LEVELS.index(q)], LEVELS)
            gap = max(abs(v["Y_flux"] / v["Y"] - 1) for v in s)
            orders.append(r["orders"][-1])
            flux, noise = max(flux, gap), max(noise, gap * y[-1] / abs(y[-1] - y[-2]))
            if k == "ss" and law != "mix":
                out[f"c15_order_{law}"] = r["orders"][-1]
                out[f"c15_gap_{law}"] = abs(float(r["extrapolated"]) / CHECK[f"{law}_fra_Ystar"] - 1)
    return out | {"c15_order_least": min(orders), "c15_order_most": max(orders), "c17_flux": flux, "c15_noise": noise}


def gradient_gap(law, adjoint=True):
    """Largest difference between the adjoint gradient and central differences of the solve, over the largest entry.

    At a random network: with Knudsen diffusion and both resistances the yield has a kink where two crossing pores are equally wide.
    """
    phi2, kw = C[law]["phi2"], C[law]["kw"]
    q = np.log(M.segments(*M.random_starts(C[law]["nets"]["ss"], 1)[0]))
    _, g = M.yield_and_gradient(q, phi2, kw, adjoint=adjoint)
    y = [[M.Pellet(*M.from_segments(M.sizes(q + s * e)), **kw).solve(phi2)["Y"] for s in (1, -1)] for e in 1e-5 * np.eye(len(q))]
    ref = np.array([(a - b) / 2e-5 for a, b in y])
    return float(np.max(np.abs(g - ref)) / np.max(np.abs(ref)))


_s = time.time()
LIM, STUDY = limits(), grid_study()
GRAD = {law: gradient_gap(law) for law in ("mol", "kn")}
clock("validation", _s)
print(f"closed forms, relative gap: solid square {LIM['c14_solid']:.1e}, infinitely fast pores {LIM['c14_fast']:.1e}")
print(f"order of the yield, self-similar networks: molecular {STUDY['c15_order_mol']:.2f}, Knudsen {STUDY['c15_order_kn']:.2f}; all nine networks {STUDY['c15_order_least']:.2f} to {STUDY['c15_order_most']:.2f}")
print(f"Richardson limit against the finite elements: molecular {STUDY['c15_gap_mol']:.1e}, Knudsen {STUDY['c15_gap_kn']:.1e}")
print(f"flux through the sides against reaction: below 1e-10 (here {STUDY['c17_flux']:.0e}); as a part of the finest grid difference below 1e-6 (here {STUDY['c15_noise']:.0e})")
print(f"adjoint gradient against differences: below 1e-5 (here {GRAD['mol']:.0e}, {GRAD['kn']:.0e})")

# %% [markdown]
# ### Claims and break table
#
# The numbers the conclusions rest on, with their rules. **The rules were set with planning values known** (by the plan, its independent check, and for a few by the
# builder from trial runs), so they guard the numbers and are no predictions. `starts_kn` has a wide bound, set by the builder after trial runs, because the count
# changes with round-off; it says only that at least two of the seven starts miss the best. Each claim except the identity `n3_identity` has at least one row below that makes it fail. Rows marked "competing reading" are the alternatives scored above.

# %%
CH = "chosen"
SET = "set with the planning value known"


def pores_block(P, other="ss"):
    """N2: pores 7, 15, 31 per side, best network against the family ``other``."""
    y = [ratio(P[g]["best"], P[g][other], "Y") for g in (3, 4, 5)]
    e = [ratio(P[g][other], P[g]["best"], "eta") for g in (3, 4, 5)]
    return {"n2_yield_min": min(y), "n2_yield_max": max(y), "n2_eta_7": e[0], "n2_eta_15": e[1], "n2_eta_31": e[2]}


def series_block(s, other="ss"):
    """C12: yield gap and effectiveness factor over the modulus."""
    y = [ratio(c["best"], c[other], "Y") for c in s]
    e = [ratio(c[other], c["best"], "eta") for c in s]
    return {"c12_gap_least": min(y), "c12_gap_most": max(y), "c12_rise": min(np.diff(y)), "c12_eta_off": max(abs(v - 1) for v in e)}


def headline_block(c, law, other="ss"):
    """Yield gap, effectiveness factor and porosity of one law at a modulus of 100."""
    return {f"gap_{law}": ratio(c["best"], c[other], "Y"), f"eta_ratio_{law}": ratio(c[other], c["best"], "eta"), f"eps_best_{law}": c["best"]["eps"]}


def printed_block(gain, a, b, c, m):
    """C6 and the other printed gains."""
    return {"c6_gain_mol": gain[0], "c6_gain_kn": gain[1], "text_yield31_mol": a, "text_yield31_kn": b, "text_eta31_kn": c, "text_eta15_mol": m}


def miss_block(row, eta_read):
    """C5: the self-similar network with the digitised effectiveness factor against the best one."""
    return {"c5_eta_316": row["eta"], "c5_eps_316": row["eps"], "c5_eta_read_over_model": eta_read / row["eta"]}


MOL_SERIES = [SERIES["mol", p] for p in (10.0, 10 ** 1.5, 100.0, 10 ** 2.25)]
gap10 = {law: ratio(SERIES[law, 10.0]["best"], SERIES[law, 10.0]["ss"], "Y") for law in C}
gap100 = {law: ratio(C[law]["best"], C[law]["ss"], "Y") for law in C}
share = {law: float(np.mean(v > 1 - 1e-3)) for law, v in STARTS.items()}
drawn, drawn_uni = np.array([v[0] for v in DRAWN.values()]), np.array([v[1] for v in DRAWN.values()])

s_ss, s_best = 1 - C["mol"]["ss"]["eps"], 1 - C["mol"]["best"]["eps"]
B = {"open_yield_gain": gap100["mol"] - 1, "open_content_gain": s_best / s_ss - 1, "open_equal_gain": EQUAL["mol"]["ratio"] - 1,
     "n1_content_d30": FLAT_D[30.0], "n1_content_d300": FLAT_D[300.0], "c2_ss_sum": CROSS["sum"]["low"], "c2_ss_min": CROSS["min"]["low"],
     "c8_kn10": DRAWN["b", 10.0][0], "c8_kn32": DRAWN["b", 31.6][0],
     "c1_insets": max(INSETS[None]), "c2_uni": F4["uni"]["low"], "c2_ss": F4["ss"]["low"], "c2_uni_all": F4["uni"]["all"], "c2_ss_all": F4["ss"]["all"],
     "c3_uni": F6["uni"]["low"], "c3_ss": F6["ss"]["low"], "c3_uni_all": F6["uni"]["all"], "c4_fig5": max(np.abs(F5[k]["dev"][:4]).max() for k in F5), "sum_fig5": abs(SUM5),
     "c5_loss_316": 1 - Y316 / miss["Y"], "c5_eps_read": E316,
     "c7_over_ss": gap100["mol"], "c7_over_uni": ratio(C["mol"]["best"], C["mol"]["uni"], "Y"),
     "c10_order_at_10": gap10["kn"] - gap10["mol"], "gap10_mol": gap10["mol"], "gap10_mix": gap10["mix"], "gap10_kn": round(gap10["kn"], 3),
     "starts_mol": share["mol"], "starts_kn": share["kn"], "n1_loss_at_080": CURVES["mol"]["loss80"], "n1_eta_at_080": (1 - CURVES["mol"]["loss80"]) / 0.8,
     "n1_mol_phi10": round(FLAT[10.0], 4), "n1_mol_phi32": FLAT[10 ** 1.5], "full_content": FULL_CONTENT, "full_gap": ratio(FULL["best"], FULL["ss"], "Y"),
     "full_eta": ratio(FULL["ss"], FULL["best"], "eta"), "c16_mol": GRAD["mol"], "c16_kn": GRAD["kn"],
     "ss_less_catalyst": 1 - (1 - C["mol"]["ss"]["eps"]) / (1 - C["mol"]["best"]["eps"])}
B |= {f"n1_{law}": CONTENT[law, 0.01, "less"] for law in C} | {f"n1_{law}_more": CONTENT[law, 0.01, "more"] for law in C}
B |= {f"range_{law}_{s}": round(0.999 / CONTENT[law, 0.001, s], 4) for law in C for s in ("less", "more")}
B |= {f"n3_{law}": EQUAL[law]["ratio"] for law in C} | {f"n4_{law}": U31[law] for law in C}
B |= pores_block({g: PORES["mol", g] for g in (3, 4, 5)}) | series_block(MOL_SERIES) | miss_block(miss, F5["ss"]["read"][-1])
B |= printed_block((GAIN["mol"]["gain"], GAIN["kn"]["gain"]), ratio(*MOL31, "Y"), ratio(*KN31, "Y"), ratio(*KN31, "eta"), ratio(C["mol"]["ss"], C["mol"]["uni"], "eta"))
for law in C:
    B |= headline_block(C[law], law)
B |= LIM | STUDY


def window(lo, hi, note=SET):
    return "bound", dict(min=lo, max=hi, basis=CH, note=note)


def val(rtol):
    return "value", dict(rtol=rtol)


SPEC = {
    "c1_insets": window(None, 0.5, "pixels; rms of the pore edges, worst of four insets, DIGITISED"),
    "c2_uni": window(None, 0.01, "decades; Fig. 4, reads below a modulus of 100, DIGITISED"), "c2_ss": window(None, 0.01, "as c2_uni"),
    "c2_uni_all": val(0.05), "c2_ss_all": val(0.05), "c2_ss_sum": val(0.05), "c2_ss_min": val(0.05), "c8_kn10": val(0.002), "c8_kn32": val(0.002),
    "open_yield_gain": val(0.02), "open_content_gain": val(0.02), "open_equal_gain": val(0.02), "n1_content_d30": val(0.003), "n1_content_d300": val(0.003),
    "c3_uni": window(None, 0.012, "decades; Fig. 6, reads below a modulus of 300, DIGITISED"), "c3_ss": window(None, 0.012, "as c3_uni"), "c3_uni_all": val(0.05),
    "c4_fig5": window(None, 0.01, "decades; 8 points of Fig. 5 up to a modulus of 100, DIGITISED"),
    "sum_fig5": window(0.05, None, "decades; Fig. 5, uniform, modulus 100, crossing with the sum of the widths"), "c5_eta_316": val(0.01), "c5_eps_316": val(0.005), "c5_eta_read_over_model": val(0.01), "c5_loss_316": val(0.03), "c5_eps_read": val(0.002),
    "c6_gain_mol": window(1.045, 1.055), "c6_gain_kn": window(1.35, 1.45),
    "text_yield31_mol": val(0.002), "text_yield31_kn": val(0.005), "text_eta31_kn": val(0.01), "text_eta15_mol": val(0.005),
    "c7_over_ss": window(1.10, 1.20), "c7_over_uni": window(1.10, 1.20),
    "gap_mol": val(0.002), "gap_mix": val(0.002), "gap_kn": val(0.001), "gap10_mol": val(0.001), "gap10_mix": val(0.001), "gap10_kn": val(0.002),
    "c10_order_at_10": window(0.01, None, "Knudsen minus molecular yield gap at a modulus of 10"),
    "eta_ratio_mol": val(0.02), "eta_ratio_mix": val(0.02), "eta_ratio_kn": val(0.02),
    "eps_best_mol": window(0.5, None, "above the limit of Johannessen et al. (2007) for many channels"), "eps_best_mix": window(0.5, None, "as eps_best_mol"), "eps_best_kn": window(0.5, None, "as eps_best_mol"),
    "starts_mol": window(0.51, None, "share of the wide random starts within 0.1 % of the best"), "starts_kn": window(None, 0.8, "as starts_mol"),
    "c12_gap_least": window(1.02, 1.20), "c12_gap_most": window(1.02, 1.20), "c12_rise": window(0.0, None, "smallest step of the yield gap over four moduli"), "c12_eta_off": window(None, 0.08),
    "n1_mol": window(0.78, 0.82), "n1_mix": window(0.80, 0.84), "n1_kn": window(0.82, 0.86),
    "n1_mol_more": val(0.005), "n1_mix_more": val(0.005), "n1_kn_more": val(0.005), "n1_loss_at_080": val(0.10), "n1_eta_at_080": val(0.002),
    "n1_mol_phi10": val(0.003), "n1_mol_phi32": val(0.003), "full_content": val(0.003), "full_gap": val(0.001), "full_eta": val(0.01), "ss_less_catalyst": val(0.08),
    **{f"range_{law}_{s}": val(0.005) for law in C for s in ("less", "more")},
    "n2_yield_min": window(1.08, 1.14), "n2_yield_max": window(1.08, 1.14), "n2_eta_7": window(1.03, None), "n2_eta_15": window(0.92, 1.03, "between the bounds of 7 and 31 pores, so the ratio falls"), "n2_eta_31": window(None, 0.92),
    "n3_mol": window(1.113, 1.133), "n3_mix": window(1.061, 1.081), "n3_kn": window(1.004, 1.024),
    "n4_mol": window(1.05, None), "n4_mix": window(None, 0.90), "n4_kn": window(None, 0.90),
    "c14_solid": window(None, 2e-4), "c14_fast": window(None, 2e-4),
    "c15_order_mol": window(1.6, 2.1, "self-convergence from three grids"), "c15_order_kn": window(1.6, 2.1, "as c15_order_mol"),
    "c15_order_least": window(1.6, 2.1, "the same window for all nine networks, lowest"), "c15_order_most": window(1.6, 2.1, "the same, highest"),
    "c15_gap_mol": window(None, 5e-4, "against the finite elements"), "c15_gap_kn": window(None, 5e-4, "against the finite elements"),
    "c15_noise": ("bound", dict(max=1e-6, basis="tolerance", note="round-off companion: flux gap over the finest grid difference")),
    "c16_mol": ("bound", dict(max=1e-5, basis="tolerance")), "c16_kn": ("bound", dict(max=1e-5, basis="tolerance")),
    "c17_flux": ("bound", dict(max=1e-10, basis="identity", note="flux through the sides equals the reaction")),
}
if set(SPEC) != set(B):
    raise RuntimeError(f"claims without a rule or a value: {sorted(set(SPEC) ^ set(B))}")
for name, (kind, opt) in SPEC.items():
    getattr(claims, kind)(name, B[name], **{k: v for k, v in opt.items() if v is not None})
claims.count("c8_none_above", drawn, 1.001, min_margin=1e-3, above=False, note="drawn 7 x 7 optima of Fig. 1 below 1.001 of the best found here, of 9, DIGITISED")
claims.count("c8_near", drawn, 0.985, min_margin=1e-3, note="drawn optima above 0.985, of 9")
claims.bound("n3_identity", max(abs(v["ratio"] / v["eta_ratio"] - 1) for v in EQUAL.values()), max=1e-12, basis="identity", structural=True,
             note="yield ratio = effectiveness factor ratio at equal content, by definition of the two; no row can move it")

# %%
_s = time.time()
LAW_SWAP = {"mol": "kn", "mix": "mol", "kn": "mol"}
KN_SERIES = [SERIES["kn", p] for p in (10.0, 10 ** 1.5, 100.0)]


def row_drawn_other_modulus():
    d = drawn_optima(lambda phi: 100.0 if phi < 50 else 10.0)
    return {"c8_near": int(sum(v[0] > 0.985 for v in d.values())), "c8_kn10": d["b", 10.0][0], "c8_kn32": d["b", 31.6][0]}


def row_modulus_316():
    c = M.compare("mol", 10 ** 2.5, with_uniform=False, refine=False)
    s = MOL_SERIES[:3] + [c]
    return {k: v for k, v in series_block(s).items() if k == "c12_gap_most"}


def row_low_modulus_porosity():
    return {f"eps_best_{law}": 1 - M.catalyst(M.best_network([M.self_similar(0.3, 3)], *M.case(law, 3.0), refine=False)["net"]) for law in C}


ROWS = {   # label: what the claims become
    "competing reading: full side in Eqs. 3 and 4": lambda: {"c2_uni": ALT4["uni", PRINTED]["low"], "c2_ss": ALT4["ss", PRINTED]["low"], "c2_uni_all": ALT4["uni", PRINTED]["all"], "c2_ss_all": ALT4["ss", PRINTED]["all"],
                                                             "c3_uni": ALT6["uni", PRINTED]["low"], "c3_ss": ALT6["ss", PRINTED]["low"], "c3_uni_all": ALT6["uni", PRINTED]["all"],
                                                             "c7_over_ss": ratio(FULL["best"], FULL["ss"], "Y"), "gap_mol": ratio(FULL["best"], FULL["ss"], "Y"), "n1_eta_at_080": 1 / FULL_CONTENT},
    "competing reading: half side in Eq. 4 only (Fig. 4), in both (Fig. 6)": lambda: {"c2_uni": ALT4["uni", EQ4]["low"], "c2_ss": ALT4["ss", EQ4]["low"], "c3_uni": ALT6["uni", HALF]["low"], "c3_ss": ALT6["ss", HALF]["low"]},
    "competing reading: a crossing conducts as the narrower pore": lambda: {"c2_ss": CROSS["min"]["low"]},
    "competing reading: similarity ratio 2": lambda: {"c1_insets": max(INSETS[2.0])},
    "competing reading: Fig. 5 with 7 x 7 pores": lambda: {"c4_fig5": max(np.abs(F5_7[k]["dev"][:1]).max() for k in F5_7)},
    "competing reading: Fig. 5 with 31 x 31 pores": lambda: {"c4_fig5": max(abs(np.log10(r["eta"] / F5[k]["read"][3])) for k, r in (("ss", KN31[0]), ("uni", KN31[1])))},
    "sensitivity: the crossing rules 'narrower pore' and 'sum' exchanged": lambda: {"c2_ss_sum": CROSS["min"]["low"], "c2_ss_min": CROSS["sum"]["low"]},
    "sensitivity: D0/De = 100 in place of 30 and 300": lambda: {"n1_content_d30": CONTENT["mol", 0.01, "less"], "n1_content_d300": CONTENT["mol", 0.01, "less"]},
    "crossing with the wider pore in place of the sum (Fig. 5)": lambda: {"sum_fig5": abs(F5["uni"]["dev"][3])},
    "Fig. 5 at a modulus of 100 instead of 316": lambda: miss_block(F5["ss"]["rows"][3], F5["ss"]["read"][3]) | (lambda r: {"c5_eps_read": r[0], "c5_loss_316": 1 - r[1] / F5["ss"]["rows"][3]["Y"]})(self_similar_with_eta(F5["ss"]["read"][3], 100.0)),
    "the laws exchanged": lambda: {k: v for law, o in LAW_SWAP.items() for k, v in ({f"gap_{law}": gap100[o], f"gap10_{law}": gap10[o], f"n4_{law}": U31[o]}).items()}
        | {"c6_gain_mol": GAIN["kn"]["gain"], "c6_gain_kn": GAIN["mol"]["gain"], "text_yield31_mol": ratio(*KN31, "Y"), "text_yield31_kn": ratio(*MOL31, "Y"),
           "text_eta31_kn": ratio(*MOL31, "eta"), "text_eta15_mol": ratio(C["kn"]["ss"], C["kn"]["uni"], "eta"), "starts_mol": share["kn"], "starts_kn": share["mol"],
           "c7_over_uni": ratio(C["kn"]["best"], C["kn"]["uni"], "Y"), "open_yield_gain": gap100["kn"] - 1, "open_equal_gain": EQUAL["kn"]["ratio"] - 1},
    "yield gaps compared at a modulus of 100 instead of 10": lambda: {"c10_order_at_10": gap100["kn"] - gap100["mol"]},
    "best uniform network in place of the best found (Fig. 1)": lambda: {"c8_none_above": int(np.sum(drawn_uni < 1.001))},
    "Fig. 1 networks run at another modulus than their own": row_drawn_other_modulus,
    "uniform in place of the self-similar network": lambda: {k: v for law in C for k, v in headline_block(C[law], law, "uni").items() if k[:3] == "eta"}
        | {k: v for k, v in pores_block({g: PORES["mol", g] for g in (3, 4, 5)}, "uni").items() if k != "n2_yield_min"} | {"c12_eta_off": series_block(MOL_SERIES, "uni")["c12_eta_off"]},
    "Knudsen in place of molecular diffusion, series over the modulus": lambda: {k: v for k, v in series_block(KN_SERIES).items() if k in ("c12_gap_least", "c12_rise")},
    "Knudsen in place of molecular diffusion, number of pores": lambda: pores_block({g: PORES["kn", g] for g in (3, 4, 5)}),
    "last modulus of the series 316 instead of 178": row_modulus_316,
    "modulus 3 instead of 100, 7 x 7 pores": row_low_modulus_porosity,
    "yield loss 0.1 % instead of 1 %": lambda: {f"n1_{law}": CONTENT[law, 0.001, "less"] for law in C} | {f"n1_{law}_more": CONTENT[law, 0.001, "more"] for law in C},
    "yield loss 1 % instead of 0.1 %": lambda: {f"range_{law}_{s}": 0.99 / CONTENT[law, 0.01, s] for law in C for s in ("less", "more")},
    "modulus 10 instead of 100": lambda: {"n1_mol": FLAT[10.0], "full_content": FLAT[10.0], "full_gap": gap10["mol"], "full_eta": ratio(SERIES["mol", 10.0]["ss"], SERIES["mol", 10.0]["best"], "eta"),
                                          "ss_less_catalyst": 1 - (1 - SERIES["mol", 10.0]["ss"]["eps"]) / (1 - SERIES["mol", 10.0]["best"]["eps"]),
                                          "open_content_gain": (1 - SERIES["mol", 10.0]["best"]["eps"]) / (1 - SERIES["mol", 10.0]["ss"]["eps"]) - 1},
    "modulus 100 instead of 10 and 31.6": lambda: {"n1_mol_phi10": CONTENT["mol", 0.01, "less"], "n1_mol_phi32": CONTENT["mol", 0.01, "less"]},
    "both resistances in place of molecular, 20 % less catalyst": lambda: {"n1_loss_at_080": CURVES["mix"]["loss80"]},
    "each network at its own catalyst content, effectiveness factors": lambda: {f"n3_{law}": ratio(C[law]["best"], C[law]["ss"], "eta") for law in C},
    "uniform 15 x 15 in place of 31 x 31": lambda: {"n4_mol": ratio(C["mol"]["uni"], C["mol"]["best"], "Y")},
    "arithmetic face diffusivity": lambda: {k: v for k, v in grid_study(face="arithmetic").items() if k.startswith("c15") and k != "c15_noise"},
    "pores counted as catalyst in Eq. 2": lambda: {k: v for k, v in grid_study(("mol",), count_pores=True).items() if k in ("c17_flux", "c15_noise")},
    "solid square with a porosity of 0.01": lambda: {"c14_solid": limits(eps_solid=0.01)["c14_solid"]},
    "D0/De = 100 in place of infinitely fast pores": lambda: {"c14_fast": limits(D0_fast=100.0)["c14_fast"]},
    "gradient without the adjoint term": lambda: {f"c16_{law}": gradient_gap(law, adjoint=False) for law in ("mol", "kn")},
}
claims.define_rows(list(ROWS))
BREAK = []
for row, study in ROWS.items():
    for name, v in study().items():
        BREAK.append((row, name, v, claims.breaks(row, name, v)))
clock("break table", _s)

for literal, name in (("13 %", "open_yield_gain"), ("12 %", "open_equal_gain"), ("1 %", "n1_loss_at_080")):
    claims.says(literal, name)

# %%
print(f"{'injected defect or competing reading':<72}{'failed':>7}  examples (claim: value with the defect)")
for r_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<72}{len(hit):7d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
print(f"\n{len(ROWS)} rows; claims failed by at least one row: {len(_caught)} of {len(claims.metrics)}; open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'} (n3_identity is structural)")
print("not caught by a row that names them: " + (", ".join(f"{m_} ({x_:.3g})" for _, m_, x_, c_ in BREAK if not c_) or "none"))
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# The paper takes the equal effectiveness factors as "suggesting that fractal catalysts use the reaction volume in an almost optimal way" (p. 818), and puts their advantage
# "not as much in absolute yield, as in the effectiveness factor". For the yield of the pellet, equal effectiveness factors do not show it: at a modulus of 100 the best
# self-similar network computed here is close to the best yield with Knudsen diffusion, and not with molecular diffusion.
#
# **What the page does not claim.** That the authors made an error in their computations, or that their ~15% is contradicted: with half the side as length it comes out. That the networks found are
# the global optimum. That a self-similar network is near the best in general, or far from it. That the effectiveness factor is a wrong measure: per
# catalyst mass it is the right one, given a reference with the same content. Anything about three dimensions, flow in the pores or other kinetics.

# %% [markdown]
# ## What pymrm adds
#
# To the paper, this page adds how much catalyst the shallow optimum is worth for these networks, the best yield at each catalyst content, and the comparison of the best network
# with the self-similar one at equal content. The paper itself compares self-similar with uniform networks at equal porosity (p. 816) and separates the question for "a given amount of
# catalyst" from the one for "a given volume (catalyst plus pores)" (p. 817). For very many straight channels in a slab with molecular diffusion, Johannessen et al. (2007) give the yield
# per pellet volume against the porosity in closed form (Eq. 18, p. 4248). pymrm supplies the gradient and divergence matrices on a grid
# with a face on every pore wall, and the root finder and order study in `checks`. The series face diffusivity, the adjoint and the optimiser are NumPy and SciPy, a few lines each.
# The part to take over: on operators you already have, one more triangular solve gives the derivative of a yield to all sizes of a structure.

# %% [markdown]
# ## Reuse

# %%
_s = time.time()
_phi2, _kw = M.case("mol", 100.0)
FINE = {m: M.extrapolated(M.uniform(0.5, m), _phi2, _kw, (4, 8, 16))["Y"] for m in (7, 3, 1)}
LOW = {m: 100 * (1 - M.Pellet(*M.uniform(0.5, m), **_kw).solve(_phi2)["Y"] / y) for m, y in FINE.items()}
HIGH = 100 * (M.extrapolated(M.uniform(0.5, 1), _phi2, _kw)["Y"] / FINE[1] - 1)
clock("grid example", _s)
say("""- **Your own network:** `Pellet(w, b, D0=..., DK=...).solve(phi2)` takes any mirror-symmetric list of pore and block widths of the side (an odd number of pores, fractions that add up to 1) and returns `Y` and `eta`.
  State the length: `phi2` is on the full side, and `DK` is the diffusivity of a pore as wide as the full side. Use `extrapolated` for the yield and look at its order: at a modulus of 100 one coarse grid is
  <<a:.0f>>, <<b:.0f>> and <<c:.0f>> % low for 7, 3 and 1 pores (uniform networks of porosity 0.5, molecular diffusion), against the limit of finer grids. With one pore the default grids are too coarse as well (<<h:.0f>> % high): take `levels=(4, 8, 16)`.
- **Before you quote a best porosity or its effectiveness factor**, compute `c = compare(...)` and `F = Front(dict(c, kw=dict(c["kw"], level=2)))`, and run `F.content_at_loss(0.01, lo, hi)` on both sides of 1; keep `hi` below 1 over the catalyst content of the best network (`F.s0`), where no pores are left. If the optimiser stops with an error, as it does at a modulus of 10 with Knudsen diffusion and with both resistances, give `Front` the looser `ftol=1e-7`. `Front(c)` uses the coarse grid, which can favour another order of the pores and give another range. If 1 % of yield spans a wide range of catalyst contents, report the range.
- **To compare two shapes**, give both the same catalyst content `s` without changing them: multiply the blocks by `sqrt(s)/sum(b)` and the pores by `(1 - sqrt(s))/sum(w)`. Do it at several contents, because the ranking can change: the self-similar and the uniform line cross in the upper left panel above. `optimise(..., solid=s)` changes the shape; it gives the best network at that content, as the reference. To choose a pellet of a given volume, compare `Y`. The number of pores is a separate choice: vary it too.
- **With Knudsen diffusion, start the optimiser from many networks** (`random_starts`) and look at the spread of the results. `best_porosity` stops with an error when the yield of a family does not have one maximum inside its scan (porosity 0.05 to 0.95); then scan it yourself.
- **Related pages:** `B1.1` (effectiveness factor of a pellet with one pore scale), `B1.4` (diffusion limitation from a measured rate), `B1.9` (diffusivity of a pellet with two pore sizes, without reaction),
  `A3.13` (another resolved cell with series face conductivities), `A4.4` (Knudsen and molecular diffusion in one pore, the relation behind Eq. 4).""", a=LOW[7], b=LOW[3], c=LOW[1], h=HIGH)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
