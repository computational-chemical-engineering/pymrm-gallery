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
# title: "Gunawan, Fusman and Braatz (2004): high-resolution schemes on a crystal-size axis"
# description: "Crystal growth is convection on a size axis. The page rebuilds the error table of a published comparison of schemes for a steady crystallizer, finds which cell face makes its largest entry, and shows what to do at that face, at zero size, in a population balance."
# categories: [sec:J, struct:S11, struct:S5, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Gunawan, Fusman and Braatz (2004): high-resolution schemes on a crystal-size axis
#
# **Catalog ID:** `J2.12` · **Structures:** `S11`, `S5` · **Tier:** T1
#
# A crystallizer model must carry the crystal size distribution along a size axis without smearing it, and numerical schemes for this are compared by their error on test problems. For a steady crystallizer, Table 9 of Gunawan, Fusman and Braatz (2004) gives their high-resolution scheme an error over 200 times smaller than that of the classical Lax-Wendroff scheme. **Rebuilt from the printed equations, that factor comes from one place, the face at zero size: with the zero density that the paper sets below zero size, the correction term of Lax-Wendroff lets extra crystals in there, almost as many as nucleation supplies, and the high-resolution scheme switches this term off.** With the term off at that face only, the summed error of Lax-Wendroff falls from 92 % of the crystals to 0.04 %; with it on there, that of the high-resolution scheme rises from 0.4 % to 87 %. So for this smooth distribution the gap between these two entries shows how each scheme treats the jump at zero size, not how accurately it carries crystals at larger sizes; for sharp distributions the high-resolution scheme is the more accurate one, as the paper shows.
#
# **Conditions.** This is Example 4 of the paper, 400 s after a start at the exact steady state, with a Courant number of 0.0017 at zero size. The percentages
# hold for both growth laws of the example. The number of cells (2000) and the densities at cell centres are not printed (Eq. 3 defines cell averages). They are deduced: with them all six
# entries of the table return within one unit of the last printed digit (1997 to 2002 cells do so as well).
# In µm⁻³ µm⁻¹, the unit that follows from Table 8, the four errors are 9.2e-10, 3.7e-13, 4.0e-12 and 8.7e-10 for growth that does not depend on size.
# The upwind entry does not depend on this face; its error is numerical diffusion, as the paper says (p. 2747).
#
# **Terms.** The size axis is cut into *cells*; a *face* is the border between two cells, and crystals grow through it.
# The *upwind* scheme carries the density of the cell that the crystals leave, which smears the distribution.
# *Lax-Wendroff* adds a *correction term* (the paper says antidiffusion term), proportional to the density difference across the
# face, which removes most of the smearing. A *limiter* reduces that term where the distribution is not smooth; the
# paper calls the result *high-resolution*. The *Courant number* is the part of a cell that a crystal grows in one time step.
# The *summed error* is the absolute density error times the cell width, summed over the cells; the opening divides it by the number of crystals at the
# exact steady state, $B_0\tau$. The table prints the average of the absolute error over the cells instead.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.12-gunawan-high-resolution-size-axis"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_div, newton; here checks.observed_orders and
# checks.check_jacobian. The printed explicit schemes are numpy.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from pymrm.convect import upwind, vanleer
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A population balance follows how many crystals there are of each size. Growth moves crystals along the size axis, so in the
# balance it is convection with the growth rate as velocity, and the same numerical trouble appears as for a sharp front in a
# pipe: first-order schemes smear it, and most second-order schemes can oscillate around it (p. 2739). Following Ma et al. (2002), Gunawan, Fusman and Braatz apply
# the high-resolution finite-volume schemes of gas dynamics to this problem, for growth rates that depend on size as well, and compare them with
# upwind and Lax-Wendroff.
#
# Example 4 is a continuous, well-mixed crystallizer (MSMPR, mixed suspension, mixed product removal) at steady state. The
# exact distribution is known, so the error table can be rebuilt. About that table
# the paper writes that the high-resolution algorithms "were an order of magnitude more accurate than the upwind and two-orders of magnitude more
# accurate than the Lax-Wendroff" (p. 2747).
#
# The paper also gives a cause. For Example 2 it attributes the small crystals of Lax-Wendroff to "numerical dispersion associated with the
# antidiffusion term" (p. 2744), which is the correction term of this page, and for Example 4 to "numerical dispersion" (p. 2747). For Example 1 it names the
# boundary condition at zero size, which "is numerically equivalent to having a discontinuity at zero size", and "the propagation of the
# boundary condition error" (p. 2743). This page adds at which face the term acts in Example 4, and how large its effect is.

# %% [markdown]
# ## The published model
#
# **Balance (Eq. 43, p. 2747).** With density $f(L,t)$, growth rate $G$, nucleation rate $B_0$ and residence time $\tau$:
#
# $$\frac{\partial f}{\partial t} + \frac{\partial (G f)}{\partial L} = B_0\,\delta(L) - \frac{f}{\tau}, \qquad
#   G(L) = G_0 (1+\gamma L)^z \quad \text{(Eq. 44)}.$$
#
# A source at $L=0$ is the same as an inflow: $G(0) f(0) = B_0$. The steady state is Eq. 45,
# $f = (B_0/G_0)(1+\gamma L)^{-z}\exp\{[1-(1+\gamma L)^{1-z}]/[G_0\tau\gamma(1-z)]\}$.
#
# **Schemes (Eqs. 6, 8 and 10, p. 2740).** With $\nu_n = k G(nh)/h$, the Courant number at the right face of cell $n$, time step $k$ and cell width $h$:
#
# $$f_n^{new} = f_n - (F_n - F_{n-1}), \qquad F_n = \nu_n f_n + \tfrac12\nu_n(1-\nu_n)(f_{n+1}-f_n)\,\phi_n,$$
#
# $$\theta_n = \frac{f_n - f_{n-1}}{f_{n+1}-f_n}, \qquad \phi_n = \frac{|\theta_n| + \theta_n}{1+|\theta_n|}.$$
#
# The second part of $F_n$ is the correction term. Upwind has $\phi=0$ and the paper's modified Lax-Wendroff has $\phi=1$ (p. 2741). Eq. 11 is a second version, with the
# growth rate at the cell centres.
#
# **At zero size (p. 2741)** the paper uses "fictitious points" at $-h$ and $-2h$ "that have population densities of zero at all times", so
# $f_0 = f_{-1} = 0$ (we take the paper's value "at zero size" as the first cell, from 0 to $h$). The source is added after each transport step (p. 2741).
#
# **What this does on the face at zero size** (worked out here; the paper does not say it). That face carries
#
# $$F_0 = \tfrac12\nu_0(1-\nu_0)\,f_1\,\phi_0.$$
#
# In the high-resolution scheme $\theta_0 = 0$, so $\phi_0 = 0$ and nothing passes. In Lax-Wendroff $\phi_0 = 1$: crystals come in, in
# proportion to the density of the first cell, on top of the nuclei. We call the face *open* when $\phi_0=1$ and *closed* when $\phi_0=0$. At steady state
# $G(0) f(0) = B_0 + \tfrac12(1-\nu_0) G(0) f_1$, and on a fine grid $f_1 \to f(0)$, so the distribution is multiplied by
#
# $$\frac{2}{1+\nu_0}.$$
#
# The steady problem is linear in the inflow and only $G(0)$ enters, so the factor is the same for both growth laws.
#
# | Symbol | In the code | Meaning |
# |---|---|---|
# | $G_0, B_0, \tau, \gamma, z$ | `Crystallizer` | growth law, nucleation rate, residence time |
# | $k, h$ | `k`, `h` | time step, cell width |
# | $\phi_0$ | `Run.phi0` | limiter value on the face at zero size |
# | Eqs. 10, 11 | `coefficients(eq=...)` | face coefficients of the two printed schemes |

# %% [markdown]
# ## Parameters and assumptions
#
# Table 8 and the captions of Figs. 11 and 12 give every physical input. What the paper does not print is CHOSEN here or deduced, and scored below:
#
# - **Number of cells $N$ (not printed).** The average divides by it. One value has to return six entries.
# - **What $f_n$ is.** Eq. 3 defines it as a cell mean. Table 9 returns with the density at the cell centre.
# - **Where the nuclei go:** into the first cell. **The decay** uses the density after or before the transport step; both are scored.
# - **The time of the errors** in Table 9 is not stated; the figures show 400 s, which is used. The entries support it (scored below).
# - Of the size axis 7 µm is computed. Beyond it the density is negligible: the code stops if the last cell carries more than 1e-10 of
#   the summed error.
# - The order study and the box seed are test problems of this page (CHOSEN).
#
# The thresholds of the claims were set with the results of trial runs known: most by the plan of this page and its check, those for the second face
# (`c2_second`), for the advice (`ru_`), for Fig. 15 (`c19_`), for the opening (`op_`) and for the small time step (`c10_small`) during the build. One rule (the share in Table 4) was
# reset before the build, when a check of the plan found a fault in the integration.

# %%
P8 = load_data("gunawan-2004-table8.csv", page=PAGE).set_index("variable")["value"]
T9 = load_data("gunawan-2004-table9.csv", page=PAGE, dtype=str).set_index("method")
T5 = load_data("gunawan-2004-table5.csv", page=PAGE).set_index("method")
BASE = M.Crystallizer(G0=P8["G0"], B0=P8["B0"], tau=P8["tau"])
H, K, T_END, N_AVG, N_CELL = P8["h"], P8["k"], 400.0, 2000, 700     # um, s, s; N_AVG deduced; 7 um computed
LAW = {"indep": 0.0, "dep": 0.3}                   # exponent z of Eq. 44 (captions of Figs. 11 and 12); gamma = 1
NAMES = {"hr": "High res.", "up": "Upwind", "lw": "Lax-Wendroff"}
print(P8.to_string())
print(f"\nCourant number at zero size {BASE.G0 * K / H:.5f}; decay length G0 tau = {BASE.G0 * BASE.tau:.3f} um; "
      f"B0/G0 = {BASE.B0 / BASE.G0:.4e} um^-3 um^-1; growth in 400 s: {BASE.G0 * T_END:.3f} um")

# %% [markdown]
# ## The data
#
# - **Tables 5, 8 and 9**, copied from the page images. Table 9 is the target.
# - **Figs. 3a, 7 and 15**, DIGITISED curves of the paper's Examples 2 and 5. They are used for one comparison each, and neither the opening nor the
#   rebuilt table rests on them.
# - **Check values**: numbers computed by a separate script that shares no code with this page.

# %%
FIG = {n: load_data(f"gunawan-2004-{n}.csv", page=PAGE).sort_values("length_um")
       for n in ("fig3a-exact", "fig3a-lax-wendroff", "fig7-exact", "fig7-lw-h0.1", "fig7-lw-h1", "fig15-lax-wendroff")}
for n in ("gunawan-2004-table9.csv", "gunawan-2004-table5.csv", "gunawan-2004-fig3a-lax-wendroff.csv", "gunawan-2004-fig7-lw-h0.1.csv", "gunawan-2004-fig15-lax-wendroff.csv"):
    print(cite_data(load_meta(n, page=PAGE)))
print("\nTable 9 as printed\n" + T9.to_string())

# %% [markdown]
# ## PyMRM implementation
#
# Two routes.
#
# **The printed schemes** (`model.march_example4`) are explicit marches in numpy, 40 000 time steps from the exact steady state, as in the
# paper. pymrm plays no part in them.
#
# **The steady balance in pymrm** (`model.SizeBalance`) solves $d(Gf)/dL + f/\tau = 0$ with nucleation as the *inflow*:
#
# - at $L=0$ the density is given, $f(0) = B_0/G(0)$, so the flux through that face is $B_0$; at the large end `{"outflow": True}`;
# - `ConvFluxTVD` gives the face fluxes and their exact Jacobian; `construct_div` with `nu=0`, because size is a Cartesian axis;
# - the density runs from 1e-7 to below 1e-20, so the unknown is $f/(B_0/G_0)$ and the residual is multiplied by $\tau$; `newton` starts from Eq. 45.
#
# Next to the boundary pymrm takes the slope over half a cell, from the boundary value to the first centre. Statements about its
# error constant are statements about that rule.

# %%
R = M.Run
READINGS = [  # (label, source, at): readings of what the paper does not print
    ("centre, decay after the step", "after", "centre"),
    ("centre, decay from the old density", "old", "centre"),
    ("centre, source before the step", "before", "centre"),
    ("cell mean (Eq. 3), decay after", "after", "mean"),
    ("cell mean (Eq. 3), decay from the old", "old", "mean"),
    ("density at n h", "after", "right"),
    ("density at (n - 1) h", "after", "left"),
]


def runs_for(z):
    """All runs of Example 4 for one growth law, competing readings and injected defects included."""
    out = []
    for _, src, at in READINGS:
        out += [R(z, s, source=src, at=at) for s in ("hr", "up", "lw")]
        out += [R(z, "lw", 0.0, source=src, at=at), R(z, "hr", 1.0, source=src, at=at)]
        if at in ("centre", "mean"):
            out += [R(z, "hr", phi1=1.0, source=src, at=at)]
    out += [R(z, s, eq=11) for s in ("hr", "up", "lw")] + [R(z, s, eq=11, source="old") for s in ("hr", "up", "lw")]
    out += [R(z, s, source=src) for s in ("minmod", "mc") for src in ("after", "old")]
    out += [R(z, "hr", 0.01), R(z, "lw", 0.01), R(z, "hr", inflow=True)]
    out += [R(z, "hr", term=q) for q in (1.0, 1000.0) if z]
    return out


_s = time.time()
D = M.march_example4([r for z in LAW.values() for r in runs_for(z)], BASE, H, K, T_END, N_CELL)
TIMES["marches of Example 4"] = time.time() - _s


def err(law, scheme, phi0=None, n_avg=N_AVG, **kw):
    """Average absolute error as in Table 9."""
    return D[R(LAW[law], scheme, phi0, **kw)]["sum"] / n_avg


def share(law, scheme, phi0=None, **kw):
    """Summed absolute error times the cell width, over the number of crystals at the exact steady state."""
    return D[R(LAW[law], scheme, phi0, **kw)]["sum"] * H / (BASE.B0 * BASE.tau)


print(f"{len(D)} runs of {round(T_END / K)} steps on {N_CELL} cells")

# %%
# The page's functions against the independent check values, before any result.
CV = load_data("check_values.csv", page=PAGE).set_index("name")
NS = (200, 400, 800, 1600)
SEED = {(eq, n): M.smooth_seed(n, 11 if eq == 11 else 10, term=float(eq == 12)) for eq in (10, 11, 12) for n in NS}


def prediction(k, half=0.5):
    """First-moment error of Eq. 10 for the linear growth law: mean of (1 + L) times half k G'^2 t."""
    return 2 * np.exp(0.25) * k * half * 0.5 ** 2 * 0.5


def steady_error(law, scheme=vanleer, h=H, **kw):
    """pymrm steady balance, average absolute error on the basis of Table 9 (area over h N)."""
    return M.SizeBalance(replace(BASE, z=LAW[law]), h=h, scheme=scheme, **kw).solve()["area"] / (H * N_AVG)


def check_table():
    """Every row of the check table by the page's own functions."""
    c = {"lw_limit_factor": M.excess_factor(BASE.G0 * K / H), "eq34_seed_maximum": 0.136 ** 2 / (4 * 3.48e-4) - 13.3}
    for law, z in LAW.items():
        for s in ("up", "lw", "hr"):
            c[f"t9_{law}_{s}"], c[f"t9alt_{law}_{s}"] = err(law, s), err(law, s, source="old")
            d = D[R(z, s)]
            c[f"{s}_{law}_first_cell_ratio"] = d["f"][0] / d["start"][0]
            for m in (0, 1, 3):
                c[f"{s}_{law}_moment{m}_ratio"] = d[f"m{m}"]
        c[f"t9_{law}_lwclosed"] = err(law, "lw", 0.0)
        c[f"hr_over_lwclosed_{law}"] = err(law, "hr") / err(law, "lw", 0.0)
        c[f"lw_over_hr_{law}"] = err(law, "lw") / err(law, "hr")
    nu = BASE.G0 * K / H
    for h in (0.02, 0.01, 0.005, 0.0025, 0.00125):
        c[f"lw_steady_number_ratio_h{h:g}"] = M.unlimited_steady(BASE, nu, h)[0]
        c[f"lwclosed_steady_number_ratio_h{h:g}"] = M.unlimited_steady(BASE, nu, h, 0.0)[0]
    for q in (0.1, 0.5, 0.9):
        c[f"lw_steady_number_ratio_nu{q:g}"] = M.unlimited_steady(BASE, q, 1e-4)[0]
    c["lw_steady_first_cell"] = M.unlimited_steady(BASE, nu, H)[1]
    for tag, lim in (("up", upwind), ("central", M.central), ("vanleer", vanleer)):
        c[f"steady_exact_inflow_{tag}"] = steady_error("indep", lim)
    for eq in (10, 11, 12):
        for i, n in enumerate(NS):
            l1, m1, k = SEED[eq, n]
            c[f"ord_eq{eq}_L1_n{n}"], c[f"ord_eq{eq}_m1err_n{n}"] = l1, m1
            if i:
                p = SEED[eq, NS[i - 1]]
                c[f"ord_eq{eq}_L1_order_n{n}"], c[f"ord_eq{eq}_m1_order_n{n}"] = np.log2(p[0] / l1), np.log2(p[1] / m1)
            if eq == 10:
                c[f"ord_eq10_m1_over_prediction_n{n}"] = m1 / prediction(k)
    for s in ("hr", "lw"):
        for n in (200, 400, 800):
            b = M.box_seed(n, s, 0.5)
            c[f"box_{s}_L1_n{n}"], c[f"box_{s}_moment3_err_n{n}"] = b["L1"], b["third"]
    c["box_lw_minimum_n200"] = M.box_seed(200, "lw", 0.5)["min"]
    return c


CHECK = assert_check_values(check_table(), page=PAGE)
_same = [n for n in CHECK if n.startswith(("t9", "box", "ord_eq", "hr_", "lw_indep", "lw_dep", "lw_over"))
         and "prediction" not in n]
say("<<a:d>> of the <<b:d>> rows come from the printed schemes themselves, computed another way (matrix powers, another form of the limiter): they "
    "guard the transcription, not the method. The others are closed forms and a steady van Leer solution by `scipy`; that last one copies "
    "pymrm's rule at the boundary, so it tests the solve and not the rule.", a=len(_same), b=len(CHECK))

# %% [markdown]
# ## Results
#
# ### Table 9 comes back

# %%
UNIT = {"hr": 1e-14, "up": 1e-13, "lw": 1e-12}      # one unit of the last printed digit
PRINT = {(law, s): float(T9.loc[NAMES[s], f"size_{law}"]) for law in LAW for s in NAMES}


def table9(n_avg=N_AVG, units=1, schemes=("hr", "up", "lw"), eq=10, **kw):
    """Compare a reading with Table 9: entries within ``units`` of the last digit, and the distance to a changed count."""
    gap = [err(law, use, n_avg=n_avg, eq=eq, **kw) / UNIT[s] - round(PRINT[law, s] / UNIT[s])
           for law in LAW for s, use in zip(("hr", "up", "lw"), schemes)]
    lim = units + 0.5                              # rounded entry within `units` of the printed one
    return dict(count=sum(abs(g) < lim for g in gap), margin=min(abs(abs(g) - lim) for g in gap), gap=gap)


def cell_window(units=1, **kw):
    """Numbers of cells between 300 and 20000 that return all six entries."""
    return [n for n in range(300, 20001) if table9(n, units, **kw)["count"] == 6]


def times_that_fit(errors, units=1):
    """End times for which some number of cells from 300 to 20000 returns all six entries."""
    counts = np.arange(300, 20001)
    ok = {}
    for t, e in errors.items():
        fit = np.ones(counts.size, bool)
        for (law, s), total in e.items():
            fit &= np.abs(total / counts / UNIT[s] - round(PRINT[law, s] / UNIT[s])) < units + 0.5
        if fit.any():
            ok[t] = counts[fit]
    return ok


_s = time.time()
HISTORY = M.error_history({(law, s): (z, s) for law, z in LAW.items() for s in NAMES}, BASE, H, K, np.arange(10.0, 1001.0, 10.0), N_CELL)
TIMES["errors to 1000 s"] = time.time() - _s
FIT_T = times_that_fit(HISTORY)
print("average absolute error; printed values first; the last two columns of each law (face closed, face open) are not in the paper")
print(f"{'reading':<40}" + "".join(f"{law + ' ' + s:>11}" for law in LAW for s in ("HR", "UP", "LW", "LW cl.", "HR op.")) + "   within 1 unit")
print(f"{'printed (Table 9)':<40}" + "".join(f"{PRINT[law, s]:11.3g}" if s in NAMES else f"{'-':>11}" for law in LAW for s in ("hr", "up", "lw", "a", "b")))
for lab, src, at in READINGS:
    kw = dict(source=src, at=at)
    print(f"{lab:<40}" + "".join(f"{v:11.4g}" for law in LAW for v in (
        *[err(law, s, **kw) for s in ("hr", "up", "lw")], err(law, "lw", 0.0, **kw), err(law, "hr", 1.0, **kw))) + f"   {table9(**kw)['count']} of 6")
print(f"{'Eq. 11 in place of Eq. 10':<40}" + "".join(f"{err(law, s, eq=11):11.4g}" if s else f"{'-':>11}" for law in LAW for s in ("hr", "up", "lw", "", ""))
      + f"   {table9(eq=11)['count']} of 6")
for s in ("minmod", "mc"):
    print(f"{s + ' limiter in place of van Leer':<40}" + "".join(f"{err(law, u):11.4g}" if u else f"{'-':>11}" for law in LAW for u in (s, "up", "lw", "", ""))
          + f"   {table9(schemes=(s, 'up', 'lw'))['count']} of 6")
WIN = {src: cell_window(source=src) for src in ("after", "old")}
WIN_MEAN = {u: sum(len(cell_window(u, source=src, at="mean")) for src in ("after", "old")) for u in (1, 2)}
BOTH = sorted(set(WIN["after"]) & set(WIN["old"]))
assert WIN["after"] == WIN["old"] == list(range(BOTH[0], BOTH[-1] + 1))
C1_COUNT = {src: table9(source=src) for src in ("after", "old")}
say("With densities at the cell centres and $N = 2000$, <<a:d>> of 6 entries return within one unit of the last printed digit when the decay follows the step, and "
    "<<b:d>> of 6 when it uses the old density. Of all $N$ from 300 to 20 000, those that return all six are <<lo:d>> to <<hi:d>>, for both readings. "
    "2000 is the round number in this window. With cell means (Eq. 3) the high-resolution entries are <<m1:.1f>> % and <<m2:.1f>> % too low, and <<k:d>> values of $N$ "
    "return all six, also when two units are allowed (<<k2:d>>). So the table is rebuilt for one reading of the density; the factors and ratios that follow are given for the other readings too. "
    "The end time is supported in the same way: of the times 10, 20, ... 1000 s only <<t0:.0f>> to <<t1:.0f>> s return all six entries for some $N$ from 300 to 20 000 (decay after the step).",
    t0=min(FIT_T), t1=max(FIT_T),
    a=C1_COUNT["after"]["count"], b=C1_COUNT["old"]["count"], lo=BOTH[0], hi=BOTH[-1],
    m1=-100 * (err("indep", "hr", at="mean") / PRINT["indep", "hr"] - 1), m2=-100 * (err("dep", "hr", at="mean") / PRINT["dep", "hr"] - 1),
    k=WIN_MEAN[1], k2=WIN_MEAN[2])

# %% [markdown]
# ### One face makes the large error
#
# Two schemes, and in each the correction term switched on or off **on the face at zero size only**. Everything else stays the same.

# %%
def swap(law, open_=1.0, closed=0.0, **kw):
    """The four errors of the swap table: scheme by face."""
    return {"lw open": err(law, "lw", None if open_ == 1.0 else open_, **kw), "lw closed": err(law, "lw", closed, **kw),
            "hr open": err(law, "hr", open_, **kw), "hr closed": err(law, "hr", **kw)}


SW = {law: swap(law) for law in LAW}
SHARE = {law: {"lw open": share(law, "lw"), "lw closed": share(law, "lw", 0.0), "hr open": share(law, "hr", 1.0), "hr closed": share(law, "hr")} for law in LAW}
print("face at zero size:         average absolute error              summed error, % of the crystals")
print("                           closed        open   open/closed        closed        open")
for law in LAW:
    for s in ("hr", "lw"):
        a, b = SW[law][f"{s} closed"], SW[law][f"{s} open"]
        print(f"  {law:<6} {NAMES[s]:<14}{a:10.3g}  {b:10.3g}      {b / a:8.0f}    {100 * SHARE[law][f'{s} closed']:10.3f}  {100 * SHARE[law][f'{s} open']:10.2f}"
              + ("    <- printed: closed" if s == "hr" else "    <- printed: open"))

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.7, 1]})
_st = [("lw open", "C3", "-", 2.2), ("hr open", "C0", "--", 2.2), ("lw closed", "C3", ":", 2.6), ("hr closed", "C0", "-.", 1.6)]
_lab = {"lw": "Lax-Wendroff", "hr": "high-resolution"}
_run = {"lw open": R(0.0, "lw"), "hr open": R(0.0, "hr", 1.0), "lw closed": R(0.0, "lw", 0.0), "hr closed": R(0.0, "hr")}
_x = D[R()]["x"]
ax[0].plot(_x, D[R()]["start"] * 1e7, color="0.75", lw=6, label="exact (Eq. 45)")
for key, col, ls, lw in _st:
    ax[0].plot(_x, D[_run[key]]["f"] * 1e7, ls, color=col, lw=lw, label=f"{_lab[key[:2]]}, face {key[3:]}")
ax[0].vlines(BASE.G0 * T_END, 0, 0.8, color="0.4", lw=0.8)
ax[0].annotate("growth in 400 s", (BASE.G0 * T_END, 0.7), xytext=(4, 0), textcoords="offset points", fontsize=8)
ax[0].set(xlim=(0, 1.0), ylim=(0, None), xlabel="crystal size (µm)", ylabel="density (10⁻⁷ µm⁻³ µm⁻¹)", title="Density near zero size after 400 s")
ax[0].legend(fontsize=8)
for i, (key, col, ls, lw) in enumerate(_st):
    _v = 100 * SHARE["indep"][key]
    ax[1].plot(_v, 3 - i, "o" if "open" in key else "s", color=col, ms=9)
    ax[1].annotate(f"{_v:.2g} %", (_v, 3 - i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
ax[1].set_yticks([3, 2, 1, 0], [f"{_lab[k[:2]]}\nface {k[3:]}" for k, *_ in _st], fontsize=8)
ax[1].set(xscale="log", xlim=(8e-3, 6e2), ylim=(-0.5, 3.6), xlabel="summed error (% of the crystals)", title="Opening the face raises both errors")
fig.tight_layout()
plt.show()

# %%
READ_C2 = [dict(source=src, at=at) for _, src, at in READINGS[:5]]      # the five readings that keep the size of the entries


def second_face(law, phi1=1.0, **kw):
    """High-resolution error with ``phi1`` on the face between cells 1 and 2, over the closed Lax-Wendroff error."""
    return err(law, "hr", phi1=phi1, **kw) / err(law, "lw", 0.0, **kw)


def extra_inflow(law, phi0=1.0):
    """Crystals that the correction term lets in at zero size at 400 s, over the nucleation rate."""
    nu = BASE.G0 * K / H
    f1 = D[R(LAW[law], "lw", None if phi0 == 1.0 else phi0)]["f"][0]
    return 0.5 * (1 - nu) * phi0 * BASE.G0 * f1 / BASE.B0


def upwind_with_inflow(law, scheme=upwind):
    """Error of the steady pymrm balance with nucleation as the inflow, over the upwind march of Table 9."""
    return steady_error(law, scheme) / err(law, "up")


def swap_ratios(open_=1.0, readings=({},)):
    """Open over closed, smallest over the readings, for each scheme and growth law."""
    return {(law, s): min(swap(law, open_, **kw)[f"{s} open"] / swap(law, **kw)[f"{s} closed"] for kw in readings)
            for law in LAW for s in ("hr", "lw")}


C2B, C2B_ALL = swap_ratios(), swap_ratios(readings=READ_C2)
RATIO_ALL = min(err(law, "hr", **kw) / err(law, "lw", 0.0, **kw) for law in LAW for kw in READ_C2)
say("**The large error follows the face, not the scheme.** Opening the face multiplies the error by <<a:.0f>> and <<b:.0f>> (high-resolution, growth independent of and dependent on size) and by "
    "<<c:.0f>> and <<d:.0f>> (Lax-Wendroff). Over the first five readings in the table above the smallest of these factors is <<m:.0f>>. "
    "The three limiters tried here (van Leer, minmod, MC) all give $\\phi_0 = 0$ for $\\theta_0 = 0$, so all three close the face. "
    "Through the open face Lax-Wendroff takes in, at 400 s, <<x:.2f>> and <<y:.2f>> times the nucleation rate on top of the nuclei.",
    x=extra_inflow("indep"), y=extra_inflow("dep"),
    a=C2B["indep", "hr"], b=C2B["dep", "hr"], c=C2B["indep", "lw"], d=C2B["dep", "lw"], m=min(C2B_ALL.values()))
SECOND = {(i, law): second_face(law, **kw) for i, kw in enumerate(READ_C2) for law in LAW}
say("**The upwind entry is different.** It is smearing (numerical diffusion, p. 2747), and the face at zero size plays no part in it: upwind has no correction term, and a steady "
    "upwind balance with nucleation as the inflow (below) has <<a:.3f>> and <<b:.3f>> times the error of the march.", a=upwind_with_inflow("indep"), b=upwind_with_inflow("dep"))
say("**This is no ranking the other way round.** With the face closed the Lax-Wendroff error is <<a:.1f>> and <<b:.1f>> times smaller than the high-resolution entry (<<r:.1f>> at the least over the five readings), but "
    "that comes from the next face, where the limiter also switches the correction term off: in the first cell the density jumps up from the zero point and then falls, so $\\theta_1 < 0$ and $\\phi_1 = 0$. "
    "With the full term on that next face only ($\\phi_1 = 1$, the face at zero size still closed), the high-resolution error is <<c:.2f>> times the closed Lax-Wendroff error with the decay after the step and "
    "<<d:.2f>> times with the old density, the two readings that rebuild Table 9 (size-independent growth). Over the five readings of what the paper does not print, and both growth laws, the ratio is <<e:.2f>> to <<f:.2f>>: the two errors "
    "have the same size, and which one is smaller depends on the reading.",
    a=SW["indep"]["hr closed"] / SW["indep"]["lw closed"], b=SW["dep"]["hr closed"] / SW["dep"]["lw closed"], r=RATIO_ALL,
    c=SECOND[0, "indep"], d=SECOND[1, "indep"], e=min(SECOND.values()), f=max(SECOND.values()))


def held(law, scheme, phi0=None):
    """Number and third moment held at 400 s, over the exact ones."""
    d = D[R(LAW[law], scheme, phi0)]
    return d["m0"], d["m3"]


print("held at 400 s over the exact value       number   third moment (crystal volume)")
for law in LAW:
    for s, p, lab in (("lw", None, "Lax-Wendroff, face open"), ("lw", 0.0, "Lax-Wendroff, face closed"), ("hr", None, "high-resolution"), ("up", None, "upwind")):
        print(f"  {law:<6} {lab:<28} {held(law, s, p)[0]:9.4f}  {held(law, s, p)[1]:9.4f}")

# %% [markdown]
# ### The extra crystals in closed form
#
# The steady state of the unlimited scheme is a tridiagonal linear system, solved here directly. The number of crystals held, over the exact number
# $B_0\tau$, should tend to $2/(1+\nu_0)$ when the grid is refined at a fixed Courant number.

# %%
H_LADDER = (0.02, 0.01, 0.005, 0.0025, 0.00125)
NU = BASE.G0 * K / H


def ladder(law, phi0=1.0, nu0=NU):
    """Steady number ratio on the ladder of grids and its Richardson value from the last pair (first order)."""
    v = [M.unlimited_steady(replace(BASE, z=LAW[law]), nu0, h, phi0)[0] for h in H_LADDER]
    return v, 2 * v[-1] - v[-2]


def courant_gap(phi0=1.0, nus=(0.1, 0.5, 0.9)):
    """Largest distance to ``2/(1 + nu)`` on a grid of 1e-4 um, both growth laws."""
    return max(abs(M.unlimited_steady(replace(BASE, z=z), q, 1e-4, phi0)[0] - M.excess_factor(q)) for q in nus for z in LAW.values())


LAD = {law: ladder(law) for law in LAW}
print("steady number of crystals over B0 tau, face open, Courant number 0.00168 at zero size")
print("  h (um)          " + "".join(f"{h:>10g}" for h in H_LADDER) + "   extrapolated   2/(1 + nu0)")
for law in LAW:
    print(f"  {law:<16}" + "".join(f"{v:10.5f}" for v in LAD[law][0]) + f"   {LAD[law][1]:10.5f}   {M.excess_factor(NU):10.5f}")
print("Courant number at zero size, h = 1e-4 um:   computed (indep, dep)      2/(1 + nu0)")
for q in (1e-6, 0.1, 0.5, 0.9):
    print(f"  {q:<8g}" + " " * 34 + "  ".join(f"{M.unlimited_steady(replace(BASE, z=z), q, 1e-4)[0]:.5f}" for z in LAW.values()) + f"      {M.excess_factor(q):.5f}")
say("A finer grid at the same Courant number does not remove these crystals: the ratio rises at each halving, towards <<f:.3f>>. After 400 s in Example 4 it is <<n:.2f>> (size-independent growth). "
    "It falls with the Courant number, and it tends to 2 towards zero Courant number, where the scheme becomes central differences in size.",
    f=M.excess_factor(NU), n=held("indep", "lw")[0])

# %% [markdown]
# **The paper's Example 5** (p. 2748) is the same crystallizer with a spike added at the start. The lower panel of its Fig. 15 draws the
# Lax-Wendroff curve and the steady state. The page does not rebuild the spike; it reads the two lines below 0.4 µm (DIGITISED).

# %%
PIXEL15 = 10 ** (10 / 624.1)       # one pixel of the page image at 300 ppi, as a factor in density (10 decades on 624.1 pixels)


def fig15(shift=0, phi0=1.0):
    """Lax-Wendroff over the solid line of Fig. 15 at each reading, and the steady ratio computed here (``shift`` in pixels)."""
    d = FIG["fig15-lax-wendroff"]
    return (d["density_lax_wendroff"] / d["density_solid"]).to_numpy() * PIXEL15 ** shift, ladder("dep", phi0)[0][1]


F15, F15_CALC = fig15()
say("**The extra crystals are also seen in the paper's Fig. 15.** The steady state drawn there is that of growth that does not depend on size; the ratio is nearly the same for both. Below 0.4 µm the Lax-Wendroff curve is <<a:.2f>> to <<b:.2f>> times the steady state, read at <<n:d>> places on the page image "
    "(one pixel is <<p:.0f>> % in this ratio); the ratio computed here for the number of crystals at steady state on the same grid is <<c:.3f>> for growth that depends on size and <<ci:.3f>> for growth that does not. The number of cells and the other readings were fixed without this figure.",
    a=F15.min(), b=F15.max(), n=len(F15), p=100 * (PIXEL15 - 1), c=F15_CALC, ci=ladder("indep", 1.0)[0][1])

# %% [markdown]
# **The paper's own Example 2 on two grids.** Table 5 (p. 2744) prints errors for $h$ = 1 and 0.1 µm, and Fig. 7 (p. 2745) draws the Lax-Wendroff curves.
# The page does not rebuild that example, so this is a comparison with printed numbers and DIGITISED curves, not a test of the cause.

# %%
def table5_factor(method, growth="dep"):
    """Error on the 1 um grid over the error on the 0.1 um grid, as printed."""
    return T5.loc[method, f"{growth}_h1"] / T5.loc[method, f"{growth}_h01"]


def curve(name, x):
    """Digitised curve at sizes ``x``, linear in log size between its points."""
    d = FIG[name]
    return np.interp(np.log(x), np.log(d["length_um"]), d["density"])


def fig7(fine="fig7-lw-h0.1", lo=1.2, hi=5.0):
    """Lax-Wendroff over exact at the dashes of the fine-grid curve, both grids."""
    x = FIG["fig7-lw-h0.1"]["length_um"].to_numpy()
    x = x[(x > lo) & (x < hi)]
    ex = curve("fig7-exact", x)
    return x, curve(fine, x) / ex, curve("fig7-lw-h1", x) / ex


def fig7_shared(fine="fig7-lw-h0.1"):
    """Dashes of the fine-grid curve that lie in the range of all three curves, and how many are further off than the coarse grid."""
    lo = max(FIG[n]["length_um"].min() for n in ("fig7-exact", "fig7-lw-h0.1", "fig7-lw-h1"))
    hi = min(FIG[n]["length_um"].max() for n in ("fig7-exact", "fig7-lw-h0.1", "fig7-lw-h1"))
    x, a, b = fig7(fine, lo - 1e-9, hi + 1e-9)
    return len(x), int((a > b).sum()), x.max()


def fig7_reading_error(name="fig7-lw-h0.1", density=0.001, length=0.009):
    """Reading error of a ratio in :func:`fig7`: one pixel in both densities and in both sizes, added up."""
    x = fig7()[0]
    lw, ex = curve(name, x), curve("fig7-exact", x)
    shift = sum(abs(curve(n, x * (1 + length)) / curve(n, x) - 1) for n in (name, "fig7-exact"))
    return lw / ex * (density / lw + density / ex + shift)


def table4_share(part="marks", scale=1.0):
    """Area of the extra small crystals in Fig. 3a over 1600 um, as a share of Table 4's 5.75e-4."""
    d = FIG["fig3a-lax-wendroff"]
    lm = d["length_um"].to_numpy()
    ratio = d["density"].to_numpy() / curve("fig3a-exact", lm)

    def area(a, b):
        x = np.geomspace(a, b, 20001)
        return np.trapezoid((np.interp(np.log(x), np.log(lm), ratio) - 1) * curve("fig3a-exact", x), x)

    end = min(25.0, FIG["fig3a-exact"]["length_um"].max())
    a = area(lm[0], lm[-1])
    if part != "marks":
        a += area(lm[-1], end)
    if part == "all":
        a += lm[0] * (ratio[0] - 1) * curve("fig3a-exact", lm[0])
    return scale * a / 1600 / 5.75e-4


print("Table 5: error at h = 1 um over error at h = 0.1 um")
for m in T5.index:
    print(f"  {m:<14} size-dependent {table5_factor(m):6.2f}    size-independent {table5_factor(m, 'indep'):6.2f}")
F7 = fig7()
F7_ERR, F7_ERR1 = fig7_reading_error(), fig7_reading_error("fig7-lw-h1")
print("Fig. 7 (DIGITISED), Lax-Wendroff over exact")
for x_, a_, b_ in zip(*F7):
    print(f"  {x_:5.2f} um    h = 0.1: {a_:.2f}    h = 1: {b_:.2f}")
say("For size-dependent growth a grid ten times finer lowers the printed Lax-Wendroff error by a factor <<a:.2f>> only (upwind <<b:.1f>>, high-resolution <<c:.0f>>); for size-independent growth by <<d:.1f>>. "
    "In Fig. 7 the finer grid is even further from the exact curve at small sizes, at <<k:d>> of the <<n:d>> dashes between 1.2 and 5 µm, by at least <<m:.2f>> in this ratio (and at <<k1:d>> of the <<n1:d>> dashes that all three curves share, up to <<x1:.0f>> µm). One pixel in every reading at once shifts one ratio by at most <<q:.2f>>, and the difference is at least <<w:.1f>> times the shift of the two ratios together. "
    "The size-dependent errors and Fig. 7 are what an excess that the grid does not cure would give; the size-independent error falls by more, which the page does not explain. In Fig. 3a (0.5 µm) the extra small crystals between the first and the last dash that can be read make up "
    "<<s:.2f>> of the printed average error of Table 4 (<<s1:.2f>> with the tail up to 25 µm, <<s2:.2f>> with the sizes below the first dash as well), with $N = 3200$ cells as printed.",
    n1=fig7_shared()[0], k1=fig7_shared()[1], x1=fig7_shared()[2],
    a=table5_factor("Lax-Wendroff"), b=table5_factor("Upwind"), c=table5_factor("High res."), d=table5_factor("Lax-Wendroff", "indep"),
    k=int((F7[1] > F7[2]).sum()), n=len(F7[0]), q=F7_ERR.max(), w=np.floor(10 * ((F7[1] - F7[2]) / (F7_ERR + F7_ERR1)).min()) / 10, m=np.floor(100 * (F7[1] - F7[2]).min()) / 100, s=table4_share(), s1=table4_share("tail"), s2=table4_share("all"))

# %% [markdown]
# ### Nucleation as the inflow, in pymrm
#
# Now the steady balance with $G f = B_0$ at zero size. The same solver is also run with the treatment of the paper: zero density at the face and the nuclei in the first cell.

# %%
LIMS = {"upwind": upwind, "central (no limiter)": M.central, "van Leer": vanleer}


def pymrm_orders(law, scheme=vanleer, **kw):
    """Errors on four grids and the orders against the exact solution."""
    e = [steady_error(law, scheme, h, **kw) for h in (0.02, 0.01, 0.005, 0.0025)]
    return e, [float(np.log2(a / b)) for a, b in zip(e[:-1], e[1:])]


def self_orders(law, scheme=vanleer):
    """Self-convergence orders of the third moment from three grids at a time."""
    cr = replace(BASE, z=LAW[law])
    return observed_orders(lambda n: M.SizeBalance(cr, h=6.0 / n, scheme=scheme).solve()["m3"] / (BASE.G0 * BASE.tau) ** 4, (300, 600, 1200, 2400))["orders"]


PM = {(law, s): pymrm_orders(law, lim) for law in LAW for s, lim in LIMS.items()}
ZERO = {law: pymrm_orders(law, inflow=0.0, first_cell=1.0) for law in LAW}
_b = M.SizeBalance(replace(BASE, z=0.3), h=0.02)
# a slowly falling state away from the solution: the differences of the check are of the order of the largest unknown, too coarse for densities of 1e-16
_jac = check_jacobian(_b.residual, 0.8 * np.exp(-_b.L_c / 0.5)[:, None])
assert _jac["ok"]
print("steady balance, average absolute error (basis of Table 9)")
print(f"  {'':<52}" + "".join(f"{'h=' + format(h, 'g'):>10}" for h in (0.02, 0.01, 0.005, 0.0025)) + "   orders against Eq. 45     self-convergence (third moment)")
for law in LAW:
    for s in LIMS:
        print(f"  {law:<6} {s + ', inflow B0':<45}" + "".join(f"{e:10.2e}" for e in PM[law, s][0]) + "   " + " ".join(f"{o:.3f}" for o in PM[law, s][1])
              + "         " + " ".join(f"{o:.3f}" for o in self_orders(law, LIMS[s])))
    print(f"  {law:<6} {'van Leer, zero density, nuclei in cell 1':<45}" + "".join(f"{e:10.2e}" for e in ZERO[law][0]) + "   " + " ".join(f"{o:.3f}" for o in ZERO[law][1]))


def first_cell_gap(law, inflow=0.0, first_cell=1.0):
    """pymrm error with a boundary treatment, over the high-resolution march of Table 9, minus 1."""
    return steady_error(law, inflow=inflow, first_cell=first_cell) / err(law, "hr") - 1


FULL_CELL = {law: steady_error(law, distance=1.0) for law in LAW}
say("With nucleation as inflow the van Leer balance is second order, and its error at $h = 0.01$ µm is <<a:.1f>> and <<b:.1f>> times smaller than the high-resolution entries. "
    "With the zero density and the nuclei in the first cell the same solver returns those entries to <<c:.2f>> % and <<d:.2f>> %. Only the treatment of zero size changed between these two, so "
    "the high-resolution entry of Table 9 is mostly a boundary error as well. With the right inflow, central and van Leer differ by a factor <<e:.2f>> and <<f:.2f>> only. All these "
    "factors belong to pymrm's half-cell rule at the boundary: with the value a full cell from the first centre in the slope that the limiter reads, the van Leer error is <<g:.3g>> and <<h:.3g>>, still <<i:.1f>> and <<j:.1f>> times below the entries.",
    g=FULL_CELL["indep"], h=FULL_CELL["dep"], i=err("indep", "hr") / FULL_CELL["indep"], j=err("dep", "hr") / FULL_CELL["dep"],
    a=err("indep", "hr") / PM["indep", "van Leer"][0][1], b=err("dep", "hr") / PM["dep", "van Leer"][0][1],
    c=100 * abs(first_cell_gap("indep")), d=100 * abs(first_cell_gap("dep")),
    e=PM["indep", "central (no limiter)"][0][1] / PM["indep", "van Leer"][0][1], f=PM["dep", "central (no limiter)"][0][1] / PM["dep", "van Leer"][0][1])

# %% [markdown]
# ### Second result: the order for growth that depends on size
#
# The paper, with reference to LeVeque (2002), calls Eq. 10 without limiter formally second-order accurate, and Eq. 11 not (p. 2740; p. 2741 repeats it, p. 2743 for Eq. 10 only). Averaged over a time step, the exact flux is
#
# $$G f - \tfrac{k}{2} G (G f)' = G f - \tfrac{k}{2} G^2 f' - \tfrac{k}{2} G G' f .$$
#
# With $f_n$ the cell mean of Eq. 3, Eq. 10 with $\phi=1$ contains the first two terms and lacks the third; Eq. 11 contains all three. So with cell means, and with the
# grid and the time step refined together at a fixed Courant number, Eq. 10 is first order and Eq. 11 second order when the growth rate depends on size. The missing term is proportional
# to the time step: refined in the cell width alone, at a small time step, Eq. 10 is second order as well. LeVeque (2002) was not consulted. Tested on a Gaussian seed (CHOSEN) with
# two growth laws, against the exact solution by characteristics.

# %%
def seed_orders(eq, law="linear", scheme="lw", nu_max=0.9, term=0.0, at="mean", ns=NS, k=None):
    """L1 errors, and the orders of the first moment and of L1 against the exact solution (``k``: one time step for all grids)."""
    v = [M.smooth_seed(n, eq, scheme, law, nu_max, term, at, k=k) for n in ns]
    o = lambda j: [float(np.log2(abs(a[j] / b[j]))) for a, b in zip(v[:-1], v[1:])]  # noqa: E731
    return dict(L1=[a[0] for a in v], m1=[a[1] for a in v], k=[a[2] for a in v], o_m1=o(1), o_L1=o(0))


_s = time.time()
ORD = {(eq, law, at, nu): seed_orders(eq, law, nu_max=nu, at=at) for eq in (10, 11) for law in M.LAWS for at in ("mean", "centre", "right") for nu in (0.9, 0.3)}
print("no limiter; orders against the exact solution for n = 200, 400, 800, 1600")
print(f"  {'growth law':<18}{'f_n is':<17}{'max Courant':<13}{'':<8}{'first moment':<24}{'L1':<24}L1 error at n = 200, 400")
for (eq, law, at, nu), v in sorted(ORD.items(), key=lambda q: (q[0][1], q[0][2], -q[0][3], q[0][0])):
    print(f"  {'0.5 (1 + L)' if law == 'linear' else '(1 + L)^0.3':<18}{dict(mean='cell mean', centre='value at centre', right='value at n h')[at]:<17}{nu:<13g}Eq. {eq:<4}"
          + f"{' '.join(f'{o:.3f}' for o in v['o_m1']):<24}{' '.join(f'{o:.3f}' for o in v['o_L1']):<24}{v['L1'][0]:.2e} {v['L1'][1]:.2e}")
K_SMALL, N_SMALL = 5e-5, (100, 200, 400, 800)


def small_step(eq=10, k=K_SMALL):
    """L1 orders in the cell width alone, at one time step for all grids, both growth laws."""
    return [o for law in M.LAWS for o in seed_orders(eq, law, ns=N_SMALL, k=k)["o_L1"]]


SMALL = {eq: small_step(eq) for eq in (10, 11)}
print(f"  cell means, n = 100, 200, 400, 800 at one time step of {K_SMALL:g}: L1 orders (two laws)  Eq. 10 " + " ".join(f"{o:.3f}" for o in SMALL[10])
      + "   Eq. 11 " + " ".join(f"{o:.3f}" for o in SMALL[11]))
LIMITED = {q: seed_orders(10, scheme="hr", term=q) for q in (0.0, 1.0, -1.0)}
TIMES["order study"] = time.time() - _s
OVER = [m / prediction(k) for m, k in zip(ORD[10, "linear", "mean", 0.9]["m1"], ORD[10, "linear", "mean", 0.9]["k"])]
say("The first moment shows the order plainly. Its error in Eq. 10 is the missing term: to first order the crystals grow at the rate $G(1 + kG'/2)$, and the error over that prediction is <<a:.4f>> to <<b:.4f>>. "
    "In the density itself (L1) the first order shows late: at 200 cells and a largest Courant number of 0.9 Eq. 10 has the *smaller* error, and at 0.3 its L1 order between 400 and 800 cells is still <<c:.2f>>. "
    "Refined in the cell width alone, at a small time step, Eq. 10 has L1 orders of <<s1:.2f>> to <<s2:.2f>> and Eq. 11 of <<s3:.2f>> to <<s4:.2f>>. "
    "Densities at the cell centres, the reading of Table 9, give the same orders as cell means at a fixed Courant number. If $f_n$ is read as the density at $nh$, both schemes are first order. With the van Leer limiter (linear law, largest Courant number 0.9, last pair of grids) Eq. 10 has L1 order <<d:.2f>>, and with the "
    "missing term added <<e:.2f>>. **Table 9 is not affected**: there the term changes the high-resolution entry by <<g:.3f>> %, because the time step is very small.",
    s1=min(SMALL[10]), s2=max(SMALL[10]), s3=min(SMALL[11]), s4=max(SMALL[11]),
    a=min(OVER), b=max(OVER), c=ORD[10, "linear", "mean", 0.3]["o_L1"][1], d=LIMITED[0.0]["o_L1"][-1], e=LIMITED[1.0]["o_L1"][-1],
    g=100 * (err("dep", "hr", term=1.0) / err("dep", "hr") - 1))

# %% [markdown]
# ### Where the limiter is needed: a sharp seed
#
# A box of crystals (CHOSEN) grows over twice its width at constant rate. This is the case for which the paper recommends the high-resolution schemes.

# %%
BOX_N, BOX_NU = (100, 200, 400, 800), (0.1, 0.5)
BOX = {(s, nu, n): M.box_seed(n, s, nu) for s in ("hr", "lw", "up") for nu in BOX_NU for n in BOX_N}
print("L1 error (seed area 0.2)            n = 100     200     400     800    lowest density (n = 200)   third-moment error (n = 200)")
for nu in BOX_NU:
    for s in ("hr", "lw", "up"):
        b = BOX[s, nu, 200]
        print(f"  Courant {nu:g}  {NAMES[s]:<14}      " + "".join(f"{BOX[s, nu, n]['L1']:8.4f}" for n in BOX_N) + f"        {b['min'] + 0.0:8.3f}                   {b['third']:.1e}")
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7))
for law, c in zip(LAW, ("C3", "C1")):
    ax[0].plot(H_LADDER, LAD[law][0], "o-" if law == "indep" else "s--", color=c, label=f"growth {'independent of' if law == 'indep' else 'dependent on'} size")
ax[0].axhline(M.excess_factor(NU), color="k", lw=1, ls=":", label="2/(1 + Courant number)")
ax[0].set(xscale="log", xlabel="cell width (µm)", ylabel="crystals held / exact number", title="Lax-Wendroff, face open, steady state")
ax[0].set_xticks(H_LADDER, [f"{h:g}" for h in H_LADDER])
ax[0].minorticks_off()
ax[0].legend(fontsize=8)
for s, c in (("lw", "C3"), ("hr", "C0")):
    ax[1].plot(BOX[s, 0.5, 200]["x"], BOX[s, 0.5, 200]["f"], color=c, lw=1.5, label=_lab[s])
ax[1].plot([0.5, 0.6, 0.6, 0.8, 0.8, 0.95], [0, 0, 1, 1, 0, 0], color="0.6", lw=1, label="exact")
ax[1].set(xlim=(0.5, 0.95), xlabel="size (-)", ylabel="density (-)", title="Box seed, 200 cells, Courant number 0.5")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
_wins = sum(BOX["hr", nu, n]["L1"] < BOX["lw", nu, n]["L1"] for nu in BOX_NU for n in BOX_N)
say("Without a limiter the density falls to <<a:.2f>> and <<b:.2f>>, at Courant numbers 0.5 and 0.1; with it no density is negative, and its L1 error is the smaller one in <<w:d>> of <<t:d>> runs. Two cautions. The moments hide poor "
    "point values: the high-resolution L1 error at 200 cells and Courant number 0.5 is <<c:.0f>> % of the crystals while the third moment is right to <<d:.2f>> %. And the face at zero size plays no part here, because the seed has no crystals there.",
    a=BOX["lw", 0.5, 200]["min"], b=BOX["lw", 0.1, 200]["min"], w=_wins, t=len(BOX_NU) * len(BOX_N), c=100 * BOX["hr", 0.5, 200]["L1"] / 0.2, d=100 * BOX["hr", 0.5, 200]["third"])

# %% [markdown]
# ### What does not come back

# %%
_s = time.time()
EX1 = {eq: M.example1_maximum(eq) for eq in (10, 11)}
EX1_LIFT = {eq: M.example1_maximum(eq, np.exp(0.02)) for eq in (10, 11)}
TIMES["Example 1"] = time.time() - _s


def eq34_maximum(c0=13.3, c1=0.136, c2=3.48e-4):
    """Largest value of the printed seed of Example 2, Eq. 34."""
    return c1 ** 2 / (4 * c2) - c0


CORNERS = [eq34_maximum(13.3 + a * 0.05, 0.136 + b * 0.0005, 3.48e-4 + c * 0.005e-4) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
say("- **Example 1** (Table 2, p. 2743): the printed inputs give largest errors of <<a:.3f>> (Eq. 10) and <<b:.1f>> (Eq. 11) against the printed 1.37 and 16.3; a start density 2 % higher, a fitted factor that the paper does not print, "
    "gives <<c:.2f>> and <<d:.1f>>.\n"
    "- **Examples 2 and 3**: the initial solute concentration is not printed, and the seed of Eq. 34 is negative at every size with its coefficients as rounded in print (largest value <<e:.4f>>; the rounding allows <<f:.2f>> to <<g:+.2f>>, so both signs), so the page rebuilds neither, "
    "and nothing here concerns growth in two dimensions.", a=EX1[10], b=EX1[11], c=EX1_LIFT[10], d=EX1_LIFT[11], e=eq34_maximum(), f=min(CORNERS), g=max(CORNERS))

# %% [markdown]
# ## Validation
#
# - **Check table:** every row agrees within its tolerance, before the first result.
# - **Closed form against a linear solve:** the factor $2/(1+\nu_0)$ is derived from the balance at the face, the ladder above solves the whole scheme.
# - **pymrm against other routes:** the upwind and central balances against closed-form recurrences, van Leer against `scipy`.
# - **Identities**, which hold by construction and test the coding only: the number balance in pymrm, the number in the box seed, and the exact shift at Courant number 1.

# %%
ROUTE = {"upwind": "up", "central (no limiter)": "central", "van Leer": "vanleer"}


def route_gap(**kw):
    """Largest relative gap of the pymrm balance to the other routes (check table), size-independent growth."""
    return max(abs(steady_error("indep", LIMS[s], **kw) / CV.loc[f"steady_exact_inflow_{q}", "value"] - 1) for s, q in ROUTE.items())


ID = {"id_pymrm_number": max(abs(M.SizeBalance(replace(BASE, z=z)).solve()["number"] - 1) for z in LAW.values()),
      "id_box_number": max(abs(BOX["hr", nu, n]["number"]) for nu in BOX_NU for n in BOX_N),
      "id_exact_shift": max(M.box_seed(200, s, 1.0)["L1"] for s in ("hr", "lw", "up"))}
print(f"pymrm against the other routes: largest relative gap below 1e-4 (here {route_gap():.0e})")
print(f"number of crystals in pymrm: 1 to 1e-8 (here {ID['id_pymrm_number']:.0e}); in the box seed: exact to 1e-11 (here {ID['id_box_number']:.0e}); "
      f"shift at Courant number 1: exact to 1e-12 (here {ID['id_exact_shift']:.0e})")

# %% [markdown]
# ### The advice, tried on other cases
#
# The Reuse section gives three pieces of advice for the face at zero size. Here they are run on other crystallizers, time steps and starts: an MSMPR with other constants (growth rate 0.02 µm/s,
# residence time 500 s, $z=0.5$), started at the steady state or empty; the crystallizer of Table 8 with longer time steps and another residence time; two batches without nucleation; and a nucleation rate that changes in time.
# The exact distributions come from Eq. 45 or, for the batches and the changing rate, from following the crystals back along their growth curve.

# %%
OTHER = M.Crystallizer(G0=0.02, B0=5.0, tau=500.0, gamma=0.05, z=0.5)
BATCH = replace(OTHER, B0=0.0, tau=np.inf)


def front(cr, t):
    """Size at time ``t`` of a crystal born at zero size at time 0."""
    e = 1 - cr.z
    return ((1 + cr.gamma * e * cr.G0 * t) ** (1 / e) - 1) / cr.gamma


def by_growth_curve(cr, start, t, rate):
    """Exact density at time ``t`` for a nucleation rate ``rate(time)`` and a start distribution."""
    e = 1 - cr.z

    def density(x):
        q = (1 + cr.gamma * x) ** e
        age = (q - 1) / (cr.gamma * e * cr.G0)                  # time to grow from zero size to x
        x0 = (np.maximum(q - cr.gamma * e * cr.G0 * t, 1) ** (1 / e) - 1) / cr.gamma
        old = start(x0) * cr.growth(x0) * np.exp(-t / cr.tau)
        return np.where(age < t, rate(np.maximum(t - age, 0)) * np.exp(-age / cr.tau), old) / cr.growth(x)
    return density


def seed_exp(x):
    """Exponential seed, largest at zero size."""
    return np.exp(-x / 5)


def seed_40(x):
    """Seed around 40 um."""
    return np.exp(-(x - 40) ** 2 / 50)


CASES = [  # (label, crystallizer, h, k, cells, start, exact end)
    ("other constants, steady start, small step", OTHER, 0.2, 1 / 6, 3500, OTHER.steady, OTHER.steady),
    ("other constants, steady start, large step", OTHER, 0.2, 5 / 6, 3500, OTHER.steady, OTHER.steady),
    ("other constants, empty start, large step", OTHER, 0.2, 5 / 6, 3500, lambda x: 0 * x,
     lambda x: np.where(x < front(OTHER, T_END), OTHER.steady(x), 0.0)),
    ("Table 8, step 0.1 s", BASE, 0.01, 0.1, 700, BASE.steady, BASE.steady),
    ("Table 8, step 1 s", BASE, 0.01, 1.0, 700, BASE.steady, BASE.steady),
    ("Table 8 with tau = 400 s, step 0.1 s", replace(BASE, tau=400.0), 0.01, 0.1, 2500, replace(BASE, tau=400.0).steady, replace(BASE, tau=400.0).steady),
    ("batch, no nucleation, exponential seed", BATCH, 0.2, 5 / 6, 3500, seed_exp, by_growth_curve(BATCH, seed_exp, T_END, lambda s: 0 * s)),
    ("batch, no nucleation, seed at 40 um", BATCH, 0.2, 5 / 6, 3500, seed_40, by_growth_curve(BATCH, seed_40, T_END, lambda s: 0 * s)),
    ("Table 8, step 5 s (Courant number 0.84)", BASE, 0.01, 5.0, 700, BASE.steady, BASE.steady),
]


def advice(case, scheme, face):
    """Number balance and relative L1 error of one case."""
    _, cr, h, k, n, start, exact = case
    x = (np.arange(n) + 0.5) * h
    f0 = start(x)
    f = M.march(cr, f0, h, k, T_END, scheme, face)
    return M.number_balance(f, f0, h, T_END, cr.B0, cr.tau), np.abs(f - exact(x)).sum() / exact(x).sum()


def rising_falling(s, swing=0.9):
    """Nucleation rate of the case that changes in time (period 100 s)."""
    return OTHER.B0 * (1 + swing * np.sin(2 * np.pi * np.asarray(s) / 100))


def changing_rate(present=True, face="inflow", scheme="hr"):
    """High-resolution error with zero points over the error with ``B0/G(0)``, and the number balance.

    ``present`` takes the rate of the moment for the density at zero size; otherwise its mean value.
    """
    h, k, x = 0.05, 5 / 12, (np.arange(8000) + 0.5) * 0.05
    f0 = OTHER.steady(x)
    exact = by_growth_curve(OTHER, OTHER.steady, T_END, rising_falling)(x)
    zero = M.march(OTHER, f0, h, k, T_END, "hr", "zero points", nucleation=rising_falling)
    f = M.march(OTHER, f0, h, k, T_END, scheme, face, nucleation=rising_falling)
    if not present:                                 # the right nuclei, the mean rate in the density at zero size
        steps = round(T_END / k)
        coef = tuple(c[None, :] for c in M.coefficients(10, OTHER.growth, OTHER.growth_slope, h, k, x.size))
        nuclei = k / h * rising_falling((np.arange(steps) + 0.5) * k)
        f = M.advance(f0[None, :], coef, steps, scheme, decay=k / OTHER.tau, nuclei=nuclei, inflow=np.array([OTHER.B0 / OTHER.G0]))[0]
    return np.abs(zero - exact).sum() / np.abs(f - exact).sum(), M.number_balance(f, f0, h, T_END, rising_falling, OTHER.tau, k=k)


def step_effect(k=10.0, given=None):
    """Number balance of a closed run over one residence time from an empty vessel, with time step ``k`` against tau = 100 s."""
    f0 = np.zeros(2000)
    return M.number_balance(M.march(BASE, f0, 0.02, k, 100.0, "lw", "closed"), f0, 0.02, 100.0, BASE.B0, BASE.tau, k=given)


_s = time.time()
ADV = {(i, s, face): advice(c, s, face) for i, c in enumerate(CASES)
       for s, face in (("lw", "zero points"), ("lw", "closed"), ("hr", "zero points"), ("hr", "inflow"), ("up", "zero points"))}
TIMES["advice"] = time.time() - _s
print(f"{'':<44}number of crystals over the expected number        relative L1 error")
print(f"{'case':<44}{'LW open':>9}{'LW closed':>11}{'HR':>9}{'HR inflow':>11}{'upwind':>9}   {'LW closed':>10}{'HR':>10}{'HR inflow':>11}{'upwind':>10}")
for i, c in enumerate(CASES):
    v = [ADV[i, "lw", "zero points"], ADV[i, "lw", "closed"], ADV[i, "hr", "zero points"], ADV[i, "hr", "inflow"], ADV[i, "up", "zero points"]]
    print(f"{c[0]:<44}{v[0][0]:9.4f}{v[1][0]:11.4f}{v[2][0]:9.4f}{v[3][0]:11.4f}{v[4][0]:9.4f}   "
          f"{v[1][1]:10.2e}{v[2][1]:10.2e}{v[3][1]:11.2e}{v[4][1]:10.2e}")


def advice_of(i, s, f):
    """Result of one case, taken from the table when it is there."""
    return ADV[i, s, f] if (i, s, f) in ADV else advice(CASES[i], s, f)


def gain(i, with_value=("hr", "inflow")):
    """High-resolution error with zero points over the error with another scheme or face."""
    return advice_of(i, "hr", "zero points")[1] / advice_of(i, *with_value)[1]


NUCLEATION, NO_NUCLEATION, LARGE_STEP = range(6), (6, 7), 8     # indices in CASES


def advice_scores(good="closed", good_hr="inflow", blind="up", cases=range(8)):
    """The numbers behind the advice; the arguments swap in another treatment of the face."""
    gains = [gain(i, ("hr", good_hr)) for i in NUCLEATION]
    return dict(ru_balance_gap=max(abs(advice_of(i, s, f)[0] - 1) for i in cases for s, f in (("lw", good), ("hr", good_hr), ("up", "zero points"))),
                ru_gain_min=min(gains), ru_gain_max=max(gains), ru_blind_ratio=advice_of(3, blind, "zero points")[1] / advice_of(3, "hr", good_hr)[1])


def advice_limits(with_value=("hr", "inflow"), open_="zero points"):
    """Where the density at zero size does not help, and the open face at a large time step."""
    b = [gain(i, with_value) for i in NO_NUCLEATION]
    return dict(ru_gain_batch_low=min(b), ru_gain_batch_high=max(b), ru_gain_large_step=gain(LARGE_STEP, with_value),
                ru_open_large_step=advice_of(LARGE_STEP, "lw", open_)[0])


def advice_changing(now=True, mean=False, face="inflow", scheme="hr"):
    """The case with a nucleation rate that changes in time."""
    g, balance = changing_rate(now, face, scheme)
    return dict(ru_osc_now=g, ru_osc_mean=changing_rate(mean)[0], ru_osc_balance=abs(balance - 1))


LIMITS, CHANGING, STEP = advice_limits(), advice_changing(), step_effect()
ADVICE = advice_scores()
OTHERS = [(OTHER, 700.0, 1200), (OTHER, 1000.0, 1200), (M.Crystallizer(G0=1e-3, B0=1e3, tau=3600.0, gamma=2.0, z=-1.0), 20.0, 600)]


def pymrm_elsewhere(scheme=vanleer):
    """Largest relative L1 error of the pymrm balance for other crystallizers, against Eq. 45."""
    return max(M.SizeBalance(cr, h=L / n, L_max=L, scheme=scheme).solve()["area"] / (cr.B0 * cr.tau) for cr, L, n in OTHERS)


say("With the face open, Lax-Wendroff fails the number balance in the six cases with nucleation and a small time step, by a factor <<a:.2f>> to <<b:.2f>>; at a Courant number of 0.84 at zero size the factor is <<o:.2f>>. In the batch with an exponential seed the excess is <<c:.1f>> %, and with a seed away from zero size there is none. "
    "With the face closed, and for the two other schemes, the balance holds to better than 0.1 % everywhere (here <<d:.2f>> %). "
    "Using $B_0/G(0)$ as the density at zero size for the limiter lowers the high-resolution error in all <<n:d>> cases with nucleation and a small time step, by a factor <<e:.2f>> to <<f:.1f>>: the gain is largest in the three cases with a short time step and "
    "smallest for the empty start, where the distribution ends in a sharp front. Without nucleation it changes nothing (<<l1:.3f>> and <<l2:.3f>>), and at a Courant number of 0.84 at zero size there is no gain either (<<l3:.3f>>). **The number balance cannot see smearing:** upwind passes it, and in the case with a step of 0.1 s its error is <<g:.0f>> times that of the high-resolution scheme with the inflow value. The pymrm balance, solved for three other combinations of "
    "constants and largest size, is within <<p:.1e>> of Eq. 45 (relative L1).",
    o=LIMITS["ru_open_large_step"], l1=LIMITS["ru_gain_batch_low"], l2=LIMITS["ru_gain_batch_high"], l3=LIMITS["ru_gain_large_step"],
    a=min(ADV[i, "lw", "zero points"][0] for i in range(6)), b=max(ADV[i, "lw", "zero points"][0] for i in range(6)), c=100 * (ADV[6, "lw", "zero points"][0] - 1),
    d=100 * ADVICE["ru_balance_gap"], n=6, e=ADVICE["ru_gain_min"], f=ADVICE["ru_gain_max"], g=ADVICE["ru_blind_ratio"], p=pymrm_elsewhere())

say("**A nucleation rate that changes in time.** The first crystallizer, with a nucleation rate that rises and falls by 90 % in periods of 100 s: with $B_0/G(0)$ of the moment the high-resolution error is <<a:.2f>> times smaller than with "
    "zero points; with the mean rate in $B_0/G(0)$ it is larger, a factor <<b:.2f>>. The number of crystals agrees with the integral of the nucleation rate (gap below 1e-6, from the crystals that grow past the end of the size axis; it falls when the axis is made longer). **A coarse time step moves the number balance too:** with every face closed, a "
    "time step of a tenth of the residence time gives <<c:.3f>> for one residence time from an empty vessel. With `k` given, `number_balance` counts in the same time steps and this effect is gone.",
    a=CHANGING["ru_osc_now"], b=CHANGING["ru_osc_mean"], c=STEP)

# %% [markdown]
# ### Claims and break table
#
# Every number of the page is registered with its check. The break table then injects one defect, or one competing reading, at a time through the same functions and shows which claims fail.

# %%
def s_table(schemes=("hr", "up", "lw"), units=1, **kw):
    """Table 9: counts and the window of N."""
    out = {f"c1_count_{src}": table9(units=units, schemes=schemes, source=src, **kw)["count"] for src in ("after", "old")}
    w = set(cell_window(units, schemes=schemes, source="after", **kw)) & set(cell_window(units, schemes=schemes, source="old", **kw))
    out["c1_n_values"] = len(w)
    if w:
        out["c1_n_low"], out["c1_n_high"] = min(w), max(w)
    return out


def s_errors(at="centre", hr="hr"):
    """The entries of Table 9 and the two more errors of the swap table."""
    out = {f"c1_{s}_{law}": err(law, hr if s == "hr" else s, at=at) for law in LAW for s in NAMES}
    out |= {f"c2_closed_{law}": err(law, "lw", 0.0, at=at) for law in LAW}
    for law in LAW:
        out |= {f"op_lw_open_{law}": share(law, "lw", at=at), f"op_lw_closed_{law}": share(law, "lw", 0.0, at=at),
                f"op_hr_closed_{law}": share(law, hr, at=at), f"op_hr_open_{law}": share(law, "hr", 1.0, at=at)}
    return out | {f"c2b_open_{law}": err(law, "hr", 1.0, at=at) for law in LAW}


def s_faces(closed=0.0, phi1=1.0):
    """What the closed face does; ``closed`` is the limiter value on the closed face."""
    q = lambda law, **kw: err(law, "hr", **kw) / err(law, "lw", None if closed == 1.0 else closed, **kw)  # noqa: E731
    return {"c2_ratio_indep": q("indep"), "c2_ratio_dep": q("dep"), "c2_ratio_least": min(q(law, **kw) for law in LAW for kw in READ_C2),
            "c2_second_after": second_face("indep", phi1), "c2_second_old": second_face("indep", phi1, source="old"),
            "c2_second_low": min(second_face(law, phi1, **kw) for law in LAW for kw in READ_C2), "c2_second_high": max(second_face(law, phi1, **kw) for law in LAW for kw in READ_C2)}


def s_swap(open_=1.0):
    """Open over closed."""
    v = swap_ratios(open_)
    out = {f"c2b_{s}_{law}": v[law, s] for law in LAW for s in ("hr", "lw")}
    return out | {"c2b_least": min(swap_ratios(open_, READ_C2 if open_ == 1.0 else ({},)).values())}


def s_factor(phi0=None):
    """Lax-Wendroff over the high-resolution entry."""
    return {f"t9_factor_{law}": err(law, "lw", phi0) / err(law, "hr") for law in LAW}


def s_ladder(phi0=1.0):
    """Steady ratios against the closed form."""
    v = {law: ladder(law, phi0) for law in LAW}
    d = np.concatenate([np.diff(v[law][0]) for law in LAW])
    return dict(c3_rising=int((d > 1e-6).sum()), c3_gap_indep=abs(v["indep"][1] - M.excess_factor(NU)), c3_gap_dep=abs(v["dep"][1] - M.excess_factor(NU)),
                c3_ratio_h001=v["indep"][0][1], c4_gap=courant_gap(phi0), c4_small_step=M.unlimited_steady(BASE, 1e-6, 1e-4, phi0)[0])


def s_held(phi0=None, hr_phi0=None):
    """Number and third moment at 400 s."""
    lw, hr = [held(law, "lw", phi0) for law in LAW], [held(law, "hr", hr_phi0) for law in LAW]
    return dict(c5_lw_number=min(v[0] for v in lw), c5_lw_third=min(v[1] for v in lw), c5_lw_number_indep=lw[0][0], c5_hr_gap=max(abs(x - 1) for v in hr for x in v))


def s_pymrm(scheme=vanleer, cen=M.central, **kw):
    """The steady balance in pymrm."""
    v = {law: pymrm_orders(law, scheme, **kw) for law in LAW}
    out = dict(c6_order_low=min(o for x in v.values() for o in x[1]), c6_order_high=max(o for x in v.values() for o in x[1]),
               c6_gain=min(err(law, "hr") / v[law][0][1] for law in LAW), c6_error_indep=v["indep"][0][1], c6_error_dep=v["dep"][0][1],
               c8_ratio_indep=steady_error("indep", cen) / PM["indep", "van Leer"][0][1], c8_ratio_dep=steady_error("dep", cen) / PM["dep", "van Leer"][0][1])
    if not kw:
        so = [o for law in LAW for o in self_orders(law, scheme)]
        out |= dict(c6_self_low=min(so), c6_self_high=max(so))
    return out


def s_order(term=0.0, at="mean", half=0.5, laws=tuple(M.LAWS), grid=0):
    """Orders of Eqs. 10 and 11 without limiter."""
    a = {(eq, law): seed_orders(eq, law, term=term if eq == 10 else 0.0, at=at) for eq in (10, 11) for law in laws}
    lo = lambda eq, f: f(o for law in laws for o in a[eq, law]["o_m1"])  # noqa: E731
    p = [m / prediction(k, half) for m, k in zip(a[10, "linear"]["m1"], a[10, "linear"]["k"])]
    return dict(c10_eq10_low=lo(10, min), c10_eq10_high=lo(10, max), c10_eq11_low=lo(11, min), c10_eq11_high=lo(11, max), c11_low=min(p), c11_high=max(p),
                c10_l1_n200=a[10, "linear"]["L1"][grid] / a[11, "linear"]["L1"][grid])


def s_limited(term10=0.0, repaired=1.0):
    """L1 order with the van Leer limiter, last pair of grids."""
    return dict(c12_eq10=LIMITED[term10]["o_L1"][-1], c12_repaired=LIMITED[repaired]["o_L1"][-1])


def s_box(lw="lw", hr="hr", nu15=0.5):
    """The box seed."""
    v = {(q, nu, n): M.box_seed(n, s, nu) for q, s in (("hr", hr), ("lw", lw)) for nu in BOX_NU for n in BOX_N}
    b = M.box_seed(200, hr, nu15)
    return dict(c14_lw_min=max(v["lw", nu, 200]["min"] for nu in BOX_NU), c14_hr_min=min(v["hr", nu, n]["min"] for nu in BOX_NU for n in BOX_N),
                c14_wins=sum(v["hr", nu, n]["L1"] < v["lw", nu, n]["L1"] for nu in BOX_NU for n in BOX_N), c15_l1=b["L1"] / 0.2, c15_third=b["third"])


def s_figures(fine="fig7-lw-h0.1", scale=1.0):
    """The digitised curves of Example 2."""
    x, a, b = fig7(fine)
    return dict(c16_shared=fig7_shared(fine)[1], c16_count=int((a - b > 1e-6).sum()), c16_margin=float((a - b).min()), c17_share=table4_share("marks", scale), c17_tail=table4_share("tail", scale), c17_all=table4_share("all", scale))


def s_table5(growth="dep", lw="Lax-Wendroff"):
    """Printed errors on two grids."""
    return dict(t5_lw=table5_factor(lw, growth), t5_up=table5_factor("Upwind", growth), t5_hr=table5_factor("High res.", growth), t5_lw_indep=table5_factor(lw, "indep"))


def s_seed(c0=13.3, half=1.0):
    """The seed of Eq. 34 and its rounding corners."""
    v = [eq34_maximum(c0 + half * a * 0.05, 0.136 + half * b * 0.0005, 3.48e-4 + half * c * 0.005e-4) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    return dict(c18_max=eq34_maximum(c0), c18_low=min(v), c18_high=max(v))


def s_reuse(good="closed", good_hr="inflow", open_="zero points", away=7, scheme=vanleer, blind="up"):
    """The advice on other cases."""
    a = lambda i: ADV[i, "lw", open_][0]  # noqa: E731
    return dict(advice_scores(good, good_hr, blind), ru_open_low=min(a(i) for i in range(6)), ru_open_high=max(a(i) for i in range(6)), ru_batch=a(6) - 1, ru_away=abs(a(away) - 1),
                ru_pymrm=pymrm_elsewhere(scheme))


def s_inflow(phi0=1.0):
    """Crystals let in through the open face at 400 s, over the nucleation rate."""
    return {f"op_inflow_{law}": extra_inflow(law, phi0) for law in LAW}


def s_fig15(shift=0, phi0=1.0):
    """The readings of Fig. 15 and the computed steady ratio."""
    v, c = fig15(shift, phi0)
    return dict(c19_low=float(v.min()), c19_high=float(v.max()), c19_steady=c, c19_gap=float(abs(np.median(v) / c - 1)))


def s_full_cell(distance=1.0):
    """The other rule for the boundary value in pymrm."""
    e = {law: steady_error(law, distance=distance) for law in LAW}
    return dict(c6_full_cell_error=e["indep"], c6_full_cell_error_dep=e["dep"], c6_full_cell_gain=min(err(law, "hr") / e[law] for law in LAW))


def s_small(k=K_SMALL):
    """Orders in the cell width alone at a small time step."""
    v = {eq: SMALL[eq] if k == K_SMALL else small_step(eq, k) for eq in (10, 11)}
    return dict(c10_small_low=min(v[10]), c10_small_high=max(v[10]), c10_small_eq11=max(abs(o - 2) for o in v[11]))


def s_centre(at="centre", term=0.0):
    """Orders in the first moment for densities at the cell centres, both laws, two Courant numbers."""
    off = {(eq, target): max(abs(o - target) for law in M.LAWS for nu in (0.9, 0.3)
                             for o in seed_orders(eq, law, nu_max=nu, at=at, term=term if eq == 10 else 0.0)["o_m1"]) for eq, target in ((10, 1), (11, 2))}
    return dict(c10_centre_eq10=off[10, 1], c10_centre_eq11=off[11, 2])


def s_time(units=1):
    """End times that return Table 9."""
    t = times_that_fit(HISTORY, units)
    return dict(c1_t_low=int(min(t)), c1_t_high=int(max(t)))


STUDIES = [s_inflow, s_fig15, s_full_cell, s_small, s_centre, s_time, advice_limits, advice_changing,
           lambda scheme=upwind: {f"c2_upwind_{law}": upwind_with_inflow(law, scheme) for law in LAW}, lambda given=None: dict(ru_step=step_effect(given=given)),
           s_table, s_errors, s_faces, s_swap, s_factor, s_ladder, s_held, s_pymrm, s_order, s_limited, s_box, s_figures, s_table5, s_seed, s_reuse,
           lambda k=K: dict(courant=BASE.G0 * k / H),
           lambda inflow=0.0, first_cell=1.0: dict(c7_gap=max(abs(first_cell_gap(law, inflow, first_cell)) for law in LAW)),
           lambda **kw: dict(c9_gap=route_gap(**kw)),
           lambda term=1.0: dict(c13_change=abs(err("dep", "hr", term=term) / err("dep", "hr") - 1)),
           lambda e=EX1: dict(ex1_eq10=e[10], ex1_eq11=e[11]),
           lambda at="mean": dict(c10_eq11_nh=max(seed_orders(11, law, at=at if at == "mean" else "right")["o_m1"][-1] for law in M.LAWS)),
           lambda nu=0.3: dict(c10_l1_late=seed_orders(10, nu_max=nu, ns=(400, 800))["o_L1"][0])]
s_upwind, s_step = STUDIES[8:10]
s_courant, s_first, s_route, s_term, s_ex1, s_nh, s_late = STUDIES[-7:]
_s = time.time()
B = {}
for f in STUDIES[:-7]:
    B |= f()
B |= s_courant() | s_first() | s_route() | s_term() | s_ex1() | s_nh("right") | s_late() | ID
TIMES["claims"] = time.time() - _s

# %%
V = lambda r: dict(rtol=r)  # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("courant", "value", V(1e-9)),
    ("c1_count_after", "exact", dict(margin=C1_COUNT["after"]["margin"], min_margin=0.02, note="of 6 entries within one unit, decay after the step; margin in units")),
    ("c1_count_old", "exact", dict(margin=C1_COUNT["old"]["margin"], min_margin=0.02, note="the same, decay from the old density")),
    ("c1_n_values", "exact", dict(note="numbers of cells that return all six entries, both readings")),
    ("c1_n_low", "exact", dict(note="smallest of them")), ("c1_n_high", "exact", dict(note="largest of them")),
    *[(f"c1_{s}_{law}", "value", V(1e-3)) for law in LAW for s in NAMES],
    ("t9_factor_indep", "bound", dict(min=200, basis=CH, note="Lax-Wendroff over high-resolution, rebuilt")),
    ("t9_factor_dep", "bound", dict(min=200, basis=CH, note="the same, size-dependent growth")),
    *[(f"c2_closed_{law}", "value", V(1e-3)) for law in LAW], *[(f"c2b_open_{law}", "value", V(1e-3)) for law in LAW],
    *[(f"c2b_{s}_{law}", "bound", dict(min=100, basis=CH, note="open over closed face")) for s in ("hr", "lw") for law in LAW],
    ("c2b_least", "bound", dict(min=100, basis=CH, note="the smallest over five readings, two schemes, two laws")),
    *[(f"c2_ratio_{q}", "bound", dict(min=5, basis=CH, note="high-resolution over closed Lax-Wendroff")) for q in ("indep", "dep", "least")],
    ("c2_second_after", "value", V(1e-3)), ("c2_second_old", "value", V(1e-3)),
    *[(f"c2_second_{q}", "bound", dict(min=1 / 3, max=3, basis=CH, note="phi = 1 on the second face, face at zero size closed; five readings, two laws; rule set during the build")) for q in ("low", "high")],
    *[(f"c2_upwind_{law}", "bound", dict(min=0.98, max=1.02, basis=CH, note="upwind with nucleation as inflow over the upwind march")) for law in LAW],
    *[(f"op_{s}_{f}_{law}", "value", V(1e-3)) for law in LAW for s in ("lw", "hr") for f in ("open", "closed")],
    *[(f"op_inflow_{law}", "bound", dict(min=0.9, max=1.0, basis=CH, note="extra inflow at 400 s over the nucleation rate")) for law in LAW],
    ("c1_t_low", "exact", dict(note="s; first of 10, 20, ... 1000 s that returns all six entries")), ("c1_t_high", "exact", dict(note="s; last of them")),
    ("c19_low", "value", V(1e-2)), ("c19_high", "value", V(1e-2)), ("c19_steady", "value", V(1e-4)),
    ("c19_gap", "bound", dict(max=0.038, basis=CH, note="DIGITISED Fig. 15, median reading against the computed ratio; one pixel")),
    ("c3_rising", "exact", dict(note="rises of the steady ratio at 8 halvings, two growth laws")),
    ("c3_gap_indep", "bound", dict(max=1e-3, basis=CH, note="extrapolated ratio against 2/(1 + nu)")), ("c3_gap_dep", "bound", dict(max=1e-3, basis=CH, note="the same")),
    ("c3_ratio_h001", "value", V(1e-6)), ("c4_gap", "bound", dict(max=1e-3, basis=CH, note="Courant numbers 0.1, 0.5, 0.9, both laws")), ("c4_small_step", "value", V(1e-6)),
    ("c5_lw_number", "bound", dict(min=1.8, basis=CH, note="both growth laws")), ("c5_lw_third", "bound", dict(min=1.4, basis=CH, note="both growth laws")),
    ("c5_hr_gap", "bound", dict(max=2e-3, basis=CH, note="number and third moment, both laws")), ("c5_lw_number_indep", "value", V(1e-4)),
    ("c6_order_low", "bound", dict(min=1.9, basis="theory", note="against the exact solution, both laws")), ("c6_order_high", "bound", dict(min=1.9, max=2.1, basis="theory", note="the same")),
    ("c6_self_low", "value", V(1e-3)), ("c6_self_high", "value", V(1e-3)),
    ("c6_gain", "bound", dict(min=10, basis=CH, note="high-resolution entry over the pymrm error")), ("c6_error_indep", "value", V(1e-3)), ("c6_error_dep", "value", V(1e-3)),
    ("c6_full_cell_error", "value", V(1e-3)), ("c6_full_cell_error_dep", "value", V(1e-3)), ("c6_full_cell_gain", "value", V(1e-3)),
    ("c7_gap", "bound", dict(max=0.02, basis=CH, note="pymrm with zero density and nuclei in cell 1 against the march")),
    ("c8_ratio_indep", "bound", dict(min=0.5, max=2.0, basis=CH, note="central over van Leer")), ("c8_ratio_dep", "bound", dict(min=0.5, max=2.0, basis=CH, note="the same")),
    ("c9_gap", "bound", dict(max=1e-4, basis=CH, note="pymrm against closed forms and scipy")),
    ("c10_eq10_low", "bound", dict(min=0.95, max=1.05, basis="theory", note="Eq. 10, first moment, two laws, cell means")), ("c10_eq10_high", "bound", dict(min=0.95, max=1.05, basis="theory", note="the same")),
    ("c10_eq11_low", "bound", dict(min=1.95, max=2.05, basis="theory", note="Eq. 11, first moment, two laws, cell means")), ("c10_eq11_high", "bound", dict(min=1.95, max=2.05, basis="theory", note="the same")),
    ("c10_eq11_nh", "bound", dict(min=0.95, max=1.05, basis="theory", note="Eq. 11 with the density at n h, last pair")),
    ("c10_l1_n200", "bound", dict(max=1.0, basis=CH, note="L1 error of Eq. 10 over Eq. 11 at 200 cells")), ("c10_l1_late", "value", V(1e-3)),
    ("c10_small_low", "bound", dict(min=1.9, max=2.1, basis="theory", note="Eq. 10, L1, one small time step")), ("c10_small_high", "bound", dict(min=1.9, max=2.1, basis="theory", note="the same")),
    ("c10_small_eq11", "bound", dict(max=0.05, basis="theory", note="Eq. 11, distance of its L1 orders to 2")),
    ("c10_centre_eq10", "bound", dict(max=0.05, basis="theory", note="centre values, first moment, distance to order 1")), ("c10_centre_eq11", "bound", dict(max=0.05, basis="theory", note="the same, distance to order 2")),
    ("c11_low", "bound", dict(min=0.99, max=1.01, basis=CH, note="error over k G'/2 prediction")), ("c11_high", "bound", dict(min=0.99, max=1.01, basis=CH, note="the same")),
    ("c12_eq10", "bound", dict(max=1.3, basis=CH, note="van Leer, L1, last pair, Courant 0.9")), ("c12_repaired", "bound", dict(min=1.8, basis=CH, note="the same with the missing term")),
    ("c13_change", "bound", dict(max=1e-3, basis=CH, note="effect of the missing term on Table 9")),
    ("c14_lw_min", "bound", dict(max=-0.1, basis=CH, note="lowest density, both Courant numbers")), ("c14_hr_min", "bound", dict(min=-1e-12, basis="theory", note="all 8 runs")),
    ("c14_wins", "exact", dict(note="of 8 runs with the smaller L1 error for the high-resolution scheme")),
    ("c15_l1", "bound", dict(min=0.05, basis=CH, note="share of the crystals")), ("c15_third", "bound", dict(max=1e-3, basis=CH, note="third moment")),
    ("c16_count", "exact", dict(margin=B["c16_margin"], min_margin=0.02, note="of 6 dashes, DIGITISED Fig. 7; margin in the ratio")), ("c16_margin", "value", V(1e-3)),
    ("c16_shared", "exact", dict(note="dashes of all three curves of Fig. 7 at which the finer grid is further off")),
    ("c17_share", "bound", dict(min=0.6, basis=CH, note="DIGITISED Fig. 3a, dashes only; rule reset after the plan check")), ("c17_tail", "value", V(1e-3)), ("c17_all", "value", V(1e-3)),
    ("c18_max", "bound", dict(max=0.0, basis="theory", note="Eq. 34 as printed")), ("c18_low", "bound", dict(max=-0.1, basis=CH, note="rounding corners")), ("c18_high", "bound", dict(min=0.1, basis=CH, note="rounding corners")),
    ("t5_lw", "value", V(1e-6)), ("t5_up", "value", V(1e-6)), ("t5_hr", "value", V(1e-6)), ("t5_lw_indep", "value", V(1e-6)),
    ("ex1_eq10", "value", V(1e-3)), ("ex1_eq11", "value", V(1e-3)),
    ("ru_open_low", "bound", dict(min=1.1, basis=CH, note="Lax-Wendroff, face open: crystals over expected, 6 cases with nucleation")), ("ru_open_high", "value", V(1e-3)),
    ("ru_balance_gap", "bound", dict(max=1e-3, basis=CH, note="closed face or limiter, 8 cases, 3 schemes")), ("ru_batch", "value", V(1e-3)), ("ru_away", "bound", dict(max=1e-12, basis="tolerance", note="seed at 40 um, face open")),
    ("ru_gain_min", "bound", dict(min=1.02, basis=CH, note="high-resolution error, zero points over inflow value, 6 cases")), ("ru_gain_max", "value", V(1e-3)),
    *[(f"ru_gain_batch_{q}", "bound", dict(min=0.98, max=1.02, basis=CH, note="the same, two batches without nucleation")) for q in ("low", "high")],
    ("ru_gain_large_step", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same at a Courant number of 0.84")), ("ru_open_large_step", "value", V(1e-3)),
    ("ru_osc_now", "bound", dict(min=1.05, basis=CH, note="changing nucleation rate, rate of the moment")), ("ru_osc_mean", "bound", dict(max=0.95, basis=CH, note="the same with the mean rate")),
    ("ru_osc_balance", "bound", dict(max=1e-6, basis=CH, note="number balance with a changing rate, steps given; crystals beyond 400 um")), ("ru_step", "value", V(1e-3)),
    ("ru_blind_ratio", "value", V(1e-3)), ("ru_pymrm", "bound", dict(max=1e-3, basis=CH, note="relative L1 against Eq. 45, three other problems")),
    ("id_pymrm_number", "bound", dict(max=1e-8, basis="identity", structural=True, note="closes by construction")),
    ("id_box_number", "bound", dict(max=1e-11, basis="identity", structural=True, note="flux form")), ("id_exact_shift", "bound", dict(max=1e-12, basis="identity", structural=True, note="Courant number 1")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, B[name] if kind == "exact" else float(B[name]), **opt)
assert set(B) == {n for n, *_ in SPEC}, set(B) ^ {n for n, *_ in SPEC}

# The opening, number by number.
_says = [("over 200", "t9_factor_indep"), ("over 200", "t9_factor_dep"), ("0.0017", "courant"), ("1997", "c1_n_low"), ("2002", "c1_n_high"),
         ("9.2e-10", "c1_lw_indep"), ("3.7e-13", "c2_closed_indep"), ("4.0e-12", "c1_hr_indep"), ("8.7e-10", "c2b_open_indep")]
_says += [(lit, f"{q}_{law}") for law in LAW for lit, q in (("92 %", "op_lw_open"), ("0.04 %", "op_lw_closed"), ("0.4 %", "op_hr_closed"), ("87 %", "op_hr_open"))]
for lit, name in _says:
    claims.says(lit, name)

# %%
ROWS = [  # (label, study, arguments)
    ("time step 0.02 s", s_courant, dict(k=0.02)),
    ("extra inflow with the face opened by 1 % only", s_inflow, dict(phi0=0.01)),
    ("end time: two units of the last digit allowed instead of one", s_time, dict(units=2)),
    ("upwind entry: van Leer in the balance with inflow", s_upwind, dict(scheme=vanleer)),
    ("Fig. 15: Lax-Wendroff line read two pixels higher", s_fig15, dict(shift=2)),
    ("Fig. 15: computed ratio with the face closed", s_fig15, dict(phi0=0.0)),
    ("pymrm: sensitivity, value half a cell from the first centre in place of a full cell", s_full_cell, dict(distance=0.5)),
    ("order in the cell width: time step 20 times larger", s_small, dict(k=1e-3)),
    ("centre values: missing term added to Eq. 10", s_centre, dict(term=1.0)),
    ("centre values: density at n h instead", s_centre, dict(at="right")),
    ("limits of the advice: upwind in place of the high-resolution scheme, face closed", advice_limits, dict(with_value=("up", "zero points"), open_="closed")),
    ("changing rate: mean rate and rate of the moment swapped", advice_changing, dict(now=False, mean=True)),
    ("changing rate: Lax-Wendroff with the face open", advice_changing, dict(face="zero points", scheme="lw")),
    ("number balance with the time step given", s_step, dict(given=10.0)),
    ("minmod in place of the van Leer limiter", s_table, dict(schemes=("minmod", "up", "lw"))),
    ("reading: cell means (Eq. 3)", s_table, dict(at="mean")),
    ("two units of the last digit allowed instead of one", s_table, dict(units=2)),
    ("reading: density at n h", s_errors, dict(at="right")),
    ("face at zero size left open where it should be closed", s_faces, dict(closed=1.0)),
    ("second face left to the limiter, five readings", s_faces, dict(phi1=None)),
    ("face opened by 1 % only (phi_0 = 0.01)", s_swap, dict(open_=0.01)),
    ("Lax-Wendroff with the face closed in Table 9", s_factor, dict(phi0=0.0)),
    ("steady state with the face closed", s_ladder, dict(phi0=0.0)),
    ("steady state with the face half open (phi_0 = 0.5)", s_ladder, dict(phi0=0.5)),
    ("moments: Lax-Wendroff face closed, high-resolution face open", s_held, dict(phi0=0.0, hr_phi0=1.0)),
    ("pymrm: upwind in place of van Leer and of central", s_pymrm, dict(scheme=upwind, cen=upwind)),
    ("pymrm: zero density at the face, nuclei in the first cell", s_pymrm, dict(inflow=0.0, first_cell=1.0)),
    ("pymrm: nucleation as inflow in the comparison with the march", s_first, dict(inflow=1.0, first_cell=0.0)),
    ("pymrm: half the inflow", s_route, dict(inflow=0.5)),
    ("Eq. 10 with the missing term added", s_order, dict(term=1.0)),
    ("order study with the density at n h", s_order, dict(at="right")),
    ("prediction k G' without its factor 1/2", s_order, dict(half=1.0)),
    ("L1 errors of Eqs. 10 and 11 compared at 400 cells", s_order, dict(grid=1)),
    ("order study: cell means where the density at n h is meant", s_nh, dict(at="mean")),
    ("late L1 order at a largest Courant number of 0.9", s_late, dict(nu=0.9)),
    ("van Leer: missing term added to Eq. 10, wrong sign in the repair", s_limited, dict(term10=1.0, repaired=-1.0)),
    ("missing term 1000 times too large in Table 9", s_term, dict(term=1000.0)),
    ("box seed: limiter in the Lax-Wendroff route", s_box, dict(lw="hr")),
    ("box seed: no limiter in the high-resolution route", s_box, dict(hr="lw")),
    ("box seed: upwind in place of high-resolution", s_box, dict(hr="up")),
    ("box seed: Courant number 1 for the moment test", s_box, dict(nu15=1.0)),
    ("Fig. 7: the h = 1 um curve in place of h = 0.1 um", s_figures, dict(fine="fig7-lw-h1")),
    ("Fig. 3a: half the excess", s_figures, dict(scale=0.5)),
    ("Table 5: the size-independent columns, and upwind for Lax-Wendroff", s_table5, dict(growth="indep", lw="Upwind")),
    ("Eq. 34 with 13.25 for 13.3", s_seed, dict(c0=13.25)),
    ("Eq. 34 without rounding", s_seed, dict(half=0.0)),
    ("Example 1 with a start density 2 % higher (fitted)", s_ex1, dict(e=EX1_LIFT)),
    ("advice not followed: face open, zero point for the limiter", s_reuse, dict(good="zero points", good_hr="zero points")),
    ("advice cases with the face closed, exponential seed for the one at 40 um", s_reuse, dict(open_="closed", away=7)),
    ("exponential seed in place of the seed at 40 um", s_reuse, dict(away=6)),
    ("other crystallizers: upwind in pymrm, minmod in place of upwind", s_reuse, dict(scheme=upwind, blind="minmod")),
]
claims.define_rows([q for q, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, study, kw in ROWS:
    for name, x in study(**kw).items():
        BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<74} {'failed':>6}  examples (claim: value with the defect)")
for q, _, _ in ROWS:
    hit = [(m, x) for a, m, x, c in BREAK if a == q and c]
    print(f"{q:<74} {len(hit):6d}  " + "; ".join(f"{m}: {x + 0.0:.3g}" for m, x in hit[:3]))
_caught = {m for _, m, _, c in BREAK if c}
_quiet = [q for q, _, _ in ROWS if not any(c for a, _, _, c in BREAK if a == q)]
assert not _quiet, _quiet
_open = sorted(set(claims.metrics) - _caught - set(ID))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; {len(ID)} are identities; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That Lax-Wendroff is better in general or on sharp seeds, or that the high-resolution schemes should not be used. How the authors' program was written, or that 2000 cells is the
# paper's number. That Tables 4 and 5 are explained: Fig. 7 and Table 5 agree with the finding, no more. Why Example 1 does not return. Anything about two size coordinates, splitting or run times. That
# Eq. 11 with a limiter is second order.

# %% [markdown]
# ## What pymrm adds
#
# The rebuilt table, the swap at zero size and the closed form need no pymrm. pymrm adds one independent route: `ConvFluxTVD` takes the density at zero size as a boundary value, so nucleation is an inflow and not a source in the
# first cell; `newton` then gives the steady distribution in a few steps, without time steps or a start-up. That route shows that the high-resolution entry of Table 9 is also mostly a boundary error. The paper itself names the boundary condition
# for Example 1. What it does not say is at which face the term acts in Example 4, and the factor $2/(1+\nu_0)$. No search of the later literature was made.

# %% [markdown]
# ## Reuse
#
# For a population balance with growth and nucleation:
#
# 1. **Let nucleation be the only thing that enters at zero size.** Put the nuclei, $B_0 k/h$, into the first cell and set the correction term to zero on the face at zero size (`face="closed"`). A van Leer, minmod or MC limiter
#    does this by itself with zero densities below zero size; Lax-Wendroff and central differences do not.
# 2. **Give a limiter the right density at zero size**, $B_0/G(0)$ with the nucleation rate of that moment, half a cell away from the first centre (`face="inflow"`), or use it as the boundary value of a pymrm balance.
#    This needs $G(0) > 0$; `Crystallizer` raises otherwise. It helps at small Courant numbers.
# 3. **Check the number balance.** Growth makes no crystals: $dN/dt = B_0 - N/\tau$. `number_balance` compares a run with it, for a constant nucleation rate or a function of time (`march` takes the same function as `nucleation`).
#    For a run of `march` whose time step is not small against $\tau$, give it `k`: it then counts the decay in the
#    same steps, $1 - k/\tau$ each. For another time integration leave `k` out and keep the step small against $\tau$. It finds crystals that enter through a face; it does not find smearing, so refine the grid as well.
# 4. **Keep the limiter for sharp seeds.** Compare a scheme on point values too: moments can be good when the distribution is not.
#
# The cases on which this was tried are in the table under Validation. `number_balance` raises when crystals stand in the last cell at the end of the run, and when more than 1 % of the expected crystals are missing, as after a seed has left the axis; a smaller loss at the large end shows only as a result below 1.

# %%
# A crystallizer of your own: change the constants, the grid and the start.
mine = M.Crystallizer(G0=0.05, B0=2.0, tau=300.0, gamma=0.02, z=0.4)   # um/s, um^-3 s^-1, s, 1/um, -
h_, k_, t_ = 0.5, 0.5, 600.0                                         # um, s, s
start = np.zeros(1200)                                              # an empty vessel
for scheme, face in (("lw", "zero points"), ("lw", "closed"), ("hr", "inflow")):
    end = M.march(mine, start, h_, k_, t_, scheme, face)
    print(f"{scheme}, face at zero size '{face}': crystals over expected {M.number_balance(end, start, h_, t_, mine.B0, mine.tau, k=k_):.3f}")
steady = M.SizeBalance(mine, h=h_, L_max=600.0).solve()
print(f"steady state in pymrm: relative L1 distance to Eq. 45 {steady['area'] / (mine.B0 * mine.tau):.1e}")

# %% [markdown]
# Related pages: `J2.1` (growth and nucleation, moment closure and an upwind balance), `J2.4` (aggregation and breakage on a size grid), `J2.5` (moments by quadrature), `J1.9` (sharp fronts on a space axis).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
