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
# title: "Soares and Hamielec (1995): how many site types a chain-length distribution can show"
# description: "Some polymerisation catalysts hold several kinds of active site, and the chain-length distribution is a sum of one simple curve per kind. Soares and Hamielec (1995) find all six kinds in a computed test because its data are almost free of error; with random errors as large as those left in their polypropylene fit, the best possible test finds the sixth in about 13 % of cases (71 independent points with errors of equal size, 5 % false alarms)."
# categories: [sec:J, tier:T1, data:tier2, phase:liquid]
# date: 2026-12-22
# ---
#
# # Soares and Hamielec (1995): how many site types a chain-length distribution can show
#
# **Catalog ID:** `J5.8` · **Structures:** none (a sum of closed forms and a least-squares fit) · **Tier:** T1
#
# Some catalysts for making plastics hold several kinds of active site, and each kind makes chains with its own spread of
# lengths. Soares and Hamielec (1995) describe the measured spread as a sum of such curves, one per kind, and add kinds until
# the fit stops improving and the misfit looks random. In their computed test with six kinds the method finds all six.
# **It can do so because the test data are almost free of error: with random errors as large as the misfit left in their own
# polypropylene example, even the best possible statistical test would find the sixth kind in only about 13 % of cases.** That
# number is for 71 independent points, errors of the same size everywhere and 5 % false alarms; more points, smaller errors or
# kinds of site that differ more make the sixth easier to find.
#
# The paper compares two optimisers on that test and then applies them to a polypropylene sample. This page rebuilds both. From the
# paper's own first guesses either optimiser returns its sums of squares for two to five kinds of site ("sites" from here on),
# once two masses of Table 1 are corrected. The numbers and the conditions behind the statement in bold are under "The answer" at
# the end of the results.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J5.8-soares-hamielec-site-deconvolution"  # equals the page directory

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
# Imports. The model and the fits are numpy and scipy; pymrm contributes find_roots for the spacings of R6.
import re, sys, time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from scipy.linalg import solve_toeplitz
from scipy.optimize import least_squares, minimize_scalar, nnls
from scipy.special import expit, gamma, logit
from scipy.stats import f as f_distribution, norm
from pymrm.checks import find_roots
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
claims = Claims(PAGE.split("-")[0])
T_START, B = time.time(), {}  # B collects every number the page states


def say(text):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from B."""
    def number(match):
        name, _, form = match.group(1).partition(":")
        text = format(B[name], form)
        return f"{text[:-1]} %" if form.endswith("%") else text
    display(Markdown(re.sub(r"<<([^<>]+)>>", number, text)))


def table(rows):
    """A table from a list of dictionaries, or from a dictionary of columns."""
    frame = pd.DataFrame(rows).astype(str)
    lines = [list(frame.columns), ["---"] * frame.shape[1], *frame.to_numpy().tolist()]
    display(Markdown("\n".join("| " + " | ".join(line) + " |" for line in lines)))


# %% [markdown]
# ## Background
#
# One type of active site, at constant conditions, makes chains whose lengths follow Flory's most probable distribution,
# with a polydispersity (mass average over number average) of 2. Polyolefins from heterogeneous Ziegler-Natta catalysts
# have a much larger one, 4 to 20 according to the paper (p. 2257). One explanation is that the catalyst holds several
# site types, each with its own ratio of chain-stopping to propagation. If so, the measured curve is a sum of a few known
# shapes, and taking it apart should give "information about the number and activity of catalytic species" (p. 2257).
#
# Such a fit is an inverse problem. The shapes of neighbouring sites overlap strongly, so the question is not only whether
# an optimiser converges but what the data can tell. The paper tests its method "for a case in which all of our
# assumptions about the catalyst are valid" (p. 2259): a computed curve of six sites, without added noise. It reports no
# test with noise, no standard errors and no numerical threshold for the number of sites. This page works out those parts.

# %% [markdown]
# ## The published model
#
# **One site type (Eq. 1, p. 2257).** With $\tau_j$ the ratio of the rate of production of dead chains to the rate of
# propagation, the mass fraction of chains of length $r$ is
#
# $$w(r, j) = \tau_j^2\, r\, e^{-\tau_j r}.$$
#
# The figures plot $w[\log(r)]$. The conversion is not printed; per decade of $r$ it is
#
# $$w(\log r) = \ln(10)\, r\, w(r) = \ln(10)\,(\tau r)^2 e^{-\tau r},$$
#
# with its peak at $r = 2/\tau$ and a peak height of $4\ln(10)\,e^{-2}$ times the mass of the site.
#
# **All sites (Eqs. 2 to 4, p. 2258).** $\hat W = \sum_j m_j w_j$ with $\sum_j m_j = 1$, coded as
# $\hat W = w_n + \sum_{j<n} m_j (w_j - w_n)$. This holds for polymer made at one moment. For a sample collected over a whole run the
# paper names four conditions (p. 2258): a steady reactor with the same distribution everywhere, a constant ratio of transfer to
# propagation rates at every site type, constant shares of the site types in the polymer, and negligible mass- and heat-transfer effects.
#
# **Two optimisers (Eqs. 5 to 11, p. 2258).**
#
# - *Levenberg-Marquardt* (LM) minimises the sum of squares over all parameters. To keep them between 0 and 1 it works in
#   $T_j$ and $M_j$, with $\tau_j = 1/(1 + e^{-T_j})$ and $m_j = 1/(1 + e^{-M_j})$ for $j < n$. The last mass, one minus the
#   others, is not bounded.
# - *Golub and Pereyra's variable projection* (GP) uses that the masses enter linearly. For given $\tau$ they follow from
#   linear least squares, so only $r_2(\tau) = |W - A(\tau)\,\hat m(\tau)|^2$ is minimised.
#
# **Averages (Eqs. 12 to 14, p. 2258; written there for two sites).**
#
# $$\bar n_n = \frac{1}{\sum m_j \tau_j}, \qquad \bar n_w = 2 \sum \frac{m_j}{\tau_j}, \qquad
# \bar n_z = 3\,\frac{\sum m_j/\tau_j^2}{\sum m_j/\tau_j}.$$
#
# **Rules of thumb (p. 2259).** Start with two sites that have the three measured averages. After each fit add a site at
# $\tau_{n+1} = \sum_j \tau_j m_j$, give it the mean mass of its two neighbours and renormalise. Stop "when the sum of the
# squares of the residuals does not improve significantly by adding another site type and when the residuals are not
# correlated".
#
# | symbol | code | meaning |
# |---|---|---|
# | $r$ | `R` | chain length |
# | $\tau_j$, $m_j$ | `tau`, `m` | chain-stopping ratio and mass fraction of site type $j$ |
# | $w_j(\log r)$ | `site_curves` | curve of one site per decade of $r$ |
# | $\hat W$ | `distribution` | sum over the sites |
# | $T_j$, $M_j$ | `lm_problem` | unknowns of the LM form |
# | $r_2(\tau)$ | `gp_problem` | projected sum of squares |
# | SSR | `ssr` | unweighted sum of squared residuals, as in Tables 2 and 4 |

# %% [markdown]
# ### What the page derives
#
# These tools are not in the paper, and none is claimed as new: the start is algebra, the shared stationary points and the convex
# optimum are first-order conditions, the best test is the Neyman-Pearson lemma, and the last item is a series expansion.
#
# - **The two-site start in closed form.** With $s = 1/\tau$, $a = 1/\bar n_n$, $b = \bar n_w/2$ and $c = \bar n_z \bar n_w/6$,
#   the two values of $s$ solve $s^2 - p s + q = 0$ with $p = (c - b/a)/(b - 1/a)$ and $q = (p - b)/a$. The mass of the site with
#   the smaller $s$ is $(s_2 - b)/(s_2 - s_1)$.
# - **Why both methods share their stationary points.** At $m = \hat m(\tau)$ the derivative of the sum of squares $F(\tau, m)$ with respect
#   to $m$ is zero, so $dr_2/d\tau = \partial F/\partial\tau$. A stationary point of one is a stationary point of the other (for $A$ of
#   full rank and masses inside the range of Eq. 7). Two methods that agree have found a common stationary point, which need not be the lowest.
# - **The best possible test.** Let $W_5$ and $W_6$ be two known curves and let the errors be independent and Gaussian with a known
#   size $\sigma$, constant in $\log r$. By the Neyman-Pearson lemma no test with 5 % false alarms detects the
#   second curve more often than $\Phi(d' - 1.645)$, with $d' = |W_6 - W_5|/\sigma$. A detection rate of 95 % needs $d' = 3.29$.
# - **The convex optimum.** The sum of squares is convex in the mixture as a whole. Over all positive mixtures, with any number of
#   sites, the optimum has $D(\tau) = e \cdot b(\tau) - e \cdot \hat W \le 0$ for every $\tau$, where $e$ is the residual and $b(\tau)$ the
#   curve of one site. The sum of squares of a given fit lies at most $2\max D$ above that optimum. This says nothing about the
#   best fit with fewer sites, and it needs masses that are not negative.
# - **Two close sites.** For two equal sites with ratio $q \to 1$ the best single site leaves a sum of squares proportional to $(\ln q)^4$.

# %% [markdown]
# ## Parameters and assumptions
#
# The test catalyst is Table 1 (p. 2259), with the masses of sites 1 and 3 corrected in R1. The paper does not print the
# steps below. Each is a reading, scored against Table 2 and the residual figures in R2 and R3, or is CHOSEN by the page.
#
# | step | used here | basis |
# |---|---|---|
# | grid | $\log r = 1.5\,(0.05)\,5.0$, 71 points | the markers drawn in Figs. 3b, 4b and 5b |
# | ordinate, weights | $w(\log r)$, unit weights | the figures' axis; scored in R2 |
# | digits of the test data | five significant digits | scored in R3 |
# | Marquardt loop | damping 0.001 at first, ×0.1 after a success, ×10 after a failure | CHOSEN (Press's routine is cited, not printed) |
# | iteration count | trial steps until the SSR is within 1 % of its final value | CHOSEN; compare patterns, not counts |
# | random errors | independent, Gaussian, constant size in $\log r$ | CHOSEN; correlated errors are tried in R5 |
# | size of the errors | Table 4, six sites, 100 points, 11 parameters | taken from *another* sample, the polypropylene of R7; 100 is the number of markers in Figs. 8b and 9b |
# | false alarms, detection | 5 %, 95 % | CHOSEN |
# | seeds | `[7, k]`, k = 0 to 99 | CHOSEN |
# | equal sites in R6 | equal masses, constant ratio, centre $5\times10^{-4}$ | CHOSEN; other centres are tried |
# | range of $\tau$ for the certificate in R7 | $3.5\times10^{-5}$ to $0.085$ | CHOSEN |

# %% [markdown]
# ## The data
#
# Tables 1 to 6 and the averages and first guesses printed in the text and on Figs. 1 and 6 are stored as printed.
# The residuals of Figs. 3b, 4b, 5b (model distribution) and 8b, 9b (polypropylene) are DIGITISED from the page images. The
# measured curve itself is not printed as numbers, so R7 rebuilds it from a fitted column of Table 5 plus the digitised residuals. The
# check values come from a separate script with other algorithms. No other page's data are used.

# %%
def printed(name):
    """A printed table: the strings as printed."""
    return load_data(f"soares1995-{name}.csv", page=PAGE, dtype=str)


def numbers(column):
    """The numbers of a printed column, empty cells dropped."""
    return column.dropna().astype(float).to_numpy()


def unit(text):
    """One unit of the last printed digit of a number given as a string."""
    mantissa, _, exponent = text.partition("e")
    return 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2]))


T1, T24, T36, T5 = (printed(f"table{k}") for k in ("1", "s2-4", "s3-6", "5"))
PRINTED = printed("printed-values").set_index("name")["value"]
TAU, M_PRINTED = numbers(T1.tau), numbers(T1.m)
M_USED = np.array([0.05, 0.15, 0.30, 0.25, 0.15, 0.10])  # inferred on this page from the printed averages (R1)
TABLE2 = dict(zip(T24.sites.astype(int), T24.ssr_model.astype(float)))
TABLE4 = dict(zip(T24.sites.astype(int), T24.ssr_pp.astype(float)))
TAU5, MASS5, TAU6_PRINTED, MASS6 = (numbers(T5[c]) for c in ("tau_five", "m_five", "tau_six", "m_six"))
TAU6 = np.append(TAU6_PRINTED[:-1], 10.0 * TAU6_PRINTED[-1])  # 1.86e-2, the correction shown in R7
FIG = {k: load_data(f"soares1995-fig{k}.csv", page=PAGE).to_numpy() for k in ("3b", "4b", "5b", "8b", "9b")}
R_PP = 10.0 ** FIG["8b"][:, 0]  # the abscissae of the 100 markers, the same in Figs. 8b and 9b (DIGITISED)
MODEL_AVERAGES = tuple(float(PRINTED[k]) for k in ("model_nn", "model_nw", "model_nz"))
PP_AVERAGES = tuple(float(PRINTED[k]) for k in ("pp_nn", "pp_nw", "pp_nz"))
# Error level: Table 4, six sites; as many points as Figs. 8b and 9b have markers; 11 fitted parameters
SIGMA = float(np.sqrt(TABLE4[6] / (len(R_PP) - 11)))

print(cite_data(load_meta("soares1995-table1.csv", page=PAGE)))
table({"site": T1.site, "tau": T1.tau, "m as printed": T1.m, "m as computed with (R1)": [f"{v:.2f}" for v in M_USED]})

# %% [markdown]
# ## PyMRM implementation
#
# There is no differential equation here and nothing is discretised, so the list of structure codes is empty and no pymrm
# operator is used. The model is a sum of closed forms. Below are the site curves and averages, the two optimisers written
# out, a projected fit by MINPACK for the many repeated fits, the convex optimum, and one function per result. Each
# result function takes its assumptions as arguments, so that the break table can change one at a time.

# %%
LN10 = np.log(10.0)
LOGR = 1.5 + 0.05 * np.arange(71)  # the 71 abscissae drawn in Figs. 3b, 4b and 5b (p. 2259, p. 2260)
R = 10.0**LOGR
Z95 = norm.ppf(0.95)


def site_curves(tau, r=R):
    """Eq. 1 per decade of chain length, one column per site: ln(10) (tau r)^2 exp(-tau r)."""
    y = np.multiply.outer(r, np.asarray(tau, float))
    return LN10 * y * y * np.exp(-y)


def distribution(tau, m, r=R):
    """Eq. 2 in the ordinate w(log r) of the paper's figures."""
    return site_curves(tau, r) @ np.asarray(m, float)


def significant(w, digits=5):
    """Round every value to a number of significant digits (``None`` leaves it exact)."""
    return w if digits is None else np.array([float(f"{v:.{digits - 1}e}") for v in w])


def averages(tau, m):
    """Eqs. 12 to 14 for any number of sites: number, mass and z average chain length."""
    s1 = np.sum(m / tau)
    return 1.0 / np.sum(m * tau), 2.0 * s1, 3.0 * np.sum(m / tau**2) / s1


def two_site_start(nn, nw, nz, half=0.5):
    """Two sites with the averages (nn, nw, nz): Eqs. 12 to 14 solved in closed form."""
    a, b = 1.0 / nn, half * nw
    c = nz * b / 3.0
    p = (c - b / a) / (b - 1.0 / a)
    q = (p - b) / a
    root = np.sqrt(0.25 * p * p - q)
    s = np.array([0.5 * p - root, 0.5 * p + root])  # s = 1/tau
    m1 = (s[1] - b) / (s[1] - s[0])
    return 1.0 / s, np.array([m1, 1.0 - m1])


def add_site(tau, m):
    """Rule (iii), p. 2259: new tau = sum tau m, new mass = mean of the neighbours' masses, renormalised."""
    order = np.argsort(tau)
    tau, m = tau[order], m[order]
    new = tau @ m
    k = int(np.searchsorted(tau, new))
    mass = np.mean([m[i] for i in (k - 1, k) if 0 <= i < len(tau)])
    grown = np.insert(m, k, mass)
    return np.insert(tau, k, new), grown / grown.sum()


# %%
def lm_problem(w, n, r=R):
    """Levenberg-Marquardt form: unknowns T_1..T_n, M_1..M_(n-1) of Eqs. 6 and 7. Residual, Jacobian, decoder."""
    def decode(p):
        m = expit(p[n:])
        return expit(p[:n]), np.append(m, 1.0 - m.sum())

    def residual(p):
        tau, m = decode(p)
        return w - site_curves(tau, r) @ m

    def jacobian(p):
        tau, m = decode(p)
        a = site_curves(tau, r)
        d_tau = a * (2.0 - np.multiply.outer(r, tau)) * m * (1.0 - tau)
        d_m = (a[:, :-1] - a[:, [-1]]) * (m[:-1] * (1.0 - m[:-1]))
        return -np.hstack([d_tau, d_m])
    return residual, jacobian, decode


def gp_problem(w, n, r=R, weight=None, closed=True):
    """Golub-Pereyra form: unknowns T only, masses by linear least squares (Eqs. 8 to 11) at every step.

    ``weight`` multiplies every row (another ordinate); ``closed=False`` drops the condition sum m = 1."""
    s = np.ones(len(r)) if weight is None else weight
    k = n - 1 if closed else n
    last = {}

    def parts(p):
        """All pieces at p, kept for the Jacobian call that follows the residual call at the same point."""
        if last.get("p") != p.tobytes():
            last.update(p=p.tobytes(), value=evaluate(p))
        return last["value"]

    def evaluate(p):
        tau = expit(p)
        a = site_curves(tau, r) * s[:, None]
        y = w * s - a[:, -1] if closed else w * s
        q, u = np.linalg.qr(a[:, :-1] - a[:, [-1]] if closed else a)
        c = np.linalg.solve(u, q.T @ y)
        return tau, a, q, u, y - q @ (q.T @ y), np.append(c, 1.0 - c.sum()) if closed else c

    def jacobian(p):
        tau, a, q, u, e, m = parts(p)
        da = a * (2.0 - np.multiply.outer(r, tau)) * (1.0 - tau)
        j = -da * m
        slope = da.T @ e
        g = np.zeros((k, n))
        g[np.arange(k), np.arange(k)] = slope[:k]
        if closed:
            g[:, -1] = -slope[-1]
        return j - q @ (q.T @ j) - q @ np.linalg.solve(u.T, g)

    def decode(p):
        tau, _, _, _, _, m = parts(p)
        return tau, m
    return lambda p: parts(p)[4], jacobian, decode


def marquardt(residual, jacobian, p, itmax=5000, damping=1e-3):
    """Marquardt's loop as in Press et al.: damping x0.1 after a success, x10 after a failure.

    Returns the point and the sum of squares after every trial step."""
    e = residual(p)
    ssr, j, history = e @ e, jacobian(p), [e @ e]
    for _ in range(itmax):
        h = j.T @ j
        try:
            step = np.linalg.solve(h + damping * np.diag(np.diag(h)), -j.T @ e)
            e_new = residual(p + step)
            ok = np.isfinite(e_new).all() and e_new @ e_new < ssr
            j_new = jacobian(p + step) if ok else j
        except np.linalg.LinAlgError:
            ok = False
        if ok:
            p, e, j, ssr, damping = p + step, e_new, j_new, e_new @ e_new, 0.1 * damping
        else:
            damping *= 10.0
        history.append(ssr)
        if damping > 1e30:
            break
    return p, np.array(history)


def optimise(method, w, tau0, m0=None, r=R, **opt):
    """One fit by ``"LM"`` or ``"GP"``: SSR, tau, m (sorted) and the trial steps until SSR is within 1 %."""
    tau0 = np.asarray(tau0, float)
    if method == "LM":
        res, jac, decode = lm_problem(w, len(tau0), r)
        p0 = np.r_[logit(tau0), logit(np.asarray(m0)[:-1])]
    else:
        res, jac, decode = gp_problem(w, len(tau0), r)
        p0 = logit(tau0)
    p, history = marquardt(res, jac, p0, **opt)
    tau, m = decode(p)
    o = np.argsort(tau)
    return dict(ssr=history[-1], tau=tau[o], m=m[o], steps=int(np.argmax(history <= 1.01 * history[-1])))


def grow(method, w, start, n_max, r=R, **opt):
    """The paper's procedure: two sites from the averages, then one site more by rule (iii) after each fit."""
    (tau, m), fits = start, {}
    for n in range(2, n_max + 1):
        fits[n] = optimise(method, w, tau, m, r, **opt)
        tau, m = add_site(fits[n]["tau"], fits[n]["m"])
    return fits


# %%
def project(w, tau0, r=R, **form):
    """Projected fit by MINPACK (scipy least_squares) from one start: SSR, tau, m."""
    res, jac, decode = gp_problem(w, len(tau0), r, **form)
    try:
        s = least_squares(res, logit(np.asarray(tau0, float)), jac=jac, method="lm",
                          xtol=1e-14, ftol=1e-14, gtol=1e-15, max_nfev=2000)
    except (ValueError, np.linalg.LinAlgError):  # a start that runs into coinciding sites
        return np.inf, None, None
    tau, m = decode(s.x)
    o = np.argsort(tau)
    return 2.0 * s.cost, tau[o], m[o]


def best(w, starts, r=R, positive=True, **form):
    """The lowest of the projected fits from several starts, with positive masses unless told otherwise."""
    fits = [f for f in (project(w, s, r, **form) for s in starts)
            if f[1] is not None and np.isfinite(f[0]) and not (positive and (f[2] <= 0).any())]
    return min(fits, key=lambda f: f[0], default=(np.inf, None, None))


NEW_SITES = 10.0 ** np.linspace(-4.3, -1.6, 10)  # ten places for an added site (CHOSEN)


TEST_STARTS = dict(first=[two_site_start(*MODEL_AVERAGES)[0], [2e-4, 2e-3]], places=NEW_SITES)  # for the test case


def curve_averages(w, r):
    """Number, mass and z average chain length of a curve w(log r), by the trapezoidal rule in log r."""
    a = [np.trapezoid(w * r**k, np.log10(r)) for k in (-1.0, 0.0, 1.0, 2.0)]
    return a[1] / a[0], a[2] / a[1], a[3] / a[2]


def ladder(w, n_max, r=R, first=None, places=None, **form):
    """Best fits with 2 to n_max sites: each from the previous one plus a site at every place and at rule (iii).

    Parameters
    ----------
    w : array
        The curve w(log r), per decade of chain length and with unit area.
    n_max : int
        Largest number of sites.
    r : array
        Chain lengths of the points of ``w``.
    first : list of two values of tau, optional
        Starts of the two-site fit. Default: the pair with the averages of the curve, and pairs of ``places``.
    places : array, optional
        Values of tau tried for an added site. Default: ten from 1/max(r) to 4/min(r), below 0.5.

    Returns
    -------
    dict
        For each number of sites (sum of squares, tau, m). It is (inf, None, None) when no start reached a fit with
        positive masses for that number of sites or for a smaller one."""
    if places is None:
        places = np.geomspace(1.0 / r.max(), min(4.0 / r.min(), 0.5), 10)
    if first is None:
        with np.errstate(all="ignore"):  # noise can spoil the averages; that start is then passed over
            first = [two_site_start(*curve_averages(w, r))[0]]
        first += [places[[i, j]] for i in (0, 3, 6) for j in (3, 6, 9) if i < j]
    fits = {2: best(w, first, r, **form)}
    for n in range(3, n_max + 1):
        tau, m = fits[n - 1][1:]
        starts = [] if tau is None else [np.append(tau, t) for t in places] + [add_site(tau, m)[0]]
        fits[n] = best(w, starts, r, **form)
    return fits


def one_site_fewer(tau, m, r=R):
    """Best fit of the exact curve with one site fewer: starts from every merged pair and every deleted site."""
    pairs = [np.r_[tau[:j], (m[j] + m[j + 1]) / (m[j] / tau[j] + m[j + 1] / tau[j + 1]), tau[j + 2:]]
             for j in range(len(tau) - 1)]
    deleted = [np.delete(tau, j) for j in range(len(tau))] if len(tau) > 2 else []
    return best(distribution(tau, m, r), pairs + deleted, r)


# %%
def certificate(w, tau, m, r, lo, hi):
    """Largest D(tau) = e.b(tau) - e.What on [lo, hi]: a scan of 4001 points, each peak refined by a bounded search."""
    e = w - distribution(tau, m, r)
    level = e @ (w - e)
    g = np.linspace(np.log(lo), np.log(hi), 4001)
    d = e @ site_curves(np.exp(g), r) - level
    top = d.max()
    for i in np.flatnonzero((d[1:-1] >= d[:-2]) & (d[1:-1] >= d[2:])) + 1:
        s = minimize_scalar(lambda u: level - e @ site_curves([np.exp(u)], r)[:, 0],
                            bounds=(g[i - 1], g[i + 1]), method="bounded", options=dict(xatol=1e-10))
        top = max(top, -s.fun)
    return float(top)


def convex_optimum(w, r, lo=3.5e-5, hi=0.085, size=400):
    """Least SSR over all positive mixtures: non-negative least squares on a tau grid, neighbours merged, polished."""
    g = np.linspace(np.log(lo), np.log(hi), size)
    stack = np.vstack([site_curves(np.exp(g), r), 1e3 * np.ones(size)])
    m = nnls(stack, np.append(w, 1e3), maxiter=20000)[0]
    used = np.flatnonzero(m > 1e-10)
    groups = np.split(used, np.flatnonzero(np.diff(used) > 1) + 1)
    ssr, tau, mass = project(w, [np.exp(m[c] @ g[c] / m[c].sum()) for c in groups], r)
    return ssr, tau, mass, certificate(w, tau, mass, r, lo, hi)


def power(distance, sigma):
    """Detection rate of the best test at 5 % false alarms between two known curves ``distance`` apart."""
    return float(norm.cdf(distance / sigma - Z95))


def standard_errors(tau, m, r=R):
    """Linearised standard errors per unit sigma: of ln tau_j (all sites) and of m_1..m_(n-1)."""
    a = site_curves(tau, r)
    j = np.hstack([a * (2.0 - np.multiply.outer(r, tau)) * m, a[:, :-1] - a[:, [-1]]])
    inverse = np.linalg.solve(np.linalg.qr(j)[1], np.eye(2 * len(tau) - 1))
    se = np.sqrt(np.sum(inverse**2, axis=1))
    return se[: len(tau)], se[len(tau):]

# %%
def pair_limit():
    """SSR/ln(q)^4 of a pair of equal sites for q -> 1: (ln q)^2/8 times the part of the second derivative of the
    site curve in ln(tau) that is orthogonal to the first, squared and summed at 0.05 per point (an integral in log r).

    With f1 = y^2 (2 - y) e^-y and f2 = y^2 (4 - 5y + y^2) e^-y, the integrals over dy/y are gamma functions."""
    f1, f2 = np.polynomial.Polynomial([0, 0, 2, -1]), np.polynomial.Polynomial([0, 0, 4, -5, 1])

    def inner(a, b):
        c = (a * b).coef
        k = np.arange(1, len(c))
        return float(np.sum(c[1:] * gamma(k) / 2.0**k))  # integral of y^(k-1) exp(-2y)
    return LN10 / 0.05 / 64.0 * (inner(f2, f2) - inner(f1, f2) ** 2 / inner(f1, f1))


# %%
W_TEST = distribution(TAU, M_USED)  # the test distribution, exact

def pp_curve(figure="8b", sign=1.0):
    """The measured distribution rebuilt: a fitted column of Table 5 plus the digitised residuals."""
    fit = (TAU5, MASS5) if figure == "8b" else (TAU6, MASS6)
    return distribution(*fit, R_PP) + sign * 1e-3 * FIG[figure][:, 1]


def distance2(tau_six):
    """Sum of squares between the two fitted curves of Table 5 on the 100 marker positions."""
    return float(np.sum((distribution(TAU5, MASS5, R_PP) - distribution(tau_six, MASS6, R_PP)) ** 2))


def least_nw(width=1.0):
    """Least mass average over the values that round to Table 1 (tau taken high, mass moved to the large tau)."""
    tau_high = TAU + width * np.array([0.5 * unit(t) for t in T1.tau])
    shift = width * 0.005 * np.array([-1, -1, -1, 1, 1, 1])
    return averages(tau_high, M_PRINTED + shift)[1]


def spacing(n, sigma=SIGMA, centre=5e-4, r=R, m=None):
    """The ratio q of neighbouring tau at which n sites are told from the best n - 1 sites in 95 % of cases."""
    k, mass = np.arange(n) - 0.5 * (n - 1), np.full(n, 1.0 / n) if m is None else m
    found = find_roots(lambda q: np.sqrt(one_site_fewer(centre * q**k, mass, r)[0]) / sigma - 2.0 * Z95,
                       1.01, 3.0, n_scan=8, log=True, xtol=1e-11)
    if len(found["roots"]) != 1 or found["failed"]:
        raise RuntimeError(f"spacing for {n} sites: {found['message']}")
    return found["roots"][0]

# %%
def check_table():
    """Every quantity of data/check_values.csv, from the page's functions."""
    out = {}
    for label, m in (("fig1", M_USED), ("table1", M_PRINTED)):
        out.update(zip((f"nn_{label}", f"nw_{label}", f"nz_{label}"), averages(TAU, m)))
    for label, a in (("model", MODEL_AVERAGES), ("pp", PP_AVERAGES)):
        t, m = two_site_start(*a)
        out.update({f"start_{label}_tau1": t[0], f"start_{label}_tau2": t[1], f"start_{label}_m1": m[0]})
    exact = ladder(W_TEST, 5, **TEST_STARTS)
    exact[1] = project(W_TEST, [3.4e-4])
    out.update({f"ssr{n}": f[0] for n, f in exact.items()})
    for n in (2, 3, 4, 5):
        for j in range(n):
            out[f"fit{n}_tau{j + 1}"], out[f"fit{n}_m{j + 1}"] = exact[n][1][j], exact[n][2][j]
    half_grid = R[::2]
    for label, w, r in (("_5digits", significant(W_TEST), R), ("_table1_masses", distribution(TAU, M_PRINTED), R),
                        ("_36points", distribution(TAU, M_USED, half_grid), half_grid)):
        out.update({f"ssr{n}{label}": f[0] for n, f in ladder(w, 5, r, **TEST_STARTS).items()})
    out.update({f"ssr6_{k}digits": project(significant(W_TEST, k), TAU)[0] for k in (4, 5, 6)})
    wrong = project(W_TEST, [1.7e-4, 1.08e-3, 0.05])
    out.update(ssr3_wrong_minimum=wrong[0], tau3_wrong_minimum=wrong[1][2], wrong_over_min=wrong[0] / exact[3][0])
    for n in (4, 5):
        d = W_TEST - distribution(*exact[n][1:])
        out[f"max_abs_residual_{n}sites"] = np.abs(d).max()
        out[f"dprime_{n}_6"] = np.linalg.norm(d) / SIGMA
        out[f"sigma95_{n}_6"] = np.linalg.norm(d) / (2.0 * Z95)
    out["power_5_6"] = power(np.sqrt(exact[5][0]), SIGMA)
    se_tau, se_m = standard_errors(TAU, M_USED)
    out.update(nw_min_rounding_box_table1=least_nw(), sigma_pp=SIGMA, sigma_over_peak=SIGMA / W_TEST.max(),
               se_m1_over_m1_at_sigma=se_m[0] * SIGMA / M_USED[0], se_lntau2_at_sigma=se_tau[1] * SIGMA,
               sigma_where_se_m1_is_m1=M_USED[0] / se_m[0])
    out.update(table5_nn_five=averages(TAU5, MASS5)[0], table5_nn_six=averages(TAU6, MASS6)[0],
               table5_nn_six_as_printed=averages(TAU6_PRINTED, MASS6)[0], dist2_five_six=distance2(TAU6),
               dist2_five_six_as_printed=distance2(TAU6_PRINTED),
               dist2_bound_table4=(np.sqrt(TABLE4[5]) + np.sqrt(TABLE4[6])) ** 2)
    pp = ladder(pp_curve(), 6, R_PP, **TEST_STARTS)
    out.update({f"digitised_pp_ssr{n}": f[0] for n, f in pp.items()})
    out.update(digitised_pp_tau6=pp[6][1][5], digitised_pp_m1=pp[6][2][0])
    pair = np.array([-0.5, 0.5])
    out["pair_ssr_q2"] = one_site_fewer(5e-4 * 2.0**pair, np.array([0.5, 0.5]))[0]
    out["pair_q95_at_sigma"] = spacing(2)
    out.update({f"chain_q95_n{n}": spacing(n) for n in (3, 4, 5, 6)})
    out["pair_limit_ssr_over_ln4q"] = pair_limit()
    return out


# %%
def study_case(masses=M_USED, start_averages=MODEL_AVERAGES, box=1.0, half=0.5):
    """R1: averages, rounding box of Table 1, first guesses."""
    avg = np.array(averages(TAU, masses))
    tau0, m0 = two_site_start(*start_averages, half=half)
    guess = np.array([tau0[0], tau0[1], m0[0]])
    text = [PRINTED[k] for k in ("start_tau1", "start_tau2", "start_m1")]
    peak = 4.0 * LN10 * np.exp(-2.0) * masses  # height of each site curve in w(log r)
    return dict(c1_peak1=peak[0], c1_peak3=peak[2], c1_nn=avg[0], c1_nw=avg[1], c1_nz=avg[2],
                c1_rounding=int(np.sum(np.abs(avg - MODEL_AVERAGES) <= 0.5)),
                c2_nw_min=least_nw(box), c4_tau1=guess[0], c4_tau2=guess[1], c4_m1=guess[2],
                c4_rounding=int(sum(abs(g - float(t)) <= 0.5 * unit(t) for g, t in zip(guess, text))),
                v_start_closure=float(np.max(np.abs(np.array(averages(tau0, m0)) / start_averages - 1.0))))


def mass_sets(relative=(0.0, 1e-3, 1e-2)):
    """Count the positive two-decimal mass sets (sum 1, tau of Table 1) whose averages match the printed ones.

    Within half a unit, or within the given relative windows when those are wider. Exact enumeration."""
    target, inverse = np.array(MODEL_AVERAGES), 1.0 / TAU
    limits = [np.maximum(0.5, t * target) for t in relative]
    widest, counts, sets = np.max(limits, axis=0), np.zeros(len(relative), int), []
    for m1 in range(1, 96):
        for m2 in range(1, 97 - m1):
            rest = 100 - m1 - m2
            head = m1 * inverse[0] + m2 * inverse[1]
            if (2 * (head + rest * inverse[2]) / 100 < target[1] - widest[1]
                    or 2 * (head + rest * inverse[5]) / 100 > target[1] + widest[1]):
                continue  # no split of the rest reaches the printed mass average
            m3, m4, m5 = np.meshgrid(*[np.arange(1, rest - 2)] * 3, indexing="ij")
            m6 = rest - m3 - m4 - m5
            ok = m6 >= 1
            m = np.stack([np.full(ok.sum(), m1), np.full(ok.sum(), m2), m3[ok], m4[ok], m5[ok], m6[ok]]) / 100.0
            s1 = inverse @ m
            gap = np.abs(np.stack([1.0 / (TAU @ m), 2.0 * s1, 3.0 * (inverse**2 @ m) / s1]) - target[:, None])
            for k, limit in enumerate(limits):
                hit = np.all(gap <= limit[:, None], axis=0)
                counts[k] += hit.sum()
                if k == 0:
                    sets += m[:, hit].T.tolist()
    return counts, sets


def units_off(ssr):
    """|SSR - Table 2| in units of the last printed digit, for the site numbers given."""
    text = dict(zip(T24.sites.astype(int), T24.ssr_model))
    return {n: abs(s - TABLE2[n]) / unit(text[n]) for n, s in ssr.items()}


def study_table2(w=None, cap=5000, itmax=5000, gp_itmax=None):
    """R2: both optimisers along the printed rules, on five-digit data; ``cap`` stops the six-site LM fit early."""
    w = significant(W_TEST) if w is None else w
    start = two_site_start(*MODEL_AVERAGES)
    lm, gp = (grow(k, w, start, 5, itmax=n) for k, n in (("LM", itmax), ("GP", gp_itmax or itmax)))
    lm[6] = optimise("LM", w, *add_site(lm[5]["tau"], lm[5]["m"]), itmax=cap)
    gp[6] = optimise("GP", w, *add_site(gp[5]["tau"], gp[5]["m"]))
    low = ladder(w, 5, **TEST_STARTS)
    out = {f"c5_ssr{n}": gp[n]["ssr"] for n in range(2, 6)}
    out["c5_max_units"] = max(max(units_off({n: f[n]["ssr"] for n in range(2, 6)}).values()) for f in (lm, gp))
    out["c6_gap_2to5"] = max(abs(lm[n]["ssr"] / gp[n]["ssr"] - 1.0) for n in range(2, 6))
    out["c6_gap_6"] = abs(lm[6]["ssr"] / gp[6]["ssr"] - 1.0)
    out["c6_over_min"] = max(f[n]["ssr"] / low[n][0] for f in (lm, gp) for n in range(2, 6))
    return out, lm, gp


def readings():
    """R2: the largest |SSR/Table 2 - 1| over 2 to 5 sites for each reading of what the paper does not print."""
    def score(w, r=R, scale=1.0, **form):
        return max(abs(scale * f[0] / TABLE2[n] - 1.0) for n, f in ladder(w, 5, r, **TEST_STARTS, **form).items())

    def grid(lo, hi, step):
        r = 10.0 ** (lo + step * np.arange(int(round((hi - lo) / step)) + 1))
        return distribution(TAU, M_USED, r), r
    return {
        "used: w(log r), 1.5(0.05)5.0, sum m = 1, five-digit data": score(significant(W_TEST)),
        "the same, exact data": score(W_TEST),
        "log r from 1.0": score(*grid(1.0, 5.0, 0.05)),
        "log r to 5.25": score(*grid(1.5, 5.25, 0.05)),
        "masses as printed in Table 1": score(distribution(TAU, M_PRINTED)),
        "sum m not imposed (a test of Eq. 3)": score(W_TEST, closed=False),
        "step 0.1 in log r": score(*grid(1.5, 5.0, 0.1)),
        "step 0.025 in log r": score(*grid(1.5, 5.0, 0.025)),
        "ordinate w(ln r)": score(W_TEST, scale=LN10**-2),
        "ordinate w(r) of Eq. 1": score(W_TEST, weight=1.0 / (LN10 * R)),
    }


def study_floor(digits=5, coarse=4, seven_digits=None):
    """R3: least sums of squares with six and seven sites for data of limited precision."""
    six = project(significant(W_TEST, digits), TAU)[0]
    seven = best(significant(W_TEST, seven_digits or digits),
                 [np.append(TAU, t) for t in np.geomspace(1.2e-4, 2.2e-3, 12)], positive=False)[0]
    five = ladder(significant(W_TEST, coarse), 5, **TEST_STARTS)[5][0]
    return dict(c7_ssr6=six, c7_ratio=six / TABLE2[6], c7_seven_over_six=seven / six,
                c7_coarse_margin=five / project(significant(W_TEST, coarse), TAU)[0])


def study_residuals(masses=M_USED, digits=5):
    """R2, R3: drawn residuals (DIGITISED) against recomputed ones, in the units of each axis."""
    w = significant(distribution(TAU, masses), digits)
    fits = ladder(w, 5, **TEST_STARTS)
    fits[6] = project(w, TAU)
    e = {k: (w - distribution(*fits[n][1:])) / u for k, n, u in (("3b", 4, 1e-3), ("4b", 5, 1e-3), ("5b", 6, 1e-6))}
    rms = {k: float(np.sqrt(np.mean((FIG[k][:, 1] - e[k]) ** 2))) for k in e}
    return dict(c8_rms_3b=rms["3b"], c8_rms_4b=rms["4b"],
                c8_corr_5b=float(np.corrcoef(FIG["5b"][:, 1], e["5b"])[0, 1])), e


# %%
def study_printed_iterations(sites=("2", "3", "4", "5", "6")):
    """R4: rows of Tables 3 and 6 in which Golub-Pereyra needs more iterations, and in which it needs less time."""
    rows = T36[T36.sites.isin(sites)].astype(int)
    more = [int(np.sum(rows[f"{k}_gp_iter"] > rows[f"{k}_lm_iter"])) for k in ("model", "pp")]
    less = [int(np.sum(rows[f"{k}_gp_s"] < rows[f"{k}_lm_s"])) for k in ("model", "pp")]
    return dict(c9_more=sum(more), c9_time=sum(less), c9_total=2 * len(rows))


def study_iterations(start=None, lm_damping=1e-3):
    """R4: trial steps of the two loops along the printed rules (five-digit and exact data)."""
    low, six, steps = [], [], {}
    for label, w in (("five digits", significant(W_TEST)), ("exact", W_TEST)):
        first = two_site_start(*MODEL_AVERAGES)
        lm = grow("LM", w, first, 6, damping=lm_damping)
        gp = grow("GP", w, first, 6)
        if start is not None:
            lm[6], gp[6] = (optimise(k, w, start, M_USED) for k in ("LM", "GP"))
        steps[label] = {n: (lm[n]["steps"], gp[n]["steps"]) for n in lm}
        low += [lm[n]["steps"] / gp[n]["steps"] for n in range(2, 6)]
        six.append(lm[6]["steps"] / gp[6]["steps"])
    return dict(c10_low=max(low), c10_six=min(six)), steps


def study_start(third=0.05, itmax=5000):
    """R4: both methods from tau = (1.7e-4, 1.08e-3, third); LM masses from the linear step, negative ones to 0.001."""
    tau0 = np.array([1.7e-4, 1.08e-3, third])
    m0 = np.clip(gp_problem(W_TEST, 3)[2](logit(tau0))[1], 1e-3, None)
    m0 /= m0.sum()
    least = ladder(W_TEST, 3, **TEST_STARTS)[3][0]
    lm, gp = (optimise(k, W_TEST, tau0, m0, itmax=itmax) for k in ("LM", "GP"))
    minpack = []
    for (res, jac, _), p0 in ((lm_problem(W_TEST, 3), np.r_[logit(tau0), logit(m0[:-1])]),
                              (gp_problem(W_TEST, 3), logit(tau0))):
        minpack.append(2.0 * least_squares(res, p0, jac=jac, method="lm", max_nfev=5000).cost)
    return dict(lm=lm["ssr"] / least, gp=gp["ssr"] / least, gap=abs(lm["ssr"] / gp["ssr"] - 1.0),
                tau3=gp["tau"][2], minpack=max(abs(lm["ssr"] / minpack[0] - 1.0), abs(gp["ssr"] / minpack[1] - 1.0)))


# %%
_exact = ladder(W_TEST, 5, **TEST_STARTS)
CLOSEST = {n: W_TEST - distribution(*_exact[n][1:]) for n in (4, 5)}  # what the best n-site curve misses


def correlated_distance(d, sigma, rho, step=0.05, spacing_pp=None):
    """d' for errors with lag-1 correlation rho between neighbouring g.p.c. points, decaying exponentially in log r."""
    spacing_pp = spacing_pp or float(np.mean(np.diff(FIG["8b"][:, 0])))
    a = rho ** (step / spacing_pp) if rho > 0 else 0.0
    return float(np.sqrt(d @ solve_toeplitz(a ** np.arange(len(d)), d))) / sigma


def study_noise_bound(sigma=SIGMA, lag=1, rho_combo=0.9, halved=True):
    """R5: d' and detection rate of the best test, five and four sites against six; the error levels tried."""
    d5, d4 = (float(np.linalg.norm(CLOSEST[n])) for n in (5, 4))
    scale = sigma / SIGMA
    e9 = 1e-3 * FIG["9b"][:, 1]
    cuts = [np.sqrt(np.mean(e9[k:] ** 2)) for k in range(51)]  # every cut that keeps half of the markers or more
    scatter = np.sqrt(np.mean(np.diff(e9) ** 2) / (2.0 if halved else 1.0))  # point-to-point scatter of Fig. 9b
    others = {"71 points": np.sqrt(TABLE4[6] / (71 - 11)), "smallest after leaving out the tail": min(cuts),
              "point scatter": scatter}
    powers = {k: power(d5, scale * s) for k, s in others.items()}
    rho = np.linspace(0.0, 0.9, 91)
    d_rho = np.array([correlated_distance(CLOSEST[5], sigma, x) for x in rho])
    se_tau, se_m = standard_errors(TAU, M_USED)
    tail = {k: float(FIG[k][lag:, 1] @ FIG[k][:-lag, 1] / (FIG[k][:, 1] @ FIG[k][:, 1])) for k in ("8b", "9b")}
    return dict(c13_dprime=d5 / sigma, c13_power=power(d5, sigma), c13_power_71=powers["71 points"],
                c13_power_tail=powers["smallest after leaving out the tail"], c13_scatter=scatter,
                c13_power_scatter=powers["point scatter"], c13_levels_low=min(powers.values()),
                c13_levels_high=max(powers.values()),
                c13_power_tail_corr=float(norm.cdf(correlated_distance(CLOSEST[5], scale * min(cuts), rho_combo) - Z95)),
                c13_power_corr=float(norm.cdf(d_rho - Z95).max()),
                c13_power_97=float(norm.cdf(correlated_distance(CLOSEST[5], sigma, 0.97) - Z95)),
                c13_power_max=max([power(d5, sigma), *powers.values(), *norm.cdf(d_rho - Z95)]),
                c14_dprime=d4 / sigma, c14_power=power(d4, sigma), c15_mass1=se_m[0] * sigma / M_USED[0],
                c15_tau2=se_tau[1] * sigma, c13_lag1_8b=tail["8b"], c13_lag1_9b=tail["9b"],
                c13_sigma_share=sigma / W_TEST.max())


def study_points(counts=(100, 230, 701), sigma=SIGMA):
    """R5: d' and detection rate with other numbers of independent points on log r = 1.5 to 5, at the same error per point.

    Each count is refitted on its own grid; the square-root law scales d' of the 71-point grid by sqrt(count/71)."""
    d71 = float(np.linalg.norm(CLOSEST[5]))
    out = {}
    for label, n in zip((100, 230, 701), counts):
        r = 10.0 ** np.linspace(1.5, 5.0, n)
        w = distribution(TAU, M_USED, r)
        d = np.sqrt(best(w, [_exact[5][1]], r)[0])
        out[f"c13_power_n{label}"] = power(d, sigma)
        out[f"c13_sqrt_n{label}"] = power(d71 * np.sqrt(n / len(R)), sigma)
    return out


def study_f_table4(step=(5, 6), counts=(len(R), len(R_PP)), level=0.05):
    """R5: the F test of the simulation applied to the step of Table 4 (polypropylene) from step[0] to step[1] sites."""
    old, new = (TABLE4[n] for n in step)
    out = {}
    for label, n in zip((71, 100), counts):
        free = n - (2 * step[1] - 1)
        out[f"v_ft_f{label}"] = 0.5 * (old - new) / (new / free)
        out[f"v_ft_fc{label}"] = float(f_distribution.ppf(1.0 - level, 2, free))
    out["v_ft_margin"] = min(out[f"v_ft_f{n}"] / out[f"v_ft_fc{n}"] for n in (71, 100))
    return out


def study_table3(sites="3"):
    """R4: iterations of the two methods in one row of Table 3."""
    row = T36[T36.sites.astype(str) == sites].astype(int).iloc[0]
    return dict(c9_lm3=int(row.model_lm_iter), c9_gp3=int(row.model_gp_iter),
                c9_lm_over_gp3=row.model_lm_iter / row.model_gp_iter)


def study_flips(d5=None):
    """R5: the error levels (share of the peak) at which the best test reaches 95 %, 50 % and 25 %."""
    d5 = float(np.linalg.norm(CLOSEST[5])) if d5 is None else d5
    return {f"c13_share_{p}": d5 / (Z95 + norm.ppf(p / 100)) / W_TEST.max() for p in (95, 50, 25)}


# %%
SIMULATED = {}


def simulate(sigma, truth, seeds):
    """SSR of the best 3, 4, 5 and 6 sites for each noisy copy of the six-site curve or of its best five-site curve."""
    key = (sigma, truth, seeds)
    if key in SIMULATED:
        return SIMULATED[key]
    curve = W_TEST if truth == 6 else W_TEST - CLOSEST[5]
    table = np.empty((seeds, 4))
    for k in range(seeds):
        w = curve + sigma * np.random.default_rng([7, k]).standard_normal(len(R))
        s3, s4 = (best(w, [_exact[n][1]]) for n in (3, 4))
        s5 = best(w, [_exact[5][1]] + [np.append(s4[1], t) for t in NEW_SITES])
        s6 = best(w, [TAU] + ([np.append(s5[1], t) for t in NEW_SITES] if s5[1] is not None else []))
        table[k] = np.minimum.accumulate([s3[0], s4[0], s5[0], s6[0]])  # n + 1 sites contain n sites
    SIMULATED[key] = table
    return table


def stops_at(table, rule, level):
    """Number of sites at which adding a site 'does not improve significantly', starting from three sites.

    ``"F"``: F test at false-alarm level ``level``; ``"ratio"``: SSR must fall to ``level`` times its value or less."""
    stop = np.full(len(table), 6)
    for n in (5, 4, 3):  # the last site number whose successor is refused, lowest wins
        old, new, free = table[:, n - 3], table[:, n - 2], len(R) - 2 * n - 1
        if rule == "F":
            accepted = 0.5 * (old - new) / (new / free) > f_distribution.ppf(1.0 - level, 2, free)
        else:
            accepted = new / old < level * (1.0 + 1e-9)
        stop[~accepted] = n
    return stop


LOOSE, STRICT = TABLE4[6] / TABLE4[5], TABLE4[5] / TABLE4[4]  # the paper's refused step 5 to 6 and accepted step 4 to 5


def study_simulation(sigma=SIGMA, seeds=100, level=0.05, loose=LOOSE, strict=STRICT):
    """R5: how often each reading of the rule stops at each number of sites."""
    six, five = simulate(sigma, 6, seeds), simulate(sigma, 5, seeds)
    f6, f5 = stops_at(six, "F", level), stops_at(five, "F", level)
    l6, s6 = stops_at(six, "ratio", loose), stops_at(six, "ratio", strict)
    l5 = stops_at(five, "ratio", loose)
    return dict(c16_f_six=int(np.sum(f6 == 6)), c16_f_five=int(np.sum(f5 == 6)),
                c16_ratio=int(np.sum(l6 == 6) + np.sum(l5 == 6)), c16_f_stop5=int(np.sum(f6 == 5)),
                c16_ratio_stop5=int(np.sum(l6 == 5)), c16_strict_stop4=int(np.sum(s6 == 4)))


# %%
PAPER_RATIO = (TAU[-1] / TAU[0]) ** 0.2  # mean ratio of neighbouring tau in Table 1


def study_spacing(sigma=SIGMA, sigma_six=None):
    """R6: the ratio needed between neighbours for chains of two to six equal sites."""
    q = {n: spacing(n, sigma) for n in (2, 3, 4, 5)}
    q[6] = spacing(6, sigma_six or sigma)
    out = {f"c17_q{n}": v for n, v in q.items()}
    out.update(c17_verdict=q[6], c17_over_paper=q[6] - PAPER_RATIO, c17_least_step=float(np.min(np.diff(list(q.values())))))
    return out


def study_spacing_choices(sigma=SIGMA):
    """R6: six sites with another centre, a wider window, the paper's masses."""
    wide = 10.0 ** np.arange(0.5, 6.51, 0.05)
    q = [spacing(6, sigma, centre=2.5e-4), spacing(6, sigma, centre=1e-3), spacing(6, sigma, r=wide)]
    return dict(c17_low=min(q), c17_high=max(q), c17_paper_masses=spacing(6, sigma, m=M_USED))


def study_spacing_flip(ratio=PAPER_RATIO):
    """R6: the error level (share of the peak) below which six equal sites at this ratio are told from five."""
    tau = 5e-4 * ratio ** (np.arange(6) - 2.5)
    return dict(c17_flip_share=np.sqrt(one_site_fewer(tau, np.full(6, 1 / 6))[0]) / (2.0 * Z95) / W_TEST.max())


def study_pair(q=1.01, every=1):
    """R6: SSR/ln(q)^4 of two equal sites against the closed limit."""
    fit = one_site_fewer(5e-4 * q ** np.array([-0.5, 0.5]), np.array([0.5, 0.5]), R[::every])[0]
    return dict(c18_pair=fit / np.log(q) ** 4, c18_gap=abs(fit / np.log(q) ** 4 / pair_limit() - 1.0))


# %%
BOUND = (np.sqrt(TABLE4[5] + 0.5 * unit(T24.ssr_pp[3])) + np.sqrt(TABLE4[6] + 0.5 * unit(T24.ssr_pp[4]))) ** 2


def study_table5(as_printed=TAU6_PRINTED, corrected=TAU6):
    """R7: the two fitted curves of Table 5 against the largest distance that Table 4 allows."""
    def misfit(z):  # z in [-1, 1]: every entry of Table 5 inside its rounding, tau(6) near 1.86e-3
        half = [0.5 * np.array([unit(t) for t in T5[c].dropna()]) for c in ("tau_five", "m_five", "tau_six", "m_six")]
        v = [a + h * s for a, h, s in zip((TAU5, MASS5, as_printed, MASS6), half, np.split(z, [5, 10, 16]))]
        return 1e2 * (distribution(v[0], v[1], R_PP) - distribution(v[2], v[3], R_PP))
    box = min(2e-4 * least_squares(misfit, z0, bounds=(-1, 1)).cost
              for z0 in (np.zeros(22), np.full(22, 0.5), np.full(22, -0.5)))
    return dict(c19_printed=distance2(as_printed), c19_corrected=distance2(corrected), c19_box_over=box / BOUND,
                c19_nn_printed=averages(as_printed, MASS6)[0], c19_nn_corrected=averages(corrected, MASS6)[0],
                c19_printed_over=distance2(as_printed) / BOUND, c19_corrected_over=distance2(corrected) / BOUND)


def three_sites(tau, lo, hi):
    """An exact curve of three sites with masses 0.3, 0.4 and 0.3 on 130 points, for the check of ``ladder``."""
    r = 10.0 ** np.linspace(lo, hi, 130)
    return distribution(tau, np.array([0.3, 0.4, 0.3]), r), r


FAR = {"long": (np.array([3e-6, 1.5e-5, 8e-5]), 3.0, 7.3), "short": (np.array([5e-3, 2e-2, 6e-2]), 0.5, 4.0)}  # CHOSEN


def study_far(**starts):
    """Validation: ``ladder`` on two three-site curves with chains far longer and far shorter than the test case."""
    three, two = {}, {}
    for name, (tau, lo, hi) in FAR.items():
        w, r = three_sites(tau, lo, hi)
        fits = ladder(w, 3, r, **starts)
        three[name] = fits[3][0]
        two[name] = fits[2][0] / one_site_fewer(tau, np.array([0.3, 0.4, 0.3]), r)[0] - 1.0
    return dict(c22_three=max(three.values()), c22_two=max(abs(v) for v in two.values())), three


def study_no_fit(width=0.1):
    """Validation: numbers of sites, of two to four, without a positive fit for a Gaussian peak in log r."""
    w = norm.pdf(LOGR, 3.5, width)
    return dict(c22_no_fit=sum(np.isinf(f[0]) for f in ladder(w, 4).values()))


def last_site(fits, n):
    """R7: what the n-th site brings: relative gain in SSR, and the relative gap of the closest pair of tau."""
    tau = fits[n]["tau"]
    return dict(c20_seven_gain=abs(fits[n]["ssr"] / fits[n - 1]["ssr"] - 1.0),
                c20_seven_split=float(np.min(tau[1:] / tau[:-1]) - 1.0))


def study_pp(sign=1.0, n_convex=None, source="8b", n_max=7):
    """R7: Table 4 rebuilt by LM along the printed rules; the averages of Fig. 6; the convex optimum of both figures."""
    w = pp_curve(source, sign)
    lm = grow("LM", w, two_site_start(*PP_AVERAGES), n_max, R_PP, itmax=3000)
    x = np.log10(R_PP)
    area = lambda k: np.trapezoid(w * R_PP**k, x)
    window = np.array([area(0) / area(-1), area(1) / area(0), area(2) / area(1)])
    out = {f"c20_dev{n}": lm[n]["ssr"] / TABLE4[n] - 1.0 for n in lm}
    out["c20_max"] = max(abs(out[f"c20_dev{n}"]) for n in lm)
    out["v_pp_averages"] = float(np.max(np.abs(window / PP_AVERAGES - 1.0)))
    if n_max == 7:
        out.update(last_site(lm, 7))
    for figure in ("8b", "9b"):
        w = pp_curve(figure, sign)
        ssr, tau, m, cert = convex_optimum(w, R_PP)
        if n_convex:  # the best fit with a given number of sites put in place of the optimum
            ssr, tau, m = best(w, [TAU5], R_PP)
            cert = certificate(w, tau, m, R_PP, 3.5e-5, 0.085)
        out.update({f"c21_sites_{figure}": len(tau), f"c21_cert_{figure}": cert, f"c21_ssr_{figure}": ssr,
                    f"c21_tau6_{figure}": tau[-1]})
    out["c21_same_curve"] = float(np.max(np.abs(pp_curve("8b", sign) - pp_curve("9b", sign))))
    return out, lm


def study_pp_free(n=7, base=6):
    """R7: n sites by Golub-Pereyra without a sign condition on the masses, against its fit with ``base`` sites."""
    gp = grow("GP", pp_curve(), two_site_start(*PP_AVERAGES), 7, R_PP, itmax=3000)
    return dict(c20_free_mass=float(gp[n]["m"].min()), c20_free_ssr=gp[n]["ssr"] / gp[base]["ssr"])


def study_pp_distance(sigma=SIGMA):
    """R7: d' of the six-site set of Table 5 from the best five sites, white errors and the least over rho 0 to 0.9."""
    d = distribution(TAU6, MASS6, R_PP) - distribution(*one_site_fewer(TAU6, MASS6, R_PP)[1:], R_PP)
    step = float(np.mean(np.diff(np.log10(R_PP))))
    values = [correlated_distance(d, sigma, x, step=step) for x in np.linspace(0.0, 0.9, 91)]
    return dict(c13_pp_white=values[0], c13_pp_least=min(values))

# %% [markdown]
# The page's functions are first held against 96 check values from a separate script. The fits there use a bounded trust region in
# all parameters together, the averages use quadrature, the starts a root finder on Eqs. 12 to 14: other algorithms than
# here. The rows for $d'$, detection rate and standard errors use the same formulas in both places and guard the transcription only.

# %%
assert_check_values(check_table(), page=PAGE);

# %% [markdown]
# ## Results
#
# ### R1. The test case: two masses in Table 1 are not the ones used

# %%
B.update(study_case())
_as_printed = averages(TAU, M_PRINTED)
B.update(zip(("t1_nn", "t1_nw", "t1_nz"), _as_printed))
_counts, _sets = mass_sets()
B.update(c3_count=int(_counts[0]), c3_total=int(_counts[2]))
say("""
Fig. 1 prints averages of 1594, 6780 and 15604 (p. 2259). The sites of Table 1 as printed give <<t1_nn:.1f>>, <<t1_nw:.1f>> and
<<t1_nz:.1f>>. Rounding does not explain it: over all values that round to Table 1, the mass average is at least
<<c2_nw_min:.1f>>. With masses of 0.05 for site 1 (printed 0.10) and 0.30 for site 3 (printed 0.25) the averages are
<<c1_nn:.2f>>, <<c1_nw:.2f>> and <<c1_nz:.2f>>, and <<c1_rounding>> of 3 round to the printed numbers.

These masses are inferred from the printed averages. Of all sets of six positive two-decimal masses that sum to 1, with the $\\tau$ of Table 1,
<<c3_count>> gives the three printed averages. (If the averages were known to 1 % only, <<c3_total>> sets would pass.) The
drawn site curves of Fig. 1 agree: the lowest one peaks near 0.06 (read by eye), and a mass of 0.05 gives <<c1_peak1:.4f>>; the highest
peaks near 0.37 (read by eye), and a mass of 0.30 gives <<c1_peak3:.4f>>.

The printed first guesses (p. 2260: 0.00108, 0.00017 and 0.503) follow from the printed averages through the closed-form start, which gives
<<c4_tau1:.6f>>, <<c4_tau2:.6f>> and <<c4_m1:.4f>>; <<c4_rounding>> of 3 round to the printed ones. From here on, "Table 1" means
the masses "as computed with", unless "as printed" is written.
""")

# %% [markdown]
# ### R2. Table 2 comes back from the printed rules

# %%
_t2, LM, GP = study_table2()
B.update(_t2)
_units = {k: units_off({n: f[n]["ssr"] for n in range(2, 6)}) for k, f in (("LM", LM), ("GP", GP))}
table([{"sites": n, "Table 2": T24.ssr_model[n - 2], "LM": f"{LM[n]['ssr']:.4e}", "GP": f"{GP[n]['ssr']:.4e}",
                       "off, in last digits (larger of the two)": f"{max(u[n] for u in _units.values()):.2f}"}
                      for n in range(2, 6)])
SCORES = readings()
_names = list(SCORES)
B.update(r2_score=SCORES[_names[0]], r2_exact=SCORES[_names[1]], r2_wide=max(SCORES[k] for k in _names[2:4]),
         r2_rejected=min(SCORES[k] for k in _names[4:]))
table([{"reading": k, "largest relative gap to Table 2": f"{v:.4f}"} for k, v in SCORES.items()])
_c8, RECOMPUTED = study_residuals()
B.update(_c8)
say("""
From the printed first guesses and the rule for adding a site, both optimisers reach the sums of squares of Table 2 for two to five
sites. The largest difference is <<c5_max_units:.2f>> of one unit in the last printed digit, and the two methods agree with each other and with
the lowest of several starts to better than 1e-6.

The paper does not print the grid, the ordinate or the weights. Eqs. 3 and 4 (p. 2258) print the sum of the masses, so the reading without it tests Eq. 3. The second table scores each reading by its largest
relative gap to Table 2. The reading used here has <<r2_score:.4f>>. A wider grid (up to <<r2_wide:.3f>>) or exact
data (<<r2_exact:.4f>>) are not clearly separated by Table 2. The other six are off by <<r2_rejected:.2f>> or more, the masses as printed in Table 1 among them.

The residuals drawn in Figs. 3b and 4b agree with the reading used here (DIGITISED). They differ from the recomputed ones by <<c8_rms_3b:.4f>>e-3 and
<<c8_rms_4b:.4f>>e-3 (rms), on axes that span 8e-3 and 0.9e-3.
""")

# %%
fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.6))
_x = np.linspace(1.5, 5.0, 400)
ax[0, 0].plot(_x, distribution(TAU, M_USED, 10**_x), "k", label="six sites, as computed with")
ax[0, 0].plot(_x, distribution(TAU, M_PRINTED, 10**_x), "C3--", lw=1, label="six sites, as printed")
ax[0, 0].plot(_x, site_curves(TAU, 10**_x) * M_USED, "C0", lw=0.9)
ax[0, 0].plot([], [], "C0", lw=0.9, label="sites, as computed with")
ax[0, 0].set(title="The test distribution (Table 1, Fig. 1)", ylabel="w(log r)")
ax[0, 0].legend(fontsize=7)
for a, k, n, label in ((ax[0, 1], "3b", "four", "1e-3"), (ax[1, 0], "4b", "five", "1e-3"), (ax[1, 1], "5b", "six", "1e-6")):
    a.plot(LOGR, RECOMPUTED[k], "C0", lw=1.1, label="recomputed")
    a.plot(FIG[k][:, 0], FIG[k][:, 1], "ks", mfc="none", ms=3.5, mew=0.7, label=f"Fig. {k}, digitised")
    a.set(title=f"Residuals with {n} sites", ylabel=f"W - W fitted ({label})")
    a.legend(fontsize=7)
for a in ax.flat:
    a.set_xlabel("log r")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R3. The floor: data exact to five digits reproduce it

# %%
B.update(study_floor())
B.update(c7_four=project(significant(W_TEST, 4), TAU)[0], c7_six=project(significant(W_TEST, 6), TAU)[0])
B.update(c7_four_ratio=B["c7_four"] / TABLE2[6], c7_six_ratio=B["c7_six"] / TABLE2[6])
say("""
With exact data six sites would fit perfectly. Table 2 prints 2.14e-10, and the paper says that the small residuals of Fig. 5b "were caused by
round-off errors when generating and fitting the model distribution" (p. 2260). Data rounded to five significant digits leave <<c7_ssr6:.3e>>, which is <<c7_ratio:.3f>> times the
printed value. Four digits leave <<c7_four:.2e>>, <<c7_four_ratio:.0f>> times the printed value, and six digits <<c7_six:.2e>>, <<c7_six_ratio:.3f>> times. The recomputed
five-digit residuals also correlate with those drawn in Fig. 5b (<<c8_corr_5b:.3f>>, DIGITISED); not every marker is explained. This
reproduces the floor.

The sixth site does not need five digits. With four, five sites still leave <<c7_coarse_margin:.0f>> times the SSR of six. What the test
case needs is data with almost no error, and R5 puts a number on "almost".

For seven sites Table 2 prints 2.09e-10. The best of twelve starts here, with the signs of the masses left free, stays below the six-site value (here <<c7_seven_over_six:.2f>> times), and
the seventh site has only the rounding of the data to fit.
""")

# %% [markdown]
# ### R4. What the agreement of two methods shows

# %%
B.update(study_printed_iterations())
_it, STEPS = study_iterations()
B.update(_it)
_s = {k: study_start(t) for k, t in (("agree", 0.05), ("differ", 0.3), ("rule", 1.0 / MODEL_AVERAGES[0]))}
B.update(c11_gap=_s["agree"]["gap"], c11_ratio=min(_s["agree"]["lm"], _s["agree"]["gp"]), c11_tau3=_s["agree"]["tau3"],
         c12_gp=_s["differ"]["gp"], c12_lm=_s["differ"]["lm"], v_minpack=max(v["minpack"] for v in _s.values()))
table([{"sites": T36.sites[i], **{f"Table {k}, {name}: iterations (time)": f"{T36[f'{c}_iter'][i]} ({T36[f'{c}_s'][i]} s)"
                                 for k, name, c in ((3, "LM", "model_lm"), (3, "GP", "model_gp"), (6, "LM", "pp_lm"), (6, "GP", "pp_gp"))}}
       for i in range(len(T36))])
B.update({f"total_{c}": int(T36[c].iloc[-1]) for c in T36.columns if c != "sites"})  # the printed row "Total"
print("page's loops, trial steps LM/GP to within 1 % of the final SSR, five-digit data: "
      + "; ".join(f"{n} sites {STEPS['five digits'][n][0]}/{STEPS['five digits'][n][1]}" for n in range(2, 6)))
print(f"six sites (here {STEPS['five digits'][6][0]}/{STEPS['five digits'][6][1]}; with exact data {STEPS['exact'][6][0]}/{STEPS['exact'][6][1]})")
B["rule_start"] = 1.0 / MODEL_AVERAGES[0]
B.update(study_table3())
say("""
**Iterations.** The paper says that Golub-Pereyra "requires fewer iterations and is much faster" (p. 2261). Both hold for the printed totals:
<<total_model_gp_iter>> against <<total_model_lm_iter>> iterations and <<total_model_gp_s>> against <<total_model_lm_s>> s in Table 3, <<total_pp_gp_iter>> against <<total_pp_lm_iter>> and <<total_pp_gp_s>> against <<total_pp_lm_s>> s in Table 6.
Row by row it needs *more* iterations in <<c9_more>> of the <<c9_total>> rows, but less time in <<c9_time>> of the <<c9_total>>. The six-site rows decide the totals of the iterations. The page's own loops need at most <<c10_low:.2f>> times as many steps with LM as with GP for two to five
sites, and more than three times as many for six. At three sites this differs from the paper: Table 3 has LM slower (<<c9_lm3:.0f>> against <<c9_gp3:.0f>>), the page's loop does not. The counts themselves are
not reproduced: the paper prints neither its convergence criterion nor what it counts as an iteration.

**Agreement.** The paper is careful here. It says that a formal proof of uniqueness is not possible, and calls the agreement of two
methods "some indirect evidence" of the optimum (p. 2262). How indirect can be shown with three sites and exact data:

- From $\\tau$ = (1.7e-4, 1.08e-3, 0.05) both methods agree with each other to better than 1e-6, on a sum of squares <<c11_ratio:.4f>> times the lowest one.
  The third site has gone to $\\tau$ = <<c11_tau3:.4f>>, where its curve peaks at a chain length shorter than any on the grid. Both have found the same wrong stationary point.
- From (1.7e-4, 1.08e-3, 0.3) GP finds the lowest fit (<<c12_gp:.3f>> times) and LM the wrong one (<<c12_lm:.4f>> times). LM also needs masses to start from. They are CHOSEN here
  as those of the linear step, with negative ones set to 0.001. So equal starts in $\\tau$ do not always give equal answers.
- From where the paper's rule would put the third site if applied to the first guesses (<<rule_start:.2e>>) both reach the lowest fit. In these three cases the start decided where a method ended.

The first two starts are the page's, chosen to show the effect; the paper's own rule does not lead to them.
""")

# %% [markdown]
# ### R5. How much noise hides a site

# %%
B.update(study_noise_bound())
B.update(study_points())
B.update(study_f_table4())
B.update(study_flips())
B["c13_sigma"] = SIGMA
B.update(study_simulation())
B.update(c16_least_stop=min(B[k] for k in ("c16_f_stop5", "c16_ratio_stop5", "c16_strict_stop4")))
B.update(loose=LOOSE, strict=STRICT)
say("""
**The bound.** The polypropylene fit with six sites leaves a sum of squares of 3.75e-4 (Table 4). With 100 points and 11 parameters that is an error of
$\\sigma$ = <<c13_sigma:.3e>> per point, <<c13_sigma_share:.3%>> of the peak of the test curve. This level comes from another sample's fit residual, not from
the test case. Put on the test curve, it leaves the six-site curve only $d'$ = <<c13_dprime:.3f>> away from the best five-site curve. **The best possible test, one that knows both curves and the
error level, then detects the sixth site in <<c13_power:.1%>> of cases at 5 % false alarms.** This holds for independent Gaussian errors of constant size in
$\\log r$ on the 71 points of this page's grid. A method that has to fit the sites and estimate the error cannot do better at the same rate of false alarms.

| on 71 points unless a row says otherwise | detection of the sixth site |
|---|---|
| error level estimated from the polypropylene fit with 100 points | <<c13_power:.3f>> |
| the same estimate with 71 points | <<c13_power_71:.3f>> |
| point-to-point scatter of the residuals of Fig. 9b (<<c13_scatter:.2e>>, DIGITISED) | <<c13_power_scatter:.3f>> |
| from the residuals of Fig. 9b with the short-chain tail left out (the smallest rms over every cut that keeps at least half of the markers) | <<c13_power_tail:.3f>> |
| neighbouring residuals correlated, lag-1 correlation 0 to 0.9 (largest) | <<c13_power_corr:.3f>> |
| tail left out and lag-1 correlation 0.9 together | <<c13_power_tail_corr:.3f>> |
| 100 independent points, same error per point, refitted on that grid (square-root law: <<c13_sqrt_n100:.3f>>) | <<c13_power_n100:.3f>> |
| 230 independent points (square-root law: <<c13_sqrt_n230:.3f>>) | <<c13_power_n230:.3f>> |
| 701 independent points (square-root law: <<c13_sqrt_n701:.3f>>) | <<c13_power_n701:.3f>> |

The levels and correlations varied one at a time on 71 points give at most <<c13_power_max:.3f>>. The square-root law lets $d'$ grow with the square root of the number of points.

The correlated case matters because the paper's own residuals are correlated: the lag-1 correlation is <<c13_lag1_8b:.2f>> in Fig. 8b and <<c13_lag1_9b:.2f>> in Fig. 9b (DIGITISED).
The paper judges Fig. 8b by eye: its residuals "do not seem to be very correlated, except for the low-molecular-weight tail" (p. 2261).
At a lag-1 correlation of 0.97 the detection rate would be <<c13_power_97:.2f>>, so the figure is not a bound for errors that are correlated more strongly than these.

**Where the verdict turns.** Detection reaches 25 % at an error of <<c13_share_25:.3%>> of the peak of the test curve, 50 % at <<c13_share_50:.3%>> and 95 % at
<<c13_share_95:.4%>>. Four sites are a different matter: the best four-site curve is $d'$ = <<c14_dprime:.2f>> away from the six-site one and is told apart in practically every case.

**What the sixth site would be worth.** At this error the linearised standard error of the mass of site 1 is <<c15_mass1:.1f>> times the mass itself, and that of $\\ln\\tau_2$ is
<<c15_tau2:.1f>>. Errors that large are outside the range where a linear estimate is accurate; they mean "not determined".
""")
say("""
**The paper's rule on simulated data.** One hundred noisy copies of the six-site curve and one hundred of its best five-site curve were fitted with three to six sites (positive masses). The rule asks
whether the SSR improves "significantly" and prints no threshold, so two readings are CHOSEN.

| reading of "does not improve significantly" | copies of the six-site curve | copies of the five-site curve |
|---|---|---|
| F test at 5 % | six sites in (here <<c16_f_six>>), five in (here <<c16_f_stop5>>) of 100 | six sites in (here <<c16_f_five>>) of 100 |
| SSR must fall below <<loose:.3f>> times (the step from five to six sites that the paper refuses in Table 4) | five sites in (here <<c16_ratio_stop5>>) of 100, six in none | six in none |
| SSR must fall to <<strict:.3f>> times (the step from four to five sites that it accepts) | four sites in (here <<c16_strict_stop4>>) of 100 | |

With these chosen readings the sum-of-squares part of the rule stops at five sites on at least nine in ten copies of the six-site curve; read strictly, this part alone stops at four. The rule also asks
that the residuals are not correlated (p. 2259), which is why the paper itself goes on from four sites to five, and from five to six, in its test (p. 2260). That part is not simulated here, so neither four nor five is a result of the whole rule. The simulated detection rate stays below the
bound.

The F test is the page's reading, not the paper's practice. On Table 4 the F test would accept the sixth polypropylene site (F = <<v_ft_f71:.1f>> against a critical <<v_ft_fc71:.2f>> with 71 points,
<<v_ft_f100:.1f>> against <<v_ft_fc100:.2f>> with the 100 drawn markers), which the paper calls not significant (p. 2261: adding it "does not significantly improve the fit or the residual correlations").
""")

# %% [markdown]
# ### R6. How far apart sites must lie

# %%
B.update(study_spacing())
B.update(study_spacing_choices())
B.update(study_spacing_flip())
B.update(study_pair())
B["paper_ratio"] = PAPER_RATIO
say("""
Another catalyst has other sites. As a guide, take $n$ sites of equal mass with a constant ratio $q$ between neighbouring $\\tau$, and ask which $q$ puts the best curve with
one site fewer 3.29 $\\sigma$ away, at the error level of R5:

| sites | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| ratio needed | <<c17_q2:.3f>> | <<c17_q3:.3f>> | <<c17_q4:.3f>> | <<c17_q5:.3f>> | <<c17_q6:.3f>> |

Two sites 9 % apart can be told from one. That rests on knowing the shape of a single site exactly, so it need not hold
for a measured curve. Each further site needs a wider spacing. Six equal sites need a factor of <<c17_q6:.2f>>, and the test catalyst has <<paper_ratio:.3f>> on average. With the paper's masses the
factor is <<c17_paper_masses:.3f>>. Moving the centre of the chain by a factor of two either way, or widening the window to $\\log r$ = 0.5 to 6.5, gives <<c17_low:.3f>> to
<<c17_high:.3f>>. The verdict turns with the error: below <<c17_flip_share:.3%>> of the peak of the test curve, six equal sites at the paper's mean ratio could be told from five.

For two close sites the distance is known in closed form: the sum of squares tends to 0.94442 $(\\ln q)^4$. At $q$ = 1.01 the fit gives <<c18_pair:.5f>>.
""")

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
_share = np.geomspace(1e-4, 2e-2, 300)
for n, c in ((5, "C0"), (4, "C1")):
    ax[0].semilogx(100 * _share, norm.cdf(np.linalg.norm(CLOSEST[n]) / (_share * W_TEST.max()) - Z95), c,
                   label=f"six sites against the best {'five' if n == 5 else 'four'}")
ax[0].axvline(100 * B["c13_sigma_share"], color="k", ls="--", lw=1, label="error left in the polypropylene fit")
ax[0].axhline(0.05, color="0.5", ls=":", lw=1, label="false alarms")
ax[0].set(xlabel="random error, % of the peak of the test curve", ylabel="detection rate of the best test", title="Noise that hides a site (R5)")
ax[0].legend(fontsize=7)
ax[1].plot(range(2, 7), [B[f"c17_q{n}"] for n in range(2, 7)], "o-", label="needed, equal sites")
ax[1].axhline(PAPER_RATIO, color="k", ls="--", lw=1, label="test catalyst, mean ratio")
ax[1].set(xlabel="number of sites", ylabel="ratio of neighbouring tau", title="Spacing that shows a site (R6)", xticks=range(2, 7))
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R7. The polypropylene sample

# %%
B.update(study_table5())
_pp, PP_LM = study_pp()
B.update(_pp)
B.update(study_pp_free())
B.update(study_pp_distance())
table([{"sites": n, "Table 4": T24.ssr_pp[n - 2], "rebuilt curve (DIGITISED), LM": f"{PP_LM[n]['ssr']:.3e}",
                       "difference": f"{B[f'c20_dev{n}']:+.1%}"} for n in PP_LM])
say("""
**A misprint in Table 5 (p. 2262).** The six-site column prints $\\tau_6$ = 1.86e-3. It must be 1.86e-2. Table 4 limits how far the two fitted curves of Table 5 can lie apart (triangle inequality, with half a unit added to both
entries). With the printed value the squared distance on the 100 marker positions is <<c19_printed_over:.2f>> times that limit; a search from three starts inside the rounding of Table 5
did not bring it below <<c19_box_over:.2f>> times. With 1.86e-2 it is <<c19_corrected_over:.3f>> times. The refit below gives <<c21_tau6_8b:.4e>>. The number average does not show the misprint: Table 5 gives
<<c19_nn_corrected:.0f>> when corrected and <<c19_nn_printed:.0f>> as printed, and Fig. 6 prints 842. The measured curve starts at $\\log r$ = 1.37; over that window the rebuilt curve has the three averages of Fig. 6 to within
<<v_pp_averages:.2%>>.

**Table 4 comes back** from the rebuilt curve, by LM along the printed rules, to within <<c20_max:.2%>> for two to seven sites. The curve is the paper's five-site fit plus the digitised five-site residuals, so the row for five sites
tests only the digitising.

**Why the seventh site changes nothing.** The convex optimum over all positive mixtures with $\\tau$ in the chosen range has <<c21_sites_8b>> sites on the curve rebuilt from Fig. 8b and <<c21_sites_9b>> on the one from
Fig. 9b, and its certificate $D$ is zero to rounding (below 1e-9). No mixture of positive sites in that range, whatever their number, fits these curves better than six. In LM the seventh site falls on an existing one and the sum
of squares stays the same. A seven-site model contains the six-site one, so its
minimum cannot be higher: the printed 3.76e-4 for seven sites, against 3.75e-4 for six, is not the lowest value. All this holds for positive masses. Golub-Pereyra has no such condition: with seven sites the page's loop
runs to masses of opposite sign (the most negative (here <<c20_free_mass:.1e>>)) for a sum of squares only a few per cent lower.

The number of sites of a convex optimum describes this curve with its errors, not the catalyst. The paper itself concludes "five or, less likely, six" site types and puts
the correlated residuals in the short-chain tail down to noise or peak broadening (p. 2261). The bound of R5 is about the test catalyst, not about this sample: the six-site set of Table 5 lies
$d'$ = <<c13_pp_white:.1f>> from its best five sites for independent errors, and at least <<c13_pp_least:.1f>> for lag-1 correlations from 0 to 0.9, so its sixth site would stand out *if* the residuals were random errors.
""")

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
_w, _logr = pp_curve(), np.log10(R_PP)
_five, _six = best(_w, [TAU5], R_PP), best(_w, [TAU6], R_PP)
ax[0].plot(_logr, _w, "k.", ms=3, label="rebuilt from Table 5 and Fig. 8b")
ax[0].plot(_logr, site_curves(_six[1], R_PP) * _six[2], "C0", lw=0.9)
ax[0].plot([], [], "C0", lw=0.9, label="six fitted sites")
ax[0].set(xlabel="log r", ylabel="w(log r)", title="Polypropylene sample (DIGITISED)")
_t = np.geomspace(3.5e-5, 0.085, 600)
for (_, tau, m), c, label in ((_five, "C1", "five sites"), (_six, "C0", "six sites")):
    _e = _w - distribution(tau, m, R_PP)
    ax[1].semilogx(_t, 1e3 * (_e @ site_curves(_t, R_PP) - _e @ (_w - _e)), c, label=label)
    ax[1].plot(tau, 0 * tau, c + "o", ms=4)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="tau", ylabel="D(tau) (1e-3)", title="Certificate: optimal if D is nowhere above zero")
for a in ax:
    a.legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### The answer

# %%
say("""
**The sixth site is found because the test data carry almost no error. With random errors as large as those left in the paper's own polypropylene fit
(<<c13_sigma_share:.2%>> of the peak of the test curve), independent from point to point on the 71 points of this page's grid, even the best possible test sees this sixth site in <<c13_power:.0%>> of cases at 5 % false alarms, and
it takes errors of <<c13_share_95:.4%>> of that peak or less to see it in 95 %.**

The method reproduces Table 2 for two to five sites: from the printed first guesses and rules both optimisers end within one unit of its last digit, once two masses of Table 1 are corrected. Data exact
to five digits reproduce the printed floor for six. In simulated data the sum-of-squares part of the paper's rule, in the readings chosen here, stops at five sites on at least nine in ten copies.
Six equal sites need a factor of about <<c17_q6:.1f>> between neighbouring $\\tau$ to be told from five at the polypropylene error level; the test catalyst has <<paper_ratio:.1f>> on average.

The <<c13_power:.0%>> is a bound for a known error level, two known curves, independent Gaussian errors of constant size in $\\log r$, 71 points and 5 % false alarms.
The rate is for the 71 points of this page's grid (CHOSEN: $\\log r = 1.5\\,(0.05)\\,5.0$, as many as the markers drawn in Figs. 3b, 4b and 5b, p. 2259 and p. 2260). At the same error per point the independent errors give
<<c13_power_n100:.0%>> of cases for 100 points, <<c13_power_n230:.0%>> for 230 and <<c13_power_n701:.0%>> for 701. The other error levels tried on 71 points give <<c13_levels_low:.0%>> to <<c13_levels_high:.0%>>, and a lag-1
correlation of 0.97 gives <<c13_power_97:.0%>>. It is a statement about this
catalyst at this error: wider spacing (R6), smaller errors or more independent points (R5) show the site.
Errors of the same rms size that are proportional to the signal would show the site far more often.
""")

# %% [markdown]
# ## Validation
#
# There is no discretisation, so there is no grid to refine and no order of convergence. The checks are second routes:
#
# - the 96 check values above, from other algorithms (fits, averages, starts, spacings, the pair limit);
# - the two optimisers against each other, and both against MINPACK from the three three-site starts of R4;
# - the closed-form start put back into Eqs. 12 to 14 (an identity: zero by construction, up to rounding);
# - the simulated detection rate against the closed-form bound;
# - the sum of squares that one site leaves on two close sites against its limit in closed form;
# - the function `ladder`, offered under Reuse, on two curves far from the test case (below);
# - the polypropylene curve rebuilt twice, from Figs. 8b and 9b with different columns of Table 5.
#
# Every number stated on the page, apart from printed or digitised values, settings and the pair limit 0.94442 (held by
# the check values), is registered below, and each has a row in the break table that moves it. The windows for
# Table 2, its floor, Table 4, the drawn residuals, the detection rates, the simulation and the spacing were set in a separate planning calculation before this page was run; the
# others are the page's.

# %%
_far, _ = study_far()
B.update(_far)
_, _stuck = study_far(**TEST_STARTS)
B.update(c22_stuck_long=_stuck["long"], c22_stuck_short=_stuck["short"])
B.update(study_no_fit())
say("""
**`ladder` away from the test case.** Two exact curves of three sites, one with $\\tau$ from 3e-6 to 8e-5 and one with 5e-3 to 6e-2, are fitted with the starts that `ladder` takes from each curve. Three
sites then fit both with a sum of squares below 1e-12, and with two sites the result agrees with `one_site_fewer`, which starts elsewhere, to better than 1e-6. The starts matter: with those of the test case (`**TEST_STARTS`)
three sites would stay at <<c22_stuck_long:.2f>> and <<c22_stuck_short:.3f>>, although both curves have exactly three. A Gaussian peak narrower than the curve of one site has no fit with positive masses, and `ladder` returns an infinite sum of
squares for each of the <<c22_no_fit>> numbers of sites tried (two to four).
""")

# %%
def V(rtol=0.01, **k):
    return "value", dict(rtol=rtol, **k)


def between(lo, hi, note, basis="chosen"):
    return "bound", dict(min=lo, max=hi, basis=basis, note=note)


E0 = ("exact", {})
SEEDS = V(0.0, atol=3.0, note="100 seeds [7, k]; a fit on a flat valley may end differently on another machine")
SPEC = {
    # R1
    "t1_nn": V(0.005), "t1_nw": V(), "t1_nz": V(), "c1_nn": V(0.005), "c1_nw": V(), "c1_nz": V(), "c1_rounding": E0,
    "c1_peak1": V(), "c1_peak3": V(), "c2_nw_min": between(6780.5, None, "the printed 6780 plus half a unit"),
    "c3_count": E0, "c3_total": E0, "c4_tau1": V(), "c4_tau2": V(), "c4_m1": V(), "c4_rounding": E0, "rule_start": V(),
    # R2, R3
    **{f"c5_ssr{n}": V() for n in (2, 3, 4, 5)},
    "c5_max_units": between(None, 1.0, "one unit of the last printed digit"),
    "c6_gap_2to5": between(None, 1e-6, None, "tolerance"), "c6_gap_6": between(None, 1e-3, None, "tolerance"),
    "c6_over_min": between(None, 1.0 + 1e-6, None, "tolerance"),
    "r2_score": between(None, 0.01, "a reading that reproduces Table 2; rounding alone allows 0.0041"),
    "r2_exact": V(0.05), "r2_wide": V(0.05), "r2_rejected": V(0.05),
    "c8_rms_3b": between(None, 0.03, "about the reading error, 0.02"), "c8_rms_4b": between(None, 0.005, "about the reading error, 0.002 to 0.01"),
    "c8_corr_5b": between(0.5, None, "correlation of drawn and recomputed rounding residuals"),
    "c7_ssr6": V(), "c7_ratio": between(0.8, 1.2, "within 20 % of the printed floor"), "c7_four": V(), "c7_six": V(),
    "c7_four_ratio": V(), "c7_six_ratio": V(), "c7_coarse_margin": V(),
    "c7_seven_over_six": between(None, 1.0, None, "theory"),
    # R4
    "c9_more": E0, "c9_time": E0, "c9_total": E0, "c9_lm3": E0, "c9_gp3": E0, "c9_lm_over_gp3": between(1.0, None, "Table 3 has LM slower at three sites"), "c10_low": between(None, 1.0, "LM needs no more steps than GP, 2 to 5 sites"),
    "c10_six": between(3.0, None, "LM needs over three times the steps of GP, six sites, both data sets"),
    "c11_gap": between(None, 1e-6, None, "tolerance"), "c11_ratio": between(10.0, None, "a clearly wrong optimum"), "c11_tau3": V(),
    "c12_gp": between(None, 1.001, "the lowest fit"), "c12_lm": between(10.0, None, "a clearly wrong optimum"),
    "v_minpack": between(None, 1e-6, None, "tolerance"),
    # R5
    "c13_sigma": V(), "c13_sigma_share": V(), "c13_dprime": V(), "c13_power": V(), "c13_power_71": V(), "c13_power_tail": V(),
    "c13_power_corr": V(), "c13_power_97": V(), "c13_power_max": between(None, 0.25, "largest detection rate over the error levels and correlations varied one at a time at 71 points"),
    "c13_scatter": V(), "c13_power_scatter": V(), "c13_levels_low": V(), "c13_levels_high": V(), "c13_power_tail_corr": V(),
    **{f"c13_{k}_n{n}": V() for k in ("power", "sqrt") for n in (100, 230, 701)},
    "v_ft_f71": V(), "v_ft_fc71": V(), "v_ft_f100": V(), "v_ft_fc100": V(), "v_ft_margin": between(1.0, None, "the F test accepts the sixth site at both point counts"),
    "c16_least_stop": between(90, None, "at least nine copies in ten, in each reading"),
    "c13_lag1_8b": V(), "c13_lag1_9b": V(), "c13_share_95": V(), "c13_share_50": V(), "c13_share_25": V(),
    "c14_dprime": V(), "c14_power": between(0.999, None, "detected in practically every case"),
    "c15_mass1": between(3.0, None, "standard error over three times the mass"), "c15_tau2": V(),
    "c16_f_six": between(None, 13, "about four standard deviations above the rate seen in other seed families"),
    "c16_f_five": between(None, 13, "as for the six-site copies"), "c16_ratio": E0,
    "c16_f_stop5": SEEDS, "c16_ratio_stop5": SEEDS, "c16_strict_stop4": SEEDS, "loose": V(), "strict": V(),
    # R6
    **{f"c17_q{n}": V(0.005) for n in (2, 3, 4, 5, 6)}, "paper_ratio": V(),
    "c17_verdict": between(2.05, 2.25, "window set before the run"), "c17_over_paper": between(0.0, None, "needed ratio minus the test catalyst's"),
    "c17_least_step": between(0.0, None, "the needed ratio rises with the number of sites"),
    "c17_low": V(0.005), "c17_high": V(0.005), "c17_paper_masses": V(0.005), "c17_flip_share": V(),
    "c18_pair": V(0.001), "c18_gap": between(None, 1e-4, None, "theory"),
    # R7
    "c19_printed_over": between(1.0, None, "above what Table 4 allows"), "c19_corrected_over": between(None, 1.0, "within what Table 4 allows"),
    "c19_box_over": between(1.0, None, "least value found inside the rounding of Table 5"), "c19_nn_printed": V(), "c19_nn_corrected": V(),
    **{f"c20_dev{n}": V(0.0, atol=2e-3) for n in range(2, 8)}, "c20_max": between(None, 0.02, "within 2 % of Table 4"),
    "c20_seven_gain": between(None, 1e-6, None, "tolerance"), "c20_seven_split": between(None, 0.02, "two of the seven sites coincide"),
    "c20_free_mass": between(None, -1.0, "a mass that has no physical meaning"), "c20_free_ssr": between(0.9, 0.999, "lower than with six sites, by a few per cent only"),
    "c21_sites_8b": E0, "c21_sites_9b": E0, "c21_cert_8b": between(None, 1e-9, None, "tolerance"), "c21_cert_9b": between(None, 1e-9, None, "tolerance"),
    "c21_tau6_8b": V(), "c21_same_curve": V(0.05), "c13_pp_white": V(), "c13_pp_least": V(),
    # the function for a reader's own curve
    "c22_three": between(None, 1e-12, None, "tolerance"), "c22_two": between(None, 1e-6, None, "tolerance"),
    "c22_stuck_long": V(), "c22_stuck_short": V(), "c22_no_fit": E0,
    "v_pp_averages": between(None, 0.005, "half a per cent of the averages of Fig. 6"), "v_start_closure": between(None, 1e-10, None, "identity"),
}
for name, (kind, options) in SPEC.items():
    getattr(claims, kind)(name, B[name], **{k: v for k, v in options.items() if v is not None})
claims.says("13 %", "c13_power")  # the opening

# %%
def case_as_printed():
    out = study_case(M_PRINTED, averages(TAU, M_PRINTED))
    return {k: v for k, v in out.items() if k not in ("c2_nw_min", "v_start_closure")}


def floor_with(digits):
    s = study_floor(digits)
    return {"c7_ssr6": s["c7_ssr6"], "c7_ratio": s["c7_ratio"]}


def start_row(third):
    s = study_start(third)
    low, high = min(s["lm"], s["gp"]), max(s["lm"], s["gp"])
    return dict(c11_gap=s["gap"], c11_ratio=low, c11_tau3=s["tau3"], c12_gp=s["gp"], c12_lm=s["lm"], c6_over_min=high)


def pick(result, *names):
    return {k: result[k] for k in names}


def noise_row(sigma):
    r = study_noise_bound(sigma)
    return {**{k: v for k, v in r.items() if "lag1" not in k}, "c13_sigma": sigma}


FOUR_SITE_GAP = float(np.linalg.norm(CLOSEST[4]))
SPACING_CLAIMS = [f"c17_q{n}" for n in range(2, 7)] + ["c17_verdict", "c17_over_paper"]
swapped = averages(TAU, M_USED)  # the averages with the masses as computed with, where Table 1 as printed belongs
ROWS = {
    "masses of Table 1 as printed": case_as_printed,
    "masses as computed with, taken for Table 1 as printed": lambda: dict(zip(("t1_nn", "t1_nw", "t1_nz"), swapped)),
    "rounding box of Table 1 twice as wide": lambda: pick(study_case(box=2.0), "c2_nw_min"),
    "averages known to 0.1 % only": lambda: dict(c3_count=int(_counts[1]), c3_total=int(_counts[1])),
    "start: mass average taken without its factor 1/2": lambda: pick(study_case(half=1.0), "v_start_closure"),
    "new site at the reciprocal of the mass average": lambda: dict(rule_start=1.0 / MODEL_AVERAGES[1]),
    "Table 2 with the masses of Table 1 as printed": lambda: pick(
        study_table2(significant(distribution(TAU, M_PRINTED)))[0], "c5_ssr2", "c5_ssr3", "c5_ssr4", "c5_ssr5", "c5_max_units"),
    "six-site LM fit stopped after 100 trial steps": lambda: pick(study_table2(cap=100)[0], "c6_gap_6"),
    "LM stopped after 3 trial steps, GP not": lambda: pick(study_table2(itmax=3, gp_itmax=5000)[0], "c6_gap_2to5"),
    "both loops stopped after 3 trial steps, MINPACK not": lambda: dict(v_minpack=study_start(0.05, 3)["minpack"]),
    **{f"reading: {k}": (lambda s=SCORES[k]: dict(r2_score=s, r2_exact=s, r2_wide=s)) for k in _names[4:]},
    "rejected readings: the wider grid among them": lambda: dict(r2_rejected=B["r2_wide"]),
    "residuals with the masses of Table 1 as printed": lambda: study_residuals(M_PRINTED)[0],
    "residuals from four-digit data": lambda: study_residuals(digits=4)[0],
    "floor from four-digit data": lambda: floor_with(4),
    "floor from six-digit data": lambda: floor_with(6),
    "floor of four-digit data computed with five digits": lambda: dict(c7_four=B["c7_ssr6"], c7_four_ratio=B["c7_ratio"]),
    "floor of six-digit data computed with five digits": lambda: dict(c7_six=B["c7_ssr6"], c7_six_ratio=B["c7_ratio"]),
    "three digits instead of four": lambda: pick(study_floor(coarse=3), "c7_coarse_margin"),
    "seven sites on five-digit data, six on six-digit data": lambda: pick(study_floor(6, seven_digits=5), "c7_seven_over_six"),
    "iterations of the six-site rows only": lambda: study_printed_iterations(("6",)),
    "LM started with damping 1000, GP unchanged": lambda: pick(study_iterations(lm_damping=1e3)[0], "c10_low"),
    "six sites started at 1.001 times the true tau": lambda: pick(study_iterations(1.001 * TAU)[0], "c10_six"),
    "third site started at the place of rule (iii)": lambda: start_row(1.0 / MODEL_AVERAGES[0]),
    "third site started at 0.05": lambda: start_row(0.05),
    "third site started at 0.3": lambda: start_row(0.3),
    "error level 3.366e-4": lambda: noise_row(3.366e-4),
    "error level 8.17e-3": lambda: noise_row(8.17e-3),
    "error level 2.881e-4": lambda: noise_row(2.881e-4),
    "residual correlation taken at lag 5": lambda: pick(study_noise_bound(lag=5), "c13_lag1_8b", "c13_lag1_9b"),
    "flip levels computed for the fifth site": lambda: study_flips(FOUR_SITE_GAP),
    "simulation at error 1.7e-4, 40 seeds": lambda: study_simulation(1.7e-4, 40),
    "F test at 50 % false alarms": lambda: pick(study_simulation(level=0.5), "c16_f_six", "c16_f_five", "c16_f_stop5"),
    "ratio rule: any improvement accepted": lambda: pick(study_simulation(loose=1.0), "c16_ratio", "c16_ratio_stop5"),
    "rule levels read one row lower in Table 4": lambda: dict(loose=TABLE4[7] / TABLE4[6], strict=LOOSE),
    "spacing at a tenth of the error": lambda: {**pick(study_spacing(SIGMA / 10), *SPACING_CLAIMS), **study_spacing_choices(SIGMA / 10)},
    "six-site chain alone at a tenth of the error": lambda: pick(study_spacing(sigma_six=SIGMA / 10), "c17_least_step"),
    "mean ratio taken over six steps instead of five": lambda: dict(
        paper_ratio=(TAU[-1] / TAU[0]) ** (1 / 6), **study_spacing_flip((TAU[-1] / TAU[0]) ** (1 / 6))),
    "pair fitted on every second point": lambda: study_pair(every=2),
    "Table 5: the two values of tau(6) exchanged": lambda: study_table5(TAU6, TAU6_PRINTED),
    "residuals of Figs. 8b and 9b with the sign reversed, to five sites": lambda: pick(
        study_pp(-1.0, n_max=5)[0], "c20_dev3", "c20_dev4", "c20_dev5", "c20_max", "v_pp_averages", "c21_same_curve"),
    "Table 4 from the curve rebuilt with Fig. 9b": lambda: {
        k: v for k, v in study_pp(source="9b")[0].items() if k.startswith("c20_dev")},
    "five-site fit put in place of the convex optimum": lambda: pick(
        study_pp(n_convex=5)[0], "c21_sites_8b", "c21_sites_9b", "c21_cert_8b", "c21_cert_9b", "c21_tau6_8b"),
    "the sixth site judged instead of the seventh": lambda: last_site(PP_LM, 6),
    "free masses with six sites instead of seven": lambda: study_pp_free(6),
    "polypropylene sites at twice the error": lambda: study_pp_distance(2 * SIGMA),
    "refined grids with the 71 points of the page's grid, the count not applied": lambda: study_points((71, 71, 71)),
    "point scatter: variance of the differences not halved": lambda: pick(
        study_noise_bound(halved=False), "c13_scatter", "c13_power_scatter"),
    "tail-cut error taken without its correlation of 0.9": lambda: pick(study_noise_bound(rho_combo=0.0), "c13_power_tail_corr"),
    "F test of Table 4 on the step from six to seven sites": lambda: study_f_table4((6, 7)),
    "F test of Table 4 at 50 % false alarms": lambda: study_f_table4(level=0.5),
    "Table 3 read at two sites instead of three": lambda: study_table3("2"),
    "least stop count taken with the F test at 50 % false alarms": lambda: dict(c16_least_stop=study_simulation(level=0.5)["c16_f_stop5"]),
    "free seven-site sum of squares over the four-site one": lambda: pick(study_pp_free(base=4), "c20_free_ssr"),
    "ladder far from the test case, with the starts of the test case": lambda: study_far(**TEST_STARTS)[0],
    "starts of the test case replaced by those of each curve": lambda: {
        f"c22_stuck_{k}": v for k, v in study_far()[1].items()},
    "Gaussian peak wider than the curve of one site": lambda: study_no_fit(0.5),
}
claims.define_rows(list(ROWS))
CAUGHT = {}
for row, study in ROWS.items():
    CAUGHT[row] = [(name, x) for name, x in study().items() if name in SPEC and claims.breaks(row, name, x)]

# %%
def shown(name, x):
    """A broken value; one that a bound or a seeded count checks, or that is round-off, may differ between machines and is marked (here ...)."""
    exact = SPEC[name][0] == "exact" or SPEC[name][0] == "value" and SPEC[name] is not SEEDS and abs(x) > 1e-20
    return f"{name}: {x:.3g}" if exact else f"{name}: (here {x:.3g})"


print(f"{'injected defect or competing reading':<68} {'fails':>5}  examples (claim: value with the defect)")
for row, hits in CAUGHT.items():
    print(f"{row:<68} {len(hits):5d}  " + "; ".join(shown(name, x) for name, x in hits[:3]))
_open = sorted(set(SPEC) - {name for hits in CAUGHT.values() for name, _ in hits})
print(f"\n{len(ROWS)} rows; {len(SPEC) - len(_open)} of {len(SPEC)} claims fail at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# **What the page does not claim.** How many site types the polypropylene catalyst has, or how many heterogeneous catalysts have in general. That the
# test data had five digits: five-digit data reproduce the floor, and that is all. That Table 1 describes a wrong catalyst: two printed masses differ from the ones the
# paper computed with. Computing times of its own: the paper's are quoted, not reproduced. An optimality certificate for fits with fewer sites than the convex optimum.

# %% [markdown]
# ## What pymrm adds
#
# pymrm contributes nothing to the model or the fits, which are closed forms, numpy and scipy (`least_squares`, `nnls`). Its `checks.find_roots` finds the spacings of R6
# and reports how many roots its scan of the range finds, so that the page can stop unless there is exactly one.

# %% [markdown]
# ## Reuse
#
# - **Your own distribution:** $w(\log r)$ per decade of chain length and with unit area, and the chain lengths, go into `ladder(w, n_max, r)`. It takes its starts from the
#   averages of your curve and the range of your chain lengths, and returns the lowest fit with positive masses that it finds for each number of sites. The starts can be set with `first` and `places`. An infinite sum of squares means
#   that none of the starts reached a fit with positive masses: take a smaller `n_max`. If the area is not 1, a false extra site can appear.
#   The result does not show whether a lower fit was missed, and with these starts that can happen. Compare with `convex_optimum(w, r, lo, hi)`, with `lo` = 1/max(r) and
#   `hi` = the smaller of 4/min(r) and 0.5: when its certificate is zero, no positive sites in that range give a smaller sum of squares. A value of `ladder` far above it means too
#   few sites or a missed fit: try more values in `first` and `places`. Do not rely on two optimisers agreeing.
# - **Before counting sites**, estimate the error of your curve from repeated measurements. Take the best fit with one site fewer (`one_site_fewer(tau, m, r)`; without `r` it uses the grid of the test case) and compute $d'$ = the square root of the sum of squares it returns, over the error per point.
#   Below about 3.3 no test finds the last site in 95 % of cases at 5 % false alarms. For correlated errors use `correlated_distance`, with `step` and `spacing_pp` set to your point spacing.
# - **Check a fit** with `convex_optimum`: if its certificate is zero with $n$ sites, more positive sites with $\tau$ between `lo` and `hi` will not improve the sum of squares.
# - **Limits.** The page takes Eq. 1 as exact for each site. Peak broadening, conditions that change during the polymerisation and transport limitation all broaden the curve of a
#   single site, and the fit could then report extra sites, so a $d'$ above 3.3 does not prove a site.
# - **Related pages:** `J5.1` (moments of chain-length distributions in free-radical polymerisation), `J5.3` (kinetics with the gel effect), `J5.6` (emulsion polymerisation), `J4.4` (a fit of a
#   kinetic model to data), `A2.4` (what the moments of a distribution can decide).
#
# ## References
#
# Soares, J. B. P. and Hamielec, A. E. (1995). Deconvolution of chain-length distributions of linear polymers made by multiple-site-type catalysts. *Polymer* **36**(11), 2257-2263,
# doi 10.1016/0032-3861(95)95305-K. Read from the page images.
#
# Cited by the paper and not consulted: Flory (1953) for the most probable distribution, Golub and Pereyra (1973) for the variable projection, Press et al. (1992) for the Marquardt routine, Bates and Watts (1988) for
# conditionally linear parameters, Vickroy et al. (1993), who suggested the approach (p. 2257).
#
# Later work by the first author, not consulted: Soares, J. B. P. (2023). Polyolefin microstructural deconvolution methods: The good, the bad, and the ugly. *Can. J. Chem. Eng.* **101**(9), 4955-4978, doi 10.1002/cjce.24833.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
