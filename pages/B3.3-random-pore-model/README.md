# B3.3 Bhatia & Perlmutter's random pore model, Part I (isothermal, kinetic control)

From Bhatia, S. K. & Perlmutter, D. D., *A random pore model for fluid–solid
reactions: I. Isothermal, kinetic control*, AIChE Journal **26**(3), 379–386
(May 1980), [doi:10.1002/aic.690260308](https://doi.org/10.1002/aic.690260308).
Read from the 8-page Wiley scan at its native 300 ppi (`pdfimages -list`:
CCITT-G4 bilevel, 300 × 300 ppi on every page); every equation and every
constant was transcribed from cropped native renders, and the text layer was
used only as a search index.

**In the random pore model a porous solid that reacts under kinetic control, in a
particle much larger than its pores, speeds up before it slows down if and only if
its pore structure parameter $\psi = 4\pi L_o(1-\epsilon_o)/S_o^2$ (initial pore length
$L_o$, porosity $\epsilon_o$ and surface $S_o$ per volume) exceeds 2.0000 <!-- claim: rate_max_onset_psi_sigma_inf -->.
The fastest rate always comes before 39.35 % <!-- claim: XM_sup --> conversion, whatever the
pore structure. The spherical-grain model imitates it best at $\psi$ = 1.03
<!-- claim: rpm_vs_grain_best_psi -->, to within 0.0131 <!-- claim: rpm_vs_grain_min_max_dX --> in
conversion, and Petersen's (1957) model of equal pores stays within 0.0218
<!-- claim: fig7_max_dX_upto_75 --> of it up to 75 % conversion on the parameter set for
which the paper reports good agreement, but disagrees with it on the paper's other set.
These are properties of the model and not evidence about a real
solid: no measured curve is used, and one of the three measured maxima that the paper
quotes in prose, at "about 40 to 50% conversion", lies above the model's
limit, though at its lower end by only 0.0065 <!-- claim: kawahata_lo_minus_XM_sup --> in
conversion.**

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb` |
| `index.ipynb` | the executed notebook; runs in about 10 s |
| `model.py` | the random pore model, Petersen's model as reprinted, the Figure 7 comparison, the pymrm block inversions and march, and the paper's integral I |
| `test_model.py` | fast checks of `model.py` and one stored claim |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `agreement.json` | the claims, format 2, written by the last cell |
| `data/bhatia-1980-printed-scalars.csv` | the 47 numbers the paper prints outside its equations |
| `data/random-pore-reference.csv` | the page's own model evaluations, recomputed on every run |

## The scope decision, and why it is the first result

**The paper contains no table.** All eight pages were rendered at 300 ppi and
read column-block by column-block: eight figures, a NOTATION list, a
LITERATURE CITED list, nothing else tabular. The text layer grepped for
`table` returns two lines, both inside words (`suitable`, p. 385; a garbled
`surfaces`, p. 380).

The paper's only plotted comparison with experiment is **Figure 8**, the char data of
Hashimoto et al. (1979), which is not on disk here. It is **not digitised**:
no point, curve or axis coordinate is taken from it or from any other figure.
**This page therefore does not establish that the random pore model describes
any real solid.** The paper prints its Figure 8 fit results in prose on p. 385
($S_o = 520$ m²/cm³ for both chars, $\psi = 6.9$ and $13.7$), and everything
derived from those three numbers is a prediction of the model, not a
validation of it.

In prose (pp. 382-383) the paper also sets eq. (33) beside three measured maxima:
"about 34.5% conversion" (Walker and Raats 1956), which eq. (33) gives at $\psi$ = 13.007
<!-- claim: walker_raats_psi -->; "below X = 0.4" (Dutta et al. 1977; Dutta and Wen 1977); and
"about 40 to 50% conversion" (Kawahata and Walker 1962), which starts 0.0065
<!-- claim: kawahata_lo_minus_XM_sup --> in $X$ above the largest value eq. (33) can reach. The
paper attributes the last to a large closed pore volume.

## What the page establishes

- **The derivation chain, symbolically.** Fifteen `sympy` identities from
  eqs. (17)–(30) to (31)–(37), including that eq. (37)'s radical is the perfect
  square $(1+\psi\tau/2)^2$, so $S/S_o$ is $dX/d\tau$, and that Petersen's
  surface maximum sits at $\epsilon = 1/2$ for every structure, which is all
  eq. (34) says. Labelled structural.
- **The printed structural claims, as numbers.** The best-fit grain shape
  factor from the paper's own integral $I$ is 0.4905224
  <!-- claim: m_star_psi2 --> at $\psi = 2$ and 1 at $\psi = 0$ (printed
  $0.49 \le m \le 1$), and 0.6638850 <!-- claim: m_star_psi1 --> at $\psi = 1$
  (printed "very close to two-thirds"). $\tau_{1/2}$ at $\sigma = 100$ is within
  2.92 % <!-- claim: sigma100_max_rel --> of its plateau, and at
  $\sigma = 0.25$ spreads only 7.16 % <!-- claim: sigma025_psi_spread --> across
  $0 \le \psi \le 100$. The printed $X_M < 0.393$ is a truncation: $X_M$ tends to
  $1 - e^{-1/2}$ and passes 0.393 at $\psi$ = 1293
  <!-- claim: XM_exceeds_printed_psi -->.
- **When the rate has a maximum.** For $\sigma \to \infty$, if and only if $\psi > 2$;
  at finite $\sigma$ the threshold is $\psi > 2 + 12/\sigma + 12/\sigma^2$, which is
  2.1212 <!-- claim: rate_max_onset_psi_sigma_100 --> at $\sigma = 100$ and 3.320
  <!-- claim: rate_max_onset_psi_sigma_10 --> at $\sigma = 10$, because the external surface shrinks.
- **Two comparisons with earlier models.** The grain model's integral, eq. (40), is
  the published `B3.1`'s Yagi–Kunii eq. (6) at $\omega = 0$, to round-off (a check of
  the reprint; the random pore model does not reduce to eq. (40) for any $\psi$), and
  `B3.1`'s committed reaction-control gap (loaded with `load_claims`) is
  reproduced on its own grid. The approach to Petersen (1957) is measured:
  under the convention p. 384 prints for curve B ($\epsilon_o$ and $L_o$ fixed),
  the conversion curves differ by at most 0.0218
  <!-- claim: fig7_max_dX_upto_75 --> up to $X = 0.75$ and first part by 0.02, a threshold
  this page chooses, at $X = 0.7423$ <!-- claim: fig7_X_at_two_points -->. With 0.015 it is
  0.719 <!-- claim: fig7_X_part_gap_0015 -->, with 0.03 it is 0.783 <!-- claim: fig7_X_part_gap_0030 --> and
  with 0.05 it is 0.854 <!-- claim: fig7_X_part_gap_0050 -->; the paper gives no threshold. Its
  "about 75 %" fits a tolerance of about 0.02 in $X$; one below 0.0114 <!-- claim: fig7_lead_max -->
  is already exceeded before the second crossing.
  The other two pairings of the over-determined triple part at 0.7599
  <!-- claim: fig7_X_part_eps_S --> and 0.7687 <!-- claim: fig7_X_part_S_L -->.
  The two overlap laws, $1-e^{-V_E}$ and $3u^2-2u^3$, differ at order
  $V_E^{3/2}$, so no parameter choice makes the models identical.
- **One thing the paper's own numbers say that it does not.** Figure 7's curve C
  asks for a Petersen surface 4.596 <!-- claim: curveC_So_over_Smax --> times
  the largest any structure of its length can have: the triple is infeasible,
  so no choice of porosity could have rescued it. The curve-D length the paper never
  prints is 24.672 <!-- claim: curveD_L_over_LAB --> times curves A and B's.
- **The rate law marched.** Crank–Nicolson on eq. (37), a pymrm `newton` solve
  per step, reproduces eq. (32) to 9.8e-8 <!-- claim: march_cn_vs_eq32_max -->
  at 800 steps, observed order within 2 % of 2 <!-- claim: march_observed_order -->
  from successive differences.

## Two printed defects, reported and not repaired

1. **"This match at $m = 1$"** [*sic*, p. 383], where the preceding sentence,
   Figure 6 and the dashed line's label all say $m = 2/3$ at $\psi = 1$. At
   $\psi = 1$, $m = 1$ misfits 5.336 <!-- claim: m1_penalty_at_psi1 --> times
   worse than the optimum. Which repair was intended cannot be decided.
2. **Park and Levenspiel (1976)** in the p. 380 text against **(1975)** in the
   LITERATURE CITED. Volume 30 of Chem. Eng. Sci. is 1975, so the text is the slip.

The optimal-porosity worked example is consistent at its printed precision: eq. (35) at
$\epsilon_o = 0.1$ gives 0.6738 <!-- claim: eq35_group_at_printed -->, printed "0.67". At exactly
0.67 the root is 0.0852877 <!-- claim: eq35_root_eps_o -->, and the optimum is so flat that 0.1
costs only 2.76e-5 <!-- claim: eq35_S_deficit_at_printed --> of the maximum surface.

## The checks that can fail, and the one that cannot

Every claim has a break-table row that injects one defect through an argument
of `model.py` or a printed parameter, and fails the claim's own check; the
only exception is the count of symbolic identities, which is structural. Two
identities are narrower than they look, and the page says so: Petersen's two
routes for surface and conversion share algebra once $G = 3/(2u_o)$, so they
test the root of eq. (7) and the transcription of eq. (4), not eq. (6); and
$X(s = 2G/3 - 1) = 1$ holds for every root of eq. (7), so its break row
misreads eq. (7) itself. The `B3.1` identity at $\omega = 0$ is blind to all
three $\omega$ coefficients and to the value of $\gamma$; the two things it can
see (the exponent on $x$ and the ratio of the two $\gamma$ coefficients) each
have a row. Three candidate rows cannot exist, and the page prints why.

## Traps for anyone reusing this

- The closed forms do not stop at burnout: use `X_of_tau` for $\tau \le \sigma$ and
  `X_petersen` for $s \le 2G/3 - 1$, and set $X = 1$ beyond. `XM_eq33` has a meaning
  only for $\psi \ge 2$ and `SS0_of_X` only for $X < 1$; these two and `rate37` are the
  $\sigma \to \infty$ forms.
- Eq. (7) has three real roots; only $G = 3/(2u_o)$ is consistent with eqs. (3),
  (4) and (6).
- $\psi$ carries $(1-\epsilon_o)$; eq. (32) carries $\psi\tau/4$, not $\psi\tau/2$.
- Eq. (3) is not monotone in $r_p$: two roots for any attainable $S$, none above
  $S_{\max}(L)$.
- Eq. (32) inverted from a start deep in the conversion loses its exponential
  against 1 and gives `newton` an exactly singular Jacobian; the page solves the
  log form.
- The closed form of $I$ loses digits to cancellation when the misfit is small.

## Scope, honestly

Kinetic control throughout, the paper's own title. Part II ("Diffusion and
transport effects", AIChE J. 27, 1981) is not on disk and nothing here depends on it.
Petersen (1957) and Avrami (1940) are read only as this paper reprints them.
`B3.2` is the neighbouring page where intergrain diffusion matters; `B3.1` is
the shrinking core that eq. (32) approaches when $\sigma \to 0$: at $\sigma = 0.01$ it is
within 1.12e-3 <!-- claim: small_sigma_shrinking_max_dX --> of $1-(1-\tau/\sigma)^3$ for $\psi$ from 0 to 100.

## Corrections

- 2026-11-02: said a Gauss-Legendre quadrature reproduces the closed form of
  $I$ "at observed second order in the node count", and called the 1e-12 left at
  400 nodes the quadrature error. Gauss-Legendre converges exponentially here and
  is below 1e-13 <!-- claim: I_gl400_vs_40digit_rel --> against a 40-digit
  quadrature at 400 nodes. The remaining gap to the closed form is the closed
  form's own cancellation error, below 1e-10
  <!-- claim: I_closed_vs_40digit_rel -->.
- 2026-11-02: said the best grain shape factor misfits by more than 8 % at
  $\psi = 2$. It misfits by 7.99 % <!-- claim: nrms_best_psi2 --> there and
  reaches 8 % at $\psi$ = 2.001 <!-- claim: nrms_8pct_psi -->.
- 2026-11-02: said the two routes to the best-fit $m$ agree to 1.4e-8. That gap
  was the resolution of a minimiser on the closed form of $I$, whose cancellation
  noise near the minimum limits it to about 1e-7. The root of $dI/dm$ agrees with
  a 40-digit root to below 1e-11 <!-- claim: m_star_two_routes -->.
- 2026-11-02: listed the printed $X_M < 0.393$ among the printed claims the
  page recovers. The supremum of eq. (33) is $1 - e^{-1/2}$, and $X_M$ passes
  0.393 at $\psi$ = 1293 <!-- claim: XM_exceeds_printed_psi -->; the printed
  bound is a truncation.
- 2026-12-22: said "Every gas-solid reaction model before this one had to choose whether
  the reaction rate falls monotonically", and in the catalogue that this is "the first
  model in the family that can represent both". Petersen's (1957) model can already give
  either behaviour, decided by the initial porosity (eq. 34; p. 383).
- 2026-12-22: listed "Both special-case reductions the abstract claims" and called `B3.1`
  "the shrinking core this model collapses onto". Eq. (40) is the integral of the grain
  model, not of the random pore model, which stays 0.0131 <!-- claim: rpm_vs_grain_min_max_dX --> in
  $X$ away from it at the best $\psi$. The exact limits are the volume reaction model
  ($\psi = 0$) and the shrinking particle ($\sigma \to 0$).
- 2026-12-22: listed the optimal-porosity worked example among "Three printed defects",
  because "The printed $\epsilon_o = 0.1$ is not a root of the paper's own eq. (35)".
  Eq. (35) at 0.1 gives 0.6738 <!-- claim: eq35_group_at_printed -->, which rounds to the printed
  "0.67": the pair is consistent at its printed precision.
- 2026-12-22: said "The paper's only comparison with experiment is Figure 8". That is the
  only plotted one; pp. 382-383 also compare eq. (33) in prose with three measured
  maxima, one of which the model cannot reach.
- 2026-12-22: said "A rate maximum exists if and only if $\psi \ge 2$" without a condition on
  the particle size. That is the limit $\sigma \to \infty$, with $\psi > 2$; at finite $\sigma$ the
  threshold is $2 + 12/\sigma + 12/\sigma^2$, 3.320 <!-- claim: rate_max_onset_psi_sigma_10 --> at
  $\sigma = 10$.
- 2026-12-22: said that the curves of Figure 7 part at the printed "about 75 %", "to three
  digits". The digits follow from a threshold of 0.02 in $X$ that this page chose; with 0.015
  it is 0.719 <!-- claim: fig7_X_part_gap_0015 --> and with 0.03 it is
  0.783 <!-- claim: fig7_X_part_gap_0030 -->.
