# B3.2 Szekely–Evans grain model for gas–solid reactions with a moving boundary

From Szekely, J. & Evans, J. W., *A structural model for gas–solid reactions
with a moving boundary*, Chemical Engineering Science **25**(6), 1091–1107
(1970), doi:10.1016/0009-2509(70)85053-9. Read from the 17-page scan at its
native 300 ppi; the text layer of this 1970 Pergamon scan is unusable for
mathematics and captions (mid-dot decimals vanish), so every equation and
every constant was transcribed from cropped native renders.

When gas reacts with a thick slab of porous solid made of equal spherical
grains, a reaction zone forms at the exposed face and then moves inward. For a
quasi-steady gas, first-order kinetics and a structure that does not change, the
reacted depth follows a closed formula by a published method (Del Borghi, Dunn
and Bischoff 1976, as cited in Problem 4.2 of Froment, De Wilde and Bischoff
2011), and a pymrm march reproduces it to below 1e-4
<!-- claim: ep_vs_exact_g05_relmax --><!-- claim: ep_vs_exact_g5_relmax -->. Once the grains at the surface are 95 %
converted the zone keeps a constant width, 0.295 cm
<!-- claim: zone_width_cm_fig7base --> at the base case of Szekely and Evans. The
textbook law, depth proportional to the square root of time, is within 5 % for
only a little more than half of the time plotted in the paper for that case, a
fraction 0.592 <!-- claim: fig7_share_textbook -->. At g = kR_g/D = 0.5, where
reaction is slower than diffusion inside the grains, a shrinking core with one
fitted rate constant follows the grain model to 0.029
<!-- claim: core_fit_err_g05 --> (relative) for dimensionless times from 1 to 5
but misses by 0.140 <!-- claim: core_fit_err_early_g05 --> from 0.1 to 2.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb` |
| `index.ipynb` | the executed notebook; runs in about 95 s |
| `model.py` | the exact route (grain law, penetration law, profiles, zone width, departure times, fitted shrinking core) and the pymrm march `GrainModel` |
| `test_model.py` | fast checks of `model.py` and one stored claim |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `agreement.json` | the claims, format 2, written by the last cell |

No `data/` directory: tier 6 by necessity. The paper prints parameter sets
(figure captions, Table 1, F_T = 2.75) and closed forms, but no measurements;
every computed result (Figs. 5–19) exists only as figures. No curve is
digitised; a few points are read by eye from the 300 ppi images and kept in the
page source with their reading error. C0, which sets the absolute time axis, is
not printed. The start of the zone of complete reduction in Fig. 7 implies 1.66e-5
<!-- claim: fig7_c0_fitted --> mol/cm3 (one constant fitted to one point, read to
about 2 %); the shrinking-core curve of Fig. 6 with Eq. 33 implies 1.51e-5
<!-- claim: fig6_c0 -->.

## What the page establishes

- **An exact closed form, evaluated by a published method.** The quasi-steady, first-order grain model is
  integrable: with the local exposure ζ = ∫ψ dθ, the whole model collapses to
  E.P./ℓ = √(6X(θ)) with X a closed-form polynomial. The transformation and the
  slab law are those of Problem 4.2 of Froment, De Wilde and Bischoff (3rd ed.,
  2011), which refers to Del Borghi, Dunn and Bischoff, *Chem. Eng. Sci.* **31**
  (1976) 1065 (cited there, not read). Beyond the surface burnout the
  specimen-scale law E² = 6(θ − Δ) holds exactly, with the lag Δ = 1/4 + g/30.
- **The early limit is not kinetic control.** E = 3θ is reaction with pore
  diffusion: E.P. has order 0.500 <!-- claim: early_order_k --> in k and 0.500
  <!-- claim: early_order_Dp --> in D′.
- **The pymrm march reproduces it** to 3.4e-5 <!-- claim: ep_vs_exact_g05_relmax -->
  (g = 0.5) and 6.2e-5 <!-- claim: ep_vs_exact_g5_relmax --> (g = 5) over every
  step of the history from θ = 0.1, and its profiles at the cell centres to
  2.9e-5 <!-- claim: profile_psi_dev_n600 --> (gas) and 1.7e-5
  <!-- claim: profile_xi_dev_n600 --> (grain) on 600 cells. Two fields share one
  grid through `BlockLayout.from_fields`, with an analytic Jacobian that agrees
  with `NumJac` to 9.0e-7 <!-- claim: jacobian_gap_vs_numjac --> (relative,
  mid-march, a measurement that a Jacobian missing a term fails); the march with
  `NumJac` reaches the same state. Observed orders are 2.00 in
  the grid and in the time step, measured *through* grain-exhaustion events,
  which the scheme handles as a complementarity condition (Eq. 21's printed
  0 ≤ R′).
- **The model reduces to the published `B3.1`** at the exposed face: the
  simulated surface-grain history converges (order 1.94
  <!-- claim: surface_b31_order_n600 -->) onto Yagi & Kunii's eq. 6 in its no-film
  limit with ω = g/6, a closed form from a different paper, transcribed
  independently.
- **The diffuse zone, quantified.** The paper's central qualitative claim
  (reaction in a zone "of the same order as the size of the reacting
  specimen") becomes a number: a travelling zone of exactly constant width
  w(g)·ℓ, 0.295 cm <!-- claim: zone_width_cm_fig7base --> for the printed Fig. 7
  base case, from printed constants alone (no C0 enters), once the surface grains
  reach 95 % conversion. The distance between the two grain-model curves of
  Fig. 7 is 0.181 cm <!-- claim: fig7_gap_cm --> by the exact law; the figure
  reads 0.187 ± 0.003 cm, a fraction 0.034 <!-- claim: fig7_gap_read_excess --> more, cause not established.
- **Where neither textbook law is within 5 %.** With the textbook law √(6θ),
  which is what a reader without the grain model has, the window spans a factor
  21.6 <!-- claim: window_ratio_textbook_g05 --> in time at g = 0.5 and 2.37e5
  <!-- claim: window_ratio_textbook_g500 --> at the paper's base case g = 500.
  With the lag Δ of the grain model it is 3.88 <!-- claim: window_ratio_g05 -->
  and 5.27e4 <!-- claim: window_ratio_g500 -->. At g = 500 most of that factor
  lies at very short times: on the time axis of the paper's Fig. 7, placed with
  the fitted C0, the law with the lag holds for a fraction 0.909
  <!-- claim: fig7_share_lagged --> of the plotted time and the textbook law for
  0.592 <!-- claim: fig7_share_textbook -->.
- **Late data do not separate the grain model from a shrinking core.** A
  shrinking core with both resistances, the same D′ and one fitted rate constant
  follows the exact curve to 0.029 <!-- claim: core_fit_err_g05 --> (relative) for
  θ from 1 to 5 at g = 0.5, but only to 0.140
  <!-- claim: core_fit_err_early_g05 --> for θ from 0.1 to 2. The fitted
  constant is not a constant: it rises by a factor 6.01
  <!-- claim: core_fit_rate_rise_g05 --> between a fit at early times (θ = 0.1 to
  2) and one at late times (5 to 20).
- **Some printed curves lie above what the paper's own equations allow.** The
  gas diffuses through solid that has already reacted, so E.P.² cannot exceed
  2D′C0 t/(ρ(1 − S_g)), whatever k, D and R_g. At the end of the time axis of Figs. 9 and
  13 the base case is within 0.021 <!-- claim: allowed_rise --> of that bound, so
  smaller grains or a more permeable product layer can raise E.P. by that
  fraction at most. The printed curves rise by 0.090
  <!-- claim: rise_fig9_rs20 --> and 0.151 <!-- claim: rise_fig9_rs10 --> for
  R_s = 20 and 10 µm (Fig. 9) and by 0.101 <!-- claim: rise_fig13_d2e3 --> and
  0.187 <!-- claim: rise_fig13_d02 --> for D = 2e-3 and 0.2 cm²/s (Fig. 13), with a
  reading error much smaller than the rises. The cause is not established. Do not use
  these curves to check a grain-model code.

## The checks that can fail, and the one that cannot

Every claim has a break-table row that injects one defect through an argument
of `model.py`, except the spatial flux-telescoping identity, which is labelled
structural. The temporal mass balance is the check with power against the
paper-specific hazard: Eqs. 21 and 27 print the same series resistance in two
different algebraic arrangements, and dropping the (1 − ξ) from one of them
moves that metric from 1.0e-6 <!-- claim: mass_balance_rel_dt5e3 --> up by orders of magnitude.
The dimensional closure on the printed Fig. 7 constants (2.3e-4
<!-- claim: dimensional_closure_relmax -->) fails when the domain is cut
to 6 ℓ, the far-field hazard that no interior residual sees; the far boundary
condition itself is invisible to every check once the domain is long enough.

## Scope, honestly

Part I's geometry is a **semi-infinite slab** (`nu=0`; the grains' sphericity
lives in the closure). The finite spherical pellet is Part II (*CES* **26**
(1971) 1901), which has no readable scan in this collection; its Elsevier
api-text drops decimal points and must not be used for constants. The paper's
own validation claim is reproducing "general trends" with "reasonable
values"; this page inherits exactly that epistemic status plus internal
mathematical consistency, and contains no experimental comparison.

## A finite pellet: `B3.4`

`GrainModel(nu=2)` alone is not a pellet: it exposes the centre of the sphere and
returns zero conversion without an error. The exposure transformation does hold for
a finite pellet, with a film and with gas holdup. `B3.4` (Sohn's additive reaction
times) solves the pellet that way for a fixed surface concentration and a quasi-steady
gas, and checks Sohn's grain law against `G_of_xi` from this page's `model.py`.

## Corrections

- 2026-11-02: said the march meets the exact law to 4.3e-5 at g = 5 over
  0.1 ≤ θ ≤ 20. The window dropped θ = 0.1, where the error is largest, because
  the times were accumulated in floating point; over every step from θ = 0.1 it
  is 6.2e-5 <!-- claim: ep_vs_exact_g5_relmax -->. The g = 0.5 value is
  unchanged.
- 2026-11-02: said the time step converges at observed order 2.02. The errors
  were taken against a finer run of the same code, which biases the order; from
  successive differences, which need no reference, it is 2.00
  <!-- claim: dt_order_observed -->.
- 2026-11-02: said the gas and grain profiles agree with the exact solution to
  2.4e-2 and 1.9e-2, limited by interpolation across the front corner. Both
  maxima were at η = 0, ahead of the first cell centre, an artefact of the
  interpolation. At the cell centres the profiles agree to 2.9e-5
  <!-- claim: profile_psi_dev_n600 --> and 1.7e-5
  <!-- claim: profile_xi_dev_n600 --> on 600 cells.
- 2026-11-02: said the first pair of the dimensional step ladder (order 0.82)
  was pre-asymptotic. The old ladder compared maxima taken at different times;
  from successive differences at a common time, which every rung lands on,
  the observed order is 2.00 <!-- claim: dimensional_order_observed -->.
- 2026-12-22: said of the exact penetration law "The closed form is this page's
  contribution" (the page claimed no novelty for it). The method is published: Problem 4.2 of Froment, De Wilde and
  Bischoff (3rd ed., 2011) prints the conversion of a slab for any local rate law
  and refers to Del Borghi, Dunn and Bischoff (1976). The page evaluates it for
  the grain law.
- 2026-12-22: said that Sohn's paper (the source of `B3.4`) cites this one. Its reference list has two later papers of Szekely and Evans (Metall. Trans. 2, 1691, 1971; Chem. Eng. Sci. 26, 1901, 1971, which is Part II of this one) and their book, not this paper (Chem. Eng. Sci. 25, 1091, 1970).
- 2026-12-22: said "The exposure trick fails the moment the gas equation gains a
  holdup term" or the geometry becomes a finite pellet. The transformation holds
  in both cases; only the square-root law is lost. It fails when the kinetics are not
  first order in the gas, when D′ changes with conversion or when the rate constant
  changes in time (`B3.4`, D3).
- 2026-12-22: gave the window "where neither textbook limit works" as a factor 3.88
  <!-- claim: window_ratio_g05 --> at g = 0.5 and 5.27e4
  <!-- claim: window_ratio_g500 --> at g = 500. The late law used there carries
  the lag Δ, which comes from the grain model. With the textbook law √(6θ) the
  factors are 21.6 <!-- claim: window_ratio_textbook_g05 --> and 2.37e5
  <!-- claim: window_ratio_textbook_g500 -->. Also said "neither textbook law
  describes most of the conversion history" at g = 500; on the time axis of Fig. 7
  each late law is within 5 % for more than half of the time.
- 2026-12-22: called E = 3θ "the kinetic law". It is reaction with pore
  diffusion: E.P. goes with √(kD′), order 0.500 <!-- claim: early_order_k --> in k.
- 2026-12-22: said "absolute abscissa of Figs. 6-19 cannot be reconstructed from the
  printed text", and that no figure could be used for that reason. The start of the
  zone of complete reduction in Fig. 7 gives C0 = 1.66e-5
  <!-- claim: fig7_c0_fitted --> mol/cm3, one constant fitted to one point. Fig. 6
  gives 1.51e-5 <!-- claim: fig6_c0 -->; the two figures do not agree.
