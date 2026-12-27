# B1.7: The Mears criteria

**Catalog ID:** `B1.7` · **Section:** B · **Tier:** T0 · **Structures:** `S3` + `S4`
· **Provenance tier:** 6 (no measurement, figure or table anywhere in the source)

The experimenter's side of the pellet problem, completing the arc of
`B1.1`/`B1.4`/`B1.6`: the one-line inequalities in **observables** that decide
whether a measured rate is chemistry or transport (intraparticle, interphase,
interparticle), most of them with the same promise, *satisfy this and the
rate deviates by less than 5 %*. This page solves the underlying pellet, film
and dispersion problems exactly, for a sphere at steady state, and measures what
the boundary of the pellet, film and axial criteria admits. Not solved are the
volume-change form (eq. 5), eq. 13 and the thermal part of eqs. 21 and 22.

Mears (1971) collects one-line tests that should tell an experimenter whether
heat and mass transport change a result by more than 5 %. **Solved exactly for a
spherical pellet and an isothermal bed at steady state, two of Mears' own tests
can be trusted as printed: the film test for mass at first order (eq. 17), and the axial-dispersion
test (eqs. 30 and 32) at all conversions computed for orders 1 to 3.** The pellet test
for a reaction with a heat effect (eq. 9) is unsafe where that effect nearly cancels
the diffusion limitation (gamma*beta, activation energy times heat of reaction in
dimensionless form, close to the reaction order), a case the paper sets apart without
saying how wide it is: at first order, gamma*beta = 0.95 and gamma = 30 it passes a rate
that is 44 % <!-- claim: eq9_window_inside_dev_gb095 --> too low even with the stricter
constant 0.75 in place of the printed 1. The combined test for pellet and film (eq. 21)
covers the pellet only: it must be used together with eq. 17 and, for a reaction with a heat
effect, with the film test for heat (eq. 14), which admits about
5.1 % <!-- claim: eq14_dev_exo_gamma40 --> for gamma from 10 to 40. Even an isothermal
first-order rate that passes eqs. 1, 17 and 21 can be 11.1 % <!-- claim: joint_pass_worst_dev -->
too low.

## Provenance

**Mears, D. E. (1971), "Tests for Transport Limitations in Experimental
Catalytic Reactors", *Ind. Eng. Chem. Process Des. Develop.* 10(4), 541-547,
`doi:10.1021/i260040a020`**, on disk at
`~/papers/pymrm-gallery/Mears1971-tests-for-transport-limitations-IECPDD10-541.pdf`,
is the only document consulted.

Two traps the next reader should know:

- **The PDF opens with the tail of the *preceding* article** (a
  catalytic-cracking study discussing "the Voorhies (1945) relationship"; it
  looks like `B2.1`'s paper). The Mears article starts partway down page 1 of
  the file; identity was established from the title block on that page, the
  running head, and the ACS download stamp `article-pdf/10/4/541/`.
- **The text layer destroys exactly the load-bearing symbols**: the
  effectiveness factor extracts as a bare comma, eq. 23's `0.4` as a degree
  sign and `'4`, eq. 25's `5.3` as a degree sign and a dash. Every threshold
  was read off 300 dpi renders, the scan's *native* resolution (CCITT-G4
  bilevel at 300 ppi), so higher renders only interpolate.

**This paper is a review**, and several of its criteria "derived by the author"
are derived in two companion papers: Mears 1971a (*Chem. Eng. Sci.*, "in press"
in the reference list; the axial criterion) and Mears 1971b (*J. Catal.* **20**,
127; the interphase heat criterion eq. 14 and the interparticle radial criterion
eq. 23). Eqs. 17 and 21 carry no citation and are presented in the paper itself.
Neither companion was
consulted; the page audits the criteria exactly as the review states them,
which is also how the literature cites them.

## What the page does

1. **Checks the transcription against the paper's own identities**: 0.22 =
   1/sqrt(20), "four and a half times" = sqrt(20), Carberry's 0.1 = 2 x 0.15,
   eq. 15's Biot threshold 10 = 2 x 0.75/0.15, and the perturbation slope n/15
   that makes 0.75 the constant the paper says it rounded to 1.
2. **Audits each criterion at its own printed boundary against exact solves.**
   Eq. 17 is exact at first order (5 % to all digits). The isothermal
   intraparticle family is liberal by its own rounding: eq. 1 admits 6.47 % <!-- claim: eq1_dev_at_bound_n1 -->,
   eq. 3 from 6.29 % <!-- claim: eq3_dev_at_bound_n3 --> (n = 3) to
   6.79 % <!-- claim: eq3_dev_at_bound_n05 --> (n = 1/2). Eq. 9 admits more
   than 5 % even with the unrounded constant for gamma*beta in
   (0.2222 <!-- claim: eq9_nopower_window_lo -->,
   1.1586 <!-- claim: eq9_nopower_window_hi -->) at n = 1, gamma = 30, and in
   (0.900 <!-- claim: eq9_unsafe_window_n2_lo -->,
   2.216 <!-- claim: eq9_unsafe_window_n2_hi -->) at n = 2; Petersen's 13 at
   gamma*beta = n = 1 admits 37.8 % <!-- claim: petersen13_dev_gamma30 -->. The
   page's own repair, the capped bound Phi < 0.75/max(n, |n - gamma*beta|), admits
   at most 5.3 % <!-- claim: eq9_capped_worst --> over the paper's range |beta| up
   to 0.1, for orders 1, 2 and 3 at gamma = 30 and order 1 at gamma = 10 and 40.
   Eq. 21, scored with eta referred to the rate at surface conditions, admits 5.8 % <!-- claim: eq21_dev_surface_min --> to
   7.0 % <!-- claim: eq21_dev_surface_max --> for orders 1 and 2 and Bi_m from 1 to 100; it leaves
   the film loss out and must be paired with eq. 17, and with eq. 14 when there is a heat
   effect. Mears' axial criterion
   holds everywhere tested: 3.91 % <!-- claim: eq30_dev_X02 --> to
   4.95 % <!-- claim: eq30_dev_X099 --> at first order.
3. **Measures what stacking tolerances costs**: passing eqs. 1, 17 and 21
   simultaneously still admits 11.15 % <!-- claim: joint_pass_worst_dev --> for
   an isothermal first-order reaction, at an interior optimum Bi_m = 6.33 <!-- claim: joint_pass_worst_bim --> where
   two criteria bind at once.
4. **Scores a case with multiple steady states**, far outside the paper's range
   (beta = 0.6, gamma = 40): the isothermal eq. 1, used where it does not apply,
   passes stable states (at Lewis number 1) up to
   85 % <!-- claim: fold_stable_dev_below_ignition --> above the surface rate.
   The branch also has a deviation of
   3135 <!-- claim: eq1_fold_worst_certified_dev --> at Phi = 1, but that state
   is unstable (leading eigenvalue
   13.65 <!-- claim: eq1_fold_state_eigenvalue --> D_e/r_p^2 at Lewis number 1,
   first order) and cannot be measured. Eq. 9 admits 7.20 % <!-- claim: eq9_fold_worst_certified_dev -->
   there.

## Validation

No experiment: tier 6. The evidence: three routes to the headline number
(closed form, shooting, pymrm), whose largest gap is the pymrm grid error on
800 cells, 1.04e-7 <!-- claim: headline_three_route_spread -->; pymrm
against the shooting reference at eight threshold states (Dirichlet and film
surfaces, isothermal and Weisz-Hicks kinetics) at second order, worst
8.2e-8 <!-- claim: pymrm_vs_shooting_iso_n800 --> on 800 cells, with the
finest difference at least 1e3 times the round-off of eta; the pymrm
dispersion vessel (van Leer TVD by `ConvFluxTVD` and `newton`) against the
classical closed form, 7.11e-8 <!-- claim: pymrm_axial_vs_closed_form --> on
1600 cells; the two solvers of each discrete system (exact Jacobian and
`NumJac`; Newton and deferred correction) against each other; the paper's own
printed numbers reproduced from other printed numbers; and a break table in
which every claim but three structural identities has its own injected-defect
row that fails it.

## Corrections

- 2026-12-23: said "Eq. 21 fails structurally at low Biot number". Eq. 21 was
  scored against the rate at bulk conditions, a deviation it does not bound.
  Against the rate at surface conditions, the reading of the paper's eta that
  gives its printed form, its boundary admits 5.8 % <!-- claim: eq21_dev_surface_min --> to
  7.0 % <!-- claim: eq21_dev_surface_max --> for orders 1 and 2 and Bi_m from 1 to 100 and
  11.5 % <!-- claim: eq21_dev_surface_Bim03 --> at Bi_m = 0.3 (first order). It
  covers the pellet effect only and must be paired with eq. 17, and with eq. 14 when
  there is a heat effect.
- 2026-12-23: said that eq. 1's band certifies a deviation of 3135 and eq. 9's
  does not, "because its bound has shrunk below the ignited branch's reach". The
  state with that deviation is unstable
  and cannot be measured; the largest deviation of a stable state in eq. 1's
  band is 85 % <!-- claim: fold_stable_dev_below_ignition -->. The branch that
  comes close to eq. 9's band is the unstable one, and for stronger heat effects
  it lies inside that band (eta =
  183.3 <!-- claim: eq9_fold_unstable_eta_g60 --> at beta = 0.6, gamma = 60).
- 2026-12-23: the Reuse table offered the "Axial criterion at your conversion
  and order" for any order, but `axial_dev` used the second-order plug-flow
  result for every order other than 1. It now holds for every order n >= 1
  (4.82 % <!-- claim: eq32_dev_n3_X05 --> at n = 3, X = 0.5) and raises an error
  for n < 1.
- 2026-12-23: said the eq. 9 window at gamma = 30, n = 1 "depends mildly on
  both", and called the criterion "beyond repair" inside it. The window hardly
  moves with gamma (10 to 40) but moves with n: it is
  (0.900 <!-- claim: eq9_unsafe_window_n2_lo -->,
  2.216 <!-- claim: eq9_unsafe_window_n2_hi -->) at n = 2. The page now gives a
  capped bound that admits at most 5.3 % <!-- claim: eq9_capped_worst --> in the
  cases tested.
- 2026-12-23: said "Every criterion the paper prints is solved against exactly".
  Only the pellet, film and axial criteria are; the volume-change, radial and
  dilution criteria, eq. 13 and the thermal part of eqs. 21-22 are not.
- 2026-12-23: said the interphase criterion eq. 17 cites Mears 1971b. Only eqs. 14
  and 23 do; eq. 17 is presented in the paper itself (page 544).
- 2026-12-23: said Weisz and Hicks' eq. 12 is conservative for exothermic
  reactions "as the paper claims". The paper claims safety only for positive
  deviations, and below gamma*beta = 0.134 <!-- claim: eq12_safe_from_gb --> eq. 12
  admits more than 5 %.
- 2026-12-23: said that eq. 6 holds to about a percentage point beyond the
  stated 5 %. At gamma = 40, beta = 0.1 it admits
  6.9 % <!-- claim: eq6_devT_corner -->.
- 2026-11-01: said pymrm agrees with the shooting reference at the isothermal
  5 % states to 8.5e-08 on 800 cells at order 1.95. The shooting reference was
  integrated at rtol 1e-10, and the 5 % state root-found on it carried an error
  of 3.6e-9 in eta (reaction order 2), which both inflated the error and bent the
  order. With the reference at rtol 1e-12 the worst error is
  8.2e-8 <!-- claim: pymrm_vs_shooting_iso_n800 --> and the observed orders
  are 2 <!-- claim: pymrm_vs_shooting_iso_order -->, rounded, over all eight states.
- 2026-11-01: said B1.4's eta = 1.0483 at Phi = 1 (inhibited
  Langmuir-Hinshelwood rate) was reproduced by an independently written branch
  tracer. Both pages use the same shooting construction (series start, DOP853,
  stop at y = 1), so the agreement checks the two pages' bookkeeping, not the
  method.
- 2026-11-01: said a final cell maps every one of the 53 agreement metrics to
  the break row that moves it. The cell assigned labels; rows were run on 8 of
  the 53 metrics. Every claim except the three structural identities now has its own row, printed in the break table.
- 2026-12-27: the advice on how to screen a measurement left out the film test for heat
  (eq. 14), also for a reaction with a heat effect. A state can pass every test that the
  advice listed while its rate is 18.7 % <!-- claim: heat_film_gap_exo --> too high (first
  order, gamma = 20, beta = 0.01, Bi_m = 10, thermal Biot number 0.1); eq. 14 rejects it.
- 2026-12-27: said that each criterion claims a tolerance of 5 %, that Mears derives three
  of them in this paper, that all derivations are perturbation expansions and that one
  criterion has an exclusion zone. Eqs. 16, 18 and 28 state no tolerance, and eq. 27 uses the
  experimental error in the conversion; the paper presents, among others, eqs. 17 and 21 and takes others of Mears' own from two companion papers; some
  derivations take another route; eqs. 9 and 21 both have an exclusion zone.
- 2026-12-27: the title said "each transport-limit test". The volume-change, radial heat and
  dilution tests are stated on the page and not solved.
- 2026-12-27: said that the bounds scale linearly with the tolerance only at first order. Only
  the bound of eq. 17 does so exactly there; the pellet bounds do so only for a small tolerance.

## Files

```
index.py        the page source (jupytext percent format), paired with index.ipynb
index.ipynb     the executed notebook
model.py        rate laws, the shooting reference and threshold finder, the pymrm
                pellet, the film closed forms, the dispersion vessel
test_model.py   fast checks of model.py and two stored claims
meta.yaml       page metadata
agreement.json  the claims, format 2, written by the last cell
```

No `data/`: nothing is digitised, no CSV is shipped, and no other page's
dataset is loaded; three committed `B1.4` claims are read with `load_claims`
and printed beside this page's values.
