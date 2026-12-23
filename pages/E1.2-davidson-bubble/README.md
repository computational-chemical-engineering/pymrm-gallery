# E1.2: The Davidson bubble

**For a spherical bubble in Davidson's picture, the cloud around it and the gas
that flows through it follow from one flow field, so the `3` in Kunii and
Levenspiel's equation 9 and the `4.5` that opens their equation 10 are not
independent constants.** Kunii and Levenspiel's bubbling bed model takes one
bubble size and computes from it, for a given bed, how fast a bubble rises, how
thick a layer of emulsion its own gas circulates through (the **cloud**), and how
much gas percolates **through** it. This page solves the pressure field around the
bubble once with pymrm and gets the last two from it; the rise velocity is taken
as given. The `4.5` holds at every rise velocity, but the cloud exists only if the
bubble rises faster than the gas in the emulsion, both measured relative to the
particles, which the bubble of the paper's appendix B does not (ratio
0.79 <!-- claim: ubr_over_uf_B -->). Nothing here is compared with a measurement.

- **Structures:** `S3` (1D steady BVP)
- **Runtime:** about 10 s
- **Tier:** 6. Nothing here is compared with a measurement.

## Sources, and the distinction that matters

**Kunii, D. & Levenspiel, O.**, *Bubbling bed model for kinetic processes in
fluidized beds*, Ind. Eng. Chem. Process Des. Dev. **7**(4) 481–492 (1968),
[doi:10.1021/i260028a001](https://doi.org/10.1021/i260028a001), **the source of
every equation and number the page computes with.** Two more papers are cited for
comparison only: Kato and Wen (1969, journal page 1355) and Sit and Grace (1981,
journal page 333). Kunii and Levenspiel's paper prints the results as its equations 3, 9, 10, 11 and 17 and, what makes
the reprint carry the case, *evaluates* each of them with the arithmetic shown and
the answer printed in three worked appendices.

**The attribution, at its actual strength.** The name Davidson appears in the body
of that paper exactly **once**: on journal page 490, inside a parenthesis listing
the model's simplifying assumptions: *"many simplifying assumptions were made in
developing this model (the Davidson bubble, bed with single size of bubbles,
…)"*. That is the whole of it. There is **no** Davidson & Harrison entry in their
literature cited (journal page 492), where `Davidson, J. F.` appears only as a
co-author of Orcutt, Davidson & Pigford (1958); equations 3 and 9 and the `0.711`
carry no citation at all; and every derivation is deferred to a companion paper
(Kunii & Levenspiel, *I&EC Fundamentals* **7** 446, 1968b) that is not on disk.

The monograph usually named as the origin of these results was **not consulted**
and is the source of nothing here, and even the knowledge that it is the usual
citation is general background rather than something traced to a document read for
this page, so its bibliographic detail is deliberately absent from the metadata.
**The derivation on the page is done here from scratch.**

The slug is `davidson-bubble`, not `davidson-harrison-bubble`: nothing read here
attributes the model to two authors.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | `DavidsonBubble`, the pymrm solve of both potentials, and the trajectory route to the cloud radius |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata |

**No `data/` directory.** The printed appendix numbers this page checks against
are already transcribed, sidecar and all, in
`pages/E2.1-kunii-levenspiel-bubbling-bed/data/`, and are loaded **cross-page**
with `load_data(..., page="E2.1-kunii-levenspiel-bubbling-bed")`. One
transcription in the repository, no chance of two copies drifting. Every row used
was re-read here on a 600 dpi render before use. **This page must be integrated
while `E2.1` remains published.**

## The model in one paragraph

In the frame of the bubble, the solids stream down past it at `u_br` in inviscid
potential flow, and the interstitial gas percolates through those solids at
`u_f = u_mf/eps_mf` by Darcy's law. The bubble contains gas of negligible
viscosity and weight, so its surface is at **uniform pressure**. Both the solids
potential and the gas potential are then harmonic with the same `cos(theta)`
angular dependence, so both reduce to the **same 1D radial ODE**

```
(1/r^nu) d/dr( r^nu dh/dr ) - nu h / r^2 = 0
```

with `nu = 2` for a spherical bubble and `nu = 1` for the 2-D one. One operator,
two boundary conditions at `r = R`: `h = 0` for the gas (uniform pressure),
`dh/dr = 0` for the solids (nothing crosses). The problem is linear: one sparse
solve per potential.

## Validation

**Route 1: worked examples with printed intermediates.** All three of Kunii and
Levenspiel's appendices evaluate one of these quantities with the arithmetic
shown. Appendix C's `gamma_c` line is a fully substituted evaluation of
**equation 9** with a printed answer. **But these values are already published on
`E2.1`, from the one shared transcription this page loads cross-page.** They are
the same reading checked twice, not independent corroboration.

**Route 2: an internal identity.** The through-flow computed from the numerical
field **rebuilds the `4.5`** that opens equations 10 and 11. That constant is never
an input; it falls out of `-f'(R) = 3 u_f` and a hemisphere integral. The closed
form derived on the page gives the same number; the solve shows that the discrete
operator reproduces it, to its discretisation error.

| check | result |
| --- | --- |
| through-flow coefficient vs 4.5, n = 1600 | 1.1e-6 <!-- claim: throughflow_coefficient_rel --> |
| cloud radius vs the closed form, n = 1600, fraction of R | 7.2e-8 <!-- claim: Rc_rel_error_n1600 --> |
| observed order of the field error | within [1.95, 2.05] <!-- claim: grid_order_observed --> |
| far field: R_c moved by extending the domain from 20 R to 400 R | below 1e-9 <!-- claim: far_field_robin_shift_Rc --> |
| cloud radius, zero of W vs trajectory bisection | below 1e-10 <!-- claim: Rc_two_routes_rel --> |
| R_c/R limits, u_br/u_f from 1.001 to 1000 | 5.3e-7 <!-- claim: limit_worst_rel --> |
| 2-D cloud vs its own closed form | 3.9e-8 <!-- claim: cloud_2d_rel_error --> |
| `K_bc`, `H_bc` rebuilt vs printed (E2.1's numbers), worst | 0.43 <!-- claim: Kbc_Hbc_worst_pct --> per cent |
| printed appendix values (E2.1's numbers), worst | 1.06 <!-- claim: appendix_worst_pct --> per cent |

**Two reported numbers are weaker than they look, and the break table says how
much.** The discrete integral identity is an *algebraic* identity, the
volume-weighted sum of the discrete residuals, and it telescopes for any
consistent operator with any boundary data. It catches a geometry index in
`construct_div` or a sink coefficient that differs from the model's `nu`, and
nothing else: it stays at round-off under the four boundary-condition defects,
including a mis-signed outer condition that ruins the field. `R_c/R` is blind to
the two far-field defects that rescale both potentials together. **If you copy
this skeleton, watch the through-flow line, not the conservation line.**

## The finding worth carrying forward

`V_c/V_b = 3/(u_br/u_f - 1)` has a **pole**, not a zero. Below `u_br = u_f` there
is no cloud at all and equation 9 returns a negative number.

**Appendix B of the source paper is on the wrong side of that threshold.** Its
printed `d_b`, `u_mf` and `eps_mf` give `u_br/u_f` = 0.787 <!-- claim: ubr_over_uf_B -->
and `V_c/V_b` = -14.1 <!-- claim: Vc_over_Vb_eq9_B -->. Appendix B is a
heat-transfer example that needs `gamma_b` and `H_bc` and never evaluates
equation 9, so its printed numbers do not change. The bubble there would have to
exceed 0.81 <!-- claim: db_threshold_B --> cm for a cloud to exist. The paper's own
number for a fast bubble, `u_b > 5 u_mf` (journal page 482), does not protect
equation 9: `u_b` contains `u_0 - u_mf`, equation 9 only `u_br`. The condition for equation 9
is `u_br > u_mf/eps_mf`. With appendix B's `u_b = u_0 + 5.74` <!-- claim: ub_minus_u0_B -->
(equation 3; appendix B prints `u_0 + 5.8`, journal page 491) the paper's criterion
is met from `u_0` = 44.3 <!-- claim: u0_fast_B --> cm/s, and equation 9 stays
negative.
The verdict is robust to the one appendix-B number in doubt: `E2.1` records that
its printed `(1-eps_f)(u_0 + 5.8)` implies `eps_mf` = 0.447 <!-- claim: emf_implied_B -->
rather than the stated value, which moves `u_br/u_f` down to
0.704 <!-- claim: ubr_over_uf_B_implied -->, and nothing below `eps_mf` =
0.635 <!-- claim: emf_needed_B --> gives that bed a cloud.

The through-flow has no such threshold: `u_br` never enters the gas potential, so
in this model the `4.5` holds on both sides of it while the `3` does not. The
threshold is not new: Kato and Wen (1969, eq. 3, journal page 1355; page `E2.2`)
print the cloud radius as Davidson's with `u_b >= u_mf/eps_mf` (their `u_b` is this
page's `u_br`, without `u_0 - u_mf`) and say their model does not apply below it.
The `4.5` belongs to Davidson's picture, a sphere at uniform pressure. Sit and
Grace (1981, eq. 2, journal page 333; page `E1.4`) take `U_mf/4` per unit bubble
surface from Murray's analysis. This page's through-flow per unit surface is the
`4.5` times `V_b/S = d_b/6`, that is `4.5/6 = 3/4` of `u_mf`, three times as
large.

## The reusable trick

Only two radial modes exist, `h = A r` and `h = B r^-nu`, and the combination

```
dh/dr + (nu/r) h = (nu+1) A
```

is satisfied **exactly by both**. Imposing it as a Robin condition at a finite
outer radius pins the far field without truncating the decaying mode. What moving
the outer radius still changes is the discretisation of the outer cells, and the
page measures it.

## What this page is not

It is not `E2.1`. That page takes `u_br`, `V_c/V_b` and `K_bc` as **inputs** and
builds the bubbling-bed reactor model (`S7`) on them; it never solves a flow
field. This page is the `S3` hydrodynamic result those inputs come from.

## Corrections

- 2026-11-02: said the `R_c/R` limits hold "over seven decades" of `u_br/u_f`.
  The seven values run from 1.001 to 1000: three decades of `u_br/u_f`, six of
  `u_br/u_f - 1`.
- 2026-11-02: gave the through-flow coefficient as "1.1e-6". That number is its
  relative error against 4.5, not the coefficient, which is 4.5 to that error
  <!-- claim: throughflow_coefficient_rel -->.
- 2026-11-02: called the 1.2e-14 agreement between the cloud radius from the zero
  of `W` and from trajectory bisection "machine precision". Both routes
  interpolated `W` with the same cubic spline, and 45 halvings of the bracket
  resolve the radius to about 3e-14 of it, so the number measured the bisection.
  With the zero now read from the face values and the trajectories run through
  splines, the gap is below 1e-10 <!-- claim: Rc_two_routes_rel -->.
- 2026-11-02: said the integral identity "reads better than baseline under a
  wrong-but-consistent `nu` that makes the coefficient 77 % wrong". That row
  solved the correct two-dimensional problem and divided its through-flow per unit
  length by a sphere's volume, a dimensionally inconsistent ratio, and evaluated
  the identity with the same `nu`. A two-dimensional operator inside the
  three-dimensional model moves the coefficient, and the identity, evaluated with
  the model's `nu`, catches it.
- 2026-11-02: said the through-flow coefficient is "the only one of these numbers
  that catches every defect". The field error against the closed form also moved
  on every defect of the table; the coefficient is the one that needs no closed
  form.

- 2026-12-23: said the paper says equation 9 is for beds with fast rising bubbles
  "without saying how fast is fast". The paper prints a number for a fast bubble,
  `u_b > 5 u_mf` (journal page 482). It does not protect equation 9, because `u_b`
  contains `u_0 - u_mf` and equation 9 only `u_br`: with appendix B's
  `u_b = u_0 + 5.74` <!-- claim: ub_minus_u0_B --> (equation 3; appendix B prints
  `u_0 + 5.8`) it is met from `u_0` = 44.3 <!-- claim: u0_fast_B --> cm/s, and
  equation 9 stays negative.
- 2026-12-23: titled the right panel of the cloud-size figure "and it is the most
  $d_b$-sensitive thing in the model". The page computes no such comparison, and an
  independent calculation of the `d_b` exponents of `V_c/V_b`, `K_bc` and `K_ce`
  for beds A and C finds the cloud volume the least sensitive of the three.
- 2026-12-23: said the two-dimensional bubble has "so a larger cloud at the same
  velocity ratio". The cloud radius is larger, but the cloud volume per bubble
  volume is smaller: 0.218 <!-- claim: Vc_over_Vb_2d_C --> against
  0.326 <!-- claim: Vc_over_Vb_3d_C --> for appendix C's bed.
- 2026-12-23: gave the operator as the shape of problems such as "flow past a drop"
  and said its two conditions "are the two limiting cases those problems
  interpolate between". Creeping flow past a drop or a solid sphere does not obey
  Laplace's equation and is not covered; the class serves Laplace problems such as
  a conducting sphere or an inclusion in a uniform field.
- 2026-12-23: described the cloud as "how much emulsion it drags round with it as a
  cloud". In this model the solids stream through the cloud; the cloud is the
  emulsion that bubble gas flows through, and what a bubble drags is the wake.
- 2026-12-23: said the cloud "is the only place fresh bubble gas meets catalyst
  before it has to diffuse into the emulsion". In Kunii and Levenspiel's reactor
  model that gas also meets the solids of the wake and a few dispersed in the
  bubble (their equations 16 and 17).
- 2026-12-23: called the cloud volume and the interchange coefficient "two
  consecutive equations that are stated, never derived, and turn out to be one
  flow field read twice". The paper refers the derivations to a companion paper;
  only the convective term of the interchange coefficient is the same field as the
  cloud, the rest of it is the penetration-theory term.
- 2026-12-23: said the model's solution "is the whole of the single-bubble
  theory". It is Davidson's picture of the bubble; the `4.5` belongs to
  Davidson's picture, and Sit and Grace (1981) take a smaller
  through-flow from Murray's analysis.
- 2026-12-23: said "Nothing in the paper is wrong" about appendix B. Appendix B
  never evaluates equation 9, so its printed numbers do not change; the page
  separately records one printed value of appendix B that it doubts.
- 2026-12-23: said "A boundary-sign error is the kind of mistake the identity is
  built to catch". A sign error in the outer boundary condition leaves the
  identity at round-off.
- 2026-12-23: said "Every bubbling fluidised-bed reactor model starts from three
  numbers about one bubble". Kunii and Levenspiel's model starts from one, the
  bubble size, and computes these three from it (journal page 482); other
  bubbling-bed models were not checked.
- 2026-12-23: said the two constants are "usually quoted together as though they
  had the same standing" and that "Photographs of bubbles and clouds mostly come
  from two-dimensional beds". Neither is supported by a source read for the page.
