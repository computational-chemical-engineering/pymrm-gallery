# E2.1: Kunii–Levenspiel bubbling bed model

From Kunii, D. & Levenspiel, O., *Bubbling bed model for kinetic processes in
fluidized beds. Gas–solid mass and heat transfer and catalytic reactions*,
Ind. Eng. Chem. Process Des. Dev. **7**(4) 481–492 (1968).
[doi:10.1021/i260028a001](https://doi.org/10.1021/i260028a001)

Gas crosses a fluidized bed mostly in bubbles that hold almost no catalyst, so a
bed can convert less than a perfectly stirred tank with the same catalyst and
feed. Kunii and Levenspiel's 1968 model describes this with one fitted parameter,
the effective bubble diameter. **If the bubbles hold no catalyst, the model gives
a first-order reaction a conversion limit that is set by the bed and its gas
exchange and not by the catalyst: 99.1 % <!-- claim: ceiling_conversion_db37 -->
for the ozone bed of their worked example, with 3.7 cm bubbles.** With solids in
the bubbles there is no such limit: at 0.001 and 0.01 volumes of solids per volume
of bubble, the ends of the paper's range, that value is passed when the rate group
(rate constant times solids volume over gas flow) reaches
372 <!-- claim: limit_passed_Km_gb001 --> and
109 <!-- claim: limit_passed_Km_gb01 -->, far beyond the 8 at which the paper's
figure for this bed ends. This page reproduces the numbers of the three worked
examples, evaluates the paper's fast-reaction limit for that bed, and then puts
back the gas flow in the cloud and the emulsion that the model neglects.

- **Structures:** `S7` (multiphase coupling)
- **Runtime:** about 6 s
- **Tier:** 6. Nothing here is compared with a measurement.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the closed form (equations 2 to 57), `BubblingBed` (the three-region distributed model on pymrm operators) and `extended_exact` (its eigenmode solution) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata |
| `data/kunii_levenspiel_1968_appendix_values.csv` | the numbers the authors printed in their own three worked appendices, plus its provenance sidecar |

The CSV is also loaded cross-page by `E1.2`.

## The check the paper pays for

The paper prints **three worked appendices**, A for gas–solid mass transfer, B
for gas–solid heat transfer, C for catalytic conversion, each ending in a stated
result. Between them they exercise the main equations of the model, and none of them
requires digitising anything:

* appendix C's eight intermediates recomputed to 0.46 % <!-- claim: appendixC_max_dev --> worst case;
* appendix A's chain ending in `(Sh)_over-all = 0.045 Re − 0.0101` to 0.57 % <!-- claim: appendixA_max_dev -->;
* appendix B's `(Nu)_apparent = 0.070 + 0.051 Re` to 1.8 % <!-- claim: appendixB_max_dev -->.

## Identities, labelled as such

Three internal checks hold for any values of the four coefficients the paper
prints (`0.711`, `4.5`, `5.85`, `6.78`): the `K_r → 0` limit of equation 49, the
reactant balance of the distributed model, and the independence of `u_0` of the
fast-reaction limit. They catch a wrong *formula*, never a wrong *number*, and the notebook's
break table shows both halves: they stay inside their bounds under every
coefficient injection and fail on the formula defect each is built for (a
`gamma_e` off equation 15's closure, an exchange block that does not conserve the
reactant, a spurious `u_0` dependence in `K_bc`). The limit is blind to `gamma_c`
and `gamma_e` being swapped, since only their sum survives it.

## The distributed model, and its exact solution

Equations 48b and 48c freeze the cloud and the emulsion. `BubblingBed` puts their
convection back: bubble gas up at `u_0 − u_mf`, cloud and wake gas up with the
bubble, emulsion gas taking the rest, which is downward for this bed, and the two
ends coupled by the recirculation loop of the paper's figure 6. The problem is
linear, so it is one sparse solve per `K_m`:

* one `construct_convflux_upwind` operator per region on shape `(n, 1)`, embedded
  in the `(n, 3)` state with `kron`, because the regions enter at opposite ends;
* inlets `{"a": 0, "b": 1, "d": 1}` with the inlet values as two extra unknowns
  through `shapes_d`, and the two mixing equations as two extra rows;
* outlets `{"outflow": True}`, so the exit is the face value the operator
  transports, read with `compute_boundary_values`.

The same three linear ODEs are solved exactly by `extended_exact` through their
eigenmodes, each normalised at the end where it is largest. The pymrm exit
converges to it at first order; at 1600 cells its worst relative error in the
unconverted fraction, 8.4e-4 <!-- claim: extension_pymrm_vs_exact_n1600 -->, is at the
largest `K_m`, 8. The convection raises the unconverted fraction of the
appendix C bed (`u_0` = 13.2 cm/s, `d_b` = 3.7 cm) by
7.2 % <!-- claim: extension_min_change --> to 14.6 % <!-- claim: extension_max_change -->
for `K_m` = 0.5 to 8; with `d_b` = 5.0 cm at the same `u_0` the change is
+5.6 % <!-- claim: extension_db50_change_Km1 --> at `K_m` = 1 and
-2.0 % <!-- claim: extension_db50_change_Km8 --> at 8. For the 3.7 cm bed equation 54 can match it with one fitted
bubble size only at one `K_m`: the `d_b` it needs runs from
5.00 <!-- claim: equivalent_db_max --> cm at `K_m = 0.5` to
3.85 <!-- claim: equivalent_db_min --> cm at `K_m = 8`.

## Three printed slips in the appendices

**Appendix C** prints `u_0 = (6.6 + 9.9 + 13.2 + 20)/5 = 13.2 cm/sec`, four terms
divided by five. The result 13.2 is used in every later step and is confirmed by
the paper's own `u_b = 13.2 − 2.1 + 42.8 = 53.9`, so the value is not in doubt; a
term was dropped in typesetting. The legend of figure 9 lists a fifth velocity,
16.5 cm/s, and prints 12.3 where its own `u_0/u_mf` = 6.28 needs 13.2. The value 13.2 is used as printed.

**Appendix C** also prints `K_r = 1.32 𝒦_m/[(1 − 0.45)(34)] = 0.706 𝒦_m`. The
result needs 13.2, the value of `u_0`, so the decimal point is misplaced in the
numerator. The dataset stores the result 0.706.

**Appendix B** prints `(1 − ε_f)(u_0 + 5.8) = 8.70` where its own stated
`ε_mf = 0.50` and `u_br` give a smaller number. The printed final answer follows
from 8.70, so 8.70 is what the authors used; it corresponds to `ε_mf` =
0.447 <!-- claim: appendixB_emf_implied -->, and the stated value would move the
line by 10.6 % <!-- claim: appendixB_own_emf_shift -->.

## Read the equations off renders, not the text layer

This scan's text layer renders equations 49, 50 and 56 as loose fragments. Every
equation and every constant on this page was read from a 600 dpi `pdftoppm`
render.

## No experimental data, deliberately

The paper's measurements are in figures 3, 5, 7, 8 and 9, all scatter plots. On
figure 9, three velocity series against a common set of model curves, the markers
at low `𝒦_m` overlap into a solid mass in which individual centres cannot be
located, and the three glyphs are not reliably separable there either. The
extraction is staged for maintainer review under `queue_cases/E2.1/review/` and is
**not** on this page.

## The fast-reaction limit

The paper's equation 55 gives `𝒦_f` for very fast reaction. With no solids in the
bubbles (`γ_b = 0`, equation 56) it is

```
K_f_max = K_bc L_f/u_b = K_bc(d_b) (1 − ε_m) L_m / [(1 − ε_mf) u_br(d_b)]
```

without a rate constant, and at a fixed bubble size without `u_0`. For the
appendix C bed that is 99.13 % <!-- claim: ceiling_conversion_db37 --> conversion.
With `γ_b > 0` there is no limit, because `γ_b K_r` keeps growing: the same bed
passes that value at `K_m` = 372 <!-- claim: limit_passed_Km_gb001 --> for
`γ_b` = 0.001 and at 109 <!-- claim: limit_passed_Km_gb01 --> for `γ_b` = 0.01.
The paper ignores `γ_b` only for reactions that are slow enough, and says of equation 55 that it
"rarely applies" (p. 488).

## Corrections

- 2026-12-23: said that the bed cannot exceed 99.13 % "conversion, however active
  the catalyst" and that this follows from equation 49. The limit holds only without
  solids in the bubbles (`γ_b = 0`, equation 56). With `γ_b` = 0.001 to 0.01, the
  paper's range, equation 49 has no limit and passes that value.
- 2026-12-23: called it a ceiling "the paper never states". The paper prints the
  fast-reaction limit as equation 55 (p. 488); the page only evaluates it.
- 2026-12-23: said the scan's text layer turns `13.2 𝒦_m` into `1.32 𝒦_m`. The paper
  prints 1.32 (p. 491); it is a third printed slip.
- 2026-12-23: said that equations 27, 38 and 49 are the same continued fraction with
  `B_d`, `H_bc` or `K_r` in one place. That holds for equation 26a with `B_d`, apart
  from the factor `(Sh*)_t/(Sh*)_mf` on the bubble term; `H_bc` takes the place of
  `K_bc`, not of `K_r`.
- 2026-12-23: said `hydrodynamics` is reusable for any first-order process in a
  bubbling bed. It needs `u_br > u_mf/ε_mf` and a positive `γ_e`; the paper's own
  appendix B bed fails the first condition.
- 2026-12-23: said bed depth enters the conversion "only logarithmically". The
  unconverted fraction at the limit falls exponentially with depth.
- 2026-12-23: called equation 57 18.9 % <!-- claim: eq49_excess_over_eq57 -->
  "optimistic". The sign was reversed: equation 49 lies that much above
  equation 57, which predicts the lower conversion.
- 2026-12-23: presented the distributed model as "The extension the paper defers".
  That sentence of the paper is about upflow of emulsion gas; the page computes
  downflow, which the paper takes as comparatively small (equation 47c).
- 2026-12-23: said every coefficient follows from `d_b` and that the same `d_b` has to
  explain mass transfer, heat transfer and conversion. `γ_b` is an experimental
  estimate, `γ_c` and `γ_e` also need the wake ratio, and `d_b` was fitted to the
  data, with the same sizes for heat and mass transfer only for Kettenring's bed.
- 2026-12-23: said `u_br` is derived on `E1.2`. That page takes it as given.
- 2026-11-03: said the global mass balance of the distributed model closes to
  "8e-6" and that this residual "is first-order upwind truncation (observed order
  0.91, halving on every refinement)", that "check 6 measures grid error, not
  physics", and that the 0.711 transposition moved it by enlarging that
  truncation. The residual came from the zero-gradient outlets: the upwind flux
  carried an extrapolated outlet face value while the exit and the recirculated
  emulsion gas were read from the last cells. With `{"outflow": True}` outlets the
  balance closes to round-off on every grid and `K_m`, below 1e-10
  <!-- claim: mass_balance_dev -->; the zero-gradient construction is kept as a
  break row and leaves a gap of -8.1e-6 <!-- claim: mass_balance_zero_gradient_n2000 -->
  at 2000 cells and `K_m = 2`.
- 2026-11-03: said the extension's effect on the unconverted fraction is
  "comparable to moving d_b from 3.7 to 4.2 cm" and that "the fitted bubble size
  absorbs it". The bubble size at which equation 54 reproduces the extended exit is
  4.20 <!-- claim: equivalent_db_Km2 --> cm only at `K_m = 2`; it runs from
  5.00 <!-- claim: equivalent_db_max --> cm at `K_m = 0.5` to
  3.85 <!-- claim: equivalent_db_min --> cm at `K_m = 8`, so one fitted bubble size
  does not absorb it across figure 9. The 5.00 cm at `K_m = 0.5` reflects how weakly
  the unconverted fraction depends on `d_b` there.
- 2026-11-03: printed the extension at 1600 cells from the finite-volume solve:
  14.7 % <!-- claim: extension_pymrm_change_Km4_n1600 --> at `K_m = 4` and
  10.7 % <!-- claim: extension_pymrm_change_Km8_n1600 --> at `K_m = 8`, and 8.2 %
  <!-- claim: extension_paper_pymrm_change_Km8_n1600 --> at `K_m = 8` with the
  emulsion velocity of equations 5 and 7. The exact eigenmode route gives
  14.6 % <!-- claim: extension_exact_change_Km4 -->,
  10.6 % <!-- claim: extension_exact_change_Km8 --> and
  8.1 % <!-- claim: extension_paper_exact_change_Km8 -->; the earlier values carried the
  first-order error of the 1600-cell solve.
