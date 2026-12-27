# F2.6 Van 't Riet (1979): the sulfite method as a stirred-tank gas-liquid reactor

van 't Riet, K. (1979), "Review of measuring methods and results in nonviscous gas-liquid mass
transfer in stirred vessels", *Ind. Eng. Chem. Process Des. Dev.* 18(3), 357-364,
doi:10.1021/i260071a001.

The sulfite method measures the mass transfer coefficient k_L A of a stirred, gassed tank by letting
the absorbed oxygen react with dissolved sodium sulfite. Van 't Riet's 1979 review calls it "even
more restricted" than the other methods; its conclusions are that the reaction kinetics must be
established for each experiment and that the liquid represents only strong ionic solutions. This
page tests the first point with a textbook model, a liquid film coupled to a well-mixed tank. **When
the reaction is neither too slow nor too fast, the reading needs no conversion with a rate constant:
at the test condition the model reads k_L A to within 20 % for rate constants that span a factor of
55 <!-- claim: m1_tol20_W_T --> if the reaction is first order in oxygen, and a factor of 20 <!-- claim: m2_tol20_W_T -->
if it is second order.** Both widths rest on an assumed oxygen
diffusivity (2.0e-9 m²/s) and on the review's film coefficient of 4e-4 m/s, and whether an experiment
is inside the band depends on its rate constant, which the review does not print. If the reaction is
second order and the bulk holds 1 % of the saturation concentration, one reading of the review's "nil",
the experiment is outside the band: at the test condition the model then reads
3.2 <!-- claim: m2_nil01_phi_T --> times k_L A, and the reading should be converted, as the review says.

The test condition T is the geometric middle of the power range of eq. 9 (`2236 W/m³`), the review's
correlation for k_L A in strong ionic solutions, at the gas velocity of its Figure 4 sulfite line
(`4.7 cm/s`). The model is in Bird, Stewart and Lightfoot (2002, Examples 18.4-1 and 22.5-2), who also
note a region where the gas is absorbed as fast as by physical absorption into a gas-free liquid. For
a given reaction order and tolerance one group sets the width of the band, Al = k_L^2/(D k_L A). The
tolerances of `20` and `40 %` are the accuracy that the review prints for eq. 9, "accurate for 20-40%".
The review also prints that `5 %` glycerin reduces k_R by a factor of 25; "the shift fits" below means
that the band is at least that wide, and the reading then stays in the band only if k_R starts near its
upper edge (within a factor W/25).

- at the test condition (geometric middle of eq. 9's P/V range, Figure 4's Reith sulphite line,
  `k_L = 4e-4 m/s`) Al = 333.43 <!-- claim: Al_T -->; the band width W = k_hi/k_lo is
  54.548 <!-- claim: m1_tol20_W_T --> (first order) and 20.429 <!-- claim: m2_tol20_W_T -->
  (second order) at `20 %`, 292.18 <!-- claim: m1_tol40_W_T --> and
  175.26 <!-- claim: m2_tol40_W_T --> at `40 %`: the 25-fold shift fits in
  3 <!-- claim: fits_at_T_count --> of the four cases; the second-order `20 %` verdict at T
  reverses for a diffusivity below 1.5518e-09 <!-- claim: m2_tol20_D_flip_T --> m2/s (the first-order verdict
  holds up to 4.6178e-09 <!-- claim: m1_tol20_D_flip_T --> m2/s), or once k_L exceeds
  4.5411e-04 <!-- claim: m2_tol20_kL_flip_T --> m/s (the first-order verdict once k_L falls under the flip value 2.6324e-04 <!-- claim: m1_tol20_kL_flip_T --> m/s);
- over the box (`500` to `10,000 W/m³`, `0.45` to `4.7 cm/s`), Al runs from 116.85 <!-- claim: box_kL4e-4_Al_min --> to
  1521 <!-- claim: box_kL4e-4_Al_max -->, W at `20 %` from 20.684 <!-- claim: box_m1_tol20_kL4e-4_W_min -->
  to 240 <!-- claim: box_m1_tol20_kL4e-4_W_max --> (first order) and from
  9.7118 <!-- claim: box_m2_tol20_kL4e-4_W_min --> to 74.822 <!-- claim: box_m2_tol20_kL4e-4_W_max -->
  (second order); the shift fits on the whole box in 2 <!-- claim: fits_whole_box_count --> of
  the four cases (both at `40 %`), and at `20 %` on 0.97722 <!-- claim: box_m1_tol20_kL4e-4_frac_W_ge_25 -->
  and 0.49087 <!-- claim: box_m2_tol20_kL4e-4_frac_W_ge_25 --> of it (log-area shares);
- the review's "This implies that the reaction largely takes place in the boundary layer"
  depends on the order and on how small "nil" is: at u_b = `1 %` the film
  carries 0.031989 <!-- claim: box_m1_nil01_film_share_at_Al_max --> to
  0.29101 <!-- claim: box_m1_nil01_film_share_at_Al_min --> of the reaction for the first order
  (the implication fails) and 0.62338 <!-- claim: box_m2_nil01_film_share_at_Al_max --> to
  0.92285 <!-- claim: box_m2_nil01_film_share_at_Al_min --> for the second (it holds); at T the
  film carries half once the bulk falls below u_b = 0.0013211 <!-- claim: m1_film50_ub_T -->
  (first order) and 0.029182 <!-- claim: m2_film50_ub_T --> (second); at u_b = `0.1 %` the
  first-order film share at T is 0.56213 <!-- claim: m1_nil0p1_film_share_T -->, and at `5 %` the
  second-order share is 0.27975 <!-- claim: m2_nil05_film_share_T -->; where the film carries
  half, the method reads 1.5181 <!-- claim: m1_film50_phi_T --> and
  1.5699 <!-- claim: m2_film50_phi_T --> times the true k_L A, beyond the `40 %` band;
- what can flip the verdicts: at the review's ionic k_L floor (`1e-4 m/s`) the shift fits nowhere
  at `20 %` (W reaches only 17.266 <!-- claim: box_m1_tol20_kL1e-4_W_max --> and
  8.5519 <!-- claim: box_m2_tol20_kL1e-4_W_max -->); the whole box has W of at least 25 at `20 %`
  only for a diffusivity below 1.6184e-09 <!-- claim: box_m1_tol20_kL4e-4_D_all_W_ge_25 --> m2/s
  (first order) and 5.4384e-10 <!-- claim: box_m2_tol20_kL4e-4_D_all_W_ge_25 --> m2/s (second);
  surface renewal moves the first-order upper edge, in the film limit, to
  0.70451 <!-- claim: lim_m1_tol20_upper_edge_ratio_sr_over_film --> of the film-theory edge; the nil-bulk verdict flips with Al: for the first order the film
  carries most of the reaction at the nil point only below Al = 45.416 <!-- claim: nil_flip_Al_m1 -->,
  which the box reaches at the review's k_L floor at 1 <!-- claim: nil_film_majority_m1_kL_floor_count -->
  of its two corners, and for the second order only up to Al = 2764.6 <!-- claim: nil_flip_Al_m2 -->;
- the printed sulfite numbers: 100 g/L is 0.7934 <!-- claim: printed_na2so3_molar_100gL --> M,
  consistent with Figure 4's `0.79` M; "1 to 2 M" matches 10-100 g/L, taking sulfite as Na2SO3, only read as an ionic
  strength or a total ion molarity; the pseudo-m-th-order rate holds at the band edges (E_inf about
  17.529 <!-- claim: E_inf_10gL --> at `10 g/L`, under assumed C* and diffusivity ratio).

The assumed diffusivity is close to that in water; Kloeckner et al. (2013, J. Biol. Eng. 7, 28, Table 1) list `1.90e-9` in 0.5 M
and `1.69e-9 m2/s` in 1 M sodium sulfite at 25 °C, nearer to the values at which two of the verdicts change.

Only the kinetic part of "more restricted" is tested. The page does not say that any published
sulfite experiment sat inside or outside the band: for no sulfite experiment does the review print
k_R, catalyst level, partial pressure or temperature. The 25 is the effect of "5% glycerin" (Onken and Schalk), not the
uncertainty of k_R in a clean experiment. Ion effects on A and k_L, gas-phase depletion and
scale-up are not modelled.

## Corrections

- 2026-12-27: this file said: 'The review prints that the methods are "accurate for 20-40%"'. The review
  prints this (page 361) for eq. 9 and its other formulas, not for the methods of measuring k_L A.
- 2026-12-27: the page described `F3.3` as film enhancement with a nil bulk. `F3.3` is about the
  surface-renewal model.
- 2026-12-27: the Reuse section named only the new rate as the thing that is not used when
  `m1_route="pymrm"` is left out. A changed bulk balance is not used either.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: eq. 9 and Al, the closed form for m = 1, `FilmTank` (the film coupled to the tank
  as one bordered pymrm system), the root and Richardson helpers, and `SulfiteTank` (the studies
  over the box from one dictionary of constants).
- `test_model.py`: fast checks: pymrm against the closed form at m = 1, the oxygen balance, one
  check value, one stored claim.
- `data/vant-riet-1979-sulfite-statements.csv`: the review's sulfite sentences, verbatim, with
  pages (sidecar `.meta.yaml`).
- `data/check_values.csv`: independent values from a second route (no pymrm), asserted before
  the first claim.
- Eq. 9, k_L, the accuracy and the Figure 4 legend are loaded from page `A3.7`'s CSVs.

## Rebuilding

```
jupytext --sync index.py
python scripts/run_kernels.py pages/F2.6-stirred-tank-sulfite-reactor
```
