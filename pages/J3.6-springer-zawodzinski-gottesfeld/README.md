# J3.6: Springer, Zawodzinski and Gottesfeld (1991), water balance and resistance of a PEM fuel cell membrane

**With the electro-osmotic drag counted once, and one constant that the paper does not print
fitted to the water flux of its base case, the membrane equations of Springer, Zawodzinski
and Gottesfeld (1991) give the water flux that the printed gas humidities of the paper's second
operating case imply to about 2 <!-- claim: r8_gap_max_pct --> % (about 4 <!-- claim: r8_gap_round_max_pct --> % with the rounding of the printed inputs), and the membrane resistance of the base case with a deviation of -2.2 <!-- claim: r4_R_gap_pct --> %.**
Their model describes the water balance of a complete polymer electrolyte fuel cell, in which
the protons drag water from anode to cathode and part of it diffuses back. In their laboratory
they measured the water sorption, the water diffusion coefficient and the conductivity of the
membrane over a range of water contents; for the drag they measured two water contents and
assumed proportionality. At the base case (`0.5` A/cm², 80 °C) the printed net flux of `0.4` H₂O
per H₂ fixes the constant, the dry density over the equivalent weight, at 0.00169 <!-- claim: r4_cf_star --> mol/cm³; the
resistance is then 0.279 <!-- claim: r4_R_star --> Ω cm² against the printed `0.285`, and the cause of this gap is not
established. The flux of the second case is not printed and follows from the two printed gas
humidities by the paper's flow balances; the membrane value differs from that of the anode humidity
by +0.4 <!-- claim: r8_gap_xw1_pct --> % with the paper's formula for the anode gas as printed (Eq. 14) and by -1.7 <!-- claim: r8_gap_xw1_int_pct --> % with the
integral of the differential equation of that gas (Eq. 11), and the test of the constant is mild,
because the drag dominates there.

T. E. Springer, T. A. Zawodzinski and S. Gottesfeld, "Polymer electrolyte fuel cell model",
*J. Electrochem. Soc.* **138**, 2334-2342 (1991), doi:10.1149/1.2085971. The membrane is solved
from the paper's Eqs. 16 to 18 and 22 to 26 with the printed interface water fractions
`x_w2 = 0.1013` and `x_w3 = 0.2327` of Table I as boundary data. The electrodes (their porosity is
not printed) and the polarisation curves are not rebuilt and not judged.

## Findings

- Read literally, Eqs. 23 and 24 count the factor `lambda/22` twice (Eq. 18 already holds it;
  p. 2340 gives `n_drag = 1.59` at `lambda = 14`). Then a rising profile needs alpha below the
  drag at the anode face, 0.2262 <!-- claim: r5_literal_bound -->, for any `rho_dry/M_m`: a
  scan of `c_f` from `1e-4` to `1e-2` mol/cm3 finds 0 <!-- claim: r5_literal_n_roots --> roots of `alpha = 0.4`.
- With the drag counted once, `alpha = 0.4` needs `rho_dry/M_m` =
  0.0016942 <!-- claim: r4_cf_star --> mol/cm3 (not printed; a dry density of
  1.8636 <!-- claim: r4_rhodry_star --> g/cm3 at an assumed equivalent weight of `1100`).
  There `R_mem` = 0.27875 <!-- claim: r4_R_star --> Ohm cm2 from Eq. 26 on the dry coordinate,
  -2.19 <!-- claim: r4_R_gap_pct --> % against the printed `0.285`, which is
  -12.5 <!-- claim: r4_R_hu --> half-units of its last digit. Over the printed half-unit band
  of alpha (`0.35` to `0.45`) it stays between 0.27718 <!-- claim: r4_R_band_lo --> and
  0.28048 <!-- claim: r4_R_band_hi -->; with the band ends, the four roundings of the interface fractions and the printed inlet
  fraction `0.1558`, it stays below `0.285` in 7 <!-- claim: r4_sens_n_below --> cases out of `7`.
- The thickness `0.0175` cm can be read in two other ways. If the current path is stretched by
  `(1 + s lambda)` over that dry thickness, `R_mem` = 0.30470 <!-- claim: r6_R_swollen_star -->. If it is the wet thickness, the
  dry extent is 0.0158 <!-- claim: r6_dry_extent_wet --> cm and `R_mem` = 0.2757 <!-- claim: r6_R_wet -->. None of the three readings gives `0.285`.
- The paper's resistance at full hydration, `0.13` Ohm cm2 (p. 2339), agrees with the dry
  coordinate and not with the stretched path: at that condition (Fig. 6, `0.1` A/cm2) the model gives 0.1286 <!-- claim: r7_full_R_dry_nu4 --> to
  0.1311 <!-- claim: r7_full_R_dry_nu1 --> against 0.1534 <!-- claim: r7_full_R_stretched_nu4 --> to 0.1559 <!-- claim: r7_full_R_stretched_nu1 -->. It does not test the wet thickness.
- Second operating case (p. 2338: humidifiers at `105` and `20` °C, `nu_O = 8.4`): the printed relative
  humidities `0.914` and `0.930` give alpha = 2.1370 <!-- claim: r8_alpha_xw1 --> (Eq. 8) and 2.1446 <!-- claim: r8_alpha_xw4 --> (Eq. 7). The membrane,
  with the constant from Table I and nothing refitted, gives 2.1460 <!-- claim: r8_alpha_mem -->, and 2.1225 <!-- claim: r8_alpha_lo --> to
  2.1696 <!-- claim: r8_alpha_hi --> over the rounding of the anode humidity, `x_w1`, `x_w2` and `x_liq,3` (the rounding of Table I's alpha, which enters through the constant, is not included). The anode drop of Eq. 14, scaled from Table I,
  matters: without it the value is 2.1833 <!-- claim: r8_alpha_nodrop -->. Eq. 14 is used as printed. The integral of Eq. 11
  has a factor `1 + alpha` in the exponent; with it the value is 2.1002 <!-- claim: r8_alpha_mem_int -->,
  -1.7 <!-- claim: r8_gap_xw1_int_pct --> % against Eq. 8 and -2.1 <!-- claim: r8_gap_xw4_int_pct --> % against Eq. 7.
  Over the same rounding this form gives 2.0546 <!-- claim: r8_alpha_int_lo --> to 2.1465 <!-- claim: r8_alpha_int_hi -->. With either form the range contains both
  gas-side values, so this case does not decide between the two forms.
  The test is mild, because drag dominates: fitted to
  the second case alone, the constant would be 0.001699 <!-- claim: r8_cf_xw4 --> to 0.001730 <!-- claim: r8_cf_xw1 --> mol/cm3
  with Eq. 14 as printed and 0.001522 <!-- claim: r8_cf_xw4_int --> to 0.001553 <!-- claim: r8_cf_xw1_int --> mol/cm3 with the integral.
- The gas side of Table I closes on alpha: Eqs. 7 and 8 back-solved from `x_w1`, `x_w4` and
  `x_O4` give 0.3993 <!-- claim: r2_alpha_xw1 -->, 0.3980 <!-- claim: r2_alpha_xw4 --> and
  0.3968 <!-- claim: r2_alpha_xO4 -->. Eq. 27 gives `V_cell` = 0.66844 <!-- claim: r7_vcell_xliq077 -->
  V with the printed `R_mem = 0.285` and `x_liq,4 = 0.077`, 0.88 <!-- claim: r7_vcell_hu --> half-units from `0.668`.
- Eq. 15's `P_sat/P` = 0.155642 <!-- claim: r1_xsat_80C --> is -3.16 <!-- claim: r1_xsat_hu --> half-units from Table I's `0.1558`, inside the 3.27 <!-- claim: r1_xsat_allow_hu --> that rounding of its coefficients allows,
  and Fig. 3 confirms Eq. 21, not Eq. 20 (Eq. 21's 2.4252 <!-- claim: r1_Dratio3 --> at
  `lambda = 3` is 0.10 <!-- claim: r1_fig3_dev --> reading errors from the read peak).

## Things to know before reusing this

- `rho_dry/M_m` is not printed: the list of symbols (p. 2341) gives `M_m` and `rho` without values, Table I and Eqs. 19 to 26 give none, and the paper's one equivalent weight, `1155` (p. 2337), is that of Yeo and Eisenberg's Nafion. Any value used with this model is an assumption or a fit.
- Eq. 22 holds only for `lambda > 4`, and the model raises an error at or below `4`. The paper's table
  for lower values is not printed, but Fig. 3 draws `D_lambda` at 30 °C down to `lambda = 2`, so a drying
  anode can be run from a figure read. This page does not do that.
- Eq. 18, the drag proportional to `lambda`, is an assumption of the paper (p. 2336).
- As printed, Eq. 12 lacks a factor `0.5` in its nitrogen term, Eq. 13 has `D_ON` where Eq. 9 gives `D_wO`, and Eq. 14 is printed without the factor `1 + alpha` in its exponent that the integral of Eq. 11 has. The printed signs of Eqs. 12 and 13 hold from interface 3 to 4. Table I's `x_O3` and `x_w3` do not follow from the repaired rows.
- Fig. 4's caption (`nu_H = 1` at `1` A/cm2) contradicts the text, "The J = 0.5 A/cm² curve, corresponding to the values of Table I" (p. 2338). Eq. 8 sides with the text: at `nu_H = 2` Table I's `x_w1` gives alpha = 0.256 <!-- claim: r2_alpha_xw1_nuH2 -->, not `0.4`. The model's midpoint is 0.84 <!-- claim: r4_fig4_dev --> reading errors from that curve.
- The gas constant of Eq. 27 is not printed; the page uses `8.314` J/(mol K).

## Corrections

- 2026-12-23: said that the solve refuses a profile below `lambda = 4`. The solver had no such check and returned a
  result without a message; it now raises a `ValueError`.
- 2026-12-23: called 0.30470 <!-- claim: r6_R_swollen_star --> Ohm cm2 the resistance for a wet thickness of `0.0175` cm, and said that the dry and
  the wet reading bracket the printed `0.285`. That number belongs to a dry thickness of `0.0175` cm with a stretched
  current path. A wet thickness gives 0.2757 <!-- claim: r6_R_wet -->, so dry and wet do not bracket `0.285`.
- 2026-12-23: gave the position of `0.285` between the dry coordinate and the stretched path as if both were open. The paper's
  `0.13` Ohm cm2 at full hydration (p. 2339) speaks against the stretched path.
- 2026-12-23: said that high-current cases with a drying anode cannot be run from the paper. The table of `D_lambda` below
  `lambda = 4` is not printed, but Fig. 3 (p. 2337) draws the curve down to `lambda = 2`.
- 2026-12-23: called this the first water-management model of a polymer electrolyte fuel cell, with four properties measured
  as functions of the water content. The paper names earlier models (p. 2334). It says there that all four are measured as
  functions of water content, but for the drag it measured two water contents and assumed proportionality (p. 2336).
- 2026-12-23: said that everything outside Table I is figures and that `x_liq,4` is the only printed liquid fraction. The text of
  p. 2338 prints a second operating case, with `x_liq,3 = 0.0035`.
- 2026-12-23: said that `solve_alpha` returns `c_f` and that `Membrane` takes any interface water contents. It returns the
  object, whose property `c_f` holds the constant, and Eq. 22 needs water contents above `4`.
- 2026-12-26: said "give the water flux that the printed gas humidities of the paper's second operating case imply with a deviation of +0.4 %". That value holds with Eq. 14 as printed. The integral of Eq. 11 has a factor `1 + alpha` in the exponent that Eq. 14 lacks, and with it the deviation is -1.7 <!-- claim: r8_gap_xw1_int_pct --> %. The opening gives a deviation of about 2 <!-- claim: r8_gap_max_pct --> %, which holds with either form at the printed values.
- 2026-12-26: advised "For the electrodes add Eq. 14". Eq. 14 is printed without the factor `1 + alpha` in its exponent; the advice now gives the integral of Eq. 11.
- 2026-12-26: gave the advice on `solve_alpha(alpha)` with no condition on the target. A target on the wrong side of the anode drag has no positive constant, and the solve then failed to converge or returned a negative one without a message; `solve_alpha` now raises a `ValueError` for it.
- 2026-12-26: advised coupling to the gas channels "as `low_current` in this notebook does". That function searches alpha from 3 to 6, for the low-current case of Fig. 6. At Table I's condition it finds no root there; a scan from 0 to 1 with 24 intervals finds one.
- 2026-12-26: listed `J3.2` as a related page. It has no page.
