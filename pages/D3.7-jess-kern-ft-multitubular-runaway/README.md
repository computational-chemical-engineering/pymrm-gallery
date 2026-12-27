# D3.7 Fixed-bed FT (ARGE-type): the runaway limit of a cooled iron-catalyst tube

Jess, A. and Kern, C. (2009), *Chem. Eng. Technol.* 32(8), 1164-1175, doi:10.1002/ceat.200900131.
Pellet diffusivity: Post, M. F. M., van 't Hoog, A. C., Minderhoud, J. K. and Sie, S. T. (1989),
*AIChE J.* 35(7), 1107-1114, doi:10.1002/aic.690350706.

**For the Fischer-Tropsch tube of Jess and Kern (2009), the one-dimensional model puts the runaway
limit only about 3 <!-- claim: r3_gap_K --> K higher than the two-dimensional one, not the 8 K that the paper prints.**
Rebuilt from the paper's equations and its Table 1, with the heats of reaction taken per mole of H₂ and the
wall term of the 1-D heat balance as a loss, the limits of the cooling temperature are
249 <!-- claim: r3_TC2D_450_C --> °C (2-D) and 252 <!-- claim: r3_TC1D_450_C --> °C (1-D), taken where the
axial maximum reaches 450 °C; the paper's own Fig. 8, read in the same way, gives the same
difference. Its text gives 247 and 255 °C. The operating point, 224 °C, is set by the allowed maximum
of 250 °C and lies more than 20 K below both limits, while the paper calls the reactor very sensitive
above about 245 °C. Nothing here is compared with measured reactor temperatures.

The page rebuilds the 2-D and the 1-D pseudo-homogeneous model of one tube on an iron catalyst (p. 1170
prints the two limits) and finds:

- the operating point is reproduced: 2-D axial maximum 250.0 <!-- claim: r1_T2D_Tmax_ax_C --> C,
  CO conversion 0.31475 <!-- claim: r1_T2D_XCO -->. Of the 8 printed numbers checked at this point,
  6 <!-- claim: r1_n_within --> lie within half a unit of their last digit. The misses are the 1-D
  conversion, -1.026 <!-- claim: r1_X1D_halfunits --> half-units from its printed value with
  R = 8.314 <!-- claim: c_R --> J/(mol K) (not printed; -0.53 <!-- claim: r1_X1D_halfunits_R83145 --> with 8.3145 <!-- claim: c_R_5digit -->,
  inside), and the CO conversion printed as 32 <!-- claim: r1_printed_XCO_224_pct --> % (p. 1170 also prints it as
  "31.5 %", which the 2-D model meets);
- with the axial maximum at 450 C as the criterion the gap is 3.24 <!-- claim: r3_gap_K --> K, against
  3.26 <!-- claim: r3_fig8_gap_K --> K in Fig. 8 of the paper read at that ceiling. Both limits sit
  0.45 <!-- claim: r3_TC2D_minus_fig8_K --> and 0.43 <!-- claim: r3_TC1D_minus_fig8_K --> K above
  Fig. 8's crossings, outside its reading error; the page does not name the cause;
- Fig. 8 marks T_ignition by two dotted tangents on its 1-D curve that meet at
  250.79 <!-- claim: r3_fig8_tangent_1D_C --> C, 4.21 <!-- claim: r3_255_minus_fig8_tangent_K --> K below
  the figure's own 255 C label. The same construction, with the figure's slopes, on the model's curves
  gives 251.48 <!-- claim: r3_TC1D_tangent_C --> C (1-D) and 248.01 <!-- claim: r3_TC2D_tangent_C --> C
  (2-D), a gap of 3.5 <!-- claim: r3_gap_tangent_K --> K. The printed 247 C lies below the model's 2-D limit
  on both definitions;
- the printed 255 C needs a 1-D coefficient 1.0542 <!-- claim: r3_U255_over_Uoverall --> times eq 27's value;
- most of the gap is the lumping in eq 27: with a Biot-corrected coefficient (Biot number of the inner
  wall coefficient alone) the 1-D limit is 249.62 <!-- claim: r4_TC1D_Ubi_C --> C, 2.6 <!-- claim: r4_gap_from_lumping_K --> K
  lower; with the Biot number of the wall coefficient $h_w$, through which the 2-D bed loses its heat, it is
  250.29 <!-- claim: r4_TC1D_Ubw_C --> C, 1.9 <!-- claim: r4_gap_from_lumping_Ubw_K --> K lower;
- the 2-D limit moves by 2.167 <!-- claim: r4_S_lam_K_per_10pct --> K per 10 <!-- claim: r4_sens_unit_pct --> % in
  the radial conductivity and 1.855 <!-- claim: r4_S_aint_K_per_10pct --> K per 10 <!-- claim: r4_sens_unit_pct --> %
  in the inner wall coefficient; divided by the first slope the gap is
  14.9 <!-- claim: r4_gap_in_lam_pct --> % of the conductivity, a linear estimate;
- Post et al.'s pellet diffusivity is per volume of catalyst bed and Jess and Kern's per volume of
  pellet. On one basis, with the pellet density implied by eqs 5, 8, 11 and 13
  (1460 <!-- claim: c_rho_p_240C --> kg/m3 at 240 C, inferred, not printed), the two agree within the range
  Post et al. estimate. The remaining difference, as a constant factor on the rates, raises the 2-D limit to
  251.89 <!-- claim: r5_pellet_TC2D_C --> C, by 2.9 <!-- claim: r5_pellet_limit_shift_K --> K, and the cooling
  temperature for the same conversion to 226.22 <!-- claim: r5_pellet_Tx_C --> C; the margin between the two
  (the limit minus that cooling temperature) changes by 0.7 <!-- claim: r5_pellet_margin_shift_K --> K. With
  this density the choice between the two diffusivities moves the runaway limit by about as much as the choice
  between a 1-D and a 2-D model (3.24 <!-- claim: r3_gap_K --> K above); the size depends on the inferred density.

pymrm computes the 2-D tube (`construct_convflux_upwind` in z, `construct_grad` and `construct_div`
in r with the wall in series as a Robin condition, `NumJac`, `newton` on the whole grid) and its
continuation along the cooling temperature, bracketed scalar roots (`pymrm.checks.find_roots`), and
the orders and extrapolations (`pymrm.checks.observed_orders`). The 1-D numbers come from a scipy march
(Radau at the operating point, LSODA for the critical roots); the 1-D pymrm finite-volume tube on
the same assembly is their second route. Independent check values come from collocation in r with
Radau in z. Claimed numbers: the 2-D values (operating point, 2-D limits, sensitivities, pellet
factor) are pymrm; the 1-D values (1-D limits, the 1-D operating point) are scipy; the closed
forms and Post's arithmetic are numpy.

The page does not claim that 255 C is a typo, that the critical hot spots are physical (the
rate expressions are applied at bed temperatures above the paper's allowed maximum, and the modelled
CO concentration is negative behind the hot spots near the limits, with a 1-D outlet conversion of
1.035 <!-- claim: r3_XCO_out_below_TC1D --> just below the 1-D limit), any plant validation, that Post's cobalt
diffusivity applies to the iron pellet, or anything for cobalt.

Files: `index.py` (the page, paired with `index.ipynb`), `model.py` (the tubes, the march, the
critical roots), `closed_forms.py` (wall coefficients, rate constants, the isothermal limit, Post's
arithmetic), `test_model.py`, `data/` (printed tables, the digitised Fig. 8, check values, each with
a provenance sidecar).

## Corrections

- 2026-12-23: the page divided Jess and Kern's pellet diffusivity (per volume of pellet) by that of Post
  et al. (per volume of catalyst bed) and stated that the first is about twice the second, and a margin to runaway of "35.22"
  K instead of "24.95" K, a gain of "3.17" times the 1-D/2-D gap. On one basis the ratio is
  1.12 <!-- claim: c_DJK_bed_over_DPost --> and the 2-D limit moves by 2.9 <!-- claim: r5_pellet_limit_shift_K --> K,
  close to the 1-D/2-D gap, while the margin (the limit minus the cooling temperature for the same conversion)
  moves by 0.7 <!-- claim: r5_pellet_margin_shift_K --> K.
- 2026-12-23: the tangent construction on the model's 2-D curve was stated to give "246.56" C, a gap of
  "4.82" K, with the printed 247 C "0.44" K above it. The steep line used was a chord across the bend. A line
  of Fig. 8's slope that touches the curve gives 248.01 <!-- claim: r3_TC2D_tangent_C --> C, a gap of
  3.5 <!-- claim: r3_gap_tangent_K --> K, and 247 C lies below it.
- 2026-12-23: the background said that a designer who used the 1-D limit would run the bed above the 2-D
  limit. In the paper the operating point is set by the allowed maximum of 250 C, more than 20 K below
  both limits.
- 2026-12-23: the reuse advice called every temperature returned by `critical_tc` a critical cooling
  temperature. It is the crossing of a ceiling, and a runaway limit only where the maximum rises steeply.
- 2026-12-27: the reuse advice said of a tube with another pellet diffusivity only that "`Kinetics(post=True)`
  likewise needs `D_post`". Called like that, it gave a larger rise of the 2-D limit than the page states,
  because the factor then fell with the temperature. The default now keeps the factor constant, as in R5.
- 2026-12-27: the page said without a condition that the choice between the two diffusivities moves the runaway
  limit by about as much as the choice between a 1-D and a 2-D model. That holds with the pellet density
  inferred at 240 C; the size depends on that density.
- 2026-12-27: "replace `Kinetics.source` for another reaction system" is not enough: the feed is set in
  `FTTube.inlet_values`, which must be replaced too.
