# D3.7 Fixed-bed FT (ARGE-type): the runaway limit of a cooled iron-catalyst tube

Jess, A. and Kern, C. (2009), *Chem. Eng. Technol.* 32(8), 1164-1175, doi:10.1002/ceat.200900131.
Pellet diffusivity: Post, M. F. M., van 't Hoog, A. C., Minderhoud, J. K. and Sie, S. T. (1989),
*AIChE J.* 35(7), 1107-1114, doi:10.1002/aic.690350706.

Jess and Kern model one tube of a multi-tubular Fischer-Tropsch reactor on an iron catalyst, with
a 2-D and a 1-D pseudo-homogeneous model, and print the runaway limits: "The two-dimensional
model leads to a critical cooling temperature of 247 °C, whereas the one-dimensional model leads
to 255 °C" (p. 1170). This page rebuilds both models from the stated equations and Table 1 and
finds:

- the operating point is reproduced: 2-D axial maximum 250.0 <!-- claim: r1_T2D_Tmax_ax_C --> C,
  CO conversion 0.31475 <!-- claim: r1_T2D_XCO -->. Of the 8 printed numbers checked at this point,
  6 <!-- claim: r1_n_within --> lie within half a unit of their last digit. The misses are the 1-D
  conversion, -1.026 <!-- claim: r1_X1D_halfunits --> half-units from its printed value with
  R = 8.314 <!-- claim: c_R --> J/(mol K) (not printed; -0.53 <!-- claim: r1_X1D_halfunits_R83145 --> with 8.3145 <!-- claim: c_R_5digit -->,
  inside), and the CO conversion printed as 32 <!-- claim: r1_printed_XCO_224_pct --> %;
- with the axial maximum at 450 C as the criterion the limits are
  248.95 <!-- claim: r3_TC2D_450_C --> C (2-D) and 252.19 <!-- claim: r3_TC1D_450_C --> C (1-D),
  a gap of 3.24 <!-- claim: r3_gap_K --> K, the same as Fig. 8 of the paper read at that ceiling
  (3.26 <!-- claim: r3_fig8_gap_K --> K; the two gaps differ by
  -0.023 <!-- claim: r3_gap_minus_fig8_gap_K --> K, inside the reading error of a difference) and
  not the printed 8 K; Fig. 8 marks T_ignition by two dotted tangents on its 1-D curve that meet
  at 250.79 <!-- claim: r3_fig8_tangent_1D_C --> C, 4.21 <!-- claim: r3_255_minus_fig8_tangent_K --> K
  below the figure's own 255 C label; the same construction on the model gives
  251.38 <!-- claim: r3_TC1D_tangent_C --> C (1-D) and 246.56 <!-- claim: r3_TC2D_tangent_C --> C
  (2-D), a gap of 4.82 <!-- claim: r3_gap_tangent_K --> K, so the printed 247 C lies below the
  model's 2-D limit on the 450 C criterion and 0.44 <!-- claim: r3_247_minus_TC2D_tangent_K --> K
  above it on the tangent construction; both limits sit 0.45 <!-- claim: r3_TC2D_minus_fig8_K --> and
  0.43 <!-- claim: r3_TC1D_minus_fig8_K --> K above Fig. 8's crossings, outside its reading
  error; the page does not name the cause; the printed 255 C needs a 1-D
  coefficient 1.0542 <!-- claim: r3_U255_over_Uoverall --> times eq 27's value;
- at the local sensitivities, the gap corresponds to a 14.9 <!-- claim: r4_gap_in_lam_pct --> % change
  of the radial conductivity (2.167 <!-- claim: r4_S_lam_K_per_10pct --> K per 10 <!-- claim: r4_sens_unit_pct --> % in conductivity
  and 1.855 <!-- claim: r4_S_aint_K_per_10pct --> K per 10 <!-- claim: r4_sens_unit_pct --> % in the inner wall coefficient);
- with Post et al.'s pellet diffusivity (eqs 13-15 rescaled in the strong-diffusion limit, a page
  extension) the margin between the operating and the critical cooling temperature at equal
  conversion grows from 24.95 <!-- claim: r5_base_margin_K --> K to
  35.22 <!-- claim: r5_post_margin_K --> K, an increase of 3.17 <!-- claim: r5_margin_gain_over_gap --> times
  the 1-D/2-D gap.

pymrm computes the 2-D tube (`construct_convflux_upwind` in z, `construct_grad` and `construct_div`
in r with the wall in series as a Robin condition, `NumJac`, `newton` on the whole grid) and its
continuation along the cooling temperature, bracketed scalar roots (`pymrm.checks.find_roots`), and
the orders and extrapolations (`pymrm.checks.observed_orders`). The 1-D numbers come from a scipy march
(Radau at the operating point, LSODA for the critical roots); the 1-D pymrm finite-volume tube on
the same assembly is their second route. Independent check values come from collocation in r with
Radau in z. Claimed numbers: the 2-D values (operating point, 2-D limits, sensitivities, Post
rescaling) are pymrm; the 1-D values (1-D limits, the 1-D operating point) are scipy; the closed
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
