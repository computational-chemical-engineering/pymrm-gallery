# J1.9: Rhee, Aris and Amundson (1970), equilibrium theory of multicomponent chromatography

Rhee, Aris and Amundson solve the equilibrium chromatography of a Langmuir mixture (no dispersion, no mass-transfer rate, local equilibrium) with an h-transformation onto roots omega, shocks, centred simple waves
and closed forms for the interactions of waves. Their Example 5 is a three-solute pulse that ends with "a dimensionless column length of about 4.7 is needed to completely separate these three solutes" (p. 453). This page checks the printed tables
and figure labels against the paper's own formulas, computes the separation length from the paper's own transmission formula, and compares the computed and printed lengths with an estimate from a conservative finite-volume march that uses the exact wave states to locate separation.

- **Structures:** `S5` (a hyperbolic conservation system, convection only, sharp fronts)
- **Reference:** H.-K. Rhee, R. Aris and N. R. Amundson, *Phil. Trans. R. Soc. Lond. A* 267, 419-455 (1970), doi 10.1098/rsta.1970.0050, read from the page images (sections 1 to 5 and 7 to 10). D. M. Ruthven, *Principles of Adsorption and Adsorption Processes* (1984), section 8.4 only, is the second printed route for one solute.
  Helfferich (1968, Adv. Chem. Ser. no. 79) and Rhee (1968, Ph.D. thesis, University of Minnesota), as listed in the paper's references, were **not consulted**. No PDF and no page image is stored.
- **Data:** `rhee1970-examples.csv` and `rhee1970-fig-labels.csv` hold printed numbers typed from the page images (strings as printed); nothing is digitised. `check_values.csv` holds independent check values from a second route.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**By the paper's own transmission formula (9.21), applied as the paper says (k = 2, m = 3, p. 450), the three solutes of Example 5 separate at x = 4.616 <!-- claim: r3_x_gamma --> (tau = 28.04 <!-- claim: r3_tau_gamma -->),
outside the nearest-tenth rounding interval of "about 4.7". The conservative finite-volume march of Eq 1.1 uses no wave theory to advance the solution; the Richardson extrapolates of its separation point, located with the exact wave states, are within at most 3e-3 <!-- claim: r3_up_sep_gap --> of that value for both schemes.**
The difference from the printed 4.7 is -0.0838 <!-- claim: r3_x_gamma_minus_printed -->. Under nearest-tenth rounding, its magnitude exceeds half a unit of the last digit by 0.0338 <!-- claim: r3_verdict_a_margin -->.
The page reports the difference and its size; the paper does not say how 4.7 was obtained.

- The first-order Richardson extrapolate of the finite-volume separation point (located with the exact wave states) is within at most 3e-3 <!-- claim: r3_up_sep_gap --> (upwind) and at most 3e-3 <!-- claim: r3_mm_sep_gap --> (minmod) of the closed form (Richardson with p = 1 on the two finest of four levels), and at least 0.08 <!-- claim: r3_up_sep_dist47 --> from 4.7. For minmod the separation orders are irregular and carry no claim.
- The other two separations: A1 leaves the A3 region at tau = 6.152 <!-- claim: r3_tau_alpha --> and A1 separates from A2 at x = 2.402 <!-- claim: r3_x_beta -->, tau = 8.543 <!-- claim: r3_tau_beta -->; the paper says "By τ = 10, A1 has been separated from A2 and A3" (p. 453).
  Self-similarity gives x = 1.539 <!-- claim: r3_x_gamma_per_tau0 --> times the pulse length, so the sample-to-bed ratio is 0.650 <!-- claim: r3_sample_to_bed -->, not 3/4.7.
- The roots from Eq 3.13 agree with 14 <!-- claim: r1_omega_within --> of 19 <!-- claim: r1_omega_total --> non-trivial printed omega within half a printed unit (8 <!-- claim: r1_omega_distinct_within --> of 13 <!-- claim: r1_omega_distinct_total --> distinct values: Examples 2, 3 and 5 print the same three roots). The misses are initial-state roots of Examples 1 and 4. Their printed values map back by Eq 3.19 to concentrations that round to the printed ones for 5 <!-- claim: r1_back_rounds --> of 5 <!-- claim: r1_back_total --> nonzero entries, consistent with rounded inputs (the paper does not say).
  10 <!-- claim: r1_fig16_within --> of 15 <!-- claim: r1_fig16_total --> Fig. 16 labels are within half a printed unit and all 15 <!-- claim: r1_fig16_within_25 --> within two and a half half-units; 13 <!-- claim: r1_wave_types --> of 13 <!-- claim: r1_wave_total --> printed wave types follow from the entropy rule.
- Misprints found: the sign of the J term of Eq 7.7, the direction of the inequality before omega(M) in Eq 3.14, the case numbering of section 7(c) and a parenthesis of Eq 9.4, each with its evidence in the notebook.
- Finite-volume orders of the L1 distance (finest pair of successive differences): upwind shocks 0.97 <!-- claim: r2_up_shock_order -->, upwind fans 0.71 <!-- claim: r2_up_fan_order -->, minmod shocks 1.00 <!-- claim: r2_mm_shock_order -->, minmod fans 1.03 <!-- claim: r2_mm_fan_order -->. None is a second-order result.
- The inventory residual of the march is at most 1e-12 <!-- claim: r2_conservation --> of the pulse inventory.

## What pymrm adds

pymrm adds the face values and boundary handling of the explicit march (`construct_convflux_upwind`, `interp_cntr_to_stagg_tvd` with minmod, `construct_div`) and the helpers `find_roots` and `observed_orders`; it adds no capability beyond NumPy and SciPy here.
The exact theory needs no pymrm.

## Not claimed

That the authors erred in how they got 4.7; that the printed c^i of Examples 1 and 4 are rounded; anything about experiments or mass-transfer rates; the positions of lines in Figs. 16 and 17 (nothing is digitised);
anything from Helfferich (1968), Rhee (1968) or Ruthven's chapter 9 (not consulted); a decay law of the absorbed shock as the paper's; that pymrm adds capability; an asymptotic order above 1 for either scheme on these solutions.
