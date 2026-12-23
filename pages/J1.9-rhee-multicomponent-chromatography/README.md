# J1.9: Rhee, Aris and Amundson (1970), equilibrium theory of multicomponent chromatography

**By the wave formulas of Rhee, Aris and Amundson (1970) for an ideal column at local equilibrium, their three-solute pulse is completely separated at a dimensionless column length of 4.616 <!-- claim: r3_x_gamma -->,
where the paper says that "about 4.7" is needed, which equals 4.616 rounded up to the next tenth <!-- claim: r3_x_gamma_rounded_up -->.**
The pulse (their Example 5) is fed to a clean bed for a dimensionless time of 3, which is the sample volume divided by the volume of a bed of unit length, and is then eluted with pure solvent; the solutes follow
a competitive Langmuir isotherm, without dispersion or a mass-transfer rate. The paper maps the concentrations onto the roots $\omega$ of one equation, which it calls generalized characteristic parameters
(it remarks that this map "corresponds to the $h$-transformation of Helfferich (1968)", p. 428), builds the solutions from shocks and centred simple waves, and gives closed forms for the interactions of waves.
A conservative finite-volume march of the same balance, with the separation located from the exact wave states and extrapolated to zero cell size, differs from that length by at most 3e-3 <!-- claim: r3_up_sep_gap -->. The paper does not say how 4.7 was obtained.

The page also tests the printed tables of $\omega$ and the figure labels against the paper's formulas (R1) and measures the convergence orders of the march on shocks and on centred waves (R2).

- **Structures:** `S5` (a hyperbolic conservation system, convection only, sharp fronts)
- **Reference:** H.-K. Rhee, R. Aris and N. R. Amundson, *Phil. Trans. R. Soc. Lond. A* 267, 419-455 (1970), doi 10.1098/rsta.1970.0050, read from the page images (sections 1 to 5 and 7 to 10, and section 11 for heat effects only). D. M. Ruthven, *Principles of Adsorption and Adsorption Processes* (1984), section 8.4 only, is the second printed route for one solute.
  Helfferich (1967, Ind. Engng Chem. Fund. 6, 362; 1968, Adv. Chem. Ser. no. 79) and Rhee (1968, Ph.D. thesis, University of Minnesota), as listed in the paper's references, were **not consulted**; the credit for the h-transformation is as the paper gives it. No PDF and no page image is stored.
- **Data:** `rhee1970-examples.csv` and `rhee1970-fig-labels.csv` hold printed numbers typed from the page images (strings as printed); nothing is digitised. `check_values.csv` holds independent check values from a second route.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

- The length comes from the paper's transmission formula (9.21), applied as the paper says (k = 2, m = 3, p. 450): x = 4.616 <!-- claim: r3_x_gamma --> at tau = 28.04 <!-- claim: r3_tau_gamma -->.
  The difference from the printed 4.7 is -0.0838 <!-- claim: r3_x_gamma_minus_printed -->. Under nearest-tenth rounding its magnitude exceeds half a unit of the last digit by 0.0338 <!-- claim: r3_verdict_a_margin -->.
  The paper does not say how 4.7 was obtained. It is a length that "is needed" (p. 453): 4.616 <!-- claim: r3_x_gamma --> rounded up to the next tenth is also 4.7 <!-- claim: r3_x_gamma_rounded_up -->, so the difference by itself does not show an error.
- The first-order Richardson extrapolate of the finite-volume separation point (located with the exact wave states) is within at most 3e-3 <!-- claim: r3_up_sep_gap --> (upwind) and at most 3e-3 <!-- claim: r3_mm_sep_gap --> (minmod) of the closed form (Richardson with p = 1 on the two finest of four levels), and at least 0.08 <!-- claim: r3_up_sep_dist47 --> from 4.7. For minmod the separation orders are irregular and carry no claim.
- The other two separations: A1 leaves the A3 region at tau = 6.152 <!-- claim: r3_tau_alpha --> and A1 separates from A2 at x = 2.402 <!-- claim: r3_x_beta -->, tau = 8.543 <!-- claim: r3_tau_beta -->; the paper says "By τ = 10, A1 has been separated from A2 and A3" (p. 453).
  Self-similarity gives x = 1.539 <!-- claim: r3_x_gamma_per_tau0 --> times the pulse length, so the sample-to-bed ratio is 0.650 <!-- claim: r3_sample_to_bed -->; the paper prints 3/4.7.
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
anything from Helfferich (1967, 1968), Rhee (1968) or Ruthven's chapter 9 (not consulted); a decay law of the absorbed shock as the paper's; that pymrm adds capability; an asymptotic order above 1 for either scheme on these solutions.

## Corrections

- 2026-12-23: the page said that Rhee, Aris and Amundson solve the problem "with an h-transformation onto roots omega", and named Helfferich only as not consulted. The paper gives the h-transformation to Helfferich (1967, 1968; p. 420) and remarks that its own map onto omega corresponds to it (p. 428); a footnote on p. 420 says that the authors had completed their work when they learned of his.
- 2026-12-23: the page said that the paper does not state its method for the curved shocks of Fig. 16. The paper prints their equations, (9.8) and (9.9) on p. 444 and (9.21) and (9.22) on p. 447, and says on pp. 449 to 451 which one holds for which shock; it does not say how the figure was drawn.
- 2026-12-23: the page advised the rules (7.6) to (7.9) and the f to c march for the isothermal core of a cyclic process, with heat effects as the only limit. The rules cover a step with a constant feed into a uniform bed, not a step that starts from a bed profile, and `run` accepted only a uniform initial state; it now also accepts a profile.
