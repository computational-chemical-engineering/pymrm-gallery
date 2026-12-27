# C2.7 Fischer-Tropsch on cobalt: the Yates-Satterfield rate law

Yates and Satterfield (1991), *Energy & Fuels* 5, 168-173,
doi:10.1021/ef00025a029.

**Use the cobalt Fischer-Tropsch rate law of Yates and Satterfield (1991) with its fitted
parameters at 220 and 240 °C, inside the partial pressures that were measured, and do not
move its rate from one temperature to the other with the 92.7 or 94.5 kJ/mol that the paper quotes. At the CO partial
pressures measured at both temperatures (0.145 <!-- claim: r3_common_lo --> to
0.515 <!-- claim: r3_common_hi --> MPa) the parameters carry an apparent activation energy of
133 <!-- claim: r3_band_lo --> to 159 <!-- claim: r3_band_hi --> kJ/mol. The paper's plot of
measured rates contradicts the quoted values: at the 240 °C state that was run four
times, 94.5 kJ/mol needs a rate of 0.242 <!-- claim: r4_R220_needed_lo --> to
0.283 <!-- claim: r4_R220_needed_hi --> mmol/(min g) at 220 °C, and the largest of the 17
rates measured at 220 °C, at any partial pressures, is 0.225 <!-- claim: r4_fig8_max_220 -->. That is a bound at one state,
not a new activation energy. The rate counts moles of H2 plus CO, so CO alone is consumed
at about one third of it.**

The rate law is -R = a P_H2 P_CO/(1 + b P_CO)^2 (eq. 16), fitted in a slurry CSTR at 220
and 240 °C (Table V); slurry-reactor models take it as given (`F2.3`). The page

- digitises the experimental design (Figures 1 and 2): the partial pressures are
  correlated (r = 0.797 <!-- claim: r1_r_220 --> and 0.773 <!-- claim: r1_r_240 -->, from
  0.731 <!-- claim: r1_r_240_lo --> to 0.802 <!-- claim: r1_r_240_hi --> over
  the placements of the hidden 23rd run), where the paper says
  "no significant correlation" (p. 170);
- audits Table V: the t value of b at 220 C is not estimate over standard error
  (32.9 <!-- claim: r2_allow_b220 --> times the rounding allowance), and the
  design that reproduces the ratio of the printed 240 C standard errors implies a standard
  error of a at 220 C of 14.7 <!-- claim: r2_sd_a220_design -->, a factor
  10.6 <!-- claim: r2_factor_220 --> above the printed one;
- computes the apparent activation energy Table V carries, at fixed partial
  pressures (the authors used two pairs of measured rates): 133.0 <!-- claim: r3_band_lo --> to
  159.4 <!-- claim: r3_band_hi --> kJ/mol over the range both temperatures
  cover, against "The apparent activation energies were 92.7 and 94.5 kJ/mol"
  (p. 172), values Table V reaches only at
  P_CO 0.0420 <!-- claim: r3_root_927 --> and 0.0444 <!-- claim: r3_root_945 -->
  MPa, below every run. Against Table V's own standard error (a-b covariance from the
  design) the smallest one-sample z is 9.56 <!-- claim: r3_z_945 -->; without the
  covariance, 0.90 <!-- claim: r3_z_945_rho0 -->. A single pair of runs scatters more, so z
  does not settle which of the two is at odds with the data;
- reads Figure 8, which plots the measured rate (x axis) against the prediction of eq. 16
  (y axis), and settles it: at Table II's state the measured rates bound the apparent
  activation energy from below, at 102 <!-- claim: r4_E_bound_lo --> kJ/mol from the lowest of
  the four 240 °C rates and 121 <!-- claim: r4_E_bound_near --> kJ/mol with the 220 °C runs
  nearest that state. The quoted values, not Table V, are at odds with the plotted rates at that state;
- compares the three runs at 230 °C with the authors' prediction: they lie
  17 % <!-- claim: r4_fig8_230_lo --> to 29 % <!-- claim: r4_fig8_230_hi --> below it;
- checks Table V against Table II and Table IV;
- puts eq. 16 in the paper's CSTR and an ideal plug-flow reactor with pymrm
  (CO conversion 0.2048 <!-- claim: r6_cstr_X --> and
  0.2093 <!-- claim: r6_pfr_X --> at the Table II feed).

The product (chain-length) distribution of the catalogue entry is not in this
paper and is not covered here; `C2.22` covers a Fischer-Tropsch product distribution.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: eq. 16, the apparent activation energy and its closed forms, the
  design covariance, the CSTR (pymrm `newton`) and `PlugFlow` (pymrm upwind).
- `test_model.py`: fast checks, including one stored claim.
- `extract_figures.py`: regenerates the digitised CSVs from a local copy of the
  PDF (not in the repository).
- `data/`: the printed numbers, the digitised design of Figures 1 and 2, the
  parity plot of Figure 8, its 230 °C runs and clump edge, and the check values, each with a `.meta.yaml`
  provenance sidecar.

## Corrections

- 2026-12-22: stated that z stays above 2 when the scatter of a single pair of runs is
  counted, so that the verdict holds. That used the 220 °C scatter implied by the printed
  standard error of b. Figure 8 shows more scatter: two of the 17 runs alone bring z down to
  2.26 <!-- claim: r3_z_945_pair_fig8 -->, and the other runs lower it further, so z does not
  decide. The measured rates do.
- 2026-12-22: stated that the paper does not let one say which of Table V and the quoted
  activation energies is wrong. It does: Figure 8 plots the measured rates, and at Table II's
  state the quoted 94.5 kJ/mol needs a higher rate at 220 °C than any measured there.
- 2026-12-27: the opening stated "Use the rate law with its fitted parameters at 220 and
  240 °C" with no condition on the partial pressures. The fitted parameters are tested only
  inside the partial pressures of Figures 1 and 2. Single measured rates there do not lie on
  the fits exactly (Range in Reuse).
- 2026-12-27: stated "Propagate them jointly" without saying that the printed standard errors
  cannot be propagated as they are. The printed standard error of a at 220 °C does not fit the
  correlation; take the 14.7 <!-- claim: r2_sd_a220_design --> that the design implies. Dropping
  the correlation multiplies the standard error of the activation energy by
  10.6 <!-- claim: reuse_factor_lo --> at the lower end of the common P_CO range, and by up to
  21 <!-- claim: reuse_factor_max --> inside it. The joint standard error is a lower bound,
  because the measured rates scatter more than the printed standard errors imply.
- 2026-12-27: stated "Between the two temperatures the law is untested here" and gave the
  distance of the three 230 °C runs from the authors' prediction. The paper prints neither the
  partial pressures nor the parameters behind that prediction, so the distance does not show
  how a two-point form through Table V does at 230 °C.
