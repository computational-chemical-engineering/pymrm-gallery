# H1.6: Gallucci et al. (2013), membrane or bed-to-wall transport, which limits the hydrogen flux

F. Gallucci, E. Fernandez, P. Corengia and M. van Sint Annaland, "Recent advances on membranes
and membrane reactors for hydrogen production", *Chem. Eng. Sci.* **92**, 40-66 (2013),
doi:10.1016/j.ces.2013.01.008.

Gallucci, Fernandez, Corengia and van Sint Annaland (2013), in a review of membrane reactors for
hydrogen production, state that thin Pd membranes made the transport of hydrogen from the bulk of
the catalyst bed to the membrane wall (on this page: the film) the limiting step for the hydrogen
flux (pp. 54 to 55), and support it with
two figures from other work. The review prints no model, so this page asks of each figure by how
much the flux changes when the conductance of the film changes by 1 %, at a fixed
composition of the bed gas: the film limits when that is more than 0.5 %. **The film does limit
the flux in the review's Fig. 16, but that is a permeation cell with sweep gas; its Fig. 15,
from a packed-bed model, does not show a limiting film up to four times the permeability.** Fig.
15 shows one cross-section, at a tenth of the reactor length, and no absolute values: with the
same film conductance and a permeate H2 pressure that is not lower at the higher permeability,
the film would limit there at four times the permeability only if the H2 pressure at the centre
were below about 0.06 <!-- claim: r2_two_ratio_film_2D --> of its value at the lowest
permeability in a gas with little H2; in an assumed gas with
69 % <!-- claim: r2_two_rich_y1 --> H2 that number lies between
0.007 <!-- claim: r2_film_law_pressure --> and 0.49 <!-- claim: r2_film_law_stagnant_dens --> for
the four film laws tried here (four ways to relate the film flux to the H2 content). A membrane module
without reaction, solved with pymrm for one feed, shows the ratio of membrane to film conductance
above which 1 % more film conductance saves more membrane area than 1 % more membrane permeance.

- **Structure:** `S7` (retentate and permeate coupled by the membrane flux), tier T1, data tier
  4 (figure reads and printed numbers; nothing measured is fitted). The page also uses the
  effectiveness factor the review reports for fluidized beds (p. 57) and Table 2's permeances
  (p. 53).

## Findings

- **For its own device, a permeation cell with sweep gas, Fig. 16 shows a limiting film (S2, p. 55), with no unprinted number.** From the
  ratio of the film and membrane shares alone, the bound on membrane control is
  0.22335 <!-- claim: r3_bound_10 --> (10 bar), 0.22936 <!-- claim: r3_bound_15 --> (15 bar),
  0.22847 <!-- claim: r3_bound_20 --> (20 bar) and 0.20565 <!-- claim: r3_bound_26 --> (26 bar),
  for any Pd/support interface pressure and support share. Below one half at
  4 <!-- claim: r3_n_below_half --> of the four pressures, the closest
  23.8 <!-- claim: r3_margin_u_20 --> propagated read uncertainties away. A bound on membrane control does not by itself make the
  film limiting, since the support could take the control; the film itself keeps at least
  0.7826 <!-- claim: r3_epsk_min_15 --> of it at 15 bar (the lowest of the four), at fixed bulk
  composition, when the permeate H2 pressure is not negative. The device is a
  permeation cell with sweep gas (Caravella et al., 2009, p. 623; conditions in the notebook):
  "bed-to-wall" is the review's label.
- **Fig. 15 does not show a limiting film up to four times the permeability.** The radial reads are
  consistent with parabolas (RMS residual 0.19563 <!-- claim: r1_rms_u --> read units, all
  27 <!-- claim: r1_n_within_u --> points within one). Under vacuum permeate the membrane keeps
  0.81176 <!-- claim: r2_epsQ_vac_2D_4x --> of the control or more even at four times the
  permeability, so the film limits only through the permeate pressure. The thresholds for "a limiting step":
  at the experimental permeability the film is the limiting step only if the permeate H2 pressure
  exceeds 0.84119 <!-- claim: r2_theta_star_2D_1x --> of the bed's (centre reference; read
  uncertainty ±0.010658 <!-- claim: r2_theta_star_u_2D_1x -->, 0.83944 <!-- claim: r2_theta_star_n1_2D_1x -->
  at Sieverts exponent 1) or 0.91682 <!-- claim: r2_theta_star_1D_1x --> (cup-mix;
  ±0.0058526 <!-- claim: r2_theta_star_u_1D_1x -->, 0.91636 <!-- claim: r2_theta_star_n1_1D_1x --> at exponent 1);
  at four times, if it exceeds 0.40305 <!-- claim: r2_theta_star_2D_4x --> (±0.0093406 <!-- claim: r2_theta_star_u_2D_4x -->, 0.36631 <!-- claim: r2_theta_star_n1_2D_4x --> at exponent 1) or
  0.63443 <!-- claim: r2_theta_star_1D_4x --> (±0.0071952 <!-- claim: r2_theta_star_u_1D_4x -->,
  0.62351 <!-- claim: r2_theta_star_n1_1D_4x --> at exponent 1); each ± is one read uncertainty on
  the last marker. The review prints no permeate pressure for Fig. 15. Read together, the
  1x and 4x curves (same film conductance, permeate pressure not lower at 4x, weight ratio read as
  pressure ratio) leave the membrane 0.72908 <!-- claim: r2_two_control_half --> of the control at 4x if the centre H2
  there is half its 1x value, and 0.81176 <!-- claim: r2_epsQ_vac_2D_4x --> at the largest ratio they allow,
  0.76297 <!-- claim: r2_two_ratio_vacuum --> (vacuum). The film limits at 4x only if the centre H2 there is below
  0.058086 <!-- claim: r2_two_ratio_film_2D --> of its 1x value (0.010725 <!-- claim: r2_two_ratio_film_1D -->
  cup-mix; 0.082271 <!-- claim: r2_two_ratio_film_2u --> with both reads moved two read units,
  0.047671 <!-- claim: r2_two_ratio_film_q4 --> with a permeate pressure four times higher at 4x;
  for a gas with a H2 mole fraction of 0.69 <!-- claim: r2_two_rich_y1 --> at the 1x centre and a
  mean molar mass of 18 <!-- claim: r2_two_rich_m --> g/mol for the rest (an assumption) the ratio of
  the H2 partial pressures is 0.007 <!-- claim: r2_film_law_pressure --> when the film flux follows the H2
  pressure difference, 0.36 <!-- claim: r2_film_law_weight --> when it follows the weight-fraction difference, and
  0.087 <!-- claim: r2_film_law_stagnant_conc --> or 0.49 <!-- claim: r2_film_law_stagnant_dens --> when only H2 moves through
  the film, with the same concentration or the same density times diffusivity).
- **Area (S3), pymrm module.** At the review's WGS feed (p. 46) with a permeate of pure H2 at
  one bar (assumed), the area elasticity falls to one half, for a recovery of 0.8 <!-- claim: tc_r_star -->, at a conductance ratio of
  1.1403 <!-- claim: r4_beta_half_pymrm --> (pymrm, grid error of the finest-grid value
  0.00056223 <!-- claim: r4_beta_half_pymrm_est -->; quadrature
  1.1403 <!-- claim: r4_beta_half_quad -->); 0.95425 <!-- claim: r4_beta_half_R80_vac --> with a
  vacuum permeate, and across the recoveries of the page's table 1.2546 <!-- claim: r4_beta_half_R50_tc -->
  at the lowest to 1.0522 <!-- claim: r4_beta_half_R90_tc --> at the highest: above it 1 % more membrane
  permeance saves less area than 1 % more film conductance. At the feed, with equal conductances, the film takes
  0.5033 <!-- claim: r4_share_in --> of the drop while the membrane keeps
  0.59292 <!-- claim: r4_epsQ_in --> of the control: half the drop is not half the control. At equal conductances the area is
  1.7095 <!-- claim: r4_N80_over_mem --> times the membrane-limit area, so neglecting the film does
  not follow from membrane control.
- **p. 46.** For the WGS feed of the test condition the review prints an H2 permeance about 13 times below a value for pure H2 (13.273 <!-- claim: r5_wgs_deficit -->), without saying that it is the same membrane and with no split of the difference into film, depletion and CO; this page gives no verdict on it.
- **Table 2.** Permeance times thickness equals permeability in
  22 <!-- claim: r5_n_consistent_two --> of 23 <!-- claim: r5_n_rows --> rows when every entry carries at least two
  significant figures; ZIF-8/Al2O3 gives 0.8 <!-- claim: r5_zif8_ratio --> of its printed
  permeability. With every digit significant 20 <!-- claim: r5_n_consistent_strict --> of 23 <!-- claim: r5_n_rows -->;
  with every trailing zero a placeholder 23 <!-- claim: r5_n_consistent_one --> of 23 <!-- claim: r5_n_rows -->. The
  SINTEF permeance in the text (p. 46) is 3.078 <!-- claim: r5_sintef_ratio_secant --> or
  1.539 <!-- claim: r5_sintef_ratio_tangent --> times Table 2's at Sieverts exponent one half
  (two readings of the 1 bar footnote), outside the printed digits under both; which number is
  wrong is not decided.
- **p. 57.** An effectiveness factor "higher than 0.9", which the review states for an ATR catalyst (higher than for a reforming catalyst), read as a series film gives a film elasticity of
  0.10497 <!-- claim: r6_epsk_vac_lo --> (vacuum permeate) to 0.1 <!-- claim: r6_epsk_y1_lo -->;
  "as high as 0.98" gives 0.0202 <!-- claim: r6_epsk_vac_hi -->.

## Things to know before reusing this

- The review prints no model; the equations are the page's standard resistances-in-series
  relations. The figure verdicts are closed forms and reads; pymrm solves only the module.
- Fig. 15's ordinate is a weight-fraction ratio, used as a partial-pressure ratio; the vacuum bounds and permeate-to-bed thresholds of Fig. 15 are worded so that a smaller depletion only strengthens them; the two-curve ratios are not (the hydrogen-rich case is given for four film laws). Markers 1 to 4 of the two triangle
  curves are hidden behind the squares and not read.
- Fig. 15, Fig. 16 and p. 57 are different membranes and devices; the one-scale table places
  them, it does not compare packed and fluidized beds.
- Not covered: reaction, pressure drop and particle size, temperature control, sweep gas,
  Tables 1, 3, 4 and 5. The originals (Tiemersma 2006, Peters 2008 and 2011a, Chen 2007) were
  not available; nothing here comes from them.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the local series problem and its elasticities, the figure conversions, the module by quadrature and closed forms, and `MembraneModule` (pymrm finite volumes, area as a bordering unknown, discrete dN/dbeta) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/gallucci-2013-fig15-reads.csv` | figure reads of Fig. 15, with a sidecar stating the method and read uncertainty |
| `data/gallucci-2013-fig16-reads.csv` | figure reads of Fig. 16's segment boundaries, with a sidecar |
| `data/gallucci-2013-table2.csv` | Table 2 as printed strings, with a sidecar |
| `data/gallucci-2013-printed-numbers.csv` | the printed numbers of p. 46, 53 and 57, as strings, with a sidecar |
| `data/check_values.csv` | values of the page's functions from a second route, asserted before any claim |

## Corrections

- 2026-12-24: "Fig. 15 cannot decide S1 on its own." and, in the finding, "so S1 stays open only through the centre values the" (normalised figure hides them): a halving of the centre H2 was left open as enough for a limiting film. With the same film conductance for both curves, a permeate H2 pressure not lower at 4x and the weight ratio read as the pressure ratio, the film limits at 4x only if the centre H2 there is below 0.058086 <!-- claim: r2_two_ratio_film_2D --> of its 1x value, and the membrane keeps 0.72908 <!-- claim: r2_two_control_half --> of the control at half that value. For a gas with 69 % <!-- claim: r2_two_rich_y1 --> H2 at the 1x centre (rest 18 <!-- claim: r2_two_rich_m --> g/mol, assumed) that ratio of the centre H2 partial pressures lies between 0.007 <!-- claim: r2_film_law_pressure --> and 0.49 <!-- claim: r2_film_law_stagnant_dens --> for the four film laws tried; within the read error of the figure the upper end can lie above one half, so in such a gas a halving can be enough.
- 2026-12-24: "On the scale of flux elasticity its Fig. 16 decides that with no unprinted number" (models.yaml): Fig. 16 shows a limiting film in the permeation cell with sweep gas it comes from, not in a packed bed.
- 2026-12-24: "add a reaction source or axial dispersion through the same operators": a reaction changes the flow of the other gases, which the module holds constant, and the module has no gradient operator on the mole fraction for dispersion.
- 2026-12-24: "compute $\varepsilon_Q$ of E6 (or its bound E9 from a split of the pressure drop), not the share of the drop": the film limits when its elasticity $\varepsilon_k$ exceeds one half; the bound E9 caps the membrane's control only, and the support can take the control.
- 2026-12-24: "The review prints no permeate pressure": it prints none for Fig. 15; for another Pd module it gives an H2 outlet pressure of 4 bar (p. 47).
- 2026-12-24: "units $10^{-8}$ times $\mu$m equals $10^{-13}$ times 10": $10^{-8}$ times $\mu$m is $10^{-14}$, that is $10^{-13}$ divided by 10.
- 2026-12-26: "or about a third of it in a gas with 69 % H2" (opening and finding): the third came from a flux that follows the weight-fraction difference combined with a control that follows the H2 pressure difference. With the same film law for the flux and for the control, in a gas with 69 % <!-- claim: r2_two_rich_y1 --> H2 at the 1x centre (rest 18 <!-- claim: r2_two_rich_m --> g/mol, assumed) the ratio of the centre H2 partial pressures is 0.007 <!-- claim: r2_film_law_pressure --> for the H2 pressure difference, 0.36 <!-- claim: r2_film_law_weight --> for the weight-fraction difference and 0.49 <!-- claim: r2_film_law_stagnant_dens --> for H2 alone moving with the same density times diffusivity.
- 2026-12-26: "shows the conductance ratio at which the film starts to set the membrane area" (opening and models.yaml): the module gives the ratio of membrane to film conductance at which the area elasticity falls to one half, 1.1403 <!-- claim: r4_beta_half_pymrm --> at the page's feed, for a recovery of 0.8 <!-- claim: tc_r_star --> and a permeate of pure H2 at one bar (assumed). Above it 1 % more film conductance saves more membrane area than 1 % more membrane permeance; the film already adds area at smaller ratios.
- 2026-12-26: "made the gas film between the catalyst bed and the membrane wall the limiting step for the hydrogen flux" (opening): the review (pp. 54 to 55) speaks of the transport of hydrogen from the bulk of the catalyst bed to the membrane wall and of bed-to-wall mass transfer limitations. The film is this page's model of that transport.
