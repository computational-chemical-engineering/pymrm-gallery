# D3.13: Geißelbrecht et al. (2024): carrier evaporation, liquid residence time and hydrogen release from perhydro-dibenzyltoluene

Perhydro-dibenzyltoluene releases hydrogen over a platinum catalyst while part of the liquid evaporates. Geißelbrecht et al. (2024) model the bed as ten stirred tanks. The page rebuilds that model per mole of feed, shows that the paper does not say whether the residence time, printed with the feed flow, is computed again from tank to tank, tests whether two such rules can explain why two outputs of the paper differ, and computes what the choice does to the release and the best pressure. It also gives the relation between the degree of dehydrogenation of the liquid and the overall one, and the limit that evaporation sets.

- **Structures:** `S2` (axial flow with reaction), `S3` (coupled phases)
- **Reference:** M. Geißelbrecht, R. Benker, A. Seidel and P. Preuster, Energy Technology 12, 2300813 (2024), doi `10.1002/ente.202300813`. Vapour pressures, activity coefficients, equilibrium correlation and density are cited by the paper without values; their sources were not consulted. The relation, its limit and the comparison of the two rules are the page's own derivations.
- **Data:** Tables 1 and 2 (transcribed), Figs. 4, 5 and 9 (VECTOR READ), Fig. 10 (DIGITISED from a raster), check values from a separate script. Table 2 and Fig. 10 are output of the paper's model; the measured flows are in Fig. 9. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The model of Geißelbrecht et al. (2024) for a bed that releases hydrogen from a liquid carrier gives 13 % <!-- claim: n4_excess --> more at 280 °C and 1 bar if the residence time grows as liquid evaporates than if the feed fixes it.** The paper prints this time with the feed flow and does not say whether each tank recomputes it. With one set of constants, Table 2 (points 1 to 4) fits the fixed time, Fig. 10 the growing one: one possible reason why they differ. In plug flow, with equal volatility and the vapour removed, evaporation caps the release at 0.52 <!-- claim: c9_limit_ten --> to 0.55 <!-- claim: c9_limit --> of complete at 306 °C, 2 bar; mixing can pass that.

- At 280 °C and 1 bar the second choice gives 1.134 <!-- claim: n4_ratio --> times the hydrogen of the first. Its best pressure at 280 °C is 1.02 <!-- claim: n3_p_holdup --> bar, just inside the range, instead of 1.40 <!-- claim: n3_p_time --> bar. The next best of the four pairings of the two choices has 7.97 <!-- claim: n2_lead_shared --> times the misfit of the pairing named above.
- A fixed time in both outputs, with a second vapour pressure curve behind Fig. 10 (0.50 <!-- claim: pv_tt_ratio --> times the first at 280 °C), has 1.82 <!-- claim: n2_lead_pv --> times the misfit of the pairing when that, too, may have a second curve. That fit makes H0-DBT the more volatile carrier (activity coefficients included), while the paper says that H18-DBT has the higher vapour pressure (p. 6).
- The plug-flow values are not an upper bound for the bed of the paper: ten tanks with twice the catalyst release 0.555 <!-- claim: double_ten --> of the complete release at point 5. The measured flow there is 0.547 <!-- claim: meas_release --> and Fig. 10 has 0.528 <!-- claim: fig10_release -->, both above the lower value, 0.520 <!-- claim: c9_limit_ten -->; the higher value is 0.545 <!-- claim: c9_limit -->. If the vapour stays in contact with the liquid, the limit is the equilibrium, `0.842`, or 0.798 <!-- claim: dry_ten -->, where the last liquid evaporates.

- **Misprints and conflicts in the paper.**
  - Outputs of the model: at 280 °C and 1 bar Fig. 10 reads 0.296 <!-- claim: n1_diff --> Nl/min above the modelled flow of Fig. 9. The text gives `1.5 bar` as the best pressure at 280 °C; the drawn surface falls from 1 bar.
  - The text of the paper says that equilibrium "is almost reached in the liquid phase" at 70 % of the reactor volume at point 5 (p. 6), while Table 2 ends at `0.763` of a possible `0.842` (p. 7); the page does not test whether the two come from one run.
  - Point 5 is at `306 °C` in the legend of Fig. 9 and at `310 °C` in the text (p. 7).
  - Eq. 9 (p. 6) prints the activity coefficient on the right side where the text defines the gas mole fraction; the bulk density has the unit "g cm⁻¹".
  - The line drawn in Fig. 4 is not the printed pair of rate constants. The 2 bar curve of Fig. 5 at 310 °C tends, in a first-order fit, to a value below the equilibrium of Table 2 at 306 °C; its last point is lower still.
- **Misses of the page.**
  - Point 5 of Table 2 is not reproduced: without a fitted number the liquid value differs by -0.0440 <!-- claim: c8_pt5 --> (computed minus printed). With point 5 added and separate rate constants for Fig. 10, the lead of the pairing falls to 1.03 <!-- claim: variant_least -->.
  - The largest residual on Fig. 10 is 0.078 <!-- claim: n2_fig_max --> Nl/min, near dryness at 310 °C and 1 bar.
  - The relative error on 800 cells for the hold-up rule is 0.00067 <!-- claim: c13_err_holdup -->, outside the window of `5e-4`.
- **Limits.** The paper prints no measurement uncertainty; the dashed lines in Fig. 9, "error +/- 15 %", are the deviation of the model from the measurement (p. 6). The conclusion holds for one model family: other unprinted differences between the two outputs were not excluded beyond the variants on the page. A third reading of Table 2 (concentrations per volume of feed) fits it almost as well. The measured flows lie closer to the hold-up rule by a factor of 2.31 <!-- claim: n5_ratio_0 -->, but the order reverses when point 3 takes the flow of Table 1 at the same condition, so they are not decisive. The page does not say what the authors' program does.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (tanks, plug flow, the pymrm bed with dispersion, the joint fit, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (tables, figures and check values, each with a provenance sidecar).

## Corrections

- 2026-12-23: said "The residence-time rule, which the paper does not print, changes the release by 13 %" and listed "the residence-time rule" as cited, not printed. Eq. 6 (p. 6) prints the residence time with the feed flow, and Eqs. 7 and 8 write the liquid flow of a tank with another symbol; the paper does not say whether the time is computed again from tank to tank.
- 2026-12-23: said "With a free gas space use the limit". That limit holds for plug flow only. The bed of the paper has a free gas space and is modelled as ten tanks, and ten tanks with twice the catalyst release 0.555 <!-- claim: double_ten --> at point 5, against 0.520 <!-- claim: c9_limit_ten --> from the formula.
- 2026-12-23: said "it cannot pass 0.52 to 0.55 at 306 °C and 2 bar" without the measurement. The limits hold for plug flow with the vapour removed and equal volatility; they are not an upper bound for the bed: ten tanks with twice the catalyst release 0.555 <!-- claim: double_ten -->, and the measured release at point 5, 0.547 <!-- claim: meas_release -->, is above the lower value.
- 2026-12-23: said that a fixed time in both outputs with a second vapour pressure "fits nearly as well". Its misfit is 1.82 <!-- claim: n2_lead_pv --> times that of the pairing, and it makes H0-DBT the more volatile carrier, while p. 6 of the paper gives H18-DBT the higher vapour pressure.
- 2026-12-23: said "The pairing is the only one of these that needs no second value of any constant". The other pairings with one set of constants need none either; the pairing has the smallest misfit of the readings tried, 7.97 <!-- claim: n2_lead_shared --> times smaller than the next best pairing.
- 2026-12-23: said "there are five points and no printed error". The paper prints no measurement uncertainty, but Fig. 9 draws lines labelled `error +/- 15 %`, which are the deviation of the model from the measurement (p. 6).
- 2026-12-23: gave the error of the limit formula only for $x_e$ = 0.85. At $x_e$ = 0.4 it is larger at each of the three values of $\epsilon x_e$ tried; its largest value is printed in Reuse.
