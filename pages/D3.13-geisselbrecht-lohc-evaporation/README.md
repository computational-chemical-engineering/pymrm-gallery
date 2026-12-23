# D3.13: Geißelbrecht et al. (2024): carrier evaporation, liquid residence time and hydrogen release from perhydro-dibenzyltoluene

Perhydro-dibenzyltoluene releases hydrogen over a platinum catalyst while part of the liquid evaporates. Geißelbrecht et al. (2024) model the bed as ten stirred tanks. The page rebuilds that model per mole of feed, shows that the printed equations leave the residence time of a tank open, tests whether two such rules can explain why two outputs of the paper differ, and computes what the choice does to the release and the best pressure. It also gives the relation between the degree of dehydrogenation of the liquid and the overall one, and the limit that evaporation sets.

- **Structures:** `S2` (axial flow with reaction), `S3` (coupled phases)
- **Reference:** M. Geißelbrecht, R. Benker, A. Seidel and P. Preuster, Energy Technology 12, 2300813 (2024), doi `10.1002/ente.202300813`. Vapour pressures, activity coefficients, equilibrium correlation and density are cited by the paper without values; their sources were not consulted. The relation, its limit and the comparison of the two rules are the page's own derivations.
- **Data:** Tables 1 and 2 (transcribed), Figs. 4, 5 and 9 (VECTOR READ), Fig. 10 (DIGITISED from a raster), check values from a separate script. Table 2 and Fig. 10 are output of the paper's model; the measured flows are in Fig. 9. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The residence-time rule, which the paper does not print, changes the release by 13 % <!-- claim: n4_excess --> at 280 °C and 1 bar, and it can explain why Fig. 10 and Table 2 differ there, but not uniquely.** With one set of ten fitted constants, points 1 to 4 of Table 2 go with a time fixed by the feed and Fig. 10 with a constant liquid hold-up; the next best of the four pairings has 7.97 <!-- claim: n2_lead_shared --> times the misfit. If Fig. 10 may have its own vapour pressure, a fixed time in both outputs has 1.82 <!-- claim: n2_lead_pv --> times the misfit of the pairing. At 280 °C and 1 bar the hold-up rule gives 1.134 <!-- claim: n4_ratio --> times the hydrogen of the fixed time, and its best pressure is 1.02 <!-- claim: n3_p_holdup --> bar instead of 1.40 <!-- claim: n3_p_time --> bar.

**Evaporation limits the release.** In plug flow with equally volatile carriers and the vapour removed, the release at 306 °C and 2 bar cannot pass 0.545 <!-- claim: c9_limit --> with the vapour pressure that Table 2 gives when it is read as plug flow, or 0.520 <!-- claim: c9_limit_ten --> when it is read as the ten tanks of the paper. If the vapour stays in contact with the liquid, the limit is the equilibrium, `0.842`, or 0.798 <!-- claim: dry_ten -->, where the last liquid evaporates.

- **Misprints and conflicts in the paper.**
  - Outputs of the model: at 280 °C and 1 bar Fig. 10 reads 0.296 <!-- claim: n1_diff --> Nl/min above the modelled flow of Fig. 9. The text gives `1.5 bar` as the best pressure at 280 °C; the drawn surface falls from 1 bar.
  - Point 5 is at `306 °C` in the legend of Fig. 9 and at `310 °C` in the text (p. 7).
  - Eq. 9 (p. 6) prints the activity coefficient on the right side where the text defines the gas mole fraction; the bulk density has the unit "g cm⁻¹".
  - The line drawn in Fig. 4 is not the printed pair of rate constants. The 2 bar curve of Fig. 5 at 310 °C tends, in a first-order fit, to a value below the equilibrium of Table 2 at 306 °C; its last point is lower still.
- **Misses of the page.**
  - Point 5 of Table 2 is not reproduced: without a fitted number the liquid value differs by -0.0440 <!-- claim: c8_pt5 --> (computed minus printed). With point 5 added and separate rate constants for Fig. 10, the lead of the pairing falls to 1.03 <!-- claim: variant_least -->.
  - The largest residual on Fig. 10 is 0.078 <!-- claim: n2_fig_max --> Nl/min, near dryness at 310 °C and 1 bar.
  - The relative error on 800 cells for the hold-up rule is 0.00067 <!-- claim: c13_err_holdup -->, outside the window of `5e-4`.
- **Limits.** The conclusion holds for one model family: other unprinted differences between the two outputs were not excluded beyond the variants on the page. A third reading of Table 2 (concentrations per volume of feed) fits it almost as well. The measured flows lie closer to the hold-up rule by a factor of 2.31 <!-- claim: n5_ratio_0 -->, but the order reverses when point 3 takes the flow of Table 1 at the same condition, so they are not decisive. The page does not say what the authors' program does.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (tanks, plug flow, the pymrm bed with dispersion, the joint fit, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (tables, figures and check values, each with a provenance sidecar).
