# E2.13: Weekman and Nace (1970): the gasoline a fixed bed collects depends on the activity left late in the run

Weekman and Nace (1970) describe catalytic cracking of gas oil to gasoline, and on to gas and coke, over a catalyst that decays within minutes, in moving, fluid and fixed beds. The page rebuilds the model with both decay laws of the paper, computes the gasoline that a fixed bed collects over a run, which the paper does not print, and scores both laws on the digitised points.

- **Structures:** `S2` (steady plug flow)
- **Reference:** V. W. Weekman, Jr. and D. M. Nace, AIChE J. 16(3), 397-404 (1970), doi `10.1002/aic.690160316` (journal page = PDF page + 396). Its refs. 16 and 17 on fixed beds (Weekman 1968 and 1969) were not read for this page.
- **Data:** Figs. 2 to 5 (moving-bed points) and 7 and 10 (model curves), DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the cracking model of Weekman and Nace (1970), moving, fluid and fixed beds give the same gasoline yield at equal conversion of gas oil, for a fixed bed at one instant only; what a fixed bed collects over a run depends also on how much activity the catalyst keeps late in the run.** For a run of `10 min` that converts half of the gas oil, this page computes 26 wt% <!-- claim: h_exp --> gasoline if the activity falls exponentially and 36 wt% <!-- claim: h_powr --> if it falls as a power of time (same ratios of the rate constants), against 38 wt% <!-- claim: curve_exp --> at one instant. The paper's moving-bed conversions favour a catalyst that keeps some activity after `5 min`, as with the power law; the paper also reports that exponential decay matched fixed-bed data of earlier work, which were not read for this page. The model assumes plug flow of the vapour and one loss of activity, with time alone, for both cracking steps in every bed. The 26 wt% <!-- claim: h_exp --> needs a space velocity below that of the paper's runs and, at the start of the run, a conversion above any they measured.

- **Run length.** At the printed constants and 50 wt%, the laws part clearly only in the longest of four runs; at `5 min`: 35.28 % <!-- claim: y_half_exp_5 --> (exponential) and 35.93 % <!-- claim: y_half_powr_5 --> (power law). Best yields differ at `5 min`: 41.4 % <!-- claim: c4_5 --> against 47.8 % <!-- claim: c5_pow --> (own rate ratios).
- **Paper's range.** At its lowest space velocity, `1.5 1/h`, the exponential law converts 39.0 % <!-- claim: s15_eps --> in `10 min`: 24.5 % <!-- claim: s15_exp --> gasoline, power law 28.9 % <!-- claim: s15_pow -->, same ratios.
- **Late activity.** Exchanging only the activity after `5 min` (`10 min`, 50 wt%, same ratios): exponential then power law collects 34.5 % <!-- claim: swap_exp_pow -->, the reverse 30.0 % <!-- claim: swap_pow_exp -->.
- **Best space velocity.** At the space velocity of Table 4's fixed-bed formula, a `10 min` exponential run collects 0.42 <!-- claim: c8_fixed_10 --> of the best yield.
- **Evidence.** Points are moving-bed. On conversion the power law's standard deviation is about half the exponential's, and other laws keeping activity do about as well; on gasoline the printed laws score alike.
- **High conversion.** Past 96.0 % <!-- claim: above_min --> to 96.8 % <!-- claim: above_max --> collected conversion, by law and run, the yield exceeds the common curve.
- **Misprints.** Eq. 17 (p. 399) prints y1/r1 for y1/r2; Table 4 (p. 403), fluid bed, K0 for K1.
- **Limits.** The paper limits its fixed-bed curve to "prior to any time averaging" (p. 402), its summary (p. 404) does not. A real fixed bed is not settled here.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (decay laws, the common curve, the collected product, the beds solved with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
