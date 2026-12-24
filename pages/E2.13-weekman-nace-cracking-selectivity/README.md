# E2.13: Weekman and Nace (1970): the gasoline a fixed bed collects depends on the activity left late in the run

Weekman and Nace (1970) describe catalytic cracking of gas oil to gasoline, and on to gas and coke, over a catalyst that decays within minutes, in moving, fluid and fixed beds. The page rebuilds the model with both decay laws of the paper, computes the gasoline that a fixed bed collects over a run, which Weekman (1969) had done for one of them, and scores both laws on the digitised points.

- **Structures:** `S2` (steady plug flow)
- **Reference:** V. W. Weekman, Jr. and D. M. Nace, AIChE J. 16(3), 397-404 (1970), doi `10.1002/aic.690160316` (journal page = PDF page + 396). Also read: V. W. Weekman, Jr., Ind. Eng. Chem. Process Des. Dev. 8(3), 385-391 (1969), doi `10.1021/i260031a015`, with its correction (9(4), 640, 1970). Weekman (1968), on conversion in fixed beds, was not read for this page.
- **Data:** Figs. 2 to 5 (moving-bed points) and 7 and 10 (model curves), DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In the cracking model of Weekman and Nace (1970), moving, fluid and fixed beds give the same gasoline yield at equal conversion of gas oil, in a fixed bed at each instant; what a fixed bed collects over a run depends also on how much activity the catalyst keeps late in the run.** For a run of `10 min` that converts half of the gas oil, this page computes 26 % <!-- claim: h_exp --> gasoline by weight if the activity falls exponentially and 36 % <!-- claim: h_powr --> if it falls as a power of time (same ratios of the rate constants, space velocity set for this conversion), against 38 % <!-- claim: curve_exp --> at an instant with this conversion. The value for exponential decay was already in Weekman (1969, Fig. 3); the comparison of the two laws is this page's. The moving-bed conversions of the 1970 paper favour a catalyst that keeps some activity after `5 min`, as with the power law; the 1969 paper fits exponential decay, with other constants, to fixed-bed runs over another catalyst. The model assumes plug flow of the vapour and one loss of activity, with time alone, for both cracking steps in every bed. The 26 % <!-- claim: h_exp --> needs a space velocity lower than any run plotted in the 1970 paper, and both yields need, early in the run, conversions higher than any plotted there.

- **Run length.** At 50 wt% conversion the two laws differ clearly only in the longest of four runs: at `5 min` they give 35.3 % <!-- claim: y_half_exp_5 --> (exponential) and 35.9 % <!-- claim: y_half_powr_5 -->. The largest yields already differ at `5 min`: 41.4 % <!-- claim: c4_5 --> against 46.4 % <!-- claim: best_same_r_10 -->, both at space velocities below the paper's runs.
- **Paper's space velocities.** At the lowest, `1.5 1/h`, a `10 min` run with exponential decay converts 39.0 % <!-- claim: s15_eps --> and collects 24.5 % <!-- claim: s15_exp --> gasoline. The power law reaches this conversion at a higher space velocity and collects 28.9 % <!-- claim: s15_pow -->.
- **Late activity.** With exponential decay up to `5 min` and the power law after it, the `10 min` run collects 34.5 % <!-- claim: swap_exp_pow --> at 50 wt% conversion; in the reverse order it collects 30.0 % <!-- claim: swap_pow_exp -->. In both cases the rate constant jumps at `5 min`, up in the first and down in the second, and part of the effect comes from that jump.
- **Evidence.** The points come from one laboratory moving bed. On conversion, the power law has about half the standard deviation of the exponential law; other laws that keep some activity do about as well. On gasoline, the two printed laws do about equally well.
- **Misprints.** Eq. 17 (p. 399) needs y1/r2 for the printed y1/r1 (Weekman's published correction of the same equation in the 1969 paper has this factor); Table 4 (p. 403), fluid bed, needs K1 for K0.
- **Limits.** The 1970 paper limits its fixed-bed curve to yields "prior to any time averaging" (p. 402). This page does not use the fixed-bed points of Weekman (1969) and does not decide what a real fixed bed collects.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (decay laws, the common curve, the collected product, the beds solved with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
