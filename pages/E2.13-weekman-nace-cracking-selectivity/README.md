# E2.13: Weekman and Nace (1970): the gasoline a fixed bed collects depends on the activity left late in the run

Weekman and Nace (1970) describe catalytic cracking of gas oil to gasoline, and on to gas and coke, over a catalyst that decays within minutes, in moving, fluid and fixed beds. The page rebuilds the model with both decay laws of the paper, computes the gasoline that a fixed bed collects over a run, which the paper does not print, and scores both laws on the digitised points.

- **Structures:** `S2` (steady plug flow)
- **Reference:** V. W. Weekman, Jr. and D. M. Nace, AIChE J. 16(3), 397-404 (1970), doi `10.1002/aic.690160316` (journal page = PDF page + 396). Its refs. 16 and 17 on fixed beds (Weekman 1968 and 1969) were not read for this page.
- **Data:** Figs. 2 to 5 (moving-bed points) and 7 and 10 (model curves), DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Weekman and Nace show that at equal conversion a moving bed, a fluid bed and a fixed bed at one instant give the same gasoline yield; what a fixed bed collects over a run also depends on the activity left late in it.** At `50 wt%` collected conversion in `10 min` the curve gives 38 % <!-- claim: curve_exp --> gasoline, exponential decay 26 % <!-- claim: h_exp --> and power-law decay 36 % <!-- claim: h_powr --> by weight (same rate ratios; the exponential case needs 0.65 <!-- claim: h_exp_S --> 1/h, a space velocity below the paper's range). Moving-bed conversions read from Fig. 4 give a mean rate constant of about 1.1 <!-- claim: c16_fig4 --> 1/h between 5 and `10 min`, against 0.18 <!-- claim: c16_exp --> (exponential) and 1.22 <!-- claim: c16_pow --> (power law). The model assumes plug flow and equal, time-only decay; the page does not settle what a real fixed bed collects.

- **Run length.** The laws differ clearly in the long run only: at `5 min` the exponential law collects 35.28 % <!-- claim: y_half_exp_5 -->. The power law gives one yield for every run length by construction; in short runs that rests on its extrapolation to zero age.
- **Largest collected yield.** With the best space velocity for each run the exponential law falls from 50.2 % <!-- claim: c4_1.25 --> at `1.25 min` to 26.5 % <!-- claim: c4_10 --> at `10 min`; the power law with its own rate ratios gives 47.8 % <!-- claim: c5_pow -->. Several of the space velocities lie outside the paper's range.
- **Points.** On the conversions the power law has about half the standard deviation of the exponential law; on the gasoline yields of Fig. 5 the two score alike. Other laws that keep some activity fit the conversions about as well.
- **Not below the curve everywhere.** Above a collected conversion of 96.0 % <!-- claim: above_min --> to 96.8 % <!-- claim: above_max -->, depending on law and run, the collected yield lies above the common curve.
- **Misprints.** Eq. 17 (p. 399) prints y1/r1 where y1/r2 is needed: only then is the yield zero at zero conversion. Table 4 (p. 403), fluid bed, has K0 under the root for K1. Table 1 (p. 400), fixed bed with power-law decay, has no run time; Table 2 (f) has it.
- **Limits.** The paper reports that exponential decay matched earlier fixed-bed data (p. 399). It limits its common curve for a fixed bed to "prior to any time averaging" (p. 402). One decay function for all beds is its assumption and is not tested here.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (decay laws, the common curve, the collected product, the beds solved with pymrm, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
