# B3.4: Sohn's law of additive reaction times, where its error is largest

Sohn (1978) proposes that the time a pellet needs to reach a conversion is the sum of the time without intrapellet diffusion resistance and the time under diffusion control (his Eq. [1]). He calls the law exact for a nonporous solid, compares it with exact porous-pellet curves at one modulus (Figs. 1 and 2) and prints no number for the deviation. This page computes the exact porous pellet two ways with pymrm (a time-free BVP and Sohn's time march, which share the grid and the spatial operators), checks both against independent shooting and Chebyshev values, measures the law's error across the modulus range 0.3 to 10, and tests the paper's statements about where the agreement is worst.

- **Structures:** `S3` (steady pellet BVP at every time), `S1` (the law's differential form in time)
- **Reference:** H. Y. Sohn, Metall. Trans. B 9B, 89-96 (1978), doi:10.1007/bf02822675, read in full from the page images.
- **Data:** Figs. 1 and 2 digitised for an overlay and one count (computed curves, not experiment); independent check values with a provenance sidecar
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**For a nonporous solid the law reproduces B3.1's pymrm shrinking core, as Sohn states (tested at sigma_s = 1, Sh* = 10: slab at five conversions, cylinder and sphere at X = 0.5). For a porous sphere with Sohn's own kinetics the largest amount by which the law runs ahead of the exact conversion is 0.0924 <!-- claim: R3_peak_dXmax_n1 --> (Erofeev n = 1) and 0.0828 <!-- claim: R3_peak_dXmax_n3 --> (n = 3), reached at sigma-hat_N = 2.968 <!-- claim: R3_peak_sigma_n1 --> and 2.453 <!-- claim: R3_peak_sigma_n3 -->, near the lower edge of Sohn's diffusion-control regime (sigma-hat_N > 3), not at sigma-hat_N = 1, where it is 0.0429 <!-- claim: R3_dXmax_n1_s1 --> and 0.0558 <!-- claim: R3_dXmax_n3_s1 --> (Sohn: "largest" there, p. 92).** The law has no diffusion resistance at X = 0, so it runs ahead early; at sigma-hat_N = 1 it falls behind late (R2).

- Sohn does not define "deviation". Read as the largest conversion gap at equal time (the page's metric, what his Figs. 1 and 2 show), his statement that it is largest at sigma-hat_N = 1 fails for the system of his paragraph (n = 3): the gap at 1.5 exceeds that at 1 by 0.0185 <!-- claim: R3_margin_s1p5_minus_s1_n3 -->, against a numerical error of 3.9e-10 <!-- claim: v4_p1_rich_maxdev -->. Read as the relative time error at half conversion it fails too (-0.0723 <!-- claim: R3_relt_X0p5_n3_s1p5 --> at 1.5, -0.0568 <!-- claim: R3_relt_X0p5_n3_s1 --> at 1). Read as the late underprediction it nearly holds: that is largest, within the searched range 0.7 to 1.5, at sigma-hat_N = 1.0775 <!-- claim: R3_dXmin_peak_sigma_n3 -->. For n = 3 the relative time error is largest at 1.5 among the moduli 1, 1.5, 2, 3; the peak near the diffusion-control edge belongs to the law-ahead conversion gap.
- Under Sohn's Fig. 8 rate-constant ramp the largest gap (law minus exact) is -0.0554 <!-- claim: R5_dXmax_fig8 -->, the law behind; a ramp ten times faster gives +0.0697 <!-- claim: R5_dXmax_ramp5000 -->, larger in magnitude, so on Fig. 8's linear ramp his expectation of better agreement fails for a ramp ten times faster and holds for one ten times slower; the page tests no other factor.
- A varying bulk concentration alone does not change the law's error at equal tau: the state is the constant-concentration state at the integrated concentration (derived on the page and checked by the march for one history, Y = 1/(1 + t)).

## Limits

Sh* = inf, the modulus scan, the deviation metrics, the two extra ramp factors and the concentration history of the time-change check are the page's choices (labelled CHOSEN on the page). The page records three misses of planned windows: the slab gap of R1 is at round-off level above its planned window, and the raw 400-cell value of the n = 1 crossing time is further from its check value than the planned raw window (the Richardson values are within theirs), and the coarsest triple of the R1 shell ladders is below the planned order window. The page does not claim that Sohn's exact curves are wrong (his exact curves sit up to 1.36 <!-- claim: r2_max_offset_fig1 --> and 1.86 <!-- claim: r2_max_offset_fig2 --> reading errors off the page's; his method is not described), that the law is poor, or anything beyond first-order gas kinetics, an isothermal pellet, constant D_e and Sh* = inf.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the exposure BVP and Sohn's march by pymrm, the R1 shell check), `closed_form.py` (second routes: closed forms, shooting, a Chebyshev march), `test_model.py`, `data/check_values.csv` and `data/sohn-1978-figs1-2.csv` with their sidecars, `meta.yaml`. The agreement file `agreement.json` is written by the notebook.
