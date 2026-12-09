# C2.4: methanol synthesis, Graaf's printed three-reaction LHHW model against the paper's own evidence

Graaf, Stamhuis and Beenackers (1988) print the rate law of their final model A3B2C3 (eqs 43-51) and argue from a
spinning-basket reactor that methanol forms from both CO and CO2 (Fig. 3, Table 6). This page puts the printed model
in the paper's own perfectly mixed reactor and asks whether it reproduces that evidence. It also provides the rate law
as an importable API for the methanol reactor page D3.3.

- **Structures:** `S1` (steady perfectly mixed reactor, algebraic)
- **Reference:** G. H. Graaf, E. J. Stamhuis and A. A. C. M. Beenackers, Chem. Eng. Sci. 43(12), 3185-3195 (1988),
  doi 10.1016/0009-2509(88)85127-3, read in full from the page images. The equilibrium constants come from Graaf et
  al. (1986), which was not consulted; the page uses the forms quoted by Vanden Bussche and Froment (1996, page C2.5).
- **Data:** the printed constants and Tables 5, 6, 7, 8, 9 and 10, extracted from the page images; eye readings of
  the Fig. 3 lines as an overlay only. No measured rate is printed, so none is used.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Graaf's printed A3B2C3 model, put in the paper's perfectly mixed reactor, reproduces the water overshoot behind the paper's evidence for two
methanol routes and puts a CO2 share of the methanol below Table 6's that is consistent with the model's own scatter.**

- Water rises above the shift equilibrium at all three pressures of feed 7: the maximum of Q2/Kp2 is
  1.237 <!-- claim: c3_peak_p15 -->, 1.717 <!-- claim: c3_peak_p30 --> and 2.204 <!-- claim: c3_peak_p50 -->, and
  with the CO2 route removed its largest value over the window (Fig. 3's range extended down toward the small-flow limit, where it sits) is 0.972 <!-- claim: c3_noC_sup_max -->; each maximum stays more than ten per cent above 1 after the five per cent
  allowance on Q2 and the lower standard-state reading.
- At the Table 6 points (matched Q2 on the high-flow branch, three pressures, two standard-state readings, a five per
  cent allowance on Q2) Q2 is matched and the model's water is within -0.044 <!-- claim: c5_eW_min --> to
  0.077 <!-- claim: c5_eW_max --> (relative); the free quantity, methanol, deviates by
  -0.017 <!-- claim: c5_eM_min --> to 0.424 <!-- claim: c5_eM_max -->, and the model puts 50.3 <!-- claim: c5_s_true_min --> to
  51.9 <!-- claim: c5_s_true_max --> per cent of the methanol on the CO2 route, below the share Table 6 prints. The
  water-to-methanol ratio from which Table 6 infers its split gives a one-sample z statistic against Table 7's scatter
  between -0.92 <!-- claim: c5_z_lo --> and -0.55 <!-- claim: c5_z_hi -->: consistent by the page's rule. Three rows decide no bias.
- The quoted equilibrium correlation reproduces Table 6's printed Kp2 within 0.64 <!-- claim: c1_Kp2_halfunits -->
  half-units of its last digit. Table 9's gas entropy of CO2 lies 9.1 <!-- claim: c6_Sgas_CO2_gap_shomate --> J/(mol K)
  from two independent routes (misprint M5); five misprints are listed on the page.

Nothing printed allows a run-by-run comparison or a refit.

## Numerical error

There is no discretised model. The reactor and equilibrium solves are checked by residual_check and by second routes
(closed-form shift, derivative root of the maximum, one Newton solve per matched point); a round-off companion at a
tighter tolerance and every value of check_values.csv bound them. pymrm contributes newton, NumJac and find_roots;
scipy.optimize would do the same.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the D3.3 interface `GraafKinetics`,
`equilibrium_constants`, `fugacities_ideal`, and the page's `SpinningBasket` and `equilibrium_composition`),
`closed_form.py` (second routes), `test_model.py`, `data/` (printed constants and tables, the Fig. 3 readings and the
independent check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written
by the notebook.
