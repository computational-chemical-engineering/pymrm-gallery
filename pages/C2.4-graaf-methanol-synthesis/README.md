# C2.4: methanol synthesis, Graaf's printed three-reaction rate law and the excess of water behind the paper's CO2 route to methanol

**The printed rate law of Graaf, Stamhuis and Beenackers (1988), model A3B2C3, put in the paper's own perfectly mixed
reactor, gives the excess of water over the shift equilibrium from which the authors infer that methanol also forms
directly from CO2.** Q2/Kp2 (CO times H2O over CO2 times H2 in the outlet gas, divided by its value at shift
equilibrium; above 1 there is excess water) peaks at 1.24 <!-- claim: c3_peak_p15 -->, 1.72 <!-- claim: c3_peak_p30 --> and 2.20 <!-- claim: c3_peak_p50 --> at 15, 30 and 50 bar, all at 499.3 K, and
without the CO2 route it stays below 1 at every flow computed. The paper itself draws the model's lines through its
runs; the page recomputes them from the printed constants. For the three runs from which the authors infer that both
CO and CO2 form methanol (their Table 6), the model puts 51.4 <!-- claim: c5_s_true_min --> to 51.9 <!-- claim: c5_s_true_max --> % on the CO2 route against the paper's 56 to
61 %; three runs cannot settle this difference, because with the scatter of the paper's runs around the model any
water-to-methanol ratio between 38 <!-- claim: c5_pass_lo --> and 80 <!-- claim: c5_pass_hi --> % would pass the page's test. The runs are plotted in the paper and not
digitised here, so there is no run-by-run comparison and no new fit.

The rate law is also an importable API (`model.py`), used by the methanol reactor page D3.3.

- **Structures:** `S1` (steady perfectly mixed reactor, algebraic)
- **Reference:** G. H. Graaf, E. J. Stamhuis and A. A. C. M. Beenackers, Chem. Eng. Sci. 43(12), 3185-3195 (1988),
  doi 10.1016/0009-2509(88)85127-3, read in full from the page images. The equilibrium constants come from Graaf et
  al. (1986), which was not consulted; the page uses the forms quoted by Vanden Bussche and Froment (1996, page C2.5).
- **Data:** the printed constants and Tables 5, 6, 7, 8, 9 and 10, extracted from the page images; eye readings of
  the Fig. 3 lines as an overlay only. The measured rates are only plotted (Fig. 4) and not digitised, so none is used.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

- Water rises above the shift equilibrium at all three pressures of feed 7: the maximum of Q2/Kp2 is
  1.237 <!-- claim: c3_peak_p15 -->, 1.717 <!-- claim: c3_peak_p30 --> and 2.204 <!-- claim: c3_peak_p50 -->, and
  with the CO2 route removed the ratio is 0.972 <!-- claim: c3_noC_sup_max --> at the lowest flow computed
  (1e-5 m3/(s kg), below the range of Fig. 3, and lower from 1e-4 up). Without the CO route instead (k_A3 at 1e-12 of its printed value, zero in effect) the maxima are higher,
  1.55 <!-- claim: c3_noA_peak_p15 -->, 2.21 <!-- claim: c3_noA_peak_p30 --> and 2.86 <!-- claim: c3_noA_peak_p50 -->, so the excess of water says
  nothing about the CO route. Each maximum stays more than ten per cent above 1 after the five
  per cent allowance on Q2 and the lower standard-state reading. Over the printed interval of the pre-exponential of
  k_B2 alone (67 %, eq 47 on p. 3192) the 50 bar maximum runs from 1.9 <!-- claim: c3_kB2hi_peak_p50 --> to
  2.8 <!-- claim: c3_kB2lo_peak_p50 -->.
- At the Table 6 points, each at the pressure its arrow in Fig. 3 gives (15, 30 and 30 bar; two standard-state readings, a
  five per cent allowance on Q2), Q2 is matched and the model's water is within -4.4 % <!-- claim: c5_eW_min --> to
  +7.5 % <!-- claim: c5_eW_max --> while methanol deviates by -1.7 % <!-- claim: c5_eM_min --> to
  +31 % <!-- claim: c5_eM_max --> (the model reaches the same Q2 at a lower flow than the run), and the model puts 51.4 <!-- claim: c5_s_true_min --> to
  51.9 <!-- claim: c5_s_true_max --> % of the methanol on the CO2 route, below the 56 to 61 % that Table 6 prints. The
  water-to-methanol ratio from which Table 6 infers its split gives a one-sample z statistic against Table 7's scatter
  between -0.77 <!-- claim: c5_z_lo --> and -0.58 <!-- claim: c5_z_hi -->: consistent by the page's rule, |z| < 2. Three
  rows decide no bias. The rule is coarse: with Table 7's scatter (the 89 runs of feeds 1 to 5) any model ratio between
  38 <!-- claim: c5_pass_lo --> and 80 <!-- claim: c5_pass_hi --> % would pass.
- The quoted equilibrium correlation reproduces Table 6's printed Kp2 within 0.64 <!-- claim: c1_Kp2_halfunits -->
  half-units of its last digit. Table 9's gas entropy of CO2 disagrees with two independent routes by
  9.1 <!-- claim: c6_Sgas_CO2_gap_shomate --> J/(mol K), cause not established; the page also lists four misprints.

The runs are plotted, not tabulated: Fig. 4 shows the rates of the 18 feed-6 runs and Fig. 3 the ratio Q2/Kp2 of the
feed-7 runs, each with the model's lines. This page digitises neither set of runs, so it makes no run-by-run comparison
and no refit.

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

## Corrections

- 2026-12-23: said "Nothing printed allows a run-by-run comparison or a refit." The paper plots its runs with the model's
  lines: the feed-7 runs in Fig. 3 and the rates of the 18 feed-6 runs in Fig. 4. This page does not digitise them.
- 2026-12-23: said that the pressure of each Table 6 run is not printed, and ran each row at 15, 30 and 50 bar. The arrows
  of Fig. 3 mark these runs (p. 3190): row 1 is at 15 bar, rows 2 and 3 at 30 bar. At these pressures the model's methanol
  deviates by up to +31 % <!-- claim: c5_eM_max --> (stated: "0.424", relative) and it puts 51.4 <!-- claim: c5_s_true_min -->
  to 51.9 <!-- claim: c5_s_true_max --> % on the CO2 route (stated: "50.3" to "51.9").
- 2026-12-23: said "What the page adds to the paper is the test itself". The paper draws the model through the runs of
  Fig. 3 and calls the agreement good (p. 3191). The page adds the reactor without the CO2 route, the model at the
  Table 6 points and the importable rate law.
- 2026-12-23: offered `equilibrium_composition` for "a feed" without a warning about inerts. It returns mole fractions
  of the five species that sum to 1, so with an inert they are too high; the extents are right, and the page shows how to
  get the mole fractions from them.
- 2026-12-23: said that the activity behind the Fig. 3 lines cannot be checked from the paper. The page now prints the one
  factor on all three rates that would put the model's crossings of 1 where the lines have them; whether this is the
  activity the authors used is not established, because they print no value for feed 7.
- 2026-12-23: called Table 9's gas entropy of CO2 a misprint (M5). It disagrees with two independent routes by 9.1 J/(mol K);
  the cause is not established.
