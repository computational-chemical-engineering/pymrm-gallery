# H1.15: Cechetto et al. (2021): hydrogen recovery from ammonia in a Pd-Ag membrane reactor, against the limit set by the pressure ratio

Cechetto et al. (2021) crack ammonia over a ruthenium catalyst with a palladium-silver membrane in the bed and measure conversion, hydrogen recovery and purity. The page turns the printed conversions and recoveries into the hydrogen pressure of the leaving gas, compares it with the permeate, and asks which change would recover more hydrogen. A packed-bed model with a family of rate and permeation laws, fitted to the runs, shows where the first answer ends.

- **Structures:** `S2` (packed bed), `S3` (membrane)
- **Reference:** V. Cechetto, L. Di Felice, J. A. Medrano, C. Makhloufi, J. Zuniga and F. Gallucci, Fuel Processing Technology 216, 106772 (2021), doi `10.1016/j.fuproc.2021.106772`. The paper is experimental; the reactor model is the page's own.
- **Data:** Tables 3 to 5 and values printed in the text (tier 2); Figs. 3 and 6 to 9, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**At `450 °C` and `0.5 L_N/min`, with the permeate at 1 bar, the recovery is held by the pressure ratio across the membrane more than by the membrane or the catalyst.** The gas leaves with 1.1845 <!-- claim: pexit_T3_P2 --> bar of hydrogen at 2 bar and 1.0753 <!-- claim: pexit_T3_P6 --> bar at 6 bar. Doubling the feed pressure gained 36.8 <!-- claim: gain_2to4 --> points (2 to 4 bar) and 13.8 <!-- claim: gain_3to6 --> points (3 to 6 bar); the room below the limit at the lower pressure, all that a better membrane or catalyst could have added there, was 16.867 <!-- claim: room_T3_P2 --> and 4.7333 <!-- claim: room_T3_P3 --> points. This is arithmetic on printed numbers.

- **Where it ends.** At 5 bar and `1.0 L_N/min` 13.767 <!-- claim: room_T4_q10 --> points are open. In the 7 <!-- claim: c9_count --> closures with both resistances that describe the ten runs, half the permeate pressure beats twice the reactor at `0.6 L_N/min`. At `1.0 L_N/min` the advantage is gone: the margin runs from -5.3297 <!-- claim: c9_margin_10_min --> points to 0.3346 <!-- claim: margin10_tk50_both --> points.
- **Not at lower temperature.** At 400 °C and 4 bar 37.289 <!-- claim: room_T5_400 --> points are open, although the exit hydrogen pressure is also low, because ammonia is left.
- **A series not used.** All digitised points of Fig. 9 (560 h at 3 bar), 26 <!-- claim: c17_below --> of 26, stay below the ceiling; the highest leaves 1.4933 <!-- claim: c17_room_least --> points.
- **What the fits do not show.** With complete decomposition both a membrane and a film resistance are needed. Film only with a first-order rate, its rate constant raised by a factor 1.2614 <!-- claim: k_factor_film -->, comes within 0.90448 <!-- claim: rms_first_film_free --> points rms, so the runs do not show that two resistances act. A linear membrane law fits as well as Sieverts' law (0.53065 <!-- claim: rms_linear_both --> points rms).
- **Inconsistency in the paper.** Page 3 gives ideal H2/N2 selectivities above 500,000 and above 400,000. The first follows from the printed permeances; for the double-sealed membrane they give about a tenth of the second.
- **Limits.** The permeate pressure under vacuum is not printed; the page gives upper bounds only. The purity estimate from the printed N2 permeance holds for the double-sealed membrane; for the dead-end one it gives 0.2517 <!-- claim: c14_dead --> of the measured impurity. All closures are fitted, so none of their constants is a property. The thresholds of the claims were set with the planning values known.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the ceiling and exit pressure, the closures, the reactor solved by `pymrm.newton`, the marching and quadrature routes, and the studies for the break table), `test_model.py`, `data/` (tables, text values, digitised figures and the check values), `agreement.json` (written by the last cell).
