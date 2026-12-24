# D2.6: Mehta, Sams and Luss (1981), wrong-way behaviour of a packed bed

P. S. Mehta, W. N. Sams and D. Luss, "Wrong-way behavior of packed-bed reactors: 1. The
pseudo-homogeneous model", *AIChE J.* **27**(2), 234-246 (1981), doi:10.1002/aic.690270210.
After a step down of the feed temperature of an adiabatic packed bed with a first-order
exothermic reaction, the exit temperature rises before it falls. The paper derives the peak
from steady states using eq 59 (corrected here) at the exit of a finite first-order
adiabatic bed and eq 34 in the long-bed limit, which "depends only on" gamma, beta and
theta (p. 238). It states that the peak is "independent of v_c" (p. 244). The page solves
the full transient model with pymrm, in the frame of the temperature front, at the printed
condition of Figs 9, 10 and 13 (`gamma = 12`, `beta = 0.15`, `theta = 0.98`, `v_c = 500`,
bed length `2`), checks additional finite-bed cases and v_c values, and evaluates the
limiting-peak curves of Figs 4 and 5.

## Findings

- Eq 59 (corrected) is the finite-bed peak. The model's exit temperature rises on
  997 <!-- claim: r3_eq43_rising_steps --> of 997 <!-- claim: r3_eq43_n_steps --> sampled increments
  from t = z_r/v_c (the paper's line OBC) through front arrival (eq 43), consistent with the peak y_- on the front at
  t = z_r. It
  comes from the paper's front ODEs (eqs 50 to 53) in the Newton system: extrapolated in the
  time step it is 1.30177 <!-- claim: r3_peak_ext --> against eq 59's
  1.30177 <!-- claim: r3_eq59 -->, 0.0084 <!-- claim: r3_peak_in_err --> of its error
  estimates apart. That checks the closed form and its correction, not a second route to the
  peak. The box scheme on the characteristic grid (a second code, no closed forms), extrapolated in its step, meets eq 59
  to 1e-9 <!-- claim: v2_box_max_rel -->, but its front values also come from eqs 50 to 53
  (trapezoidal rule), so no check here reaches the peak without the front ODEs. The front ODEs see no grid, so the
  peak does not depend on the cell count.
- Eq 34 is the long-bed upper limit, not the finite-bed peak: p. 242 calls eq 57 with
  y_n = theta + beta (which is eq 34) "an upper limit on the highest temperature in the
  reactor"; at the printed condition it
  is 0.0024024 <!-- claim: r3_gap --> higher, 1.5818 % <!-- claim: r3_gap_frac --> of the
  excursion. For theta in [`0.97`, `0.999`] and a bed of length 2, eq 34 exceeds eq 59 by `0.01` at
  theta = 0.97452 <!-- claim: r4_theta_gap_001 --> and by `0.1` at
  0.97063 <!-- claim: r4_theta_gap_01 -->, and by more at lower theta; at theta `0.97` it gives
  2.4032 <!-- claim: r4_yp_97 --> against 2.1220 <!-- claim: r4_ym_97_zr2 --> (length 2) and
  1.3028 <!-- claim: r4_ym_97_zr1 --> (length 1). The gap closes asymptotically exponentially with bed
  length, at 3.9770 <!-- claim: r4_longbed_rate_45 --> per unit length between lengths 4 and 5,
  approaching the decay rate f(theta + beta) = 3.9770 <!-- claim: r4_f_thb --> of the
  remaining reactant fraction in the new steady state.
- The peak is independent of v_c by construction (the front ODEs hold no v_c). At three
  sampled values of tau = (t - z_r/v_c)/(1 - 1/v_c), the extrapolated exit values across
  four v_c values from `2` to `5000` spread by a fraction of the largest error estimate at each tau, the
  largest ratio 0.35 <!-- claim: r5_spread_over_err_tau1.9 --> at tau = `1.9`
  (largest spread 0.0020812 <!-- claim: r5_spread_tau1.98 -->).
- On the tested fixed grid in z, upwind with implicit Euler at 1600 cells captures
  35.13 % <!-- claim: r6_share_1600 --> of the excursion, and the successive differences grow
  (largest observed order -0.093 <!-- claim: r6_order_max -->), so these levels give no basis
  for a limit extrapolation.
  This is upwind at a contact discontinuity in any code; the front frame removes the
  discontinuity from the grid.
- Misprints: eq 13b lacks exp(-gamma) on its second term, eq 59 has theta exp(gamma/theta) not
  divided by gamma (as printed its only positive root at the printed condition, y_- = 0.67553 <!-- claim: r3_eq59_printed_root -->,
  lies below the feed temperature theta and outside the peak range), eq 46 has the wrong sign
  on both E1 terms. The page checks corrected eq 13b against DOP853 of the steady balance and
  checks the corrected transient solution with a box scheme on the characteristic grid, which
  needs no closed forms.

## Things to know before reusing this

- When v_c is close to 1, the paper expects fluid-solid heat transfer resistance and axial
  dispersion of energy "to reduce considerably the peak temperature" (p. 244). Neither the
  paper nor the page computes that.
- Eq 34 is not wrong: it is the long-bed limit the paper says it is (p. 242). For a bed of finite length use
  corrected eq 59, not the printed one (see Misprints above).
- The paper calls high peaks "unrealistically high values" (p. 239); the page shades y > 2 as a caution about physical interpretation.
- Not covered: intraparticle diffusion (phi_0 > 0; the effectiveness factor for intermediate
  phi_0 is not stated, so reproducing the paper's figures would require assuming one), cooled first-order transients, multiplicity, part 2 of the series.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `characteristics.py` | closed forms (eqs 13a, 13b, 34, 35, 39 to 41, 45, 46, 48, 59, corrected where misprinted), steady states, and the box scheme on the characteristic grid (scipy) |
| `model.py` | `FrontFrame` (the bed in the frame of the temperature front, pymrm) and `LabFrame` (fixed grid in z) |
| `test_model.py` | fast offline checks |
| `agreement.json` | the page's registered claims and how CI checks them |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/mehta-sams-luss-1981-printed.csv` | the printed parameters and completion lengths, as strings, with their provenance sidecar |
| `data/check_values.csv` | values of the page's functions at test conditions from a second route, asserted before any claim |

## Corrections

- 2026-12-23: advised "Use eq 59 for a bed of finite length" without saying which form. Eq 59 as printed (p. 242) gives 0.67553 <!-- claim: r3_eq59_printed_root --> at the printed condition, below the feed temperature; the corrected form gives 1.30177 <!-- claim: r3_eq59 -->.
