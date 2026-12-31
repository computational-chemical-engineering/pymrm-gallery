# D2.6: Mehta, Sams and Luss (1981), wrong-way behaviour of a packed bed

P. S. Mehta, W. N. Sams and D. Luss, "Wrong-way behavior of packed-bed reactors: 1. The
pseudo-homogeneous model", *AIChE J.* **27**(2), 234-246 (1981), doi:10.1002/aic.690270210.

Cut the feed temperature of a packed bed with an exothermic reaction, and the outlet can
first get hotter: fresh reactant passes the slowly moving cold front and burns in the part
of the bed that is still hot. Mehta, Sams and Luss (1981) give the height of that peak from
the new steady state alone, without solving the transient, for an irreversible first-order
reaction in an adiabatic bed with plug flow. At their condition (activation energy `12` times
$RT_0$, adiabatic temperature rise `15 %` of the old feed temperature $T_0$, residence time `2`
divided by the rate constant at $T_0$) a feed that is `2 %` colder on the absolute scale raises the
outlet from 1.150 <!-- claim: r3_yi_exit --> to 1.302 <!-- claim: r3_eq59 --> times $T_0$, before it drops to 1.129 <!-- claim: r3_yn_exit -->. **Use
their formula (eq 59, with a misprint corrected) for the peak of the plug-flow model, not for
the peak of a real bed: axial heat dispersion flattens it, and with a Peclet number of `500` only
23.6 % <!-- claim: r7_share_500 --> of that rise is left at this condition.** The Peclet number (superficial velocity times bed length
times volumetric heat capacity of the fluid, over the effective axial heat conductivity) is
chosen by this page, and the share is computed for this bed only, with a reactant front `500` times
faster than the temperature front: compute your own bed with `model.DispersedBed`.

The page solves the full transient model with pymrm at the printed condition of Figs 9, 10
and 13 (`gamma = 12`, `beta = 0.15`, `theta = 0.98`, `v_c = 500`, bed length `2`), checks
additional finite-bed cases and v_c values, evaluates the limiting-peak curves of Figs 4 and
5 (eq 34, the long-bed limit), and adds axial heat dispersion.

## Findings

- Eq 59 (corrected) is the exit peak of the plug-flow model. A run on a fixed grid that holds no
  front equation (the temperature is moved one cell per step) extrapolates to
  1.30165 <!-- claim: r7_plug_peak --> against eq 59's 1.30177 <!-- claim: r3_eq59 -->,
  0.38 <!-- claim: r7_plug_in_err --> of its error estimates apart; eq 34 is
  8.04 <!-- claim: r7_eq34_in_err --> estimates away. The model in the frame of the front takes the
  peak from the paper's front ODEs (eqs 50 to 53), which eq 59 integrates: extrapolated in the
  time step it is 1.30177 <!-- claim: r3_peak_ext -->, 0.0084 <!-- claim: r3_peak_in_err --> of its error
  estimates from eq 59. The box scheme on the characteristic grid (a second code, no closed forms)
  uses the same front ODEs and, extrapolated in its step, meets eq 59 to 1e-9 <!-- claim: v2_box_max_rel -->.
- Axial heat dispersion flattens the peak, also at v_c = `500`. At Peclet numbers of `500` and
  `1600` (chosen by this page) the exit peak is 1.1858 <!-- claim: r7_peak_500 --> and
  1.2037 <!-- claim: r7_peak_1600 -->, and the rise is 23.6 % <!-- claim: r7_share_500 --> and
  35.4 % <!-- claim: r7_share_1600 --> of the plug-flow excursion.
- The model's exit temperature rises on
  997 <!-- claim: r3_eq43_rising_steps --> of 997 <!-- claim: r3_eq43_n_steps --> sampled increments
  from t = z_r/v_c (the paper's line OBC) through front arrival (eq 43), consistent with the peak
  y_- on the front at t = z_r.
- The paper's own curves support the correction: digitised by eye (line width about `0.002`), the peak
  of Fig. 13 is at about `1.307` and the front of Fig. 10 at t = `1.6` at about `1.297`, slightly above
  corrected eq 59 (`1.302` and `1.293`), in Fig. 13 even above the upper limit eq 34, cause not established; the root of eq 59 as printed lies below the feed temperature.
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
- In the model the peak is independent of v_c, a prediction that the authors say "violates
  physical intuition" (p. 244); it follows by construction (the front ODEs hold no v_c). At three
  sampled values of tau = (t - z_r/v_c)/(1 - 1/v_c), the extrapolated exit values across
  four v_c values from `2` to `5000` spread by a fraction of the largest error estimate at each tau, the
  largest ratio 0.35 <!-- claim: r5_spread_over_err_tau1.9 --> at tau = `1.9`
  (largest spread 0.0020812 <!-- claim: r5_spread_tau1.98 -->).
- On a fixed grid in z, upwind with implicit Euler at 1600 cells captures
  35.13 % <!-- claim: r6_share_1600 --> of the excursion, and the successive differences grow
  (largest observed order -0.093 <!-- claim: r6_order_max -->), so these levels give no basis
  for a limit extrapolation.
  This is the numerical diffusion of upwind with implicit Euler, in any code; in the front
  frame the temperature is not transported, so it has none.
- Misprints: eq 13b lacks exp(-gamma) on its second term, eq 59 has theta exp(gamma/theta) not
  divided by gamma (as printed its only positive root at the printed condition, y_- = 0.67553 <!-- claim: r3_eq59_printed_root -->,
  lies below the feed temperature theta and outside the peak range), eq 46 has the wrong sign
  on both E1 terms. The page checks corrected eq 13b against DOP853 of the steady balance and
  checks the corrected transient solution with a box scheme on the characteristic grid, which
  needs no closed forms.

## Things to know before reusing this

- Eq 59 is the peak of the plug-flow model of an adiabatic bed with fluid and solid at one
  temperature, an irreversible first-order reaction and no diffusion resistance in the particles,
  after a step down of the feed temperature (in Fig. 13 a Thiele modulus of `0.5` lowers the peak
  to about 1.20 (read from Fig. 13)). The paper expects fluid-solid
  heat transfer resistance and axial dispersion of energy "to reduce considerably the peak
  temperature" when v_c is close to 1 (p. 244); it also says that below a critical feed temperature phenomena
  outside the model must lower the peak (p. 239). Large v_c is no protection against dispersion: see
  the shares above at v_c = `500`. For a real bed add the dispersion (`model.DispersedBed`), and
  heat transfer between fluid and solid where it matters; the page does not compute the latter.
- Within the model use corrected eq 59, not the printed one, for a bed of finite length; eq 34 is
  the long-bed limit, as the paper says (p. 242).
- The paper calls high peaks "unrealistically high values" (p. 239); the page shades y > 2 as a caution about physical interpretation.
- Not covered: intraparticle diffusion (phi_0 > 0; the effectiveness factor for intermediate
  phi_0 is not stated, so reproducing the paper's figures would require assuming one), cooled first-order transients, multiplicity, part 2 of the series.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `characteristics.py` | closed forms (eqs 13a, 13b, 34, 35, 39 to 41, 45, 46, 48, 59, corrected where misprinted), steady states, and the box scheme on the characteristic grid (scipy) |
| `model.py` | `FrontFrame` (the bed in the frame of the temperature front), `LabFrame` (fixed grid in z, upwind) and `DispersedBed` (fixed grid in z, axial heat dispersion), all with pymrm |
| `test_model.py` | fast offline checks |
| `agreement.json` | the page's registered claims and how CI checks them |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/mehta-sams-luss-1981-printed.csv` | the printed parameters and completion lengths, as strings, with their provenance sidecar |
| `data/check_values.csv` | values of the page's functions at test conditions from a second route, asserted before any claim |

## Corrections

- 2026-12-23: advised "Use eq 59 for a bed of finite length" without saying which form. Eq 59 as printed (p. 242) gives 0.67553 <!-- claim: r3_eq59_printed_root --> at the printed condition, below the feed temperature; the corrected form gives 1.30177 <!-- claim: r3_eq59 -->.
- 2026-12-31: advised "For a bed of finite length use corrected eq 59, not the printed one", with dispersion named as a concern only near v_c = 1 and without saying that the reaction must be irreversible. Eq 59 is the peak of the plug-flow model only: at v_c = `500` axial heat dispersion with a Peclet number of `500` leaves 23.6 % <!-- claim: r7_share_500 --> of the excursion.
- 2026-12-31: asked "Whether corrected eq 59 predicts the finite-bed exit peak of the full transient model" as if the model tested it; only the findings said that it does not. That model takes its peak from the equations that eq 59 integrates; the fixed-grid run without them is the independent check.
- 2026-12-31: headed a section "where the simple expression fails". Eq 34 does not fail: the paper gives it as an upper limit (p. 242).
- 2026-12-31: wrote that the paper "states that the peak is "independent of v_c" (p. 244)" without its reservation. The authors report it as a prediction of the model that goes against physical intuition.
- 2026-12-31: called the loss of the lab-frame run "upwind at a contact discontinuity in any code". It is the numerical diffusion of upwind with an implicit Euler step, half of it from each: upwind that moves the temperature exactly one cell per step has none.
