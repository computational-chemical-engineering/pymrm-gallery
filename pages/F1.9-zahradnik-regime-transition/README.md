# F1.9: Zahradnik et al., the homogeneous to heterogeneous regime transition

Gas blown through a finely perforated plate into a column of water first rises as small,
nearly equal bubbles, and the holdup, the fraction of the bubbling bed that is gas, grows
almost in proportion to the gas velocity. Beyond some velocity the liquid starts to
circulate and large bubbles form: the holdup still rises to a maximum, falls, and then
follows a second, lower curve. Zahradnik et al. (1997) describe the first and the last part
by two separate models and place the end of the first part, for air and water in a `0.15` m
column, at a gas velocity of `0.04` m/s and a holdup of `0.210`. **With the paper's constants
neither model, nor the two together, marks that point: the best-fitting form of the first
model runs on to 0.059 <!-- claim: r2_uGmax_gw --> m/s and a holdup of 0.50 <!-- claim: r2_epsmax_gw -->,
and its curve meets the second one only at zero flow.** The point is where the measurements
leave the first curve, as the authors say; whether a stability theory would predict it is
not tested here.

Source: Zahradnik, Fialova, Ruzicka, Drahos, Kastanek and Thomas,
"Duality of the gas-liquid flow regimes in bubble column reactors", *Chem. Eng. Sci.*
**52** 3811-3826 (1997),
[doi:10.1016/S0009-2509(97)00226-1](https://doi.org/10.1016/S0009-2509(97)00226-1): the
slip-velocity model of the homogeneous branch with the six hindrance functions of Table
2 (eqs. 3 to 6), Zuber-Findlay for the heterogeneous branch (eqs. 7 to 12) and the drift
velocities of eqs. 13 and 14. The page also checks the printed numbers
against each other and against Figs. 3(a), 11(a) and 12(b). A correlation page; it calls
no pymrm operator.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/zahradnik-1997-printed-numbers.csv` | every constant, limit and printed result the page uses, as printed, with a short quote |
| `data/zahradnik-1997-fig11a.csv` | slip-velocity ratio against holdup, plate A, and the drawn Table 2 lines, digitised from Fig. 11(a) |
| `data/zahradnik-1997-fig3a.csv` | holdup against gas velocity, plates A and B, digitised from Fig. 3(a) |
| `data/zahradnik-1997-fig12b.csv` | the drift-flux plot behind eq. 10, plate B, digitised from Fig. 12(b) |
| `data/digitise.py` | the readings of the three figures and their calibration; writes the figure CSVs |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it.

## Things to know before reusing this

- Neither model marks the onset of the transition. The homogeneous branch has a largest gas
  velocity at zero liquid flow; for Griffith-Wallis it is
  0.05875 <!-- claim: r2_uGmax_gw --> m/s at a holdup of 0.500 <!-- claim: r2_epsmax_gw -->, and for
  Richardson-Zaki 0.0463 <!-- claim: r2_uGmax_rz --> m/s at 0.418 <!-- claim: r2_epsmax_rz -->: not far
  from the printed velocity, but at twice the printed holdup. The other four forms have no maximum.
- The two branches do not meet at the printed constants: 0 <!-- claim: r3_n_forms_crossing -->
  of the 6 forms cross eq. 10, because the slip velocity times (1 - C0 eps), in every form,
  never exceeds `0.235` m/s, below the eq. 10 intercept `0.257` m/s. The drift-flux model takes these
  two velocities to be equal (p. 3822); with one common value in both equations the branches meet only at
  zero flow (0 <!-- claim: r3_n_forms_crossing_common --> forms cross above it). To meet at a holdup of `0.210`
  the Griffith-Wallis branch would need 0.565 <!-- claim: r3_ub_meet_gw --> m/s. With `0.263` m/s (the riser's
  intercept) or `0.267` m/s (eq. 14) in place of `0.235` alone, every form crosses, at holdups of
  0.0354 <!-- claim: r3_cross_eps_max_267 --> or less.
- The branches stay apart: at `0.04` m/s the Griffith-Wallis holdup is
  1.837 <!-- claim: r3_jump_ratio --> times that of eq. 10, and the data pass from one to the other
  through a transition region whose holdup peaks at 0.3515 <!-- claim: r4_eps_max --> (Fig. 11(a), gas velocity
  0.0846 <!-- claim: r4_uG_eps_max --> m/s). The printed pair is the onset of that region, not its peak.
- The printed pair is read from the data, as the authors say (p. 3821): Fig. 11(a) has a dashed line from
  marker 7 <!-- claim: r4_last_on --> to the label `0.21`. It is the last marker within three reading errors of the
  Griffith-Wallis line; the next one is 7.7 <!-- claim: r4_z_first_off --> reading errors off. The reading does not
  depend on the hindrance function: the slip velocity `u_G/eps` is smallest at that marker
  (0.188 <!-- claim: r4_slip_min --> m/s, against 0.193 <!-- claim: r4_slip_before --> and
  0.194 <!-- claim: r4_slip_after --> at its neighbours). On the line itself, `0.210` sits at
  0.03899 <!-- claim: r1_uG_gw --> m/s, which rounds to `0.04`; the same line at exactly
  `0.04` m/s gives 0.2175 <!-- claim: r1_eps_gw -->.
- The printed digits do not select the hindrance function: 4 <!-- claim: r1_n_forms_round_to_ucrit --> of the
  6 forms put `0.210` at a velocity that rounds to `0.04`. The markers do: with the paper's `0.235` m/s,
  Griffith-Wallis has an rms residual of 0.0078 <!-- claim: r4_rms_gw --> on 7 <!-- claim: r4_n_homog --> homogeneous
  markers, against 0.0343 <!-- claim: r4_rms_marrucci --> for the runner-up. With the terminal velocity fitted for
  each form separately, Griffith-Wallis is still the best: rms 0.0071 <!-- claim: r4_fit_rms_gw --> at
  0.2342 <!-- claim: r4_fit_ub_gw --> m/s, against 0.0165 <!-- claim: r4_fit_rms_marrucci --> for Marrucci, the
  runner-up, and 0.0327 <!-- claim: r4_fit_rms_rz --> for Richardson-Zaki at 0.2444 <!-- claim: r4_fit_ub_rz --> m/s.
- The kinematic wave speed at fixed total flux, without liquid flow, is `(1 - eps) dj_h/deps`:
  0.1077 <!-- claim: r2_c_pair --> m/s at the printed holdup on the Griffith-Wallis line. A finite-volume run
  with a small step in the gas feed gives 0.1076 <!-- claim: r2_c_front --> m/s.
- The holdup `0.210` is printed for air-water, a column of `0.15` m at an aspect ratio of `10` and plate A;
  the paper finds about `0.04` m/s also at aspect ratios of 7 and 25 (pp. 3814, 3817).
  The plate A data rejoin eq. 10 (fitted on plate B) from `0.125` m/s, within
  2.78 <!-- claim: r4_z_rejoin_max --> standard deviations of the plate B scatter.
- In the airlift riser, eq. 6 inserted in eq. 3 is Zuber-Findlay with a distribution
  parameter of one, an identity; the first printed slope break then holds a holdup of
  0.1593 <!-- claim: r5_eps6_1 -->, beyond the printed limit `0.15`. The paper's own line through these
  points (`C0 = 1.08`, p. 3823; intercept about `0.174` m/s, read from Fig. 12(a)) gives
  0.157 <!-- claim: r5_eps_own --> (0.153 <!-- claim: r5_eps_own_lo --> to 0.160 <!-- claim: r5_eps_own_hi --> over the
  rounding and the reading), so the break lies just above `0.15` whatever the riser's terminal velocity.
- Eq. 14 cannot give the printed `0.267` m/s for water at 20 C at any bubble size: its supremum is
  0.2529 <!-- claim: r3_ub_sup --> m/s with corrected groups; the groups as printed in the
  eq. 14 block are not dimensionless.
- No temperature is printed; eqs. 13 and 14 use water at 20 C as an input of this page.
- Another hindrance function is registered once, with `add_form(name, phi, dphi)`; the roots, the flux
  maximum and the crossing scan then take its name, and a name that is not registered raises a `ValueError`.

## Corrections

- 2026-12-23: the page said that the pair holds for one column, aspect ratio and plate only and that Figs. 4 to
  10 show it moving with distributor, geometry and liquid. The pair is printed for that column only, but
  the velocity `0.04` m/s the paper also finds at an aspect ratio of 7, for all distributors compared, and at 25
  (pp. 3814, 3817).
- 2026-12-23: the README said that with the terminal velocity free Richardson-Zaki overtakes Griffith-Wallis. The
  velocity had been imposed, equal for both. With it fitted for each form, Griffith-Wallis is still the best.
- 2026-12-23: `dj_h/deps` was called the kinematic wave speed (`0.1363` and `0.1328` m/s). At fixed total flux, without liquid flow, the wave
  speed is `(1 - eps)` times that: `0.1077` and `0.1039` m/s.
- 2026-12-23: the use of one symbol for the velocities of eqs. 5 and 10 was listed as a misprint. The drift-flux
  model assumes the two to be equal (p. 3822).
- 2026-12-23: the reuse advice said that a hindrance function added to `phi` and `djh_numerator` is followed by R1, R2
  and the crossing scan. It was not. A form is now registered in one place and used by name; the tables keep to
  the six forms of the paper.
- 2026-12-23: the gas flux at zero liquid flow, `eps u_b phi`, was called the drift flux, and its maximum the only point
  the homogeneous model fixes. The drift flux is `(1 - eps)` times it and has its own maximum, at a holdup of `0.333` for
  Griffith-Wallis and `0.295` for Richardson-Zaki.
