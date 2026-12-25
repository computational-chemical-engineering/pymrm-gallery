# E1.1: Two-phase theory of fluidisation

**If the dense phase keeps a constant flow, Toomey and Johnstone's equation (3),
$(u_f-u_{mf})A = V_g$, gives the bubbles 31 % <!-- claim: postulate_excess_at_2umf -->
too much gas at twice the minimum fluidisation velocity, by the mean of the paper's own
four estimates of where bubbling starts.** Here $u_f$ is the superficial gas velocity, $u_{mf}$ its value at minimum
fluidisation, $A$ the bed area and $V_g$ the gas flow in the bubbles. Their two-phase
theory of 1952 says that a bed stays one phase up to a critical velocity $u_e$ and that
all gas beyond it passes as bubbles; equation (3) puts $u_{mf}$ in the place of $u_e$,
while the four estimates put $u_e$ 15 to 45 % <!-- claim: ue_excess_max --> above $u_{mf}$. On the same assumption the
excess at $10u_{mf}$ is under 3 % <!-- claim: Y_at_10umf_excess --> for the mean ratio and 5 % <!-- claim: Y_at_10umf_excess_lowest_ratio --> for the lowest one, but the paper reports no measured bubble flow,
so nothing here tests that assumption. The estimates are extrapolated from pressure
drops of Lewis, Gilliland and Bauer on four particle sizes of 155 <!-- claim: lgb_size_min_um --> to 569 <!-- claim: lgb_size_max_um --> µm; the authors' own beads do
not reach low enough velocities, as the paper says.

From Toomey, R. D. & Johnstone, H. F., *Gaseous Fluidization of Solid Particles*,
Chemical Engineering Progress **48**(5) 220–226, May 1952 (presented at the
Forty-third Annual Meeting, AIChE, Columbus, Ohio).

**There is no DOI, and none was invented.** The article predates DOI
registration and AIChE has not retro-registered volume 48; CrossRef resolves
nothing for the title, the author pair or the page range. The citation was
verified from the scan's own title page and running footers.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page; runs in about 6 s |
| `model.py` | `CompressibleBed`, the pymrm solve, with its closed-form and Runge-Kutta validation routes |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata |
| `data/…_table1_beads.csv` | Table 1, the five glass bead sizes |
| `data/…_table2_pressure_losses.csv` | Table 2, 41 runs |
| `data/…_table3_wall_velocities.csv` | Table 3, 13 runs of wall particle velocity from 16-mm Fastax film |
| `data/…_printed_results.csv` | the scalars printed in the running text |

Each CSV has a `.meta.yaml` provenance sidecar.

## Whose particles the ratios describe

The four intercept ratios this page turns on, `u_mf/u_e` = 0.85, 0.69, 0.83,
0.87, are printed by Toomey and Johnstone, but they are read off **Lewis,
Gilliland and Bauer's** four particle sizes, *not* off the five Scotchlite bead
sizes tabulated in this paper. The authors say so in the sentence before them:

> *"Only the data of Lewis, Gilliland and Bauer (12) extend to low enough
> velocities to obtain an accurate indication of the point of intersection."*

and their Figure 3 separates the two sets in its own legend, three
curves, *"AUTHORS' DATA"*, at `D_p` = 0.0148, 0.00861, 0.00418 in., and four
curves, *"DATA OF LEWIS, GILLILAND AND BAUER"*, at 0.0224, 0.0178, 0.0112,
0.0061 in. Four of their curves, four printed ratios.

So this page is about **equation (3)**, with numbers this paper printed. It is
**not** a measurement of `u_e` for this apparatus, and the notebook says so in its
title cell, in Results §4 and in the Reuse section as well as here.

The authors' own beads do not reach low enough velocities to test the ratio, as the
paper says. A refit of equation (11) on the three or four legible cells per bead of
Table 2 gives `u_mf/u_e` = 2.05, 0.93 and 0.47, too few points to use: with bead 2's
lowest run taken from Table 3 its 2.05 becomes
1.16 <!-- claim: own_bead2_ratio_with_table3_run -->. The authors' own lines for these
beads (Figure 3, and the `ΔP_ke/L` column of Table 3, which lies on them) give
1.02 <!-- claim: own_line_ratio_bead2 -->, 0.99 <!-- claim: own_line_ratio_bead3 -->
and 1.01 <!-- claim: own_line_ratio_bead4 --> with air at 200 °F. Those lines appear to
be drawn through the calculated `u_mf` points, so they do not test the ratio either.

## Why this page exists next to `E2.1`

`E2.1` reproduces Kunii and Levenspiel's bubbling-bed model, in which
`δ = (u₀ − u_mf)/u_b` is **assumed**. That page is tier 6 and says so: nothing on
it is compared with a measurement, and structurally nothing on it can be.

Toomey and Johnstone print the equation *and* four estimates of the velocity at which
bubbling starts. This page puts the two together.

## The reprint route was tried and failed

Kunii and Levenspiel (1968) state the two-phase relation as their equations 2
and 3 but never name it "two-phase theory", never attribute it to Toomey and
Johnstone (their whole Literature Cited list on journal page 492 was read), and
never test it. Froment, De Wilde and Bischoff's third edition does not contain
the string "Toomey" at all and routes the bubble–emulsion interaction through
Davidson and Harrison instead. `AGENTS.md` records this as the canonical example
of a reprint that carries the equation but not the case. Only the original would
do, and this page is built from it.

## The paper keeps two velocities apart; equation (3) does not

The postulate (p. 222) is that the bed stays single-phase up to a critical condition,
reached at the velocity `u_e`, and that all gas beyond it passes as bubbles. Equation
(3), journal page 223, puts `u_mf` in the place of `u_e`:

```
(u_f − u_mf) A = V_g
```

On page 224 the authors report where the intercept of the equation (11) lines lands,
for Lewis, Gilliland and Bauer's particles, as the section above explains:

> *"For the four particle diameters, the ratio u_mf/u_e is 0.85, 0.69, 0.83,
> 0.87."*

- These ratios put `u_e` 15 to 45 % above `u_mf`, so equation (3) assigns
  `(u_e − u_mf)A` too much gas to the bubbles. At the mean ratio `u_e` is about
  1.23 `u_mf`, and the bubble flow is `Y` = 0.765 <!-- claim: Y_at_2umf --> of equation
  (3)'s at `u_f = 2 u_mf`, if the dense phase keeps the constant flow `u_e`.
- For bead 3 at its lowest run `Y` would be 0.646 (200 °F) or 0.756 (70 °F), if Lewis,
  Gilliland and Bauer's mean ratio is assumed for that bead; the authors' own line for
  bead 3 gives 0.99 for that ratio.
- The paper takes the good fit of the straight lines of Figure 3 as support for a
  dense-phase flow that does not depend on `u_f` (p. 225). The lines are consistent with
  that, but they would be equally straight if the dense phase took a fixed share of the
  extra gas. The paper reports no measured bubble flow.

## The other results

**1. The bed weight: Tables 1 and 2 are consistent.**
In the printed Discussion, Max Leva asks whether ΔP_ke is an increase over what
one would calculate from the weight of the bed, and Toomey replies that the
pressure drop at incipient fluidisation *"has been both calculated and measured
and the results checked very closely"*. The tables cannot test that with certainty.
`ΔP_mf/L_mf` from Table 2 agrees with `(1−ε)(ρ_s−ρ_g)g` from Table 1 (maximum void
fraction of the fixed bed): worst single run **0.49 %** over 25 runs and four printed
voidages, which is 0.69 <!-- claim: bedweight_worst_over_rounding --> of the rounding of
the printed inputs of that run. Within a bead size `ΔP_mf/L_mf` scatters by
0.198 % <!-- claim: bedweight_within_bead_rms -->, and rounding of the printed digits
alone gives 0.193 % <!-- claim: bedweight_rounding_rms -->, while the paper gives 2 % as
the average agreement of duplicate pressure drops. So the column is probably the
calculated bed weight, and the check shows that the two tables are consistent and that
the digits are read correctly.

The identity is also the tool that decided four otherwise ambiguous digits of
Table 2 and recovered bead 3's illegible void fraction (0.41929 → printed 0.420).
Bead 3 is therefore **excluded** from the test above; using it there would be
circular.

**2. A printed column that does not follow from the printed diameter.** Table 3's derived column `u_p/D_p^0.5`
recomputes to within 0.79 % <!-- claim: table3_worst_dev_beads34 --> for bead sizes 3 and 4 across nine rows. Two of those rows have a last digit of `u_p` that was set by the printed column, so they do not test the 0.79 %; the worst row without them is 0.78 % <!-- claim: table3_worst_dev_beads34_free -->. Bead size
2's four rows are *all* off by the same **+3.96 %**, which is to say the
**printed** column is **low** by 3.81 %, the direction a too-large `D_p` in the
divisor requires, with a peak-to-peak spread about that offset of 0.089 %,
forty-five times smaller than the offset. Reading noise cannot do that; one
changed constant can. `D_p ≈ 0.0160 in.` gives the column, where
Table 1 (inch and micron columns), Table 2 and the label on the authors' own curve in
Figure 3 all print 0.0148 in. or its equivalent. So Table 3's column does not follow
from the paper's own diameter. **Reported, not repaired.**

Bead 4 carries the same signature six times weaker, offset +0.690 %, spread
0.180 %, implied `D_p` = 0.00424 in. against a printed 0.00418 in., and the page
reports it as a second, weaker instance rather than leaving it silent. It is a
continuum, not a clean two-way split.

**3. An exponent that cannot be reconciled.** The paper says on p. 225 that *"the
velocity associated with the continuous phase is proportional to the square root
of the particle diameter"*; it says on p. 224 that `u_mf/u_e` shows no dependence
on particle diameter; and the five printed incipient-fluidisation Reynolds
numbers give `u_mf ~ D_p^1.51 ± 0.13` (and `D_p^1.47` from the two end points
with no fit at all). The gap is a full unit, 7.9 standard errors. All three
cannot be true if the velocity of the p. 225 sentence is `u_e`. The paper marks the weak
one itself: extending a constant Reynolds number to a range of particle sizes *"needs
further verification"* (p. 225), and the `D_p^0.5` of equation (13) rests on that.
(Equation (13) is printed for `u_t`, which the p. 226 Notation keeps apart from `u_e`.)

**4. Two checks on Table 3's `ΔP_ke/L`.** `fig5_null_gain` is a poor
guard on this column (a +30 % single-cell error drifts that metric 0.07-12 %, mostly
inside CI's 5 % tolerance). Table 3's column lies on straight lines in `ln G` to
0.001 <!-- claim: table3_line_worst_residual --> in `ΔP_ke/ΔP_mf`, so it appears to be
taken from the authors' fitted lines, and a misread cell stands out. Against Table 2's
legible `ΔP_ke/ΔP_mf` cells, over the ten runs where the row match is unambiguous, it
deviates by a median **5.25 %**, worst 24.5 %, RMS 9.41 %: the scatter of Table 2's runs
about those lines. That is `dPke_cross_check_rms`, and it is the *partial recovery* the
dataset sidecar refers to.

## What pymrm does here, and what it does not

Results 1, 2 and 4 are arithmetic on printed tables. There is no PDE in them.

The pymrm solve computes an effect the authors name and do not compute: the gas must
expand as the pressure changes through the bed. Their
deepest bed drops 44.3 in. H2O against one atmosphere and the reference run used
here drops 40.7 in. over 24.6 in. of bed. The solve (`model.py`) is a nonlinear,
piecewise, two-point problem with an unknown domain length:
`construct_convflux_upwind` + `construct_div` (`nu=0`) + `newton` on the scaled
pressure, the distributor pressure read from the face with
`compute_boundary_values`, and `L_f` the one root of the solids-inventory residual
on its physical range (`pymrm.checks.find_roots`). It gives:

* the excess velocity `u_f - u_mf` varies by 25.85 % <!-- claim: excess_velocity_spread -->
  across the bed at the paper's stated 200 °F and by 20.52 % <!-- claim: excess_velocity_spread_70F -->
  at 70 °F. The gas velocity changes across this bed by
  64 % <!-- claim: uf_change_over_intercept --> (200 °F) or
  76 % <!-- claim: uf_change_over_intercept_70F --> (70 °F) of the difference `u_e - u_mf`
  that the mean intercept gives, so the expansion of the gas is smaller than the
  intercept effect but not negligible beside it;
* equation (1) with `u_e` in the place of `u_mf`, and `u_f` read at the bed surface,
  gives an expanded bed height `L_f` that is above that of this model by
  4.2 % <!-- claim: eq1_overprediction -->; with `u_f` at the mean bed pressure it is
  within about 0.2 % <!-- claim: eq1_mean_pressure_worst --> from 1.4 to 2 `u_mf`, and at
  the distributor it is 3.8 % low;
* a band of `u_f/u_mf` from 1.235 <!-- claim: window_lower_switch --> to 1.358
  <!-- claim: window_upper_switch -->, exactly as wide as the bed's pressure
  ratio, in which the top bubbles and the bottom does not. With `u_f` read at the bed surface it starts at `u_e`, the
  threshold that the Figure-3 intercepts are extrapolated to.

The model has no `ΔP_ke`, so it does not give the curvature of Figure 3 itself, for
which the paper names two causes: particle rotation due to the wall, and gas expansion.

Reported numbers are the `n = 1600` values. The bed height is checked against a
closed form (the equation separates) and an adaptive Runge-Kutta route that share
only the end condition `P(L_f) = P_top + w L_mf`; the finite-volume solve meets
the closed form to 2.5e-5 <!-- claim: pymrm_vs_closed_form --> at observed first order.

## No figure was digitised, because none needed to be

Figure 5 plots `ΔP_ke/L` against `u_p/D_p^0.5`, **both axes are columns of
Table 3**, so the thirteen points are printed. The page fits them, lets the
exponent on `D_p` go free, and reports the confidence interval: `[0.47, 0.77]`,
with the `n = 0` null baseline 55 % worse. The square root does real work; *the
square root specifically* is not identifiable from thirteen points over three
bead sizes.

## Reading a scan with no text layer at all

`pdftotext` returns **one byte per page**. Everything was read from 400 dpi
`pdftoppm` renders of a microfilm scan stored as heavily-compressed JPEG tiles.
The transferable method is the **arithmetic pin**: four digits of Table 2 were
decided not by looking harder at the pixels but by the constraint the table
imposes on itself. Where no such constraint exists, the whole `ΔP_ke/ΔP_mf`
column, cells are **empty**, not guessed. Seventeen of forty-one are empty: eleven
have no printed value and six are blotted. That is why this page takes the four intercept ratios the authors print instead
of refitting equation (11).

## Corrections

- 2026-11-02: gave the excess-velocity spread across the reference bed as
  25.83 % (200 °F) and 20.50 % (70 °F). Those values read the velocity at the
  first and last cell centres and averaged over cells, which places the surface
  value one cell into the bed. From the face values the spread is
  25.85 % <!-- claim: excess_velocity_spread --> and
  20.52 % <!-- claim: excess_velocity_spread_70F -->, and quadrature of the closed
  form agrees below 1e-6 <!-- claim: excess_spread_vs_quadrature -->. The
  three-figure values 25.8 % and 20.5 % in this README and in `models.yaml` still
  stand. Part of the old shift came from the zero-gradient outlet condition,
  under which the last cell value is not the outlet value.
- 2026-11-02: called the closed form and the Runge-Kutta integration "routes
  sharing no code". Both stop at the same end pressure `P_top + w L_mf`, and the
  Runge-Kutta route calls the model's own bubble-fraction function; what they do
  not share with the finite-volume solve is its discretisation, Jacobian and root
  finder.
- 2026-11-02: the implementation section said the reported pymrm numbers are the
  Richardson limit. They are the `n = 1600` values, as the validation section
  said; the Richardson extrapolation is a check on the ladder.
- 2026-11-02: said the page reports how far the pymrm results move if the
  atmospheric datum is wrong by 10 %. Only a tenfold datum was reported; a 10 %
  higher datum moves the spread by -9.3 % <!-- claim: datum_plus10_spread_change -->
  and `L_f/L_mf` by +0.35 % <!-- claim: datum_plus10_Lf_change -->, and both are
  printed.
- 2026-12-23: said that the paper treats a constant dense-phase flow and its value `u_mf`
  as one statement, and credited their separation to this page. The
  paper postulates a critical velocity `u_e` (p. 222) and defines it apart from `u_mf`
  (p. 226); equations (1) to (3) are written with `u_mf`, and equation (3)
  puts it in the place of `u_e`.
- 2026-12-23: said that the authors' own beads give `u_mf/u_e` = 2.05, 0.93, 0.47 and so
  cannot fix even the sign of the effect. Those fits have three or four points; the
  authors' own lines for these beads give 1.02, 0.99, 1.01, appear to be drawn through the
  calculated `u_mf` points, and do not test the ratio.
- 2026-12-23: called the bed-weight identity a comparison of two independent measurements
  and the strongest result. Table 2's `ΔP_mf` scatters no more than its rounding, so it is
  probably the calculated bed weight, and Table 1 gives the maximum void fraction of the
  fixed bed, not a tapped-bed voidage. The check shows that the tables are consistent.
- 2026-12-23: said that the straight lines demonstrate a constant dense-phase flow and
  that equation (3) is a high-velocity approximation. The lines are equally straight if
  the dense phase takes a fixed share of the extra gas; the 3 % at `10 u_mf` assumes a
  constant dense-phase flow.
- 2026-12-23: said that the excess-velocity spread exceeds the shortfall of the
  intercepts. The two percentages had different denominators; on one basis the change of
  `u_f` across the bed is 64 % (200 °F) or 76 % (70 °F) of `u_e - u_mf`.
- 2026-12-23: said that the pymrm solve computes the curvature of Figure 3 and that it is
  entirely a compressibility effect. The model has no `ΔP_ke`, and the paper names two
  causes, wall rotation of particles and gas expansion.
- 2026-12-23: called a conversion computed from the two-phase split at low excess velocity
  "optimistic about bypass". The split sends too much gas through the bubbles, so the
  computed conversion is too low.
- 2026-12-23: said that the error of equation (1) with a single `u_f` grows with velocity
  because `δ` is nonlinear in `u`. Equation (1) is linear in `u`. The 4.2 % comes from
  reading `u_f` at the bed surface; it grows because the change of `u_f` across the bed is
  proportional to `u_f` and `L_f/L_mf = 1/(1-δ)` amplifies it.
- 2026-12-23: said that everything in `CompressibleBed` carries over to another expansion
  law. `Lf_analytic` and `mean_excess_velocity` hold for equation (1) only.
- 2026-12-23: gave the smallest of Lewis, Gilliland and Bauer's sizes as 0.00881 in. Figure 3
  prints four decimals, 0.0061 in., and Figure 4 plots that size at a square root of 0.078.
- 2026-12-23: said that the excess velocity varies by a quarter at the velocities where the
  intercept is taken. That holds for the run computed, at 1.66 `u_mf`; the intercepts lie
  lower, where the variation is larger.
- 2026-12-23: said that the paper never says which of its statements on the power of `D_p`
  gives way. It asks for further verification of the constant Reynolds number over a range
  of particle sizes (p. 225), and the contradiction needs the reading that the
  velocity of the p. 225 sentence is `u_e`.
- 2026-12-25: said that "inertial u_mf ~ D_p^1" and that the fitted exponent is "exactly where a real bed with $Re_{mf}$ crossing" from the viscous to the inertial limit should sit. At one void fraction the Ergun equation gives `u_mf ~ D_p^2` <!-- claim: ergun_exponent_viscous --> for viscous and `u_mf ~ D_p^0.5` <!-- claim: ergun_exponent_inertial --> for inertial flow (computed in the notebook). The five printed Reynolds numbers are below the value of about 40 that the paper quotes from Chilton and Colburn for the transition to turbulent flow (p. 221). The cause of the residual of the single power law is not established.
- 2026-12-25: called the p. 225 sentence on the square root of the particle diameter "the paper's own summary of the argument that produces its equations", and said that "the $D_p^{0.5}$ rests on an assumed constant Reynolds number". The sentence follows the argument of equations (12) to (14). As evidence the paper then names equation (1), rearranged to the velocity of the discontinuous phase, and the wall particle velocities of Figure 5.
- 2026-12-25: said that equation (1) reaches pure bubbles at a velocity: "That velocity is $D_p^{0.5}/0.065$". That is the excess velocity `u_f - u_mf` at which equation (1) gives `δ = 1`; `u_f` there is `u_mf` plus that excess.
- 2026-12-25: said that "a per-bead constant is absorbed by the fitted power" and that the collapse metric "could not have caught the bead-2 defect found above". `fig5_null_gain` compares an exponent of 0.5 with 0 and does not fit the power. A bead-2 diameter that is 8 % too large moves it by 3 % <!-- claim: fig5_null_gain_shift_b2_found -->, inside its tolerance, and one that is 30 % too large moves it by 9 % <!-- claim: fig5_null_gain_shift_b2_30 -->.
- 2026-12-25: said that "only equation (3) puts `u_mf` in its place". Equations (1) to (3), p. 223, are written with `u_mf`.
- 2026-12-25: said that the page cannot test "heat-transfer or energy-dissipation argument". The paper leaves its heat-transfer data to a later paper (p. 220); the page cannot test its energy-dissipation argument.
- 2026-12-25: said, in the Table 2 data sidecar, that the inventory was not changed within a bead size. The bed depth changes within a size, and the ratio `ΔP_mf/L_mf` is the weight of the solids per unit bed volume, so the depth drops out.
- 2026-12-25: stored the first and third mass velocities of bead 1 in Table 2 as "929" and "466" without a flag. At 1000 ppi the middle character of the first has the shape of the 1 in 716, the row below it, and the third has a smudged middle digit; the file now holds the corrected first value and the likelier reading of the third, flagged `G_middle_digit_smudged`. The runs that use them, and the claims computed from them, are recomputed.
- 2026-12-25: said that "equation (1) with `u_f` read at the bed surface over-predicts the expansion". The page puts `u_e` in the place of `u_mf`, where the paper's equation (1) has `u_mf`. With `u_e` in its place `L_f` comes out 4.2 % <!-- claim: eq1_overprediction --> above that of this model, and equation (1) as printed, with `u_f` read at the bed surface, gives `L_f/L_mf` = 1.42 <!-- claim: eq1_as_printed_Lf_over_Lmf --> for this run.
