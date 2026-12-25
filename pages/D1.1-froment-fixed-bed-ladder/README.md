# D1.1: Five fixed-bed models on one reactor: how much each transport step shifts the feed limit

**On one cooled tube with the coolant at 352 °C, adding a film around the catalyst
particles to the plug-flow model changes the inlet partial pressure at which the hot spot
reaches 415 °C by -4.7 <!-- claim: shift_rung3_pct --> %, and adding a radial coordinate by
-8.8 <!-- claim: shift_rung5_fine_pct --> %, while axial dispersion changes it by only
+0.17 <!-- claim: shift_rung2_pct --> %. Diffusion inside the particles is the largest
step: film and particle together raise this threshold by
95 <!-- claim: shift_rung4_pct --> %, with the effective diffusivity that the book prints for
this reaction in Problem 11.5 and with the printed rate constant taken as the rate without
diffusion limits.** Plug flow puts the threshold at
0.0180 <!-- claim: rung1_p0_star_extrapolated --> atm of hydrocarbon for the oxidation
reactor of chapter 11 of Froment, De Wilde & Bischoff (2011). The book gives no measurement
for this reactor, so all of this is computed; the film coefficients are taken from a
correlation, because the book prints none for this reactor.

The tube radius is 12.5 mm and the axial Péclet number 1.5. In the two-dimensional model the
temperature compared with 415 °C is the radial mean, and its wall coefficient is tied to
that of the plug-flow model by the book's Eq. (11.7.4-1). Both particle steps depend on the
bed voidage. The shifts above are for 0.496 <!-- claim: eps_eq_11_5_1_16 -->, from the book's
Eq. (11.5.1-16). With the 0.38 that Problem 11.4 prints for this tube, the film shift is
-3.9 <!-- claim: film_shift_voidage_problem_pct --> %, and film and particle together raise the
threshold by 83 <!-- claim: shift_rung4_voidage_problem_pct --> %.

> *"If the partial pressure of the hydrocarbon were 0.018 bar, an increase of 0.0002 bar
> would raise the hot spot temperature beyond permissible limits."*, section 11.5.2,
> book page 513

The operating range is printed on page 511 (335 °C to 415 °C), so "permissible
limits" is a number, and each model has a root-findable threshold. For the two-dimensional
model, holding the axis instead of the radial mean at 415 °C changes the shift from -8.8 %
to -10.5 <!-- claim: shift_rung5_axis_pct --> %; at its threshold the axis is at
452 <!-- claim: rung5_axis_T_C --> °C.

> **Units.** The sentence says *bar*. The model on this page is in **atm**, deliberately
> and throughout, and every pressure it reports is in atm. Section 11.5.2 restates Van
> Welsenaere & Froment's rate constant unchanged while relabelling their pressures bar;
> its own Fig. 11.5.2-1 labels the ordinate *"p₀, atm"*; and Example 11.5.3.A in the same
> chapter uses 0.208 where 11.5.2 prints 0.211 bar, which the notebook's audit shows is
> the same number converted. The sentence itself does not decide the unit. In atm
> the threshold is 0.018005 <!-- claim: rung1_p0_star_extrapolated --> atm. With the total
> pressure of 1 bar and the oxygen pressure of 0.211 bar that the section prints, and the
> rate constant converted to bar, it is 0.01818 <!-- claim: p0_star_all_in_bar --> bar.
> In both cases 0.018 is safe and 0.0182 is not. The second case is not the first in other
> units: 1 bar is 1.3 % less than 1 atm, and the atm threshold itself is 0.01824 bar, above
> 0.0182. Bar pressures put into the unconverted rate constant give
> 627 <!-- claim: T_hot_0018_bar_reading_C --> °C at 0.018.

- **Structures:** `S2` `S4` `S6` `S7` `S8`, the widest of any page in the gallery
- **Covers:** `D1.1` (owning), `D1.2`, `D1.3`, `D1.4`, `D1.5`
- **Reference:** Froment, G. F., De Wilde, J. & Bischoff, K. B., *Chemical Reactor
  Analysis and Design*, 3rd ed., Wiley (2011), ISBN 978-0-470-56541-4, Chapter 11.
  Canonical-class source, read directly from 300–450 ppi renders of its own pages.
- **Provenance:** tier 6. **The book gives no measurement for this reactor.** Everything here
  reproduces the book's own arithmetic, its transcription of a 1970 paper, and five
  claims it makes about its own models.
- **Runtime:** about 21 minutes (1267 s per execution, single-threaded BLAS, measured 2026-12-23 on a loaded machine)

## The five rungs, and why not in the book's order

Table 11.4-1 (book p. 505) is a 2×3 classification, not a ladder. The book presents the
five cases by reading it **down each column** (11.5, 11.6, 11.7, 11.8, 11.9), which puts
the two-dimensional pseudohomogeneous model between the two one-dimensional
heterogeneous ones. This page orders them by **how much each adds to the transport
description of the previous**, which puts 11.7 last:

| rung | section | structure | what it adds |
|---|---|---|---|
| 1 | 11.5 | `S2` | basic 1-D pseudohomogeneous plug flow |
| 2 | 11.6 | `S4` | + axial dispersion of heat and mass, Danckwerts inlet |
| 3 | 11.8 | `S7` | + a solid phase behind a film |
| 4 | 11.9 | `S8` | + concentration profiles inside the particle |
| 5 | 11.7 | `S6` | + a radial coordinate in the tube |

The reason is arithmetic, not taste. **Rung 1's wall coefficient and rung 5's two radial
parameters are the same measurement**: eq. (11.7.4-1) collapses (α_w, λ_er) into the α_i
that rung 1 uses, and the notebook reproduces section 11.5.2's printed
*U* = 0.096 kJ/(m² s K) from section 11.7.3's printed α_w = 0.156 and
λ_er = 0.78 × 10⁻³ **to both of the digits it prints**.

That is a consistency check and is stated as one, *not* evidence that the book derived
0.096 that way, since Van Welsenaere & Froment's own *U* = 82.7 kcal/(m² h K) = 0.09618
also rounds to 0.096 at two significant figures. The identity is consistent with
R_t = 0.0125 m but does not exclude the 0.0127 m of the printed 2.54 cm diameter: at the upper end of the rounding of
α_w and λ_er that radius gives 0.0958 <!-- claim: U_at_printed_radius_upper -->, which also
rounds to 0.096.

The match is not exact inside the model. Rung 5 runs on the printed Pe_hr = 5.25, which
implies a slightly smaller λ_er than the printed one. With rung 1 given the wall
coefficient of rung 5's own pair, the shift is
-8.02 <!-- claim: shift_rung5_matched_wall_pct --> % instead of -8.84 %: about 0.8 of the
8.8 % comes from rounding in the printed constants, not from the radial coordinate.

## What it finds

**1. Each rung, measured as a shift in the threshold inlet partial pressure of the same
reactor.** The two heterogeneous corrections pull in opposite directions: the film changes
the threshold by -4.74 <!-- claim: shift_rung3_pct --> %, and resolving the particle raises
it again. How much depends on the effective diffusivity. Problem 11.5 (p. 627), on multiple
steady states for the reaction A to B of section 11.7.3, prints 5 × 10⁻⁴ m²/h. At that
value, with the printed rate constant taken as the rate without diffusion limits, the rise is
105 <!-- claim: shift_rung4_vs_rung3_pct --> % of rung 3's threshold, which puts rung 4
95 <!-- claim: shift_rung4_pct --> % above plug flow. At 10⁻⁵ m²/s the rise is
2.3 <!-- claim: shift_rung4_high_De_vs_rung3_pct --> %, which leaves rung 4 at
-2.6 <!-- claim: shift_rung4_high_De_pct --> %, below plug flow, so the sign against plug
flow depends on the diffusivity; a table in the notebook lists the values between. Axial dispersion
moves the threshold by +0.1665 %, which is the same order as the 0.104 % discretisation
error of a single 1200-cell rung-1 solve, so it is only resolvable against a
baseline on the same grid or with both models extrapolated; the shift itself is refined
over five grids.

**2. At section 11.5.2's own design point 0.018 atm, two of the five rungs are already
past their own runaway threshold**: rungs 3 and 5. The profile comparison is therefore
made at section 11.7.3's own printed inlet composition (0.00924, a *mole fraction*, hence
0.00924 atm at p_t = 1 atm), which is subcritical on all five. The ladder table prints no
hot spot at 0.018 atm for those two rungs, only "past threshold": that would be a
cold-started fixed-inlet solve above a threshold, whose answer (ignited state, or no
convergence) is decided by round-off and differs between BLAS kernels. On the coarser
(600, 10) grid rung 5's solve there ends above 900 °C on every kernel tried; that temperature is not
refined on the grid and is not a result.

**3. Section 11.5.2's sensitivity sentence holds.** The threshold,
0.018005 <!-- claim: rung1_p0_star_extrapolated --> atm, lies between the 0.018 the book
calls safe and the 0.0182 it does not. The tube radius is 0.0125 m, as Van Welsenaere &
Froment print it and as Example 11.5.3.A uses it, not the 0.0127 m of the printed 2.54 cm;
in atm, 0.0127 m would put the hot spot at 0.018 at 662 °C (computed in the notebook).
At 352 °C this model runs hotter than Fig. 11.5.2-2, which the book takes from the 1970 paper:
908 <!-- claim: rung1_T_hot_0182_K --> K against about 718 K, read from the figure, at 0.0182 atm. An inlet 0.4 % lower (offset -0.39 <!-- claim: fig_inlet_offset_pct --> % at
most, over four curves) would remove the difference. The cause is the wall temperature: the 1970 paper
draws these curves for 625 K (its Fig. 4), and 352 °C is 625.15 K. At 625 K the same constants give
719 <!-- claim: rung1_T_hot_0182_625K_K --> K, and all four maxima differ
from the curves by at most 2 <!-- claim: fig_peaks_625K_worst_dev_K --> K, with the curves
read to about 1 K.

**4. The heat criterion the chapter gives for a reactor with a hot spot cannot be
evaluated as printed.** (11.6-3), for rates that fall along the bed, does not apply here,
and its heat part would divide by (T₀ − T_w), which is zero **by construction**: section
11.5.2 sets T = T₀ = T_r at the inlet and section 11.5.3 builds its whole runaway diagram
for "the common situation where T_r = T₀". The one for a rate with a maximum in the bed is
(11.6-4); its mass part is satisfied by a factor of more than 300. Its heat criterion is dimensionally inhomogeneous as printed:
a temperature per particle diameter compared with a dimensionless Péclet number, where
its own companion in (11.6-3) is normalised by (T₀ − T_w). **Section 12.7.2, 148 pages
later (book p. 709), says the criteria are not general**: *"Mears [1976] pointed out that
these criteria were not general, and he provided alternate ones for equal feed and wall
temperatures"*, with no cross-reference in either direction. That the alternates exist
*because of* the two problems above is this page's **inference** from that sentence, and
is labelled as one; what is not an inference is that the situation it singles out, equal
feed and wall temperatures, is exactly the one section 11.5.2 builds. The finding is the
missing cross-reference, not missing knowledge. The computed
+0.17 % at a bed of 1000 particle diameters is consistent with the chapter's
50-diameter rule; its two Péclet thresholds (p. 564) are for other processes and were not
tested.

**5. Mears' interphase criterion flags the film near the threshold.** The book prints it
with the bulk density (p. 588); Mears (1971; the family is published `B1.7`'s) defines the
rate per unit particle volume. In his form it passes by a factor
1.91 <!-- claim: mears_margin_particle_volume --> at 0.00924 atm and 362 °C, where the
largest film difference is 0.85 <!-- claim: film_dT_at_startup_K --> K, and fails at rung 3's own
threshold (0.0172 atm, 352 °C, largest film difference
3.31 <!-- claim: film_dT_at_hotspot_K --> K): there the
margin is 0.55 <!-- claim: mears_margin_particle_volume_at_threshold --> and the rate at
the hot spot is 7.3 <!-- claim: film_rate_excess_at_threshold_pct --> % above the rate at
gas conditions. In the book's form the two margins are 3.79 <!-- claim: mears_margin -->
and 1.10 <!-- claim: mears_margin_at_threshold -->. Evaluate it at the hot spot of the
highest feed intended.

The chapter warns about something else. Page 513 says that for the upper part of the
curves at 0.0181, 0.0182 and 0.019 "heat and mass transfer effects would have to be taken
into account", and continues: *"There is no doubt, however, as to the validity of the lower
part, indicating excessive sensitivity in this region."* On this page the film also moves
the point where that sensitivity sets in, by -4.74 %. Critical inlet partial pressures with
film and particle gradients were derived by McGreavy and Adderley and by Rajadhyaksha et
al. (book p. 603); this page gives the values for section 11.5.2's reactor.

**6. As you climb the ladder the coefficients the book supplies for its own design case
run out, and then come back.** Rung 1's *U* is printed (and reproduced by
eq. (11.7.4-1) from rung 5's pair).
Rung 2's Péclet number Pe_a is "between 1 and 2" and its λ_ea is *"little information is available"*,
with Pe_ha used in two printed criteria and defined nowhere in the 902-page book. Rung 3 is sent
to Chapter 3's charts, and section 11.9.1 sends rung 4 to Satterfield [1970] and to Weisz &
Hicks [1962]. Rung 5's λ_er and α_w are both printed. Problem 11.5 (p. 627) prints the
effective diffusivity and the conductivity of the solid. The film coefficients and the
axial conductivity are not printed for this reactor, nor are the gas diffusivity and viscosity of the film correlation.

So the page also asks: *at which value of its own coefficient does each rung shift the
threshold by 1 %?* Each
answer is a controlled scan, swept outward from the chapter's value, every threshold
checked as a genuine 415 °C crossing, then refined between two points that passed that
check. The answers for rungs 2, 3 and 4 are roots, and they are not one
ranking. Axial dispersion moves the threshold by 0.17 % here and would have to be 4.02 times
stronger than the chapter's lower limit
(Pe_a* = 0.2488 <!-- claim: crossover_pe_axial --> ± 0.0002) to move it by 1 %. The film
shift, -4.7 % here, falls to 1 % when both film coefficients are
4.93 <!-- claim: crossover_film_scale --> times the correlated ones. The intraparticle shift
falls to 1 % at D_e = 2.27e-5 <!-- claim: crossover_D_e --> m²/s; the value printed in
Problem 11.5 is 163 <!-- claim: crossover_D_e_factor --> times smaller.

Rung 5 has no such crossover on the radii computed. When rung 1 gets, at each radius, the
wall coefficient that eq. (11.7.4-1) returns from rung 5's pair, the two-dimensional shift
goes from -8.8 % at 12.5 mm to -7.0 <!-- claim: shift_rung5_R10mm_pct --> % at 10.0 mm and
-5.0 <!-- claim: shift_rung5_R7p5mm_pct --> % at 7.5 mm (d_t/d_p = 5), with one sign
throughout.

**How the thresholds are located.** `p0_critical` makes one cold solve at the bottom
of the bracket and starts every later scan point and bisection midpoint from the
converged state at the current lower end, so it follows the branch the reactor is on as
the feed is raised. A cold start from the rung-1 profile at the same p0 is not neutral:
between rung 1's threshold and a higher one that guess is already a runaway profile, and
Newton then lands on the ignited state (about 990 °C) or fails, by round-off. On one
machine (Haswell kernel), direct starts on rung 2 at n_z = 900, Pe_a = 0.24 and 0.01817,
0.01818, 0.01819 and 0.01820 atm gave 990.9 °C, 411.5 °C, no convergence and 992.1 °C;
the page does not recompute them, since by this argument they differ between machines.
With the branch followed, the rung-2 crossover is 0.24883 <!-- claim: crossover_pe_axial -->,
inside its ±0.0002; Pe_a = 0.30 is a clean crossing (414.98 / 415.02 °C, shift
+0.8288 %); and 0 <!-- claim: scan_points_rejected --> thresholds of the three scans
are rejected, on three BLAS kernels.

**7. Fifteen printed defects, reported and none repaired.** Two are larger than the rest.

*The units.* **Section 11.5.2 is Van Welsenaere & Froment's parameter set converted from
atm to bar, and the conversion is done inconsistently.** Loading `D2.2`'s CSV of their
printed originals shows p_B0 and all three of Table 11.5.3.A-2's
inlet limits multiplied by 1.01325 (the three table limits to four digits, p_B0 within its
rounding), and the heat of reaction converted from kcal to kJ, while the back-integrated critical value 0.01651 is left in atm and
labelled bar. The book calls the two *"in excellent agreement"*: as printed they differ
by +2.2 %, and **converting consistently improves the agreement to +0.84 %**. And the
*rate constant* was never converted at all; the section's own Fig. 11.5.2-1 has atm on
its ordinate.

*Table 11.5.3.A-2's two columns disagree by up to 37 %, and this is the largest defect on
the page.* ΔT_ad = (B/A)p₀ with the example's **own** printed A = 6150 and B = 257 × 10⁶
requires 565.4 / 825.7 / 695.8 K where the table prints 411.5 / 521.1 / 466.3. Inverting
each row for the Q it needs gives 4.1102–4.1117 against the printed **Q = 3.4675**, which
agrees with the *critical radius 0.0175 m* the same example computes two paragraphs
later, not with the 0.0125 m the table states. The book's own printed
C = Q²A·exp(−E/RT + b), with C = 2U/(c_p R_t), makes Q ∝ R_t^(−1/2) and closes the loop.
**A row-by-row transcription check cannot see this**: every row transcribes at ratio
1.000000, because the printed Q agrees with the critical radius, not with the tabulated one;
this is why the page runs the cross-column test the table imposes on itself.

*And the cross-column test cannot see all of it either.* Table 11.5.3.A-1 passes that
test at 1.8 %, which does not mean the defect is *confined* to A-2: inverting each table's own printed Q for the radius it implies (by the
same route, validated against Van Welsenaere & Froment's printed Q at two radii and
against their printed C, which pins R = 0.01753 m by itself) puts **both** tables' Q at
0.0175 m while both state 0.0125 m. A-1 passes only because its two columns are not
independent of each other, where A-2's p₀ column is Van Welsenaere & Froment's own. What
the A-1 pass does rule out is a wrong B/A, a wrong conversion or a misread formula, since
every one of those would move both tables.

The printed specific heat 0.992 kJ/(kg K) sits 5.7 % from what four routes require, three
of them inside the same chapter, though the notebook also shows those four are **not**
four independent determinations (two are the first rounded or rearranged), so the 0.94 %
"spread" is not a consensus and only the conclusion survives. Group *A* of Example
11.5.3.A is printed 6150 where its own formula gives 6165.

**8. Example 11.5.1.A contradicts the definition its own equation refers to.** It takes
d_p = √1.5 × 0.003 = 0.0037 m, the sphere of equal surface *area*. Eq. (11.5.1-9),
printed two pages earlier, is d_p = 6(1−ε)/a_v = 6 V_p/S_p, which for a cylinder with
d = h = 3 mm is exactly 0.003 m. On the chapter's own definition the Ergun pressure drop
rises by **+30.7 %**, from 0.319 bar to 0.417 bar. (`A1.1` owns Ergun's
constants, which are loaded and asserted equal to the printed ones; it carries neither
McDonald nor Hicks and does not discuss the equivalent-diameter ambiguity, so this branch
of the example is not covered there.)

The fifteenth is Mears' criterion on p. 588, printed with the bulk density ρ_B where Mears
defines the rate per unit particle volume (finding 5).

## What it does not own

The chapter overlaps published pages, and this page loads their numbers rather than
restating them.

| the chapter's content | owner | what is done here |
|---|---|---|
| Van Welsenaere & Froment's runaway criteria (11.5.3) | `D2.2` | both CSVs loaded; Example 11.5.3.A checked *against the original*; criteria not rebuilt |
| Froment (1967)'s o-xylene network and its 1-D/2-D pair (11.7.3/11.7.4) | `C2.10` | both CSVs loaded and reconciled with the book's restatement; the 1967 case **not** re-run |
| Danckwerts' inlet/outlet conditions (11.6) | `A2.1` | its published dicts used unchanged; its upwind-dispersion finding applied, not rediscovered |
| the isothermal effectiveness factor (11.9.1) | `B1.1` | its exact-η CSV is the reference for eq. (11.9.1-11) |
| the Ergun friction factor (11.5.1-13) | `A1.1` | its printed-constant CSV loaded and asserted |
| Sh = 2 + 1.1 Sc^⅓ Re^0.6 | `A3.4` | used as published |
| Mears' criterion family | `B1.7` | its eq. 14 evaluated here and credited |

Also reconciled rather than annexed: the book states 365 °C for the equivalent
one-dimensional runaway limit and "less than 360" for the two-dimensional one, where
`C2.10` located both by bisection on the 1967 paper's own kinetics. **The book turns a
range into a number**; the two are printed side by side.

## Files

| file | what it is |
|---|---|
| `index.py` | the edited source of the page (jupytext percent format), paired with `index.ipynb` |
| `index.ipynb` | the executed page, nine sections in the required order |
| `model.py` | the design case (`Reactor`), the five rungs (`Ladder`), the pellet, the threshold search with its crossing control, the crossover scan and the grid-free rung-1 route |
| `test_model.py` | import, fast solves of rung 1 and the pellet, and one stored claim, run offline in seconds |
| `data/froment-2011-ch11-printed.csv` | every constant, stated result and quantitative claim read out of Chapter 11, with the book page |
| `data/froment-2011-ch11-printed.meta.yaml` | provenance, the render-not-text-layer procedure, the defect list, and the search behind each negative claim |
| `meta.yaml` | page metadata |
| `agreement.json` | the page's claims in format 2 (values, bounds and exact counts), which CI checks by kind |

## Validation summary

- **Example 11.5.1.A** reproduced to 1.5e-3 relative on the printed d_p: three friction
  factors, three pressure drops, i.e. every digit it prints, and then shown to contradict eq. (11.5.1-9) by +30.7 %
  in Δp. A third, smaller inconsistency: no single Reynolds number produces all three
  printed friction factors (they need 155.5, 155.1 and 155.5 against a printed 155; the spread is 0.45).
- **Rung 1 computed a second, independent way**: adaptive Radau on the two ODEs, no
  grid, no pymrm operator, no Newton, agreeing with the Richardson-extrapolated pymrm
  threshold to **4.0e-07** and with the extrapolated hot spot to 3.3e-05, on the six-grid
  chain (150–4800) the notebook displays *and* `agreement.json` carries: the display
  and the metric are the same memoised call. This is why the reported thresholds are the
  extrapolated ones: the 1200-cell value is 0.104 % off, comparable to the whole rung-2
  effect.
- **Both axes of the 2-D rung refined separately.** The radial axis converges at second
  order and the axial at first, so the two-dimensional model's error is set by the axis it
  is not named after, but both are tiny, and like for like (axis against an axis limit)
  the radial discretisation error at (1200, 20) is **−0.003 K** and the axial one
  **−0.029 K**. The 4.3 K axis-minus-bulk difference is the radial temperature profile the
  2-D model exists to resolve, not a grid error. Rung 5's *threshold*, by contrast, is
  refined on neither axis; its (600, 10)-vs-(1200, 20) gap of 0.107 percentage points is
  printed and no order is claimed for it.
- **Bisection, not brentq.** Above the threshold the upwind Newton may stop converging
  and the hot-spot function returns NaN, on which brentq raises *"The function value at
  x = … is NaN"*. The notebook runs brentq on all five rungs: it fails on at least one,
  and where it survives it returns the bisection root to better than 1e-10. *Which* rungs
  it survives is decided by round-off (its points above the threshold are cold-started
  fixed-inlet solves) and differs between BLAS kernels, so the page does not say which.
- **Each threshold is followed along its branch, and the crossing control runs inside
  every one.** `p0_critical` makes one cold solve at the bottom of its bracket and starts
  every later solve from the converged state at the current lower end, so the threshold
  is the one on the branch the reactor follows as the feed is raised, and no state crosses
  from one call to the next. Because bisection counts a non-converged solve as
  supercritical, the number it returns could still be a Newton-convergence boundary, so
  `p0_critical` solves at p0*(1 ∓ 1e-5) from that branch state and *raises* unless the hot
  spot is below the ceiling on one side, above it on the other, and continuous across it.
  The notebook counts the checks: **0 rejected** over every bisected threshold on the
  page, the closest verdict about 5e-3 K from its threshold, registered as an exact claim
  with that margin.
- **The searches still tolerate a rejection, and meet none.** The crossover scans sweep
  through a rejected point, refine by subdividing and keeping what validates, and *raise*
  when they cannot straddle their target. On a regular 0.001 grid in Pe_a all 9 points
  validate and the shift rises monotonically.
- **Eq. (11.9.1-11) checked twice**: against a spherical pymrm pellet solve (second-order
  convergent) and against `B1.1`'s 60 exact sphere rows, an independent transcription of
  the same closed form from a different document.
- **The book's own claim that the particle is practically isothermal** holds, and its
  second half holds more strongly: the film carries far more temperature difference than
  the particle does, for the diffusivity and the solid conductivity of Problem 11.5. The
  Prater number here is far below `B1.1`'s fold (the notebook prints both), so none of its
  multiplicity is in play and none is borrowed.
- **Group B = 257 × 10⁶ reproduced** from four other printed constants, which is what pins
  (−ΔH), ρ_B, p_B0 and the volumetric c_p together, and what convicts both the printed A
  and the ΔT_ad column of Table 11.5.3.A-2.
- **39 injected defects against 63 helper-computed metrics**, with the coverage map
  generated from the measured moves, and **63 claims** registered with `Claims`: 51
  values, 9 bounds and 3 exact counts, none structural. Every metric has exactly one helper that computes
  it, and **every** helper default is asserted equal, to 1e-12, to a number printed
  earlier in the notebook, from one list used both to check the numbers and to check
  that no metric escapes the check. Every break row is fed to the claims it touches, and
  every claim has a row that fails its own check, including the guard on the rung-1
  order fit, which the row that drops the Richardson limit sends to zero. Residuals, identities, two-route gaps and
  convergence orders are bounds with a stated basis: the rung-1 ODE-versus-pymrm gaps
  below 1e-5 (threshold) and 1e-4 (hot spot), the orders in [0.9, 1.1] and [0.85, 1.15].
  The four rung-to-rung shifts are computed on (600, 10), because the break rows cannot
  afford the (1200, 20) grid once per row; a table gives both plus the gap (at most
  0.107 pp). Among the break rows: the rung-2 shift against rung 1's extrapolated
  threshold, the crossovers on a 300-cell grid, and two rung-1 rows (no Richardson
  limit; grid ratio misread) that give the bounds a row that fails them; a row running the ladder's controls at
  the neighbouring rung's threshold fails `ladder_controls_rejected`; and a row reading
  the control's jump allowance as 0.005 K (below every measured jump, 0.012 to 0.095 K)
  re-runs the five ladder controls and the 9-point fine Pe_a grid and fails the two
  page-wide rejection counts. An AST guard rejects a metric key bound to a numeric literal, to arithmetic on literals, to a
  `float`/`int` cast of one, to a subscript of a frozen literal tuple, or to a local name (in the row's own body or a one-level helper) bound by a plain or tuple-unpacking
  assignment; its teeth are measured on **six** negative controls, one per laundering
  form, its false-positive control binds a *metric* key to a computed value, and
  **at least sixteen** forms it does *not* catch (a module-level constant among them)
  are printed and asserted to escape. `abs(0.1657)` is constant-*foldable* but is a call
  rather than arithmetic and escapes, so the claim does not say "constant-foldable", and
  the escape list is quantified as "at least". Annotated (`_a: float = 0.1657`),
  list-target (`[_a, _b] = 0.1657, 2.0`), nested-tuple (`(_a, _b), _c = (0.1657, 2.0),
  3.0`) and walrus (`(_a := 0.1657)`) bindings all escape, and are named in the escape
  list.

## Honest limits

- Tier 6. The book compares none of the models used here with a measurement on this reactor,
  and none is invented.
- **Rung 4 depends strongly on D_e.** The value used is that of Problem 11.5; the book does
  not say how it was obtained, and the printed rate constant is taken as the rate without
  diffusion limits. If the printed rate constant already contains diffusion limits, rung 4
  counts them twice and the shift is too large; the book does not say which it is. For another
  catalyst, a thin layer of V2O5/TiO2 on alumina, the book states that "there are no diffusion
  limitations neither at the fluid-solid interface nor inside the thin catalytic layer" (p. 581).
  The catalyst here is V2O5 on promoted silica gel (p. 511).
- Section 11.5.2 says the hydrocarbon concentration "is kept below 1 mole-%, in order to stay
  under the explosion limit" (p. 511). All five thresholds of the ladder table lie above
  that; the notebook's limits cell prints the comparison.
- Rung 2's magnitude (+0.1665 % extrapolated) depends on λ_ea, of which the chapter says
  "little information is available"; Pe_ma and Pe_ha are varied together, so the crossover
  at Pe_a* = 0.2488 ± 0.0002 is a crossover in *both* and not in λ_ea alone. Its accuracy
  is set by the grid, not by the refinement: the same-grid shift at a validated sweep
  point moves 0.0008 pp between 600 and 1200 cells, which on the local slope of the sweep
  is ±0.0002 in Pe_a: three figures, not the six the refinement tolerance would suggest.
- **What the rung-2 sweep does not reach.** The sweep ends at Pe_a = 0.10, where the
  shift is 2.52 %; nothing is claimed about smaller Péclet numbers.
- The film coefficients come from `A3.4`'s correlation, not from the chapter, and the
  root-found crossover is at 4.93× the correlated coefficients, so that rung's size
  depends on which correlation you pick. (That number is 4.08 if the shift is measured
  against the Richardson-extrapolated rung-1 threshold instead of the same-grid one; the
  crossover table uses the same-grid definition in **every** row, and prints both
  readings of this row.)
- **The magnitudes of all four shifts belong to section 11.5.2's simplification.** The
  notebook shows its single "pseudo-first order" rate is k₁ alone (the wanted reaction)
  used as the rate of total o-xylene consumption, with the combustion route's much larger
  heat of reaction absent. The page does not run the reaction network of section 11.7.3, so
  neither the thresholds nor the shifts are advice for a real o-xylene reactor.
- Section 11.10 (the sixth cell of Table 11.4-1), sections 11.5.4–11.5.6, 11.7.5, 11.7.6
  and Examples 11.9.1.A/B/C are out of scope.
- **Three things are read from figures**: the ordinate label of Fig. 11.5.2-1, "p₀, atm",
  the maxima of four curves of Fig. 11.5.2-2, by eye to about 1 K, and the steady maxima of
  the two curves of Fig. 11.8.2-1, by eye to about 0.5 K. No other curve, tick or
  point is digitised, traced or read off any plot, and no page image exists in this
  directory.
- Rung 5's threshold is computed on two grids only; no order or extrapolated value is given.

## Reuse

- `Ladder` is the whole ladder; for another single reaction, replace its `_source` and pass
  the same rate to `ode_reference` and `p0_critical_ode` as `rate(p, T)` in atm/m, which
  otherwise integrate the first-order rate of `rx`. A second species needs a third field in
  `Ladder.__init__` and `_ops`. Change
  `re_film` with `u` or `d_p` (`film` takes the Reynolds number from it), and divide `pe_hr`
  by the factor by which you raise `lam_er` (alone, `lam_er` changes only the wall term).
  Rung 4's effectiveness factor holds for a first-order rate only. For another tube radius
  give rung 1 the wall coefficient of that radius, eq. (11.7.4-1).
- **Locate a threshold by following the branch, not by cold starts.** Near a runaway
  threshold the discrete equations have more than one root. For the plug-flow rung the extra
  roots are not steady states: the ODE has one solution (about 400 °C at 0.0177 atm), while
  Newton started from an ignited profile converges on 600 cells to hot spots between
  828 <!-- claim: extra_root_coolest_C --> and 1042 <!-- claim: extra_root_hottest_C --> °C,
  depending on the guess. A small residual does not detect this: check a plug-flow state
  against `ode_reference`. One cold solve at a
  safe parameter value, then every scan point and midpoint started from the converged
  state at the current lower end of the bracket. No state crosses from one search to the
  next, so the number still cannot depend on the direction a sweep was run in.
- **Put the control inside the root-find, not beside it.** A bisection that treats a
  non-converged solve as "past the threshold" returns a *solver* boundary wherever the
  solver gives out, and it does that silently. Run the ±1e-5 control on **every** call and
  *raise* when it fails, record its margin, and write the searches so that a rejected
  point is used for nothing and a scan that cannot straddle its target raises.
- **The Danckwerts inlet as a length.** Because εD_ea/u_s and λ_ea/(ρ_g c_p u_s) are both
  lengths, rung 2's inlet condition is `{"a": d_p/Pe, "b": 1.0, "d": c_in}` with no unit
  bookkeeping, and the two fields differ only in their Péclet number.
- **Scale an algebraic residual to the units of its own unknown.** In this page's
  variables, (11.8.1-3) is in atm/h and (11.8.1-4) in kcal/(m³ h), so one absolute
  residual threshold (the 1e-6 test in `Ladder.solve`) is strict for one row and loose for
  the other. Dividing each balance by its own transfer coefficient puts both in the units of
  the surface unknown they determine.
- **The helper-plus-injection pattern**: one function per metric, *every* reported number
  asserted against its default call as a checked set, every break row perturbing one of
  its arguments. The failure mode it prevents: an unasserted helper running a coarser
  chain than the display, so that `agreement.json` carries a number the page does not
  show.
- **Check a two-column table against itself.** Every row of Table 11.5.3.A-2 transcribes
  from its 1970 source at ratio 1.000000 and the table is still internally wrong by a
  third, because the printed Q agrees with a different radius than the one the table states. The cross-column
  identity ΔT_ad = (B/A)p₀ is what found it.
- **Do not retype a constant from a textbook restatement of a paper.** Most of this page's
  design-case defects were found by loading `D2.2`'s and `C2.10`'s CSVs and printing them
  beside the book's, including the unit conversion and the Q of Table 11.5.3.A-2.
- **State which unit system a reproduction is in, and convert the rate constant with the
  pressures.** The sensitivity sentence holds in atm, and in bar with the printed total
  pressure of 1 bar and a converted rate constant; bar pressures in the unconverted rate
  constant put the design point 212 K above the ceiling.

## Regenerating

From the repository root:

```bash
jupytext --sync pages/D1.1-froment-fixed-bed-ladder/index.py   # after editing index.py
python scripts/run_kernels.py pages/D1.1-froment-fixed-bed-ladder  # three BLAS kernels
python scripts/check_agreement.py
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest pages/D1.1-froment-fixed-bed-ladder/test_model.py
```

## Corrections

- 2026-10-29: the rung-2 crossover was stated as 0.24883362; it is 0.24883 (±0.0002).
- 2026-10-29: the crossing control's verdict was stated as "speckled" along the Pe_a
  sweep and the tube radius, with 13 of 24 refinement probes refused; every point of
  every scan is a clean crossing.
- 2026-10-29: Pe_a = 0.30 was stated as an "ignition jump" (414.2 against 999.3 °C); it
  is a clean crossing (414.98 / 415.02 °C).
- 2026-10-29: 9.6875 mm and 9.0 mm were stated as rejected thresholds; both are clean
  crossings.
- 2026-10-29: the largest validated rung-2 shift was stated as 1.19 %; the sweep
  reaches 2.52 %.
- 2026-10-31: the notebook said that without scaling the film balances the solve converges
  to a residual of 1e-10 and a 123 K interfacial temperature difference; with the rows
  unscaled `pymrm.newton` reaches the same state as with them scaled (0.5229 K at
  0.00924 atm on 1200 cells, gap 1e-13 K), as it must: multiplying a row by a constant
  does not change the Newton step. What the scaling decides is the absolute residual test
  after the solve.
- 2026-10-31: the notebook's Reuse said the AST guard has five negative controls and eleven
  escape forms; it runs six and sixteen.
- 2026-10-31: The data said five borrowed datasets; the page loads six, from four pages.
- 2026-10-31: `meta.yaml` gave R_t* = 10.028 mm; the located value is 10.029 mm
  (± 0.030 mm).
- 2026-10-31: The data said C2.10's `froment-1967-stated-results.csv` has 18 rows; it has 19.
- 2026-10-31: this README's Reuse advice said (11.8.1-3) is in bar/m; in this page's variables
  it is in atm/h (rate of the surface reaction per unit bed volume, in partial-pressure units).
- 2026-12-23: the page said that a tube 1.25 times narrower (R_t* = 0.01003 m) brings the
  two-dimensional shift inside 1 % and that the shift changes sign below it. That held rung
  1's wall coefficient at its 12.5 mm value. With the coefficient of eq. (11.7.4-1) at each
  radius the shift is -7.0 % at 10.0 mm and -5.0 % at 7.5 mm, with one sign.
- 2026-12-23: the four rungs were ranked by how far each is from irrelevance. They cannot be:
  the dispersion shift grows to 1 % and the others fall to it, and the intraparticle factor
  was relative to an assumed diffusivity.
- 2026-12-23: the intraparticle correction was given as 4.5 times the film's (+21.43 %, and
  +15.67 % from plug flow) without its assumed D_e = 10⁻⁶ m²/s. At 10⁻⁵ m²/s it is +2.3 %,
  and -2.6 % from plug flow; also the ordering of the rungs does not transfer. The
  page now uses the 5 × 10⁻⁴ m²/h printed in Problem 11.5; see the 2026-12-25 entry.
- 2026-12-23: Mears' criterion was said to pass while the film still moved the threshold by
  4.7 %. The pass was at another feed than the threshold, and in the book's form with the
  bulk density. In Mears' form it fails at the threshold.
- 2026-12-23: the book's warning on p. 513 was quoted as covering the threshold. It is about
  the upper part of the curves; the next sentence says there is no doubt about the lower
  part, where the sensitivity sets in.
- 2026-12-23: the sensitivity sentence was said to fail by -1.105 % when read in bar. That
  mixed bar pressures with a rate constant for atm; with the rate constant converted and
  the printed total pressure of 1 bar it holds (threshold 0.01818 bar).
- 2026-12-23: R_t = 0.0125 m was said to be fixed by eq. (11.7.4-1) and to reproduce the
  chapter's figures. The equation does not exclude 0.0127 m, and rung 1 runs hotter than
  Fig. 11.5.2-2 (908 K against about 718 K at 0.0182 atm), because the figure holds for a wall
  at 625 K, not 625.15 K. The radius is the 1970 paper's.
- 2026-12-23: the page did not say that rung 5's 415 °C is the radial mean. The axis is then
  at 452 °C; with the axis at 415 °C the shift is -10.5 %.
- 2026-12-23: the page said that several steady states exist near a runaway threshold. For
  plug flow that is wrong: the extra states are roots of the discrete equations only, and
  the ODE has one solution.
- 2026-12-25: the page said "assumed diffusivity decides whether the two together raise or
  lower the threshold of plug flow" and ran rung 4 at an assumed 10⁻⁶ m²/s. Problem 11.5
  (p. 627) prints 5 × 10⁻⁴ m²/h for this reaction; with it, and with the printed rate
  constant taken as the rate without diffusion limits, film and particle together raise the
  threshold of plug flow by 95 <!-- claim: shift_rung4_pct --> %.
- 2026-12-25: the page said "the chapter reports no experiment". The book compares
  simulations with measurements for other reactors (for example Figs. 11.5.6-6 to 11.5.6-8,
  pp. 555-557); it gives no measurement for this reactor.
- 2026-12-25: the page said "Sixteen printed defects, reported and none repaired". One of
  them, the reference from section 11.5.2 to section 11.7.5, is right: section 11.7.5
  uses a more detailed kinetic model of this reaction (p. 581). The count is fifteen.
- 2026-12-25: the README said "for a different reaction, replace its `_source`". The
  routes `ode_reference` and `p0_critical_ode` integrate the first-order rate of `rx` unless
  the same rate is passed to them as `rate(p, T)`.
- 2026-12-25: the film shift was given for "adding a film around the catalyst particles to
  the plug-flow model" without its bed voidage. It is for the 0.496 of Eq. (11.5.1-16); with
  the 0.38 of Problem 11.4 it is -3.9 <!-- claim: film_shift_voidage_problem_pct --> %.
  The same holds for the rung-4 shift: film and particle together then give
  83 <!-- claim: shift_rung4_voidage_problem_pct --> %, not 95 <!-- claim: shift_rung4_pct --> %.
- 2026-12-25: the README said the audit shows "the heat of reaction and all three of Table
  11.5.3.A-2's inlet limits multiplied by 1.01325 (the three table limits to five digits".
  The heat of reaction is converted from kcal to kJ, and the three table limits agree to
  four digits.
- 2026-12-25: the notebook said that every number it reports is Richardson-extrapolated.
  Rung 1's threshold and the dispersion shift are; the other shifts are differences on one
  grid.
- 2026-12-25: the README said "The Prater number here is four orders below" the fold of
  `B1.1`. It is far below it; the notebook prints both.
- 2026-12-25: the notebook said section 11.8.2 prints a temperature and "nothing else quantitative for"
  this case. Its Fig. 11.8.2-1 shows a steady rise in the gas and a slightly larger one in the
  solid; the notebook prints its own values beside a reading of the figure.
- 2026-12-25: the README said "Written in the units the book writes them in, (11.8.1-3) is
  in atm/h". The book writes (11.8.1-3) with concentrations (p. 585); in this page's
  variables it is in atm/h.
- 2026-12-25: the README said "Only the sign of each correction against the model it
  corrects transfers to a real reactor". The page does not run the reaction network of
  section 11.7.3, so it shows no transfer to a real reactor.
