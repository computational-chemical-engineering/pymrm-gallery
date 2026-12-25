# J1.3: BET 1938, the theory that yields the surface, against the theory that has to be given it

**On the numbers printed in Brunauer, Emmett and Teller's 1938 paper on gas adsorbed on a solid in
several layers, the polarization of one argon layer by the layer below it is about 100 times weaker
than Bradley's fit of the older polarization theory needs; and their own equation yields the amount of
gas in one complete layer, and with the area of one molecule the surface of the solid, which the older
theory had to be given.** In binding energy the factor is about 10⁴. The test of the new equation that is
not a fit is that different gases must give one surface. Over the six isotherms on silica gel without butane
the largest deviation from the mean falls from 16.2 <!-- claim: t3_vm_maxdev_no_butane_pct --> % in the fitted volume of one layer to 10.5 <!-- claim: t3_liquid_maxdev_no_butane_pct --> % in area, on
liquid packing. With the butane row of Table III as printed it falls from 46.9 <!-- claim: t3_vm_maxdev_pct --> % to 10.6 <!-- claim: t3_liquid_maxdev_pct --> %, but that row does not describe
the butane points in Fig. 2 of the paper: with the line drawn there the deviation in area, on the same packing,
is about 19 <!-- claim: t3_liquid_maxdev_line_pct --> %. The older theory is judged here as its
opponents restate it; its own papers were not read.

The line that is still drawn through the points of a BET plot is a fit with two constants over three
tenths of the pressure range, and the older theory had fitted various isotherms too, as the paper
says on its first two pages. So this page follows the paper's own order: first Section I, the case
against the polarization theory of de Boer, Zwicker and Bradley, and then the evidence for the new
equation, with fits and tests kept apart. The paper confronts the two theories once more, on journal
page 317: the amount of argon on copper sulfate that Brunauer, Emmett and Teller take as one layer,
Bradley took as "about 18.5 layers".

**Source.** Brunauer, S., Emmett, P. H. and Teller, E. (1938). *Adsorption of
gases in multimolecular layers*. J. Am. Chem. Soc. **60**(2), 309–319,
[doi:10.1021/ja01269a023](https://doi.org/10.1021/ja01269a023). Received
November 19, 1937. **It is the only document read.** Identity confirmed from its
own title page on a native-resolution render: the running head "Feb., 1938 …
309", the contribution line "[Contribution from the Bureau of Chemistry and Soils
and George Washington University]", the title and the by-line "By Stephen
Brunauer, P. H. Emmett and Edward Teller".

`pdfimages -list` reports every page as **CCITT-G4 bilevel at 300 ppi native**,
so pages were rendered at 300 ppi (a larger render would only interpolate), and
**every numeric was cropped out and re-read at digit scale**. The PDF's text
layer was not used for any digit. That discipline changed one reading: at page
scale the Fig. 1 legend appears to name catalyst "358" where Table I has 958; at
crop scale it reads 958 and the two agree.

- `index.py`: the page source (jupytext percent format), paired with `index.ipynb`.
- `index.ipynb`: the page. Runtime about 10 s.
- `model.py`: the BET forms, the two ladders, the inflection and its maximum, the
  table arithmetic and a root finder that raises unless it finds one root;
  `test_model.py` checks them offline in seconds.
- `data/bet-1938-table1-nitrogen-90K.csv`: Table I, twelve nitrogen isotherms.
- `data/bet-1938-table2-e1el-gases.csv`: Table II, four gases on two adsorbents.
- `data/bet-1938-table3-silica-gel.csv`: Table III, seven isotherms of six gases on one silica gel.
- `data/bet-1938-table4-so2-silica-gel.csv`: Table IV, SO₂ at six temperatures.
- `data/bet-1938-table5-charcoal.csv`: Table V, eight isotherms on charcoal.
- `data/bet-1938-fig2-butane-line.csv`: readings of four drawn lines of Fig. 2 (ours, not printed values).
- `data/bet-1938-printed-claims.csv`: 91 <!-- claim: printed_claims_rows --> scalars from prose, footnotes and the
  constant blocks of figures; the page reads 59 <!-- claim: printed_claims_read --> of them.

**No other page's dataset is loaded**, so none of the cross-page reconciliation
obligations apply. **No curve is digitised, no figure is reproduced, and no page
image is committed anywhere.** One point is read off Fig. 4 and four straight lines off Fig. 2, the butane
line among them; the paper gives its isotherms only in figures, as curves with the measured points marked
(Figs. 1 to 6). Otherwise, where a figure is used it is a block of
hand-lettered *constants* sitting inside the plot frame: Fig. 3 because it is
the only place in the paper where $v_\mathrm{m}$ and $c$ are printed for the
same isotherm, Fig. 4 because it is the only place a $v_\mathrm{m}$ is printed as
*calculated* rather than fitted.

## What the page establishes

**1. The polarization between layers is about 100 times too weak.** The paper's chain is
reproduced input by input: the two lattice sums of footnote 10 differ by exactly
-0.466 <!-- claim: polar_lattice_net -->,
$d$ = -0.352523 <!-- claim: polar_d_recomputed --> against the printed "−0.35",
$C = d\,(\alpha/r^3)$ = -0.010223 <!-- claim: polar_C_recomputed --> against the
printed "−0.01", and $K_1 = C^2$ = 1.045e-4 <!-- claim: polar_K1_recomputed -->
against the printed "10⁻⁴". Bradley's fit needs
$C$ = 0.989 <!-- claim: bradley_C_from_eq1c --> instead:
96.8 <!-- claim: C_factor_bradley_over_computed --> times larger in the dipole
ratio and 9361 <!-- claim: energy_factor_bradley_over_computed --> times in the
energy. The lattice sums are the paper's; summed directly, the adjacent-layer term is
-0.406 <!-- claim: lattice_net_direct -->, which makes $C$
-0.0089 <!-- claim: polar_C_direct --> and the factor 111 <!-- claim: C_factor_direct -->.
The conclusion is the same.

**2. Bradley's $k$ above 1/2 is a product of an approximation, and is not used against his fit.** His
fit and a microscopic estimate of the surface gave $K_1 = C^2$; the approximate eq. (1c) turned that
into $k$ = "0.615", which is 1.23 <!-- claim: bradley_k_over_eq1b_limit --> times the limit 1/2 of
eq. (1b), as footnote 3 of the paper notes. The page solves the recursion
$\mu_i = k(\mu_{i-1}+\mu_{i+1})$ itself. At the computed $k$ it returns eq. (1b) to below
1e-12 <!-- claim: ladder_vs_eq1b_reldev -->, wherever the ladder is cut (relative spread below
1e-12 <!-- claim: ladder_truncation_spread_physical --> over 100 to 600 layers). At $k$ = "0.615" the
spread is 4.48 <!-- claim: ladder_truncation_spread_bradley -->, which tests eq. (1c) and not the
theory: his $K_1$ = 0.978 <!-- claim: bradley_K1 --> for aluminum sulfate needs
$k$ = 0.49997 <!-- claim: bradley_k_exact --> in the recursion, and there the dipoles decay by
1.1 <!-- claim: bradley_film_decay_pct --> % per layer. The case against the theory rests on the size
of $C$. For his copper sulfate BET take as one layer what he counted as
"about 18.5 layers"; with the slope of his fit kept, his $C$ becomes 0.50 <!-- claim: bradley_C_area_corrected -->, still
49 <!-- claim: C_factor_area_corrected --> times the computed ratio.

**3. The BET evidence, split into what was fitted and what was not.** The
isotherm agreement is a fit and is labelled one everywhere; the page never
reports it as a metric. What is *not* a fit is that isotherms of different gases, each with
its own fitted $v_\mathrm{m}$, must give the same surface area once converted through
cross-sections computed from bulk densities. Over the six isotherms on silica gel without butane that brings
the largest deviation from 16.2 <!-- claim: t3_vm_maxdev_no_butane_pct --> % in $v_\mathrm{m}$ to
10.5 <!-- claim: t3_liquid_maxdev_no_butane_pct --> % in area, with the density of the liquefied gas.
With Table III's butane row as printed the seven isotherms go from
46.9 <!-- claim: t3_vm_maxdev_pct --> % to 10.6 <!-- claim: t3_liquid_maxdev_pct --> %
(factor 4.42 <!-- claim: discrimination_factor_silica -->; the paper gives "15%" with the density of the
solidified gas and "10%" with the liquefied), and most of that is butane, whose printed
$v_\mathrm{m}$ is about half that of the others. With the butane line of Fig. 2 the seven isotherms go from
57.5 <!-- claim: t3_vm_maxdev_line_pct --> % in $v_\mathrm{m}$ to
19 <!-- claim: t3_liquid_maxdev_line_pct --> % in area on liquid packing and to
13 <!-- claim: t3_solid_maxdev_line_pct --> % on solid packing. Which packing gives the smaller deviation
therefore depends on the butane row, and the page does not rank the packings. For the five isotherms of N₂, A, O₂ and CO
the conversion widens the spread, from 4.9 <!-- claim: t3_vm_maxdev_permanent_pct --> % to
10.3 <!-- claim: t3_liquid_maxdev_permanent_pct --> %. On charcoal, with butane left out as in the
paper, it is 18.6 <!-- claim: t5_vm_maxdev_pct --> % to 7.9 <!-- claim: t5_liquid_maxdev_pct --> %;
with butane, 65.2 <!-- claim: t5_vm_maxdev_with_butane_pct --> % to
31.2 <!-- claim: t5_liquid_maxdev_with_butane_pct --> %. The polarization theory cannot supply this
test from a fit: $v_\mathrm{m}$ enters it through $n = v/v_\mathrm{m}$, but the fit gives only the
ratio $\ln K_1/v_\mathrm{m}$, and de Boer and Zwicker could not evaluate $K_1$ because, in all
cases but one, the surface was unknown.

**4. $v_\mathrm{m}$ against point B is weaker evidence than it looks.** The paper claims it on journal
page 315 for the **twelve** isotherms of Table I ("the two seldom differing by as
much as 10 %"); the page extends it to the eighteen non-butane pairs of Tables I
and III. The page derives in closed form, and confirms by an independent root-find, that the
inflection point of the infinite-layer isotherm, eq. (A), can never exceed

$$\frac{v(x_\mathrm{infl})}{v_\mathrm{m}} \;\le\; \frac{2}{\sqrt3}
\qquad\text{at } c = 27+15\sqrt3,\;\; x = 3\sqrt3-5,$$

that is 1.1547 <!-- claim: bet_inflection_ceiling -->, for every $c$.
So on such an isotherm a point read at or below the inflection sits *above*
$v_\mathrm{m}$ by 15.5 <!-- claim: ceiling_excess_pct --> % at the very most. With at most $n$ layers,
eq. (B), the limit is higher: 1.164 <!-- claim: ceiling_eqB_n6 --> at $n = 6$,
1.194 <!-- claim: ceiling_eqB_n5 --> at $n = 5$; at $n = 4$ it is 1.21 <!-- claim: eqB_n4_inflection_at_c100 --> at $c = 100$ and higher for smaller $c$. Do not use it for $n$ below 5. In Table I point B lies above
$v_\mathrm{m}$ in 3 <!-- claim: t1_rows_B_above_vm --> of the twelve rows only, so the limit says nothing
about the others. **The bound is one-sided**: nothing
limits such a point from below, and on this paper's own Table III
butane isotherm point B is only 0.4828 <!-- claim: lowest_pointB_over_vm --> of
the printed $v_\mathrm{m}$ (0.61 <!-- claim: butane_pointB_over_vm_line --> of the one that the line of Fig. 2 gives). Over the eighteen non-butane pairs mean(inflection / point B) =
1.148812 <!-- claim: inflection_over_pointB_mean -->, i.e. the inflection sits
14.881 <!-- claim: inflection_above_pointB_pct --> % **above** point B,
equivalently point B sits 12.954 <!-- claim: pointB_below_inflection_pct --> %
below the inflection. The ceiling is not in the 1938 paper. A web search summary of Gregg and Sing's
textbook *Adsorption, Surface Area and Porosity* gives its content (up to 15 % above $v_\mathrm{m}$
for $c$ above 9); the book was not opened, and later literature was not searched systematically.

## One printed statement does not survive

Proved in the F2.3 order: **pin what is not free first**. The paper never
defines its "±". Table II's four gases pin it exactly, and the two halves are
*not* rounded alike: the printed "840 ± 50", "650 ± 55", "1460 ± 120" and
"1900 ± 30" are the **midrange rounded to the nearest 10 cal**
(4 <!-- claim: t2_centre_hits --> of 4 exact, worst residual
4 <!-- claim: t2_band_centre_max_dev_cal --> cal) and the **half-range rounded to
the nearest 5** (4 <!-- claim: t2_half_hits --> of 4; argon's "55" is not a
multiple of 10, and CO₂'s half-range 122.5 <!-- claim: t2_CO2_half_range_cal -->
is an exact tie printed as "120"). Applied to Table I:

| basis | midrange | half-range | rounds to | printed |
|---|---|---|---|---|
| all twelve rows, as the sentence says | 824.5 <!-- claim: t1_band_twelve_row_centre_cal --> | 86.5 <!-- claim: t1_band_twelve_row_half_cal --> | 820 ± 85 (± 90 on a nearest-10 half-width) | 840 ± 70 |
| eleven rows, `Cr2O3 gel` (738) omitted | 841.5 <!-- claim: t1_band_eleven_row_centre_cal --> | 69.5 <!-- claim: t1_band_eleven_row_half_cal --> | 840 ± 70 (both rules) | 840 ± 70 |

Verbatim on the crop, and the ellipsis spans a **sentence boundary**: "For
nitrogen $E_1-E_\mathrm{L}$ is uniformly 840 ± 70 cal. Since $E_\mathrm{L}$ is
about 1330 cal., $E_1$ is therefore 2170 ± 70 cal. for nitrogen on all twelve
adsorbents." The first sentence is about "the last column of Table I", which has
twelve rows, so the substance is unchanged, but the page is reporting an
authors' error and shows the quotation at full length for that reason.

840 ± 70 is the *eleven*-row number. 2 <!-- claim: t1_rows_outside_printed_band -->
rows fall outside the band as printed, and of the twelve possible single-row
omissions exactly 1 <!-- claim: t1_omissions_both_rules --> reproduces it under
**both** half-width rounding rules, the one shown, which the page checks rather
than assumes. $E_1 = 2170 \pm 70$ inherits the same basis. **Reported, not
repaired**; the page does not claim to know which the authors intended.

Four smaller ones, all reported and none repaired: footnote 10's
`(8.357 - 8.823/r^3)` is mis-grouped (it must be the difference of the two sums over $r^3$, which gives
the "0.466" used two lines later exactly); Table IV's $E_1$ column is
5 <!-- claim: t4_E1_closure_max_cal --> cal out on one row, at a rounding
half-way point; catalyst 954's nitrogen $v_\mathrm{m}$ disagrees by
15.6 <!-- claim: t1_954_two_places_pct --> % between Table I and Fig. 4, with
**no sample mass printed for Table I's row**, so the page prints both readings
and adopts neither; and Table V's two argon rows repeat one $v_\mathrm{m}$
("215.5") and one solid-packing surface ("746") across a 13 K interval, where the
only other gas measured at both temperatures does not.

A fifth is quantitative rather than typographic. Recovering the molecular
cross-sections independently from Tables III and V agrees to
0.6631 <!-- claim: sigma_cross_table_max_pct --> % at worst, but that maximum is
**not** the printed rounding. $V_\mathrm{STP}$ and $N_\mathrm{A}$ cancel in the
ratio, so the rounding envelope follows from the printed quantisation alone: for
the pair that sets the maximum (CO at −183 °C, liquid packing) it is
0.221 <!-- claim: sigma_worst_envelope_pct --> %, a factor
3.0 <!-- claim: sigma_cross_table_max_over_envelope --> smaller than what is
observed. 13 <!-- claim: sigma_pairs_inside_envelope --> of the fourteen pairs
sit inside their own envelopes; that one does not, all four of its inputs were
re-read at digit scale, and the cause is **unknown**.

A sixth is in Fig. 2. The butane row of Table III does not describe the butane points of Fig. 2. On its
own scale B (x 10^2) the line of curve 7 has an intercept of 0.80e-2 <!-- claim: butane_fig2_intercept --> and a
slope of 2.80e-2 <!-- claim: butane_fig2_slope --> per cc, so $v_\mathrm{m}$ = 46 <!-- claim: butane_line_vm --> cc/g and
$c$ = 4.5 <!-- claim: butane_line_c -->, against the printed 58.2 <!-- claim: butane_printed_vm --> cc/g and
1930 <!-- claim: butane_printed_E_cal --> cal ($c$ = 35 <!-- claim: butane_printed_c -->). The line gives
816 <!-- claim: butane_line_E_cal --> cal. Why the row and the line differ is not established. The reading of the
figure is ours (sample 0.606 g); the lines of carbon dioxide, argon
and carbon monoxide, read in the same way, return the $v_\mathrm{m}$ of Table III to below 2 <!-- claim: fig2_other_gases_max_dev_pct --> %.

## What pymrm adds

Nothing to the BET equation. Eqs. (26), (28), (A), (B) and (E) are closed forms;
there is no grid, no time step and no transport anywhere, and the closed-form algebra of the page needs
no pymrm. `newton` and
`NumJac` earn their place in three narrow ways: a route to the isotherm that
shares no algebra with it (the layer equilibria solved for $\{s_i\}$ and eq. (15)
summed term by term, exercised on $n = 1, 2, 5,
6, 7$ and $\infty$, agreeing to below
1e-12 <!-- claim: ladder_vs_eqB_max_reldev --> and *catching* a mistyped
$(n+1)$); the same treatment applied to the rival's recursion; and the continuous
$n$ behind each printed percentage. Every `newton` call raises unless it reports
success. `pymrm.checks` supplies the root-finds (`find_roots`, raising unless it
finds exactly one root) where a sweep would have been wrong, and the observed
order of the one finite-difference step on the page. Sampling the ceiling on a
40-node log grid instead of root-finding it moves the ceiling only in the
**sixth** significant figure (1.1546960 <!-- claim: ceiling_sampled_grid -->
against 1.1547005 <!-- claim: bet_inflection_ceiling -->,
3.9e-6 <!-- claim: ceiling_sampled_grid_reldev --> relative) but moves $c^\ast$
by **1.43 <!-- claim: c_star_sampled_grid_pct --> %**
(52.2335 <!-- claim: c_star_sampled_grid --> against
52.9808 <!-- claim: c_at_inflection_ceiling -->, because the grid has a node
there). The maximum is quadratic, so its *location* degrades far faster than its
*value*; it is the location a reader would quote, and that is the break row. The
root-found $c^\ast$ sits on a central-difference derivative: its gap to
$27+15\sqrt3$ falls with the step as $h^2$ (observed order
2.0 <!-- claim: c_star_fd_order -->) and is below
1e-9 <!-- claim: c_star_two_route_reldev --> at the step the page uses.

## Caveats worth reading before reusing anything

- **Tier 6 throughout.** Not one number in any table is an adsorption measurement; apart from
  the liquid density and the heat of liquefaction in Table IV, every
  entry is a constant the authors derived from an isotherm. Reproducing one is
  reproduction, never validation.
- **The rival is judged in its opponent's words.** De Boer & Zwicker (1929),
  de Boer (1931, 1932) and Bradley (1936) are read *through* this paper's
  restatement. None is on disk; none was consulted. If you need to cite the
  polarization theory, go to the originals.
- **$c$ is a reconstruction wherever it appears**, inverted from
  $E_1-E_\mathrm{L}$ through footnote 16, but the inversion is the authors' own
  operation run backwards. Journal page 313 says the energies were obtained
  *from* $c$ ("From $c$ one can obtain an approximate value for
  $E_1-E_\mathrm{L}$"), with footnote 16's prefactor already set to 1, so the inversion
  returns the authors' fitted $c$ to the 0.28 <!-- claim: c_rounding_cost_pct --> %
  the integer $E$ column costs.
- **The prefactor of footnote 16 is an assumption.** At one temperature it cannot be separated from
  $E_1-E_\mathrm{L}$. Table IV gives $E_1-E_\mathrm{L}$, and so $c$ through footnote 16, for sulfur dioxide on silica gel at six temperatures. The paper
  reads them as an $E_1-E_\mathrm{L}$ that decreases markedly with decreasing temperature. If instead
  prefactor and $E_1-E_\mathrm{L}$ are both taken as constant, they come out as 6.2 <!-- claim: t4_prefactor -->
  ($\ln A$ = 1.83 <!-- claim: t4_ln_prefactor --> ± 0.16 <!-- claim: t4_ln_prefactor_se -->) and
  674 <!-- claim: t4_E1_minus_EL_fit_cal --> ± 79 <!-- claim: t4_E1_minus_EL_fit_se_cal --> cal/mol (± one
  standard error of the line).
- **A $c$ carried to another temperature can be far off.** Nitrogen on catalyst 954 at 77.3 K has
  $c$ = "156.7" fitted directly in Fig. 3, against 350.36 <!-- claim: c_fig4_at_77K --> implied by the
  "900" cal that Fig. 4 carries over from the −183 °C fit for its *calculated* curve, a factor
  2.24 <!-- claim: c_two_routes_factor_77K -->; nitrogen on silica gel gives
  1.63 <!-- claim: c_extrapolation_factor_silica --> in the same way. If every $c$ of Table I were too
  high by the first factor, 7 <!-- claim: t1_rows_breaching_scaled --> of the twelve rows would pass
  the single-point rule's "5 %" and the smallest $c$ would be
  27.58 <!-- claim: t1_min_reconstructed_c_scaled -->. They are not extrapolated: they are fitted at
  90.1 K, the temperature of that rule. Fit $c$ again at each temperature.
- **The single-point rule needs a large enough $c$.** For the infinite-layer equation (A) and 5 % it is
  38 <!-- claim: single_point_c_threshold --> at $p/p_0 = 1/3$, the paper's example, where the worst row
  of Table I is 3.14 <!-- claim: single_point_worst_underestimate_pct --> % low. The 760 mm point of
  nitrogen at −183 °C lies near 0.28 <!-- claim: x_760_from_fig4 -->, from a reading of one point of
  Fig. 4; there it is about 50 <!-- claim: single_point_c_threshold_760 -->, and the worst row is
  4.1 <!-- claim: single_point_worst_760_pct --> % low. The paper's statement holds on all twelve rows
  at both. With at most $n$ layers, eq. (B), the same condition at $p/p_0 = 1/3$ needs a larger $c$:
  43 <!-- claim: single_point_c_threshold_n6 --> at $n = 6$ and
  53 <!-- claim: single_point_c_threshold_n5 --> at $n = 5$.
- **The molecular cross-sections behind Tables III and V are recovered**, not
  read: Emmett & Brunauer (1937) is not on disk. The recovery is checked across
  the two tables independently and agrees to
  0.66 <!-- claim: sigma_cross_table_max_pct --> % (see the fifth defect above for
  what that number is and is not). The circularity risk is bounded with a
  measurement rather than an argument: a σ set tuned to flatten the silica-gel
  areas exactly leaves the charcoal areas spread by
  14.38 <!-- claim: sigma_tuned_charcoal_spread_pct --> % against
  7.37 <!-- claim: sigma_printed_charcoal_6_pct --> % for the printed set on the
  same six rows, a factor 1.95 <!-- claim: sigma_tuned_power -->, real but
  modest; on the seven-row basis with Table III's butane row as printed the test has no power at all
  (31.28 <!-- claim: sigma_tuned_charcoal_7_pct --> % against
  31.04 <!-- claim: sigma_printed_charcoal_7_pct --> %), and with the butane line of Fig. 2 the tuned set
  gives 16.0 <!-- claim: sigma_tuned_charcoal_7_line_pct --> % against the same 31.04 <!-- claim: sigma_printed_charcoal_7_pct --> %, so on that basis the test
  does not support the printed set. All are printed.
- **Left out:** Fig. 6 (it needs the vapour pressure of ethyl chloride, which the paper prints nowhere
  as a number and only draws as unlabelled dashed verticals) and the Darco statement (it refers to an
  isotherm that appears nowhere in the paper). Footnote 13's eqs. (C) and (D) are described and not used,
  because the paper never evaluates them either.
- **This page is not a rate.** The linear-driving-force constant is `J1.5` and
  breakthrough with a linear isotherm `J1.7`; neither contains a BET isotherm.

## Corrections

- 2026-12-23: said "seven gases" for Table III. It has seven isotherms of six different gases, nitrogen
  at two temperatures.
- 2026-12-23: said that Section I "is the only part of the argument where two theories are made to
  disagree about something measurable". Journal page 317 does so too: what BET take as one layer of
  argon on copper sulfate, Bradley took as about 18.5 layers.
- 2026-12-23: said of the polarization theory "it has no $v_\mathrm{m}$". It has: $n = v/v_\mathrm{m}$.
  A fit gives only the ratio $\ln K_1/v_\mathrm{m}$.
- 2026-12-23: said that Bradley's $k$ "is also outside the range" with a decaying solution and that
  "there is no decaying film to find". That $k$ came from his fitted $K_1$ through the approximate
  eq. (1c); in the exact recursion the same $K_1$ gives $k$ = 0.49997 <!-- claim: bradley_k_exact -->
  and a decaying film.
- 2026-12-23: said that the prefactor of footnote 16 is "**not measurable anywhere in this paper**".
  Table IV gives $E_1-E_\mathrm{L}$, and so $c$ through footnote 16, for sulfur dioxide on silica gel at six temperatures, and with both constants independent of temperature the
  prefactor is 6.2 <!-- claim: t4_prefactor -->.
- 2026-12-23: said that the single-point rule "does not survive" the factor
  2.24 <!-- claim: c_two_routes_factor_77K -->, and took that factor as the doubt on every $c$. It is
  the error of carrying $c$ from 90.1 to 77.3 K; the $c$ of Table I are fitted at 90.1 K.
- 2026-12-23: said "that the 760 mm point sits near $p/p_0 = 1/3$". The paper gives 1/3 as an example;
  the point lies near 0.28 <!-- claim: x_760_from_fig4 -->, where the worst row of Table I is
  4.1 <!-- claim: single_point_worst_760_pct --> % low.
- 2026-12-23: said that other gases failing the 5 % "is why the authors scoped the sentence to
  nitrogen". The paper gives no reason, and carbon monoxide on the same silica gel passes.
- 2026-12-23: called the ceiling $2/\sqrt3$ "the page's own result" and gave it "for every $c$ whatever". A
  web search summary of Gregg and Sing's textbook gives its content, and it holds for the infinite-layer
  equation only; with at most five layers the limit is 1.194 <!-- claim: ceiling_eqB_n5 -->.
- 2026-12-25: said that "over seven isotherms on silica gel the largest deviation from the mean falls from 46.9 % in the fitted volume of one layer to 10.6 % in area, on the better of the paper's two packings", without a condition. That holds with the butane row of Table III as printed, which does not describe the butane points of Fig. 2. With the line drawn there the deviation in area is about 19 <!-- claim: t3_liquid_maxdev_line_pct --> % on liquid packing and 13 <!-- claim: t3_solid_maxdev_line_pct --> % on solid packing, which reverses the order of the two packings; without butane the change is 16.2 <!-- claim: t3_vm_maxdev_no_butane_pct --> % to 10.5 <!-- claim: t3_liquid_maxdev_no_butane_pct --> %.
- 2026-12-25: said that the paper reads the six values of Table IV as an E1 - EL that "decreases with temperature (journal p. 317)". The paper says that it decreases markedly with decreasing temperature.
- 2026-12-25: said "The paper's isotherms exist in it only as drawn curves". The paper gives its isotherms in figures as curves with the measured points marked (Figs. 1 to 6).
- 2026-12-25: said that $v_\mathrm{m}$ and $c$ were fitted on "the isotherm itself, over $0.05<p/p_0<0.35$" for every table. That holds for Table I and for Table III without butane. For butane the paper names curve 7 of Fig. 2, whose points start near 0.18, but the printed row does not describe them. For Table IV the paper prints $n = 3.5$ for eq. (B), and by its method (p. 316) $v_\mathrm{m}$ and $c$ come first from eq. (A). Charcoal is fitted with eq. (E).
- 2026-12-25: the sidecar of Table I said that c is 'labelled as a reconstruction with a measured factor-2 uncertainty'. The factor 2.24 <!-- claim: c_two_routes_factor_77K --> is the error of carrying $c$ from 90.1 to 77.3 K; the $c$ of Table I are reconstructed from $E_1-E_\mathrm{L}$ through footnote 16, which returns the authors' fitted $c$ to 0.28 <!-- claim: c_rounding_cost_pct --> %.
- 2026-12-25: said "Eq. (7) is not stated to follow from (5) and (6)". The paper states that eq. (7) follows from (5) and (6) (journal p. 310); a symbolic check confirms it.
- 2026-12-25: said that "the whole of sections 1, 3, 5, 6, 7, 8 and 9 would run with pymrm uninstalled". Only the algebra of sections 3, 5 and 9 needs no pymrm; sections 1, 6, 7 and 8 call its root finder.
- 2026-12-25: described the table of printed scalars as one of scalars "that the page checks (91 entries)". The table has 91 <!-- claim: printed_claims_rows --> entries, of which the page reads 59 <!-- claim: printed_claims_read -->.
