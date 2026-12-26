# E2.3: Grace's regime map: Geldart's boundaries in dimensionless form, and where his two B/D criteria part

**Grace (1986) prints two criteria for the size at which a powder passes from group B to the coarse group D of Geldart's powder classification, and they are not interchangeable: for particles of 2650 <!-- claim: t7_mcgaw_rho --> kg/m³ in ambient air the bubble-cloud criterion, with bubbles of 100 times the particle size as in his example, gives about 0.46 <!-- claim: bd19_mm_rho2650 --> mm, the Ergun criterion about 1.17 <!-- claim: bd21_mm_rho2650 --> mm.** With that bubble size the two agree only where the density difference between particle and gas is 437 <!-- claim: x_cross_19_21_exact --> times the gas density, and the cloud criterion would put four group B materials of his Table 7, of 0.52 <!-- claim: t7_B_size_lo_mm --> to 1.04 <!-- claim: t7_B_size_hi_mm --> mm, in group D. The limit from the cloud criterion depends on the bubble size chosen: with bubbles of 500 times the particle size it is 1.14 <!-- claim: bd19_mm_rho2650_db500 --> mm. Grace recommends the Ergun criterion; of the 13 <!-- claim: fig3_D_n --> group D powders in Geldart's Fig. 3, which Grace leaves out of his Fig 4 because they were classed by their ability to spout, about eight <!-- claim: fig3_D_below_eq21 --> lie below the Ergun size (read by eye). Grace writes that data on the influence of the gas properties on this boundary seem to be totally lacking.

The classification paper is Grace, *Can. J. Chem. Eng.* **64**(3) 353-363 (1986),
[doi:10.1002/cjce.5450640301](https://doi.org/10.1002/cjce.5450640301). It writes Geldart's
four powder groups as boundaries in the dimensionless particle size $d_p^*$: A/B and B/D as a
function of the density ratio $\Delta\rho/\rho$ at most, C/A for ambient air. The two B/D criteria are the cloud criterion (eqs 18-19)
and the balance of the Ergun terms (eqs 20-21). A correlation page: nothing is discretised,
and pymrm contributes only `pymrm.checks.find_roots`.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/grace-1986-printed-numbers.csv` | every constant, table cell and boundary number the page uses, as printed (strings) |
| `data/geldart-1973-fig3-group-D-crosses.csv` | the 13 crosses of Geldart's Fig 3, read by eye |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. The page borrows no dataset
from another page.

## Things to know before reusing this

- 36 <!-- claim: boundary_numbers_within --> of the 36
  <!-- claim: boundary_numbers_within_of --> comparisons with a number Grace prints are
  roundings of what his own equations and constants give, taking his printed constants
  as exact (eq 15's four with the page's air viscosity). The closest is Richardson's 53,
  computed 52.507 <!-- claim: t6_richardson_dBD -->, at
  0.985 <!-- claim: boundary_numbers_max_halfunits --> of a half-unit of its last digit.
  Over the rounding of the printed $C_1$ and $C_2$, 11 <!-- claim: boundary_numbers_undecided --> of the 36
  could also round to a neighbouring number, among them the B/D numbers of eq 19 and
  eq 21; for these the agreement holds only with the constants taken as exact. Eq 16
  (A/B) is a fit to data: its comparisons test only that its $Ar$ form is its $d_p^*$ form cubed.
- Grace prints no gas properties. Eq 15 (C/A) reproduces only for an air viscosity
  between 18.19 <!-- claim: mu_window_lo_uPas_at_rhoT --> and
  18.41 <!-- claim: mu_window_hi_uPas_at_rhoT --> µPa s at the page's air density.
- Eq 19 (cloud criterion) and eq 21 (Ergun terms equal) are both built on eq 10 with the
  same $C_1$, $C_2$, and cross once at $\Delta\rho/\rho$ =
  437.1 <!-- claim: x_cross_19_21_exact -->, exactly twice eq 19's constant $b$, at the low
  end of what Grace calls "of order 500 to $10^4$". It moves with $C_2$: with each pair of Table 6 used in both
  criteria it runs from 274.0 <!-- claim: x_cross_t6_min --> (Babu et al.) to 488.6 <!-- claim: x_cross_t6_max --> (Richardson). It also reaches 500 for $\epsilon_{mf}$ =
  0.449 <!-- claim: eps_mf_for_cross_500 --> instead of the value he assumes, or $d_b$ =
  114 <!-- claim: db_over_dp_for_cross_500 --> $d_p$ instead of 100. Over 500 to $10^4$ they differ by a factor
  1.13 <!-- claim: ratio_21_over_19_500 --> to 4.44 <!-- claim: ratio_21_over_19_1e4 -->
  in $d_p^*$. For glass in air at the test condition, B/D is
  477 <!-- claim: eq19_dp_um_T --> µm by eq 19 and 1190 <!-- claim: dpBD21_um_T --> µm by
  eq 21. Grace recommends eq 21, and his Table 7 agrees with it at the densities of its
  entries: eq 19 ends group B at 458 <!-- claim: t7_B_eq19_lo_um --> to
  476 <!-- claim: t7_B_eq19_hi_um --> µm for the four group B materials (0.52 <!-- claim: t7_B_size_lo_mm --> to
  1.04 <!-- claim: t7_B_size_hi_mm --> mm) and would call all 4 <!-- claim: t7_B_beyond_eq19 --> of them
  D; eq 21, at 1169 <!-- claim: t7_B_eq21_lo_um --> to 1189 <!-- claim: t7_B_eq21_hi_um --> µm, calls
  all 4 <!-- claim: t7_B_below_eq21 --> B. This holds for the bubble size that Grace takes as an example, a multiple of the particle size, not
  for every multiple; the notebook (R5) gives the count for a larger one. Table 7 does not contain Geldart's (1973) group D powders. Grace
  writes that the eq 21 line passes to the right of some of them, and leaves them out of his Fig 4 because they
  were classed by their ability to spout (p. 361). Tung and Kwauk's materials (groups A and B) are not used: the
  table does not say which density goes with which size. State which one you use.
- Eq 17 gives one value, 5, for $\Delta\rho/\rho$ = 1000 to 2000, where eq 16 falls from 5.36 <!-- claim: eq16_dstar_1000 --> to 3.99 <!-- claim: eq16_dstar_2000 -->; use eq 16.
- C/A (eq 15) is given for air at 298 K and atmospheric pressure; Grace writes that it is not known how
  well it performs for other gases. For B/D he found no data that show the influence of the
  gas. `eq19` returns a number below $\Delta\rho/\rho = b$ where there is no boundary: check
  $\Delta\rho/\rho > b$ first. `re_mf` and `umf_star` take $C_1$ and $C_2$, `eq19` the constants
  of `eq19_consts(K)`, and `vt` is not valid beyond the last row of Table 2.
- Eq 19 has no group D below $\Delta\rho/\rho = b$: eq 18 has no root there.
- Grace's Fig 3 is not digitised. The one reading from a figure is the 13 crosses of Geldart's Fig 3 (powders reported as spoutable), read by eye, with the reading error in its sidecar. They are compared with eq 21 only. No measured powder is drawn on the map.

## Corrections

- 2026-12-23: the title, opening and entry described the boundaries as holding "for any gas". C/A
  (eq 15) is given for air at 298 K and atmospheric pressure, and Grace writes that it is not known how
  well it performs for other gases; A/B and B/D are written in $d_p^*$ and $\Delta\rho/\rho$, with no gas specified; for B/D he found
  no data on the influence of the gas.
- 2026-12-23: "His boundaries are dimensional, so they say nothing about another gas, temperature
  or pressure" (Geldart 1973). His A/B and B/D lines have the properties of ambient air put in. His A/B
  criterion still contains the gas viscosity. He expects a higher viscosity, and from measurements of
  others a higher pressure, to move A/B to larger sizes, but he had too few results to correlate the effect
  of pressure, and knew of no study of viscosity alone.
- 2026-12-23: "the page measures the gap and does not choose". Grace's Table 7 has four group B
  materials of 0.52 <!-- claim: t7_B_size_lo_mm --> to 1.04 <!-- claim: t7_B_size_hi_mm --> mm from sources with one stated group: eq 21 puts all
  4 <!-- claim: t7_B_below_eq21 --> in group B, eq 19 (with $d_b$ = 100 $d_p$) puts all 4 <!-- claim: t7_B_beyond_eq19 --> in group D.
  Geldart's group D powders, which Grace leaves out, do not all lie beyond eq 21.
- 2026-12-23: the measured gap between the two B/D criteria was listed as an addition to the paper.
  Grace draws both criteria and their crossing for ambient air in his Fig 4, and his printed limits for eq 19 and eq 21 give the gap; the page adds the value of the crossing.
- 2026-12-23: eq 17 was called a boundary "for any gas". It holds for $\Delta\rho/\rho$ = 1000 to 2000.
- 2026-12-23: "whether every boundary number he prints follows". The numbers he derives follow; the
  A/B line (eq 16) is a fit to data and its constants are taken as given.
- 2026-12-23: "so that 53 cannot be decided" named one number. Over the rounding of $C_1$ and $C_2$,
  11 <!-- claim: boundary_numbers_undecided --> of the 36 could round to a neighbouring number.
- 2026-12-23: Reuse listed `re_mf`, `umf_star` and `eq19` among the functions that "take the dictionary
  `K`". `re_mf` and `umf_star` take $C_1$ and $C_2$, and `eq19` the constants of `eq19_consts(K)`.
- 2026-12-26: "the bubble-cloud criterion gives about 0.46" and "They agree only where the density difference
  between particle and gas is 437" named no bubble size. Both hold for bubbles of 100 times the particle size, Grace's example; with
  bubbles of 500 times the particle size the cloud criterion gives 1.14 <!-- claim: bd19_mm_rho2650_db500 --> mm at the same density.
- 2026-12-26: "Some of Geldart's group D powders, which Grace sets aside, lie below the Ergun size". Read by eye from
  Geldart's Fig 3, about eight <!-- claim: fig3_D_below_eq21 --> of the 13 <!-- claim: fig3_D_n --> powders lie below the Ergun size at their density.
- 2026-12-26: "so what could move it is the assumed" bubble multiple and $\epsilon_{mf}$ (the crossing of eq 19 and eq 21).
  The crossing is exactly twice eq 19's $b$, so it also moves with $C_2$: with each pair of Table 6 used in both criteria it runs from
  274.0 <!-- claim: x_cross_t6_min --> (Babu et al.) to 488.6 <!-- claim: x_cross_t6_max --> (Richardson).
- 2026-12-26: Table 7 "with a stated group, size and density range" for each material. Table 7 prints, for each source, the group or
  groups and the ranges of size and density; the four group B materials are the four largest sizes printed by the sources that list group B alone.
- 2026-12-26: "he prints no value for either" (the size of the gap and the crossing). Grace prints the limits of eq 19 for 500 to $10^4$
  and eq 21's value on p. 361, from which the gap follows; he prints no value for the crossing.
- 2026-12-26: Reuse: "Replace the A1 entries of `K` (temperature, pressure, molar mass, Sutherland constants)". The temperature and
  pressure are `eq15_T_K` and `eq15_P_kPa`, and `air` takes an ideal gas and a viscosity that does not depend on pressure, so for a dense gas
  the density and viscosity are scaled through `A_M_air` and `A_mu_factor`.
- 2026-12-26: "Eq 17 is eq 16 over 1000 to 2000 only". Eq 17 is a rounded eq 16 there, and its 5 differs from eq 16's value inside that
  range by the factors printed in R6 of the notebook.
- 2026-12-26: "Each function takes the one dictionary `K`". `study` takes `K`; `re_mf`, `umf_star`, `eq19` and `crossing_closed` take the
  constants themselves.
- 2026-12-26: Table 7 "which prints the group, size and density of each". It prints them per source, as ranges, with the group or groups.
- 2026-12-26: "four powder groups as boundaries in the dimensionless particle size $d_p^*$ as a function of". Only A/B and B/D are a function of
  the density ratio, and at most; C/A is for ambient air: eq 14 fixes
  $g\Delta\rho d_p^3$, so its value in $d_p^*$ contains $\rho/\mu^2$.
- 2026-12-26: "and eq 21, in which no gas" property appears. $d_p^*$ contains the gas density and viscosity; eq 21 is one value of $d_p^*$
  for every density ratio.
- 2026-12-26: "none of which the paper prints" (the page's own assumptions). The paper prints the temperature and pressure of A1 (p. 359) and the density ratios of A3, 500 and $10^4$ (p. 361).
- 2026-12-26: "A1.8 owns drag closures and Richardson-Zaki against data". A1.5 owns Richardson-Zaki.
