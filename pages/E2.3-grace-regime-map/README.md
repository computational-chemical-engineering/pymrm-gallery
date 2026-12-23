# E2.3: Grace's regime map: Geldart's boundaries in dimensionless form, and where his two B/D criteria part

**Grace (1986) prints two criteria for the size at which a powder becomes a group D powder, and they are not interchangeable: for sand or glass of 2650 <!-- claim: t7_mcgaw_rho --> kg/m³ in ambient air the one based on bubble clouds ends group B at about 0.46 <!-- claim: bd19_mm_rho2650 --> mm, the one based on the Ergun equation at about 1.17 <!-- claim: bd21_mm_rho2650 --> mm.** His own Table 7 lists group B materials of 0.52 <!-- claim: t7_B_size_lo_mm --> to 1.04 <!-- claim: t7_B_size_hi_mm --> mm, and for these only the second criterion gives the printed group; he recommends it. The two agree where the density difference between particle and gas is 437 <!-- claim: x_cross_19_21_exact --> times the gas density; above that ratio the Ergun criterion gives the larger size, below it the cloud criterion does, until it ends at 219 <!-- claim: eq19_b_derived --> and gives no boundary. The page recomputes the numbers that Grace derives from the constants he states, and all 36 <!-- claim: boundary_numbers_within --> follow within their printed rounding, but 11 <!-- claim: boundary_numbers_undecided --> of them would round differently within the rounding of those constants; the boundary between groups A and B is a fit to data, so its two constants are taken as given. The boundary between groups C and A is given for ambient air only, and Grace writes that it is not known how well it performs for other gases.

The classification paper is Grace, *Can. J. Chem. Eng.* **64**(3) 353-363 (1986),
[doi:10.1002/cjce.5450640301](https://doi.org/10.1002/cjce.5450640301). It writes Geldart's
four powder groups as boundaries in the dimensionless particle size $d_p^*$ as a function of
the density ratio $\Delta\rho/\rho$. The two B/D criteria are the cloud criterion (eqs 18-19)
and the balance of the Ergun terms (eqs 20-21). A correlation page: nothing is discretised,
and pymrm contributes only `pymrm.checks.find_roots`.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/grace-1986-printed-numbers.csv` | every constant, table cell and boundary number the page uses, as printed (strings) |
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
  end of what Grace calls "of order 500 to $10^4$". It reaches 500 for $\epsilon_{mf}$ =
  0.449 <!-- claim: eps_mf_for_cross_500 --> instead of the value he assumes, or $d_b$ =
  114 <!-- claim: db_over_dp_for_cross_500 --> $d_p$ instead of 100. Over 500 to $10^4$ they differ by a factor
  1.13 <!-- claim: ratio_21_over_19_500 --> to 4.44 <!-- claim: ratio_21_over_19_1e4 -->
  in $d_p^*$. For glass in air at the test condition, B/D is
  477 <!-- claim: eq19_dp_um_T --> µm by eq 19 and 1190 <!-- claim: dpBD21_um_T --> µm by
  eq 21. Grace recommends eq 21, and his Table 7 agrees with it at the densities of its
  entries: eq 19 ends group B at 458 <!-- claim: t7_B_eq19_lo_um --> to
  476 <!-- claim: t7_B_eq19_hi_um --> µm for the group B entries (0.52 <!-- claim: t7_B_size_lo_mm --> to
  1.04 <!-- claim: t7_B_size_hi_mm --> mm) and would call all 4 <!-- claim: t7_B_beyond_eq19 --> of them
  D; eq 21, at 1169 <!-- claim: t7_B_eq21_lo_um --> to 1189 <!-- claim: t7_B_eq21_hi_um --> µm, calls
  all 4 <!-- claim: t7_B_below_eq21 --> B. State which one you use.
- Eq 17 is eq 16 over $\Delta\rho/\rho$ = 1000 to 2000 only; use eq 16 elsewhere.
- C/A (eq 15) is given for air at 298 K and atmospheric pressure; Grace writes that it is not known how
  well it performs for other gases. For B/D he found no data that show the influence of the
  gas. `eq19` returns a number below $\Delta\rho/\rho = b$ where there is no boundary: check
  $\Delta\rho/\rho > b$ first. `re_mf` and `umf_star` take $C_1$ and $C_2$, `eq19` the constants
  of `eq19_consts(K)`, and `vt` is not valid beyond the last row of Table 2.
- Eq 19 has no group D below $\Delta\rho/\rho = b$: eq 18 has no root there.
- Fig 3 is not digitised, and Geldart's measured powders are not placed on the map.

## Corrections

- 2026-12-23: the title, opening and entry described the boundaries as holding "for any gas". C/A
  (eq 15) is given for air at 298 K and atmospheric pressure, and Grace writes that it is not known how
  well it performs for other gases; A/B and B/D are written without gas properties, and for B/D he
  found no data on the influence of the gas.
- 2026-12-23: "His boundaries are dimensional, so they say nothing about another gas, temperature
  or pressure" (Geldart 1973). His lines have the properties of ambient air put in, but his A/B
  criterion contains the gas viscosity, and he expects a higher pressure or viscosity to move A/B
  to larger sizes; he had too few results to correlate the effect of pressure.
- 2026-12-23: "the page measures the gap and does not choose". Grace's Table 7 separates the
  criteria: eq 21 puts all 4 <!-- claim: t7_B_below_eq21 --> group B entries in group B, eq 19 puts all
  4 <!-- claim: t7_B_beyond_eq19 --> in group D.
- 2026-12-23: the measured gap between the two B/D criteria was listed as an addition to the paper.
  Grace plots both criteria for ambient air in his Fig 4; the page adds the value of the gap and the
  crossing, which he does not give.
- 2026-12-23: eq 17 was called a boundary "for any gas". It holds for $\Delta\rho/\rho$ = 1000 to 2000.
- 2026-12-23: "whether every boundary number he prints follows". The numbers he derives follow; the
  A/B line (eq 16) is a fit to data and its constants are taken as given.
- 2026-12-23: "so that 53 cannot be decided" named one number. Over the rounding of $C_1$ and $C_2$,
  11 <!-- claim: boundary_numbers_undecided --> of the 36 could round to a neighbouring number.
- 2026-12-23: Reuse listed `re_mf`, `umf_star` and `eq19` among the functions that "take the dictionary
  `K`". `re_mf` and `umf_star` take $C_1$ and $C_2$, and `eq19` the constants of `eq19_consts(K)`.
