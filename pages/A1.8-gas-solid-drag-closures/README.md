# A1.8: Two ways to close gas-solid drag

At a voidage of `0.44`, Syamlal-O'Brien's drag law and Ergun's equation read as a drag
law differ by 19 <!-- claim: limit_gap_viscous_pct_eps044 --> % for slow flow and 4 <!-- claim: limit_gap_inertial_pct_eps044 --> % for fast flow, but in between
Syamlal-O'Brien gives as little as 0.58 <!-- claim: worst_ratio_SO_over_Ergun_at_eps044 --> of Ergun's drag, at a particle
Reynolds number of 4.1 <!-- claim: dip_Re_m_eps044 -->. This factor stays between 1.7 <!-- claim: factor_over_constant_sets_min --> and
2.1 <!-- claim: factor_over_constant_sets_max --> for six sets of Ergun constants, whereas the small gaps in the two limits
change with the constants and with the voidage. Three drag laws from particle-resolved
simulations of static random arrays ([`A1.10`](../A1.10-particle-resolved-dns-drag/))
side with Ergun there: 1.1 <!-- claim: dns_over_ergun_min --> to 1.3 <!-- claim: dns_over_ergun_max --> times Ergun's drag, and
1.9 <!-- claim: dns_over_syamlal_obrien_min --> to 2.2 <!-- claim: dns_over_syamlal_obrien_max --> times Syamlal-O'Brien's. Against
Richardson and Zaki's settling table, the hindered velocity in Syamlal-O'Brien's law is
on average -17 <!-- claim: check3_velocity_bias_pct_eps070 --> % off at a voidage of `0.70` and -5 <!-- claim: check3_velocity_bias_pct_eps095 --> % at `0.95`.
On eight sieve cuts of plastic spheres measured by Geldart, at the voidage that follows from
his columns, Ergun, Syamlal-O'Brien and Richardson-Zaki predict minimum-fluidisation velocities
that are on average 42 <!-- claim: check4_ergun_bias_pct -->, 101 <!-- claim: check4_syamlal_obrien_bias_pct --> and 111 <!-- claim: check4_richardson_zaki_bias_pct --> % too high.

- **Structures:** `S3`, algebraic closures. **No pymrm operator appears** except
  `pymrm.checks.find_roots`, which locates every crossing, threshold and extremum
  on its physical range, and the page says so where a reader would look for a
  solver, as `A1.1` and `A1.6` do.
- **Runtime:** about 50 s
- **Data tier:** 2, two tables printed in papers, neither closure fitted to
  either.

## Source

**Syamlal, M., Rogers, W. and O'Brien, T. J.**, *MFIX Documentation Theory
Guide*, Technical Note DOE/METC-94/1004 (DE94000087), Morgantown Energy
Technology Center, U.S. Department of Energy (December 1993),
[doi:10.2172/10145548](https://doi.org/10.2172/10145548), freely downloadable
from OSTI. Section 2.2.1, journal pages 10-11, read on 400 dpi renders, which is
the embedded bilevel page images' own native resolution.

**Do not use this file's text layer for any digit.** It renders `0.06 Re` as
`0.O6Re` with a capital letter O, ε_g^`2.65` as `_g-2'6s`, "Ergun (1952)" as
`Ergun (f952)`, and the equation numbers (12) and (16) as `(121` and `(1''`.

**The origin of eq. (11) is an unpublished report.** The report's own reference
list gives Syamlal and O'Brien (1987), *"A Generalized Drag Correlation for
Multiparticle Systems," Unpublished report*, so this DOE report is not a
convenient source for the terminal-velocity-to-drag conversion, it is the citable
**published** one. The catalogue's citation for the case, "Syamlal & O'Brien
(1989)", is a *different* item in the same list: "Computer Simulation of Bubbles
in a Fluidized Bed", AIChE Symposium Series No. 270, **85**, 22-31, a
bubble-simulation paper. Both were read off a 400 dpi render of report page 44.

**Origins cited but not consulted.** Garside & Al-Dibouni (1977) for eqs.
(12)-(14) and Dalla Valle (1948) for eq. (16); both are printed in full with
attribution in the 1993 report, which is the reprint route of `AGENTS.md`.

**Also read directly:** Richardson, J. F. and Zaki, W. N., *Sedimentation and
fluidisation: Part I*, Trans. Instn Chem. Engrs **32** (1954) 35-53, from the
verbatim Golden Jubilee reprint, Trans IChemE **75** (Dec 1997) S82-S100,
[doi:10.1016/S0263-8762(97)80006-8](https://doi.org/10.1016/S0263-8762(97)80006-8),
on 300 dpi renders. Its Table VI is shipped here. That paper is the subject of
[`A1.5`](../A1.5-richardson-zaki/); only one of its tables is used here.

**Beetstra, R., van der Hoef, M. A. and Kuipers, J. A. M.**, AIChE J. **53** (2007) 489-501,
[doi:10.1002/aic.11065](https://doi.org/10.1002/aic.11065), pages 492 and 493, for the
Wen-Yu drag law and the hybrid rule attributed to Gidaspow, both reprinted there.

**Ergun, S.**, Chem. Eng. Prog. **48** (1952) 89-94: Figures 6 and 8 for the range of his runs.

## Scope: read this before anything else

The catalogue asks for **Gidaspow / Syamlal-O'Brien / Wen-Yu**. The MFIX report
carries **Syamlal-O'Brien complete and neither of the other two**: the strings "Wen and
Yu" and "Wen & Yu" do not occur in it, and it prints no Gidaspow drag closure and no
blend rule (Gidaspow 1986 is cited once in §2.2.1, for the observation that a packed-bed
correlation must be supplemented at low solids fraction; the name occurs elsewhere, and
the report adopts a Ding & Gidaspow (1990) expression as its eq. (88)).

The Wen-Yu law and the hybrid attributed to Gidaspow are read from the reprint in
Beetstra et al. (2007) and evaluated in Results 5. The originals (Gidaspow's 1994
monograph, and Wen & Yu in the Chem. Eng. Progr. Symposium Series, which is not the
A.I.Ch.E. Journal communication `A1.6` is built from) were not consulted. The main
comparison is the pair the report's own paragraph on journal page 10 points at: **Ergun
(1952)**, via `A1.1`, and **Richardson & Zaki (1954)**.

## Contents

| file | what it is |
| --- | --- |
| `index.py`, `index.ipynb` | the page (edit `index.py`, then `jupytext --sync`); the paired notebook is executed and rendered |
| `data/mfix-1993-syamlal-obrien-constants.csv` | the **eleven** printed constants of eqs. (11)-(16), each tagged with its equation number |
| `data/richardson-zaki-1954-table6.csv` | Table VI: the tabulated velocity-voidage indices over the table's Reynolds range, plus the paper's own two log₁₀ columns. Each n₀ is a fitted slope, then extrapolated along a second fitted line, so "tabulated", not "measured" |
| `agreement.json` | the claims the notebook registers, written by its last cell and checked by CI |
| `meta.yaml` | page metadata |

Both CSVs have a `.meta.yaml` provenance sidecar. Further datasets are
**borrowed**: `A1.1`'s Ergun constants, its marker file and its file of Eisfeld and
Schnitzlein's constants, `A1.7`'s Geldart table, and the lowest Reynolds number of
`A1.10`'s Beetstra table. The page's *The data* section lists what those pages have already
established about the rows it uses.

## What the page checks

| route | check | result |
|---|---|---|
| 2, identity | `V_rm(eps_g = 1) = 1` at every Re | residual below 1e-9 <!-- claim: check1_Vrm_unity_identity -->: the radicand of eq. (12) is a perfect square. **Blind to all three voidage exponents, to the `0.8` and to the switch voidage** (1^x = 1): 0 <!-- claim: check1_voidage_constants_seen --> of those five are seen, and 4 <!-- claim: check1_readings_seen --> of ten injected mis-readings |
| 2, identity | the force balance returns `v_slip = V_rm v_t` | residual below 1e-9 <!-- claim: check2_force_balance_identity --> over four decades of size. Catches 5 <!-- claim: check2_structural_readings_seen --> of five structural mis-readings of eq. (11), with residuals from 0.28 <!-- claim: check2_smallest_structural_residual --> to 23.1 <!-- claim: check2_largest_structural_residual -->; **blind to every constant of eqs. (12) and (16)**: 0 <!-- claim: check2_constant_readings_seen --> of four seen |
| 3, measurement | vs Richardson & Zaki's Table VI, no fitting | **as a velocity**: -8.9 <!-- claim: check3_velocity_bias_pct_eps045 --> % on average at eps_g = `0.45` (0.69 <!-- claim: check3_velocity_ratio_min_eps045 --> to 1.11 <!-- claim: check3_velocity_ratio_max_eps045 --> of theirs, row by row), -16.7 <!-- claim: check3_velocity_bias_pct_eps070 --> % at `0.70`, -4.7 <!-- claim: check3_velocity_bias_pct_eps095 --> % at `0.95`; the mean shortfall is largest at 0.67 <!-- claim: check3_velocity_bias_lowest_eps -->. **As an index**: +3.2 <!-- claim: check3_index_bias_pct_eps045 --> % (standard error 1.2 <!-- claim: check3_index_bias_se_pct_eps045 --> %) at `0.45`, +5.4 <!-- claim: check3_index_bias_pct_eps050 --> % (1.1 <!-- claim: check3_index_bias_se_pct_eps050 --> %) at `0.50`, +29.2 <!-- claim: check3_index_bias_pct_eps095 --> % (2.9 <!-- claim: check3_index_bias_se_pct_eps095 --> %) at `0.95`; near eps_g = 1 a large difference in index is a small difference in velocity. In the viscous limit the index is the exponent of A plus one against their tabulated asymptote: +10.5 <!-- claim: check3_viscous_index_vs_RZ_pct --> % |
| 3, measurement | vs Geldart's measured minimum-fluidisation velocities of the eight Diakon cuts | **all three overpredict at the derived voidage**: Ergun **+42.1 <!-- claim: check4_ergun_bias_pct --> %**, Syamlal-O'Brien **+101.2 <!-- claim: check4_syamlal_obrien_bias_pct --> %**, Richardson-Zaki **+111.1 <!-- claim: check4_richardson_zaki_bias_pct --> %**, each on 8 <!-- claim: check4_rows_overpredicted_ergun --> of eight rows. No closure is validated; Ergun has the smallest absolute bias at every voidage from 0.39 <!-- claim: check4_ergun_least_bias_from_eps --> to `0.60`, the end of the range scanned; Syamlal-O'Brien and Richardson-Zaki are separated by more than two standard errors at only 1 <!-- claim: check4_so_rz_order_resolved_voidages --> of five voidages read, so no order of those two is claimed |
| 2, identity | Table VI against its own two log₁₀ columns | residuals below 2e-3 <!-- claim: check5_tableVI_logRe_residual --> and below 2e-3 <!-- claim: check5_tableVI_logn0_residual -->; a single-digit slip in either moves it to 1.00 <!-- claim: check5_slip_residual_n0 --> |
| 2, cross-page | `A1.6`'s and `A1.1`'s published numbers, recomputed by independent code | Ergun at eps_MB **+58.43 <!-- claim: check4_ergun_bias_pct_at_epsMB --> %**; at the settled eps₀ **+42.06 <!-- claim: check4_ergun_bias_pct --> %**; at a textbook voidage **+4.82 <!-- claim: check4_ergun_bias_pct_at_eps042 --> %**; Wen & Yu eq. (1) **-25.21 <!-- claim: check4_wen_yu_bias_pct --> %**, all to a relative gap below 1e-6 <!-- claim: reconcile_A16_wen_yu_gap -->; `A1.1`'s refit reproduced to a relative gap below 1e-9 <!-- claim: refit_vs_A11_k1_gap --> |
| 2, two routes | the explicit form of V_rm in the terminal Reynolds number against the root of eq. (12) | relative gap below 1e-10 <!-- claim: explicit_Vrm_vs_root_gap --> |
| 4, digitised | none | **nothing on this page is digitised.** The one digitised dataset it loads is `A1.1`'s, used only to bound Ergun's own constants |

**The Check-3 break table is swept over voidage.** Eq. (14) is branched, so the
evaluation voidage decides which of its constants are live: at `0.50` the dilute
branch is never reached and its exponent and the switch voidage move nothing in
any of the four checks, while the index bias of +29.2 <!-- claim: check3_index_bias_pct_eps095 --> % at `0.95`, is
computed **on** that branch. Swept over six voidages, 7 <!-- claim: check3_readings_invisible_at_eps050 --> of fifteen injected
mis-readings that the `0.50` column cannot see become visible: -15.3 <!-- claim: check3_break_dilute_exponent_2p65_to_1p65_pts_at_eps095 --> points at `0.95` for a
dilute exponent one lower, -41.1 <!-- claim: check3_break_dilute_branch_deleted_pts_at_eps095 --> for deleting the dilute branch, +17.5 <!-- claim: check3_break_switch_0p85_to_0p55_pts_at_eps060 --> at `0.60` and
+44.5 <!-- claim: check3_break_switch_0p85_to_0p95_pts_at_eps095 --> at `0.95` for moving the switch across them. The two constants of eq. (16) are
seen nowhere (2 <!-- claim: check3_readings_never_seen --> readings): the single-sphere drag curve cancels out of an index that
compares two hindered velocities to the same terminal velocity, which Check 4 does
exercise.

## Headline results

| | |
| --- | --- |
| the two closures at eps_g = `0.44`, viscous limit | **1.192 <!-- claim: ratio_viscous_limit_eps044 -->**: they agree to 19 <!-- claim: limit_gap_viscous_pct_eps044 --> % |
| the same, inertial limit | **0.957 <!-- claim: ratio_inertial_limit_eps044 -->**: 4 <!-- claim: limit_gap_inertial_pct_eps044 --> % |
| the same, worst point in between | **0.579 <!-- claim: worst_ratio_SO_over_Ergun_at_eps044 --> at Re_m = 4.11 <!-- claim: dip_Re_m_eps044 -->**, the root of the analytic derivative, i.e. a factor **1.73 <!-- claim: disagreement_factor_eps044 -->**: on Ergun's own abscissa, Re/(1-ε) with Re on the superficial velocity, that is **3.23 <!-- claim: dip_abscissa_ergun_eps044 -->**, inside the range he measured: his Figures 6 and 8 show his own runs down to about `1`, while the 244 <!-- claim: ergun_markers_rows --> markers recovered from his Figure 7 (72 <!-- claim: ergun_markers_own_runs --> of his own runs, 172 <!-- claim: ergun_markers_other_laboratories --> of Burke and Plummer and of Morcom) start at 7.45 <!-- claim: ergun_markers_abscissa_min --> |
| the same at eps_g = `0.40` | the limits differ by 36 <!-- claim: limit_gap_viscous_pct_eps040 --> % and 11 <!-- claim: limit_gap_inertial_pct_eps040 --> %, and the lowest ratio is 0.52 <!-- claim: worst_ratio_SO_over_Ergun_at_eps040 --> |
| over six sets of Ergun constants, at `0.44` | the factor in between runs from 1.70 <!-- claim: factor_over_constant_sets_min --> to 2.06 <!-- claim: factor_over_constant_sets_max -->; the viscous gap from -0.7 <!-- claim: signed_gap_viscous_over_constant_sets_min_pct --> to +22.0 <!-- claim: signed_gap_viscous_over_constant_sets_max_pct --> % and the inertial gap from -11.2 <!-- claim: signed_gap_inertial_over_constant_sets_min_pct --> to +26.7 <!-- claim: signed_gap_inertial_over_constant_sets_max_pct --> % |
| drag from three simulation laws for static random arrays, at the same point | 1.12 <!-- claim: dns_over_ergun_min --> to 1.28 <!-- claim: dns_over_ergun_max --> times Ergun's, 1.93 <!-- claim: dns_over_syamlal_obrien_min --> to 2.21 <!-- claim: dns_over_syamlal_obrien_max --> times Syamlal-O'Brien's; Syamlal-O'Brien's normalised drag falls to 0.50 <!-- claim: so_drag_minimum_over_stokes_eps044 --> of its own Stokes value at Re_m = 3.3 <!-- claim: so_drag_minimum_Re_m_eps044 --> |
| the hybrid attributed to Gidaspow, at its switch (eps_g = `0.8`) | Ergun's drag is 1.14 <!-- claim: hybrid_jump_ratio_Re0 --> times Wen-Yu's at low Reynolds number and 1.71 <!-- claim: hybrid_jump_ratio_Re100 --> times at Re = `100` |
| where the interior minimum stops being the lowest point of the ratio | above eps_g = 0.53 <!-- claim: dip_stops_being_lowest_eps -->, where the inertial limit becomes lower; the ratio has an interior minimum at 4 <!-- claim: dip_voidages_with_interior_minimum --> of the six voidages tabulated and it is the lowest point at 3 <!-- claim: dip_voidages_where_minimum_is_lowest --> of them |
| Ergun drag / isolated-sphere drag as eps_s → 0 | **7.9 <!-- claim: ergun_isolated_Re1_pct --> %** at Reynolds number one, **0.10 <!-- claim: ergun_isolated_Re0p01_pct --> %** at a hundredth of it, **5.79 <!-- claim: ergun_isolated_Re1e6_ratio -->×** at Re = 10⁶, overshooting above Re = 29 <!-- claim: ergun_isolated_crossover_Re --> |
| the eps_g = `0.85` branch switch in eq. (14) | **+0.049 <!-- claim: B_branch_jump_pct_at_switch --> %** in B; at most **0.049 <!-- claim: Vrm_branch_jump_max_pct --> %** in V_rm, 0.61 <!-- claim: B_jump_in_half_units_of_dilute_exponent --> half-units of the last printed digit of the dilute exponent. **It is not a discontinuity** |
| Dalla Valle's viscous limit | C_D·Re → `23.04` against Stokes' 24, **-4.00 <!-- claim: dalla_valle_vs_stokes_pct --> %** |
| the closures cross in the viscous limit at | eps_g = 0.507 <!-- claim: cross_viscous_lower_eps --> and 0.827 <!-- claim: cross_viscous_upper_eps -->, in the inertial limit at 0.428 <!-- claim: cross_inertial_eps -->; the viscous-limit ratio has its minimum 0.822 <!-- claim: viscous_ratio_minimum --> at 0.682 <!-- claim: viscous_ratio_minimum_eps --> |
| hindered velocity vs Richardson & Zaki, eps_g = `0.45` → `0.95` | -8.9 <!-- claim: check3_velocity_bias_pct_eps045 --> % → -4.7 <!-- claim: check3_velocity_bias_pct_eps095 --> %, largest shortfall at 0.67 <!-- claim: check3_velocity_bias_lowest_eps -->; as an index +3.2 <!-- claim: check3_index_bias_pct_eps045 --> % → +29.2 <!-- claim: check3_index_bias_pct_eps095 --> %, on a 15 <!-- claim: check3_row_spread_pts_eps045 -->-point row-to-row spread at `0.45`. Row by row the implied index exceeds every tabulated one from eps_g = 0.53 <!-- claim: check3_all_rows_above_from_eps --> |
| Geldart's eight cuts, at the derived eps₀ (0.441 <!-- claim: eps0_diakon_min --> to 0.498 <!-- claim: eps0_diakon_max -->) | Ergun **+42.1 <!-- claim: check4_ergun_bias_pct --> %** (standard error 5.3 <!-- claim: check4_ergun_bias_se_pct --> %), Syamlal-O'Brien **+101.2 <!-- claim: check4_syamlal_obrien_bias_pct --> %** (17.7 <!-- claim: check4_syamlal_obrien_bias_se_pct --> %), Richardson-Zaki **+111.1 <!-- claim: check4_richardson_zaki_bias_pct --> %** (10.1 <!-- claim: check4_richardson_zaki_bias_se_pct --> %) |
| the same, at a textbook voidage (`A1.6`'s choice) | Ergun **+4.8 <!-- claim: check4_ergun_bias_pct_at_eps042 --> %** |
| the two coarsest cuts, where Geldart's reported voidage is the one at minimum fluidisation | Ergun +47 <!-- claim: check4_ergun_dev_pct_second_coarsest --> % and +61 <!-- claim: check4_ergun_dev_pct_coarsest --> % |
| if Geldart's printed sizes are volume-equivalent diameters, sphericity `0.9` | Ergun +15 <!-- claim: check4_ergun_bias_pct_projected_phi090 --> %; the other two do not move |
| voidage each closure would need to be unbiased on those rows | Ergun **0.4147 <!-- claim: check4_eps_erasing_ergun_bias -->**, Richardson-Zaki 0.3708 <!-- claim: check4_eps_erasing_richardson_zaki_bias -->, Syamlal-O'Brien 0.3538 <!-- claim: check4_eps_erasing_syamlal_obrien_bias -->: all 3 <!-- claim: check4_closures_needing_voidage_below_table --> below the lowest settled voidage of the rows, Ergun by the least |
| Syamlal-O'Brien / Ergun on those rows | **0.97 <!-- claim: ratio_SO_over_Ergun_min_diakon --> to 1.68 <!-- claim: ratio_SO_over_Ergun_max_diakon -->**, with its largest value of 1.6812 <!-- claim: ratio_SO_over_Ergun_max_diakon --> at 263 <!-- claim: ratio_SO_over_Ergun_max_row_d_sv_um --> µm and 1.6717 <!-- claim: ratio_SO_over_Ergun_last_cut_diakon --> at 318 <!-- claim: ratio_SO_over_Ergun_last_row_d_sv_um --> µm: **not** monotone |
| Syamlal-O'Brien / Richardson-Zaki on those rows | **0.74 <!-- claim: ratio_SO_over_RZ_min_diakon --> to 1.12 <!-- claim: ratio_SO_over_RZ_max_diakon -->**: an *algebraic identity*, not a measured result, since v_t cancels out of it to a relative gap below 1e-12 <!-- claim: check4_vt_cancels_out_of_SO_over_RZ --> |
| Wen & Yu's empirical u_mf correlation, same rows | **-25.2 <!-- claim: check4_wen_yu_bias_pct --> %**, and it is the one comparison with no voidage in it at all |

## What is not here

- **No test of the Wen-Yu law or the hybrid against measurement.** They are read from a
  reprint and evaluated only.
- **Nothing on moving particles.** The simulation laws are for static random arrays.
- **The inertial half of every closure is essentially untested against
  measurement.** Every Diakon row is group A or at the A/B boundary, at a single-particle Re_t
  below 28 <!-- claim: check4_Re_t_max_diakon --> and a bed Reynolds number below 2 <!-- claim: check4_Re_mf_max_diakon -->. Table VI constrains eqs. (12)-(14)
  only, and Check 3 is exactly blind to the single-sphere drag curve.
- **No claim that Ergun is a reference standard, and no claim that any closure is
  validated.** Ergun is +58 <!-- claim: check4_ergun_bias_pct_at_epsMB --> % biased at Geldart's reported ε_MB and
  +4.8 <!-- claim: check4_ergun_bias_pct_at_eps042 --> % at a textbook voidage. What
  the page *does* support is the narrow statement that Ergun has the smallest
  absolute bias at every voidage from 0.39 <!-- claim: check4_ergun_least_bias_from_eps --> to `0.60` and needs the smallest change of voidage to
  be unbiased. The absolute bias depends strongly on the voidage, but also on the particle
  size and on Ergun's constants, and it remains on the two rows where Geldart's own voidage
  is the one at minimum fluidisation.
- **Neither Check-4 ratio is measurement-facing.** v_t cancels identically out of
  Syamlal-O'Brien / Richardson-Zaki, so 0.74 <!-- claim: ratio_SO_over_RZ_min_diakon --> to 1.12 <!-- claim: ratio_SO_over_RZ_max_diakon --> is Check 3 restated at Geldart's eight
  (ε₀, Re_t) pairs and would read the same if the experiment had never been done.
  Geldart's U₀ enters only the per-cent columns.
- **The table lookup holds Table VI's index constant outside its Reynolds range.**
  4 <!-- claim: check4_context_rows_clipped --> of the context rows fall outside it; 0 <!-- claim: check4_diakon_rows_clipped --> of the eight Diakon rows the result is taken
  on do.
- **Table VI is not a raw measurement.** Each n₀ is a fitted slope, extrapolated
  along a second fitted line to d/D = 0, from liquid-solid runs. And Garside &
  Al-Dibouni fitted their relation to overlapping literature, so the comparison
  measures the cost of one closed form standing in for another, not two
  independent witnesses.
- **The switch voidage `0.85` is the one printed constant no data comparison
  settles** when it is displaced by a little: a small displacement is worth
  0.048 <!-- claim: check3_break_switch_small_displacement_max_pts --> points at most in the Check-3 table and is bounded by the +0.049 <!-- claim: B_branch_jump_pct_at_switch --> % continuity of
  eq. (14).
- **The non-Diakon Geldart rows** carry no printed sphericity, and
  Syamlal-O'Brien has no shape factor to give them. Whole-table numbers are
  printed as context, not as a result.

## Corrections

- 2026-11-09: placed the worst point of the closure ratio from a 400-point log grid
  of Re_m: "0.579 at Re_m = 4.09", on Ergun's abscissa "Re/(1-eps) = 7.30",
  "the worst point is 2.0 % below his data" and "at eps_g = 0.50 the dip is at 9.72".
  Those were the nearest grid node. The root of the analytic derivative of the
  ratio is at Re_m = 4.11 <!-- claim: dip_Re_m_eps044 -->. (The abscissa values are corrected again
  below, 2026-12-22.)
- 2026-11-09: said the dip stops being an interior minimum "above eps_g ≈ 0.50; above that they simply diverge". The ratio is not monotone above that: it has an interior minimum at 4 <!-- claim: dip_voidages_with_interior_minimum --> of the six voidages tabulated, and that minimum is the lowest point only up to eps_g = 0.53 <!-- claim: dip_stops_being_lowest_eps -->, where the inertial limit becomes lower.
- 2026-11-09: said "Ergun is least biased at every voidage tried". Of the five voidage readings it has the smallest absolute mean bias at 4 <!-- claim: check4_ergun_least_abs_bias_voidages -->, each by at least 3.98 <!-- claim: check4_ergun_lead_min_over_se --> standard errors of the paired difference; at the voidage Wen and Yu's eq. (2) forces on a sphere Richardson-Zaki's is smaller by 12.7 <!-- claim: check4_rz_lead_pts_eps0383 --> points (standard error 16.9 <!-- claim: check4_rz_lead_se_pts_eps0383 -->), so no closure is least biased there.
- 2026-11-09: said "The ORDERING is stable". Syamlal-O'Brien and Richardson-Zaki are separated by more than two standard errors of their paired difference at only 1 <!-- claim: check4_so_rz_order_resolved_voidages --> of the five voidage readings, so no order of those two is claimed.
- 2026-11-09: said "5 of 10 injected mis-readings leave it at the threshold". Reading `0.06` and `0.12` both a decimal place out leaves the radicand a perfect square, so that residual was round-off, not a catch; the identity sees 4 <!-- claim: check1_readings_seen --> of ten.
- 2026-11-09: said the closed forms of the two limits reproduce the full expression
  evaluated at "$Re = 10^{{-9}}$ and $10^{{7}}$ to". The full expression had been evaluated at those values of the slip
  velocity in m/s, not of Re_m. At the stated Re_m the relative gap is 0.0047 <!-- claim: limit_closed_form_gap --> at worst (the page now evaluates at the
  stated Re_m).
- 2026-12-22: gave the cost of eq. (12) against Richardson and Zaki's table only as "a systematically larger index growing with voidage". That is true of the index, but the hindered velocity does not follow it: it is -8.9 <!-- claim: check3_velocity_bias_pct_eps045 --> % off on average at eps_g = `0.45`, -16.7 <!-- claim: check3_velocity_bias_pct_eps070 --> % at `0.70` and -4.7 <!-- claim: check3_velocity_bias_pct_eps095 --> % at `0.95`, with the largest mean shortfall at 0.67 <!-- claim: check3_velocity_bias_lowest_eps -->.
- 2026-12-22: said the report "never writes down what its own" V_rm is a ratio of, that it "answers it twice, inconsistently", and made the comparison with Richardson and Zaki conditional on a second reading. The report defines V_rm on page 48 as the ratio of the terminal velocity of a group of particles to that of an isolated particle, and is consistent: with eq. (11) the force balance gives the slip velocity. Read as Richardson and Zaki's superficial ratio, eq. (12) would give 1.53 <!-- claim: check3_ratio_without_eps_g_min_eps045 --> to 2.47 <!-- claim: check3_ratio_without_eps_g_max_eps045 --> times their velocity at eps_g = `0.45`.
- 2026-12-22: placed the largest disagreement on Ergun's abscissa at Re/(1-ε) = `7.33` (and at `9.49` for eps_g = `0.50`), and called it an "extrapolation of his correlation, by a whisker, at the worst point". Those values used the Reynolds number on the slip velocity; Ergun's is on the superficial velocity, which gives 3.23 <!-- claim: dip_abscissa_ergun_eps044 --> and 4.74 <!-- claim: dip_abscissa_ergun_eps050 -->. Both lie below the markers recovered from his Figure 7, which start at 7.45 <!-- claim: ergun_markers_abscissa_min -->, and inside the range he measured: his Figures 6 and 8 show his own runs down to about `1`. Of the 244 <!-- claim: ergun_markers_rows --> recovered markers 72 <!-- claim: ergun_markers_own_runs --> are his own runs.
- 2026-12-22: said of the gaps between the two closures in the limits that "These gaps are far larger than the uncertainty in Ergun's own constants". Over six sets of constants the viscous gap runs from -0.7 <!-- claim: signed_gap_viscous_over_constant_sets_min_pct --> to +22.0 <!-- claim: signed_gap_viscous_over_constant_sets_max_pct --> % and the inertial gap from -11.2 <!-- claim: signed_gap_inertial_over_constant_sets_min_pct --> to +26.7 <!-- claim: signed_gap_inertial_over_constant_sets_max_pct --> %. The factor in between does survive: 1.70 <!-- claim: factor_over_constant_sets_min --> to 2.06 <!-- claim: factor_over_constant_sets_max -->.
- 2026-12-22: said the jump of the hybrid closure attributed to Gidaspow "cannot be computed here". The hybrid and the Wen-Yu law are printed in Beetstra et al. (2007): at the switch Ergun's drag is 1.14 <!-- claim: hybrid_jump_ratio_Re0 --> times Wen-Yu's at low Reynolds number and 1.71 <!-- claim: hybrid_jump_ratio_Re100 --> times at Re = `100`.
- 2026-12-22: said of the two drag functions "so they drop into a two-fluid residual unchanged". Syamlal-O'Brien's returned nan at zero and at reversed slip, and in Ergun's the inertial term changed sign at reversed slip. Both now use the magnitude of the slip velocity and return their viscous limits at zero slip, to a relative gap below 1e-12 <!-- claim: zero_slip_vs_viscous_limit_gap -->.
- 2026-12-22: said "Sphericity does not enter any of it" and called the voidage the only free assumption. That holds if Geldart's sizes are true surface/volume diameters; if they are volume-equivalent diameters, Ergun's bias at a sphericity of `0.9` is +15 <!-- claim: check4_ergun_bias_pct_projected_phi090 --> %.
- 2026-12-22: attributed the bias to "a voidage nobody measured". On the two coarsest cuts the voidage Geldart reports is the one at minimum fluidisation, and there Ergun is +47 <!-- claim: check4_ergun_dev_pct_second_coarsest --> and +61 <!-- claim: check4_ergun_dev_pct_coarsest --> % off.

## Related

[`A1.1`](../A1.1-ergun-pressure-drop/) (the packed-bed branch and every Ergun
constant used here), [`A1.6`](../A1.6-wen-yu-minimum-fluidisation/) (the
empirical u_mf correlation, and the caveats that bound Check 4),
[`A1.7`](../A1.7-geldart-classification/) (the measured dataset and the derived
voidage), [`A1.5`](../A1.5-richardson-zaki/) (Richardson-Zaki in its own right),
[`A1.10`](../A1.10-particle-resolved-dns-drag/) (drag laws from particle-resolved simulations), `E1.2` and `E2.1`
(fluidised-bed models that consume u_mf rather than a drag law).
