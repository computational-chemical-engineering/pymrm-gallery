# C2.3: ammonia synthesis, what Dyson and Simon's printed pellet model decides

**Dyson and Simon's (1968) polynomial for the effectiveness factor in ammonia synthesis agrees with their own pellet model at 20 <!-- claim: r3_mid_pct_lo --> to 40 <!-- claim: r3_mid_pct_hi --> % of equilibrium conversion, but is often too high near equilibrium at 730 <!-- claim: r3_near_T_max --> K or below and too low at low conversion at 750 <!-- claim: r3_hot_T_min --> K or more.**
The effectiveness factor is the mean reaction rate in the pellet divided by the rate at the conditions of the gas around it.
This page solved four variants of the paper's pellet model (two readings of the gas compressibility, for which the paper gives no value, and two of its diffusivity formula) at 528 <!-- claim: r3_map_points --> points (150, 225 and 300 atm, 650 <!-- claim: r3_map_T_lo --> to 800 <!-- claim: r3_map_T_hi --> K) and compared the polynomial (Eq 39) with the band they span.
The polynomial fails (0.10 <!-- claim: r3_fail_tolerance --> or more outside the band, or below 0 or above 1) at 69 <!-- claim: r3_fail_total --> points, 65 <!-- claim: r3_fail_near_eq_total --> of them at 60 <!-- claim: r3_near_pct_min --> % of the equilibrium conversion or more and 730 K or below, where it lies above the band by 0.02 <!-- claim: r3_agree_tolerance --> or more at 84 <!-- claim: r3_near_above --> of 135 <!-- claim: r3_near_points --> points and below it by that much at 0 <!-- claim: r3_near_below -->.
At 750 K or more and 10 <!-- claim: r3_hot_pct_max --> % of the equilibrium conversion or less its shortfall from the lowest of the four solutions exceeds 25 <!-- claim: r3_below_band_pct --> % at 19 <!-- claim: r3_hot_low_below25 --> of 36 <!-- claim: r3_hot_low_points --> points.

- **Structures:** `S3` (steady 1-D spherical pellet BVP)
- **Reference:** D. C. Dyson and J. M. Simon, Ind. Eng. Chem. Fundam. 7(4), 605-610 (1968), doi 10.1021/i160028a013,
  read in full from the page images. The origin of the rate form, Temkin and Pyzhev (named in the abstract, not in the reference list; 1940 is the catalogue's citation), was not consulted.
- **Data:** the printed constants and Table I, extracted from the page images (no figure is digitised by this page; the trajectory of Figure 2 is read from page D3.2's digitisation)
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Domain of Eq 39

The paper gives no numerical temperature and conversion limits for Eq 39. It ties Eq 39 to 6- to 10-mm particles (pp. 605, 610), to a reference mixture with a 3 to 1 H2/N2 ratio and 12.7 % inerts (p. 609) and to "the process conditions found in modern synthesis units" (p. 605). In its discussion of the rate, Figure 2 (150 atm, inert-free) shows one plausible industrial trajectory, "so that one may observe the approximate region of the eta, T plane which is of industrial importance" (p. 607). The map is wider than that trajectory. On the trajectory itself, as digitised by page D3.2 and for the reference mixture, Eq 39 is within 0.02 <!-- claim: r3_agree_tolerance --> of the band at 22 <!-- claim: r3_traj_agree --> of 24 <!-- claim: r3_traj_points --> points and fails at 0 <!-- claim: r3_traj_fail -->. For other H2/N2 ratios the paper says that similar calculations gave other effectiveness factors, with a negligible over-all effect on the design of converters for industrial use (p. 610). The rate law is fitted to the data of Nielsen, Kjaer and Hansen (1964).

## Finding

The polynomial lies within 0.02 <!-- claim: r3_agree_tolerance --> of the band at 342 <!-- claim: r3_agree_total --> of the 528 <!-- claim: r3_map_points --> points of the map. The pellet is the paper's equivalent sphere of radius 2.85 <!-- claim: r3_pellet_radius_mm --> mm. The failure rule is an absolute difference, so it hides large relative errors where the effectiveness factor is small: at 750 K or more and 10 <!-- claim: r3_hot_pct_max --> % of the equilibrium conversion or less, only 4 <!-- claim: r3_hot_low_below25_fail --> of the 19 <!-- claim: r3_hot_low_below25 --> points whose shortfall from the lowest of the four solutions exceeds 25 <!-- claim: r3_below_band_pct --> % count as failures. Nothing here is compared with measured rates of pellets. The limits of 730 <!-- claim: r3_near_T_max --> K and 60 <!-- claim: r3_near_pct_min --> % of the near-equilibrium region were drawn from the result, not fixed in the plan.

The counts, on a map and with a rule fixed in the plan, which already held a planning run of this map, under four readings: $\delta$ of Eq 34, which the paper leaves without a value, taken as 1 or from Eqs 6 to 8, and Eq 37 as printed or with the inerts left out of its numerator:

- Eq 39 lies within 0.02 <!-- claim: r3_agree_tolerance --> of the band of the readings at 110 <!-- claim: r3_agree_P150 -->, 105 <!-- claim: r3_agree_P225 -->
  and 127 <!-- claim: r3_agree_P300 --> of the 176 points at 150, 225 and 300 atm, and fails (0.10 <!-- claim: r3_fail_tolerance --> or more from the band, or
  outside the physical range) at 23 <!-- claim: r3_fail_P150 -->, 31 <!-- claim: r3_fail_P225 --> and
  15 <!-- claim: r3_fail_P300 -->. At eta/eta_eq 0.2 to 0.4 (48 points per pressure) it agrees at 48 <!-- claim: r3_agree_P150_mid -->, 46 <!-- claim: r3_agree_P225_mid --> and 45 <!-- claim: r3_agree_P300_mid --> and fails at 0 <!-- claim: r3_fail_P150_mid -->, 0 <!-- claim: r3_fail_P225_mid --> and 0 <!-- claim: r3_fail_P300_mid --> points;
  at eta/eta_eq of 0.5 or more (96 points per pressure) it agrees at 44 <!-- claim: r3_agree_P150_high -->, 44 <!-- claim: r3_agree_P225_high --> and 67 <!-- claim: r3_agree_P300_high -->.
  The FAIL points lie near equilibrium (T up to 730 K, eta/eta_eq from 0.6) at 65 <!-- claim: r3_fail_cold_near_eq_total -->, hot at low conversion (T from 750 K, up to 0.1) at 4 <!-- claim: r3_fail_hot_low_total --> and elsewhere at 0 <!-- claim: r3_fail_elsewhere_total -->.
  At eta/eta_eq up to 10 <!-- claim: r3_hot_pct_max --> % (32 points per pressure) it agrees at 18 <!-- claim: r3_agree_P150_low -->, 15 <!-- claim: r3_agree_P225_low --> and 15 <!-- claim: r3_agree_P300_low -->. With Eq 37 as printed only, it agrees at 90 <!-- claim: r3_agree_P150_printed -->, 98 <!-- claim: r3_agree_P225_printed --> and 112 <!-- claim: r3_agree_P300_printed --> points and fails at 23 <!-- claim: r3_fail_P150_printed -->, 31 <!-- claim: r3_fail_P225_printed --> and 16 <!-- claim: r3_fail_P300_printed -->.
  Across the map, the smallest ratio of a deciding margin to its point's grid-error estimate is 25.9 <!-- claim: r3_min_margin_over_estimate --> (largest estimate 3.2e-5 <!-- claim: r3_largest_grid_estimate -->).
- At the test condition of the notebook the effectiveness factor is 0.695120 <!-- claim: r2_xi_TC -->
  by three solvers of one problem set up by one function (finite volumes, shooting and `solve_bvp`), at the upper end of the reading band from 0.658981 <!-- claim: r2_band_low --> to 0.695120 <!-- claim: r2_band_high -->.
- In the mapped temperature range, Eq 39 exceeds 1 on the equilibrium line for temperatures lower than 717.1 <!-- claim: r3_Tstar_P150 -->,
  731.0 <!-- claim: r3_Tstar_P225 --> and 704.3 <!-- claim: r3_Tstar_P300 --> K. The pellet's near-equilibrium limit is
  below 1.
- The paper's pressure trend (it says this agrees with Kubota and Shindo (1956) and is contrary to Bokhoven and van Raayen (1954), pp. 609-610) holds for A2a/A3a at 80 <!-- claim: r4_p_trend_solve --> of 80 <!-- claim: r4_p_trend_n -->
  fixed points. With the Eq 33 rate scaling and A2a/A3a, the solve gives lower effectiveness factors at the larger of
  the two tested void fractions than at the smaller at 528 <!-- claim: r4_eps_sign_negative --> of
  528 <!-- claim: r4_eps_sign_n --> map points, contrary to the paper's void-fraction trend.

## Numerical error

The finite-volume ladder at the test condition is second order and the largest grid-error estimate over the map is a
bound claim of the page; pymrm contributes the pellet solve, and the rate law, the equilibrium, Eq 39 and the
near-equilibrium limit are closed forms.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (rate law, equilibrium, Eq 39, the mapped pellet),
`closed_form.py` (second routes, root finders, check rows), `test_model.py`, `data/` (printed constants, Table I and
independent check values, each with a provenance sidecar), `meta.yaml`. The agreement file `agreement.json` is written
by the notebook.

## Corrections

- 2026-12-23: the Reuse section said to "`effectiveness_pellet` where this page's claims mark Eq 39 FAIL (`load_claims("C2.3")`)". No claim marks a point of the map, the directory name is `C2.3-dyson-simon-ammonia`, and the absolute rule counts as MARGINAL a point where Eq 39 lies far below the band (the Reuse section prints an example). The Reuse section now says to compare the two functions at one's own conditions and how to pass the conversion of a feed with ammonia.
- 2026-12-23: the Background said "a page choice, not a range the paper states". The abstract (p. 605) gives the rate expression for the pressures 150 to 300 atm; only the temperature range of the map is the page's choice.
- 2026-12-23: the finding said "most failures occur at low temperatures near equilibrium or at high temperatures and low conversion". Of the 69 <!-- claim: r3_fail_total --> failures, 65 <!-- claim: r3_fail_near_eq_total --> lie at 60 <!-- claim: r3_near_pct_min --> % or more of the equilibrium conversion and at 730 <!-- claim: r3_near_T_max --> K or below and 4 <!-- claim: r3_fail_hot_low_total --> at 750 <!-- claim: r3_hot_T_min --> K or more and low conversion.
- 2026-12-23: the page said "under four readings of the two inputs the paper does not state". Eq 37 is printed and can be computed as printed; only delta of Eq 34 has no value in the paper. With Eq 37 as printed only, Eq 39 agrees at 90 <!-- claim: r3_agree_P150_printed -->, 98 <!-- claim: r3_agree_P225_printed --> and 112 <!-- claim: r3_agree_P300_printed --> points and fails at 23 <!-- claim: r3_fail_P150_printed -->, 31 <!-- claim: r3_fail_P225_printed --> and 16 <!-- claim: r3_fail_P300_printed -->.
- 2026-12-23: the page said "The paper names the domain of Eq 39 only in two sentences". The paper ties Eq 39 to particle size, reference mixture and process conditions on pp. 605, 609 and 610; the p. 607 sentence belongs to its discussion of the rate.
- 2026-12-23: the page said "statements that this page cannot check from print". The heat of reaction follows from Eq 2, and the frequency factor of the alpha = 0.75 fit can be read from the lower line of Figure 1; the page does not check either.
- 2026-12-23: the finding said "The FAIL points lie cold and near equilibrium (T up to 700 K, eta/eta_eq from 0.5) at 59", "hot at low conversion (T from 750 K, up to 0.1) at 4" and "elsewhere at 6". The page now uses one near-equilibrium region, 730 K or below and 60 % of the equilibrium conversion or more: the FAIL points lie there at 65 <!-- claim: r3_fail_cold_near_eq_total -->, hot at low conversion at 4 <!-- claim: r3_fail_hot_low_total --> and elsewhere at 0 <!-- claim: r3_fail_elsewhere_total -->.
