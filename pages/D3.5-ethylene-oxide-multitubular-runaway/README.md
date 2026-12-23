# D3.5 Ethylene oxide multitubular: is the kinetic window parametrically sensitive?

Borman, P. C. and Westerterp, K. R. (1995), *Ind. Eng. Chem. Res.* 34, 49-58,
doi:10.1021/ie00040a002. Criterion: Morbidelli, M. and Varma, A. (1988), *Chem. Eng. Sci.*
43, 91-102.

**Do not use the preferred ethylene oxide rate law of Borman and Westerterp (1995, model III) as
printed for a cooled tube: it gives no runaway in any case tested, but with its combustion
constant multiplied by 113 <!-- claim: F_fig6 -->, as their Figure 6 needs (page `C2.11`), it
does.** In a borrowed 25 mm tube (3 % ethene in air, 0.5 MPa) the hot spot is then most sensitive
at 508 <!-- claim: Tc_crit_C210_03_F6 --> K coolant, where it reaches 750
<!-- claim: Tstar_crit_C210_03_F6 --> K, far above the measured 454 to 527 K: extrapolated
kinetics. Models I and II, fitted with almost the same accuracy, give 524
<!-- claim: Tc_crit_C210_03_modelI --> and 510 <!-- claim: Tc_crit_C210_03_modelII --> K as
printed. At 40 % catalyst activity, 508 becomes 534 <!-- claim: Tc_crit_C210_03_a04 --> K.

Most sensitive is meant in the sense of Morbidelli and Varma: a small change of the coolant
temperature moves the hot spot most. The paper prints no tube and no packed-bed measurement; it cites Borman's thesis on the
wall-cooled packed bed (Twente, 1992), which was not read for this page. The tube diameter, wall
coefficient and heat capacity are those of `C2.10`, as named page choices. The window tested is
the paper's own: air with ethene up to the lower explosion limit (3 %), coolant between 454 and
527 K, the temperatures of the kinetic experiments, at the standard pressure of Table 4, 0.5 MPa.
Each critical cooling perturbs the cooling, each critical coolant temperature the coolant (and
inlet) temperature.

- with the model III constants of Table 6 as printed (combustion factor 1) no sensitive point is
  found in the window: the largest normalised sensitivity of the hot spot to the cooling is 0.0634
  <!-- claim: max_abs_Sh_M_F1 --> at 500 K and the explosion limit, and 0.0770
  <!-- claim: max_abs_Sh_window_F1 --> at the worst corner of the window; the F = 1 maximum at 500
  K and the explosion limit has a hot spot of 558.9 <!-- claim: Tstar_at_Sh_max_M_F1 --> K, past
  the highest kinetic temperature, 527 K: extrapolated kinetics;
- models I and II of the same table, as printed and without a factor, make the `C2.10` tube
  critical at 3 % ethene for coolant temperatures of 524.4 <!-- claim: Tc_crit_C210_03_modelI -->
  and 510.3 <!-- claim: Tc_crit_C210_03_modelII --> K; at 500 K and 3 % the critical cooling is
  7.75 <!-- claim: hcrit_MV_M_modelI --> and 13.40 <!-- claim: hcrit_MV_M_modelII --> W/(kg K);
- with the factor `F_fig6` that reproduces the authors' Figure 6 (`C2.11`) the boundary runs
  through the window, for a cooling h/a below 38.8 <!-- claim: hcrit_527_03_F6 --> W/(kg K) (the critical value at 527 K and 3 % ethene; lower for a leaner feed): at
  the explosion limit and 500 K the critical cooling is 14.449 <!-- claim: hcrit_MV_M_F6 --> W/(kg
  K), 0.4326 <!-- claim: hcrit_over_hSem_M_F6 --> of the Semenov tangency, with a sensitivity peak
  of about -418 <!-- claim: smin_MV_M_F6 --> (three grids, two Richardson steps); at 1.8 % ethene
  the peak is only 3.4 <!-- claim: speak_527_018_F6 --> (527 K) to 8.0
  <!-- claim: speak_454_018_F6 --> (454 K) in size, and the hot spot rises steeply but does not
  jump; over the corners of the window the ratio to the tangency runs from 0.327
  <!-- claim: map_ratio_min --> to 0.493 <!-- claim: map_ratio_max -->; the `C2.10` tube at
  activity 1, that of the paper's first series, is critical for coolant temperatures near 507.86
  <!-- claim: Tc_crit_C210_03_F6 --> K at the explosion limit and 526.1
  <!-- claim: Tc_crit_C210_018_F6 --> K at the standard ethene fraction of Table 4, inside the top
  kelvin of the measured range; at activity 0.4, that of the paper's last series (p. 55), it is
  critical at 534.0 <!-- claim: Tc_crit_C210_03_a04 --> K at the explosion limit, above the
  window;
- all 7 <!-- claim: Tstar_crit_above_top --> critical hot spots computed with this factor at
  activity 1 lie above the highest kinetic temperature (733.8 <!-- claim: Tstar_crit_M_F6 --> K at
  the explosion limit and 500 K), and the hot spot reaches that temperature only at 1.2675
  <!-- claim: h527_over_hcrit_M_F6 --> times the critical cooling: the boundary is located by
  extrapolated kinetics;
- at 500 K and the explosion limit the critical point is the same when the ethene fraction is
  perturbed instead of the cooling (0.0300 <!-- claim: ycrit_MV_at_hcrit_M_F6 -->), tested at this
  point only; normalising by the rise instead of the hot-spot temperature moves the `C2.10` tube's
  critical coolant temperature at the standard ethene fraction by -0.25
  <!-- claim: Tc_crit_rise_shift_018_K --> K; with `C2.11`'s Table 4 row 1 factor the critical
  cooling is 7.796 <!-- claim: hcrit_MV_M_Frow1 -->, proportional to the factor (logarithmic slope
  1.031 <!-- claim: dlnh_dlnF_M -->); the h scan covers U, d_t, voidage and activity, but not c_p;
- `C2.11` fits the factor at 476 K, where the Figure 6 curves agree to 0.148
  <!-- claim: F_fig6_curve_spread_pct --> percent (0.153 <!-- claim: hcrit_move_F_spread_pct -->
  percent in the critical cooling); at 500 K the three runs of Table 4 need 62.0
  <!-- claim: F_run1 -->, 100.7 <!-- claim: F_run2 --> and 113.1 <!-- claim: F_run3 -->, and
  nothing tests it above 500 K. The runs are three fresh samples, not the batch of the rate law,
  and each has its own two rates, in units of model III as printed: epoxidation at 0.21
  <!-- claim: act_epox_run1 -->, 0.61 <!-- claim: act_epox_run2 --> and 0.56
  <!-- claim: act_epox_run3 -->, combustion at 13 <!-- claim: rate_comb_run1 -->, 61
  <!-- claim: rate_comb_run2 --> and 64 <!-- claim: rate_comb_run3 -->. With the two rates of each
  run the `C2.10` tube is critical at 579 <!-- claim: Tc_crit_C210_03_run1 -->, 525
  <!-- claim: Tc_crit_C210_03_run2 --> and 524 <!-- claim: Tc_crit_C210_03_run3 --> K at 3 %
  ethene, and at 611 <!-- claim: Tc_crit_C210_018_run1 -->, 546
  <!-- claim: Tc_crit_C210_018_run2 --> and 544 <!-- claim: Tc_crit_C210_018_run3 --> K at 1.8 %,
  against the top of the window at 527 K;
- the hot spot costs selectivity: at half conversion 0.0149 <!-- claim: sel_cost_hotspot_B --> in
  the base tube (1.8 % ethene) and 0.0663 <!-- claim: sel_cost_hotspot_nc --> near the boundary (3
  % ethene), with a hot spot 51.3 <!-- claim: dTstar_nc --> K above 500 K, past the highest
  kinetic temperature, 527 K: extrapolated kinetics; the change of composition along the base tube
  costs 0.0311 <!-- claim: sel_cost_products_B -->, of which 0.0104
  <!-- claim: sel_cost_noproducts_B --> remains when the products do not adsorb.

This is a consequence of `C2.11`'s finding on the printed combustion constant, not evidence for
it. Nothing here is compared with reactor or plant data.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: model III rates and heat release, the rates of models I and II, the inlet,
  `CooledTube` (the steady FV tube with pymrm, its sensitivity and the criterion), and the
  critical-point march.
- `test_model.py`: fast checks: one check value, the element balances, the frozen-limit root, one
  stored claim.
- `data/`: the printed reactor numbers and statements of the paper and the check values of a
  second route, each with a `.meta.yaml` provenance sidecar. Table 6, Table 3 and the factors are
  loaded from `C2.11`; U, d_t and c_p from `C2.10`.

## Corrections

- 2026-12-23: the page said that the window holds no sensitive point with Table 6 as printed.
  That holds for model III only. Models I and II of the same table, as printed, make the `C2.10`
  tube critical inside the window at 3 % ethene.
- 2026-12-23: the page said that its result supports `C2.11`'s finding on the combustion
  constant from the reactor side. It does not: it is a consequence of that finding. The paper
  does not say that its tube was sensitive, and it chose the feed for safety and because of the
  mass flows.
- 2026-12-23: the spread of the combustion factor was given as 0.148 percent. That is the spread
  between three curves of one figure at 476 K; the runs at 500 K need 62.0 <!-- claim: F_run1 -->,
  100.7 <!-- claim: F_run2 --> and 113.1 <!-- claim: F_run3 -->, and with their own two rates the
  `C2.10` tube is critical at 3 % ethene at 579 <!-- claim: Tc_crit_C210_03_run1 -->, 525
  <!-- claim: Tc_crit_C210_03_run2 --> and 524 <!-- claim: Tc_crit_C210_03_run3 --> K.
- 2026-12-23: "No packed-bed data exist for comparison" is withdrawn. The paper prints none; it
  cites Borman's thesis on the packed bed, which was not read for this page.
- 2026-12-23: the selectivity loss of 0.0311 <!-- claim: sel_cost_products_B --> was attributed
  to the products. It is the change of composition: 0.0104 <!-- claim: sel_cost_noproducts_B -->
  remains without any adsorption of products.
- 2026-12-23: the page said that the runaway boundary lies inside the window without giving the
  conditions: at 0.5 MPa, for a cooling h/a below 38.8 <!-- claim: hcrit_527_03_F6 --> W/(kg K) (the critical value at 527 K and 3 % ethene; lower for a leaner feed).
  At activity 0.4 the `C2.10` tube is critical above the window.
- 2026-12-23: the largest sensitivity over the whole window without the factor was compared with
  the peak of about -418 with it, without naming its point. That is the peak at 500 K and 3 %
  ethene; at 1.8 % it is 3.4 <!-- claim: speak_527_018_F6 --> to 8.0
  <!-- claim: speak_454_018_F6 --> in size.
- 2026-12-23: "No number comes from a figure of this paper" is withdrawn: the combustion factor
  comes from its Figure 6.
- 2026-12-23: the page said that models II and III print identical adsorption constants for the
  epoxidation and that the authors used these. Only K_E, K_C, K_EO and K_W at 476 K are equal,
  and what the authors used is not known.
- 2026-12-23: the Reuse advice that the march takes any pointwise source is withdrawn. Another
  rate law for the same two reactions works; another reaction pair needs changes in `model.py`.
- 2026-12-23: the Reuse advice that `h = 4U/(d_t rho_b)` is the only tube input is withdrawn.
  The length, the pressure and the heat capacity are inputs too.
