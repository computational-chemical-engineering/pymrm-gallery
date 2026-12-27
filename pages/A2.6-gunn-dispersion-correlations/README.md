# A2.6: Gunn's dispersion correlations, and what the number 2 depends on

At high Reynolds number the axial Péclet number `Pe = Ud/D` of a packed bed
(interstitial velocity `U`, particle diameter `d`, axial dispersion coefficient
`D`) is often taken as 2, "the widely quoted value" (Gunn 1987, p. 366). **In Gunn's
own correlations that limit holds for spheres only: his constants give 2 for
spheres, 1.70 <!-- claim: pe_limit_solid_cylinders --> for solid cylinders and 1.17 <!-- claim: pe_limit_hollow_cylinders --> for hollow
cylinders.** His constants for cylinders are based on measurements of the dispersion of argon (p. 366),
but they are not a rule for every bed of rings: Edwards and Richardson (1968, p. 116) quote 1.94 ± 0.07, measured with air flowing
around Raschig rings at Reynolds numbers from 6 to 200. Gunn's paper does not say which
diameter he uses for a cylinder, and that must be known before a value for a
cylinder is used or compared with 2. The page derives the three limits, compares
the sphere correlation with measurements, and uses the axial and radial
coefficients together in a two-dimensional pymrm reactor.

- **Structures:** `S6` (2-D axisymmetric dispersion-reaction)
- **Reference:** Gunn, D. J. (1987), Chem. Eng. Sci. 42(2) 363-373,
  doi:10.1016/0009-2509(87)85066-2
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (the correlations, each taking the dictionary of printed constants,
  and `Bed`, the 2-D bed on the pymrm operators), tested by `test_model.py`. The
  closed forms, the collocation route and the studies stay in the notebook.
- **Runtime:** about 200 s.

## The headline

**In Gunn's correlations the limit Pe = 2 holds for spheres only.** The
high-Reynolds-number limit of his eq. (1) is `Ud/D → 2p∞/(1−p∞)` (Gunn 1993, eqs 14
and 43). Eq. (3) gives `p∞ = 0.17 + 0.33 = 0.50` for spheres, which agrees with the
limit `p = 0.5`, hence Pe = 2, that Gunn had already proposed in 1969 (as quoted on
p. 333 of the 1993 note). Eqs (4) and (5), based on cylinder measurements, give
1.7037 <!-- claim: pe_limit_solid_cylinders --> and
1.1746 <!-- claim: pe_limit_hollow_cylinders -->. The points in his Figure 2 and
those for 6 mm rings in his Figure 3 support the lower values; the 2 mm rings in Figure 3
lie far below both, possibly because of poor packing (p. 366). De Maria and White's 1.94 ± 0.07 for Raschig rings, quoted
by Edwards and Richardson, does not: it is
1.60 <!-- claim: rings_measured_over_gunn_at_Re_200 --> times what eqs (1) and (5) give
at Re = 200, the upper end of its range (argon in air, ε = `0.37`). The page does not
explain the difference.

Gunn's paper does not say which diameter he uses for cylinders. For a ring the outer diameter
and `6V/S` can differ by a factor of two, so the values for cylinders need that
definition before they are used or compared with 2.

Two printed digits fix the sphere limit only to about
4.1 % <!-- claim: pe_limit_rounding_width -->. The spread between shapes,
a factor of 1.703 <!-- claim: pe_limit_spread_spheres_over_hollow --> from spheres to
hollow cylinders, is outside rounding: with every constant pushed to the opposite
end of its rounding interval, spheres still sit above solid cylinders and solid
cylinders above hollow ones: the ratios at those worst corners are
1.083 <!-- claim: pe_limit_spheres_over_solid_worst_rounding --> and
1.335 <!-- claim: pe_limit_solid_over_hollow_worst_rounding -->.

## Agreement

| Check | Result |
|---|---|
| high-Re limit, closed form vs eq. (1) at `Re = 1e8` | below 1e-7 <!-- claim: pe_limit_vs_eq1_worst_rel_dev --> on all three shapes |
| eq. (8), a worked example with every input printed | `1.65 × 0.37 / 0.6` against the printed `1.02`: -0.245 % <!-- claim: wall_velocity_ratio_rel_dev --> |
| seven numbers the paper states in words | 5 <!-- claim: stated_numbers_within_half_unit --> of the seven within half a unit of their last printed digit; worst deviation 11.43 % <!-- claim: stated_numbers_worst_rel_dev --> |
| eq. (1) [1987] vs eq. (42) [1993] | below 1e-9 <!-- claim: eq1_vs_eq42_identity -->, an identity of two readings |
| eq. (1)+(3) vs the markers `A2.5` digitised | 20.30 % <!-- claim: eq1_vs_fig9_mean_abs_dev --> mean absolute deviation, bias 15.77 % <!-- claim: eq1_vs_fig9_bias -->, 4.75 <!-- claim: eq1_vs_fig9_bias_over_se --> standard errors from zero |
| E&R's own eq. (18) on the same rows, recomputed | 11.75 % <!-- claim: eq18_vs_fig9_mean_abs_dev_recomputed -->, equal to `A2.5`'s committed claim |
| null: `p` a free constant | 22.96 % <!-- claim: null_free_constant_p_mean_abs_dev --> at `p` = 0.0793 <!-- claim: null_free_constant_p_value --> |
| `p(Re)` against that null, ε = `0.37`, the measured voidage | 0.89 <!-- claim: p_cost_vs_free_constant_over_se --> standard errors of the paired difference: not resolved |
| the same, each model at its preferred porosity (outside the voidages measured for these beds) | 2.59 <!-- claim: p_cost_at_preferred_eps_over_se --> standard errors |
| the porosity, ε = `0.34` vs `0.40` | 26.62 % <!-- claim: eq1_vs_fig9_mad_eps_034 --> vs 17.55 % <!-- claim: eq1_vs_fig9_mad_eps_040 --> |
| 2-D bed vs Gunn's eq. (17), flat inlet | 7.454e-7 <!-- claim: eq17_flat_sup_error --> at `n_z = 800`, second order |
| 2-D bed vs a Bessel-mode closed form derived here | 2.896e-5 <!-- claim: bessel_mode_sup_error --> at `(800, 80)`, second order on each axis |
| wall channel, reaction in the fluid: `1.65` read as interstitial | 5.461 % <!-- claim: wall_channel_cost_without_radial --> more unconverted with no radial mixing, 1.142 % <!-- claim: wall_channel_cost_with_radial --> with eq. (9)'s |
| zero-gradient outlet instead of eq. (18) | 1.035 % <!-- claim: zerograd_outlet_error_long_bed --> at `L/d = 200`, the same at `L/d = 5` |
| the same two, recomputed by `solve_bvp` collocation | outlet 1.0353 % <!-- claim: outlet_error_collocation -->, finite-volume gap -3.5e-6 <!-- claim: outlet_error_fv_vs_collocation --> relative; wall channel gap 1.5e-6 <!-- claim: wall_cost_fv_vs_collocation --> |

Deviations are `(model − reference)/reference` everywhere on the page.

## Are these markers inside Gunn's fit set? Probably not

- Gunn 1987 p. 365: `p` was estimated from experiments "in which the effect of
  molecular diffusion was very small".
- Gunn 1993 p. 335 says what that meant, `ReSc ≫ 1`, i.e. **liquid-phase**
  measurements, with gas-phase results used "to compare".
- The markers are gas phase at `Sc = 0.77`: `ReSc` runs
  0.0066 <!-- claim: resc_min --> to 37.8 <!-- claim: resc_max -->, median
  1.40 <!-- claim: resc_median -->, with 26 <!-- claim: n_resc_below_1 --> below
  one and 47 <!-- claim: n_resc_below_10 --> below ten. They fail that criterion.
- The 1987 paper attributes eqs (4) and (5) to England & Gunn (1970) and eq. (3) to
  nothing, and says of *these* points that they "are well supported by eq. (1)",
  the language of comparison.

So the comparison is **probably out of sample, though not provably held out**, and
it is not called a validation. What the markers resolve, measured:

- **`p(Re)` against a free constant `p`.** At ε = `0.37` `p(Re)` is
  2.65 % <!-- claim: p_cost_vs_free_constant --> (percentage points) better, which is
  0.89 <!-- claim: p_cost_vs_free_constant_over_se --> standard errors of the
  paired difference: the markers do not distinguish the two. Given each the
  porosity it prefers, the difference is 4.62 % <!-- claim: p_cost_at_preferred_eps -->
  (percentage points), 2.59 <!-- claim: p_cost_at_preferred_eps_over_se --> standard errors.
  The measured voidage of these beds decides for the first comparison: not resolved.
- **The porosity does not explain the bias.** Edwards and Richardson's Table 1 gives
  the voidage of the five bead sizes behind the markers:
  0.361 <!-- claim: er_voidage_min --> to 0.383 <!-- claim: er_voidage_max -->, mean
  0.3716 <!-- claim: er_voidage_mean -->. Over that range eq. (1) lies
  on average 18.1 % <!-- claim: eq1_vs_fig9_bias_voidage_min --> to
  12.6 % <!-- claim: eq1_vs_fig9_bias_voidage_max --> above the markers.
  The standard errors on this page count the markers as independent; neighbouring markers
  deviate together, so these standard errors are too small. The curve in
  Gunn's 1993 Figure 1 agrees with ε = `0.40`, which gives
  8.6 % <!-- claim: eq1_vs_fig9_bias_eps_040 -->.
- **The porosity moves the deviation more than either**, over ε = `0.34` to `0.40`, and
  the residual has an interior minimum at ε = 0.4429 <!-- claim: eq1_vs_fig9_best_eps -->
  (16.38 % <!-- claim: eq1_vs_fig9_mad_at_best_eps -->), outside the measured voidages.

## What the page adds

**A number on Gunn's wall argument.** Eqs (7) and (8) conclude the interstitial
velocity in the wall region is close to the bulk ("we find that U_w/U_b is 1.02"), "suggesting that there may
be no significant differences". The 1.02 rests on a wall porosity of "say 0.6", chosen
between 0.37 and 1.0; Gunn draws his conclusion for the dispersion coefficient and does
not discuss conversion. A 2-D bed computes it for a reaction in the fluid, with the same
rate constant per volume of fluid at every radius: reading Price's
superficial `1.65` as interstitial raises unconverted reactant by
5.461 % <!-- claim: wall_channel_cost_without_radial --> with no radial mixing and
1.142 % <!-- claim: wall_channel_cost_with_radial --> with eq. (9)'s coefficient
(160 radial cells, 0.088 % <!-- claim: wall_cost_grid_error --> above its
Richardson estimate), so radial dispersion erodes
79.1 % <!-- claim: radial_erosion_fraction --> of the channel; Gunn's corrected
ratio moves it by 0.0009 % <!-- claim: wall_cost_gunn_ratio_with_radial --> for a
reaction in the fluid. This does not hold for a reaction on the particles: at Gunn's
porosities the wall region has 2.55 <!-- claim: wall_solid_per_fluid_ratio --> times less
solid per volume of fluid than the bulk, so it converts less. That case is not computed.

**A closed form for the 2-D problem.** Feeding the bed a zero-flux radial
eigenmode makes eq. (17) exact again with `k → k + D_R(β₁/R)²`. It is the only
check on the page that reads the radial operator: the flat-inlet check against
eq. (17) leaves `nu=0` at its baseline value, while the 2-D one moves by a factor
2646 <!-- claim: bessel_break_nu0_factor -->.

**The difference between the two outlet conditions.** Eq. (18) is exact when the same
reacting bed continues beyond `L`. When the bed ends at `L` and nothing reacts behind it,
`dc/dx = 0` is exact: a bed followed by an unreactive section has that outlet
concentration to below 1e-8 <!-- claim: zero_gradient_vs_bed_that_ends -->, and eq. (18)
is -1.025 % <!-- claim: eq18_vs_bed_that_ends --> from it. The zero gradient gives a
higher *outlet* concentration than eq. (18), by a factor of about `1 + λD/U`
independent of the length: 1.035 % <!-- claim: zerograd_outlet_error_short_bed --> at L/d = 5 and the same, to within
1e-5 <!-- claim: zerograd_outlet_error_length_spread --> relative, at L/d = 200. The length matters for the *interior*: 4 diameters from the inlet the same
difference is 0.150 % <!-- claim: zerograd_error_at_probe_5d_bed --> in a 5-diameter
bed, 9.65e-8 <!-- claim: zerograd_error_interior_10d_bed --> in a 10-diameter bed
and round-off beyond. Over a 400-fold sweep in `kL/U` the outlet difference is
0.912 <!-- claim: zerograd_error_over_lambda_D_U_min --> to
0.9997 <!-- claim: zerograd_error_over_lambda_D_U_max --> times `λD/U`.

**A second, independent computation of two of those numbers** by
`scipy.integrate.solve_bvp`, which also shows what reading the outlet at the last
cell centre instead of the face costs: -11.42 % <!-- claim: outlet_error_centre_vs_collocation_h8 -->
at `h = d/8`.

**The solver.** The bed is linear apart from the van Leer limiter; it is solved by
`ConvFluxTVD` with `newton`, and checked against van Leer deferred correction on
the same discrete equations (gap below 1e-12 <!-- claim: newton_vs_deferred_gap -->).
Outlet values are read with `compute_boundary_values` under the outlet's own bc.

## Honest limits

- **Gunn prints no porosity for his figures**; 0.37 is his value for the bulk of a bed
  of spheres (journal page 368) and agrees with the voidages Edwards and Richardson
  measured for the beds behind the markers. It is the largest lever on every
  comparison with the markers.
- **The bias of eq. (1) against the markers is not explained.**
- **The wall-channel numbers hold for a reaction in the fluid**, not for one on the
  particles.
- **No liquid-phase data.** The Schmidt-group dependence, which Gunn's Figure 1
  exists to show, is untested. Jacques & Vermeulen (1957) or Miller & King (1966)
  would supply it, but Gunn found `p(Re)` from liquid-phase measurements he does not
  list, so they may be in his fit set.
- **The borrowed dataset carries `A2.5`'s open questions.** Three glyphs remain
  fused; including the nearly resolvable one moves the headline to
  20.65 % <!-- claim: eq1_vs_fig9_mad_fused_included -->; the ink-centroid
  systematic moves it to 19.27 % <!-- claim: eq1_vs_fig9_mad_shift_plus5px --> or
  21.59 % <!-- claim: eq1_vs_fig9_mad_shift_minus5px -->. No new digitisation was
  done.
- **The two closed-form solver checks cannot see a coefficient that is wrong
  everywhere**: an error of a tenth in `D_R` made consistently in operator and closed form
  moves the 2-D check by 6.3 % <!-- claim: bessel_consistent_DR_move -->; the same
  error in the operator alone by a factor 445 <!-- claim: bessel_break_DR_operator_only_factor -->.
- **One stated range does not come out**: the upper end of "0.2 < Re < 300" is not
  a crossing. The liquid/gas ratio has 1 <!-- claim: liquid_gas_crossings -->
  crossing and is still 1.084 <!-- claim: liquid_gas_ratio_at_Re_300 --> at
  Re = 300.
- **Three printing inconsistencies in the source are recorded, not repaired**: the
  Figure 5 caption names "eq. (4)" where eqs (9) and (10) are required; the
  tortuosity for spheres is `1.4` in eq. (3) and `1.2` in eq. (10); and eq. (2) prints
  `16α₁⁴(1−ε)` where eq. (1) prints `16α₁⁴(1−ε)²`, which Gunn 1993's eq. (42)
  confirms.
- **The reactor operating point is chosen, not printed.** Its Danckwerts inlet is
  written with the area-mean velocity; the local `u(r)` changes the wall-channel
  answer by 1.05 % <!-- claim: local_inlet_effect --> of itself.

## Corrections

- 2026-11-09: said the outlet metric read at the last cell centre "The metric came out 13 % low". Against the collocation reference it was -11.42 % <!-- claim: outlet_error_centre_vs_collocation_h8 --> at `h = d/8` and -2.97 % <!-- claim: outlet_error_centre_vs_collocation_h32 --> at `h = d/32`.
- 2026-11-09: said "Deleting `p(Re)` costs 2.7 percentage points against the strongest null", a difference of 0.89 <!-- claim: p_cost_vs_free_constant_over_se --> standard errors of the paired difference: at the assumed porosity the markers do not distinguish `p(Re)` from a free constant.
- 2026-11-09: said the seven stated numbers reproduce "each inside the precision of the phrase it tests". Counted in half-units of the last printed digit, 5 <!-- claim: stated_numbers_within_half_unit --> are; `p(1000)` deviates by -1.6 % <!-- claim: p_at_Re_1000_rel_dev --> from its plateau, and the liquid/gas maximum is 10.89 <!-- claim: liquid_gas_max_ratio --> against "a factor of 10".

- 2026-12-23: said "Pe → 2 is a property of spheres, not of packed beds" and advised never to use Pe = 2 for a bed of rings. It is a property of Gunn's constants; Edwards and Richardson (1968, p. 116) quote 1.94 ± 0.07 for Raschig rings.
- 2026-12-23: advised eq. (18) for the outlet concentration "whatever the bed length" and called the zero gradient the wrong outlet condition. For a bed that ends at `L` with nothing reacting behind it the zero gradient is exact and eq. (18) is -1.025 % <!-- claim: eq18_vs_bed_that_ends --> from it at the page's operating point; eq. (18) is exact for a bed that continues.
- 2026-12-23: said that at Gunn's corrected velocity ratio "the wall region is not worth putting in a model at all". That holds for a reaction in the fluid only; for a reaction on the particles the wall region has 2.55 <!-- claim: wall_solid_per_fluid_ratio --> times less solid per volume of fluid.
- 2026-12-23: said that the markers are compared "at a porosity nobody printed" and that a porosity error cannot be separated from a model error. Edwards and Richardson print the voidages of these beds, 0.361 <!-- claim: er_voidage_min --> to 0.383 <!-- claim: er_voidage_max -->, and the bias of eq. (1) remains over that range.
- 2026-12-23: said that Gunn's Figure 2 plots cylinder measurements over Re = 1 to 400. The measured points end at Re of about 140 (solid) and 200 (hollow); only the drawn lines go further.
- 2026-12-27: `models.yaml` said "the overlap question settled from printed text rather than assumed". It is not settled: the markers are probably not among the data from which Gunn found `p(Re)`, but the papers do not say so.
- 2026-12-27: called `A3.4` "wall effects in packed beds". That page is about particle-fluid mass transfer in a packed bed.
- 2026-12-27: said of `p(Re)` "There is exactly one thing to fit". The tortuosity is empirical as well (Gunn 1993, p. 335), and the radial correlation has an empirical function of its own.
- 2026-12-27: advised eq. (18) for a bed that continues without saying that it is exact for a first-order reaction at steady state only, and the zero gradient without saying that the outlet concentration must be uniform over the cross-section.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed. The two Gunn datasets are committed CSVs; the measured points and
Edwards and Richardson's printed tables are loaded from `pages/A2.5-edwards-richardson-dispersion/data/` through
`load_data(..., page=...)`.
