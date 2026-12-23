# H1.1: Sieverts-law hydrogen permeation through Pd membranes

The permeation closure of Itoh (1987), *A membrane reactor using palladium*,
AIChE Journal **33**(9) 1576–1578,
[doi:10.1002/aic.690330921](https://doi.org/10.1002/aic.690330921): his Eq. 1
and the constants beneath it.

**A palladium wall passes hydrogen in proportion to the difference of the square
roots of the hydrogen pressures, as long as the surface steps are fast and no gas
film limits. Against a clean permeate such a wall strips a plug-flow feed
completely in a finite length, which a flux linear in the pressure never does.
At the feed and purge of the run he reports in the text, Itoh's tube has
18 <!-- claim: Pi_over_Pi_crit_itoh --> times the capacity that a
clean-permeate separator with his hydrogen duty would need. In that run his
reactor, purged with argon, has less margin: in the model of page `H1.4` its
conversion starts to fall when the permeance is divided by about
7 <!-- claim: reactor_alpha_divisor_drop_0p001 -->, and is
0.68 <!-- claim: reactor_conversion_alpha_over_spare --> instead of
0.998 <!-- claim: reactor_conversion_printed_alpha --> when it is divided by
18 <!-- claim: Pi_over_Pi_crit_itoh -->, and at the two larger feeds of his
Figure 4 almost none is left.
The page derives the permeance he prints,
4.47e-5 <!-- claim: alpha_H_printed --> mol/s, from his diffusivity, solubility and
wall; it compares nothing with a permeation measurement, because he prints none.**

This is the *closure*, not the reactor. The reactor built on it is
[`H1.4`](../H1.4-itoh-membrane-dehydrogenation/), from the same paper.

## What the source actually says

- Itoh names the law and uses it: hydrogen permeation "was assumed to obey the
  **half-power pressure law** (Bohmholdt and Wicke, 1967), i.e., it is
  proportional to the difference between **the roots** of the hydrogen partial
  pressures". Eq. 1 is
  `Q_H = alpha_H (sqrt(p_H/P_o) - sqrt(p'_H/P_o))`,
  `alpha_H = 2 pi l_o / ln(r_o/r_i) * D * C_o`.
- **The exponent is attributed to Bohmholdt & Wicke, not to Sieverts.**
  Sieverts & Danz (1936) is cited for exactly one number:
  `C_0 = 1280 <!-- claim: C_0 --> mol/m3`, the solubility of hydrogen in
  palladium at 473 K in equilibrium with 1.013e5 Pa, the amplitude of
  `c = C_0 sqrt(p/P_0)`. Itoh does not state whether it counts H or H2. Eq. 1 is a
  rate of H2, so it must count mol H2 per m3, and Holleck's solubility at 473 K, as
  printed by Ward and Dao (1999), agrees: `C_0` is
  -5.2 <!-- claim: C_0_vs_holleck_H2_basis_pct --> % from its H2 value, while its H
  value is 2.11 <!-- claim: holleck_H_basis_over_C_0 --> times `C_0`. With a
  solubility in mol H/m3, or in H/Pd converted to it, halve the flux.
- **No permeation measurement is printed.** No flux, no measured permeance, no
  pressure sweep. `alpha_H = 4.47e-5 <!-- claim: alpha_H_printed --> mol/s` is
  *computed* by Itoh from `D` and `C_0`, and it is the only external number this
  page can be checked against.
- **No temperature dependence is printed.** `D` and `C_0` are quoted at 473 K
  only, so the page says nothing about the activation energy of the permeance.
- **No misprint was found anywhere in the permeation law.** The two printing
  problems in this paper (Eq. 5's sign and the `K_P` expression) are elsewhere
  and are resolved on `H1.4`. The scan is a 300 dpi bilevel CCITT image, so a
  600 dpi render is a 2× upsample; every character was read on the native
  bitmap, where the three marginal superscripts (−10, −3, −5) all read cleanly.

## Validation route

Ranked as the builder brief requires; no figure was digitised and none was
needed.

1. **The one stated number**: `alpha_H`, *derived* by a pymrm radial
   finite-volume solve of the wall with Sieverts equilibrium at both faces (not
   by evaluating Eq. 1's formula) from Itoh's own printed `D`, `C_0` and `l_0`.
   Deviation -0.032 <!-- claim: alpha_H_dev_vs_printed_pct --> %, against a value
   printed to three digits. **Read its resolving power with it, and read what it
   is not.** It tests the transcription of `D`, `C_0`, `l_0` and the 200 µm
   wall, the structure of Eq. 1 and the radial assembly *given the geometry*. It
   does **not** test the geometry: the radii were selected by requiring this
   same identity to close, so the check chose them and cannot catch them being
   wrong. What it does do is discriminate the two candidate readings of the
   printed "17.0 mm" (-2.4 <!-- claim: alpha_H_od_reading_dev_pct --> % for the OD
   reading). It is also nearly blind to `nu`
   (1.16 <!-- claim: wall_nu0_break_thin_pct --> % against the baseline solve on
   a wall 2.4 <!-- claim: wall_over_radius_pct --> % of the tube radius) and to
   the grid (7.2e-7 <!-- claim: wall_grid_rel_err_n5 --> at `n_r = 5`). The same `nu`
   defect costs 45 <!-- claim: wall_nu0_break_thick_pct --> % on a wall with
   `r_o/r_i = 3`, which is how the page shows the assembly is right. And
   `alpha_H` constrains only `r_o/r_i`
   (= 1.023522 <!-- claim: ratio_locus_ro_over_ri -->), so the printed 200 µm
   wall is what turns a ratio into a radius.
2. **Internal identities.** The wall solve against its closed form, second order
   over seven grids; against a quadrature of the resistance integral on a wall
   with position-dependent `D`, where no closed form exists
   (2.9e-7 <!-- claim: graded_D_fv_vs_quadrature_rel -->); against two resistances
   in series on a wall of two layers with different solubility, where the solve must
   be for `sqrt(p/P_0)` with `D C_0` as the profile (below
   1e-6 <!-- claim: layered_wall_root_p_rel -->; solving for the dissolved
   concentration with `D(r)` alone is
   -53 <!-- claim: layered_wall_D_only_gap_pct --> % off). The channel solve
   against the exact inverted antiderivative `G` of the half-power law, first
   order, 2.4e-4 <!-- claim: channel_fv_vs_exact_maxabs_n3200 --> at
   `n_z = 3200`; the extinction-length invariant `L + G(w)/Pi = L_ext` to
   1.4e-4 <!-- claim: extinction_length_rel_err --> at every cell; the same
   ladder *above* `Pi_crit`, at Itoh's own `Pi = 51.4 <!-- claim: Pi_itoh -->`
   with the marched initial guess, first order with every value non-negative;
   and against an independent quadrature reference with a loaded permeate.
3. **Every one of them broken on purpose**, in a defect-injection table in which
   every claim fails at least one row. Of the five channel defects, four
   converge to a *wrong answer* and move the error by
   217 <!-- claim: channel_break_min_ratio -->× (`w` substituted for the mole
   fraction), 340 <!-- claim: channel_break_ratio_exponent -->× (exponent 1),
   1028 <!-- claim: channel_break_ratio_nu1 -->× (`nu = 1`) and
   2898 <!-- claim: channel_break_ratio_sink_sign -->× (sink sign); the
   outlet-Dirichlet variant stops Newton with a singular Jacobian.

**Nothing here is compared with a measurement**, because the source contains
none. The values are tier 2 (printed in a paper); the validation situation is
tier 6, and the page says so in its own Data section.

## The new content

Two numbers that are not in the source, and one that is:

- `Pi = alpha_H / u_H0`, the membrane's capacity divided by its duty, and
  `Pi_crit = G(1, beta) = 2.84 <!-- claim: Pi_crit -->`, below which permeation
  is the bottleneck on a clean permeate;
- `y_H ~ Pi^(-1/n)`: with a well-mixed feed side and a clean permeate, spare
  capacity under a half-power law is worth its **square** (50× capacity gives a
  2500 <!-- claim: spare_capacity_50x_square -->× lower driving mole fraction);
  in plug flow the length needed falls only as `1/Pi`;
- Itoh's own tube at `Pi = 51.4` against `Pi_crit = 2.84`: run as a separator on
  a clean permeate it has 18 <!-- claim: Pi_over_Pi_crit_itoh -->× the capacity
  its duty needs. In plug flow it would strip the hydrogen in
  5.5 % <!-- claim: L_ext_over_tube_itoh_clean_permeate --> of the tube, the mole
  fraction falling from 0.37 <!-- claim: separator_inlet_mole_fraction --> to 0;
  with a well-mixed feed side, using the whole tube, it would hold the mole
  fraction at 3.8e-4 <!-- claim: y_H_required_half_power_clean_permeate -->.
- Itoh's **reactor**, in the run he reports, is not that separator, and the ratio 18 <!-- claim: Pi_over_Pi_crit_itoh --> is not its margin. His permeate
  is **loaded** with an argon purge, so at the ceiling both sides carry the same
  hydrogen mole fraction,
  `y = 7.2e-3 <!-- claim: y_H_both_sides_itoh_loaded_permeate -->`,
  19 <!-- claim: y_both_over_y_required -->× the value held by the well-mixed
  separator; the driving difference tends to zero, and with `y' > 0` there is no
  finite extinction length at all (check 5b). In `H1.4`'s model the conversion is
  lower by 0.001 when the permeance is divided by
  6.6 <!-- claim: reactor_alpha_divisor_drop_0p001 -->, by 0.01 when it is divided
  by 7.5 <!-- claim: reactor_alpha_divisor_drop_0p01 -->, and is
  0.68 <!-- claim: reactor_conversion_alpha_over_spare --> instead of
  0.998 <!-- claim: reactor_conversion_printed_alpha --> when it is divided by
  18 <!-- claim: Pi_over_Pi_crit_itoh -->.
  At the printed permeance that model is on its co-current fast-permeation
  ceiling, where the conversion is a function of `K_p` and the purge split alone,
  so the permeance has no observable left to move. That *explains*, rather than
  restates, `H1.4`'s verified finding. At the two larger feeds of his Figure 4
  (same purge) the same model has almost no margin, 1.25 <!-- claim: reactor_margin_fig4_feed_0p80 -->×
  and 1.01 <!-- claim: reactor_margin_fig4_feed_1p64 -->×, so there the conversion
  does depend on the permeance.

The exponent is then given its consequences: a permeator with `n < 1` empties in
a **finite** length while `n = 1` never does (the logarithm diverges), and a
finite step on a nearly empty surface in series with the wall produces an apparent
exponent that runs from ½ to 1 and is not even constant at fixed resistance ratio.
That is one mechanism only: on a nearly full surface, as in desorption control at
low temperature, the exponent falls below ½, and a gas film raises it (both in
Ward and Dao 1999, page [`H1.2`](../H1.2-ward-dao-palladium-limiting-step/);
[`H1.3`](../H1.3-pd-membrane-concentration-polarisation/) and
[`H1.6`](../H1.6-gallucci-membrane-film-limitation/) treat the film itself), so a measured exponent does
not by itself identify the surface. That section is a derivation from the
mechanism with one dimensionless group, compared with no data, and Itoh's membrane
cannot be placed on its axis because no surface kinetics are printed.

## Files

- `index.py`: the edited source of the page (jupytext percent format), paired
  with `index.ipynb`, the executed page
- `model.py`: the wall solve, the `Permeator` channel, the exact channel
  solutions and the surface-step series model; `test_model.py` checks it
- `data/itoh-1987-permeation.csv` + `.meta.yaml`: everything Itoh prints about
  permeation, with the attribution recorded per value
- `agreement.json`: the page's claims (format 2), written by its last cell

## Honesty notes

The reconstruction that the page depends on: `r_i = 8.5 mm`, `r_o = 8.7 mm`.
The running text says "200 µm thick, 17.0 mm OD"; only the *ID* reading
reproduces the printed `alpha_H`. **That comparison is circular as evidence
about the tube**: it picks between two readings of one sentence, and the radii
it selects are its own output, so the page says so and adds an independent
witness. **Figure 1 dimensions the same tube** and prints the values `0.2`,
`17ϕ`, `28ϕ` and `140` `[mm]`. Re-read on the native 300 dpi bitmap of journal
page 1577, the `17ϕ` arrowheads terminate on the **inner** faces of the two
membrane lines, while the wall is dimensioned separately as `0.2` (its tips
straddle the band from outside); the page notebook lists the pixel rows. Read
that way Figure 1 gives the **bore** as 17 mm independently of `alpha_H`, and in
contradiction to the text's "OD". The printed values are facts; the arrowhead
reading is an interpretation and is labelled as one, and a non-blocking
follow-up on `queue_cases/H1.1.yaml` asks the maintainer to confirm it. The
page's `alpha_H` argument stands either way, stated as a discrimination rather
than a validation.

Caravella et al. (2010), named in the catalog entry for the empirical pressure
exponent, is **not on disk and is not used**. Nothing on this page is a claim
about measured exponents in real palladium; a page that tests the exponent
against permeation data needs such a source and is recorded as a follow-up on
`queue_cases/H1.1.yaml`.

The channel model has a trap in the **choice of unknown**, and the page names it
as one rather than as a property of the law. Above `Pi_crit` the extinction
point falls inside the domain, and iterated in `w` from the flat state
`pymrm.newton` stops without converging. The discrete problem is fine: the cell
residual is continuous and strictly increasing, negative at `w = 0` and positive
at `w_{i-1}`, so a unique non-negative root exists at every cell and every `Pi`;
past the front it decays quadratically per cell, underflows to exactly 0 within
9 <!-- claim: tail_cells_to_zero --> cells of falling below 1e-3, and `w = 0`
satisfies the equation thereafter. What fails is the iteration in `w` with
the default `NumJac`: the sink's slope grows like `w^(-1/2)`, and in the tail `w` falls far below
`NumJac`'s absolute step `eps_jac`, so the difference quotient does not follow
that slope. With `eps_jac = 1e-10` the same `newton` call in `w` converges
(`w_form_small_eps_converges`). The page solves for `s = sqrt(w)`, in which the
sink is linear near zero: `newton` with the default `NumJac` then converges from
the flat state at every swept `Pi`, and an independent cell-by-cell march of the
same equations (`Permeator.march_guess`) agrees below
1e-9 <!-- claim: s_form_vs_march_maxabs -->. The solve in `w` with the default
`NumJac` stays on the page, stalling at the
16 <!-- claim: sweep_points_w_form_stalls --> sweep points above `Pi_crit` and
only there, because the difference between "no solution" and "an unknown in
which Newton cannot reach the solution" is what a later reader needs.

## Corrections

- 2026-10-30: stated that the flat-start Newton stall above `Pi_crit` comes with
  the line search parking on a slightly negative `w` where a `max(w, 0)` clip is
  non-smooth. The page measures no such clip effect. Solved for `s = sqrt(w)`, the
  same `newton` converges from the flat state
  (`s_form_flat_converges_everywhere`).
- 2026-11-03: stated that in `w` "every tail cell's Newton step overshoots past
  the bound `w = 0`, and `newton`'s bound rule holds the step length at 0.5, so
  the error only halves per iteration". The stall comes from `NumJac`'s absolute
  step `eps_jac = 1e-6`, far above the tail values of `w`: with
  `eps_jac = 1e-10` the same call in `w` converges at every ratio tried and at
  12800 cells (`w_form_small_eps_converges`), and `continuation` in `w` reaches
  every value (`continuation_w_small_eps_reaches_60`).
- 2026-10-30: the Reuse section said continuation in the capacity ratio works
  too. In `w`, `pymrm.continuation` stops just above `Pi_crit`
  (`continuation_last_pi_over_crit`) and names a fold the branch does not have;
  in `s` it reaches every value (`continuation_s_reaches_60`).
- 2026-10-30: labelled the channel breaks `w` substituted for the mole fraction
  (217×) and `nu = 1` (1028×) "not converged". Both converge, to wrong answers,
  and the numbers stand (`channel_break_ratio_mole_fraction`,
  `channel_break_ratio_nu1`).
- 2026-10-30: said that `H1.4` records the same flat-start trap; `H1.4` solves
  from its inlet state with `pymrm.newton` and no marched guess, so the
  cross-reference is removed.
- 2026-12-22: stated "permeation is 18× from being the limiting resistance". That ratio
  holds for the same tube run as a separator on a clean permeate; the margin of
  Itoh's purged reactor in the run he reports is about 7 <!-- claim: reactor_alpha_divisor_drop_0p001 -->×
  in `H1.4`'s model.
- 2026-12-22: stated that with slow surface steps the exponent goes to 1 and that
  "Anything between the two says the resistances are comparable". That holds for a
  nearly empty surface; on a nearly full surface the exponent falls below ½, and a
  gas film also raises it.
- 2026-12-22: stated that the membrane "would strip it in 5.5 % of the tube at a
  driving mole fraction of 3.8e-4". These are two operations: plug flow needs that
  length, with the mole fraction falling from
  0.37 <!-- claim: separator_inlet_mole_fraction --> to 0; a well-mixed feed side
  holds that mole fraction with the whole tube.
- 2026-12-22: called a wall solve with a position-dependent `D` "the route to
  composite membranes, Pd-Ag gradients, loading-dependent $D$, or a supported film".
  It is right only where the solubility is uniform; with a varying solubility the
  solve must be for `sqrt(p/P_0)` with `D C_0`, a loading-dependent `D` needs an
  iteration, and a porous support needs a resistance written in `p` and not in `sqrt(p)`.
- 2026-12-22: advised "Solve for $s = \sqrt{w}$ instead" for any sink with an
  exponent below 1. That makes the sink linear near zero only for the exponent ½;
  for another exponent `n` it is `s = w^n`.
