# F3.1: Hatta number and the gas-liquid reaction regimes

When a gas dissolves into a liquid that reacts with it, the reaction multiplies the
absorption rate by the enhancement factor E, for the same concentrations of dissolved
gas at the surface and in the bulk of the liquid. E depends on the Hatta number
Ha (reaction against diffusion in the liquid film) and on E_i, the value
of E for an infinitely fast reaction. **For a stagnant film with an irreversible
reaction, first order in each reactant, and no dissolved gas left in the bulk liquid,
the formula of Van Krevelen and Hoftijzer is within
2.1 <!-- claim: vkh_max_error_pct --> % of the numerical solution at
E_i = 5, 20 and 100, while DeCoursey's formula is up to
8.7 <!-- claim: decoursey_max_error_pct --> % away from it.**
DeCoursey derived his formula for another picture of the liquid, the surface-renewal
model, and nearly all of his largest error here is the difference between the two
models. With E_i varied continuously the Van Krevelen-Hoftijzer error is at most
2.80 <!-- claim: vkh_any_ei_worst_error_pct --> %, in line with the maximum below 3 %
that DeCoursey (1974) quotes from de Santiago and Farina.

- **Structure:** `S3` (1D steady BVP), data tier 6 (nothing measured)
- **References:** Hatta (1932); Van Krevelen & Hoftijzer (1948)
  doi:10.1002/recl.19480670708; DeCoursey (1974) doi:10.1016/0009-2509(74)85003-7.
  Hatta (1932) and Van Krevelen & Hoftijzer (1948) were not consulted; the relation is read
  from DeCoursey (Eq. 22) and Froment, De Wilde & Bischoff (2011, Eq. 6.3.5-1), the
  definition of Ha from Levenspiel (1999, p. 534)

## Results

The stagnant-film equations are solved with pymrm on a uniform 400-cell film.
Pseudo-first-order matches the exact `Ha/tanh(Ha)` to
6.3e-3 <!-- claim: first_order_max_rel_error --> (largest relative error over
the sweep), concentrated at high Ha: at the top of the sweep the reaction layer
spans 2 <!-- claim: reaction_layer_cells_at_ha_max --> cells. A grid study at Ha = 5 gives an observed order between 2.9 and 3.1 <!-- claim: convergence_order --> on 100 to 800 cells, a pre-asymptotic range: at Ha = 2 the order is at least 1.9 <!-- claim: convergence_order_ha2 --> and at most 2.1 <!-- claim: convergence_order_ha2 -->, the second order of the scheme. The two-component solve reduces to the first-order
limit to 5.4e-6 <!-- claim: excess_reduces_to_first_order --> when the
co-reactant is in large excess, and approaches the instantaneous ceiling
E -> E_i at large Ha.

Accuracy of the standard approximations against the film solution, at
E_i = 5, 20 and 100:

| approximation | largest error on the sweep | worst point, refined | transition |
|---|---|---|---|
| Van Krevelen-Hoftijzer | 2.1 <!-- claim: vkh_max_error_pct --> % | -2.08 <!-- claim: vkh_worst_error_pct --> % at Ha = 8.23 <!-- claim: vkh_worst_ha -->, E_i = 5 | fast to instantaneous |
| DeCoursey | 8.7 <!-- claim: decoursey_max_error_pct --> % | 8.73 <!-- claim: decoursey_worst_error_pct --> % at Ha = 1.43 <!-- claim: decoursey_worst_ha -->, E_i = 100 | slow to fast |

For Van Krevelen-Hoftijzer the largest error in the table is at the smallest E_i
tried; with E_i varied continuously (`F3.2`) it is
2.80 <!-- claim: vkh_any_ei_worst_error_pct --> % at
E_i = 2.52 <!-- claim: vkh_any_ei_worst_e_i -->. DeCoursey's worst Ha stays between
1.30 <!-- claim: decoursey_worst_ha_lowest --> and
1.43 <!-- claim: decoursey_worst_ha --> for the three E_i.

The worst points are refined from a scan of the whole Ha window, and refining
the film fourfold moves neither by more than its claim bound.

**Why DeCoursey is worst where it is.** DeCoursey's relation was derived for
Danckwerts' surface-renewal model. With the co-reactant in excess it becomes
Danckwerts' `sqrt(1 + Ha^2)`, which differs from the film's `Ha/tanh(Ha)` by up
to 8.81 <!-- claim: decoursey_pfo_limit_max_error_pct --> %. Its worst
second-order error is 0.991 <!-- claim: decoursey_worst_share_of_pfo_limit -->
of that: nearly all of it is the model difference, not a second-order effect.

**Reconciliation with `F3.2`.** `F3.2` loads this page's sampled VKH maximum
and root-finds the same three E_i on its own graded, extrapolated reference;
this page loads that value and agrees with it within the bound of
`vkh_worst_vs_f32_rootfound_rel`.

## Data

**Provenance tier 6, not experimental.** The sources are analytical: Hatta's
regimes are limits of the film equations, the first-order enhancement is exact, and VKH and DeCoursey are
published approximations. Validation is against exact solutions and limiting
cases.

## Corrections

- 2027-01-02. The advice on a gas-side resistance, in the table of the Reuse section, gave
  the instantaneous factor as `1 + q/a_0` and did not say that `q` must then be scaled with the
  dissolved-gas concentration in equilibrium with the bulk gas. With the `q` that the
  page defines, `E` comes out too high: by 5 to 26 % in four cases worked out for
  this correction (not on the page).
- 2027-01-02. The opening said that the reaction multiplies the absorption rate by E. That
  holds for the same concentrations at the surface and in the bulk. With a gas-side
  resistance the surface concentration falls, and the rate rises by less than E.
- 2026-11-19. The page said "DeCoursey is worst in the transition between the
  fast and instantaneous regimes". It is worst at
  Ha = 1.43 <!-- claim: decoursey_worst_ha -->,
  the transition from the slow to the fast regime, and the error there is
  0.991 <!-- claim: decoursey_worst_share_of_pfo_limit --> of the difference
  that remains with the co-reactant in excess, the film against the
  surface-renewal model.
- 2026-11-19. The page said "where the reaction layer is thinner than a cell".
  At the top of the pseudo-first-order sweep the layer spans
  2 <!-- claim: reaction_layer_cells_at_ha_max --> cells.
- 2026-11-19. The page said "reproducing it to $10^{-4}$". The largest relative error over the sweep is 6.3e-3 <!-- claim: first_order_max_rel_error -->.
- 2026-12-23. The page defined Ha as the reaction rate over the diffusion rate in the
  film. That ratio is Ha squared (Levenspiel 1999, p. 534).
- 2026-12-23. The page said that for Ha << 1 performance scales with liquid holdup, "so a
  bubble column beats a packed tower", that the ranking reverses at large Ha, and that one
  number settles which absorber to build. At small Ha the holdup controls only if the bulk
  is nearly saturated, that is if Ha^2 times the holdup over (area per volume times film
  thickness) is small as well; with a depleted bulk, the case of this page, the
  interfacial area controls. Ha alone does not rank the equipment.
- 2026-12-23. The page presented the error bar on Van Krevelen-Hoftijzer as its own
  addition. DeCoursey (1974, p. 1867) already quotes a maximum error below 3 % from de
  Santiago and Farina, and Froment et al. (2011, p. 340) print "within 10 percent".
- 2026-12-23. The profile at Ha = 50, E_i = 20 was titled "instantaneous: reaction plane".
  The reactants still overlap there and E is well below E_i; the figure now shows Ha = 300.
- 2026-12-23. The reuse advice for a non-depleted bulk and for a gas-side resistance gave
  a flux, not E: it has to be divided by 1 - a_b and by the interface value a_0.
- 2026-12-23. The reuse advice called this film the closure inside `F2.1` and `F3.5`. `F2.1`
  has no reaction and `F3.5` is not a column; neither uses it.
