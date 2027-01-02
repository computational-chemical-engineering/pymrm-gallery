# J2.1: Population balance equation, how far Hulburt and Katz's Laguerre moment closure misses, and which adequacy guide tracks the miss

Hulburt and Katz (1964) write the number balance of particles with an internal coordinate, reduce it to equations for the moments of the size distribution,
close those exactly for growth linear in size and, for diffusion-controlled growth, with the leading term of a Laguerre series, outline higher-level closures and offer two guides to the closure's adequacy.
The paper gives no numerical example. This page takes the paper's own batch case with nuclei of one size, which has an exact solution, and measures how large the closure's miss of the first
moment is with the leading and with the next term and which of the two guides tracks it.

- **Structures:** `S11` (the balance in the size coordinate, growth as an upwind flux), `S1` (the closed moment equations, a batch initial-value problem)
- **Reference:** the catalogue also cites Ramkrishna (2000), *Population Balances*, a monograph that is not on disk and was **not consulted**; nothing on the page is taken from it and the page does not call
  the 1964 paper the origin of the population balance. The page reads H. M. Hulburt and S. Katz, *Chem. Eng. Sci.* 19(8), 555-574 (1964), doi 10.1016/0009-2509(64)85047-8, in full from the page images
  (journal pages 555 to 574); no PDF and no page image is stored.
- **Data:** none. The paper prints no table, figure or numerical example, so nothing is digitised; `data/check_values.csv` holds independent check values from a second route
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**For the empty-start batch case with the paper's diffusion-controlled growth law, the first-moment misses have limits (tau to infinity) of 1 - sqrt(15)/4 = 3.18% <!-- claim: r3_e1_l2_limit_abs --> for the leading term
and 1.46% <!-- claim: r3_e1_l3_limit_abs --> for the next term, and on the grid both misses stay below them (at 17 <!-- claim: r3_e1_l2_grid_below_limit --> and 17 <!-- claim: r3_e1_l3_grid_below_limit --> of 17 <!-- claim: r3_grid_points --> grid times).
The stability of the earlier moments estimates the leading-term miss within a factor of 2 at 17 <!-- claim: r4_stab_in_band --> of 17 <!-- claim: r3_grid_points --> grid times, understating it at long times (smallest ratio 0.556 <!-- claim: r4_stab_ratio_min -->),
while the consistency check of Eq 3.14, which tests the third moment and not the first, is at least 5.2 <!-- claim: r4_chk2_ratio_min --> times the first-moment miss at 17 <!-- claim: r4_chk2_over_count --> of 17 <!-- claim: r3_grid_points --> grid times; the check is
1.02 <!-- claim: r4_chk2_over_mu3_miss_min --> to 1.29 <!-- claim: r4_chk2_over_mu3_miss_max --> times the error of the third moment that Eq 3.14 computes, not of the one that the closed equations carry (Eq 3.15). Beyond tau = 277.5 <!-- claim: r4_tau_cross --> the check one level up, which tests the fourth moment, is the larger of the two checks although its closure has the smaller first-moment miss, at 12 <!-- claim: r4_worse_beyond --> of 12 <!-- claim: r4_beyond_points --> grid times.**

- The next term gives the smaller miss at 17 <!-- claim: r3_count_l3_better --> of 17 <!-- claim: r3_grid_points --> grid times (tau = 10^(k/2), k = 0 to 16). On this grid the leading-term miss stays below its limit at 17 <!-- claim: r3_e1_l2_grid_below_limit --> of 17 <!-- claim: r3_grid_points --> points.
- The check one level up is the larger of the two consistency checks at 12 <!-- claim: r4_worse_beyond --> of 12 <!-- claim: r4_beyond_points --> grid times beyond the crossover.
- The finite volumes, time exact, have 0 <!-- claim: v2_orders_outside_window --> of 24 <!-- claim: v2_orders_total --> observed orders outside the window fixed before the run; the time ladder has
  2 <!-- claim: v3_orders_outside_window --> of 18 <!-- claim: v3_orders_total --> orders outside it (the page prints which).
- Eq A.13 of the paper is printed without a factorial (misprint M2): as printed it returns the zeroth moment of a test density with a relative error of -0.2117 <!-- claim: m2_mu0_printed_rel_gap -->; with the factorial it returns it.
- The misses and adequacy guides agree with their second routes on the grid to at most 1e-7 <!-- claim: v5_gap_second_route --> in absolute gap. Their extrapolated limits agree with the closed forms to at most 1e-6 <!-- claim: v6_limit_gap -->.

## What pymrm adds

pymrm adds the finite-volume operators (`construct_convflux_upwind`, `construct_div`), Newton for the implicit steps, and the root finder and order checks (`ConvFluxTVD` serves a higher-order break row); the moment equations and closures are scipy.
The exact solutions are closed forms.

## Not claimed

That the closure is inadequate in general (one growth law, one nucleation law, an empty start, a constant environment); that the paper's remark that a very small number of terms will generally be found adequate
is refuted (the paper gives no numerical tolerance for adequacy); that the paper computed this case; that the consistency check is useless (it is several times the first-moment miss, but close to the error of the third moment that Eq 3.14 computes (1.02 <!-- claim: r4_chk2_over_mu3_miss_min --> to 1.29 <!-- claim: r4_chk2_over_mu3_miss_max --> times it), which is what it tests); that the paper is the origin of the population balance; anything from Ramkrishna (2000);
any agreement with an experiment (there are no data).

## Corrections

- 2027-01-02: the Reuse section named `a13`, `k_n` and `gamma_params` as the place to test another closure. The closed system does not use `a13` and `k_n` for its result, and `solve_closed` returned a built-in closure for an unknown `level` or `closure` name. The place is `mm1_l2`, and `solve_closed` now stops with an error on an unknown name.
- 2027-01-02: the Finding gave the consistency check as a multiple of "the leading term's miss of that moment", the third. That holds for the third moment that Eq 3.14 computes. The closed equations carry another value of the third moment (Eq 3.15), with a smaller error; the check is not a multiple near one of that error.
- 2027-01-02: the Reuse section did not give the conditions of the Laguerre closures (`lambda > 1`, round-off at high levels), of `nucleation_value` and of `rho_max`.
- 2026-12-25: the page stated "the formal consistency check (Eq 3.14)" "overstates it at least" a multiple of the first-moment miss, and "it flags the miss, too strongly". The check tests the third moment, not the first: it is 1.02 <!-- claim: r4_chk2_over_mu3_miss_min --> to 1.29 <!-- claim: r4_chk2_over_mu3_miss_max --> times the error of the third moment that Eq 3.14 computes.
