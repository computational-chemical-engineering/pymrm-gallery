# J5.1: free-radical moments, what Ray's polydispersity band "1.5" to "2.0" allows

**A model paper with printed equations, no printed constants and no printed data, and one sentence about polydispersity that
its own equations can decide.**

Ray (1972, section V.C) works the free-radical polymerisation of styrene in a batch reactor and states, p. 48, that "the dead polymer
formed at any instant will have 1.5 $\le$ $\mu_w/\mu_n$ $\le$ 2.0", and that measured values "larger than 2 must be due to variations in operating
conditions ... with time". He shows only the two end cases (eqs 212 to 216) and prints no rate constant. This page rewrites his equations in
dimensionless groups (every group value is CHOSEN and labelled), solves them by his two routes, the moments (eqs 204 to 207) and the dead-polymer
distribution (eq 198), and asks what they say between the ends, at finite chain length, and in his own isothermal batch.

- **Structures:** `S1` (an initial value problem in time, explicit under the quasi-steady-state approximation, so the solve is a quadrature)
- **References:** W. H. Ray, J. Macromol. Sci.-Revs. Macromol. Chem. C8(1), 1-56 (1972), doi 10.1080/15321797208068168, read from the page
  images (section V.C, pp. 42 to 50). The mechanism of eq 178 is attributed there to Hamielec, Hodgins and Tebbens (1967), not consulted.
- **Data:** the five printed polydispersity values (as strings) and independent check values of a second route. Nothing is digitised.
- **Status:** planned in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Ray's band is exactly what his moment equations give for long chains at constant conditions, and only then.** For the dead polymer formed at
any instant, $\mu_w/\mu_n = 2 - \beta^2/2 - (3 - 3\beta/2 - \beta^2)/\mu + O(1/\mu^2)$ ($\beta$ the combination share of the chain-stopping events,
$\mu$ the growing-chain number average of eq 199): at a combination share of one half the long-chain limit is 1.875 <!-- claim: r3_lch_limit -->, 0.125 <!-- claim: r3_quad_gap -->
above the linear blend of Ray's two printed edges (verdict QUADRATIC), with slope -2.000 <!-- claim: r3_lch_slope --> in $1 - \alpha$. The polydispersity
stays below 2 at every chain length (a quadratic with a negative discriminant, by sympy); on the 400 by 1001 grid the count at or above 2 is
0 <!-- claim: r3_count_ge2 -->, the largest value lying 3.0e-07 <!-- claim: r3_max_gap_to_2 --> below 2. The low edge at Ray's printed precision (the printed edge less half a unit of its last digit) is reached at
$\alpha_c$ = 0.9000 <!-- claim: r3_alpha_c -->, a growing chain of ten units, and the minimum over $\beta$ switches from $\beta$ = 0 to $\beta$ = 1 at
0.5858 <!-- claim: r3_alpha_s --> (the count below the low edge for $\alpha \ge \alpha_c$ is 0 <!-- claim: r3_lower_count -->: BAND HOLDS).

**In Ray's own isothermal batch the drift of $\alpha$ alone lifts accumulated polymer above the band.** For the CHOSEN batch B0 (disproportionation only,
$\nu_0$ = 1000, $\kappa$ = 2) the accumulated polydispersity at $\tau = k_d t$ = 2 is 2.3526 <!-- claim: r4_b0_pdi -->, against 1.9970 <!-- claim: r4_b0_frozen -->
at frozen conditions (verdict DRIFT LIFTS); it crosses the high edge at Ray's printed precision at $\tau^*$ = 0.4440 <!-- claim: r4_tau_star -->, at monomer conversion 0.5491 <!-- claim: r4_X_star -->.
The combination-only batch B1 stays inside, 1.7689 <!-- claim: r4_b1_pdi -->; the batch with every term active (TC) reaches 1.9438 <!-- claim: r4_tc_pdi -->
against 1.9106 <!-- claim: r4_tc_frozen --> frozen. For $q = 0$, no transfer and long chains the accumulated polydispersity is $2\langle\nu\rangle\langle 1/\nu\rangle$,
at least 2 (Cauchy-Schwarz): Ray's sentence is that equality condition. The groups are CHOSEN, so this is an existence result: only the constant-condition
statements and the inequality (with its hypotheses) are general.

- **At one instant** (the chosen condition of R3): 1.9970 <!-- claim: r3_pdi_b0 -->, 1.8730 <!-- claim: r3_pdi_b05 --> and 1.4995 <!-- claim: r3_pdi_b1 --> at combination shares of 0, one half and 1,
  against the growing polymer's 1.999 <!-- claim: r1_m2_growing_pdi -->.
- **Two routes agree, and why:** the moment equations and the sum of eq 198 over 45000 chain lengths plus the closed-form geometric tail agree to round-off,
  because the radical distribution is exact under the QSSA; no closure is involved.
- **Validation:** Simpson orders inside the window fixed before the run, 24 <!-- claim: v3_orders_inside --> of 24 <!-- claim: v3_orders_total -->; a
  `solve_ivp` route and `quad` agree; the monomer balance $\Lambda_1/X - 1$ is 1.48e-03 <!-- claim: v7_balance_tc --> at TC and 1.88e-03 <!-- claim: v7_balance_b1 --> at B1
  (the $O(1/\nu)$ inconsistency of eq 196).

## Limits and misprints

Ray's equations rest on the QSSA (asserted by citation) and the long-chain hypothesis in the monomer balance (eq 196); the page tests neither. No constant, no table and
no result is printed: Figs. 14 to 17 cannot be rebuilt and are not reproduced, and nothing is said about styrene. No free-radical result for a continuous reactor is printed.
Misprints, each tested by a number on the page: eq 185 lacks the factor 1/2 on the combination term (eqs 198, 203 and 204 carry it; as printed it breaks the monomer-unit balance of V7); eq 200 prints $\lambda_1/\lambda_0$ for $\mu_w$ (it gives a polydispersity of 1); eq 204 lacks a plus sign; eq 209 has an unclosed bracket; eq 211 prints $M$ for $M_1$;
eqs 213 and 216 state long-chain forms as equalities (eq 216's "approximately 1.5" is 1.4995 <!-- claim: r3_pdi_b1 --> at the chosen condition, 5.0e-04 <!-- claim: r1_eq216_gap --> below the printed value).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the moment, distribution and `solve_ivp` routes), `closed_form.py` (constant-condition
averages, the exact long-chain limit, the geometric tail, the sympy re-derivations), `test_model.py`, `data/` (the printed values and the check values, each with a
provenance sidecar), `meta.yaml`. `agreement.json` is written by the notebook.
