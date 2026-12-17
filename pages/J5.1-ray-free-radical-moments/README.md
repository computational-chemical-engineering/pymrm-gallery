# J5.1: free-radical moments, what Ray's polydispersity band "1.5" to "2.0" allows

**A model paper with printed equations and calculated styrene distributions, no numerical rate constants for the example, and a polydispersity band its own equations can test.**

Ray (1972, section V.C) works the free-radical polymerisation of styrene in a batch reactor and states, p. 48, that "the dead polymer
formed at any instant will have 1.5 $\le$ $\mu_w/\mu_n$ $\le$ 2.0", and that measured values "larger than 2 must be due to variations in operating
conditions ... with time or special phenomena such as the gel effect" (the gel effect is page J5.3). The ellipsis hides Ray's parenthesis "(monomer, concentration, initiator concentration, temperature, etc.)"; it names monomer and initiator concentration, so B0 is an instance of his sentence. He shows only the two end cases (eqs 212 to 216) and gives no numerical rate constants for the example. This page rewrites his equations in
dimensionless groups (every group value is CHOSEN and labelled), solves them by his two routes, the moments (eqs 204 to 207) and the dead-polymer
distribution (eq 198), and asks what they say between the ends, at finite chain length, and in his own isothermal batch.

- **Structures:** `S1` (an initial value problem in time, explicit under the quasi-steady-state approximation, so the solve is a quadrature)
- **References:** W. H. Ray, J. Macromol. Sci.-Revs. Macromol. Chem. C8(1), 1-56 (1972), doi 10.1080/15321797208068168, read from the page
  images (section V.C, pp. 42 to 50). The mechanism of eq 178 is attributed there to Hamielec, Hodgins and Tebbens (1967), not consulted.
- **Data:** the five printed polydispersity values (as strings) and independent check values of a second route. Nothing is digitised.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Ray's band is the range of instantaneous polydispersities in the long-chain limit.** For the dead polymer formed at
any instant, $\mu_w/\mu_n = 2 - \beta^2/2 - (3 - 3\beta/2 - \beta^2)/\mu + O(1/\mu^2)$ ($\beta$ the share of growing chains stopped by combination,
$\mu$ the growing-chain number average of eq 199): at a combination share of one half the long-chain limit is 1.875 <!-- claim: r3_lch_limit -->, 0.125 <!-- claim: r3_quad_gap -->
over the linear blend of Ray's two printed edges (verdict QUADRATIC, for blends linear in this CHOSEN $\beta$; counted as a share of termination events (a combination counted once) the same limit lies 0.042 <!-- claim: r3_quad_gap_events --> from its blend, inside half a unit), with slope -2.000 <!-- claim: r3_lch_slope --> in $1 - \alpha$. The polydispersity
stays below 2 at every chain length (a quadratic with a negative discriminant, by sympy); on the 400 by 1001 grid the count at or above 2 is
0 <!-- claim: r3_count_ge2 --> of 400400 <!-- claim: r3_grid_total -->, the largest value lying 3.0e-07 <!-- claim: r3_max_gap_to_2 --> short of 2, at the long-chain end of the grid (the 3/$\mu$ term), so it measures the grid. The polydispersity tends to 2 as chains lengthen at $\beta=0$. The pure-combination edge reaches the low edge at Ray's printed precision (the printed edge less half a unit of its last digit) at
$\alpha_c$ = 0.9000 <!-- claim: r3_alpha_c -->, a growing-chain number average of ten units. The two pure-case curves cross at
0.5858 <!-- claim: r3_alpha_s -->, and on the grid above that crossing the minimum is at $\beta=1$. The grid count under the low edge for $\alpha \ge \alpha_c$ is 0 <!-- claim: r3_lower_count --> of 343343 <!-- claim: r3_lower_total --> (BAND HOLDS).

**In the chosen isothermal batch B0, accumulated polymer exceeds the band as $\alpha$ drifts at fixed $\beta=0$.** For the CHOSEN batch B0 (disproportionation only,
$\nu_0$ = 1000, $\kappa$ = 2) the accumulated polydispersity at $\tau = k_d t$ = 2 is 2.3526 <!-- claim: r4_b0_pdi -->, against 1.9970 <!-- claim: r4_b0_frozen -->
at frozen conditions (verdict DRIFT LIFTS); it crosses the high edge at Ray's printed precision at $\tau^*$ = 0.4440 <!-- claim: r4_tau_star -->, at monomer conversion 0.5491 <!-- claim: r4_X_star -->.
The combination-only batch B1 ends at 1.7689 <!-- claim: r4_b1_pdi -->, also the largest value found in its scan and local refinement and below the upper threshold. At batch end the batch with every term active (TC) reaches 1.9438 <!-- claim: r4_tc_pdi -->
against 1.9106 <!-- claim: r4_tc_frozen --> frozen. For $q = 0$, no transfer and long chains the accumulated polydispersity is $2\langle\nu\rangle\langle 1/\nu\rangle$,
at least 2 by Cauchy-Schwarz, with equality only for constant $\nu$. The groups are CHOSEN, so this is an existence result. With the TC value of $\kappa$ and the other B0 groups the batch ends at 2.0158 <!-- claim: r4_b0_kap1_pdi -->, inside the high edge at Ray's printed precision. The constant-condition
statements apply under the model assumptions, and the inequality requires its hypotheses.

- **At one instant** (the chosen condition of R3): 1.9970 <!-- claim: r3_pdi_b0 -->, 1.8730 <!-- claim: r3_pdi_b05 --> and 1.4995 <!-- claim: r3_pdi_b1 --> at combination shares of 0, one half and 1,
  against the growing polymer's 1.999 <!-- claim: r1_m2_growing_pdi -->.
- **Two routes agree, and what they share:** the moment equations and the sum of eq 198 over chain lengths $n=2$ through $N$ ($N$ = 45000) plus the closed-form geometric tail, on the same time nodes and weights, agree to round-off. This checks the sum over chain length. The time integration is tested by `solve_ivp`, the adaptive `quad` comparison for the B0 crossing, and the time-integrated check values.
- **Validation:** Simpson orders inside the window fixed before the run, 24 <!-- claim: v3_orders_inside --> of 24 <!-- claim: v3_orders_total -->. The `solve_ivp` route agrees with the Simpson moments, and adaptive `quad` agrees on the B0 crossing. The monomer-balance residual $\Lambda_1/X - 1$, using the long-chain conversion of eq 196, is 1.48e-03 <!-- claim: v7_balance_tc --> at TC and 1.88e-03 <!-- claim: v7_balance_b1 --> at B1.

## Limits and misprints

Ray's equations rest on the QSSA (asserted by citation) and the long-chain hypothesis in the monomer balance (eq 196); the page tests neither. Ray plots calculated styrene distributions in Figs. 14 to 17. The numerical rate constants and base conditions needed to rebuild them are absent, and the chosen batches make no prediction for styrene. No free-radical result for a continuous reactor is printed.
Misprints (R1 and V7 give numerical examples for eqs 185, 200 and 213; the page restores the plus sign in eq 204, matches the delimiters in eq 209 and reads $M$ as $M_1$ in eq 211): eq 185 lacks the factor 1/2 on the combination term (eqs 198, 203 and 204 carry it; as printed it breaks the monomer-unit balance of V7); eq 200 prints $\lambda_1/\lambda_0$ for $\mu_w$ (it gives a polydispersity of 1); eq 204 lacks a plus sign; eq 209 has a closing bracket with no opening one; eq 211 prints $M$ for $M_1$. Not a misprint: eq 213 and the sentence after it are long-chain forms written as equalities under Ray's condition "If there are long chains and no combination termination". Eq 216 is exact and marks its printed 1.5 as approximate: 1.4995 <!-- claim: r3_pdi_b1 --> at the chosen condition, 5.0e-04 <!-- claim: r1_eq216_gap --> short of the printed 1.5.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the moment, distribution and `solve_ivp` routes), `closed_form.py` (constant-condition
averages, the exact long-chain limit, the geometric tail, the sympy re-derivations), `test_model.py`, `data/` (the printed values and the check values, each with a
provenance sidecar), `meta.yaml`. `agreement.json` is written by the notebook.
