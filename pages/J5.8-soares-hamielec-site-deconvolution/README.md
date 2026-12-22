# J5.8: Soares and Hamielec (1995): how many site types a chain-length distribution can show

A catalyst with several types of active site makes a polymer with a broad chain-length distribution. Soares and Hamielec (1995) write it as a sum of most probable distributions, one per site type, and compare two optimisers (Levenberg-Marquardt, and Golub and Pereyra's variable projection) for recovering the sites. The page rebuilds their six-site test case, shows what the agreement of two methods does and does not prove, and measures how much noise hides a site and how far apart sites must lie.

- **Structures:** none (a sum of closed forms and a least-squares fit; no differential equation)
- **Reference:** J. B. P. Soares and A. E. Hamielec, Polymer 36(11), 2257-2263 (1995), doi `10.1016/0032-3861(95)95305-K` (journal page = PDF page + 2256). Flory (1953), Golub and Pereyra (1973), Bates and Watts (1988), Press et al. (1992) and Vickroy et al. (1993) are cited by the paper, not consulted. The closed-form start, the convex certificate, the detection bound, the noise study and the spacing study are the page's own.
- **Data:** Tables 1 to 6 and the printed averages and first guesses, as printed (tier 2); the residuals of Figs. 3b, 4b, 5b, 8b and 9b, DIGITISED; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The method reproduces Table 2 for two to five sites: from the printed first guesses and rules both optimisers end within one unit of its last digit, once two masses of Table 1 are corrected. The sixth site is found because the test data carry almost no error; data exact to five digits reproduce the printed floor. With random errors as large as those left in the paper's own polypropylene fit (0.265 % <!-- claim: c13_sigma_share --> of the peak), even the best possible test sees this sixth site in 13.4 % <!-- claim: c13_power --> of cases at `5 %` false alarms. To see it in `95 %` of cases the error must fall to 0.0435 % <!-- claim: c13_share_95 --> of the peak. Six equal sites need a factor of 2.138 <!-- claim: c17_q6 --> between neighbouring tau to be told from five at that error; the test catalyst has 1.904 <!-- claim: paper_ratio --> on average.**

The detection rate is a bound for a known error level, two known curves and independent Gaussian errors of constant size in log r. The error level is taken from another sample's fit residual (the polypropylene curve), not from the test case. Wider spacing or smaller errors turn the verdict: detection reaches `25 %` at 0.147 % <!-- claim: c13_share_25 --> of the peak and `50 %` at 0.0869 % <!-- claim: c13_share_50 -->.

- **Misprints in the paper.**
  - Table 1 (p. 2259) prints masses of `0.10` for site 1 and `0.25` for site 3. The averages of Fig. 1, the first guesses, Table 2 and the drawn site curves need `0.05` and `0.30`. The masses are inferred from the printed averages; the number of positive two-decimal mass sets that give all three is 1 <!-- claim: c3_count -->.
  - Table 5 (p. 2262), six-site model: tau of site 6 is printed `1.86e-3` and must be `1.86e-2`. The refit of the rebuilt curve gives 0.018602 <!-- claim: c21_tau6_8b -->.
  - Table 4 (p. 2262) prints a slightly larger sum of squares for seven sites than for six. On the rebuilt curve the seventh site falls on an existing one.
- **The two methods.** Golub-Pereyra "requires fewer iterations" (p. 2261) in the totals; row by row it needs more in 7 <!-- claim: c9_more --> of the 10 <!-- claim: c9_total --> printed rows. Agreement of the two methods shows a common stationary point, not the optimum: from one start chosen by the page both end on the same wrong fit, and from another they disagree.
- **The paper's stopping rule** has no printed threshold. In the readings CHOSEN by the page it stops at five sites on nearly all simulated copies of the six-site curve, and at four if read strictly. The part of the rule about correlated residuals is not simulated.
- **Limits.** The page does not say how many site types the polypropylene catalyst has. Its curve is rebuilt from Table 5 and digitised residuals. The iteration counts of the paper are not reproduced, because its convergence criterion is not printed. Eq. 1 is taken as exact for each site; peak broadening is not modelled.

## Files

`index.py` (the notebook source, paired with `index.ipynb`; the functions live in the notebook, so there is no `model.py`), `data/` (the printed tables, the five digitised residual plots and the check values, each with a provenance sidecar), `agreement.json` (every number the page states, checked by CI).
