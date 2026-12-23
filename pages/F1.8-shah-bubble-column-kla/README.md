# F1.8: Shah, Kelkar, Godbole and Deckwer, the kLa recommendation

Shah, Kelkar, Godbole and Deckwer, *AIChE J.* **28**(3) 353-379 (1982),
[doi:10.1002/aic.690280302](https://doi.org/10.1002/aic.690280302). The page tests three
$k_La$ statements of the review against the correlations, table and figures the review
itself prints. A correlation page; it calls no pymrm operator.

The 1982 *AIChE Journal* review by Shah, Kelkar, Godbole and Deckwer recommends the
correlation of Akita and Yoshida (1973) for a conservative estimate of the volumetric
mass-transfer coefficient $k_La$ of bubble columns with less effective spargers. **In water at
20 °C, at gas velocities $u_G$ of 0.003 to 0.08 m/s, Akita-Yoshida gives 0.52 <!-- claim: noz_ratio_lo --> to 0.73 <!-- claim: noz_max_ratio --> times
the $k_La$ of the review's own fit for a 0.2 m column with 1 mm nozzles, but it is not a
lower bound: the review itself cites $k_La$ values of about 50 % of it (Mangartz and
Pilhofer, 1981).** The review also recommends $k_La = b\,u_G^n$ with $n$ = 0.8, whereas
Akita-Yoshida averages an exponent of 0.90 <!-- claim: secant_exp_noz_window --> over the same gas velocities. Citing other work
as well, it states that the influence of the liquid velocity can be neglected; in the figure it
plots for this, $k_La$ at the highest liquid velocity is 25 % <!-- claim: ul_pair_kla_excess --> above that at the lowest, at
matched gas velocity.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/shah-1982-printed-numbers.csv` | every constant, stated range and figure condition the page uses, as printed |
| `data/shah-1982-fig6a1.csv` | kLa against uG at three liquid velocities, digitised from Figure 6-a.1 |
| `data/shah-1982-fig6a2.csv` | measured kLa against the Akita-Yoshida group, digitised from Figure 6-a.2 |
| `data/check_values.csv` | the correlation functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it. The water properties and
the Akita-Yoshida constants of the original papers are loaded from
[F1.1](../F1.1-akita-yoshida-bubble-column/).

## Things to know before reusing this

- Akita-Yoshida is below the nozzle row of Table 4-a.1 over the part of the row's window
  it covers, at the row's diameter: at most 0.7336 <!-- claim: noz_max_ratio --> of it,
  1.51 <!-- claim: noz_gap_over_err --> printed mean errors or more. Against Hikita it is
  lower up to D = 0.2752 <!-- claim: hik_cross_D --> m, beyond Hikita's own diameters;
  at Akita-Yoshida's largest stated diameter it would be up to
  1.1417 <!-- claim: hik_max_ratio_ay_Dmax --> times Hikita. Choosing it is a choice of
  a lower kLa by these factors. It is not a lower bound: the review cites kLa values of
  about half of it (Mangartz and Pilhofer 1981, p. 366), and Fair's equation, in the page's
  own evaluation with the review's bubble size, gives
  0.34 <!-- claim: ratio_fair_over_ay_T --> times Akita-Yoshida at the test condition.
- For columns wider than 0.6 m the review evaluates Akita-Yoshida with D = 0.6 m (p. 366);
  without that rule the correlation gives 1.23 <!-- claim: ay_wide_over_rule --> times as much at 2 m.
- The local exponent of Akita-Yoshida is not the n of the fitted rows: it falls with the holdup, and its
  secant exponent over the nozzle window is 0.904 <!-- claim: secant_exp_noz_window -->.
- The Nakanoh-Yoshida velocity group is printed without its square root; the page
  restores it (cm-g-s over SI is 0.0100 <!-- claim: v2_ny_printed_cgs_ratio --> as
  printed). Water is outside that correlation's viscosity range.
- The Akita-Yoshida liquid-velocity range is printed in two tables of the review a
  factor of ten apart; the original paper (1973, p. 78: up to 160 m/h) confirms the lower
  one, 0.044 m/s.
- Figure 6-a.1, the data the review plots for its statement that "an influence of $u_L$ on $k_La$ can be
  neglected", shows at matched gas velocity the highest liquid velocity lying
  0.222 <!-- claim: ul_pair_diff --> ± 0.033 <!-- claim: ul_pair_se --> above the lowest
  in log ratio to the drawn line (t = 6.7 <!-- claim: ul_pair_t -->,
  5 <!-- claim: ul_pair_n --> pairs). The unmatched comparison of all markers gives
  0.300 <!-- claim: ul_all_diff --> ± 0.074 <!-- claim: ul_all_diff_se --> (Welch
  t = 4.06 <!-- claim: ul_all_diff_t -->). The review also cites
  other work for the statement (pp. 366 and 368), which this page does not test.

## Corrections

- 2026-12-23: said "For a column with liquid flow, Figure 6-a.1 is the only evidence the review prints". The review also cites other work: most reported data show no effect of the liquid flow rate when evaluated with realistic models (p. 368), and it ascribes a dependence others reported to an evaluation that assumes plug flow of both phases (p. 366).
- 2026-12-23: said that the Akita-Yoshida liquid-velocity range "is uncertain by a factor of ten". The original paper (1973, p. 78) gives liquid velocities up to 160 m/h, 0.044 m/s, so Table 2.1 of the review is right and the 0.44 m/s of its Table 4-a.2 is a misprint.
- 2026-12-23: said that "conservative" means below "the other printed correlations by these amounts", without the exception the review names. Directly after its recommendation the review cites kLa values of about 50 % of Akita-Yoshida (Mangartz and Pilhofer 1981), and Fair's equation in its Table 4-a.2, evaluated by the page with the review's bubble size, also lies below it. Akita-Yoshida is not a lower bound.
