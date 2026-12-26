# J1.4: IAST 1965: mixture adsorption from pure-component isotherms alone, its equations checked on model isotherms

**The ideal adsorbed solution theory (IAST) gives the adsorption of a gas mixture from
its pure-component isotherms alone, and the extended Langmuir rule, often used in its
place, can be much further from it for a trace component than for the total amount.**
On two model Langmuir isotherms at one pressure close to saturation, one with twice the
capacity and five times the affinity of the other, the rule misses the IAST total by up to
21.5 % <!-- claim: unequal_m_nt_dev_windowsup --> over all gas compositions but gives
51 <!-- claim: trace2_ratio_P10 --> times the IAST amount for a trace of the component with the smaller capacity;
both differences grow with pressure.
With equal capacities the two agree at every pressure; with unequal capacities the rule
is not thermodynamically consistent, as two papers of 1948 showed (Ruthven 1984, p. 106).
The page checks the equations of Myers and Prausnitz (1965) and a solver on model
isotherms; their comparisons with experiments are left out by choice, so nothing here
shows that IAST describes a real gas pair.

The equation behind it (eq. 22) is Raoult's law with the pure-component pressure taken
at the spreading pressure $\pi$ of the mixture,

$$P y_i \;=\; P_i^{\circ}(\pi)\,x_i \qquad \text{(eq. 22)},$$

and it needs no mixture data and no mixture parameters.

**Source.** Myers, A. L. and Prausnitz, J. M. (1965). *Thermodynamics of
Mixed-Gas Adsorption*. AIChE Journal **11**(1), 121–127,
[doi:10.1002/aic.690110125](https://doi.org/10.1002/aic.690110125). Of
Ruthven, *Principles of Adsorption and Adsorption Processes* (1984), pp. 106–107
and 116–117 were read for the extended Langmuir rule and for the data IAST needs. Identity of the 1965 paper confirmed from its own first
page on a native-resolution render: title, by-line "A. L. MYERS and J. M.
PRAUSNITZ / University of California, Berkeley, California", the
Myers-at-Penn footnote, the running feet, and the Wiley margin naming the
same DOI. `pdfimages -list` reports all seven pages as CCITT-G4 bilevel at
**300 ppi native**; every numeric was read off a digit-scale crop at that
resolution and the text layer was used only as a search index. (PDF page 7
carries the start of the *next* article below the reference list; nothing was
read from it.)

- `index.py`, the page, paired with `index.ipynb` (`jupytext --sync`).
- `model.py`, the isotherms, the IAST solver and the helpers the page calls;
  `test_model.py` checks it offline in seconds.
- `data/myers-1965-printed-claims.csv`, the paper's printed scalars:
  conditions, the text's own counting, reference-list numbers. The paper's other
  quantitative content is in the plotted figures.
- `data/iast-illustrative-reference.csv`, **computed by the page** (sidecar
  says so): IAST solutions on two illustrative Langmuir pairs, byte-identical
  across runs, for regression-testing independent IAST implementations.

**No other page's dataset is loaded**, so none of the cross-page
reconciliation obligations apply. **No curve is digitised and no figure is
reproduced.**

## The scope decision, made before any code

The paper's four experimental validations, CH₄–C₂H₆ and C₂H₄–CO₂ on
activated carbon, CO–O₂ and C₃H₆–C₃H₈ on silica gel, are **figures**
(Figs. 3–10) whose points belong to four external papers, none on disk. There
is **not one table in the paper** (the only tabular matter is NOTATION and
LITERATURE CITED) and no result of the theory is printed in its text. The
pure-component inputs are given as Fig. 2's *already-integrated* $\pi A/RT$
curves ("CALCULATED FROM EXPERIMENTAL ADSORPTION ISOTHERMS OF SZEPESY & ILLES
(1963)") and as the pure ends of the curves in Figs. 4 to 8. Fig. 3 could be
recomputed in part from Fig. 2 with the lever rules, but that would compare one
digitised figure with another, so the experimental case is **left out by choice**, and the
page says plainly that it checks what the theory *is*, not whether it is
empirically right. If the Szepesy & Illés tables (Acta Chim. Hung. **35**,
37/53/245) are acquired, the methane–ethane comparison (Figs. 3 and 4) becomes a
natural companion page; the other three systems need the data papers of
Markham & Benton, Lewis et al., and Bering & Serpenskii.

## What the page establishes

1. **The main equations are re-derived, with two printed defects found.** Eleven
   sympy identities, all exactly zero: (11)+(12) → (13); (22)+(41)+(42) →
   (29); (20) → (21) at constant $P$; eq. (19) on Langmuir; the Henry chain
   (30)→(32)→(31) recovering $n_i = K_iPy_i$ (31) exactly; both lever rules;
   the equal-capacity closed form; the extended-Langmuir curl and its
   vanishing at $m_1 = m_2$. Found on the way: **eq. (11) is printed without
   the `+` between its two $RT\ln$ terms** (the product form is dimensionally
   incoherent and provably does not yield eq. (13); with a `+` it does, and that
   a `+` was meant is an inference), and p. 123's "With the pressure $P$ of the mixture
   held constant, Equation (21) becomes" **introduces eq. (21) by its own
   number** where the derivation needs (20). Reported, not repaired.
2. **The solver is proved against closed forms it never touches.** The page
   derives symbolically that equal-capacity Langmuir IAST *is* extended
   Langmuir; the Newton solver reproduces it to its own tolerance, below
   1e-12 <!-- claim: equal_m_closed_form_max_rel -->, over a grid of states
   spanning three decades of pressure. In the Henry limit, the case the
   paper itself proves rigorous, the solver is exact on pure Henry isotherms
   (to below 1e-12 <!-- claim: henry_model_solver_max_rel -->) and converges
   to $K_1/K_2$ at first order in $P$: observed orders from successive
   differences at least 0.95 <!-- claim: henry_convergence_order -->
   and at most 1.05 <!-- claim: henry_convergence_order --> on a ladder of pressures a
   decade apart, so the deviation of 2.75e-8 <!-- claim: henry_selectivity_dev_P1em8 -->
   at $P = 10^{-8}$ is a first-order approach to the limit, not a round-off
   figure.
3. **The paper's consistency charge, quantified two ways.** P. 125 reports
   the Langmuir mixture model "was not thermodynamically consistent". Around
   a closed loop in $(P, y_1)$, IAST closes the Gibbs one-form to round-off,
   below 1e-12 <!-- claim: loop_circulation_iast_abs -->;
   unequal-capacity extended Langmuir leaves **11.9 % <!-- claim: loop_deficit_share_of_scale -->
   of the change of $\pi A/RT$ of pure component 1** over the pressure range of
   the loop ($P$ from 0.2 to 1, $y_1$ from 0.2 to 0.8), by boundary line integral and by the
   sympy-derived curl $(m_2{-}m_1)b_1b_2P^2/D^2$, routes sharing no assembly,
   agreeing to below 1e-12 <!-- claim: circulation_route_rel_agreement -->, and
   exactly linear in $m_2-m_1$ (doubling $m_1 - m_2$ doubles the deficit to
   below 1e-12 <!-- claim: circulation_linearity_dev -->). The shortcut model's
   cost on the illustrative pair: 21.5 % <!-- claim: unequal_m_nt_dev_windowsup -->
   in total amount (window supremum, a bounded maximisation refined from a
   scan; the grid read printed beside it is
   0.67 % <!-- claim: unequal_m_nt_dev_grid_low_frac --> low) and
   64.2 % <!-- claim: unequal_m_n1_dilute_limit_dev --> too low on component 1 when it
   is the trace component; a trace of component 2 is
   51 <!-- claim: trace2_ratio_P10 --> times the IAST amount (closed-form limits, $P = 10$;
   6 <!-- claim: trace2_ratio_P1 --> times at $P = 1$).
   A loop that closes does not prove consistency: a two-site extended Langmuir rule
   closes this rectangle to below 1e-12 <!-- claim: loop_dualsite_closed_abs --> while its
   two halves leave -0.035 <!-- claim: loop_dualsite_lower_half --> and
   0.035 <!-- claim: loop_dualsite_upper_half -->.
4. **A structural result the paper stops short of** (searched: the Fig. 10
   discussion and the conclusions do not state it): IAST selectivity is
   **exactly constant** whenever the two pure isotherms are the same curve
   shifted in $\log P$, verified on a dual-site pair to the nested solver's
   tolerance (relative spread below 1e-10 <!-- claim: shape_translation_selectivity_rel_spread -->)
   and moved to 1.1e-2 <!-- claim: shape_perturbed_selectivity_rel_spread --> by
   perturbing one site's affinity by five percent, so a selectivity that depends on
   composition means, under IAST, that the isotherms are not such shifts. Unequal
   capacities alone are enough: at equal affinity, capacities 1 and 0.5 give dilution
   limits a factor 1.46 <!-- claim: selectivity_capacity_only_ratio_P1 --> apart at $P = 1$. The paper's Henry-limit constancy is the
   linear special case.

## Printed defects, all reported, none repaired

- **Eq. (11)**: missing `+` (above), proved from eqs. (9), (10), (12), (13).
- **Eq. (21) cross-reference**: cites itself where (20) is needed.
- **Fig. 6 legend**: "EXPERIMENTAL POINTS OF MARKHAM & BENTON (1950)" [sic]:
  the paper's only Markham & Benton reference (ref. 8) is *J. Am. Chem. Soc.*
  **53**, 497 (**1931**), and the p. 125 text credits the 0 °C data to "(8)";
  1950 is ref. 7 (Lewis et al.).
- **Ref. 5**: "Ibid, 63, 456 (1959)", the Ibid (= *J. Chem. Phys.*) cannot
  carry vol. 63 in 1959 against ref. 4's own (17, 1949): 4.6 <!-- claim: ref5_volumes_per_year --> volumes/year.
  *J. Phys. Chem.* **63** is 1959; that it was intended is an inference,
  labelled. Ref. 5 is cited nowhere in the running text (every "(5)" is
  equation (5); text-layer search, hits verified on crops).
- **"The absorbent is not counted as a component"** [sic, p. 122]:
  "adsorbent" is spelled correctly everywhere else.
- **Serpenskii / SERPINSKII**, text and reference list vs the three figure
  legends: one surname, two transliterations (an observation, not an error
  claim).

## What pymrm adds

Nothing to the theory. The whole $(P, y_1)$ grid is solved as one Newton
problem (`newton` on `NumJac((K, 1))`, iterating in $\ln z$ to stay off the
$P^{\circ}(0) = 0$ singularity), and every solve raises unless `newton`
reports success; the dual-site pair's isotherm inverse is a nested vectorised
`newton`, the machinery for fitted isotherms without an analytic inverse;
`pymrm.checks.observed_orders` gives the orders of the two quadratures and of
the Henry-limit approach from successive differences, each with its round-off
margin. Extrema are closed forms or bounded maximisations refined from a scan,
never sampled. The part most useful elsewhere is not pymrm: the
**closed-loop Gibbs consistency diagnostic**, applicable to any proposed
binary mixture model $n_i(P, y_1)$ at one temperature with a perfect gas phase, with no
IAST solve required (a loop that does not close proves inconsistency; one that closes
does not prove consistency). At pressures where the gas is not perfect the test needs
$d\ln f_i$ of the fugacities in place of $d\ln(P y_i)$.

## Corrections

- 2026-11-17. The page said the shortcut model's total-amount error was a
  "21.5 % in total amount (window supremum, root-found; the grid read printed
  beside it is 0.67 % low)". The value stands
  (21.5 % <!-- claim: unequal_m_nt_dev_windowsup -->), but it was never
  root-found: the maximum over $y_1$ came from a bounded Brent maximisation.
  It is now a bounded maximisation refined from a scan of the whole $y_1$
  range, raising when the scan maximum sits on a scan end.
- 2026-12-23. The page said that reproducing Fig. 3 would mean differentiating a
  digitised integral. It would not: the $y{-}x$ curve follows from the
  $\pi A/RT$ curves of Fig. 2 and the lever rules (45), (46), without a derivative.
  The experimental case is left out by choice.
- 2026-12-23. The page said that extended Langmuir is worst for the dilute component,
  with an error of 64 %. That is the error for a trace of component 1
  (64.2 % <!-- claim: unequal_m_n1_dilute_limit_dev --> too low). A trace of component 2 on
  the same pair at the same pressure is 51 <!-- claim: trace2_ratio_P10 --> times the IAST amount.
- 2026-12-23. The page said that the closed-loop integral is zero if and only if the
  model has a consistent spreading pressure. A nonzero loop proves inconsistency for a perfect gas phase; a
  zero loop does not prove consistency, because errors of opposite sign inside the
  rectangle can cancel.
- 2026-12-23. The page said that a selectivity that depends on composition under IAST measures
  a difference of the two isotherms in shape, not in scale. A difference in capacity alone is
  enough: at equal affinity, capacities 1 and 0.5 give dilution limits a factor
  1.46 <!-- claim: selectivity_capacity_only_ratio_P1 --> apart at $P = 1$.
- 2026-12-26. The page said that the shortcut gives its large error "times the IAST amount for a trace of the weaker component".
  The component that comes out too high as a trace is the one with the smaller
  capacity. With the capacities of the model pair exchanged, a trace of component 1,
  which has the larger affinity, comes out 11 <!-- claim: trace_exchanged_strong_ratio_P10 --> times the
  IAST amount at $P = 10$, and the loop deficit changes sign.
- 2026-12-26. The page said that "a loop that does not close proves inconsistency" for any
  binary mixture model. The one-form of the loop uses $d\ln(P y_i)$, which is eq. (20) for a
  perfect gas phase. At pressures where the gas is not perfect a sound model can fail the
  test unless $d\ln f_i$ of the fugacities is used.
- 2026-12-26. The page said that the nested inverse is "the machinery tabulated-isotherm users actually need".
  Eq. (43) of the paper is for isotherms fitted by an analytic equation. A tabulated
  isotherm needs no nested solve: integrate the table once to $z(P)$ and interpolate $P$
  as a function of $z$ (`tabulated_pure`, tried in Reuse).
- 2026-12-26. The page said that eq. (14) "is transcribed and deliberately not exercised". The
  page describes the equation but does not print it. The page also set the activity
  coefficient of the adsorbed phase to 1 as part of the perfect gas assumption; the perfect
  gas is $\phi_i = 1$ in eq. (14), and eq. (13) already assumes it and still has $\gamma_i$.
- 2026-12-26. The page said that "most of this notebook would run with pymrm uninstalled".
  `model.py` imports `newton` and `NumJac`, so the page does not run without pymrm.
- 2026-12-26. The page said that dropping the Henry anchor "costs 4e-3 in $z$". That is the
  relative loss for component 1 of pair U at $P = 1$ ($bP = 10$) and a table that starts at
  $10^{-3}P$. For the same isotherm a table that starts at $10^{-2}P$
  loses 4 % <!-- claim: pi_quadrature_no_anchor_rel_t0_1em2 --> of $z$ and one that starts at $10^{-1}P$ loses
  29 % <!-- claim: pi_quadrature_no_anchor_rel_t0_1em1 -->, and with the Henry segment a smaller error remains, from
  the curvature of the isotherm below the first point.
- 2026-12-26. The page said that the Henry segment is "exactly the low-coverage care the paper's conclusions ask for".
  The paper asks for isotherms measured accurately at low coverage, because the integration for
  spreading pressure is sensitive to that part. The proportionality at low coverage is used on
  p. 123 to show that the integral is defined at its lower limit; the analytic segment is this page's.
- 2026-12-26. The page said "The one alternative on the table". The paper
  presents Arnold's model as an alternative procedure and refers to a complete review.
- 2026-12-26. The page said "Every number the page states is a registered". Numbers copied from
  sources (a volume, a year, a printed value) are not claims; the computed numbers of the
  prose are.

## Caveats worth reading before reusing anything

- **Nothing here is experimental and nothing is a fit.** Tier 6 by
  construction: pairs L, U, S are illustrative parameter sets in arbitrary
  units. The *magnitudes* (11.9 % <!-- claim: loop_deficit_share_of_scale -->,
  21.5 % <!-- claim: unequal_m_nt_dev_windowsup -->,
  64.2 % <!-- claim: unequal_m_n1_dilute_limit_dev -->,
  51 <!-- claim: trace2_ratio_P10 --> times, factor
  4.39 <!-- claim: selectivity_dilute_ratio_P1 -->) belong to
  those parameters; the *structural* statements (for extended
  Langmuir a deficit nonzero iff the capacities differ, exactly linear in $m_2-m_1$;
  selectivity constant for isotherms that are $\log P$ shifts of each other) are the
  claims.
- **Eq. (14)** (fugacity form) is not used:
  the paper prints no real-gas model to put in it.
- **The four data sources are not consulted**; the claim that Arnold's model
  is inconsistent is the paper's, quoted as such. The inconsistency this page
  *proves* is extended Langmuir's, from its own closed form.
- **That extended Langmuir is consistent only at equal capacities is known** (Kemball,
  Rideal and Guggenheim 1948 and Broughton 1948, cited by Ruthven 1984, p. 106; the two
  1948 papers were not read). The page re-derives it with sympy. The result for
  isotherms shifted in $\log P$ is derived in words in 7.8 and checked numerically; no
  source was searched for it beyond the 1965 paper.
- **BET isotherms** as $F_i$ work in `iast` below the smaller of the two saturation
  pressures; very close to it the solve can fail, and above it `newton` usually stops at its
  starting guess.
- **This page is not a rate.** Breakthrough is `J1.7` (one component, linear
  isotherm); a column with a mixture at local equilibrium is `J1.9`. `J1.1` (Langmuir) and
  `J1.3` (BET) supply pure isotherms for the $F_i$ slot; both were read,
  neither is loaded, and no number of theirs is retyped here.
