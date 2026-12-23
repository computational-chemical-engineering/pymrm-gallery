# J2.6: Smoluchowski (1917), coagulation kinetics and Zsigmondy's counts

**Smoluchowski (1917) read Zsigmondy's counts of single particles in three coagulating
gold sols with his diffusion theory, and concluded that the particles must nearly touch
to coagulate. Recomputed from the printed counts with his equations, the capture radius
is 1.41 <!-- claim: r2_D_Rr -->, 3.10 <!-- claim: r2_E_Rr --> and 2.62 <!-- claim: r2_F_Rr --> particle radii, where 2 is contact, so the counts support contact
as an order of magnitude. They do not fix it as a sharp value: changing one choice of the
conversion at a time, such as the rate law or the rows left out, can move each of the
three by more than the scatter of its rows, and over these single changes the three values span 1.30 <!-- claim: r6_all_lo --> to 4.61 <!-- claim: r6_all_hi -->. The
lowest of the three values lies below contact; the paper names two possible reasons, that
not every encounter unites the particles or a chance error, and does not decide between
them.**

M. v. Smoluchowski, "Versuch einer mathematischen Theorie der Koagulationskinetik
kolloider Lösungen", *Z. physik. Chem.* **92**, 129-168 (1917),
doi [`10.1515/zpch-1918-9209`](https://doi.org/10.1515/zpch-1918-9209) (Crossref dates the
issue 1918). The page rebuilds the closed forms of rapid coagulation (eqs. 23, 24, 29)
and recomputes Section IV's arithmetic from the printed counts of Zsigmondy's Versuche D,
E and F. A closed-form page; it calls no pymrm operator.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/smoluchowski-1917-printed-numbers.csv` | the three count tables, the NaCl series and the stated numbers, as printed |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it.

## Things to know before reusing this

- On the scatter of three rows each, the counts give
  R/r = 1.405 <!-- claim: r2_D_Rr --> ± 0.034 <!-- claim: r2_D_se --> (D),
  3.10 <!-- claim: r2_E_Rr --> ± 0.18 <!-- claim: r2_E_se --> (E) and
  2.617 <!-- claim: r2_F_Rr --> ± 0.053 <!-- claim: r2_F_se --> (F). The choices of the
  conversion, changed one at a time (the law inverted, law (16) for (24)_1, the initial count, the rows left out,
  the delay, the kernel, the constant C), can move R/r far more, although the kernel and C each
  move it by less than one standard error: D 1.30 <!-- claim: r6_D_lo --> to
  2.03 <!-- claim: r6_D_hi -->, E 2.27 <!-- claim: r6_E_lo --> to
  4.61 <!-- claim: r6_E_hi -->, F 2.35 <!-- claim: r6_F_lo --> to
  3.58 <!-- claim: r6_F_hi -->. Quote the two together. Laws (11) and (14) are left out
  of these ranges: they hold the nucleus fixed (D for D1 + D2, p. 143). Law (16) is kept as an outer
  bound: it leaves out the capture of single particles by multiple ones (p. 143) and alone
  sets the upper ends of E and F, which without it are
  4.06 <!-- claim: r6_E_hi_without_eq16 --> and 3.40 <!-- claim: r6_F_hi_without_eq16 -->.
- Two changes together go further: over the pairs the page runs, R/r goes from
  1.28 <!-- claim: r6_D_pair_lo --> (D) to 5.23 <!-- claim: r6_E_pair_hi --> (E), F falls to
  1.61 <!-- claim: r6_F_pair_lo --> and D rises to 2.43 <!-- claim: r6_D_pair_hi -->;
  the upper values of D and E are with law (16), the outer bound.
- Point IV of the paper is a statement of order, and the counts support it: across these
  single changes R/r lies between 1.30 <!-- claim: r6_all_lo --> and
  4.61 <!-- claim: r6_all_hi -->. Contact as a sharp value is a separate question: on each choice's
  own standard error, contact is excluded under the paper's conversion in
  3 <!-- claim: r2_n_excluding_2 --> of the three Versuche and in
  19 <!-- claim: r6_n_other_excluding_2 --> of the
  28 <!-- claim: r6_n_other_choices --> other choices. D lies below contact in
  9 <!-- claim: r6_D_n_same_side --> of its 10 <!-- claim: r6_D_n_choices --> choices,
  which the theory allows only if not every encounter unites the particles (p. 151).
- The paper prints neither the viscosity, the temperature nor Avogadro's number. The
  constant C of eq. 26 implied by its tables is used; water at 20 C gives
  0.986 <!-- claim: r1_C_A1_over_C_P --> times it.
- The printed sum of p. 156 has kt/(t+T) where the sum of eq. 24 gives kT/(t+T), and
  eq. 29 holds with x = t/(kT), not the printed t/T.
- Kernel (18) with compact aggregates moves R/r by -0.43 % <!-- claim: r5_D_shift --> (D)
  to -0.71 % <!-- claim: r5_E_shift --> (E); the transient term
  the paper drops is at most 3.5 % <!-- claim: r4_transient_ratio_max --> of the shift
  the early rows would need.
- `march(..., rhs_fn=...)` takes another kernel. Check the total mass and raise `k_trunc`:
  with the kernel i + j the default truncation loses
  6.5 % <!-- claim: reuse_additive_mass_lost --> of the mass by tau = 2.

## Corrections

- 2026-12-23: said that the article has no DOI. It has one, `10.1515/zpch-1918-9209`.
- 2026-12-23: said that the paper explains the high early rates by a delay before
  coagulation starts. It names a delay in stopping the coagulation: mixing with the
  protective colloid takes time, so a sample had coagulated for longer than the stated
  time (p. 150).
- 2026-12-23: said that the theory does not allow R/r below 2, and left out the sentence of
  p. 151 that does. Apparently smaller values can appear if not every encounter unites the
  particles at once; the paper names this and chance experimental error for Versuch D and
  does not decide between them.
- 2026-12-23: said that `pymrm.checks.find_roots` raises unless exactly one root lies in
  the scanned range. It returns every root it finds, with a message; the check for exactly
  one root is in the page's own code.
- 2026-12-23: said that the 2, 3 and 5 s rows give a rate two to three times the later one.
  The 2 and 3 s rows give 2.78 <!-- claim: r4_D_early_over_mean_t2 --> (D),
  2.29 <!-- claim: r4_E_early_over_mean_t2 --> (E) and
  2.20 <!-- claim: r4_F_early_over_mean_t3 --> (F) times the mean of the accepted rows, the
  5 s row of E 1.26 <!-- claim: r4_E_early_over_mean_t5 --> times.
- 2026-12-23: said that a delay cannot explain the 2 s row of Versuch D. That holds only on
  that series' own scatter, which is smaller than the rounding of its counts; with the
  scatter of the three series pooled the delay is undetermined.
- 2026-12-23: said that E and F lie above 2 under every choice. That holds for one change at
  a time; with the "(?)" rows and the delay together F falls to
  1.61 <!-- claim: r6_F_pair_lo -->.
- 2026-12-23: said that a different `rhs` gives any other kernel. `march` takes it as
  `rhs_fn`, and the truncation must be checked.
