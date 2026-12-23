# I1.9: Hufton, Mayorga and Sircar (1999), the equilibrium limit of sorption-enhanced reforming

**Sorption-enhanced reforming packs a steam-reforming catalyst with a CO2 sorbent, so that
removing CO2 drives methane towards hydrogen at a lower temperature than a conventional
reformer needs. Hufton, Mayorga and Sircar (1999) support it with sorbent tests, one
bench-scale run and a batch equilibrium; this page re-solves the equilibrium. At its
conditions (450 °C, 50 psig, 6 mol of steam per mol of methane) the paper says that a gas
with "< 100 ppm" of carbon oxides can be produced when "99.9% or more" of the CO2 made is
removed. At 99.9 % the equilibrium leaves 257 <!-- claim: r2_999_COx_ppm --> ppm in the dry gas, close to what the
paper's own Fig. 3b shows, and 100 ppm takes about 99.96 <!-- claim: r2_removed_star_pct --> %. The finding is about that
sentence, not about the process: for the bench-scale run the paper reports < 50 ppm.**

J. R. Hufton, S. Mayorga and S. Sircar, "Sorption-enhanced reaction process for hydrogen
production", *AIChE J.* **45**, 248-256 (1999), doi:10.1002/aic.690450205. The batch
equilibrium is that of steam reforming and the water-gas shift with a fraction f of the CO2
removed (Eqs. 3 to 10, p. 250), printed as numbers on p. 251 and in Table 1 (p. 255). This
page tests its printed numbers and the sentences built on them.

- **Structure:** `S10` (algebraic equilibrium system), tier T1, data tier 6 (the model is
  tested against the paper's computed numbers; the measured SERP run and the fitted Langmuir
  constant enter only R6 and R7). The catalogue line gives S4 + S12; the paper prints no sorbent capacity at
  450 C (its Figs. 4 and 5 are at 400 C), no void fraction and no mass-transfer coefficient,
  and the desorption model behind its Fig. 8 (p. 253) is cited, not printed; only the batch
  equilibrium is a printed reactor model (the paper also prints the Langmuir isotherm of its
  Fig. 6, at 400 C).
- **Equilibrium constants:** shown only as curves in the paper (Fig. 2); taken from page `C2.1`'s
  correlations, with every verdict re-evaluated over an assumed band in both constants.

## Findings

- **The printed equilibrium states are consistent under an assumed band in K, not a measured
  uncertainty.** Under an assumed ±10 % band in both K: the f = 0 state at 450 C and 50 psig,
  5 <!-- claim: r1_n_consistent --> of 5 printed cells, each tested alone; the four printed dry
  fractions sum to 99.84 <!-- claim: r1_printed_dry_sum --> %, 1.03 <!-- claim: r1_dry_sum_allowance -->
  of their rounding allowance short of 100, so no K gives all five by rounding to the nearest digit;
  cutting the last digit instead, 5 <!-- claim: r1_n_cut_pair --> of 5 follow at 0.99 times page
  `C2.1`'s K_SMR with its K_WGS, and which of the two the authors did on p. 251 is not known;
  Table 1's 645 C row was not cut, because its three fractions sum to `100.0` and cut fractions stay below that.
  Table 1's 645 C row:
  4 <!-- claim: r5_n_consistent --> of 4; at the centre K
  1 <!-- claim: r1_n_round --> of 5 and 0 <!-- claim: r5_n_round --> of 4 round; at ±5 %
  3 <!-- claim: r5_n_consistent_band5 --> of 4. Rounded, that row needs K_SMR between
  0.86 <!-- claim: k_645_rounded_SMR_lo --> and 0.95 <!-- claim: k_645_rounded_SMR_hi --> times `C2.1`'s value,
  if its temperature is exactly 645 C.
- **Table 1's 645 C row prints the carbon-based conversion**, not the chi/4 the text
  defines: the carbon-based conversion reaches the printed value at 641.12 <!-- claim: r3_Tstar_X --> C
  and chi/4 at 667.26 <!-- claim: r3_Tstar_chi4 --> C (55 psig, f = 0), so Table 1's 645 C matches
  only the former. The other two rows cannot tell the two definitions apart: at 450 C without
  removal both round to 28, and with almost no carbon oxide in the product they coincide. Both Table 1 readings (the carbon-based conversion, and the 50 psig row
  below) are inferences from the printed cells.
- **The 450 C row labelled 55 psig carries the 50 psig numbers:** 4 <!-- claim: r4_n_p50 -->
  of 4 cells match p. 251's 50 psig values, 1 <!-- claim: r4_n_p55 --> of 4 match them moved
  to 55 psig.
- **"< 100 ppm" carbon oxides need more removal than the stated 99.9 %; "> 95%" H2 is missed only if 99.9 % is read as exact.**
  The sentence is "(b) a gas phase, which has a large H2 mole fraction (> 95%) and which is
  essentially free of carbon oxides (< 100 ppm) on a dry basis, can be produced when 99.9% or
  more of the CO2 produced by the reactions is removed by the adsorbent"; its "when" clause
  governs (b) only. At 1 - f of one in a thousand the dry carbon oxides are 257.41 <!-- claim: r2_999_COx_ppm --> ppm and
  the dry H2 is 94.129 <!-- claim: r2_999_H2 --> %; the thresholds are 1 - f =
  0.00037425 <!-- claim: r2_om_star_COx_ppm --> and 0.00073198 <!-- claim: r2_om_star_H2 -->.
  At exactly 99.9 % both shortfalls hold across the K band. Read as a rounded number, 99.9% reaches 1 - f = 0.0005:
  there the dry H2 is 95.954 <!-- claim: r2_9995_H2 --> %, above 95 % across the K band, and the
  carbon oxides are 132.3 <!-- claim: r2_9995_COx_ppm --> ppm, above 100 ppm across the band.
  Clause (a), "> 80%" at 450 C, has no removal
  condition and holds: chi/4 reaches 80 % at 1 - f = 0.0010122 <!-- claim: r2_om_star_chi4 -->.
  The paper's Fig. 3b agrees with the page: its markers at 0.1 % CO2 remaining read
  0.98 <!-- claim: r2_fig3b_COx_ratio --> times the computed carbon oxides. The bench-scale run itself
  printed 96 % H2 and < 50 ppm carbon oxides (Table 1): the finding is about the sentence on
  the batch equilibrium, not about what the process reached.
- **The run is not a point of the batch equilibrium.** At its 82 % conversion the batch at 450 C
  and 55 psig gives 178 <!-- claim: r6_COx_at_82_450 --> ppm carbon oxides, and the run printed < 50 ppm.
  With the batch's steam content, gases at equilibrium that average 50 ppm hold at most
  2.35 <!-- claim: r6_CH4_at_50ppm_450 --> % CH4 at 450 C and 3.18 <!-- claim: r6_CH4_at_50ppm_440 --> % at 440 C, and
  Table 1 prints 4 %; only at 440 C with both K 10 % lower,
  3.61 <!-- claim: r6_CH4_at_50ppm_440_hi --> %, would it round to 4.
  The comparison leans on that steam content: less steam raises the CH4 on the curve, and the column started
  filled with H2 (`0.11` mol/kg, p. 254), which the batch does not have. The cause is not established.

## Files

- `index.py` / `index.ipynb`: the page (paired by jupytext).
- `model.py`: the equilibrium (`Case`, `solve_extents`, `State`), the balance route
  (`solve_species`), `unique_root`, `Branch`; `test_model.py` tests it offline.
- `data/hufton-1999-printed-numbers.csv`: the printed numbers, as strings.
- `data/hufton-1999-fig3b-markers.csv`: three markers of Fig. 3b, digitised.
- `data/check_values.csv`: independent values from a second route.

## Corrections

- 2026-12-23: said that the 0.5 power of y_H2O in the corrected Eq. (6) comes from
  "eliminating $y_{H_2O}$ between (3) and (4)". It comes from eliminating y_H2; eliminating y_H2O leaves a form
  without y_H2O. The verdict that the printed Eq. (6) has a misprint is unchanged.
