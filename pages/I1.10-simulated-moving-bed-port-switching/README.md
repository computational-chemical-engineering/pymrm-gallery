# I1.10: Simulated against true moving bed: the cost of port switching, counted in tanks

Mazzotti, Storti and Morbidelli (1997) design simulated moving beds as the equivalent true moving bed. The page solves the switched bed itself, a ring of fixed columns whose ports jump one column per switch, at cyclic steady state, for the paper's four printed runs. It counts what the jumps cost in mixed tanks: the number of tanks per section with which the finest port motion (one tank per jump) gives the same purity, as a share of the unit's own number.

- **Structures:** `S4` (periodic transient), `S5` (convection-dominated fronts), `S7` (four sections coupled at the ports)
- **Reference:** M. Mazzotti, G. Storti and M. Morbidelli, J. Chromatogr. A 769, 3-24 (1997), doi `10.1016/S0021-9673(97)00048-4` (journal page = PDF page + 2). Quoted: D. B. Broughton and C. G. Gerhold, US Patent 2,985,589 (1961); D. M. Ruthven, Principles of Adsorption and Adsorption Processes (1984), p. 400. The runs come from Küsters et al. (1995) and Charton and Nicoud (1995), cited by the paper, not consulted.
- **Data:** Tables 1 and 2 as printed (tier 2); independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A simulated moving bed separates two components in a ring of fixed columns whose ports jump one column per switch, imitating a solid that moves. **In a model of the four runs printed by Mazzotti, Storti and Morbidelli (1997), with three columns per section and `20` mixed tanks per column (CHOSEN: the paper prints no plate count), the jumps lower seven of the eight product purities as much as removing 13 <!-- claim: loss_least_NP20 --> to 19 <!-- claim: loss_most_NP20 --> % of the tanks would; the eighth, the raffinate of run 3, rises slightly.** The comparison is a ring whose ports jump one tank at a time, the finest motion that these tanks allow. With one column per section run 1 loses 60 <!-- claim: loss_run1_S1_least --> to 62 <!-- claim: loss_run1_S1_most --> % of its `60` tanks per section in this count, with five columns 6 <!-- claim: loss_run1_S5_most --> %. For the same seven purities the count depends on what stands for the moving bed: against Fickian dispersion the loss is 11 <!-- claim: alt_loss_least_NP20 --> to 16 <!-- claim: alt_loss_most_NP20 --> %, while a cascade of equilibrium stages (page `J1.13`) needs 62 <!-- claim: stage_least --> to 104 <!-- claim: stage_most --> stages per section to match the `60` tanks.

- **Against theory and print.** For the raffinates of runs 2 and 3, at `10` and `20` tanks per column, the jumps change the purity by less than 0.1 <!-- claim: c11_ratio --> of the distance between the equilibrium theory and the printed purity. That is far too small to explain it.
- **The eighth purity.** The jumps raise the raffinate purity of run 3 by 0.052 <!-- claim: gain_run3_PR --> point at `20` tanks per column. Two numbers of tanks per section give this purity, 30 <!-- claim: tanks_run3_PR_low --> and 50 <!-- claim: tanks_run3_PR_high -->.
- **Columns per section, at `60` tanks.** Run 1's extract keeps 23.0 <!-- claim: c7_tanks_run1_PE_S1 --> tanks with one column per section, 45.1 <!-- claim: c7_tanks_run1_PE_S2 --> with two, 51.7 <!-- claim: c7_tanks_run1_PE_S3 --> with three and 56.3 <!-- claim: c7_tanks_run1_PE_S5 --> with five. Run X's raffinate behaves differently: 49 <!-- claim: tanks_runX_PR_S1 --> with one and 46 <!-- claim: tanks_runX_PR_S2 --> with two.
- **A rule that was missed.** At `15` tanks per column all eight shares were to lie between `81` and `91` %. 7 <!-- claim: c6_inside --> do. The raffinate of run 3 has no equivalent: its purity in the ring is above the largest value of the reference from `5` to `45` tanks per section.
- **Run X.** At the printed digits it lies outside the region at 1024 <!-- claim: c2_count --> of `1024` rounding corners, with 0.68 <!-- claim: c2_flow3_percent --> and 0.87 <!-- claim: c2_flow4_percent --> % more flow in sections 3 and 4 than the optimum. In the page's moving bed it gives 96.66 <!-- claim: x_PE --> and 97.28 <!-- claim: x_PR --> % (printed `~97` for both). One per cent on one input moves the purities by up to 3.3 <!-- claim: x_one_percent_PE --> and 4.0 <!-- claim: x_one_percent_PR --> points. On one isotherm constant it moves them by up to 1.0 <!-- claim: iso_one_percent_PE --> and 2.1 <!-- claim: iso_one_percent_PR --> points. This quantifies the paper's remark that the optimum is not robust. The paper guesses that "the main cause of disturbances may be related to uncertainties in the description of the competitive adsorption equilibrium" (p. 22); the page establishes no cause.
- **Run 2.** The printed pair (`93.8` and `43.0` %) needs a feed in which A has a share of 0.57 <!-- claim: c12_printed --> or more. It cannot both be averages over the products of a racemic feed at a cyclic steady state. The paper does not say whether that state was reached or how the products were sampled.
- **Runs 1 and 3.** Run 1 lies on the boundary within its rounding; the theory then allows a raffinate purity from 93.9 <!-- claim: eq_PR_run1_low --> to `100` %. Run 3's closed raffinate purity is 88.14 <!-- claim: eq_PR_run3 --> % (printed `95.0`). On the page's grid and at the printed digits, no common shift of all flow-rate ratios (a dead volume) brings both runs closer than 3.1 <!-- claim: c14_least_miss --> points.
- **Misprints.** Eqs. 49 and 50 (p. 21) print concentrations on the left where Eq. 32 (p. 10) has loadings. The patent's Example I prints a raffinate rate of "10 gallons/hr." (col. 16) where `1.0` closes the volume balance.
- **Limits.** Tanks in series stand for all mixing and mass-transfer resistance. Plate count, extra-column volume and the layout of the second unit are not printed; the flow rates follow from Eq. 7 with the printed ratios, column volumes and switch times. The reference of the tank count is a choice; the page repeats the count with a moving bed with Fickian dispersion and with a cascade of equilibrium stages. The verdict windows followed exploratory runs, except the one at `15` tanks per column.

## Corrections

- 2026-12-23: gave the bounds of `m1` and `m4` without the shift by `h`. For an isotherm with a linear term they hold for
  `m - h` (Eq. 35, p. 10); no number on the page is affected.
- 2026-12-23: printed the Fickian shares at 20 tanks per column as `84.0` to `89.3` % and run X's raffinate as `49.2` tanks. The
  last digit is not converged in the time step (`83.8` to `89.1` % and `49.0` tanks with four times as many steps); the text now
  gives `84` to `89` % and `49` tanks, the tables in R3 keep their decimals.
- 2026-12-23: the advice on dead volume gave neither the sign nor the size of the shift. For a dead volume `V_D` per column of
  volume `V`, spread over its tanks, all `m_j` shift by `-V_D / (V (1 - eps*))`, with `eps*` the overall void fraction of Eq. 7.
- 2026-12-23: wrote that neither Mazzotti et al. nor Ruthven (1984) says how close a switched bed comes to a moving one. Ruthven
  gives numbers for a periodic countercurrent adsorber (p. 396), and the question has a literature of its own (Hidajat, Ching and
  Ruthven, 1986, abstract read; Ruthven and Ching, 1989, a review not consulted).
- 2026-12-23: the description said that one to ten columns per section were computed for all four runs. Ten columns were run for
  runs 1 and 3 only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`Case`, the paper's region, the closed purities, `SwitchedRing`, `MovingBed`, `stage_cascade`, `Lab` with the equivalent tanks, and the studies with their defects as arguments), `test_model.py`, `data/` (the two tables and the check values, each with a provenance sidecar).
