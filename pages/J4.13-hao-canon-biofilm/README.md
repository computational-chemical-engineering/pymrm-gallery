# J4.13: Hao, Heijnen and van Loosdrecht (2002): an anammox film, and the grid behind its best oxygen level

Hao, Heijnen and van Loosdrecht (2002) compute a biofilm of ammonium oxidisers, nitrite oxidisers and anammox organisms that removes ammonium without organic carbon, and ask how the best dissolved oxygen level (DO) depends on affinities, film thickness, density and load. The page rebuilds the calculation from the printed rates and constants, on the paper's ten grid points and on resolved grids, and against a route without cells.

- **Structures:** `S4` (transient profile over the depth), `S5` (the organisms move with the film), `S7` (film and liquid coupled)
- **Reference:** X. Hao, J. J. Heijnen and M. C. M. van Loosdrecht, Biotechnol. Bioeng. 77(3), 266-277 (2002), doi `10.1002/bit.10105` (journal page = PDF page + 265).
- **Data:** digitised curves of the paper's own calculations (Figs. 2, 3, 4, 6, 7, 8), its printed constants, and three computed tables. No measurements. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A biofilm can turn the ammonium in waste water into nitrogen gas without organic carbon, provided that the dissolved oxygen in the
water is neither too low nor too high. Hao, Heijnen and van Loosdrecht (2002) calculated that the oxygen level with the highest
nitrogen removal rises from `0.6` to `1.2 g/m3` when the film grows from `0.7` to `1.5 mm`. **Rebuilt here from the printed rates and
constants, most of that rise comes from the ten grid points of the calculation: with the film surface resolved, the best level lies
between 0.3 <!-- claim: resolved_min --> and 0.4 <!-- claim: resolved_max --> g/m3 for both films.** On ten points oxygen has to diffuse through half a grid cell before any organism can use
it, and this loss grows with the thickness. This tests a calculation and gives no set point for a plant: before you use such a level,
refine the grid at the film surface and include the stagnant liquid layer, which the paper draws (Fig. 1) without a thickness.

| best oxygen level, g/m3 | paper, Fig. 6 | ten points | resolved | resolved, refitted |
|---|---|---|---|---|
| film of `0.7 mm` | `0.60` | 0.59 <!-- claim: do8_0.7_printed --> | 0.39 <!-- claim: do200_0.7_printed --> | 0.32 <!-- claim: do200_0.7_refitted --> |
| film of `1.5 mm` | `1.20` | 1.21 <!-- claim: do8_1.5_printed --> | 0.38 <!-- claim: do200_1.5_printed --> | 0.38 <!-- claim: do200_1.5_refitted --> |

Ten points: read from Fig. 3 as the centres of eight equal cells and the two walls. "Refitted": this page changed three constants to follow most of the paper's other figures. This says nothing about the authors' program.

- **Removal.** The paper finds that a film thicker than `0.7 mm` does not remove more nitrogen. The resolved films agree: 84 <!-- claim: rem_best_07 --> % at `0.7 mm` and 84 <!-- claim: rem_best_15 --> % at `1.5 mm`, each at its best level (printed constants).
- **Load.** A higher load needs more oxygen, as the paper says; from `25` to `200 m3/d` the rise of the resolved level in g/m3 is 0.49 <!-- claim: load_rise_printed --> of that on ten points (refitted 0.346 <!-- claim: load_rise_refitted -->).
- **Design point.** The paper proposes `1.3 g/m3` for `2 g N/(m2 d)` and at least `1 mm`. The best level of the resolved film is 1.31 <!-- claim: design_layer60_printed --> g/m3 behind a liquid layer of `60 µm` (printed constants).
- **Liquid layer.** A different layer for each thickness could produce Fig. 6. At `0.7 mm` Fig. 3c speaks against it: its oxygen line reaches 0.60 <!-- claim: o2_at_surface --> g/m3 at the surface, the level of the liquid.
- **Light films.** At half the density the page uses, with the printed constants, the resolved best level rises by a factor 1.47 <!-- claim: density_half --> from `0.7` to `1.5 mm`.
- **Planned windows.** Two hold for the printed set only: the oxygen in the outermost centre (`0.07` to `0.12 g/m3`; refitted up to 0.131 <!-- claim: oc_max_refitted -->) and the ratio behind one liquid layer (below `1.1`; refitted 1.15 <!-- claim: layer44_refitted -->).
- **Readings of the paper.** Table AI prints the nitrate of anammox growth as "1/1/14"; `1/1.14` (p. 268) closes the nitrogen balance. Table AII prints K_O2^NH in the growth of nitrite oxidisers, possibly a misprint for K_O2^NO. Anammox growth is `0.065` per day on p. 268, `0.072` in Table AIII (used here). Not printed and chosen here: the value of K_NO3, the thickness of the liquid layer, the transport equations.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, finite volumes, collocation, scores), `make_film_cases.py` (writes `film-cases.csv` and `film-scores.csv`; about an hour of computing on one core), `test_model.py`, `data/` (digitised curves, printed constants, computed tables and check values, each with a provenance sidecar).
