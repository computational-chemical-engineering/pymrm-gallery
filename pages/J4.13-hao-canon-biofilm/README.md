# J4.13: Hao, Heijnen and van Loosdrecht (2002): an anammox film, and the grid behind its best oxygen level

Hao, Heijnen and van Loosdrecht (2002) compute a biofilm of ammonium oxidisers, nitrite oxidisers and anammox organisms that removes ammonium without organic carbon, and ask how nitrogen removal and the dissolved oxygen level (DO) that suits it best depend on affinities, film thickness, density and load. The page rebuilds the calculation from the printed rates and constants, on the paper's ten grid points and on resolved grids, and against a route without cells.

- **Structures:** `S4` (transient profile over the depth), `S5` (the organisms move with the film), `S7` (film and liquid coupled)
- **Reference:** X. Hao, J. J. Heijnen and M. C. M. van Loosdrecht, Biotechnol. Bioeng. 77(3), 266-277 (2002), doi `10.1002/bit.10105` (journal page = PDF page + 265).
- **Data:** digitised curves of the paper's own calculations (Figs. 2, 3, 4, 6, 7, 8), its printed constants, and three computed tables. No measurements. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

A biofilm can turn the ammonium in waste water into nitrogen gas without organic carbon, provided that the dissolved oxygen in the
water is neither too low nor too high. Hao, Heijnen and van Loosdrecht (2002) calculated that the oxygen level with the highest
nitrogen removal rises from `0.6` to `1.2 g/m3` when the film grows from `0.7` to `1.5 mm`. **Rebuilt here from the printed rates and
constants, most of that rise comes from the ten grid points of the calculation: with small grid cells at the film surface, at the
paper's standard density and load (`1.23 g N` per m2 of film per day) and without a liquid layer on the film, the best level lies between 0.3 <!-- claim: resolved_min --> and
0.4 <!-- claim: resolved_max --> g/m3 for both films.** On ten points oxygen has to diffuse through half a grid cell before any organism in the film can use
it, and this loss grows with the thickness. This tests a calculation and gives no set point for a plant: before you use such a level,
refine the grid at the film surface and include the stagnant liquid layer, which raises the level and which the paper draws (Fig. 1) without a thickness.

| best oxygen level, g/m3 | paper, Fig. 6 | ten points | fine grid | fine grid, refitted |
|---|---|---|---|---|
| film of `0.7 mm` | `0.60` | 0.59 <!-- claim: do8_0.7_printed --> | 0.39 <!-- claim: do200_0.7_printed --> | 0.32 <!-- claim: do200_0.7_refitted --> |
| film of `1.5 mm` | `1.20` | 1.21 <!-- claim: do8_1.5_printed --> | 0.39 <!-- claim: do200_1.5_printed --> | 0.38 <!-- claim: do200_1.5_refitted --> |

No liquid layer. Ten points: eight equal cells and the two walls, as read from Fig. 3. Refitted: three constants changed by this page to follow most of the other figures; no statement about the authors' program. Below: printed constants, fine grid.

- **Removal.** At the standard load a film thicker than `0.7 mm` does not remove more nitrogen, as the paper finds; here 84 <!-- claim: rem_best_07 --> % at `0.7 mm` and 84 <!-- claim: rem_best_15 --> % at `1.5 mm`, each at its best level. At a higher load a thicker film does remove more, as the paper infers (p. 273).
- **Load.** A higher load needs more oxygen, as the paper finds; over the loads of Fig. 8, at `0.7 mm`, the rise is 0.49 <!-- claim: load_rise_printed --> of that on ten points.
- **Design point.** For `2 g N/(m2 d)` and at least `1 mm` the paper proposes `1.3 g/m3`. The best level at `1 mm` is 0.57 <!-- claim: design_DO_printed --> g/m3 without a liquid layer and 1.31 <!-- claim: design_layer60_printed --> behind one of `60 µm`.
- **Liquid layer.** A different layer on each film could also produce Fig. 6. At `0.7 mm` Fig. 3c speaks against it: there oxygen at the film surface is 0.60 <!-- claim: o2_at_surface --> g/m3, the level of the liquid. The other films have no printed profile.
- **Light films and high loads.** Where a film of `0.7 mm` is too thin for its load, the best level still rises from `0.7` to `1.5 mm` on the fine grid: by a factor 1.47 <!-- claim: density_half --> at half the paper's density, and from 0.66 <!-- claim: high_07 --> to 1.17 <!-- claim: high_15 --> g/m3 at `4.94 g N/(m2 d)`, the highest load of Fig. 8. On ten points that last rise is about six times as large.
- **Misprints and choices** (K_NO3, the transport equations) are listed in the notebook.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, finite volumes, collocation, scores), `make_film_cases.py` (writes `film-cases.csv` and `film-scores.csv`; about an hour of computing on one core), `test_model.py`, `data/` (digitised curves, printed constants, computed tables and check values, each with a provenance sidecar).
