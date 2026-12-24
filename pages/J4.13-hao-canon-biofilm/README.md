# J4.13: Hao, Heijnen and van Loosdrecht (2002): an anammox film, and the grid behind its best oxygen level

Hao, Heijnen and van Loosdrecht (2002) compute a biofilm of ammonium oxidisers, nitrite oxidisers and anammox organisms that removes ammonium without organic carbon, and ask how the best dissolved oxygen level (DO) depends on affinities, film thickness, density and load. The page rebuilds the calculation from the printed rates and constants, on the paper's ten grid points and on resolved grids, and against a route without cells.

- **Structures:** `S4` (transient profile over the depth), `S5` (the organisms move with the film), `S7` (film and liquid coupled)
- **Reference:** X. Hao, J. J. Heijnen and M. C. M. van Loosdrecht, Biotechnol. Bioeng. 77(3), 266-277 (2002), doi `10.1002/bit.10105` (journal page = PDF page + 265).
- **Data:** digitised curves of the paper's own calculations (Figs. 2, 3, 4, 6, 7, 8), its printed constants, and three computed tables. No measurements. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In Hao, Heijnen and van Loosdrecht's model the best oxygen level doubles from a film of `0.7 mm` to one of `1.5 mm`, and most of that rise comes from the ten grid points.** On the paper's points, eight equal cells and the two walls, the rebuilt model gives 0.59 <!-- claim: do8_0.7_printed --> and 1.21 <!-- claim: do8_1.5_printed --> g/m3 (Fig. 6: `0.60` and `1.20`). With the film surface resolved the same constants give 0.39 <!-- claim: do200_0.7_printed --> and 0.38 <!-- claim: do200_1.5_printed -->, and 0.32 <!-- claim: do200_0.7_refitted --> and 0.36 <!-- claim: do200_1.5_refitted --> after three constants are changed (this page's fit) so that the model follows the paper's other figures. On the paper's points oxygen crosses half a cell, one sixteenth of the film, before any organism uses it. Inside the model this matters: a resolved film of `1.5 mm` held at `1.2 g/m3` removes 19 <!-- claim: rem_12_printed --> % of the nitrogen, against 84 <!-- claim: rem_038_printed --> % at `0.38 g/m3`.

These are calculations compared with calculations. A liquid layer on a real film costs oxygen as well; the paper gives none, and a layer of about `60 µm` would bring the oxygen level of its design point, `1.3 g/m3`, back.

- **Load.** The rise of the best level with the load is not made by the grid: resolved, it keeps 0.49 <!-- claim: load_rise_printed --> (refitted 0.34 <!-- claim: load_rise_refitted -->) of its size on the paper's points.
- **Limits.**
  - The refitted set is a fit of three constants, not a statement about the program: Table AIII prints `0.003` and `0.06` per day, and Fig. 3b is still missed.
  - A liquid layer chosen for each thickness can reproduce Fig. 6 on the resolved grid. Fig. 3c speaks against it: its oxygen line reaches 0.60 <!-- claim: o2_at_surface --> g/m3 at the surface.
  - A film too thin for its load still gains from thickness: at half the density the resolved ratio is 1.47 <!-- claim: density_half -->.
- **Misprints and gaps in the paper.**
  - Table AI (p. 275) prints the nitrate of anammox growth as "1/1/14"; `1/1.14` (p. 268) closes the nitrogen balance.
  - Table AII (p. 276) prints K_O2^NH in the growth of nitrite oxidisers. It is possibly a misprint, because only K_O2^NO follows the figures.
  - The rate of anammox growth is `0.0027` per hour (`0.065` per day) in the text (p. 268) and `0.072` in Table AIII.
  - K_NO3, a liquid layer and the transport equations are not printed; the page's choices are varied.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (constants, finite volumes, collocation, scores), `make_film_cases.py` (writes `film-cases.csv` and `film-scores.csv`; about an hour of computing on one core), `test_model.py`, `data/` (digitised curves, printed constants, computed tables and check values, each with a provenance sidecar).
