# B1.9: Wakao and Smith (1962): the random-pore diffusivity on its own pellets and on a random grain network

Wakao and Smith predict the effective diffusivity of a pellet with macropores and micropores from three parallel paths (macropores, micropores, both in series) and test it on helium-nitrogen fluxes through five alumina pellets. The page recomputes the test from the printed tables, asks which choices of the formula the data need, and solves the composition in a three-dimensional random network of macropore and powder grains to show what the formula assumes.

- **Structures:** `S3` (steady counter-diffusion through the pellet), `S6` (a steady problem with one operator per axis: the grain network)
- **Reference:** N. Wakao and J. M. Smith, Chem. Eng. Sci. 17, 825-834 (1962), doi `10.1016/0009-2509(62)87015-8` (journal page = PDF page + 824). The plane family, the grain network, the bounds and the scores are the page's own.
- **Data:** Tables 1 and 2 of the paper (tier 2, printed numbers): pellet properties, 22 measured runs and the authors' calculated columns; check values from a second route. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The formula predicts the `22` measured fluxes, which span a factor 38 <!-- claim: span -->, with an rms of ln(calculated/observed) of 0.102 <!-- claim: rms_ws --> (calculated over observed 0.816 <!-- claim: ws_min --> to 1.189 <!-- claim: ws_max -->). No constant was fitted for the macropores; the micropore Knudsen diffusivity was read by the authors from their own fluxes (p. 830), and the adsorption radius gives nearly the same score. At that micropore diffusivity the best power of the macroporosity is 2.034 <!-- claim: best_m --> (paper: `2`), and without the series path the two densest pellets, D and E, come out at 0.733 <!-- claim: mean_noseries_D --> and 0.758 <!-- claim: mean_noseries_E --> of the measured flux. The formula is not the diffusivity of a random grain network: it takes the composition as uniform on every plane of grains, which is what the authors' stated assumption of independent paths (p. 827) amounts to. With the composition solved in the same random network, 0.357 <!-- claim: net_ratio_min --> to 0.886 <!-- claim: net_ratio_max --> of the formula passes and the rms is 0.499 <!-- claim: net_rms -->. In run D1 (pellet D, `1.05 atm`) an upper bound for resolved random cubes of the same porosity and diffusivities is below the measured flux in 6 <!-- claim: c15_below --> of `6` samples, 0.718 <!-- claim: c15_smallest --> to 0.782 <!-- claim: c15_largest --> of it. The macropores of that pressed pellet conduct better than such random cubes do.**

- **Limits of the evidence.**
  - The size of the series term is fixed only to about a factor 2: half of it scores 0.133 <!-- claim: half -->, inside the rounding range of the formula (0.079 <!-- claim: c5_ws_min --> to 0.137 <!-- claim: c5_ws_max_value -->); twice the term scores 0.201 <!-- claim: double -->.
  - The need for a series path rests on the micropore diffusivity. Without the path, a value 1.68 <!-- claim: noseries_Dki_factor --> times larger would score 0.101 <!-- claim: noseries_Dki_rms -->, but it does not agree with the radius from adsorption.
  - "Random cubes" means a cubic lattice, one length scale and one constant diffusivity per grain. The bounds are computed for run D1 alone, the run where the formula is furthest below the data. In the sample with the highest bound the verdict would flip between a macroporosity of `0.20` and `0.21`; the printed value is `0.18`.
  - The paper prints no error estimate for the rates.
- **Two statements of the paper, with their range.** Micropore and series paths together are 10 per cent or less of the total for pellet B (p. 831) up to 4.41 <!-- claim: c9_P_value --> atm; the macropore path is the smallest for pellet E (p. 831) from 3.68 <!-- claim: c10_P_value --> atm upwards.
- **Entries of Table 2 that do not fit** (none touches a measured rate). Run C1: total `0.0584` and micropore part `0.00132`; run C2: the total; run B2: ratio `2.54`, its rates give 2.476 <!-- claim: b2_ratio -->; pellet D: the calculated columns do not follow from the porosities of Table 1.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the formula, its scores, the 1-D pellet, the grain network and the bounds, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Tables 1 and 2 and the check values, each with a provenance sidecar).
