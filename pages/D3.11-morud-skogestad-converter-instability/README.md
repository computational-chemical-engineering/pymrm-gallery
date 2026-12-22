# D3.11: Morud and Skogestad (1998): an ammonia converter that oscillates before it goes out

Morud and Skogestad (1998) explain the temperature oscillations of an industrial ammonia converter with three quenched beds and a feed-effluent preheater. The page solves their equations with pymrm, computes the pressure at which the ignited steady state starts to oscillate and the pressure at which it disappears, and shows how the distance between the two depends on the thermal dispersion of the beds, whether modelled or supplied by the grid.

## Finding

- With the printed dispersion the ignited state starts to oscillate at 172.8 <!-- claim: x1_hopf --> bar (the paper: "about 172 bar", p. 891) and disappears at 163.4 <!-- claim: x1_fold --> bar. Without dispersion the two limits are 204.9 <!-- claim: march_hopf --> and 167.7 <!-- claim: march_fold --> bar; at 2.08 <!-- claim: mult_no_margin --> times the printed dispersion they coincide. These hold at the printed feed, flows and preheater efficiency.
- In the paper's ten-cell upwind scheme the grid supplies the dispersion, as the paper says. Refined to 80 cells without adding it back, the first limit moves from 175.2 <!-- claim: cells10_hopf --> to 197.9 <!-- claim: cells80_hopf --> bar.
- With the activity factor refitted to hold the first limit, the margin without dispersion is still 28.3 <!-- claim: fit_gap_x0 --> bar, against 9.4 <!-- claim: x1_gap --> bar with the printed values.
- Side result, an inference: the seven printed numbers of the linear analysis follow from the rate at the upstream composition, not from Eq. 3 as printed.
- Misprints: the catalyst density divides the rate twice (Eq. 7 and the line below Eq. 9, p. 890), and with both divisions one steady state is left, the cold one; the unit of the dispersion coefficient in the symbol list (p. 889); the images of Figs. 9 and 10 are exchanged (p. 893).
- Two windows are missed and recorded: the margin without dispersion on 80 cells, 0.114 <!-- claim: c4_miss_x0 --> bar from the second route against a window of a tenth of a bar, and the late troughs of Fig. 3, of which 2 <!-- claim: c9_troughs_inside --> of the five digitised ones meet the window of three kelvin. The digitised troughs are read too high (sidecar).

## Record

- **Structures:** `S4` (transient one-dimensional bed), `S10` (algebraic composition and preheater)
- **Reference:** J. C. Morud and S. Skogestad, AIChE J. 44(4), 888-895 (1998), doi `10.1002/aic.690440414` (journal page = PDF page + 887). The thesis of Morud (1995) and van Heerden (1953) are cited by the paper, not consulted.
- **Data:** points of Figs. 3, 5, 6 and 11, DIGITISED (tier 6): the authors' own simulations, not measurements; check values from a second code. Each file has a provenance sidecar. The plant recording of Fig. 1 is not used.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`
