# D3.11: Morud and Skogestad (1998): an ammonia converter that oscillates before it goes out

Morud and Skogestad (1998) explain the temperature oscillations of an industrial ammonia converter with three quenched beds and a feed-effluent preheater. The page solves their equations with pymrm, computes the pressure at which the ignited steady state starts to oscillate and the pressure at which it disappears, and shows how the distance between the two depends on the thermal dispersion of the beds, whether modelled or supplied by the grid.

**The pressure at which this converter's ignited (hot) state disappears, that is, goes out as a steady state, says little about where it starts to oscillate: the gap between the two depends on how much heat dispersion along the beds the model contains. With the printed inputs it starts to oscillate at 172.8 <!-- claim: x1_hopf --> bar (the paper: "about 172 bar") and disappears at 163.4 <!-- claim: x1_fold --> bar, a gap of 9.4 <!-- claim: x1_gap --> bar that closes at 2.08 <!-- claim: mult_no_margin --> times the printed dispersion. Without dispersion the gap is 37.3 <!-- claim: march_gap --> bar, and still 28.3 <!-- claim: fit_gap_x0 --> bar when one constant, the catalyst activity, is refitted to keep the oscillation pressure. The paper's ten cells per bed create this dispersion numerically, on purpose; with its cell equations as printed, 80 cells reduce it, for composition too, and widen the gap from 8.1 <!-- claim: cells10_gap --> to 30.3 <!-- claim: cells80_gap --> bar. The paper showed that oscillation comes first, because hotter feed at first cools the outlet and the preheater feeds this back; the extinction pressure and the size of the gap are computed here.**

## Finding

- With the printed dispersion the ignited state becomes unstable at 172.8 <!-- claim: x1_hopf --> bar (the paper: "about 172 bar", p. 891) and disappears at 163.4 <!-- claim: x1_fold --> bar, a margin of 9.4 <!-- claim: x1_gap --> bar. Without dispersion the two limits are 204.9 <!-- claim: march_hopf --> and 167.7 <!-- claim: march_fold --> bar; at 2.08 <!-- claim: mult_no_margin --> times the printed dispersion they coincide. These hold at the printed feed, flows, activity and preheater efficiency and with the chosen change of moles by the reaction; with constant total moles the first limit is 184.4 <!-- claim: moles_x1_hopf --> bar.
- Which limit moves depends on what is held fixed. With one constant, the activity factor, refitted to hold the first limit, the second one moves, and the margin without dispersion is still 28.3 <!-- claim: fit_gap_x0 --> bar.
- In the paper's ten-cell upwind scheme the grid supplies the dispersion, on purpose. With the rate at $c_j$, as Eq. 3 prints it, refining to 80 cells reduces the numerical dispersion of temperature and of composition, and the first limit moves from 175.2 <!-- claim: cells10_hopf --> to 197.9 <!-- claim: cells80_hopf --> bar.
- Side result, an inference: of three readings of the cell rate, the composition of the upstream cell is the one that gives the seven printed linear numbers and Fig. 6 together once five constants are refitted. Eq. 3 prints the cell's own.
- Misprints: the catalyst density divides the rate twice (Eq. 7 and the line below Eq. 9, p. 890), and with both divisions one steady state is left, the cold one; the unit of the dispersion coefficient in the symbol list (p. 889); the images of Figs. 9 and 10 are exchanged (p. 893).
- One window is missed and recorded: the margin without dispersion on 80 cells is 0.114 <!-- claim: c4_miss_x0 --> bar from the second route, against a window of a tenth of a bar. It is grid error: 0.441 <!-- claim: c4_miss_x0_n40 --> bar on 40 cells.

## Record

- **Structures:** `S4` (transient one-dimensional bed), `S10` (algebraic composition and preheater)
- **Reference:** J. C. Morud and S. Skogestad, AIChE J. 44(4), 888-895 (1998), doi `10.1002/aic.690440414` (journal page = PDF page + 887). The thesis of Morud (1995) and van Heerden (1953) are cited by the paper, not consulted.
- **Data:** points of Figs. 3, 5, 6 and 11, DIGITISED (tier 6): the authors' own simulations, not measurements; check values from a second code. Each file has a provenance sidecar. The plant recording of Fig. 1 is not used.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`
