# D3.11: Morud and Skogestad (1998): an ammonia converter that oscillates before it goes out

Morud and Skogestad (1998) explain the temperature oscillations of an industrial ammonia converter with three quenched beds and a feed-effluent preheater. The page solves their equations with pymrm, computes the pressure below which the ignited steady state is unstable to small disturbances and the pressure at which it disappears, and shows how the distance between the two depends on the thermal dispersion of the beds, whether modelled or supplied by the grid.

**An ammonia converter that preheats its feed with its own effluent can oscillate in temperature while its hot steady state still exists, because hotter feed first cools the outlet and the preheater feeds this back (Morud and Skogestad, 1998). For their converter small disturbances grow into a cycle at pressures lower than 172.8 <!-- claim: x1_hopf --> bar (the paper: "about 172 bar"), and a larger one can start a swing above it: at 174 bar, with the beds 30 K colder at the start, the swing lasts; at 176.5 bar it dies out. The hot steady state itself disappears only at 163.4 <!-- claim: x1_fold --> bar, a value computed here, so finding that state does not prove stable operation. The gap of 9.4 <!-- claim: x1_gap --> bar between the two pressures depends strongly on the heat dispersion along the beds in the model: without dispersion it is 37.3 <!-- claim: march_gap --> bar. So compute the oscillation limit itself, state the dispersion with it, and test a larger disturbance by simulation.**

## Finding

- With the printed dispersion the ignited state becomes unstable to small disturbances at 172.8 <!-- claim: x1_hopf --> bar (the paper: "about 172 bar", p. 891) and disappears at 163.4 <!-- claim: x1_fold --> bar, a margin of 9.4 <!-- claim: x1_gap --> bar. Without dispersion the two limits are 204.9 <!-- claim: march_hopf --> and 167.7 <!-- claim: march_fold --> bar; at 2.08 <!-- claim: mult_no_margin --> times the printed dispersion they coincide. These hold at the printed feed, flows, activity and preheater efficiency and with the chosen change of moles by the reaction; with constant total moles the first limit is 184.4 <!-- claim: moles_x1_hopf --> bar.
- Which limit moves depends on what is held fixed. With one constant, the activity factor, refitted to hold the first limit, the second one moves, and the margin without dispersion is still 28.3 <!-- claim: fit_gap_x0 --> bar.
- Above the first limit a larger disturbance can still start a swing. At 174 bar the resolved model, started 30 K colder, settles into a cycle that swings by 122.5 <!-- claim: swing_cold30 --> K at the outlet (last 1500 s of 9000 s, 0.994 <!-- claim: swing_ratio30 --> times the window before; 124.9 <!-- claim: swing_cold30_fine --> K on a finer grid); started 10 K colder the swing decays (to 9.0 <!-- claim: swing_cold10 --> K). One direction of disturbance and one pressure: this does not locate the edge of that range.
- In the paper's ten-cell upwind scheme the grid supplies the dispersion, on purpose. With the rate at $c_j$, as Eq. 3 prints it, refining to 80 cells reduces the numerical dispersion of temperature and of composition, and the first limit moves from 175.2 <!-- claim: cells10_hopf --> to 197.9 <!-- claim: cells80_hopf --> bar.
- The printed seven linear numbers and Fig. 6 follow from the composition of the upstream cell in the rate, not from the cell's own as Eq. 3 prints it. The authors' program (`ammonia.f`, announced on p. 888, now at skoge.folk.ntnu.no/ammonia) uses the upstream one.
- Misprints: the catalyst density divides the rate twice (Eq. 7 and the line below Eq. 9, p. 890), and with both divisions one steady state is left, the cold one; the unit of the dispersion coefficient in the symbol list (p. 889); Eq. 4 prints the derivative of the temperature of cell i, for cell j (p. 889); the images of Figs. 9 and 10 are exchanged (p. 893).
- One window is missed and recorded: the margin without dispersion on 80 cells is 0.114 <!-- claim: c4_miss_x0 --> bar from the second route, against a window of a tenth of a bar. It is grid error: 0.441 <!-- claim: c4_miss_x0_n40 --> bar on 40 cells.

## Record

- **Structures:** `S4` (transient one-dimensional bed), `S10` (algebraic composition and preheater)
- **Reference:** J. C. Morud and S. Skogestad, AIChE J. 44(4), 888-895 (1998), doi `10.1002/aic.690440414` (journal page = PDF page + 887). The thesis of Morud (1995) and van Heerden (1953) are cited by the paper, not consulted.
- **Data:** points of Figs. 3, 5, 6 and 11, DIGITISED (tier 6): the authors' own simulations, not measurements; check values from a second code. Each file has a provenance sidecar. The plant recording of Fig. 1 is not used.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Corrections

- 2027-01-01: said "With the printed inputs it starts to oscillate at", with no condition on the size of the disturbance. The limit holds for small disturbances; at 174 bar the resolved model started 30 K colder ends in a lasting swing of 122.5 <!-- claim: swing_cold30 --> K.
- 2027-01-01: said "This is an inference from the numbers, not a statement of the paper." about the upstream composition in the rate, and listed among the unknowns "Which composition the authors' code used." The authors' program, announced on p. 888, is public, and its file `ammonia.f` uses the upstream composition, where the paper prints the cell's own.
- 2027-01-01: said "The paper showed that oscillation comes first". The paper credits the general point to Aris and Amundson (1958, p. 891) and names Stephens and Richards (1973, p. 889) for ammonia plants; it claims, to its knowledge, the first documented industrial case (p. 888).
