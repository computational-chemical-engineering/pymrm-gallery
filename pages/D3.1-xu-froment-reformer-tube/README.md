# D3.1: Steam methane reformer tube (Xu and Froment, 1989, Part II)

Xu and Froment (1989) simulated the tube of an industrial steam reformer, in which methane and
steam react over catalyst rings heated through the wall, and concluded that the heat flux is
the main limit on the conversion. **In this page's rebuild of their model the exit conversion
does follow the heat: at the 232 <!-- claim: F3_duty_kW --> kW per tube that the page reads
from their profiles, one percent
more heat raises the conversion at the end of the heated length about 122 <!-- claim: R4_flux_heat_over_activity --> times as much as one percent more
catalyst activity when the wall flux is imposed, and about 42 <!-- claim: R4_Tw_heat_over_activity --> times as much when the outer wall
temperature is imposed and the extra heat comes from a hotter wall.** The ratio stays above ten for catalyst activities from
0.5 to 2.246 times the reference value of the kinetics and in every other sweep of the page;
for a catalyst a hundred times less active it does not. The paper does not print the activity,
the equilibrium constants or the furnace model, so these are choices of this page; the reaction
rates drawn in its Fig. 4 are about twice those at the activity used here, and a more active
catalyst makes the ratio of the response to heat over the response to activity larger. Every
comparison is with the authors' own simulation, not with plant data.

- **Structures:** `S2` (axial march), `S3` (pellet boundary-value problem), `S8` (nested coupling)
- **Reference:** Xu & Froment (1989), AIChE J 35(1) 97-103, doi:10.1002/aic.690350110;
  kinetics from Part I through page `C2.1`
- **Reprint:** Froment, De Wilde and Bischoff (2011), Example 11.9.1.A, pp. 604 to 613: one entry of the input table
- **Runtime:** see `meta.yaml` `runtime_seconds` (tube runs in a process pool)
- **Files:** `index.py` (the page, paired with `index.ipynb`), `model.py` (`Case`, `Pellet`,
  `Tube`, `run_tube`), `test_model.py`

## Agreement

There are no plant data: every comparison is with the authors' simulation, digitised. The
ratio of the elasticities e_a/e_Q at the end of heating is 0.0082 <!-- claim: R4_flux_ratio -->
under imposed flux and 0.0236 <!-- claim: R4_Tw_ratio --> under imposed wall temperature;
over the robustness sweeps the largest is 0.0134 <!-- claim: R4_sweep_max_ratio --> under
imposed flux and 0.0383 <!-- claim: R4_Tw_sweep_max_ratio --> under imposed wall temperature.

At 11.12 m the base tube gives a conversion 0.0149 <!-- claim: R3_x_minus_fig3_1112 --> above and a gas
temperature that differs by -11.0 <!-- claim: R3_T_minus_fig3_1112 --> K from the authors' Fig. 3, with that figure's conversion
axis read as (x + ζ)/(1 + ζ) (ζ is the feed's CO2/CH4 ratio). The paper labels the axis x/(1 + ζ); the page
gives the reasons for its reading, the evidence against it, and what the other readings would give: both, the label included, fit this exit state better than the page's reading.

## Corrections

- 2026-12-23: the page said "Table 2 does not close." It closes when the equivalent CH4 feed is read as the feed
  after the higher hydrocarbons have reacted with steam to CH4, CO2 and H2, a step that Part II does not describe,
  and when the CH4 entry is `81.4` vol. %, as in the 2011 reprint. The element balances then give
  CO2/CH4 = 0.0559 <!-- claim: T2_closed_CO2_CH4 -->, H2O/CH4 = 3.3575 <!-- claim: T2_closed_H2O_CH4 --> and
  H2/CH4 = 0.1222 <!-- claim: T2_closed_H2_CH4 -->, against "0.056", "3.358" and "0.122" printed.
  With the `81.5` of Part II they give 0.0571 <!-- claim: T2_closed_CO2_CH4_815 -->, 3.3552 <!-- claim: T2_closed_H2O_CH4_815 --> and 0.1268 <!-- claim: T2_closed_H2_CH4_815 -->.
- 2026-12-23: the page said "Fig. 3's axis, labelled x/(1+ζ), is read as x", and from that gave a duty of
  238.02 kW, an unexplained enthalpy excess near the inlet and a difference in x of +0.0036 at 11.12 m. Both curves start
  near 0.057 at z = 0, where nothing has reacted. Read as (x + ζ)/(1 + ζ), the duty is
  231.81 <!-- claim: F3_duty_kW --> kW and the difference +0.0149 <!-- claim: R3_x_minus_fig3_1112 -->, about five
  reading errors.
- 2026-12-23: the page gave Wilke's mixture rule over Fuller binaries as part of the published model. It is this
  page's choice; Part II (p. 99) uses Wilke-Chang binaries and eq. 3.2.c-7 of Froment and Bischoff (1979).
- 2026-12-23: the page called a tube that leaves the heated length at 1099.5 K "the hottest tube this page solves". The
  same case with 10 % more heat is hotter; at a = 0.005, a run behind the a = 0.01 ratio, the gas reaches 1122 <!-- claim: R4_low_T_max --> K.
- 2026-12-26: the page said that the band of eta1 at the fresh-catalyst activity "which does not contain" Fig. 6's
  value, testing the other activity with the reading error and this one without it. The lower end of that band, at the
  paper's cut of the rate near the surface, is 0.0198 <!-- claim: R2_eta1_band_fresh_min -->, and it and eta3 agree with
  Fig. 6 within its reading error (claim `R2_fresh_low_gap_fig6`).
- 2026-12-26: the page said that its choices moved eta by "(ε_s, T, activity, the 0.08 mm cut)". Reading ρ_s as the
  skeletal density multiplies the diffusivity and the rate per volume by the same factor, so eta does not change; in the
  tube it lowers the catalyst mass.
- 2026-12-26: the page tabulated "a_v ring/slab, lateral faces only" and "a_v ring/slab, lateral and end faces" beside
  the paper's factor. That factor is the slab's external surface per volume over the ring's. The rows now give
  slab over ring: exactly 1 with the lateral faces, below 1 with lateral and end faces.
- 2026-12-26: the page said "C2.1 finds that its equilibrium correlation is not in the paper and that the activity level of the industrial catalyst is not stated". C2.1
  says nothing on the activity of the industrial catalyst. It gives three activity levels, which enter here as choice A1.
- 2026-12-26: the page said "Every number above is registered here." The numbers that carry the message and the main
  comparisons are registered; the sweep table and the runs with other readings of Fig. 3's axis are printed by the code.
- 2026-12-26: the sidecar of the methane Shomate row put its use up to about 1060 K. The tube at the lowest activity
  reaches 1122 <!-- claim: R4_low_T_max --> K.
- 2026-12-26: the page said "so these are choices of this page" without the bound that Fig. 4 gives: its intrinsic
  r_CH4 is about twice that of the page's tube at the page's activity (claim `R3_fig4_ratio_min`).
- 2026-12-26: the page said "The simulation used 5.168 kmol/h and the printed" ratios. Fig. 7 gives a composition, so it
  fits the printed ratios and says nothing about the total flow.
- 2026-12-26: the page said "under a fixed flux, energy forces the" conversion. Under a fixed flux every catalyst receives
  the same heat, so the activity changes only the split between conversion and temperature; under a fixed wall
  temperature it also changes the heat taken up.
- 2026-12-26: the page said "The page tests that statement inside a rebuild of the model" of the paper's "per unit weight
  of catalyst". The test changes the heat at a fixed feed and catalyst mass; with more catalyst under the same heat the
  conversion rises.
- 2026-12-26: the page said "The same numbers come from an independent scipy route". The check values cover test case B,
  its elasticities, the pellet and the equilibrium tube, not the ratios of the opening.
- 2026-12-26: the Reuse advice gave no limits of the rate law. Part I's runs are at lower temperature and pressure than
  the tube, and the feed must contain some hydrogen.
