# A1.1: Ergun, Kozeny–Carman, Darcy–Forchheimer and the Eisfeld wall correction

One page, four correlations, one dataset: the markers of Ergun's Figure 7.

**Ergun's equation for the pressure drop of a packed bed, with its constants 150
(viscous) and 1.75 (inertial), describes 172 <!-- claim: n_markers_not_fitted_panels --> measurements by Burke & Plummer and by
Morcom to 8.1 % <!-- claim: ergun_rms_not_fitted_panels --> rms, although by our reading of the paper it was not fitted to them.
This is the average for N_Re/(1 − ε), the particle Reynolds number divided by the solid fraction, between 7.4 <!-- claim: not_fitted_panels_x_min --> and
1820 <!-- claim: not_fitted_panels_x_max -->, without the mixtures and the beds narrower than ten particle diameters that
Ergun left out of Burke & Plummer's data; for the 23 <!-- claim: n_not_fitted_above_600 --> markers above 600 it is 12.0 % <!-- claim: ergun_rms_above_600 -->, and the equation lies on average
7.4 % <!-- claim: ergun_bias_above_600 --> above them. Refitting the two constants to those points
gives 152.4 <!-- claim: k1_refit_not_fitted_panels --> and 1.68 <!-- claim: k2_refit_not_fitted_panels -->. The Kozeny–Carman equation, which has no inertial term, is within
10 % of Ergun's only for N_Re/(1 − ε) between 7.8 <!-- claim: kc_within_10pct_lo --> and 28.6 <!-- claim: kc_within_10pct_hi -->; at 1000 its difference is
-90.5 % <!-- claim: kc_vs_ergun_x1000 -->. The Eisfeld–Schnitzlein equation, which adds the effect of the tube wall, has for
spheres in a bed without walls a viscous constant that differs by +2.7 % <!-- claim: eis_viscous_vs_ergun --> from Ergun's and an
inertial constant that differs by -24.5 % <!-- claim: eis_inertial_vs_ergun -->.**

From Ergun, S., *Fluid flow through packed columns*, **Chem. Eng. Prog.**
48(2) 89–94 (1952), with the wall correction from Eisfeld, B. and Schnitzlein,
K., **Chem. Eng. Sci.** 56(14) 4321–4329 (2001),
[doi:10.1016/S0009-2509(00)00533-9](https://doi.org/10.1016/S0009-2509(00)00533-9).

This directory covers catalog entries **`A1.1`, `A1.2`, `A1.3` and `A1.4`**, which
is what `docs/catalog-A-foundations.md` asks for: *"One page overlaying Ergun,
Kozeny–Carman, Forchheimer, and the Eisfeld wall correction against a single Δp
dataset, with the wall-effect regime highlighted, is far more useful than four
pages."*

## Status: ready, the figure digitisation was reviewed and approved

The maintainer reviewed the numbered overlays on 2026-08-02: the ringed centres
are on real markers, including in the dense chain where markers merge into the
drawn eq. (14b) line, and nothing was picked up off the line, the graph paper or
the panel labels. A few markers per panel were missed. That is recorded as a
**stated limitation of the dataset**: `limitations.recall` in
`data/ergun-1952-fig7-markers.meta.yaml`, because it is a recall limitation:
it costs precision and distorts counts, and does not move the fitted constants
so long as the misses are scattered, which is what was reported.

## Contents

| file | what it is |
| --- | --- |
| `index.py`, `index.ipynb` | the page, as a jupytext pair; edit `index.py`. Runs in about 4 s |
| `data/ergun-1952-fig7-markers.csv` | **244** markers from Ergun's Figure 7, three panels |
| `data/ergun-1952-fig5-present-markers.csv` | 74 markers from Figure 5's top panel: the *same* runs, other ordinate, digitised independently as a cross-check |
| `data/ergun-1952-parameters.csv` | Ergun's constants, and the measured level of the line he labels "Kozeny–Carman" |
| `data/eisfeld-2001-wall-correction.csv` | Eisfeld & Schnitzlein Tables 2 and 3 |
| `data/eisfeld-2001-table1-sources.csv` | their Table 1 rows for the sources Ergun plotted; this is where D/dₚ comes from |
| `meta.yaml` | page metadata |

Every CSV has a `.meta.yaml` provenance sidecar. Read
`ergun-1952-fig7-markers.meta.yaml` before reusing the marker file.

## Three things to know before reusing this

**The paper has no text layer at all.** `pdftotext` returns four bytes for four
pages, and there are no tables anywhere in it. Every number on this page was read
off a 600 dpi render, and the dataset was digitised from figures.

**The refit is not circular.** Ergun's constants were least-squares fitted to
his own runs and to data he had presented earlier; of Figure 7 only the
72 <!-- claim: n_markers_fitted_panel --> markers of the top panel belong to that set. The other 172 <!-- claim: n_markers_not_fitted_panels --> are an
independent test. That they were not fitted is our reading of journal pages 91 and 92: Morcom's tablets, cylinders and nodules are not in the list of fitted materials, and his spheres and Burke & Plummer's data are only "also shown" after the constants are obtained.
Neither is circular as long as the extraction cannot be reading his drawn line
instead of his markers. It cannot: detection keys on the enclosed *white
interior* of an open circle, a line has none, and the half of the top panel that
contains the printed line and no markers returns zero points. That test is
repeated on the page from the CSV itself.

**"Least squares" needs a weight here.** f_v spans a factor of
20.5 <!-- claim: fv_range_factor -->, so an unweighted fit in Ergun's linear coordinates is dominated by the
high-Reynolds points and returns k₁ = 168.5 <!-- claim: k1_unweighted --> (+12 % <!-- claim: k1_unweighted_relative_error -->). The page quotes the fit with
equal *relative* weight, k₁ = 151.9 <!-- claim: k1_refit_all_points -->, and prints both because the result
depends on the choice; Ergun does not say whether he weighted.

## Headline results

Throughout, x = N_Re / (1 − ε), the Reynolds number on Ergun's axis, with
N_Re = Re_dp = G dₚ / μ.

| | |
| --- | --- |
| refit of k₁, k₂ from Ergun's own figure | **151.9 <!-- claim: k1_refit_all_points --> and 1.697 <!-- claim: k2_refit_all_points -->** vs his printed 150 and 1.75 |
| refit of the two panels that, by our reading, he did not fit | 152.4 <!-- claim: k1_refit_not_fitted_panels --> and 1.685 <!-- claim: k2_refit_not_fitted_panels -->; his printed equation describes them to 8.1 % <!-- claim: ergun_rms_not_fitted_panels --> rms |
| per-panel refit (3 sources, 3 calibrations) | k₁ = 146.6 <!-- claim: k1_panel_present_investigation --> / 154.6 <!-- claim: k1_panel_burke_plummer --> / 151.0 <!-- claim: k1_panel_morcom -->, ±2.7 % <!-- claim: k1_panel_spread -->; k₂ = 1.88 <!-- claim: k2_panel_present_investigation --> / 1.73 <!-- claim: k2_panel_burke_plummer --> / 1.64 <!-- claim: k2_panel_morcom -->, ±7.0 % <!-- claim: k2_panel_spread --> |
| Ergun's eq. vs the 244 <!-- claim: n_markers --> points | bias +0.35 % <!-- claim: ergun_bias_on_own_data -->, mean abs 5.16 % <!-- claim: ergun_mean_abs_dev_on_own_data -->, rms 7.13 % <!-- claim: ergun_rms_on_own_data --> |
| scatter about Ergun's line by panel | Morcom 10.2 % <!-- claim: ergun_rms_morcom -->, Burke and Plummer 5.1 % <!-- claim: ergun_rms_burke_plummer -->, his own runs 3.9 % <!-- claim: ergun_rms_present_investigation --> |
| Fig. 5 ⇄ Fig. 7 cross-check | 1.029 <!-- claim: fig5_fig7_cross_check_ratio --> on binned median f_v, no trend beyond its standard error |
| the line he calls "Kozeny–Carman" | f_v = 149.2 ± 0.5, i.e. 0.995 <!-- claim: kozeny_carman_line_over_k1 --> of his 150, not Carman's 180 (0.829 <!-- claim: kozeny_carman_line_over_carman -->) |
| Kozeny–Carman vs Ergun | +7.5 % <!-- claim: kc_vs_ergun_x10 --> at x = 10, -44.6 % <!-- claim: kc_vs_ergun_x100 --> at 100, -90.5 % <!-- claim: kc_vs_ergun_x1000 --> at 1000; +20 % <!-- claim: kc_vs_ergun_creeping --> as x → 0 |
| Eisfeld (spheres, no wall) vs Ergun | +2.7 % <!-- claim: eis_viscous_vs_ergun --> viscous, **-24.5 % <!-- claim: eis_inertial_vs_ergun --> inertial** |
| the same at D/dₚ = 10 and the voidage of the worked examples | +26.7 % <!-- claim: eis_r10_viscous_vs_ergun --> viscous, -18.3 % <!-- claim: eis_r10_inertial_vs_ergun --> inertial |
| the same for Eisfeld's cylinders, no wall | +26.7 % <!-- claim: eis_cyl_viscous_vs_ergun --> viscous, -3.6 % <!-- claim: eis_cyl_inertial_vs_ergun --> inertial |
| Ergun's σ in Eisfeld & Schnitzlein's definition | 6.9 % <!-- claim: ergun_sigma_eisfeld_def --> on Figure 7; they find 19.1 % <!-- claim: sigma_ergun_other_labs --> on their spheres and 19.8 % <!-- claim: sigma_ergun_all_shapes --> on all shapes |
| Eisfeld at D/dₚ = 5, vs Ergun | +46.0 % <!-- claim: eis_r5_vs_ergun_x10 --> on f_v at x = 10, -11.2 % <!-- claim: eis_r5_vs_ergun_x1000 --> at x = 1000 |
| the wall correction itself, D/dₚ = 1.624 | +178 % <!-- claim: wall_corr_smallest_x3 --> at x = 3, -24.5 % <!-- claim: wall_corr_smallest_x30000 --> at x = 30000, it changes sign |
| compressible bed, 2 m, G = 1 kg/(m² s) | Δp 6.29 kPa <!-- claim: bed_dp_kpa_ergun --> (Ergun); the wall at D/dₚ = 5 adds 22.4 % <!-- claim: wall_dp_effect_G1 --> to Eisfeld's infinite-bed value |

## Corrections

- 2026-12-28: said that `bed_K` and `outlet_pressure` take "any $(A, B)$ pair, including a Forchheimer $(A,B)$ fitted to a
  bed of your own". The fit described on the page gives 1/K and β, which are not A and B; passed as they are they gave `nan`, or a wrong pressure at a very small flow. The new
  function `coeffs_from_permeability` converts them, and `outlet_pressure` raises an error when no outlet pressure exists.
- 2026-12-28: the advice on which equation to use left out conditions: the kind of particle, the Reynolds range and the wall effect that is
  left above D/dₚ = 10 for Ergun's equation, the constant for creeping flow, and the mean pressure and the kind of error for the
  Darcy–Forchheimer fit. It gave the span of Eisfeld & Schnitzlein's whole database as "Valid for" for each set of constants.
- 2026-12-22: said that "Ergun's constants were least-squares fitted to these very points".
  Only the 72 <!-- claim: n_markers_fitted_panel --> markers of his own runs belong to the data the paper says it fitted.
  The 172 <!-- claim: n_markers_not_fitted_panels --> of Burke & Plummer and Morcom were added to the figure after the fit
  (journal pages 91 and 92; this is our reading of the text), so
  they test the constants.
- 2026-12-22: called Eisfeld & Schnitzlein's rms for Ergun's equation "the honest error bar to
  carry into a design", gave it as their value over all 2391 points from other laboratories, and
  called its ratio to the rms on Figure 7 "the price of extrapolating a fit". The 19.1 % <!-- claim: sigma_ergun_other_labs --> is their value for spheres; over all shapes it is
  19.8 % <!-- claim: sigma_ergun_all_shapes -->. Their database includes beds down to D/dₚ = 1.624 and 427 <!-- claim: eisfeld_points_from_ergun_sources --> points
  from sources that Ergun used or plotted, so the ratio does not measure one effect.
- 2026-12-22: said that the rms on this page is "directly comparable with their numbers".
  The page's rms divides by the measured value and Eisfeld & Schnitzlein's σ by the
  computed one. For Kozeny–Carman the two are 50.2 % <!-- claim: kc_rms_on_own_data --> and 299 % <!-- claim: kc_sigma_eisfeld_def -->; for Ergun's equation they are
  7.13 % <!-- claim: ergun_rms_on_own_data --> and 6.89 % <!-- claim: ergun_sigma_eisfeld_def -->.
- 2026-12-22: said "Any of these correlations with a guessed $\epsilon$ is worse than the poorest of them
  with a measured one". It is not: a voidage 5 % low moves the viscous term by +24.5 % <!-- claim: viscous_factor_eps_5pct_low -->,
  while Kozeny–Carman differs from Ergun by -90.5 % <!-- claim: kc_vs_ergun_x1000 --> at x = 1000.
- 2026-12-22: said that "f_v spans two and a half decades" and that Eisfeld & Schnitzlein's database is
  "fifty times larger". f_v spans a factor of 20.5 <!-- claim: fv_range_factor -->, a little more than one decade, and their
  database is about ten times larger than the 244 <!-- claim: n_markers --> markers.
- 2026-12-22: said that Ergun and Eisfeld & Schnitzlein, "the two most-used correlations in the field", disagree about "the turbulent constant, not the famous 150". That holds only for spheres in a bed without walls; at D/dₚ = 10 and for cylinders the viscous constants differ by a quarter as well. "Most-used" had no source.
- 2026-12-22: said that Ergun dropped "exactly that range" from Burke & Plummer's data, and read the scatter of Morcom's panel as a wall effect. Ergun's cut is at ten particle diameters; the nodules, at 10.6 <!-- claim: morcom_noncyl_Dp_max -->, are above it and scatter most.
- 2026-12-22: called the level of the "Kozeny–Carman" line in Figure 6 a "correction to the folklore". Ergun himself says that the figure shows the asymptotes of his curve (journal page 92).
- 2026-11-02: said that at D/dₚ = 5 the wall "lowers the inertial coefficient by
  8 %" and that the wall's two effects nearly cancel in the compressible-bed
  example. The inertial coefficient rises by 10.3 % <!-- claim: wall_r5_inertial_coeff_change -->
  and the viscous one by 49.4 % <!-- claim: wall_r5_viscous_coeff_change -->, so the pressure
  drop at G = 1 kg/(m² s) is 22.4 % <!-- claim: wall_dp_effect_G1 --> above Eisfeld's
  infinite-bed value, not unchanged. It lands on Ergun's (6.30 <!-- claim: bed_dp_kpa_eis_r5 --> against 6.29 <!-- claim: bed_dp_kpa_ergun --> kPa)
  only because Eisfeld's infinite-bed form differs from Ergun's by -18.2 % <!-- claim: bed_dp_eis_inf_vs_ergun --> at this flow.
- 2026-11-02: said the wall correction "exceeds the gap between any two of them
  once D/dₚ < 10". At D/dₚ = 5 it exceeds the Ergun to Eisfeld gap only up to
  x of about 3.8e2 <!-- claim: wall_beats_eis_gap_x_max --> and the gap to Kozeny–Carman only up to
  x = 71 <!-- claim: wall_beats_kc_gap_x_max -->; at x = 1000 the wall correction is 14.3 % <!-- claim: wall_corr_r5_x1000 --> against an Ergun to Eisfeld gap of
  -22.4 % <!-- claim: eis_inf_vs_ergun_x1000 --> and an Ergun to Kozeny–Carman gap of -90.5 % <!-- claim: kc_vs_ergun_x1000 --> (both below Ergun).
- 2026-11-02: said Kozeny–Carman is "within a few percent of Ergun" for
  N_Re/(1−ε) up to about 3. Its constant is Carman's 180, not Ergun's 150: it is
  20 % <!-- claim: kc_vs_ergun_creeping --> above Ergun as x → 0 and 15.9 % <!-- claim: kc_vs_ergun_x3 --> at x = 3, and within 10 % only for
  x between 7.8 <!-- claim: kc_within_10pct_lo --> and 28.6 <!-- claim: kc_within_10pct_hi -->.
- 2026-11-02: said that on Fig. 6 the Carman line would sit 52 px above Ergun's
  150. At 643 px per decade the gap is 51 <!-- claim: carman_vs_k1_px --> px.
- 2026-11-02: called |f_k(∞) − k₂| "exact by construction". The
  limit is approached as k₁/x, so the gap at x = 10⁹ is not zero; the page now
  bounds it as a theoretical limit gap, below 1e-6 <!-- claim: fk_limit_gap_to_k2 -->,
  and checks separately that it equals k₁/x.
- 2026-11-02: said a 5 % error in ε moves the viscous coefficient by about
  24 %. That held only for ε 5 % low, +24.5 % <!-- claim: viscous_factor_eps_5pct_low -->; for ε 5 % high the
  change is -19.3 % <!-- claim: viscous_factor_eps_5pct_high -->.

## Regenerating

```bash
jupytext --sync index.py                   # after editing index.py
python - <<'EOF'
import nbformat; from nbclient import NotebookClient
nb=nbformat.read("index.ipynb",as_version=4)
NotebookClient(nb,timeout=1800,kernel_name="python3",resources={"metadata":{"path":"."}}).execute()
nbformat.write(nb,"index.ipynb"); print("OK")
EOF
```

The extraction itself is not in this directory: it needs the source scan, which
must never enter the repository. The method is described in full in the dataset
sidecars, in enough detail to reproduce from the PDF.
