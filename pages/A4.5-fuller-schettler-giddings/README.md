# A4.5: Fuller-Schettler-Giddings binary gas diffusivities

Fuller, E. N., Schettler, P. D. & Giddings, J. C., *"A New Method for Prediction
of Binary Gas-Phase Diffusion Coefficients"*, **Ind. Eng. Chem.** **58**(5)
18-27 (1966), [doi:10.1021/ie50677a007](https://doi.org/10.1021/ie50677a007).

**The Fuller-Schettler-Giddings correlation estimates the diffusivity of a gas pair
at low pressure from the temperature, two molar masses and a table of "diffusion
volumes", and its quoted mean error of 4.32 <!-- claim: ave_error_pct --> % is measured on the
same 340 <!-- claim: n_rows --> data points the volumes were fitted to.** For a pair of simple
gases that are both in the table, refitting without that pair raises the mean error
from 3.75 <!-- claim: loso_simple_in_sample_pct --> % to 5.58 <!-- claim: loso_simple_held_out_pct --> %.
For an organic vapour built from the table's atomic increments, refitting without
that compound raises it from 5.04 <!-- claim: loco_in_sample_refit_pct --> % to
6.61 <!-- claim: loco_held_out_pct --> %. These are means over the paper's own data, and
12.8 <!-- claim: loso_simple_over_10_pct --> % of the held-out simple-gas points miss by more
than ten per cent. In a tube heated from `300` K to `600` K, moving the temperature
exponent over the range of the paper's data changes a benzene flux by
-5.9 <!-- claim: flux_change_b_min_anchor_cold --> % to +7.3 <!-- claim: flux_change_b_max_anchor_cold --> %
when the diffusivity is fixed at the cold end, and by
-0.2 <!-- claim: flux_change_b_min_anchor_mid --> % to +0.1 <!-- claim: flux_change_b_max_anchor_mid --> %
when it is fixed at mid-range.

- **Structures:** `S3` (scalar diffusion)
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (eq. (4) with every published constant in one dictionary, the
  least-squares problem of eq. (3), and the heated tube solved with pymrm and
  checked against a quadrature), tested by `test_model.py`.
- **Data:** three CSVs in `data/`, each with a `.meta.yaml` sidecar: Table I, the
  fitted diffusion volumes (tier 6, fitted constants), and Table III in full,
  340 <!-- claim: n_rows --> measured binary diffusivities from
  153 <!-- claim: n_systems --> systems, each with its literature reference and
  the FSG error the authors printed beside it (tier 5, measurements, every one
  inside the correlation's own fitting set). Read from the page images at their
  native 300 ppi; 23 <!-- claim: n_rows_image_corrected --> rows were corrected
  against the image where the text layer had altered a digit. The third CSV is the
  authors' 1969 revision of the volumes, read from Table 4.1 (p. 69) of Taylor and
  Krishna, *Multicomponent Mass Transfer* (1993); the 1969 article itself (Fuller,
  Ensley and Giddings, *J. Phys. Chem.* **73**, 3679) is not on disk.
- **Errata:** *Ind. Eng. Chem.* **58**(8), 83 (1966), `10.1021/ie50680a601`, correct the
  order of the column headings of Table III and nothing else in this article. The 1966
  volumes are used as printed.

## What the page shows

**The quoted average error is a goodness of fit, not a validation.** The
diffusion volumes were fitted by least squares to the same measurements the
average error is reported against, and the authors say so: *"Despite the large
sample, this is not a totally objective test since the parameters were obtained
from these particular data."*

**A held-out test for a new organic vapour.** The atomic-increment scheme is
additive, so an organic vapour can be deleted from the fitting set and still be
predicted from the increments the other compounds fix. Leave-one-compound-out
for 42 <!-- claim: loco_n_compounds --> organic vapours
(153 <!-- claim: loco_n_points --> points), refitting every volume each time:

| on the organic-vapour points | mean \|error\| |
|---|---|
| published volumes, in sample (Table II prints `5.0`) | 5.03 <!-- claim: loco_in_sample_published_pct --> % |
| own full refit, in sample | 5.04 <!-- claim: loco_in_sample_refit_pct --> % |
| **leave-one-compound-out, held out** | **6.61 <!-- claim: loco_held_out_pct --> %** |

The excess is 1.56 <!-- claim: loco_gap_pp --> percentage points with a standard
error of 0.48 <!-- claim: loco_gap_se_pp --> over the compounds, clustered by
compound (n = 42 <!-- claim: loco_n_compounds --> compounds; t above
2 <!-- claim: loco_gap_t -->). In 2 <!-- claim: loco_fits_at_bound --> of the
refits (aniline or benzene held out) the nitrogen increment sits on its lower
bound. Four compounds (thiophene, methane, HCN, benzene) carry most of the excess:
without them it is 0.70 <!-- claim: loco_gap_without_four_pp --> percentage points, standard
error 0.17 <!-- claim: loco_gap_without_four_se_pp -->. Even the rarest increments are carried by
2 <!-- claim: loco_min_carriers --> compounds, so a compound with a feature outside the set is
not tested. The paper gives the warning itself (p. 27): *"Some caution is still
necessary when estimating D_AB for systems not included in this study since in extreme
cases the error of estimation from either method may apparently exceed the average by
a wide margin."* The page puts a number on it.

**A held-out test for a pair nobody measured.** Leaving out one binary system at a
time keeps both volumes, which the other partners fix.

| points | in sample (refit) | held out | excess, standard error |
|---|---|---|---|
| both species simple: 180 <!-- claim: loso_simple_n_points --> points, 47 <!-- claim: loso_simple_n_systems --> systems | 3.75 <!-- claim: loso_simple_in_sample_pct --> % | 5.58 <!-- claim: loso_simple_held_out_pct --> % | 1.83 <!-- claim: loso_simple_gap_pp --> pp, 0.35 <!-- claim: loso_simple_gap_se_pp --> pp |
| all testable pairs: 333 <!-- claim: loso_n_points --> points, 149 <!-- claim: loso_n_systems --> systems | 4.35 <!-- claim: loso_in_sample_pct --> % | 5.66 <!-- claim: loso_held_out_pct --> % | 1.32 <!-- claim: loso_gap_pp --> pp, 0.21 <!-- claim: loso_gap_se_pp --> pp |

Four pairs cannot be tested, because one of their species occurs in no other system:
air-Br₂, air-Cl₂, air-SO₂ and Ar-Xe.

**A simple molecule outside Table I.** The paper allows summing the increments at
lower accuracy (p. 21). On the 9 <!-- claim: summed_n_molecules --> molecules of Table I that
the increments can build and that have more than one row this gives mean errors from 4.5 <!-- claim: summed_err_min_pct --> % (CO₂) to
27 <!-- claim: summed_err_max_pct --> % (N₂O), and D is too high for
7 <!-- claim: summed_n_too_high --> of them.

**Two sets of volumes are in use.** On the same points the 1966 set has a mean error
of 4.30 <!-- claim: set1966_mean_err_pct --> % and the authors' 1969 revision
4.58 <!-- claim: set1969_mean_err_pct --> % (ring term on aromatic rings only). The revision
also covers F, Br and I.

## Agreement

Every check below is on the transcription and on the implementation of eq. (4),
not on the physics: the printed errors are the authors' own arithmetic on the
same equation.

| Check | Result |
|---|---|
| printed FSG errors recomputed | 338 <!-- claim: n_rows_reproduced --> of 340 <!-- claim: n_rows --> rows to 0.043 <!-- claim: max_abs_delta_pp --> pp, median 0.0038 <!-- claim: median_abs_delta_pp --> pp; 2 <!-- claim: n_rows_irreproducible --> rows are not reproducible (He-H₂O at `352.5` K, CO₂-ethylene oxide at `298.0` K), both confirmed as printed on the page image |
| route B: the `T^1.75` identity within a series, no volumes and no eq. (4) | 142 <!-- claim: routeB_n_ratios --> ratios in 51 <!-- claim: routeB_n_series --> series, every deviation below 1e-3 <!-- claim: routeB_max_dev_excl_anomaly --> (the printed rounding) except the 1 <!-- claim: routeB_n_beyond_rounding --> ratio through the He-H₂O row; exponent recovered from the printed table 1.7492 <!-- claim: routeB_recovered_exponent --> with every ratio, or 1.7500 <!-- claim: routeB_recovered_exponent_excl --> with the ratios through the He-H₂O row left out |
| printed aggregates | `AVE. ERROR` 4.3211 <!-- claim: ave_error_pct --> against `4.32`; the tail of errors beyond ten per cent 7.35 <!-- claim: pct_over_10 --> against `7.4`; `STANDARD DEVIATION` 6.7101 <!-- claim: residual_sd_pct --> against `6.71`, as the residual standard deviation with the 28 printed parameters (27 rows of Table I plus b); 10 <!-- claim: aggregates_within_print --> of the 11 within half a unit of the printed digit, the Table II N₂ mean at 1.023 <!-- claim: aggregate_worst_halfunits --> half-units, past half a unit by less than the 0.1 <!-- claim: aggregate_input_rounding_halfunits --> half-units by which rounding of the printed errors can move a mean |
| eq. (3), `phi'` | printed error column 1.4048 <!-- claim: phi_prime_printed_column -->, printed volumes 1.3996 <!-- claim: phi_prime_published_volumes -->, free refit 1.3701 <!-- claim: phi_prime_free_refit -->: all below the paper's constrained minimum `1.4762` |
| free refit | simple-molecule volumes within 1.8 % <!-- claim: refit_simple_volume_max_rel_dev --> of the printed ones; no volume on a bound; random starts agree below 1e-10 <!-- claim: refit_start_spread --> |
| pymrm tube against quadrature | 1.79e-7 <!-- claim: flux_pymrm_vs_quadrature --> at 400 cells; observed orders 1.84 <!-- claim: flux_grid_order_min --> to 1.98 <!-- claim: flux_grid_order_max --> on 25 to 800 cells; Richardson limit below 1e-8 <!-- claim: flux_richardson_vs_quadrature --> |

## Findings about the paper

**The printed `phi'` minima do not belong to the published table.** Eq. (4) is a
special case of eq. (2), so a minimum of eq. (2) cannot lie above a value
reachable inside eq. (4). The printed error column gives a `phi'` that sits
0.071 <!-- claim: phi_prime_gap_printed_min --> below the paper's constrained
minimum, far more than the rounding of the printed errors can move it; the
printed volumes give one 0.077 <!-- claim: phi_prime_gap_published --> below it.
Why is not resolvable from what is printed.

**The temperature exponent.** The paper says observed exponents *"usually lie in
the range 1.6 to 1.8"*. Of 26 <!-- claim: exponent_n_series --> series with four
or more temperatures, 20 <!-- claim: exponent_in_band --> slopes fall in the band,
median 1.704 <!-- claim: exponent_median -->, but only
6 <!-- claim: exponent_certain_in --> lie inside by more than two standard errors of the least-squares slope
and 4 <!-- claim: exponent_certain_out --> outside; the rest are too short to
place. The slopes run from 1.582 <!-- claim: exponent_min --> (H₂-NH₃) to
1.951 <!-- claim: exponent_max --> (H₂-SF₆), 7.9 <!-- claim: exponent_extremes_z -->
combined standard errors apart and 14.2 <!-- claim: exponent_spread_over_ci -->
times the full width of the paper's interval on b: that interval is the
precision of one global exponent, not the uncertainty for a gas pair. Part of the
spread is not the gas pair: H₂-N₂ alone gives 1.86 <!-- claim: exponent_h2n2_ref47 --> in one
source and 1.69 <!-- claim: exponent_h2n2_ref52 --> in another, over different temperature
ranges. The paper calls `1.75` *"a compromise value giving reasonable agreement for
most binary systems"* (p. 21).

**Two inferences from the printed error column.** The ring term applies to
aromatic rings only (the named CO₂-ethylene oxide row aside; on the non-aromatic heterocycles it leaves rows
8.7 <!-- claim: ring_delta_min_pp --> to 21.9 <!-- claim: ring_delta_max_pp -->
percentage points off), and M(D₂) is `4.00`. The
22 <!-- claim: n_rows_inferred --> rows they rest on are not independent tests; of
the remaining rows 1 <!-- claim: n_free_rows_failing --> is irreproducible.

**The column headings of Table III.** The `AVE. ERROR` and `STANDARD DEVIATION` rows
at the foot of Table III follow Table II's method order, not the printed column
headings. The 1966 errata replace the eight headings after FSG by Table II's order.
Only the FSG column is transcribed here; anyone using the other eight needs the
corrected headings.

## What pymrm adds

Nothing to the correlation: eq. (4), the reproduction, the cross-validation and
the exponents are numpy and scipy. What an error in D does to an answer depends on
the transport problem. The example is a linear variable-coefficient diffusion solve
in a tube from 300 K to 600 K, one sparse solve with the flux read at the boundary. Moving b across the measured range
changes the benzene flux by -5.85 <!-- claim: flux_change_b_min_anchor_cold --> %
to +7.33 <!-- claim: flux_change_b_max_anchor_cold --> % when D is pinned at the
cold end, and by -0.22 <!-- claim: flux_change_b_min_anchor_mid --> % to
+0.12 <!-- claim: flux_change_b_max_anchor_mid --> % when it is pinned at the
geometric mean temperature. For this tube the flux is a closed integral, and its
quadrature gives the same changes to within 1e-4 <!-- claim: flux_change_routes_gap_pp --> pp; the solve is what
carries over to a geometry or a source term without one. A scale error in D needs no
solve: the problem is linear in it. The tube leaves out the Stefan factor
(5.4 <!-- claim: stefan_excess_pct --> % on the flux, the same for every exponent) and thermal
diffusion, which changes the flux by about 0.33 <!-- claim: thermal_diffusion_coeff --> times
the thermal diffusion factor and can exceed the mid-range effect of the exponent.

## Scope

`A4.6` (Chapman-Enskog) is the first-principles route to the same quantity and
should own the comparison of the two on one measured axis; no number here comes
from Chapman & Cowling. Molar masses are modern IUPAC values; the paper prints
none.

## Corrections

- 2026-11-16: said "with $M = 4.00$ all twelve reproduce". Table III holds
  14 <!-- claim: n_rows_d2 --> D₂ rows, and all of them reproduce within the
  0.043 <!-- claim: max_abs_delta_pp --> pp of every reproducible row.
- 2026-11-16: said "every one of the fourteen D₂ rows sits about 0.3 percentage points below its printed error"
  (with `M(D₂) = 4.028`). The D₂ rows then sit
  -0.34 <!-- claim: d2_isotopic_delta_min_pp --> to
  -0.11 <!-- claim: d2_isotopic_delta_max_pp --> percentage points from their
  printed errors.
- 2026-11-16: said "rows are free tests, and 2 of them" fail. The CO₂-ethylene
  oxide row is among the 22 <!-- claim: n_rows_inferred --> rows the inferences
  rest on, so 1 <!-- claim: n_free_rows_failing --> free row fails.
- 2026-11-16: said withholding the ring term from the non-aromatic heterocycles "reproduces every one of them". The CO₂-ethylene oxide row at `298.0` K is irreproducible either way; the other 7 <!-- claim: n_hetero_reproduced --> reproduce.
- 2026-12-22: said "The simple molecules each carry their own fitted volume, so their points admit no held-out test".
  Leaving out one binary system keeps both volumes and tests the pair. For pairs of
  simple molecules this gives 5.58 <!-- claim: loso_simple_held_out_pct --> % held out against
  3.75 <!-- claim: loso_simple_in_sample_pct --> % in sample.
- 2026-12-22: said of the increments C 15.9, H 2.31, O 6.11, N 4.54 "it is in no document on disk"
  and "The 1966 increments are not the ones in most handbooks". They are
  the authors' own 1969 revision, printed in Taylor and Krishna (1993), Table 4.1, and
  the whole set fits these data about as well:
  4.58 <!-- claim: set1969_mean_err_pct --> % against 4.30 <!-- claim: set1966_mean_err_pct --> %.
- 2026-12-22: said of the data "For any estimate other than FSG it is an out-of-sample benchmark, because only FSG was fitted to it".
  Wilke and Lee (1955) fitted their equation to data that include
  18 <!-- claim: wilke_lee_shared_rows --> of these rows.
- 2026-12-22: said "For a simple molecule not in Table I there is no method". The
  paper allows summing the atomic increments at lower accuracy; on the molecules of
  Table I that the increments can build and that have more than one row this gives mean errors of
  4.5 <!-- claim: summed_err_min_pct --> % to 27 <!-- claim: summed_err_max_pct --> %.
- 2026-12-22: said "The cost is largest where a compound is the only carrier of a structural feature".
  No held-out compound is the only carrier: even the rarest increments are in
  2 <!-- claim: loco_min_carriers --> compounds. The largest excesses are those of thiophene,
  methane, HCN and benzene.
- 2026-12-23: said of the two orders of the methods in Table III "One of the two orderings is wrong" and left open
  which. The authors' errata (*Ind. Eng. Chem.* **58**(8), 83, 1966) correct the column
  headings to the order of Table II. The page uses only the FSG column, which does not
  change.
- 2026-12-23: said that "The 1966 erratum, `10.1021/ie50680a601`, is not on disk and was not
  consulted" and that it "would most plausibly correct the atomic diffusion volumes". It has
  been read: it corrects those headings and leaves the volumes as printed.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: the datasets are committed CSVs in `data/`.
