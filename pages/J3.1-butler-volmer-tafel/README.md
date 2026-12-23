# J3.1: Butler–Volmer kinetics and its linear and Tafel limits

The interfacial charge-transfer law in the form a reactor model uses it, and the
overpotential at which each of its two standard approximations goes wrong by a
stated amount, checked against the overpotentials the published `J3.4` cell
actually runs at.

**The Butler–Volmer law can be replaced by a linear resistance only at small
overpotentials and by one exponential (Tafel) only at large ones. With both
transfer coefficients `0.5`, at the `100 °C` of the cell of Doyle, Fuller and
Newman, the current is right to `1 %` up to 15.8 <!-- claim: eta_linear_1pct_mV -->
mV with the linear form and from 148.4 <!-- claim: eta_tafel_1pct_mV --> mV with
the Tafel form. The Tafel limit depends on the transfer coefficients only through
their sum; the linear limit also depends on how that sum is split. In a simulation
of that cell at `10 A/m²` the lithium foil runs at
24.8 <!-- claim: cell_anode_eta_s_I10_mV --> mV, inside the `5 %` range of the
linear form but not the `1 %` range, and this place rests on coefficients of `0.5`
for which the paper has no data. The porous cathode averages at most
0.032 <!-- claim: cell_cathode_mean_eta_s_mV --> mV, and even its local peak at the
separator at start-up, 2.01 <!-- claim: eta_front_start_I10_mV --> to
2.19 <!-- claim: eta_front_start_nu_printed_mV --> mV for the two conductivities
that the paper's printed numbers give, is at least
7.2 <!-- claim: margin_start_nu_printed --> times inside the `1 %` range.**

- **Structures:** `S1` (time-marched IVP, for the cell used as an operating
  envelope), `S10` (porous electrode with electroneutrality and a distributed
  interfacial reaction)
- **Reference:** Doyle, Fuller & Newman (1993), *J. Electrochem. Soc.* **140**(6)
  1526–1533, doi:10.1149/1.2221597, Eqs. 6, 8, 16, 17, 18, 28, 29, 30
- **Also:** Marquis, Sulzer, Timms, Please & Chapman (2019), *J. Electrochem.
  Soc.* **166**(15) A3693–A3706, doi:10.1149/2.0341915jes: the same kinetics in
  hyperbolic-sine form (Eqs. 1g–1h), and its printed closed-form inversion
  (Eq. 18)

## The source situation: read this first

The Butler–Volmer equation's historical sources, Tafel (1905), J. A. V. Butler
(1924, 1932), Erdey-Grúz & Volmer (1930), **were not consulted**. They are not
on disk, are not open access, and **no DOI is asserted for them**; they are
recorded as conventional attribution only.

The source that *was* read is Doyle, Fuller & Newman (1993), which prints the law
twice: as the two-exponential kinetics of a flat electrode (Eq. 6 with Eq. 8) and
as a mass-action expression for an insertion reaction (Eq. 17 with Eq. 30). Every
equation used here was read off 600 dpi renders of journal pages 1527, 1528 and
1530, because the scan's text layer mangles them.

## Provenance: tier 6, not experimental

Nothing here is compared with a measurement. Doyle's Figure 2 contains no
experimental points, confirmed by the maintainer on review of the original, and
every check is an algebraic identity or a number the paper prints. Do **not**
describe this page as validated against experiment.

## Why this is not covered by `J3.4`

`J3.4` uses Eq. 17 inside a full P2D cell and never examines the law: it does not
derive the exchange current density, does not ask what happens when the transfer
coefficients fail to sum to one, and does not touch either limit; its `arcsinh`
is the exact inversion of the symmetric law, not an approximation. This page is
about the constitutive law, and the two pages check each other: the law's limits
say what the cell may safely assume, the cell says which part of the law's domain
it lives in. `J3.5`'s `bv_invert` inverts Eq. 17 in closed form for α_a = α_c and does
not derive Eq. 30, and `J3.5`'s `C_r_doyle` is
the same interfacial/superficial ratio on a different *i*₀ scale; the factor
between the two is √(u₀(1−u₀)) = 0.0995 <!-- claim: j35_C_r_scale_ratio -->.

## What the page establishes

| what | result |
|---|---|
| Eq. 17 reduced with Eq. 16 vs the printed Eq. 30 | below 1e-10 <!-- claim: eq17_vs_eq30_max_rel --> relative, over random states and four α pairs with α_a + α_c = 1 |
| Eq. 17's zero-current potential vs Eq. 16 | below 1e-13 <!-- claim: eq17_zero_current_vs_eq16_V --> V, root-found; it fails when α_a + α_c ≠ 1 |
| *i* = 0 at zero surface overpotential | below 1e-12 <!-- claim: zero_current_at_zero_eta_rel --> |
| anodic and cathodic partial currents balance at equilibrium | below 1e-12 <!-- claim: partial_currents_balance_rel_structural -->, **structural**, and reported as such |
| that common value = Eq. 30's *i*₀ | below 1e-12 <!-- claim: i0_from_partials_vs_eq30_rel --> over four α pairs *including asymmetric ones* |
| *R*_ct = *RT*/(*nFi*₀), *n* = α_a+α_c | below 1e-7 <!-- claim: Rct_identity_max_rel --> against a central difference on Eq. 17 |
| arcsinh inversion fed forward through Eq. 17 | below 1e-8 <!-- claim: arcsinh_inversion_max_rel --> over five decades of current |
| closed-form Tafel threshold vs root-finding | below 1e-12 <!-- claim: tafel_threshold_closed_vs_numeric --> |
| Doyle's ν²/δ vs Eq. 30 (κ cancels) | -15.7 % <!-- claim: nu2_over_delta_dev_frac -->, unexplained, *and the same number as `J3.4`'s 18.7 % <!-- claim: j34_kappa_route_spread --> κ spread, not a second test* |
| standard form vs Eq. 17 as printed, in the cell | below 1e-6 <!-- claim: bv_vs_eq17_cell_potential_mV --> mV |
| Tafel-substituted first step vs prediction | 0.46 % <!-- claim: tafel_first_step_vs_prediction_frac --> |
| cell potential spread over an 8× grid refinement | 0.149 <!-- claim: grid_V_spread_mV --> mV, **spatial only** |
| temporal error at the production schedule | 0.273 <!-- claim: dt_V_temporal_error_mV --> mV, observed orders at least 0.8 <!-- claim: dt_observed_order --> and at most 1.2 <!-- claim: dt_observed_order_max --> |
| total salt conservation | below 1e-12 <!-- claim: salt_conservation -->, an identity; a collector leak of a thousandth of *I*/*F* takes it to 0.022 <!-- claim: break_salt_collector_leak --> |

### The validity thresholds at Doyle's 373.15 K (α_a + α_c = 1)

| deviation in current | Tafel | linear (α = 0.5) |
|---|---|---|
| 10 % | 77.1 <!-- claim: eta_tafel_10pct_mV --> mV | |
| 5 % | | 35.9 <!-- claim: eta_linear_5pct_mV --> mV |
| 1 % | 148.4 <!-- claim: eta_tafel_1pct_mV --> mV | 15.8 <!-- claim: eta_linear_1pct_mV --> mV |

The page prints the full table at 298.15 K and 373.15 K. The Tafel column has a
closed form, η = *RT* ln(1 + 1/ε)/((α_a+α_c)*F*), and depends on the transfer
coefficients **only through their sum**. The linear column does depend on the
split, and the linear deviation is not monotonic in η for α_a ≠ α_c: the
threshold is its **first** crossing. At α_a = 0.3 the first crossing is at
8.29 <!-- claim: linear_5pct_alpha0p3_mV --> mV and the last at
203.4 <!-- claim: break_linear_threshold_last_crossing_mV --> mV, so a threshold
taken at a later crossing is wrong in the unsafe direction. The band in which
neither form is within `5 %` therefore starts lower for an asymmetric reaction: at
7.85 <!-- claim: linear_5pct_alpha0p3_both_signs_mV --> mV for `α_a = 0.3`, the
smaller of the two signs of η.

### The published cell, at *I* = 10 A/m²

| | η_s | × the 5 % linear threshold | × the 1 % one |
|---|---|---|---|
| porous cathode | 0.032 <!-- claim: cell_cathode_mean_eta_s_mV --> mV mean at start-up, its largest value; 2.01 <!-- claim: eta_front_start_I10_mV --> to 2.19 <!-- claim: eta_front_start_nu_printed_mV --> mV peak at start-up¹ | far inside | far inside |
| lithium foil | 24.8 <!-- claim: cell_anode_eta_s_I10_mV --> mV | 0.69 <!-- claim: foil_I10_over_linear_5pct -->, inside | 1.57 <!-- claim: foil_I10_over_linear_1pct -->, outside |
| lithium foil at *I* = 20 | 46.6 <!-- claim: cell_anode_eta_s_I20_mV --> mV | 1.30 <!-- claim: foil_I20_over_linear_5pct -->, outside | 2.95 <!-- claim: foil_I20_over_linear_1pct -->, outside |

¹ The peak is a start-up value at the separator, a spike in the local current
density that the paper credits Pollard and Newman with showing for infinitely fast kinetics.
The cell converges to it slowly in grid and step:
0.74 <!-- claim: cell_cathode_peak_eta_s_mV --> mV at
0.39 <!-- claim: peak_eta_time_s --> s, the first step of the production run, and
1.519 <!-- claim: corner_peak_eta_mV --> mV at
0.049 <!-- claim: corner_peak_time_s --> s with both refined eightfold. Its limit
for *t* → 0 is known: (*RT*/*F*) *I*/(*a*δ_c *i*₀) ν coth ν =
2.01 <!-- claim: eta_front_start_I10_mV --> mV, a margin of
7.9 <!-- claim: margin_start_1pct --> times to the 1 % threshold, with uniform
concentrations and ν = 62 from Doyle's Eq. 29 with this page's conductivity. With
the 68 that the paper prints for ν the limit is
2.19 <!-- claim: eta_front_start_nu_printed_mV --> mV and the margin
7.2 <!-- claim: margin_start_nu_printed --> times. After `10 s` the largest value of the peak is
0.146 <!-- claim: sustained_peak_eta_mV --> mV on the production grid.

The foil's place depends on `α_a = α_c = 0.5`, which Table II marks as having no
data: at *I* = 10 it is inside the `5 %` window only for α_a between
0.41 <!-- claim: foil_alpha_lo_5pct --> and 0.54 <!-- claim: foil_alpha_hi_5pct -->
(α_a + α_c = 1). The cathode at *I* = 10 is inside it for any split at the same exchange
current density: at its start-up value the linear error is at most
3.2 % <!-- claim: cathode_start_err_any_split -->. At *I* = 20 the start-up value
leaves the window for the splits that the notebook prints.

The cathode's interfacial current is a small fraction of its exchange current
density, *i*/*i*₀ = 0.0010 <!-- claim: interfacial_i_over_i0 -->. At *I* = 10
both electrodes are inside the **5 %** linear window; they are in genuinely
different regimes only at the 1 % tolerance, or at *I* = 20. What is
tolerance-independent is the 2.9 <!-- claim: eta_separation_decades --> decades
between them. Substituting the linear law in the cathode moves the cell potential
by below 1e-6 <!-- claim: linear_cathode_dV_mV --> mV. Substituting Tafel moves it
by 519 <!-- claim: tafel_cathode_dV_mV --> mV, of the wrong sign, because Tafel
with *i* ≪ *i*₀ has no solution near η_s = 0.

At *I* = 20 the cell reaches Doyle's cutoff at *u* = 0.3707 <!-- claim: u_cutoff_I20 -->
and crosses 1.9 V at *u* = 0.2638 <!-- claim: u_1p9V_I20 -->; the cathode peak
at the cutoff is 0.246 <!-- claim: cathode_peak_at_cutoff_I20_mV --> mV. The largest
value of the run is the start-up peak, 1.679 <!-- claim: cell_cathode_peak_I20_cutoff_mV -->
mV at 0.20 <!-- claim: peak_I20_time_s --> s on the production grid and step and
4.02 <!-- claim: eta_front_start_I20_mV --> mV for *t* → 0.
At *I* = 10 the cutoff is at *u* = 0.8312 <!-- claim: u_cutoff_I10 -->, which
the page prints beside `J3.4`'s committed value for the same cell. These cutoffs
are for the factor ν = 2 in Eq. 5; with the factor 1 of the printed equation they
move up by 0.060 <!-- claim: nu_factor_u_cutoff_shift_I10 --> at *I* = 10 and
0.031 <!-- claim: nu_factor_u_cutoff_shift_I20 --> at *I* = 20, and the regime of
each electrode stays the same.

The average over the interface does not bound the local value: at start-up the
reaction crowds against the separator and the overpotential there is ν coth ν =
62 <!-- claim: start_local_over_mean --> times the one at *I*/(*a*δ_c). At the
current where the superficial reading would reach the 5 % Tafel boundary, the
local value for *t* → 0 is 41.0 <!-- claim: front_start_at_headroom_mV --> mV,
outside the 5 % linear window, while the average is still far inside it.

### What the identity checks can and cannot catch

Measured by injecting five mis-transcriptions one at a time, not asserted:

- at Doyle's own α_a = α_c = 0.5, **every** exponent swap is a no-op, so the
  whole discriminating power of the Eq. 17 vs Eq. 30 check comes from the
  sweep's hypothetical asymmetric rows, where a single-equation swap lifts the
  residual to 0.95 <!-- claim: defect_eq17_prefactor_swap_eq17_vs_eq30 --> (Eq. 17
  prefactor) or 0.97 <!-- claim: defect_eq30_tail_swap_eq17_vs_eq30 --> (Eq. 30
  tail);
- swapping the `(c_max−c)^α_c c^α_a` prefactor in **both** equations at once is
  undetectable even there, because it is the same code expression on both sides
  and cancels; only the `(c_T−c_s)^α_a c_s^α_c` half is actually tested;
- the partial-current balance never moves under any defect: it is an exact
  algebraic consequence of α_a + α_c = 1.

## Space and time, measured separately

`Cell.march` sets `dt` and `dt_max` from the current alone, so the grid ladder
refines space at a constant temporal error. The `dt_scale` ladder (it multiplies
`dt` and `dt_max` together) measures the temporal part beside it, and on this
cell the temporal part is the larger: 0.273 <!-- claim: dt_V_temporal_error_mV -->
mV extrapolated against a 0.149 <!-- claim: grid_V_spread_mV --> mV grid spread.
The peak |η_s| sits in the first time step, 0.39 <!-- claim: peak_eta_time_s -->
s into a discharge of 16862 <!-- claim: discharge_time_s --> s, which is why it
moves under both knobs and tends slowly to its closed-form limit; the sustained peak moves
by 10.6 % <!-- claim: sustained_peak_box_spread_frac --> over the whole
refinement box.

## What pymrm adds

Nothing to the law: Butler–Volmer is one line of arithmetic, and the identities,
the closed-form Tafel threshold and the validity map need only numpy and a
root-finder (`pymrm.checks.find_roots`, which locates every threshold and every
zero-current potential with a uniqueness check, or keeps the first of several
crossings for the linear threshold). What pymrm supplies is the operating
envelope: `J3.4`'s porous-electrode cell, built from `construct_grad` and
`construct_div` with the boundary fluxes on the outward-normal faces, harmonic
face means at the porosity jump, and one `newton` solve per implicit-Euler step
on a `NumJac((N, 3))` Jacobian, each step checked for success. The time-step
orders come from `pymrm.checks.observed_orders`. The grid and time-step ladders
and the salt identity are measured on this page, each with a break row.

## Corrections

- 2026-12-23. The page gave thermodynamics as the only ground for the factor 2 in Eq. 5.
  Doyle, Fuller and Newman added it themselves in an erratum of 2018
  (doi:10.1149/2.1181811jes). The page always used the factor, so no number changes.
- 2026-08-02. The *I* = 20 A/m² envelope was read at the march endpoint, where
  `v_stop = 1.55` V stops the stepper, instead of at Doyle's cutoff. The page
  said "collapses at *u* = 0.40" and gave the cathode peak there as "the largest
  kinetic overpotential anywhere". Read at the cutoff the collapse is at
  *u* = 0.3707 <!-- claim: u_cutoff_I20 --> with a cathode peak of
  0.246 <!-- claim: cathode_peak_at_cutoff_I20_mV --> mV there, and the largest
  kinetic overpotential in these runs is the lithium foil's at *I* = 20,
  46.6 <!-- claim: cell_anode_eta_s_I20_mV --> mV.
- 2026-08-05. The margin of the cathode peak to the 1 % linear threshold was
  taken from the grid ladder alone, at a fixed time step; the page later said
  "it replaces the 15.7× taken from the grid ladder alone". With the grid and the
  time step refined together the margin is
  10.4 <!-- claim: corner_peak_margin_factor --> times at
  0.049 <!-- claim: corner_peak_time_s --> s after the start; the limit for
  *t* → 0 is in the first line of 2026-12-22.
- 2026-11-19. The page said "With independent adaptive stepping the linear and exact runs differ by 0.44 mV". Run without the replay, the linear-cathode cell differs from the exact one by below 1e-6 <!-- claim: linear_cathode_dV_noreplay_mV --> mV, the same as with it; the larger deviation comes from switching the law at both electrodes, a row of the break table.
- 2026-12-22. The page gave the start-up peak of the cathode as a value at the
  cutoff: "Read at the cutoff the collapse is at
  *u* = 0.3707 <!-- claim: u_cutoff_I20 --> with a cathode peak of
  1.679 <!-- claim: cell_cathode_peak_I20_cutoff_mV --> mV", and gave "a margin of
  10.4 <!-- claim: corner_peak_margin_factor --> times to the 1 % threshold". The
  1.679 <!-- claim: cell_cathode_peak_I20_cutoff_mV --> mV is the first time step,
  0.20 <!-- claim: peak_I20_time_s --> s after the start; at the cutoff the peak is
  0.246 <!-- claim: cathode_peak_at_cutoff_I20_mV --> mV. For *t* → 0 the peak tends
  to 2.01 <!-- claim: eta_front_start_I10_mV --> mV at *I* = 10 and
  4.02 <!-- claim: eta_front_start_I20_mV --> mV at *I* = 20, and the margin at
  *I* = 10 is 7.9 <!-- claim: margin_start_1pct --> times.
- 2026-12-22. The page said of `J3.5`'s `bv_invert` that it "silently *contains* the
  reduction derived here without stating the α_a + α_c = 1 condition it needs". It needs
  α_a = α_c, whatever their sum, and `J3.5` states and checks that.
- 2026-12-22. The page said "An exchange current density exists only under the same
  condition", α_a + α_c = 1. One exists for any pair, about the zero-current
  potential of Eq. 17 itself; the condition is needed for it to be Eq. 30.
- 2026-12-22. The page said of the factor in Eq. 5 that "nothing on this page depends
  on how that question is settled". The regimes do not; the utilisations at the cutoff
  move by 0.060 <!-- claim: nu_factor_u_cutoff_shift_I10 --> at *I* = 10 and
  0.031 <!-- claim: nu_factor_u_cutoff_shift_I20 --> at *I* = 20.
- 2026-12-22. The page said that at the current where the superficial reading reaches
  the Tafel boundary the "interface was still deep in the linear window". Only its
  average is: at the separator the value for *t* → 0 is
  41.0 <!-- claim: front_start_at_headroom_mV --> mV, outside the `5 %` window.
- 2026-12-22. The matrix ohmic drop in the cell potential was computed as `Iδ_c/2σ`.
  For a uniform reaction, averaged over the electrode, it is `Iδ_c/3σ`. The difference
  is `17 nV` at 10 A/m²; no printed number moves.
- 2026-12-22. The page said of the factor in Eq. 5 that `J3.4` "records an open
  question" and "deliberately does not take a side". `J3.4` uses ν = 2 because
  thermodynamics requires it; only whether the published curves used it is open.
- 2026-12-22. The page gave the start-up limit of the cathode as one number from Doyle's
  Eq. 29, which prints ν = 68. With this page's conductivity ν = 62 and the limit is
  2.01 <!-- claim: eta_front_start_I10_mV --> mV; with the printed 68 it is
  2.19 <!-- claim: eta_front_start_nu_printed_mV --> mV, and the margin at *I* = 10 is
  7.9 <!-- claim: margin_start_1pct --> or at least
  7.2 <!-- claim: margin_start_nu_printed --> times. The page also said that the cathode
  is inside the `5 %` window for every split; that holds at *I* = 10 only.
- 2026-12-22. The page said of the band where neither limit holds that "Nothing
  about that band depends on the electrode, the reaction, or the exchange current
  density". Its lower edge depends on the split of the transfer coefficients: at
  `100 °C` it falls from 35.9 <!-- claim: eta_linear_5pct_mV --> mV at `α_a = 0.5` to
  7.85 <!-- claim: linear_5pct_alpha0p3_both_signs_mV --> mV at `α_a = 0.3`.

## Data

No dataset of its own, and **no figure was digitised**. Two files are loaded
cross-page from `J3.4`: its reviewed parameter set and its stated-results table.
The page lists `J3.4`'s findings about those rows (the reconstructed
conductivity, the Bruggeman exponent of the salt flux, the factor ν = 2 that
Eq. 5 as printed omits and the authors' erratum of 2018 adds) and whether each matters here. `J3.4` must stay published for this page
to execute.
