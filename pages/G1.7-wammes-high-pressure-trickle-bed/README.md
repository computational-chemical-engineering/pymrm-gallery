# G1.7: Wammes–Westerterp high-pressure trickle-bed hydrodynamics

Wammes, W. J. A. and Westerterp, K. R., *Hydrodynamics in a pressurized
cocurrent gas–liquid trickle-bed reactor*, Chemical Engineering & Technology
**14**(6) 406–413 (1991), doi:10.1002/ceat.270140608 (open access via the
University of Twente repository). The atmospheric companion study is Wammes,
Mechielsen and Westerterp, Chem. Eng. Sci. 46 (1991) 409–417. The paper takes the force
balances behind the correlations from a manuscript "submitted to AIChE J.", which
appeared as Wammes, Middelkamp, Huisman, de Baas and Westerterp, AIChE J. 37 (1991)
1849–1862, doi:10.1002/aic.690371210 (abstract only consulted). The CET paper prints the correlations and is the one built here.

## Finding

**The two trickle-bed correlations of Wammes and Westerterp each contain the quantity that the other one
predicts, so the liquid hold-up and the pressure gradient have to be solved as a pair. Only where the pressure
gradient is below about a tenth of the weight of the liquid per volume does the gas hardly change the hold-up.
Solved as a pair, with nothing fitted, the correlations reproduce the 16 dynamic hold-ups of the paper's Fig.
7 (water on `3.2 mm` cylinders) with a mean deviation of 2.9 % <!-- claim: holdup_mean_abs_dev --> and the 20
pressure gradients of its Fig. 6 (ethanol on `3 mm` spheres) with 10.4 % <!-- claim: pgrad_mean_abs_dev -->,
almost all of it overprediction. The points come from the same experiments as the correlations, although
11 <!-- claim: fig6_n_re_g_below_200 --> of the 20 pressure gradients lie below the gas Reynolds number of
`200` at which the printed fitting range of their correlation starts. The comparison therefore checks the
printed equations and constants, not how well they predict another bed.**

At a gas velocity of `0.05 m/s` the measured hold-up rises by 9.2 <!-- claim: gas_density_shift_meas_pct --> %
and the predicted one by 13.1 <!-- claim: gas_density_shift_model_pct --> % when the gas density falls from
`52.2` to `10.4 kg/m³`. This is the size of the gas effect at that velocity, not a test of density against
pressure. The gas densities go up to `73 kg/m³`, which is nitrogen at
6.3 <!-- claim: fig6_max_n2_pressure_mpa --> MPa.

The page closes the paper's two mutually dependent correlations, pressure
gradient (Eq. 8, containing the hold-up) and dynamic hold-up (Eq. 9, containing
the pressure gradient), as a coupled system, with nothing fitted, against 16
digitised hold-up points (Fig. 7) and 20 digitised pressure-gradient points
(Fig. 6). It also solves the paper's plug-flow CO₂-absorption balance (the
model behind every interfacial-area measurement) with pymrm operators and
verifies it against the paper's own closed form, Eq. (3).

- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`
  (`OperatingPoints`, `HoldupPressureClosure` with `solve`, `solve_scalar` and
  `sign_changes`, `CO2PlugFlow`), tested by `test_model.py`.
- **Runtime:** a few seconds.
- `data/`: digitised points and transcribed parameters, each with a
  provenance sidecar. **Digitisation reviewed and confirmed** by the maintainer
  on 2026-08-02 against the numbered overlays in `../review/` (git-ignored,
  they contain the page image): every cross on a real marker, one per marker,
  none missed, series correctly told apart by shape, and the four reconstructed
  centres in the touching pairs (fig7 at v_l = 2 and 4 mm/s; fig6 at
  ρ_g ≈ 0.45 and 1.6 kg/m³) checked individually. No CSV row changed.

## Agreement

Deviation convention: (model − measured)/measured. Hold-up mean |dev|
2.9 % <!-- claim: holdup_mean_abs_dev --> (paper's own error: 8 %); pressure
gradient 10.4 % <!-- claim: pgrad_mean_abs_dev --> (paper: 12 %), with a bias of
+10.3 % <!-- claim: pgrad_bias --> that a porosity of
0.3987 <!-- claim: eps_zero_bias --> instead of the printed 0.39 would remove, as
would a sphere diameter of 3.18 <!-- claim: dp_zero_bias_mm --> mm inside the
printed 3 ± 0.5 mm, or a prefactor of 135.4 <!-- claim: eq8_prefactor_zero_bias -->
instead of `155` in Eq. (8); none is fitted, and Fig. 6 cannot tell them apart.

The paper's range `200 < Re_g < 5000` for Eq. (8) is printed for a Reynolds number
on the hydraulic diameter `eps/a_s`. On that definition
11 <!-- claim: fig7_n_re_g_in_range --> of the 16 Fig. 7 points and
9 <!-- claim: fig6_n_re_g_in_range --> of the 20 Fig. 6 points are in range, and
the others lie on the low side. The pressure gradient deviates by
8.6 % <!-- claim: pgrad_inrange_mean_abs_dev --> in range and by
11.9 % <!-- claim: pgrad_below200_mean_abs_dev --> outside it.

The hold-up ratio of the two densities is off by
3.5 <!-- claim: gas_density_ratio_discrepancy_pct --> %, inside the `5 %`
reproducibility the paper gives for a dynamic hold-up, so the pair gives no
evidence for a density effect outside the pressure gradient.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/G1.7-wammes-high-pressure-trickle-bed/index.py   # after editing index.py
python scripts/run_kernels.py pages/G1.7-wammes-high-pressure-trickle-bed
GALLERY_OFFLINE=1 PYTHONPATH=shared python -m pytest -q pages/G1.7-wammes-high-pressure-trickle-bed/test_model.py
```

## Corrections

- 2026-10-30: read the absorber's outlet CO₂ from the last cell centre and
  stated its conversion error at n = 200 as 1.19e-3, with an Eq. (3) round trip
  of −0.32 %; on the exit face, the value the operator transports, the error is
  9.8e-4 <!-- claim: xi_upwind_err_n200 --> and the round trip
  -0.27 <!-- claim: a_gl_roundtrip_n200_pct --> %.
- 2026-10-30: stated that dP/L scales as eps^-2.6 at fixed beta_t; at fixed
  beta_t the exponent is -3.9 <!-- claim: dpl_eps_exponent_fixed_beta -->, and in
  the coupled solve -4.1 <!-- claim: dpl_eps_exponent_coupled_max --> to
  -5.6 <!-- claim: dpl_eps_exponent_coupled_min -->.
- 2026-10-30: stated that reading a_s per particle volume would raise every
  hold-up prediction by 44 %; 1.44 <!-- claim: as_alt_factor --> is the factor on
  Eq. (9) at a given pressure gradient, and in the coupled solve the hold-ups
  rise by 21 <!-- claim: as_alt_coupled_rise_min_pct --> % to
  41 <!-- claim: as_alt_coupled_rise_max_pct --> %.
- 2026-10-30: stated the deviations of the v_g = 0.24 m/s hold-up series as
  −7 to +1 %; they are -6.8 % <!-- claim: ser024_dev_min --> to
  +1.6 % <!-- claim: ser024_dev_max -->.
- 2026-12-22: applied the range of Eq. (8) to the group inside Eq. (8) and stated
  "8.9% over the 12 points inside Eq. 8's fitted Reynolds range" and "the four
  above Re_g = 5000". The paper prints the range for a Reynolds number on the
  hydraulic diameter `eps/a_s`, which is `6` times smaller: the points in range in
  Fig. 6 number 9 <!-- claim: fig6_n_re_g_in_range --> and deviate by
  8.6 % <!-- claim: pgrad_inrange_mean_abs_dev --> on average, and in Fig. 7
  0 <!-- claim: fig7_n_re_g_above_5000 --> points exceed `5000` while
  5 <!-- claim: fig7_n_re_g_below_200 --> have a Reynolds number short of `200`.
- 2026-12-22: presented the pair of hold-up series at `52.2` and `10.4 kg/m³` as a
  test of density against pressure, with "the gas-density-not-pressure claim
  reduced to a matched-pair number", and as "evidence that the pressure gradient is
  not quite the whole of the density effect". The pair shows the size of the gas
  effect on the hold-up. It cannot show whether density or pressure causes it,
  because the pressure changes with the density; that evidence is the paper's
  Fig. 2, for the transition to pulse flow. The gap of 3.5 <!-- claim: gas_density_ratio_discrepancy_pct --> % on
  the ratio is inside the reproducibility of the hold-ups and is no evidence for a
  further density effect.
- 2026-12-22: said of the measured points "These are the same experiments the
  correlations were fitted to". They come from the same experiments, but
  11 <!-- claim: fig6_n_re_g_below_200 --> of the 20 pressure gradients lie below the
  printed fitting range of Eq. (8), and the paper does not say whether they were used.
- 2026-12-27: the opening said that the hold-up and the pressure gradient have to be predicted together at "elevated
  pressure". The two correlations contain each other at every pressure; what decides is the pressure gradient relative to
  the weight of the liquid (p. 412). It also gave the size of the gas effect without its gas velocity.
- 2026-12-27: the Reuse section named a high-pressure hydrogenation as an example inside the ranges. Hydrogen is light: at
  7 MPa, 300 K and `0.1 m/s` with ethanol at `5 mm/s` over the `3 mm` spheres its Reynolds number is 96 <!-- claim: h2_re_g -->, below the `200` at
  which the range starts. It also did not say that the paper names two packings only.
