# D2.5: One- and two-phase packed-bed heat models (Vortmeyer and Schaefer, 1974)

**When gas heats a cold packed bed, one temperature with a larger axial conductivity can replace the solid's: in the adiabatic bed of the paper's Fig. 4 (Re = 15) it stays within about 1 % <!-- claim: onepct_max_abs_diff --> of the step of the two-phase solid, while the front moves from 5 % <!-- claim: tau_round_first --> (τ = 0.05 <!-- claim: tau_round_first -->) to 15 % <!-- claim: tau_round_second --> (τ = 0.15 <!-- claim: tau_round_second -->) of the bed length.**
The gas is up to 0.060 <!-- claim: gas_solid_max_t005 --> of the step hotter at τ = 0.05 <!-- claim: tau_round_first -->.
Vortmeyer and Schaefer (1974) derive the conductivity (Eq. 15); both numbers are for this bed, without reaction.
If a steady bed loses heat from the gas to the wall, the added term does not belong (Cresswell and Dixon 1982).

- **Structures:** `S4` (transient convection-dispersion), `S7` (two-phase exchange)
- **Reference:** Vortmeyer & Schaefer (1974), Chem. Eng. Sci. 29, 485-491,
  doi:10.1016/0009-2509(74)80059-X
- **Runtime:** see `runtime_seconds` in `meta.yaml`
- **Files:** `index.py` (the page, paired with `index.ipynb`), `model.py` (`TwoPhase`,
  `OnePhase`, `march_bdf2`, `bed_groups` and the closed forms), `test_model.py`

## Agreement

The paper has no measurements: Fig. 4 is the authors' computed solution, digitised. The
gap between its two solid lines (gas and solid temperature) is
0.00474 <!-- claim: fig4_gap_mean --> against the gas lead 1/St = 0.004678 <!-- claim: inv_St_fig4 -->
of the model (t = 0.85 <!-- claim: fig4_gap_t -->); a fit to the solid line returns
lambda_s/lambda_f = 40.4 <!-- claim: fig4_fit_lam --> (36.8 <!-- claim: fig4_fit_lam_origin_lo --> to 44.6 <!-- claim: fig4_fit_lam_origin_hi -->
over the 5 px origin uncertainty of the digitisation) with an rms residual of
0.0028 <!-- claim: fig4_fit_rms -->. In that bed the largest two-phase solid minus one-phase
temperature difference is -0.00997 <!-- claim: maxdiff_signed_t005 --> at tau = 0.05 <!-- claim: tau_round_first -->, a round time near the
fitted 200 s curve (tau = 0.0535 <!-- claim: fig4_fit_tau200 -->); at half temperature that displaces the one-phase curve by
0.28 <!-- claim: offset_over_line_width --> of the drawn line width; the paper's dashed line is
visible beside the solid one at the foot and at the top.
Eq. 17 with the paper's Nu correlations gives a delta inside Yagi's band only for Re 7.03 <!-- claim: Re_cross_eq18_delta07 -->
to 8.81 <!-- claim: Re_cross_eq18_delta08 --> in Fig. 1 and from Re 28.7 <!-- claim: Re_cross_eq19_delta07 --> to the end of
Fig. 2; the paper prints neither Yagi's points nor their scatter, so its "within experimental accuracy" is not
tested. Cresswell and Dixon (1982) list Yagi's axial data among steady-state data, whose trend they find in line with a conductivity without the exchange term, and they find that dynamic data on glass spheres confirm the relation with it.

## Data

- `data/vortmeyer-schaefer-1974-fig4.csv`: Fig. 4 (p. 489) digitised from a 600 dpi render,
  pixel columns of both line edges kept; reading error in the sidecar.
- `data/vortmeyer-schaefer-1974-printed-numbers.csv`: the printed constants used, with page.
- `data/vortmeyer-schaefer-1974-statements.csv`: the quoted statements under test.
- `data/vortmeyer-berninger-1982-table1.csv`: Table 1 of Vortmeyer and Berninger (1982), the
  one set of gas, solid and bed properties, used for their own calculations at Re = 5 to 1000 in beds of 0.1 to 1.0 m (p. 510), read from a 300 ppi render; they do not state that Fig. 4 used them.
- `data/check_values.csv`: independent check values (Laplace route), asserted by the page.

## Corrections

- 2026-12-23: the Reuse section said that "any one-dimensional gas-solid bed with negligible gas capacity and constant properties fits" and that the one-phase model "is safe where the largest difference above is small". The two classes hold one problem: a cold adiabatic bed heated by a step in the gas temperature, without reaction. For a steady bed that loses heat from the gas to a wall the conductivity should not contain the exchange term (Cresswell and Dixon 1982), and for a strongly exothermic reaction the paper itself warns that Eq. 13 may be poorly fulfilled.
- 2026-12-23: the Reuse section said "`bed_groups` uses the paper's correlations". It uses Eq. 19 at every Reynolds number unless `nu` is passed; Eq. 19 holds only in the Reynolds range the paper prints for it, and `bed_groups` now warns outside that range.
- 2026-12-23: the page called the variance statement "derived here". Cresswell and Dixon (1982) had shown that Eq. 13 amounts to matching second moments, with the conduction in the fluid; the page derives the same for the solid profile and adds the higher cumulants.
- 2026-12-23: the page said the times of Fig. 4 "cannot be converted" to tau. Vortmeyer and Berninger (1982, Table 1) print one set of gas, solid and bed properties, used for their own calculations at Re = 5 to 1000 in beds of 0.1 to 1.0 m (p. 510); the page converts the times with them and compares with its fit. They do not say that Fig. 4 was computed with these values.
- 2026-12-23: the page said that the one-phase difference did not depend on the unprinted conductivity and gave one percentage for the gap between the exit variances of the two models without the bed length. The difference is of the same size for the two other conductivities tried, and the exit variance gap is for this bed only, not for shorter beds.
