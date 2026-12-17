# D2.5: One- and two-phase packed-bed heat models (Vortmeyer and Schaefer, 1974)

How equivalent are the one-phase and the two-phase model of a packed bed heated by a gas?
Vortmeyer and Schaefer's axial conductivity lambda_ax = lambda_0 + mdot^2 c^2/(h a) (their
Eq. 15) is the exact variance closure of the two-phase model in an unbounded bed; the page solves both models
with pymrm in the paper's own Fig. 4 bed, measures their difference, recovers the unprinted
solid conductivity from the digitised Fig. 4, recomputes the correlation comparison of
Figs. 1 and 2, and compares the two sets of boundary conditions through exit-curve moments.

- **Structures:** `S4` (transient convection-dispersion), `S7` (two-phase exchange)
- **Reference:** Vortmeyer & Schaefer (1974), Chem. Eng. Sci. 29, 485-491,
  doi:10.1016/0009-2509(74)80059-X
- **Status:** published in `models.yaml`
- **Runtime:** about 2 min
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
0.28 <!-- claim: offset_over_line_width --> of the drawn line width; at the foot the paper's dashed line is
visible beside the solid one.
Eq. 17 with the paper's Nu correlations gives a delta inside Yagi's band only for Re 7.03 <!-- claim: Re_cross_eq18_delta07 -->
to 8.81 <!-- claim: Re_cross_eq18_delta08 --> in Fig. 1 and from Re 28.7 <!-- claim: Re_cross_eq19_delta07 --> to the end of
Fig. 2; the paper prints neither Yagi's points nor their scatter, so its "within experimental accuracy" is not
tested.

## Data

- `data/vortmeyer-schaefer-1974-fig4.csv`: Fig. 4 (p. 489) digitised from a 600 dpi render,
  pixel columns of both line edges kept; reading error in the sidecar.
- `data/vortmeyer-schaefer-1974-printed-numbers.csv`: the printed constants used, with page.
- `data/vortmeyer-schaefer-1974-statements.csv`: the quoted statements under test.
- `data/check_values.csv`: independent check values (Laplace route), asserted by the page.
