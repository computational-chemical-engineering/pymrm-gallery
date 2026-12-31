# A3.6: Calderbank & Moo-Young, continuous-phase heat and mass transfer in dispersions

Calderbank, P. H. & Moo-Young, M. B., *The continuous phase heat and mass-transfer
properties of dispersions*, **Chemical Engineering Science 16** (1961) 39-54,
doi:[10.1016/0009-2509(61)87005-X](https://doi.org/10.1016/0009-2509(61)87005-X).

> **Citation trap on this file.** The PDF's text layer prints the header as
> *"1981 … Vol 19"* and corrupts one running footer to 1991. The citation above
> was established from the article's **own printed header on a 300 ppi page
> image**, cropped and enlarged with nearest-neighbour interpolation:
> *"Chemical Engineering Science, 1961, Vol 16, pp 39 to 54 Pergamon Press Ltd,
> London"*. The running footers on journal pages 41, 45, 47, 49, 51 and 53 independently read *"Vol 16, Nos 1 and 2
> December, 1961"*, and the PII `0009-2509(61)87005-X` encodes 61.

- **Structures:** `S3` (1-D steady BVP), `S4` (1-D marched PDE)
- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (the stagnant sphere, the boundary layer and its two closed forms),
  tested by `test_model.py`. The paper's algebra, the ladders and the break table
  stay in the notebook.
- **Runtime:** about 35 s.

## What the page shows

This page is about the mass-transfer coefficient `k_L` in the fluid around bubbles, drops or solid particles that move freely under
gravity. **Calderbank and Moo-Young (1961) give two equations in which it depends on the physical properties alone, not on size or
stirrer power: for solids, small drops and bubbles below about `0.5` to `0.9 mm`, which behave as rigid spheres, `k_L` goes with `D^(2/3)` (eq. 1, constant
`0.31`); for bubbles above about `2½ mm`, in a shallow pool without surface-active impurities and at a gas rate that is not high, it
goes with `D^(1/2)` (eq. 2, constant `0.42`).** A solved boundary
layer along an interface that is held still or allowed to move gives the same two exponents, and shows what lies between them. The
page also repeats the paper's arithmetic; two results do not follow from the printed numbers: eq. (7) for packed beds, and the
Reynolds number at which eq. (9) for pipes meets the Chilton-Colburn correlation. It does not test the fitted constants `0.31`,
`0.42` and `0.13`, because nearly all measured points stand only in the paper's figures, which are not digitised here.

## Agreement

| Check | Result |
|---|---|
| Froessling + Allen against the printed `0.28` | -1.43 % <!-- claim: c28_rel_dev --> (0.276 <!-- claim: c28_value --> rounds to the printed `0.28`); the paper's own `0.28` and ¼ imply a Froessling coefficient of 0.5600 <!-- claim: froessling_implied_by_paper --> |
| Friedlander + Stokes against the printed `0.34` | -0.12 % <!-- claim: c34_rel_dev --> (0.3396 <!-- claim: c34_value --> rounds to the printed `0.34`) |
| Allen's printed ¼ against his drag law `C_D = 10 Re^(-1/2)` | 0.2610 <!-- claim: allen_quarter_from_drag_law -->, +4.4 % <!-- claim: allen_quarter_rel_dev --> |
| eq. (5) + Chu → the printed `P/v`, eq. (10) exponents, page 44's Rayleigh form | three exact identities, each below 1e-12 <!-- claim: chu_identity_resid --> |
| eq. (6) prefactor `0.13 × 35.4^(1/4)` | 0.317098 <!-- claim: eq6_prefactor_derived --> against `0.318`, -0.28 % <!-- claim: eq6_prefactor_rel_dev --> |
| eq. (7) from eq. (6) at `Σ = 0.41` | **does not close**: as printed -48.0 % <!-- claim: eq7_from_printed_eq6_rel_dev -->, with `Σ^-1` -5.7 % <!-- claim: eq7_from_sigma_inverse_rel_dev --> |
| eq. (9) prefactor `0.13 × 0.0396^(1/4)`, a control of the arithmetic | 0.0579919 <!-- claim: eq9_prefactor_derived --> against `0.058`, -0.014 % <!-- claim: eq9_prefactor_rel_dev -->; the printed `0.0396` is 0.25 <!-- claim: blasius_printed_over_group --> of the 0.158 <!-- claim: blasius_group_constant --> the Blasius friction factor gives for that group, and that value gives 0.082 <!-- claim: eq9_constant_blasius_group --> `N_Re^-0.31`, 20 % <!-- claim: blasius_eq9_over_cc_hi --> to 54 % <!-- claim: blasius_eq9_over_cc_lo --> above Chilton-Colburn over 2000-20,000 |
| eq. (9) against Chilton-Colburn | **does not hold as stated**: crossing at `N_Re` = 4480 <!-- claim: pipe_cross_Re -->, not 10,000; largest deviation over 2000-20,000 is 15.2 % <!-- claim: pipe_maxdev_over_range --> |
| small-bubble `D_L` printed `× 10^-4` | eq. (1) stands 21.2 <!-- claim: eq1_window_hi_printed_exponent --> times above the row's own `k_L` ceiling; `× 10^-6` gives 0.983 <!-- claim: eq1_window_hi_over_printed --> of it, and 0.64 <!-- claim: eq1_window_lo_over_printed --> of the row's floor |
| the control: large-bubble row, eq. (2), as printed | 0.818 <!-- claim: eq2_window_lo_over_printed --> and 0.896 <!-- claim: eq2_window_hi_over_printed --> of the printed window ends, no adjustment |
| pymrm sphere, the stagnant floor `2.0` | -3.34e-5 <!-- claim: sh_stagnant_rel_dev --> at 800 cells, second order; the Richardson limit below 1e-6 <!-- claim: sh_richardson_rel_dev --> from 2 |
| pymrm boundary layer against Lévêque and Higbie | -1.43e-4 <!-- claim: leveque_rel_err_raw --> and -1.60e-4 <!-- claim: higbie_rel_err_raw --> at 800 cells and 800 steps; first order in the step, second in the cells; the two-axis limit below 1e-7 <!-- claim: leveque_rel_err_xy_extrap --> |
| exponents `d ln k / d ln D` in the two limits | 2/3 and 1/2 to round-off: fixed by dimensional analysis, an implementation check |

Deviations are `(computed − printed)/printed`.

## What pymrm adds

The operators of the two linear problems, the spherical shell and the marched
layer, and the flux reads; with them the transition becomes a number. The paper
describes the transition in several places (Fig. 3's intermediate bubbles, the froths
of Fig. 4, deep pools, surface-active agents, high gas rates) and models it nowhere. Written as `u(y) = u_s + γ̇ y`, one group `Λ`
controls it, the exponent falls at every step of the scan from 2/3 to 1/2, it is
halfway at `Λ` = 0.2721 <!-- claim: lambda_half --> and within `10 %` of the mobile end
by `Λ` = 1.51 <!-- claim: lambda_within_10pct_mobile -->. The paper's two
correlations are the two ends of one curve. The paper's algebra, which carries the
rest of the page, is NumPy and sympy; from pymrm it uses only `pymrm.checks.find_roots`, for
the crossing of eq. (9) with Chilton-Colburn.

## What this page does NOT do

- **It does not test `0.31`, `0.42` or `0.13`.** Those are regression lines through
  Figs 1, 2 and 6. The evidence about them is the points in those figures, and no
  figure is digitised here. The Range of Variables table prints four single points of
  the eq. (1) data; they imply constants of 0.21 <!-- claim: single_point_const_min --> to 0.51 <!-- claim: single_point_const_max --> around the fitted `0.31`.
- **The corner evaluations of eqs. (1) and (2) against the Range of Variables
  table are a goodness of fit, not a validation**: those constants were fitted to
  the very runs whose `k_L` ranges they are compared with. What they can see is a
  wrong power of ten.
- **The boundary layer does not predict the constants.** It reproduces the
  exponents and the interpolation; `0.31` and `0.42` absorb bubble shape, slip
  velocity and swarm hindrance, none of which a flat interface contains. Its two
  pure limits are fixed by dimensional analysis, so the exponents test the
  implementation rather than the physics.
- **It shares a limit with `A3.3`.** The mobile branch reduces to the penetration
  problem Danckwerts' page solves; this page checks against the closed form, not
  against `A3.3`'s output. No number, dataset or sentence from `A3.1`, `A3.3` or
  `A3.4` is reused here.

## Corrections

- 2026-12-31: said of two further rows of the $D_L$ column that they are "unusable", and in the data file that they print diffusivities "that cannot be right in any phase". They do not fit the
  paper's own Figs. 1 and 4 as printed; read by eye, those figures fit the powers `10^-4` and `10^-5`.
- 2026-12-31: said that neither equation "had been tested on gas-liquid dispersions, for a simple reason: nobody could measure interfacial area in a bubble swarm". The paper (p. 41) says the equations had not been tested with gas bubbles over extreme variations of diffusion coefficient and liquid viscosity; the lack of area measurements is its reason for the present work (p. 40).
- 2026-12-31: said "the two `This work` rows of the Range of Variables table on journal pages 42-43", "the running footer on journal pages 44, 47, 49 and 51" and "the four competing suspension-power laws". The table stands on journal page 43 with five `This work` rows, the footers are on pages 41, 45, 47, 49, 51 and 53, and the paper prints three suspension-power laws besides eq. (10) (Kneule, Zwietering, Oyama and Endoh).
- 2026-12-31: said of the exponent "Near 1/2 the interface moves with the liquid, near 2/3 it is rigid, and above 2/3 a stagnant film or shell takes part."
  A fast first-order reaction at a rigid wall gives 0.50 <!-- claim: exp_reaction_rigid --> in this layer's solver, and a profile `u ∝ y^2` gives 0.75 <!-- claim: exp_profile_y2 -->, with no moving interface and no stagnant film.
- 2026-12-31: said "A reacting solute makes the problem nonlinear and needs `newton` per step." A first-order reaction keeps the problem linear (the `k1` attribute of `BoundaryLayer`); a nonlinear rate needs `newton`.
- 2026-12-31: said "Eq. (7) should not be used" and, for a packed bed, "for the reason in section 4". Eq. (7) does not follow from the printed eq. (6), but over `N_Re` = 100 to 10,000 its largest deviation from Fallat's correlation is 4.6 % <!-- claim: fallat_dev_printed_eq7 -->, against 6.4 % <!-- claim: fallat_dev_sigma_inverse --> for the nearer reading of eq. (6).
- 2026-12-31: said that Baird's equation and eq. (2) coincide at one diameter per liquid, "none of which falls inside the 0.20-0.80 cm".
  The diameter grows with the viscosity: it lies inside the diameters of the large-bubble runs for liquids of density 1 g/cm3 from 1.8 <!-- claim: baird_inside_visc_lo_cP --> to 14.3 <!-- claim: baird_inside_visc_hi_cP --> cP.
- 2026-12-31: said the page uses Allen's equation "EXACTLY as Calderbank & Moo-Young print it". The paper prints it (p. 52) without the
  power 1/3 and with $u_c$ for $\mu_c$; the page uses the form with both, the only one whose units close, and the constant 1/4 as printed.
- 2026-12-31: gave as the paper's own terms "a deep pool where a large bubble has had time to accumulate a skin" and said of the
  transition "All three say the interface stops moving". The paper (p. 46) says the coefficient of a large bubble falls with height or
  residence time in deep pools, and that this is probably associated with the properties of the wake behind the bubble; describing the
  transition by the interface velocity alone is this page's own model.
- 2026-12-31: said "This paper contains no individual measurement". The Range of Variables table (p. 43) prints four single
  points of the eq. (1) data; they imply constants of 0.21 <!-- claim: single_point_const_min --> to 0.51 <!-- claim: single_point_const_max --> around the fitted `0.31`.
- 2026-12-31: said that eqs. (1) and (2) give the same $k_L$ "at exactly one Schmidt number, $N_{Sc}^\star = (0.42/0.31)^{6}$". The
  crossing is at $(0.31/0.42)^6$ = 0.1617 <!-- claim: crossover_Sc -->, and both data rows lie wholly above it.
- 2026-12-31: said that "if the pipe chain reproduces, eq. (4)'s constant, the definition of $j_d$ and the flow-work argument are sound".
  The chain reproduces eq. (9)'s arithmetic, which shows the transcription, not the soundness: the printed Blasius constant
  is 0.25 <!-- claim: blasius_printed_over_group --> of the 0.158 <!-- claim: blasius_group_constant --> the Blasius friction factor gives for that group.
- 2026-12-31: said that "the packed-bed problem is localised to
  the voidage". The voidage group accounts for most of the gap; with `Σ^-1` a gap of -5.7 % <!-- claim: eq7_from_sigma_inverse_rel_dev --> remains.
- 2026-12-27: said that eqs. (1) and (2) differ "only in the" Schmidt exponent. Their constants differ too.
- 2026-12-27: advised eq. (2) for clean large bubbles in a shallow pool without the paper's third condition, a
  gas rate that is not high (pp. 46 and 47), and eq. (1) for every bubble below about 2½ mm, although `k_L` rises between
  about 0.5 to 0.9 mm and 2½ mm (Fig. 3); and said that the exponent "tells which transport mechanism a model is in"; eqs. (1)
  and (4) share 2/3 with different mechanisms.
- 2026-12-27: said that the algebra "owes pymrm nothing" (one crossing uses `find_roots`), and that everything
  attributed to the cited authors is printed in the paper (Froessling's 0.552 and Allen's 10 are not).
- 2026-11-09: said Fallat's measured j-factor was compared "over three decades".
  The comparison runs from `N_Re = 100` to `10,000` (a range chosen here; the paper does not print Fallat's), two decades; over that range
  eq. (7) is within 4.6 % <!-- claim: fallat_dev_printed_eq7 --> of Fallat, the
  `Σ^-1` reading within 6.4 % <!-- claim: fallat_dev_sigma_inverse --> and the
  chain's own exponents within 28.0 % <!-- claim: fallat_dev_chain -->.
- 2026-11-09: listed "doubling the far field by 8.4e-7" among the boundary
  layer's error sources. That study held the cell count fixed, so the doubled
  height doubled every cell. With the cell error removed by extrapolation on a cell
  ladder at each height, doubling the far field moves the mean coefficient of
  either branch by less than 1e-8 <!-- claim: bl_domain_effect -->.
- 2026-11-09: said the boundary-layer march gave "Observed orders 1.11 and 1.09
  in the march step". Those orders were read on a ladder that refined the cells
  together with the step. Refined alone, the step gives orders 0.9994 <!-- claim: leveque_x_order_min -->
  to 0.9997 <!-- claim: leveque_x_order_max -->
  on the Lévêque branch and 0.9997 <!-- claim: higbie_x_order_min --> to 0.9998 <!-- claim: higbie_x_order_max -->
  on the Higbie branch, the first order of
  backward Euler.

## Rebuilding

```bash
jupytext --sync index.py                 # keep index.py and index.ipynb paired
python ../../scripts/run_kernels.py .     # execute under the three BLAS kernels
```

No PDF needed: both datasets are committed CSVs in `data/`.
