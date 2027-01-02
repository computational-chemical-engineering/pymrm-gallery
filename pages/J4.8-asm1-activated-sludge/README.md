# J4.8: ASM1 activated sludge model

From Henze, M., Grady, C. P. L. Jr, Gujer, W., Marais, G. v. R. & Matsuo, T.,
*A general model for single-sludge wastewater treatment systems*, Water Research
**21**(5), 505-515 (1987), doi:10.1016/0043-1354(87)90058-3. This is the
abbreviated report of IAWPRC Scientific and Technical Report No. 1.

The IAWPRC Activated Sludge Model No. 1 (Henze and others, 1987) is one table: 8
biological processes down the side, 13 components across the top, a stoichiometric
coefficient in each box where the process changes the component, and the process
rates in the last column. **Once dinitrogen, which the table leaves out,
is added as a component, the printed table conserves charge and nitrogen exactly in
every process and COD in 6 <!-- claim: cod_closed_count --> of them; the other two miss by exactly the two-decimal
rounding of two printed conversion factors.** In a plug-flow lane at an operating
point and with parameter values chosen here, with the same return-sludge solids at every unaerated fraction, the
effluent holds least inorganic nitrogen, about 10.5 <!-- claim: tn_at_optimum_fine --> g N m⁻³, with half of the lane
unaerated. The paper advises no more than 50 %, because of sludge settling. The raw water
then needs 3.4 <!-- claim: alk_need_f50 --> mol m⁻³ of alkalinity to keep the outlet at the paper's alkalinity limit,
against 6.5 <!-- claim: alk_need_f0 --> mol m⁻³ with no unaerated zone, part of which comes from nitrogen the
return-sludge solids release.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source, paired with `index.ipynb` (`jupytext --sync`); edit this |
| `index.ipynb` | the executed page |
| `model.py` | the symbolic matrix, the composition vectors, the rates and the lane (`Lane`) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | the page's claims, written by its last cell and checked by CI |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/henze-1987-table1-components.csv` | the components, names and units |
| `data/henze-1987-table1-stoichiometry.csv` | the Petersen matrix, as expressions |
| `data/henze-1987-table1-rates.csv` | the process rate expressions |
| `data/henze-1987-table4-parameters.csv` | typical values at 20 °C |

Each CSV has a `.meta.yaml` provenance sidecar.

## Why this model

The model **is** a table. Reproducing it is the page, and the table is
**self-checking** once dinitrogen is added: the paper declares its components in COD, in nitrogen and in
molar charge, and those declarations force three conservation relations on every
row. Either they close or they do not, and there is no tolerance to negotiate.

## What the checks establish

- **Charge closes on every process, exactly**, as a symbolic identity in
  Y_H, Y_A, f_P, i_XB, i_XP, not at a sample parameter set.
- **Nitrogen closes on every process**, but only after adding a fourteenth
  component S_N2. Without it, process 2 leaves `(1-Y_H)/(2.86*Y_H)` g N per g of
  biomass grown anoxically, 0.16 <!-- claim: n_loss_no_n2_min --> to
  0.41 <!-- claim: n_loss_no_n2_max --> over Table 4's yield range, with nowhere
  to go. ASM2 and ASM3 add S_N2 as well.
- **COD closes on 6 <!-- claim: cod_closed_count --> processes, all but two.**
  The two residuals are `(Y_H - 1)/(1001*Y_H)` <!-- claim: cod_residual_p2_symbolic -->
  and `-1/(700*Y_A)` <!-- claim: cod_residual_p3_symbolic -->, and those are
  *exactly* the rounding of 20/7 to 2.86 and of 32/7 to 4.57. Put the exact
  fractions in and every balance is identically zero. This too needs S_N2, at
  -12/7 g COD per g N: without it process 2 misses `599(1-Y_H)/(1001*Y_H)`,
  0.27 <!-- claim: cod_gap_no_n2_min --> to 0.70 <!-- claim: cod_gap_no_n2_max -->
  g COD per g of biomass COD over the same yield range.
- **Printed coefficients are recovered by solving continuity for them.**
  Of the ten tried, 8 <!-- claim: coefficients_recovered_identically --> come back
  symbolically identical; the other 2 <!-- claim: coefficients_recovered_up_to_rounding -->
  differ by the same rounding. A single mis-read digit anywhere in the oxygen,
  nitrate, ammonium, alkalinity or X_ND columns would break this.
- **The paper's equation (3) is a free cross-check.** It writes out
  r₂ = ν₂₁ρ₁ + ν₂₂ρ₂ + ν₂₇ρ₇ in full, typeset separately from the matrix.
  Rebuilding it from the transcribed matrix column and the transcribed rate rows
  reproduces it exactly.

## The key insight, in one line

The paper's two conversion factors are two differences on one linear scale.
Reference nitrogen at -III (ammonium and organic amine, which is where dichromate
COD leaves it), then per gram of N the theoretical oxygen demand is 0 for NH₄⁺,
-12/7 for N₂ and -32/7 for NO₃⁻. So

- 32/7 - 12/7 = 20/7 = 2.857..., the printed **2.86**, nitrate to N₂
- 32/7 - 0 = 32/7 = 4.571..., the printed **4.57**, ammonium to nitrate

That is why a *single* COD continuity can cover both denitrification and
nitrification, and it is the point the whole page turns on.

## The reactor, and what it is for

A plug-flow lane with an unaerated head end, internal mixed-liquor recycle
(the Modified Ludzack-Ettinger arrangement; the paper's Fig. 2 draws a layout of
this kind as tanks in series) and return sludge, because the paper says its
hydrolysis model exists to produce "realistic space-time ... electron acceptor
profiles". `construct_convflux_upwind` + `construct_div` for transport with an
`{"outflow": True}` exit, `NumJac((n, 14))` + `newton` (guard bound just below zero)
for the steady state, and both returns inside the same Newton system: the inlet
value enters through `shapes_d` and the outlet value is the exit-face row of the
convection operator, so one solve replaces the fixed-point iteration on the
inlet. The settler is a separation point, as the paper allows: the dissolved
components of the return sludge are those of the lane outlet, except oxygen, which
is taken as used up; its particulates are chosen. The fixed-point iteration is kept as a second route: it needs
123 <!-- claim: picard_iterations --> lane solves, its updates shrinking by
0.83 <!-- claim: picard_contraction --> per iterate, close to the returned share of
the inlet, and agrees with the one-solve route to below
1e-8 <!-- claim: recycle_routes_gap --> g m⁻³.

Its job is to carry the same check through the
discretisation: at steady state the
flux of a conserved quantity through the lane can only change by what crosses
the boundary. Nitrogen and charge close to below
1e-8 <!-- claim: reactor_nitrogen_balance --> and below
1e-8 <!-- claim: reactor_charge_balance --> g m⁻³ d⁻¹ at every grid tried,
against an oxygen demand of 667 <!-- claim: lane_otr --> g m⁻³ d⁻¹; COD leaks
0.2127 <!-- claim: reactor_cod_leak --> g m⁻³ d⁻¹, which the two stoichiometric
residuals predict to below 1e-8 <!-- claim: reactor_cod_leak_vs_prediction -->
relative, and which falls to below 1e-8 <!-- claim: reactor_cod_leak_exact_factors -->
g m⁻³ d⁻¹ with the exact fractions. For a conservative scheme at a converged
solve this is an identity: the balances test the operators, the solve and the
numeric matrix, not the transcription a second time.

Grid refinement on n = 100 to 1600: effluent ammonia and soluble organic
nitrogen converge at first order, observed orders from successive differences
at least 0.9 <!-- claim: lane_order_min --> and at most
1.1 <!-- claim: lane_order_max -->; the other outlet values are not yet in the
asymptotic range on that ladder (orders below 0.8 <!-- claim: lane_order_preasymptotic_max -->),
and total inorganic nitrogen on the sweeps' 100-cell grid differs from the
1600-cell value by 0.7 % <!-- claim: tn_grid_change --> at 30 % unaerated and by about 1 % at the optimum.

## What the alkalinity column is for

The paper says what it is for (p. 510): an alkalinity balance shows whether a
configuration "allows sufficient recovery of alkalinity during denitrification to
maintain the pH in the proper range". It prints no number for a plant.

Charge continuity alone says denitrification returns exactly half the alkalinity
nitrification destroys, a ratio of 2 <!-- claim: alk_nit_den_ratio --> with no
parameter in it. On the lane (an operating point of ours: the paper gives none,
100 cells per lane), total inorganic nitrogen is lowest at an unaerated fraction
of 0.50 <!-- claim: tn_optimum_fraction -->, 10.59 <!-- claim: tn_at_optimum -->
against 47.21 <!-- claim: tn_no_anoxic --> g N m⁻³ with no anoxic zone, a
78 % <!-- claim: tn_reduction_at_optimum --> reduction. The paper advises an
unaerated fraction of at most 50 %, because of sludge settling (p. 514); for
these solids the optimum lies at that limit, and the sweep beyond it is outside the paper's range.

The raw-water alkalinity that keeps the outlet at the paper's 50 g CaCO₃ m⁻³ is
6.46 <!-- claim: alk_need_f0 --> mol m⁻³ with no anoxic zone,
4.59 <!-- claim: alk_need_f30 --> at 30 % unaerated and
3.40 <!-- claim: alk_need_f50 --> at 50 %. With these return-sludge solids, the
6 mol m⁻³ of this page's raw water is too little with no anoxic zone and enough at 30 and
50 %. The solids are chosen and do not close over the lane, and they release nitrogen: at
30 % unaerated 51.6 <!-- claim: n_out_soluble --> g N m⁻³ leaves in solution, nitrogen gas
included, against 45 in the raw water. Those 45 alone could need at most
1 + 30/14 + 45/14 = 6.36 mol m⁻³. In a plant the solids follow from the sludge age, which this
page does not solve; the optimum and the requirement change with it. The charge
balance over lane and settler gives the same requirement from the outlet ammonium
and nitrate alone, to below 1e-8 <!-- claim: alk_need_charge_gap --> mol m⁻³.

## Not decided by inference

**Table 4 prints one parameter row more** than the nineteen the paper says the
model has. The extra is a second ammonification coefficient: `k_a = 0.016`
m³(g cell COD·day)⁻¹ in the right place in the kinetic block, and `k_A = 0.08`
m³ COD (g·day)⁻¹ appended after `b_A` under a symbol defined nowhere. Both
subscripts were re-read at 8× magnification. Both rows are in the CSV; the
reactor is run at both. The larger value moves soluble organic nitrogen by
-79 % <!-- claim: ka_snd_rel_change --> and raises effluent inorganic nitrogen by
14 % <!-- claim: ka_tn_rel_change -->, while soluble nitrogen in total moves by
-0.4 % <!-- claim: ka_soluble_n_rel_change -->: the nitrogen moves from the
organic pool into nitrate. No kinetic parameter enters any continuity check, so
nothing in the validation depends on the choice.

## Traps met while building this

- **A fixed point on the inlet value contracts at about the returned share of the
  inlet** per iterate; placing the returns inside the Newton system removes the
  iteration.
- **Oxygen decays to zero in the unaerated cells.** A Newton bound at zero takes more iterations,
  and on a fine grid the iteration can stop on that bound. A guard bound just below zero,
  `bounds=(-1e-3, None)`, converges, if the rates are smooth through zero. With rates
  clipped at zero it often does not converge, or takes many more iterations.
- **The PDF text layer is unusable** for this paper's tables: 1/Y_H comes out as
  `I / r~` and (4.57-Y_A)/Y_A as `4 . 5 7 - Y4 / Y,~`. Journal pages 506, 507 and
  513 were rendered at 600 dpi and read as images.

## No experimental data, deliberately

The abbreviated report contains no worked example, no calibrated plant and no
dataset. Its one data figure is reproduced *from* Ekama et al. (1986) to
illustrate a measurement procedure. Re-simulating the model and calling the
result data would be circular, so the page says there is none and lets the
continuity checks carry the weight, which is the stronger test anyway, because
they admit no free parameter.

## Corrections

- 2026-11-19. The page said of the two ammonification values "The choice moves
  soluble organic nitrogen appreciably and effluent" ... "inorganic nitrogen very
  little". Effluent inorganic nitrogen rises by
  14 % <!-- claim: ka_tn_rel_change --> at the larger value; what changes
  little is soluble nitrogen in total
  (-0.4 % <!-- claim: ka_soluble_n_rel_change -->).
- 2026-11-19. The page said "using `c[-1]` puts a spurious 1e-3 into an
  otherwise machine-precision balance." Under its zero-gradient exit, nitrogen
  and charge read from the last cell still close to below
  1e-8 <!-- claim: zg_last_cell_balance --> g m⁻³ d⁻¹, since every face carries
  the same flux of a conserved quantity; only COD, which has a source along the
  lane, moves, by 0.53 <!-- claim: zg_last_cell_cod_shift --> g m⁻³ d⁻¹ with the
  exact fractions.
- 2026-11-19. The page said the COD leak "is grid independent, which"
  ... "numerical error would not be". It moves by
  0.17 % <!-- claim: reactor_cod_leak_grid_change --> between 75 and 300 cells:
  a discretisation-dependent value, small against the leak itself.
- 2026-12-23. The page said the raw-water alkalinity needed is 3.37 mol m⁻³ with no
  anoxic zone, 1.48 at 30 % unaerated, 0.26 at 50 % and zero at 0.566, and that the
  6 mol m⁻³ of its raw water lies "above all three". Those numbers rested on a return
  sludge held at 4 mol m⁻³ alkalinity and 8 g m⁻³ nitrate N whatever the lane
  discharged. With the dissolved part of the return sludge equal to the outlet they are
  6.46 <!-- claim: alk_need_f0 -->, 4.59 <!-- claim: alk_need_f30 --> and
  3.40 <!-- claim: alk_need_f50 -->, and, with the chosen return-sludge solids,
  6 mol m⁻³ is too little with no anoxic zone. The lowest total inorganic nitrogen is
  10.59 <!-- claim: tn_at_optimum --> g N m⁻³, not 8.73, against
  47.21 <!-- claim: tn_no_anoxic --> with no anoxic zone, not 26.85.
- 2026-12-23. The page said the paper gives the alkalinity threshold "and then never
  computes where a plant sits relative to it", and that the design question "is not
  asked". The paper asks it on p. 510 and gives the use of the column; it prints no
  number for a plant.
- 2026-12-23. The page said the added dinitrogen "affects nothing else" and that the
  only defect of the printed matrix is two fractions rounded to two decimals. The
  nitrogen and the COD balance of process 2 both need the added component.
- 2026-12-23. The page advised to let the three balances supply the electron acceptor,
  the ammonium and the alkalinity of a new process. That holds for an aerobic process.
  An anoxic one has the nitrogen gas as a fourth unknown, to be tied to the nitrate
  first; otherwise the row comes out as nitrate reduction to ammonium.
- 2026-12-23. The page said oxygen is "held at 2 g m⁻³ in the aerated section"; it is supplied
  towards that level and stays below it (the notebook prints the range). A panel title said
  "denitrification gives back half of it"; half is the ratio per gram of nitrogen, not the
  share this lane recovers.
- 2027-01-02. The page said of the two alkalinity needs "part of both comes from nitrogen
  those solids release". That holds with no unaerated zone, not with half of the lane
  unaerated.
- 2027-01-02. The page said the table has "a stoichiometric coefficient in each box". A box is
  blank where the process does not change the component.
- 2027-01-02. The page advised to tie nitrogen gas to nitrate with `recover_cell` in process 2.
  The function makes that tie only when the nitrogen gas cell is already filled; the reuse
  section now gives the call for an empty cell.
- 2027-01-02. The page said a Newton bound at zero "would hold those cells and stop the
  iteration". It usually reaches the same lane in more iterations; on a fine grid it can stop.
