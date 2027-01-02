# B1.1 + B1.5: Thiele modulus and the Weisz-Hicks non-isothermal pellet

**The effectiveness factor eta compares the rate of a catalyst pellet with the rate
it would have at surface conditions throughout; in an isothermal pellet with
first-order kinetics it never exceeds 1. When the reaction heats the pellet
strongly, eta can pass 100, and the same pellet can have three steady states: cold, ignited, and an
unstable one between them. For a sphere without film resistance and with an
activation energy of 20 R T_s, the three states exist for Thiele moduli
R sqrt(k/D_eff) (radius R, rate constant k at the surface temperature) from
0.297 <!-- claim: phi_fold_lower --> to 0.572 <!-- claim: phi_fold_upper --> at
a Prater number (largest relative temperature rise) beta = 0.6, and eta reaches
151 <!-- claim: eta_max_beta08 --> at beta = 0.8. Such beta are of the
order of the upper limit that Weisz and Hicks estimate; at the largest value they give for
gel-type oxide catalysts at 600 K,
0.023 <!-- claim: beta_max_oxide_600K -->, eta stays at or below 1.**

- **Structures:** `S3` (1D steady BVP), `S10` (constrained continuation)
- **References:** Thiele (1939) I&EC 31(7) 916-920, doi:10.1021/ie50355a027;
  Weisz & Hicks (1962) Chem Eng Sci 17(4) 265-275, doi:10.1016/0009-2509(62)85005-2
- **Runtime:** about 1 min
- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`,
  tested by `test_model.py`

## Results

Isothermal eta matches the exact closed form to 2.2e-4 <!-- claim: isothermal_max_rel_error_phi_le_30 -->
for phi <= 30 across slab, cylinder and sphere, with second-order convergence
in all three (the slab's observed 2.96 at phi = 5 is pre-asymptotic: its h^2
coefficient is small there; at phi = 1 it shows 2.0). At phi = 100 the error grows to 6.5e-3 <!-- claim: isothermal_max_rel_error_all_phi -->
because the surface layer is only two cells thick; refining to n_r = 1600 brings
it to 1.9e-5 <!-- claim: isothermal_err_phi100_n1600 -->.

Non-isothermal: at beta = 0.6, gamma = 20 the fold spans
0.2973 <!-- claim: phi_fold_lower --> < phi < 0.5719 <!-- claim: phi_fold_upper -->,
and phi = 0.4123 <!-- claim: phi_probe --> has three steady states, a
38 <!-- claim: ignited_over_extinguished -->x spread at a single Thiele modulus.
Reference and pymrm agree on all three branches, including the unstable middle
one:

| branch       | shooting reference (root-found) | pymrm (Newton at fixed phi, n_r = 400) |
|--------------|--------------------|--------------------|
| extinguished | 1.1731 <!-- claim: eta_extinguished --> | 1.1731 <!-- claim: eta_extinguished_pymrm --> |
| unstable     | 6.2055 <!-- claim: eta_unstable --> | 6.2054 <!-- claim: eta_unstable_pymrm --> |
| ignited      | 44.450 <!-- claim: eta_ignited --> | 44.450 <!-- claim: eta_ignited_pymrm --> |

Weisz and Hicks drew these curves complete, unstable branch included (their Fig. 2);
the shooting reference is their method (their Section VI). At this gamma and the beta of
the diagram (up to 0.8) the largest number of states at one phi is 3 <!-- claim: max_states_gamma20 -->; a steeper reaction
(gamma = 40, beta = 0.6, phi = 0.28) has 5 <!-- claim: n_states_steep -->.

The branch is traced by `pymrm.continuation` in the centre concentration, with
phi^2 as an unknown, so it is single-valued and has no folds in the swept
parameter. The folds are located on the shooting reference, refined from a scan.

The page's own warm-start loop traces the same branch to below 1e-9 in phi^2. The
rate is not clipped at zero and the solves pass no bounds (pymrm pitfall P9).
Reading the folds off 900 samples and interpolating the states instead is
computed beside the refined values: it shifts the states by up to 3e-3, which
would look like a discretisation error.

## Data

**Provenance tier 6 - not experimental.** Thiele (1939) is analytical and
Weisz-Hicks (1962) is computational; neither reports measurements. Validation is
against exact solutions and an independent shooting reference. Experimental
effectiveness-factor data exists elsewhere and would make a good companion page.

## Corrections

- 2026-10-30: stated that eta exceeds 1000 and the pellet runs a thousand times
  faster than its surface conditions; the largest eta on the diagram is 151, at
  beta = 0.8.
- 2026-10-30: stated that the middle branch is unreachable by Newton however the
  guess is chosen; Newton at fixed phi converges there from a guess close to it.
- 2026-10-30: stated that the discretisation is pinned to 1e-4; it is 2.2e-4.
- 2026-10-30: quoted a 0.3 % pymrm-vs-reference gap at the probe modulus (6.225
  against 6.207); that was linear interpolation, and the difference is about 1e-5.
- 2026-10-30: printed one mean convergence order, 2.35; each geometry is second
  order (the slab's 2.96 at phi = 5 is pre-asymptotic).
- 2026-10-30: stated the upper fold as 0.57179, read off samples; refined, it is
  0.57186.
- 2026-12-22: stated under "What pymrm adds" that "Weisz and Hicks could report
  points; the fold between them had to be inferred." They drew the complete S-curves,
  unstable branch included (their Fig. 2), by choosing the centre value and
  integrating outward (their Section VI), the method of this page's shooting reference.
- 2026-12-22: advised under "Reuse", for an external film resistance, to "change the
  surface boundary condition from `{"a":0,"b":1,"d":1}` to a Robin condition". That
  is right for the isothermal pellet; for the non-isothermal one the rate `wh_rate`
  then holds only when the heat and mass Biot numbers are equal, and otherwise the
  temperature also depends on the surface concentration and on the ratio of the two Biot
  numbers (`B1.6`); solving it as a second field with its own film condition covers that.
- 2026-12-22: stated that at phi = 100 the error grows "because the surface layer is
  thinner than a cell"; at n_r = 200 the layer, 1/phi, is two cells thick.
- 2027-01-02: advised under "Reuse", for other kinetics, to "keep the rate smooth and first
  order through zero". That is not enough: a Michaelis-Menten rate meets it and has a pole
  below zero, and Newton can then converge to negative concentrations and report success.
  Give `bounds=(0.0, np.inf)`. The rate must also be 1 at the surface for `eta_from`.
- 2027-01-02: listed `D1.4` as a fixed bed with resolved pellets; that page uses the
  isothermal closed form of eta in the bed.
