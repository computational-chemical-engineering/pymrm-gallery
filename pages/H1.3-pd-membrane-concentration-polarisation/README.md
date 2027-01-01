# H1.3: Caravella, Barbieri and Drioli (2009): concentration polarisation in Pd membranes, and a film with a length-averaged coefficient tested against a laminar tube

A. Caravella, G. Barbieri and E. Drioli, "Concentration polarization analysis in
self-supported Pd-based membranes", *Sep. Purif. Technol.* **66**, 613-624 (2009),
doi:10.1016/j.seppur.2009.01.008.

A Pd membrane lets only hydrogen through, so the gas at the wall is poorer in hydrogen than
the bulk: concentration polarisation. Caravella, Barbieri and Drioli (2009) calculate the
fraction of the driving force that is lost in this way (CPC, their Eq. 13) from a gas film
with a Sherwood correlation, which for laminar flow is, read with the module length, an
average over the tube; this page tests such a film against a resolved 2-D laminar tube of its own, with developed flow and without axial diffusion.
**The test has a feed of equal parts hydrogen and nitrogen, a permeate at 5 % of the feed pressure, strong polarisation (CPC 0.71 <!-- claim: r5_cpc_exact --> at the inlet, by the exact film with this average) and a hydrogen partial-pressure depletion of 5.7 <!-- claim: r1_depl_pct --> % along the tube;
there the exact film solution (nitrogen stagnant) with this average gives the hydrogen recovery of the whole tube 0.53 <!-- claim: r1_rec_gap_pct --> % high, but understates the polarisation at the outlet (CPC 0.72 <!-- claim: r1_cpc_avg_film --> against 0.80 <!-- claim: r1_cpc_2d -->).
With the film relation as the paper prints it (Eq. 1 with Eq. 7) the recovery is far too low (-31 <!-- claim: r1_rec_pr_gap_pct --> %) and the outlet CPC nearly right, the latter only near this composition: with 80 % hydrogen in the feed, at the same flow, membrane and pressures, it is 0.14 <!-- claim: r1_cpc_pr_gap_xin08_abs --> too high.**
This is no verdict on the maps of the paper, which are for higher Re, nor on its laminar test case (Re of about 115), where by the page's estimate the flow is not developed.

**Background.** The paper computes CPC from the film model at "a generic point of the
tube-in-tube membrane purifier" (p. 615), with the Sherwood correlations of Eq. (9). In its
section on the maps, at Re of "≈2100–8000" (Table 4), it says of its CPC calculations that "the results are valid in every position of
the separation equipment", given the bulk driving forces, the membrane permeance and the flow
there (p. 618); above the switch of Eq. (9) to its second branch the correlation contains no length. Its one case at low Re (about 115) is the comparison with Peters et al. (Table 5), for which it averages the fluxes at inlet and
outlet (p. 623). The laminar branch of Eq. (9) contains a length L; read as the module length,
it is the Lévêque coefficient averaged over the tube. The catalogue also cites an IJHE (2015)
paper, which was not available: the page is built from the 2009 paper only. Resolved models of
this polarisation exist: for systems with Pd-based membranes the paper names its refs. [14] and [15] as "complex 3D" models (p. 614; [14] is a two-dimensional reactor model),
and its ref. [26] is a computational fluid dynamics study of H2/CO separation membranes;
this page's model is kept as simple as the film it tests.

- **Structure:** `S6` (2-D steady, marched along the tube; the catalogue line says S6+S7, but
  the permeate is pure H2 at fixed pressure, so there is no second domain), tier T1, data
  tier 6 (nothing measured is fitted).

## Findings

- **With the exact film and a developed velocity profile, the averaged coefficient gets the
  module total nearly right and the outlet CPC wrong.** At the test condition (Gz 500; its
  inputs are chosen so that the 2-D depletion, 5.677 <!-- claim: r1_depl_pct --> %, and the inlet CPC lie at
  the level of the paper's case at Re of about 115) a module built on the exact Stefan film with
  Eq. (9)'s averaged coefficient recovers 0.10802 <!-- claim: r1_rec_1d --> of the inlet H2
  against 0.10744 <!-- claim: r1_rec_2d --> from the 2-D solve
  (0.53437 <!-- claim: r1_rec_gap_pct --> %), but its outlet CPC is
  0.72028 <!-- claim: r1_cpc_avg_film --> against 0.80081 <!-- claim: r1_cpc_2d --> (every film
  value here is taken at the 2-D cup-mean fraction at the outlet). A local Lévêque coefficient
  gives 0.80287 <!-- claim: r1_cpc_local_film -->. The mean of the inlet and outlet film fluxes
  (the averaging of p. 623, here with the exact film) is
  0.55193 <!-- claim: r1_recipe_gap_pct --> % above the 2-D module mean. The film relation the
  paper prints, Eq. (1) with Eq. (7), does the opposite at this condition: the module recovers
  0.07387 <!-- claim: r1_rec_pr --> of the inlet H2
  (-31.249 <!-- claim: r1_rec_pr_gap_pct --> %) and its outlet CPC is
  0.80776 <!-- claim: r1_cpc_pr --> (+0.0069444 <!-- claim: r1_cpc_pr_gap -->). At other inlet
  fractions the module total of the exact film is less exact: -2.8424 <!-- claim: r1_rec_gap_xin08_pct --> %
  at `x_in = 0.8` and +2.7999 <!-- claim: r1_rec_gap_xin02_pct --> % at `x_in = 0.2`, and the outlet CPC of the printed relation is no longer close: +0.138 <!-- claim: r1_cpc_pr_gap_xin08_abs --> at `x_in = 0.8` and -0.036 <!-- claim: r1_cpc_pr_gap_xin02_abs --> at `x_in = 0.2` (same Gz, Da and theta). The Richardson error
  estimates of the 2-D values are 1e-6 <!-- claim: r1_rec_2d_est --> (recovery) and
  4e-6 <!-- claim: r1_cpc_2d_est --> (outlet CPC), far smaller than the gaps. With a plug
  profile the outlet CPC gap of the averaged film has the other sign,
  +0.085418 <!-- claim: v5_plug_cpc_gap_avg -->, against
  -0.080531 <!-- claim: r1_cpc_gap_avg --> with the parabolic profile.
- **Over the Graetz number** (fixed film beta), the module-total error of the averaged
  coefficient is not monotone: most negative -5.3664 <!-- claim: r2_err_ext_pct --> % near
  Gz = 10.8 <!-- claim: r2_err_ext_gz -->, past -2 % between
  Gz = 4.2044 <!-- claim: r2_gz_err2_lo --> and 31.903 <!-- claim: r2_gz_err2_hi -->, and back
  towards zero where the outlet nears equilibrium. All of these lie outside the paper's
  "(4–7%)" depletion (Gz 365.53 <!-- claim: r2_gz_depl_hi --> to
  845.87 <!-- claim: r2_gz_depl_lo -->), so outside its validation conditions; over the whole
  scanned Graetz window at this beta the module total falls past -2 % only between those
  two -2 % roots.
- **The profile matters.** The wall Reynolds number is 7.4612 <!-- claim: r1_rewall_lo --> to
  13.43 <!-- claim: r1_rewall_hi --> (assumed Schmidt range), far from small suction. With a
  plug profile the averaged film misses the module total by
  -43.595 <!-- claim: v5_plug_rec_gap_pct --> %: the module-total verdict rests on the
  parabolic profile; a plug profile drops the no-slip wall and brackets the hydrodynamics rather
  than modelling them. 
- **Developed flow and no axial diffusion.** The first finding holds for a velocity profile that
  is already developed where the membrane begins, and for negligible axial diffusion, which the
  2-D equation leaves out. By the page's estimate the paper's laminar case meets neither condition; a flow that
  develops before the membrane, on which the paper says nothing, would meet only the first
  (the module length is not printed in the paper, so L/d follows from the printed Re and
  depletion, with the assumed Schmidt range): a depletion in the paper's "(4–7%)" needs L/d of
  0.033989 <!-- claim: r2_Ld_min --> to 0.14158 <!-- claim: r2_Ld_max -->, while the profile
  needs about 5.75 <!-- claim: r2_dev_len_d --> diameters to develop (`0.05 Re d`), and the axial
  Péclet number (Re Sc)^2/Gz is only 0.97718 <!-- claim: r2_pe_min --> to
  7.3266 <!-- claim: r2_pe_max -->. The first finding is therefore not a verdict on the module
  of Peters et al. The factor in the entrance length is a rule of thumb: Bird, Stewart and Lightfoot (2002) give `0.03` (p. 181) and `0.035` (p. 52), and `0.05` is often used (Ray, Durst and Ray, arXiv:1707.04947). With any value from `0.03` to `0.06` the flow stays undeveloped.
- **Printed numbers.** Fig. 9's reference fluxes give a membrane permeance times thickness
  that spreads by 1.0638 <!-- claim: r3_spread_pct --> %; of the pairs of each thinner panel
  with the 100 micrometre panel, 1 <!-- claim: r3_n_exceed --> of the three pairs differs by more than the
  half-units of the two printed fluxes (half of the last significant digit: the trailing zero of
  a printed integer such as 1880 is a placeholder). The paper prints these fluxes with an approximately-equal sign and its membrane model has surface steps ("less that 10% for a 1 μm-thick membrane", sic, p. 617), so the page does not call this spread a misprint. Eq. (1) with Eq. (6) as printed gives CPC 0.80493 <!-- claim: r5_cpc_printed -->
  at the test condition against 0.70788 <!-- claim: r5_cpc_exact --> for the exact film (M5:
  the paper says its calculations truncate Z at second order, Eq. (7), the series of the bulk
  form (p. 616), while Eq. (1) and Table 2 carry the surface composition in the convective term).
- **Fig. 10 (figure reads).** The membrane permeance implied by Eq. (10), with the permeate taken as pure H2 at the printed pressure, drops by
  20.463 <!-- claim: r6_drop_pct --> % from 10 to 26 bar, against a reading error of
  4.1761 <!-- claim: r6_read_err_pct --> %; the tests used a sweep gas, and a constant permeate H2 pressure of 4.9548 <!-- claim: r6_pperm_equal_kpa --> kPa equalises the two ends and leaves a spread of 9.63 <!-- claim: r6_spread_at_equal_pct --> % over the four pressures. With the printed Re and an assumed viscosity the
  printed depletion needs a tube 1.5071 <!-- claim: r6_L_mm_lo --> to
  2.5635 <!-- claim: r6_L_mm_hi --> mm long: a question the printed material raises, not
  decided here.
- **Misprints:** Eq. (1) lacks the minus sign (M1), Eq. (5) the subscript of x (M2), Eq. (6)
  prints "=" for "-" (M3); q and r of Eqs. (3) and (8) are not given (M4).

## Things to know before reusing this

- The 2-D tube is the page's extension; the paper solves no module (its model is the point of Fig. 2),
  and its maps cannot be re-solved from what it prints. Searched: text, tables, captions,
  nomenclature; viscosity and hydraulic diameter appear as symbols only. The maps are at Re of "≈2100–8000" (Table 4), at and above the switch of Eq. (9) to its second branch, and nothing here transfers to them.
- The Schmidt number and the viscosity are assumptions, not the paper's.
- Not covered: the six-component model, surface steps, sweep gas, counter-current permeate.

## Corrections

- 2027-01-01: the page stated "Module total right, local CPC wrong." and "The paper's recipe, the
  mean of inlet and outlet film fluxes". Every 1-D number used the exact Stefan film, which is
  not the film relation the paper prints (Eq. 1 with Eq. 7, p. 616). With that relation the
  recovery of the module is off by -31.249 <!-- claim: r1_rec_pr_gap_pct --> % from the 2-D solve and its
  outlet CPC is 0.80776 <!-- claim: r1_cpc_pr --> against 0.80081 <!-- claim: r1_cpc_2d -->; the
  exact film gets the module total nearly right and the outlet CPC wrong.
- 2027-01-01: the page stated "which form the authors coded is not decidable". The paper says
  that its calculations truncate Z at second order, Eq. (7) (p. 616), the series of the bulk form,
  and Table 2 repeats the surface composition in the convective term. Taylor and Krishna
  (1993, p. 165, Eqs. 8.3.20 and 8.3.23) pair the bulk form with the composition at the start of
  the film and that form times the exponential of phi with the composition at its end.
- 2027-01-01: the page set the paper's sentence "the results are valid in every position of
  the separation equipment" against a laminar tube. The paper says it of its CPC calculations,
  in its section on the maps (p. 618). The maps are at Re from about the switch of
  Eq. (9) upwards, above which the correlation contains no length; for its laminar case the paper
  averages the fluxes at inlet and outlet (p. 623). The page's test of a length-averaged laminar
  coefficient is its own and not a test of that sentence.
- 2027-01-01: the page stated "so the profile is still developing: a judgement, not measured"
  and gave its finding as one for the paper's test. The finding needs developed flow and
  negligible axial diffusion; at the paper's laminar Re, by the page's estimate, neither holds
  (see the findings).
- 2027-01-01: the page advised "Change `nu` for another wall law (a surface-step membrane, a
  reaction) and `profile` for another velocity profile". A wall reaction without a net molar
  flux also needs `stefan=False`, `cpc_local()` keeps Sieverts' driving force whatever `nu`
  is, and a profile name other than 'parabolic' or 'plug' now raises a ValueError.
- 2027-01-01: the page stated "The maps are in the turbulent branch of Eq. (9)". They are at Re of
  about 2100 to 8000 (Table 4), and Eq. (9) uses its laminar branch up to and including 2100.
- 2026-12-27: the notebook listed the film relations under "Not pymrm" with "scipy root finding". Their roots
  are found by `pymrm.checks.find_roots`.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page source (jupytext percent format), paired with `index.ipynb`. Edit this, not the notebook |
| `index.ipynb` | the executed page |
| `model.py` | the binary film relations (exact, Eq. 1 with Eq. 6 or 7, low-flux), CPC and its zero-flux limit, the 1-D film module, and `TubeMarch`, the 2-D tube (pymrm finite volumes, bordered newton per BDF2 step) |
| `test_model.py` | fast offline checks of `model.py` |
| `agreement.json` | every number the page states, with how CI checks it |
| `meta.yaml` | page metadata, validated against `models.yaml` |
| `data/caravella-2009-printed-numbers.csv` | Eq. (9)'s constants, Tables 4 and 5, the stated ranges and Fig. 9's printed fluxes, as strings, with a provenance sidecar |
| `data/caravella-2009-fig10-model-reads.csv` | figure reads of Fig. 10's model flux and CPC, with a sidecar stating the method and resolution |
| `data/check_values.csv` | values of the page's functions at the test condition from a second route, asserted before any claim |
