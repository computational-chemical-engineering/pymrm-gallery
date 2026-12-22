# C2.2: Numaguchi and Kikuchi (1988): a steam-reforming rate law tied to one effectiveness factor

Numaguchi and Kikuchi (1988) fitted a rate law for steam reforming and shift to five runs of a packed tube with full-size pellets, once with a pellet model (YY, called intrinsic) and once without (NN, apparent), and compared the catalyst volumes that the two laws need. The page rebuilds the law from its printed constants, solves the paper's pellet equation in full, and asks whether the design curves and the measured outlets show an intrinsic law.

- **Structures:** `S2` (march along the bed), `S3` (pellet boundary-value problem), `S8` (pellets nested in the bed)
- **Reference:** T. Numaguchi and K. Kikuchi, Chem. Eng. Sci. 43(8), 2295-2301 (1988), doi `10.1016/0009-2509(88)87118-5` (journal page = PDF page + 2294). Compared with Xu and Froment, AIChE J. 35(1), 88-96 (1989), through page `C2.1`.
- **Data:** Table 1 (five measured outlets, in `model.py`); Figs. 2, 3 and 5 to 11, DIGITISED (tier 4; Figs. 5 to 11 are regression results and simulations of the authors); independent check values. Each file has a provenance sidecar. Borrowed: rate constants from `C2.1`, Shomate rows from `D3.8`.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The paper prints one narrow range of effectiveness factors, "0.05 - 0.065" (p. 2295), and one value in it, `0.054`, redraws its design curves at 2 bar from a space velocity of `5,000 1/h` upward: Fig. 11 within 0.110 <!-- claim: c7_YY_rms --> % CH4 (rms) and the approach temperatures of Figs. 7 to 10 within 1.25 <!-- claim: dTap_2bar_rms_K --> K (rms). The paper's pellet equation, solved in full (isothermal, no film) with a diffusivity rising as `T^0.5` to `T^1.75`, makes the factor fall 10.0 <!-- claim: c10_min --> to 36.4 <!-- claim: c10_max --> fold along the same bed, and the intrinsic law then gives the apparent curve.** A nearly constant factor is the authors' own number; that the printed law in the printed pellet equation does not give it over this bed is the page's result.

- **Over-design.** The printed "11.9%" of extra catalyst volume follows from the constant factor (12.18 <!-- claim: excess_volume_pct_eta0.054 --> %). With the pellet solved in full it runs from -15.4 <!-- claim: overdesign_pct_L20_m0.5 --> to 20.9 <!-- claim: overdesign_pct_L500_m1.75 --> % over the diffusivities scanned (Lam from 20 to `500 1/h`), so its size and its sign depend on the pore diffusivity, which is not printed.
- **The five outlets do not decide.** Four left within 23.4 <!-- claim: c4_max --> K of reforming equilibrium. On the fifth, one run with one CO2 analysis of `1.10 %`, the lowest CO2 with the pellet is 3.04 <!-- claim: run1_CO2_all_pellet_min --> % and the highest with a constant factor 1.29 <!-- claim: run1_CO2_all_const_max --> % (seven temperature shapes). With the two rate constants refitted, laws with six imposed activation energies from `30` to `180 kJ/mol` each meet the ten outlet numbers within 0.381 <!-- claim: c16_max --> %.
- **Use.** Near 2 bar, Table 2 times `0.054` as an apparent law; not inside a pellet model.
- **Misses.** One factor does not redraw everything. At `4,500`, `4,000`, `3,500` and `3,200 1/h` the approach temperature difference is off by 5.5 <!-- claim: dTap_SV4500_minus_fig_K -->, 11.7 <!-- claim: dTap_SV4000_minus_fig_K -->, 116 <!-- claim: dTap_SV3500_minus_fig_K --> and 419 <!-- claim: dTap_SV3200_minus_fig_K --> K. On Fig. 8 the mean gap is 3.9 <!-- claim: dTap_4bar_mean_gap_K -->, 5.7 <!-- claim: dTap_7bar_mean_gap_K --> and 7.3 <!-- claim: dTap_11bar_mean_gap_K --> K at 4, 7 and `11 bar`.
- **Misprints and conflicts in the paper.**
  - Table 2 (p. 2298): the foot gives E in kJ/g-mol; the values are in J/mol (the abstract prints `106.87 kJ/g-mol`, and Fig. 5 agrees).
  - Eq. 13 (p. 2298): the steam exponent is printed as m + beta_R; dividing Eq. 11 by the steam pressure gives m + beta_R - 1. Table 2 lists the exponent itself, so no number changes.
  - Eq. 5 (p. 2297) has a sign that conflicts with Eqs. 1 and 3. The nomenclature (p. 2301) calls R_p a diameter; Eq. 8 uses it as a radius.
  - Figs. 7 and 8 (p. 2300) disagree at `7 bar` and `823 K` (`57.0` and `62.3 K`, DIGITISED), so no single model meets both.
- **Limits.** The design figures are simulations, read from a scan. The pellet has no film and no temperature gradient. The equilibrium constants, the normal volume, the exponent of NN and the temperature profiles of four runs are the page's choices; the page repeats the headline at six alternatives, and the pellet part holds in 6 <!-- claim: alt_count --> of them.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the two rate laws, the pellet with pymrm and by collocation, the bed, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the nine digitised figures and the check values, each with a provenance sidecar).
