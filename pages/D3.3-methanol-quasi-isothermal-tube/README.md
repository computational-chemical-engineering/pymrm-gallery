# D3.3: methanol synthesis tube, is the quasi-isothermal tube the best tube?

Vanden Bussche and Froment (1996) write that multitubular reactors "provide quasi isothermal conditions, yielding higher
conversions" (p. 729) and argue for their reversed-flow reactor that a temperature falling towards the exit "allows for a
higher carbon conversion" (p. 730). They print the feed, pressure and vessel of a methanol reactor case (Table 1) but no
multitubular design. This page puts Graaf's kinetics (page C2.4, imported) at that feed and 9.8 MPa and compares, at equal
catalyst, the best isothermal tube with a chosen wall-cooled tube fed at its coolant temperature.

- **Structures:** `S2` (a steady wall-cooled plug-flow tube, one sparse finite-volume Newton system)
- **References:** K. M. Vanden Bussche and G. F. Froment, Can. J. Chem. Eng. 74, 729-734 (1996), doi 10.1002/cjce.5450740524,
  read in full from the page images; G. H. Graaf, E. J. Stamhuis and A. A. C. M. Beenackers, Chem. Eng. Sci. 43(12),
  3185-3195 (1988), doi 10.1016/0009-2509(88)85127-3, through page C2.4. Vanden Bussche et al. (1993), the reactor model,
  was not consulted.
- **Data:** Table 1 and the five printed exit methanol fractions, read as strings from the page images; independent check
  values of a second route. Nothing is digitised.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds` (independent jobs run in forked processes on Linux)

## Finding

**At Vanden Bussche and Froment's Table 1 feed and 9.8 MPa on Graaf's kinetics, the exactly isothermal tube is not the best
tube: at the chosen catalyst load of the Table 1 vessel per feed a wall-cooled tube fed at its coolant temperature beats the best isothermal tube for
every cooling number NTU between 4.151 <!-- claim: r4_NTU_lo --> and 78.59 <!-- claim: r4_NTU_hi --> (by up to
0.00277 <!-- claim: r4_Delta_peak --> in methanol mole fraction at NTU 10.79 <!-- claim: r4_NTU_peak -->), and the chosen
Lurgi-like tube beats it by 0.00276 <!-- claim: r4_Delta_design --> (margin 0.00226 <!-- claim: r4_margin_design --> over
the threshold) at its best coolant temperature, 494.58 <!-- claim: r3_Tc_star --> K.** The best isothermal tube runs at
508.19 <!-- claim: r2_T_iso_star --> K and gives 0.06848 <!-- claim: r2_y_iso_star -->; the chosen tube gives
0.07125 <!-- claim: r3_y_star --> with a hot spot of 540.56 <!-- claim: r3_T_max --> K, 46.0 <!-- claim: r3_rise --> K above
the coolant. Weaker cooling falls behind the isothermal tube (Delta changes sign at NTU 3.821 <!-- claim: r4_NTU_even -->). At the
chosen tube, 8 <!-- claim: r4_corners_beats --> of the eight corners (inert, activity, heat capacity, inlet temperature,
the printed interval of one rate constant) beat the isothermal tube, the smallest margin 0.00180 <!-- claim: r4_corner_min_margin -->.

- **What the printed feed allows:** the equilibrium of the Table 1 feed leaves exactly the computed MBAR exit fraction
  at 549.41 <!-- claim: r1_Teq_MBAR --> K, and one adiabatic bed fed at the Table 1 temperature ends, in the long-tube limit, at its adiabatic
  equilibrium, 578.58 <!-- claim: r1_T_ad_eq --> K with the chosen heat capacity, where the methanol fraction is
  0.03246 <!-- claim: r1_y_ad_eq -->, below the printed MBAR exit fraction.
- **Minimum isothermal catalyst** for the MBAR's computed exit: 0.165 <!-- claim: r2_tau_min_ratio --> of the Table 1
  vessel's catalyst load at the chosen bulk density, at 541.60 <!-- claim: r2_T_opt_tau_min --> K, above Graaf's temperature range (to 518.15 K); with the chosen bulk density and inert this is not VB's MBAR catalyst.
- **Grid ladders:** 13 <!-- claim: v5_orders_inside --> of 20 <!-- claim: v5_orders_total --> of the ladder's observed orders lie inside the window fixed before
  the run; the misses are the hot-spot temperature and position read by a parabola through three faces. The tube check values use 4000 and 8000 cells
  because the planned 2000/4000 pair misses the hot-spot position rows; the position error depends on where the maximum falls between faces, so that agreement
  is not evidence of order-2 behaviour of the read-off.

## Limits and misprints

No Lurgi tube design is on disk: the tube, its cooling, the bulk density, the molar heat capacity of the feed and the inert are this
page's choices, and the missing component is a published Lurgi tube design with plant data (or the reactor model of
Vanden Bussche et al., 1993). VB's MBAR, RFR and STAR results and their "+5 percent" cannot be rebuilt (model, catalyst,
recycle fraction and phase times are not printed) and are only quoted. The hot zone and the pressure lie outside Graaf's
fitted ranges (extrapolated kinetics). The case file named Table 2 for the operating conditions: they are in Table 1.
VB's misprints (none touches a number used here): "Beenhakkers" for Beenackers and "Belgain" (p. 734), "Neophitydes"
against "Neophytides" (p. 734), "(b)" printed twice in the Fig. 7 caption (p. 733), Figs 6 and 9 citing Table 1 for a
reactor that VB feed at the lower RFR inlet temperature (Fig. 6 caption p. 732, Fig. 9 caption p. 734; RFR inlet temperature p. 730).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`CooledTube`, `optimum`, `heats`; the rate law is
passed in), `closed_form.py` (the Table 1 anchor and second routes), `test_model.py`, `data/` (Table 1, the printed exit
fractions and the check values, each with a provenance sidecar), `meta.yaml`. `agreement.json` is written by the notebook.
