# D3.3: Methanol synthesis tube: does a cooled tube beat the best isothermal tube?

**At equal catalyst, a wall-cooled methanol tube can make more methanol than the best isothermal tube: 4 <!-- claim: r4_more_pct --> % more
with the rate law of Graaf et al. (1988), 1 <!-- claim: r5_vbf_more_pct --> % more with that of Vanden Bussche and Froment (page C2.5).**
This holds for one tube, cooling and catalyst load chosen here, at the feed composition and 9.8 MPa of Vanden Bussche and Froment (1996),
the feed entering at the coolant temperature, set at its best value for each rate law and cooling. With a third of that cooling, or with the coolant 10 K colder, the
cooled tube falls behind; 10 K hotter it falls behind with the second rate law. The best temperature falling with conversion is textbook
knowledge; the page gives the size of the gain. Both rate laws are extrapolated: the pressure and the hot spot
(267 <!-- claim: r3_T_max_C --> and 285 <!-- claim: r5_vbf_T_max_C --> °C) exceed their data (to 245 and 280 °C).

Vanden Bussche and Froment set two methanol reactors against the usual multibed adiabatic one: multitubular reactors
"provide quasi isothermal conditions, yielding higher conversions" (p. 729), and in their reversed-flow reactor "the
temperature decrease towards the reactor exit allows for a higher carbon conversion to methanol than in the traditional
multibed adiabatic reactor" (p. 730). This page asks a question the paper does not compute: at equal catalyst, does the best
isothermal tube or a wall-cooled tube give more methanol? The feed and pressure are those of the paper's Table 1, and
Graaf's rate law comes from page C2.4.

- **Structures:** `S2` (a steady wall-cooled plug-flow tube, one sparse finite-volume Newton system)
- **References:** K. M. Vanden Bussche and G. F. Froment, Can. J. Chem. Eng. 74, 729-734 (1996), doi 10.1002/cjce.5450740524,
  read in full from the page images; G. H. Graaf, E. J. Stamhuis and A. A. C. M. Beenackers, Chem. Eng. Sci. 43(12),
  3185-3195 (1988), doi 10.1016/0009-2509(88)85127-3, through page C2.4; the constants of 1990 of
  Graaf's group as reprinted by F. Nestler et al., Chem. Eng. J. 394, 124881 (2020), Table 6; the rate law of Vanden Bussche
  and Froment, J. Catal. 161, 1-10 (1996), through page C2.5. Vanden Bussche et al. (1993), the reactor model,
  was not consulted.
- **Data:** Table 1 and the five printed exit methanol fractions, read as strings from the page images; independent check
  values of a second route. Nothing is digitised.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds` (independent jobs run in forked processes on Linux)

## Finding

At Vanden Bussche and Froment's Table 1 feed and 9.8 MPa on Graaf's kinetics, the exactly isothermal tube is not the best
tube: at the chosen catalyst load of the Table 1 vessel per feed a wall-cooled tube fed at its coolant temperature beats the best isothermal tube for
every cooling number NTU between 4.151 <!-- claim: r4_NTU_lo --> and 78.59 <!-- claim: r4_NTU_hi --> (by up to
0.00277 <!-- claim: r4_Delta_peak --> in methanol mole fraction at NTU 10.79 <!-- claim: r4_NTU_peak -->), and the chosen
tube beats it by 0.00276 <!-- claim: r4_Delta_design --> (margin 0.00226 <!-- claim: r4_margin_design --> over
the threshold) at its best coolant temperature, 494.58 <!-- claim: r3_Tc_star --> K. The best isothermal tube runs at
508.19 <!-- claim: r2_T_iso_star --> K and gives 0.06848 <!-- claim: r2_y_iso_star -->; the chosen tube gives
0.07125 <!-- claim: r3_y_star --> with a hot spot of 540.56 <!-- claim: r3_T_max --> K, 46.0 <!-- claim: r3_rise --> K above
the coolant. Weaker cooling falls behind the isothermal tube (Delta changes sign at NTU 3.821 <!-- claim: r4_NTU_even -->). At the
chosen tube, 8 <!-- claim: r4_corners_beats --> of the eight corners (inert, activity, heat capacity, inlet temperature,
the printed interval of one rate constant) beat the isothermal tube, the smallest margin 0.00180 <!-- claim: r4_corner_min_margin -->.

- **The rate law sets the size of the gain.** With the 1990 constants of Graaf's group it is 0.0031 <!-- claim: r5_g90_Delta -->, and it exceeds 5e-4
  over NTU 4.1 <!-- claim: r5_g90_NTU_lo --> to 84 <!-- claim: r5_g90_NTU_hi -->. With the CO2-route rate law of page C2.5 it is 0.00075 <!-- claim: r5_vbf_Delta -->, and it exceeds 5e-4 only
  between NTU 8.0 <!-- claim: r5_vbf_NTU_lo --> and 55 <!-- claim: r5_vbf_NTU_hi -->; with a third of the chosen cooling the tube falls behind
  (-0.0008 <!-- claim: r5_vbf_Delta_third -->). With that rate law the hot spot is
  285 <!-- claim: r5_vbf_T_max_C --> °C, above the 280 °C and the 51 bar at which its data end (J. Catal. 161, p. 1), so that gain is an
  extrapolation too. Equilibrium, heats, feed and catalyst are the same in all three, the best coolant temperature is not: each rate law
  has its own, and at the best value of the one the tube of the other falls behind its isothermal tube.
- **With Graaf's rate law the chosen cooling is nearly the best one** for a feed that enters at the coolant temperature (the gain
  at the chosen tube, 0.00276 <!-- claim: r4_Delta_design -->, against 0.00277 <!-- claim: r4_Delta_peak --> at the best cooling). The page does
  not compute the best cooling for the other rate laws or feeds. With U = 600 instead of 200 W/(m2 K) the hot spot is 15.0 <!-- claim: r3_U600_rise --> K above the
  coolant and the gain is 0.0013 <!-- claim: r3_U600_Delta -->.
- **The coolant temperature must be near its best value.** With Graaf's rate law and the coolant 10 K lower the chosen tube falls behind
  the best isothermal tube (difference -0.0055 <!-- claim: r3_Delta_10K_low -->); 10 K higher it is still ahead (0.0012 <!-- claim: r3_Delta_10K_high -->).
  With the rate law of page C2.5 it falls behind on both sides (-0.0010 <!-- claim: r5_vbf_Delta_10K_low --> and -0.0009 <!-- claim: r5_vbf_Delta_10K_high -->).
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

The tube, its cooling, the bulk density, the molar heat capacity of the feed and the inert are this page's choices. Published
designs exist: Nestler et al. (Chem. Eng. J. 394 (2020) 124881, Table 1) print the dimensions and temperatures of a
steam-cooled methanol tube taken from other papers (0.038 m inside diameter, 7.022 m of catalyst, inlet 230 °C, coolant
252 °C). They print no plant data, bulk density or value of the wall coefficient, and this page does not use their tube. In their simulations of it (65 bar, COR 0.75, SN 2.0, a feed richer
in CO2) the hot spots are 265 and 268 °C (p. 7) over the 252 °C coolant, 13 to 16 K above it, against 46.0 <!-- claim: r3_rise --> K in the tube of this
page. A test against a plant would need a design with those values and measured temperatures. VB's MBAR, RFR and STAR results and the STAR's
gain of "at least 5 percent" over the single reversed-flow reactor (abstract) cannot be rebuilt (model, catalyst, recycle fraction and phase times are not printed)
and are only quoted. The hot zone and the pressure lie outside Graaf's fitted ranges (extrapolated kinetics). Graaf et al.
observed intra-particle diffusion limitation above 245 °C and left those runs out (p. 3189), so the intrinsic rates used in the
hot zone are an upper estimate.
VB's misprints (none touches a number used here): "Beenhakkers" for Beenackers and "Belgain" (p. 734), "Neophitydes"
against "Neophytides" (p. 734), "(b)" printed twice in the Fig. 7 caption (p. 733), Figs 6 and 9 citing Table 1 for a
reactor that VB feed at the lower RFR inlet temperature (Fig. 6 caption p. 732, Fig. 9 caption p. 734; RFR inlet temperature p. 730).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (`CooledTube`, `optimum`, `heats`, and `CO2RouteKinetics`,
the rate law of page C2.5 for complex temperatures; the rate law is passed in), `closed_form.py` (the Table 1 anchor and second routes), `test_model.py`, `data/` (Table 1, the printed exit
fractions and the check values, each with a provenance sidecar), `meta.yaml`. `agreement.json` is written by the notebook.

## Corrections

- 2026-12-23: quoted two sentences of Vanden Bussche and Froment (p. 729 and p. 730) as if they bear on an isothermal against
  a cooled tube. Both compare with the multibed adiabatic reactor; the paper does not compare the two tubes.
- 2026-12-23: said that no Lurgi tube design was available and that a published design with plant data was missing. Nestler et al.
  (2020), Table 1, print the dimensions and temperatures of a steam-cooled methanol tube taken from other papers; they print no plant data.
- 2026-12-23: said that `CooledTube` "knows nothing of methanol" and takes any kinetics object. It is written for five species
  with CH3OH as the product, and the rate law must accept complex temperatures; the `Kinetics` class of page C2.5 does not.
- 2026-12-23: the title asked whether the quasi-isothermal tube is the best tube. The page compares an exactly isothermal tube
  with a cooled one, and the quasi-isothermal reactor of Vanden Bussche and Froment is itself a multitubular reactor.
- 2026-12-23: called the question what the page adds to the papers. That the best temperature of a reversible exothermic
  reaction falls as the conversion rises is textbook knowledge (Levenspiel, 1999, p. 220); the page adds the size of the gain.
- 2026-12-23: called the chosen tube "Lurgi-like". Its tube and cooling are the page's own choices, not a Lurgi design; with
  Graaf's rate law and a feed entering at the coolant temperature that cooling lies close to the best one, and the page does not claim it
  optimal otherwise.
- 2026-12-27: the opening did not say that the gain needs enough cooling, and named only a colder coolant as a loss. With a third of the
  chosen cooling the cooled tube falls behind with both rate laws, and with the rate law of page C2.5 also with the coolant 10 K hotter.
- 2026-12-27: advised to adapt the page by changing its feed and choices. The check values stop the notebook then; a script on `model.py`
  works. The advice on the coolant window did not say that a window can be too wide.
