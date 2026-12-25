# C2.18: Ng, Chadwick and Toseland (1999): dimethyl ether from synthesis gas over two catalysts, and how to read K3 in Table 1

The rate law of Ng, Chadwick and Toseland for methanol and dimethyl ether over a methanol catalyst and gamma-alumina in one perfectly mixed reactor. The page asks how the printed table must be read to return the paper's own simulated lines, how much catalyst that needs, and in which feeds the second catalyst pays.

- **Structures:** `S1` (perfectly mixed reactor, solved by implicit steps to rest)
- **Reference:** K. L. Ng, D. Chadwick and B. A. Toseland, Chem. Eng. Sci. 54, 3587-3592 (1999), doi `10.1016/S0009-2509(98)00514-4`, read in full. K. M. Vanden Bussche and G. F. Froment, J. Catal. 161, 1-10 (1996), doi `10.1006/jcat.1996.0156`, pp. 5 to 7 read. G. Bercic and J. Levec, Ind. Eng. Chem. Res. 31, 1035-1040 (1992), doi `10.1021/ie00004a010`, and 32, 2478-2484 (1993), doi `10.1021/ie00023a006`, with its correction of 2023, read for the dehydration law and its units. Graaf et al. (1986), Twigg (1989) and Stull et al. (1969) are cited by these and were not consulted.
- **Data:** Figs. 1 to 5, DIGITISED (tier 4): simulated lines and measured points, kept apart; NASA polynomials; two tables of check values from a second route. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Dimethyl ether can be made from synthesis gas (carbon monoxide, carbon dioxide and hydrogen) in one reactor with two catalysts, one that makes methanol and an acid one that turns methanol into ether and water; Ng, Chadwick and Toseland (1999) measured this at `250 °C` and `50 bar` and print one rate law for both.
**Read the constant K3 of their Table 1 as the square root of the hydrogen adsorption constant, as Vanden Bussche and Froment (1996) tabulate it: with one fitted number, the catalyst mass per flow, the law then returns the paper's own simulated yields within 2 <!-- claim: f345_root --> <!-- claim: f1_every_root --> points, while K3 put under the root of Eq. 8 misses the methanol line of Fig. 1 by 3.3 <!-- claim: f1_minimax_value --> points even with the best mass.**
The lines support this reading mainly where carbon dioxide is scarce, below about a tenth of the carbon oxides, with the equilibrium constants quoted in 1996 and k6 counted per mole of methanol in mol/(g h), as the lines select and as the source of that law counts it (Bercic and Levec, 1992); the measured points do not decide.
The fitted mass is about 4.5 <!-- claim: factor_root --> times what the printed space velocity suggests for an ordinary bed, so fit it to your own runs: well away from equilibrium, with carbon dioxide in the feed and without the acid catalyst, because the authors found deactivated catalysts after runs with both at high flow.
The acid catalyst pays most where carbon dioxide is scarce, as the authors report: in a feed that the paper does not have (one hydrogen per carbon oxide, a tenth of the oxides as carbon dioxide, a tenth of helium) it raises the total methanol yield of the law from 23 <!-- claim: he10_without_h1 --> to 37 <!-- claim: he10_with_h1 --> %, at the fitted mass per mole of feed.

**Against this reading.** The paper calls K3 "the adsorption constant of hydrogen" (p. 3589), and K3 under the root needs only 1.4 <!-- claim: factor_printed --> times the mass that the space velocity suggests. It also returns the methanol line of Fig. 1 from about five percent of carbon dioxide up <!-- claim: border_best_up -->, and all lines with K4 and k6 refitted. With NASA's equilibrium constants neither reading fits <!-- claim: nasa_least -->.

**The mass.** Why the fitted mass is so large is not established. None of the 17 runs of Fig. 1 meets both limits of the page <!-- claim: run_both_n -->.

**Limits.** At the fitted mass per mole of carbon oxides the example gains 24 <!-- claim: he10_cox_points_h1 --> points, with NASA's constants 9 <!-- claim: he10_nasa_points_h1 -->. Do not use the law without carbon dioxide.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the rate law and its readings, the mixed reactor solved by `pymrm.newton`, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
