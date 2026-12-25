# C2.18: Ng, Chadwick and Toseland (1999): dimethyl ether from synthesis gas over two catalysts, and how to read K3 in Table 1

The rate law of Ng, Chadwick and Toseland for methanol and dimethyl ether over a methanol catalyst and gamma-alumina in one perfectly mixed reactor. The page asks how the printed table must be read to return the paper's own simulated lines, how much catalyst that needs, and in which feeds the second catalyst pays.

- **Structures:** `S1` (perfectly mixed reactor, solved by implicit steps to rest)
- **Reference:** K. L. Ng, D. Chadwick and B. A. Toseland, Chem. Eng. Sci. 54, 3587-3592 (1999), doi `10.1016/S0009-2509(98)00514-4`, read in full. K. M. Vanden Bussche and G. F. Froment, J. Catal. 161, 1-10 (1996), doi `10.1006/jcat.1996.0156`, pp. 5 to 7 read. Bercic and Levec (1992), Graaf et al. (1986), Twigg (1989) and Stull et al. (1969) are cited by these and were not consulted.
- **Data:** Figs. 1 to 5, DIGITISED (tier 4): simulated lines and measured points, kept apart; NASA polynomials; two tables of check values from a second route. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Dimethyl ether can be made from synthesis gas (carbon monoxide, carbon dioxide and hydrogen) in one reactor with two catalysts, one that makes methanol and an acid one that turns methanol into ether and water; Ng, Chadwick and Toseland (1999) measured this at `250 °C` and `50 bar` and print one rate law for both.
**Read the constant K3 of their Table 1 as the square root of the hydrogen adsorption constant, as Vanden Bussche and Froment (1996) tabulate it: with one fitted number, the catalyst mass per flow, the law then returns the paper's own simulated yields within 2 <!-- claim: f345_root --> <!-- claim: f1_every_root --> points, while K3 put under the root of Eq. 8 misses the methanol line of Fig. 1 by 3.3 <!-- claim: f1_minimax_value --> points even with the best mass.**
The lines support this reading only where carbon dioxide is scarce, with the equilibrium constants quoted in 1996 and with a unit of k6 that the lines themselves select, and the measured points do not decide. <!-- [BL] k6 -->
The fitted mass is about 4.5 <!-- claim: factor_root --> times what the printed space velocity suggests for an ordinary bed, so fit it to runs of your own: well away from equilibrium, with carbon dioxide in the feed and without the acid catalyst, because the authors found deactivated catalysts after runs with both catalysts at high flow.
The acid catalyst pays most where carbon dioxide is scarce, as the authors report: with one hydrogen per carbon oxide, a tenth of the oxides as carbon dioxide and a tenth of helium, a feed that the paper does not have, it raises the total methanol yield of the law from 23 <!-- claim: he10_without_h1 --> to 37 <!-- claim: he10_with_h1 --> %.

- **Against this reading:** the paper calls K3 "the adsorption constant of hydrogen" (p. 3589); the other reading also passes from about five percent of CO2 up, or with K4 and k6 refitted; and with NASA's equilibrium constants neither fits (misses 4.47 <!-- claim: nasa_root --> and 5.14 <!-- claim: nasa_printed --> points).
- **The mass.** The model's number `A` is 3.6 times the grams of methanol catalyst per mol/h of feed. The cause of the factor 4.5 <!-- claim: factor_root --> is not established.
- **The acid catalyst.** The gain in the example is 14.3 <!-- claim: he10_points_h1 --> points at the paper's mass per mole of feed, 24.1 <!-- claim: he10_cox_points_h1 --> at its mass per mole of carbon oxides, and 9.1 <!-- claim: he10_nasa_points_h1 --> with NASA's constants.
- **Limits.** Without CO2 the law gives no methanol over the methanol catalyst alone, and with alumina it is 2.0 <!-- claim: fig2_excess_min --> to 11.2 <!-- claim: fig2_excess_max --> points above the measured totals. The paper that the dehydration law comes from was not read. <!-- [BL] -->

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the rate law and its readings, the mixed reactor solved by `pymrm.newton`, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
