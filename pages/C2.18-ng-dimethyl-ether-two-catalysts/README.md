# C2.18: Ng, Chadwick and Toseland (1999): dimethyl ether from synthesis gas over two catalysts, and how to read K3 in Table 1

The rate law of Ng, Chadwick and Toseland for methanol and dimethyl ether over a methanol catalyst and gamma-alumina in one perfectly mixed reactor. The page asks how the printed table must be read to return the paper's own simulated lines, how much catalyst that needs, and in which feeds the second catalyst pays.

- **Structures:** `S1` (perfectly mixed reactor, solved by implicit steps to rest)
- **Reference:** K. L. Ng, D. Chadwick and B. A. Toseland, Chem. Eng. Sci. 54, 3587-3592 (1999), doi `10.1016/S0009-2509(98)00514-4`, read in full. K. M. Vanden Bussche and G. F. Froment, J. Catal. 161, 1-10 (1996), doi `10.1006/jcat.1996.0156`, pp. 5 to 7 read. Bercic and Levec (1992), Graaf et al. (1986), Twigg (1989) and Stull et al. (1969) are cited by these and were not consulted.
- **Data:** Figs. 1 to 5, DIGITISED (tier 4): simulated lines and measured points, kept apart; NASA polynomials; two tables of independent check values. Each file has a provenance sidecar.
- **Status:** see `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Dimethyl ether can be made from synthesis gas (CO, CO2 and hydrogen) in one reactor by putting an acid catalyst, which joins two methanol molecules and releases water, beside the methanol catalyst, and Table 1 of Ng, Chadwick and Toseland (1999) gives a compact rate law for it at `250 °C` and `50 bar`.
**Read K3 of that table as the square root of the hydrogen adsorption constant, as Vanden Bussche and Froment tabulate it, take k6 per mole of methanol in mol/(g h) beside k1 and k5 in mol/(kg s), and fit one number, the catalyst mass per flow: for feeds with more than one percent of the carbon oxides as CO2 the law then returns the paper's simulated lines within 1.4 <!-- claim: f345_root_value --> points of yield, while K3 put under the root of Eq. 8 misses the methanol line of Fig. 1 by up to 7 <!-- claim: f1_y_max_printed_value --> points, most where CO2 is scarce, and by 3.3 <!-- claim: f1_minimax_value --> with the best choice of the mass.**
This rests on one published set of equilibrium constants (with NASA's neither reading fits), and the mass is about 4.5 <!-- claim: factor_root --> times what the printed space velocity suggests for an ordinary bed, so fit it to runs of your own, well away from equilibrium.
The acid catalyst pays most when little of the carbon is CO2 and, at a tenth of CO2, more the less hydrogen there is, as the authors report: with one hydrogen per carbon oxide, a tenth of the oxides as CO2 and a tenth of helium, the law gives 23 <!-- claim: he10_without_h1 --> % total methanol yield without and 37 <!-- claim: he10_with_h1 --> % with half a gram of alumina per gram of methanol catalyst.

- **Two kinds of evidence.** Eqs. 8 and 9 are printed as in Vanden Bussche and Froment, who tabulate the root of the hydrogen constant; Table 1 has the same temperature coefficient under the name K3. Read as the root, K3 is 0.741 <!-- claim: doc_K3_over_root --> times their value, and the authors call their changes minor. The second kind is the calculation on the digitised lines.
- **What the calculation rests on.** The equilibrium constants that Vanden Bussche and Froment quote. With NASA's the largest miss in Fig. 1 is 4.47 <!-- claim: nasa_root --> points for the root and 5.14 <!-- claim: nasa_printed --> for the other reading. K3 under the root returns the lines too, if K4 and k6 are refitted to 0.262 <!-- claim: rival_K4 --> and 5.75 <!-- claim: rival_k6 --> times their printed values.
- **The measured points do not favour the reading.** With the mass fitted to the measured runs of Fig. 1, the rms on the measured points of Figs. 3 to 5 is 2.32 <!-- claim: pt_root_f345_points --> points for the root and 1.60 <!-- claim: pt_printed_f345_points --> for K3 under the root with k6 per mole of ether.
- **The mass.** The factor of 4.48 <!-- claim: factor_root --> counts against the reading; under the root it is 1.37 <!-- claim: factor_printed -->. The cause is not established. One measured run near equilibrium does not fix the mass: the run nearest a CO2 fraction of a half gives 36.9 <!-- claim: run_far_A --> where the one nearest a tenth gives 12.2 <!-- claim: run_near_A -->.
- **The second catalyst.** At a tenth of helium and a tenth of CO2 the gain is 14.3 <!-- claim: he10_points_h1 --> points with one hydrogen per carbon oxide, 11.2 <!-- claim: he10_points_h2 --> with two and 6.19 <!-- claim: he10_points_h4 --> with four.
- **Limits.** One temperature, one pressure, a mixed reactor. The law gives no methanol without CO2 over the methanol catalyst alone. The unit of k6 is selected by the figures; the paper that the dehydration law comes from was not read. <!-- [BL] -->

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the rate law and its readings, the mixed reactor solved by `pymrm.newton`, the fits, and the studies as functions of one configuration for the break table), `test_model.py`, `data/`.
