# J3.23: Burdyny and Smith (2019): why the CO2 at a gas-fed cathode falls with the current

Burdyny and Smith (2019) draw the CO2 concentration and the pH in a thin catalyst layer that reduces CO2 from the gas, against the current. The page solves their four diffusion-reaction equations with a solubility that follows the ions beside the gas, with and without a charge balance, and splits the fall of the CO2 into lost solubility and loss inside the layer.

- **Structures:** `S3` (steady one-dimensional boundary-value problem)
- **Reference:** T. Burdyny and W. A. Smith, Energy Environ. Sci. 12, 1442-1453 (2019), doi `10.1039/C8EE03134G`, article and supplement, CC BY licence. Constants, which the paper does not print: Weng et al. (2018), Phys. Chem. Chem. Phys. 20, 16973-16984 (Table 1); Gupta et al. (2006), J. Appl. Electrochem. 36, 161-172 (Eqs. 3b and 4, Tables 1 and 4). Second set of salting-out coefficients and the activity of a dissolved gas: K. A. Hoff, thesis, NTNU (2003), pp. 64, 65 and 204. The salting-out coefficients in use are attributed to Weisenberger and Schumpe, AIChE J. 42, 298-300 (1996), and are to be read in that paper before publication.
- **Data:** Figs. 3 and S1, DIGITISED (tier 4), model curves of the authors and no measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In this model of a thin gas-fed cathode that reduces CO2, the CO2 concentration at the catalyst falls with the current mainly because the liquid there turns into a carbonate solution, which dissolves less CO2, and hardly because diffusion into the catalyst layer runs short.** Burdyny and Smith (2019) draw this fall, as a model curve and not a measurement, for a catalyst layer of `100 nm` (a thin porous coating with liquid in its pores, CO2 gas on one side, still liquid on the other) behind `200 µm` of still liquid: in `0.1 M` KHCO3 from 32 <!-- claim: drawn_zero --> mM without current to 18 <!-- claim: drawn_200 --> mM at `200 mA/cm²`. With constants from other papers this page finds that only 0.4 <!-- claim: drop_p --> mM of it is lost inside the catalyst layer. The liquid that touches the gas is assumed to be in equilibrium with it, so the salt lowers the concentration of the CO2 there but not its activity (the measure that drives diffusion), and in so thin a layer the activity stays close to that of the gas. Whether the lower concentration slows the reaction depends on kinetics that this model does not have; in a thicker, liquid-filled catalyst layer the salt does shorten the distance over which CO2 can feed the reaction.

- **In the figures alone** the CO2 in `1 M` KHCO3 first rises, from 18.4 <!-- claim: rise_start --> mM. Consumption and diffusion cannot do that at a fixed solubility.
- **Depth** at `200 mA/cm²` (CO2 at the far end `2 %` of the gas side, with migration): 5.8 <!-- claim: depth_m --> µm, against 8.5 <!-- claim: depth_held_m --> µm with the solubility of the bulk; 2.9 <!-- claim: depth_pore_m --> µm with the diffusion coefficients reduced for the porosity.
- **Rule** with migration: within 2.6 <!-- claim: rule_khco3_m --> % of the solver in KHCO3 and 10.2 <!-- claim: rule_kcl_m --> % in KCl; not for KOH.
- **Limits.** With the constants chosen here the pH misses the drawn curves by up to 0.8 <!-- claim: ph_others -->, the rise is missing, and in `1 M` KHCO3 the model starts at 24.0 <!-- claim: start_k1_model --> mM where Fig. 3c starts at 18.4 <!-- claim: rise_start --> mM; cause not established. A constant solubility with four refitted constants scores almost as well on the figures as a whole, but does not follow their dependence on the thickness of the liquid. No kinetics, pore structure or precipitation.

## Files

`index.py` (notebook source, paired with `index.ipynb`), `model.py` (layer, second route, closed forms, depth, studies), `test_model.py`, `data/` (two digitised figures, check values, provenance sidecars).
