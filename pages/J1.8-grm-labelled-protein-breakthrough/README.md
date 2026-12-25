# J1.8: Von Lieres and Andersson (2010): how early a labelled protein leaves the column depends on the column

Von Lieres and Andersson (2010) calculate an ion-exchange column that is fed with lysozyme, of which a few molecules carry a fluorescent label and bind less. The page rebuilds the calculation (the general rate model: axial flow and dispersion, film, diffusion in the bead, steric mass-action isotherm) and sets it against the same column without dispersion, film and bead resistance, whose fronts follow from jump conditions.

- **Structures:** `S4` (transient axial transport), `S8` (a resolved bead at every position), `S10` (implicit isotherm)
- **Reference:** E. von Lieres and J. Andersson, Comput. Chem. Eng. 34, 1180-1191 (2010), doi `10.1016/j.compchemeng.2010.03.008` (journal page = PDF page + 1179). Teske et al. (2006), the origin of the bead and isotherm parameters, was not consulted.
- **Data:** outlet edges of Fig. 3(d) and (g), DIGITISED (tier 4), feed and washing: curves calculated by the paper, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A labelled protein that binds less than the native one leaves the column earlier, but how much earlier is set by the column and not by the binding alone.** In the calculated example of von Lieres and Andersson (2010) one lysozyme molecule in `100` carries a label and binds 2.5 <!-- claim: S_feed --> times less than the native protein at the composition of the feed; it reaches half its feed concentration at the outlet after 0.644 <!-- claim: t50_ratio --> of the time of the native protein. With the same binding but without dispersion, film and bead resistance that would be 0.992 <!-- claim: ideal_ratio -->, because the native protein then pushes the label along just ahead of its own front; with `4` times the resistances it is 0.572 <!-- claim: t50_ratio_x4 -->. The area above the label's breakthrough curve, counted negative where the label exceeds its feed, is 0.422 <!-- claim: area_ratio --> of the native one in all these columns. This is a calculation for a column that the paper calls hypothetical, and no measurement is tested.

- **Condition of the ideal value.** It holds for little label that binds the empty bed more strongly than the native protein binds at its feed. With one label per `10` native molecules the ideal ratio is 0.934 <!-- claim: ideal_ratio_1in10 -->; for a label with the native charge and an equilibrium constant `30` times smaller it is 0.701 <!-- claim: ideal_ratio_S30 -->.
- **Which resistance.** Divided by the same factor of `10`, the bead resistance raises the ratio to 0.785 <!-- claim: t50_ratio_bead10 -->; film and dispersion hardly change it.
- **The converse.** A label with exactly the native binding and half its pore diffusivity (CHOSEN; the paper prints equal ones) has a ratio of 0.778 <!-- claim: native_binding_ratio_half -->, and with twice the diffusivity it overshoots to 1.115 <!-- claim: native_binding_max_twice --> times its feed. Neither an early label nor an overshoot proves weaker binding; within this model the area does.
- **What the paper says already.** The label exceeds its feed at the outlet and more so in the bead, by competitive adsorption (p. 1187).
- **Fig. 3.** Table 1 lies on the outlet edges of panels (d) and (g) within the reading error, in the feed period and in the washing. The figure fixes the unit of the film coefficient, which is not printed (metres per second), not its value within a factor of two.
- **Misprints.** Eqs. 12 and 13 (p. 1182) print the square of `r` in the denominator of a first derivative; the text and the mass balance give the first derivative.
- **Limits.** The ratio does not go on falling in ever shorter columns. The order of the axial scheme in the mean over the whole feed period, 1.66 <!-- claim: axial_order_mean -->, misses the window that was fixed for it (from `1.70`); the page prints it as a miss.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the isotherm, the ideal column, the general rate model with pymrm operators, the readings and the studies), `test_model.py`, `data/` (the digitised edges and the check values, each with a provenance sidecar).
