# J2.10: Iveson and Litster's granule growth regime map, tested on the authors' own drum runs

Wet powder tumbled in a drum forms granules, and Iveson and Litster (1998) sort how the granules grow on a map with two coordinates: how full of liquid the pores are, and how far a granule deforms when it collides. **In their own drum runs with glycerol, one run with `60 µm` glass grew from the start, to 7 <!-- claim: size_60g_900 --> mm in 900 <!-- claim: revs_60g --> revolutions, while three runs with `31 µm` glass and nearly the same liquid content stayed at 5 <!-- claim: size_31_3000 --> mm or less for 3000 <!-- claim: revs_31_small -->, although the map puts all four in its region of delayed growth.** The place of the `60 µm` run is an estimate: the papers read here give neither its yield stress, the stress at which a granule gives way, nor the porosity of its granules at this liquid content, but with glycerol the authors found no significant effect of particle size on the yield stress. The cause of the difference is not established; in 2001 the authors named the binder viscosity and the size of the pores between the particles among the quantities needed to predict the borders of the map. So do not take the kind of growth of your powder from runs with another particle size: test the powder itself, for at least as many revolutions as your process and more than once.

- **Structures:** none (two algebraic groups, no balance equation)
- **Reference:** S. M. Iveson and J. D. Litster, AIChE J. 44(7), 1510-1518 (1998), doi `10.1002/aic.690440705`. Also read and cited: S. M. Iveson and J. D. Litster, Powder Technol. 99, 234-242 (1998), the yield stresses; S. M. Iveson, P. A. L. Wauters, S. Forrest, J. D. Litster, G. M. H. Meesters and B. Scarlett, Powder Technol. 117, 83-97 (2001), doi `10.1016/S0032-5910(01)00317-5`, the revised map.
- **Data:** Figs. 5 to 8 of the first paper, Fig. 10 of the second and Fig. 13 of the third, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

- **What the authors say.** They set the two powders side by side (p. 1515) and take the difference as support for the map, through the yield stress, for which the same page reports no significant effect of particle size with glycerol. Placing the `60 µm` run on the map is this page's.
- **Near a border.** The saturation rests on a porosity that the paper assumes. Granules less porous by 0.012 <!-- claim: eps_drop_60g --> (`60 µm`) or 0.006 <!-- claim: eps_drop_31g --> (`31 µm`) would be in the region of rapid growth.
- **Scatter.** The `60 µm` side is one run. One of the three `31 µm` runs reached 28 <!-- claim: size_449_end --> mm at 3900 <!-- claim: revs_449_end --> revolutions. Two runs of `31 µm` glass with equal water had 2.8 <!-- claim: dup_31w_low --> and 12.2 <!-- claim: dup_31w_high --> mm at `600` revolutions.
- **Two maps.** The 1998 deformation number is about 8 <!-- claim: De_over_St --> times that of 2001. Take coordinates and borders from the same paper.
- **Limits.** One drum at one speed; samples biased towards small granules; sizes and yield stresses read from figures. One curve of Fig. 6d is taken as `0.417 mL/mL`, against its printed symbol.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the groups, `place_on_map` for reuse, and the study as a function of one configuration for the break table), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
