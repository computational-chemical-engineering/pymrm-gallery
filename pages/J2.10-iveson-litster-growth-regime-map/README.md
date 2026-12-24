# J2.10: Iveson and Litster's granule growth regime map, tested on the authors' own drum runs

Wet powder tumbled in a drum forms granules, and Iveson and Litster (1998) sort how the granules grow on a map with two coordinates: how full of liquid the pores are, and how far a granule deforms when it collides. **In their own drum runs with glycerol, one run with `60 µm` glass grew from the start, to 7 <!-- claim: size_60g_900 --> mm in 900 <!-- claim: revs_60g --> revolutions, while three runs with `31 µm` glass and nearly the same liquid content stayed at 5 <!-- claim: size_31_3000 --> mm or less for 3000 <!-- claim: revs_31_small -->, although the map puts all four in its region of delayed growth.** The place of the `60 µm` run is an estimate: the papers read here give neither its yield stress, the stress at which a granule gives way, nor the porosity of its granules at this liquid content, but with glycerol the authors found no significant effect of particle size on the yield stress. The cause of the difference is not established; in 2001 the authors named the size of the pores between the particles among the quantities needed to predict the borders of the map. So do not take the kind of growth of your powder from runs with another particle size: test the powder itself, more than once and for at least as many revolutions as your process; in a smaller or slower drum the test may still miss growth, because the authors expect stronger collisions to turn delayed growth into steady growth (1998, p. 1517).

- **Structures:** none (two algebraic groups, no balance equation)
- **Reference:** S. M. Iveson and J. D. Litster, AIChE J. 44(7), 1510-1518 (1998), doi `10.1002/aic.690440705`. Also read and cited: S. M. Iveson and J. D. Litster, Powder Technol. 99, 234-242 (1998), the yield stresses; S. M. Iveson, P. A. L. Wauters, S. Forrest, J. D. Litster, G. M. H. Meesters and B. Scarlett, Powder Technol. 117, 83-97 (2001), doi `10.1016/S0032-5910(01)00317-5`, the revised map.
- **Data:** Figs. 5 to 8 of the first paper, Fig. 10 of the second and Fig. 13 of the third, DIGITISED (tier 4); independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

The authors report both behaviours (1998, p. 1515): steady growth of `60 µm` glass with glycerol, and delayed growth in one run with `31 µm` glass. They read their runs together as qualitative support for the map, which expects delayed growth more often as the yield stress rises. This page adds the place of the `60 µm` run at `0.441 mL/mL`, which their Fig. 7 does not show.

**The map as a whole.** Of the 25 runs, 22 <!-- claim: map25_right --> fall in the right region of the map, two do not and one is undecided. This is no independent test, because the borders come from Fig. 7, which shows 16 of these runs.

**The place of the `60 µm` run.** The map would expect the steady growth that was seen if the yield stress were about 84 <!-- claim: Y_needed_60g --> kPa or less. At a higher glycerol content the lower end of the error bar for this glass is 3.8 <!-- claim: Y_margin_60g --> times that. The liquid filling of the pores is less certain, because the paper assumes the porosity of the granules. A porosity lower by 0.012 <!-- claim: eps_drop_60g --> would put this run in the region of rapid growth, which was not seen either. For the `31 µm` run with the same liquid content 0.006 <!-- claim: eps_drop_31g --> is enough, and for the one at `0.449 mL/mL` less than the printed error of the porosity.

**Scatter.** The `60 µm` side is a single run, and repeated runs differ: two runs of `31 µm` glass with equal water had granules of 2.8 <!-- claim: dup_31w_low --> and 12.2 <!-- claim: dup_31w_high --> mm after `600` revolutions. A run that stays small can still grow later: one of the three `31 µm` runs with glycerol reached 28 <!-- claim: size_449_end --> mm at 3900 <!-- claim: revs_449_end --> revolutions.

**Two versions of the map.** In 2001 the authors defined the number for the deformation with half the velocity and a factor 1/2. A number of 1998 is about 8 <!-- claim: De_over_St --> times that of 2001 (their own conversion, 2001, p. 86). Take coordinates and borders from the same paper.

**Limits.** The runs come from one drum at one speed, the samples were biased towards small granules, and sizes and yield stresses are read from figures. The sizes `60` and `31 µm` are surface means; the mass means are `122` and `68 µm`. One of the three `31 µm` curves is taken as `0.417 mL/mL`, where Fig. 7 has a point, although its symbol in Fig. 6d is that of `0.490`.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the groups, `place_on_map` for reuse, and the study as a function of one configuration for the break table), `test_model.py`, `data/` (six digitised figures and the check values, each with a provenance sidecar).
