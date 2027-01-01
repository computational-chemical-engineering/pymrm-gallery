# I2.2: Kriegsmann (1992): a microwave-heated slab runs away at less power than the uniform-temperature model says

A ceramic slab heated by a plane microwave absorbs more as it gets hotter, so its steady temperature against power is S-shaped. The two bends of the S are the critical powers. The page solves heat conduction and the wave equation together and compares both critical powers with those of the model that takes the temperature as uniform.

- **Structures:** `S3` (steady boundary value problem with several steady states)
- **Reference:** G. A. Kriegsmann, J. Appl. Phys. 71(4), 1960-1966 (1992), doi `10.1063/1.351191` (journal page = PDF page + 1958). Constants and the curves compared with: N. Gupta, V. Midha, V. Balakotaiah and D. J. Economou, J. Electrochem. Soc. 146(12), 4659-4665 (1999), doi `10.1149/1.1392690`.
- **Data:** turning points DIGITISED from Figs. 1, 4, 5, 7 and 8 of Gupta et al. (tier 6): computed curves of that paper, not measurements. Two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**The uniform-temperature model of a microwave-heated slab puts the power at which the slab runs away too high, and in most cases also the lower power to which it must be cut back before a hot slab cools again.** For a `1 cm` slab with the constants of Gupta et al. (1999) the first is 4.9 % <!-- claim: excess_1cm_upper --> too high and the second 34 % <!-- claim: excess_1cm_lower -->; the second is large because that slab is at about `2200 K`, where radiation makes the heat loss rise steeply. The inside of the slab is hotter than the faces that lose the heat, and hotter ceramic absorbs more. Where the field is the same at every depth and the Biot number (surface against internal heat transfer) is small, the excess is one third of that number, built with half the thickness and the slope of the whole heat loss at the critical temperature. Dividing by one plus that third leaves at most 12 % <!-- claim: left_after_rule_lower --> between `0.1` and `8 cm` for these constants; with other constants it can also make a small error larger.

- **The 34 % <!-- claim: excess_1cm_lower --> belongs to its constants.** With a temperature exponent of `2` in place of `1` it is 8.0 % <!-- claim: excess_chi2_lower -->. Kriegsmann expects Biot numbers near `0.0001`; there the excess is 1.2 % <!-- claim: excess_biot_1e-4_upper --> and 5.7 % <!-- claim: excess_biot_1e-4_lower -->.
- **Too low also occurs.** Without radiation, at `1.25 cm`, the lower power of the uniform model is 1.1 % <!-- claim: too_low_no_radiation --> too low, and the correction makes that worse.
- **Against Gupta et al.** The nine lower powers read from Fig. 8 agree within the drawn line. Of the eight extremes read from Fig. 4, 6 <!-- claim: fig4_within_half_line --> agree within half a line width; the maxima at `4.8` and `6.7 cm` are drawn 5 % <!-- claim: fig4_drawn_high_4p8cm --> and 9 % <!-- claim: fig4_drawn_high_6p7cm --> higher, and the reason was not found.
- **Factor of 2 in the Biot number.** Eqs. 3b and 3c of Kriegsmann give `hd/K` in the surface conditions, whereas the paper defines `hd/2K` (p. 1962), and does not show which was meant. The page uses `hd/K`, as Gupta et al. do. Only the conversion to `h`, `K` and field strength depends on it.
- **Limits.** Plane wave on one face, equal loss at both faces, constant properties, no melting, no cavity. Kriegsmann's own figures are not reproduced: their constants are not printed.

## Who did what

Spotz, Skamser and Johnson (1995) calculated the critical temperature for runaway as a function of the Biot number, by finite differences where the temperature gradients are large (abstract; the paper was not read). Kriegsmann and Varatharajah (1993), cited through Gupta et al. (1999) and not consulted, belongs to the models with a constant field and a temperature profile. Gupta et al. solved the full problem and state that the lumped model is an approximation "only in the limiting case of very small (and perhaps unrealistic) values of slab thickness" (p. 4665). The error of the two critical powers as a number was not found in the papers read.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both models, the thickness scan, the closed slab, the collocation route and `critical_powers` for reuse), `test_model.py`, `data/` (the digitised points and the check values, each with a provenance sidecar).
