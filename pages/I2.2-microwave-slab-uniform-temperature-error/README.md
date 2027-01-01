# I2.2: Kriegsmann (1992): thermal runaway of a microwave-heated ceramic slab, and the error of taking its temperature as uniform

A ceramic slab heated by a plane microwave absorbs more as it gets hotter, so its steady temperature against power is S-shaped. The two bends of the S are the critical powers. The page solves heat conduction and the wave equation together and compares both critical powers with those of the model that takes the temperature as uniform.

- **Structures:** `S3` (steady boundary value problem with several steady states)
- **Reference:** G. A. Kriegsmann, J. Appl. Phys. 71(4), 1960-1966 (1992), doi `10.1063/1.351191` (journal page = PDF page + 1958). Constants and the curves compared with: N. Gupta, V. Midha, V. Balakotaiah and D. J. Economou, J. Electrochem. Soc. 146(12), 4659-4665 (1999), doi `10.1149/1.1392690`.
- **Data:** points DIGITISED from Figs. 1, 4, 5, 7 and 8 of Gupta et al. (tier 6): computed curves of that paper, not measurements. Kriegsmann's own figures are not reproduced: their constants are not printed. Two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Microwaves heat a ceramic slab until, at a certain power, its temperature jumps; it cools again only below a second, lower power. A model that gives the whole slab one temperature puts the first power too high in every slab compared here, and the second in every slab here that also loses heat by radiation.** For a `1 cm` slab with the constants of Gupta et al. (1999) the excess is 4.9 % <!-- claim: excess_1cm_upper --> and 34 % <!-- claim: excess_1cm_lower -->; the second is large because the slab is then at about `2200 K`, where radiation makes the heat loss rise steeply. At the first power the cause is that the inside is hotter than the faces that lose the heat, and hotter ceramic absorbs more; at the second, hotter ceramic also weakens the wave in the slab, which works the other way. Dividing the model's power by one plus a third of a Biot number (surface against internal heat transfer, with half the thickness and the slope of the whole heat loss) leaves at most 12 % <!-- claim: left_after_rule_lower --> between `0.1` and `8 cm` for these constants. Both models keep all properties constant except the absorption, so these are differences between two models, not design values.

The excess is the power of the uniform model over that of the full model, minus one.

- **The 34 % <!-- claim: excess_1cm_lower --> belongs to its constants.** With a temperature exponent of `2` in place of `1` it is 8.0 % <!-- claim: excess_chi2_lower -->, without radiation 0.70 % <!-- claim: excess_no_radiation_1cm_lower -->.
- **Small Biot numbers.** Kriegsmann gives typical values near `0.0001` for `hd/2K` and for its radiation counterpart (p. 1962). With these and the other constants of the `1 cm` slab the excess is still 1.2 % <!-- claim: excess_biot_1e-4_upper --> and 5.7 % <!-- claim: excess_biot_1e-4_lower -->: radiation at the critical temperatures raises the Biot number of the whole loss to 0.027 <!-- claim: biot_s_1e-4_upper --> and 0.14 <!-- claim: biot_s_1e-4_lower -->. Read as `hd/K`, the excess is about half.
- **Too low also occurs.** In 3 <!-- claim: slabs_lower_too_low --> of 86 <!-- claim: slabs_compared --> slabs the lower power is, all three among the four slabs without radiation, by 1.1 % <!-- claim: too_low_no_radiation --> at `1.25 cm`.
- **Against Gupta et al.** All lower powers read from Figs. 4 and 8 agree within half a line width, as do 6 <!-- claim: fig4_within_half_line --> of eight extremes of the upper power; two maxima are drawn 5 % <!-- claim: fig4_drawn_high_4p8cm --> and 9 % <!-- claim: fig4_drawn_high_6p7cm --> higher, reason not found.
- **Factor of 2 in the Biot number.** Kriegsmann's Eqs. 3b and 3c give `hd/K` in the surface conditions, whereas the paper defines `hd/2K` (p. 1962); which was meant is not said. The page uses `hd/K`, as Gupta et al. do, and half the printed dimensionless power. Only the conversion to `h`, `K` and field strength depends on it.
- **Limits.** Plane wave on one face, equal loss at both faces, no melting, no cavity.

## Who did what

Spotz, Skamser and Johnson (1995) calculated the critical temperature for runaway as a function of the Biot number, by finite differences where the temperature gradients are large (abstract; the paper was not read). Kriegsmann and Varatharajah (1993), cited through Gupta et al. (1999) and not consulted, belongs to the models with a constant field and a temperature profile. Gupta et al. solved the full problem and state that the lumped model is an approximation "only in the limiting case of very small (and perhaps unrealistic) values of slab thickness" (p. 4665). The error of the two critical powers as a number was not found in the papers read. Spotz et al. may contain it: according to the abstract they treat both the limit of small temperature gradients and the case with large ones.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both models, the thickness scan, the closed slab, the collocation route and `critical_powers` for reuse), `test_model.py`, `data/` (the digitised points and the check values, each with a provenance sidecar).
