# I2.2: Kriegsmann (1992): thermal runaway of a microwave-heated ceramic slab, and the error of taking its temperature as uniform

A ceramic slab heated by a plane microwave absorbs more as it gets hotter, so its steady temperature against power is S-shaped. The two bends of the S are the critical powers. The page solves heat conduction and the wave equation together and compares both critical powers with those of the model that takes the temperature as uniform.

- **Structures:** `S3` (steady boundary value problem with several steady states)
- **Reference:** G. A. Kriegsmann, J. Appl. Phys. 71(4), 1960-1966 (1992), doi `10.1063/1.351191` (journal page = PDF page + 1958). Constants and the curves compared with: N. Gupta, V. Midha, V. Balakotaiah and D. J. Economou, J. Electrochem. Soc. 146(12), 4659-4665 (1999), doi `10.1149/1.1392690`.
- **Data:** points DIGITISED from Figs. 1, 4, 5, 7 and 8 of Gupta et al. (tier 6): computed curves of that paper, not measurements. Kriegsmann's own figures are not reproduced: their constants are not printed. Two tables of independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**Microwaves heat a ceramic slab until, at a certain power, its temperature jumps; it cools again only below a second, lower power. For a `1 cm` slab with the constants of Gupta et al. (1999), a model that gives the whole slab one temperature puts the first power 4.9 % <!-- claim: excess_1cm_upper --> and the second 34 % <!-- claim: excess_1cm_lower --> too high.** The inside is hotter than the faces that lose the heat, and hotter ceramic absorbs more, so a slab with a temperature profile needs less power; at the second power, near `2200 K`, radiation makes the difference large. Where radiation adds little to the heat loss, the second power can come out slightly too low instead, because hotter ceramic also weakens the wave. For these constants, dividing both powers by one plus a third of a Biot number that includes radiation leaves an error of at most 12 % <!-- claim: left_after_rule_lower --> between `0.1` and `8 cm`; this compares two models and gives no design values.

- **Constants** (Table I): heat transfer `h` 170 W/(m² K), conductivity `K` 10 W/(m K), emissivity 0.7, relative permittivity 10, 2.45 GHz, loss tangent 0.0012 at 300 K, growing as exp(`T`/300 K - 1).
- **Other constants.** With twice that exponent the 34 % <!-- claim: excess_1cm_lower --> becomes 8.0 % <!-- claim: excess_chi2_lower -->, without radiation 0.70 % <!-- claim: excess_no_radiation_1cm_lower -->; at `1.25 cm` without radiation the second power is 1.1 % <!-- claim: too_low_no_radiation --> too low.
- **Biot number:** slope of the whole heat loss at the critical temperature, times half the thickness `d`, over `K`.
- **Small Biot numbers.** With `hd/2K` and its radiation counterpart at Kriegsmann's typical `0.0001` (p. 1962) the excess is still 1.2 % <!-- claim: excess_biot_1e-4_upper --> and 5.7 % <!-- claim: excess_biot_1e-4_lower -->.
- **Against Gupta et al.** The lower powers read from Figs. 4 and 8 agree within half a line width, as do 6 <!-- claim: fig4_within_half_line --> of eight extremes of the upper power; two maxima are drawn 5 % <!-- claim: fig4_drawn_high_4p8cm --> and 9 % <!-- claim: fig4_drawn_high_6p7cm --> higher, reason not found. Fig. 5 has the upper power at `3 cm` `1 %` higher.
- **Factor of 2.** Kriegsmann's Eqs. 3b and 3c give `hd/K`, his definition is `hd/2K`; which was meant is not said in his 1992 paper, and the two papers of 1991 that he cites there were not read. The page uses `hd/K`, as Gupta et al. do.
- **Limits.** Plane wave on one face, equal loss at both faces, no melting, no cavity.

## Who did what

Spotz, Skamser and Johnson (1995) calculated the critical temperature for runaway as a function of the Biot number, by finite differences where the temperature gradients are large (abstract; the paper was not read). Kriegsmann and Varatharajah (1993), cited through Gupta et al. (1999) and not consulted, belongs, like the work of Spotz et al., to the models that Gupta et al. describe as having a constant field and a temperature profile (p. 4659; they count Spotz et al. also among the models with uniform field and temperature). Gupta et al. solved the full problem and state that the lumped model is an approximation "only in the limiting case of very small (and perhaps unrealistic) values of slab thickness" (p. 4665). The error of the two critical powers as a number was not found in the papers read. Spotz et al. may contain it: according to the abstract they treat both the limit of small temperature gradients and the case with large ones.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (both models, the thickness scan, the closed slab, the collocation route and `critical_powers` for reuse), `test_model.py`, `data/` (the digitised points and the check values, each with a provenance sidecar).
