# C2.13 CO and propylene oxidation on a platinum catalyst: the rate law of Voltz et al.

Voltz, Morgan, Liederman and Jacob (1973), *Ind. Eng. Chem. Prod. Res. Dev.*
12, 294-301, doi:10.1021/i360048a006.

**The rate law of Voltz, Morgan, Liederman and Jacob (1973) for CO and
propylene oxidation on platinum takes propylene in ppm as C6, which is half the
propylene ppm; read as plain ppm, it no longer follows the authors' own
calculated curves of Figures 19 and 20.** The authors measured both oxidations on a fresh pelleted
platinum-alumina catalyst in a reactor close to isothermal, and in their rate
equations CO, propylene and NO inhibit both reactions. This page rebuilds that
reactor with pymrm and compares it with the calculated lines and the
measurements of Figures 19 and 20 at 550 °F: space time times space
velocity, which should be one number for all lines, scatters by 0.047 <!-- claim: a_spread_dex --> dex (11 <!-- claim: a_spread_pct --> % in space
velocity) with C6 and by 0.143 <!-- claim: a_spread_other_basis_dex --> dex with plain ppm. The scatter that is left is about ten times the reading
error, so the page comes close to these lines but does not
reproduce them. Against the measurements the root-mean-square miss is 6.3 <!-- claim: rms_fig19_pp -->
percentage points for CO and 13.3 <!-- claim: rms_fig20_pp --> for propylene.

The page

- transcribes Table I and evaluates the rate law, locating the rate maximum in
  CO by root finding (0.330 <!-- claim: co_max_550F --> mol % CO at the temperature and propylene of curve G);
- rebuilds the paper's isothermal integral reactor (eq 1) with pymrm
  (`IntegralReactor` in `model.py`) and checks it against a `solve_ivp` march;
- tests the reconstruction against the authors' own calculated lines of
  Figures 19 and 20: where the authors' line at the largest gap, curve A of
  Figure 19, reads half conversion, this reactor gives 33 <!-- claim: conv_at_largest_dev_pct --> %;
  the cause is not established;
- compares with the measured markers. Table I was fitted to these runs, so this
  comparison is not a validation;
- checks that the adsorption constants and activation energies used by `I1.2`
  (Oh and Cavendish 1982, who used this rate law with recalibrated rate constants
  in their monolith model) are Voltz's, unit-converted at face value; on the C6
  basis found here, K2 and K3 for propylene mole fractions are half and a
  quarter of theirs. These values do not go into Oh and Cavendish's set: they
  fitted k1 and k2 with K2 and K3 as they print them, and the page prints the factor by
  which the CO rate changes if k1 is kept;
- states where the rate law alone stops being applicable: above the paper's
  kinetic range, where mass transfer controls, it converts more CO than the paper
  measured (Figure 13);
- gives the factors the paper uses for aged catalyst (Table II) and for a
  platinum monolith.

The space velocity of the figures corresponds to 0.59 <!-- claim: a_fit_over_a_0C -->
times the V/F of the bulk bed volume with F at 550 °F and the litre at the
ice point. The paper calls V the volume of catalyst and does not say which
volume it used; a voidage would give this factor if V is the pellets alone.

## Files

- `index.py` / `index.ipynb`: the page (jupytext pair).
- `model.py`: rate constants, rates, the CO rate maximum, `IntegralReactor`
  (pymrm) and `march` (`solve_ivp`).
- `test_model.py`: fast checks, including one stored claim.
- `extract_figures.py`: regenerates the digitised CSVs from a local copy of the
  PDF (not in the repository).
- `data/`: Table I, the legend compositions, the measured markers and the
  calculated-line crossings, each with a `.meta.yaml` provenance sidecar.

## Corrections

- 2026-12-23: titled "Three-way catalyst: Voltz CO and propylene oxidation kinetics".
  A three-way catalyst also reduces NO; the paper studied platinum oxidation
  catalysts and found no detectable conversion of NO to other products (p. 296),
  with oxygen in excess in every feed of Figures 19 and 20.
- 2026-12-23: stated "The authors' calculation reproduced". The space-time factor
  inferred from their lines scatters by 0.047 <!-- claim: a_spread_dex --> dex, 11 <!-- claim: a_spread_pct --> % in space
  velocity, about ten times the reading error of the lines; at the point of
  largest gap this reactor gives 33 <!-- claim: conv_at_largest_dev_pct --> % where their line reads half conversion. It
  comes close to the calculated lines of Figures 19 and 20 and does not reproduce them; curve A of Figures 21 and 22 (engine exhaust) is further off.
- 2026-12-23: stated "a factor no stated basis explains". The paper calls V the volume of
  catalyst and gives neither the pellet density nor the temperature of the litre:
  the factor 0.59 <!-- claim: a_fit_over_a_0C --> is what a voidage of the bed would give if V is the pellets
  alone, and the paper does not say which volume it used.
- 2026-12-23: stated "Their Table I is still the kinetics of most catalytic-converter models".
  The page shows only that Oh and Cavendish (1982) used this rate law with recalibrated
  rate constants in their monolith model (`I1.2`).
