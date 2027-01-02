# F1.1: Akita and Yoshida, gas holdup and kLa in bubble columns

Gas holdup and volumetric mass-transfer coefficient correlations from Akita &
Yoshida, *Ind. Eng. Chem. Process Des. Dev.* **12**(1) 76-80 (1973),
[doi:10.1021/i260045a015](https://doi.org/10.1021/i260045a015), and the bubble
size, interfacial area and liquid-side coefficient of their sequel, **13**(1)
84-91 (1974), [doi:10.1021/i260049a016](https://doi.org/10.1021/i260049a016).

**Given the measured gas holdup, the correlation of Akita and Yoshida (1973) for the
volumetric mass-transfer coefficient $k_La$ of a bubble column matches the water data at
30 °C that went into its coefficient, in columns of 15.2 and 30.1 cm (measured over
calculated 0.94 <!-- claim: f7_wide_geo_ratio --> in the geometric mean, 0.71 <!-- claim: f7_wide_min_ratio --> to 1.25 <!-- claim: f7_wide_max_ratio --> per point), but the $k_La$ they
measured in a 0.15 M sodium sulfite solution, in columns of 15.2 to 60 cm, is 1.66 <!-- claim: f6_wide_geo_ratio --> times
the correlation.** The paper's sulfite runs are oxidation experiments with air, its water runs
physical absorption of oxygen; the sulfite data are not in the legend of the figure from
which the coefficient was read, and the cause of the gap is not established here. In a 7.7 cm column,
which the authors left out of the fit, the measured $k_La$ of water is 0.52 <!-- claim: f7_geo_ratio_D7 --> times the
correlation. Their 1974 paper splits $k_La$ into the interfacial area and the
liquid-side coefficient $k_L$; the product of the two is 1.07 <!-- claim: kla_product_geo_ratio --> times the 1973 correlation, an
agreement that the authors state themselves. They fitted $k_L$ to new $k_La$ data, taken
with perforated and porous plates instead of a single orifice, and then confirmed it on
single-orifice $k_La$ data of the 1973 paper.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/akita-yoshida-1974-table2-properties.csv` | liquid properties, 1974 Table II |
| `data/akita-yoshida-1974-table4-bubble-sizes.csv` | the counted bubble size distribution of one run, 1974 Table IV |
| `data/akita-yoshida-1973-table2-ranges.csv` | ranges and dimensionless groups of the mass-transfer runs, 1973 Table II |
| `data/akita-yoshida-1974-fig12.csv` | calculated against observed kLa, digitised from 1974 Figure 12 |
| `data/akita-yoshida-1973-fig6-7.csv` | measured kLa against measured holdup, digitised from 1973 Figures 6 and 7 |
| `data/akita-yoshida-printed-numbers.csv` | every published constant and printed result the page uses |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it.

## Things to know before reusing this

**This is a correlation, not a discretised model.** The functions `holdup_eq11`,
`kla_eq18`, `dvs_eq19`, `kl_eq32` and `a_eq24` in `index.py` take SI
arguments or the dimensionless groups, and the dictionary of published constants; no pymrm operator appears. pymrm
supplies `pymrm.checks.find_roots` for the implicit holdup.

**The two papers' kLa are not one correlation.** The 1974 product of kL and area
is 1.071 <!-- claim: kla_product_geo_ratio --> times the 1973 kLa at the same
holdup, as a geometric mean over the matched 1973 Table II points. The authors state
the agreement themselves (1974, page 90).

**kLa and area are per volume of aerated liquid.** Divide by one minus the holdup for a
balance per volume of liquid.

**The ranges differ.** The 1974 correlations rest on columns of at most 30 cm and gas
velocities below 150 m/h, the kLa coefficient of 1973 on columns of 15.2 and 30.1 cm
without electrolyte. The holdup, the 1973 kLa and the bubble size correlations rest on runs
with a single-orifice sparger. Eq. 18 does not hold for a 7.7 cm column. The 1974
product is uncertain there: for water at 30 °C the measured kLa is about half of it, but at 20 °C
the 1974 paper reports good agreement of its calculation, from measured bubble sizes, with the
measured kLa of three liquids in that column (Figure 12). See Reuse on the page.

**Eq. 23 is a power-law stand-in for the holdup correlation** that the 1974 paper
uses up to the holdup limit it states. At that limit eq. 11 needs
1.280 <!-- claim: eq23_ratio_at_eps_max --> times the velocity eq. 23 gives for the
same holdup. Use eq. 11.

**One Table IV entry disagrees with its counts.** The third-moment entry of the eleventh size class is
printed 25.54 <!-- claim: t4_worst_dmu3_printed --> where the counts give 23.55 <!-- claim: t4_worst_dmu3_computed -->;
the printed column total agrees with the computed value, not with
the printed entry.

## Corrections

- 2026-12-23: said that the check of the 1974 pieces against the 1973 product is one the papers "do not print". The 1974 paper states that agreement itself (page 90); the page adds the number.
- 2026-12-23: gave as the "Correlated range" of all five functions "the column diameters, velocities and liquids of the 1973 Table II". The 1974 correlations for bubble size, area and kL rest on columns of at most 30 cm and gas velocities below 150 m/h; their authors expect them to hold "probably" up to 60 cm and 1500 m/h.
- 2026-12-23: counted the sulfite solution among the correlated liquids of eq. 18 without a reservation. Its data support the exponents of holdup and diameter (Figures 6 and 8), but it is not in the legend of the figure from which the coefficient was read, and the kLa measured in it is 1.66 <!-- claim: f6_wide_geo_ratio --> times eq. 18 at the measured holdup in the columns of 15.2 to 60 cm.
- 2026-12-23: said that the page "checks what can be checked" and that the 1973 kLa correlation "meets no measured kLa", because of a figure "without a calibratable ordinate". Figures 6 and 7 of the 1973 paper plot measured kLa on labelled axes; the page now compares eq. 18 with them.
- 2026-12-23: said that the holdup is independent of the column diameter and that kLa grows as its power 0.17 for "columns of 7.7 to 60 cm". Both hold for columns of about 15 cm and wider; in the 7.7 cm column the measured kLa of water is 0.52 <!-- claim: f7_geo_ratio_D7 --> times eq. 18.
- 2026-12-23: said that the 1974 correlations for bubble size, area and kL "are built on the 1973 holdup correlation". Only the explicit area, eq. 24, uses it. The kL correlation was fitted to new kLa data and confirmed on kLa data of the 1973 paper.
- 2026-12-23: said of the Table IV run: "The glycol concentration is not stated". Table III and the text list glycol apart from the aqueous solutions, so the run is 100 % glycol; eq. 19 gives 1.10 <!-- claim: t4_dvs_eq19_over_counted --> times its counted bubble size.
- 2027-01-02: gave the ranges of the correlations without the sparger. The holdup, the 1973 kLa and the bubble size correlations rest on runs with a single-orifice sparger; with perforated or porous plates the bubbles can be much smaller than eq. 19 gives (1974, Figure 8).
- 2027-01-02: gave eqs. 19, 24 and 32 for "columns of at most 30 cm" without an exception for the 7.7 cm column. There the measured kLa of water at 30 °C is 0.49 <!-- claim: f7_product_geo_ratio_D7 --> times their product.
