# G1.5: Al-Dahhan and Dudukovic (1995), catalyst wetting efficiency at high pressure

In a trickle bed the liquid wets only part of the outer catalyst surface. Al-Dahhan and Dudukovic (1995)
measured that wetted fraction with hexane and nitrogen in a bed of spheres and a bed of extrudates, and fitted it
with their eq. 9, which needs the pressure drop as an input. At the same liquid rate, raising only the pressure,
from 0.31 to 3.55 MPa at about 1 cm/s of gas, changed it by -0.4 % <!-- claim: r4_p4_sphere_min --> to 4.3 % <!-- claim: r4_p4_extrudate_max -->, inside the experimental
error of "below 5%" that the paper states (p. 2386); with the gas velocity raised to 8.5 or 8.75 cm/s as well, it was
7.2 % <!-- claim: r4_gain_sphere_rel_min --> to 12.3 % <!-- claim: r4_gain_sphere_rel_max --> (spheres) and 14.0 % <!-- claim: r4_gain_extrudate_rel_min --> to 14.4 % <!-- claim: r4_gain_extrudate_rel_max --> (extrudates) higher than at 0.31 MPa and 1 cm/s.
**With the measured pressure drops, n-hexane properties and predictions above 1 set to 1, eq. 9 is within 10 % of all
37 <!-- claim: r2_inside_capped_exp --> values it was fitted to (mean error 3.32 % <!-- claim: r2_mre_capped_exp -->; on average -4.46 % <!-- claim: r4_bias_sphere --> for the spheres, too low, and
+2.11 % <!-- claim: r4_bias_extrudate --> for the extrudates, too high). Expect larger errors on data it was not fitted to: for El-Hisnawi's (1981)
data, at atmospheric pressure and with a broad range of liquids, the paper reports a mean error of 20 % without and
13 % with an estimated pressure drop (p. 2387).**

M. H. Al-Dahhan and M. P. Dudukovic, "Catalyst wetting efficiency in trickle-bed
reactors at high pressure", *Chem. Eng. Sci.* **50**(15) 2377-2389 (1995),
[doi:10.1016/0009-2509(95)00092-J](https://doi.org/10.1016/0009-2509(95)00092-J). The
page evaluates eq. 9 with its printed constants at the paper's own measured pressure
drops (Figs 4b, 5b) and sets it against the wetting efficiencies it was fitted to (Figs
4a, 5a), the paper's parity plot (Fig. 6) and trend figure (Fig. 7); it tests El-Hisnawi's
eq. 1 at the lowest pressure, and solves with pymrm the pellet moment problem behind the tracer
method of Tables 1 and 2.

## Contents

| file | what it is |
| --- | --- |
| `index.py` | the page, in jupytext percent format. Edit this, not the notebook |
| `index.ipynb` | the paired, executed notebook; `jupytext --sync` keeps the two in step |
| `model.py` | eq. 9, eq. 1, the metrics and refits, the input checks, the tracer relations and the pymrm pellet moment BVP |
| `test_model.py` | fast checks of `model.py` |
| `agreement.json` | every number the page states, written by the Claims cell and checked by CI |
| `data/al-dahhan-1995-printed-numbers.csv` | every constant, range, legend value and stated error the page uses, as printed |
| `data/al-dahhan-1995-fig4.csv`, `-fig5.csv` | wetting efficiency and pressure drop against L, spheres and extrudates, digitised |
| `data/al-dahhan-1995-fig6.csv`, `-fig7.csv` | the parity plot and the trend figure, digitised |
| `data/digitise.py` | the readings of Figs 4 to 7 and their calibration; writes the four figure CSVs |
| `data/nist-n-hexane-298k.csv` | n-hexane density and viscosity at 298 K (NIST WebBook), the one external input |
| `data/check_values.csv` | the page's functions at one test condition, computed by a second route |
| `meta.yaml` | page metadata, validated against `models.yaml` |

Each CSV has a `.meta.yaml` provenance sidecar beside it.

## Things to know before reusing this

- Eq. 9 reduces to $K L^{1/3}\varepsilon_B^{-1/3}\psi_L^{1/9}$: at a given liquid rate, voidage and
  $\psi_L$ the particle diameter cancels. Size still acts through the pressure drop in $\psi_L$: at the same
  flows and voidage a smaller particle gives a larger pressure drop, and so a higher wetting. To compare sizes,
  compute the pressure drop for each size first. Whether the size effect is right is not tested here: the two
  beds differ in size, shape and voidage at once.
- Eq. 9 recomputed here gives a mean relative error of 3.32 % <!-- claim: r2_mre_capped_exp -->
  with predictions capped at 1 and 4.01 % <!-- claim: r2_mre_uncapped_exp --> uncapped; the paper
  prints "The mean relative error is 3.7%.", which its own Fig. 6 reproduces (3.67 % <!-- claim: r3_mre_B -->).
  Whether the authors capped, and which liquid properties they used, is not printed.
  These are the data eq. 9 was fitted to. On El-Hisnawi's (1981) data the paper itself reports "The mean relative
  error of the developed model for El-Hisnawi's (1981) data is 20%" without the pressure-drop term and "13%" with an
  estimated one (p. 2387). Those data are at atmospheric pressure and cover a broad range of liquids, in a bed the paper calls close to its own: expect errors of that size on data eq. 9 was not fitted to, another liquid included.
- The error of eq. 9, (predicted - measured)/measured, depends on the bed: -4.46 % <!-- claim: r4_bias_sphere --> for
  the spheres (eq. 9 too low) and +2.11 % <!-- claim: r4_bias_extrudate --> for the extrudates (too high), a split of
  5.1 <!-- claim: r4_bias_z_cases --> standard errors with the nine case means as units. The paper states an
  experimental error below 5 % (p. 2386), and eq. 8 rests, for every point of a bed, on the liquid-filled diffusivity
  read from the slope of a line (p. 2383). An error of 14 % <!-- claim: r4_split_as_de_lf --> in that value for one bed
  would also give this split: its cause is not established.
- With measured wetting efficiencies for a new bed, refit the prefactor, and the exponents if possible: within the
  paper's beds the pressure-drop exponent is 0.0790 <!-- claim: r4_m --> (case
  bootstrap 95 % 0.0704 <!-- claim: r4_m_lo --> to 0.0889 <!-- claim: r4_m_hi -->), below the printed 1/9.
- El-Hisnawi's eq. 1 lies above the low-pressure data (cases 2 and 3) at 16 <!-- claim: r5_above --> of
  17 <!-- claim: r5_n --> points, and "within the error margin of the correlation (± 10%)" at only
  9 <!-- claim: r5_within10 -->.
- The lines for the dimensionless variance in Tables 1 and 2 hold for $\sigma^2/(2\mu_1^2)$, as in eq. 3 of Mills and
  Dudukovic (1981), the source of Table 2, not for the printed $\sigma^2/\mu_1^2$ (the last line of Table 1 also lacks the square on its denominator). Used as printed they give
  0.5 <!-- claim: r6_de_recovered_over_true --> of the true effective diffusivity; the ratio in eq. 8 is not affected
  when both diffusivities are found in the same way. (Table 1 is checked against the cylinder coefficient only:
  El-Hisnawi 1981 is not on disk.)

## Corrections

- 2026-12-27: named only "the liquid-filled lines of Table 1" (and Table 2) as lacking the factor 2. The two reduced
  variance lines of the two-phase part of Table 1 (p. 2382) lack it too.
- 2026-12-27: gave the pressure range of Table 3 as "0.31 to 4.93 MPa"; it prints 5.0 MPa (4.93 is the legend of
  Fig. 5), and said that pymrm "enters only in the moment problem" (`find_roots` is used once in the wetting part).
- 2027-01-01: wrote "it has no particle-size dependence" (and "Do not use it to compare particle sizes."). Size acts
  through the pressure drop in $\psi_L$: at the same flows and voidage a smaller particle gives a larger pressure drop,
  and so a higher wetting; only at a given $\psi_L$ does the diameter cancel.
- 2027-01-01: wrote "spheres below eq. 9, extrudates above it". With the error (predicted - measured)/measured at
  -4.46 % <!-- claim: r4_bias_sphere --> for the spheres and +2.11 % <!-- claim: r4_bias_extrudate --> for the extrudates,
  eq. 9 is too low for the spheres and too high for the extrudates.
- 2027-01-01: advised "refit $a_{bed}$, $n$ and $m$ with `model.design_bed` and `model.ols`" for a new bed;
  `design_bed` knows only the two beds of the paper and `ols` stops on a new bed. The refit needs measured wetting
  efficiencies, and the design matrix is built directly.
- 2027-01-01: wrote that pellet coefficients of a hollow cylinder or a callable area profile "come from `model.pellet_moment_coef`".
  It takes `nu` = 0, 1 or 2 only (slab, long cylinder, sphere).
- 2027-01-01: wrote "Table 2 and Table 1 of the paper write the tracer variance without the factor 2". Table 2 prints the
  right-hand side of eq. 3 of Mills and Dudukovic (1981), which is for half the dimensionless variance. The 0.5 <!-- claim: r6_de_recovered_over_true --> holds for a reader who uses the printed line with $\sigma^2/\mu_1^2$; which form the authors used is not stated.
- 2027-01-01: wrote of the pymrm solve "it is what shows that Tables 1 and 2 carry those coefficients while dropping the factor 2". The solve confirms the coefficients
  1/15, 1/8 and 1/3; the factor 2 comes from the closed-form variance.
- 2027-01-01: `models.yaml` listed "Δp, holdup, wetting at pressure" as what the page predicts. The page takes the
  pressure drop as an input and does not cover holdup.
