# C2.10: o-Xylene to phthalic anhydride, the classic hot spot

Froment's two-dimensional model of a cooled tube that oxidises *o*-xylene to
phthalic anhydride (2.5 cm wide, 3 m of catalyst, 44 g/Nm³ of xylene in air, salt
bath at the inlet temperature) gives a mild hot spot for an inlet at 357 °C,
30 <!-- claim: tm2d_hotspot_357_C --> °C above the inlet as the mean over
the cross-section and more on the axis, and is at the edge of runaway at an inlet three degrees higher.
**Rebuilt from the constants printed by Froment (1967), with nothing fitted, the
model that resolves the radial temperature profile runs away above
360.0 <!-- claim: t0crit_2d_C --> °C and the one-dimensional model above
363.9 <!-- claim: t0crit_1d_C --> °C, so the simpler model puts the limit about
4 <!-- claim: runaway_gap_C --> °C higher.** At 357 °C the bed is too short: the
phthalic anhydride conversion at 3 m is 10 % <!-- claim: pa_shortfall_at_3m_357 -->
below its maximum, which lies at 6.6 <!-- claim: z_pa_max_357_m --> m, and a
hotter inlet that would shorten this distance runs into the runaway limit. That
limit moves by about 0.3 <!-- claim: heat_transfer_slope_C_per_pct --> °C for
every percent by which both heat-transfer parameters change together, and by
about 2.4 <!-- claim: book_limit_drop_2d_C --> °C when the activation energies
are divided by 1.987 instead of the paper's 1.98 (to
357.6 <!-- claim: t0crit_2d_book_C --> and
361.5 <!-- claim: t0crit_1d_book_C --> °C: the gap between the models stays, the
mild hot spot at 357 °C does not), so the input data and the choice of the model,
not the numerics, decide how close to it one can operate. All comparisons are
with the author's own 1967 computations; the paper contains no measurements of
this reactor or of its kinetics.

- **Structures:** `S2` (1-D plug flow), `S6` (2-D radial dispersion, marched)
- **Reference:** Froment (1967), Ind. Eng. Chem. 59(2) 18–27,
  doi:10.1021/ie50686a006
- **Covers:** `D3.4` (the multitubular-reactor half of the same paper; the
  scope argument is recorded in `queue_cases/C2.10.yaml` and
  `queue_cases/D3.4.yaml`)
- **Runtime:** about 3 min
- **Source:** `index.py` (paired with `index.ipynb`); model code in `model.py`
  (`Tube2D`, `Tube1D`, `Tube1DSteady` take a pointwise source; they assume
  plug flow, no axial dispersion, constant dispersion and wall coefficients
  and a coolant constant along the tube; the o-xylene chemistry is
  `froment_source`), tested by `test_model.py`
- **Related:** `D1.1`, the author's 2011 textbook chapter, which restates this
  case; its transcribed rate constants are loaded here

## Agreement

Five stated model results reproduce to **4.0 <!-- claim: stated_mean_dev_pct --> % mean,
worst 8.6 <!-- claim: stated_worst_dev_pct --> %** (the 363 °C hot-spot rise; the
computed rise is 48 °C at an inlet 0.35 <!-- claim: inlet_offset_rise48_C --> °C
lower). The 2-D hot
spot at 357 °C comes out 29.53 <!-- claim: tm2d_hotspot_357_C --> °C against the
paper's "about 30". The 1-D runaway limit, 363.93 <!-- claim: t0crit_1d_C --> °C,
lands inside the paper's integer-probing bracket (363, 365]; the 2-D limit,
360.006 <!-- claim: t0crit_2d_C --> °C, is at the paper's 360 within 0.01 °C.
Which side of 360 it falls on is set by how the inputs are read, not by the
numerics: with the printed Pe_hR = 5.25 instead of the recomputed 5.2433 it is
359.964 <!-- claim: t0crit_2d_printed_pehr_C --> °C. The continuous gap
between the models is 3.93 <!-- claim: runaway_gap_C --> °C against the paper's
"within five degrees". Four printed transcription identities (Pe_hR, and U
for three λ_R/α_w combinations) close to 0.29 % or better. **Nothing is
fitted anywhere.**

The paper prints that at 357 °C "a length of 3 meters is sufficient to reach the
maximum in phthalic anhydride concentration" (p. 25), a misprint for
*insufficient*: the next sentence raises the inlet temperature "to overcome
this"; lower in the same column 357 °C "is insufficient to realize the desired
conversion in the given length of 2.5 to 3 meters"; and the author's textbook
(2011, p. 576) has "a length of 3 m is insufficient". The rebuild agrees: the
maximum is at 6.6 <!-- claim: z_pa_max_357_m --> m, and at 3 m the conversion is
10 % <!-- claim: pa_shortfall_at_3m_357 --> below it. At 360 °C the place of the
maximum depends on how Pe_hR is read: 3.2 <!-- claim: z_pa_max_360_m --> m with
the recomputed value, 0.8 <!-- claim: z_pa_max_360_printed_pehr_m --> m, in a
runaway, with the printed 5.25.

Bisected to 1e-4 °C, the 2-D limit sits 0.006 <!-- claim: t0crit_2d_minus_360_C --> °C
above 360. The paper's "completely negligible" influence of Pe_mR = 8 against 10
holds for the runaway limit too: on equal grids and tolerances it moves
0.043 <!-- claim: pe8_t0crit_shift_C --> °C. It does not hold for the 360 °C
profile of this rebuild, which lies so close below the limit that Pe_mR = 8
turns it into a runaway.

The limit rises by 3.1 <!-- claim: ten_percent_limit_shift_C --> °C when λ_R
and α_w are both raised by 10 % and by
1.6 <!-- claim: ten_percent_lam_only_shift_C --> °C when λ_R alone is; for a
fall of 10 % the shifts are -3.4 <!-- claim: minus_ten_percent_limit_shift_C --> °C
and -1.8 <!-- claim: minus_ten_percent_lam_only_shift_C --> °C.

Runaway means here that the radial-mean temperature rise passes 150 °C (300 °C
in the 1-D model); other caps move the 2-D limit by less than the bisection
tolerance.

Froment's textbook (2011, p. 573) prints the same ln A values with
E/R = 13,588, 15,803 and 14,394 K, which is E/1.987 where the paper has E/1.98.
With these rate constants and the paper's other data the 2-D hot spot at 357 °C
is 43.5 <!-- claim: tm2d_357_book_constants_C --> °C, not the "about 30" that
both texts state: a second set of rate constants, not a validation. The 2-D
runaway limit drops from 360.0 to 357.6 <!-- claim: t0crit_2d_book_C --> °C and
the 1-D limit from 363.9 to 361.5 <!-- claim: t0crit_1d_book_C --> °C.

## Provenance: tier 6, reproduction not validation

The paper contains **no measurements of the reactor or of its kinetics**. The
transport data it reviews (Figures 3 to 6 and 15) come from other authors:
measurements, and a few calculated lines. Its kinetics are asserted as
"fairly representative" of o-xylene oxidation on V₂O₅, never fitted to
measurements in this document, and every comparison target on this page is
Froment's own 1967 computed result. Calderbank (the catalogue row's second
name) is not on disk. Figures 7–14 are used qualitatively only; nothing was
digitised.

## Three typographic traps, all resolved from the paper's own numbers

1. **"G = 4.684 kg./sq. meter hr." is 4684**, a European thousands separator.
   Proof: p. 19 prints 4684 outright, and the printed Pe_hR = 5.25 equals
   G·c_p·d_p/λ_R only with 4684.
2. **"ΔH₃ = −1.090 kcal./gram mole" is −1090**, the same separator; −1.090
   would make total combustion 282× *less* exothermic than partial oxidation.
3. **"44 gram moles/cu. meter" is 44 g/Nm³**, Figure 11's own axis label; the
   arithmetic to N_A0 = 0.00924 closes for g/Nm³ and is off by 100× for mol/m³.

The break table runs all three taken literally.

## Cross-page

Shared constants are reconciled against the independently transcribed
parameter CSV of `D2.2` (Van Welsenaere & Froment 1970, the same reactor,
same k₁ three years later): eight of nine rows identical to <0.1 %. D2.2's
U = 82.7 is *inherited from this 1967 paper*, so that row is a shared source,
not a second witness; the independent check on U is the printed λ_R/α_w route.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/C2.10-o-xylene-phthalic-anhydride/index.py   # after editing index.py
python scripts/run_kernels.py pages/C2.10-o-xylene-phthalic-anhydride
GALLERY_OFFLINE=1 python -m pytest -q pages/C2.10-o-xylene-phthalic-anhydride/test_model.py
```

No PDF is needed to rebuild: both datasets are committed CSVs.

## Corrections

- 2026-12-26: "the paper contains no measurements" was wrong: Figures 3 to 6 and
  15 of the paper show heat- and mass-transport data of other authors, most of them
  measured.
  The paper has no measurements of this reactor or of its kinetics.
- 2026-12-26: "one more field: one more entry in `dispersion` and `wall`" was
  given as the way to add a second temperature. A catalyst temperature cannot be
  an added field, because the solid does not flow and every field of `Tube2D`
  is carried along the tube. The balance of the particle belongs inside
  `source(u)`. A field added after the temperature is then the one that the cap
  and the hot spot use, unless `field=` is passed.
- 2026-12-26: "The runaway limit is exponentially sensitive" was wrong: the
  limit shifts by about 33 <!-- claim: limit_per_ln_factor_C --> °C times the
  natural logarithm of a common factor on both heat-transfer parameters, at 44 g/Nm³. The hot spot
  close to the limit is the very sensitive quantity.
- 2026-12-26: "a mild hot spot, 30 °C above the inlet" did not say that 30 °C
  is the mean over the cross-section; the temperature on the axis is higher
  (p. 25).
- 2026-12-26: "the input data, not the numerics, decide how close to it one can
  operate" left out the choice of the model, and the page did not say that gas
  and catalyst have one temperature in both models.
- 2026-12-26: the sibling page `D2.2` was recommended for "same reactor, same
  $k_1$, closed-form critical-inlet criteria". It has the same reactor and the same $k_1$, but one
  first-order reaction, and its criteria are not to be applied to the three reactions of this page.
- 2026-12-26: "`model.Tube1DSteady` (upwind finite volumes, `pymrm.newton`)" was
  given without limits: it is for cases below the runaway limit, and a runaway
  threshold found with `model.critical_inlet` can depend on the cap when the feed
  is weak.
- 2026-12-26: "Take the rate constants from one document, with its gas constant"
  does not reproduce the case: the textbook is one document too, and its constants
  give a hot spot of 43.5 <!-- claim: tm2d_357_book_constants_C --> °C at 357 °C,
  not the 30 that it states. The constants of the 1967 paper, with its gas
  constant, reproduce the case.
- 2026-12-26: "its sensitivity to the heat-transfer data measured" read as if
  heat-transfer data were measured on this page; the sensitivity is computed.

- 2026-12-22: "not reproduced" was said of the 3 m bed length at 357 °C. The
  "sufficient" printed on p. 25 is a misprint for *insufficient*, and the model
  agrees with what the author concluded.
- 2026-12-22: "k2 and k3 have no independent witness anywhere on disk" was wrong:
  the author's 2011 textbook prints both again (p. 573), as loaded by `D1.1`.
- 2026-12-22: the text said that a separate `D3.4` page against "Froment &
  Bischoff's textbook treatment" would be validation. The textbook restates this
  same case, without measurements, and with rate constants that are E/1.987 in
  place of E/1.98.
- 2026-12-22: "Yagi–Kunii, the very correlation Froment used" was wrong: the paper
  takes λ_R from Kunii & Smith (1960), ref. 23.
- 2026-12-22: the wall term of the 1-D energy equation was printed as in the
  paper, without d_p. In the coordinate z = z'/d_p it is 4 U d_p/(G c_p d_t),
  which is what the code computes.
- 2026-12-22: "the paper's own 10 % parameter uncertainty is worth about 3 °C"
  holds for λ_R and α_w together, 3.1 <!-- claim: ten_percent_limit_shift_C --> °C
  for a rise of 10 %; for λ_R alone it is
  1.6 <!-- claim: ten_percent_lam_only_shift_C --> °C.
- 2026-12-22: "a quantity that doubles every ~2 °C of inlet temperature" was
  wrong: from 362 to 363 °C the computed rise goes from
  42.6 <!-- claim: rise1d_362_C --> to 52.1 <!-- claim: rise1d_363_C --> °C.
- 2026-12-22: "every stated number" and "first made" were too strong: the table
  holds eleven of the stated numbers, and the paper itself cites earlier
  two-dimensional calculations.
- 2026-10-30: the runaway limits were stated as 360.0078 and 363.9297 °C,
  midpoints of 0.02 °C brackets; bisected to 1e-4 °C they are 360.0060 and
  363.9333 °C (gap 3.9274 °C).
- 2026-10-30: both limits were stated to lie inside the paper's brackets,
  "360.01 in (357, 360]"; the 2-D limit is at 360 within the input reading.
- 2026-10-30: the 2-D margin above 360 °C was stated as 0.0078 °C; it is 0.006 °C.
- 2026-10-30: the Pe_mR = 8 shift of the runaway limit was stated as 0.04 °C,
  below the bisection tolerance; on equal grids and tolerances it is 0.043 °C.
- 2026-10-30: the phthalic anhydride maximum at 357 °C was stated to sit at or
  just beyond the 3 m exit; it is at 6.6 m, with the exit 10 % below it.
