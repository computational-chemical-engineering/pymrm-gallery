# H1.4: Itoh Pd membrane reactor: shifting a dehydrogenation equilibrium

Reproduces Itoh (1987), *A membrane reactor using palladium*, AIChE Journal
**33**(9) 1576–1578, [doi:10.1002/aic.690330921](https://doi.org/10.1002/aic.690330921).

- **Source of the page:** `index.py` (paired with `index.ipynb`); model code in
  `model.py` (`ItohCase` for the printed constants, the equilibrium closure
  `kp_of_xeq` and its inverse, the pointwise `source` of Eqs. 1 and 7, the
  kinetics-free `ceiling`, the pymrm `MembraneReactor` with its tube and shell
  channels in a `BlockLayout`, co-current or counter-current, and
  `conversion_ivp`, the same `source` integrated by Radau), tested by `test_model.py`.
- **Runtime:** about 15 seconds.
- `data/itoh-1987-stated-values.csv` and its `.meta.yaml`: the stated values
  (tier 2: numbers printed in the paper) with their provenance.

**Taking hydrogen out through a palladium wall lets the dehydrogenation of
cyclohexane, diluted in argon at 473 K and 1 atm, which stops at 18.7 % <!-- claim: equilibrium_conversion_stated --> conversion in
an ordinary tube, run to a measured 99.7 % <!-- claim: conversion_measured -->.** Itoh's two-channel plug-flow model, with nothing
fitted and the equilibrium constant taken from that 18.7 %, gives 99.83 % <!-- claim: conversion_model --> at the
same point (2.90e-7 mol/s of cyclohexane, 11.8e-5 mol/s of argon purge, both
flowing the same way). At this point the wall and the catalyst are fast enough
that only the equilibrium constant and the flows set the modelled conversion, so
the match rules out much slower ones (0.1 times the printed permeance would give
91 % <!-- claim: sens_alphaH_x0.1_X -->, 0.03 times the printed rate constant 75 % <!-- claim: sens_kVr_x0.03_X -->) and says nothing about faster ones.
At the highest feed of the paper's Figure 4 and the same purge the model gives 0.80 <!-- claim: fig4_model_top --> where the marker,
read by eye, is at 0.71 <!-- claim: fig4_marker_top -->. With the purge run against the feed, a
comparison Itoh, Shindo and Haraya published in 1990, the same model gives 0.93 <!-- claim: cc_X_8e-6_nz3200 -->
instead of 0.61 <!-- claim: co_X_8e-6_nz3200 --> at 8e-6 mol/s of purge, and less than co-current flow at 0.5e-6 mol/s.

## Validation route

Stated numerical results plus internal identities; twelve markers of Figure 4 and
four values of the 1990 paper are read by eye, no figure is digitised:

1. the stated measured conversion at the stated flows, the one measurement
   printed as a number, modelled as 0.9983 <!-- claim: conversion_model --> (deviation
   0.13 % <!-- claim: conversion_dev_frac -->). **Read the resolving power with
   it:** at this operating point the model sits exactly on its algebraic
   fast-permeation and equilibrium ceiling, so varying α_H over a factor 33 or
   `k·V_r` over a factor 100 moves the number by below 1e-8 <!-- claim: sens_alphaH_x0.3_to_x10_maxabs_dX -->.
   Lower values do show: 0.1 times α_H gives 0.911 <!-- claim: sens_alphaH_x0.1_X -->,
   0.04 times `k·V_r` gives 0.984 <!-- claim: sens_kVr_x0.04_X -->. K_p gets a lower
   limit only: K_p / 10 deviates by -1.27 % <!-- claim: sens_Kp_div10_dev_frac -->, a
   millionfold K_p by 0.30 % <!-- claim: sens_Kp_x1e6_dev_frac -->. On the quantity
   that does vary, `1 − X`, the model deviates by
   -45 % <!-- claim: unconverted_dev_frac -->. The comparison does not prove that the
   reactor reached its co-current fast-permeation asymptote: 0.15 times α_H gives
   0.9970 <!-- claim: sens_alphaH_x0.15_X -->, short of it;
2. the printed permeation constant α_H recomputed from Eq. 1's own inputs
   (-0.03 % <!-- claim: alphaH_recomputed_dev_frac -->), a genuine internal
   identity that propagates to nothing;
3. K_p(473 K) reconstructed from the paper's stated equilibrium conversion,
   cross-checked against an independent van 't Hoff estimate (ratio
   1.58 <!-- claim: Kp_473_vanthoff_ratio -->);
4. the finite-volume solve against a stiff-IVP integration (it shares the function
   `source` with the finite-volume model, so it tests the discretisation and the solver,
   not the rate or permeation law), outlet
   and whole profiles on a grid ladder (first order, mid-map outlet error
   4.4e-5 <!-- claim: fv_vs_ivp_absdiff_midmap_nz800 --> at 800 cells), hydrogen
   conservation below 1e-12 <!-- claim: h_balance_rel_error_countercurrent_nz3200 -->
   in both flow arrangements with outlet values read from the faces, and a
   kinetics-free fast-permeation ceiling that bounds the whole operating map;
5. the counter-current and co-current model at two parameter sets of Itoh, Shindo
   and Haraya, *J. Chem. Eng. Japan* 23(4) 420 (1990), within
   0.01 <!-- claim: itoh1990_max_absdiff --> of their calculated curves read by eye, which
   is about the reading error.

Every number on the page is a registered claim, and a defect-injection table
re-runs each computation with one defect in place and checks that the claim's
own test catches it.

## Two misprints in the paper, and one printed value confirmed

The scan is a 300 dpi bilevel CCITT image, so a 600 dpi render is a 2×
upsample: every marginal glyph was read on the native bitmap.

- **Eq. 5** prints `v_H = u_H - 3(u_C0 - u_C)`. Substituting the paper's own
  hydrogen balance `u_H + v_H = 3(u_C0 - u_C)` into it gives `v_H = -v_H`, i.e.
  the printed equation forces `v_H ≡ 0` and contradicts Eq. 3's permeation term.
  Sign flip. No convention escape: Eq. 8, Figure 3 and Figure 1 all establish
  co-current flow, and the sentence below Eq. 6 makes `v_i` the separation-side
  flow rate, positive in `+L`.
- **K_P = 4.89e35 exp(+3190/T) Pa³** contradicts the paper's own equilibrium
  conversion: it leaves an unconverted fraction of 1e-25 <!-- claim: Kp_printed_unconverted_eq -->.
  With the printed unit it is 27 <!-- claim: Kp_printed_vs_needed_decades -->
  orders too large, read as atm³ 42 <!-- claim: Kp_atm3_reading_decades -->, and
  the exponent's sign is independently wrong for an endothermic reaction. Decision table in the notebook. `K_p(473) = 2.357e11 <!-- claim: Kp_473_reconstructed_Pa3 --> Pa³`
  is reconstructed from the stated equilibrium conversion, every input printed.
  A 1988 paper by the same author and colleagues (Itoh, Shindo, Haraya and Hakuta, *J. Chem. Eng. Japan*
  21(4) 399, 1988, Eq. 8) prints the same prefactor with the argument -26490/T,
  which gives 2.33e11 <!-- claim: Kp_1988_473_Pa3 --> Pa³: the 1987 line is a
  misprint of the argument only.
- **Eq. 3** is printed with the total pressures inside the square roots and without
  P_0; Eq. 1 fixes the normalisation.
- **`v_A0 = 11.8e-5` mol/s is NOT a misprint.** The superscript reads `-5`
  cleanly on the native bitmap. The page confirms it rather than correcting it,
  and the confirmation is kinetics-free: under a `10⁻⁶` reading the
  thermodynamic ceiling, infinite kinetics *and* infinite permeance, is
  X = 0.716 <!-- claim: ceiling_at_1e-6_reading -->, so the measured value would be
  impossible. Figure 4's hand-lettered abscissa exponent *is* illegible on the
  scan; the comparison with its markers takes it as 10⁵, which the text requires.

Native-resolution verification crops are in `queue_cases/H1.4/review/`
(git-ignored: they are page images).

## Honesty notes

The single measured point sits exactly on the model's thermodynamic ceiling.
Check 1 of the notebook quantifies what that costs, and the page's summary lines
are written to match it. At the two higher feeds Figure 4's own markers lie below
the paper's curves at high purge, and the model lies
0.03 <!-- claim: fig4_model_minus_marker_min --> to
0.09 <!-- claim: fig4_model_minus_marker_max --> higher than those markers, read by eye;
at the feed of the stated run the model lies
0.03 <!-- claim: fig4_low_purge_max_absdiff --> below the marker at the first purge rate, on its
ceiling, and agrees with the four others to about the reading error. The page compares twelve of
the figure's fifteen markers. The counter-current comparison in
"What pymrm adds" repeats the one of Itoh, Shindo and Haraya (1990) at the flows of
the 1987 experiment. It is computed on a fine grid (n_z = 3200, ladder shown to
6400) with its hydrogen closure reported; its observed order is still rising toward
1 on that ladder, and no measurement in the 1987 paper tests it.

A non-blocking follow-up is recorded in `queue_cases/H1.4.yaml`: a trial
digitisation of Figure 4's *calculated* curves, which would add a check that
does discriminate K_p, is staged unreviewed in `queue_cases/H1.4/review/` and
is deliberately not used anywhere on this page.

## Rebuilding the page

```bash
# from the repository root
jupytext --sync pages/H1.4-itoh-membrane-dehydrogenation/index.py   # after editing index.py
python scripts/run_kernels.py pages/H1.4-itoh-membrane-dehydrogenation
GALLERY_OFFLINE=1 python -m pytest -q pages/H1.4-itoh-membrane-dehydrogenation/test_model.py
```

## Corrections

- 2026-12-26: stated "At low purge, where kinetics and permeation resistance shape the
  curves". At low purge the modelled conversion lies on its fast-permeation ceiling
  or within 0.03 <!-- claim: fig4_low_purge_gap_to_ceiling --> of it, so the
  markers of Figure 4 at the two lower feeds test mainly K_p. At the highest feed half the
  permeance costs as much conversion as half the K_p.
- 2026-12-26: stated "Figure 4 at low purge speaks against the second". At low purge
  it speaks against each of the three single changes that remove the deviation of `1 - X`
  (a smaller reconstructed K_p, a smaller α_H, a smaller `k·V_r`). For K_p the five markers
  at higher purge point the other way. The figure does not decide between the reconstructed
  K_p and the van 't Hoff value, which gives
  0.04 <!-- claim: fig4_vanthoff_shortfall_min --> to
  0.08 <!-- claim: fig4_vanthoff_shortfall_max --> less than the three low-purge markers and
  0.01 <!-- claim: fig4_vanthoff_excess_min --> to
  0.04 <!-- claim: fig4_vanthoff_excess_max --> more than the five others.
- 2026-12-26: stated "the stated value is where the model does best". At the feed of the
  stated run the model agrees with the figure's markers to about the reading error from
  the second purge rate of that feed upwards, and the page compares twelve of
  the figure's fifteen markers.
- 2026-12-26: stated "27 orders out whichever way the conversion is applied". With the
  printed unit the printed K_P is 27 <!-- claim: Kp_printed_vs_needed_decades -->
  orders too large; read as atm³ it is 42 <!-- claim: Kp_atm3_reading_decades -->.
- 2026-12-26: stated "is wrong in sign and by 27 orders of magnitude". The printed
  argument has the wrong sign and makes K_p 27 <!-- claim: Kp_printed_vs_needed_decades -->
  orders of magnitude too large.
- 2026-12-26: stated "far from equilibrium" of the co-current mid-map outlet. That outlet
  lies just below its fast-permeation ceiling, and the page prints the gap.
- 2026-12-26: stated "an independent stiff initial-value integration (Radau) of the same
  equations". It calls the same function `source` as the finite-volume model, so it tests
  the discretisation and the solver, not the rate law or the permeation law.
- 2026-12-26: stated "which by itself adds only robustness". Recasting the paper's
  initial-value problem as a finite-volume system adds nothing to the co-current result.
- 2026-12-26: stated "only the source changes" for more species. The inlet values,
  `outlets` and `face_profiles` also change; `outlets` would otherwise return another
  species as the shell hydrogen without an error.
- 2026-12-26: stated "branch-based guards leave kinks that stall damped Newton". A cut-off
  on the hydrogen partial pressure also converged at the stated run; what fails is the
  printed form at the inlet, which is infinite over infinite.
- 2026-12-26: recommended monotone damping with bounds for near-complete conversion
  without its limit. It carries a solve to conversions very close to 1, not past
  the point where the cyclohexane runs out inside the reactor: there `solve` raises, in
  either flow arrangement.
- 2026-12-22: stated "The comparison establishes that the reactor reached its
  co-current fast-permeation asymptote" and "it is not evidence about the kinetics or
  the permeance". The comparison sets lower limits on both: 0.1 times the printed
  α_H gives 0.911 <!-- claim: sens_alphaH_x0.1_X --> and 0.03 times `k·V_r` gives
  0.75 <!-- claim: sens_kVr_x0.03_X -->. It does not show that the asymptote was
  reached, because 0.15 times α_H gives 0.9970 <!-- claim: sens_alphaH_x0.15_X -->.
- 2026-12-22: stated "That comparison bounds K_p to within about an order of
  magnitude". It gives a lower limit only: a millionfold K_p deviates by
  0.30 % <!-- claim: sens_Kp_x1e6_dev_frac -->. If the reactor is on its ceiling, the
  three printed digits ask for 0.47 <!-- claim: Kp_ratio_for_ceiling_band_lo --> to
  0.66 <!-- claim: Kp_ratio_for_ceiling_band_hi --> times the reconstruction.
- 2026-12-22: stated that the deviation of `1 − X` is "consistent with $K_p$ being
  somewhat under-reconstructed". The sign is the other way: the model leaves too
  little cyclohexane, so K_p would have to be lower,
  0.55 <!-- claim: Kp_ratio_for_ceiling_band_mid --> times the reconstruction.
- 2026-12-22: stated that "the printed K_P expression it replaces remains
  unexplained". Itoh et al. (1988), Eq. 8, print it with the argument -26490/T.
- 2026-12-22: called the counter-current comparison "The genuine addition". Itoh,
  Shindo and Haraya (1990) published it for this reaction and rate law.
- 2026-10-30: stated that the counter-current hydrogen closure is a genuine
  O(h) discretisation error and the one conservation
  check that is not automatic. With the outlet values read from the faces the
  operators transported, the closure holds below 1e-12 <!-- claim: h_balance_rel_error_countercurrent_nz3200 -->
  in both arrangements; the O(h) came from reading the last cells next to a
  zero-gradient outlet (pitfall P8), which a break row reproduces.
- 2026-10-30: stated that the counter-current solve stalls above 8e-6 mol/s of
  purge, most likely at the shell inlet where `sqrt(v_H)` has an infinite
  derivative. On 400 cells it converges up to about
  9.4e-6 <!-- claim: cc_continuation_last_vA0 --> mol/s (at 9.0e-6 mol/s the
  outlet unconverted fraction is 9.8e-3 <!-- claim: cc_unconverted_9e-6_nz400 -->,
  n_z = 400). The stop is a solver limit, not a reactor limit: past it the
  solve does not converge, and where its last iterate stops depends on the
  iteration cap, so the page reports no result from that region. With the
  square root replaced by a smooth `y/sqrt(y + 1e-8)` continuation stops at the same purge
  (9.4e-6 <!-- claim: cc_continuation_last_vA0_smoothed_sqrt --> mol/s), so the
  square root is not the cause.
- 2026-10-30: stated that the counter-current solution converges first order
  in h on a converged grid; the observed order on the ladder to 6400 cells is
  still rising toward 1 (0.87 <!-- claim: cc_observed_order --> from the three
  finest grids), so the grid is fine rather than converged, which the
  two-decimal quotes absorb.
