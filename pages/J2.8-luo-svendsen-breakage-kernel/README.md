# J2.8: Luo and Svendsen (1996): a breakage kernel with its daughter distribution built in

Luo and Svendsen (1996) derive the rate at which a drop or bubble breaks into any pair of daughters from isotropic turbulence: eddies up to the particle size hit it and break it when their energy exceeds the added surface energy. The daughter size distribution follows from the rate. The page rebuilds the kernel from the printed equations, writes its eddy integral in incomplete gamma functions, scores the steps the paper does not print on its seven digitised figures, and solves a breakage-only population balance (the page's own case).

- **Structures:** `S11` (population balance in the particle volume)
- **Reference:** H. Luo and H. F. Svendsen, AIChE J. 42(5), 1225-1233 (1996), doi `10.1002/aic.690420505` (journal page = PDF page + 1224). Hesketh et al. (1991), Laso et al. (1987), Kuboi et al. (1972) and Tennekes and Lumley (1972) are cited by the paper, not consulted. The gamma form, the asymptotes, the large-bubble limit and the balance are the page's own derivations, verified on the page.
- **Data:** Figs. 1 to 7, DIGITISED (tier 4): model curves of the paper, plus the measured bars of Hesketh et al. in Fig. 4, read second hand; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**With no fitted constant and standard water properties (`25 °C`, CHOSEN, not printed in the paper), Eq. 29 redraws the daughter distributions of Figs. 1, 2 and 4, so the distribution is an output of the model. The drawn rates do not follow from Eq. 28 as printed: over the points of Fig. 5 from `4 mm` up, the figure is 1.991 <!-- claim: c6_ratio_mean --> times Eq. 28, which is the integral over the whole interval of the breakage fraction without the printed factor 1/2. The steep fall of the rate for small drops in Fig. 7 is not in Eq. 28: at `0.10 mm` twice Eq. 28 without an eddy limit is 2573 <!-- claim: c13_ratio_100um --> times the drawn curve, and the local exponent is 1.857 <!-- claim: c12_exponent_100um -->, close to the 11/6 of the small-drop law. For larger bubbles the distribution gets flatter from 3 to 6 mm, as the paper shows, but its limit is a fixed U shape with 0.24761 <!-- claim: c16_first --> of the breakages in the first interval (flat is `0.1`). The lower eddy size that the paper leaves open changes the rate little at the paper's six air-water conditions (largest relative change 0.01829 <!-- claim: c7_rate_change -->), but the number of bubbles in the breakage-only balance by -0.12754 <!-- claim: c21_number_change_tau1 --> at a residence time of `1 s` and -0.45155 <!-- claim: c21_number_change_tau10 --> at `10 s`.**

- **Misprints and conflicts in the paper.**
  - Figs. 5 to 7 (p. 1232): the captions define the ordinate as the rate of Eq. 28, and the curves are twice that (Fig. 5 with the exact integral, Figs. 6 and 7 with the quadrature reading below).
  - Text on Fig. 2 (p. 1230): the last interval at 6 mm and `1 m2/s3` is printed as "0.07"; Eq. 29 gives 0.058094 <!-- claim: c5_last_d6e1 --> and the paper's own bar reads `0.059`.
  - Text on Fig. 6 (p. 1232): the low oil-water rates are attributed to the density and viscosity of the fluid particles, which Eqs. 27 and 28 do not contain. At equal size and dissipation rate Eq. 28 gives the oil drops the higher rate, 1.7561 <!-- claim: c19_ratio_380um --> times at `0.38 mm`.
  - Captions: Fig. 3 (p. 1231) says "Effect of bubble size" but shows one drop size and five dissipation rates; Fig. 6 (p. 1232) prints the volume fraction in the ordinate as "ϵ y_d"; the Fig. 4 caption cites Hesketh et al. (1991a), its legend (1991b).
  - The printed `0.923` for c4 is not a misprint: it follows from the rounded inputs (0.92338 <!-- claim: c1_c4_rounded_inputs -->), while the exact constant is 0.92381 <!-- claim: c1_c4 -->.
- **What the paper does not print, scored as readings.**
  - Lower eddy limit: with `11.4` dissipation lengths Eq. 28 is zero at 12 <!-- claim: c11_count --> of the 15 digitised nodes of Fig. 7 (the count rests on the CHOSEN viscosity and the page's formula for the dissipation length).
  - Quadrature over the breakage fraction: a 10-point Gauss rule per interval of `0.05`, with the factor 2 and no eddy limit, coincides with the drawn curve of Fig. 7 to 0.030 <!-- claim: c14_fig7_maxdev --> decades. The number of points is fitted; one 46-point rule is nearly as good (rms 0.020215 <!-- claim: c14_alt_fig7_rms --> decades). The figures fix the position of the first node, not the rule.
- **Limits.** The verdicts on Figs. 1, 2 and 5 depend on the surface tension of water, and those on the eddy limit on its viscosity; the page prints the values at which they change. The bars of Hesketh et al. are second hand and their bubble sizes are not printed, so Fig. 4 ranks three laws and does not test the rate. The balance has breakage only.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the kernel, the quadrature rules, the fixed pivot solved by `pymrm.newton`, the adjoint route, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the seven digitised figures and the check values, each with a provenance sidecar).
