# J6.1: Brucato and Rizzuti (1997): zero reflectance against the radiative transfer equation in a TiO2 slab

Brucato and Rizzuti (1997) model the light in a slurry of TiO2 as if every photon that meets a particle is absorbed (the zero-reflectance model) and test it by light transmission. Cassano and Alfano (2000) print the radiative transfer equation, with scattering, and draw the absorption and scattering coefficients of three TiO2 powders. The page solves that equation in a slab with one pymrm transport operator per direction and shows what a transmission line fixes: the extinction, not the absorbed fraction.

- **Structures:** `S3` (steady boundary-value problem in depth), `S5` (first-order upwind transport per direction)
- **Reference:** A. Brucato and L. Rizzuti, Ind. Eng. Chem. Res. 36(11), 4740-4747 (1997), doi `10.1021/ie960259j`. Second source: A. E. Cassano and O. M. Alfano, Catal. Today 58, 167-197 (2000), doi `10.1016/S0920-5861(00)00251-0`. Cabrera et al. (1996), the source of the coefficients, is cited by the review and was not consulted. The integral equation, the plateau and the diffusion approximation are the page's own derivations, checked on the page.
- **Data:** bead sizes and slopes printed (tier 2); the optical coefficients, the transmission points, two drawn lines and two plateau values DIGITISED (tier 4), and the headline rests on them; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A straight transmission line fixes the extinction coefficient; it does not fix the absorbed fraction. With the coefficients that Cassano and Alfano draw for P25 (DIGITISED) and isotropic scattering, a thick slab without reflecting walls absorbs a fraction 0.372 <!-- claim: p25_m9_diff --> to 0.462 <!-- claim: p25_m8_diff --> of diffuse light and 0.432 <!-- claim: p25_m9_col --> to 0.525 <!-- claim: p25_m8_col --> of a beam at markers 8 and 9 of their Fig. 9, the two around the lamp peak. The zero-reflectance model says all of it. A higher loading brings the slab closer to that plateau and does not raise it. For isotropic scattering the highest plateau of 30 powder-marker pairs is 0.716 <!-- claim: c10_col -->.**

- **Scope.** The ranges are for the two phase functions tested: isotropic, and Eq. 14 of Cassano and Alfano, which gives 0.322 <!-- claim: hl_eq14_min --> to 0.452 <!-- claim: hl_eq14_max --> over the same four cases. A forward-peaked phase function (CHOSEN, mean cosine `0.5`, nobody's data) gives 0.479 <!-- claim: hl_hg_min --> to 0.661 <!-- claim: hl_hg_max -->. One wavelength at a time, no reflecting walls.
- **For the origin.** The zero-reflectance model is the exact limit for particles that absorb all the light that meets them. The authors write that their setup measures the total extinction coefficient (p. 4744) and call their TiO2 test qualitative.
- **Glass beads.** No single factor joins the five sieve sizes and the sizes from the light: the exponent through the class means is 0.642 <!-- claim: c3_centre --> where the model needs `1`. The mixture test supports the harmonic mean against the mass mean, and cannot tell sieve sizes from optical sizes.
- **Critical loading.** At the `4.6` extinction lengths of Eq. 7 a beam still loses a fraction 0.120 <!-- claim: c11_m8 --> (marker 8) and 0.164 <!-- claim: c11_m9 --> (marker 9) at the rear.
- **P25 against Aldrich.** At markers 8 to 10 P25 has the lower absorption coefficient in Fig. 9, so scattering is part of the cause of its lower plateau and not all of it.
- **Two P25 suspensions.** The extinction coefficient of Cassano and Alfano at 366 nm is 7.44 <!-- claim: c19_A --> to 8.08 <!-- claim: c19_C --> times that of the printed slope of Brucato and Rizzuti, depending on how the wavelength axis is read. The page names no cause.
- **Misprints and conflicts.**
  - Brucato and Rizzuti: Eq. 5 (p. 4742) has β for γ in one numerator; Eq. 17 (p. 4744) has one minus sign too many; the line drawn through the P25 points of Fig. 3 (p. 4745) has a slope of minus 32.7 <!-- claim: line_p25 --> ± `0.3` m³/kg by the page's own reading, the text prints `-35`; the largest beads are 210-250 µm on p. 4745 and 212-250 µm on p. 4746.
  - Cassano and Alfano: the "radius of 5.2 cm" (p. 183) is a diameter by the printed volume; Eq. 44 (p. 186) lacks the factor 2π of Eq. 3 (not used here); the 14 markers of Fig. 9 (p. 179) do not fall on the 290 to 410 nm of the text (p. 176).
- **Limits.** The coefficients carry a reading error; the wavelengths of the markers, the lamp spectrum, the glass optics and the angle of the detector are not printed. Figs. 22 to 27 of Cassano and Alfano are not reproduced.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the zero-reflectance formulas, the finite-volume and eigenmode solutions, the diffusion slab, photon tracking, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (five digitised sets and the check values, each with a provenance sidecar).
