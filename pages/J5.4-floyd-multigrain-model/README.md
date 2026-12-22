# J5.4: Floyd, Choi, Taylor and Ray (1986): the multigrain model and what growth does to its diffusion resistances

Floyd and co-workers (1986) analyse diffusion of monomer and heat in a growing polyolefin particle on two scales: the pores of the whole particle and the polymer shell round each catalyst fragment. The page tests the paper's criteria and regime maps against its own equations and Table I, computes the temperature rise at its typical points, and follows a particle whose shells grow at their own rates.

- **Structures:** `S8` (two nested diffusion levels), `S12` (the particle grows), `S3` (non-isothermal particle)
- **Reference:** S. Floyd, K. Y. Choi, T. W. Taylor and W. H. Ray, J. Appl. Polym. Sci. 32, 2935-2960 (1986), doi `10.1002/app.1986.070320108` (journal page = PDF page + 2934). The paper prints no growth equation: the shell balance, its slope at the start, the critical moduli and the storage, film and monomer-flow terms are the page's own.
- **Data:** Figs. 4 to 12, DIGITISED (tier 4): model curves of the paper, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**What growth does to the macro resistance depends on how the particle grows. With one growth factor for the whole particle (Eq. 31) the rate rises from the start. If each shell grows at its own rate, a `60 µm` high-activity particle in propylene slurry at `D_l = 1e-6 cm2/s`, in the lower part of the Table I range, loses roughly a quarter to a third of its starting rate within seconds and has it back after roughly one to three minutes, depending on which transport terms are kept. With monomer storage and an external film (`Bi 80`) there is no loss above `D_l` = 4.85 <!-- claim: lim_Dl --> times `1e-6 cm2/s`, below `k_p C*` = 1.59 <!-- claim: lim_kC --> 1/s, or when the diffusivity of a shell rises with its growth to the power 0.449 <!-- claim: lim_q_storage_film --> or faster; a film ten times thicker cuts it to a few per cent. Once the rate has returned, the paper's statement that the resistance is reduced as the particle grows holds.**

| terms kept (`60 µm`, high activity, `1e-6 cm2/s`) | smallest rate over starting rate | back after, s |
|---|---|---|
| quasi-steady | 0.631 <!-- claim: c17_min --> | 207 <!-- claim: c17_back --> |
| storage and film | 0.701 <!-- claim: c22_min --> | 130 <!-- claim: c22_back --> |
| storage, film and the flow that replaces consumed monomer (ESTIMATE) | 0.744 <!-- claim: c25_min --> | 80.5 <!-- claim: c25_back --> |
| storage and film, C* counted per litre of crystallite | 0.801 <!-- claim: bsf_min --> | 60.2 <!-- claim: bsf_back --> |

- **The maps.** They follow from the closed forms with one catalyst density, which the paper does not print: the 20 lines of Figs. 6 and 9 to 12 give 1.852 <!-- claim: c4_min --> to 2.074 <!-- claim: c4_max --> g/cm3.
- **The temperature criteria are too generous, the conclusion stands.** At `delta = 1` the rise is 4.448 <!-- claim: c8_rise_PP --> K (propylene) and 4.711 <!-- claim: c8_rise_PE --> K (ethylene), where the text says less than `2 K`; that rise belongs to `delta` = 0.4836 <!-- claim: c8_delta_2K_PP -->. At `alpha_l = 1` and `beta = 0.2` the rise is 19.2 <!-- claim: c9_rise_alpha1 --> K. At the paper's typical gas points a rise above the page's `2.5 K` line does need high activity and at least `60 µm`.
- **The start of growth.** The quasi-steady rate without a film falls at first above a modulus of 2.7092 <!-- claim: c16_alpha -->; with storage and film (`Bi 80`) the limit is 3.782 <!-- claim: lim_alpha_storage_film -->.
- **Misprints and conflicts in the paper.**
  - Fig. 5 (p. 2947): the caption gives `r_c = 0.05 µm`; the line for an effectiveness factor of `0.95` lies at 0.986 <!-- claim: c5_over_001 --> times the `0.01 µm` line of Fig. 6 and at 0.0384 <!-- claim: c5_over_005 --> times the `0.05 µm` line.
  - Fig. 8 (p. 2953): the abscissa is labelled `alpha_l/3`; the curves are the effectiveness factor against `alpha_l^2 eta_l` (rms 0.0126 <!-- claim: c6_rms_W_b0 --> decades at `beta = 0`, against 0.554 <!-- claim: c6_rms_A_b0 --> as labelled).
  - Text (p. 2951): `theta(0)` "is less than 0.1 for δ < 1"; Eq. 32 gives 0.1903 <!-- claim: c7_theta0 --> at `delta = 1`.
  - Text (p. 2953): "at most β ≅ 0.2" and "β < 0.02 for D_l < 10⁻⁴" do not hold for propylene gas, where Table I gives 0.2781 <!-- claim: c2_beta_hi --> and 0.02781 <!-- claim: c2_beta_lo -->.
  - Eq. 28 (p. 2948) prints `r_s` for `r_c`; Eq. 34 (p. 2951) prints `t_S` for `T_S`; p. 2946 cites Eq. 20 for Eq. 19, and p. 2953 cites Eq. 25 for Eq. 13.
- **Limits.** The growth results rest on choices the paper does not print: porosity `0.4`, a stagnant film (`Sh = 2`), C* inside its printed range and per litre of original particle, constant activity and pore diffusivity, an isothermal particle. The monomer flow is an estimate from one derivation. The loss lasts seconds to minutes; it says nothing about rate decay over hours. No measurement is used.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, the particle by finite volumes and by shooting, the two resolved levels, the growing particle, the literal shells, and the studies whose arguments carry the defects of the break table), `test_model.py`, `data/` (nine digitised figures and the check values, each with a provenance sidecar).
