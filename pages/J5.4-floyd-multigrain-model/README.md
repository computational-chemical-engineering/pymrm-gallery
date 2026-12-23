# J5.4: Floyd, Choi, Taylor and Ray (1986): the multigrain model and what growth does to its diffusion resistances

Floyd and co-workers (1986) analyse diffusion of monomer and heat in a growing polyolefin particle on two scales: the pores of the whole particle and the polymer shell round each catalyst fragment. The page tests the paper's criteria and regime maps against its own equations and Table I, computes the temperature rise at its typical points, and follows a particle whose shells grow at their own rates.

- **Structures:** `S8` (two nested diffusion levels), `S12` (the particle grows), `S3` (non-isothermal particle)
- **Reference:** S. Floyd, K. Y. Choi, T. W. Taylor and W. H. Ray, J. Appl. Polym. Sci. 32, 2935-2960 (1986), doi `10.1002/app.1986.070320108` (journal page = PDF page + 2934). That shells grow at their own rates is the multigrain model itself, which the paper credits to Yermakov et al. (1970, not read for this page). The paper prints no growth equation: the shell balance, its slope at the start, the critical moduli, the monomer-flow term and the growing-particle form of the storage (Eq. 1) and film (Eq. 3a) terms were derived for this page.
- **Data:** Figs. 4 to 12, DIGITISED (tier 4): model curves of the paper, not measurements; independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

Polyethylene and polypropylene are made on porous catalyst grains that swell with the polymer formed inside them, and the monomer has to diffuse in through the pores. Floyd and co-workers (1986) conclude that this resistance falls as the particle grows (p. 2958). **In this page's growth model, where every layer of the grain swells at its own local rate, a strongly diffusion-limited grain first does the opposite: the outer layers swell fastest and lengthen the way in, so the rate falls for some seconds, until the diameter has about doubled; from then on growth raises the rate, as the paper says.** In the example, a 60 µm grain in propylene slurry with the slowest pore diffusion of the paper's Table I, the rate falls by 30 % <!-- claim: c22_loss --> in 7 <!-- claim: c22_t_min --> s and is back after about 2 <!-- claim: c22_back_min --> minutes; a grain that starts three times as fast loses 69 % <!-- claim: o40_loss --> in 11 <!-- claim: o40_t_min --> s and is back after 50 <!-- claim: o40_back_min --> minutes. That layers grow at their own rates is the idea of the multigrain model, which the paper credits to Yermakov and co-workers (1970); the growth equations were derived for this page, and no measurement is used.

Both examples keep the monomer stored in the pores and a stagnant external film. By Eq. 42, without the film, they show about 1000 <!-- claim: c17_obs --> and `4000` g/(g cat h) at the start; with it they start at 890 <!-- claim: c22_obs --> and 2675 <!-- claim: o40_obs -->. The rate is lowest at 1.77 <!-- claim: c22_d_min --> and 2.21 <!-- claim: o40_d_min --> times the original diameter. The loss has conditions: for the first grain it is gone above `D_l` = 4.85 <!-- claim: lim_Dl --> times `1e-6 cm2/s` (Table I runs to `1e-5`), when the diffusivity of a shell rises with its growth to the power 0.449 <!-- claim: lim_q_storage_film --> or faster, or below `k_p C*` = 1.59 <!-- claim: lim_kC --> 1/s. Counting C* per litre of crystallite makes it smaller, and a product more porous than the catalyst can remove it. With one growth factor for the whole particle (Eq. 31) and no micro resistance the rate rises from the start.

| terms kept (`60 µm`, kinetic `4000 g/(g cat h)` unless stated, `1e-6 cm2/s`; observed: by Eq. 42, without the film) | smallest rate over starting rate | back after, s |
|---|---|---|
| quasi-steady | 0.631 <!-- claim: c17_min --> | 207 <!-- claim: c17_back --> |
| storage and film | 0.701 <!-- claim: c22_min --> | 130 <!-- claim: c22_back --> |
| storage, film and the flow that replaces consumed monomer (ESTIMATE) | 0.744 <!-- claim: c25_min --> | 80.5 <!-- claim: c25_back --> |
| storage and film, C* counted per litre of crystallite | 0.801 <!-- claim: bsf_min --> | 60.2 <!-- claim: bsf_back --> |
| storage and film, observed `400` | 0.964 <!-- claim: o4_min --> | 10.7 <!-- claim: o4_back --> |
| storage, film and monomer flow, observed `400` (ESTIMATE) | 0.990 <!-- claim: o4f_min --> | 4.38 <!-- claim: o4f_back --> |
| storage and film, observed `4000` | 0.308 <!-- claim: o40_min --> | 2993 <!-- claim: o40_back --> |
| storage, film and monomer flow, observed `4000` (ESTIMATE) | 0.331 <!-- claim: o40f_min --> | 2137 <!-- claim: o40f_back --> |
| quasi-steady, observed `4000` | 0.208 <!-- claim: o40q_min --> | 8739 <!-- claim: o40q_back --> |

- **The maps.** They follow from the closed forms with one catalyst density, which the paper does not print (and `gamma = 20` in Fig. 7): the 20 lines of Figs. 6 and 9 to 12 give 1.852 <!-- claim: c4_min --> to 2.074 <!-- claim: c4_max --> g/cm3.
- **The temperature criteria are too generous, the conclusion stands.** At `delta = 1` the rise is 4.448 <!-- claim: c8_rise_PP --> K (propylene) and 4.711 <!-- claim: c8_rise_PE --> K (ethylene), where the text says less than `2 K`; that rise belongs to `delta` = 0.4836 <!-- claim: c8_delta_2K_PP --> (propylene). At `alpha_l = 1` and `beta = 0.2` the rise is 19.2 <!-- claim: c9_rise_alpha1 --> K. At the paper's typical gas points a rise above the page's `2.5 K` line does need an observed `4000 g/(g cat h)` and at least `60 µm`.
- **The start of growth.** The quasi-steady rate without a film falls at first above a modulus of 2.7092 <!-- claim: c16_alpha -->; with storage and film (`Bi 80`) the rate first rises a little, and the limit for falling below its start is 3.782 <!-- claim: lim_alpha_storage_film -->.
- **Both levels together, ethylene, `60 µm`, crystallites of `0.1 µm`, lowest diffusivities of Table I.** In gas an observed `4000 g/(g cat h)` needs `k_p C*` = 1582 <!-- claim: c13_both_gas_kC --> 1/s, with a micro effectiveness factor of 0.159 <!-- claim: c13_both_gas_eta_s --> and a macro one of 0.628 <!-- claim: c13_gas_eta_l -->. In slurry no rate constant gives `4000` in the original particle: the crystallites, in a thick polymer shell, cap the rate at 1715 <!-- claim: c13_slurry_cap --> g/(g cat h).
- **Misprints and conflicts in the paper.**
  - Fig. 5 (p. 2947): the caption gives `r_c = 0.05 µm`; the line for an effectiveness factor of `0.95` lies at 0.986 <!-- claim: c5_over_001 --> times the `0.01 µm` line of Fig. 6 and at 0.0384 <!-- claim: c5_over_005 --> times the `0.05 µm` line.
  - Fig. 8 (p. 2953): the abscissa is labelled `alpha_l/3`; the curves are the effectiveness factor against `alpha_l^2 eta_l` (rms 0.0126 <!-- claim: c6_rms_W_b0 --> decades at `beta = 0`, against 0.554 <!-- claim: c6_rms_A_b0 --> as labelled).
  - Text (p. 2951): `theta(0)` "is less than 0.1 for δ < 1"; Eq. 32 gives 0.1903 <!-- claim: c7_theta0 --> at `delta = 1`.
  - Text (p. 2953): "at most β ≅ 0.2" and "β < 0.02 for D_l < 10⁻⁴" do not hold for propylene gas, where Table I gives 0.2781 <!-- claim: c2_beta_hi --> and 0.02781 <!-- claim: c2_beta_lo -->.
  - Eq. 28 (p. 2948) prints `r_s` for `r_c`; Eq. 34 (p. 2951) prints `t_S` for `T_S`; p. 2946 cites Eq. 20 for Eq. 19, and p. 2953 cites Eq. 25 for Eq. 13.
- **Limits.** The porosity is `0.4` in catalyst and product (the paper prints "0.4 or less", p. 2940, and "constant porosity" in Fig. 1). Not in the paper: a stagnant film (`Sh = 2`), the value and the volume basis of C* inside its printed range, constant activity and pore diffusivity. The growing particle is isothermal. The monomer flow is an estimate from one derivation. The test particles have no micro resistance, sites spread evenly, no deactivation and a product as porous as the catalyst; a more porous product can remove the loss. In the runs of the table the rate falls for seconds only and then rises; it is back after seconds to minutes for the test particle, and for the one that shows `4000 g/(g cat h)` without the film after 50 <!-- claim: o40_back_min --> minutes with storage and film, `2.4` hours without. This says nothing about the decay of real catalysts over hours. No measurement is used.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (closed forms, the particle by finite volumes and by shooting, the two resolved levels, the growing particle, the literal shells, and the studies whose arguments carry the defects of the break table), `test_model.py`, `data/` (nine digitised figures and the check values, each with a provenance sidecar).

## Corrections

- 2026-12-23: stated that "Once the rate has returned, the paper's statement holds". It holds from the minimum of the rate on: the rate falls only for seconds, until the diameter has about doubled, and rises from there without interruption.
- 2026-12-23: gave a range that covers "the transport terms kept" for the particle that shows 4000 g/(g cat h): a loss of about two thirds, back after 35 to 50 minutes. The run without storage and film was missing; it loses `79 %` and is back after `2.4` hours.
- 2026-12-23: gave `k_p C*` = 534 and 1838 1/s and micro effectiveness factors of `0.472` and `0.868` for an observed 4000 g/(g cat h) in ethylene gas and slurry, and a turn of the gas verdict at 79 µm. The micro factor had been taken at the bulk concentration. With both levels solved together gas needs 1582 <!-- claim: c13_both_gas_kC --> 1/s and has 0.159 <!-- claim: c13_both_gas_eta_s -->, slurry cannot show 4000 in the original particle (cap 1715 <!-- claim: c13_slurry_cap --> g/(g cat h)), and there is no such turn.
- 2026-12-23: Reuse said that a gas-phase particle "has no liquid to replace: leave `phi_m` at zero". Consumed gas is replaced too: `phi_m` is 1 for a one-component gas, which moves by convection (p. 2950), and the mole fraction of monomer when an inert stays in the pores.
- 2026-12-23: listed the porosity among the "choices the paper does not print". The paper prints "0.4 or less" (p. 2940) and "constant porosity" (Fig. 1).
- 2026-12-23: listed "any Sherwood number" as not printed. The paper defines it (p. 2959); only a value is missing.
