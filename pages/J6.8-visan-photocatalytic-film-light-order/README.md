# J6.8: Visan et al. (2019): how diffusion changes the order in light intensity of a photocatalytic film

A porous photocatalytic layer on the wall of a laminar liquid channel: light decays in the layer, the reactant diffuses to it and reacts. The page repairs the effectiveness factor for light and diffusion that the review by Visan et al. (2019) prints, and computes the apparent order of the rate in light intensity when the intrinsic order is 1.

- **Structures:** `S3` (steady layer), `S6` (laminar channel), `S7` (two domains, one operator)
- **Reference:** A. Visan, J. R. van Ommen, M. T. Kreutzer and R. G. H. Lammertink, Ind. Eng. Chem. Res. 58(14), 5349-5357 (2019), doi `10.1021/acs.iecr.9b00381` (journal page = PDF page + 5347 in the repository copy). Visan et al. (2014) and Nielsen et al. (2012) are cited by the review, not consulted.
- **Data:** none, measured or digitised: the review prints equations and no kinetic data. Two tables of independent check values, each with a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**When the rate on a photocatalytic film grows with the square root of the light intensity, this is usually put down to recombination of the charge carriers. Visan et al. (2019) point out that slow diffusion of the reactant lowers the order in light too. Their equations, solved here for a reactant consumed in first order in a laminar liquid channel, show the difference: diffusion does not stop at the square root. The order falls from about 3/4 to below 1/3 within one decade of light and goes on towards zero, faster still when the reactant saturates the catalyst. Over that one decade the curve lies within 9 % <!-- claim: c15_one_max_value --> of a power law, so scattered data need a wider range of light to show the difference.**

- **Conditions.** Intrinsic order 1; channel height `100 µm`, light decay length `1 µm`, layer of `0.3` to `10` decay lengths lit from either side, effective over liquid diffusivity `0.045` to `0.55`, scaled channel length `0.01` to `1`; the decade is centred on order 1/2. These are the page's choices: the review prints the porosity and the decay length, not the tortuosity, the channel or the lit side.
- **The numbers over 120 cases.** Half a decade under the light of order 1/2 the order is 0.7398 <!-- claim: c10_low_min_value --> to 0.7688 <!-- claim: c10_low_max -->, half a decade past it 0.2307 <!-- claim: c10_high_min --> to 0.3127 <!-- claim: c10_high_max_value -->. The best power law misses the curve by 0.0683 <!-- claim: c15_one_min --> to 0.0854 <!-- claim: c15_one_max_value --> (relative) over one decade and by 0.2543 <!-- claim: c15_two_min_value --> to 0.3296 <!-- claim: c15_two_max --> over two.
- **Saturation.** With an adsorption constant times feed of `10` the order falls over the decade from 0.941 <!-- claim: ch_low_2 --> to 0.237 <!-- claim: ch_high_2 --> in the channel, against 0.741 <!-- claim: ch_low_0 --> to 0.297 <!-- claim: ch_high_0 --> for first order. An order near 1 then proves little.
- **Recombination alone** also gives orders between 1/2 and 1 when part of the losses is first order in holes: 0.669 <!-- claim: c14b_value --> when half of them is, at a quantum efficiency of `1 %`. Such an order is no proof of diffusion.
- **Lit through the support** a thick layer can show an order that rises again for a while beyond the decade, in 14 <!-- claim: far_rises_support --> of `60` cases; it does not come back to 1/2 in the case with the largest return.
- **Misprints in the review.** Two terms of Eq. 17 (p. 5355) do not follow from the balance that the paper states (Eq. 6): the prefactor is printed with the thickness where the Thiele modulus follows, and the argument of the second K1 lacks the thickness. With both repaired the formula equals the solved layer at 12 points; with one repair or none it is off by a factor of 10 <!-- claim: c3_argument_only --> or more at some point. Eq. 13 (p. 5354) needs a minus sign on the consumption rate to give the solution printed below it. The paper from which the review takes Eq. 17 was not consulted.
- **Limits.** No measurements, so nothing here says what caused a published order. Not for gases, slurries, back-scattered light or light that is uneven over the film.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the pymrm layer and channel, the Bessel and Galerkin route, the method of lines, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (the two check tables, each with a provenance sidecar).
