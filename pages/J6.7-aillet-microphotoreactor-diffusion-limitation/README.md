# J6.7: Aillet et al. (2015): diffusion limitation in a microphotoreactor, light gradient and velocity profile together

Aillet, Loubiere, Prat and Dechy-Cabaret (2015) model a photoreaction in a thin channel in two dimensions: light that fades with depth, laminar flow, and diffusion over the depth. They compute how much conversion is lost when diffusion is slow. The page solves the same model, compares it with their Table 5 and Figs. 5 to 8, and then makes the light or the velocity even over the depth, one at a time, to see what each costs.

- **Structures:** `S6` (parabolic march along the channel), `S5` (light as transport over the depth)
- **Reference:** T. Aillet, K. Loubiere, L. Prat and O. Dechy-Cabaret, AIChE J. 61(4), 1284-1299 (2015), doi `10.1002/aic.14718`. The Supporting Information (boundary conditions, limit cases) was not read. One sentence is quoted from a review by the same group (Loubiere et al., 2016, p. 128).
- **Data:** Table 5 (printed); Figs. 5 to 8, DIGITISED (tier 4): model curves of the paper, not measurements; two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**In a thin channel lit through both walls a photoreaction loses conversion when diffusion cannot even out the concentration over the depth. For the example of Aillet et al. (2015), a strongly absorbing liquid whose product absorbs as strongly as the reactant, ten times the light flux that they advise as the maximum gives 88.7 <!-- claim: x_both_pct --> % conversion where a channel mixed over its depth gives `95 %` for the same light dose. The paper names two causes, light that fades with depth and slow liquid at the walls; in its model the first alone costs 2.1 <!-- claim: loss_light --> points and the second alone 1.1 <!-- claim: loss_velocity -->, and the other half of the loss arises only when both act, because the slow liquid lies where the light is strongest. Making either one even over the depth therefore removes more than half of the loss. If the product does not absorb and the velocity is even, nothing is lost, however slow the diffusion.**

These are results of a model, for absorbance `10` (Napierian) and both walls lit, at the light dose that gives `95 %` when the depth is mixed.

- **The two causes do not add up.** The loss is 6.32 <!-- claim: loss_both --> points; the part that needs both causes is 0.496 <!-- claim: joint_share --> of it. A share of one cause depends on the order in which they are switched on. An even velocity removes 0.673 <!-- claim: removed_by_flat_flow --> of the loss, even light 0.823 <!-- claim: removed_by_even_light -->. Without any diffusion the loss is 18.95 <!-- claim: both_Dinf --> points: 7.10 <!-- claim: light_Dinf --> for the light gradient alone and 3.86 <!-- claim: velocity_Dinf --> for the velocity profile alone.
- **Other products, and one wall lit.** When the product absorbs only `1/9` as strongly, the velocity profile alone costs more, 1.15 <!-- claim: velocity_b09 --> points against 0.63 <!-- claim: light_b09 -->. With the same light through one wall, half of the slow liquid lies in the dark; the loss is 23.0 <!-- claim: both_one --> points and the joint part 0.030 <!-- claim: joint_one --> of it.
- **Not general.** That either change removes more than half holds at absorbance `10` for the five values of the product absorption that were computed, not at `5` or `15` without diffusion. For equal absorption the two causes cost the same at absorbance 8.06 <!-- claim: A_equal_Dinf -->.
- **The paper's limit on the light.** At its maximum flux the example loses 0.740 <!-- claim: both_D1 --> points. At absorbance `30` the same rule allows 2.38 <!-- claim: rule_A30_b05 --> points.
- **A transparent product.** The paper says that the lack of diffusion changes the result by less than `10 %` for absorbance `1` to `30` (p. 1294). With the conversion of its Eq. 24 the extra light is 0.219 <!-- claim: extra_b1_A1 --> of the dose at absorbance `1` and falls through `10 %` at absorbance 6.98 <!-- claim: A_ten_percent -->. The curves drawn in Fig. 8B lie closer together; cause not established.
- **Agreement with the paper.** All 11 <!-- claim: t5_within --> rows of Table 5 agree within one unit at one fitted dose, `1.487` where the footnote prints `1.5`; cause of the difference not established. The markers of Fig. 7 agree within `0.008` in conversion with no fitted number. No table or figure of the paper tests the split, because all of them have the laminar profile and the fading light together.
- **Signs and factors in the paper.** The last line of Eq. 16 and the middle member of Eq. 13 (p. 1287) print the light coming from the far wall with a minus sign that the last member of Eq. 13 corrects. Eq. 30 (p. 1290) has a factor that agrees with Eq. 16 only in the paper's case of equal absorption and two lit walls.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the channel march with pymrm, the second routes in SciPy, `channel_report` for a channel in laboratory units, and the studies as functions of one configuration for the break table), `test_model.py`, `agreement.json`, `data/` (Table 5, the digitised figures and the two check tables, each with a provenance sidecar).
