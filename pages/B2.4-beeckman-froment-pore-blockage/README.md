# B2.4: Beeckman and Froment (1979): pores blocked by coke, and why the activity curve hardly shows their open ends

Beeckman and Froment derive the loss of activity by coke from the pores: sites are covered at random and a covered site blocks a narrow pore. The page rebuilds the curves for pores with one and two open ends, asks what a curve of activity against coke content tells about the pores, and adds the dead-end pore with diffusion of the 1982 paper.

- **Structures:** `S3` (diffusion and reaction in the pore), `S1` (coke that builds up in time)
- **Reference:** J. W. Beeckman and G. F. Froment, Ind. Eng. Chem. Fundam. 18(3), 245-256 (1979), doi `10.1021/i160071a009`; diffusion from the same authors, Ind. Eng. Chem. Fundam. 21(3), 243-250 (1982), doi `10.1021/i100007a009`; also read: Chem. Eng. Sci. 35(4), 805-815 (1980), doi `10.1016/0009-2509(80)85064-0`.
- **Data:** Tables I and II as printed; Figs. 5 and 6 (1979) and Figs. 2 and 3 (1982), DIGITISED calculated curves and simulated points (tier 6); no measurement; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A curve of catalyst activity against coke content hardly tells whether the pores that the coke blocks have one open end or two.** In the model of Beeckman and Froment (1979) coke covers active sites and in the end blocks the pore, and a site in a pore with two open ends can still be reached from the other side. For the set of pores that the paper prints for a chromia-alumina catalyst, this second way in bends the start of the curve, but a set of dead-end pores with other sizes and its own coke scale follows the whole curve within about 0.013 <!-- claim: rival_50 --> to 0.029 <!-- claim: rival_100 --> in activity, depending on the size of the coke. Slow diffusion bends the start as well: in the dead-end pore of their 1982 paper, with coke formed from the product, as much as the second open end does at a Thiele modulus of about 2. All of this is calculated; the papers print no measured activity to compare with.

- **Size of the bend.** The nearest convex curve is 0.0064 <!-- claim: half_gap_50 -->, 0.0106 <!-- claim: half_gap_75 --> and 0.0147 <!-- claim: half_gap_100 --> away in activity (coke of `50`, `75` and `100` angstrom). The 1979 paper says (p. 250) that telling one open end from two asks for an accuracy "which is not likely to be reached"; the page agrees and puts numbers on it. The 1980 paper (p. 809) already calls the two kinds of curve "very similar in shape" for slowly growing coke.
- **When the rule holds.** Dead-end pores give a convex curve for any mixture of sizes if every site is covered at the same rate and by the same mass of coke; the page proves this and gives a counterexample for each condition. With two open ends the start is concave as soon as one blockable pore holds three sites, however weakly.
- **Diffusion, exact chain.** In the pore of the 1982 paper the start turns concave at a Thiele modulus of about 1.3 <!-- claim: straight_B --> (coke from the product), 1.7 <!-- claim: straight_even --> (even coking) and 2.2 <!-- claim: straight_A --> (coke from the reactant).
- **Diffusion, the paper's averaged equations.** The averaging of Eq. (7) is an approximation when coking depends on the blockage position: for coke from the product it moves the activity at equal coverage by up to 0.061 <!-- claim: averaging_B_value -->. For even coking it changes nothing.
- **Figures of the 1982 paper.** 3 <!-- claim: figures_passed --> of the `4` panels are redrawn within the rule fixed for the digitising error. The last curve of Fig. 2b misses it near its maximum, by up to 0.0168 <!-- claim: fig2b -->; the cause is not established.
- **Limits.** The set of 1000 sites is "only illustrative" (1979, p. 250). A concave start does not show two open ends, and a convex curve shows neither dead ends nor blockage. The diffusivity of the product is assumed equal to that of the reactant.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (pore sums, sets of pores, the search for dead-end imitations, the pore with diffusion in pymrm, the exact chain, the averaged equations, the random simulations, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (tables, digitised curves and check values, each with a provenance sidecar).
