# J5.7: Wulkow (1996): why the weight average hardly depends on the moment closure

Wulkow (1996) solves a radical polymerisation with transfer to polymer for the full chain-length distribution and compares it with moment equations closed by a relation of Hulburt and Katz (1964). The page rebuilds his example as moment equations and as distributions on a graded grid, shows why the relation works for the weight average, and where it does not.

- **Structures:** `S11` (population balance in the chain length), `S1` (moment equations in time)
- **Reference:** M. Wulkow, Macromol. Theory Simul. 5, 393-416 (1996), doi `10.1002/mats.1996.040050303` (journal page = PDF page + 392). H. M. Hulburt and S. Katz, Chem. Eng. Sci. 19(8), 555-574 (1964), doi `10.1016/0009-2509(64)85047-8`, Eqs. 3.14 and 3.15 (pp. 563, 564). Ray (1972), p. 50, credits Beasley, and Bamford and Tompa, with moments for this kind of branching; those papers were not read.
- **Data:** Table 3 as printed; Fig. 4 and the peak heights of Figs. 5 to 7, DIGITISED model curves of the paper; averages from direct solves of every size class; independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

When growing polymer chains attack finished ones, the balance for the second moment of the finished chains asks for the third; Wulkow (1996) takes it from a relation of Hulburt and Katz (1964) and finds a weight average of 3081 <!-- claim: r1_table_closing_Pw -->, against 3188 <!-- claim: r1_table_transfer_Pw --> from his solver for the full distribution, "so in this case the closing relation works". **Solved again from his equations, the weight average hardly depends on that relation: multiplied by `0` or by `10`, it changes the result by less than 0.05 % <!-- claim: r2_max_shift_0_to_10 -->. The attack turns a growing chain into a finished one and the reverse without changing a length, so the third moment cancels from the second-moment balance over all chains and comes back only through the growing chains, which hold a very small share of that moment.** Write that balance over all chains, neglect the growing chains' share of it, and the weight average needs no closing relation. This holds for an attack proportional to the chain length, a termination coefficient that does not depend on it, and weak branching (`kl = 0.5`; rate of initiation inferred); the relation itself is poor, its z-average is 39 % <!-- claim: r2_relation_below_true --> too low.

- **Limits.** Three limits belong to it. The insensitivity is lost as the second moment approaches its divergence (between `kl = 1` and 1.35 <!-- claim: r2_kl_divergence -->, where it diverges within the batch once the growing chains' share is dropped). The argument stops when the rate of attack rises faster than the first power of the chain length. And the third moment supplied must not run away from the true one: ten times the relation supplies 6 <!-- claim: r2_rel10_supplied_lo --> to 10 <!-- claim: r2_rel10_supplied_hi --> times the true value and does no harm, but a run fed with ten times its own third moment drives its own growth and passes through a state without physical meaning (more squared length in the growing chains than in all chains). Wulkow's own two averages differ by 3.5 % <!-- claim: r1_printed_gap -->; in the page's equations the relation changes the weight average by only 0.002 % <!-- claim: r2_shift_x1 -->, so it does not explain that gap.
- **The check of Hulburt and Katz** (p. 564) warns here, as the page reads it: 5393 <!-- claim: r2_Pz_relation --> against 6359 <!-- claim: r2_Pz_own -->. It concerns the third moment, not the weight average.
- **Table 3.** With the rate `ks I`, 8 <!-- claim: r1_met_ksI --> of ten averages are met within the CHOSEN `2.5 %`; with the printed `ks I M`, 0 <!-- claim: r1_met_printed -->. Missed: the weight averages of the termination run (-4.3 % <!-- claim: r1_termination_dev -->, printed over computed) and transfer run (3.8 % <!-- claim: r1_transfer_dev -->); cause not established.
- **The rate of initiation is inferred**, a discrepancy between the printed rate and the printed results. With two constants changed the printed rate comes within 1.8 % <!-- claim: r1_rate_ks_kt --> of seven printed numbers (the two missed rows left out). The count does not single out `ks I`: other such pairs meet eight of ten (`ks` with `kp`: 8 <!-- claim: r1_kskp_met -->; with `kf`: 8 <!-- claim: r1_kskf_met -->).

## Notes on the paper

- **Slips in the paper.** Table 3 labels the gel-effect run `1 - X_M`, the text (p. 412) prints `exp(-X_M)`, which the printed averages follow. One balance on p. 412 prints `l` and `s` where `1` is meant.
- **Not explained.** Fig. 4 reads `0.446` for the conversion at `20 000 s` (DIGITISED), against 0.370 <!-- claim: r1_fig4_X20_value --> computed; the end value agrees.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (moment equations, closures, gamma distribution, the graded-grid model with pymrm operators, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Table 3, the digitised figures, the size-class values and the check values, each with a provenance sidecar).
