# J5.7: Wulkow (1996): why the weight average hardly depends on the moment closure

Wulkow (1996) solves a radical polymerisation with transfer to polymer for the full chain-length distribution and compares it with moment equations closed by a relation of Hulburt and Katz (1964). The page rebuilds his example as moment equations and as distributions on a graded grid, shows why the relation works for the weight average, and where it does not.

- **Structures:** `S11` (population balance in the chain length), `S1` (moment equations in time)
- **Reference:** M. Wulkow, Macromol. Theory Simul. 5, 393-416 (1996), doi `10.1002/mats.1996.040050303` (journal page = PDF page + 392). H. M. Hulburt and S. Katz, Chem. Eng. Sci. 19(8), 555-574 (1964), doi `10.1016/0009-2509(64)85047-8`, Eqs. 3.14 and 3.15 (pp. 563, 564). Ray (1972), p. 50, credits Beasley, and Bamford and Tompa, with moments for this kind of branching; those papers were not read.
- **Data:** Table 3 as printed; Fig. 4 and the peak heights of Figs. 5 to 7, DIGITISED model curves of the paper; averages from direct solves of every size class; independent check values. Each file has a provenance sidecar.
- **Status:** published in `models.yaml`
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

When growing polymer chains attack finished ones, the balance for the second moment of the finished chains asks for the third; Wulkow (1996) takes it from a relation of Hulburt and Katz (1964) and finds a weight average of 3081 <!-- claim: r1_table_closing_Pw -->, against 3188 <!-- claim: r1_table_transfer_Pw --> from his solver for the full distribution, "so in this case the closing relation works". **Solved again from his equations, the weight average hardly depends on that relation: multiplied by `0` or by `10`, it changes the result by less than 0.05 % <!-- claim: r2_max_shift_0_to_10 -->. The attack turns a growing chain into a finished one and the reverse without changing a length, so the third moment cancels from the second-moment balance over all chains and comes back only through the growing chains, which hold a very small share of that moment.** Write that balance over all chains, neglect the growing chains' share of the second moment, and the weight average needs no closing relation. This holds for an attack proportional to the chain length, a termination coefficient that does not depend on it, and weak branching (`kl = 0.5`; rate of initiation inferred); the relation itself is poor, its z-average is 39 % <!-- claim: r2_relation_below_true --> too low.

- **Limits.** The insensitivity is lost near the divergence of the second moment (for these constants between `kl = 1` and 1.345 <!-- claim: r2_kl_divergence -->, growing chains' share dropped) and when the attack rises faster than the chain length. Ten times the relation supplies 6 <!-- claim: r2_rel10_supplied_lo --> to 10 <!-- claim: r2_rel10_supplied_hi --> times the true third moment from `1000 s` on and does no harm; ten times the run's own third moment feeds on itself and passes through an unphysical state (more squared length in the growing chains than in all).
- **Not explained:** the 3.5 % <!-- claim: r1_printed_gap --> between Wulkow's two averages; the relation makes 0.002 % <!-- claim: r2_shift_x1 -->.
- **The check of Hulburt and Katz** (p. 564), z-average 5393 <!-- claim: r2_Pz_relation --> against 6359 <!-- claim: r2_Pz_own -->, tests whether the gamma distribution behind the relation describes the chains. Its warning is right for the z-average and the longest chains (R3); it does not measure the error of the weight average.
- **Table 3.** With `ks I` (inferred; no constant changed) 8 <!-- claim: r1_met_ksI --> of ten averages are met within the CHOSEN `2.5 %`, with the printed `ks I M` 0 <!-- claim: r1_met_printed -->. Missed, cause not established: weight averages of the termination (-4.3 % <!-- claim: r1_termination_dev -->, printed over computed) and transfer runs (3.8 % <!-- claim: r1_transfer_dev -->). The count does not single out `ks I`: with `ks` and `kp` refitted the printed rate also meets 8 <!-- claim: r1_kskp_met -->. Under all eight rates tried the relation makes less than 0.01 % <!-- claim: r2_sets_x1_max -->.

## Notes on the paper

- Table 3 labels the gel-effect run `1 - X_M`; its averages follow `exp(-X_M)` (p. 412); one balance prints `l` and `s` for `1`.
- Fig. 4 reads `0.446` (DIGITISED) for the conversion at `20 000 s`, computed 0.370 <!-- claim: r1_fig4_X20_value -->; not explained, the end value agrees.

## Corrections

- 2026-12-24: said that the check of Hulburt and Katz (p. 564) "warns about the third moment only". It tests whether the gamma distribution behind the relation describes the chains, and its warning is right for the z-average and the longest chains (R3).

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (moment equations, closures, gamma distribution, the graded-grid model with pymrm operators, and the studies as functions of one configuration for the break table), `test_model.py`, `data/` (Table 3, the digitised figures, the size-class values and the check values, each with a provenance sidecar).
