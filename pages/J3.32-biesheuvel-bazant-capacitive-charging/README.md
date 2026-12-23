# J3.32: Biesheuvel and Bazant (2010): when a charging porous electrode runs short of salt

Biesheuvel and Bazant (2010) model the charging of a porous electrode whose double layers take up salt as well as charge. The page solves their model, redraws their figures and compares it with the two transmission lines of the paper in which the salt stays constant, without and with conduction along the pore walls.

- **Structures:** `S4` (transient, one space dimension), `S10` (charge balance)
- **Reference:** P. M. Biesheuvel and M. Z. Bazant, Phys. Rev. E 81, 031502 (2010), doi `10.1103/PhysRevE.81.031502`, read in the repository copy (authors' manuscript, its own page numbers). The group in the rule is read in the arXiv version of M. Z. Bazant, K. Thornton and A. Ajdari, Phys. Rev. E 70, 021506 (2004), `cond-mat/0401118v1`.
- **Data:** Figs. 3 and 4, DIGITISED from the vector graphics (tier 6): model curves, no measurements. Two tables of independent check values. Each file has a provenance sidecar.
- **Status:** planned in `models.yaml` (set to published at publication)
- **Runtime:** see `meta.yaml` `runtime_seconds`

## Finding

**A charging porous electrode takes salt out of its pores, but it is often modelled as if the salt stayed at its initial concentration. Biesheuvel and Bazant (2010) give a model that follows the salt; against it, the constant-salt line with a voltage-dependent capacity overestimates the stored charge by at most 11 % <!-- claim: a_rule --> in every case run here, as long as the double layers want less than a third of the salt in the pores. For their example with `10 mM` salt that means up to about 0.08 <!-- claim: rule_v --> V. At the `0.26 V` of the example the same line gives twice the charge after one diffusion time, and the classical line with a fixed capacity half of it. Conduction along the pore walls, which the model leaves out, keeps the rule on the safe side but changes the half and the twice, so these are results of a model and not predictions for a real electrode.**

- **The rule.** What the double layers "want" is the salt they would hold at the end of charging if the pores kept their initial concentration. The rule was run for pore ratios (Debye length over pore thickness) of `0.121`, `0.0121` and `0.00121`, for diffusion layers with Bi `20`, `2` and `0.2`, and for two cases with a Stern layer. The largest error is 10.4 % <!-- claim: a_rule_max --> without and 7.4 % <!-- claim: b_rule_wall_max --> with wall conduction; the lowest with wall conduction is -2.0 % <!-- claim: b_rule_wall_low -->.
- **Whose rule.** The paper says in words when constant salt fails (p. 12). The group, `4 eps sinh^2(D/4)`, is the Dukhin number, the `alpha_s` of Bazant, Thornton and Ajdari (Eq. 127 of the arXiv version, for a flat cell of length L). The page adds the number and the runs with wall conduction.
- **The paper's own case is outside the model's assumptions.** At `0.26 V` the wall conductance that is left out grows to 18.3 <!-- claim: m_wall_ratio --> times that of the pore solution, and the lowest salt concentration is 0.044 <!-- claim: m_cmin --> of the initial one. After one diffusion time the constant-salt line is 105 % <!-- claim: d_e20 --> too high and the classical line -51 % <!-- claim: d_e18 --> off; against the model with wall conduction these are 66 % <!-- claim: d_e20_wall --> and -60 % <!-- claim: d_e18_wall -->.
- **The classical line fails at a lower voltage.** With a fixed capacity it misses `10 %` of the final charge at 41 <!-- claim: e18_10pct_mv --> mV.
- **The figures.** With one fitted time per curve the page redraws the salt profiles of Fig. 3b; the potentials of Fig. 3a and the salt transport rate of Fig. 4b then follow without a fit. The ion currents of Figs. 4a and 4b are not scored: that waits for the journal version.
- **Limits.** One voltage step, blocking electrodes, dilute solution, no ion crowding, no flow. The wall terms are the page's own derivation and assume walls that are continuous along the pore. The paper prints no diffusion coefficient, so times are in diffusion times and not in seconds, and no numerical method.

## Files

`index.py` (the notebook source, paired with `index.ipynb`), `model.py` (the full model with the wall terms, the two lines, the time stepping and the studies), `test_model.py`, `data/` (the digitised figures and the two check tables, each with a provenance sidecar).
