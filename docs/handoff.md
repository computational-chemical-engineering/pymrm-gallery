# Handoff — state as of 2026-08-15

Start here if you are picking this up fresh. Read this, then
[`AGENTS.md`](../AGENTS.md), then [`pdf-findings.md`](pdf-findings.md).

**Read [“The check that cannot fail”](#the-check-that-cannot-fail--the-defect-the-verifier-exists-to-catch)
before writing any validation cell.** Across 2026-07-31 to 08-06, roughly forty
pages went through adversarial verification and **most** carried some form of
it — a check that could not fail, a claimed sensitivity the check did not have,
or an independence claim that did not survive checking. It has been found
repeatedly **inside the break table or diagnostic built to guard against it**
(`A3.4`, `D2.1`, `A1.5`, `A1.8`, `A4.7`, `A3.12`, `C2.10`'s padded bracket,
`B1.7` twice). Two rules now stand in `AGENTS.md` because of it:

1. **Every metric in `agreement.json` needs a break row that moves it** —
   measured on the 2026-08-05 sweep, the strongest single predictor of page
   quality. Where impossible, label the metric structural and say what it
   cannot detect.
2. **At least one headline must be computed a second, independent way.** A
   break row perturbs an input and watches a number move: it establishes
   sensitivity, never correctness, and cannot catch a baseline that is wrong
   (or right) by accident. Caught this way: a floating-point headline
   (`A3.1`), a discretisation-limited one (`A3.3`), a cancellation (`A3.15`),
   a metric read h/2 short of the outlet (`A2.6`, published 11.4 % low while
   perfectly stable), and grid-limited extrema (`B1.7`, where even the
   verifier's corrected number was still a grid max — root-find extrema,
   never sample them).

**A second class — a page that loads another page's CSV and does not read that
page** — was found and swept on 2026-08-02; see the rule in
[`AGENTS.md`](../AGENTS.md) under Data rules and
[`cross-page-audit-2026-08-02.md`](cross-page-audit-2026-08-02.md).

**Reading scans**: check native ppi first (`pdfimages -list`; disk holds
150–600 ppi, mostly 300 bilevel), render at native, and **crop every numeric**
— whole-page legibility says nothing about digit legibility. The text layer
lies quietly: it silently altered digits into plausible wrong numbers 24 times
in one table (`A4.5`), prints European thousands separators (`C2.10`), and
opens some files with the *previous* article. **A filename is not a paper** —
five distinct mis-identification incidents are documented in
[`papers-on-disk.yaml`](papers-on-disk.yaml)'s comments; `C2.5`'s wrong DOI
bought the wrong paper (container was not checked), so request that one by
title.

## Built and live

**https://computational-chemical-engineering.github.io/pymrm-gallery/**

82 page directories, 87 published catalog entries, 93 models.yaml entries
(4 still `planned`; `D1.4` and `D1.5` were the second and third upgraded in
place, after `E1.1`). Queue: 83 published, 30 unclaimed, 140
needs-paper, 10 covered, 3 deferred.
(Counts differ because `B1.1` covers `B1.5`; `A2.1` covers `A2.2`; `C2.10`
covers `D3.4`; and `D1.1` covers `D1.2`–`D1.5`.) `check_agreement.py`: 81 pages,
0 regressions at handoff (2026-08-18);
`check_metadata.py` OK, 0 warnings; tree clean, everything pushed.

### Added 2026-08-17/18 — `D1.1`, the fixed-bed ladder, and what three send-backs taught

The maintainer answered the D1.x scope question on 2026-08-17: **one page with
five configurations, not five pages**, because Ch. 11's five sections are a
ladder and the comparison is the thing worth having. Built as `D1.1`, covering
`D1.2`–`D1.5`, carrying **S2, S4, S6, S7 and S8 — the widest structure set in
the gallery**. Those four cases were flipped to `covered`/`covered_by: D1.1`
only AT INTEGRATION, never before, so the queue never advertised coverage that
did not exist (the `C2.10`/`D3.4` precedent).

**The result the shape bought.** Each rung's worth, as a shift in the
root-found safe inlet partial pressure: axial dispersion **+0.17 %**, film
resistance **−4.74 %**, intraparticle **+15.69 %**, 2-D radial **−8.94 %**. The
two heterogeneous rungs pull OPPOSITE WAYS and the second is 4.3× the first, so
stopping at the film rung leaves you further from the full model than never
leaving plug flow. Ranked by how far a parameter must move before a rung matters
at 1 %: 2-D 1.25×, axial 4.02×, film 4.93×, intraparticle 22.7×. Fourteen
printed defects, none repaired — including §11.5.2's atm→bar conversion, which
is inconsistent and whose own figure axis still reads "p₀, atm" (on the book's
printed values the hot spot is 627 °C, **212 K above the ceiling stated on the
facing page**), and §11.6's two criteria for climbing to rung 2, which CANNOT BE
EVALUATED on the reactors §11.5 designs — one divides by zero by construction,
the other is dimensionally inhomogeneous, with §12.7.2 recording both 147 pages
later and neither section citing the other.

**FOUR VERIFICATION PASSES, THREE SEND-BACKS, and the pattern is the lesson.**
Each send-back found the PREVIOUS FIX'S OWN NEW MATERIAL defective:

1. a threshold that was a **Newton convergence boundary, not a root** (constant
   to 8 digits across three widely different inputs, with the page's own control
   showing both sides supercritical);
2. two rows and a "not monotone" sentence that were **grid noise** — the two
   grids differed by 7.5 percentage points there, and the verifier's own
   independent 2-D solver gave a smooth monotone curve;
3. a sweep that **stopped at its first control refusal**, when the refusals were
   failures of the bisection path INTERLEAVED WITH SUCCESSES — so a crossover
   the page declared absent was sitting three sweep points further down.

The structural answer is now in the page: the crossing control lives INSIDE the
threshold solver, so **714 bisected thresholds are checked where 5 were before,
and 93 rejected**, and both wrong versions ship as break rows that reproduce
their own bad numbers. Two pre-existing break rows had to move because the new
control bit them — which is the mechanism working, not a nuisance.

**Three coordinator lessons from it, worth more than the page.**
(a) **Scope the later passes at what the FIXER CHOSE TO ADD**, not at what it
was told to change: passes 1–3 were scoped at the fix list and all three sent
back; pass 4 was scoped only at unprompted additions and came back clean.
(b) **A fix that is prescribed is not thereby safe** — every one of these
defects entered as a correct repair of a real finding.
(c) **Know the park point before you need it.** This page cost about what the
preceding nine cost combined. Every pass earned its keep, but the stopping rule
should be stated up front: publish, or park with a `resume:` block — not
unbounded iteration. Pass 4 was dispatched with "ship-or-park, not iterate"
written into it, which is what made a clean verdict actionable.

The page also **retracts three of its own claims**, each with the measurement
that overturned it: "the ladder is a loop" (its own best line), "rung 2's shift
never reaches 1 %", and "below 9.67 mm this solver says nothing".

### Added 2026-08-13/15 — NINE pages, at the maintainer's instruction to work a named list to the end

The maintainer picked nine unclaimed T0/P1 cases whose source was on disk and
said "process all the cases sequentially, one at a time". All nine are published.
One case at a time throughout; each committed and pushed before the next began.

| Page | Headline |
|---|---|
| `B3.3` Bhatia–Perlmutter | Grain-model integral eq. 40 equals published `B3.1` at ω→0 (1.1e-16), but the random pore model only approximates it (0.0131 in X at best); the other findings are in the page's README |
| `J4.6` Michaelis–Menten / Briggs–Haldane | The two derivations are **exactly degenerate** — algebraically independent of k₂/k₋₁ at fixed (r_m, K_M), proved symbolically — so NO rate-versus-substrate dataset separates them. The discriminating signal lives in an induction layer ~2e-7 min wide; buying it back costs 18× the enzyme, where the QSSA is itself 89× larger than the effect |
| `J4.1` Monod | **Contois IS Monod** on any constant-yield batch/PFR run (bijective reparameterisation, residual 0). The model ranking is decided by the DATA REDUCTION, not the data: F = 12.27 one way, 1.44 the other, and a bootstrap with a control convicts the reduction |
| `J4.2` Andrews | Both Summary claims tested, not illustrated: the batch delay is 94 % lag (but only near his own target — 109 % elsewhere), and the continuous claim is proved with eigenvalues plus an exact bistable window he operates inside without saying so. **Eq. (9) as printed returns the root his own paper calls unstable** |
| `J4.4` Luedeking–Piret | **tier 2.** Their hand-drawn constants sit inside one standard error of least squares (0.65 % in rms); their two rejected alternatives are only rejectable OUTSIDE the log phase, where on the plateau a ratio near 1 is degeneracy (regressors collinear at 0.9997) |
| `J5.3` Chiu | The "ad hoc" criticism of earlier switch-on treatments **survives**; "only a small number of adjustable parameters" does not (4 named, 13 fitted over 6 conditions). Its definitional band is **9.3× the agreement it reports** |
| `F3.2` Van Krevelen–Hoftijzer | **The assumption the approximation is derived under does not predict where it fails** — worst error where B is far from weakly depleted, ~zero where B is gone. Holds under BOTH of Froment's printed wordings. That VKH always under-estimates is a theorem, not a sweep |
| `G1.1` Larkins | **tier 2.** The paper's own Tables 3 and 4 disagree about the one run where the arithmetic forces them to agree — and the page **declines to say which is wrong**, having shown no single-parameter change reconciles them |
| `I1.3` Heck–Wei–Katzer | The Nusselt anomaly is real; the paper's one-line summary of its cause is not (flux zero and pole 8.7 % apart, and its own next paragraph is right). Table 1's square Nu_T printed 2.976 against 2.977523 by three routes |

**THE RE-VERIFY RULE IS NOW 9 FOR 9, AND SHOULD BE TREATED AS MANDATORY.** Every
one of the nine needed a second pass, three needed a third, and *the second pass
found something on every single page*. The recurring shape is exact: **a fix
written against one instance of a defect reproduces that defect in the material
it adds.** `J4.1` did it three times running (a cannot-fail check → an empty
convergence column → a mutation test that caught 3 of 28); `B3.3`, `J4.2`,
`J5.3`, `F3.2` and `G1.1` each did it once. Budget the second pass into every
case; it is not optional and it is not a judgement call.

**The single most important catch of the batch was a page WRONGING THE AUTHORS.**
`I1.3` accused Heck, Wei and Katzer of a contradiction. The two temperature
windows it compared come from two figures with **different channel lengths**;
run at each figure's own length the page's own model reproduces the whole −11 °C
gap with nothing wrong anywhere. Withdrawn on five surfaces, with the retraction
stated rather than deleted. AGENTS.md's "look hardest where you most want the gap
to exist" is the rule that should have caught it at build time.

**Five defect classes worth carrying forward, all found more than once:**

1. **A claim that over-reads its own evidence.** Not a wrong number — a right
   number described too well. `J4.6`'s "factor 28" compared a max over one window
   to an RMS over another (18.2× like-for-like); `J4.2`'s "peak μ falls only
   19.4 %" hid a realised-mean drop of 81 %; `J5.3` quoted a grid convention to
   four digits; `J4.4`'s mitigation sentence was **false by construction** (weak
   is *defined* as nothing moving it past 5 %, then six metrics were said to be
   moved past 5 %).
2. **A second route that is no route.** `J5.3` shipped a "pymrm BVP result" that
   returned a bit-identical value with the geometry switched to Cartesian, with
   two cells, and with pymrm deleted — it read closed-form scalars computed
   *inside* the solver and never the solver's answer. Rebuilt to read the solved
   flux, it converges at order 1.90 and the geometry row now moves it 5e4.
3. **Coverage that is asserted rather than measured.** Break rows returning
   hard-coded literals (`J4.2`, sole cover for four metrics), a row whose
   baseline equalled its injected value (`J4.6`), and a row that **never reached
   the code it perturbed** because the function read a module constant instead of
   the config (`G1.1`). Fixed structurally: `pages/J4.2-*` ships an **AST guard**
   rejecting any metric bound to a literal, with the broken function retained as a
   negative control; several pages now assert a coverage *partition* and compute
   "dead" per (row, metric) pair.
4. **A false explanation attached to a true measurement.** `G1.1` blamed a real
   3.84× outlet difference on "the upwind flux is v·P_N"; the operator's own
   outlet row is `compute_boundary_values`. Settled by *printing the operator*.
5. **The reference itself being the defect.** `F3.2`'s graded baseline was
   grid-limited exactly where its headline lived, so the row it labelled a
   *defect* was computing the answer better. Twenty metrics moved. **A graded
   grid is not automatically the accurate one — extrapolate the reference.**

**Two repo-wide repairs came out of the batch.** `docs/papers-inventory.yaml` said
the Froment book needs no rendering; its **equations do not survive extraction at
all** — every operator becomes an invisible Private-Use-Area glyph, so an
extracted equation *looks complete and has no operators*. That entry backs eleven
other cases. And the **`Styler` non-determinism** recorded on 2026-08-09 is fixed:
`I1.3` and `J4.6` carry the pattern (pinned `set_uuid` + an HTML-only display
helper), now ported to the five affected published pages. Also: `A4.5` was
storing its **wall-clock runtime as an agreement metric**, which
`check_agreement.py` compares at 5 % — a false regression waiting for a busy
machine, and the only page of 81 doing it.

**Three coordinator lessons, all mine to own.** (1) I restated repo prose I had
not checked and it reached four dispatches — a table count, a page range, an "OCR
mangling" that was printed, and a framing of what six fitted pairs can test.
Builders caught all four with measurements. **Open the PDF before asserting what
a source contains.** (2) Pre-dispatch renders changed the shape of five cases and
cost minutes each; `J4.2` looked figure-gated until its legends turned out to
print the full parameter sets. (3) `check_metadata.py` walks `pages/` ONLY, so
queue-staged metadata is unvalidated until `integrate_case.py` has already
copied — `J4.1` shipped sidecars keyed `name:` instead of `dataset_id:` that would
have halted integration mid-copy. Verify against a `pages/`-shaped copy before
integrating; several pages now do this themselves.

### Added 2026-08-09 (second session) — two pages, and the re-verify rule earned its keep twice more

Both T0/P1, one at a time, each committed and pushed before the next began.
**Both needed TWO verification passes**, and in both the second pass found real
defects — that is now four pages in a row (`H1.8`, `B2.3`, `J1.10`, `A3.2`), so
the 2026-08-08 rule should be treated as the default expectation, not a
judgement call. Both second passes cost well under a full pass.

| Page | What it shows | Headline |
|---|---|---|
| `J1.10` van Deemter | The paper's own tables, and what its Gaussian assumption costs at the column that produced them | PDE vs eq. (38) to 4.12e-5, upwind numerical-dispersion coefficient 0.99999 against an analytically known 1; D_II 1.348e-10 vs printed 1.3e-10; λ 2.9927 vs printed 3; **eq. (21) cannot be right as printed** — (a+δ)/δ where (a+δ)/a is required, derived not inferred, and as printed it admits no root for 7 of Table 2's 9 conditions; both of the paper's own "≪1" groups fall as 1/z while the skewness falls as z^−1/2, so the curve is still skewed by 0.14 where the groups are 2.4e-3 |
| `A3.2` Higbie | The trio `A3.1` and `A3.3` both declined — and penetration is the only member that can be wrong | parameter-free penetration is **12.0 % below** Hammerton & Garner's measured k_c while film and renewal fit that same single datum with zero residual by construction (needing δ = 4.49 µm or s = 72.3 s⁻¹); BSL 18A.4 reproduced to +0.188 %; two printed defects (18A.7(a) follows eq. 18.5-19 not the 18.5-20 it instructs, low by exactly √3; Froment's Table 6.4.2.1 penetration column wrong at all six γ); BSL's two justifications for eq. 18.5-11 are not one argument — parabolic profile 1.92 %, finite film 4.0e-6, factor 4810 |

**Four carry-forwards.**

1. **The inventory misled a dispatch again — the `A4.1` mechanism, second
   instance.** `papers-inventory.yaml` and the `J1.10` case yaml both said "both
   of the paper's tables ARE the experimental data", and that went verbatim into
   the builder's prompt. The paper prints **four** tables, and the two carrying
   the plate height are **3 and 4**, not 1 and 2 — Table 1 is feed volume
   (it validates the plate *theory*), Table 2 is Simpson & Wheaton restated and
   is not the authors' measurement at all. A build scoped to the dispatch would
   have missed where D_II and λ come from, and Table 3 is the only table with an
   internal self-check sharp enough to catch a transcription error (n·H must be
   one column length in every row: 539–578 mm). Corrected in the inventory, with
   the note that it misled its own dispatch. **Builders: check the inventory line
   against the paper before you scope to it.**
2. **A dispatch prompt can carry a wrong claim out of a case yaml.** `A3.2`'s
   `why_this_case_matters` said the three-way comparison is "where the √D
   exponent question actually gets answered". It is not — the trio answers the
   *magnitude / free-parameter* question, and the exponent needs two
   diffusivities at the same hydrodynamics, which nothing on disk has. The
   builder refused the framing and said so; the yaml is corrected in place. Both
   this and (1) are the same failure: **the coordinator restating repo prose it
   has not checked.**
3. **The canonical class has its own defect: attribution drift.** `A3.2`'s first
   pass found two examples attributed to Higbie's 1935 paper that are BSL's own
   (book p. 560 prints one sentence about the paper, plus a citation and a
   biography) — a breach of the page's *own* printed rule. The fixer then found
   **five more**, including a "Higbie's objection" framing where BSL states a
   restriction and never says what Higbie argued. For any canonical-class page,
   sweep every sentence of the form "X did/argued/showed" and check it against
   what the *book* prints, not what is known about X.
4. **Fixers found defects both verification passes had missed, twice.**
   `A3.2`'s fixer measured that the page's "inside the rounding of a
   three-figure number" defence was false — 0.273513 rounds to **0.274**, not to
   BSL's printed 0.273 — and that two rows called non-movers do move the metric.
   The page now concludes only that a three-figure answer cannot decide and
   adopts neither unprinted input. `J1.10`'s fixer overturned its verifier's
   "floor-limited" diagnosis with a measurement (`t_end` 7000→16000 moves κ₃ in
   no printed digit; it is a cancellation crossing zero at fixed grid). **Fixers
   arguing with numbers keep being right — that is the playbook working.**

**A3.1/A3.3 were amended after `A3.2` published**, since both said in prose,
`meta.yaml` and (for `A3.1`) `models.yaml` that A3.2 has no source and the
three-way comparison had nobody to send a reader to. Both now point at the
built page, in terms `A3.2` itself supports, and `A3.3`'s own finding that the
√D exponent is untestable from Danckwerts' paper is explicitly preserved.
`agreement.json` byte-identical on both; `check_agreement.py` 72 pages, 0
regressions. **This is a recurring cost worth anticipating: publishing a page
can falsify a sentence on a page published weeks earlier.** Before closing any
case that completes a set, grep the siblings for claims about it.

**A determinism defect found in passing and FIXED at the maintainer's request
(2026-08-13).** Three published pages printed a **wall-clock duration** into a
committed notebook — `A3.3` (three prints), `A4.6` (four) and `I1.2` (four) —
so re-executing any of them dirtied the tree with a meaningless diff (`A3.3`
moved 18.5 s → 18.4 s during the A3.2 amendment) in violation of the standing
rule that two consecutive executions give identical content. All ten prints are
gone, along with the now-unused `time` imports. Where a print carried real
content beside the clock it was kept: `A3.3` still prints its Newton-iteration
range, `I1.2` its failed-Newton-solve count, `A4.6` its count of distinct
kT/eps values. **`agreement.json` is byte-identical on all three**;
`check_agreement` 72 pages, 0 regressions; `check_metadata` clean. The runtime
information is not lost — it lives in `meta.yaml: runtime_seconds`, which is
where it belongs, and all three declarations are still truthful (measured
57/198/137 s against declared 60/205/140).

**That fix exposed a second, wider determinism defect — NOT fixed, and it is
the one that actually matters.** `A4.6` and `I1.2` are now byte-identical
across two consecutive executions. **`A3.3` is not**, in twelve cells, and the
clock was never the cause: `display(styler)` on a pandas `Styler` emits a
**memory address** into `text/plain` (`<pandas.io.formats.style.Styler at
0x7f959ef223c0>`) and a **randomly generated CSS id prefix** into `text/html`,
both of which change every run. **Five published pages are affected** —
`A2.8`, `A3.3`, `A4.5`, `C1.1`, `C2.10` — and on those five `run_pages` output
remains useless as a change signal. No metric, figure or number is affected.
The fix is mechanical but touches five published pages, so it wants its own
pass: either `display(HTML(styler.to_html()))` (kills the address; combine with
`styler.set_uuid(...)` to pin the CSS ids) or drop the styling. Detect it with:
`grep -l "Styler at 0x" pages/*/index.ipynb`.

Two smaller things worth keeping. `J1.10`'s κ₄ was made **analytic** (Laplace
expansion to s⁴) so no quoted shape number rests on a PDE cumulant; and
`A3.2` demonstrates its cross-route independence limit *in the break table*
rather than asserting it — the v_max/ρ/M rows are labelled non-movers of
`pymrm_vs_eq18518_rel` because δ_ref cancels the whole dimensional prefactor,
so that route tests Φ(Λ) and the +0.188 % against the printed answer is what
tests the prefactor.

### Added 2026-08-08/09 — two pages, and a new rule: re-verify a fix that adds load-bearing material

Both T0/P1, one at a time, each committed before the next began. **Both needed
TWO verification passes**, and in both the second pass was the one that earned
its keep — which is now a rule in [`playbooks/coordinator.md`](playbooks/coordinator.md).

| Page | What it shows | Headline |
|---|---|---|
| `H1.8` Robeson | The 2008 revisit's own claim, decomposed — and the empirical cost of a line drawn "by eye" | "primarily the front factor" is REFERENCE-DEPENDENT (Δlog k *is* the shift at α = 1, outside every dataset in the paper); nine comparable pairs, not thirteen; 19 of the 117 points tabled as "close to the upper bound" lie above it, to 3.5×; H2/CO2's bounds cross at α = 37.5 where the 2008 "upper bound" sits 30 % BELOW the 1994 one; five printed defects |
| `B2.3` Levenspiel | Which reactor can tell the four deactivation classes apart — measured, and the answer is mostly none | FIVE exact degeneracies reaching every device (series(n′,d) ≡ parallel(n·n′, d+n′) for any n in a well-mixed fluid); 1 of 12 class pairs separable in 1 of 4 devices at 0.2 conversion points; the discriminating measurement is the PROFILE, not the effluent; eq. (24) prints 1/k_d where its own eq. (21) requires 1/k |

**The rule, and why.** A fixer that merely applies a list needs no second pass.
But when a fix **replaces or adds something the conclusions rest on**, dispatch
a second verifier scoped to the new material only — it cost ~40 % of a full
pass and both times found real defects.

*`H1.8`:* the first pass killed the page's "second independent route" as a
tautology — Robeson's Table 13 permeability column *is* `k·α^n`, so its ratio
at fixed α re-derives the definition of the two lines it started from, and the
residual was provably the difference of two identity residuals. The fixer built
a genuine replacement (refit from the 117 points; He/H2's slope is −4.864
printed but −2.178 fitted, so no rearrangement of Table 12 can produce it; it
responds 1:1 to an injected vertical error). **That replacement arrived carrying
the same defect class the pass had just caught elsewhere on the page** —
reference-dependent numbers quoted bare on three of five surfaces, and a
ranking claim failing at two of seven evaluation points.

*`B2.3`:* the first pass found a degeneracy **the page had already computed and
never explained** (its own fit matrix recorded 9.9e-16) while asserting on six
surfaces that the bed "is the only device that is not exactly degenerate"; it
also found the 20× separability floor did no work at all — every threshold
equalled the instrument resolution. The second pass then hand-derived all 44
analytic twins the fix introduced, got an identical list and identical parameter
maps, and established that the feared failure mode was structurally impossible
(the twin is *evaluated* and the matrix takes the min, so a wrong twin can only
mislabel an entry, never manufacture the negative result).

Three further carry-forwards.

1. **The wrong-baseline class appeared THREE TIMES in one section of `B2.3`** —
   a sampled inlet (exact answer 1), then a space-limited outlet, then a
   *time*-limited one (0.190176 → 0.190166, last two decimals wrong). The
   certificate that should have caught the third could not: it compared
   `.6f`-formatted **strings** on one class only, quantising it at 5e-7 where
   the other class moves 7.3e-6. Outlets are now doubly extrapolated with the
   temporal order *measured*, and printed to five decimals because the series
   limit sits on the 6-decimal rounding boundary. The page states the rule: no
   reported value may be a function of a resolution the page chose, and none
   printed to more digits than its own refinement resolves.
2. **Fixers overruled verifiers with measurements repeatedly, and were right
   every time it was settled** — `H1.8`'s false-attribution count *upward* (26
   metrics, 38 false row-codes of 109, not 22; pass 2 confirmed to the digit),
   and `B2.3`'s narrowing of a degeneracy's domain (it needs n′ = 1, not just
   n = d = 1 — the first pass had swept σ at n′ = 1 throughout, so its numbers
   were right and only its stated domain was over-broad). Working as intended.
3. **A page's own printed output can contradict its coverage map.** `H1.8`'s map
   claimed a break row that the page's own break table two cells above showed to
   be a non-mover; `B2.3` carried a hardcoded "~1e12" for a ratio its executed
   row moves by 7e6. Generate the map from measured movers (the `A4.1`
   mechanism) — an assert over key *sets* cannot see either.

**Integration friction, now fixed in [`playbooks/builder.md`](playbooks/builder.md):**
`H1.8`'s `models_entry.yaml` omitted `status:`, which aborts `splice_entry`'s
post-check on a bare `KeyError` *after* models.yaml has already been written.
Also note `models.yaml` carries a misplaced `# --- section I` banner directly
above `H1.9` (a section-H entry; section I actually starts at `I1.2`). `H1.8`
was placed above the banner so the pre-existing oddity was left exactly as
found — it is the maintainer's layout to fix, not an agent's.

### Added 2026-08-08 — four pages (second serial session)

All four T0/P1, one at a time, each committed before the next began; every
page verified, every verifier verdict was "safe after fixes", and every fix
list was applied by a fixer whose tier followed the will-a-metric-move rule.

| Page | What it shows | Headline |
|---|---|---|
| `J1.4` IAST | Mixture adsorption from pure-component isotherms alone; the page checks the equations on model isotherms and leaves the paper's comparisons with experiments out by choice | eleven sympy identities close the derivation chain; IAST ≡ extended Langmuir at equal capacity (below 1e-12); with unequal capacities the extended rule fails the Gibbs loop by 11.9 % and gives 51 times the IAST amount for a trace of the weaker component; eq. (11) misses its `+`, and p. 123 introduces eq. (21) by its own number |
| `B1.3` Bischoff | How narrow "narrow" is — measured, with each printed claim true under exactly one spread convention | 14.61 % max/min at m = 1.27 vs "about 15%"; the n = 0 kink gives 28.85 % of the upper curve vs "about 30%"; five printed defects incl. eqs. (27)–(28) wrong as printed by 29–41 % in m; Pan & Zhu's "< 1.5 %" cylinder polynomial misses 6× out of sample |
| `C1.2` Eley–Rideal | The source itself argues the case's name is wrong (Langmuir–Rideal) — the page is about the attribution, built on the L-H law imported from C1.1 | all eleven printed limiting-order claims verified symbolically; "maximum for c_A = K_A" is dimensionally inconsistent (condition: K_A c_A = 1 + K_B c_B); on H&W's codimer dataset the impact law misses by 27.4 % vs a 16.8 % floor, and ONLY hydrogen's decade-wide span carries that discrimination — the two-factor claim on three metadata surfaces was the verifier's main catch |
| `B2.1` Voorhies | The origin of C = A tⁿ, tested on what it prints: feed-rate independence survives its own tables | feed-rate exponent −0.116…+0.034 across ten groups vs −0.95…−1.18 for carbon-on-feed, at the rounding floor; but the two columns are tied by a constant implied W/U, so each table is ONE test; eq. (5) re-derived exactly; "K = constant (= A²)" off by exactly 2; n itself transcribed, never tested (both tables sit at θ = 120 min) |

Carry-forward lessons from the four: (1) both pre-dispatch table-vs-figure
renders (J1.4, B2.1) changed the dispatch — J1.4's settled it is figures-only
*and* that even the figures' inputs are unrecoverable (route: prove the
printed structure; Szepesy & Illés's tables are the recorded acquisition that
would enable an empirical companion), B2.1's found the tables that made the
no-gate route possible. (2) A "certifies all inputs against any misreading"
claim died under a ±1 sweep — six last-digit alternatives survive rounding
(B2.1); state what a consistency chain actually excludes. (3) C1.2's
metadata surfaces escalated a one-factor result into a false two-factor
claim the notebook never made — meta/README/models_entry drift from the
notebook is a defect class to check explicitly. (4) The Prins2018 inventory
entry claimed a 306 ppi scan; the file is born-digital (the ppi belonged to
page-1 logos) — corrected, and one more reason a filename or inventory line
is not a paper.

### Added 2026-08-07/08 — six pages (the serial regime)

| Page | What it shows | Headline |
|---|---|---|
| `J1.3` BET | The 1938 paper's own refutation of the polarization theory, reproduced chain by chain | the inflection of the infinite-layer isotherm limits point B from above only (2/√3 · v_m), so v_m against point B is weaker evidence than it looks; the test that is no fit is one area from different gases (six isotherms without butane: largest deviation 16.2 % in v_m, 10.5 % in area on liquid packing); "840 ± 70 for all twelve adsorbents" is the eleven-row number |
| `A3.5` Ranz–Marshall | The 0.60 was fitted to Table 1 only; Tables 2, 3 and 4 are the authors' tests of it | hot-air runs over-predicted by 6.8 % (Table 2) and 6.4 % (Table 3) on the printed values (Table 2's depends on the sensible-heat correction); at exponent 1/2 the water mass-transfer runs extrapolate to 1.73 ± 0.19 at rest (95 %), with a free exponent they do not exclude 2.0; page range resolved to 141–146 and the filename is now known to be wrong |
| `E1.1` Toomey–Johnstone | What equation (3) costs when it puts `u_mf` in the place of the critical velocity `u_e` | with a constant dense-phase flow, equation (3) gives the bubbles 31 % too much gas at 2 `u_mf`, by the mean of the paper's own four estimates of `u_e` (15 to 45 % above `u_mf`), and under 3 % at 10 `u_mf`. The paper reports no measured bubble flow, so nothing on the page tests the constant dense-phase flow, which `E2.1` also assumes. Tier 2 against `E2.1`'s tier 6 |
| `A4.1` Wilke mixture rule | Broken against the exact solution of the author's **own** eight problems | 86.6 % worst / 21.6 % median; the cause is the flux of the other species, which the rule weighs with the mean D' instead of the binary one: his own Method 2 keeps the flux ratios at the same mean composition, and the worst case drops to 12.1 % |
| `A2.4` Tanks-in-series | What a two-moment fit is worth, and an inverted rule in the book's own figure | at first order and k t̄ = 10, vessels with the same mean *and* variance differ in outlet concentration: five unequal tanks 23.2 % below the four fitted tanks (0.16 % in conversion), a vessel with a 4 % bypass 6.5 times above them. For chains of ideal stirred tanks only, the closed-form limit is 83.1 % below; Fig. 14.7's `N = ½(D/uL)` must be `½(uL/D)` |
| `J1.1` Langmuir | At his pressures Langmuir's monolayer equation and his own multilayer equation (Case VI, the BET equation) coincide, because both describe a single layer there | so the isotherm cannot choose between them (scatter at least 12 times their largest separation); Langmuir argues from the amounts, at most 0.857 of one layer, and the data do separate his isotherm from Freundlich's power law |

`J1.1` also carries the day's sharpest **text-layer trap**: eq. (37) extracts as
25.2e16 and prints 25.2e15, and the wrong exponent puts 17 of 20 coverage
figures above unity — i.e. it reverses the paper's conclusion. And an incidental
attribution question is settled: Rawlings & Ekerdt's "Danckwerts boundary
conditions were derived 45 years earlier by Langmuir" cites their ref. [22] =
JACS **30**(11) 1742 (**1908**), not the 1918 paper, which was checked and
cannot bear on it. That 1908 paper is now top of
[`papers-requested.yaml`](papers-requested.yaml)'s buy-outright list because it
would settle an attribution on the already-published `A2.1`/`A2.2`.

**`A4.1` is the case to read if you are about to trust
[`papers-inventory.yaml`](papers-inventory.yaml).** That file claimed Taylor &
Krishna hand this case "a ready-made failure test — which the origin paper alone
does not", and the claim went straight into a dispatch. It is backwards: their
Example 8.5.1 is the *stagnant* case, precisely where Wilke's rule is exact by
construction, so a page built on it would have reported fine agreement and
concluded nothing. The failure test was in Wilke's own Table 1 the whole time.
The inventory entry is corrected and now records that it misled a dispatch.

Two further `A4.1` lessons. Verification found a **silent fourth exclusion** in
the build script dropping a cell that every prose statement said was included,
inflating a reproduction metric 4.5× — invisible to the page's own consistency
test, which is structurally blind to that cell (0.6 % of the relevant sum). The
fix made the **coverage map build itself** from each break table's measured
movers, so a metric can no longer claim a row that cannot move it. And a page
whose stated identity is "printed defects reported, never repaired" had
**silently repaired two printed typos** it was quoting inside quotation marks
("derivation" → "deviation"); both now carry `[sic]`.

`E1.1` also carries the standing warning about borrowed data: its four headline
ratios are **Lewis, Gilliland and Bauer's** particles, not the authors' own, and
that caveat now leads every file because it is load-bearing. Toomey &
Johnstone's own beads do not test the ratio: a refit has only three or four
legible cells per bead, and the lines the authors draw for these beads give
1.02 / 0.99 / 1.01 and appear to be drawn through the calculated `u_mf`. Verification found the caveat
buried in two files and absent from `README.md` entirely.

`A3.5` first called the film temperature a convention that neither part states. Part I
states it (folio 146, under eq. 16: "dry air at the arithmetic average temperature"), and
the printed Reynolds column confirms it (w = 0.4996). Table 3 prints no Reynolds column
and is a held-out test of that law, 81 K beyond the fit range.

**Two defect classes went into the playbooks from these two cases** (see the
commits): *settle an ambiguous glyph by arithmetic, never by pixel shape* —
A3.5's damaged digit was argued to `10.6` from the shape of its white counter
and is `10.0`, forced by the fact that Table 4's two Nusselt columns share one
measured rate so neighbouring rows bracket it, and confirmed by ink width; and
*check every claim about what the authors did or did not do* — the same page
said seven times that they tested their intercept "without noticing", when
folio 173 prints "Data for mass transfer show a steeper slope and a lower
intercept" and names the same cause. Both corrections came out of adversarial
verification, and the glyph error moved every affected metric by under the
agreement checker's 5 % tolerance, so nothing automated would have caught it.

Built one case start to finish under the maintainer's 2026-08-07 serial rule
(builder → verifier → fixer → integrate → push, no parallel agents). Two things
worth carrying forward. **Rebuilding from source beat inheriting the abandoned
script**: the builder deleted the dead wave's partial work and re-transcribed
every digit, and the verifier then found *zero* transcription errors across 41
table rows — so give the next four cases the same instruction. And
**verification changed the page's conclusion rather than polishing it**: the
claimed factor-2 safety margin turned out to rest on a measurement that does not
exist (p. 313 derives the energies *from* c, so footnote 16 cannot be inverted to
measure its own prefactor), and applying the paper's own real inconsistency
instead — catalyst 954's N₂ appearing twice, fitted c = 156.7 vs calculated
c = 350.4, factor 2.2359 — breaks section 7 outright at 7 of 12 rows. The page
now reports that failure. A declared blind spot that was a **powerless check**
(aimed at a maximum over all c, which no change to c can move) was relabelled
structural and now supports nothing.

### Added 2026-08-05 to 08-06 — eighteen pages

| Page | What it shows | Headline |
|---|---|---|
| `A2.6` Gunn dispersion | Pe → 2 is a property of the sphere *fit*, not the model | cylinders give 1.70 and 1.17; the published outlet metric was 11.4 % low, caught by a second route |
| `A2.8` Zwietering | Tables 1 and 2 have their conversion bodies **interchanged** | proved from the paper's own closed forms + its own p. 12 prose; 52 held-out numbers, zero fitted |
| `A3.1` Whitman two-film | His own "confirmation" does not test the two-film structure | deleting the liquid film moves the prediction *closer* (+0.054 %); headline was floating-point round-off, now analytic |
| `A3.3` Danckwerts renewal | The √D exponent is not testable from this paper | both fits have zero residual **by construction**; a real test needs a factor 1.53 in D |
| `A3.6` Calderbank–Moo-Young | Three misprints proved in the F2.3 order | eq. (6) cannot produce eq. (7); citation read past a text layer claiming "1981, vol 19" |
| `A3.7` van 't Riet | Eqs. 8/9 **originate** in this review; the ionic `v_s` term can be deleted for 26 %, inside the review's own 20-40 % accuracy | the fixer's diameter-for-height bug became the page's best break row |
| `A3.8` Onda | A structural ceiling (2/3, 0.800) that two of his own six exponents violate | thirteen of the fourteen constants verified across two separate typesettings in the same PDF |
| `A3.12` Yagi–Kunii | "Two independent tabulations" were one reading — 0.000000 % thrice | γ is identifiable after all; figure review still owed (see decisions page) |
| `A3.15` Graetz 1882 | His 3-constant calibration cannot fail; computing the constants breaks it | the three fitted runs then differ by 15.6 % between the lowest and the highest flow, 6.5σ on the widest error budget; among the runs never fitted the spread rests on the lowest head, with two consistent runs. The cause is open |
| `A4.5` Fuller–Schettler–Giddings | The held-out test the authors said was impossible: LOO +31 % | text layer silently altered 24 of 340 digits; φ′ impossible as printed |
| `A4.6` Chapman–Enskog | 3.65 % is a joint statement about theory *and* parameter provenance | same theory: 4.13 % (viscosity-fit constants) vs 10.23 % (virial) |
| `B1.7` Mears criteria | Passing three criteria at once still admits **11.15 %** | every extremum root-found after two rounds of grid-limited numbers |
| `B2.2` Froment–Bischoff coking | The profile diagnostic gets an amplitude; 3 printed claims corrected | Voorhies exponents 0.38 to 0.7 not reached by parallel-exponential (at least 1) while the coking reaction is not deactivated; all five passed when it is |
| `B3.2` Grain model | The quasi-steady model is **exactly integrable** (not in the paper), by a published transformation: Problem 4.2 of Froment, De Wilde and Bischoff (2011) | E.P./ℓ = √(6X(θ)), lag Δ = 1/4 + g/30; diffuse zone 0.295 cm from printed constants |
| `C1.1` LHHW (Hougen & Watson) | A worksheet slip in the printed tables diagnosed: one corrupted Σ(R·p_S) behind 8 rows | ±8.44 % is 16.9 % in rate space; d vs h not separated: the two forms are close and the scatter of the 40 runs hides the difference |
| `C1.3` Mars–van Krevelen | **Every tabulated number is SO₂**; the aromatic rate constants are in figures only | the authors' own discussion disclaims mechanistic proof; converter split 23.6:76.4 vs 23:77 |
| `C2.10` Froment o-xylene | Hot spots reproduced; the padded bracket unpadded | 2-D runaway 0.008 °C *outside* the paper's bracket — reported, not padded; covers `D3.4` |
| `H1.9` M–S membrane mixture | At the review's diffusivity ratio the data favour finite exchange; neither model agrees with them | Funke mixture +4.3 %, but his pure components 5.7× out; Bakker 1.28× and 3.4×; without exchange terms 31× and 11× low |

### Added 2026-08-02 to 08-03 — six pages

| Page | What it shows | Validation |
|---|---|---|
| `A1.5` Richardson–Zaki | `u/u_t = ε^n` is not what the paper writes; the wall term is the result | 66 slopes off 600 dpi renders, 5 printed errors found; eq. (34) **is** its window's mean, 2.390000 vs printed 2.39 |
| `A1.6` Wen & Yu u_mf | Where 33.7 and 0.0408 come from, and what they cost | Held out against Geldart's 21 velocities: −17.4 %; at *his* voidage the reference balance is +58 % — worse than what it judges |
| `A2.5` Edwards–Richardson | How much of a fitted dispersion coefficient is the grid | **experimental** — 55 points digitised by computing and *erasing* the printed curve; null baseline 30.3 % |
| `A1.8` Gas–solid drag closures | Two closures agreeing in both limits and not in between | Factor **1.73** at Re_m = 4.09 where the limits are 1.192 and 0.957 |
| `A4.7` Zeolite micropore M–S | Which diffusivity is constant under weak and under strong confinement | 7 printed targets, worst 0.78 %; three more do not follow from eq. (23), because the review halves D_z in its running text; its CH₄ example confirms the factor of two out of sample |
| `B1.2` Aris (repair) | No rescaled modulus explains Table 1's two cells | 0.197 needs Λ×0.961, 0.100 needs ×0.974 — two slips, and the page says it is an inference |

### Added 2026-07-31 to 08-02 — twenty pages

| Page | What it shows | Validation |
|---|---|---|
| `A4.2` Maxwell–Stefan vs Fick | Two bookkeepings of one physics; the scalar closure fails *structurally* | MS invariant to species ordering to 3.9e-16 where Wilke moves 1.44–4.31 mole % |
| `J3.5` SPM / SPMe | Asymptotic reductions of `J3.4`, and what their slope test resolves | Tables II+III 21/21; the exponent drifts 2.07→2.70, stated as a window |
| `H1.4` Itoh Pd membrane reactor | Conversion past equilibrium — and how little the measurement tests | Stated 99.7 %; **45 % low on 1−X**, the quantity that varies |
| `F1.3` Wilkinson holdup | A correlation whose one pressure term fails | 6.8 decades low at helium — the authors' own published finding |
| `E1.2` Davidson bubble | Eqs. 9 and 10 are one flow field read twice | The printed 4.5 recovered to 1.1e-6, never an input |
| `B1.6` Prater relation | An identity, and the two ways it breaks | Defect-sensitivity table; film and Le ≠ 1 breakdowns |
| `J3.1` Butler–Volmer | The law, and where each limit stops being safe | Eq. 17 collapses to the separately-printed Eq. 30, factor for factor |
| `B1.4` Weisz–Prater criterion | The inverse problem: what an observed rate can tell you | Non-uniqueness *inside* the safe band: one Φ below 1 can fit steady states whose η differ by a factor 100.7 |
| `H1.1` Sieverts permeation | The half-power law in its own right | α_H derived, not quoted; Figure 1's printed bore breaks the circularity |
| `A4.4` Knudsen / Bosanquet | Bosanquet is exact under Knudsen control, worst under bulk | `D_Bos/D₁ = 1 + (ρ−1)x₁/(1+Kn)`, re-derived independently |
| `D2.1` Barkelew diagram | One chart in two groups | the reduction to N and S is exact under the chart's conditions; only the hot spot at the critical point drifts, τ_m 1.2879→1.1622 over S = 4–200, Richardson-extrapolated |
| `A4.3` Dusty gas model | The n-component form and the viscous term | Wall term proved to make [B] invertible; viscous flow lowers the centre pressure by at most 0.64 % in pores of 1 nm to 100 µm (hydrogen at 1 atm) |
| `A1.1` Ergun | Four correlations on the data in Ergun's Figure 7 | **experimental** — k₁ = 151.9, k₂ = 1.697 vs his 150 and 1.75 |
| `G1.7` Wammes–Westerterp | High-pressure trickle-bed hydrodynamics | **experimental** — 2.9 % holdup vs the paper's own 8 % |
| `F3.5` CO₂–amine absorption | A reconstruction, with the evidence against it reported too | J_u within 3.8 %; the desorption case argues against the scalar on K_c2 only: the printed constants meet both desorption numbers but miss the bulk CO₂ |
| `G1.8` Trickle-bed partial wetting | The legend is offset one row against the curves | Separability forces the spacing; three curves land on printed values |
| `A2.1` Danckwerts BCs (covers `A2.2`) | The canonical outward-normal case | Closed form at order 2.00; the outlet trap is *undetectable* |
| `A1.7` Geldart classification | The boundaries, and what his own table says | **experimental** — but a null predictor scores 19/21, so 2-of-3 is the claim |
| `A3.4` Wakao–Funazkri | The correlation, and what the figure can and cannot settle | α = 1.100 with β fixed; the free fit is estimator-dependent |
| `B1.2` Aris shape modulus | The general case Aris called "excessively difficult" | 14 shapes; the sphere is **not** the floor — the cube lies 3.7 % below |

Also corrected on already-published pages: `F1.4`'s mis-quoted measured band,
`A4.2`'s provenance overclaim, and a dense-Jacobian trap on `B1.1`, `B1.6` and
`F3.1` (6.3× and 2.8× runtime, answers bit-identical).

Eight of these came from the **reprint route** — the origin paper unreachable, a
paper on disk printing it in full with attribution. See `reference_read_from` and
`origin_not_consulted` in [`AGENTS.md`](../AGENTS.md).

| Page | What it shows | Validation |
|---|---|---|
| `A4.9` Duncan–Toor ternary diffusion | Osmotic → uphill → diffusion barrier | **experimental** — 0.59 mole % vs the paper's own 0.45%, 28 digitised points |
| `C2.1` Xu–Froment steam reforming | The most-used SMR kinetics, against the runs they were fitted to | **experimental** — 0.0017 in conversion (2.7%) over 61 digitised points, nothing fitted |
| `B1.1`+`B1.5` Thiele + Weisz–Hicks | η(φ), and 3 steady states at one φ | 2.2e-4 vs exact; both methods agree on all three branches |
| `D2.2` Van Welsenaere–Froment runaway | Two criteria for the runaway boundary, swept over the operating plane | 0.054% over all 30 numbers in their Section 6; two independent methods agree to 0.18% |
| `F3.1` Hatta regimes | Enhancement factor, 3 regimes | 6.3e-3 vs exact; VKH good to 2.1%, DeCoursey to 8.7% |
| `A2.3` Taylor–Aris dispersion | Homogenisation closure, and when the lumped coefficient becomes defensible | 1.0e-4 vs Eq. 25 at n_r=200, O(h²); Taylor's own capillary run to 0.04% |
| `J1.5` Linear driving force | What the linear-driving-force constant actually is | 6.5e-5 vs the exact series at n_r=400 |
| `F1.4` Krishna–Ellenberger holdup | A correlation with no fluid property in it, against the figure it was fitted to | **experimental** — 13.8% mean deviation, +2.8% bias over 63 digitised points |
| `H1.7` Wijmans–Baker solution–diffusion | Two constants predict the third — and the figure cannot test the prediction | **experimental** — A and B fitted to 8 points, rejection predicted for the other 4 |
| `B3.1` Yagi–Kunii shrinking core | The one equation all three textbook regimes come from, plus a map of where they are safe | 6.9e-16 against an independent derivation; all three limits to 2.4e-8 |
| `F2.3` Maretto–Krishna FT slurry column | Plug-flow large bubbles over a well-mixed slurry, and two printed constants that stop it working | **experimental** holdup — 5–6% over 79 points; conversions 93.1/63.8% vs the paper's 96/63% |

Status counts live in `models.yaml`: 22 published, 12 planned, 2 deferred
(`H1.12`, `B1.12` — unpublished manuscripts, see the published-work-only policy
in [`blueprint.md §9`](blueprint.md#published-work-only-policy)).

**Four pages are validated against experiment** (`A4.9`, `C2.1`, `F1.4`, and
`F1.3` on `F1.4`'s dataset), plus `A2.3` against Taylor's own worked capillary
run and `H1.4` against a stated measurement — though `H1.4`'s page now says
plainly how little that comparison resolves. Everything else is tier 6 by
necessity: the source papers contain no measurements. `A3.4` is still the next
chance to move the ratio and still needs figure digitisation.

### The queue, and why it is paper-starved

266 catalogued cases as of 2026-08-03: **41 published**, 5 covered, 3 deferred,
1 unclaimed, and **216 blocked on a source PDF**. Nothing is waiting on a
maintainer decision — `standing-decisions.yaml` is empty and every parked figure
review has been answered.

That 216 is irreducible by automation, and this has now been established twice
rather than assumed. `find_papers.py` over all 266 found five open-access routes;
a targeted sweep of the 66 T0/P1 cases on 2026-08-02, with the authorised
Elsevier key, unblocked **zero** — see *Papers available* for why. Most of
section A predates DOIs entirely.

So the productive veins are the **reprint route**, cases whose origin turns out
to need no paper at all (`A1.8`), and — the largest single lever, still unspent —
**one monograph on disk** for the approved textbook-canonical class.

## Papers available

**Thirty PDFs** at `~/papers/pymrm-gallery/`, and **every one has now been
consumed by a published or parked page.** Inventory with per-file text-layer
quality is in [`pdf-findings.md`](pdf-findings.md); the catalogue-ID → filename
map is [`papers-on-disk.yaml`](papers-on-disk.yaml) and must be updated by hand
whenever a PDF arrives — automatic matching misses publisher-PII filenames, and a
mis-mapped entry asks the maintainer for a paper they already supplied (`H1.4`
was listed under `H1.9` until 2026-07-31).

**A filename is not a paper — open it before you believe it.** This has now cost
four separate errors. Two auto-resolved DOIs point at *book reviews* of the
monograph the catalogue names (`F1.6` → a one-page review of Deckwer, `F3.4` →
one of Danckwerts); `H1.9`'s recorded 1995 PII is a packed-bed carbon paper with
no membrane in it; and on 2026-08-02 an agent read
`Aris1957-shape-generalised-modulus-CES6-262-PREVIEW1P.pdf` as a scan of Aris 1957 and dispatched work on
that basis. **It is one page** — the Elsevier entitlement preview, journal page
262 — and `B1.2`'s open question is on page 265. `papers-on-disk.yaml` now
carries a loud comment saying so. New rule worth keeping: when
`catalog_reference` is a monograph, an auto-resolved *journal* DOI is likelier to
be a review of the book than the work itself.

**Do not expect the Elsevier API to unblock a pre-1995 case.** Swept across 66
T0/P1 cases on 2026-08-02 and it unblocked **zero**. The key reaches the text,
but `content/object/pii` returns no page images and the PDF endpoint returns a
one-page preview, so **there is nothing to render at 600 dpi** — and the text
drops decimal points on every scan through 1991 (Robeson's Table 2 comes back as
`2 6 2 89 3 3 3 46 3 64 3 8`). Correcting an earlier caveat: **1995 is not
"post-scan era" either** — that PII corrupts species labels and omits its Table 4
entirely. Krishna & Baur 2003 *is* born-digital and clean, which is why it
sources `A4.7`. The ranked, publisher-batched request list is in
[`source-sweep-2026-08-02.md`](source-sweep-2026-08-02.md).

Three arrived during the 2026-07-31 sweep: `Marquis_2019…` (`J3.5`, gold OA from
IOP), `Bosch1989-CO2-absorption-promoted-carbonate-CES44-2735.pdf` and `Wammes1991-high-pressure-trickle-bed-hydrodynamics-CET14-406.pdf` (both from the University of Twente repository).
Note both of the latter were **auto-resolved to the wrong citation** and the
builders' identity checks caught it — `F3.5` is Bosch et al. 1989, not the
catalogue's Versteeg & van Swaaij 1988; `G1.7` is the Chem. Eng. Technol. paper,
not the CES one. Always verify identity before building.

## Elsevier full text — use this instead of OCR

An institutional API key is stored at **`~/.config/elsevier/apikey`** (mode 600,
outside the repo; `.gitignore` blocks credential filenames — never commit it).

The **DOI endpoint 404s** on older Chemical Engineering Science articles because
their DOIs contain parentheses. **Use the PII endpoint**, and note the PII is
recoverable straight from the ScienceDirect filename:
`1-s2.0-`**`0009250970850734`**`-main.pdf`.

```bash
K=$(cat ~/.config/elsevier/apikey)
curl -sS -H "X-ELS-APIKey: $K" -H "Accept: text/plain" \
  "https://api.elsevier.com/content/article/pii/0009250970850734"
```

Verified working on Van Welsenaere & Froment (47 kB) and Wakao & Funazkri
(45 kB) — both of which had the *worst* local OCR of the set.

**Correction, 2026-07-26 — do not trust the API text for numbers.** An earlier
version of this file claimed the API "returns properly encoded text, so
exponents and subscripts survive". That is wrong for pre-1980 scans. What comes
back is the *publisher's* OCR of the same scan, and on Van Welsenaere & Froment
it drops decimal points wholesale:

| API text | Truth (600 dpi page image) |
|---|---|
| `R = 00125 m` | *R* = 0.0125 m |
| `M = 2948 kg/kmole` | *M* = 29.48 kg/kmole |
| `(p°),,, = 001353 atm` | (*p*⁰)ₗ = 0.01353 atm |
| `b = 19837` | *b* = 19.837 |
| `t,„ = 21 -818` | *t*ₘ = 21.818 |

The 1970 typesetting uses a mid-dot decimal separator, which the OCR discards.
So the API is excellent for **prose** — section structure, what each figure
shows, which assumptions are stated — and useless for **parameters**. Read
those from a 600 dpi page render, the same as for a Wiley scan. Treat any
integer with an implausible magnitude as a lost decimal point and go to the
image; never "fix" it by inference.

**Other limits:** Elsevier only. Xu & Froment and Krishna & Ellenberger are
Wiley and have no API route at all. And full text never yields figure data —
plots still need digitising. Be polite with request volume; this is not a
bulk-download tool.

## Extraction cost, revised

| Page | Paper | Extraction | Value |
|---|---|---|---|
| `D2.2` | Van Welsenaere & Froment | API for prose, **page image for every number** | Runaway criteria; sweep-based figures are striking |
| `A3.4` | Wakao & Funazkri | API for prose, page image for numbers | Sh–Re dataset, but likely a scatter *figure* → digitise |
| `E2.1` | Kunii & Levenspiel | good OCR (12.4k chars/page) | The canonical fluidised-bed model |
| `I1.2` | Oh & Cavendish | good OCR (9.0k) | Converter light-off, `S4`+`S7` |
| ~~`F1.4`~~ | ~~Krishna & Ellenberger~~ | ~~tables clean, holdup in figures~~ | **done 2026-07-28** |
| ~~`C2.1`~~ | ~~Xu & Froment~~ | ~~hard~~ | **done 2026-07-26** |
| ~~`D2.2`~~ | ~~Van Welsenaere & Froment~~ | ~~API + page image~~ | **done 2026-07-27** |

## Recommended next moves

**Update 2026-08-07: the big upload landed and was fully curated. 58 cases
are now dispatchable — including the canonical class, live at last: all four
textbooks are on disk with per-case E1.1 verdicts recorded in
[`papers-inventory.yaml`](papers-inventory.yaml), which is now the
authoritative per-file catalogue (identity, native ppi, text-layer quality,
supported cases; every file systematically renamed, old names mapped inside
it). T0/P1 blocked went 53 → 18. Newly buildable highlights: `A3.5` (Ranz &
Marshall, both parts, genuine at last), `E1.1` (Toomey & Johnstone), `A4.1`
(Wilke 1950, correct at the third attempt), `A2.4`, `A3.2`, `C1.5`, `A4.8`,
`F3.2`, `J4.1`, `J4.6`, `D1.1`–`D1.5` (source question answered by
Froment/De Wilde/Bischoff §11.5–11.9; the maintainer's scope decision on
D1.x is still open), the ACS/Wiley singles (`J1.1` Langmuir, `J1.3` BET,
`J1.4` IAST, `B3.3`, `G1.1`, `I1.3`, `J4.2`, `J4.4`, `J5.3`, `H1.8` Robeson
2008) and the Elsevier set (`D2.4`, `J1.10`, `J2.1`, `J2.3`).
Dispatch per [`playbooks/coordinator.md`](playbooks/coordinator.md) — playbook
prompts, model tiers, and ONE CASE AT A TIME (see the 2026-08-07 note below;
the "one wave of 4–6" rule this paragraph used to end with was retired that
day). `A3.5`, `E1.1`, `A4.1`, `A2.4` and `J1.3` are now published, and the
2026-08-08 session added `J1.1`, `J1.4`, `B1.3`, `C1.2` and `B2.1` — the
adsorption trio and the modulus quartet are both complete. Still avoid
`D1.1`–`D1.5`: the maintainer's scope decision is open.

**UPDATED 2026-08-15, AND THIS IS THE LIVE PARAGRAPH — READ IT FIRST.** The
nine buildable T0/P1 cases whose source was on disk are ALL PUBLISHED (`B3.3`,
`J4.6`, `J4.1`, `J4.2`, `J4.4`, `J5.3`, `F3.2`, `G1.1`, `I1.3`; see the
2026-08-13/15 section). **There is no unblocked T0/P1 case left with a source on
disk**, on any model. What remains, in the order a fresh session should consider
it:

1. ~~**`D1.1`** the fixed-bed ladder~~ — **PUBLISHED 2026-08-18**, covering
   `D1.2`–`D1.5`; see the 2026-08-17/18 section above for the result and for
   the three-send-back lesson. **The only decision still open is `J2.3`**
   (Nyvlt, figure-only), on the dashboard and non-blocking.
2. **The Fable reserve**, unchanged and untouched by this batch: `D2.4`
   (Uppal–Ray–Poore, squarely in the deterministic-metrics trap), `J2.1`
   (Hulburt & Katz, prove-the-printed-structure, heavy symbolic adjudication),
   `C1.5` (E1.1 target unpinned across five books — the scope adjudication IS
   the case), `A4.8` (its `on_disk` points at Taylor & Krishna but the Carty &
   Schrodt experiment the case is FOR is not on disk; likely a needs-paper flip,
   decide before building).
3. **35 `unclaimed` cases outside the pool.** Most are T1+ or lack a source.
   Before dispatching any of them, run the pre-dispatch check that earned its
   keep nine times this week: confirm the file on disk, confirm what it actually
   prints (tables vs figures vs constants in figure legends), and **check the
   case yaml's claims against the paper rather than restating them** — four of
   this batch's yaml lines were wrong and reached a dispatch.
4. **A standing chore, if a session wants a cheap win:** three published pages
   still print a wall-clock duration into a committed notebook (`A3.3`, `A4.6`,
   `I1.2` — recorded 2026-08-09, fixed on none of them), which dirties the tree
   on every re-execution. `J1.10`'s builder removed one; the fix is one line.

The historical model-split list, with outcomes:

1. ~~**`J1.10`** van Deemter~~ — **PUBLISHED 2026-08-09.** Its inventory line
   was wrong (four tables, not two; the plate height is in 3 and 4) and the
   error reached the dispatch — see carry-forward 1 above.
2. ~~**`A3.2`** Higbie penetration~~ — **PUBLISHED 2026-08-09**, and the first
   canonical-source page built under the textbook decision. The E1.1 target was
   **pinned on disk before dispatch** (`e1_1_target_pinned` in
   `queue_cases/A3.2.yaml`): BSL §18.5 is the target, Froment §6.4 is a
   cross-check for constants only, and the page does not adjudicate between the
   two books' scopes. **Do that for every future canonical-class case** — it
   costs one edit and it is what `C1.5` is parked for the absence of. The
   original note is kept below because its reasoning is the template.
   **CORRECTED 2026-08-09: there is no Higbie
   1935 scan on disk.** Earlier notes here said "1935 scan: crops for numbers",
   which is wrong and would have misled a dispatch the way the `A4.1` inventory
   line did. `queue_cases/A3.2.yaml`'s `paper.on_disk` points at
   `BOOK-BirdStewartLightfoot-2002-transport-phenomena-2ed.pdf`, and `ls
   ~/papers/pymrm-gallery/ | grep -i higbie` returns nothing. This is therefore
   a **canonical-source case** under the standing decision answered YES on
   2026-08-02 (`textbook-canonical-sources`): buildable without the original
   paper, provided the page names what the model was read from. Two files pass
   E1.1 for it in `papers-inventory.yaml` — BSL Ch. 6 and
   Froment/De Wilde/Bischoff — so use `reference_read_from` for Trans. AIChE
   31, 365 (1935) and say plainly that the 1935 original was not consulted.
   The `text_layer` note in the case yaml (vector/tensor notation destroyed,
   "[V x v]" for the curl; numbers off 300 dpi crops) applies to BSL, not to a
   1935 scan. Decide the E1.1 target deliberately — `C1.5` is in the Fable
   reserve precisely because an unpinned target across several books IS the
   case, and A3.2 should not repeat it by accident.
3. **`J2.3`** Nyvlt — **DEMOTED, and do not dispatch it as a data-comparison
   page.** The owed render is done and settled the question the wrong way:
   the paper is **figure-only**. No table anywhere in its seven text pages;
   the metastable-zone-width data are plotted points on log-log Figs. 2–5 and
   the fitted k and m per substance appear only as scatter (Figs. 6–10) — the
   paper says its own 25-substance dataset "were treated by the method of
   least squares", results shown, never printed. So the catalogued route needs
   load-bearing digitisation and stalls at the review gate (the `A3.14`
   precedent; `A3.12`'s owed figure review is already open). An honest
   alternative is recorded in the case yaml — prove the printed eq. (12)–(16)
   chain whose slope IS the nucleation order m, then measure what the paper's
   own three-cooling-rate design can resolve — but it is no longer the small
   S1 this note originally assumed. **Scope decision needed before building.**

`B2.3`'s render is worth recording for anyone re-reading its yaml: the paper
prints **no experimental data at all** (no table; digit density 70–112 per
page, entirely equation numbers; Figs. 2–6 schematic). Its `what_it_carries`
had over-read an OCR-damaged abstract — "experimental detrrmination of the
ordrrs" means *how to determine*, and the title's own word is "Experimental
SEARCH". The discriminability route its yaml pre-designed was therefore the
only route, which is exactly how the page was built. Corrected in place.

Then a **reserve for a
Fable session**: `D2.4` (Uppal–Ray–Poore bifurcation/continuation work,
squarely in the deterministic-metrics trap), `J2.1` (Hulburt & Katz,
theory-only PBE origin — a J1.4-style prove-the-printed-structure page,
heavy symbolic adjudication), `C1.5` (the E1.1 target is unpinned across
five books — scope adjudication is the case), and `A4.8` (its `on_disk`
points at Taylor & Krishna, but the Carty & Schrodt experiment the case is
FOR is not on disk — likely a needs-paper flip, decide before building).

**2026-08-07, THE SERIAL REGIME — read this before dispatching anything.** The
day began with five builders in parallel and ended with five pages published,
and the two halves are the argument for the rule now at the top of
[`playbooks/coordinator.md`](playbooks/coordinator.md).

*Morning.* `A3.5`, `E1.1`, `A4.1`, `A2.4` and `J1.3` were dispatched
concurrently. All five were killed mid-task by the same account-level API
session limit — not by anything about the cases. Nothing published; five cases
left holding unverified half-built scripts, two with notebooks staler than their
own build scripts. **The lean playbooks had cut cost per dispatch, but the limit
is on usage RATE**, so N parallel builders burn N× as fast and one limit hit
destroys N cases instead of one.

*Afternoon, at the maintainer's instruction: one case at a time, start to
finish.* All five rebuilt, verified, fixed, integrated and pushed
individually — `J1.3`, `A3.5`, `E1.1`, `A4.1`, `A2.4`, in that order. Serial
work is not cheaper per page (~1M subagent tokens each, builder + verifier +
fixer); it caps the blast radius at one case, and a case committed can never be
lost to a limit.

**Rebuilding from source beat inheriting the abandoned scripts, every time.**
Each of the five builders deleted the dead wave's work and re-read every digit.
The independent re-reads then disagreed with the abandoned transcriptions on
`A3.5` (a digit that moved a headline), `E1.1` (filled-in cells that are
actually over-struck) and `A2.4` (two defects the stale `agreement.json` could
not have known about). Give any future inherited partial the same treatment.

**Every one of the five needed fixes after verification, and on three the
verification changed the page's conclusion rather than polishing it** — `J1.3`'s
factor-2 safety margin rested on a measurement that does not exist, `A3.5` said
seven times that authors "did not notice" something they print, and `A2.4` said
six times that a chapter prints no rule it does in fact print. Two defect classes
went into the playbooks as a result (glyphs settled by arithmetic; negative
claims about a source need a search you can describe), and `A4.1` produced a
third improvement — a **coverage map that builds itself** from each break
table's measured movers, so a metric can no longer name a row that cannot move
it. `A2.4` adopted the same mechanism.

**Fixers overruled verifiers with measurements five times across the day**, and
in `A2.4`'s case proved a bound the verifier had only sampled. That is working
as intended: the playbook tells fixers to argue with numbers.

Staged partials remain **uncommitted** by standing convention: staging under
`queue_cases/*/page/` is untracked for all but seven early cases (`A1.1`,
`A3.4`, `B1.2`, `E2.1`, `I1.2`, `J3.4`, `J4.8`), with published content living
in `pages/`. That is why `git add -A` is banned here.


Prior halt note (2026-08-06, superseded counts): The loop that works: dispatch a builder per case →
adversarial verifier on every ready page → fix (inline for wording, a fixer
agent for anything touching numbers) → integrate with
`scripts/splice_entry.py` (read its docstring first) → check_metadata →
run_pages --changed → check_agreement → pull --rebase → push. Keep ~5 agents
live; park blocked cases with a `resume:` block, never wait.

1. **The dispatchable queue, by tier** (status `unclaimed` in `queue_cases/`):
   T0/P1 `B1.3`, `B2.1` (Voorhies — `B2.2` deliberately left it the empirical
   rival's own page), `B2.3`, `C1.2`, `C2.3` (ammonia; the on-disk file carries
   another file's title — identity is settled by the ACS download stamp, see
   pdf-findings), `D3.2`; T1/P1 `B3.4`, `B3.5`, `B3.9`, `C2.4`, `D3.3`; then
   the A3 packing/heat-transfer cluster (`A3.9`–`A3.14`, note `A3.14` is
   figure-only and will stall at the review gate; `A3.13`'s documents lack the
   radiation term the case name promises — build the core, name the gap),
   `A2.9` (both parts on disk), `A2.7`, and the T2/T3 tail (`A1.9` has zero
   text layer — rasterise everything).
2. **Open maintainer items** (also on the decisions dashboard): `A3.12`'s owed
   figure review (two digitisations of the authors' own computed curves,
   load-bearing, unreviewed); the `D1.1`–`D1.5` scope decision
   (structure codes, not citations — decision page linked from the dashboard);
   **NEW 2026-08-09 — the `structures: []` precedent.** `H1.8` is the first
   published page with an empty `structures` list and an empty `pymrm_api`:
   it is a correlation audit with no PDE, no grid and no pymrm operator, and
   its *PyMRM implementation* section says exactly that rather than
   manufacturing a model. Both verifiers judged this honest rather than
   evasive, and `check_metadata.py` does not constrain `structures` contents
   (nothing in the site build reads it), so it is safe — but it is a
   precedent about what the gallery is *for*, and the pass-1 verifier's view,
   which the coordinator shares, is that it should be set deliberately rather
   than by default. Several queued cases (the empirical-correlation ones) will
   land in the same shape. **Decision wanted: are operator-free audit pages in
   scope, and if so should they be marked as such?**
   **NEW 2026-08-09 — `J2.3` scope**, see the demotion in Recommended next
   moves above: figure-only, so the catalogued route needs load-bearing
   digitisation. Build the structure-only version, digitise and send the
   overlays for review, or defer?
   the curated paper ask in [`papers-requested.yaml`](papers-requested.yaml)
   (the canonical class is LIVE as of 2026-08-05/06 — four monographs on disk,
   per-case verdicts in `papers-inventory.yaml`; then the ACS/Wiley/Elsevier
   batches; `C2.5` by title, not DOI).
   **A chain of tanks needs `{"outflow": True}` at its exit.** The tank count of
   `A2.4` is a physical parameter, not a mesh parameter, and a stirred tank
   discharges its own contents. The zero-gradient condition makes
   `construct_convflux_upwind` reconstruct the exit face to second order as
   `(9 C_N − C_{N−1})/8`: correct for a discretised PDE, a *modelling* error here.
   It costs 5.9 % of the outlet concentration at N = 2 and 3.8 % at N = 4 (first
   order, k t̄ = 2), decaying as N^−0.87, which looks like ordinary discretisation
   error unless you know to look. `A2.4` also builds the same exit by hand and
   shows that the two are the same operator.
3. **Dashboards**: regenerate with `python scripts/dashboards.py` (never
   commit base64 payloads) and republish to the maintainer's two existing
   artifact URLs — they are pinned in the session-start prompt and in
   [`papers-requested.yaml`](papers-requested.yaml)'s history; minting new URLs
   loses the maintainer's bookmarks.
4. **Reprint route and no-paper-needed closures still pay**: `A3.1`-style
   verbatim reprints, and `A1.8`-style discoveries that the origin was never
   published. Check the reference list of what is on disk before adding to the
   request pile.

### When a printed constant is wrong, prove it from the paper's own results

`F2.3` needed two corrections before it would run, and the method for
establishing them generalises.

Eq. 2's rate prefactor is printed as 8.8533e3 mol/(s kg_cat bar²), which gives an
intrinsic rate 10⁶ larger than any cobalt catalyst. Eq. 1's rate is labelled
`R_CO+H2` but behaves as a CO rate. Neither could be fixed by fitting — that would
have made the whole comparison circular.

**What made the diagnosis safe was establishing chemical control first.** The
paper reports that a 10-fold rise or 3-fold fall in kLa is negligible; reproducing
that *before* touching the kinetics proves the mass-transfer correlations are not
free to absorb a rate error. Only then does the conversion comparison isolate the
kinetics, so each correction becomes a discrete choice between stated
alternatives — 10³ vs 10⁻³, syngas vs CO — with the paper's own reported
conversions selecting between them. The page prints the alternatives and what each
gives.

*Order matters: pin down what is NOT free before claiming a constant is wrong.*

Two pymrm traps recorded on that page, both silent failures:

- A convection outlet left as `None` makes the matrix **singular**, and a
  rank-deficient solve still returns a plausible-looking profile.
- With varying velocity, discretise `d(Uc)/dz` as the divergence of the flux.
  `U dc/dz` loses the gas contraction — 65 % of the volumetric flow here.

### The check that cannot fail — the defect the verifier exists to catch

**Read this before writing a validation cell.** On 2026-07-31 six pages went
through adversarial verification and *four* carried the same defect, in different
disguises. It is now the most common finding in this repository, it always looks
like the page's strongest evidence, and inspection never catches it.

The shape: two routes to a quantity are compared, they agree to machine
precision, and the agreement is **algebraically guaranteed**, so the check has no
power against the error class it is presented as guarding.

- `A4.2` compared Maxwell–Stefan against generalized Fick at **8.9e-16**. Both
  called the same `build_b`; one solved the 2×2, the other wrote out its
  adjugate. A dropped sign inside `build_b` moved both together and the metric
  still read machine precision. Replaced by the n×n friction system, which never
  forms [B] — that one agrees to 7.8e-16 and *can* fail.
- `F3.5` reported electroneutrality at 2.8e-11 and charge flux at 1.1e-9. All
  charged species share one diffusivity, the reactions conserve charge and both
  boundaries are Dirichlet: those residuals cannot be anything else.
- `F1.3` "recovered" a printed exponent 0.757 as 0.7566 — from a function
  containing `**0.757`. Substituting 0.657 recovers 0.6557. It was claimed in
  five places as the defence against a mis-read exponent.
- `J3.5` claimed a slope test resolved four correction terms; deleting one of
  them entirely changed the answer by 0.02 %.

**`B1.6` is the worked example, because there the break test was actually run.**
Its identity residual ε held at ~1e-11 across 324 solves. Injecting defects showed
what that number is blind to:

| injected defect | result | ε |
|---|---|---|
| `maxfev=1`, Newton residual 18 | centre y = **2.12** (impossible, y > 1) | 8.5e-12 |
| sphere solved with `nu = 0` | η **57 % wrong** | 4.7e-12 |
| `n_u = 3` | η **37 % wrong** | 2.4e-15 (*better* than at 200) |
| garbage 5-node mesh in the "independent" `solve_bvp` route | — | 2.0e-11 |

So ε could not see an unconverged solve, a wrong geometry, a wrong grid, or a
garbage mesh — and the page claimed all four. The geometry claim was impossible by
construction: one `construct_div` serves both fields, so geometry cancels out of
the invariant identically. The independent discretisation was not independent
*for this quantity*: `w = θ + βy` is a closed linear subsystem that scipy
inherits exactly.

What ε *does* catch, measured the same way: a source-sign error → 0.42, a 1 %
source-scale error → exactly 1.0e-02, a boundary-condition-type mismatch → 0.16,
an inconsistent rate state → 0.54. That is a real and useful check — it detects an
inconsistency between the two source terms or the two boundary conditions, and
nothing else. **The fix was never to delete the check; it was to say what it
tests.** Publishing the sensitivity table is strictly better than publishing the
residual alone.

**A powerless check hides a second failure: nobody notices the reference is
broken.** Fixing `B1.6` turned up something the verifier had not reached — **6 of
the 12 `solve_bvp` collocation runs never reached their own tolerance**
(`status = 1`, rms residual up to 4.0e-01), and the reported "worst 2.6e-13" came
from one of the failed ones. The invariant was satisfied by a solution that was
not a solution. Adding the check that *can* fail — pymrm profiles against
collocation profiles — both converged at order 2.00 on the good references and
stalled at 9.3e-05 with order −0.00 on the bad one, flagging it immediately.
**Assert your reference solver converged; do not infer it from an identity.**

**Two pages carried a code comment that asserted a sensitivity the check did not
have** (`B1.6`, `E1.2` — "a wrong nu or a mis-signed boundary flux breaks it
immediately"; measured, it moves for neither). The comment gets written when the
check is conceived, the check weakens as the code evolves, and nobody re-runs the
claim. **A comment claiming sensitivity is a claim, and needs the same break test
as the number.**

Three questions to ask of every agreement number, before it goes on a page:

1. **Do the two routes share code?** Same assembly, same operator, same
   parameter dict — then you are testing arithmetic, not physics.
2. **Deliberately break something the check should catch** — wrong `nu`, a
   flipped sign, a mismatched boundary condition — and confirm the number
   *moves*. If it does not, the check is decoration. This is cheap and it is the
   only reliable test.
3. **Is the identity structural?** Conservation residuals are often exact by
   construction. Say what the check confirms (bookkeeping, an implementation
   port) rather than implying it confirms the model.

A check that cannot fail is not evidence, and presenting one as evidence is the
kind of quiet overclaim that costs more credibility than a missing page. Keeping
it is fine — label it for what it is, as `A4.2` now does ("algebraic identity …
cannot detect an error inside [B]").

**The sibling defect: prose numbers drift from code output.** Four pages in the
same batch printed a number in markdown that the notebook contradicted two cells
above — 30 % against 104.8 %, "twenty" against 21, "15–20 %" against 8.4–21.4 %,
"6 to 14 Newton iterations" against 6–27. Interpolate computed values into the
prose instead of typing them, and before reporting `ready`, re-read every
markdown number against what the cells actually print.

### The reprint route: what it has produced, and where it stops

Every paper on disk is consumed, and 226 cases have no reachable source — so the
only route still open is a paper on disk that prints someone *else's* result.
`AGENTS.md` states the test; this is what running it eight times taught.

**It works, and it is not marginal.** `B1.6` (Prater, via Weisz & Hicks),
`F1.3` (Wilkinson, via Krishna & Ellenberger), `E1.2` (the Davidson bubble, via
Kunii & Levenspiel), `J3.1` (Butler–Volmer, via Doyle), `B1.4` (Weisz–Prater,
via Weisz & Hicks), `H1.1` (the half-power law, via Itoh) and `A4.4` (Bosanquet,
via Krishna & Wesselingh) all came from it.

**Two verdicts bound it, and both are worth knowing before dispatching.**

- `E1.1` → **needs-paper**. Kunii & Levenspiel print the two-phase relation but
  never name, attribute or test it. A reprint that merely *contains* the equation
  cannot source a page *about* the result.
- `J3.3` → **covered**. Doyle names, attributes and tests porous electrode
  theory — the test passes comfortably — but the theory *is* J3.4's structure,
  and the two places it is open to examination are where J3.4 already spends its
  validation. Passing the reprint test does not entitle a case to a page.

So ask two questions, in order: *does the source name and use the result?* and
*does an existing page already examine it?* The second killed a case the first
had cleared.

**Check the source carries the case before dispatching, not after.** A `grep`
costs seconds. `J4.1` (Monod) was dropped from a batch because ASM1 mentions
Monod exactly once — the E1.1 failure caught at the cheapest possible moment. I
also dispatched `E1.1` on a premise that turned out false, and its builder
refuted me by reading the citation list; and briefly claimed `F3.4` before
noticing its source is a book that is not on disk.

**Expect the received attribution to be wrong.** Three of the last four cases
found the printed page contradicting the name the catalogue uses:

| case | catalogue says | the source actually says |
|---|---|---|
| `B1.4` | Weisz & Prater 1954 | "It was shown by WEISZ **[9]**" — Z. Phys. Chem. 1957 |
| `E1.2` | Davidson & Harrison | "the Davidson bubble", once, in a list of assumptions; no entry in the literature cited |
| `H1.1` | Sieverts | half-power law attributed to Bohmholdt & Wicke 1967; Sieverts & Danz cited only for C₀ |

None of these changes what the page builds — eq. (1) really is the Weisz–Prater
group — but each changes what the page may *claim*. Record the origin under
`origin_not_consulted:` (the `J3.1` form) when the source cites rather than
reprints it, and `reference_read_from:` when it genuinely reprints the result.

### The Neumann outflow extrapolates to the face — a hand-written outlet flux misses

Found on `A3.7` (2026-08-05), confirmed by its verifier and reproduced again by
its fixer. pymrm's zero-gradient outflow boundary **extrapolates the value to
the face** rather than taking the upwind cell, so a hand-written outlet flux of
the form `v·C_N` (last cell centre) disagrees with what the operator actually
transports: at n = 8 the mismatch is **8.9e-3**, falling first-order to 7.8e-5
at n = 800. A mass balance written with `v·C_N` therefore fails to close by
~1e-4 on a modest grid **and looks exactly like a physics error**. Read outlet
values through `compute_boundary_values` (or the face itself), never off the
last cell centre — the same lesson as `A2.6`'s outlet metric, which was
published 11.4 % low for reading h/2 short of the boundary.

### `NumJac(shape)` on a one-field 1-D problem builds a dense Jacobian

Found while building `B1.4`, confirmed independently, and it was live on three
published pages. The default stencil couples the **last** axis in full, so a bare
`(n,)` shape declares every cell coupled to every other:

| n | `NumJac((n,))` constructor | nnz/n² | `NumJac((n,1))` |
|---|---|---|---|
| 400 | 3.2 s | 1.0000 | 0.0005 s |
| 1600 | 70 s | 1.0000 | 0.0012 s |

Whole-page effect, answers **bit-identical** in every metric: `B1.1` 321 s → 52 s
(6.2×), `B1.6` 64 s → 22 s (2.8×). Always write the single-field layout as
`(n, 1)` so the last axis is the field axis — which is the house convention
anyway, and degrades gracefully when a second field appears.

**And do not reach for `axes_diagonals=[0]` on a 1-D shape.** `AGENTS.md` used to
say to add it "when the source term depends on neighbouring cells", with no
dimension caveat. On `ndims=1` that is *wrong*, not just wasteful: `axes_blocks`
still defaults to `[-1]`, the same axis 0, so the `[-1, 0, 1]` offsets are
reinterpreted as absolute indices n−1, 0, 1. The Jacobian comes out with no
diagonal and the solve converges to a different answer. It is only meaningful at
`ndims ≥ 2` — `NumJac((n, 1), axes_diagonals=[0])` — and only when the *source
term itself* reads neighbours; the Laplacian's coupling normally arrives
analytically through the divergence operator.

*The general lesson: a convention documented without its precondition is worse
than no convention, because agents follow it. When a rule turns out to be
dimension-dependent, say so where the rule is written.*

### A curve the tracker never saw is invisible to every check built on it

`F3.5`'s maintainer review returned two corrections — Figure 2 was missing its
top solid curve, and Figure 3's two carbonates had been fused into one. Both had
the same root cause, and the useful part is *why the extraction could not catch
it itself*.

The missing Fig. 2 curve **leaves the plot box through the top**, ending above
the highest tick, so a tracker whose read band starts at the frame never sees it.
The Fig. 3 pair converge to within one line width at the frame — a single 8 px run
where one rule is 6–7 px — so they merged. Neither failure produces a *wrong*
number; both produce a *missing* one, and nothing in the extraction complains.

**The check that would have caught it could not be written until the curves were
right.** Charge balance on the promoted solution needs the promoted carbonate of
every figure — exactly the curve that was missing. Once added, all three figures
balance to 0.20 %, and the carbonate that charge balance *demands* sits within
4.1 mol/m³ of the curve actually read. Before the correction, Fig. 2's solid bulk
was short of anion charge by a factor of **5.25** — a factor of five sitting in
plain sight, invisible because the test that would reveal it was unbuildable.

So: **before trusting a multi-curve extraction, count the curves against a
conservation law the figure must satisfy.** If the law needs a species you did
not extract, that absence is the finding. And check the frame — a curve can exit
through the top of the box, and a pair can merge at the edge where you are most
likely to read them.

Worth noting what did *not* move: the α = 0.2 identification and the scalar `s`
were unchanged, because the two mis-read curves were *promoted* carbonates, which
enter neither. A correction that changes nothing downstream is still worth
making — it is what licenses the claim that nothing downstream changed.

### An old page's errors travel into the new page that reuses it

`F1.3` lifted a sentence from the published `F1.4` — the reuse `AGENTS.md`
encourages — and its verifier, reading Fig. 6 for itself, found the band wrong at
both ends (`U_df` 0.02–0.035 m/s against a measured 0.0161/0.0230/0.0269). It had
survived `F1.4`'s own review because it reads as background prose rather than as a
result, which is exactly where a wrong number hides.

So verifying a new page audits the pages it borrows from, for free — but only if
the verifier re-reads the *source*, not the sibling page. Say so in the dispatch.
And when a finding lands on a published page, fix it there in its own commit: it
is live, and the fix is cheap.

### Two independent readings of the same paper can validate each other

`J3.4` is the pattern. Its open-circuit expression (eq. 16) was read off a 600 dpi
render; the *dashed curve on Figure 2 is that same quantity*, and had already been
digitised and maintainer-reviewed. The two agree to **3.3 mV over 237 points**
against a digitisation good to ~3 mV. Neither reading informed the other, so each
validates the other — the page-image transcription and the curve trace are
independent witnesses.

Look for this whenever a figure plots something the text also states in closed
form. It converts two separately doubtful extractions into one confident result,
and costs nothing beyond noticing the overlap.

**When the paper does not print what the model needs, invert what it does print.**
`J3.4`'s Appendix A says the conductivity "was fit to a third-order polynomial"
and gives no coefficients. Rather than guess, the agent inverted the paper's own
eqs. 28 and 29, which both contain (1/kappa + 1/sigma) — two published numbers
yielding two estimates 19 % apart, stated openly as a reconstruction. That is the
line between reconstruction and fabrication: every input traceable to something
printed.

### `G1.8` — resolved: the legend is offset by one row against the curves

*This section replaces an earlier one titled "G1.8 is blocked". Every number in
it was superseded on 2026-08-02; the old text is gone rather than annotated,
because a stale finding sitting in the handoff is how the next agent re-derives
the wrong thing.*

Herskowitz & Smith's Figure 6 reproduced for exactly one of its four curves, and
the other three missed by **1.69×, 4.14× and 2.52×** at φ = 10. The earlier
conclusion — that nothing reconciled it, that the required α_gs showed no
pattern, and that the required *f*_e correction "grows with L_m" — was wrong on
the last point (it is **non-monotone**) and wrong in framing the whole thing as
irreducible.

**Ask which L_m each drawn curve *is*, instead of how wrong the model is.**
Solving the chain for the liquid rate that puts each printed curve where it sits
gives **0.508, 2.046, 7.061, 10.18** against the legend's 0.50, 1.0, 2.0, 7.0.
Three of the four are the paper's own printed values attached to the wrong rows.
Read that way the deviations fall from +69/+314/+152 % to **+2/+2/+6 %**, and an
independent re-digitisation from scratch put them at 0.14 %, 2.35 %, 0.59 % of
the printed values.

Two lessons generalise beyond this case.

**When a model misses a family of curves, invert it.** The residuals were not
noise and not a single bad constant — they were the right answers against the
wrong labels, which only shows up if you solve for the parameter instead of
scoring the fit.

**A separable model turns a figure's own spacing into evidence.** χ = g(L_m)·h(φ)
separates, so a gap between curves in decades is log₁₀ g(L_i)/g(L_j) whatever
h(φ) is. The printed reading forces d log g/d log L_m = −1.380, −2.024, −0.725 —
not constant, so no power law, and not even monotone. The shifted reading forces
−0.690, −1.120, −2.546 against the model's −0.684, −1.122, −2.414. This needs no
fitting and survives errors in the ordinate calibration.

The maintainer was asked with the figure inlined in a private decision artifact
and four options, and chose the shift. **That is the pattern to repeat** — see
[[gallery-decision-requests-need-the-artifact]]: name the PDF, show the figure,
state the alternatives and what each changes.

Two printed defects are recorded on the page: the legend offset, and page 8's
citation of "Table 2" for the spherical solution when Table 2 holds the
pressure-drop constants and the sphere row is in Table 1.

**And one caveat the page carries:** the residual log–log slope gap does *not*
go away under the shift, because the chain factorises into an L_m prefactor times
a φ shape — all four L_m give an identical slope, so reassignment moves it by
exactly zero. It is +0.007 to +0.046 depending on the abscissa calibration, and
that abscissa is the weak axis. Unexplained, and stated as such.

### Working the catalogue with parallel agents — the operating procedure

**Never block on the maintainer.** A case that needs input is *parked*, not
waited on: write its `resume:` block, and immediately dispatch the next case.
Keep about five builders live continuously. The maintainer reads the dashboards
when they choose; do not ping them per case and do not idle.

**The loop.**

1. Pick the next case (policy below) and dispatch a builder with
   `docs/agent-brief.md`.
2. When it reports `ready`, dispatch a **verifier** on the staged page before
   publishing. Findings go back to the builder or get fixed inline.
3. Integrate: move `queue_cases/<ID>/page/` to `pages/<ID>-<slug>/`, splice the
   agent's `models_entry.yaml` into `models.yaml`, flip `meta.yaml` to
   `published`, run `check_metadata.py`, `run_pages.py --changed`,
   `check_agreement.py`, commit, push.
4. When it reports `needs-input` or `needs-paper`, it is already parked — confirm
   the `resume:` block is complete, regenerate the dashboards, republish, move on.
5. Refill to five live.

**Dispatch policy, highest first.** Throughput is set by how rarely a case needs
the maintainer, so prefer cases that will not:

1. paper on disk **and** validation likely to be a table, appendix or stated
   result rather than a figure — these run end to end with no human involvement;
2. paper on disk, figure-validated;
3. paper reachable open access (`scripts/find_papers.py --fetch`);
4. anything else — these mostly become `needs-paper`, which is fine but yields
   no page.

Never dispatch two agents onto the same case, and never onto a case whose
`covered_by` names another.

**Draining parked cases.** When answers arrive, read each entry's `resume:`
block: `established` says what not to redo, `answer_changes` says exactly what
the answer alters, `files_to_touch` says where. A parked case should never need
its extraction or its validation repeated.

**Decisions that belong to no case go in `docs/standing-decisions.yaml`.** A
per-case blocker rides along in `queue_cases/<ID>.yaml` and reaches the dashboard
from there, but a repo-wide decision — a history rewrite, a permission grant —
has nowhere to live and used to survive only by being retyped into the next
session's prompt. Entries in that file render at the top of the decisions
dashboard with their own answer boxes. Delete one when it is settled and record
what was decided here.

**Integration gotchas, all seen at least once.** `slug` and `title` in
`meta.yaml` must match `models.yaml` exactly. An `id` may already exist as
`planned` — upgrade it in place rather than appending, or `check_metadata`
reports a duplicate. New dependencies must reach `requirements.txt` or CI breaks
on the next machine (`sympy` for `J4.8`).

**NEVER `git add -A` after an agent has run.** Review overlays are drawn on the
source page image, so they *are* the copyrighted figure; three reached this
public repo before being caught. `queue_cases/*/review/*.png` is git-ignored now,
but look at what you are staging.

**And check what *generated* files inline, not just what agents write.** The
git-ignore on the PNGs was not enough. `docs/dashboards/needs-input.html` is
tracked, and `scripts/dashboards.py` inlined those same overlays into it as
base64 — three in `7a2ed33`, then eight in each of `4d24b87`, `d0ae665`,
`1359629`, `cdcfd4b`. Ignoring a file and then embedding its bytes in a tracked
file publishes it just the same, and the deletion commit `e9a3cc8` did not touch
this route at all. Found 2026-07-31.

Fixed by splitting the build: `python scripts/dashboards.py` writes the tracked
pages with **no images** (each overlay is named instead), and `--with-images`
additionally writes `docs/dashboards/private/`, which is git-ignored and is what
gets published as the maintainer artifact. The tracked page went 903 kB → 23 kB.
The history still holds the old copies — that is a standing decision, below.
*The general rule: `git check-ignore` proves nothing about a generated artefact.
Grep the tracked output for `data:`, and check the size.*

**Three acquisition failure modes worth knowing.**

*A DOI resolved from a terse citation is usually wrong.* CrossRef returns
something confident for any query: "Carman (1937)" matched a 2025 paper citing
Kozeny–Carman. Year agreement is required, and auto-resolved DOIs are marked
unverified on the dashboard.

*Filenames carry no metadata.* Half the PDFs on disk are named by publisher PII
(`Kunii1968-bubbling-bed-model-IECFund7-481.pdf`). `docs/papers-on-disk.yaml` maps catalogue ID to filename by
hand and is consulted first; add a line whenever a PDF arrives.

*Do not ask for papers a case does not need.* `A1.2`/`A1.3`/`A1.4` sat on the
papers dashboard while the catalogue asks for them as one comparison page — which
`A1.1` is. Check `covered_by` before reporting `needs-paper`.

*Open access will not carry section A.* Most 1937–75 classics predate DOIs
entirely. Expect that list to be irreducible and old.

### Working the catalogue with parallel agents

`queue_cases/` holds one YAML per catalogued case; `scripts/case_queue.py` and
`scripts/dashboards.py` drive it, and `scripts/find_papers.py` does acquisition.
Agents build into `queue_cases/<ID>/page/` and touch nothing shared, so several
run at once; an integrator merges finished pages into `pages/`, adds the
`models.yaml` entry, and runs the gates.

**Three things that went wrong in the first batch, all worth avoiding again.**

**Never `git add -A` after an agent runs.** Review overlays are drawn on the
source page image, so they *are* the copyrighted figure — three were committed to
this public repo before being caught, contradicting the redistribution basis every
sidecar states. `queue_cases/*/review/*.png` is now git-ignored, but the gate is
human: look at what an agent produced before staging it.

**A DOI resolved from a terse citation is usually wrong.** CrossRef returns
something confident for any query: "Carman (1937)" matched a 2025 paper citing
Kozeny–Carman, and "Danckwerts" matched a 1968 re-derivation. Title-word overlap
is not enough — require the publication year to agree, and mark anything
auto-resolved as unverified so a wrong DOI never sends the maintainer after the
wrong paper.

**Filenames carry no metadata.** Half the PDFs on disk are named by publisher PII
(`Kunii1968-bubbling-bed-model-IECFund7-481.pdf`) or an export id, so automatic matching missed them and one
case was reported as needing a paper the maintainer had already supplied.
`docs/papers-on-disk.yaml` maps catalogue ID to filename by hand and is consulted
first; add a line whenever a PDF arrives.

**Open access will not carry section A.** Of the first cases checked, most 1937–75
classics have neither DOI nor open copy — they predate DOIs. Expect the papers
list to be dominated by old classics and to work well only for recent sections.

### Verify an equation read off a page image before building on it

`B3.1` is the template. Its two governing equations were read from 600 dpi
renders because the scan's text layer mangles them (`theta_B` as `0B`, Eq. 6's
exponents dropped). A page-image reading is a transcription and needs checking
like any other. Two checks settled it:

- **Endpoint identities that only hold for the right coefficients.** Eq. 6 must
  give exactly 0 at *r*/*R* = 1 and exactly 1 at *r*/*R* = 0 for *any* parameter
  values, which requires its numerator to collapse to its denominator term by
  term. A mis-read coefficient breaks this immediately.
- **An independent derivation.** Integrating the moving boundary from Eq. 5's
  three resistances, without looking at Eq. 6, reproduced it to 6.9e-16 over six
  decades — and recovered the factor 3 on the film term and the 12 in
  *k*_d1 = 12D/D_p on the way.

Look for both before writing the notebook. This is the same instinct as the
`C2.1` Table 5/6 round trip, generalised: *a transcription you can only read once
should be checked against something you can derive.*

**And refuse to invent what the paper omits.** `B3.1` cannot produce absolute
burnout times, because Parker & Hottel's correlation is printed for the specific
combustion rate `K_c` and the unit conversion to `k_c1` is not given. The page
works entirely in the dimensionless groups instead, which costs nothing, and says
so. Do not reconstruct a missing unit conversion by inference.

### The batched figure review, 2026-07-29 — read this before digitising anything

Five figures were digitised, put to the maintainer as **one** review artifact
(source figure ⇄ overlay toggle, closed questions plus a free-text box per
figure), and all five came back answered in a single pass. That is the workflow
to repeat: batching costs nothing extra and turns five review round-trips into
one. The artifact is private and no page image enters the repo.

What came back, and what it changed:

- **`H1.7` Wijmans & Baker Fig. 5** — all correct. Page now built and published.
- **`F2.3` Maretto & Krishna Fig. 2** — *"On the eps_s=0.35 line you detect a few
  circles and diamonds. These are just squares almost on top of other squares."*
  Fixed, see the lesson below. Also: report the unresolved cluster flagged rather
  than drop it, and the two circles floating above the top curve are real data.
- **`J3.4` Doyle–Fuller–Newman Fig. 2** — confirmed **no experimental data at
  all**; reference-solution page only. One print speck removed.
- **`G1.8`** — **switch to Figure 6, do not digitise Figure 2.** Fig. 2 needs the
  identity of ~45 overlapping markers and the correlation under test depends on
  particle diameter, so the F1.4 shortcut does not apply. Fig. 6 is the model.
- **`B3.1`** — agreed it is analytic; **no figure needed, no review gate.**

Staged extractions with their review verdicts are in `docs/staged-data/`.

**Series identity can come from position instead of shape.** This is the F1.4
lesson in a second form and it is the reusable one. On `F2.3` the template
matcher picked the wrong *shape* wherever markers overlapped — two overlapping
squares read as a circle. But the three series each follow their own curve and
never cross, so identity was reassigned by fitting `eps = a + b·log U + c·log²U`
per series and moving every marker to the nearest curve, iterated to a fixed
point. That moved exactly the 10 markers the reviewer had described, without
touching the detector. **Ask what carries the series identity in the figure —
shape, position, or a curve — before trying to improve shape recognition.**

**Check whether the figure can resolve what you are testing.** On `H1.7` the
rejection panel appears to validate the model; closing the model shows it
predicts a 0.31 percentage-point rise, which is 4 px on a figure whose curve is
6 px thick. Agreement there is not evidence. Compute the predicted effect in
*pixels* before quoting an agreement.

**Reusable extraction code** lives in the session scratchpad, not the repo:
`markers.py` (shape-template matching pursuit, open and filled), `curves.py`
(column tracing with an order-preserving DP so adjacent curves cannot swap), and
`overlay.py`. Worth promoting into `scripts/` when a fourth figure needs them.

### What `F1.4` settled, and what it did not

Figure 11 is digitised (63 markers) and the page is live. Three things are worth
carrying forward.

**The figure was salvaged by dropping labels, not by fixing the classifier.**
The four series differ only by marker shape, and shape recognition failed in the
dense band — the maintainer review confirmed it. Rather than curate a subset,
every row except the SF₆ group is `unassigned`. This cost nothing, because
**Eq. 19 contains no gas-density term**: the correlation can be tested against
positions alone, using all 63 points. Labels are needed only for the
gas-independence claim, and the SF₆ group alone carries that, being the density
extreme. *Generalise this before spending hours on a classifier: ask which
columns the model you are testing actually reads.*

**A group comparison can be confounded even when the groups look clean.** The
first version of the gas-independence test compared the SF₆ points' bias against
the rest — until a check showed the two groups occupy *disjoint* velocity
windows on this figure, every SF₆ point below 0.044 m/s and every other point
above 0.051. The difference measured velocity, not density. Replaced by an
extrapolation test: fit a free power law on the lighter gases only, predict the
SF₆ points it never saw. Before reporting a between-group difference, check the
groups overlap in every other variable.

**Deviation direction is not cosmetic.** The first draft computed the two
correlations' deviations in opposite senses — measured/model for one,
model/measured for the other. At 14 % scatter the reciprocal differs materially:
the mean moved 13.3 → 13.8 %, the bias −0.2 → +2.8 %, and the headline
gas-density number 3.5 → 5.0 % (before that test was replaced outright). Fix a
single convention,
(model − measured)/measured, state it on the page, and use it everywhere.

Figures 7 (column diameter) and 9 (liquid properties) are still undigitised, so
the diameter and liquid-property independence claims remain untested.

## Hard-won lessons — read before building

The first two are also stored as user memories and will load automatically.

- **Never fabricate data.** If a dataset cannot be obtained, mark it
  `status: placeholder`, keep the page `status: planned`, and say so on the page.
  Re-simulating the model and presenting it as data is circular and would
  discredit the gallery.
- **Reported numbers must be deterministic.** On `B1.1` the fold was first
  located on a warm-start continuation curve; CI re-executed on another machine
  and got η_ignited 44.45 against 36.15 locally. Locate features on a smooth
  deterministic reference (analytical, or a shooting solve) and rank turning
  points by prominence.
- **Validation catches what inspection does not.** Three defects in `B1.1` were
  found by the monotonicity and closure checks, not by reading the code: a sign
  error, a sweep that missed a solution branch entirely, and a comparison that
  reported 89% deviation where the truth was 1e-5.
- **`check_agreement.py` failing is a signal, not a nuisance.** Update the
  baseline only when the model genuinely changed, and say why in the commit.
- **Look for a check the *paper* pays for.** `C2.1` gained three that cost
  nothing: Tables 5 and 6 are related by the Arrhenius form, so recomputing one
  from the other tests the page-image reading *and* the split reference
  temperature at once; the van 't Hoff slope of an equilibrium correlation is a
  reaction enthalpy, so it can be checked against the paper's own table; and two
  figures plotting the same runs must pair up point-for-point across
  independently fitted axes. Look for these before writing the notebook — they
  are worth more than any amount of code review.
- **Two independent methods beat one method plus a tolerance.** On `D2.2` the
  critical inlet pressure is computed twice: by bisection on the pymrm reactor,
  and by an adaptive quadrature of the trajectory in the *p*–*T* phase plane
  that never forms the reactor grid. They agree to 0.18 % across the whole
  operating range, and that number is the only one on the page that does not
  involve the paper. Look for a second route to the same quantity — it is often
  cheap, and it catches discretisation error that grid refinement alone will
  flatter.
- **Marker extraction is per-figure, not a recipe.** Morphological opening
  worked on Duncan & Toor because its markers are solid and much larger than the
  curves. Xu & Froment's are ~20 px glyphs on ~10 px curves and needed a
  different method: local ink density minus the largest value explainable by a
  locally straight structure (grey-scale opening with a long *line* element,
  maximised over six orientations). Take the maximum over orientations, or every
  steep near-origin curve section is flagged as a marker. Then audit every
  candidate visually at 600 dpi — on `C2.1` roughly a quarter of the automatic
  candidates were curvature artefacts with no glyph at the crosshair.

## Working commands

```bash
cd ~/Code/pymrm_suite/pymrm-gallery
source ~/Code/pymrm_suite/.venv/bin/activate

python scripts/check_metadata.py            # metadata + provenance validation
python scripts/check_metadata.py --report-missing   # catalog IDs not yet in models.yaml
python scripts/run_pages.py                 # execute every page notebook (slow: ~minutes)
python scripts/check_agreement.py           # metric regression check

export QUARTO_PYTHON=$(which python)
quarto render                               # build the site into _site/
```

Pages are generated from builder scripts rather than hand-edited JSON.
`pages/C2.1-xu-froment-smr/build_page.py` is the reference example: a list of
`nbformat` markdown/code cells written to `index.ipynb`, so prose and code stay
in one reviewable file. Nine required sections, listed in
[`AGENTS.md`](../AGENTS.md).
