# Brief templates

Fill in the placeholders and write the brief to the scratchpad; the dispatch prompt is
then one line: "Read and follow the brief at <path>. It is self-contained. Return the
report it asks for." Placeholders:

| placeholder | meaning |
| --- | --- |
| `<PAGE>` | page directory name, e.g. `F2.3-slurry-bubble-column-ft` |
| `<ID>` | catalog ID, e.g. `F2.3` |
| `<WT>` | the checkout the agent works in (a worktree of the sweep branch) |
| `<BRANCH>` | the branch checked out there |
| `<VENV>` | venv built from requirements-lock.txt (pymrm 3.4.1, jupytext) |
| `<SCRATCH>` | the coordinator's scratchpad directory |
| `<id>` | lower-case short ID for file names, e.g. `f23` |
| `<FACTS>` | `<SCRATCH>/<id>_facts.md`, written by `scripts/page_facts.py <ID>` |
| `<WORKED>` | ONE refreshed page of the same lane, from the facts file |
| `<EXEMPLAR>` | the plugin exemplar closest to the page, and the part of it that matters |
| `<ROWS>` | the learnings row numbers the page added |

**New pages (not refreshes): plan first.** Before the build agent starts, one `think`
call writes `<SCRATCH>/<id>_PLAN.md` (one page: the question, the message to test,
results R1..Rn each with what it must show, the validations, what counts as a claim,
stop rules; each claim of the paper it tests is quoted exactly from the page image,
with its page, so the build tests it at its own strength: learnings row 331) and `<SCRATCH>/<id>_EQUATIONS.md` (the equations as used, units, and check
values at one test condition computed by a second route: a script of the plan agent or
the coordinator, never the builder). The coordinator turns the check values into
`pages/<PAGE>/data/check_values.csv` (`name,value,rtol`, with a `.meta.yaml` sidecar
naming the second route). The check script is reviewed like model code before its
values are used: an "exact" start state must satisfy the equations it is exact for
(`J2.7`: a back substitution without the diagonal term B_kk left a residual of 0.23;
row 322). The build brief names both files; the builder calls
`gallery_utils.assert_check_values(...)` before the first claim (accept_page.py's
`contract` step checks the order) and closes the page with the finding the plan asked
for, or says the numbers do not support it. Log the plan call as its own cost-log row.
Worked example: `~/Code/agentic-science/bench/g2/package/PLAN.md` and `EQUATIONS.md`.

The plugin exemplars: `~/Code/pymrm_suite/pymrm/plugins/pymrm/skills/conventions/exemplars/`
(dispersion_reactor, steady_pellet, steady_tvd_channel for ConvFluxTVD and
`{"outflow": True}`, assembly_styles, refinement_orders, correlation_roots,
continuation_s_curve, cstr_steady_states) and `.../model-patterns/exemplars/`
(membrane_reactor, darcy_gas_reactor, nested_particle_bed for BlockLayout,
construct_coefficient_matrix and coupled domains, slurry_bubble_column).

## The working-style block (every brief carries it verbatim)

```
Working style. Every call pays again for everything read so far, so:
- Read by line range (Read with offset and limit, or `sed -n 'a,bp'`), after a grep
  that finds the range. Never cat a whole file of more than about 200 lines; never
  read a file a second time; never print a notebook.
- Look rules up when you need them: `grep -n '^#' <file>` for the headings, then read
  the one section. The files: AGENTS.md, docs/claims-design.md,
  docs/page-infrastructure.md, and in ~/Code/pymrm_suite/pymrm/plugins/pymrm/skills/
  conventions/references/: api-map.md (which call does what), pitfalls.md,
  style-guide.md, numerics.md. The learnings rows: `grep -n '^| <row> |'
  docs/refresh-learnings.md`.
- Change files with Edit. Write only creates a new file; never rewrite a whole file
  to change part of it.
- Run anything longer than a minute in the background with output to a log file, and
  wait with `kill -0 PID` or the harness notification, never a `pgrep -f` loop. Read
  only `tail` or a grep of the log.
- Check with `python scripts/accept_page.py pages/<PAGE> --quick --only <steps>`
  while iterating (steps: sync, kernels, agreement, claims, plugin, metadata, stable,
  dashes, lint, outputs, port). Run the full acceptance once, at the end, and open its
  log only at a FAIL, by line range.
- Keep the progress file short: measurements, decisions, what is left.
```

## A. Refresh, model-solving lane (`implement`, `model: opus`)

One agent moves the page onto the new layout (lane A) and does the numerics, the
Claims and the wording (lane B). A three-page trial of a Sonnet port followed by an
Opus numerics agent (A3.5, A3.7, A3.8, 9 Nov) cost more than this brief: the numerics
agent read and rewrote the whole page anyway (see SKILL.md).

```
Refresh the gallery page pages/<PAGE> in the git checkout <WT>, branch <BRANCH>, onto
the new page layout and pymrm 3.4.1, in both lanes. Do not commit, do not `git add`,
do not `git rm` (delete files with plain `rm`): other agents may share the git index.
Touch only pages/<PAGE>/, the <ID> entry in models.yaml, and new rows appended at the
end of docs/refresh-learnings.md (re-read each shared file's end right before editing
it).

Read first, and nothing else up front:
1. .claude/skills/gallery-refresh/references/refresh-checklist.md, all of it. Apply
   every rule; the review checks against it.
2. <FACTS>: the old page's definitions, solver lines, metrics and learnings rows.
3. templates/index.py and templates/bootstrap_cell.py.
4. pages/<WORKED>/: its Claims cell and break table in index.py, by line range, and
   its README Corrections, as the worked example. Do not read its notebook.
5. <EXEMPLAR>.
6. ~/Code/pymrm_suite/pymrm/plugins/pymrm/skills/conventions/references/pitfalls.md,
   complete (you rewrite solver code).
7. When the facts file lists borrowed data (`load_data(..., page=<another page>)`):
   AGENTS.md section "Data rules", and the source page's README findings on the rows
   you use.
8. .claude/skills/gallery-refresh/references/message-checks.md. Answer its nine questions
   from the source PDF for the old page's opening, description, "What pymrm adds" and
   Reuse before you carry them over: old text is not presumed true. Put one line per
   question in the progress file.
Everything else (AGENTS.md, claims-design, page-infrastructure, api-map,
style-guide, numerics, learnings rows) by grep when a question needs it. The old page
is pages/<PAGE>/build_page.py: its cells are the strings passed to
`cells.append(...)`; read it by the line ranges the facts file gives, never whole.

<the working-style block>

Lane A (infrastructure): index.py from templates/index.py, carrying the old cells in
order; paired index.ipynb via `jupytext --set-formats ipynb,py:percent index.py`;
bootstrap cell verbatim from templates/bootstrap_cell.py with GALLERY_REF = "main",
PAGE = "<PAGE>", PYMRM = ">=3.4.1,<4"; meta.yaml pymrm_min_version "3.4.1" and a
measured runtime_seconds; model.py with NumPy-style docstrings (classes and functions
only, no plotting, no data loading); test_model.py (import, one fast solve, one stored
value via load_claims, offline in seconds); build_page.py removed with plain `rm`.
Code shape (the `health` step of accept_page.py reports it): no function in model.py
over about 60 lines or deeply nested; computing functions go in model.py, not in
index.py. A function that takes many physical inputs gets
`# codehealth: allow params -- <reason, e.g. one input per symbol of eq. N>` on or
above its def line, or a frozen dataclass for one physical concept; never pack inputs
into a tuple or dict to lower the score.
Build index.py cell by cell with Edit; do not write a cell to a separate file and
splice it in. Sparse arrays: `format="csc"` on scipy constructors, never `.tocsc()` or
`.tocsr()` afterwards except on IBM's CSR results (checklist 39); remove the page's
needless conversions and show the claims unchanged.

Lane B: <what the page computes, with old build_page.py line numbers from the facts
file for the solver, root finds and outlet reads; the candidate changes:
ConvFluxTVD with pymrm.newton (damping="monotone", stagnation=True, raise when not
sol.success) instead of deferred correction; construct_coefficient_matrix or
BlockLayout instead of hand indices; {"outflow": True} and compute_boundary_values
instead of reading the last cell; find_roots instead of a bracket>. Whichever route
you choose, another may stay only as an independent validation route described by
what it computes, with its measured agreement. Use the operators, assemble constant
operators once, spatial axes first, NumJac((n,1)) never (n,). Comment every bc with
the physical equation (outward normal). Published numbers may change when you show
and verify why; reproduce every old published value you change first (the old code
is in `git show origin/main:pages/<PAGE>/build_page.py`). If the problem is linear,
say so and do not add newton for show.

Claims: Claims format 2. Every number the page states is a Claims entry, metric names
kept from the old agreement.json where the quantity is the same, the last code cell
`claims.report();`, every non-structural claim with a break row (checklist rules 1 to
11). Declare the break rows with `claims.define_rows(labels)` before running them; a
row whose study raises records nan for the claims it targets and stays in the table
(report() fails for a declared row that recorded nothing). A row must fail its target
claim, not crash the whole study. README `## Corrections` for any published statement
that was wrong (dated today, keep existing dates); "What pymrm adds"; the models.yaml
entry.

Python: <VENV>. check_model.py rewrites agreement.json; accept_page.py restores it.
A format-1 baseline on main shows drift FAILs for moved metrics before the commit;
list each with its cause. If the baseline on main is already format 2, removed break
labels need docs/loosened.yaml entries.

Progress file (required): <SCRATCH>/<id>_progress.md after every checkpoint
(measurements, decisions, corrections found, what is left). If you receive "pause",
finish the command in hand, update the progress file and stop.

Acceptance: `python scripts/accept_page.py pages/<PAGE>` (full, in the background),
once after the last edit. Every step PASS (rows included: as many recorded as
defined), except agreement, which is LOOK before the commit when the baseline is
format 1 (each of this page's lines explained: moved or replaced metrics); every LOOK
line under lint checked (tagged, quoted or an identifier). Then the checklist's
"Before you report" items 2 to 4.

Report at most 400 words: files changed, lane B choice and its measured justification,
moved metrics, changed published statements (each with evidence), the accept_page
summary as printed, runtime, and "Learnings": findings another page would need, with
numbers, or "none".

Budget: aim for well under 100 tool calls. Plan the edits from the facts file before
running anything, use `accept_page.py --quick --only <steps>` while iterating, and
run the full notebook only when a change needs it.
```

`accept_page.py --make-ref` and the `port` step stay available: when a page's
restructuring is risky, a reference run of the old page and `--only port` on an
intermediate state show that the layout move changed nothing it computes.

## A-light. Refresh, light lane (`implement`, Sonnet)

```
Refresh the gallery page pages/<PAGE> in the git checkout <WT>, branch <BRANCH>, onto
the new page layout and pymrm 3.4.1. Do not commit, do not `git add`, do not `git rm`
(delete files with plain `rm`). Touch only pages/<PAGE>/, the <ID> entry in
models.yaml, and new rows appended at the end of docs/refresh-learnings.md (re-read
each shared file's end right before editing it).

Read first, and nothing else up front: the refresh checklist
(.claude/skills/gallery-refresh/references/refresh-checklist.md, all of it);
message-checks.md beside it, its nine questions answered from the source PDF for the old
opening, description, "What pymrm adds" and Reuse before you carry them over; <FACTS>;
templates/index.py and templates/bootstrap_cell.py; pages/<WORKED>/index.py (layout,
Claims cell, break table) and its README Corrections; the old build_page.py by range;
when the facts file lists borrowed data, AGENTS.md section "Data rules" and the
source page's README findings on the rows you use. Everything else by grep when a
question needs it.

<the working-style block>

Layout: index.py from templates/index.py, paired index.ipynb via jupytext; bootstrap
cell verbatim with GALLERY_REF="main", PAGE the directory name, PYMRM ">=3.4.1,<4";
meta.yaml pymrm_min_version "3.4.1" and measured runtime_seconds; every number the
page states is a Claims entry, last code cell `claims.report();`; break rows declared
with `claims.define_rows(labels)` before they run, a row that cannot run recording nan
for its claims; agreement.json format 2; build_page.py removed; README `## Corrections` for any published statement
that was wrong (dated today, keep existing dates). No model.py and no test_model.py
unless a check script requires them; if one does, stop and report which check and
why instead of inventing a model.

Lane B: no pymrm solve (<what the page computes>). Every root find with a hand
bracket (brentq, fsolve; build_page.py lines <...>) becomes pymrm.checks.find_roots on
the physical range, raising unless exactly one root is found; every extremum is a
root of an analytic derivative; an argmax over data rows stays, naming the row. Do
not add other pymrm calls. Keep "What pymrm adds" honest: say plainly that pymrm
contributes nothing to the correlation, if so. Sibling pages whose claims it may
load (never retype another page's claims): <...>.

Progress file, pause rule, acceptance and budget as in A (accept_page.py full, once at the
end; it skips test_model.py and check_model.py when the page has none).

Report at most 400 words, as in A.
```

## B. Review: two reviewers at the same time

`gallery-reviewer` with the brief below, and `gallery-source-reviewer` with the same page,
checkout, venv and source lines and nothing else. Neither sees the other's report. In a test
on two pages (22 Dec 2026) the two kinds of review had 6 must-fix items in common out of 21.
Merge the lists yourself before the fix round.

```
Review the refreshed gallery page <ID> (<title>) before it is committed. Advice only.
Scratch: <SCRATCH>/review_<id>/ (create it; notes in NOTES.md).
Checkout: <WT> (branch <BRANCH>). Venv: <VENV>. Page: pages/<PAGE>/ (<lane>).
Old version: `git show origin/main:pages/<PAGE>/build_page.py`, old README, meta.yaml,
index.ipynb on origin/main. Facts: <FACTS>. Implementer notes:
<SCRATCH>/<id>_progress.md. Other uncommitted changes: models.yaml <ID> entry,
learnings rows <ROWS>.

Implementer's findings to verify: <the report restated as facts, with numbers>.

Source: <PDF path(s) in ~/papers/pymrm-gallery, or "not on disk">.

What to check, in this order:
1. <the riskiest judgement call: a reversed conclusion, a changed reading, a cited page>
2. Each Correction: real error or change of definition / fair rounding; old wording
   quoted exactly; what is true stated with claim markers.
3. <lane-specific numerics: routes, orders, roots, break rows>
4. The checklist, as a final pass, including rule 39 (`.tocsc()`/`.tocsr()` outside IBM).

Cheap checks you may run: `python scripts/accept_page.py pages/<PAGE> --only
dashes,lint,outputs,contract,health` (seconds, changes no file); <others, with runtime>.
Code health: judge each function the `health` step names (brain function, nesting,
a long function in index.py that belongs in model.py) on whether it hurts reading
or testing the page; a fix is MUST-FIX only when it does. Judge the functions, not
the score. Each `codehealth: allow` comment needs a reason that holds.
List every false or unsupported statement in README.md, meta.yaml and the markdown
cells, with file:line and the number that contradicts or fails to support it.
State the page's one finding with its number, and whether the page sets it against
the relevant scatter or uncertainty. If there is none, that is a MUST-FIX.
Output (at most 400 words): numbered items for a Sonnet fix round, each MUST-FIX or
optional, with file:line, what is wrong, and the exact fix (replacement wording where
wording is the issue). Then one verdict line per question asked above. Last, under
"Learnings": up to three findings that would change what an agent writes or checks on
another page (a defect class, a numerical trap, a pymrm behaviour), each with its
numbers, or "Learnings: none".
```

## C. Fix round (`gallery-fixer`)

```
<ID> fix round (from the review, <date>).
Checkout: <WT> (branch <BRANCH>). Venv: <VENV>. Page: pages/<PAGE>/.
Review notes: <SCRATCH>/review_<id>/NOTES.md. Implementer notes: <SCRATCH>/<id>_progress.md.
Progress file: <SCRATCH>/<id>_fix_progress.md. Touch only the <ID> page, the models.yaml
<ID> entry and learnings rows <ROWS>. Correction dates stay <date>.
<anything that must not change, e.g. claims another page loads>

Items (line numbers approximate):
1. MUST-FIX. <file:line>: <what is wrong>. <exact fix or replacement wording>.
...

Acceptance: the standard acceptance in your agent definition, for pages/<PAGE>
(<lane>; expected non-OK agreement lines: <...>).
Report at most 250 words: one line per item, the accept_page summary, new claim values.
```

## D. Check of a correction (`gallery-source-reviewer`), when a published statement changed

```
Independent check of the corrections to gallery page <ID> before they are merged. You are
neither the finder nor the fixer. Try to refute the new text. Advice only.
Look at: `git -C <WT> diff origin/main...HEAD -- pages/<PAGE> models.yaml` (skip
index.ipynb and agreement.json) and the source: <PDF paths>. Read the audit or review
(<path>) only AFTER you have judged each changed statement yourself.
For every changed or new statement: the nine questions of message-checks.md; is a number a
claim with a finite break row; did the correction go too far (a sound statement removed, an
eye reading given without its error); is the old wording left anywhere; are the dated
Corrections lines true about the old text?
Special points: <coordinator's>
Output: verdict (merge / fix first), numbered items MUST or SHOULD with file:line, evidence
and exact replacement, how many source statements you read on the image, what you did not check.
```

One check is enough when the fix round after it changes only what the check asked for;
the coordinator then reads the opening and that diff.
