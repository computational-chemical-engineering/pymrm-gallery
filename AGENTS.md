# Instructions for coding agents

This repository is designed to be used by coding agents assisting researchers.
Read this file before doing anything else in the repo.

## Start here, not with the website

Read [`models.yaml`](models.yaml). It is the canonical machine-readable index of
every model in the gallery, built and planned. Do **not** scrape the rendered
HTML — it is generated from this file and lags behind it.

`models.json` is emitted at build time if you prefer JSON.

## The catalog ID is the stable key

`A4.9`, `D1.4`, `J3.4` — these never change. Slugs, titles, and directory names
may. Reference models by catalog ID in anything you write.

## To build a model for a user

1. Identify the **mathematical structure** of the user's problem, not just its
   physical domain. The `structures` field uses codes `S1`–`S13`, defined in
   [`docs/taxonomy.md`](docs/taxonomy.md).
2. Search `models.yaml` for entries sharing those structure codes, preferring
   `status: published`.
3. **Take the physics and the verification from that page, and build the new
   page from `templates/index.py`.** Do not assemble operators from the API
   documentation alone: copying a working page's discretisation is how the
   common pymrm mistakes below are avoided. Do not copy the page's directory
   as it stands: every published page still has the old layout
   (`build_page.py`, no bootstrap). The bootstrap, `index.py` and `Claims`
   rules of "Adding a page" apply to new and refreshed pages; unrefreshed pages
   keep the old layout until the refresh sweep reaches them.
4. If nothing shares the structure, say so, and pick the closest `status:
   planned` entry as a specification to implement.

Structure matching crosses fields deliberately. A diffusion-limited enzyme
pellet (`J4.7`), a catalyst pellet (`B1.1`), and the solid phase of a lithium-ion
electrode (`J3.4`) are the same problem. If the user's field has no page, another
field's probably does.

## pymrm conventions you must follow

The authority is `pymrm/docs/pymrm-model-style-guide.md` in the sibling `pymrm`
repository. The errors agents actually make:

- **Boundary conditions use the OUTWARD normal.** `bc` is a 2-tuple of dicts
  `{"a": ..., "b": ..., "d": ...}` meaning `a·∂c/∂n + b·c = d` with `n` pointing
  *out of* the domain. The sign of `a` therefore flips meaning between the two
  ends: `{a:1, b:0, d:q}` at the left boundary gives `dc/dx = −q`, and the same
  dict at the right gives `dc/dx = +q`. Write the physical equation in a comment
  next to every `bc`.
- **Outlets and face values.** A first-order convective outlet is
  `{"outflow": True}`; a `bc` of `None` is a Dirichlet zero (the outlet face
  carries nothing, and with an exchange sink `newton` converges silently to a wrong
  state). Read outlet, wall and boundary values and fluxes with
  `compute_boundary_values` under the same `bc`, never from the last cell. Under an
  outflow or zero-gradient outlet a van Leer profile has a first-order layer of two
  to three cells at the outlet while the interior stays second order: measure an
  order on the outlet value or at a fixed position, never as a maximum over all
  cells (checklist rule 21; pymrm PRs #38, #41).
- **Assemble constant operators once**, in `__init__` or `_build_operators` —
  never inside a Newton iteration or time step. If a boundary value changes
  every step, that is what `shapes_d` is for: it makes the boundary value an
  external unknown multiplying a *constant* matrix.
- **Spatial axes first, fields last**, and one layout for the whole model:
  `(n_x, n_c)`, `(n_z, n_phase, n_c)`, `(n_z, n_r, n_c)`. Flatten only at the
  residual/Jacobian interface.
- **Use the operators.** `construct_grad`, `construct_div`,
  `construct_convflux_upwind`, `construct_coefficient_matrix`. Do not hand-build
  finite-difference stencils with `scipy.sparse.diags`.
- **`nu` in `construct_div`** is geometry: `0` Cartesian, `1` cylindrical, `2`
  spherical, or a callable for an arbitrary area profile. State it in a comment.
- **At a jump in diffusivity, the face value is the HARMONIC mean.** Two cells
  with different D are two resistances in series, so the face conductivity is
  `2 D_L D_R / (D_L + D_R)`, not `(D_L + D_R)/2`. The difference is an **order**,
  not a factor: at the jump the arithmetic mean converges at *first* order and the
  harmonic at *second*, so the error ratio grows ∝ n without bound. Measured on
  `A2.1`'s three-section vessel, refining only the bed: **84× at n = 100, 172× at
  200, 347× at 400, 696× at 800.** Quote the order, never a single factor — on a
  coarse grid the gap looks small enough to dismiss the rule. And it **fails
  silently**: the wrong mean still gives a smooth, plausible profile (f(0+)
  0.667011 against 0.667012, exit unchanged to 4e-9). Only matters where D
  actually jumps; harmless where it is smooth.
- **`NumJac` stencil**: `NumJac(shape)` couples the **last axis in full** —
  correct for a pointwise `reaction(c)` when the last axis is the field index.
  `axes_blocks=[-2,-1]` for phase-and-species coupling. Two traps, both measured
  on published pages (2026-08-01):

  **Never pass a bare 1-D shape.** For a single field write `(n, 1)`, not `(n,)`.
  With `(n,)` the last axis *is space*, so the default stencil declares every cell
  coupled to every other and builds a **dense n×n Jacobian** — 3.2 s to construct
  at n=400 and 70 s at n=1600, against 0.5 ms for the right shape. The answers are
  bit-identical; only the cost changes. This was live on `B1.1`, `B1.6` and
  `F3.1`, and cost `B1.1` 6.3× its runtime.

  **`axes_diagonals=[0]` is only meaningful once `ndims ≥ 2`.** An earlier version
  of this file said to add it "when the source term depends on neighbouring
  cells", with no dimension caveat. On a 1-D shape that is not merely over-broad,
  it is *wrong*: `axes_blocks` still defaults to `[-1]`, which is the same axis 0,
  so `stencil_block_diagonals` treats axis 0 as a fixed axis and reinterprets the
  `[-1, 0, 1]` offsets as **absolute indices** n−1, 0, 1. The Jacobian comes out
  with no diagonal at all and the solve converges to a different answer. Write
  `NumJac((n, 1), axes_diagonals=[0])` instead — and only when the *source term
  itself* reads neighbouring cells, which is rarer than it sounds: the coupling
  from the Laplacian normally arrives analytically through the divergence
  operator, not through the function handed to `NumJac`.

## When the model is read from a paper that reprints it

Many classics are unreachable — pre-DOI, no open-access route — while a paper
that **is** on disk prints the model in full with attribution. Building from that
reprint is legitimate and is how `F1.3` (Wilkinson, via Krishna & Ellenberger
1996) and `B1.6` (Prater, via Weisz & Hicks 1962) were built. Building from
memory or from a textbook you have not opened is not: that is the "textbook
restatement passed off as the source's" the builder brief forbids, and it is the
fabrication route for this class of case.

Record both, and keep them distinct:

```yaml
reference:                    # the ORIGIN of the result — cited, not consulted
  authors: ["Wilkinson, P. M.", ...]
  year: 1992
reference_read_from:          # the text actually read, and where each equation came from
  authors: ["Krishna, R.", "Ellenberger, J."]
  year: 1996
  note: "Reprints the correlation as its Eqs. 1-4; verified on a 600 dpi render."
```

Say the same thing in prose on the page. A reader must never have to guess which
document a transcription came from, and the next agent must not go looking for a
paper nobody has.

**Check the reprint actually carries the case before using it.** `E1.1` was
parked, not built, because Kunii & Levenspiel state the two-phase relation but
never attribute it to Toomey & Johnstone, never name it and never test it — so
the reprint could not source a page *about* that postulate. Ask whether the
reprint supports the claim the case is for, not merely whether the equation
appears in it.

## Published work only

The gallery reproduces **published** models. If a model's source is a
manuscript in preparation, under review, or in revision, it does not get a page
yet — regardless of how good the data situation is, and regardless of whether
the authors are the gallery maintainers.

Such entries carry `status: deferred` plus a `blocked_by` field saying what
lifts the block. Do not build a page for a `deferred` entry, and do not promote
one to `planned` without being told to. `scripts/check_metadata.py` enforces
that every deferred entry explains itself and has no page directory.

## Data rules — the ones that matter most

- **Never fabricate data.** If no dataset exists for a model, set
  `data: {status: placeholder}` and mark the page `status: planned`. A page with
  invented numbers is worse than no page.
- Every `data/*.csv` requires a `data/*.meta.yaml` provenance sidecar. The
  schema and the legal basis are in [`docs/data-strategy.md`](docs/data-strategy.md).
- **Loading another page's dataset means reading that page.** A CSV borrowed
  through `load_data(..., page=...)` is not a bare table of numbers — it belongs
  to a page that has already established findings about those very rows, and
  those findings do not travel with the file. Two obligations:

  1. In your own *The data* section, list every finding the source page states
     about the rows you use — flagged rows, derived quantities it already
     computes, known bad cells, discrepancies against the paper — and say whether
     each affects you.
  2. **If a number you are about to state also exists in a dataset you loaded,
     print it beside yours and reconcile the two. Never retype a value that is a
     row in a CSV you already read.**

  Rule 2 is the cheap one and it catches most of this class. Measured on the
  2026-08-02 sweep of the eight pages that borrow data, it alone would have
  caught five of the nine findings, plus the defect that prompted the sweep:
  `A1.6` built its central argument on an inverted voidage of 0.399 while
  `A1.7` — the page supplying the CSV — already computed 0.444 from Geldart's own
  columns and already flagged the two rows that give it with no inference at all.
  At that voidage the reference balance `A1.6` held up as the standard came out
  **+58 % biased, worse than the correlation it was judging**, and the error
  reached the Reuse advice. `J3.1` did the same thing in the other direction: it
  loaded a `V_cutoff` and a stated result, used neither, and reported an
  overpotential taken past the cutoff — 3.7 mV where its own data give 1.7.

  Reuse advice is where this class does its damage, so check it there explicitly.
- Never commit source PDFs. DOIs and extracted CSVs only.
- Never reproduce a source figure image. Extract the points and re-plot.

## Adding a page

New pages, and old pages when they are refreshed, use this layout
([`docs/page-infrastructure.md`](docs/page-infrastructure.md)):

```
pages/<catalog-id>-<slug>/
├── index.py             # the edited source, from templates/index.py (jupytext percent format)
├── index.ipynb          # paired with index.py; executed and rendered
├── model.py             # the model classes, when the page defines any
├── test_model.py        # import, one fast solve, one stored value via load_claims
├── agreement.json       # written by the Claims cell, checked by CI
├── meta.yaml            # must not contradict models.yaml
├── data/
│   ├── <name>.csv
│   └── <name>.meta.yaml
└── README.md
```

Start from `templates/index.py` (its paired `templates/index.ipynb` shows the
same page as a notebook). Edit `index.py`, never the notebook alone: create the
pair with `jupytext --set-formats ipynb,py:percent index.py` and keep it in step
with `jupytext --sync`; CI fails when the two differ in any cell. There is no
`build_page.py`: content a generator used to compute goes into code cells or
`model.py`. `model.py` holds classes and functions with NumPy-style docstrings,
no plotting and no data loading; `test_model.py` runs in seconds in its own
pytest process with `GALLERY_OFFLINE=1`. Pages that still have a `build_page.py`
keep it until they are refreshed; `templates/page-skeleton/` is the old layout.

The "Open in Colab" and "Download notebook" badges and margin links are added to
every page at publication (`scripts/prepare_site.py`, docs/page-infrastructure.md
section 1.5). Do not put a Colab badge, download link or `other-links` in the
notebook or its front matter; the page only has to run on a fresh Colab VM.

Required in the notebook, in this order: Background · The published model ·
Parameters and assumptions · The data · PyMRM implementation · Results ·
Validation · What pymrm adds · Reuse.

Constraints:

- The first code cell is the bootstrap (it is the Colab environment cell):
  `templates/bootstrap_cell.py` verbatim apart from its three literals.
  `GALLERY_REF = "main"` (the publish workflow rewrites it to the release tag),
  `PYMRM = ">={pymrm_min_version},<{next major}"` from `meta.yaml`, and `PAGE`
  the directory name. Migrating a page sets `meta.yaml` `pymrm_min_version` to
  the `pymrm==` version of `requirements-lock.txt` (now `3.4.1`), the version
  the page is checked with: the old value `"2.3"` would pin `>=2.3,<3`, and
  Colab would install pymrm 2.5. `scripts/check_metadata.py` checks all of
  this, that the locked pymrm satisfies the pin, and that a migrated page has
  an `index.py` and no `build_page.py`. No `%pip` in
  `index.py`: jupytext comments magics out. Install any extra package with
  `subprocess` in the next cell.
- The last code cell is `claims.report();` (the semicolon stops the notebook
  echoing the payload): every number the page states is a `Claims` entry
  (`docs/claims-design.md`). A number written into prose by code
  (`display(Markdown(f"..."))`, f-strings) cannot drift from the computation, so it
  needs no `says`; but if it is round-off or a solver-tolerance effect, print the
  bound and put this run's value in `(here ...)` on the same line.
- Before committing a refreshed page, run `python scripts/run_kernels.py
  pages/<id>`: it must report every claim passing and identical printed text
  under the three BLAS kernels.
- Load data with `gallery_utils.load_data(name, page=...)`, never a bare
  relative path — it must work on a fresh Colab VM with no checkout.
- List every page module other than `model.py` that `index.py` imports (directly or through another page module) under `meta.yaml` `modules:`; the bootstrap fetches them on Colab and `check_metadata.py` checks the list.
- **No Quarto-specific Markdown inside `index.ipynb`.** No `::: {.callout-*}`,
  no shortcodes. The notebook must render correctly in Jupyter, GitHub preview,
  and VS Code. Quarto syntax belongs in `.qmd` pages and YAML front matter only.
- Include at least one validation: analytical limit, conservation check, grid or
  time-step independence, or a physical bound.
- Report through `Claims` so CI can detect regressions (pages not yet refreshed
  call `report_agreement(...)`).
- **Crossings, thresholds and extrema are roots, never read-offs.** Use
  `pymrm.checks.find_roots` on the physical range and raise unless it returns
  exactly one root; an extremum is a root of an analytic derivative, or a bounded
  maximisation refined from a scan of the whole window; a limit is taken in closed
  form, not at the end of a grid. A nearest grid node, an `argmax` over a sweep or
  `np.interp` on a coarse trace is the grid, not the answer (checklist rules 12,
  13 in `.claude/skills/gallery-refresh/references/refresh-checklist.md`).
- **Every metric you report needs a break-table row that makes its own check
  fail**: a defect injected through a call argument or physical parameter (never
  by editing a result after the solve), sized so the claim fails, not merely moves
  within its tolerance (checklist rules 8 to 11).
  This is the single strongest predictor of page quality measured in this repo.
  On the 2026-08-05 sweep of all 41 built pages, **nine of the ten findings that
  reached a published headline were on a page with no defect-injection table**,
  while **ten of the fifteen wholly clean pages had one**. Where you cannot
  construct a row that moves a metric, say so on the page and label that metric
  structural — an identity is worth keeping once it is named as one.
  Two things the table will not save you from on its own:
  **`check_agreement.py` does not compare metrics below `ABS_FLOOR = 1e-12`**, so
  74 of the 920 published metrics are outside the regression suite entirely — a
  number pinned at 1e-16 is unprotected, not proven. And **a break table does not
  travel when you copy a page's directory**: `A4.2` inherited `A4.9`'s
  Newton-residual identity, and `J3.1` inherited `J3.4`'s `Cell.march` without
  the fix `J3.5` had already made to it. Rebuild the table for the physics you
  substituted in.

Then run `python scripts/check_metadata.py` before opening a PR.

## A page shows current pymrm, not history

A page illustrates what pymrm can do now. It is not a history of pymrm or of the
page (maintainer, 2026-10-30). In the notebook, `meta.yaml` and the `models.yaml`
entry:

- never mention earlier pymrm versions, what a pymrm version could not do, or
  workarounds the page used to need ("up to pymrm 2.5 newton switched to ...",
  "3.1.0 stopped here", "replaced the deferred correction by ConvFluxTVD");
- never narrate the page's own past ("the earlier version of this page", "the
  old loop", "before the refresh");
- keep a second route only as what it is now: an independent validation route,
  described by what it computes ("the same profile by van Leer deferred
  correction agrees to 1.4e-11"), never as "the old method";
- a statement an earlier version of the page published wrongly is corrected in
  place. The record of it goes only in the README, as a short dated
  `## Corrections` list (what was stated, what is true); details belong in the
  commit message and `docs/refresh-learnings.md`. Only a statement that was wrong
  when published gets a Correction: a change of definition, a fair rounding, a gain
  in precision or a true statement made more precise is not one, and goes in the
  commit message. Each entry is dated, quotes the old wording character for
  character (old numbers appear only inside the quote) and states what is true
  with claim markers (checklist rules 26, 27).

## Honesty requirements

Nine questions decide what a page may say (is it what the source prints, is "not
stated" true, is the conclusion as narrow as its evidence, was the reuse advice run,
who said it first, ...): `.claude/skills/gallery-refresh/references/message-checks.md`.
Answer them from the source before you hand over a new, refreshed or corrected page.

The "What pymrm adds" section must be truthful. If the page merely reproduces
the original with no extension, write that. Do not manufacture an improvement,
and do not describe agreement as good when the metric says otherwise — the
agreement number is printed on the page and checked by CI.
