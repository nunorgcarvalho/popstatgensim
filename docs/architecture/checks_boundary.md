# The boundary of the verification engine (`popstatgensim.checks`)

Status, 2026-12-08: the engine is an optional extra of popstatgensim (decision D-0094). Its own
package is for later, when the thesis integration work settles. This note records where the line
runs today and what is general API against what belongs to one document, as input for the later
move of the document-specific parts (probably to the popstatgenwriteups repository).

## The extra and the marker

- `pip install popstatgensim[checks]` installs what only the engine needs: SymPy
  (`checks.symbolic`) and threadpoolctl (the BLAS share of each pool worker in
  `checks.executors`, optional at run time). It replaces the old extra `symbolic`.
- PyYAML is **not** in the extra: the simulator reads YAML itself (`cli.read_sheet` for study
  sheets, `Ascertainment.from_yaml`), so it is a core dependency. The YAML 1.2 loader both use
  lives in `core/yamlio.py`.
- Tests: every test under `tests/checks/` carries the marker `checks` (set in
  `tests/conftest.py`), and so do the executor tests elsewhere (`tests/integration/
  test_local_graph.py`, `test_simmgr_executor.py`, three `SimmgrExecutor` tests in
  `test_simmgr_tool.py`, and `tests/core/test_threads.py::test_pool_workers_get_their_share`).
  Without the extra the marked tests are skipped.
- `pytest -m "not checks"` runs the simulator's tests only; `pytest -m checks` the engine's.
- `tests/test_checks_boundary.py` imports every module of the simulator with SymPy and
  threadpoolctl hidden and fails if any of them imports the engine.

## Couplings left in place

- **Record types.** `quantities/` builds its results as `Estimate` and `Measurement` from
  `checks.core.records` (standard library and numpy only). These are the simulator's
  measurement records, not the engine's: they should move to the simulator's side (for example
  `quantities/records.py`, with `checks.core.records` importing them) when the engine becomes
  its own package. The boundary test allows exactly this module.
- **`checks.executors.run_one`** (run one complete study spec, return its measurement records)
  is a general simulator entry point used as a reference by simulator tests
  (`tests/quantities/test_api_edges.py`, `tests/integration/test_simmgr_tool.py`). It belongs
  with `study/` or `integration/` rather than with the engine's executors.
- **The command line.** `cli.py` holds the `check` subcommands next to the simulator's
  commands; each imports the engine inside the command, so the simulator never loads it.

## General API against document-specific code

General (stays in psgs, or in the engine's own package later): nothing here names a document.

| Module | What it is |
|---|---|
| `checks/core/expr.py` | expression trees, their JSON form, evaluation |
| `checks/core/latex.py` | LaTeX subset front end over a symbol table; macros are data (`MacroTable.from_sty`) |
| `checks/core/plan.py` | the plan model: assumptions, claims, scenarios, symbols, scope |
| `checks/core/compile.py` | translation plus `.tex` to the sync report and the compiled plan |
| `checks/core/judge.py` | pure verdict functions, tolerance policy |
| `checks/core/records.py` | record types (see the coupling above) |
| `checks/core/digest.py`, `synclock.py` | plan and item digests; the sync lock |
| `checks/lowering.py` | claims to quantity requests |
| `checks/predicates.py` | structural predicates over a complete psgs spec |
| `checks/engine.py` | plan to requirements to judged records |
| `checks/executors.py`, `sidecars.py`, `codeversion.py` | running studies; simmgr dashboard files; code provenance |
| `checks/translation.py` | reading a translation directory (any document) |
| `checks/report/` | the HTML and Markdown report, the reader bundle |
| `checks/symbolic/normal.py`, `steps.py`, `premises.py`, `domains.py` | the SymPy rewrite machinery |

Mixed (general machinery shaped by the psgw document's conventions; split when moving):

| Module | General part | Document-specific part |
|---|---|---|
| `checks/core/texdoc.py` | locating anchors, labels, headings and quotes in a `.tex` | the box environments `assumption`/`approximation`, the typed psgw markup, and `load_items`, which runs psgw's `scripts/extract_items.py` (`$PSGW_EXTRACT_ITEMS`, `$PSGW_CONFIG`) |
| `checks/symbolic/adapter.py` | expression trees to SymPy | the psgw extractor's JSON keys (schema 1 and 2); by design the only module that knows them |
| `checks/symbolic/document.py` | per-item checking and its report | input is the psgw extractor's JSON |
| `checks/symbolic/vocabulary.py`, `operators.py` | indexed families; moment operators over a context | family names follow the psgw symbol table; the contexts are the values of psgw's `over` key |
| `checks/core/plan.py` | (general) | the field `ref`: ids in the psgw inventory (documentary only) |

Document-specific (candidates for the move to popstatgenwriteups):

| Path | What it is |
|---|---|
| `checks/symbolic/relative_covariance.py` | hand-encoded identity steps of `relative_covariance.tex` (provisional ids) |
| `tests/checks/fixtures/translation/` | the translation of `relative_covariance.tex` (psgw commit f0d1518) |
| `tests/checks/fixtures/psgw_*` | psgw macros, symbols, results, items and timeline fixtures |
| `tests/checks/test_psgw_document.py`, `test_psgw_texdoc.py`, `test_symbolic.py` | tests against the document and its fixtures |
| `tests/helpers/psgw_doc.py` | reads the document from the psgw checkout |
| `docs/integration/psgw_v2_inventory.md` | the inventory of the document's claims |

The `slice/` and `synthetic/` translations under `tests/checks/fixtures/` are the engine's own
test documents and stay with it.

## Splitting the two largest files

The audit (L1) named `checks/engine.py` (3,658 lines) and `checks/core/compile.py` (2,275) as
worth splitting by stage. `engine.py` is one class, `Engine`, whose build, requirements and judge
stages share state through `self` (checks, leaves, relation sets); splitting it means mixins or a
state object, not a clean move, so it was not split now. `compile.py` is module-level functions
that share a `_Collector` (findings) and the translation; it would split into stage modules
(binding and templates, sync and lock, definitions, assumptions and claims, scenarios) with
little change to the code, but tests import its private helpers, so it is left for the same
move. Both are better split when the engine moves to its own package.
