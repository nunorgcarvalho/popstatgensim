## 10. Task breakdown

This is the breakdown as designed on 2026-11-30. The coordinator has since split, merged and
re-assigned tasks (for example a follow-up to C5 for the amendments made after the slice); the
live state of every task is in thesisMgr's task files, not here.

Branches: psgs **`integration`** (new, from `beta`); simmgr **`v2`**; pathMgr
**`integration`**; psgw **`verification`** from `restructure` (subject to decision U2). Models:
Sonnet unless noted; Opus where the task is mostly judgment; Haiku for mechanical sweeps.
Each task is one commit series with tests, and ends with the acceptance check stated.

**Milestone after wave 2: a vertical slice.** One structural check (`Random-mating`), one
claim (`eq:rhog-t`) and one sweep (`Large-Ne` justifying `Random-mates-unrelated`), from a
hand-written plan through the local executor to a rendered report. The contracts in this
document may be amended after the slice, through the coordinator, before wave 3 builds on them.

### Wave 0 (alone, first: it touches many files)

| id | project | task | model | acceptance |
|---|---|---|---|---|
| V0 | psgs | Vocabulary renames: relation `spouses` to `mates` (and `parents_of_spouses`), value label `A_total` to `g`, new label `e`; relations moved to a registry with roles and symmetry | Haiku, reviewed by Sonnet | full test suite passes; no old name left outside `docs/archive/alpha_inventory.md` |

### Wave 1 (parallel; no dependencies beyond V0)

| id | project | task | model | acceptance |
|---|---|---|---|---|
| C1 | psgs | `checks/core/records.py`, `plan.py`: record types and their JSON, plan model, scope computation (`revoked_at`, `replaced_by`, `until`, `scope_as_of`) | Sonnet | JSON round trips; scope tests reproduce the in-force timeline of the psgw inventory (section 2.2) from a fixture |
| C2 | psgs | `checks/core/expr.py`, `latex.py`: expression tree, safe text parser, LaTeX-subset front end over a symbol table, numeric evaluation on labeled arrays | Opus | parses the left and right sides of a fixture of at least 30 results taken verbatim from the inventory's Part 3; every side it cannot parse is listed with the reason |
| C3 | psgs | Component tags, `capabilities()`, path predicates, named predicates | Sonnet | for every box whose primary type is structural, a fixture spec that satisfies it and one that violates it, with the right `because` |
| P1 | psgs | `study/`: `StudySpec`, `schedule` replacing `history`, `CohortSpec`, `complete`, `run_study`, the `complete` and `run` commands | Sonnet | `complete` is idempotent; `from_spec(c).spec() == c`; same complete spec gives identical arrays; seed resolution tested |
| Q1 | psgs | `quantities/` core: request grammar, variables on individuals and pairs, index sets, relation sets, statistics with standard errors (family jackknife), `evaluate`, the measurement record | Opus | reproduces `mate_correlations`, `segregation_variance`, `am_quantities` and `relative_covariance` on a toy population to floating point; cross-value pair statistics in both orders |
| S1 | simmgr | Tool protocol, canonical JSON and node identity, registry schema 3 (`nodes`, `edges`, `sheets`, `studies`, `study_nodes`, `attempts`, `plans`), one status vocabulary, one migration module | Opus | identity is stable under key order and changes with any spec field, behavior version or parent; a fake tool's graph is stored and read back |
| M1 | pathMgr | Result record writer, compiled-plan reader, expression tree to sympy | Sonnet | a fixture compiled plan loads; trees convert to expressions equal to hand-built ones |

### Wave 2 (after wave 1)

| id | project | depends | task | model | acceptance |
|---|---|---|---|---|---|
| Q2 | psgs | Q1 | Site-level variables and statistics: `x_std` and `A` at the reference frequency (G1), `h_m`, `h_p`, reduced `D` forms, `gamma` (G10), `mean_ld_score` (G12), `by=site` and `over=sites`, the materialization limit | Sonnet | each agrees with a dense direct computation on a small population |
| Q3 | psgs | Q1 | Transmission and IBD in psgw's coding: `T_m`, `T_p` (`T = 1 - strand`), `x_perp_*`, `Theta_uv`, site-averaged `Theta`, `f_site`, `baseline=` (G7, G9), `N_e` (G2) | Sonnet | `T` reproduces offspring haplotypes from parental ones; site-averaged kinship of full siblings is 1/4 within error; `N_e` close to the census size under random mating |
| Q4 | psgs | Q1 | Pedigree quantities and exact pedigree mode: `n_mrca`, `max_mrcas_violations` (G3), paths with several mating chains and `d_mu` (G6), coalescence-path counts (G8), `Pedigree` from a figure description | Opus | the five figure pedigrees give the values in their captions (R6, R7, R26, R27, R28) |
| Q5 | psgs | P1, Q1 | Redraws and designed pedigrees: effect redraws on fixed genomes as added traits with a draw key; founder redraw under fixed transmissions (G11); a population built on a given pedigree (G15) | Sonnet | redrawn effects leave genomes bit-identical; a designed pedigree with inbred parents gives the segregation variance of R19 |
| Q6 | psgs | Q1 | Estimators and records in the quantity registry (`cost="heavy"`, named `records`), measurement rows from `EstimateResult` | Sonnet | GREML and Haseman-Elston on one cohort share one GRM record; rows carry truth beside estimate |
| C4 | psgs | C1, C2, C3, P1 | `texdoc.py` and `compile.py`: anchors, document order, the sync report, the compiled plan (scenarios completed, structural predicates evaluated) | Sonnet | run on a copy of the real `.tex` with a fixture translation: all 34 boxes found, order matches the inventory, each of the seven sync findings is triggered by a test |
| C5 | psgs | C1, C2, C3, P1, Q1 | `engine.py`, `judge.py`, `executors.py` (local): requirements, one study per scenario, three-zone verdicts, aggregation modes, conditional claims, sweeps with tripping points, diagnosis, the `check` commands | Opus | the vertical slice runs; every judge rule has a test that flips its verdict with a wrong right side (D-0022) |
| S2 | simmgr | S1 | Sheets: scales, nested sets, product and zip axes, replicates per kind, expansion through `complete` and `plan`, the stored expansion | Sonnet | a sheet with two nested sets expands to the expected studies and shared nodes; an unknown path is an error |
| S3 | simmgr | S1 | Artifact store for any kind (completion marker, claim), `run-node`, the group runner with a cache of loaded parents, events | Sonnet | the two-stage tests' semantics carried over; a second run of a complete node is skipped; a claimed node is not run twice |
| M2 | pathMgr | M1 | Builder from a path-model spec (families, `stage`, pedigree by relation or figure), relation names shared with psgs | Opus | every relation name psgs registers that pathMgr supports builds; `am_first_generation` reproduces `Cov[g_o, g_m]` of R63 |

### Wave 3 (after the slice)

| id | project | depends | task | model | acceptance |
|---|---|---|---|---|---|
| C6 | psgs | C5 | `checks/report`: the HTML report, `report.md`, `results.json`, figures from record data | Sonnet, layout reviewed by Opus | the slice's report renders with typeset equations, in document order, with no hand-written text |
| C7 | psgs | P1, Q6, S1 | `integration/simmgr.py` (the seven node kinds, artifacts through `save` and `load`, automatic split of non-driving traits) and `SimmgrExecutor` | Sonnet | values of a split trait equal those of the unsplit study; every kind runs and reloads through a minimal in-test driver of the protocol (the run through simmgr itself is S7's end-to-end test) |
| S4 | simmgr | S2, S3 | Scheduler: ready frontier, packing with affinity, `one_per_job` kinds, waves, `--chain` with `afterany` and marker checks, `run --local` | Opus | a three-level graph runs locally and, with a fake `sbatch`, as chained arrays; a failed parent blocks only its descendants |
| S5 | simmgr | S3 | Status collection by node, retries, one resource model per kind with tool features | Sonnet | the existing classification tests pass on nodes |
| S6 | simmgr | S2 | `export-results`, hierarchy-aware selection, `diff-sheet`, `gc` | Sonnet | exported rows carry collection path, axes, replicates and node ids |
| M3 | pathMgr | M2 | Statement evaluators and the `check` command: identity by simplification, numeric path for `≈`, `not_applicable` reasons, decomposition attached | Sonnet | fixture claims give `holds`, `violated` with a difference, and `not_applicable` as designed |
| W1 | psgw | C4 | `document.yaml`, `symbols.yaml` (the 119 symbols of the inventory's Part 1, with the clashes resolved), `scenarios.yaml` | Opus | `check sync` reports no missing symbol for a fixture of 20 results taken from the inventory; every `psgs` binding resolves |
| W2 | psgw | W1, C3, C5, Q2-Q5 | `assumptions.yaml`: 34 boxes and 13 implicit assumptions with their checks | Opus | `check compile` succeeds; the in-force timeline equals the inventory's; toy scale runs |
| W3 | psgw | W1, C2, C5, Q2-Q5 | `claims.yaml`: the 64 results and the 41 definitions | Opus | `check sync --strict` passes; toy scale runs for every active claim |

### Wave 4

| id | project | depends | task | model | acceptance |
|---|---|---|---|---|---|
| C8 | psgs | C5, C6 | Migrate `validation/*.py` to plans; delete `validation/_common.py`, the `compare_*` functions of `cohort/measure.py` and scripts made redundant; re-point `theory/` docstrings (G16) | Sonnet | the migrated plans reproduce the verdicts of `docs/validation_report.md` at toy size |
| S7 | simmgr | S4-S6, C7 | Remove the old pipelines and demos; `SubprocessTool` with the toy non-psgs simulator; end-to-end test with psgs | Sonnet; deletions by Haiku | both tools run a sheet end to end; no reference to the removed modules remains |
| W4 | psgw | W2, W3, C6, C7, M3, S7 | The full verification: toy, then full sizes and sweeps on Slurm; merge psgs and pathMgr results; the report; a findings list | Opus, coordinator review | report generated in document order; every `discrepancy` verified one level down before it is reported (D-0020) |
| W5 | psgw | W4 | Remove the v1-era `simulation/` folder once the user agrees it is superseded | Haiku | folder gone; README of `verification/` describes the replacement |

Deferred, not in this breakdown: the simmgr dashboard on registry schema 3; the psgw HTML
view; fan-in nodes in simmgr; estimator claims in the translation; moving the figure script's
asserts into claims.
