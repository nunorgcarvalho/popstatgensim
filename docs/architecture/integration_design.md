# Integration design: spec sheets, derived quantities, checks, the psgw translation, simmgr's job graph, pathMgr

Status: design, 2026-11-30, branch `wt/worker-general-20261130-171552` (from `beta`). Written for
the coordinator and the workers who will implement it. Sections marked **[contract]** are
interfaces that parallel tasks are built against; change them only through the coordinator.
Section 11 lists every decision that is the user's, with the default the design uses until the
user rules and what changes under each answer.

Inputs: `docs/integration/psgw_v2_inventory.md` (this repository; cited as "the psgw inventory",
with its IDs `S<n>`, `A<n>`, `I<n>`, `R<n>`, `G<n>`, `V<n>`, `Q<n>`, `C<n>`), simmgr branch `v2`
`docs/inventory_2026-11.md`, pathMgr branch `integration` `docs/inventory_2026-11.md`,
`docs/architecture/beta_design.md`, `validation/`, the psgw document
`relative_covariance.tex` (branch `restructure`), and the thesisMgr decision ledger (cited as
`D-00nn`).

Short names: **psgw** = popstatgenwriteups (theory), **psgs** = popstatgensim (simulation),
**simmgr** (running many simulations), **pathMgr** (path analysis).

## 0. The design in one page

1. **psgs is the hub; the contracts are plain data.** No new repository. psgs gains a generic,
   import-light package `popstatgensim.checks` that owns the check framework. The other projects
   meet psgs only through three versioned plain-data formats: the **complete spec** (JSON), the
   **compiled plan** (JSON), and the **result record** (JSON). simmgr imports nothing from psgs,
   pathMgr imports nothing from psgs, psgw holds only data and a short driver.
2. **A simulation follows a spec sheet.** One schema, the psgs **study spec**: a population
   (with its schedule of mating phases), cohorts sampled from it, and measurements requested on
   them. Expansion fills every default, resolves every seed, and returns a **complete spec** in
   which nothing is implicit. simmgr produces many complete specs from a template with axes and
   replicates, splits each into nodes, and identifies each node by the hash of its complete spec
   and its parents.
3. **Derived quantities are a small algebra, not a list of functions.** A quantity is a
   *statistic* of *variables* over an *index set* at a *generation*, returned with its sampling
   uncertainty. Variables, relations and statistics use psgw's notation and terms. Anything that
   does not fit is a registered function; an estimator is a registered function marked heavy.
4. **Checks are plan, execute, judge.** A check never simulates. It states what it needs
   (specs and quantities), an **executor** produces measurement records (in process, or through
   simmgr on Slurm), and a pure function judges the records. The three kinds the user asked
   for are a **structural** check (a predicate over the complete spec), a **derived** check (a
   measured deviation against a tolerance, with a three-zone verdict), and a **sensitivity**
   check (a sweep that reports where a downstream tolerance trips).
5. **Scope is data.** Assumptions enter and leave force at anchors in the document; the set in
   force at any claim is computed, never typed. Every claim is checked under named
   **scenarios** (spec sheets), and each scenario is tested structurally against the
   assumptions in force.
6. **The translation quotes the document.** The files beside the `.tex` anchor every entry to a
   box id, an equation label, or a quoted fragment, never to a line number. A sync tool reports
   stale anchors and untranslated boxes and equations, so the translation follows the `.tex`.
   Equations are entered as the document's own LaTeX; leaf terms are looked up in a symbol
   table that binds each to a quantity.
7. **simmgr's registry becomes a graph.** Nodes (population, traits, cohort, records, measure,
   estimate, export) and edges, content-addressed, with the Slurm packing layer operating on
   the ready frontier. Sharing a population or a sample between many estimators is a
   consequence of content addressing; fanning heavy nodes out one per job is a declared property
   of the node kind.
8. **pathMgr reads the same compiled plan** and returns the same result record with
   `method: symbolic`, or `not_applicable` with a reason.
9. **One report**, generated from the compiled plan and the result records, in document order.

## 1. Where shared infrastructure lives **[contract]**

### 1.1 Decision

**psgs is the hub and the shared contracts are versioned plain-data formats. There is no shared
code package and no new repository.**

```
                 psgw (data only)                       simmgr (generic)
   translation YAML + driver beside the .tex      sheets, node graph, Slurm
            |  read by                               ^ implements the tool protocol
            v                                        |  (no import in either direction)
   popstatgensim.checks  ------------------------  popstatgensim.integration.simmgr
   plan model, scope, expressions, quantities,
   judge, texdoc sync, plan compiler, report
            |  writes
            v
   compiled plan (JSON)  ---- read by ---->  pathmgr.genetics.statements
   result records (JSON) <--- written by ---  (no psgs import)
```

Dependency rules:

| project | may import | must not import | speaks |
|---|---|---|---|
| psgs | numpy, numba; optional falconer, matplotlib, PyYAML | simmgr, pathMgr | complete spec, compiled plan, result record |
| simmgr | stdlib, numpy/scipy (resource model), PyYAML | psgs, pathMgr | complete spec (opaque JSON), artifact manifest, result record (opaque rows with conventional fields) |
| pathMgr | sympy, its own stack | psgs, simmgr | compiled plan, result record |
| psgw | none (data); its driver calls the psgs and pathMgr command lines | | translation YAML |

Why this and not the alternatives:

- **A shared core package** (a fifth repository holding the plan model, expressions, result
  records) would give the cleanest code reuse, at the price of a new project to version,
  register and keep in step, for about 1,500 lines. The only code pathMgr would reuse from it
  is the expression tree and the record types; the compiled plan carries expressions already
  parsed (a JSON tree), so pathMgr needs about 150 lines of its own reader. simmgr reuses none
  of it. Rejected for now. `popstatgensim.checks.core` (section 1.2) imports nothing from the
  rest of psgs, so lifting it into its own package later is mechanical if a third consumer of
  the code appears.
- **Each project with its own readers and no hub** would duplicate the LaTeX front end and the
  scope rules, the two places where two implementations would drift.
- **simmgr depending on psgs** contradicts the requirement that simmgr run any simulator-like
  tool. **pathMgr depending on psgs** would make a symbolic tool install a simulator to read a
  file.

How each project stays standalone:

- **psgs** runs a study spec, computes quantities and runs a check plan with its in-process
  executor. It needs neither simmgr (which only adds scale) nor psgw (a check plan can be
  written by hand or in Python) nor pathMgr.
- **simmgr** runs any tool that implements its protocol (section 6.2). psgs ships one
  implementation; simmgr ships a subprocess wrapper for tools that are command-line programs.
- **pathMgr** keeps its scope boundary: the statement evaluator lives in `pathmgr.genetics`,
  takes a compiled plan, adds no data input and nothing to `pathmgr.core`.
- **psgw** builds its PDF without any of this. The translation is additional files.

### 1.2 The new packages in psgs

```
src/popstatgensim/
  checks/
    core/         no imports from the rest of popstatgensim; stdlib + numpy only
      records.py      Estimate, Measurement, CheckResult, Verdict        (section 4.6)
      expr.py         expression tree, JSON form, safe text parser        (section 5.4)
      latex.py        LaTeX-subset front end over a symbol table          (section 5.4)
      plan.py         Plan, Assumption, Claim, Scenario, Symbol, scope    (sections 4, 5)
      judge.py        deviations, three-zone verdicts, regressions, sweeps (section 4)
      texdoc.py       reading a .tex for boxes, labels and quotes; sync   (section 5.3)
      compile.py      translation files + .tex -> compiled plan           (section 5.5)
    predicates.py   structural predicates over a complete spec            (section 4.2)
    engine.py       plan -> requirements -> executor -> judge             (section 4.1)
    executors.py    LocalExecutor; SimmgrExecutor (writes sheets, reads results)
    report/         compiled plan + result records -> HTML                (section 8)
  quantities/       variables, index sets, relations, statistics, registry (section 3)
  study/            StudySpec, CohortSpec, MeasurementSpec, run_study       (section 2)
  integration/
    simmgr.py       the simmgr tool protocol, implemented without importing simmgr
```

Command line (one entry point, `python -m popstatgensim`, subcommands): `complete` (spec in,
complete spec out), `run` (a study spec, writing artifacts and measurement records), `check
compile | plan | run | judge | sync | report`. Every subcommand reads and writes files, so the
psgw driver and simmgr call psgs without importing it.

### 1.3 The shared vocabulary

The user's rule is that psgw's symbols and terms are used for all downstream purposes. Concretely:

- The quantity API's public names are psgw v2's: values `y`, `g`, `e`; genotypes `G` (counts),
  `x` (centered), alleles with parent of origin `m`, `p`; site parameters `p`, `q`, `beta`;
  `V_A`, `V_E`, `V_Y`, `h2`; `rho_y`, `rho_g`; `Theta` (coefficient of kinship), `pi`
  (coefficient of relatedness), `f` (coefficient of inbreeding), `A` (genotypic similarity);
  `D_gametic`, `D_nongametic`, `gamma` (allelic marginal effect size); distances `d_mu`
  (mating), `d_lin` (lineal), `d_deg` (genetic degree); `T` (transmission indicator); `N_e`.
  A tilde in psgw is the suffix `_std` (`x_std`, `beta_std`); a hat meaning "expected given the
  pedigree" is the suffix `_hat` (`Theta_hat`, `f_hat`, `pi_hat`).
- Terms follow the document: *mates* (not spouses), *genetic value* (not breeding value),
  *genotypic similarity*, *full-relatives* and *half-relatives*, *lineal*, *IBD state*.
  psgs's relation `spouses` is renamed `mates`; the value label `A_total` becomes `g`; a new
  label `e` is the sum of a trait's non-genetic components (inventory G4). No aliases are kept
  (no backwards compatibility).
- Where psgs's convention differs from psgw's, the quantity API follows psgw and converts at
  the boundary, in one place. The known cases: psgw's `T = 1` means the parent's maternal
  allele was passed on, psgs's `strand = 0` means the same, so `T = 1 - strand`; psgw
  standardizes with `p_k` over all `M` variants, psgs's `GenotypeView` with the in-sample
  frequency over polymorphic sites (G1); psgw's kinship averages over variants, psgs's
  `ibd_sharing` weights by centimorgans.
- The machine-readable vocabulary is the symbol table of the translation (section 5.2). A
  test in the driver asserts that every symbol bound to a psgs name resolves in psgs's registry,
  so the two cannot drift apart silently.

## 2. The spec sheet **[contract]**

### 2.1 Three objects

| object | what it is | who writes it | who reads it |
|---|---|---|---|
| **spec sheet** | what a person writes: a study with only the fields they care about; optionally axes and replicates | the user, the psgw translation (`scenarios.yaml`), a check plan | psgs (`complete`), simmgr (expansion) |
| **complete spec** | the same study with every field present, every default written out, every seed resolved; depends on nothing but itself and the tool's behavior version | psgs `complete` | psgs `run`, simmgr (hashing, node planning), structural predicates |
| **node spec** | the part of a complete spec that one node needs, plus references to its parent nodes | the tool's `plan` | simmgr (identity, scheduling), the tool's `run` |

"One schema used by psgs and simmgr" means: the complete spec is defined by psgs and is the only
thing simmgr hashes, stores and hands back. simmgr's own layer on top (axes, replicates, sets) is
generic and addresses fields of the spec by path, so it works for any tool's spec.

### 2.2 The study spec (psgs)

All classes are `core.spec.Spec` subclasses (frozen, validated, JSON round trip), so the existing
machinery supplies coercion, error locations and `to_dict()`.

```yaml
schema: psgs.study/1
population:
  schema: psgs.population/1
  genome:    {kind: unlinked, n_sites: 2000}
  founders:  {kind: independent, n: 20000, afs: [uniform, 0.05, 0.95]}
  traits:
    y:
      components:
        - {kind: additive, name: A, var: 0.5}
        - {kind: noise, name: E, var: 0.5}
  mating:    {assortment: null}
  structure: null
  seed:      {project: 1, replicate: 0}      # resolved to an integer by `complete`
  schedule:                                   # phases, in order; what `pop.run` calls replay
    - {generations: 2}
    - {generations: 10, mating: {assortment: {on: y, r: 0.4}}}
  keep_genotypes: all
cohorts:
  latest:  {generations: [-1]}
  parents: {generations: [-2]}
  sample:  {from: latest, n: 5000, unrelated: null, seed_key: 0}
measurements:
  - {id: va_t,   quantity: "var(g)", on: {generation: each}}
  - {id: rho_y,  quantity: "corr(y[i], y[j]; pairs=mates)", on: {generation: each}}
  - {id: greml,  quantity: "estimator.greml", on: {cohort: sample}, args: {trait: y, components: [snp]}}
```

- **`population.schedule` replaces `history`.** Today `pop.spec()` records the `run` and
  `add_trait` calls that happened; a spec sheet has to state them in advance. A phase is a
  number of generations with optional `mating`, `structure` and `deme_map` overrides that stay
  in force, exactly the arguments of `Population.run`. `Population.from_spec(spec)` constructs
  and runs every phase; `pop.spec()` returns the same object, complete. `add_trait` operations
  move to the `traits` node (section 6.1) and are recorded in `population.added_traits` when
  done interactively.
- **Cohorts are named and may derive from one another** (`from:`), mirroring `Cohort.subset`,
  `sample`, `unrelated`, `ascertain`, `with_parents`. A cohort is always a set of individuals;
  the whole of one generation is the cohort `{generations: [g]}`. This is what "computed from a
  population or a cohort" means throughout: a quantity is evaluated on a cohort, and the
  population-level value is the value on a census cohort.
- **Measurements are part of the spec**, so recorders are derived from the spec instead of
  being callables outside it. `on.generation: each` asks for one value per generation; the
  engine decides whether that needs a recorder during the run (section 3.6).

### 2.3 Defaults and expansion

`complete(sheet) -> complete spec` is one function in psgs (`study.complete`, CLI `python -m
popstatgensim complete`). It:

1. parses the sheet through the `Spec` classes (unknown keys and bad values fail with a
   location, as today);
2. writes every field, including those left at their default (`Spec.to_dict()` already does);
3. **resolves what would otherwise be decided at run time**: the seed (below); a fraction
   `n_causal` to a count; preset names (`Partners.preset("uk_1970")`, `GenomeMap.human_like`)
   stay as their name plus the preset's version, because they expand to large arrays;
4. records `tool: {name: popstatgensim, behavior: {<kind>: <int>}}` (section 2.4);
5. is idempotent: `complete(complete(s)) == complete(s)`, and
   `Population.from_spec(c).spec() == c["population"]` for a complete `c`. Both are tests.

Values that are chosen by an algorithm at run time but are a pure function of the spec
(`storage: auto`, block sizes) stay symbolic; "complete" means *nothing depends on anything but
the spec and the tool's behavior version*, not that every internal choice is spelled out.

**Seeds.** A sheet gives `seed: {project: <int>, replicate: <int>}` or an integer. `complete`
turns the first form into an integer, `seed = H(project, replicate, H(population spec without
its seed))`, so two different populations never share a random stream and a replicate index
means the same thing everywhere. Cohort sampling and effect redraws use psgs's named streams
with explicit keys (`seed_key`), never a second seed, so a cohort is reproducible from the
population's seed. simmgr sets `replicate` when it expands replicates; nothing else in simmgr
knows about seeds.

**Sheet-level layering** (shared by psgs's sweeps and simmgr's sheets; twenty lines of code in
each, on purpose not shared):

```yaml
base: <a study spec, partial>
profiles:                      # named overrides, chosen at run time: toy sizes vs full sizes
  toy:  {population.founders.n: 2000, population.genome.n_sites: 200}
  full: {population.founders.n: 20000, population.genome.n_sites: 2000}
axes:                          # each key is a path into the study spec
  - product: {population.schedule[1].mating.assortment.r: [0.0, 0.3, 0.6]}
  - zip:     {population.founders.n: [2000, 20000], population.genome.n_sites: [200, 2000]}
replicates: {population: 6}    # per level; see section 6.3
```

A path is dotted, with `[i]` for list positions and `[name=A]` for the list item whose `name` is
`A`. Setting a path that does not exist in the complete base is an error (it catches typos that
today pass silently in simmgr).

### 2.4 Versioning and hashing

- **`schema`** on each spec kind (`psgs.population/1`): bumped when a field is added, removed or
  changes meaning. `complete` upgrades older sheets where the upgrade is unambiguous and
  refuses otherwise.
- **Behavior version** per node kind, an integer the tool declares (`population: 3`): bumped by
  hand when the same complete spec would produce different output (a changed random stream, a
  fixed bug in a kernel). It is part of a node's identity. The git description of the tool is
  recorded in every artifact as provenance and is **not** part of identity, so ordinary commits
  do not invalidate stored populations.
- **Node identity** = `sha256` of the canonical JSON of `{kind, schema, behavior, spec, inputs}`
  where `inputs` maps input names to parent node identities. Canonical JSON: sorted keys, no
  whitespace, integers as integers, floats by shortest round-trip representation, NaN
  forbidden. The first 16 hexadecimal digits are the displayed id.
- **A changed default re-identifies exactly the runs it changes.** Because identity is taken
  over the complete spec, a sheet that set the field explicitly keeps its nodes, and a sheet
  that relied on the default gets new ones. simmgr stores the sheet as written beside the
  complete spec, so `simmgr diff-sheet` can show which completed fields moved between two tool
  versions. This answers question 3 of the simmgr inventory.
- **Large arrays in specs** (explicit `effects`, `FromArrays` founders) are written to a sidecar
  `.npz` and replaced in the spec by `{"$array": <sha256>, "shape": ..., "dtype": ...}` before
  hashing, so specs stay small and identity still covers the data.
