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

## 3. The derived-quantity API **[contract]**

Package `popstatgensim.quantities`. Ground truth only: a derived quantity reads the simulator's
state (genomes, pedigree, trait values, effects), never an estimate of it. Estimators enter the
same registry as heavy functions (section 3.7) and are kept apart in reports.

### 3.1 Anatomy of a quantity

A quantity is a **statistic** of one or more **variables**, taken over an **index set**, on a
**cohort** at a **generation**, and it returns an **estimate with its uncertainty**.

```
corr( y[i], y[j] ; pairs=mates )          on {generation: each}
 |      |             |                        |
 statistic  variables (with roles)  index set   where and when
```

Every request has two equivalent forms: a short text form, used in spec sheets and translation
files, and a canonical dict form, which is what records store and what the text form parses to
(`quantities.parse(text) -> dict`, `quantities.format(dict) -> text`). The grammar is
`statistic(arguments; options)`; arguments are expressions over variables (`+ - * / **`,
`log`, `log2`, `sqrt`, `abs`, comparisons), parsed with the same safe parser as section 5.4.

### 3.2 Variables

A variable is a named value per unit. The unit decides which index sets it can be used with.

| unit | variables (psgw symbol in brackets) |
|---|---|
| individual | `y` [`y_i`], `g` [`g_i`], `e` [`e_i`], any `component` by name (`A`, `E`, ...), `g_perp` [`g^\perp_i`], `h_m`, `h_p` (the genetic value carried by the maternal and by the paternal haplotype, `g = h_m + h_p`), `f` [`f_i`, realized], `f_hat`, `n_offspring`, `n_mates`, `sex`, `deme`, `generation`, any attribute column |
| individual and site | `G` [`G_{ik}`], `x` [`x_{ik}`], `x_std`, `G_m`, `G_p`, `x_m`, `x_p` [`x^{(u)}_{ik}`], `T_m`, `T_p` [`T^{(u)}_{ik}`, in psgw's coding], `x_perp`, `x_perp_m`, `x_perp_p`, `f_site` [`f_{ik}`] |
| site | `p` [`p_k`, the reference frequency; see decision V1], `q`, `p_now` (realized in the cohort), `beta`, `beta_std`, `is_causal` |
| pair | `Theta`, `pi`, `Theta_hat`, `pi_hat`, `A` [`A_{ij}`, at the reference frequency over the chosen sites], `IBS`, `d_deg`, `d_mu`, `d_lin`, `n_mrca` |
| pair, site and two parents of origin | `Theta_uv` [`\Theta^{(uv)}_{ijk}`] and the allele product `x_u[i]*x_v[j]` |

- **Roles.** In a pair statistic `v[i]` and `v[j]` are the two members, in the relation's
  stated order (section 3.3). On an individual, `v[mother]` and `v[father]` read the parents'
  value: `var(g - 0.5*g[mother] - 0.5*g[father])` is the segregation variance, and
  `slope(x_m ~ x_m[mother] + x_p[mother]; by=site)` is the regression of result R8.
- **Traits.** A request names its trait (`trait: y`); in a multi-trait expression a variable is
  qualified (`edu.g`).
- **Each variable declares what it needs**: trait values, genotypes, haplotypes, founder origin,
  transmission records, or pedigree to some depth, for which generations. The engine uses this
  to refuse a request the population cannot serve (with the existing `MissingDataError`) and to
  schedule requests that must run during the simulation (section 3.6).
- **Adding a variable** is one decorated function in `quantities/variables.py`; nothing else
  changes. The gaps G1, G4, G7, G9 and G10 of the psgw inventory are variables to add.

### 3.3 Index sets and relations

| option | meaning |
|---|---|
| (none) | the individuals of the cohort |
| `pairs=<relation or relation set>` | pairs of individuals; a set gives one value per relation |
| `over=sites` | the units are sites (for site-level expressions such as `sum(2*p*q*beta*gamma; over=sites)`) |
| `by=site \| generation \| deme \| round \| sex \| <attribute>` | one value per group; the result is a labeled vector |
| `sites=all \| causal \| <named mask> \| sample(n)` | which sites a genotype-level variable ranges over |
| `where=<expression>` | keep the units for which it is true (`where=Theta_uv == 0`) |
| `members=both \| anchored` | for pairs: both members in the cohort (default), or only `j` |

**Relations** live in one registry (`population/relations.py`, replacing the dictionary in
`population/relatives.py`). An entry has a name, whether it is symmetric, the meaning of the
roles `i` and `j`, an enumerator over a pedigree, and, where it has one, its path signature.

- Names: `mates`, `parent_offspring`, `mother_offspring`, `father_offspring`,
  `grandparent_grandchild`, `full_siblings`, `maternal_half_siblings`,
  `paternal_half_siblings`, `half_siblings`, `step_siblings`, `avuncular`, `half_avuncular`,
  `first_cousins`, `half_first_cousins`, `first_cousins_once_removed`, `second_cousins`,
  `parents_of_mates`, `self`, and two sampled relations: `unrelated` (random pairs of one
  generation with zero pedigree kinship to a stated depth) and `random` (random distinct pairs).
  Any `PathSignature` is also a relation.
- Role order: for `mates`, `i` is the female and `j` the male (psgw's `m` and `p`); for lineal
  relations `i` is the ancestor; for symmetric relations a statistic of two different variables
  is computed over both orders (double entry) unless `symmetrize=false`.
- **Relation sets** are the shortcuts the user asked for:
  `nuclear_family = [mates, parent_offspring, full_siblings]`,
  `close_family = nuclear_family + [half_siblings, grandparent_grandchild, avuncular,
  first_cousins]`, `named = ` every named relation above. A plan may define more
  (`relation_sets:`). `pairs=nuclear_family+unrelated` is the concrete form of "independent
  across all pairs": one comparison per relation, each with its pair count.
- Under non-monogamy `mates` is every union, with `by=round` available, because mate
  correlations are not pooled across matching rounds (D-0013, D-0014).

### 3.4 Statistics and uncertainty

`mean`, `var` (denominator `n`, as psgs's truth does), `sd`, `cov`, `corr`, `sum`, `count`,
`fraction`, `quantile(p)`, and `slope(y ~ x1 + x2 + ...)`, which returns one labeled value per
coefficient including the intercept.

Every statistic returns an `Estimate`: `value`, `se`, `se_method`, `n_units`, `n_groups`.

| `se_method` | when |
|---|---|
| `analytic` | independent units (individuals of one generation in a large population, sites) |
| `jackknife` | pair statistics: delete-one-group over families (the union the anchor member was born to), so that overlapping pairs (three siblings are three pairs) do not understate the error |
| `exact` | pedigree quantities with no sampling (`Theta_hat` of a named relation); `se = 0` |
| `none` | not available; the judge then requires replicates |

The within-run standard error is a diagnostic. **The judge's standard error is the spread
across replicates** (D-0015), and values from several generations of one replicate are one
path, never independent observations (D-0017): a request with `generation: each` yields one
vector per replicate, and any pooling over generations happens per replicate before replicates
are compared.

### 3.5 The measurement record

One request evaluated on one cohort gives one `Measurement` (JSON):

```json
{"schema": "psgs.measurement/1",
 "id": "rho_y", "quantity": {"stat": "corr", "args": ["y[i]", "y[j]"], "pairs": "mates"},
 "on": {"cohort": "latest", "generation": 12},
 "index": {"name": "generation", "labels": [3, 4, 5]},
 "value": [0.398, 0.401, 0.396], "se": [0.006, 0.006, 0.006], "se_method": "jackknife",
 "n_units": [10000, 10000, 10000],
 "provenance": {"node": "a1b2...", "replicate": 0, "tool": "popstatgensim 0.9.0+g56fb258"}}
```

A scalar has no `index`. Values larger than a few thousand numbers go to a sidecar `.npz` and
the record holds its path and digest. Records are what executors return, what simmgr stores and
exports, and the only thing the judge reads.

### 3.6 Evaluation

- `quantities.evaluate(pop, cohort, requests) -> list[Measurement]` evaluates a batch on a
  `QuantityContext` that caches variables, pair lists, pedigree kinship of pair lists and
  decoded genotype blocks, so many requests share one pass over the genome.
- **During or after the run.** A request whose generations still have what it needs after the
  run is evaluated then. A request that needs genotypes of a generation the store will have
  dropped is evaluated by a recorder at that generation, generated from the spec. With the
  mosaic store every generation stays decodable, so this only matters for dense stores.
- **Site-pair objects** (`D_gametic`, `D_nongametic` for `k != l`) are never materialized over
  all pairs by default. They are requested in a reduced form (their diagonal; the sums
  `sum_l beta_l D_{kl}` and `sum_l beta_l D_{k/l}`, which are covariances of an allele with
  `h_m` and `h_p` and cost one pass) or on `sites=sample(n)`. A request that would build more
  than a set number of entries fails with a message saying so.
- **Exact pedigree mode.** `quantities.evaluate` also accepts a bare `Pedigree` (no genomes):
  pair variables with a hat, distances and counts work; everything else raises. This is what
  claims of kind `ped` use, on hand-built pedigrees (section 4.5).

### 3.7 Registered functions and estimators

What the algebra cannot express is a registered function:

```python
@quantity("N_e", units="cohort", needs=("origin",), cost="light")
def effective_size(ctx, *, n_pairs=200_000, seed_key=0) -> Estimate: ...
```

The first functions to register come from the psgw inventory's gaps: `N_e` and the realized IBD
probability between random members of a generation (G2), `max_mrcas_violations` and
`n_mrca` (G3), `mean_ld_score` over all site pairs (G12), `rank_one_fit` of a cross-mate
covariance block (I5), `heterozygosity_ratio` (drift), path enumeration with several mating
chains and `d_mu` (G6).

**Estimators are registered functions with `cost="heavy"`** and a list of the records they
consume. The existing `estimators/registry.py` merges into this registry. In a study spec:

```yaml
records:
  grm_snp: {kind: grm, on: {cohort: sample}, args: {sites: all}}
measurements:
  - {id: greml, quantity: estimator.greml, on: {cohort: sample}, args: {trait: y, grms: [grm_snp]}}
  - {id: he,    quantity: estimator.he,    on: {cohort: sample}, args: {trait: y, grms: [grm_snp]}}
```

- An estimator returns its `EstimateResult`; each row becomes a `Measurement` named
  `estimator.greml:h2[snp]`, so estimates and truths sit in one table and a derived check can
  compare `estimator.greml:h2[snp]` with `var(g)/var(y)` like any two quantities.
- `records` (GRM, summary statistics, LD Scores, LD blocks) are named so that two estimators
  on the same sample share one matrix. In simmgr each record and each heavy measurement is its
  own node (section 6), which is what lets several estimators run in parallel on one stored
  sample.
- The psgw translation binds symbols to ground-truth quantities only, as the user specified.

### 3.8 What this replaces in psgs

`cohort/measure.py`'s measuring functions (`mate_correlations`, `segregation_variance`,
`am_quantities`, `relative_covariance`) become named bundles of requests
(`quantities.bundles`), keeping their printed tables. Its comparison functions
(`compare_to_theory`, `compare_trajectory`) and `validation/_common.py`'s `Check` are
superseded by check plans (section 4) and deleted when the validation scripts are migrated.
`traits/truth.py` stays as the convenience record it is, computed through the same variables.

## 4. The assumption- and approximation-checking API **[contract]**

Package `popstatgensim.checks`. Nothing here mentions psgw: a plan can be written in Python or
YAML for any purpose (the scripts in `validation/` become plans, section 9), and the psgw
translation is one plan among others.

### 4.1 Plan, execute, judge

```
plan (assumptions, claims, scenarios, symbols)
  |  compile: resolve scope; bind symbols; parse expressions            -> compiled plan (JSON)
  v
requirements: per scenario, ONE study spec holding every quantity any check needs,
              times replicates, times sweep values
  |  executor.run(study specs)                                           -> measurement records
  v
judge: pure functions of the records                                     -> result records
  v
report
```

- **A check never simulates and never touches a `Population`.** It declares quantity requests
  and a rule for judging their values. That makes the judge testable on stored records, lets
  one population serve every check of a scenario, and makes scaling out a property of the
  executor, not of the checks.
- **Executors.** `Executor.run(studies: list[dict]) -> Iterable[Measurement]`.
  `LocalExecutor(jobs=n)` runs complete study specs in this process or a process pool: this is
  psgs standing alone. `SimmgrExecutor` is two-phase: `check plan` writes a simmgr sheet,
  simmgr runs it on Slurm, `check judge --results <file>` reads the exported records. It
  writes and reads files and does not import simmgr.
- **Profiles.** Every scenario has a `toy` profile (seconds, for tests and for developing a
  translation) and a `full` profile (the sizes a report quotes), as `validation/` has today.

### 4.2 Structural checks: predicates over the complete spec

A structural check answers, with yes or no and a reason, whether a simulation *as specified*
satisfies an assumption. It reads the complete spec and nothing else, so it costs nothing and
runs before any simulation.

Three building blocks, all usable from a plan file:

1. **Path predicates** (pure data):
   `{path: population.genome.kind, equals: unlinked}`, with `equals`, `in`, `is_null`,
   `not_null`, `lt`, `le`, `gt`, `ge`; `every` and `some` over list items
   (`{every: population.traits.y.components, satisfies: {path: kind, in: [additive, noise]}}`);
   and a phase selector for anything set by the schedule
   (`{phase: all | first | last | <index>, path: mating.assortment, is_null: true}`).
2. **Named predicates** (psgs code, registered like quantities) for facts that need knowledge
   of the simulator: `trait.is_additive_phenotype(trait)`, `effects.symmetric(trait)`,
   `mating.is_random(phase)`, `mating.is_primary_am(phase, on)`, `founders.in_equilibrium()`.
3. **Combinators**: `all`, `any`, `not`.

Two mechanisms keep the simulator free to change, which is the user's condition on hard coding:

- **Component tags.** Each trait component class declares what it is: `role` (`genetic`,
  `environmental`), `reads` (a subset of `own_genotype`, `parental_genotype`, `own_value`,
  `parental_value`, `group`, `deme`, `attribute`, `noise`), `linear_in_genotype`,
  `is_interaction`. Effect-size distributions declare `symmetric`. Named predicates are written
  against tags, never against class names, so a component added later is classified by its own
  declaration. Example: `Additive-phenotype` holds when no component is an interaction between
  roles, every genetic component reads only `own_genotype`, no environmental component reads a
  genotype or a value, and the trait has no link.
- **Capabilities.** `popstatgensim.capabilities()` returns what the simulator can do at all
  (`mutation: false`, `overlapping_generations: false`, `multiallelic: false`,
  `ploidy: 2`, `values_change_after_birth: false`). An assumption that no psgs simulation can
  violate today (seven boxes of the psgw inventory: `Biallelic`, `Discrete-generations`,
  `Segregation`, `No-mutation`, `No-recent-mutation`, `Outbred-founders` at `t_B = 0`,
  `No-convergence`) is written as a predicate on a capability and reported as
  `by_construction`. If psgs gains mutation, the capability flips and the same predicate starts
  reading the spec's mutation rate, with no change to any plan.

Result: `holds` with the verdict `by_construction` or `holds`, or `violated` with `because`: the
spec paths that broke it and their values.

### 4.3 Derived checks: a measured deviation against a tolerance

A derived check compares two expressions of quantities (a left side and a right side, or a
quantity and a target) and asks whether their difference is small enough to ignore.

**The deviation.** For replicate `r`, `d_r = lhs_r - rhs_r`, both sides evaluated on the same
replicate, so shared noise cancels. `d` is the mean over replicates and `s` its standard error
(SD of `d_r` over `sqrt(R)`). With `R = 1` the within-run standard errors are combined if both
sides have one; otherwise the verdict is `inconclusive`.

**Measured inputs.** A symbol on the right side is bound to a *measured* quantity unless the
plan binds it to a spec parameter. Predictions are evaluated at measured `rho_y`, `rho_g`,
`V_A`, `V_Y` (D-0009, D-0012), per matching round where rounds differ (D-0014). This is a
property of the symbol bindings (section 5.2), so the rule is stated once.

**The tolerance** is the user's "when violation becomes alarming":
`{abs: 0.005}`, `{rel: 0.02}` (relative to `|rhs|`), or `{rel: 0.02, of: "var(y)"}` (relative
to a stated scale, needed when the target is zero). A plan has a default policy
(`tolerance: {exact: ..., approx: ...}`) and any entry may override it.

**The verdict has three zones**, from the interval `d ± z·s` (`z` from the plan, default 3)
against the band `[-tol, +tol]`:

| verdict | condition | meaning |
|---|---|---|
| `holds` | the interval lies inside the band | the deviation is credibly negligible |
| `violated` | the interval lies outside the band | the deviation is credibly too large |
| `inconclusive` | the interval straddles an edge | more replicates are needed; the result says roughly how many |

- A plain "agrees within its standard error" is not a verdict, because a noisy check would
  always pass (D-0022). A check holds only when it had the resolution to fail.
- The flag `nonzero_deviation` is set when `|d| > z·s` although the check holds: the claim is
  good to the tolerance and a real, smaller deviation was measured. This is how consistent
  small deficits (finding 6 of `docs/validation_report.md`) are reported without failing
  anything.
- `=` and `≈` use the same rule; they differ in the default tolerance and in that an
  approximation may state its expected error (`error_scale: "1/(2*N_e)"`), which the result
  reports next to the measured deviation.
- Claims of sign or inequality (`!=`, `>`, `<`) hold when the interval lies entirely on the
  stated side, beyond `min:` if one is given. The existing "bias as expected" checks are this.

**Indexed deviations.** When the two sides are vectors (over sites, generations, relations,
demes), `aggregate` says how to judge them:

| `aggregate` | rule | default for |
|---|---|---|
| `each` | one sub-result per label, `z` widened for the number of labels (Bonferroni); the overall verdict is the worst | generations, relations |
| `regression` | per replicate, regress the left side on the right across labels; judge `slope - 1` and the intercept against tolerances | sites, site pairs |
| `mean`, `rms` | reduce to a scalar per replicate, then judge as a scalar | on request |

Regression is the powerful form for per-site claims, where each site is noisy and the claim is
that thousands of them fall on a line (result R52 of the psgw inventory is stated that way).
The regressor is a realized quantity, so ordinary least squares is right and no
errors-in-variables correction applies (D-0025).

**Conditional claims** (`E[y_i y_j | Theta_ij] ≈ V_A pi_ij`): `mode: conditional` regresses a
unit-level left side on a unit-level right side over the units of an index set (slope 1,
intercept 0), with `also:` naming extra regressors whose coefficient should be 0. That last
form is the test for the two screening assumptions (`Kinship-screened`, `Degree-screened`).

**Statistics and plots.** Every result carries a tidy `table` (the rows behind the verdict,
including the intermediate quantities, D-0016) and a `figure`: a kind and its data, not a
drawing. Kinds: `interval` (one deviation in its band), `forest` (one interval per label),
`scatter` (left against right with the identity line), `series` (over generations),
`sweep` (section 4.4), `z_histogram` (site-level z-scores against the standard normal).
Rendering is done by `checks/report` and `plotting/`, so computation and plotting stay apart.

### 4.4 Sensitivity checks: where does the tolerance trip?

A sensitivity assumption ("`N_e` is large") has no truth value of its own; it is as good as the
downstream approximations it justifies. A sensitivity check is therefore a sweep:

```yaml
sensitivity:
  parameter: {population.founders.n: [250, 500, 1000, 2000, 5000, 20000]}   # or zip of several
  driver: "1/(2*N_e)"                # optional measured quantity for the horizontal axis
  replicates: 20
  targets: [Random-mates-unrelated.derived, eq:var-x, eq:additive-variance-effects]
```

At every value the target derived checks are judged as in section 4.3. The result holds, per
target, the curve of deviation and interval against the parameter (or the driver), and:

- `trips_between`: the last value at which the target holds and the first at which it does not;
- `trips_at`: the interpolated value where `|d|` crosses the tolerance;
- `margin`: the scenario's own value divided by `trips_at`.

The verdict for the scenario is `holds` when every target holds at the scenario's own value,
and the report states the margin ("the approximations it justifies hold down to `N` of about
900; this scenario uses 20,000"). If nothing trips inside the swept range the result says so
and gives the range. This is the operational meaning of "large": above the tripping point of
the named approximations at the plan's tolerances (decision V7).

A sweep is `values × replicates` populations. Locally that is a process pool; at report sizes
it is a simmgr sheet, which is the first place the two tools meet.

### 4.5 Assumptions, claims, scenarios and scope

**Assumption.** `id`; `kind` (`assumption`, `approximation`, or `implicit` for one the text
relies on without a box); `statement`; where it starts (an anchor); how it ends; its checks
(`structural`, `derived`, `sensitivity`, any subset); `justifies` (ids of approximations it is
the reason for, drawn in the report as a chain); `expect` (per scenario, `holds` or `violated`,
so that a violation the text itself announces is not reported as a surprise).

**Claim.** `id`; anchor; `relation` (`=`, `≈`, `!=`, `<`, `>`); `lhs`, `rhs`; `for` (what its
index letters range over: `{t: generations, k: sites, R: close_family}`); `methods`, a subset of

| method | what runs | tolerance |
|---|---|---|
| `simulation` | a derived check on a simulation scenario | the plan's |
| `pedigree` | exact evaluation on a hand-built pedigree, no sampling | floating point |
| `self` | a derived check of something true by construction: a test of the simulator | floating point |
| `symbolic` | pathMgr (section 7) | identity of expressions |

and `rests_on`, the assumptions its derivation cites. A claim that is qualitative
(`kind: qualitative`) is listed in the report as not checkable until it is given an operational
form.

**Scenario.** A named simulation spec sheet with profiles and a replicate count, or a named
hand-built pedigree (the pedigrees of the document's figures; abstract people, no data). A plan
normally has a handful: for the psgw document, a random-mating scenario, an
assortative-mating scenario started from random mating, small-population variants for sweeps,
and the figure pedigrees.

**Scope.** Every assumption has a start position and an end position in the order of the plan
(for a translation, the order of the document, section 5.3). The end is one of: never;
`revoked_at: <anchor>`; `replaced_by: <id>` (it ends where the replacement starts);
`until: <anchor>` (a temporary assumption, or one scoped to a section). **The set in force at a
claim is computed**: every assumption whose interval contains the claim's position. An item
may set `scope_as_of: <anchor>` to be judged as if it stood elsewhere, which the document's
appendices need (they "may refer to content established after its original reference").

**How a claim is judged in a scenario.**

1. Compute the set in force at the claim.
2. Evaluate each of those assumptions in the scenario: structurally always; derived and
   sensitivity where it has such checks. A scenario is **admissible** for the claim when every
   assumption in force holds structurally. The standard report runs each claim in admissible
   scenarios. A scenario built to break an assumption (a linked genome against
   `Independent-assortment`) is run on purpose and labeled as a violation study.
3. Judge the claim.
4. Attach a **diagnosis**:

| claim | assumptions it rests on | diagnosis |
|---|---|---|
| holds | all hold | `confirmed` |
| holds | some violated | `holds_despite`: the claim is robust to that violation here |
| fails | some violated | `explained`: names them, and says `expected` if the plan expected the violation |
| fails | all hold | `discrepancy` |

A `discrepancy` is the only outcome that says something is wrong, and it does not say what.
The symbolic method separates the cases as psgw's `simulation/README.md` already does: formula
against pathMgr disagreeing is an algebra error in the document; pathMgr against simulation
disagreeing is a simulator bug or an assumption that fails without its check noticing. A
suspected error in the document is verified one level down before it is reported (D-0020).

### 4.6 The result record

```json
{"schema": "psgs.check_result/1",
 "subject": {"type": "claim", "id": "eq:rhog-t"},
 "check": "derived", "method": "simulation", "scenario": "am_from_rm", "profile": "full",
 "verdict": "holds", "flags": ["nonzero_deviation"], "diagnosis": "confirmed",
 "lhs": 0.2391, "rhs": 0.2402, "deviation": -0.0011, "se": 0.0003, "z": -3.7,
 "tolerance": {"abs": 0.005}, "confidence_z": 3.0, "replicates": 6,
 "in_force": ["Additive-phenotype", "..."], "rests_on": {"GE-indep-within": "holds", "Primary-AM": "holds"},
 "table": [], "figure": {"kind": "series", "data": []},
 "messages": [], "provenance": {"nodes": ["a1b2..."], "tool": "popstatgensim 0.9.0+g56fb258"}}
```

- `verdict` is one of `holds`, `violated`, `inconclusive`, `by_construction`,
  `not_applicable` (with a reason), `not_run`, `error`. `method` is one of `spec`,
  `simulation`, `pedigree`, `self`, `symbolic`. pathMgr writes the same record.
- `check judge` exits non-zero when any result is `error`, any diagnosis is `discrepancy`, any
  assumption is `violated` where the plan expected `holds`, and, with `--strict`, when any
  result is `inconclusive`. Each judge rule has a test that feeds it a wrong right side and
  requires the verdict to flip (D-0022).
