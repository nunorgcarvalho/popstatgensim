# Integration design: spec sheets, derived quantities, checks, the psgw translation, simmgr's job graph, pathMgr

Status: design of 2026-11-30, amended on 2026-12-01 after the vertical slice (sections 3 to 5)
and with the user's rulings D-0032 to D-0038 (section 11). Written for the coordinator and the
workers who implement it. Sections marked **[contract]** are interfaces that parallel tasks are
built against; change them only through the coordinator. Section 11 lists the decisions that
are the user's: those ruled, and those still open with the default in use and what changes
under each answer.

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
      compile.py      translation (as data) + .tex -> sync report, plan   (sections 5.3, 5.7)
    predicates.py   structural predicates over a complete spec            (section 4.2)
    translation.py  the thin layer outside core: reads the YAML files, passes compile the
                    functions it needs (study.complete and the predicate evaluators)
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
  label `e` is `y - g`. By the user's ruling (D-0038), `g` is the genetic value of the
  individual's own genotype, whatever its form (additive, dominance, gene-by-gene
  interaction), and `e` is everything else, so an indirect genetic effect (a parent's genotype
  acting on the offspring's phenotype) is part of `e`. No aliases are kept (no backwards
  compatibility).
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
        - {kind: additive, name: additive, var: 0.5}
        - {kind: noise, name: noise, var: 0.5}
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

The example is abbreviated: the real field lists are those `pop.spec()` writes today (every
`Mating`, `Partners`, `Offspring` field and so on), and a phase of `schedule` has the fields of
an entry of today's `history` (`generations`, `mating`, `structure`, `deme_map`).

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
- **Exports are part of the spec** too: an optional `exports` section lists the bundles to
  write (each on a cohort, section 6.1), so that `complete` counts the genotypes they read
  when it resolves what the population keeps (section 2.3).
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
means the same thing everywhere. The population spec hashed is the population *node's* spec
(section 6.1): without the traits that do not drive mating, which cannot change the pedigree, so
studies that differ only in those traits have the same seed and share one population node.
Cohort sampling and effect redraws use psgs's named streams
with explicit keys (`seed_key`), never a second seed, so a cohort is reproducible from the
population's seed. simmgr sets `replicate` when it expands replicates; nothing else in simmgr
knows about seeds.

**Completion keeps shapes.** Every path a sheet may set must exist in the completion, because
that is how a sheet's paths are checked. So `complete` never replaces a structure by a value;
it adds. The completed seed is `{project, replicate, value}`: `value` is the resolved integer,
recomputed from `project` and `replicate` whenever `project` is not null, and taken as given
when the sheet wrote a plain integer (stored as `{project: null, replicate: null, value: n}`).
A replicate index set on a seed that was given as a plain integer is an error. Overrides
(profiles, axes, replicates) are always applied to the base **as written** and the result is
completed once; the completion of the base serves only to check that a path exists. Applying
an override to a completed spec would leave resolved values stale (a causal count resolved
from a fraction, after the number of sites changed).

**Draws below the population.** The study has one top-level field
`draws: {founders: 0, traits: 0, cohort: 0}`, so that each kind has a single path for its
replicate index. `draws.founders = r` keys the founders' random stream: the population is
simulated again with the `r`-th draw of founder alleles. Because psgs's streams are
independent by name, the pedigree and every transmission record are then identical to those of
draw 0 whenever nothing genetic drives mating or fertility (a tested invariant), which is what
"redrawing the founder alleles with the transmissions held fixed" means; a study that asks for
a founder draw while a trait drives mating is refused.
`draws.traits = r` gives every trait of the `traits` node its `r`-th effect draw on the same
genomes (0 is the draw the trait would have had if declared at construction);
`draws.cohort = r` gives every sampled cohort its `r`-th sample. The index is combined with
each entry's own `draw_key` or `seed_key`, which keep distinguishing entries within a study. A
node's spec contains the draw only when the node has something random to draw: a cohort
without a sampling step and a trait with explicit effects are unchanged by it, and stay shared
across replicates.

**What a population keeps is resolved from what is asked of it.** How many generations of
genotypes a population keeps is not left to a default that a later request may run into;
`complete` resolves `population.keep_genotypes` to the generations that are needed and writes
them out. The needs come from three places:

- the measurements: every variable declares what it reads (section 3.2), so a request at a
  generation needs that generation's genotypes or haplotypes (and the parents', for a variable
  that reads a parent);
- `redraw`, a study field listing the levels the study must be able to redraw
  (`redraw: [traits]`). It is a property of the scenario, the same in every study of it
  whatever its draw index, so that draw 0 and draw 7 have the same population node. For
  `traits`, every trait that can leave the population node does (section 6.1), and the
  population keeps the genotypes of the generations at which those traits are measured, plus
  the generation before for a component that reads the parents' genotypes, plus every earlier
  generation for one that reads the parents' values. For `founders` nothing has to be kept: a
  founder draw is a new simulation with the founders' stream keyed, and the transmissions come
  out identical (above);
- an explicit `keep_genotypes` in the sheet, which may ask for more and is an error if it asks
  for less than the needs.

Two refusals protect the meaning of a draw. A draw index other than 0 for a level that is not
in `redraw` is an error: a draw must never be silently without effect. And a trait that
cannot leave the population node (it drives mating or fertility, or its effects are correlated
with those of a trait that does) is not redrawn: the genomes depend on its effects, there is no
such thing as redrawing them on fixed genomes, and a claim about it needs replicate
populations instead. `redraw: [traits]` therefore redraws the traits that can move and leaves
the others as they are, which is what a study with one trait driving mating and another one
riding on the same genomes wants; it is refused only when no trait can move at all. Three
guards keep an ensemble from being degenerate: the compile step refuses a claim at level
`traits` that reads a trait which stays in the population node in one of its scenarios,
naming the trait; `complete` records in the complete spec which traits a redraw covers; and
the judge reports an ensemble whose draws are identical as an error, whatever the cause.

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
| individual | `y` [`y_i`], `g` [`g_i`], `e` [`e_i`], any `component` by name (`additive`, `noise`, ...), `g_perp` [`g^\perp_i`], `h_m`, `h_p` (the genetic value carried by the maternal and by the paternal haplotype, `g = h_m + h_p`), `f` [`f_i`, realized], `f_hat`, `n_offspring`, `n_mates`, `sex`, `deme`, `generation`, any attribute column |
| individual and site | `G` [`G_{ik}`], `x` [`x_{ik}`], `x_std`, `G_m`, `G_p`, `x_m`, `x_p` [`x^{(u)}_{ik}`], `T_m`, `T_p` [`T^{(u)}_{ik}`, in psgw's coding], `x_perp`, `x_perp_m`, `x_perp_p`, `f_site` [`f_{ik}`] |
| site | `p` [`p_k`, the reference frequency; see decision V1], `q`, `p_now` (realized in the cohort), `beta`, `beta_std`, `is_causal` |
| pair | `Theta`, `pi`, `Theta_hat`, `pi_hat`, `A` [`A_{ij}`, at the reference frequency over the chosen sites], `IBS`, `d_deg`, `d_mu`, `d_lin`, `n_mrca` |
| pair, site and two parents of origin | `Theta_uv` [`\Theta^{(uv)}_{ijk}`] and the allele product `x_u[i]*x_v[j]` |

- **`g` and `e`** (D-0038). `g` is the sum of the trait's components that are functions of the
  individual's own genotype only; `e = y - g` holds the rest, including components that read a
  relative's genotype or value. Which boxes each kind of component bears on follows from that:
  an interaction between a genetic and an environmental component breaks `Additive-phenotype`;
  gene-by-gene interaction breaks `Additivity`; dominance breaks `Linearity`; indirect genetic
  effects break none of these and bear on the gene-environment independence boxes.
  The additive part of `g` is the variable `g_add` (the per-allele effects `beta`, the genic
  variances and `rg` describe it); `Truth.h2` is `Var(g_add)/Var(latent)` and `Truth.H2` is
  `Var(g)/Var(latent)`.
- **Roles.** In a pair statistic `v[i]` and `v[j]` are the two members, in the relation's
  stated order (section 3.3). On an individual, `v[mother]` and `v[father]` read the parents'
  value: `var(g - 0.5*g[mother] - 0.5*g[father])` is the segregation variance, and
  `slope(x_m ~ x_m[mother] + x_p[mother]; by=site)` is the regression of result R8.
  Accessors nest (`g[mother(father)]` is the paternal grandmother's value) and, in a pair
  statistic, apply to a member (`f_hat[mother(i)]`). This is the only form `quantities.format`
  writes; the dotted walk of the first implementation (`g[father.mother]`, the father, then his
  mother) is still read and means the same. A pair variable can be read for a named
  pair of relatives of the unit: `Theta_hat[mother, father]` is the kinship of an individual's
  parents, `Theta_hat[mother(i), father(i)]` that of the parents of member `i`. A variable
  that reads a parent has no units among individuals without that parent (the founders): they
  are left out of the statistic, they do not make it undefined.
- **Traits.** A request names its trait (`trait: y`); in a multi-trait expression a variable is
  qualified (`edu.g`).
- **Each variable declares what it needs**: trait values, genotypes, haplotypes, founder origin,
  transmission records, or pedigree to some depth, for which generations. The engine uses this
  to refuse a request the population cannot serve (with the existing `MissingDataError`) and to
  schedule requests that must run during the simulation (section 3.6).
- **Names are reserved.** A component's value is addressed by the component's name, so a
  component may not be named like a registered variable or function: `complete` refuses it,
  naming the clash. psgs's default component names are therefore the lowercase kind
  (`additive`, `noise`, `dominance`, ...), not `A` or `E`: `A` is the document's genotypic
  similarity.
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
| `members=both \| anchored` | for pairs: both members in the cohort, or only the younger one (`j`) with the other wherever it is. The default is `both` for a relation within one generation and `anchored` for one that spans generations, so that `on: {generation: g}` means the pairs whose younger member is in generation `g` |
| `pool=true` | with `pairs=<relation set>`: the pairs of all its relations form one index set (a pair that belongs to two of them counted once) and the statistic is computed once, instead of once per relation |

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

`mean`, `var` (denominator `n`, as psgs's truth does), `sd`, `rms`, `cov`, `corr`, `sum`,
`count`, `fraction`, `quantile(p)`, `max`, `min`, and `slope(y ~ x1 + x2 + ...)`, which returns
one labeled value per coefficient including the intercept. One more, `each(expr; over=sites)`,
returns the expression's value for every unit as a labeled vector; it is allowed only where the
units are not people (sites, generations, demes) and refused over individuals and pairs, so
that no unit-level value of a person or a pair ever leaves the engine (section 8).

Inside an expression, `sum_sites(...)` and `mean_sites(...)` reduce an individual-and-site
expression over the sites to a value per individual (`sum_sites(beta * x)` is the genetic value
recomputed from genotypes); they are evaluated by streaming blocks of sites. On an
individual-and-site variable `[mother]` and `[father]` read the parent's value at the same
site.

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
 "on": {"generation": "each"},
 "index": {"name": "generation", "labels": [3, 4, 5]},
 "value": [0.398, 0.401, 0.396], "se": [0.006, 0.006, 0.006], "se_method": "jackknife",
 "n_units": [10000, 10000, 10000],
 "provenance": {"study": "9f2c...", "node": "a1b2...", "tool": "popstatgensim 0.9.0+g56fb258"}}
```

A scalar has no `index`. Values larger than a few thousand numbers go to a sidecar `.npz` and
the record holds its path and digest. Records are what executors return, what simmgr stores and
exports, and the only thing the judge reads.

- **Where a request is measured.** A request names a generation or a cohort in `on`; without
  one it is measured at the latest generation (`quantities.evaluate(pop, None, ...)`; a cohort
  passed to `evaluate` is measured as it is). In a pair statistic a bare `generation` (in `by=`,
  `where=` or an expression) is the pair's date, the younger member's. The generation of a pair statistic is the
  generation of the pair's members (of `j`, the younger, for relations across generations), so
  mates of the latest generation do not exist and a statistic over mates states its `on`.
- **No units is not a number.** A label with no units keeps its place with `value: null` and
  `n_units: 0`, so vectors stay aligned across replicates; a scalar request with no units is a
  record with a null value. The string `"nan"` is reserved for a value that is undefined
  although units exist (a correlation with zero variance).
- **Which study a record belongs to.** `provenance.study` is the digest of the complete study
  spec: the full `sha256` of its canonical JSON (section 2.4), computed identically by psgs
  (`study.digest`) and by simmgr. A measurement's `id` is derived from its content (the first
  16 hexadecimal digits of the digest of the canonical request and its `on`), so the same
  request asked by two checks is one measurement.
- **A request that failed** is a line of the same file as the records,
  `{"schema": "psgs.measurement_error/1", "study", "id", "error"}`. A reader thus sees, for
  every requested measurement, a record, an error, or nothing (not run yet).

### 3.6 Evaluation

- `quantities.evaluate(pop, cohort, requests) -> list[Measurement]` evaluates a batch on a
  `QuantityContext` that caches variables, pair lists, pedigree kinship of pair lists and
  decoded genotype blocks, so many requests share one pass over the genome.
- **Retention follows the requests.** `complete` resolves what the population keeps from what
  the study's measurements read (section 2.3), so a request never meets a generation whose
  genotypes were dropped; a study that names a smaller retention explicitly is refused when it
  is completed, not when it runs. With the mosaic store every generation stays decodable, so
  this only matters for dense stores.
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

- **Several outputs, one record.** A registered function with several outputs (an estimator's
  `EstimateResult`, a function returning a few summaries) gives one record indexed by
  `component`. The option `component=<label>`, part of the quantity API and applied inside
  `quantities.evaluate`, selects one: `estimator.greml(...; component=h2[snp])`. Estimates and
  truths then sit in one table, and a derived check compares that request with
  `var(g)/var(y)` like any two quantities.
- A registered function declares `dimensionless=True` when its value has no units; the
  default tolerance for quantities predicted to be zero relies on it (section 4.3).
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
- **Executors.** `Executor.run(studies: list[dict])` returns an object with `records` (the
  measurements) and `errors` (`{study, id, error}` for each request that could not be served;
  section 3.5). `LocalExecutor(jobs=n)` runs complete study specs in this process or a process
  pool: this is psgs standing alone. It runs the same node graph simmgr would (section 6.1),
  keeping finished nodes in memory by identity, so studies that share a population simulate it
  once: a `traits` draw costs a redraw of effects on the stored genomes, a `founders` draw a
  redraw of founder alleles on the stored transmissions, and neither a new simulation. `SimmgrExecutor` is two-phase: `check plan` writes a
  simmgr sheet, simmgr runs it on Slurm, `check judge --results <file>` reads the exported
  records. It writes and reads files and does not import simmgr.
- **Requirements.** `check plan` also writes what it asked for (`schema: psgs.requirements/1`):
  `{"plan": <digest of the compiled plan>, "profile", "studies": [{"digest", "spec", "roles":
  [{"scenario", "replicate", "sweep": {"check", "value"} | null}]}]}`. A study is keyed by its
  digest and may serve several roles (a sweep's own value is the base scenario), in which case
  it is run once. The judge maps records back to scenario, replicate and sweep value through
  this file, and reports a check whose measurement is an error as `error` and one whose
  measurement is absent as `not_run`.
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
   `mating.is_random(phase)`, `mating.is_primary_am(phase, on)`, `founders.in_equilibrium()`,
   `founders.independent_alleles()` (box Founder-alleles: every founder allele an independent
   Bernoulli(p0_k) draw; true for `Independent` and for one undrifted, unadmixed `Structured`
   deme, false for several demes, drift, admixture, `Copying` and `Coalescent`, not applicable
   to `FromArrays`).
3. **Combinators**: `all`, `any`, `not`.

Two mechanisms keep the simulator free to change, which is the user's condition on hard coding:

- **Component tags.** Each trait component class declares what it is: `role` (`genetic`,
  `environmental`), `reads` (a subset of `own_genotype`, `parental_genotype`, `own_value`,
  `parental_value`, `group`, `deme`, `attribute`, `noise`), `linear_in_genotype`,
  `is_interaction`. Effect-size distributions declare `symmetric`. Named predicates are written
  against tags, never against class names, so a component added later is classified by its own
  declaration. Example: `Additive-phenotype` holds when no component is an interaction between a
  genetic and an environmental component and the trait has no link (D-0038: dominance,
  gene-by-gene interaction and indirect genetic effects do not break it). `Linearity` holds
  when every genetic component is `linear_in_genotype`; `Additivity` when no component is an
  interaction between genetic components.
- **Capabilities.** `popstatgensim.capabilities()` returns what the simulator can do at all
  (`mutation: false`, `overlapping_generations: false`, `multiallelic: false`,
  `ploidy: 2`, `values_change_after_birth: false`). An assumption that no psgs simulation can
  violate today (seven boxes of the psgw inventory: `Biallelic`, `Discrete-generations`,
  `Segregation`, `No-mutation`, `No-recent-mutation`, `Outbred-founders` at `t_F = 0` (in the current psgw document it is the
  claim `founder-alleles-not-ibd`, `founders.alleles_not_ibd`, kept apart from the box
  `Founder-alleles`),
  `No-convergence`) is written as a predicate on a capability and reported as
  `by_construction`. If psgs gains mutation, the capability flips and the same predicate starts
  reading the spec's mutation rate, with no change to any plan. psgs now has de novo mutation
  (`Population(mutation_rate=...)`, beta design 4.9), so `mutation` is derived from the spec:
  `capabilities(spec)` reports it True exactly when `population.mutation_rate` is positive. At
  rate 0 (the default; the field is then absent from the spec) `No-mutation` and
  `No-recent-mutation` still hold by construction; at a positive rate they read
  `population.mutation_rate` and are violated.

Result: the verdict `holds` or `by_construction`, or `violated` with `because`: the spec paths
that broke it and their values.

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

**The tolerance** is the user's "when violation becomes alarming". Its forms are
`{abs: 0.005}`, `{rel: 0.02}` (relative to `|rhs|`) and `{rel: 0.02, of: "var(y)"}` (relative
to a stated scale); with both `abs` and `rel` the band is the wider of the two. A plan has a
default policy, by the user's ruling (D-0032)
`{z: 3, exact: {rel: 0.02}, approx: {rel: 0.05}, zero: {abs: 0.01}}`, and any entry may
override it. `exact` applies to `=`, `approx` to `≈`, and `zero` when one side is the number 0:

- `zero.abs` is an absolute band, so it applies as it stands only when the other side has no
  units: its top-level statistic is `corr` or `fraction`, or a registered function declared
  dimensionless;
- any other quantity predicted to be zero (a covariance, a mean, a difference) must name a
  scale, `tolerance: {of: <expr>}`, and its band is `zero.abs` times that scale. The compile
  step writes this out as `{rel: <zero.abs>, of: <expr>}`, so the judge only ever sees the
  three forms above, and refuses a predicted-zero check that has neither a dimensionless side
  nor a scale;
- `of` always scales a relative tolerance. `{abs: a, of: x}` without `rel` is refused at
  compile: write `{rel: a, of: x}`.

**The width of the interval.** A standard error estimated from the spread of a few replicates
is itself uncertain, and treating it as known makes small runs overconfident (with three
replicates it is off by a factor of several often enough to produce a false `violated`). The
interval is therefore `d ± q·s`, where `q` is the Student quantile with `R - 1` degrees of
freedom at the confidence that the plan's `z` states (`z = 3` is 99.73% two-sided):

| replicates `R` | 2 | 3 | 5 | 6 | 10 | 20 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|
| `q` for `z = 3` | 236 | 19.2 | 6.6 | 5.5 | 4.1 | 3.45 | 3.3 | 3.1 |

No minimum number of replicates is needed beyond this: with two or three, only an enormous
deviation is conclusive, which is the right behavior, and a toy run is a test of the plumbing,
not a source of verdicts. Where the judge widens for several labels or coefficients
(Bonferroni), it adjusts the confidence first and then takes the Student quantile.
`replicates_needed` is computed with the quantile of the count it proposes. A within-run
standard error (one replicate) rests on many units and uses `z` itself; such a result carries
the flag `single_replicate`. When both exist, the within-run value is reported beside the
replicate spread as a diagnostic, never substituted for it: it is propagated as if the leaves
were independent, which they are not when the two sides share noise.

**The verdict has three zones**, from the interval `d ± q·s` against the band `[-tol, +tol]`:

| verdict | condition | meaning |
|---|---|---|
| `holds` | the interval lies inside the band | the deviation is credibly negligible |
| `violated` | the interval lies outside the band | the deviation is credibly too large |
| `inconclusive` | the interval straddles an edge | more replicates are needed; the result says roughly how many |

- **A standard error of exactly 0 at one replicate is not always "exact".** A statistic over the
  sites of one draw of the effects (`mean`, `var`, `cov`, `slope`, ... of `beta`, `beta_std`,
  `delta`; not `count` or `each`) carries `se_method: exact`: it is the draw measured without
  sampling error. A claim that compares it with a number or a spec value (`E[beta] = 0`, the
  variance, the slope on `(2pq)^-1`) is about the distribution the effects come from, whose noise
  is the redraw, and one replicate has not sampled it. The engine then has no standard error:
  `inconclusive` (never `violated`, and never `holds`, which needs the resolution to fail), with
  the message "one replicate: ... exact for the one draw of the effects". With replicates the
  spread across them is the standard error, as always. Unchanged: a relation between two
  statistics of the same draw (`max/sum < 1/sqrt(M_e)`), a deviation exactly zero (equal by
  construction, `vacuous`), and exact quantities of a pedigree or of the spec.
- An approximation's `error_scale` is reported beside the verdict and never decides it: when a
  quantity only the error scale reads has no finite value (`N_e` is infinite when no sampled pair
  shares an allele), the scale is left out with a message and the check is judged as before.
- A plain "agrees within its standard error" is not a verdict, because a noisy check would
  always pass (D-0022). A check holds only when it had the resolution to fail.
- The flag `nonzero_deviation` is set when `|d| > q·s` although the check holds: the claim is
  good to the tolerance and a real, smaller deviation was measured. This is how consistent
  small deficits (finding 6 of `docs/validation_report.md`) are reported without failing
  anything.
- `=` and `≈` use the same rule; they differ in the default tolerance and in that an
  approximation may state its expected error (`error_scale: "1/(2*N_e)"`), which the result
  reports next to the measured deviation.
- Claims of sign or inequality (`!=`, `>`, `<`) hold when the interval lies entirely on the
  stated side, beyond `min:` if one is given. A `!=` claim is `violated` when the interval lies
  inside the tolerance band (the difference is credibly negligible). The existing "bias as
  expected" checks are this.
- An assumption's own derived check is read as `≈` for an approximation and as `=` otherwise,
  unless it states its relation.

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
errors-in-variables correction applies (D-0025), **provided the left side is built from the
same realization**: the right side made of parameters (`beta`, `p`, the spec), or of the very
statistics the left side contains. When the two sides are different measured statistics with
independent sampling noise (a quantity pooled over both alleles against the same quantity from
the maternal allele alone), the slope is pulled below 1 by the share of noise in the regressor,
and since that share depends on the ratio of sites to individuals it does not shrink when both
grow together. The judge therefore protects itself: when both sides of a regression contain
statistics over the labels that are not the same requests, it also fits the reverse regression
and reports the product of the two slopes (the squared correlation); two slopes below 1 whose
product is below 1 are the signature of noise on both sides, and the result carries the flag
`attenuation_risk` and is `inconclusive`, never `violated`, on the strength of the slope
alone. An entry for such a claim says in its note which side is exact, or is rewritten so
that one is.

**Conditional claims** (`E[y_i y_j | Theta_ij] ≈ V_A pi_ij`) are judged by a regression that
runs inside the quantity engine, because unit-level values never leave it (section 8). The
right side must factor into scalar quantities `C` times one unit-level expression `U`
(here `V_A` times `pi_ij`); the engine requests `slope(lhs ~ U + also...)` over the claim's
index set and the standard deviations of the regressors, and judges per replicate the
coefficient of `U` divided by `C` against 1, and the intercept and each `also` coefficient
against 0 after standardizing them: an `also` coefficient times the spread of its regressor,
and the intercept, each divided by `C` times the spread of `U`. A standardized coefficient is
thus a fraction of the main effect (what one standard deviation of the extra regressor adds,
relative to what one standard deviation of `U` does), the same kind of number as the slope's
relative deviation. So **one band applies to every coefficient: the claim's relative
tolerance** (`exact` or `approx`, or the entry's own `rel`), not the `zero` band, which is for
stand-alone quantities predicted to be zero. `also:` names extra regressors whose coefficient should be 0; that form is
the test for the two screening assumptions (`Kinship-screened`, `Degree-screened`). A right
side with more than one unit-level factor is refused at compile unless the entry names its
`regressor:`.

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
  title: Founder count               # optional plain name, shown by the report and the dashboard labels
  replicates: 20
  targets: [Random-mates-unrelated.derived, eq:var-x, eq:additive-variance-effects]
```

At every value the target derived checks are judged as in section 4.3. The result holds, per
target, the curve of deviation and interval against the parameter (or the driver), and:

- `trips_between`: the last value at which the target holds and the first at which it does not;
- `trips_at`: the value of the parameter where `|d|` crosses the tolerance, interpolated on a
  logarithmic scale of the parameter;
- `trips_at_driver`: the driver interpolated the same way at that point (for `Large-Ne`, the
  measured `1/(2 N_e)` at which the approximation trips, which is the number a reader wants);
- `margin`: the scenario's own value divided by `trips_at`.

A sweep's result is named `<assumption>.sensitivity` (with `[n]` when an assumption has several
sweeps), and a derived check `<assumption>.derived` (likewise); these are the names `targets`
uses.

The verdict for the scenario is `holds` when every target holds at the scenario's own value,
and the report states the margin ("the approximations it justifies hold down to `N` of about
900; this scenario uses 20,000"). If nothing trips inside the swept range the result says so
and gives the range. This is the operational meaning of "large": above the tripping point of
the named approximations at the plan's tolerances (decision V7).

A sweep is `values × replicates` populations. Locally that is a process pool; at report sizes
it is a simmgr sheet, which is the first place the two tools meet.

### 4.5 Assumptions, claims, scenarios and scope

**Assumption.** `id`; `kind` (`assumption`, `approximation`, or `implicit` for one the text
relies on without a box); `statement`; where it starts (an anchor); how it ends, wholly
(`ends`) or for some pairs only (`partial_ends`, below); its checks (`structural`, `derived`,
`sensitivity`, `path_model`, any subset); `justifies` (ids of what it is the reason for, drawn
in the report as a chain); `expect` (per scenario, `holds` or `violated`, for a violation that
is intended, as in a violation study); `provisional` (a reason, for an entry that stands only
until the user rules or writes more of the document).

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

**Scenario.** One of three kinds:

| kind | what it is | shape in the compiled plan |
|---|---|---|
| `simulation` | a spec sheet with profiles and a replicate count | `{"kind", "profiles": {"toy": spec, "full": spec}, "replicates": n}` |
| `pedigree` | a hand-built pedigree, evaluated exactly by psgs (the pedigrees of the document's figures; abstract people, no data) | `{"kind", "spec": {...}}` |
| `path_model` | a path model, evaluated symbolically by pathMgr (section 7) | `{"kind", "spec": {...}}` |

The two exact kinds have no sizes, so they carry one `spec` and neither `profiles` nor
`replicates`; `Scenario.spec_for(profile)` returns the right spec for any kind. A pedigree spec
is

```json
{"schema": "psgs.pedigree/1",
 "individuals": [{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
                 {"id": "E", "generation": 1, "mother": "A", "father": "B"}],
 "matings": [["B", "C"]]}
```

where `matings` (optional) lists matings without offspring; matings with offspring are implied
by the parents. A claim lists scenarios of any kind in one `scenarios` list; each tool takes the
kinds it evaluates. A plan normally has a handful: for the psgw document, a random-mating
scenario, an assortative-mating scenario started from random mating, small-population variants
for sweeps, the figure pedigrees, and a few path models.

**Document time.** A simulation scenario may carry `generation_origin`: `{"phase": k}` or
`{"generation": g}`, default `{"generation": 0}`. With `{"phase": k}` the document's `t = 0` is
the generation that mates first under phase `k` of the schedule, that is, the absolute
generation equal to the number of generations run by the phases before `k` (two generations of
random mating followed by assortative mating, with `{"phase": 1}`, puts `t = 0` at absolute
generation 2). The psgw document's own convention is the default: `t = 0` is the founders, absolute
generation 0, with assortment from the first mating (D-0057, V16; simulated generation numbering
starts at 0 for the founders, tested in `tests/mating/test_mating.py`); a random-mating burn-in with
`{"phase": k}` is a deliberate variant. Everything a plan writes is in document time: `for: {t: generations}`, a
claim's `generations` option (a list, or `{from, to}`), a symbol's `on: {generation: t}`, and
literal indices such as the superscript `(0)`. The engine converts with `g = t + t0`; records
keep absolute generations; result tables show `t` and keep the absolute generation in the row.
A negative `t` is a generation before the origin.

**Equilibrium.** A simulation scenario may carry `equilibrium: {from: t}` (document time; `from` may be `{toy: t1, full: t2}`, one start per profile,
for a toy profile that runs fewer generations; optionally
`tolerance: {rel: r}` and/or `{abs: a}`, see below). A symbol written with the document's `(eq)`
superscript is bound like its `(t)` version with `on: {generation: eq}` (a symbol's own `on`, a
claim's `on` or an `on_symbol` entry; `eq` takes no offset). The window is `t >= from` up to the last
generation of the run, in document time (so it moves with `generation_origin`), and holds at least
two generations in every profile (the compiler refuses a smaller one). A claim that reads a quantity
at `eq` in a scenario with no `equilibrium` is a compile error.

- **The average.** The engine requests the quantity at the window's generations in one measurement
  and reduces each replicate to one number: the mean over the window. A symbol bound to an
  expression (`var(g) / var(y)`) is averaged after the arithmetic, the mean of the per-generation
  values. In a claim lowered from letters each requested statistic is averaged. The standard error
  of a replicate's mean is the mean of the per-generation standard errors, the bound for perfectly
  correlated generations; the spread across replicates, never across generations, is what the judge
  uses (D-0017).
- **The no-trend check.** Each scenario with `equilibrium` gets one derived check per quantity that a
  claim reads at `eq` (one per distinct quantity in the scenario, recorded under the first claim
  that reads it, with the flag `equilibrium_trend` and `provenance.check`
  `claim <id>.equilibrium[<symbol>]`). Per replicate it measures the drift: the least-squares slope
  of the quantity over the window times the window's span, the change the fitted line makes between
  the first and last generation. It judges `drift = 0` as any derived check does (three zones, the
  Student quantile on `R - 1` degrees of freedom, `replicates_needed`), with a band of
  `rel * |window mean|`, where `rel` is the scenario's `equilibrium.tolerance.rel` or the policy's
  zero width (1%) read as relative; `equilibrium.tolerance.abs` gives an absolute floor, needed for
  a quantity whose equilibrium value is zero. The drift's within-run standard error, which only
  matters with one replicate, is the larger of the one propagated from the per-generation standard
  errors and, from three generations on, the one from the residuals of the fit, so that a window too
  short or too noisy to show a trend is `inconclusive` and not a pass. A violated check makes the
  exit status 1.
- **Pooled over labels.** When the claim that reads the quantity pools its labels (`aggregate:
  regression`, `mean` or `rms`, typically over sites), its no-trend check is pooled too
  (`aggregate: projection`): per replicate, `c = sum_k drift_k m_k / sum_k m_k^2`, the projection of
  the per-label drifts on the per-label window means `m_k`, judged as `c = 0` within the band `rel`
  (a fraction; an `abs` floor is divided by the root mean square of the `m_k`). An approach to
  equilibrium moves every site by about the same fraction of its value, whatever its sign, and `c`
  is that fraction; the movements of single sites average out. With one replicate the standard
  error of `c` is the larger of the one from the scatter of the drifts around `c m_k` across labels
  and the one propagated from the per-label errors; with several, the spread of `c` across
  replicates. The per-label drifts stay in the table. Why: per site the values over a window are
  not independent (allele frequencies drift, sampling LD decays over generations), so a per-site
  test whose error comes from the residuals of its own fit, repeated over thousands of sites,
  finds "trends" at a few of them (the full-size pilot: 3 to 49 of 2,000 sites, task-20261201-185132).
  The scale is the window mean, not the first generation's value, because the decaying LD makes a
  site that starts high fall back (a spurious negative `c`); a random walk biases the window-mean
  scale upward instead, by about its share of the spread of the means, which is small at the
  scenarios' sizes. A claim judged label by label (`aggregate: each`) keeps one test per label.

- **Constants get no record.** A quantity that is the same in every generation always passes a
  no-trend check, so none is emitted for it. A measured leaf is such a constant when it is a
  statistic whose arguments are only numbers and founder-fixed site variables (the registered
  `exact` site variables, read from the spec and never from the cohort: `p`, `q`, `beta`,
  `beta_std`, `is_causal`, `delta`, `site`), over no pairs; an expression binding is one when all
  its statistics are (`sum(2*p*q*beta**2; over=sites)`). Spec-bound symbols are never measured at
  `eq`. A cohort variable such as `p_now` is not fixed.
- **An assumption that states equilibrium.** An assumption entry with `checks: {equilibrium: true}`
  declares that the scenario's no-trend checks are its derived check. In each scenario that has an
  equilibrium window, the engine adds every no-trend check's verdict to the entry's derived
  verdicts, so its status (`decided_by: measured`, the default for an entry with no predicate)
  follows them: `violated` if any is violated, `holds` if all hold, `inconclusive` if one is
  inconclusive and none violated, `not_evaluated` if the scenario has no non-constant quantity at
  `eq` (no check, no evidence). A claim that rests on the entry then reports that status in
  `rests_on` and diagnoses a violation against it. The key is `true` only; the tolerance is the
  scenario's `equilibrium.tolerance`.

Version 2 of the psgw document has no equilibrium results yet; the convention is fixed here so that
the symbol table can already name them. The default window starts at `t = 12` (D-0057, V22: theory
puts `V_A` within 0.4% of equilibrium by then), with `t = 0` the founders.

**Scope.** Every assumption has a start position and an end position in the order of the plan
(for a translation, the order of the document, section 5.3). The end is one of: never;
`revoked_at: <anchor>`; `replaced_by: <id>` (it ends where the replacement starts);
`until: <anchor>` (a temporary assumption, or one scoped to a section). **The set in force at a
claim is computed**: every assumption whose interval contains the claim's position. An item
may set `scope_as_of: <anchor>` to be judged as if it stood elsewhere, which the document's
appendices need (they "may refer to content established after its original reference").

**Scope for some pairs only** (D-0034). When the text says what breaks an assumption and for
which pairs (assortative mating breaks `Env-indep` for mates), the assumption is not ended: its
domain shrinks. `partial_ends` is a list of ends (`revoked_at` or `until`, each an anchor) that
carry `pairs`, the relations or relation sets for which the assumption stops holding from that
anchor on. Being in force stays a matter of position alone; the relation part travels with it:
each entry of a claim's in-force list is `{"id", "status", "except_pairs"}`, where
`except_pairs` is the union of the partial ends located before the claim.

- **Applicability.** An assumption in force with `except_pairs` `E` applies to a result unless
  every relation the result refers to is in `E`. A result refers to the relation of its row
  when the claim is indexed by relation, otherwise to the `pairs` of the requests on its two
  sides; a claim about individuals refers to no relation, so the assumption applies. The
  diagnosis uses only the assumptions that apply, row by row.
- **Structural predicates by pairs.** `checks.structural` (and `checks.path_model`) may be a
  list of clauses `{pairs: all | [relations], predicate}`; a bare predicate is one clause over
  all pairs. A clause is dropped where its pairs lie entirely inside `except_pairs`. Without
  this an assortative-mating scenario would count against `Env-indep` for siblings, although
  the assumption was revoked only for mates. The verdict therefore depends on where a claim
  stands, and the compiled plan carries it per claim (section 5.7).
- **Measured checks by pairs.** A partial end is accepted only on an assumption whose derived
  checks are indexed by relation and cover the relations named. The rows of relations for
  which the assumption is out of force are reported as information ("not in force for these
  pairs since ..."), never as a violation.

**The status of an assumption in a scenario** combines its checks, and which check decides
is stated by the entry: `decided_by: structural | measured`. The two kinds of evidence are not
symmetric. A measured violation violates the assumption whatever else holds; a measured
"holds" speaks only for what was measured, which is often a part of the statement (a few
moments, a few relations).

| `decided_by` | meaning | status |
|---|---|---|
| `structural` (the default when the entry has a structural predicate) | the predicate is the assumption in the simulator's terms; measured checks corroborate it | `violated` if the predicate is violated or any measured check is; else `holds` if the predicate holds (`by_construction`, and `assumed` on a path model, count as holding); else `not_evaluated`. A measured "holds" never clears a structural violation |
| `measured` (the default when the entry has no structural predicate; to be stated when the measured checks cover the whole statement, as for `Unrelated-mates`) | the measured checks are the assumption; the predicate, if there is one, is only a guarantee | `violated` if any measured check is; else `holds` if every measured check holds, or if the predicate holds; else `inconclusive` if a measured check is inconclusive; else `not_evaluated` |

In both modes the flag `structural_measured_conflict` marks an assumption whose structural
predicate holds while a measured check is violated: a wrong predicate or a simulator bug. It
is listed with the discrepancies and fails `check judge` (section 4.6). Rows of a
relation-indexed check for pairs where the assumption is out of force do not count.

**Where an assumption is judged.** An assumption is judged in a scenario for the claims at
whose position it is in force and that run there (and where its entry names the scenario
itself). It is not judged, and above all not flagged, in a scenario that no such claim brings
it into: `Primary-AM` has no status in a random-mating scenario. When the only claims that
bring it in run there as a violation study, a violation carries the flag `violation_study`;
`unexpected_violation` is kept for an assumption that the plan needs to hold there and that
does not.

**Checks that cannot fail.** A result is flagged `vacuous`, receives no `confirmed`, and is
listed apart in the report when its two sides come down to the same requests (a measured
quantity compared with itself), or when its deviation is exactly zero with no spread in any
replicate although the method is not `self`. A quantity that cannot vary in the scenario (a
correlation with the number of offspring when every pair has the same number) is in the same
case. A `holds` is evidence only if the check could have failed (D-0022).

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
 "relation": "=", "min": null,
 "verdict": "holds", "flags": ["nonzero_deviation"], "diagnosis": "confirmed",
 "lhs": 0.2391, "rhs": 0.2402, "deviation": -0.0011, "se": 0.0003, "z": -3.7,
 "tolerance": {"rel": 0.02}, "band": 0.0048, "confidence_z": 3.0, "replicates": 6,
 "replicates_needed": null, "error_scale": null, "because": [], "sweep": null,
 "in_force": ["Additive-phenotype", "..."], "rests_on": {"GE-indep-within": "holds", "Primary-AM": "holds"},
 "table": [], "figure": {"kind": "series", "data": []},
 "messages": [], "provenance": {"nodes": ["a1b2..."], "tool": "popstatgensim 0.9.0+g56fb258"}}
```

- `verdict` is one of `holds`, `violated`, `inconclusive`, `by_construction`,
  `not_applicable` (with a reason), `not_run`, `error`. `method` is one of `spec`,
  `simulation`, `pedigree`, `self`, `symbolic`. pathMgr writes the same record.
- `relation` is the relation that was judged (`=`, `≈`, `!=`, `<`, `>`) and `min` the margin
  of a sign or inequality claim. For those claims `band` is null: a reader must not take
  "0.49 against 0" under `!=` for a failed equality. The report prints the relation with
  every result.
- `quantile` is the multiplier of the standard error that was used and `df` its degrees of
  freedom (section 4.3); `se_within` is the within-run standard error, a diagnostic. A
  symbolic result adds `instance`, the values of the claim's index letters at which the model
  evaluated it (section 7).
- `tolerance` is the rule that was applied and `band` the half-width it came to (a list over
  labels when the result is indexed). `replicates_needed` says, for an inconclusive result,
  roughly how many replicates would resolve it. `error_scale` is the measured value of an
  approximation's stated error. `because` holds the reasons of a structural result (the spec
  paths that broke it) and is empty for other results.
- A sensitivity result carries `sweep`: `{"parameter": {<path>: [values]}, "driver", "own",
  "targets": [{"id", "own_verdict", "trips_between", "trips_at", "trips_at_driver", "margin",
  "curve": [{"value", "driver", "deviation", "se", "verdict"}]}]}`. `table` holds the rows
  behind a verdict; `figure` holds only what a drawing needs.
- A symbol bound both to a measured quantity and to a spec parameter is evaluated at the
  measured value, and its row reports the spec's value beside it as `nominal`.
- `provenance.item_digest` is the digest of the compiled plan item the record judged (SHA-256 of
  the item's canonical JSON without its offsets into the `.tex`: `checks/core/digest.py`), and
  `provenance.plan_digest` that of the whole plan. The judge writes both into every record; pathMgr
  copies `item_digest` from the plan item it evaluates. A reader compares `item_digest` with the
  item's current digest to see that a record judged a statement that has since changed (reader
  design, section 8.3); a record with neither field is of unknown age.
- `check judge` exits non-zero when any result is `error`, any diagnosis is `discrepancy`, any
  assumption carries `structural_measured_conflict`, any assumption is `violated` where the
  plan expected `holds`, and, with `--strict`, when any result is `inconclusive`. Each judge rule has a test that feeds it a wrong right side and
  requires the verdict to flip (D-0022).

## 5. The psgw translation format **[contract]**

The translation is a check plan (section 4) written as YAML files beside the `.tex`, plus what
ties it to the document: a symbol table and anchors. The `.tex` is input only and is never
edited by any of this; anything found wrong in it is reported.

### 5.1 Files and location

By the user's ruling (D-0031) the files live inside popstatgenwriteups, beside the document:

```
writeups/statistical_genetics/relative_covariance/
  relative_covariance.tex          the document (read only)
  verification/
    document.yaml      the .tex and the macros file it names, conventions, tolerance policy,
                       relation sets
    symbols.yaml       the symbol table: psgw symbol -> quantity, per tool; the index literals
    assumptions.yaml   one entry per box, plus the assumptions the text relies on without a box
    claims.yaml        `claims:` (one entry per checkable result) and `definitions:` (labels)
    scenarios.yaml     the spec sheets, the figure pedigrees and the path models
    Makefile           sync, compile, toy, full, report (calls the psgs and pathMgr command lines)
    README.md
```

The files are read as YAML 1.2 would read them: only `true` and `false` are booleans. (PyYAML's
default, YAML 1.1, also reads `on`, `off`, `yes` and `no` as booleans, which silently turns a
sheet's `assortment: {on: y}` and a symbol's `on:` key into `True`; `checks/translation.py` reads
with a loader that does not.) Heavy generated files (measurement records, simulation artifacts) go to an output directory
outside the repository, by default under scratch. The report is different: with fixed seeds and
the same tool versions it is reproducible, so the generated report (the HTML page and
`results.json`) is committed beside the translation, with a provenance block, and regenerated
when the `.tex`, the translation or the tools change (D-0037). Another writeup gets its own
`verification/` folder; the format is not specific to this document.

In that repository agents work and commit on a dedicated branch (`verification`, from
`restructure`) in their own worktree; the `.tex` is never edited (D-0036).

### 5.2 The symbol table

One entry per symbol of the document, in psgw's own LaTeX with macros unexpanded:

```yaml
- tex: '\beta_{k}'
  id: beta
  indices: {k: site}
  psgs: beta
  pathmgr: {symbol: beta_k}

- tex: 'x^{(u)}_{ik}'
  id: x_allele
  indices: {u: origin, i: individual, k: site}
  psgs: 'x_{u}'                      # x_m or x_p

- tex: '\VAt'
  id: V_A
  psgs: 'var(g)'
  on: {generation: t}
  pathmgr: {symbol: V_A, generation: t}

- tex: '\VAo'
  id: V_A0
  psgs: 'sum(2*p*q*beta**2; over=sites)'      # convention V_A0: genic (D-0018)

- tex: '\rho_y'
  id: rho_y
  psgs: 'corr(y[i], y[j]; pairs=mates)'       # convention rho_y: measured (D-0009)
  on: {generation: t}
  spec: 'population.schedule[-1].mating.assortment.r'    # the nominal value, reported beside it

- tex: 'N_e'
  id: N_e
  psgs: 'N_e'
```

- `tex` is a template (or a list of alternative templates for one symbol): the letters named
  in `indices` are placeholders, so `\beta_{k}` also matches `\beta_l` and `\beta_{k'}`. Index
  types are `individual`, `site`, `origin`, `generation`, `relation`.
- `size_of: <index type>` marks a symbol that is the size of an index set (`- {tex: 'M', id: M,
  size_of: site}`), so that `\sum_{k=1}^{M}` is normalized to the whole set of sites (null bounds
  in the compiled tree, section 5.7) and no evaluator interprets numeric bounds over sites. A
  sum from 1 to any other symbol, over a site index, is an error.
- A `literals` block, beside the list of symbols, names the letters that stand for a fixed value
  of an index type rather than a placeholder: `literals: {origin: [m, p], individual: [m, p, o]}`
  (the parents of origin `m` and `p`, and the members of a mating triple). It is passed to
  `SymbolTable(literals=...)`, which then accepts `m` for an origin slot (`x^{(m)}_{ik}`) and
  `m(i)`, the mother of `i`, for an individual slot. The file is a mapping with the two keys
  `literals` and `symbols`; a bare list whose one entry is `{literals: {...}}` is read the same.
- Bindings are per tool. `psgs` is a variable or any quantity expression, arithmetic included
  (`psgs: 'var(g) / var(y)'`; section 3). `pathmgr` is a symbol or a node of its model. `spec`
  is a path in the complete spec, for symbols that are parameters of the simulation. A symbol
  with no binding for a tool cannot be evaluated by that tool, and a claim using it is
  `not_applicable` there, with that reason.
- `define:` gives a symbol that the document defines through other symbols:
  `define: '\frac{V_A}{V_Y}'` (the document's own LaTeX) or `define: {expr: 'rho_y / V_Y'}`
  over symbol ids. The compiler substitutes the definition's tree wherever the symbol occurs,
  for every tool at once; a cycle is a compile error; a symbol has bindings or `define`, not
  both. It is the form to prefer whenever the document contains the definition (`h^2`, the
  co-path coefficient, `\sigma_\beta^2` as a spec variance over `M`). In the compiled plan a
  definition is `{"define": {"tree": <expression tree>, "source": <the text as written>}}`,
  at the symbol's top level, or inside one tool's binding for a definition that holds for that
  tool only (section 7).
- A binding written with origin letters (`x_{u}`) is a template that the engine expands: an
  index of type `origin` is finite, so letters that `for` binds to `origins` are enumerated
  over `m` and `p`, each combination a label of the result, and a sum over origins is written
  out.
- `status: todo` with a `reason` marks a symbol that cannot be evaluated yet (a quantity psgs
  lacks). A claim using it is `not_run`, with a message naming the symbol, and the report's
  coverage counts it. `kind` (free text: individual value, site parameter, ...) and `ref` (ids
  in the psgw inventory) are documentary, copied into the compiled plan for the report's table
  of notation.
- Founder alleles need no variable of their own: in psgs an allele is the founder allele it
  descends from (no mutation is a capability), so the document's founder-allele symbols are
  bound to `x_{u}` and their residuals to `x_perp_{u}`, and the claims that use them rest on
  the founder alleles being uncorrelated (the inventory's I3).
- `id` is the shared vocabulary name (section 1.3). The driver's test that every `psgs`
  binding resolves in psgs's registry is what keeps the vocabulary shared in fact.
- The ten notation clashes of the psgw inventory (the several meanings of `\mathcal{M}`, `f`,
  `T`, `\mu`, the hat) are resolved here, because a template is matched in full: `f_i` and
  `f_g` are different entries.

### 5.3 Anchors and the sync tool

Every entry is tied to a place in the `.tex` by an **anchor**, never by a line number:

| anchor | resolves to |
|---|---|
| `box: Large-Ne` | the `\begin{assumption}{Large-Ne}` or `\begin{approximation}{...}` with that id |
| `label: eq:rhog-t` | the display carrying `\label{eq:rhog-t}` |
| `quote: '...'` | a fragment of the source that occurs exactly once (whitespace normalized), optionally `near:` a label: among several occurrences, the one closest to that label's display |
| `section: sec:am` | a section heading, by label or by title |
| `section_end: sec:base-model` | the end of that section: the start of the next heading of its level or higher (for `until:`, a temporary assumption scoped to a section) |

The **order of the document is derived**: `checks/core/texdoc.py` locates every anchor and
sorts by position (an offset into the source; lines are used only in messages). Comments and the
notes `\toagent`, `\toself`, `\todo` and `\question` are blanked before anything is searched.
A label anchor resolves to the innermost display around the label (an `equation`, `align`, a
`subequations` block, `$$ ... $$`, or a `figure` or `table` with its caption), a box anchor to its
`\begin`. The translation files may be kept in any order; the report and the scope
computation use the located order. Ends of scope are anchored the same way:

```yaml
- box: Random-mating
  ends: {revoked_at: {quote: 'We now explicitly revoke the \assumptionid{Random-mating} assumption.'}}
- box: No-mutation
  ends: {replaced_by: No-recent-mutation}
```

`python -m popstatgensim check sync verification/ --tex relative_covariance.tex` (add `--strict`
for coverage warnings to fail, `--json` for a machine-readable report) reports, each group in the
order of the document:

1. anchors that are missing or ambiguous (an entry gone stale);
2. boxes in the `.tex` with no entry (a new assumption not yet translated);
3. labeled displays that are neither a claim, nor listed as a definition, nor skipped;
4. a claim whose quoted LaTeX no longer occurs inside its anchored display (the equation
   changed);
5. symbols used by a claim that the symbol table does not have;
6. as a suggestion only: an `\assumptionid{X}` cited just before a claim that is missing from
   the claim's `rests_on`;
7. entries anchored inside a do-not-edit block, which the document marks as not necessarily
   accurate: they are treated as not in force.

As implemented (`checks/core/compile.py`), the kinds are `stale_anchor`, `untranslated_box`,
`unclassified_display`, `changed_equation`, `unknown_symbol`, `missing_rests_on`, `do_not_edit`,
and two more errors for what stops a compile: `unparsable_equation` (a side outside the LaTeX
subset, or an index that breaks the binding rules of section 5.7) and `bad_entry` (a malformed
entry: an unknown key, a missing field, a reference to an unknown assumption or scenario, a kind
that disagrees with the box). The pieces, precisely:

- *Labeled displays* (item 3) are the labels of math environments and floats, not of headings
  or list items. One is covered by a claim (any status, anchored by that label or by a quote
  inside it), by `definitions:` in `claims.yaml`, by a `status: skip` claim, or by being inside
  a box that has an entry. A label in a do-not-edit block is not counted.
- *Quoted LaTeX* (item 4) is compared after removing whitespace, spacing commands (`\,`, `\;`,
  `\quad`), alignment marks (`&`, `\\`), `\label`, `\nonumber` and sizing commands (`\big`,
  `\left`, ...); any other difference is a change. A claim anchored by a label is compared with
  the label's display, by a quote with the quoted fragment, by a box with its statement.
- *Item 6* looks at the `\assumptionid` and `\approximationid` citations after the previous
  display, heading or box and before the claim's display.
- The report also gives coverage counts (boxes translated, todo, skipped, untranslated; labeled
  displays by how they are covered).

Items 1, 4 and 5 (and the two additions) fail the command; 2 and 3 are coverage warnings
(failures with `--strict`); 6 and 7 are notes.
The tool ignores comments and `\toagent`, `\toself`, `\todo`, `\question` notes. Because it
takes the `.tex` path as an argument, it can be pointed at the user's working copy without
touching it.

**Following a document that changes.** The checks above compare the translation with the
`.tex` as it is. Two things need a memory of the `.tex` as it was, kept in a committed file
`verification/sync.lock` (for every anchor, a digest of its normalized source, and the order of
the anchors), written only by the deliberate command `check sync --accept`:

- `changed_statement`: the text of a box, or of a display listed as a definition, differs from
  the lock. Without this a reworded assumption would keep its old predicate and checks
  unnoticed, since an assumption entry does not quote its statement. A warning until accepted.
- `reordered`: two anchored items changed their relative order (an assumption now introduced
  after a claim that rests on it changes what is in force). A note.

And one heuristic note, `possible_scope_event`: a sentence that cites an assumption id next to
a word such as "revoke", "replace", "no longer", "breaks" or "relax", and that no entry's
`ends` or `partial_ends` is anchored to. After a large revision of the document, the lists of
`untranslated_box`, `unclassified_display`, `stale_anchor`, `changed_equation`,
`changed_statement` and `possible_scope_event` together are the work to do on the translation.

As implemented (`checks/core/synclock.py`, `compile.lock_anchors`): `verification/sync.lock` is JSON
(`psgs.sync_lock/1`), sorted and indented so that the same document and translation always give the
same bytes and a diff reads line by line: `anchors` maps each anchor's key (`box:Large-Ne`,
`label:eq:centered`, `quote:<first 37 characters>...#<hash>`) to `{digest, roles}`, and `order` lists
the keys in document order. A digest is the first 16 hex digits of SHA-256 of the anchor's source
text after the comments and notes are blanked, `\label` removed, and `squash` applied (whitespace,
spacing commands, alignment marks and sizing commands removed), so a reflow changes nothing and any
other edit does. Every anchor the translation writes is locked (an entry's, a claim's, a
definition's, an `ends`, `partial_ends` or `scope_as_of`); one that does not resolve is left out.
`check sync DIR` reads `DIR/sync.lock` when it exists (`--lock FILE` names another) and adds
`changed_statement` (a box, or a display listed as a definition; warning) and `reordered` (note: the
smallest set of anchors off a longest common order, with their old and new neighbors).
`check sync DIR --accept` writes the lock from the document as it is and does nothing else; nothing
else writes it. `possible_scope_event` (note, needs no lock) looks at sentences (ended by a full
stop, a blank line, or the start or end of a display, box, item or heading) that cite an
`\assumptionid` or `\approximationid` next to "revoke", "replace", "no longer", "break" or "relax"
(any inflection); it is silent when an `ends` or `partial_ends` anchor falls inside the sentence, when
the cited assumption has an end `replaced_by`, and inside a do-not-edit block.

Every entry has `status: active | todo | skip` (with a `reason`), so coverage is explicit and
the report can say how much of the document is translated. This is what keeps the translation
cheap to update when the `.tex` changes: run `make sync`, fix what it lists, run the toy
profile (seconds), then the full one.

### 5.4 How an equation in psgw notation is evaluated

A claim quotes the document's LaTeX:

```yaml
- label: eq:rhog-t
  relation: '='
  lhs: '\rhogt'
  rhs: '\rho_y\,\frac{\VAt}{\VYt}'
  for: {t: generations}
  scenarios: [am_from_rm]
  rests_on: [GE-indep-within, Constant-fitness, Primary-AM, I5]
  methods: [simulation, symbolic]
```

1. **Tokenize against the symbol table.** The string is scanned for the longest symbol
   template that matches at each position; everything else must be algebra. So a leaf is always
   a declared symbol, and an undeclared one is an error that names it.
2. **Parse the algebra.** The LaTeX subset is deliberately small: numbers; `+ - \cdot` and
   juxtaposition; `\frac`, `\tfrac`, `\dfrac`; `^` with a numeric or symbolic exponent;
   `\sqrt`; `\log_2`; sized delimiters (`\big(`, `\Big[`, `\left(`); spacing commands, which
   are dropped; `\sum_{k}`, `\sum_{k=1}^{M}` and `\sum_{k \neq l}` over a declared index; and
   the moment operators `\E[...]`, `\Var[...]`, `\Cov[...,...]`, `\Corr[...,...]`, with
   `\mid` for conditioning.
3. **Moment operators become statistics.** `\Var[\,g_i\,]` is `var(g)`; `\Cov[g_i, e_j]` with
   `for: {(i, j): full_siblings}` is `cov(g[i], e[j]; pairs=full_siblings)`. No letter
   implies a relation: a pair of mates is `for: {'(m, p)': mates}` (section 5.8).
   `\E[a \mid b] = c` becomes a conditional claim (section 4.3).
4. **The result is an expression tree** (`checks/core/expr.py`): numbers, symbols with their
   indices, operations, sums, statistics. It is stored in the compiled plan as JSON. psgs
   evaluates it on labeled arrays from the measurement records; pathMgr converts it to sympy.

A claim may also give the whole chain, `latex: 'D^{(t)}_{kk} = p_k q_k \qquad \text{for all } t'`,
with `sides: [i, j]` choosing two sides of a chain of more than two; text after a top-level
`\quad` or `\qquad` is kept as `options.qualifier`. `for` maps each index letter to what it
ranges over: `generations`, `sites`, `individuals`, `origins`, or the name of a relation set of
`document.yaml` for a single letter; a pair `"(i, j)"` takes a relation name (its individuals are
the two letters). Every index letter an expression uses must be bound by a sum or be a key of
`for` (section 5.7).

A **conditional claim** (a left side `\E[a \mid b]`) is judged by regressing `a` on the
unit-level factor of its right side, so the right side must factor into scalar quantities times
one unit-level expression: a product is split into its factors, a sum, a statistic or a symbol is
one factor, a statistic reduces its arguments (a scalar), and a symbol is unit-level when it fills
an individual slot with a free index letter. Compile writes the unit-level factor to
`options.regressor` and the product of the scalars to `options.scale` (a right side with no
unit-level factor has `regressor: null`); with more than one unit-level factor it fails and asks
the entry to give `regressor:` itself (the document's LaTeX or `{expr: ...}`).

A **predicted-zero check** (one side the number 0, in a claim or a derived check) takes
`tolerance.zero.abs` directly only when the other side's top-level statistic is `corr` or
`fraction` (or a registered function declared dimensionless, passed to the compiler); any other
gives a scale, `tolerance: {of: <expr>}`, and its band is `zero.abs` times that scale, written
into the compiled plan as `{rel: <zero.abs>, of: <expr>}`. Compile refuses a predicted-zero
check with neither, and refuses `{abs, of}` without `rel` anywhere (section 4.3).

**The escape hatch.** Where the LaTeX is not worth parsing (a table cell, a caption, a claim
spread over prose), the side is given as a quantity expression and the LaTeX is kept only as
the anchor:

```yaml
- quote: 'Standardized alleles always have a variance of $\Var[\tilde{x}_{ik}^{(u)}] = \tfrac12$.'
  relation: '='
  lhs: {expr: 'var(x_m / sqrt(2*p*q); by=site)'}
  rhs: {expr: '0.5'}
  aggregate: mean
```

The compiled plan does not distinguish the two routes: both are trees.

### 5.5 Assumption entries

```yaml
- box: Large-Ne
  kind: assumption
  justifies: [Random-mates-unrelated]
  checks:
    sensitivity:
      parameter: {population.founders.n: [250, 500, 1000, 2000, 5000, 20000]}
      driver: '1/(2*N_e)'
      replicates: 20
      targets: [Random-mates-unrelated.derived, eq:var-x]

- box: Random-mates-unrelated
  kind: approximation
  checks:
    derived:
      - lhs: {expr: 'mean(x_m * x_p; by=site)'}      # D_{k/k}
        rhs: {expr: '0'}
        tolerance: {rel: 0.01, of: 'p*q'}
        error_scale: 'p*q/(2*N_e)'
        aggregate: mean

- box: GE-indep-across
  checks:
    structural: {all: [{named: trait.no_indirect_effects, trait: y}, {named: mating.is_random, phase: all}]}
    derived:
      - lhs: {expr: 'corr(g[i], e[j]; pairs=close_family+unrelated)'}
        rhs: {expr: '0'}
        tolerance: {abs: 0.01}
  partial_ends:                          # the text says assortative mating breaks it, for these pairs
    - revoked_at: {quote: 'which breaks \assumptionid{GE-indep-across}'}
      pairs: [mates]

- implicit: I5
  quote: 'any other correlations between mates'' values emerge from their association with the phenotype'
  statement: 'Under primary assortative mating, all covariance between mates passes through the phenotype.'
  checks:
    derived:
      - lhs: {expr: 'rank_one_fit(values=[g, e, y]; pairs=mates)'}
        rhs: {expr: '1'}
```

A box's id, kind and statement come from the `.tex` through its anchor (an entry whose `kind`
disagrees with the box is an error); the entry adds only what the document does not contain: the
kind of check, the predicate, the quantities, the tolerance. An implicit assumption is anchored
by `implicit: <id>` with one of `quote` (optionally `near`), `label` or `section`. `status` is
`active`, `todo` or `skip` (with `reason`); a `todo` or `skip` entry keeps its anchor, so the sync
still finds it, but its checks are not compiled or evaluated. `ends` takes one of `revoked_at`
and `until` (each an anchor, so `{until: {section_end: sec:base-model}}`) or `replaced_by: <id>`,
and `conditional_ends` lists `{when: {<convention>: <value>}, ends: ...}` for the user's open
rulings (`ends` may be `never`). Where the text says what breaks an assumption and for which
pairs, `partial_ends` lists `{revoked_at | until: <anchor>, pairs: [<relation or relation set>],
when: {...}}`: the assumption stays in force, and from that anchor on it no longer holds for pairs
of those relations (`breaks: revokes` is exactly this, for `GE-indep-across`,
`GE-joint-indep-across` and `Env-indep` and the mates; `when: {breaks: revokes}` makes it follow the
convention). An assumption that "goes with" another is a plain `revoked_at` on the same anchor.
`provisional: <reason>` marks an entry that stands only until the user rules or writes more.
A partial end is refused unless a derived check of the entry is indexed by relation (`pairs=<set>`
in an expression, or a `pairs` key on the check) and the checks together cover every relation
named. `checks.structural` and `checks.path_model` may be a list of clauses `{pairs: all |
[relations], predicate: ...}`; a bare predicate is one clause over all pairs. A clause is dropped
at a position when its pairs lie entirely inside that position's `except_pairs`, so the verdict
that applies depends on where a claim stands (section 5.7). The `{expr: ...}` sides of a derived check are parsed to expression trees at compile.
`checks.structural` is a predicate over a simulation scenario's complete spec (section 4.2),
`checks.path_model` a predicate over a path-model spec or the string `assumed` (section 5.7).

### 5.6 Conventions: the user's rulings as data

`document.yaml` holds, in one place, every reading of the document that a check depends on:

```yaml
tex: ../relative_covariance.tex
conventions:
  p_k: reference_frequency        # V1
  constant_freq: realized         # V2
  V_A0: genic                     # V3, D-0018
  expectation: within_population  # V5
  M: all_sites                    # V6
  breaks: revokes                 # V11 (D-0034): revokes | in_force
  well_behaved_scope: document    # V10 (D-0033): document | section
  independence: first_moments     # V12
  rho_y: measured                 # V13, D-0009
tolerance: {z: 3, exact: {rel: 0.02}, approx: {rel: 0.05}, zero: {abs: 0.01}}
relation_sets: {}
```

Symbol bindings and scope rules read these values, so a ruling by the user changes one line and
a recompile, not the entries. Section 11 gives the default for each and what each alternative
does.

### 5.7 The compiled plan

`python -m popstatgensim check compile verification/ --tex ... -o plan.json` writes one
self-contained JSON file (`schema: psgs.plan/1`):

- the document (path, digest of the `.tex`, the psgw commit) and the conventions;
- every item in document order with its position, section, kind, quoted statement or equation;
- for every claim: both sides as expression trees, the symbols with their per-tool bindings,
  the set in force, `rests_on`, methods, tolerances;
- for every assumption: its interval of force, its checks, its expectations per scenario, and
  its structural verdict in every scenario (structural checks need no simulation, so they are
  evaluated at compile time);
- the scenarios: simulation scenarios already completed (section 2.3) for each profile, and the
  specs of the pedigree and path-model scenarios (section 4.5). A path-model scenario written
  in `scenarios.yaml` as a template over a relation (`pedigree: {relation: $R}`) is expanded
  here, one concrete scenario per relation of the claim's `for`, named `<template>@<relation>`,
  so no reader derives a scenario. The relation set may be bound either way a claim binds one:
  `R: <set>`, or the pair form `'(i, j)': <set>`; each relation's instance of the claim is
  evaluated on its own scenario and the result is labeled by relation.
- the symbols, **one entry per id**: `tex` is the list of the id's LaTeX templates, `indices`
  the type of every index letter its templates use (one type per letter), and the bindings and
  `on` belong to the id. Expression trees refer to symbols by id, so a reader keys the table by
  id. (A reader meeting an older plan with one entry per template merges entries of one id and
  fails only if their bindings differ.)

How it is built (`checks/core/compile.py`, `compile_plan(translation, tex, *, complete,
structural, path_model, commit)`): the translation arrives as plain data and the three things
that need the rest of psgs are **functions passed in** (`complete`: `study.complete`;
`structural` and `path_model`: predicate evaluators returning `{"verdict", "because"}`), so
`checks/core` stays standard library and numpy; `checks/translation.py` reads the YAML and
wires them. Compilation refuses to proceed while the sync report (section 5.3) has an error, and
the error says which entries. A template that no claim uses is dropped, one that a claim uses
without naming a relation set in `for` is an error, and a scenario name may not contain `@`.
A simulation scenario needs both profiles, and may carry `generation_origin: {phase: k}` (the
document's `t = 0` is the generation that first mates under schedule phase `k`) or `{generation:
g}`, default `{generation: 0}`, written into the compiled scenario. **A profile may change sizes,
not structure**: the structural verdict of an assumption in a scenario must be equal in every
profile, and compilation fails naming the assumption and scenario otherwise. Besides the fields above the plan has, under
`document`, the `.tex` path, its digest, the commit, the sync counts and the coverage counts
(how much of the document is translated), and `scenario_templates` (each template with the
names it expanded to); and, among the items, one `{"kind": "definition", "label", "position",
"section", "quote", ...}` per label listed under `definitions:` (readers of the plan ignore
them; the report lists them). Item positions are offsets into the `.tex`.

Two parts of the compiled plan are stated exactly because other tools read them.

**Structural verdicts.** Every assumption item has
`"structural": {<scenario name>: {"verdict": ..., "because": [...]}}` for every scenario of
every kind, with `verdict` one of `holds`, `violated`, `by_construction`, `assumed` (path models
only, section 7) and `not_evaluated` (the assumption has no predicate for that kind of
scenario). A reader that finds no entry treats it as `not_evaluated`. Which predicate applies
depends on the scenario's kind: a simulation scenario gets `checks.structural` evaluated on each
profile's complete spec (the verdicts must agree, as stated above); a path-model scenario gets `checks.path_model`, a predicate over its spec
or the string `assumed`; a pedigree scenario has no predicate kind and is always
`not_evaluated`. An entry with `status: todo` or `skip`, or no predicate of the right kind, is
`not_evaluated` everywhere; a predicate that cannot be evaluated is a compile error naming the
assumption and the scenario. The verdict above, in the assumption item, is over the full domain
(every clause, the worst verdict, with the clause's `pairs` named in its reasons). Because a
partial end shrinks the domain, each `in_force` entry of a claim item also carries
`"structural": {scenario: {"verdict", "because"}}` for the scenarios the claim lists: the verdict
with the clauses dropped whose pairs lie entirely inside the entry's `except_pairs` (and
`not_evaluated` when none is left). Each `in_force` entry is `{"id", "status", "except_pairs"}`;
`except_pairs` is the union, set names expanded to relation names, of the partial ends located
before the item, empty meaning in force for all pairs, and a claim about pairs of a listed
relation does not rest on that assumption.

**Index sums.** An expression tree's sum node is
`{"type": "sum", "index", "over", "lower", "upper", "excluding", "body"}`. Binding is by name;
there is no separately declared bound variable. The compile step guarantees, and readers may
rely on:

1. an index value in the body equal to the sum's `index` is bound by the nearest enclosing sum
   with that index;
2. an index value is a variable if and only if it is bound by an enclosing sum or is a key of
   the claim's `for`; anything else is a literal (`0`, `eq`, `m`, `p`, a role). A letter that
   is neither is a compile error;
3. no shadowing: a sum is never nested in a sum over the same letter, and a sum index is never
   a key of `for`;
4. `excluding` names a letter that is free in the sum (bound outside it, or by `for`) and has
   the same index type;
5. inside a text index expression (`t+1`, `u(i)`) a bound letter is an identifier token
   (letters with trailing primes); for a sum index the only arithmetic is a generation offset;
6. `over` is the index type of the bound letter (`site`, `generation`, `individual`, `origin`,
   `relation`), taken from the template slot the letter fills (`\beta_l` against `\beta_{k}`,
   whose `k` is a site, makes `l` a site). It is optional in the tree format; the compile step
   always writes it;
7. `lower` and `upper` both null mean the whole index set of that type in the scenario;
   `\sum_{k=1}^{M}` is normalized to nulls, so no evaluator interprets numeric bounds for a
   sum over sites. Bounds that are not null occur only in sums over generations.

For example `\sum_{l \neq k} \beta_l D^{(t)}_{kl}` is

```json
{"type": "sum", "index": "l", "over": "site", "lower": null, "upper": null, "excluding": "k",
 "body": {"type": "op", "op": "mul", "args": [
   {"type": "sym", "name": "beta", "indices": {"k": "l"}},
   {"type": "sym", "name": "D_gametic", "indices": {"k": "k", "l": "l", "t": "t"}}]}}
```

psgs reduces the dimension named `l`, dropping the terms where `l` equals `k` first. pathMgr
expands the sum over its model's index set by substituting each element for the letter.

Everything downstream reads only this file: the psgs engine, the pathMgr evaluator and the
report. Neither pathMgr nor the report parses LaTeX or YAML or recomputes scope.

### 5.8 From a claim to quantity requests

A claim is two expression trees and a `for`. The engine turns it into requests by one rule,
according to which index letters each side still depends on once its moment operators and sums
are applied. The types come from `for`: **sampled units** are individuals and pairs;
**labels** are generations, relations, origins and sites.

**Reduction.**

- A moment operator (`\E`, `\Var`, `\Cov`, `\Corr`) reduces over the sampled units inside
  it: the individuals of the cohort, or the pairs of the relation that `for: {'(i, j)': R}`
  names, which becomes `pairs=R`. Sites inside it stay labels (`by=site`) and so do
  generations. When its argument involves no individual and no pair, only site-level symbols,
  it reduces over sites (the document's expectation over variants); a claim option `over:`
  overrides.
- A symbol whose template has two individual slots filled by the pair's letters is a pair
  variable and takes no role (`A`, `pi`, `d_deg`, `Theta_hat`). A symbol with one individual
  slot filled by `i` or `j` of a pair takes that role (`y[i]`, `y[j]`). The index expressions
  `m(i)` and `p(i)` become `[mother]` and `[father]`; `u(i)` with `u` an origin is the mother
  for `m` and the father for `p`.
- A factor that does not involve a sum's index moves outside the sum, so a double sum over
  sites whose body separates becomes a product of two single sums. A single sum over sites of
  an individual-and-site expression becomes `sum_sites(...)`; a sum of site-level symbols in a
  population claim is `sum(...; over=sites)`. A sum over two site indices that does not
  separate would cost the square of the number of sites and is refused, with a message saying
  to bind the whole term to a quantity (the reduced forms of section 3.6 exist for this).

**Three forms.**

| form | when | what is requested | how it is judged |
|---|---|---|---|
| population claim | after reduction neither side depends on a sampled unit | every statistic leaf; a site-level expression outside any statistic as `each(...; over=sites)` | section 4.3, on labeled values (`regression` across sites by default) |
| identity over units | both sides depend on a sampled unit and there is no moment operator ("for every individual", "for every pair of this relation") | `max(abs(lhs - rhs))` and `rms(rhs)` over the units, per label; for `≈`, `rms(lhs - rhs)` | the ratio against floating-point tolerance for `=` (an identity holds for every unit or it does not), against the `approx` tolerance for `≈`; no standard error; the worst replicate decides |
| conditional claim | the left side is `\E[a \mid b]` | `slope(a ~ U + ...)` and the regressors' spreads, over the index set that `for` names | section 4.3 |

- For a conditional claim the regressor `U` is the product of all right-side factors that vary
  over the units, sub-indices included; only factors constant over the units go to the scale.
  In `\E[x^{(u)}_{ik} x^{(v)}_{jk} \mid \Theta^{(uv)}_{ijk}] = p_k q_k \Theta^{(uv)}_{ijk}` the
  units are pairs, sites and origins, the regressor is `p*q*Theta_uv` and the scale is 1. A
  regressor that is constant over the units (the pedigree relatedness within one relation)
  leaves the slope undefined: the compiler refuses such a claim and asks for a relation set.
- **A relation set in a conditional claim is pooled.** The claim conditions on the regressor,
  not on the relation, so `for: {'(i, j)': close_family}` gives one regression over the pairs
  of all the set's relations (`pool=true` on the request), and a regressor that is constant
  within each relation, such as the genetic degree, is estimated from the differences between
  relations. The claim option `pool: false` asks instead for one fit per relation, which makes
  sense only for a regressor that varies within a relation (realized kinship, genotypic
  similarity). For population claims and identities a relation set keeps meaning one result
  per relation. A pooled fit weights each relation by its number of pairs; the result's table
  gives the pair count per relation so that a fit carried by one relation is visible.
- A claim whose sides differ (one depends on a sampled unit, the other is a population
  quantity) is a compile error that says to wrap the unit-level side in a moment operator. A
  plain number is not a population quantity: a unit-level side against a constant is an
  identity over units ("the kinship of every such pair is 3/16"). An identity that contains a
  moment operator or a population quantity inside a unit-level expression is refused.
- An identity `=` holds when `max|lhs - rhs|` is at most `1e-9` times `rms(rhs)` (in absolute
  terms when `rms(rhs)` is 0).
- **Conditional claims pool over all their units**, sites included. When the units are people
  or pairs at sites, a regressor may vary only across sites (`p_k q_k`) or only across pairs,
  and a fit made site by site is then undefined or uninformative. The request is one
  regression over the whole unit set, computed by accumulating moments while streaming the
  sites. Until the quantity API offers that, the engine may fit per site and combine the
  coefficients within each replicate, weighting each site by its number of units times the
  variance of the regressor there (which reproduces the pooled slope up to the per-site
  intercepts); the combined coefficients are judged once, never site by site, since thousands
  of labels judged separately can reach no verdict. A regressor made only of site-level
  symbols is fitted across sites, on the per-site means of the response. A regressor that
  reads both people and sites asks for both sets of requests, and the judge uses the
  within-site fit where the regressor has spread within sites and the across-site fit (site
  means on site means) where it has none, saying which. Origin labels (at most four)
  and generations stay labels.
- A conditional variance of a centered symbol is the conditional mean of its square:
  `\Var[a \mid b] = c` is lowered as `\E[a^2 \mid b] = c`; of a symbol that is not centered
  it is refused.
- Whatever the compile step knows about pedigree quantities being constant within a relation
  comes from the variable registry (the variables that need only the pedigree), not from a
  list of names; and the judge reports a regressor with no spread in the fitted index set as
  an error naming the request, whatever the compile step thought.
- **One implementation of this section.** The engine's lowering is the only code that decides
  regressor, scale and form; the compile step calls it to validate a claim, and stores nothing
  that the engine would recompute. A `regressor:` written in the entry is the exception: it is
  the stated escape for a right side with several unit-level factors, and it is honored.
- A symbol bound to a spec parameter that occurs inside a unit-level expression is replaced by
  its value **for each study, from that study's complete spec**, so that a sweep over the
  parameter changes the request.
- A claim over generations asks only for the generations it judges: with the `generations`
  option, those (and their shifts for `t+1`, `t-1`); without it, all of them.
- An identity over units is how the `self` method runs, and how exact pedigree claims run on
  the pairs of a relation. Its requests reduce inside the quantity engine, so no value of an
  individual or a pair is exported.

**Letters are bound, never implied.** An individual letter in a claim is one of: a unit letter
bound by `for` (`i: individuals`, or the two letters of a pair, whatever they are:
`'(m, p)': mates`, `'(m, o)': mother_offspring`); a relative of the unit declared in the
claim's `individuals` map (`individuals: {m: 'm(i)', p: 'p(i)'}` for the parents of a pair of
siblings); or an accessor written in the equation itself (`m(i)`, `u(i)`). A symbol with two
individual slots filled by two relatives is the pair variable of that pair
(`\widehat\Theta_{mp}` with the map above is `Theta_hat[mother(i), father(i)]`). An individual
letter that is none of these is a compile error; no letter means "mates" or anything else by
itself. A letter's meaning is fixed by the type of the slot it fills, so one letter may serve
in two roles without ambiguity: in `\widehat\Theta^{(mm)}_{ij} = \tfrac12(1 + \widehat{f}_m)`
with `individuals: {m: 'm(i)'}`, the `m` in the origin slots is the maternal origin and the `m`
in the individual slot is the mother. The equation is entered as the document writes it.

**Sites as units.** Sites are labels unless a moment operator reduces over them, which it does
when its argument involves no individual and no pair. They are then the claim's units, and
the forms apply unchanged: `\E[\beta_k^2 \mid p_k] = \sigma_\beta^2 [2 p_k q_k]^{-1}` with
`for: {k: sites}` is a conditional claim over sites, `slope(beta**2 ~ (2*p*q)**(-1);
over=sites)` with scale `\sigma_\beta^2`. The claim option `sites:` (`all`, `causal`, a named
mask) says which sites.

**Moments over an ensemble.** Some of the document's moments average neither over people nor
over sites but over redraws: over effect sizes with the genotypes held fixed
(`\E[V_A]`, `\Var[V_A \mid \bX]`, `\E[g_i g_j \mid \bX]`), or over founder alleles with the
transmissions held fixed (`\Cov[\cdot \mid \Tinfo]`). A claim says so with
`replicate_level: traits | founders | population` (default `population`, the ordinary
replicates):

- The claim's **outermost** moment operators are then moments over the draws of that level;
  operators inside them reduce over units as usual. The scenario supplies the draws through its
  replicate counts per level (`replicates: {population: 3, traits: 100}`), which the engine
  turns into studies that differ only in `draws.traits` or `draws.founders` (section 2.3). The
  counts may differ by profile (`replicates: {toy: {population: 2, traits: 10, founders: 2},
  full: {population: 6, traits: 100, founders: 5}}`). A draw study carries only the requests of
  the claims at its level; draw 0 is the population's own study.
- **A population-level argument** (`V_A`, itself a variance over individuals): each draw gives
  one number; the ensemble mean or variance (denominator one less than the number of draws) is
  computed by the judge over the draws of one population, and populations are the replicates.
  With a single population the standard error of an ensemble mean is the spread over its
  draws; an ensemble variance from one population has no standard error and is `inconclusive`
  unless the scenario has several populations.
- **A quantity against its own expectation** (`V_A ≈ \E[V_A]`): a leaf outside the ensemble
  operators that itself changes from draw to draw is read in every draw, and the claim says
  that a typical draw is close to the expectation. Its mean deviation over draws is zero by
  construction and is not what is judged. The judged number is the root mean square over the
  draws of the relative deviation (the coefficient of variation of the quantity), with standard
  error that number over the square root of twice the draws less one: the claim holds when it
  is credibly below the tolerance, and is violated when credibly above. A leaf that does not
  change with the draw (a spec parameter, a quantity of the genotypes at level `traits`) is
  read once per population. This form applies only when the claim compares a quantity with a
  moment of that same quantity. Any other leaf outside the operators that changes with the
  draw is replaced by its mean over the draws, and the result says so. A parameter of the
  distribution that is drawn from (the kurtosis of the effect sizes in the `Many-variants`
  justification) is neither: it is the distribution's own value, bound to the spec and read
  once, not the value realized in a draw.
- **A unit-level argument** (`\E[g_i g_j \mid \bX]`, one value per pair): the mean over draws
  for each pair cannot be formed, because unit-level values never leave a draw. It is not
  needed: the other side is fixed across the draws, a regression coefficient is linear in the
  response, so the claim is judged as a conditional claim **within each draw**, and the
  coefficients are averaged over the draws. The side carrying the operator supplies the
  response, the other side the regressor. The compiler checks that the regressor does not
  depend on what is redrawn (no effect size at level `traits`, no allele at level `founders`).
- An ensemble covariance or variance of unit-level arguments is taken as the ensemble mean of
  their product, which is right when the arguments are centered; symbols say so with
  `centered: true` in the symbol table (the document defines `x`, `g`, `e`, `y` centered), and
  the compiler refuses the form otherwise. So
  `\Theta^{(uv)}_{ijk} = \Cov[\mathring{x}^{(u)}_{ik}, \mathring{x}^{(v)}_{jk} \mid \Tinfo] / (p_k q_k)`
  regresses, within each founder draw, `x_u[i]*x_v[j]` on `p*q*Theta_uv` (slope 1).
- A line of a derivation whose only content is that an expectation is linear (a double sum
  over sites of `\E[\beta_k \beta_{k'} \mid \cdot]` that does not separate) is not given a
  quantity: its entry is `status: skip`, naming the lines before and after it that carry the
  checkable content.

**Where each leaf is measured.** In order of precedence: the claim's `on_symbol` map
(`on_symbol: {V_A: {generation: t}}`), the symbol's own `on` in the symbol table, the claim's
`on`. Operators and other leaves without an `on` of their own take the claim's, and
individual-level symbols inside an operator are measured on the operator's units. A generation
in any `on` may be an expression in the claim's generation letter (`t`, `t+1`, `t-1`), in
document time. So for a covariance between mother and offspring in terms of the parents'
variances: `for: {'(m, o)': mother_offspring, t: generations}`, `on: {generation: 't+1'}` for
the pair (a pair is dated by its younger member), while `V_A`, `V_Y` and `rho_y` keep the
symbol table's `on: {generation: t}`.

## 6. simmgr's job graph **[contract]**

simmgr today has two pipelines that share only helpers: a registry of flat runs with Slurm
packing and no notion of reuse, and a local two-stage runner with reuse and no Slurm (simmgr
inventory, section 0). The rewrite on branch `v2` has one model: **a registry of nodes and
edges**, with the existing packing layer working on whatever nodes are ready.

### 6.1 Three hierarchies, kept apart

The user's "hierarchical system of chaining and grouping" is three different things in the
current code. The design names them and keeps all three:

| hierarchy | levels | what it is for |
|---|---|---|
| **collections** | project → sheet → set → nested sets → study | organizing and selecting: names, status roll-ups, reports |
| **the graph** | node → its parent nodes | data dependency and sharing: what must exist before what |
| **packing** | attempt → group → array task → array | resources: many short nodes in few Slurm allocations |

Node kinds are defined by the tool. For psgs:

| kind | spec | parents | artifact | cost |
|---|---|---|---|---|
| `population` | the complete population spec, with the traits that drive mating | none | `pop.save()` directory (arrays and a manifest, no pickle) | heavy |
| `traits` | traits that do not drive mating, with an effect-draw key | population | trait values and the realized architecture of the added traits | light |
| `cohort` | a cohort spec | population or traits; another cohort | member indices | light |
| `records` | one GRM, set of summary statistics, LD Scores or LD blocks | cohort | the record's `.npz` | medium to heavy |
| `measure` | a batch of light quantity requests | cohort | measurement records | light |
| `estimate` | one heavy quantity (an estimator) | cohort, records | measurement records | heavy |
| `export` | bundle options | cohort | `export_bundle` directory with `bundle.json` | medium |

- **Sharing is content addressing.** Two studies with the same complete population spec have
  the same population node; ten estimators on one cohort are ten `estimate` nodes with one
  `cohort` parent; two of them using the same GRM share one `records` node. Nothing has to be
  declared shared.
- **The `traits` level** generalizes today's "trait runs over a population": psgs already
  guarantees that a trait added after the fact has the values it would have had at
  construction when it does not drive mating. psgs's `plan` therefore moves such traits out of
  the population node whenever the population keeps the genotypes they need, and always when
  the study declares `redraw: [traits]` (section 2.3), so many architectures, or many effect
  draws on fixed genomes (inventory gap G11), reuse one simulated history. The traits node
  recomputes the traits' values from the stored allele states at the generations that are
  measured, nothing more.
- **Heavy kinds run one node per job**, declared by the kind (`packing: one_per_job`). That is
  the officially supported form of "apply different estimators to the same population and
  sample, in parallel across Slurm jobs".
- The graph model allows a node with many parents (a fan-in). The first version does not use
  one: judging checks across replicates is cheap and happens in psgs from exported records
  (section 6.6).

### 6.2 The tool protocol: what a simulator-like tool implements

simmgr knows a tool only through this interface, named in the sheet as `module:object` and
matched structurally (the tool does not import simmgr):

```python
class Tool(Protocol):
    name: str
    def kinds(self) -> dict[str, KindInfo]: ...
        # KindInfo(schema, behavior, cost="light"|"heavy", packing="group"|"one_per_job",
        #          replicate_path=<where a replicate index goes in the spec, or None>)
    def complete(self, study: dict) -> dict: ...
        # validate and fill every default; idempotent, and it keeps shapes: every path a
        # sheet may set exists in the completion (section 2.3)
    def plan(self, study: dict) -> list[NodeRequest]: ...
        # NodeRequest(local_name, kind, spec, inputs={input_name: local_name})
    def run(self, kind: str, spec: dict, inputs: dict[str, Artifact], out: Path,
            ctx: RunContext) -> None: ...
        # write the artifact into `out`; report through ctx.event(...)
    def load(self, kind: str, artifact: Artifact) -> object: ...          # optional
    def features(self, kind: str, spec: dict) -> dict[str, float]: ...    # optional
```

- simmgr owns identity (section 2.4), the registry, scheduling, attempts, logs and the
  completion marker. The tool owns the meaning of specs and the content of artifacts.
- An **artifact** is a directory. simmgr writes `artifact.json` into it last, atomically,
  after `run` returns: kind, node id, digest of the spec, the tool's version description, the
  files with their sizes and digests, and a small `summary` the tool supplies. Its presence is
  the definition of "complete", as the population store's marker is today.
- `load` lets a worker keep a parent in memory between consecutive nodes of one group
  (section 6.4). `features` gives the resource model its numeric inputs from the spec.
- **`SubprocessTool`** ships with simmgr and implements the protocol for any command-line
  program (`<cmd> complete`, `<cmd> plan`, `<cmd> run --kind K --spec F --input name=DIR --out
  DIR`). A toy simulator that is not psgs lives in simmgr's tests and runs through it; that
  test is the proof that simmgr is not tied to psgs.
- psgs's implementation is `popstatgensim.integration.simmgr:tool`.

### 6.3 Sheets

```yaml
schema: simmgr.sheet/1
tool: popstatgensim.integration.simmgr:tool
project_seed: 1
base: {population: {...}, cohorts: {...}, measurements: [...]}     # a study spec, partial
profiles: {toy: {...}, full: {...}}
sets:
  - name: am_strength
    axes:
      - product: {population.schedule[1].mating.assortment.r: [0.0, 0.3, 0.6]}
    replicates: {population: 6}
    sets:
      - name: small_n
        override: {population.founders.n: 1000}
        replicates: {population: 20, cohort: 3}
```

- Expansion is generic: apply the profile, walk the sets (a nested set inherits and
  overrides), take products and zips of axes, apply replicates. A replicate count is given per
  kind and goes where the kind's `replicate_path` says: one path per kind (for psgs,
  `population.seed.replicate`, `draws.traits`, `draws.cohort`; section 2.3). Overrides are
  applied to the sheet's base as written; each result is passed to `tool.complete` once, then
  to `tool.plan`.
- The expansion is stored as an immutable file (`sheets/<id>/studies.jsonl`: collection path,
  axis values, replicate indices, complete spec digest, node ids), which is what today's
  manifest is. A sheet can be expanded again after the tool changes; nodes whose identity did
  not change are reused.
- Defaults live in exactly one place, the tool's `complete`. The five scattered sources of
  defaults in today's simmgr (inventory section 1.4) go away, and the simulator script's own
  fallbacks with them.

### 6.4 Scheduling

- **Readiness.** A node is `ready` when every parent has succeeded, `blocked` when a parent
  has failed. Both are derived, like run status today.
- **Waves.** `simmgr plan` selects ready nodes, predicts resources per kind, and packs them
  with the existing algorithm (bucket by allocation, fill a group up to the time limit, split
  arrays at the size limit). `simmgr submit` submits; `simmgr collect` reads logs, `sacct` and
  completion markers and moves the frontier. `simmgr run --until-done` loops the three.
- **Chaining ahead.** `--chain` submits later waves at once, each array depending on the
  previous one with `--dependency=afterany`, and each task checks its parents' completion
  markers when it starts, exiting as `blocked` if one is missing. `afterany` with a marker
  check is used instead of `afterok` so that one failed population does not hold back the
  descendants of the others. This is possible because resource features come from specs, so a
  node can be planned before its parents exist.
- **Affinity.** Within a group, nodes are ordered by their main parent, and the worker keeps a
  small cache of loaded parents (`tool.load`). Thirty light `measure` nodes on one population
  load it once.
- **Exactly once.** A node has one identity and the controller is the registry's only writer,
  so it never plans a node that has an active attempt. Workers still never write the registry.
  As a guard against a second controller or a simultaneous local run, a worker claims
  `nodes/<id>/` by creating a claim directory atomically before running and skips a node whose
  artifact is already complete.
- **Local execution.** `simmgr run --local --jobs N` executes the same graph in a process
  pool with the same artifacts and registry. It replaces `run_local.py`.
- **Retries and resources** stay as they are (attempts, retry policies, pilot sampling, the
  runtime and memory regressions), with `kind` as a feature and one model per kind.

### 6.5 The registry

SQLite, written only by the controller, schema version 3, with one migration module:

| table | holds |
|---|---|
| `nodes` | id, kind, tool, schema, behavior, status (derived), artifact path, summary |
| `edges` | child, input name, parent |
| `sheets`, `studies`, `study_nodes` | the sheet as written; one row per expanded study with its collection path, axis values and replicate indices; which nodes each study uses |
| `attempts` | as today, keyed by node |
| `plans` | as today |

Complete specs are files (`nodes/<id>/spec.json`), next to the node's artifact and logs. One
module defines the status vocabulary. Plan directories keep their TSV layout. The registry
tables, the plan directories and the log layout are the surface the dashboard will read when
that work resumes; they are documented and versioned for that reason.

### 6.6 Results and selection

- `measure` and `estimate` nodes write measurement records (section 3.5).
  `simmgr export-results --sheet S [--where ...] -o results.jsonl` writes every record joined
  with its study's collection path, axis values, replicate indices and node ids. This file is
  what `check judge` reads and what any other analysis loads. A node may serve several studies,
  so records stored with a node carry no study; the export writes one row per study and record
  and sets `provenance.study` to the study's digest (section 3.5). For every requested
  measurement of a failed node, or of a node with a failed ancestor, it writes an error line
  instead, so that a failure and a measurement not run yet stay distinguishable.
- Selection understands the three hierarchies: `kind=estimate`, `set=am_strength/small_n`,
  `params.population.founders.n >= 2000`, `status=failed_oom`, `descendants-of=<node>`,
  `ancestors-of=<node>`, combined with `and`, `or`, `not`.
- `export` nodes replace `generation_manifest.py`: a downstream tool reads the listing of
  `export` artifacts and each one's `bundle.json`. Sample identifiers come from psgs's bundle,
  never from simmgr.

### 6.7 What is kept, replaced and removed in simmgr

| kept | replaced | removed |
|---|---|---|
| content-addressed explicit specs; run and attempt separation; controller-only writes; plan directories; group and array packing; resource modeling; completion marker and atomic writes; JSONL events; failure classification | flat `runs` by `nodes` and `edges`; manifests by sheet expansions; the population store by a store for any kind; two spec dialects by one sheet format; the argv-and-file-name contract by the tool protocol | `run_local.py`, `generation_manifest.py`, pickled populations, simmgr-made sample lists and aliases, the alpha-API demos, `mini_yaml` (PyYAML becomes a declared dependency), duplicated `sbatch` construction |

The five open questions of the simmgr inventory, answered: (1) the unit is a node with a kind
and parents, and artifacts are a property of nodes, not a second store; (2) "ready" is the
completion marker, learned by the controller, and exactly-once comes from identity plus the
single writer plus a claim; (3) identity covers the complete spec, and the sheet as written is
stored beside it; (4) packing operates on the ready frontier per kind, with affinity for
in-memory sharing; (5) SQLite and plan TSVs stay, and artifact manifests carry what the tool
knows.

## 7. The pathMgr adapter and its limits

New module `pathmgr.genetics.statements` on branch `integration`, with a command line
(`python -m pathmgr check plan.json -o results.jsonl`). It reads the compiled plan, evaluates
every claim that lists `symbolic` among its methods, and writes result records
(section 4.6) with `method: symbolic`. Nothing is added to `pathmgr.core`, and no data input is
added anywhere, which keeps pathMgr's stated scope boundary.

**Path-model scenarios.** A claim's symbolic check runs on a scenario of kind `path_model`
(section 4.5). It is its own kind, not a field of a pedigree scenario and not something
pathMgr infers from a relation: whether the model is unrolled or at equilibrium, how deep it
goes and what is held fixed across generations are choices the translation has to state. In
the compiled plan:

```json
{"kind": "path_model",
 "description": "parent and offspring, first generation of assortative mating",
 "spec": {
   "schema": "pathmgr.path_model/1",
   "family": "g_level",
   "stage": "unrolled",
   "pedigree": {"relation": "parent_offspring"},
   "individuals": {"m": "i", "o": "j"},
   "generations_before": 0,
   "mating": {"copath": {"on": "y", "correlation": "rho_y", "hold": "rho_y"}},
   "parameters": null,
   "basis": ["V_A", "V_E", "rho_y"]}}
```

| field | values and meaning |
|---|---|
| `family` | `g_level` (`y = g + e` on every individual of a pedigree), `allele_motif` (two founders assorting on `y`, their alleles, and children), `text` (a model in pathMgr's text format) |
| `stage` | `unrolled` (from a random-mating base) or `equilibrium`. Required for `g_level`, because the two builders differ by design. An `allele_motif` is always unrolled. Omitted for `text` |
| `pedigree` | `g_level` only; exactly one of `{"relation": <a name in psgs's relation registry>}` (pathMgr's canonical pedigree for it) or `{"scenario": <the name of a pedigree scenario of this plan>}` |
| `individuals` | the document's individual letters mapped to pedigree keys, or to another letter as an alias. With `pedigree.relation`, `i` and `j` default to the relation's two members in the registry's role order, so only aliases are stated; with `pedigree.scenario`, `i` and `j` are required. An `allele_motif` has fixed individuals `m`, `p` (the founders) and `o` (the child; `o1`, `o2`, ... with several) |
| `generations_before` | unrolled `g_level` only: assortatively mated ancestral generations added above the pedigree's founders. 0 means the founders are the random-mating base, the document's `t = 0` mates. Absent or 0 at equilibrium |
| `mating` | `{"copath": null}` is random mating. Otherwise the co-path: `on` (the variable matched on), `correlation` (the symbol of the correlation it induces), `hold` (`rho_y` or `mu`: which is constant across generations; default `rho_y`) |
| `n_variants`, `n_children` | `allele_motif` only; defaults 2 and 1 |
| `parameters` | null, or numbers for `V_A0`, `V_E`, `rho_y`: used for `≈` claims and when the depth exceeds what is tractable symbolically |
| `basis` | the symbols in which the difference of the two sides is simplified; optional, with a default per family |
| `text` | `family: text` only: the model's source, embedded by the compile step so the plan stays self-contained |

**Assumptions on a path model.** A path-model spec is a spec, so the structural predicates of
section 4.2 apply to it unchanged. An assumption entry may carry `checks.path_model`: either a
predicate evaluated against the spec (`Primary-AM` holds when `mating.copath.on` is `y`;
`Random-mating` when `mating.copath` is null), or the word `assumed`, meaning pathMgr's model
takes the assumption as given and cannot test it. The compile step evaluates these and writes
the verdicts into the plan (section 5.7), so pathMgr receives every assumption in force with
its status in the scenario already attached.

**Bindings.** A symbol's `pathmgr` binding has one of three forms:

| form | for | meaning |
|---|---|---|
| `{"node": "<family>"}` | everything that is a value of a person or an allele: `y`, `g`, `e`, `g_perp`, `x`, `x_allele`, ... | a family of nodes in the shared vocabulary. The symbol's own indices say which node: the individual (resolved through the scenario's `individuals`, including accessors such as `m(i)`, which pathMgr resolves on the model's pedigree), the site and the origin. pathMgr's adapter owns the map from a family and its indices to its node names (and builds a genotype as the sum of its two allele nodes) |
| `{"symbol": "<name>", "generation": ...}` | parameters: `V_A`, `V_E`, `rho_y`, `beta` | a symbol of the model. `generation` is optional: a number is that generation in document time (`0`), a string is one of the symbol's index letters (`"t"`), `"eq"` is equilibrium |
| `{"define": <LaTeX or {expr}>}` (compiled: `{"define": {"tree", "source"}}`) | a quantity the document defines through others and pathMgr has no object for | the definition, in terms of other symbols, used for this tool only (psgs keeps its own binding): the expected IBD state as the correlation of two founder alleles, the expected kinship as the average of the four, the expected inbreeding coefficient as the kinship of the two alleles of one person |

Quantities of the pedigree as a graph (`d_mu`, the number of coalescence paths, the genetic
degree) get no `pathmgr` binding: they are not path analysis, and the `pedigree` method checks
them exactly. A claim about them does not list `symbolic`.

**Evaluating a claim.** Build the model from the scenario's spec. Moment operators become
`engine.cov`, `var`, `corr` between nodes; a statistic written without an individual (the plain
form `var(g)`) is read at the individual the scenario maps `i` to, and a pair statistic at `i`
and `j`, provided its relation is the model's. Convert both expression trees to sympy with the
model's own symbol objects and decide by simplifying the difference in the scenario's `basis`.

**A model evaluates the instances it contains.** A claim may loop over generations, sites,
origins or relations; a path model is one pedigree at given generations with a few variants.
The symbolic method evaluates the claim at every combination of index values that the model
contains, and its result says which (`"instance": {"t": [0], "k": [1, 2]}`): a symbolic
`holds` is a proof for those instances and the report prints them. A claim none of whose
instances the model contains is `not_applicable`. What a model contains:

- generations: the founders of an unrolled `g_level` model are at document time
  `generations_before`, each later pedigree generation one more; an `allele_motif` has its
  founders at `t = 0` and their children at `t = 1`; an equilibrium model has only `eq`;
- sites: the `n_variants` of an `allele_motif`; none in a `g_level` model, where a sum over
  sites is `not_applicable` unless the symbol table binds the whole term to a symbol (as it
  does `V_A^{(0)}`);
- origins: `m` and `p` wherever the model has allele nodes;
- a `text` model declares what it contains, since its nodes are only names:
  `"index_sets": {"origin": ["m", "p"], "site": [1]}` and `"nodes": {"<family>": "<name pattern
  in {individual}, {origin}, {site}>"}`.

**Scale of alleles.** The document's alleles are centered and not standardized
(`Var[x^{(u)}_{ik}] = p_k q_k`, effect sizes per allele). A path model used for a claim about
alleles must be on that scale (`"alleles": "unstandardized"` in the spec, the default, with
`p_k q_k` as symbols); a model built with standardized alleles is `not_applicable` to such a
claim, never evaluated with `2 p_k q_k` read as 1.

| outcome | verdict |
|---|---|
| the difference simplifies to zero | `holds` (an identity, not evidence: reported as such) |
| it does not | `violated`, with the difference attached, and the chain decomposition as explanation |
| a `≈` claim | the exact difference is reported as the neglected term; a numeric comparison at the scenario's parameter values gives the verdict |
| the claim is outside second moments, a symbol has no `pathmgr` binding, or an assumption in force is neither encoded nor assumed | `not_applicable`, with the reason |

**Limits.** pathMgr computes exact second moments of linear structural models on one given
pedigree. It cannot confirm: anything about finite populations or samples (drift, `N_e`, the
variance of a statistic); IBD and coalescence probabilities, which the document's figure
script checks by enumeration; statements about the distribution of effect sizes; conditional
statements over genotypes (the two screening assumptions); counts over pedigrees; depth beyond
about six generations symbolically (it falls back to numbers); inequalities. Of the 64
checkable results in the psgw inventory, roughly 20 are within its reach: the 13 the figure
script already asserts through pathMgr (R11, R16, R19, R20, R49-R54, R61-R63) and the
covariances by relation and generation (R33, R44, R45, R58-R60). The rest are
`not_applicable` there, each with its reason, so the report is complete and not silently
partial.

**What it needs.** Relation names shared with psgs's registry (a canonical small pedigree per
relation, extending `RELATIONSHIP_CLASSES`; the driver tests that every relation used in a
plan resolves in both tools); a builder from a path-model spec; the expression-tree reader;
the verdict record. The document's `figures/make_figures.py` keeps generating figures. Its
assert-style checks can move into claims over time, and only with the user's agreement, since
it is the user's script (section 11, U4).

## 8. The verification report

`python -m popstatgensim check report plan.json results/*.jsonl -o report/` reads the compiled
plan and result records from any tool and writes `index.html` (one self-contained file),
`report.md` (the summary, for logs and messages), `results.json` (everything merged) and
`reader.json` (the bundle of the web reader: reader design, section 8; schema in
`docs/schemas/psgs.reader_bundle.1.schema.json`). For
the psgw document the page and `results.json` are committed beside the translation (D-0037),
with a provenance block: the commits of popstatgensim and pathMgr, the digest of the compiled
plan, the profile and the seeds.

- **Document order.** Items appear in the order of the `.tex`, under its section headings.
  Nothing in the report is written by hand: every sentence comes from a record, plus the
  `note:` fields of the translation.
- **Top of the report.** What was checked (the `.tex` digest and commit, tool versions,
  profile, replicate counts); coverage (boxes and labeled results translated, to do, skipped,
  with reasons); counts by verdict and method; then, listed by name: every `discrepancy`, every
  unexpected violation, every `inconclusive` result with the replicates it would need, and the
  conventions in use with the decisions still open.
- **An assumption card**: id, title and statement quoted from the document; its kind; where it
  is in force ("from 1.1; revoked at 3.1"); what it justifies; then one row per scenario with
  the structural verdict and its reason, the derived statistic in its tolerance band with a
  small figure, and for a sensitivity check the sweep curve with the tripping point and margin.
- **A claim card**: the equation as typeset in the document; one verdict per method
  (simulation, symbolic, pedigree) side by side; left side, right side, deviation, standard
  error and tolerance; the figure; the assumptions it rests on as chips colored by their
  status in that scenario; the diagnosis in one sentence.
- **Math** is the document's LaTeX rendered in the browser, with psgw's simple macros
  (`\VAt`, `\rhogt`, ...) read from `macros.sty`. **Figures** are drawn from the `figure` data
  of each record as inline SVG. Layout is one static template; the richer front end (and the
  psgw HTML view) is deferred, and will read the same `results.json`.
- **No individual-level data.** Measurement records hold only statistics over cohorts, pairs
  or sites; `quantities.evaluate` reduces before anything leaves it. The report, the records
  and anything quoted from them into logs are aggregate by construction.

## 9. From the psgw inventory to a plan

How the inventory's content lands in this design, so that the translation tasks have a map.

**Scenarios the document needs.**

| scenario | what it is | serves |
|---|---|---|
| `rm` | random mating, unlinked genome, independent founders, `y = A + E` with every site causal and `alpha = -1`, four generations (so second cousins exist), monogamous | sections 1 and 2 (results R1-R5, R8-R18, R21, R29-R47) |
| `rm_multimate` | the same with several mating rounds | half and step relations, mating distances, `Max-MRCAs` |
| `am_from_rm` | two random-mating generations, then primary assortative mating on `y` | section 3 (R48-R62); as defined today, `t = 0` is the first assortatively mated generation. The document's `t = 0` is the founders (D-0057, V16), so its assortative scenario should start assortment at the first mating, with no burn-in, using `generation_origin` `{generation: 0}`; the burn-in form stays as a variant |
| `rm` and `am_from_rm` with the founder count on an axis | sweeps | `Large-Ne`, `Constant-freq`, `Unrelated-mates`, `Many-variants` (with site count and effect distribution on axes) |
| `rm_linked` | a linked map | a violation study for `Independent-assortment` |
| `rm` with a `traits` replicate level | many effect draws on fixed genomes | R35-R40, the effect-size assumptions |
| figure pedigrees | `fig:step-sib`, `fig:path-example`, `fig:ibd-cousins`, `fig:fractional-degree`, `fig:double-half-cousins` | the `pedigree` method (R6, R7, R22-R28) |
| path models | mates at `t = 0`, parent and offspring, one-generation allele motif | the `symbolic` method |

**The boxes.** Each of the 34 boxes becomes one entry, with the checks the inventory's Part 2
proposes: a structural predicate for the 27 that are structural first, a derived check for the
22 with a measurable side, a sweep for the 6 with a sensitivity side. The 13 unstated
assumptions (I1-I13) become `implicit` entries anchored by a quote; whether they also become
boxes in the document is the user's choice and changes nothing here.

**The results.** Each of the 64 becomes a claim with the methods the inventory assigns
(simulation 44, pedigree 11, self 7, symbolic 1, qualitative 1, plus the symbolic leg of
section 7). The 41 definition labels are listed under `definitions:` in `claims.yaml` so the
sync tool counts them as covered.

**The gaps.** What psgs cannot compute yet, and where it goes:

| inventory gap | becomes | task |
|---|---|---|
| G1 fixed-frequency standardization and GRM | variables `x_std`, `A` at the reference frequency; `records` kind `grm` with `freq: reference` | Q2 |
| G2 realized IBD probability, `N_e`, mean `f` | functions `N_e`, variable `f_site` | Q3 |
| G3 MRCA machinery | pair variable `n_mrca`, function `max_mrcas_violations` | Q4 |
| G4 the value `e`; G5 cross-value pair statistics | variable `e`; pair statistics take two different variables | Q1 |
| G6 several mating chains, `d_mu` | relation path enumeration, pair variable `d_mu` | Q4 |
| G7 allele-level accessors in psgw's coding | variables `T_m`, `T_p`, `x_perp_m`, `x_perp_p`, `Theta_uv` | Q3 |
| G8 possible transmission chains and coalescence paths | exact pedigree mode: `n_cpaths`, `cpath_length` | Q4 |
| G9 IBD with a later baseline generation | option `baseline=` on IBD variables | Q3 |
| G10 disequilibrium coefficients, `gamma` | variables `h_m`, `h_p`; reduced `D` forms; `gamma` | Q2 |
| G11 redrawing founders or effects on fixed history | the `traits` node with an effect-draw key; founder redraw as a population option `transmissions_from:` | Q5 |
| G12 genome-wide mean LD score | function `mean_ld_score` | Q2 |
| G13 structural predicates | section 4.2 | C3 |
| G14 ensembles over replicates | replicate levels (sections 2.3, 6.3) and the judge | C5, S2 |
| G15 simulation on designed pedigrees | a population option `pedigree:` giving matings explicitly (`Population.from_pedigree`, done). A designed pedigree is a handful of people, so a scenario built on one repeats it as many disjoint copies (`copies:`) and statistics are taken over the copies by the person's place in the design (`by=role`, `where=role == ...`) | Q5 |
| G16 psgs cites v1 labels | `theory/` docstrings re-pointed; v1-only results stay unclaimed until v2 contains them | C8 |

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
| V0 | psgs | Vocabulary renames: relation `spouses` to `mates` (and `parents_of_spouses`), value label `A_total` to `g`, new label `e`; relations moved to a registry with roles and symmetry | Haiku, reviewed by Sonnet | full test suite passes; no old name left outside `docs/architecture/alpha_inventory.md` |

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
| S2 | simmgr | S1 | Sheets: profiles, nested sets, product and zip axes, replicates per kind, expansion through `complete` and `plan`, the stored expansion | Sonnet | a sheet with two nested sets expands to the expected studies and shared nodes; an unknown path is an error |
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
| W2 | psgw | W1, C3, C5, Q2-Q5 | `assumptions.yaml`: 34 boxes and 13 implicit assumptions with their checks | Opus | `check compile` succeeds; the in-force timeline equals the inventory's; toy profile runs |
| W3 | psgw | W1, C2, C5, Q2-Q5 | `claims.yaml`: the 64 results and the 41 definitions | Opus | `check sync --strict` passes; toy profile runs for every active claim |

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

## 11. Decisions that are the user's

### 11.1 Ruled

| id | ruling | recorded as | where it lives in the design |
|---|---|---|---|
| U1 | The shared pieces (the spec-sheet back end, the derived-quantity API, the checking API) live in psgs, and the other projects meet it only through data formats; no new repository | D-0041, recorded by the coordinator as following from the user's integration request, which assigned these APIs to psgs; the user has been told and may overturn it | section 1 |
| U2 | In popstatgenwriteups agents work and commit on a dedicated branch (`verification`, from `restructure`) in their own worktree; the `.tex` is never edited | D-0036 | section 5.1 |
| U2 (reports) | The generated report (HTML page and `results.json`) is committed beside the translation with a provenance block, because fixed seeds make it reproducible | D-0037 | sections 5.1, 8 |
| U3, V14 | Default tolerances: exact claims 2% of the predicted value; quantities predicted to be zero 0.01 absolute; approximations 5%; decisions at 3 standard errors; any entry may override | D-0032 | sections 4.3, 5.6 (`zero` applies as it stands only to quantities without units; others name a scale) |
| U4 | The v1-era `simulation/` folder may be deleted once superseded | D-0039 | task W5 |
| U5 | Sizes and replicate counts of full runs and sweeps are the coordinator's call, starting from those of `docs/validation_report.md` | D-0040 | scenario profiles |
| V4 | `Random-mating` covers pairing only females with males; the report notes it | D-0035 | the predicate `mating.is_random` |
| V10, C1 | `Unrelated-mates` and `Max-MRCAs` apply to the whole document. `Random-mates-unrelated` only shows that random mating is (approximately) sufficient for `Unrelated-mates`; under assortative mating `Unrelated-mates` still holds and that approximation is not relevant | D-0033 | `well_behaved_scope: document`; a `justifies` chain (`Large-Ne` and `Random-mating` justify `Random-mates-unrelated`, which supports `Unrelated-mates`), with no conflict flagged; `Unrelated-mates` keeps its own derived check |
| V11, C2 | "Breaks" is a revocation at the sentence that says so, and only for the relations the text names. Boxes whose related text says "no assortative mating" are revoked with `Random-mating` until section 3 of the document is written out; those entries are provisional | D-0034 | `breaks: revokes`; `partial_ends` with `pairs`; `provisional`; sections 4.5, 5.5, 5.7 |
| (new) | `g` is the genetic value of the individual's own genotype (dominance and gene-by-gene interaction included); `e = y - g` (indirect genetic effects are in `e`). `Additive-phenotype` is broken only by gene-by-environment interaction or a link; `Additivity` excludes gene-by-gene interaction; `Linearity` excludes dominance | D-0038 | sections 1.3, 3.2, 4.2 |

### 11.2 Open, about the design

None: U1 is settled (section 11.1).

### 11.3 Open, about the document's meaning

These come from the psgw inventory (its IDs are kept). None blocks implementation: each is a
line in `document.yaml` or a field on an entry, and the report states which reading it used.

| id | question | default until ruled | what the other answer does |
|---|---|---|---|
| V1 | In a simulation, what is `p_k`? | psgs's reference frequency `p0`, in line with D-0009's pinned base standardization. Amended by D-0099 and D-0101 (2026-12-08): `p0` is the founder model's root (ancestral) frequency, drawn from `afs`, no longer the realized founder frequency; realized frequencies only for given genotypes (`FromArrays`) | binding it to the founder spectrum's expected frequency changes `p`, and every standardized quantity acquires sampling noise from the founders |
| V2, C3 | Does `Constant-freq` mean expected frequencies (true under drift) or realized ones? | realized, judged by a derived check and a sweep over population size | `expected`: the box becomes structural only (no selection, no migration) and drift is reported under `Large-Ne` instead |
| V3, C5 | Which `V_A` does each formula mean: realized `Var[g]`, the genic sum, or `M σ_β²`? | `V_A` and `V_A^{(t)}` are realized; `V_A^{(0)}` is genic (D-0018); `M σ_β²` only where the text writes it | each is a separate symbol entry, so a ruling re-binds one symbol |
| V5, I1 | What does an expectation average over? | individuals within one population for moments of individual values; sites for statements about effect sizes; replicate populations and effect draws for `E[V_A]` and its variance | sets the replicate level (population or `traits`) of the affected claims |
| V6 | Is `M` every site or the causal sites? | scenarios make every site causal, so the two coincide | scenarios with fewer causal sites need the ruling per symbol |
| V7 | When is `N_e` "large"? | above the tripping point of the approximations it justifies, at the tolerances of U3 (section 4.4) | a fixed threshold turns the sweep into a single derived check |
| V12 | What confirms "independent" in a simulation? | zero correlation, plus the correlations of each value with the other's square | first moments only, or a named list of moments per box |
| V13 | Is `ρ_y` the specified or the measured correlation, and is "all covariance between mates passes through `y`" part of `Primary-AM`? | measured (D-0009), per matching round (D-0014); the second is an implicit assumption (I5) with its own check | `nominal`: predictions use the spec's value and the gap from rank matching shows up as deviation |
| V15 | What would confirm the "hierarchy of information"? | nothing: it is listed as qualitative and unchecked | the inventory's reading (variance of `y_i y_j` explained rises along the hierarchy) becomes a claim |
| Q1, Q2 | Two steps use slightly more than the boxes state (`E[y_i \| I_ij] = 0`; joint, not pairwise, independence of environments from the genotype matrix) | reported as notes on the affected claims; the checks test what the derivation uses | if the boxes are strengthened in the document, the notes disappear at the next sync |
| I1-I13 | Should the unstated assumptions become boxes? | they are checked as `implicit` entries either way | boxed ones are anchored by id instead of by quote |
| C4, C6, C7 | `Outbred-founders` cited for uncorrelated founder allele states; two definitions of genetic degree; three typos | reported in the findings list; nothing is edited | none |

## 12. What this document does not settle

- The exact field lists of the spec classes and record types: they are fixed by tasks P1, C1
  and Q1 against the examples here, and frozen after the slice.
- Multi-trait conventions in the symbol table: the document has one trait so far.
- How estimator results enter the translation: left out on purpose (the user asked for ground
  truth only, for now); the registry already holds them as quantities.
- The front ends (simmgr's dashboard, the psgw HTML view): deferred by the user. Both will read
  formats defined here (`results.json`, registry schema 3).
