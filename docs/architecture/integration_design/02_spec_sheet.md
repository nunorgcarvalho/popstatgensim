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
(scales, axes, replicates) are always applied to the base **as written** and the result is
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
scales:                      # named overrides, chosen at run time: toy sizes vs full sizes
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
