# popstatgensim as a simmgr tool

Code: `popstatgensim/integration/simmgr.py` (the tool), `integration/split.py` (which traits leave
the population node), `checks/executors.py` (`SimmgrExecutor`, `result_row`). Design: section 6 of
`docs/architecture/integration_design.md`. The tool is named in a simmgr sheet as
`popstatgensim.integration.simmgr:tool` and does not import simmgr.

## Node kinds

| kind | node spec | inputs | artifact |
|---|---|---|---|
| `population` | population spec, the traits that drive mating only; with `draws.founders` r > 0 also `founder_draw` | none, or `base` (the same population at draw 0) for a founder draw | `population/` (`Population.save`) |
| `traits` | added traits (declared non-driving ones moved here, and the study's own `added_traits` after the last phase), and `draw` when random | `population` | `values.npz` (value columns), `architecture.npz` (realized effects), `manifest.json` |
| `cohort` | one cohort's steps and `seed_key`, and `draw` when sampled (the name and `from` are not in the spec) | `population`, `source` (the cohort it refines) | `idx.npy`, global member indices in cohort order |
| `records` | `{kind, args}` of one record | `population`, `cohort`, `traits` if a trait value may be read | `record.npz` (or `r0.npz`, ... for `rdr` and partitions) and `manifest.json` |
| `measure` | the light requests on one target (a cohort, or the census for `on: {generation}`) | `population`, `cohort` if any, `traits` | `records.jsonl`: measurement records and `psgs.measurement_error/1` lines |
| `estimate` | one estimator request and the records it names | `population`, `cohort`, `traits`, `record:<name>` | `records.jsonl` as for `measure` |
| `export` | `{traits, options}` of an `exports` entry of the study | `population`, `cohort`, `traits` | `bundle/` (`io.export_bundle`, `bundle.json`) |

Every node below `population` lists the population as a direct input, because a node is handed
only its direct parents. Heavy kinds (`population`, `records`, `estimate`) run one node per job.
A request that cannot be served inside a `measure` or `estimate` node becomes an error line in
that node's `records.jsonl`; the node still succeeds. A study spec has no `exports` section: the
tool accepts one as an extension (stripped before `study.complete`, written back after), so a
study without it keeps its complete spec and digest.

## The trait split

`split_traits(population)` moves a declared trait to the `traits` node unless it drives mating
(named in an assortment index or a fertility source of any phase), is read by a staying trait,
has effects correlated with another trait's, reads a trait that would be added after it, or the
population drops genotypes (a trait added afterwards would have no values for dropped
generations). `Population.add_trait` with the unkeyed draw gives the values a trait declared at
construction has, so the result is the same; this is tested value for value. Downstream nodes get
the traits by `graft`: the effects are drawn again from the traits' own streams (cheap), checked
against the stored ones, and the stored effects and values are put on a copy of the loaded
population. "Checked" means equal up to rounding (`EFFECT_RTOL`, relative to the largest effect): the scale of
the effects is a dot product that BLAS sums in a CPU-dependent order, so the same draw made on two
kinds of node differs in the last bits, while effects drawn on other founders differ at order one.

Because the population node's spec no longer holds the moved traits, `complete` derives the seed
from that spec: studies that differ only in non-driving traits (other architectures, or the same
traits with another effect draw, `draws.traits`) have one population node.

## Results

`measure` and `estimate` nodes write `records.jsonl`, which `simmgr export-results` joins with the
study. `SimmgrExecutor.sheet(requirements)` writes one set per study, named by the complete
spec's digest, so a row's `collection_path` is the digest; `SimmgrExecutor.read(results.jsonl)`
returns a `RunResult`. `result_row` writes any record in the same row format, and `check judge`
accepts rows or plain records.

## Seed, replicates and draws

Completion keeps shapes, so every path a sheet sets exists in the completion (simmgr refuses a path
that does not). Three places carry a replicate index, one path per node kind (the `replicate_path`
of its `KindInfo`):

| kind | `replicate_path` | what the index does |
|---|---|---|
| `population` | `population.seed.replicate` | another seed, hence another population |
| `traits` | `draws.traits` | the r-th effect draw of every trait of the node, on the same genomes |
| `cohort` | `draws.cohort` | the r-th sample of every sampled cohort, from the same population |

A founder draw (`draws.founders` r > 0) is part of the population node's spec (`founder_draw`, the
founders' stream key), so two draws are two nodes. When the population keeps every transmission
the node has the draw-0 population as its `base` input and redraws the founder alleles on its
stored transmissions (`Population.redraw_founders`, no new simulation); otherwise it simulates
again. A trait that drives mating makes the draw an error, as in `run_study`.

The sheet's `project_seed_path` is `population.seed.project`.

**The seed.** The completed `population.seed` is `{project, replicate, value}`. `value` is what
the streams use (`Population.from_spec` reads it) and is recomputed from `project` and `replicate`
(`H(project, replicate, digest of the population node's spec without its seed)`) whenever
`project` is not null, so a stale value does not survive completing again. A sheet's plain integer
`seed: n` is stored as `{project: null, replicate: null, value: n}`; setting a replicate on such a
seed is an error from `complete`. (simmgr's `set_path` replaces a non-mapping on the way by an
empty mapping, so a sheet whose base has an integer seed and which sets the replicate silently
loses the integer and gets project 0; give the base no seed or a `{project, replicate}` one.)
Example, completed: `{project: 7, replicate: 1, value: 4271...}` (a 53-bit integer).

**Draws.** `draws: {traits: 0, cohort: 0}` is a top-level field of the study. A node's spec holds
`draw: r` only when the node has something random to draw: a `traits` node with a trait that has
effects to draw (a genetic component without explicit `effects`, a `field` component, or
correlations), a `cohort` node with a sampling step (`ascertain` or `n`). A census cohort, a
cohort that only filters and a trait with explicit effects carry no `draw` and stay shared across
replicates; the population node never has one, so replicates of `traits` and `cohort` share the
population node and, for `traits`, the census cohorts. The index is combined with each entry's own
`draw_key` or `seed_key` by `study.combine_draw`: index 0 leaves the key as written (the unkeyed draw,
which equals declaring the trait at construction), a positive index maps the pair `(key, draw)`
injectively to an integer of at least `2**32`. Traits that stay in the population node (they
drive mating, or the population drops genotypes) and `added_traits` earlier than the last phase
are part of the population and do not follow `draws.traits`. `run_study` applies the same rules
(with `draws.traits > 0` it splits the traits as the tool does), so a local run and the nodes agree.

`SimmgrExecutor.sheet` carries a study's `draws` in each set's override together with the other
sections.

## Known gaps against simmgr's protocol

* **Sidecar files.** A record that names a sidecar `.npz` is not copied into the node artifact
  (the quantity engine writes none yet).
