# popstatgensim as a simmgr tool

Code: `popstatgensim/integration/simmgr.py` (the tool), `integration/split.py` (which traits leave
the population node), `checks/executors.py` (`SimmgrExecutor`, `result_row`). Design: section 6 of
`docs/architecture/integration_design.md`. The tool is named in a simmgr sheet as
`popstatgensim.integration.simmgr:tool` and does not import simmgr.

## Node kinds

| kind | node spec | inputs | artifact |
|---|---|---|---|
| `population` | population spec, the traits that drive mating only | none | `population/` (`Population.save`) |
| `traits` | added traits (declared non-driving ones moved here, and the study's own `added_traits` after the last phase) | `population` | `values.npz` (value columns), `architecture.npz` (realized effects), `manifest.json` |
| `cohort` | one cohort's steps and `seed_key` (the name and `from` are not in the spec) | `population`, `source` (the cohort it refines) | `idx.npy`, global member indices in cohort order |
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
against the stored ones, and the stored values are put on a copy of the loaded population.

Because the population node's spec no longer holds the moved traits, `complete` derives the seed
from that spec: studies that differ only in non-driving traits (other architectures, or the same
traits with another effect draw) have one population node.

## Results

`measure` and `estimate` nodes write `records.jsonl`, which `simmgr export-results` joins with the
study. `SimmgrExecutor.sheet(requirements)` writes one set per study, named by the complete
spec's digest, so a row's `collection_path` is the digest; `SimmgrExecutor.read(results.jsonl)`
returns a `RunResult`. `result_row` writes any record in the same row format, and `check judge`
accepts rows or plain records.

## Known gaps against simmgr's protocol

* **Seed and replicate paths.** simmgr checks that every path a sheet sets exists in the tool's
  completion. psgs's completion resolves `population.seed` to an integer, so
  `population.seed.replicate` (the population's `replicate_path`) and a `project_seed_path` of
  `population.seed.project` are refused (`UnknownPathError`). A sheet that sets the integer seed
  directly works.
* **Replicates of `traits` and `cohort`.** A `replicate_path` is one path in the study; the
  effect-draw key and the sampling key live under a name (`added_traits[i].draw_key`,
  `cohorts.<name>.seed_key`). Both kinds declare none, so only a count of 1 is allowed.
* **Sidecar files.** A record that names a sidecar `.npz` is not copied into the node artifact
  (the quantity engine writes none yet).
