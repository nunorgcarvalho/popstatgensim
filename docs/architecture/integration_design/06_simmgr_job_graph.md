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
scales: {toy: {...}, full: {...}}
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

- Expansion is generic: apply the scale, walk the sets (a nested set inherits and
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
