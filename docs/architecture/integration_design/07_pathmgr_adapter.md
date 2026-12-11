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
