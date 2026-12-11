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
