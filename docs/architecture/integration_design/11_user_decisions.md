## 11. Decisions that are the user's

### 11.1 Ruled

| id | ruling | recorded as | where it lives in the design |
|---|---|---|---|
| U1 | The shared pieces (the spec-sheet back end, the derived-quantity API, the checking API) live in psgs, and the other projects meet it only through data formats; no new repository | D-0041, recorded by the coordinator as following from the user's integration request, which assigned these APIs to psgs; the user has been told and may overturn it | section 1 |
| U2 | In popstatgenwriteups agents work and commit on a dedicated branch (`verification`, from `restructure`) in their own worktree; the `.tex` is never edited | D-0036 | section 5.1 |
| U2 (reports) | The generated report (HTML page and `results.json`) is committed beside the translation with a provenance block, because fixed seeds make it reproducible | D-0037 | sections 5.1, 8 |
| U3, V14 | Default tolerances: exact claims 2% of the predicted value; quantities predicted to be zero 0.01 absolute; approximations 5%; decisions at 3 standard errors; any entry may override | D-0032 | sections 4.3, 5.6 (`zero` applies as it stands only to quantities without units; others name a scale) |
| U4 | The v1-era `simulation/` folder may be deleted once superseded | D-0039 | task W5 |
| U5 | Sizes and replicate counts of full runs and sweeps are the coordinator's call, starting from those of `docs/validation_report.md` | D-0040 | scenario scales |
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
