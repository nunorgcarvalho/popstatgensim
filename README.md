# popstatgensim

A forward-time simulator for population and statistical genetics, built to answer questions where
family structure, mating, transmission and population structure bias what estimators report.

- **Genomes at scale.** The simulator stores founder haplotypes once and, for every meiosis, only
  its crossover positions. Genotypes, true IBD, local ancestry and untransmitted alleles are
  derived on demand. Cost per generation grows with the number of individuals and crossovers, not
  with the number of variants. A generation of 100,000 individuals with rich traits takes a few
  seconds on four threads.
- **Traits as structural equations.** A trait is a sum of named components with fixed parameters:
  direct additive and dominance effects, parental genetic effects, vertical transmission, causal
  effects of one trait on another, shared family or deme environment, smooth spatial fields,
  interactions and noise. Variance components are outcomes the simulator reports, not quantities
  it forces.
- **Complete family bookkeeping.** Every individual of every generation is in one pedigree, so
  relative pairs of any class (including the half and step relationships of non-monogamous
  mating) are enumerated exactly.
- **Mating and structure.** Assortative mating on any index of traits (also across traits),
  multiple partners and family sizes fitted to UK data, avoidance of relatives, demes with
  migration, islands and grids, admixed and structured founders, founders with linkage
  disequilibrium.
- **Truth next to estimates.** Estimators (GREML, Haseman-Elston, LD Score regression, PRS-CS,
  the even/odd-chromosome AM test) are thin wrappers around Falconer, fed in memory. They return
  one `EstimateResult` type that carries the simulator's true value of each parameter.
  `theory/` holds the closed-form predictions (assortative-mating equilibrium, covariance between
  relatives by path tracing) and `cohort.measure` sets simulations against them.
- **Derived quantities as requests.** `quantities` evaluates requests such as
  `corr(y[i], y[j]; pairs=mates)` or `corr(g[i], e[j]; pairs=nuclear_family+unrelated)` on a
  cohort and returns measurement records with standard errors (a family jackknife for pairs).
- **Checks of a theory against simulation.** `checks` turns a compiled plan (assumptions, claims,
  scenarios) into the studies it needs, runs them (`python -m popstatgensim check run plan.json
  --out DIR`) and judges the records: structural checks of the spec, derived checks with
  three-zone verdicts against a tolerance, sweeps that find where a tolerance trips, and a
  diagnosis of each claim against the assumptions it rests on.

This is the **beta** (version 0.2), a rewrite of the alpha that lived on `main`; the alpha's
notebooks are kept in `notebooks/archive/alpha/`.

## Installation

```bash
git clone <this repository> popstatgensim && cd popstatgensim
git checkout beta
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plot,test]"          # numpy, scipy, numba, PyYAML; matplotlib and pytest
pytest -q                              # about a minute; `-m "not slow"` skips the statistical tests
```

The verification engine (`popstatgensim.checks`: claims, assumptions, plans, judging, reports) is
an optional extra with its own tests. The simulator imports and tests without it:

```bash
pip install -e ".[checks]"             # SymPy, threadpoolctl
pytest -q -m "not checks"              # the simulator's tests only
pytest -q -m checks                    # the verification engine's tests only
```

Without the extra, the tests marked `checks` are skipped.

The estimators need **Falconer**, installed editable from a checkout that has the in-memory API.
That API lives on the branch `psg-integration` of our fork, not yet in upstream
`github.com/sashagusev/falconer`. Falconer compiles its C kernels on first use, so the machine
needs a C compiler (`module load gcc` on a cluster):

```bash
git clone https://github.com/sashagusev/falconer.git && cd falconer
git checkout psg-integration           # from our fork or local checkout
pip install -e .
pip install -e "<popstatgensim>[estimators]"   # pandas, h5py
```

Falconer is required for the GRM, the RDR matrices, the DGRM, GWAS and LD Scores
(there is no numpy fallback: the numpy versions are test references only), and for the
estimators; without it these raise `OptionalDependencyError` with this instruction. Everything
else (simulation, pedigrees, cohorts, PCA and GRM partitions with their native backends) works
without it.

Threads: the Numba kernels and every Falconer-backed call (`n_threads=None`, the default) use
`numba.get_num_threads()`, which is `NUMBA_NUM_THREADS` when set and otherwise the CPUs the
process may run on (on Slurm, the job's allocation); pass `n_threads=` to override one call.
Fits are bitwise reproducible at `n_threads=1`; a rerun at the same count above one agrees to
about 1e-13, and runs at different counts to about 1e-7 on variance components (see
`popstatgensim.core.threads`).
Cap threads on shared machines with `NUMBA_NUM_THREADS` (which caps both), `OMP_NUM_THREADS`
and `OPENBLAS_NUM_THREADS`.

## Example

```python
import popstatgensim as psg

# A trait: direct additive effects, a parental genetic effect correlated with them, noise.
arch = psg.Architecture()
arch.trait("y", psg.Additive(var=0.4, n_causal=2000), psg.ParentalGenetic(var=0.1),
           psg.Noise(var=0.5))
arch.correlate("y.additive", "y.parental_genetic", r=0.5)

# Founders on a human-like map; mates assort on y; UK partner and family-size presets.
pop = psg.Population(
    genome=psg.GenomeMap.human_like(n_sites=20_000),
    founders=psg.founders.Independent(n=3000),
    traits=arch,
    mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3),
                      partners=psg.Partners.preset("uk_1970"),
                      offspring=psg.Offspring.preset("uk_1970")),
    seed=1,
)
pop.run(4)

cohort = pop.cohort()                              # the latest generation
truth = cohort.truth("y")
print(truth.h2["y"], truth.share)                  # what the simulator knows
print(cohort.mate_correlations("y"))               # realized rho_y and rho_g, per matching round
families = pop.cohort(generations=[-3, -2, -1])
print(families.relative_covariance("y"))           # relatives vs path-tracing theory

# SNP GREML absorbs the parental effect (correlated with A, shared by siblings): the gap to the
# truth is the bias. The relatedness-disequilibrium design separates the components.
snp = psg.estimators.greml(cohort.sample(1500), "y")
rdr = psg.estimators.greml(cohort, "y", components=("rdr",))
for name, est, se, true, z in snp.compare() + rdr.compare():
    print(f"{name:10s} {est:6.3f} ({se:.3f})  truth {true:6.3f}")
print(rdr.get("var", "op"))                       # Estimate(name='var[op]', estimate=..., se=..., ...)
print(rdr.get("v_nondirect"))                     # the fit is falconer.rdr.fit: direct and non-direct totals

# The same RDR fit on imputed parents, as a real-data analysis runs it (probands the imputation
# knows too little about are left out, and counted in the result). "falconer:best" uses
# PC-specific allele frequencies by default; "falconer:best:mean=pop" is the pooled opt-out:
imputed = cohort.impute_parental("falconer:best")
rdr_imp = psg.estimators.greml(cohort, "y", components="rdr", imputed=imputed)
print(rdr_imp.messages[0], rdr_imp.diagnostics["rdr"]["n_excluded"])
# with PCs: the parents' PCs as fixed effects and the probands' own next to them (pc_set="both",
# the default; or "parental", "proband"); the direct signal along them is pc_direct
rdr_pc = psg.estimators.greml(cohort, "y", components="rdr", pcs=10)
print(rdr_pc.get("pc_direct"), rdr_pc.get("v_direct"))
```

Estimates are named as Falconer names them, `param[label](traits)`: `var[snp]`, `h2[snp]`,
`var_e`, `h2`, the RDR components `var[o]`, `var[p]`, `var[op]`, `rg[snp](t1,t2)` with several
traits, `h2[<annotation>]` in partitioned LDSC, `phi[chr1]` in PRS-CS by chromosome. Look them up
by their parts with `result.get(param, label, traits)`; any string is a legal label.

## Where things are

| subpackage | what it holds |
|---|---|
| `core/` | named random streams (`Streams`), frozen JSON-round-trip specs, errors |
| `genome/` | genetic map (`GenomeMap`), founder haplotypes, transmission records, mosaics, the genome stores, exact IBD |
| `founders/` | founder generators: `Independent`, `Structured` (Balding-Nichols trees, islands, grids, admixture), `Copying` (LD), `FromArrays` |
| `population/` | the individuals and unions tables, `Pedigree`, relative classes, `Structure` (demes, migration) |
| `mating/` | `Mating`, `Assortment`, `Partners`, `Offspring`, the UK presets |
| `traits/` | `Architecture`, the trait components, effect sizes, the evaluation engine, `Truth`, simulated PGS weights |
| `simulation/` | the `Population` orchestrator |
| `cohort/` | `Cohort`, the streaming genotype view, GRMs, GWAS, LD Scores and blocks, PCA, parental imputation, and `measure` (realized quantities against theory) |
| `estimators/` | `EstimateResult` and the Falconer wrappers (`greml`, `he`, `rdr`, `ldsc_h2`, `ldsc_rg`, `prscs`), native `eo_am`, the registry |
| `theory/` | closed forms: `am` (AM equilibrium and trajectory), `relatives` (path-product covariances) |

## Documentation

- `docs/architecture/beta_design.md` is the design document. Its "As implemented" paragraphs are
  the reference for the API.
- `docs/architecture/beta_contributing.md` covers conventions for working on the package.
- `notebooks/` holds eight tutorials, executed with their outputs saved. The times are for
  `jupyter nbconvert --execute` on one core (`OMP_NUM_THREADS=1`) of a cluster node, kernel start
  included; read them in order or jump to the one you need.

  | notebook | what it shows | run time |
  |---|---|---|
  | `01_quickstart` | a trait, a population, a cohort and its truth, one estimate, one quantity | about 15 s |
  | `02_architectures_and_bias` | four architectures (interacting traits, assortative mating, vertical transmission, structure with deme-level environment) and what each does to heritability estimates | about 25 s |
  | `03_relatives_and_ibd` | relative pairs of every class from the pedigree, true IBD, and the path-tracing theory | about 1.5 min |
  | `04_quantities` | the derived-quantity API: requests, `on`/`by`/`where`, roles, relations, site sums, the measurement record | about 15 s |
  | `05_study_specs_and_redraws` | study specs as data, seeds, retention, redraws of effects and founders, designed pedigrees, exports | about 15 s |
  | `06_estimators` | GREML, Haseman-Elston, LDSC and PRS-CS against the simulator's truth, as functions and as heavy quantities | about 20 s |
  | `07_checks_and_verification` | a theory document's claims checked by simulation: plan, run, judge, report | about 15 s |
  | `08_simmgr` | psgs as a simmgr tool: the node graph, shared nodes, the same answers through simmgr (needs simmgr v2, `SIMMGR_SRC`) | about 15 s |

  Notebooks 01 to 03 are about the simulator, 04 and 05 about the request and study layers, 06
  to 08 about estimators, checks and simmgr. The alpha's notebooks are in `notebooks/archive/alpha/`.
- `docs/validation_report.md` records what the simulator was checked against at realistic sizes,
  and what was found. `validation/` holds the scripts, which you can rerun with
  `bash validation/run_slurm.sh` or one at a time with
  `PYTHONPATH=src python validation/<name>.py --size toy|full`.

Persistence (`pop.save(path)` and `Population.load(path)`, which write explicit arrays and a JSON
manifest, never pickles) and PLINK/GCTA export are specified in section 9 of the design
document. They are being finished on a separate branch. Until then, `pop.spec()` and
`Population.from_spec()` reproduce a simulation exactly from its JSON configuration.

Three kinds of redraw hold the rest of a simulation fixed: `pop.add_trait(..., draw_key=k)` redraws a
trait's effects on the same genomes, `pop.redraw_founders(k)` (or `redraw_founders(draw=r)`, the index a study's
`draws.founders` uses) draws new founder alleles under the
same pedigree and transmissions, and `Population.from_pedigree(spec, ...)` builds a population on a
designed `psgs.pedigree/1` pedigree (inbred parents, double cousins). All three are fields of the
population spec (`draw_key`, `founder_draw`, `pedigree`).

A whole study (population, schedule of mating phases, cohorts, measurements) can be written as a
spec sheet with only the fields you care about; `python -m popstatgensim complete sheet.json`
writes the complete spec (every default written, every seed resolved) and
`python -m popstatgensim run sheet.json --out DIR` runs it. See `popstatgensim.study`.

## License

GPL-3.0; see `LICENSE`.
