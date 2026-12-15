# Fitting the yearly mating model's inputs

`popstatgensim.profiles.mating_fit` finds the inputs of `mating.YearlyMating` that reproduce a
set of family-structure statistics (`docs/architecture/family_outcomes.md`), on the pedigree-only
path (`Population(skip="pedigree_only")`, `docs/architecture/skipping_modules.md`), and saves the
result as a record that rebuilds the model. It follows the prototype's fit (thesisMgr
`notes/teaching/sims/explore/mating_model/fit.py`): nonlinear least squares on simulated
statistics with fixed seeds.

```python
from popstatgensim.profiles import mating_fit as MF

targets = MF.target_set("sweden_parents_1985").with_trends()       # stability terms added
problem = MF.MatingFitProblem(
    parametrization=MF.Parametrization.default(),
    inputs=MF.default_inputs(),                                      # 12 inputs at constant size
    populations=[MF.FitPopulation("SE", MF.PopulationSetup(n=20_000, generations=8), targets)],
    settings=MF.FitSettings(seeds=(11,), workers=13, max_nfev=40))
rec = MF.fit_mating(problem, checkpoint="se.json")                  # a MatingFitRecord
rec.table()                     # targets: fitted, out-of-seed, standardized residuals
rec.model()                     # the fitted YearlyMating
pop = rec.population(n=50_000, generations=10, seed=3)              # a run with it
MF.fit_mating(problem, start=MF.MatingFitRecord.read("se.json"))   # resume
```

`validation/mating_fit.py` runs the checks below from the command line (recovery, prototype
reproduction, stability, timing, sibling spacing, a smoke test of the UK setup).

## The parts

**Parametrization** (`shapes.Parametrization`). Every `YearlyMating` field is a literal or a
**shape**: a registered function of a few named coefficients that gives a table (mating
propensity by age, separation by pair age, ...). Every number has an input name:
`propensity_sd`, `propensity_first.peak`, `founder_birth_year.sd`. A coefficient written
`"@field"` takes another field's value: the age kernel's male offset is `"@male_age_shift"`, so
one input moves both. The default (`DEFAULT_PARAMETERS`) is the prototype's curves (demog.py),
with age matching by a Gaussian kernel of 2.5 years as in `validation/yearly_mating_scale.py`;
unnamed fields keep `YearlyMating`'s defaults (soft size regulation, stationary birth years,
founders' birth years with SD 6). Shapes: `rate_lognormal`, `rate_plateau`, `hump`,
`early_boost`, `parity`, `logistic_decline`, `age_kernel`, `mean_sd`; `shape` registers more.

**Inputs** (`inputs.Input`): a name, a transform (`log`, `logit`, `identity`) on which the
optimizer works, bounds and a start in the input's own units, and a finite-difference step on
the transformed scale (default `0.1 max(1, |x|)`, scipy's relative step, which the prototype
used). Everything not listed is fixed; any number, the founders' birth-year spread included, can
be fixed or fitted. `default_inputs()` is the prototype's 13 inputs:

| input | prototype | bounds |
|---|---|---|
| `propensity_first.peak`, `.mode` | `m_peak`, `m_mode` | 0.02-0.6, 19-36 |
| `propensity_again.level` | `m_again` | 0.01-0.6 |
| `propensity_sd` | `eta_sd` | 0.05-2 |
| `separation.peak`, `.long_run` | `sep_peak`, `sep_inf` | 0.002-0.4, 0.0005-0.1 |
| `fertility_by_pair_age.boost` | `fd_boost` | 0.05-5 |
| `fertility_by_parity.h1`, `.h2`, `.h3` | `h1`, `h2`, `h3` | 0.2-4, 0.05-2, 0.05-2 |
| `fertility_level` | `nu` | 0.05-0.95 |
| `male_age_shift` | `male_shift` | 0.5-6 |
| `fecundity_sd` | `phi_sd` | 0.05-1.5 |

Under soft (or exact) size regulation the fertility level is solved every generation, so it
has no effect and `default_inputs("target")` leaves it out (12 inputs); `default_inputs("free")`
keeps it.

**Targets** (`targets.FitTargetSet`, schema `psgs.mating_targets/1`, YAML or JSON). An entry is
a registered quantity with its options, the component used, the value, a tolerance (the
residual's scale), the generations or a named cohort it is read on, `kind` (`value`, or `trend`
for a stability term), `use` (`fit`, or `check`: reported, not fitted) and its source. Any subset
of entries is a target set (`subset`). The default generations of an entry are the last
`window` (3) generations in which its statistic is complete (`valid_generations`): statistics of
parents up to generation G - 1, of offspring from generation 1, kin counts as many generations
from each end as their deepest class needs. The package ships the prototype's target sets
(`target_set("sweden_parents_1985")`, `netherlands_parents_1985`, `sweden_grandparents`,
`netherlands_grandparents`, in `profiles/data/mating_targets/`), with the prototype's sources and
loss scales; the parents' sets also hold the register kin counts of the 1985 cohort as `check`
entries.

**Population setup** (`evaluate.PopulationSetup`): size per generation, generations, an optional
table of per-generation target sizes (`SizeTrajectory`; taken as given, never fitted), generic
founders (`Independent(n)`, no structure) or a population profile whose spec is used with the
model swapped in (`profile="uk_1900_1970"`, `spec_changes`), and named cohorts recruited after
the run by an ascertainment profile (`cohorts={"biobank": {"ascertainment": "ukb_like"}}`), for
targets measured within a cohort.

**Problem** (`problem.MatingFitProblem`): the parametrization, the inputs, one or more
`FitPopulation` (setup, targets, deviations, population-specific fixed values), the mode and the
settings (`FitSettings`: seeds, window, `max_nfev`, tolerances, step scale, workers, penalty, the
out-of-seed evaluation).

* **Baseline** (`mode="baseline"`): one rule set at constant size; `trend` entries are stability
  terms, the least-squares slope of a statistic over the trend generations (default the valid
  generations in the second half of the run) over a per-generation tolerance.
  `FitTargetSet.with_trends(ids, tolerance=...)` adds them (default tolerance a fifth of the
  entry's own).
* **Deviations** (`mode="deviation"`, `Deviation`): on top of a fitted baseline, an input
  follows a `linear` or `quadratic` rule in the adults' generation (one or two coefficients on
  the transformed scale), or has `offsets` in named generations; both become
  `YearlyMating.overrides`. Stability terms are dropped in this mode.
* **Joint fits**: with several populations each fitted input is a shared value plus a population
  offset (`offsets`: which inputs; default all), with residuals `sqrt(penalty) * offset` (a
  ridge on the transformed scale). One population has no offsets and no penalty.

## The method

`fit_mating` minimizes the sum of squared standardized residuals with
`scipy.optimize.least_squares` (`trf`, bounds on the transformed inputs, `x_scale=1`). Every
evaluation runs each population at the same seeds (common random numbers), so the objective is a
deterministic function of the inputs; statistics are averaged over `seeds` when there are
several. The Jacobian is forward differences computed by the harness (a step that would cross a
bound goes the other way), so its columns, seeds and populations run in parallel over `workers`
forked processes; a column of a population's offset or deviation re-runs only that population.
Evaluations are cached by parameter vector.

The best point evaluated (Jacobian columns included) is kept. There the record gets:

* the **sensitivity table** (`sensitivity`): per parameter, the Jacobian column's norm
  (residual units per unit of the transformed input), the approximate standard error of the
  transformed input from `(J'J)^-1` (residuals in tolerance units), the interval in the input's
  units, the three targets it moves most, and `identified`: false when the standard error on
  the transformed scale is above 1 or the column norm is below 1% of the largest;
* the **out-of-seed evaluation**: the model re-run at fresh seeds (`final_seeds`) and a larger
  size (`final_n`, default twice the fit's), with every target's mean, SD across seeds, the
  quantities' own (jackknife) standard error, standardized residual and value by generation, and
  every component of every quantity read at every generation (`final.tables`), so nothing
  measured is discarded.

Common random numbers help less than one would hope: a small change of an input changes who
mates in some year, and the matching then reshuffles the rest of the generation, so two nearby
inputs at one seed differ by about as much as two seeds do (a measurement at 5,000 per
generation: the SD of the difference of a statistic between inputs 0.1 apart was 0.5 to 1 times
that between seeds). Giving each year its own random stream did not change this. Hence the
relative finite-difference step (0.1 of the transformed value, at least 0.1), a size of about
20,000 per generation, the loose stopping tolerances, and averaging over seeds when the
targets are tight.

## The record

`MatingFitRecord` (schema `psgs.mating_fit/1`, JSON, aggregates only): the whole problem, the
parameter vector at the best point (transformed and in the inputs' units, with starts), every
number of each population's parametrization (fitted and fixed) and its deviations, the targets
with fitted and out-of-seed values, the final evaluation, the sensitivity table, the cost
history, and per run of `fit_mating` the node (host, CPU model, Slurm job, cores, BLAS kernels),
workers, simulations, wall time and seconds per simulation, and the psgs commit. `model()`
rebuilds the fitted `YearlyMating` of a population (deviations as overrides),
`population()` runs one, `population_spec()` gives its population spec, and `fit_mating(problem,
start=record)` resumes from it (`checkpoint=` writes it after every Jacobian).

**Node types.** The same seed gave different pedigrees on different node types (task
task-20261215-032459). The cause is OpenBLAS (scipy-openblas, built for every architecture),
which picks SkylakeX kernels on the Xeon Platinum nodes and Haswell kernels on the E5 nodes: the
last bits of BLAS results differ, the forward `BirthYearModel` (whose solve uses BLAS) gives
slightly different continuous birth years, and at large sizes age matching then forms other
pairs. With `OPENBLAS_CORETYPE=Haswell` set before numpy is imported, a `uk_1900_1970` pedigree
(20,000 per generation, seed 1) is identical on both node types; the yearly model's own runs
(integer birth years) were identical even without it. The harness's evaluations run with it:
the validation driver sets it before numpy is imported (so its Slurm jobs do), `fit_mating`
says so when the kernels in use are others, and the record stores each run's node type and
BLAS kernels. It is the harness's own setting, not a psgs-wide default: genotype-heavy work keeps
the faster kernels. All evaluations of one call of `fit_mating` run on one node
(the workers are forked from it), and a resumed fit carries over only its start point, so no
residual or Jacobian mixes node types.

## Checks

RESULTS
