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
`early_boost`, `parity`, `parity_drop`, `parity_rise_fall`, `logistic_decline`, `age_kernel`,
`mean_sd`; `shape` registers more. The factor by earlier offspring (`fertility_by_parity`) takes
the free table `parity` (`h1`, `h2`, `h3`, then `h3` times `decay` per further offspring) or one of
two two-parameter curves over the number of earlier offspring $k$ (2026-12-18, coefficient names
proposed): `parity_drop`, $h_k = c + (1 - c) / (1 + e^{s (k - 1.5)})$ with `floor` $c$ and
`sharpness` $s$, divided by $h_0$ so the table starts at 1 (the model's convention; at constant
size or under the soft size regulation the solved fertility level absorbs the constant); and
`parity_rise_fall`, $h_k = (k + 1)^{\alpha} e^{-\beta k}$ with `rise` $\alpha$ and `fall` $\beta$
($h_0 = 1$). A profile's parametrization states which one it uses.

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
  units, the three value targets it moves most, and `identified`: false when the standard error
  on the transformed scale is above 1 or the column norm is below 1% of the largest. Because the
  residuals are in tolerance units, this standard error says how far an input can move while
  the statistics stay within their tolerances, not how precisely simulation noise pins it; for
  the latter, `validation/mating_fit.py uncertainty` weights the Jacobian by each statistic's
  noise across seeds;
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

**Node types.** The same seed gave different pedigrees on different node types (seen in the
yearly model's scale runs). The cause is OpenBLAS (scipy-openblas, built for every architecture),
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

All at 20,000 per generation and 8 generations, generic founders, constant size, one fit seed,
13 workers, `OPENBLAS_CORETYPE=Haswell`, Xeon Platinum 8468 nodes (December 2026; outputs of
`validation/mating_fit.py`).

**Timing.** One evaluation takes 25 s of simulation (3.1 to 3.6 s per generation of mating;
the first run of a process adds about 4 s of numba compilation) and 1.9 s of measurement (kin
counts 1.3 s, remating 0.35 s, the rest under 0.1 s each), with a peak of 0.7 GB. That is about
130 evaluations per hour per core, about 1,700 per hour with 13 workers; a 12-input Jacobian
takes about 25 s of wall time and a baseline fit 7 to 10 minutes. Matching dominates, so kin
counts were left as they are.

**Recovery.** A truth (every input moved from its default) gives 20 statistics (the mean of two
seeds); the fit starts at the default inputs. It took the cost from 178 to 0.29 in 118
simulations (9 minutes). Because the residuals are in loose tolerance units, every input is
inside its tolerance-scale interval; the stricter test uses each statistic's noise across 8 seeds
(`uncertainty`, "fit 1" below) and a refit started from fit 1 with tolerances equal to that noise
("fit 2": cost 33.7 to 13.9 in 41 simulations, about what 20 noise-scale residuals give at the
truth). z is (fit - truth) / SE on the transformed scale.

| input | truth | start | fit 1 | 95% interval (noise) | z | fit 2 | 95% interval | z |
|---|---|---|---|---|---|---|---|---|
| `propensity_first.peak` | 0.2 | 0.14 | 0.215 | 0.202-0.229 | +2.25 | 0.220 | 0.197-0.243 | +1.72 |
| `propensity_first.mode` | 26 | 24 | 25.86 | 25.46-26.27 | -0.66 | 25.94 | 25.23-26.66 | -0.18 |
| `propensity_again.level` | 0.08 | 0.1 | 0.0800 | 0.0737-0.0868 | -0.01 | 0.0777 | 0.0704-0.0857 | -0.59 |
| `propensity_sd` | 0.45 | 0.6 | 0.483 | 0.422-0.554 | +1.03 | 0.508 | 0.426-0.605 | +1.36 |
| `separation.peak` | 0.05 | 0.035 | 0.0497 | 0.0460-0.0537 | -0.15 | 0.0496 | 0.0460-0.0535 | -0.19 |
| `separation.long_run` | 0.008 | 0.012 | 0.0089 | 0.0075-0.0106 | +1.25 | 0.0085 | 0.0069-0.0105 | +0.56 |
| `fertility_by_pair_age.boost` | 1.2 | 0.8 | 1.005 | 0.898-1.124 | -3.10 | 0.974 | 0.836-1.136 | -2.66 |
| `fertility_by_parity.h1` | 1.0 | 1.2 | 1.113 | 0.995-1.245 | +1.87 | 1.151 | 0.977-1.357 | +1.68 |
| `fertility_by_parity.h2` | 0.3 | 0.35 | 0.323 | 0.288-0.362 | +1.28 | 0.334 | 0.297-0.377 | +1.77 |
| `fertility_by_parity.h3` | 0.2 | 0.25 | 0.214 | 0.188-0.244 | +1.04 | 0.217 | 0.168-0.281 | +0.63 |
| `male_age_shift` | 3.0 | 2.5 | 3.018 | 2.919-3.121 | +0.36 | 3.010 | 2.920-3.102 | +0.22 |
| `fecundity_sd` | 0.3 | 0.4 | 0.297 | 0.248-0.356 | -0.10 | 0.293 | 0.258-0.334 | -0.34 |

Eleven of 12 inputs are recovered within their noise-scale interval in fit 2. The pair-age boost
of fertility is not (z -2.7; -3.1 in fit 1), although the statistics identify it: its estimate
is correlated with `fecundity_sd` (-0.70) and `propensity_first.peak` (-0.69), and the parity
hazards with each other (`h1`-`h2` 0.90), so these statistics pin combinations better than single
inputs. `separation.long_run` is the one input flagged as not identified on the tolerance scale;
on the noise scale it is recovered (z +0.6). At fresh seeds (3 seeds at 40,000), 17 of 20
statistics of fit 1 are within 2 noise SDs of the truth; the separation shares are not
(`separated_by_15` +5.1, `separated_by_6` +3.1; within tolerance, 0.006 off). Fit 2 brings those
to -0.8 and -2.8, with `multi_mate_mothers` at -2.6 (z in units of the fit's residual noise,
which does not include the fit's own estimation noise).

**Prototype reproduction** (`prototype`; the prototype's target sets and loss scales, 12 inputs
under soft size regulation plus stability terms; the prototype fitted 13 inputs at free size,
10,000 per generation). Values at fresh seeds; the loss is the prototype's (sum of squared
tolerance-unit residuals of the value targets) at fresh seeds.

| statistic | Sweden target | here | prototype | Netherlands target | here | prototype |
|---|---|---|---|---|---|---|
| childless share | 0.141 | 0.159 | 0.144 | 0.171 | 0.170 | 0.200 |
| one offspring | 0.139 | 0.120 | 0.122 | 0.152 | 0.092 | 0.113 |
| two | 0.410 | 0.405 | 0.409 | 0.429 | 0.434 | 0.423 |
| three | 0.226 | 0.217 | 0.218 | 0.185 | 0.206 | 0.179 |
| four or more | 0.086 | 0.099 | 0.106 | 0.063 | 0.099 | 0.086 |
| age at first birth | 26.0 | 26.16 | 26.07 | 26.5 | 26.44 | 27.11 |
| mothers with several mates | 0.126 | 0.113 | 0.111 | no target | not measured | 0.040 |
| separated by offspring age 15 | 0.30 | 0.315 | 0.321 | 0.15 | 0.168 | 0.164 |
| remated within 5 years | 0.45 | 0.475 | 0.464 | 0.30 | 0.318 | 0.336 |
| mate age gap | 2.0 | 1.87 | 1.54 | 2.5 | 2.17 | 1.94 |
| first birth interval | 3.3 | 3.58 | 3.57 | 3.0 | 3.41 | 3.87 |
| loss | | 6 | 7.6 | | 17.6 | 23.4 |

Sweden: every value target within one tolerance, trends flat (all |z| < 0.3), 70 simulations, 7
minutes. Netherlands: 120 simulations, 9 minutes; the one-offspring share stays low and four or
more high, as in the prototype: the target's mean parity is about 1.84, while constant size holds
it near 2.0. Kin counts (checks, not fitted): Sweden full siblings 1.55 (register 1.5), cousins
7.7 (8.1), aunts and uncles 3.9 (3.7), half siblings 0.19 and 0.20 per person (0.4 and 0.3);
Netherlands cousins 7.2 and aunts and uncles 3.6 against 11.2 and 5.1, which constant size does
not reach. The fitted inputs are not the prototype's (for example the pair-age boost 1.50 in
Sweden against 1.13), as expected with the fertility level solved, another size and the yearly
model's own matching. The joint fit of both sets (`joint`, 36 parameters, penalty 1) reached a
cost of 29 against 24 for the two separate fits (407 simulations, 17 minutes), with the same
misses in the Netherlands.

**Stability.** The fitted Swedish baseline run for 10 generations at 20,000 (`stability`, mean of
3 seeds). Statistics of parents end at generation 9, those of offspring start at 1, and cousins
need two generations above.

| generation | childless | 1 | 2 | 3 | 4+ | mean | age at first birth | several mates | separated by 15 | remated within 5 | mate age gap | first interval | full-sibling gap | full siblings | cousins | birth-year SD | fertility level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.166 | 0.119 | 0.397 | 0.217 | 0.101 | 2.00 | 26.24 | 0.118 | | 0.485 | 1.92 | 3.56 | | | | 5.99 | |
| 1 | 0.163 | 0.118 | 0.405 | 0.218 | 0.096 | 1.99 | 26.20 | 0.115 | 0.318 | 0.474 | 1.85 | 3.58 | 6.16 | 1.56 | | 6.00 | 0.315 |
| 2 | 0.160 | 0.121 | 0.405 | 0.216 | 0.099 | 2.00 | 26.19 | 0.115 | 0.319 | 0.481 | 1.85 | 3.60 | 6.13 | 1.55 | 7.80 | 6.00 | 0.312 |
| 3 | 0.161 | 0.118 | 0.403 | 0.218 | 0.100 | 2.00 | 26.08 | 0.118 | 0.315 | 0.478 | 1.87 | 3.56 | 6.14 | 1.55 | 7.67 | 6.01 | 0.313 |
| 4 | 0.159 | 0.120 | 0.407 | 0.215 | 0.099 | 2.00 | 26.15 | 0.117 | 0.318 | 0.479 | 1.86 | 3.61 | 6.14 | 1.56 | 7.73 | 6.03 | 0.316 |
| 5 | 0.159 | 0.124 | 0.407 | 0.212 | 0.099 | 1.99 | 26.20 | 0.111 | 0.317 | 0.473 | 1.89 | 3.58 | 6.14 | 1.54 | 7.79 | 6.04 | 0.312 |
| 6 | 0.159 | 0.120 | 0.413 | 0.213 | 0.096 | 1.99 | 26.22 | 0.111 | 0.315 | 0.474 | 1.87 | 3.63 | 6.14 | 1.55 | 7.72 | 6.04 | 0.311 |
| 7 | 0.157 | 0.120 | 0.409 | 0.218 | 0.095 | 2.00 | 26.18 | 0.115 | 0.316 | 0.474 | 1.88 | 3.64 | 6.12 | 1.54 | 7.62 | 6.05 | 0.311 |
| 8 | 0.158 | 0.120 | 0.407 | 0.216 | 0.099 | 2.00 | 26.17 | 0.114 | 0.313 | 0.478 | 1.86 | 3.58 | 6.14 | 1.54 | 7.67 | 6.05 | 0.302 |
| 9 | 0.160 | 0.122 | 0.400 | 0.218 | 0.100 | 2.00 | 26.09 | 0.117 | 0.316 | 0.475 | 1.86 | 3.59 | 6.14 | 1.55 | 7.62 | 6.05 | 0.313 |
| 10 | | | | | | | | | 0.321 | | | | 6.16 | 1.56 | 7.69 | 6.06 | 0.312 |

No statistic drifts beyond its seed noise over the 10 generations, the birth-year spread stays at
6 years, and the solved fertility level stays near 0.31. Mate distance (the drift seen with
`birth_years="exact"`) has no meaning without population structure and was not checked here.

**Sibling spacing** (`spacing`, at the fitted Swedish baseline). The mean absolute birth-year gap
between full siblings is 6.1 years, while the first birth interval is 3.6 and the second 6.5: the
gap averages every pair of full siblings, non-adjacent ones included, and the long second
interval comes from the parity factors pushing third births into the rest of the fertile window.
Changes per step (central differences, 2 seeds):

| change | full-sibling gap | first interval | second interval |
|---|---|---|---|
| `birth_gap` +1 year | +0.86 | +0.96 | +0.63 |
| `propensity_first.mode` x1.39 | -1.23 | -0.17 | -0.90 |
| `fertility_by_age.midpoint` +1 year (fixed shape) | +0.20 | +0.14 | +0.22 |
| `separation.peak` +0.33 logit | -0.14 | -0.08 | -0.04 |
| `fertility_by_parity.h3` x1.19 | +0.10 | +0.05 | +0.01 |
| `fertility_by_parity.h1` x1.11 | -0.09 | -0.13 | +0.03 |
| `fertility_by_pair_age.scale` x1.22 (fixed shape) | -0.08 | -0.06 | -0.05 |
| `fertility_by_parity.h2` x1.17 | +0.03 | +0.10 | -0.18 |
| every other input | under 0.06 | | |

A target on the gap does not fix it with the fitted inputs: a refit with a full-sibling-gap
target of 4.5 years (a what-if value, not a data value) and two more inputs free (the pair-age
boost's scale and the parity decay) reached 5.5 years at a cost of 19 against 6 (age at first
birth 26.4, mate age gap 1.80, the separation and remating shares one to two tolerances off). The
gap is set mostly by what the default inputs hold fixed: the minimum spacing between births
(`birth_gap`) and the shape of fertility by age.

These checks ran with the former integer `birth_gap` (the minimum calendar years between a
mother's births, default 1). Since 2026-12-18 it is replaced by the birth-spacing factor
(`fertility_year_after_birth`, `fertility_decay_after_birth`; `docs/architecture/yearly_mating.md`, "Birth
spacing"); `birth_gap` 1 is `fertility_year_after_birth` 0 and 0 is 1, both with
`fertility_decay_after_birth` 0, with identical output. `validation/mating_fit.py spacing` now probes
the two spacing inputs instead.

**UK setup smoke test** (`smoke`, 20,000 x 4): the `uk_1900_1970` spec with the yearly model
swapped in, target sizes growing by 10% of the founders' size per generation (realized within 0.3% of them), and full
siblings counted within a `ukb_like` cohort. At 3,000 per generation the `ukb_like` recruitment
is infeasible (too few people at risk in some birth-year bins).

## Fitted profiles

A fit driver exports its result as a fitted profile: JSON with schema
`psgs.mating_fit_profile/1`, aggregates only, stored in `profiles/data/mating_fits/`. The
profile holds:
- the parametrization;
- per arm, the input values and the per-generation `overrides`;
- the setup it was fitted in;
- the out-of-seed cohort statistics;
- the baseline record.

`mating_fit.fitted_profile(name)` reads a profile. `mating_fit.fitted_model(name, arm=...)`
rebuilds the arm's `YearlyMating`.

The first one is `uk_yearly_provisional`, marked `status: provisional`. It is the UK fit from
`validation/mating_fit_uk/` (see its README), with two arms that differ in the founders'
birth-year spread. Each arm's top-level values are its fit to the published UK Biobank
counts. `by_targets` also holds the fits to the corrected counts and the fits with re-mating
capped at 5% multi-mate mothers. It is not a versioned population profile and changes none of
v1-v6. It will be rerun after the dispersal refit.
