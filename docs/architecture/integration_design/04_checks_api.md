## 4. The assumption- and approximation-checking API **[contract]**

Package `popstatgensim.checks`. Nothing here mentions psgw: a plan can be written in Python or
YAML for any purpose (the scripts in `validation/` become plans, section 9), and the psgw
translation is one plan among others.

### 4.1 Plan, execute, judge

```
plan (assumptions, claims, scenarios, symbols)
  |  compile: resolve scope; bind symbols; parse expressions            -> compiled plan (JSON)
  v
requirements: per scenario, ONE study spec holding every quantity any check needs,
              times replicates, times sweep values
  |  executor.run(study specs)                                           -> measurement records
  v
judge: pure functions of the records                                     -> result records
  v
report
```

- **A check never simulates and never touches a `Population`.** It declares quantity requests
  and a rule for judging their values. That makes the judge testable on stored records, lets
  one population serve every check of a scenario, and makes scaling out a property of the
  executor, not of the checks.
- **Executors.** `Executor.run(studies: list[dict])` returns an object with `records` (the
  measurements) and `errors` (`{study, id, error}` for each request that could not be served;
  section 3.5). `LocalExecutor(jobs=n)` runs complete study specs in this process or a process
  pool: this is psgs standing alone. It runs the same node graph simmgr would (section 6.1),
  keeping finished nodes in memory by identity, so studies that share a population simulate it
  once: a `traits` draw costs a redraw of effects on the stored genomes, a `founders` draw a
  redraw of founder alleles on the stored transmissions, and neither a new simulation. `SimmgrExecutor` is two-phase: `check plan` writes a
  simmgr sheet, simmgr runs it on Slurm, `check judge --results <file>` reads the exported
  records. It writes and reads files and does not import simmgr.
- **Requirements.** `check plan` also writes what it asked for (`schema: psgs.requirements/1`):
  `{"plan": <digest of the compiled plan>, "scale", "studies": [{"digest", "spec", "roles":
  [{"scenario", "replicate", "sweep": {"check", "value"} | null}]}]}`. A study is keyed by its
  digest and may serve several roles (a sweep's own value is the base scenario), in which case
  it is run once. The judge maps records back to scenario, replicate and sweep value through
  this file, and reports a check whose measurement is an error as `error` and one whose
  measurement is absent as `not_run`.
- **Scales.** Every scenario has a `toy` scale (seconds, for tests and for developing a
  translation) and a `full` scale (the sizes a report quotes), as `validation/` has today.

### 4.2 Structural checks: predicates over the complete spec

A structural check answers, with yes or no and a reason, whether a simulation *as specified*
satisfies an assumption. It reads the complete spec and nothing else, so it costs nothing and
runs before any simulation.

Three building blocks, all usable from a plan file:

1. **Path predicates** (pure data):
   `{path: population.genome.kind, equals: unlinked}`, with `equals`, `in`, `is_null`,
   `not_null`, `lt`, `le`, `gt`, `ge`; `every` and `some` over list items
   (`{every: population.traits.y.components, satisfies: {path: kind, in: [additive, noise]}}`);
   and a phase selector for anything set by the schedule
   (`{phase: all | first | last | <index>, path: mating.assortment, is_null: true}`).
2. **Named predicates** (psgs code, registered like quantities) for facts that need knowledge
   of the simulator: `trait.is_additive_phenotype(trait)`, `effects.symmetric(trait)`,
   `mating.is_random(phase)`, `mating.is_primary_am(phase, on)`, `founders.in_equilibrium()`,
   `founders.independent_alleles()` (box Founder-alleles: every founder allele an independent
   Bernoulli(p0_k) draw; true for `Independent` and for one undrifted, unadmixed `Structured`
   deme, false for several demes, drift, admixture, `Copying` and `Coalescent`, not applicable
   to `FromArrays`).
3. **Combinators**: `all`, `any`, `not`.

Two mechanisms keep the simulator free to change, which is the user's condition on hard coding:

- **Component tags.** Each trait component class declares what it is: `role` (`genetic`,
  `environmental`), `reads` (a subset of `own_genotype`, `parental_genotype`, `own_value`,
  `parental_value`, `group`, `deme`, `attribute`, `noise`), `linear_in_genotype`,
  `is_interaction`. Effect-size distributions declare `symmetric`. Named predicates are written
  against tags, never against class names, so a component added later is classified by its own
  declaration. Example: `Additive-phenotype` holds when no component is an interaction between a
  genetic and an environmental component and the trait has no link (D-0038: dominance,
  gene-by-gene interaction and indirect genetic effects do not break it). `Linearity` holds
  when every genetic component is `linear_in_genotype`; `Additivity` when no component is an
  interaction between genetic components.
- **Capabilities.** `popstatgensim.capabilities()` returns what the simulator can do at all
  (`mutation: false`, `overlapping_generations: false`, `multiallelic: false`,
  `ploidy: 2`, `values_change_after_birth: false`). An assumption that no psgs simulation can
  violate today (seven boxes of the psgw inventory: `Biallelic`, `Discrete-generations`,
  `Segregation`, `No-mutation`, `No-recent-mutation`, `Outbred-founders` at `t_F = 0` (in the current psgw document it is the
  claim `founder-alleles-not-ibd`, `founders.alleles_not_ibd`, kept apart from the box
  `Founder-alleles`),
  `No-convergence`) is written as a predicate on a capability and reported as
  `by_construction`. If psgs gains mutation, the capability flips and the same predicate starts
  reading the spec's mutation rate, with no change to any plan. psgs now has de novo mutation
  (`Population(mutation_rate=...)`, beta design 4.9), so `mutation` is derived from the spec:
  `capabilities(spec)` reports it True exactly when `population.mutation_rate` is positive. At
  rate 0 (the default; the field is then absent from the spec) `No-mutation` and
  `No-recent-mutation` still hold by construction; at a positive rate they read
  `population.mutation_rate` and are violated.

Result: the verdict `holds` or `by_construction`, or `violated` with `because`: the spec paths
that broke it and their values.

### 4.3 Derived checks: a measured deviation against a tolerance

A derived check compares two expressions of quantities (a left side and a right side, or a
quantity and a target) and asks whether their difference is small enough to ignore.

**The deviation.** For replicate `r`, `d_r = lhs_r - rhs_r`, both sides evaluated on the same
replicate, so shared noise cancels. `d` is the mean over replicates and `s` its standard error
(SD of `d_r` over `sqrt(R)`). With `R = 1` the within-run standard errors are combined if both
sides have one; otherwise the verdict is `inconclusive`.

**Measured inputs.** A symbol on the right side is bound to a *measured* quantity unless the
plan binds it to a spec parameter. Predictions are evaluated at measured `rho_y`, `rho_g`,
`V_A`, `V_Y` (D-0009, D-0012), per matching round where rounds differ (D-0014). This is a
property of the symbol bindings (section 5.2), so the rule is stated once.

**The tolerance** is the user's "when violation becomes alarming". Its forms are
`{abs: 0.005}`, `{rel: 0.02}` (relative to `|rhs|`) and `{rel: 0.02, of: "var(y)"}` (relative
to a stated scale); with both `abs` and `rel` the band is the wider of the two. A plan has a
default policy, by the user's ruling (D-0032)
`{z: 3, exact: {rel: 0.02}, approx: {rel: 0.05}, zero: {abs: 0.01}}`, and any entry may
override it. `exact` applies to `=`, `approx` to `≈`, and `zero` when one side is the number 0:

- `zero.abs` is an absolute band, so it applies as it stands only when the other side has no
  units: its top-level statistic is `corr` or `fraction`, or a registered function declared
  dimensionless;
- any other quantity predicted to be zero (a covariance, a mean, a difference) must name a
  scale, `tolerance: {of: <expr>}`, and its band is `zero.abs` times that scale. The compile
  step writes this out as `{rel: <zero.abs>, of: <expr>}`, so the judge only ever sees the
  three forms above, and refuses a predicted-zero check that has neither a dimensionless side
  nor a scale;
- `of` always scales a relative tolerance. `{abs: a, of: x}` without `rel` is refused at
  compile: write `{rel: a, of: x}`.

**The width of the interval.** A standard error estimated from the spread of a few replicates
is itself uncertain, and treating it as known makes small runs overconfident (with three
replicates it is off by a factor of several often enough to produce a false `violated`). The
interval is therefore `d ± q·s`, where `q` is the Student quantile with `R - 1` degrees of
freedom at the confidence that the plan's `z` states (`z = 3` is 99.73% two-sided):

| replicates `R` | 2 | 3 | 5 | 6 | 10 | 20 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|
| `q` for `z = 3` | 236 | 19.2 | 6.6 | 5.5 | 4.1 | 3.45 | 3.3 | 3.1 |

No minimum number of replicates is needed beyond this: with two or three, only an enormous
deviation is conclusive, which is the right behavior, and a toy run is a test of the plumbing,
not a source of verdicts. Where the judge widens for several labels or coefficients
(Bonferroni), it adjusts the confidence first and then takes the Student quantile.
`replicates_needed` is computed with the quantile of the count it proposes. A within-run
standard error (one replicate) rests on many units and uses `z` itself; such a result carries
the flag `single_replicate`. When both exist, the within-run value is reported beside the
replicate spread as a diagnostic, never substituted for it: it is propagated as if the leaves
were independent, which they are not when the two sides share noise.

**The verdict has three zones**, from the interval `d ± q·s` against the band `[-tol, +tol]`:

| verdict | condition | meaning |
|---|---|---|
| `holds` | the interval lies inside the band | the deviation is credibly negligible |
| `violated` | the interval lies outside the band | the deviation is credibly too large |
| `inconclusive` | the interval straddles an edge | more replicates are needed; the result says roughly how many |

- **A standard error of exactly 0 at one replicate is not always "exact".** A statistic over the
  sites of one draw of the effects (`mean`, `var`, `cov`, `slope`, ... of `beta`, `beta_std`,
  `delta`; not `count` or `each`) carries `se_method: exact`: it is the draw measured without
  sampling error. A claim that compares it with a number or a spec value (`E[beta] = 0`, the
  variance, the slope on `(2pq)^-1`) is about the distribution the effects come from, whose noise
  is the redraw, and one replicate has not sampled it. The engine then has no standard error:
  `inconclusive` (never `violated`, and never `holds`, which needs the resolution to fail), with
  the message "one replicate: ... exact for the one draw of the effects". With replicates the
  spread across them is the standard error, as always. Unchanged: a relation between two
  statistics of the same draw (`max/sum < 1/sqrt(M_e)`), a deviation exactly zero (equal by
  construction, `vacuous`), and exact quantities of a pedigree or of the spec.
- An approximation's `error_scale` is reported beside the verdict and never decides it: when a
  quantity only the error scale reads has no finite value (`N_e` is infinite when no sampled pair
  shares an allele), the scale is left out with a message and the check is judged as before.
- A plain "agrees within its standard error" is not a verdict, because a noisy check would
  always pass (D-0022). A check holds only when it had the resolution to fail.
- The flag `nonzero_deviation` is set when `|d| > q·s` although the check holds: the claim is
  good to the tolerance and a real, smaller deviation was measured. This is how consistent
  small deficits (finding 6 of `docs/validation_report.md`) are reported without failing
  anything.
- `=` and `≈` use the same rule; they differ in the default tolerance and in that an
  approximation may state its expected error (`error_scale: "1/(2*N_e)"`), which the result
  reports next to the measured deviation.
- Claims of sign or inequality (`!=`, `>`, `<`) hold when the interval lies entirely on the
  stated side, beyond `min:` if one is given. A `!=` claim is `violated` when the interval lies
  inside the tolerance band (the difference is credibly negligible). The existing "bias as
  expected" checks are this.
- An assumption's own derived check is read as `≈` for an approximation and as `=` otherwise,
  unless it states its relation.

**Indexed deviations.** When the two sides are vectors (over sites, generations, relations,
demes), `aggregate` says how to judge them:

| `aggregate` | rule | default for |
|---|---|---|
| `each` | one sub-result per label, `z` widened for the number of labels (Bonferroni); the overall verdict is the worst | generations, relations |
| `regression` | per replicate, regress the left side on the right across labels; judge `slope - 1` and the intercept against tolerances | sites, site pairs |
| `mean`, `rms` | reduce to a scalar per replicate, then judge as a scalar | on request |

Regression is the powerful form for per-site claims, where each site is noisy and the claim is
that thousands of them fall on a line (result R52 of the psgw inventory is stated that way).
The regressor is a realized quantity, so ordinary least squares is right and no
errors-in-variables correction applies (D-0025), **provided the left side is built from the
same realization**: the right side made of parameters (`beta`, `p`, the spec), or of the very
statistics the left side contains. When the two sides are different measured statistics with
independent sampling noise (a quantity pooled over both alleles against the same quantity from
the maternal allele alone), the slope is pulled below 1 by the share of noise in the regressor,
and since that share depends on the ratio of sites to individuals it does not shrink when both
grow together. The judge therefore protects itself: when both sides of a regression contain
statistics over the labels that are not the same requests, it also fits the reverse regression
and reports the product of the two slopes (the squared correlation); two slopes below 1 whose
product is below 1 are the signature of noise on both sides, and the result carries the flag
`attenuation_risk` and is `inconclusive`, never `violated`, on the strength of the slope
alone. An entry for such a claim says in its note which side is exact, or is rewritten so
that one is.

**Conditional claims** (`E[y_i y_j | Theta_ij] ≈ V_A pi_ij`) are judged by a regression that
runs inside the quantity engine, because unit-level values never leave it (section 8). The
right side must factor into scalar quantities `C` times one unit-level expression `U`
(here `V_A` times `pi_ij`); the engine requests `slope(lhs ~ U + also...)` over the claim's
index set and the standard deviations of the regressors, and judges per replicate the
coefficient of `U` divided by `C` against 1, and the intercept and each `also` coefficient
against 0 after standardizing them: an `also` coefficient times the spread of its regressor,
and the intercept, each divided by `C` times the spread of `U`. A standardized coefficient is
thus a fraction of the main effect (what one standard deviation of the extra regressor adds,
relative to what one standard deviation of `U` does), the same kind of number as the slope's
relative deviation. So **one band applies to every coefficient: the claim's relative
tolerance** (`exact` or `approx`, or the entry's own `rel`), not the `zero` band, which is for
stand-alone quantities predicted to be zero. `also:` names extra regressors whose coefficient should be 0; that form is
the test for the two screening assumptions (`Kinship-screened`, `Degree-screened`). A right
side with more than one unit-level factor is refused at compile unless the entry names its
`regressor:`.

**Statistics and plots.** Every result carries a tidy `table` (the rows behind the verdict,
including the intermediate quantities, D-0016) and a `figure`: a kind and its data, not a
drawing. Kinds: `interval` (one deviation in its band), `forest` (one interval per label),
`scatter` (left against right with the identity line), `series` (over generations),
`sweep` (section 4.4), `z_histogram` (site-level z-scores against the standard normal).
Rendering is done by `checks/report` and `plotting/`, so computation and plotting stay apart.

### 4.4 Sensitivity checks: where does the tolerance trip?

A sensitivity assumption ("`N_e` is large") has no truth value of its own; it is as good as the
downstream approximations it justifies. A sensitivity check is therefore a sweep:

```yaml
sensitivity:
  parameter: {population.founders.n: [250, 500, 1000, 2000, 5000, 20000]}   # or zip of several
  driver: "1/(2*N_e)"                # optional measured quantity for the horizontal axis
  title: Founder count               # optional plain name, shown by the report and the dashboard labels
  replicates: 20
  targets: [Random-mates-unrelated.derived, eq:var-x, eq:additive-variance-effects]
```

At every value the target derived checks are judged as in section 4.3. The result holds, per
target, the curve of deviation and interval against the parameter (or the driver), and:

- `trips_between`: the last value at which the target holds and the first at which it does not;
- `trips_at`: the value of the parameter where `|d|` crosses the tolerance, interpolated on a
  logarithmic scale of the parameter;
- `trips_at_driver`: the driver interpolated the same way at that point (for `Large-Ne`, the
  measured `1/(2 N_e)` at which the approximation trips, which is the number a reader wants);
- `margin`: the scenario's own value divided by `trips_at`.

A sweep's result is named `<assumption>.sensitivity` (with `[n]` when an assumption has several
sweeps), and a derived check `<assumption>.derived` (likewise); these are the names `targets`
uses.

The verdict for the scenario is `holds` when every target holds at the scenario's own value,
and the report states the margin ("the approximations it justifies hold down to `N` of about
900; this scenario uses 20,000"). If nothing trips inside the swept range the result says so
and gives the range. This is the operational meaning of "large": above the tripping point of
the named approximations at the plan's tolerances (decision V7).

A sweep is `values × replicates` populations. Locally that is a process pool; at report sizes
it is a simmgr sheet, which is the first place the two tools meet.

### 4.5 Assumptions, claims, scenarios and scope

**Assumption.** `id`; `kind` (`assumption`, `approximation`, or `implicit` for one the text
relies on without a box); `statement`; where it starts (an anchor); how it ends, wholly
(`ends`) or for some pairs only (`partial_ends`, below); its checks (`structural`, `derived`,
`sensitivity`, `path_model`, any subset); `justifies` (ids of what it is the reason for, drawn
in the report as a chain); `expect` (per scenario, `holds` or `violated`, for a violation that
is intended, as in a violation study); `provisional` (a reason, for an entry that stands only
until the user rules or writes more of the document).

**Claim.** `id`; anchor; `relation` (`=`, `≈`, `!=`, `<`, `>`); `lhs`, `rhs`; `for` (what its
index letters range over: `{t: generations, k: sites, R: close_family}`); `methods`, a subset of

| method | what runs | tolerance |
|---|---|---|
| `simulation` | a derived check on a simulation scenario | the plan's |
| `pedigree` | exact evaluation on a hand-built pedigree, no sampling | floating point |
| `self` | a derived check of something true by construction: a test of the simulator | floating point |
| `symbolic` | pathMgr (section 7) | identity of expressions |

and `rests_on`, the assumptions its derivation cites. A claim that is qualitative
(`kind: qualitative`) is listed in the report as not checkable until it is given an operational
form.

**Scenario.** One of three kinds:

| kind | what it is | shape in the compiled plan |
|---|---|---|
| `simulation` | a spec sheet with scales and a replicate count | `{"kind", "scales": {"toy": spec, "full": spec}, "replicates": n}` |
| `pedigree` | a hand-built pedigree, evaluated exactly by psgs (the pedigrees of the document's figures; abstract people, no data) | `{"kind", "spec": {...}}` |
| `path_model` | a path model, evaluated symbolically by pathMgr (section 7) | `{"kind", "spec": {...}}` |

The two exact kinds have no sizes, so they carry one `spec` and neither `scales` nor
`replicates`; `Scenario.spec_for(scale)` returns the right spec for any kind. A pedigree spec
is

```json
{"schema": "psgs.pedigree/1",
 "individuals": [{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
                 {"id": "E", "generation": 1, "mother": "A", "father": "B"}],
 "matings": [["B", "C"]]}
```

where `matings` (optional) lists matings without offspring; matings with offspring are implied
by the parents. A claim lists scenarios of any kind in one `scenarios` list; each tool takes the
kinds it evaluates. A plan normally has a handful: for the psgw document, a random-mating
scenario, an assortative-mating scenario started from random mating, small-population variants
for sweeps, the figure pedigrees, and a few path models.

**Document time.** A simulation scenario may carry `generation_origin`: `{"phase": k}` or
`{"generation": g}`, default `{"generation": 0}`. With `{"phase": k}` the document's `t = 0` is
the generation that mates first under phase `k` of the schedule, that is, the absolute
generation equal to the number of generations run by the phases before `k` (two generations of
random mating followed by assortative mating, with `{"phase": 1}`, puts `t = 0` at absolute
generation 2). The psgw document's own convention is the default: `t = 0` is the founders, absolute
generation 0, with assortment from the first mating (D-0057, V16; simulated generation numbering
starts at 0 for the founders, tested in `tests/mating/test_mating.py`); a random-mating burn-in with
`{"phase": k}` is a deliberate variant. Everything a plan writes is in document time: `for: {t: generations}`, a
claim's `generations` option (a list, or `{from, to}`), a symbol's `on: {generation: t}`, and
literal indices such as the superscript `(0)`. The engine converts with `g = t + t0`; records
keep absolute generations; result tables show `t` and keep the absolute generation in the row.
A negative `t` is a generation before the origin.

**Equilibrium.** A simulation scenario may carry `equilibrium: {from: t}` (document time; `from` may be `{toy: t1, full: t2}`, one start per scale,
for a toy scale that runs fewer generations; optionally
`tolerance: {rel: r}` and/or `{abs: a}`, see below). A symbol written with the document's `(eq)`
superscript is bound like its `(t)` version with `on: {generation: eq}` (a symbol's own `on`, a
claim's `on` or an `on_symbol` entry; `eq` takes no offset). The window is `t >= from` up to the last
generation of the run, in document time (so it moves with `generation_origin`), and holds at least
two generations in every scale (the compiler refuses a smaller one). A claim that reads a quantity
at `eq` in a scenario with no `equilibrium` is a compile error.

- **The average.** The engine requests the quantity at the window's generations in one measurement
  and reduces each replicate to one number: the mean over the window. A symbol bound to an
  expression (`var(g) / var(y)`) is averaged after the arithmetic, the mean of the per-generation
  values. In a claim lowered from letters each requested statistic is averaged. The standard error
  of a replicate's mean is the mean of the per-generation standard errors, the bound for perfectly
  correlated generations; the spread across replicates, never across generations, is what the judge
  uses (D-0017).
- **The no-trend check.** Each scenario with `equilibrium` gets one derived check per quantity that a
  claim reads at `eq` (one per distinct quantity in the scenario, recorded under the first claim
  that reads it, with the flag `equilibrium_trend` and `provenance.check`
  `claim <id>.equilibrium[<symbol>]`). Per replicate it measures the drift: the least-squares slope
  of the quantity over the window times the window's span, the change the fitted line makes between
  the first and last generation. It judges `drift = 0` as any derived check does (three zones, the
  Student quantile on `R - 1` degrees of freedom, `replicates_needed`), with a band of
  `rel * |window mean|`, where `rel` is the scenario's `equilibrium.tolerance.rel` or the policy's
  zero width (1%) read as relative; `equilibrium.tolerance.abs` gives an absolute floor, needed for
  a quantity whose equilibrium value is zero. The drift's within-run standard error, which only
  matters with one replicate, is the larger of the one propagated from the per-generation standard
  errors and, from three generations on, the one from the residuals of the fit, so that a window too
  short or too noisy to show a trend is `inconclusive` and not a pass. A violated check makes the
  exit status 1.
- **Pooled over labels.** When the claim that reads the quantity pools its labels (`aggregate:
  regression`, `mean` or `rms`, typically over sites), its no-trend check is pooled too
  (`aggregate: projection`): per replicate, `c = sum_k drift_k m_k / sum_k m_k^2`, the projection of
  the per-label drifts on the per-label window means `m_k`, judged as `c = 0` within the band `rel`
  (a fraction; an `abs` floor is divided by the root mean square of the `m_k`). An approach to
  equilibrium moves every site by about the same fraction of its value, whatever its sign, and `c`
  is that fraction; the movements of single sites average out. With one replicate the standard
  error of `c` is the larger of the one from the scatter of the drifts around `c m_k` across labels
  and the one propagated from the per-label errors; with several, the spread of `c` across
  replicates. The per-label drifts stay in the table. Why: per site the values over a window are
  not independent (allele frequencies drift, sampling LD decays over generations), so a per-site
  test whose error comes from the residuals of its own fit, repeated over thousands of sites,
  finds "trends" at a few of them (the full-size pilot: 3 to 49 of 2,000 sites, task-20261201-185132).
  The scale is the window mean, not the first generation's value, because the decaying LD makes a
  site that starts high fall back (a spurious negative `c`); a random walk biases the window-mean
  scale upward instead, by about its share of the spread of the means, which is small at the
  scenarios' sizes. A claim judged label by label (`aggregate: each`) keeps one test per label.

- **Constants get no record.** A quantity that is the same in every generation always passes a
  no-trend check, so none is emitted for it. A measured leaf is such a constant when it is a
  statistic whose arguments are only numbers and founder-fixed site variables (the registered
  `exact` site variables, read from the spec and never from the cohort: `p`, `q`, `beta`,
  `beta_std`, `is_causal`, `delta`, `site`), over no pairs; an expression binding is one when all
  its statistics are (`sum(2*p*q*beta**2; over=sites)`). Spec-bound symbols are never measured at
  `eq`. A cohort variable such as `p_now` is not fixed.
- **An assumption that states equilibrium.** An assumption entry with `checks: {equilibrium: true}`
  declares that the scenario's no-trend checks are its derived check. In each scenario that has an
  equilibrium window, the engine adds every no-trend check's verdict to the entry's derived
  verdicts, so its status (`decided_by: measured`, the default for an entry with no predicate)
  follows them: `violated` if any is violated, `holds` if all hold, `inconclusive` if one is
  inconclusive and none violated, `not_evaluated` if the scenario has no non-constant quantity at
  `eq` (no check, no evidence). A claim that rests on the entry then reports that status in
  `rests_on` and diagnoses a violation against it. The key is `true` only; the tolerance is the
  scenario's `equilibrium.tolerance`.

Version 2 of the psgw document has no equilibrium results yet; the convention is fixed here so that
the symbol table can already name them. The default window starts at `t = 12` (D-0057, V22: theory
puts `V_A` within 0.4% of equilibrium by then), with `t = 0` the founders.

**Scope.** Every assumption has a start position and an end position in the order of the plan
(for a translation, the order of the document, section 5.3). The end is one of: never;
`revoked_at: <anchor>`; `replaced_by: <id>` (it ends where the replacement starts);
`until: <anchor>` (a temporary assumption, or one scoped to a section). **The set in force at a
claim is computed**: every assumption whose interval contains the claim's position. An item
may set `scope_as_of: <anchor>` to be judged as if it stood elsewhere, which the document's
appendices need (they "may refer to content established after its original reference").

**Scope for some pairs only** (D-0034). When the text says what breaks an assumption and for
which pairs (assortative mating breaks `Env-indep` for mates), the assumption is not ended: its
domain shrinks. `partial_ends` is a list of ends (`revoked_at` or `until`, each an anchor) that
carry `pairs`, the relations or relation sets for which the assumption stops holding from that
anchor on. Being in force stays a matter of position alone; the relation part travels with it:
each entry of a claim's in-force list is `{"id", "status", "except_pairs"}`, where
`except_pairs` is the union of the partial ends located before the claim.

- **Applicability.** An assumption in force with `except_pairs` `E` applies to a result unless
  every relation the result refers to is in `E`. A result refers to the relation of its row
  when the claim is indexed by relation, otherwise to the `pairs` of the requests on its two
  sides; a claim about individuals refers to no relation, so the assumption applies. The
  diagnosis uses only the assumptions that apply, row by row.
- **Structural predicates by pairs.** `checks.structural` (and `checks.path_model`) may be a
  list of clauses `{pairs: all | [relations], predicate}`; a bare predicate is one clause over
  all pairs. A clause is dropped where its pairs lie entirely inside `except_pairs`. Without
  this an assortative-mating scenario would count against `Env-indep` for siblings, although
  the assumption was revoked only for mates. The verdict therefore depends on where a claim
  stands, and the compiled plan carries it per claim (section 5.7).
- **Measured checks by pairs.** A partial end is accepted only on an assumption whose derived
  checks are indexed by relation and cover the relations named. The rows of relations for
  which the assumption is out of force are reported as information ("not in force for these
  pairs since ..."), never as a violation.

**The status of an assumption in a scenario** combines its checks, and which check decides
is stated by the entry: `decided_by: structural | measured`. The two kinds of evidence are not
symmetric. A measured violation violates the assumption whatever else holds; a measured
"holds" speaks only for what was measured, which is often a part of the statement (a few
moments, a few relations).

| `decided_by` | meaning | status |
|---|---|---|
| `structural` (the default when the entry has a structural predicate) | the predicate is the assumption in the simulator's terms; measured checks corroborate it | `violated` if the predicate is violated or any measured check is; else `holds` if the predicate holds (`by_construction`, and `assumed` on a path model, count as holding); else `not_evaluated`. A measured "holds" never clears a structural violation |
| `measured` (the default when the entry has no structural predicate; to be stated when the measured checks cover the whole statement, as for `Unrelated-mates`) | the measured checks are the assumption; the predicate, if there is one, is only a guarantee | `violated` if any measured check is; else `holds` if every measured check holds, or if the predicate holds; else `inconclusive` if a measured check is inconclusive; else `not_evaluated` |

In both modes the flag `structural_measured_conflict` marks an assumption whose structural
predicate holds while a measured check is violated: a wrong predicate or a simulator bug. It
is listed with the discrepancies and fails `check judge` (section 4.6). Rows of a
relation-indexed check for pairs where the assumption is out of force do not count.

**Where an assumption is judged.** An assumption is judged in a scenario for the claims at
whose position it is in force and that run there (and where its entry names the scenario
itself). It is not judged, and above all not flagged, in a scenario that no such claim brings
it into: `Primary-AM` has no status in a random-mating scenario. When the only claims that
bring it in run there as a violation study, a violation carries the flag `violation_study`;
`unexpected_violation` is kept for an assumption that the plan needs to hold there and that
does not.

**Checks that cannot fail.** A result is flagged `vacuous`, receives no `confirmed`, and is
listed apart in the report when its two sides come down to the same requests (a measured
quantity compared with itself), or when its deviation is exactly zero with no spread in any
replicate although the method is not `self`. A quantity that cannot vary in the scenario (a
correlation with the number of offspring when every pair has the same number) is in the same
case. A `holds` is evidence only if the check could have failed (D-0022).

**How a claim is judged in a scenario.**

1. Compute the set in force at the claim.
2. Evaluate each of those assumptions in the scenario: structurally always; derived and
   sensitivity where it has such checks. A scenario is **admissible** for the claim when every
   assumption in force holds structurally. The standard report runs each claim in admissible
   scenarios. A scenario built to break an assumption (a linked genome against
   `Independent-assortment`) is run on purpose and labeled as a violation study.
3. Judge the claim.
4. Attach a **diagnosis**:

| claim | assumptions it rests on | diagnosis |
|---|---|---|
| holds | all hold | `confirmed` |
| holds | some violated | `holds_despite`: the claim is robust to that violation here |
| fails | some violated | `explained`: names them, and says `expected` if the plan expected the violation |
| fails | all hold | `discrepancy` |

A `discrepancy` is the only outcome that says something is wrong, and it does not say what.
The symbolic method separates the cases as psgw's `simulation/README.md` already does: formula
against pathMgr disagreeing is an algebra error in the document; pathMgr against simulation
disagreeing is a simulator bug or an assumption that fails without its check noticing. A
suspected error in the document is verified one level down before it is reported (D-0020).

### 4.6 The result record

```json
{"schema": "psgs.check_result/1",
 "subject": {"type": "claim", "id": "eq:rhog-t"},
 "check": "derived", "method": "simulation", "scenario": "am_from_rm", "scale": "full",
 "relation": "=", "min": null,
 "verdict": "holds", "flags": ["nonzero_deviation"], "diagnosis": "confirmed",
 "lhs": 0.2391, "rhs": 0.2402, "deviation": -0.0011, "se": 0.0003, "z": -3.7,
 "tolerance": {"rel": 0.02}, "band": 0.0048, "confidence_z": 3.0, "replicates": 6,
 "replicates_needed": null, "error_scale": null, "because": [], "sweep": null,
 "in_force": ["Additive-phenotype", "..."], "rests_on": {"GE-indep-within": "holds", "Primary-AM": "holds"},
 "table": [], "figure": {"kind": "series", "data": []},
 "messages": [], "provenance": {"nodes": ["a1b2..."], "tool": "popstatgensim 0.9.0+g56fb258"}}
```

- `verdict` is one of `holds`, `violated`, `inconclusive`, `by_construction`,
  `not_applicable` (with a reason), `not_run`, `error`. `method` is one of `spec`,
  `simulation`, `pedigree`, `self`, `symbolic`. pathMgr writes the same record.
- `relation` is the relation that was judged (`=`, `≈`, `!=`, `<`, `>`) and `min` the margin
  of a sign or inequality claim. For those claims `band` is null: a reader must not take
  "0.49 against 0" under `!=` for a failed equality. The report prints the relation with
  every result.
- `quantile` is the multiplier of the standard error that was used and `df` its degrees of
  freedom (section 4.3); `se_within` is the within-run standard error, a diagnostic. A
  symbolic result adds `instance`, the values of the claim's index letters at which the model
  evaluated it (section 7).
- `tolerance` is the rule that was applied and `band` the half-width it came to (a list over
  labels when the result is indexed). `replicates_needed` says, for an inconclusive result,
  roughly how many replicates would resolve it. `error_scale` is the measured value of an
  approximation's stated error. `because` holds the reasons of a structural result (the spec
  paths that broke it) and is empty for other results.
- A sensitivity result carries `sweep`: `{"parameter": {<path>: [values]}, "driver", "own",
  "targets": [{"id", "own_verdict", "trips_between", "trips_at", "trips_at_driver", "margin",
  "curve": [{"value", "driver", "deviation", "se", "verdict"}]}]}`. `table` holds the rows
  behind a verdict; `figure` holds only what a drawing needs.
- A symbol bound both to a measured quantity and to a spec parameter is evaluated at the
  measured value, and its row reports the spec's value beside it as `nominal`.
- `provenance.item_digest` is the digest of the compiled plan item the record judged (SHA-256 of
  the item's canonical JSON without its offsets into the `.tex`: `checks/core/digest.py`), and
  `provenance.plan_digest` that of the whole plan. The judge writes both into every record; pathMgr
  copies `item_digest` from the plan item it evaluates. A reader compares `item_digest` with the
  item's current digest to see that a record judged a statement that has since changed (reader
  design, section 8.3); a record with neither field is of unknown age.
- `check judge` exits non-zero when any result is `error`, any diagnosis is `discrepancy`, any
  assumption carries `structural_measured_conflict`, any assumption is `violated` where the
  plan expected `holds`, and, with `--strict`, when any result is `inconclusive`. Each judge rule has a test that feeds it a wrong right side and
  requires the verdict to flip (D-0022).
