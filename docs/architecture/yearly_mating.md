# The yearly mating model

`popstatgensim.mating.YearlyMating` implements the mechanism of the mating model document
(popstatgenwriteups `writeups/statistical_genetics/mating_model/mating_model.tex`, Section 2).
It sits beside the rounds-based `Mating` and is used wherever a mating model is given
(`Population(mating=...)`, `Population.run(mating=...)`, a study's phases). The plan is for it to
replace `Mating` later.

## The mechanism

A generation lives through the years in which any of its members is fertile
(`age_window`, default 16 to 50). Each year has three steps:

1. **Separation.** Each mate pair separates with probability `separation[pair age]`. A pair also
   ends when either mate leaves the fertile window, and that is not counted as a separation.
2. **Matching.** The unmated fertile individuals are matched by the pair-weight law
   (eq:matching-law). Each matching has probability proportional to the product of
   `w_ij / n` over its pairs, and
   `log w_ij = z_i'B z_j - z_i'G_f z_i/2 - z_j'G_m z_j/2 + eta_i + eta_j - lambda pi_ij`.
   The propensity `eta` depends on age and on whether the individual has mated before
   (`propensity_first`, `propensity_again`, males shifted by `male_age_shift`). An optional
   persistent individual term (`propensity_sd`) adds to it. The matching-variable part comes from
   `affinity`. `pi_ij` is the pair's expected relatedness (twice the kinship), and
   `avoid_relatives` forbids pairs above a degree outright.
3. **Reproduction.** Each pair has a child with probability
   `nu * phi_i * phi_j * f_age(mother's age) * f_pair(pair age) * f_parity(earlier children of both) * f_spacing(tau)`
   (eq:birth-prob), where `tau` is the number of whole calendar years since the mother's last
   birth (see "Birth spacing" below).

Tables (`fertility_by_age`, `separation`, ...) are indexed from their first entry. The last value
continues, so a one-value table is a constant. `eta_from_rate(m)` converts a yearly mating
probability into a propensity (eq:weight-from-rate).

**Two phases.** Separation and matching never read reproduction, because propensities depend
only on age and mating history. A generation therefore runs every year's separation and
matching first, which produces the mate-pair spells. Reproduction then runs over the
pair-years.

**Soft size regulation** (`size="target"`, the default). The fertility level `nu` is solved on
the reproduction phase alone, using common random numbers and summing birth probabilities
rather than births. The solve makes the expected number of children, given the generation's
mating history, equal the target. The births are then drawn with fresh randomness, so the
realized size varies around the target and the deviations do not accumulate. The solve's draws
record no births: the reproduction kernel's count-only mode makes the same draws in the same
order. Births are collected only on the final draw.
`size="exact"` draws births with a fixed total instead: with the same uniforms, `nu` is raised
until at least the target is born (within 0.1% above it), and the surplus births are removed at
random (single births first). `size="free"` uses `fertility_level` as given.

**Target size.** The target is the context's `sizes.sum()`, which `Population` sets from
`Population.target_size(generation)`: by default the structure's `sum(sizes)` (or the adults'
number without a structure), so the population keeps its size. A per-generation target is
`Population(target_sizes=SizeTrajectory(...))` (a table of generation to size, or
`SizeTrajectory.from_rule(rule, generations)`; also `target_sizes:` in a population spec). A
generation after the table's last entry keeps that entry's target. The context's deme sizes are
rescaled to the target's total, so the rounds model reads it too, as an exact size. Size is per
generation, not per year.

**Scale of the pair term** (`scale="year"`, the default). Each year, the matching-variable part
of the weights is scaled to average one over that year's unmated female-male pairs. The
propensities alone then set how often people mate, whatever the affinity. Scaling over the
whole generation, as the document first stated, lets mating rates drift upward over
generations as the spread of birth years grows. The prototype showed this drift (offspring per
person 1.01 to 1.10 over six generations), and the per-year scale removes it.

## Birth spacing

The factor `f_spacing(tau)` (user decision D-0226, reading D-0227, 2026-12-18) depends on `tau`,
the whole calendar years since the mother's last birth with any mate. The model runs in whole
years, so `tau = 1` means a birth in the calendar year right after her last birth, and `tau = 2`
the calendar year after that. Two inputs set it:

| input | symbol | range | meaning |
|---|---|---|---|
| `fertility_year_after_birth` | `a` | 0 to 1 | `f(1) = a`, the factor in the calendar year right after a birth |
| `fertility_decay_after_birth` | `b` | 0 or more | `f(tau) = exp(-b (tau - 2))` for `tau >= 2`, so `f(2) = 1` |

Before her first birth the factor is one. Two births of one mother in the same calendar year do
not arise (she is in at most one mate pair per year; twins are drawn separately). The defaults
`a = 0, b = 0` are the former hard minimum of two calendar years between births (`birth_gap 1`)
and reproduce its output exactly for a given seed: a factor of zero skips the pair-year as the
gap test did, after the same uniform is drawn. `a = 1, b = 0` is the former `birth_gap 0` (no
spacing rule), also exactly. `YearlyMating.spacing_factor(years)` gives the table the reproduction
kernel reads.

The readings of birth intervals (`birth_interval(; whole_years=true)`,
`population.outcomes.interval_quantile` and `interval_share_below`) take each birth as uniform
within its calendar year. Under that reading an interval of `tau` calendar years is triangular on
`tau - 1` to `tau + 1` years: `tau = 1` covers 0 to 24 months, centered on 12, and `tau = 2`
covers 12 to 36 months. A published share of intervals under 24 months is then read as every
one-year interval plus half of the two-year ones.

## Matching variables: `Affinity`

An `Affinity` is a sum of blocks, and `B`, `G_f` and `G_m` are block diagonal:

| constructor | meaning |
|---|---|
| `Affinity.correlation({"edu": 0.4})` | standardized variable, mate correlation `rho`: `beta = rho/(1-rho^2)`, individual term `gamma = beta rho` (neutral; `"product"` or `"kernel"` also available) |
| `Affinity.kernel("age", 2.5, male_offset=2.5)` | Gaussian kernel of width `ell` on raw values, `B = G = I/ell^2` (eq:distance-bilinear); the male offset makes a man 2.5 years older the closest match |
| `Affinity.kernel(("x", "y"), 1.0)` | location: the coordinates of the adult's mating deme (`Structure.coords`) |
| `Affinity.cross_covariance(on, C)` | a target cross-covariance between mates, cross-trait terms included (eq:B-from-C) |
| `Affinity.matrix(on, B, gamma_f, gamma_m)` | the matrices directly |

A variable is a trait (`"edu"`), a trait component (`"edu.A"`), `"age"` (years older than the
generation's mean birth year), or `"x"`/`"y"`. Sex is not a variable: it is the hard rule of the
matching.

## Scaling: candidate graphs

Exact matching costs `O(n^2)` per sweep, and the exact sampler is used only for pools of at most
`Candidates.exact_below` per sex (default 200). Larger pools use a candidate graph:

* each individual proposes `k` candidate mates (default 32) from a proposal `q`. With a share
  `uniform_share` (0.1) the proposal is uniform over the pool. Otherwise it is uniform over the
  members in the same or a neighboring cell of a grid on the variables that localize mates.
  The grid is chosen automatically from kernel widths (cells three widths wide) or set with
  `Candidates(grid={"x": 3, "y": 3, "age": 7.5})`;
* the proposals of both sexes form one bipartite graph, and each edge carries
  `w_ij / (n pi_ij)`, where `pi_ij` is the probability that the edge is in the graph. Each
  individual's sum over its edges is then an unbiased estimate of the sum over all free mates.
  Because an edge weighs the same from both sides, the heat bath is an exact Gibbs sampler of
  the law restricted to the graph.

Cost per year is `O(n k)` per sweep. With one-sided candidate lists (the prototype's
`fastmatch.py`), first-year mating rates came out up to about 8% above target; the symmetric
graph removes that.

The work per individual does not depend on how crowded its grid cell is. A proposal reads the
cumulative member counts of the `3^d` neighboring cells and draws a position; it never scans
the members. The graph has at most `k` edges per individual (26 to 31 in practice), and the
proposal and inclusion terms are computed once per individual: each takes one value for a near
member and one for a far member. Uneven density, such as the UK map with a 7 km location kernel,
fills cells far beyond `k`: at 150,000 per generation, 73% of individuals are in cells holding
more than 32 of their pool, and the largest such cell holds about 2,300. Cost still grows about
in proportion to size (see "Cost" under Validation). `validation/yearly_mating_profile.py`
times each phase in process time and records the cells' occupancy and the graph's degrees.

## Choosing a mate for one individual

`PairWeights(zf, zm, B, gamma_f, gamma_m, eta_f, eta_m, relatedness=..., max_relatedness=...)`
gives eq:conditional-mate (`conditional(focal, sex, free)`). `MateChooser(weights)` draws mates
one individual at a time without replacement (`choose(focal, sex, rng, require=False)`):
`require=True` draws conditional on a mate being found, and pairs at or above the relatedness
threshold are never drawn. This is the operation designed pedigrees with assortative mating use
to complete their matings. `matching.sample_matching` draws a whole matching from the same
weights.

## What a generation records

* `individuals.attrs["birth_year"]`: every child's recorded birth year (whole years; see
  "Birth years" below), and `"birth_year_mating"`, the same birth in its parents' calendar,
  under the default stationary setting. Adults without birth years (normally the founders) get years drawn from
  `founder_birth_year` (mean, SD) when they first mate, unless the population draws founder
  years itself (`Population(birth_years=...)`).
* `pop.unions`: one row per mate-pair spell, childless spells included. `round` is the spell's
  rank among the mother's spells.
* `pop.mate_history`: a `population.MatePairHistory` with `female`, `male`, `formed` and
  `separated` (NaN when the spell ended without a separation). A birth belongs to its parents'
  latest spell formed at or before the birth (`spell_of_birth`, in the parents' calendar). The
  history is kept by `Population.save` and `load`; the family-structure quantities
  `parental_separation` and `remating` read it.
* `pop.log[g]["mating"]["yearly"]`: fertility level, expected and realized births, spells,
  separations, samplers used and timing.

Each child is born in its mother's mating deme. Deme sizes are not held under this model:
location enters through the affinity, and only the total size is regulated. `twins` (a
`Twins`) makes each birth a twin birth with probability `mz + dz`.

## Per-generation inputs

The default use is one rule set for every generation. `overrides={"3": {"fertility_level":
0.4}}` changes the named inputs for the mating of generation 3's adults. A rule is given by
tabulating it: `{str(t): rule(t) for t in range(G)}`.

The target size is the one per-generation input that lives on the population, not the mating
model (`Population(target_sizes=...)`, see "Target size" above), because every mating model
reads it.

## Birth years: stationary spread (default) or exact

A child's exact birth year is its mother's year plus her age at the birth, so the spread of
birth years within a generation grows from one generation to the next (8 to 18 years SD over 30
generations in a run at 20,000), and so does the number of years each generation's mating
covers. `birth_years="stationary"` (the default, the user's decision of 2026-12-15) records a
child born in year `t` of its parents' calendar at

`mean(t) + s (mother's year - her generation's female mean) + (mother's age at the birth - mean age at birth)`,

with `s` solved each generation so the variance of the recorded years equals the adults'. This
follows the forward `BirthYearModel` in measuring a parent's deviation from the mean of its own
sex; unlike it, only the mother enters (the father's year does not), and there is no sex
offset between daughters and sons (fathers are older through mating itself). The recorded year
is `t` shifted by a whole number of years per mother, so siblings through the mother keep their
spacing exactly, years stay whole, and the next generation's mating, which runs on the recorded
years, has exact ages and mates' age gaps. Parent-child gaps regress on the parent's deviation
(slope `s - 1`). When the ages at birth alone spread wider than the adults, `s = 0` and the
spread becomes theirs, which then holds. The year in the parents' calendar is kept as the
attribute `"birth_year_mating"`: the mate-pair history is on that calendar, and
`parental_separation` reads it. `birth_years="exact"` records `t`.

## Validation

`validation/yearly_mating.py` reproduces the prototype's checks and one demographic parameter
set against the prototype itself (`--prototype DIR`). `validation/yearly_mating_scale.py` runs a
population on a grid of demes at constant target size with age and location matching and a
relatedness penalty, and reports stability, cost and birth-year gaps between relatives.
Results of 2026-12-15 (one core each):

* **Yearly mating rate** (one year, no affinity): targets 0.05 to 0.7 are met by both samplers
  (for example 0.2: exact 0.197, candidates 0.203).
* **Neutral individual term**: with `gamma = beta rho` the mate correlation is the target (beta
  1: 0.622 and 0.621 for target 0.618; beta 2: 0.783 and 0.780 for 0.781) and the mating rate is
  flat in `z`. Product and kernel terms give other correlations and rates, as they should.
* **Cross-covariance target** `C = [[0.5, 0.2], [0.1, 0.3]]`: reproduced within simulation
  noise by both samplers.
* **Mated probability by year and full-sibling probability by spacing**: within 0.013 of the
  theory curve over 28 years, and within about 2 standard errors at every spacing. Expected
  offspring 5.48 against 5.48.
* **demog.py parameter set** (n = 6,000, 5 replicates, psgs against the prototype run on the same
  founders): offspring 5,008 vs 4,987, TFR 1.670 vs 1.662, full siblings per child 1.77 vs 1.75,
  half-sibling share 0.19 vs 0.19, ever mated 0.735 vs 0.731, two or more mates 0.206 vs 0.204,
  parents separated within 15 years 0.322 vs 0.321, re-mating within 5 years 0.415 vs 0.416,
  mates' age gap 2.01 (SD 3.01) vs 1.98 (2.98). The candidate sampler, more sweeps or more
  candidates move these by a few percent, about as much as the samplers differ among
  themselves.
* **Stability** (20,000 per generation, 10 generations, 20 x 20 grid): offspring per adult
  0.99 to 1.01 every generation under soft size regulation; fertility level, share ever mated
  (0.70 to 0.71), siblings and half siblings per child, mates' age gap and distance all stay
  level. With exact birth years the spread of birth years grows (8.0 to 13.7 years SD in 10
  generations, 18.4 in 30) and matching time grows with it; with the stationary default it holds
  (6.1 to 6.2 years SD from founders at 6.0).
* **Cost** (one core): 140 to 240 s per generation at 548,000 depending on the node (the same
  node gives the same time for every version and either birth-year setting), 1.7 to 2.2 GB
  peak; 55 to 60 s at 200,000 (0.8 GB); 5 to 6 s at 20,000. Almost all of it is matching;
  reproduction, including the size solve, is about 4%.
* **Cost in the UK setup** (2026-12-16, `validation/yearly_mating_profile.py`; the provisional
  UK fit's model with 7 km location matching on the map of `population:uk_1900_1970@5`,
  constant size; one dedicated Broadwell core at 2.1 GHz, wall within 1% of process time):
  5.2 s per generation at 20,000, 21.8 s at 74,000, 48.9 s at 150,000 and 95.4 s at 300,000;
  peak memory 0.33, 0.35, 0.50 and 0.78 GB. Each phase grows with a log-log slope of 1.04 to
  1.13 in size, and the total grows with a slope of 1.08. The extrapolation to 735,000 is about
  240 s per generation on such a core, and faster nodes are about 1.7 times quicker. The
  "6.7 times the time for 3.7 times the size" read earlier from the UK fit's `costs` stage came
  from wall times on a shared core. On a dedicated core the same runs (the reduced UK trajectory
  at scales 0.0272 and 0.1, per-generation inputs on) take 5.8 and 25.2 s per generation, 4.2
  times as long for 3.7 times the size. The generic setup above, timed on the same cores, takes
  8.2, 35.2, 79.4 and 166.8 s at 20,000, 74,000, 150,000 and 300,000 (0.29 to 0.96 GB), a
  slope of 1.12. Its kinship terms are 16% of the time, and reproduction, whose slope is about
  1.4 because of random access, is 7% at 300,000.

Birth-year gaps between relatives (generation 10 of the 20,000 runs; directed relations: mean
and SD of the younger member's year minus the older's; siblings and cousins: mean absolute gap
and the SD of the signed gap):

| relation | stationary, founders SD 6 | stationary, founders SD 10 | exact |
|---|---|---|---|
| mother-offspring | 28.9 (7.6), 1.3% below 14 y | 29.6 (6.3), 0% | 28.4 (6.1), 0% |
| father-offspring | 31.1 (7.3), 0.2% below 14 y | 32.0 (6.3), 0% | 30.8 (6.3), 0% |
| full siblings | 6.7 (8.2) | 6.8 (8.4) | 6.9 (8.4) |
| half siblings | 10.4 (11.7) | 11.2 (12.4) | 11.1 (12.3) |
| aunt or uncle to niece or nephew | 29.8 (8.7) | 30.7 (10.0) | 29.7 (10.4) |
| grandparent-grandchild | 59.8 (8.3) | 61.4 (8.6) | 59.3 (8.9) |
| first cousins | 7.0 (8.7) | 9.0 (11.3) | 9.7 (12.1) |

The stationary rule keeps parent-child gaps realistic only when the spread it holds is wider
than the spread of mothers' ages at birth: at a 6-year spread `s` falls to 0 to 0.3 and the
parent-child gaps widen, with 1 to 3% of mothers recorded under 14 years older than their child;
at 10 years `s` is about 0.88 and every gap is close to the exact mechanism's.
