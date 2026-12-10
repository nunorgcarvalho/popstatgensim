# Ascertainment: the stage language for how a sample is drawn

`cohort.ascertainment` is the one way to say how a cohort is drawn from a population. A design
(`Ascertainment`) is an ordered list of **stages**. Each stage says who is at risk, gives each of
them a propensity, and draws. Everything popstatgensim could do before is a preset of it:
`SamplingDesign` and its presets compile to a design (`SamplingDesign.to_ascertainment`), and
`Cohort.ascertain` is a one-stage design. They draw from the same distributions as before;
under a given seed their members differ from those drawn before the stage language, because the
random numbers are now fixed per person (below).

```python
from popstatgensim.cohort import Ascertainment, ascertain, sample_cohort

design = Ascertainment.from_yaml("""
ascertainment:
  name: example
  stages:
    - name: eligible                       # a filter: no randomness
      at_risk: {birth_year: [1937, 1970]}
    - name: take_part
      at_risk: {stage: eligible}
      link: logit
      base: {rate: 0.05}                   # the intercept is solved so that 5% take part
      terms:
        - {on: birth_year, match: {quantiles: [1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971]}}
        - {on: sex, levels: {female: 0.24}}
        - {on: trait, name: edu, slope: 0.3}
    - name: referred                       # one member brings another
      at_risk: {stage: eligible, relative_of: take_part, relations: [full_siblings, parent_offspring, mates]}
      link: noisy_or
      terms:
        - {on: relatives_in, relation: full_siblings, prob: 0.0054}
        - {on: relatives_in, relation: parent_offspring, prob: 0.016}
        - {on: relatives_in, relation: mates, prob: 0.29, of: [take_part, referred]}
  sample: [take_part, referred]
""")
sc = sample_cohort(pop, design, seed=1)   # SampledCohort: .cohort, .enriched, .result
res = sc.result                           # AscertainmentResult: per-stage at_risk, passed, rule
res.counts()                              # {"eligible": {"at_risk": ..., "passed": ...}, ...}
ascertain(pop, design, seed=1)            # the engine itself, returning the result
pop.cohort(idx=...).ascertain(design)     # a design run on a cohort as its universe
```

The design is a `Spec`: it is validated, written as a dict or YAML, round-tripped through
`to_dict` / `from_dict`, and `design.digest()` is its SHA-256 provenance key. The design is
`notes/ascertainment_design.md` of the coordination layer (sections 1, 2 and 10). Calibration of
any knob is a later step of that plan.

## The pieces

| piece | forms | notes |
|---|---|---|
| `at_risk` | `stage` (passed one of these earlier stages); `relative_of` + `relations` (has a relative of these kinds who passed one of them); `not_in` (passed none of them; default: the `relative_of` stages); `birth_year: [first, last]` (`floor` of the birth year, inclusive, either end null; leaves out people without one); `generation` (negative: from the latest); `deme`; `sex`; `attribute: {name: [low, high]}`; `unrelated: {max_kinship, base_generation}`; `with_parents: true` | all given filters intersect; `unrelated` and `with_parents` apply last, as `Cohort.unrelated` and `Cohort.with_parents` do |
| `link` | `logit` (default), `probit`, `log` (probability `min(1, exp(eta))`), `identity` (terms are probabilities, clipped to [0, 1]), `noisy_or` | `noisy_or`: each relative included brings the person in independently with its `prob`: `p = 1 - (1 - base) prod (1 - prob)^h` |
| `base` | `rate` (the intercept is solved so that the stage's mean propensity over its at-risk set in the realized population is the rate); `value` (the intercept; under `noisy_or` the chance of passing without any referral); `by` + `table` (a rate per level, solved within each level; levels not in the table get 0) | the rate is the stage's rate before referral terms (below) |
| own-variable terms | `on:` `birth_year`, `sex`, `deme` (or `community`), `generation`, `trait` (`name`, optional `component`: a genetic value is a component), `ancestry` (`name` = the deme of `ancestry_<deme>`), `attribute` (`name`), or any attribute's name; forms `slope` (+ `center`), `levels` (`{female: 0.24}`, codes as strings), `curve` (points `[x, effect]`, linear between, flat beyond), `match` | |
| `match` | `quantiles` (equally spaced quantiles, ends included, of an integer-valued variable such as birth year; uniform between them) or `table` (a share per level) | makes the included people's distribution of the variable equal the target, in expectation. Under `log` with no other term it is one step (what `SamplingDesign.year_quantiles` does); otherwise the factors are raked. A rate that the target cannot meet (some bin would need more people than it has at risk) is refused |
| `values` | one value per person of the universe, in its order | a probability under `identity` (this is `Cohort.ascertain(prob)`), an effect otherwise |
| `relatives_in` | `relation` (one or a list of `parents`, `children`, `parent_offspring`, `full_siblings`, `half_siblings`, `maternal_half_siblings`, `paternal_half_siblings`, `mates`, `twins` (the co-twin; `mz_twins` identical, `dz_twins` fraternal only; see `mating.Twins`), `degree_<d>`, or a pair relation: `grandparent_grandchild`, `avuncular`, `half_avuncular`, `first_cousins`, `half_first_cousins`, `first_cousins_once_removed`, `second_cousins`, `step_siblings`, `parents_of_mates`), `prob` (with `noisy_or`) or `log_odds` (other links: the term is `log_odds * h`), `of` (stages whose members count; default the stage's `relative_of`; may name the stage itself) | parents are counted for people whose two parents are recorded; full siblings share both parents; mates are partners in any union; half siblings share exactly one parent (both couples recorded); `degree_<d>` (d from 1 to 6) is everyone with pedigree kinship at least `2^-(d+1)` through common ancestors within `d + 1` generations of the younger of the two (see Degree relations), so `degree_2` adds grandparents, grandchildren, half siblings, aunts, uncles, nieces and nephews (by kinship, so a few inbred pairs also reach `degree_1`); a pair relation counts both roles of an ordered relation (`avuncular` counts a person's nieces and nephews and their aunts and uncles). The engine counts these among the design's universe |
| `draw` | `independent` (default), `{n: k}`, `{by: <variable>, quota: {level: k}}`, `{units: <grouping>}` or `{units: <grouping>, n: k}` | whole units: see Whole-unit draws |
| `rounds` | an integer on a referral stage | repeat the stage in waves: see Rounds |
| `sample` | the stages whose union is the cohort (default: the last stage) | `SampledCohort.enriched` marks members not included by the first of them |

A stage with no `base`, no terms and no `draw` is a **filter**: everyone at risk passes.

New kinds of terms subclass `ascertainment.Term` with a `kind` and implement `eta(ctx)`, the
contribution of each person at risk on the link's scale; `ctx.idx` are their global indices and
`ctx.variable(on, name, component)` reads their variables. This is the hook for the `reach` term
of UK Biobank-like version 3 (distance from a person's position or deme to the assessment
centers), which needs nothing else from the engine. Shared effects are a `Term` kind too
(`Shared`, kind `shared`), but are written under the stage's `shared:` (next section).

## Shared effects and group-level tables

A stage's `shared:` adds, for each effect, one normal value per group to the linear predictor of
every member at risk. This is how couples, families and communities register together, and how
a heritable liability to take part is written.

```yaml
ascertainment:
  name: family_participation
  groups:                                  # group-level tables: grouping -> variable -> level
    community:
      cohesion: {0: 0.2, 1: 1.5, 2: 0.6}
      reach_share: {0: 0.4, 1: 0.1, 2: 0.3}
  stages:
    - name: reach
      base: {by: community, table: reach_share}     # a rate per community, from the table
    - name: take_part
      at_risk: {stage: reach}
      base: {rate: 0.05}
      terms:
        - {on: community.cohesion, slope: 0.2}      # a term on a group-level variable
      shared:
        - {by: couple, sd: 1.8}
        - {by: sibship, sd: 0.5}
        - {by: nuclear_family, sd: {base: 0.3, on: community.cohesion, slope: 0.8}}
        - {by: community, sd: 0.4}
        - {by: [nuclear_family, community], sd: 0.7}   # families take part together where they live together
        - {by: kinship, variance: 0.10, name: liability}
    - name: second_wave
      at_risk: {stage: reach, not_in: take_part}
      base: {rate: 0.01}
      shared:
        - {by: kinship, variance: 0.10, name: liability}   # the same values as in take_part
```

| piece | forms | notes |
|---|---|---|
| `by` | `couple` (the partners of a union), `sibship` (children of the same two parents), `nuclear_family` (a couple and their children), `community` or `deme`, `kinship`, or the name of an integer-coded attribute; or two of these at once, `[g1, g2]` (not `kinship`) | `household` is not supported yet. Two groupings: see Two groupings at once |
| spread | `sd: <number>`, `variance: <number>`, or `sd: {base, on, slope}` / `sd: {base, on, levels}` | a spread is evaluated per person, on the person's own value of `on`: a variable of the person, or `<grouping>.<variable>` from `groups`, which names the grouping whose table it reads (also under two groupings, where it is never implied by `by`). A spread negative or undefined for someone at risk is refused |
| `name` | keys the effect's random numbers; default `<stage>.<by>` (two groupings: `<stage>.<g1>×<g2>`, the two sorted) | two effects with one name (in different stages, by the same grouping) share their values |
| `base_generation`, `inbreeding` | options of `by: kinship` | as in `Pedigree.kinship`; `inbreeding: false` skips computing the parents' inbreeding |
| `groups` | grouping (`community`, `deme` or an integer-coded attribute) -> variable -> level -> value | read by terms and spreads as `<grouping>.<variable>`, and by `base: {by, table: <variable>}`. Part of the design, so of its digest. A person whose level is not in a table gets an undefined value, which is refused |

Shared effects take the `logit`, `probit` and `log` links. They enter the linear predictor before
the intercept is solved, so `base: {rate}` is still the stage's marginal rate, given the realized
effects.

**Several groups of a kind.** A person in several groups of the kind (a parent of children by two
partners; anyone with a family of origin and a family of their own, under `nuclear_family`) gets
the sum of those groups' values over the square root of their number. Every person's effect has
the same spread, and two people who share one group, out of k and k' groups each, are correlated
`1 / sqrt(k k')`. A person in no group of the kind (no union, unknown parents, a missing
attribute) gets a group of their own.

A shared effect's `sd` is each person's total spread, not the spread of one group's value. When a
person is in k groups of one kind, two people who share one group are correlated `1/sqrt(k k')`,
so a within-family correlation is fitted to targets, not read off `sd`.

Shared effects need a `logit`, `probit` or `log` link, so a `noisy_or` stage cannot carry one. A
design that wants a family effect alongside referral uses two stages: a family-effect stage on
the logit link and a `noisy_or` referral stage after it (or a referral term with `log_odds` in
the logit stage).

**Two groupings at once.** `by: [g1, g2]` crosses two groupings: a group is a pair of one `g1`
group and one `g2` group, so two people share a value only when they share both. Under
`[nuclear_family, community]` a parent and child share their family's value only while they live
in the same community: the effect raises the chance that relatives take part together where they
live together, and so the share of sampled relative pairs at one community, which a family
effect alone does not move (it raises the chance that both are in wherever they live). A person's
crossed groups are every pair of one of their `g1` groups and one of their `g2` groups, with a
group of their own standing in for a grouping they have none of, and the sum over the square root
of their number applies as above. With one community per person, two relatives in the same
community are correlated exactly as under `nuclear_family` alone, and two in different
communities are uncorrelated. Any two groupings but `kinship` can be crossed, and they must
differ (`community` and `deme` are one grouping). The order does not matter:
the two names are sorted when the design is built, so `[community, nuclear_family]` and
`[nuclear_family, community]` are one effect (same group ids, random numbers, values, record, card
and digest). The sorted label `g1×g2` names the effect (`<stage>.community×nuclear_family` by
default; an explicit `name` is used as written) and appears in the record and the card. A
one-element list is the grouping itself, with the same values and digest.

**Kinship.** `by: kinship` is simulated down the pedigree like a polygenic value: founders (unknown
parents, or at or before `base_generation`) draw a standard normal; a child takes the mean of its
parents' values plus a Mendelian deviation of variance `(1 - (F_mother + F_father)/2) / 2`. The
covariance of two people's values is then `2 phi` times the variance (`1 + F` on the diagonal).
The cost is one pass over the population plus the parents' inbreeding.

**Random numbers.** A group's value is a function of the seed, the design's stream, the effect's
name and the group's id only: a deme, an attribute value, the two parents of a couple, sibship or
family, or the person; under two groupings, the pair of the two ids. It does not depend on array positions or on who is at risk, so adding a
term or a stage leaves every other draw unchanged, and a cohort's people keep their values
(`Cohort.ascertain`). `shared_effects(pop, design, seed=...)` returns the standardized values of
every effect of a design for everyone, as the engine draws them. The record and the card list a
stage's shared effects as `shared:<grouping>` (two groupings: `shared:community×nuclear_family`)
next to its terms.

## Random numbers: one per person and stage

Each person has one uniform number per stage, a function of the seed, the person's global index
and the stage's name only, never of array positions or the order of stages. A person is included
when their number falls below their propensity. So:

- raising a rate only adds people, and a stage's draw moves smoothly with its knobs, which is what
  calibration needs (`calibrate_design` evaluates every step on the same seeds: common random
  numbers);
- adding or removing a stage leaves the other stages' draws unchanged;
- a person keeps their number when a design is run on a cohort (`Cohort.ascertain`), so the same
  person is drawn or not in every cohort they belong to;
- two designs can be compared on the same people.

UK Biobank-like version 3 will use these numbers like every other design. The result records them
(`AscertainmentResult.uniforms` is `"per_person"`) with the seed.

**Changed members.** Before the stage language each stage numbered only the people at risk, in
index order, so a small change of a knob reshuffled every later draw. Because the numbers are now
fixed per person, the members of every preset under a given seed differ from those drawn before
(same design, same distribution). `tests/cohort/test_ascertainment.py` checks that the engine, given the old order
of numbers, draws exactly the old members for every preset and variant, on UK Biobank-like
version 1 and 2 populations; that order is not part of the API.

**Rates and caps.** `base: {rate}` is solved on the stage's at-risk set in the realized
population. The sampling before the stage language capped `fraction * weight` at 1 without
re-solving when `year_quantiles` made a weight large; with a match alone that cap is reached only
when the target distribution cannot be met at that rate, which is now refused.

## Exact n

`draw: {n: k}` ranks the people at risk by the key `u^(1/p)`, with `u` their number and `p` their
propensity, and takes the `k` largest. This is successive sampling: it ranks people as the
independent draw does, and `k` grows by adding people. The inclusion probability is not
`k p / sum(p)` when `k` is a large share of those at risk, so the result keeps the propensity
(`keep_propensity=True`) and the rule (`"exact_n"`), never that ratio. Realized inclusion
probabilities have to be estimated by redrawing. Under the `log` link the ranking uses the
propensity before the cap at 1.

## Referral

A `relatives_in` term counts relatives included in the stages of `of`. When those are earlier
stages, everyone at risk is evaluated at once against their final membership. When `of` names the
stage itself (one member brings another in the same step), the stage runs two passes:

1. a first pass without the referral terms (the intercept and match factors are solved here);
2. one second pass over everyone at risk at once, with the same numbers, the same intercept and
   the referral terms added, counting relatives included in the first pass.

The result does not depend on any visiting order. With nonnegative referral terms, the second
pass can only add people. A self-referring stage draws independently (no `draw:`). Referral
terms never enter the solved intercept, so `base: {rate}` is the stage's rate before referral.

## Today's machinery as presets

| before | in the language |
|---|---|
| `SamplingDesign.birth_window` | filter stage `eligible` with `birth_year: [first, last]` (`[null, null]` without a window: everyone with a birth year) |
| `fraction` | stage `base`, `link: log`, `base: {rate: fraction}` |
| `n` | stage `base`, `draw: {n}` (no base) |
| `year_quantiles` | a `match` term on `birth_year` in stage `base` |
| `enrich`, `enrich_siblings`, `enrich_parent_offspring` | stage `relatives`: `noisy_or`, at risk `relative_of: base`, `relations: [parent_offspring, full_siblings]`, one term per relation |
| `enrich_mates` | stage `mates`: `noisy_or` on `mates`, `relative_of: [base, relatives]` |
| `SampledCohort.enriched` | included by a stage other than the first of `sample` (`result.included_by`) |
| `Cohort.ascertain(prob)` | one stage, `link: identity`, a `values` term; `Cohort.ascertain(design)` runs any design on the cohort |
| `Cohort.unrelated`, `with_parents`, generations | `at_risk` filters (`unrelated`, `with_parents`, `generation`) |
| presets `sparse_window`, `sparse_all_ages`, `dense` | `Ascertainment.preset(name)`; the UK Biobank-like designs are ascertainment profiles, `ascertainment:ukb_like@1..3` (`popstatgensim.profiles`) |

The study spec's cohorts (`study.spec.CohortSpec`) still take a probability for `ascertain`;
taking a design there comes with the cohort record.

**The same draws as before, in distribution.** The compiled presets are the old code's draws
step for step: given the old order of random numbers, they reproduce the old members exactly,
for every preset and variant (exact n with and without `year_quantiles`, siblings only, mates
only, `enrich`, a narrow window), on UK Biobank-like version 1 and 2 populations under three
seeds (the old code is kept verbatim in `tests/helpers/legacy_sampling.py`). With per-person
numbers the members change and the distributions do not; the test checks the base draw's size
against its binomial law and against the old code.

## The record and the card

What a run records about how its sample was drawn is an `AscertainmentRecord`
(`cohort.ascertainment_record`), made by `result.to_record(pop)` or, for a `SampledCohort`,
`sc.ascertainment_record()`. It holds counts and plain values only:

| field of `record.info` | content |
|---|---|
| `schema`, `design`, `digest`, `seed`, `stream`, `uniforms` | the design as a dict, its SHA-256 digest, the seed and stream, and `per_person` (or the deprecated `at_risk`) |
| `universe_size`, `n_members`, `sample` | sizes and the stages whose union is the cohort |
| `stages` | per stage in design order: `name`, `rule`, `link`, `terms` (the `kind` of each term, so new kinds appear unchanged), `at_risk`, `passed`, `intercept` (solved, on the link's scale; by level under `base.table`), `mean_propensity`, `expected_passed` (None for exact n and quota) |
| `enrichment` | members by the stage that first included them, and the number not included by the first sample stage |
| `composition` (given `pop`) | at risk at the first sample stage and members, by sex, community and 5-year birth-year bin, and members with a member relative of each kind |

`sc.save(path)` writes the record, the members and the stage that first included each to an
`.npz` (`SampledCohort.load(path, pop)` and `cohort.records.load(path)` read it back);
`person=True` adds population-sized arrays (last stage passed, the including stage, each drawing
stage's propensity where it was kept), only on request. `record.card()` (also `sc.card()`) is the
ascertainment card, a short markdown summary of the design and its realized counts. Neither the
card nor the JSON holds an individual's index.

The card of section 5.1 of the design is larger (rates by community, pair excess by relationship,
selection on each trait, the ten named statements). Those lines belong to the deferred inference
work (section 8.1 of the design); the record is the framework they will read from.

## Degree relations

`degree_<d>` is pedigree kinship at least `2^-(d+1)`, the analog of how real data name degrees
from estimated kinship. The kinship counts only **common ancestors within `d + 1` generations of the
younger member of the pair**: it is `Pedigree.kinship` with the base generation set, per pair, to
`max(generation of the two) - (d + 1)`, so everyone of that generation or earlier counts as an
unrelated, non-inbred founder (`Pedigree.kinship_within`, `Pedigree.kinship_matrix_within`).
Generations are the pedigree's labels; with overlapping generations a parent may be more than one
label up, so the window holds at most `d + 1` steps of ancestry.

Every relationship of degree `d` or closer through one line has its common ancestors inside the
window (a direct ancestor `d` generations up; the shared grandparents of first cousins; and so on),
and so has the same kinship as with the whole pedigree, unless the pair is also related through
other lines. The result differs from full kinship only for **pairs related through several remote
lines**: what they share through ancestors outside the window is left out. Two consequences: a pair
whose kinship reaches `2^-(d+1)` only by summing remote lines (for example, a grandparent who is
also a great-grandparent twice over, in a small inbred population) is not counted; and an
ancestor's inbreeding through lines outside the window does not raise the kinship of its
descendants. In a large population with few related couples neither is common; on a pedigree whose
founders are within `d + 1` generations of everyone, the two definitions agree exactly.

The bound makes the work per person independent of the size of the pedigree: each person is traced
at most `d + 1` generations up (at most `2^(d+2) - 1` ancestors). The engine also computes only what
a stage uses: the rows of the people at risk (for `at_risk.relative_of`, the people still eligible
after the other filters) against the columns of the members of the stages named. Without the bound,
a universe that includes the first generations was traced from the founders and its whole
universe-by-universe kinship matrix was built, which at UK Biobank-like scale (about 6 million
people over ten generations) does not fit in memory.

## Rounds

`rounds: k` on a stage repeats it in k waves, which is snowball recruitment: a participant brings
a relative, who brings another. The stage's own name in `at_risk.relative_of`, in a term's `of`
or in `stage` means the members of the earlier rounds.

```yaml
- name: referred
  link: noisy_or
  rounds: 3
  at_risk: {relative_of: [take_part, referred], relations: [parent_offspring, full_siblings]}
  terms:
    - {on: relatives_in, relation: parent_offspring, prob: 0.2, of: [take_part, referred]}
    - {on: relatives_in, relation: full_siblings, prob: 0.1, of: [take_part, referred]}
```

Round `r` is the stage once, with everyone at risk evaluated at once against the membership at the
start of the round, so the order of people never matters (the two passes of the previous section
are for a stage without `rounds`). A person passes at most once, so those already in are not at
risk again. Random numbers: round 1 uses the stage's own numbers, round `r > 1` numbers keyed
by (seed, person, stage, round), so adding a round leaves the earlier rounds as they were, and a
stage with `rounds: 1` equals the same stage without it (apart from the two passes). A round
that finds nobody at risk ends the cascade, and later rounds are empty. A stage with rounds draws
independently or by units, never an exact n; shared effects keep the same values in every round.

A `base: {rate}` is solved in each round on that round's at-risk set, before the referral terms;
use `base: {value}` (or none, under `noisy_or`) when the same chance should apply to every round.
The result has `round_of[stage]` (the round each person passed, 0 for none), the record lists
every round's at-risk and passed counts, intercept and expected number, and the card has a
table "Rounds of <stage>".

## Whole-unit draws

`draw: {units: <grouping>}` draws groups instead of people: a chosen group takes in every member at
risk, so whole sibships, couples or families come in together (a family study). The grouping is
`couple`, `sibship`, `nuclear_family`, `community`, `deme` or an integer-coded attribute (not
`kinship`; `household` is not supported yet).

```yaml
- name: family_study
  base: {rate: 0.02}                     # the rate of families, not of people
  terms: [{on: sex, levels: {female: 0.3}}]
  shared: [{by: nuclear_family, sd: 1.0}]
  draw: {units: nuclear_family}          # or {units: nuclear_family, n: 500} for exactly 500
```

The groups are those among the people at risk. A person in several groups of the kind (a family
of origin and one they started, under `nuclear_family`; several unions, under `couple`) is in
when any of them is chosen; a person in none is a group of their own. A group's linear predictor
is the mean of its members', so terms on people and shared effects work as before, and `base:
{rate}` is solved so that the mean propensity of the groups is that rate. Each group's random
number is keyed by (seed, stage, group id), never by position, so the draw does not depend on
the order of people or on other stages. With `n`, exactly `n` groups are chosen by the ranking
of Exact n. The propensity kept with `keep_propensity` and recorded as the mean is each person's
chance that one of their groups is chosen. A whole-unit draw needs a link with a linear predictor
(not `noisy_or`), and takes no `match` terms, no `base: {by, table}` and no `quota`. The record
gives the rule (`units`, or `units_exact_n`), the grouping, the number of groups at risk and the
number chosen, and the card has a section "Whole-unit draws".


## In a study spec, and in exports

`cohorts.<name>.ascertain` of a study spec takes a probability (one stage, as before), a design
inline (dict or YAML text), or a preset name:

```yaml
cohorts:
  latest: {generations: [-1]}
  volunteers:
    from: latest
    seed_key: 3
    ascertain:
      name: volunteers
      stages:
        - {name: base, link: logit, base: {rate: 0.2}}
        - name: kin
          link: noisy_or
          at_risk: {not_in: [base], relative_of: base, relations: [full_siblings]}
          terms: [{kind: relatives_in, relation: full_siblings, prob: 0.5}]
      sample: [base, kin]
exports:
  - {cohort: volunteers, options: {genotype_format: bed, person: true}}
```

The spec keeps the design as its canonical dict (a preset name is expanded), so the study's digest
changes when the design changes and not when its spelling does; a spec without a design keeps the
digest it always had. The cohort the run builds carries the record (`cohort.ascertainment`; a
later `with_parents` or `n` step lists itself under `then`, and a cohort derived by `subset`,
`where` or `sample` has none).

Exports write the record next to the cohort, counts only: `export_cohort` into the truth sidecar
(`ascertainment.json` and the card `ascertainment.md`, both in `export.json`'s file list),
`export_bundle` into the bundle (same names, `bundle.json` gets the design's digest under
`ascertainment`), `StudyResult.write` into `ascertainment/<cohort>.json` and `.md`. With
`person=True`, where the export already writes per-sample files, the truth `samples.tsv` of
`export_cohort` gets the column `ascertained_by` and the bundle gets `ascertainment.tsv`
(`FID IID ascertained_by`): the stage that included each sample, only while the cohort's members are
those of the draw. A cohort with no record writes nothing.

**Status of the method-by-assumption analysis.** The table of which method relies on which sampling
assumption (`notes/ascertainment_design.md`, section 3.2 in thesisMgr) is the designer's analysis from
the methods' designs. No simulation has tested it; it stays untested until the F-3 benchmark matrix runs.
