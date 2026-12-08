# Ascertainment: the stage language for how a sample is drawn

`cohort.ascertainment` is the one way to say how a cohort is drawn from a population. A design
(`Ascertainment`) is an ordered list of **stages**. Each stage says who is at risk, gives each of
them a propensity, and draws. Everything popstatgensim could do before is a preset of it:
`SamplingDesign` and its presets compile to a design (`SamplingDesign.to_ascertainment`), and
`Cohort.ascertain` is a one-stage design. Under the same seed they draw the members they drew
before the stage language.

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
`notes/ascertainment_design.md` of the coordination layer (sections 1, 2 and 10). Shared
effects by group, rounds of referral, whole-unit draws, the full record and card, and
calibration of any knob are later steps of that plan (`shared:` is not part of the language
yet).

## The pieces

| piece | forms | notes |
|---|---|---|
| `at_risk` | `stage` (passed one of these earlier stages); `relative_of` + `relations` (has a relative of these kinds who passed one of them); `not_in` (passed none of them; default: the `relative_of` stages); `birth_year: [first, last]` (`floor` of the birth year, inclusive, either end null; leaves out people without one); `generation` (negative: from the latest); `deme`; `sex`; `attribute: {name: [low, high]}`; `unrelated: {max_kinship, base_generation}`; `with_parents: true` | all given filters intersect; `unrelated` and `with_parents` apply last, as `Cohort.unrelated` and `Cohort.with_parents` do |
| `link` | `logit` (default), `probit`, `log` (probability `min(1, exp(eta))`), `identity` (terms are probabilities, clipped to [0, 1]), `noisy_or` | `noisy_or`: each relative included brings the person in independently with its `prob`: `p = 1 - (1 - base) prod (1 - prob)^h` |
| `base` | `rate` (the intercept is solved so that the stage's mean propensity over its at-risk set in the realized population is the rate); `value` (the intercept; under `noisy_or` the chance of passing without any referral); `by` + `table` (a rate per level, solved within each level; levels not in the table get 0) | the rate is the stage's rate before referral terms (below) |
| own-variable terms | `on:` `birth_year`, `sex`, `deme` (or `community`), `generation`, `trait` (`name`, optional `component`: a genetic value is a component), `ancestry` (`name` = the deme of `ancestry_<deme>`), `attribute` (`name`), or any attribute's name; forms `slope` (+ `center`), `levels` (`{female: 0.24}`, codes as strings), `curve` (points `[x, effect]`, linear between, flat beyond), `match` | |
| `match` | `quantiles` (equally spaced quantiles, ends included, of an integer-valued variable such as birth year; uniform between them) or `table` (a share per level) | makes the included people's distribution of the variable equal the target, in expectation. Under `log` with no other term it is one step (the legacy `year_quantiles`); otherwise the factors are raked. A rate that the target cannot meet (some bin would need more people than it has at risk) is refused |
| `values` | one value per person of the universe, in its order | a probability under `identity` (this is `Cohort.ascertain(prob)`), an effect otherwise |
| `relatives_in` | `relation` (one or a list of `parents`, `children`, `parent_offspring`, `full_siblings`, `mates`), `prob` (with `noisy_or`) or `log_odds` (other links: the term is `log_odds * h`), `of` (stages whose members count; default the stage's `relative_of`; may name the stage itself) | parents are counted for people whose two parents are recorded; full siblings share both parents; mates are partners in any union. Half-siblings, degree-d relatives and rounds come later |
| `draw` | `independent` (default), `{n: k}`, `{by: <variable>, quota: {level: k}}` | |
| `sample` | the stages whose union is the cohort (default: the last stage) | `SampledCohort.enriched` marks members not included by the first of them |

A stage with no `base`, no terms and no `draw` is a **filter**: everyone at risk passes.

New kinds of terms subclass `ascertainment.Term` with a `kind` and implement `eta(ctx)`, the
contribution of each person at risk on the link's scale; `ctx.idx` are their global indices and
`ctx.variable(on, name, component)` reads their variables. This is the hook for the `reach` term
of UK Biobank-like version 3 (distance from a person's position or deme to the assessment
centers), which needs nothing else from the engine. Shared effects (`shared:`) will be a field of
the stage.

## Random numbers: per person, or the legacy order

A design's `uniforms` field says how the random numbers are drawn.

- **`per_person`** (the default for every new design). Each person has one uniform number per
  stage, a function of the seed, the person's global index and the stage's name only, never of
  array positions or the order of stages. A person is included when their number falls below
  their propensity. Raising a rate then only adds people, adding a stage leaves the others'
  draws unchanged, the same person keeps their number when a design is run on a cohort, and two
  designs can be compared on the same people. Calibration needs this: the statistics are smooth
  functions of the knobs for a fixed seed. **UK Biobank-like version 3 will use per-person
  numbers.**
- **`at_risk`** (legacy). One number per person at risk, in index order, per stage, from the
  stream named by the design's `stream` and the stage's `stream_key`. This mode exists only so
  that the presets re-expressed from `SamplingDesign` (`sparse_window`, `sparse_all_ages`,
  `dense`, `ukb_like_families`, `ukb_like_families_v2`, and every `SamplingDesign`) draw the
  members they drew before the stage language. Under it a small change of a knob reshuffles
  every later draw, because who is at risk moves with the knobs. So `calibrate_design` (and the
  stress designs to come) refuse it through `ascertainment.require_per_person`. Pass
  `SamplingDesign(..., uniforms="per_person")` or `design.replace(uniforms="per_person")` for the
  same design with per-person numbers; it draws different members.

The result records the mode (`AscertainmentResult.uniforms`) and the seed.

**Legacy cap.** The legacy `SamplingDesign` capped `fraction * weight` at 1 without re-solving the
rate when `year_quantiles` made a weight large. The stage language solves the rate on the
at-risk set instead. A compiled `SamplingDesign` whose cap would be reached is refused with an
error rather than silently drawing a different cohort. (With a match alone, reaching the cap
means the target is out of reach at that rate, which per-person designs refuse too.)

## Exact n

`draw: {n: k}` ranks the people at risk by the key `u^(1/p)`, with `u` their number and `p` their
propensity, and takes the `k` largest. This is successive sampling: it ranks people as the
independent draw does, and `k` grows by adding people. The inclusion probability is not
`k p / sum(p)` when `k` is a large share of those at risk, so the result keeps the propensity
(`keep_propensity=True`) and the rule (`"exact_n"`), never that ratio. Realized inclusion
probabilities have to be estimated by redrawing. The legacy mode keeps the legacy draw
(`Generator.choice` without replacement).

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
| presets `sparse_window`, `sparse_all_ages`, `dense`, `ukb_like_families`, `ukb_like_families_v2` | `Ascertainment.preset(name)`; legacy numbers, stream `"sampling"`, keys 0, 1, 2 |

The study spec's cohorts (`study.spec.CohortSpec`) still take a probability for `ascertain`;
taking a design there comes with the cohort record.

**The same members.** `tests/cohort/test_ascertainment.py` draws every preset, and variants
(exact n with and without `year_quantiles`, siblings only, mates only, `enrich`, a narrow window),
on UK Biobank-like version 1 and 2 populations under three seeds, and compares the members and
`enriched` with the code as it was before (kept verbatim in `tests/helpers/legacy_sampling.py`).
They are identical. The arithmetic was kept so they are identical to the last bit, not only
close: the match weights are normalized as before, and the `noisy_or` product multiplies in the
same order.
