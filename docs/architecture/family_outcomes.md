# Family-structure outcomes of mating

A mating model is fitted to, and tested on, what it produces: how many offspring people have and
by how many mates, how old parents are, how many siblings, half siblings, aunts and uncles and
cousins each person has, and how often parents separate. These outcomes are registered
quantities (`popstatgensim.quantities.family`, core in `popstatgensim.population.outcomes`), so
a statistic can be defined to match a published one exactly and read from every simulation in
the same way. Each needs only the pedigree (plus birth years or a mate-pair history where said),
never genotypes or phenotypes, and each is also a series over generations:

```python
from popstatgensim import quantities as Q

Q.measure(pop, "offspring_distribution(; sex=female)", on={"generation": "each"})
Q.measure(pop, "kin_counts(; classes=[full_siblings, cousins_any])", on={"generation": -1})
Q.measure(pop, "kin_counts(; among=cohort)", sc.cohort)          # relatives within a cohort
Q.evaluate(pop, None, [{"id": "sep15", "quantity": "parental_separation(; within=15)",
                        "on": {"generation": "each"}}])
```

`on: {"generation": "each"}` gives one value per generation (the outer index level
`generation`), which is how equilibrium (a stable value over generations) is checked and fitted.
Any option is a keyword (`sex=male`, `within=6`), and `component=` picks one output.

## Who the statistic is about

The **egos** are the members of the cohort the request is measured on: a whole generation, or a
recruited cohort.

* Statistics of **parents** (`offspring_distribution`, `parent_age`, `multi_mate_parents`,
  `mate_age_gap`, `remating`, `birth_interval`): the egos are the parents, and their offspring are counted
  wherever they are in the pedigree. In a series, generation `t` is the parents' generation;
  the latest generation has no offspring yet.
* Statistics of **offspring** (`sibship`, `kin_counts`, `parental_separation`, `sibling_gap`): the egos are
  the offspring, so generation `t + 1` holds the outcome of generation `t`'s mating.

## The statistics

| quantity | options (default) | outputs and exact definition |
|---|---|---|
| `offspring_distribution` | `sex` (female; male, all), `top` (4), `mated` (all; ever, once_intact), `first_union` (none; `[lo, hi]`), `first_union_age` (none; `[lo, hi]`), `until` (none) | `"0"`, ..., `"3"`, `"4+"`: share of egos of `sex` with that many offspring (all of their offspring in the pedigree); `mean`. With a mate-pair condition (below) also `ever_share`, `first_union_year`, `first_union_age` |
| `parent_age` | `sex` (female), `which` (first; all) | `mean`, `sd` of `birth_year[offspring] - birth_year[parent]`: `first`, one value per parent at the earliest birth (mean age at first offspring); `all`, one value per birth (mean age at childbearing) |
| `mate_age_gap` | `weight` (pair; offspring) | `mean`, `sd` of the father's age minus the mother's, over mate pairs with at least one offspring and at least one member among the egos: once per pair, or once per offspring |
| `multi_mate_parents` | `sex` (female) | over egos of `sex` with offspring: `share` with offspring by two or more mates (distinct known other parents; multi-partner fertility), `mean_mates` |
| `birth_interval` | `sex` (female), `order` (1) | `mean`, `sd` of the interval between the egos' `order`-th and next birth (by offspring birth year), one value per ego of `sex` with at least `order + 1` offspring; `order=1` is first to second birth |
| `sibship` | | over egos with both parents known (`mating_model` writeup, Section 1): `n`, `N_FS`, `N_MHS`, `N_PHS` (eq. sib-pairs: pairs within the egos), `fs_per`, `mhs_per`, `phs_per` (`2N/n`, siblings per offspring), `half_share`, `mu_N`, `V_N` (offspring per mate pair, eq. fs-per-offspring), `Q_m`, `Q_p` (eq. share-parent), `N_e = 4/(Q_m + Q_p)` (eq. Ne-sibship) |
| `sibling_gap` | `kind` (full; maternal_half, paternal_half, half) | `mean`, `sd` of the absolute birth-year gap between sibling pairs of `kind` with both members among the egos, one value per pair (jackknife over the first member's mother) |
| `kin_counts` | `classes` (all), `among` (population; cohort), `summary` (mean; share_any, share_none) | per class, the mean number of relatives per ego (or the share with at least one, or none); classes below |
| `parental_separation` | `within` (15) | `share` of egos (both parents known, parents' spell recorded) whose parents' mate pair separated `s` with `0 <= s - birth_year <= within` |
| `remating` | `within` (5), `max_age` (45; none), `sex` (female), `parents_only` (true) | `share` of separations of egos of `sex` (parents, aged under `max_age` at the separation) followed within `within` years by a mate pair with a different partner |

**Kin classes** (`population.outcomes.KIN_CLASSES`), from the relation enumerators of
`population.relatives` (the path rules of the `relative_covariance` writeup). Counts are of
distinct individuals; a relative in several classes counts once in each:

| class | relatives of the ego |
|---|---|
| `parents`, `offspring` | known mother and father; individuals the ego is a parent of |
| `full_siblings` | same mother and same father |
| `maternal_half_siblings`, `paternal_half_siblings` | same mother (father), other parents known and different |
| `half_siblings`, `siblings` | either kind of half sibling; full or half siblings |
| `grandparents`, `grandchildren` | two meioses up, down |
| `aunts_uncles`, `half_aunts_uncles`, `aunts_uncles_any` | full, half, either kind of sibling of a parent |
| `nieces_nephews` | offspring of a full sibling |
| `first_cousins`, `half_first_cousins`, `cousins_any` | a parent of each are full, half, either kind of siblings (`cousins_any`: share a grandparent and no parent) |
| `degree_1` | parents, offspring, full siblings |
| `degree_2` | grandparents, grandchildren, half siblings, aunts and uncles, nieces and nephews; not first degree |
| `degree_3` | great-grandparents and -grandchildren, first cousins, half aunts and uncles and half nieces and nephews, great-aunts and -uncles and grandnieces and -nephews; not closer |
| `degree_1to3` | relatives of degree 1 to 3 (each once) |

A relative is counted at the degree of its closest relationship in `degree_k`. Half first
cousins (kinship 1/32) are fourth degree and so not in `degree_3`. Relatives are counted in the
whole pedigree with `among=population` (as a population register counts them; there is no death
in the simulation, so these are ever-born relatives, while register counts are often of living
ones), or only among the cohort with `among=cohort` (as a biobank sees them).

## Offspring numbers among women who ever mated

`offspring_distribution` takes conditions on the egos' mate-pair history, for comparison with
statistics that exist only for married women (the 1946 Family Census, Glass and Grebenik 1954):

* `mated=ever`: egos with at least one spell in the mate-pair history. Childless pairs are in the
  history, so childlessness is the share of ever-mated women without offspring (the shares
  and `mean` are over those women). `ever_share` is the share of the egos' `sex` that ever mated.
* `mated=once_intact`: exactly one spell and no separation (the census's women married once with the
  marriage unbroken, as understood).
* `first_union=[lo, hi]`: the first spell formed in the calendar years `lo <= year < hi` (year of
  first marriage); `first_union_age=[lo, hi]`: aged `lo <= age < hi` at the first spell (age at
  marriage). Each implies `mated=ever`. The calendar is the history's (`birth_year_mating` when
  the population has it).
* `until=Y`: count only offspring born in year `Y` or earlier (births recorded by a census date), so
  an incomplete family reads as the census read it.

On the cohort of a whole generation this gives the series by generation (`on: {generation: each}`);
on a cohort of several generations the women are pooled by year of first mate pair, which is how a
marriage cohort crosses generations. A population without a history (the rounds model) gives "not
available" (NaN, `n_units = 0`) for any such condition. The check against the census is the
`famcensus` stage of `validation/mating_fit_uk/run.py` (README, "Family Census check").

## Standard errors

A mean or share over egos has a delete-one-group jackknife over the egos' birth families
(`se=jackknife`, the default; `se=none` turns it off; `mate_age_gap` groups by the mother).
Standard deviations carry no standard error. `sibship`'s counts and effective size are exact
properties of the egos (`se = 0`).

## Mate-pair histories, and what is not available

Separation and re-mating need to know when each mate pair formed and separated, which the
pedigree does not record. A mating model that does sets `pop.mate_history` to a
`population.MatePairHistory`: one row per spell of a mate pair, with columns `female`, `male`
(global indices), `formed` and `separated` (calendar years on the scale of the `birth_year`
attribute; `separated` is NaN when the pair did not separate while recorded). Childless pairs
are included; a pair that separates and forms again has one row per spell. A birth belongs to
its parents' latest spell formed at or before it (else their earliest spell;
`MatePairHistory.spell_of_birth`).

A population without a history (the rounds-based `mating.Mating`) gives `parental_separation`
and `remating` as "not available": a value of NaN (`None` in the record), `se_method="none"`
and `n_units = 0`, so a batch of requests still evaluates. `parent_age` and `mate_age_gap` need
birth years and raise `MissingDataError` without them.

## Cost

Everything is a group-by over the parent columns, except `kin_counts`, which lists the pairs of
each relation primitive (`population.relatives`) once for the whole pedigree and, with
`among=population`, every individual's counts once; both are kept in the context's
population-wide cache, so a series over generations, or several requests evaluated together
(`Q.evaluate`, or `context=`), pay for them once. On `simulation:ukb_like@5` at a 20,000 cohort
(8.1 million individuals over 11 generations, one core): `kin_counts` about 3 minutes the first
time in a context, every other statistic under 12 seconds for the whole series; peak memory 33
GB for the whole run, most of it the population itself.

## Edges of the pedigree

Relatives that need generations above or below the ego are missing near the pedigree's ends:
grandparents from generation 2 on, cousins and aunts and uncles from generation 2 on, and
`degree_2` and `degree_3`, which count descendants too, only in generations with two (three)
generations above and below. In `ukb_like` (11 generations) `degree_3` is stable in generations
3 to 7. Statistics of parents have no value in the latest generation (no offspring yet).

## ukb_like (version 5) at equilibrium

For orientation, the values on `simulation:ukb_like@5` (constant size, rounds-based mating);
they are stable over the interior generations. Offspring per woman: 0, 20%; 1, 21%; 2, 27%;
3, 16%; 4+, 15%. Mothers' age at first offspring 26.0 (SD 5.8), at all births 28.0; mates'
age gap 3.0 years (SD 4.1); 1.6% of parents have offspring by two or more mates. Per person in
the pedigree: 2.36 full siblings, 0.08 maternal and 0.08 paternal half siblings, 5.0 aunts and
uncles, 10.0 cousins (9.4 full first cousins). Sibship effective size about 0.82 times the
generation's size. Separation and re-mating: not available.

## Tests

`tests/quantities/test_family_outcomes.py` checks every kin class against a brute-force count
over all ordered pairs of small random pedigrees with half siblings, missing fathers and loops
(whole pedigree and a cohort), the sibling-pair counts and `N_e` against pair-by-pair counts and
the writeup's identity `2 N_FS / n = mu_N - 1 + V_N / mu_N`, the parent statistics against
direct computation, and separation and re-mating on a hand-made history.
