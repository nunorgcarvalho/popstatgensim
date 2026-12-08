# A UK Biobank-like cohort: family structure fitted to UK Biobank's

`cohort.ukb_like_cohort` simulates a population and recruits a cohort whose relatives occur at
UK Biobank's rates per participant: related pairs up to third degree, full-sibling groups, and
families by number of genotyped parents. Use it when an analysis needs UK Biobank's numbers of
relatives (effective sample sizes of family designs, imputation of parental genotypes, relative
pruning) at a smaller size.

```python
from popstatgensim.cohort import ukb_like_cohort, family_structure

sc = ukb_like_cohort(20_000, seed=1)       # population + recruitment; sc.cohort is the Cohort
fs = family_structure(sc.cohort)           # pairs, sibling groups, families (KING classes)
print(fs.compare())                        # beside UK Biobank, per 10,000 and at 487,661
```

`ukb_like_cohort(n, seed=, genome=, traits=, ...)` passes its keyword arguments to
`ukb_like_population`, which builds the `Population` (pass `traits=` for phenotypes,
`genome=` for the map; default `GenomeMap.human_like(10_000)`). To recruit from a population
you built yourself with the same recipe, use `ukb_like_cohort(pop=pop)` or
`sample_cohort(pop, "ukb_like_families")`. The population's size is
`n / UKB_LIKE["yield"]` per generation (yield 0.040; cohorts come out about 1-2% under `n`).
Cost at 20,000: about 2.5 minutes and 24 GB on one core (11 generations of 500,000; peak RSS
of `validation/ukb_family_structure.py` with 4 replicates); at 60,000, 11 minutes and 39 GB.

Rates per participant do not depend on the cohort's size (they depend on the fraction of the
eligible population recruited, which the preset fixes), so a cohort of any size has UK
Biobank's relative structure, and its counts times 487,661 / n are UK Biobank-sized counts.
Small classes need a large cohort to be seen at all: UK Biobank's 12 sibling groups of five or
six are 0.25 per 10,000.

## Targets

UK Biobank's aggregate counts (`family_structure.UKB_FAMILY_COUNTS`), from KING relatedness up
to third degree (Bycroft et al. 2018) after removing withdrawn participants, assembled into
families by the IRI pipeline (thesisMgr `notes/ukb_family_structure_counts.md`). Rates use
487,661 participants: 488,377 genotyped minus 716 withdrawals (all withdrawals counted, so a
lower bound; ancestry not restricted, matching the pair total of 106,923, which is the full
file less withdrawals).

## The recipe and what sets each count

| piece | setting | what it sets |
|---|---|---|
| partners, offspring | `uk_1970` presets (UK multi-partner fertility, completed family size) | sibship sizes; half sibs |
| mate choice | `Assortment(r=0.9, on="age")` | spouses of similar age |
| birth years | drawn during the run, `BirthYearModel(method="forward", couple_sd=4.3)` (= `realistic_couples`) | spread of each generation (SD about 9 years), spouse age gap (SD 4.0), parent-child gap (SD 6) |
| window | born 1937-1970 (ages 40-69 at recruitment in 2006-2010) | which generations are eligible together |
| `fraction` | 0.026 | every class, through the share of the eligible recruited; with no enrichment it alone sets cousins (deg3) |
| `enrich` (siblings, parents, children) | 0.015 | excess of full siblings and parent-offspring pairs over cousins; sibling group sizes |
| `enrich_mates` | 0.32 | families with both parents genotyped |

What drove the design:

* **Birth-year overlap sets parent-offspring pairs.** With birth years assigned after the run
  (`assign_birth_years`, default joint model), each generation spans about 6 years (SD), the
  window holds one generation almost alone, and parent-offspring pairs are about 5x too rare
  (27 against 128 per 10,000 at a 5% fraction). Drawing years during the run with age-matched
  mating spreads each generation as a real population's is spread (every parent-child gap is
  29 +- 6 years whatever the parent's year), so parents born around 1940 and children born in
  the late 1960s are both eligible.
* **Relatives other than first degree are recruited at random; first-degree relatives are
  enriched.** At a single fraction, cousins come out right only when siblings are about 30%
  short. First-degree enrichment of 0.015 per recruited relative closes that, and the same
  value fits parent-offspring pairs (the fit had them as separate knobs:
  `enrich_siblings`, `enrich_parent_offspring`; both came out 0.015).
* **Spouses take part together.** First-degree enrichment alone gives about 2% of
  parent-offspring families with both parents genotyped, against UK Biobank's 26% (1,060 of
  4,120 + 1,060 offspring). Partners are not first-degree relatives; `enrich_mates` adds each
  eligible partner of a member with probability 0.32, in a second round after relatives.
* **Enrichment raises every rate.** Each added member brings its own cousins at the base rate,
  so the four knobs were fitted jointly: damped Newton steps on (pooled deg2+3 per 10,000,
  FS per 10,000, PO per 10,000, two-parent share), 12 steps of 3 cohorts of about 16,000 from
  one population of 400,000 per generation, KING classes from exact IBD on the first cohort of
  each step. The last six steps were averaged and rounded. A second birth-year setting
  (`couple_sd=3`, spouse age SD 7.7) fits as well (fraction 0.026, siblings 0.016,
  parent-offspring 0.007, mates 0.42); the recipe keeps the one with realistic spouse ages.

## Result

Four replicates of 20,000 (seeds 101-104) and one of 60,000 (seed 201), none used in the fit;
per 10,000 participants (replicate SD), and the 60,000 cohort scaled to UK Biobank's size:

| quantity | UKB per 10k | 4 x 20k per 10k | 60k per 10k | UKB count | 60k scaled to 487,661 |
|---|---|---|---|---|---|
| PO pairs | 128.1 | 122.7 +- 9.5 | 132.6 | 6,249 | 6,468 |
| FS pairs | 463.8 | 467.4 +- 9.4 | 463.4 | 22,616 | 22,596 |
| deg2 pairs | 227.2 | 326.8 +- 10.2 | 338.7 | 11,081 | 16,515 |
| deg3 pairs | 1369.8 | 1235.7 +- 20.2 | 1261.5 | 66,798 | 61,517 |
| deg2 + deg3 | 1597.0 | 1562.5 +- 28.5 | 1600.1 | 77,879 | 78,032 |
| MZ pairs | 3.7 | 0 | 0 | 179 | 0 |
| related individuals (deg <= 3) | 3023 | 3323 +- 32 | 3364 | 147,428 | 164,054 |
| FS groups | 412.2 | 427.2 +- 3.3 | 418.1 | 20,102 | 20,391 |
| of 2 / 3 / 4 | 389.8 / 20.8 / 1.3 | 408.7 / 17.5 / 1.0 | 397.5 / 19.2 / 1.4 | 19,010 / 1,016 / 64 | 19,387 / 938 / 66 |
| of 5 / 6 | 0.21 / 0.04 | 0 / 0 | 0 / 0 | 10 / 2 | 0 / 0 |
| families, 0 parents (offspring) | 407.8 (839.7) | 423.2 (865.9) | 414.1 (849.8) | 19,889 (40,951) | 20,193 (41,439) |
| families, 1 parent (offspring) | 80.7 (84.5) | 79.6 (83.1) | 82.3 (86.7) | 3,934 (4,120) | 4,016 (4,230) |
| families, 2 parents (offspring) | 21.0 (21.7) | 19.2 (19.8) | 23.0 (23.0) | 1,024 (1,060) | 1,119 (1,119) |
| RDR offspring | 946.0 | 968.8 +- 6.2 | 959.4 | 46,131 | 46,788 |
| offspring + parents | 1058.0 | 1078.8 +- 9.9 | 1076.5 | 51,596 | 52,499 |

Reproduce with `PYTHONPATH=src python validation/ukb_family_structure.py --n-cohort 20000
--reps 4 --seed 101` (the table and closest-relative shares go to `--out`).

## What does not match, and why

* **Second vs third degree.** Pooled, they match (0.98-1.00). Split, deg2 is 1.45x and deg3
  0.91x UK Biobank's. Of the simulated deg2 pairs, about 57% are half siblings and 39%
  avuncular. The real file is short of deg2 in the same direction KING is known to blur (the IRI
  notebook flags low confidence in the split), but a 1.45x gap is more than misclassification
  alone would explain: the `uk_1970` partner preset was fitted to people born in 1970, whereas
  UK Biobank participants' parents were born around 1900-1945, when children by several
  partners were rarer, so half siblings are probably too many. Fewer half siblings
  (`Partners(q=...)` with a smaller tail) would move deg2 toward the target; the rest of the
  fit would need refitting.
* **Related individuals** are 10% too many at the right number of pairs. In UK Biobank,
  relatives cluster in fewer people (participation is shared within families and regions
  beyond first degree); here, pairs beyond first degree are spread at random.
* **Sibling groups of five or six** do not occur (UKB: 12 of 20,102). The `uk_1970` offspring
  distribution (women born 1969) has a thinner tail than the families of the 1930s-60s.
* **MZ twins** are not simulated (179 pairs in UK Biobank, 3.7 per 10,000).
* **KING is emulated by exact IBD**: kinship ``IBD1/4 + IBD2/2`` against KING's bounds, PO by
  almost no IBD0. Realized-kinship spread is there (it moves pairs both ways across the
  bounds: about 3-4% more pooled deg2+3 than pedigree truth, from fourth-degree pairs
  rising above 0.0442); KING's estimation noise and any bias from population structure are
  not.
* **Distant relatives (Nait Saada et al. 2020) are not a fit target.** The share of
  participants whose closest relative shares at least 630 cM (KING's third-degree bound) is
  33% here against KING's 30% in UK Biobank, consistent with the pair counts. But at 226.5 cM
  (second cousins' expected sharing) and 56.6 cM (third cousins) the simulation gives 65% and
  99% against Nait Saada et al.'s 23.4% and 64.6%. Their curve is below KING's own count
  (23.4% at 226.5 cM, against 30.2% with a relative at about 630 cM or more), so FastSMC's
  totals for close relatives run low, and the curve cannot be read as UK Biobank's truth.
  Beyond that, every pair of relatives here is recruited at the base fraction regardless of
  where they live, while UK Biobank's cousins are only partly within its centers' reach, so
  second and third cousins are likely overrepresented. A geographic structure (`Structure`
  with demes and recruitment by deme) would be the way to model that.
* **Age-specific participation** (UK Biobank's older invitees took part more) is not modeled:
  every eligible birth year has the same base fraction.
