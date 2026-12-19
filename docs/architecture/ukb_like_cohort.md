# A UK Biobank-like cohort: family structure fitted to UK Biobank's

The simulation profile `simulation:ukb_like` (`popstatgensim.profiles`; design:
[profiles_design.md](profiles_design.md), reference: [../profiles/authoring.md](../profiles/authoring.md))
simulates a population and recruits a cohort whose relatives occur at UK Biobank's rates per
participant: related pairs up to third degree, full-sibling groups, and families by number of
genotyped parents. Use it when an analysis needs UK Biobank's numbers of relatives (effective
sample sizes of family designs, imputation of parental genotypes, relative pruning) at a smaller
size.

```python
from popstatgensim import profiles
from popstatgensim.cohort import family_structure

sim = profiles.simulation("ukb_like")      # the default version (5); "ukb_like@4" for version 4
sc = sim.cohort(20_000, seed=1)            # population + recruitment; sc.cohort is the Cohort
fs = family_structure(sc.cohort)           # pairs, sibling groups, families (KING classes)
print(fs.compare())                        # beside UK Biobank, per 10,000 and at 487,661
profiles.build_record(sc)                  # profile, digests, both seeds, compatibility notes
```

The simulation profile pairs a **population profile**, `population:uk_1900_1970@k` (mating,
birth years, twins, the map, dispersal, family moves and the later move), with an
**ascertainment profile**, `ascertainment:ukb_like@k` (UK Biobank's recruitment), and holds the
yield. `sim.cohort(n, seed=, genome=, traits=, ...)` gives the population's slots (`genome=` for
the map, default `GenomeMap.human_like(10_000)`; `traits=` for phenotypes; `storage=`,
`storage_options=`, `keep_genotypes=`); one seed gives the population and sampling seeds
(`population_seed=` and `sampling_seed=` set either). To recruit from a population built
already, use `sim.cohort(n, pop=pop)` or `sample_cohort(pop, "ascertainment:ukb_like@3")`; the
designs are written in the stage language for ascertainment ([ascertainment.md](ascertainment.md));
see [Members and the stage engine](#members-and-the-stage-engine) for what that changed. The
population's size is `n / yield` per generation (`sim.cohort_yield`: 0.0272 for version 3,
0.0365 for version 2; cohorts come out about 1-2% under `n`). Cost of version 2 at 20,000: about
5.7 minutes and 15.5 GB on one core (10 generations of 548,000), and 17.5 minutes and 46 GB at
60,000 (measured with `/usr/bin/time -v` on an Intel Xeon E5-2683 v4 at 2.1 GHz; a newer core is
faster, about 3 minutes at 20,000 on a Xeon Platinum 8468, and timings on a shared node vary by
tens of percent). Version 1 at 20,000: 4.7 minutes and 14.1 GB on the same core. The run-time
birth-year draw, which was about a fifth of a 20,000 run, is now about 4% of it (about 9 s
against 37 s per run; its output is bit identical).

**Versions.** The default is **version 5** (`simulation:ukb_like@5`, the registry's default
since 2026-12-11): version 4 with crossover interference in meiosis (gamma model, nu = 4; D-0145),
so that realized relatedness and IBD segments spread as in real meioses; its genealogy,
recruitment and fitted parameters are version 4's (see [Crossover interference (version
5)](#crossover-interference-version-5)). **Version 4** (`simulation:ukb_like@4`, the default
earlier on 2026-12-11; studies already running, such as the imputation ladder, stay pinned to
it): version 3 with realistic founders, carrying linkage disequilibrium and the UK
Biobank array's allele frequency spectrum (D-0134, D-0135); its genealogy, recruitment and fit are
version 3's (see [Founders: realistic founders (version 4)](#founders-realistic-founders-version-4)).
**Version 3** (`simulation:ukb_like@3`, the default from 2026-12-09 to 2026-12-11) has version 2's mating with identical and fraternal twins, a population living
on a map of Great Britain's population density where adults settle near their birthplace,
families move between births and people move once more after their children are born, and
recruitment by distance to UK Biobank's 22 assessment centers on the stage language for
ascertainment; see [Version 3](#version-3-twins-geography-and-recruitment-by-center) and
[A population-density map of Britain](#a-population-density-map-of-britain). It became the
default under D-0113 once its full siblings matched UK Biobank's (1.00x) with the other counts
holding. **Version 2** (`simulation:ukb_like@2`, the default from 2026-12-08 to 2026-12-09) is
refitted for the era of the participants' parents (mating from ONS family sizes and a lower
multi-partner fertility) with UK Biobank's age-specific participation and no places; see
[Version 2](#version-2-the-parents-era-and-age-specific-participation). **Version 1**
(`simulation:ukb_like@1`) is the first recipe, unchanged: the mating presets `"uk_1970"` and
version 1's design; a fixed seed reproduces its output exactly
(`tests/cohort/test_family_structure.py`). Until 2026-12-08 version 1 was the default. Its
description and results are in the sections headed "Version 1" below. All are fitted with the
shared calibration framework, `cohort/calibration.py`, against the target sets
`targets:ukb_family_counts@1`, `targets:ukb_geo@1` and `targets:ukb_facts@1`.

**Fit records.** Each version's fit is stored as a fit record,
`profiles/data/fits/ukb_like/<k>.json` (`profiles.simulation("ukb_like@3").fit_record()`; the
schema is in `profiles.fit` and [../profiles/authoring.md](../profiles/authoring.md) section 12):
the knobs by side (population or ascertainment) and level (inner, outer, secant), the targets,
the method, scale, results and cost. The records of versions 1 to 3 were entered on 2026-12-10
from the numbers of the runs described below; nothing was re-run. The result, grid and knob
tables on this page are generated from the records (`python -m popstatgensim.profiles.fit_tables
docs/architecture/ukb_like_cohort.md`; a test fails when the page is out of date), so edit a
record, not a table. The prose, and the tables of earlier attempts that were superseded, stay
hand-written.

**Names before the profiles (2026-12-10).** The sections below record the fits as they were
run, under the names of the time. They map to the profiles as follows (D-0124 to D-0126; the old
names were removed, with no wrappers):

| before 2026-12-10 | now |
|---|---|
| `ukb_like_cohort(n, version=k)` | `profiles.simulation("ukb_like@k").cohort(n)` |
| `ukb_like_population(n, version=k)` | `profiles.simulation("ukb_like@k").population(n)` |
| recipes `UKB_LIKE`, `UKB_LIKE_V2`, `UKB_LIKE_V3`; `ukb_like_mating`, `ukb_like_birth_years`, `ukb_like_structure` | `population:uk_1900_1970@1..3` (family `uk_1900_1970`: `.mating()`, `.birth_year_model()`, `.structure(n)`); yields in `simulation:ukb_like@1..3` |
| designs `"ukb_like_families"`, `"ukb_like_families_v2"` | `ascertainment:ukb_like@1`, `@2` (settings of the generic family `window`) |
| `UKBLikeDesign`, `ukb_like_design(3)`, `UKB_CENTERS`, `UKB_CENTER_PARTICIPANTS`, `UKB_REACH_KM` | `ascertainment:ukb_like@3` (family `ukb_centers`; the centers and counts are its parameters) |
| the later move `UKBLikeDesign.move`, `move_scale` (`Places.move`) | `later_move` of `population:uk_1900_1970@3` (`Structure.later_move`, read at `"residence"`) |
| `UKB_TARGETS`, `UKB_GEO_TARGETS`, `UKB_FACTS` | `targets:ukb_family_counts@1`, `targets:ukb_geo@1`, `targets:ukb_facts@1` |
| `UNIFORM_MAP` | `profiles.population("uk_1900_1970@3", density=None, grid=UNIFORM_MAP)` (`profiles.families.ukb_like.UNIFORM_MAP`) |

For fixed seeds every version builds the same population as before the migration, and versions
1 and 2 draw the same members. The later move is now keyed by the population's seed (it was keyed
by a fixed seed and the person's index), so version 3's members differ from those drawn before
(same distribution).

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

## Version 1: the recipe and what sets each count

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

## Version 1: result

Four replicates of 20,000 (seeds 101-104) and one of 60,000 (seed 201), none used in the fit;
per 10,000 participants (replicate SD), and the 60,000 cohort scaled to UK Biobank's size:

<!-- fit-table {"type": "results", "columns": [["UKB per 10k", "simulation:ukb_like@1/new_4x20k:target"], ["4 x 20k per 10k", "simulation:ukb_like@1/new_4x20k"], ["60k per 10k", "simulation:ukb_like@1/new_60k"], ["UKB count", "simulation:ukb_like@1/new_60k:target_count", ",d"], ["60k scaled to 487,661", "simulation:ukb_like@1/new_60k:scaled_count", ",d"]], "rows": ["PO", "FS", "deg2", "deg3", "deg2+3", "MZ", "related", "fs_groups", {"label": "of 2 / 3 / 4", "format": "{fs_groups_2} / {fs_groups_3} / {fs_groups_4}"}, {"label": "of 5 / 6", "format": "{fs_groups_5} / {fs_groups_6}"}, {"label": "families, 0 parents (offspring)", "format": "{families_0} ({families_0_offspring})"}, {"label": "families, 1 parent (offspring)", "format": "{families_1} ({families_1_offspring})"}, {"label": "families, 2 parents (offspring)", "format": "{families_2} ({families_2_offspring})"}, "rdr_offspring", "family_members"]} -->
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
| of 2 / 3 / 4 | 389.8 / 20.8 / 1.31 | 408.7 / 17.5 / 1.0 | 397.5 / 19.2 / 1.4 | 19,010 / 1,016 / 64 | 19,387 / 938 / 66 |
| of 5 / 6 | 0.21 / 0.04 | 0 / 0 | 0 / 0 | 10 / 2 | 0 / 0 |
| families, 0 parents (offspring) | 407.8 (839.7) | 423.2 (865.9) | 414.1 (849.8) | 19,889 (40,951) | 20,193 (41,439) |
| families, 1 parent (offspring) | 80.7 (84.5) | 79.6 (83.1) | 82.3 (86.7) | 3,934 (4,120) | 4,016 (4,230) |
| families, 2 parents (offspring) | 21.0 (21.7) | 19.2 (19.8) | 23.0 (23.0) | 1,024 (1,060) | 1,119 (1,119) |
| RDR offspring | 946.0 | 968.8 +- 6.2 | 959.4 | 46,131 | 46,788 |
| offspring + parents | 1058.0 | 1078.8 +- 9.9 | 1076.5 | 51,596 | 52,499 |
<!-- /fit-table -->

Reproduce with `PYTHONPATH=src python validation/ukb_family_structure.py --version 1
--n-cohort 20000 --reps 4 --seed 101` (the table and closest-relative shares go to `--out`).

## Version 1: what does not match, and why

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

## Version 2: the parents' era and age-specific participation

The default (since 2026-12-08): `ukb_like_cohort(n)`, or `version=2`; recipe `UKB_LIKE_V2`, mating presets `"ukb_parents"`,
design `"ukb_like_families_v2"`. Version 1 overstates second-degree pairs by 1.45x, and 57% of
them are half siblings: its partner and offspring presets describe people born in 1970, while
the half siblings and cousins of UK Biobank participants come from parents born about
1900-1945, who had larger families and far fewer children by several partners. Version 2
takes those from public data, adds UK Biobank's age-specific participation, and refits.

The first coordinates were written from memory; they were replaced by UK Biobank's own
(resource 11002). Only "Stockport" (the pilot centre) moved appreciably (13 km west); the others
moved 0.1-3.3 km. At the fitted design (no refit; a population of 6,000 cohort members per
generation scale, 6 sampling seeds), the same-center shares changed by at most 0.01 (PO
0.848 to 0.845, FS 0.740 to 0.733, deg2 0.637 to 0.647, deg3 0.528 to 0.524, random 0.0573 to
0.0574) and the mean absolute error of the participants-per-center shares stayed at 0.12 points,
all within sampling noise (checked with `validation/ukb_centers_check.py`, removed with the
migration to profiles).

### Parameters and their sources

Public sources only; aggregates. "Use" says how the recipe uses each: **fit** (a knob the fit
sets), **input** (taken as given), **check** (compared, not fitted), **not modeled**.

| parameter | value | source | use |
|---|---|---|---|
| UK Biobank related pairs, sibling groups, families | `family_structure.UKB_FAMILY_COUNTS` | KING to third degree (Bycroft et al. 2018, Nature 562:203), families from the IRI pipeline (thesisMgr `notes/ukb_family_structure_counts.md`) | fit targets |
| Participants' birth years | deciles 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964 (median 1950) | UK Biobank showcase, Data-Field 34 (501,938 participants) | input: `year_quantiles` |
| Participation by age, sex, deprivation, region | 5.45% overall; 3% at 40-44 vs 9% at 60+; women 6.4%, men 5.1%; 8.3% least vs 3.1% most deprived areas; 4.3% (West Scotland) to 9.6% (South West England) | Fry et al. 2017, Am J Epidemiol 186:1026 | age: input (through the birth-year deciles); sex, deprivation, region: not modeled |
| Share female | 54.4% (273,037 of 501,938) | showcase, Data-Field 31 | not modeled |
| Completed family size of participants' mothers | ONS cohorts 1920-1945: e.g. born 1920: 0/1/2/3/4+ = 21/21/27/16/15%, mean 2.00; 1935: 12/15/32/21/20%, 2.42; 1945: 10/14/43/21/12%, 2.19 | ONS, Childbearing for women born in different years, England and Wales: 2018 (Figures 1 and 3) | input: `ukb_parents` offspring pmf (cohorts averaged over participants' mothers; 4+ as a geometric tail with the cohort's mean, 4.6-5.1; pre-1920 cohorts as 1920) |
| Mother's age at a birth | cohort 1925: mean 28.3, SD 5.6; 1935: 27.2, 4.9; 1946: 26.0, 5.2 | ONS 2018, Figure 5 (age-specific fertility by cohort) | input to the cohort weights (27.75, 5.25); check against the simulated gap (v1 and v2: 28.1, SD 6.0) |
| Spouses' age gap | mean age at marriage 1950-1970: men 29.5 to 27.2, women 26.4 to 24.7 (gap 2.5-3.1 years, all marriages) | ONS, Marriages in England and Wales: 2017 (Figure 4) | check (simulated 3.0, SD 3.9) |
| Participants' full siblings (reported) | 2.23 per participant (brothers 1.157 + sisters 1.077, including deceased and twins) | showcase, Data-Fields 1873 and 1883 (instance 0, 493,682 participants) | check |
| Multi-partner fertility, 1970 cohort | 12-14% of men and 15-18% of women by age 42 | Stannard, Berrington and Alwan 2024, Eur J Popul, doi:10.1007/s10680-024-09708-4 (1970 British Cohort Study) | the `uk_1970` preset (v1); the scale's reference point in v2 |
| Remarriage, 1950-1969 (the parents' era) | of 340-408 thousand marriages a year, 82-85% between two never-married partners, 5-7% between two previously married; divorces 23-51 thousand a year | ONS, Marriages in England and Wales: 2017 (Figure 5) | bound on the era's multi-partner fertility (well below the 1970 cohort's) |
| Half siblings, register data | Netherlands, born 1965-1978 (ages 40-53 in 2018): 0.06-0.12 living half siblings per person (paternal, maternal and unmatched) against 1.4-1.7 full siblings; born 1985: 0.16 in the Netherlands, 0.7 in Sweden | de Bel et al. 2025, Demographic Research 52:915 (Appendix D, Figure A-4 data), replicating Kolk et al. 2023, Demography 60:1359 | check on the fitted scale (no UK register exists) |
| Multiple births | 2.27% of participants (11,217 of 493,686) report being a twin or triplet; 179 MZ pairs genotyped (3.7 per 10,000) | showcase, Data-Field 1777; KING counts | not modeled (no twins in the simulator) |
| Geographic clustering of relatives | invited: within 25 miles of 22 centers (9.2 million); closest relative at least a second cousin (226.5 cM): median distance between birth places 5 km; third cousin (56.6 cM): 17 km; a random pair about 200 km | Fry et al. 2017; Nait Saada et al. 2020, Nat Commun 11:6130 (Fig. 3) | not modeled |

### What changed

| piece | version 1 | version 2 |
|---|---|---|
| offspring per pair | `uk_1970`: ONS women born 1969 (mean 1.66 per pair, D = 1.05) | `ukb_parents`: ONS women born 1920-1945, averaged over participants' mothers (mean 1.90, D = 1.20) |
| partners | `uk_1970`: 1970 cohort's multi-partner fertility, q = (1, 0.163, 0.032, 0.0095) | `ukb_parents`: the same curve with later rounds x 0.25, q = (1, 0.041, 0.0081, 0.0024) (fitted) |
| participation by age | flat over 1937-1970 | `year_quantiles`: base draw weighted to UK Biobank's birth-year deciles |
| design knobs | fraction 0.026, first-degree 0.015, mates 0.32 | fraction 0.0254, siblings 0.0054, parents and children 0.016, mates 0.29 (refitted) |
| yield (members per individual of a generation) | 0.040 | 0.0365 |
| birth years, age assortment, window | `realistic_couples`, r = 0.9, 1937-1970 | unchanged |

### The fit

Two levels, with the targets and statistics of `cohort/calibration.py` (`UKB_TARGETS`,
`cohort_stats`, `population_stats`) and the loop of `validation/ukb_calibrate.py`:

* **Inner (design, on a fixed population):** `calibrate_design` fits the four knobs to pooled
  deg2+3 (KING/pedigree ratio measured once and applied), FS, PO and the two-parent ratio
  (offspring with two genotyped parents per offspring with one), by damped Newton steps with
  one finite-difference Jacobian and common sampling seeds (6 cohorts per step, 12 steps,
  the median of the last half). Re-estimating the Jacobian near the solution let the noise of
  the two-parent ratio (about 100 offspring per step) throw steps far off; estimating it once
  removed that.
* **Outer (population):** the multi-partner scale needs a new population per value. A grid of
  populations (400,000 per generation, 10 generations), the design refitted on each, then KING
  classes on 3-4 fresh cohorts per point:

<!-- fit-table {"type": "grid", "ref": "simulation:ukb_like@2", "grid": "mpf_scale", "columns": [["multi-partner scale", "{label}"], ["parents with offspring by 2+ partners", "{parents_mpf}"], ["half sibs per person", "{half_sibs:.2f}"], ["full sibs per person", "{full_sibs:.2f}"], ["KING deg2 / UKB", "{deg2_ratio:.2f}"], ["deg3 / UKB", "{deg3_ratio:.2f}"], ["deg2 that are HS", "{deg2_share_HS:.2f}"]]} -->
| multi-partner scale | parents with offspring by 2+ partners | half sibs per person | full sibs per person | KING deg2 / UKB | deg3 / UKB | deg2 that are HS |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.00 | 2.34 | 0.80 | 1.02 | 0.00 |
| 0.1 | 0.019 | 0.16 | 2.32 | 0.89 | 1.06 | 0.11 |
| 0.15 | 0.027 | 0.23 | 2.30 | 0.94 | 1.03 | 0.18 |
| 0.2 | 0.037 | 0.30 | 2.29 | 1.00 | 1.04 | 0.23 |
| 0.25 | 0.045 | 0.37-0.38 | 2.28 | 0.99-1.01 | 1.00-1.01 | 0.25-0.26 |
| 0.3 | 0.054 | 0.45 | 2.26 | 1.00 | 1.00 | 0.29 |
| 0.35 | 0.063 | 0.51 | 2.26 | 1.12 | 0.99 | 0.32 |
| 0.5 | 0.088 | 0.69 | 2.22 | 1.11 | 0.95 | 0.37 |
| 1 (1970 cohort) | 0.163 | 1.17 | 2.10 | 1.38 | 0.93 | 0.54 |
| `uk_1970` mating, age participation | 0.17 | 1.17 | 1.75 | 1.29 | 0.82 | 0.60 |
<!-- /fit-table -->

A line through the points up to 0.5 (deg2 ratio 0.83 + 0.66 x scale) reaches 1 at 0.255; the
recipe uses 0.25. With no half siblings at all, avuncular pairs alone give 80% of UK Biobank's
second-degree count, so the count leaves room for few half siblings: a quarter of the
1970 cohort's multi-partner fertility. Age-specific participation alone (last row against
version 1's 1.45) lowers deg2 to 1.29: fewer of the youngest, who are the nieces and nephews
of the oldest. Repeating version 1's flat design on its own population reproduced version 1's
knobs (0.027 / 0.016 / 0.016 / 0.33), a check of the loop.

Run a grid point: `PYTHONPATH=src python validation/ukb_calibrate.py --mpf-scale 0.25 --nseeds 6
--iters 12 --out DIR` (about 10 minutes and 10.5 GB on one core at 400,000 per generation);
collect: `--collect "DIR/*.json"`.

### Result

Version 2 on new population seeds, none used in the fit: four replicates of 20,000 (seeds
101-104) and one of 60,000 (seed 201); per 10,000 participants (replicate SD), version 1's
result beside them.

<!-- fit-table {"type": "results", "columns": [["UKB per 10k", "simulation:ukb_like@2/new_4x20k:target"], ["v2, 4 x 20k", "simulation:ukb_like@2/new_4x20k"], ["v2, 60k", "simulation:ukb_like@2/new_60k:achieved"], ["v1, 4 x 20k", "simulation:ukb_like@1/new_4x20k:achieved"], ["v1, 60k", "simulation:ukb_like@1/new_60k:achieved"]], "rows": ["PO", "FS", "deg2", "deg3", "deg2+3", "related", "fs_groups", {"label": "of 3 / 4", "format": "{fs_groups_3} / {fs_groups_4}"}, {"label": "of 5 / 6", "format": "{fs_groups_5} / {fs_groups_6}"}, {"label": "families, 0 / 1 / 2 parents", "format": "{families_0} / {families_1} / {families_2}"}, "rdr_offspring", "family_members", "closest_630"]} -->
| quantity | UKB per 10k | v2, 4 x 20k | v2, 60k | v1, 4 x 20k | v1, 60k |
|---|---|---|---|---|---|
| PO pairs | 128.1 | 126.0 +- 9.4 | 128.9 | 122.7 | 132.6 |
| FS pairs | 463.8 | 473.0 +- 15.9 | 467.8 | 467.4 | 463.4 |
| deg2 pairs | 227.2 | 229.1 +- 5.3 | 212.5 | 326.8 | 338.7 |
| deg3 pairs | 1369.8 | 1392.1 +- 34.3 | 1382.4 | 1235.7 | 1261.5 |
| deg2 + deg3 | 1597.0 | 1621.1 +- 39.0 | 1594.9 | 1562.5 | 1600.1 |
| related individuals (deg <= 3) | 3023 | 3400 +- 45 | 3355 | 3323 | 3364 |
| FS groups | 412.2 | 429.4 +- 14.4 | 414.6 | 427.2 | 418.1 |
| of 3 / 4 | 20.8 / 1.31 | 18.9 / 1.14 | 20.8 / 2.01 | 17.5 / 1.0 | 19.2 / 1.4 |
| of 5 / 6 | 0.21 / 0.04 | 0 / 0 | 0.17 / 0 | 0 / 0 | 0 / 0 |
| families, 0 / 1 / 2 parents | 407.8 / 80.7 / 21.0 | 425.4 / 80.7 / 20.1 | 411.4 / 84.4 / 20.3 | 423.2 / 79.6 / 19.2 | 414.1 / 82.3 / 23.0 |
| RDR offspring | 946.0 | 976.8 +- 25.6 | 956.1 | 968.8 | 959.4 |
| offspring + parents | 1058.0 | 1064.4 +- 45.7 | 1070.7 | 1078.8 | 1076.5 |
| closest relative >= 630 cM | 30.2% | 33.9% | 33.5% | 33% | 33% |
<!-- /fit-table -->

Demography of the simulated population (people born 1937-1970): 2.29 full siblings per person
(UK Biobank participants report 2.23), 0.37 half siblings, 4.5% of their parents with offspring
by two or more partners, mother's age at a birth 28.1 (SD 6.0); the cohort's birth-year
deciles (1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1963) match UK Biobank's to a year.
Of the KING second-degree pairs, about 25% are half siblings and 70% avuncular (version 1: 57%
and 39%).

Cost: see the top of this page (version 2 at 20,000: about 5.7 minutes and 15.5 GB on one
older core; 17.5 minutes and 46 GB at 60,000; the 2.7 minutes and 27 GB first recorded for
this table were per replicate in the validation script, before the birth-year draw was made
faster, on a faster node). Reproduce with `PYTHONPATH=src python
validation/ukb_family_structure.py --n-cohort 20000 --reps 4 --seed 101` (`--version 2` is the default).

(An earlier version of `compare_table` misaligned rows when replicates had different family
keys, such as a two-parent family of three in one replicate only; rows now align by name.
Version 1's table above shows no sign of it: its replicate SD of RDR offspring is 6.)

### Members and the stage engine

Since the stage language for ascertainment ([ascertainment.md](ascertainment.md)), recruitment
draws with one fixed random number per person and stage. The designs and their fitted knobs are
unchanged, but under a given seed the members of version 1 and version 2 cohorts differ from those
drawn before (same design, same distribution); the old order of numbers is kept only in a
deprecated private path, for a test that shows the engine reproduces the old members exactly.

Version 2's fit re-checked under the new numbers, with the command of the table above (same
population seeds 101-104, 4 x 20,000; per 10,000, replicate SD):

<!-- fit-table {"type": "results", "columns": [["UKB per 10k", "simulation:ukb_like@2/new_4x20k:target"], ["v2 before", "simulation:ukb_like@2/new_4x20k"], ["v2, per-person numbers", "simulation:ukb_like@2/new_4x20k_per_person"]], "rows": ["PO", "FS", "deg2", "deg3", "deg2+3", "related", "fs_groups", {"label": "of 3 / 4", "format": "{fs_groups_3} / {fs_groups_4}"}, {"label": "families, 0 / 1 / 2 parents", "format": "{families_0} / {families_1} / {families_2}"}, "rdr_offspring", "family_members", "closest_630"]} -->
| quantity | UKB per 10k | v2 before | v2, per-person numbers |
|---|---|---|---|
| PO pairs | 128.1 | 126.0 +- 9.4 | 126.8 +- 6.1 |
| FS pairs | 463.8 | 473.0 +- 15.9 | 475.8 +- 7.5 |
| deg2 pairs | 227.2 | 229.1 +- 5.3 | 226.1 +- 12.2 |
| deg3 pairs | 1369.8 | 1392.1 +- 34.3 | 1363.8 +- 23.1 |
| deg2 + deg3 | 1597.0 | 1621.1 +- 39.0 | 1589.8 +- 18.7 |
| related individuals (deg <= 3) | 3023 | 3400 +- 45 | 3395 +- 38 |
| FS groups | 412.2 | 429.4 +- 14.4 | 430.0 +- 5.2 |
| of 3 / 4 | 20.8 / 1.31 | 18.9 / 1.14 | 19.2 / 1.26 |
| families, 0 / 1 / 2 parents | 407.8 / 80.7 / 21.0 | 425.4 / 80.7 / 20.1 | 427.0 / 81.9 / 20.3 |
| RDR offspring | 946.0 | 976.8 +- 25.6 | 981.3 +- 11.3 |
| offspring + parents | 1058.0 | 1064.4 +- 45.7 | 1095.9 +- 14.7 |
| closest relative >= 630 cM | 30.2% | 33.9% | 33.9% |
<!-- /fit-table -->

Every fitted target is within replicate noise of the earlier run and of UK Biobank, so the knobs
were not refitted. Cost was unchanged (11 minutes, 27 GB peak for the four replicates).

### What is still off, and why

* **Related individuals: 1.11-1.12x** (v1: 1.10x), the same pairs spread over more people.
  UK Biobank's relatives are concentrated in fewer participants: participation runs in
  families beyond the first degree and in places (invitations went to people within 25 miles
  of 22 centers; relatives live close, Nait Saada et al. 2020). The model recruits every
  relative beyond the first degree at the base rate wherever they live. Version 3 adds
  geography and recruitment by center.
* **Distant relatives** are far too many against Nait Saada et al.'s curve (64% vs 23.4% at
  226.5 cM), for the same reason and those given for version 1; not a fit target.
* **Half siblings in the pedigree (0.37 per person)** are more than register data suggest for
  later cohorts (Netherlands, born 1965-1978: 0.06-0.12 living). The fit fixes their number in
  the cohort through UK Biobank's deg2 count, but the model makes them in fewer, larger
  clusters: each union of a multi-partner parent draws its offspring from the full per-pair
  distribution. Only 4.5% of parents have children by two partners, against the 1970
  cohort's 15-17%. KING's blurring of second and third degree (flagged in the IRI notebook)
  is emulated only through realized kinship, not estimation noise, so the split in the real
  file could be somewhat off too.
* **Sibling groups of five or six** now occur (0.17 per 10,000 at 60,000; UKB 0.25), but are
  too rare to fit; groups of four vary between 0.9 and 1.5x.
* **MZ twins** are not simulated in version 2 (UKB: 3.7 pairs per 10,000; 2.27% of
  participants report a multiple birth); version 3 has them.
* **Not modeled:** participation by sex (54.4% of participants are women), deprivation and
  region (Fry et al. 2017), and the parent-child age gap is a little wide (SD 6.0 against
  ONS's 4.9-5.6 for the mothers' cohorts).


## Version 3: twins, geography and recruitment by center

`ukb_like_cohort(n, version=3)`; recipe `UKB_LIKE_V3`, design `UKBLikeDesign`
(`ukb_like_design(3)`). Version 2's mating and birth years, plus three things UK Biobank's
relatives depend on:

* **Twins** (`mating.Twins`, given to `Mating` as `twins=`): after the offspring numbers are
  drawn, some pairs of children of one union become twins, identical (one genome: the second
  twin's gametes are a copy of the first's) or fraternal; twins share a birth year and
  identical twins a sex. The pedigree treats identical twins as one genome for kinship (their
  kinship is 1/2 and their relatives' kinship with either is the same), `pair_types` labels
  them `MZ`, and the stage language has the relations `twins`, `mz_twins` and `dz_twins`.
* **A map of Britain's population** (`Structure.map` on `population.maps`' grid
  `"gb_1975_20km"`): Great Britain on the British National Grid in square cells of 20 km
  (easting 0-660 km, northing 0-1220 km), each cell with offspring in proportion to its people
  in 1975 (GHS-POP; cells that would get fewer than 50 per generation get none: 531 cells at
  800,000 per generation). An adult lives (mates and has its first child) in its birth cell
  with probability 0.85, moves locally with probability 0.07 and anywhere with probability
  0.08 (a `Dispersal` kernel). A local move goes to another cell by distance (exp(-d / 25.4
  km)) and by its size, balanced so that as many people move from one cell to another as back
  (`Dispersal(balance=True)`), so every cell keeps its population; a move anywhere goes to a
  cell in proportion to its size. **Families move between births** (`Structure.family_moves`,
  a kernel of the same form): between one birth and the next a family stays with probability
  0.90, moves locally with probability 0.04 and anywhere with probability 0.06, and later
  children are born where the family then lives; twins are born together, and the parents'
  home becomes the cell of their last child's birth. So siblings are born, and grow up, apart
  as often as in UK Biobank. See "A population-density map of Britain" below for the map and
  the fit; until 2026-12-09 the map was a uniformly populated rectangle (`UNIFORM_MAP`, still
  available as a null map: easting 200-600 km, northing 120-720 km), with the adults' kernel
  0.90 / 0.03 and family moves 0.826 / 0.122, and before that every sibship was born in one
  cell (adults' kernel 0.692 / 25.4 km / 0.172). Cells of 10 km
  (kernel 0.667 / 23.8 km / 0.174, without family moves) held only a few hundred people per
  generation at the fitted population size: the mean inbreeding of the last three generations
  was 3.5e-3 against 1.1e-3 with 20 km cells. Each cell has a fixed number of births per
  generation in its parents' mating cell (see "Births per cell" below for the alternatives
  tried).
  `Population.positions`
  gives each person's birth and home position; the home cell is the attribute `home_deme`.
* **Recruitment by center** (`UKBLikeDesign`, compiled to the stage language): the design's
  places are the 22 centers (`UKB_CENTERS`); each person's `center` is the nearest one to where
  they live at recruitment, and `center_distance` the distance to it. Stages: `eligible` (born
  1937-1970), `reach` (within 40.2 km, the 25 miles of the invitations), `base` (taking part,
  `log` link at rate `fraction` of those reached, with `match` terms for UK Biobank's
  participants per center, birth-year deciles and 54.4% women), `relatives` (referral of
  parents and children, full siblings and twins) and `mates`. A **later move**
  (`Places.move`, `move_scale`) moves a share of people after their children are born, a
  distance with mean 80 km: it leaves the genealogy as it is, and spreads relatives apart by the
  time they are recruited. The moves are fixed per person (keyed by the person's index), so
  every draw from one population sees the same positions. The design also takes a shared effect
  by `[nuclear_family, center]` (`family_sd`, default 0).

### Parameters and their sources

| parameter | value | source | use |
|---|---|---|---|
| UK Biobank related pairs, sibling groups, families, MZ pairs | `UKB_FAMILY_COUNTS` (179 MZ pairs: 3.7 per 10,000) | KING (Bycroft et al. 2018) | fit targets (as version 2, plus MZ) |
| Multi-partner fertility | 0.1 x the 1970 cohort's (1.8% of parents with offspring by two or more partners; 0.16 half siblings per person) | refitted to KING second-degree pairs (version 2: 0.25) | fit (outer, two points: 0.25 gave deg2 1.26x, 0.1 gave 1.08x) |
| Participants who are a twin or triplet | 2.27% (11,217 of 493,686) | showcase, Data-Field 1777 | input: twin rates (`mz` 0.0063, `dz` 0.0127 per child with an unpaired younger sibling; 2.2% of people born 1937-1970 are twins) |
| Share of twin births that are identical | about a third (UK, 1940s-1960s: about 3.5-4 identical twin maternities per 1,000 against 10-12 for all twins) | Weinberg's rule; vital statistics of the era (from memory, not checked against a table) | input (simulated 33%) |
| Parent-offspring birthplace distance | 0 km 24.4%, 0-5 km 22.9%, 5-20 km 22.6%, 20-50 km 7.5%, 50-100 km 6.0%, over 100 km 16.6% (median 6 km) | the user's UK Biobank aggregates (Data-Fields 129-130, KING pairs; thesisMgr `notes/ukb_center_relatedness_aggregates.md`) | fit: the adults' `Dispersal` kernel, jointly with the family moves (cohort, verification: 0.75 / 0.06 / 0.04 / 0.15 against 0.70 / 0.075 / 0.06 / 0.17) |
| Full-sibling birthplace distance | 0 km 45.9%, 0-5 km 24.2%, 5-20 km 16.2%, 20-50 km 4.2%, 50-100 km 2.8%, over 100 km 6.7% (median 1 km): 13.7% of full siblings born more than 20 km apart (20,720 KING FS pairs with both birthplaces in Great Britain) | the user's aggregates (Data-Fields 129-130; thesisMgr `notes/ukb_center_relatedness_aggregates.md`, section 3) | fit: the family moves (`Structure.family_moves`; cohort, verification: 0.86 / 0.05 / 0.02 / 0.07) |
| Population density of Great Britain | people per 20 km cell of the British National Grid in 1975 (789 cells, 54.8 million) | GHS-POP R2023A, epoch 1975, 1 km (European Commission, Joint Research Centre; doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE; CC BY 4.0), reprojected and summed by `validation/gb_density_grid.py`; `population.maps`, `"gb_1975_20km"` | input: offspring per cell (population side) |
| Assessment centers | 22 centers, British National Grid coordinates in km | UK Biobank, Data-Field 54 coding; coordinates from UK Biobank resource 11002, "Assessment centre grid co-ordinates" (`UKB_assessmentcentres_coords.txt`, https://biobank.ctsu.ox.ac.uk/crystal/refer.cgi?id=11002; published in 100 m units, divided by 10; "Stockport" is the file's "Stockport Pilot") | input (`UKB_CENTERS`) |
| Participants per center | Stockport 0.75% to Leeds 8.80% | Data-Field 54, the user's aggregates (501,939) | input: `match` term of the base stage |
| Invitation radius | 25 miles (40.2 km) of a center | Fry et al. 2017 | input: the `reach` stage |
| Share female | 54.4% | Data-Field 31 | input: `match` term |
| Same-center share by relationship | MZ 78.8%, PO 83.6%, FS 69.0%, deg2 63.6%, deg3 49.7%, all related 57.2%, random pairs 5.9% | the user's aggregates | fit: PO (through the later move); others checks |
| Relatives per participant | 0: 69.8%, 1: 21.8%, 2 or more: 8.5%; 1.379 related individuals per related pair | the user's aggregates | checks |
| Birthplace distances of deg2, deg3 and random pairs | median 4, 7 and 201 km; bins in `UKB_GEO_TARGETS` | the user's aggregates | checks |
| Related share by center | 16% (Barts) to 40% (Stoke, Newcastle) | the user's aggregates | check |

### The fit

The same framework as version 2 (`cohort/calibration.py`, `validation/ukb_calibrate.py
--version 3`), on one population of 800,000 per generation (8.8 million people, 500 sites),
in two rounds of three steps (1 hour 10 minutes and 7.3 GB on one core per population):

1. The four family knobs of version 2 (`fraction`, `enrich_siblings`,
   `enrich_parent_offspring`, `enrich_mates`) to deg2+3 (KING/pedigree ratio applied), FS, PO
   and the two-parent ratio: `calibrate_design`, 8 damped Newton steps, 4 sampling seeds.
2. The later move (`move`, over a mean of 80 km) to the share of parent-offspring pairs
   recruited at the same center (83.6%), by secant steps.
3. The twins' referral (`enrich_twins`) to UK Biobank's identical-twin pairs (3.7 per 10,000),
   by secant steps on 12 seeds (a cohort of 12,000 has about 4 such pairs).

A single six-knob Newton fit with one Jacobian went astray (the noisy identical-twin count and
the move statistic made the Jacobian point every knob toward 0), which is why the fit is split.
`geography_stats` computes the statistics of `UKB_GEO_TARGETS`, and `calibrate_design` takes
them as `extra_stats`.

The move's mean distance (80 km) was chosen from a scan on a population of 9 million (10 km
cells): with
the move's probability at 0.2, mean distances of 30, 80 and 200 km gave same-center shares of
PO 0.88 / 0.86 / 0.88 and FS 0.71 / 0.69 / 0.71, so the distance matters little beside the
probability, and 80 km gave the closest pattern over relationships.

A shared effect by `[nuclear_family, center]` (`family_sd`) would make relatives near one center
take part together. It is in the design but not fitted (0): geography alone already puts
relatives at the same center more often than UK Biobank (without later moves: PO 0.95, FS 0.79,
deg3 0.59 against 0.84, 0.69 and 0.50), so the shared effect has no target left to explain.
(`--family-sd` fits it to the full siblings' same-center share, after the move.)

**Population level.** Two choices were made outside the design fit, each on a few populations
with the design refitted:

* **Cell size.** On 10 km cells the fitted design gave KING deg2 1.30x and FS 1.13x; 20 km cells
  (above) cut the background inbreeding threefold and the sibling excess a little, but left
  deg2 at 1.26x.
* **Multi-partner fertility.** Relatives live near participants, so close relatives are
  recruited together more often than in version 2's population without places, and the
  pedigree's second-degree pairs come out 1.10x before KING moves some first cousins up. A
  lower multi-partner scale makes fewer half siblings: 0.25 (version 2's) gave KING deg2 1.26x,
  0.1 gave 1.08x (two points, three verification cohorts each; a finer grid is open). The
  recipe uses 0.1: 1.8% of parents have children by two partners, 0.16 half siblings per person
  born 1937-1970, nearer the register data for later Dutch cohorts (0.06-0.12 living) than
  version 2's 0.37.

Fitted knobs (`UKBLikeDesign` defaults, refitted 2026-12-09 on the density map): `fraction`
0.02869, `enrich_siblings` 0.0008 (off its bound of 0 for the first time),
`enrich_parent_offspring` 0.01249, `enrich_mates` 0.2897, `enrich_twins` 0.02946, `move`
0.0495 (mean 80 km), `family_sd` 0. Yield 0.0272 cohort members per person of a generation:
about 66% of the people born 1937-1970 live within reach of a center (29% on the uniform
map), so a cohort of 20,000 needs 735,000 people per generation (8.1 million in all). The
earlier fits: on the uniform map with family moves `fraction` 0.04703, `enrich_siblings` 0,
`enrich_parent_offspring` 0.007482, `enrich_mates` 0.2803, `enrich_twins` 0.03261, `move`
0.149, yield 0.0189; without family moves `fraction` 0.0435, `enrich_parent_offspring`
0.0048, `enrich_mates` 0.369, `enrich_twins` 0.056, `move` 0.172, yield 0.018. Their results
are in "Siblings born apart" and the next two sections, which describe the uniform map.

### Result on the uniform map (until 2026-12-09)

The results on the density map are in "A population-density map of Britain" below.
Three verification cohorts of about 14,800 on the fitted population (sampling seeds not used in
the fit; KING classes; per 10,000 participants, mean +- SD):

| quantity | UKB | v3 | ratio |
|---|---|---|---|
| PO pairs | 128.1 | 123.6 +- 20.0 | 0.96 |
| FS pairs | 463.8 | 503.0 +- 29.2 | 1.08 |
| deg2 pairs | 227.2 | 225.5 +- 13.9 | 0.99 |
| deg3 pairs | 1369.8 | 1356.7 +- 30.7 | 0.99 |
| deg2 + deg3 | 1597.0 | 1582.2 +- 31.7 | 0.99 |
| MZ pairs | 3.67 | 3.3 +- 0.7 | 0.90 |
| two-parent ratio | 0.26 | 0.24 +- 0.08 | 0.93 |
| FS groups | 412.2 | 446.6 +- 22.7 | 1.08 |
| related individuals (deg <= 3) | 3023 | 3201 +- 51 | 1.06 |
| RDR offspring | 946.0 | 1016.0 +- 50.8 | 1.07 |

| geography | UKB | v3 |
|---|---|---|
| same center: PO / FS / deg2 / deg3 | 0.84 / 0.69 / 0.64 / 0.50 | 0.80 / 0.66 / 0.64 / 0.53 |
| same center: all related / two at random | 0.57 / 0.059 | 0.59 / 0.058 |
| related individuals per related pair | 1.379 | 1.45 |
| participants with 0 / 1 / 2+ relatives | 0.70 / 0.22 / 0.08 | 0.68 / 0.23 / 0.09 |
| PO birthplaces 0-20 / 20-50 / 50-100 / over 100 km | 0.70 / 0.07 / 0.06 / 0.17 | 0.75 / 0.06 / 0.04 / 0.15 |
| FS birthplaces, same bins | 0.86 / 0.04 / 0.03 / 0.07 | 0.86 / 0.05 / 0.02 / 0.07 |
| deg2 birthplaces, same bins | 0.75 / 0.07 / 0.05 / 0.13 | 0.76 / 0.08 / 0.04 / 0.12 |
| deg3 birthplaces, same bins | 0.65 / 0.07 / 0.06 / 0.22 | 0.61 / 0.12 / 0.07 / 0.20 |
| random pairs' birthplaces, same bins | 0.04 / 0.06 / 0.12 / 0.78 | 0.00 / 0.07 / 0.10 / 0.82 |

The relatives' same-center shares fall with degree as in UK Biobank, within 4 points of it; the
share of participants with a relative and the related individuals per pair are close (version
2's related individuals were 1.12x). The MZ pairs are a handful per cohort, so their ratio and
same-center share are noisy.

On new populations (`validation/ukb_family_structure.py --version 3 --n-cohort 20000 --reps 3
--seed 101`: population seeds 101-103, none used in the fit, 2,000 sites, KING classes), per
10,000 participants (replicate SD):

<!-- fit-table {"type": "results", "columns": [["UKB", "simulation:ukb_like@3/uniform_new:target"], ["v3, 3 x 20k", "simulation:ukb_like@3/uniform_new"], ["ratio", "simulation:ukb_like@3/uniform_new:ratio"]], "rows": ["MZ", "PO", "FS", "deg2", "deg3", "related", {"label": "FS groups (of 3 / 4)", "format": "{fs_groups} ({fs_groups_3} / {fs_groups_4})"}, {"label": "families, 0 / 1 / 2 parents", "format": "{families_0} / {families_1} / {families_2}"}, "rdr_offspring", {"label": "closest relative >= 630 / 226.5 / 56.6 cM", "format": "{closest_630} / {closest_226} / {closest_57}"}, {"label": "same center: MZ / PO / FS / deg2 / deg3", "fmt": ".2f", "format": "{same_center_MZ} / {same_center_PO} / {same_center_FS} / {same_center_deg2} / {same_center_deg3}"}, {"label": "FS born more than 20 / 100 km apart", "format": "{fs_born_over_20km} / {fs_born_over_100km}"}, {"label": "participants with 0 / 1 / 2+ relatives", "fmt": ".2f", "format": "{relatives_0} / {relatives_1} / {relatives_2+}"}, "related_per_pair", "twin_share", "female_share"]} -->
| quantity | UKB | v3, 3 x 20k | ratio |
|---|---|---|---|
| MZ pairs | 3.67 | 2.8 +- 1.3 | 0.76 |
| PO pairs | 128.1 | 128.8 +- 10.6 | 1.01 |
| FS pairs | 463.8 | 511.9 +- 14.7 | 1.10 |
| deg2 pairs | 227.2 | 245.2 +- 8.7 | 1.08 |
| deg3 pairs | 1369.8 | 1383.9 +- 34.6 | 1.01 |
| related individuals (deg <= 3) | 3023 | 3267 +- 37 | 1.08 |
| FS groups (of 3 / 4) | 412.2 (20.8 / 1.31) | 453.7 (25.4 / 1.32) | 1.10 (1.22 / 1.01) |
| families, 0 / 1 / 2 parents | 407.8 / 80.7 / 21.0 | 448.9 / 83.3 / 19.3 | 1.10 / 1.03 / 0.92 |
| RDR offspring | 946.0 | 1033.7 +- 17.8 | 1.09 |
| closest relative >= 630 / 226.5 / 56.6 cM | 30.2% / 23.4% / 64.6% | 32.6% / 56.2% / 93.8% | 1.08 / 2.40 / 1.45 |
| same center: MZ / PO / FS / deg2 / deg3 | 0.79 / 0.84 / 0.69 / 0.64 / 0.50 | 0.64 / 0.85 / 0.68 / 0.61 / 0.53 | 0.81 / 1.01 / 0.99 / 0.95 / 1.06 |
| FS born more than 20 / 100 km apart | 0.137 / 0.067 | 0.15 / 0.08 | 1.09 / 1.19 |
| participants with 0 / 1 / 2+ relatives | 0.70 / 0.22 / 0.08 | 0.67 / 0.23 / 0.09 | 0.96 / 1.05 / 1.12 |
| related individuals per related pair | 1.379 | 1.44 | 1.04 |
| participants who are twins | 2.27% | 2.24% | 0.99 |
| women | 54.4% | 53.4% | 0.98 |
<!-- /fit-table -->

The full-sibling excess is larger on new populations than on the fitted one (1.10x against
1.08x), as it was before the family moves (1.18x against 1.14x). Against Nait Saada et al.'s
distant-relative curve the cohort has fewer participants with a relative sharing at least
226.5 cM than version 2 had (56% against 64%; UK Biobank 23.4%) but still far too many: ten
generations of a small population (12 million people in all, against Britain's tens of
millions per generation) make everyone a distant cousin of someone nearby. The share of
participants with a relative varies by center from 14% to 46% (UK Biobank 16% to 40%), but
not in UK Biobank's pattern (its London centers are lowest; here they are near the middle),
because the map's density is uniform. Cost: 12.5 minutes for the three replicates of 20,000
(about 4 minutes each) and 15.7 GB peak, on one core.

### What was still off on the uniform map, and why

* **Full siblings 1.08-1.10x** (before the family moves 1.14-1.18x) with no sibling referral
  at all (`enrich_siblings` at 0). The population has 2.37 full siblings per person born
  1937-1970 (version 2: 2.29; UK Biobank participants report 2.23), but that is not what makes
  the excess: it comes from recruitment by geography (see "Births per cell" and "Siblings born
  apart" below). Deg2 is 1.08x on new populations (0.99x on the fitted one), and related
  individuals 1.06-1.08x, so version 3 does not yet beat version 2 on these counts and stays
  opt-in (D-0113).
* **Third-degree relatives born 20-50 km apart are too many** (0.12-0.13 against 0.07) and
  within 20 km too few (0.59-0.61 against 0.65): on 20 km cells, a move to the next cell is at
  20-28 km, so short moves fall in the 20-50 km bin. Second-degree birthplaces now match
  (version 3 before: too few over 100 km).
* **Random pairs' birthplaces**: a uniform map has too few pairs born within 20 km (0.4%
  against 3.9%): real population density is concentrated in cities.
* **Two-parent ratio** varies between cohorts (0.89-0.93x with the family moves; 1.2-1.4x
  before); it rests on about 100 offspring per cohort.
* **Women 53.1-53.4%** (UK Biobank 54.4%): the base stage matches 54.4%, and the mates added are
  mostly men.
* **The map is a rectangle**, uniformly populated, with the centers at approximate coordinates;
  only about 29% of it is within reach, and the base stage's per-center rates vary several-fold
  to give UK Biobank's participants per center (the rates of real centers varied less, with
  population density doing the rest). A parallel fit without the per-center match
  (`center_shares={}`, 10 km cells) gave full siblings 1.06x against 1.08x with it (KING
  verification), at the cost of participants per center between 0.3x and 2.3x of UK
  Biobank's.
* **Distant relatives** (Nait Saada et al.'s curve) are far too many, as in version 2 (above).
* **Not built:** cross-center pairs between neighboring centers (UK Biobank: Manchester-Bury,
  Glasgow-Edinburgh, ...) are not tabulated.

### Births per cell, and where the full-sibling excess comes from

The excess of full siblings was first put down to fixed births per cell (D-0113: make version 3
the default once births follow the adults and the refit holds). `Structure` now takes
`births`: `"fixed"` (the default, and version 3's), `"adults"` (the generation's births split
over the cells in proportion to the adults living there) and `"unions"` (adults pair within
their cell, those left single there pair among themselves across the map, and the generation's
births are allocated over all unions at once, as in one population). Population statistics
(400,000 per generation, seeds 21 and 22; full siblings per person born 1937-1970):

| population | full siblings | of 5+ |
|---|---|---|
| version 2 | 2.28 | 0.20 |
| version 2 at multi-partner scale 0.1 | 2.31 | 0.21 |
| version 3, births fixed | 2.39-2.41 | 0.22 |
| version 3, births follow the adults | 2.39-2.40 | 0.22 |
| version 3, one cell | 2.32 | |
| version 3, births by the unions | 2.32 | 0.21 |

Births following the adults change nothing: migration in and out of a cell balances. The
cause is chance imbalance of the sexes in cells of about 700 adults: about 3% of adults find no
partner in their cell (childless adults 20.8% against 19.6% in one cell), and the fixed births
crowd into the unions that form (children per union with children 2.49 against 2.44, variance
2.27 against 2.14). `"unions"` removes this.

Refitted with `validation/ukb_calibrate.py --version 3 --births ...` (as the fit above: 800,000
per generation, seed 11, multi-partner scale 0.1, two rounds; about 1 hour 5 minutes and 7.3
GB each), the cohort's full siblings did not come down (verification, KING classes, three
cohorts of 14,000-16,000, ratio to UK Biobank):

| quantity | v3 (fixed) | births follow the adults | births by the unions |
|---|---|---|---|
| PO pairs | 0.97 | 0.95 | 1.05 |
| FS pairs | 1.14 | 1.16 | 1.23 |
| deg2 pairs | 1.08 | 1.15 | 1.10 |
| deg3 pairs | 1.01 | 0.99 | 1.04 |
| two-parent ratio | 1.43 | 1.02 | 0.92 |
| FS groups | 1.12 | 1.12 | 1.20 |
| related individuals | 1.07 | 1.06 | 1.11 |
| same center PO / FS / deg2 / deg3 | 0.87 / 0.72 / 0.67 / 0.52 | 0.83 / 0.72 / 0.64 / 0.51 | 0.84 / 0.70 / 0.61 / 0.51 |

(UK Biobank: 0.84 / 0.69 / 0.64 / 0.50.) The fitted knobs with births by the unions were
`fraction` 0.0484, `enrich_siblings` 0, `enrich_parent_offspring` 0.0091, `enrich_mates`
0.323, `move` 0.203, `enrich_twins` 0.040 (yield 0.020).

On the population fitted with births by the unions, the fitted design's variants (three
cohorts each, KING classes, ratio to UK Biobank):

| design | FS | PO | deg2 | deg3 | deg2+3 | FS / (deg2+3) |
|---|---|---|---|---|---|---|
| fitted | 1.20 | 1.11 | 1.14 | 1.05 | 1.06 | 1.13 |
| no per-center match (`center_shares={}`) | 0.98 | 1.02 | 0.97 | 0.91 | 0.92 | 1.07 |
| later move 0.5 (fitted 0.20) | 0.92 | 0.84 | 0.90 | 0.83 | 0.84 | 1.09 |
| no later move | 1.48 | 1.32 | 1.34 | 1.22 | 1.23 | 1.20 |
| everyone reached, no per-center match | 1.62 | 1.24 | 1.81 | 1.93 | 1.91 | 0.85 |

Recruited at one rate from the whole map, the cohort has fewer full siblings relative to
distant relatives than UK Biobank (0.85): the population has no excess of full siblings. The
excess comes from recruitment by geography. Full siblings live in one cell (all are born in the
same cell; UK Biobank's 14% born more than 20 km apart) and are reached and recruited together,
more so where the per-center rates are high, and the later move that separates them is fitted
to the parent-offspring pairs, not to the siblings. So version 3 stays opt-in, with births fixed
(D-0113: the refit did not hold). The levers left are the per-center match (dropping it gives
FS / (deg2+3) 1.07, but participants per center then follow the population reached), and
moves of whole families between births or of siblings apart in adulthood (siblings born apart).
A population-weighted map density (instead of a uniform map) was not tried: it needs a
population grid of Britain, which the package does not have. Moves of families between births
are now part of version 3 (next section).

### Siblings born apart: families that move between births

Every full-sibling pair used to be born in one cell; in UK Biobank 13.7% of full siblings with
both birthplaces in Great Britain were born more than 20 km apart (4.2% at 20-50 km, 2.8% at
50-100 km, 6.7% over 100 km; 20,720 KING pairs; the user's aggregates, Data-Fields 129-130,
thesisMgr `notes/ukb_center_relatedness_aggregates.md` section 3). Two ways were open (D-0117):
families moving between births, and siblings moving apart as adults. The second was already in
the model (each adult's move from its birth cell and the later move are drawn per person,
independently of its siblings) and does not change birthplaces, so the model added is the first:
`Structure.family_moves`.

**Moves add up over generations.** With the adults' kernel unchanged, family moves that give UK
Biobank's 13.7% made full siblings relative to distant relatives worse, not better (fitted
design held fixed; FS / (deg2+3) 1.22 against 1.14): every lineage now moves twice per
generation, so parent-offspring birthplaces within 20 km fell from 0.73 to 0.61 and third-degree
relatives at the same center from 0.52 to 0.38. The adults' kernel and the family moves were
therefore fitted together, to the parent-offspring and full-sibling birthplace bins, on a grid of
populations (800,000 per generation, seed 11; fitted design held fixed; three cohorts each, KING
classes; FS / (deg2+3) is the figure a refit of the family knobs keeps, about +-0.03):

| adults (stay / long) | family moves (stay / long) | FS / (deg2+3) | PO within 20 km | FS within 20 km | FS over 100 km | deg3 within 20 km |
|---|---|---|---|---|---|---|
| 0.692 / 0.172 (before) | none | 1.14 | 0.73 | 1.00 | 0 | 0.64 |
| 0.692 / 0.172 | 0.88 / 0.04 | 1.22 | 0.61 | 0.86 | 0.04 | |
| 0.80 / 0.06 | 0.826 / 0.122 | 1.15 | 0.62 | 0.84 | 0.09 | 0.47 |
| 0.85 / 0.03 | 0.826 / 0.122 | 1.11 | 0.70 | 0.85 | 0.08 | 0.54 |
| 0.80 / 0.00 | 0.826 / 0.122 | 1.07 | 0.69 | 0.85 | 0.08 | 0.47 |
| **0.90 / 0.03** | **0.826 / 0.122** | **1.07** | **0.73** | **0.85** | **0.07** | **0.60** |
| UK Biobank | | | 0.70 | 0.86 | 0.07 | 0.65 |

(Local moves at 25.4 km throughout; four further points in the work log of
task-20261209-052023.) The recipe takes the bold row: most long-distance migration now happens
with families, between births, and adults mostly settle where they were born. The design was
then refitted on that population (two rounds, as above; 1 hour 8 minutes, 7.3 GB). Births drawn
by the unions with the same kernels did worse (FS 1.14x, two-parent ratio 1.26x), so births per
cell stay fixed.

The fit, beside version 2 and version 3 before the family moves (ratio to UK Biobank, KING
classes; "fitted": three verification cohorts on the fitted population; "new": three cohorts of
20,000 on population seeds 101-103):

| quantity | UKB per 10k | v2 (4 x 20k) | v3 before, fitted | v3 before, new | v3, fitted | v3, new |
|---|---|---|---|---|---|---|
| PO pairs | 128.1 | 0.98 | 0.97 | 1.05 | 0.96 | 1.01 |
| FS pairs | 463.8 | 1.02 | 1.14 | 1.18 | 1.08 | 1.10 |
| deg2 pairs | 227.2 | 1.01 | 1.08 | 1.08 | 0.99 | 1.08 |
| deg3 pairs | 1369.8 | 1.02 | 1.01 | 1.04 | 0.99 | 1.01 |
| two-parent ratio | 0.26 | 0.96 | 1.43 | 1.22 | 0.93 | 0.89 |
| FS groups | 412.2 | 1.04 | 1.12 | 1.15 | 1.08 | 1.10 |
| related individuals | 3023 | 1.12 | 1.07 | 1.09 | 1.06 | 1.08 |
| MZ pairs | 3.67 | (none) | 0.87 | 0.84 | 0.90 | 0.76 |
| same center PO / FS / deg2 / deg3 | 0.84 / 0.69 / 0.64 / 0.50 | | 0.87 / 0.72 / 0.67 / 0.52 | 0.86 / 0.73 / 0.65 / 0.55 | 0.80 / 0.66 / 0.64 / 0.53 | 0.85 / 0.68 / 0.61 / 0.53 |
| FS born over 20 km apart | 0.137 | | 0 | 0 | 0.14 | 0.15 |
| participants per center | | | within 10% but Wrexham | | within 10% but Wrexham | within 10% but Wrexham (1.9x) |

(The two-parent ratio of the "new" columns and of version 2 is the ratio of families with two
genotyped parents to families with one, against UK Biobank's 21.0 / 80.7; the fitted columns use
offspring, as the fit does.) The family moves cut the full-sibling excess by about half
and bring second-degree pairs, the two-parent ratio and every birthplace distribution of
relatives close to UK Biobank's, with participants per center still matched. Full siblings stay
1.08-1.10x (3-5 replicate standard errors above UK Biobank), against version 2's 1.02x, so the
default stayed version 2 (D-0113). What is left points again at recruitment on a uniform map:
the per-center rates vary several-fold to give UK Biobank's participants per center, which
raises the chance that two relatives living together are both recruited, most for full siblings
(dropping the match gave FS / (deg2+3) 1.07 before the family moves). A population-weighted map
density, so the centers' catchments differ in people rather than in rates, is the lever left;
it needs a population grid of Britain. It was tried next (below): the rates stayed uneven, but
the excess went away.

### A population-density map of Britain

Until 2026-12-09 the map was a uniformly populated rectangle (`UNIFORM_MAP`), and full siblings
stayed 1.08-1.10x UK Biobank's. Version 3 now places people by Great Britain's real population
density (D-0118), and the fit holds: full siblings 1.00x, with the other counts at UK Biobank's.
It is the default since then (D-0113).

**The data.** GHS-POP R2023A, epoch 1975, 1 km (European Commission, Joint Research Centre,
Global Human Settlement Layer; doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE; CC BY 4.0,
(c) European Union 1995-2026). 1975 is its earliest epoch, the nearest to the participants'
childhood and their parents' adulthood. `validation/gb_density_grid.py` takes each 1 km pixel's
center to the British National Grid (inverse Mollweide, Helmert to OSGB36, Transverse
Mercator), drops pixels outside Great Britain by a coarse latitude-longitude mask (Ireland,
Northern Ireland, the Isle of Man, the Channel Islands, France), and sums the people into 20 km
cells: 789 cells, 54.8 million people (Great Britain's mid-1970s population was about 54
million). The package ships only that grid (`population/data/gb_1975_20km.npz`, 11 KB), with
its source, licence, derivation and checksums in `population.maps.POPULATION_GRIDS`; the
loader `population.maps.population_grid("gb_1975_20km")` checks the content's sha256. The
grid is population-side data: it says where people live, and the recipe refers to it by name
(`"map": {"density": "gb_1975_20km", "min_size": 50}`).

**The map.** All of Great Britain on the National Grid (easting 0-660 km, northing 0-1220 km;
87% of its people live in the old rectangle), the centers where they were. Each cell has
offspring in proportion to its people (`PopulationGrid.sizes`; a cell that would get fewer than
50 per generation gets none, so 531 cells at 800,000 per generation), and founders are placed
the same way (`ukb_like.founder_deme_map`). Two changes to `Dispersal` came with it:

* a local move never lands in a cell of size 0 (before, it could, and an adult moving into an
  empty cell stayed childless; long moves already went by size);
* `Dispersal(balance=True)` weights local moves by the destination's size and balances them
  (symmetric Sinkhorn scaling: as many people move from one cell to another as back), so every
  cell keeps its population. Without it, local moves send people from cities to their sparse
  neighbors: up to 1.9x a cell's size per generation on this map.

**What density does, and what it does not.** The base stage's per-center rates are needed for
UK Biobank's participants per center, and they stay uneven on the real density: relative rates
from 0.1 (Wrexham) and 0.22 (Barts) to 2.5 (Bristol), and E[r^2] / E[r]^2 over the people
reached is 1.33, the same as on the uniform map (1.33). London had many people but few
participants; real centers differed in their response. So density does not remove the cause
put forward in D-0118. It removes the excess another way: on the uniform map relatives live in
compact, equal cells near a center; on the real map people live in cells of very different
sizes, moves by size take them to distant cities, and siblings born apart end up farther apart.
At the design fitted on the uniform map (with `fraction` scaled to the larger reach), the full
siblings relative to second and third-degree pairs (FS / (deg2+3), ratio to UK Biobank's) fell
from 1.04 on the uniform map to 0.93-1.01 on the density map (800,000 per generation, seed 11,
three KING cohorts):

| population | FS / (deg2+3) |
|---|---|
| uniform map, kernels of the uniform fit | 1.04 |
| density, same kernels, balanced | 0.93 |
| density, same kernels, balanced, no per-center match | 0.90 |
| density, same kernels, not balanced | 1.01 |

With a deficit in place of the excess, the sibling referral (`enrich_siblings`, at its bound of
0 in every earlier fit) has room, and the refit reaches 1.00. In short: the full-sibling excess
came from the population side (uniform, compact settlement), not from recruitment, so the
density map and kernels belong to a UK-like population profile and the per-center rates to a UK
Biobank ascertainment profile (D-0119).

**The kernels** were refitted on the density map, with the design held fixed, to UK Biobank's
parent-offspring and full-sibling birthplace distances (cohort-observed, KING pairs; local moves
at 25.4 km throughout, three cohorts each, about 100 PO pairs per cohort, so the PO bins move by
about 0.02):

<!-- fit-table {"type": "grid", "ref": "simulation:ukb_like@3", "grid": "kernels", "bold_chosen": true, "columns": [["point", "{label}"], ["adults (stay / long)", "{adults_stay:.2f} / {adults_long:.2f}"], ["family moves (stay / long)", "{moves_stay} / {moves_long}"], ["FS / (deg2+3)", "{fs_over_deg23:.2f}"], ["PO within 20 km / over 100 km", "{po_le20:.2f} / {po_gt100:.2f}"], ["FS within 20 km / over 100 km", "{fs_le20:.2f} / {fs_gt100:.2f}"], ["deg3 within 20 km", "{deg3_le20:.2f}"]]} -->
| point | adults (stay / long) | family moves (stay / long) | FS / (deg2+3) | PO within 20 km / over 100 km | FS within 20 km / over 100 km | deg3 within 20 km |
|---|---|---|---|---|---|---|
| uniform fit | 0.90 / 0.03 | 0.826 / 0.122 | 0.93 | 0.70 / 0.17 | 0.78 / 0.11 | 0.48 |
| **g1** | **0.85 / 0.08** | **0.9 / 0.06** | **0.98** | **0.72 / 0.13** | **0.88 / 0.06** | **0.57** |
| g2 | 0.88 / 0.06 | 0.9 / 0.06 | 0.93 | 0.82 / 0.09 | 0.88 / 0.05 | 0.61 |
| g3 | 0.85 / 0.08 | 0.93 / 0.04 | 0.94 | 0.82 / 0.09 | 0.91 / 0.04 | 0.62 |
| g4 | 0.80 / 0.10 | 0.88 / 0.07 | 0.99 | 0.68 / 0.13 | 0.85 / 0.07 | 0.46 |
| g5 | 0.83 / 0.10 | 0.9 / 0.06 | 1.01 | 0.72 / 0.17 | 0.88 / 0.06 | 0.54 |
| g6 | 0.85 / 0.10 | 0.91 / 0.055 | 0.97 | 0.79 / 0.13 | 0.89 / 0.05 | 0.57 |
| UK Biobank |  |  | 1.00 | 0.70 / 0.17 | 0.86 / 0.07 | 0.65 |
<!-- /fit-table -->

The recipe takes the bold row: it matches the full siblings' bins and second-degree birthplaces,
with parent-offspring pairs born over 100 km apart a little short; the row below it with
adults' long moves at 0.10 fixes that at the cost of third-degree relatives and same-center
shares.

**The fit** (`validation/ukb_calibrate.py --version 3 --map ...`, as before: 800,000 per
generation, seed 11, multi-partner scale 0.1, two rounds; 1 hour 8 minutes, 7.4 GB). What is
fitted, to what, and on which side:

<!-- fit-table {"type": "knobs", "ref": "simulation:ukb_like@3", "names": ["map", "dispersal", "family_moves", "mpf_scale", "twins", "fraction", "enrich_siblings", "enrich_parent_offspring", "enrich_mates", "later_move", "enrich_twins", "family_sd", "cohort_yield"], "columns": [["knob", "`{name}`"], ["side", "{owner}"], ["level", "{level}"], ["fitted to", "{fitted_to}"], ["value (uniform fit)", "{value}[ ({previous})]"]]} -->
| knob | side | level | fitted to | value (uniform fit) |
|---|---|---|---|---|
| `map` | population | input | input: GHS-POP 1975 | gb_1975_20km (uniform rectangle) |
| `dispersal` | population | outer | PO birthplace distances (cohort-observed, with the family moves) | 0.85 / 0.08 (0.90 / 0.03) |
| `family_moves` | population | outer | FS birthplace distances (cohort-observed) | 0.90 / 0.06 (0.826 / 0.122) |
| `mpf_scale` | population | outer | KING second-degree pairs (two points on the uniform map: 0.25 gave 1.26x, 0.1 gave 1.08x) | 0.1 (0.1) |
| `twins` | population | input | input: 2.27% of participants report a multiple birth | mz 0.0063, dz 0.0127 |
| `fraction` | ascertainment | inner | deg2+3 per participant (cohort, KING/pedigree ratio applied) | 0.02869 (0.04703) |
| `enrich_siblings` | ascertainment | inner | FS per participant | 0.0008183 (0) |
| `enrich_parent_offspring` | ascertainment | inner | PO per participant | 0.01249 (0.007482) |
| `enrich_mates` | ascertainment | inner | two-parent ratio | 0.2897 (0.2803) |
| `later_move` | population | secant | PO recruited at the same center | 0.04946 (0.149) |
| `enrich_twins` | ascertainment | secant | MZ pairs per participant | 0.02946 (0.03261) |
| `family_sd` | ascertainment | fixed | in the design, not fitted | 0.0 |
| `cohort_yield` | simulation | measured | cohort members per person of a generation | 0.0272 (0.0189) |
<!-- /fit-table -->

The later move falls to a third: on the real map relatives are already spread apart.

**Result**, beside version 2 and version 3 on the uniform map (ratio to UK Biobank, KING
classes; "fitted": three verification cohorts of about 21,800 on the fitted population; "new":
three cohorts of 20,000 on population seeds 101-103, none used in the fit):

<!-- fit-table {"type": "results", "columns": [["UKB per 10k", "simulation:ukb_like@3/new_3x20k:target"], ["v2 (4 x 20k)", "simulation:ukb_like@2/new_4x20k:ratio"], ["v3 uniform, new", "simulation:ukb_like@3/uniform_new:ratio"], ["v3 density, fitted", "simulation:ukb_like@3/fitted:ratio"], ["v3 density, new", "simulation:ukb_like@3/new_3x20k:ratio"]], "rows": [{"label": "PO pairs", "format": "{PO}", "fmt": ".1f"}, {"label": "FS pairs", "format": "{FS}", "fmt": ".1f"}, {"label": "deg2 pairs", "format": "{deg2}", "fmt": ".1f"}, {"label": "deg3 pairs", "format": "{deg3}", "fmt": ".1f"}, {"label": "two-parent ratio", "format": "{two_parent_ratio}", "fmt": ".2f"}, {"label": "FS groups", "format": "{fs_groups}", "fmt": ".1f"}, {"label": "related individuals", "format": "{related}", "fmt": ".0f"}, {"label": "RDR offspring", "format": "{rdr_offspring}", "fmt": ".1f"}, {"label": "MZ pairs", "format": "{MZ}", "fmt": ".2f"}, {"label": "same center PO / FS / deg2 / deg3", "field": "achieved", "fmt": ".2f", "format": "{same_center_PO} / {same_center_FS} / {same_center_deg2} / {same_center_deg3}"}, {"label": "FS born over 20 km apart", "field": "achieved", "fmt": ".2f", "format": "{fs_born_over_20km}"}, "participants_per_center"]} -->
| quantity | UKB per 10k | v2 (4 x 20k) | v3 uniform, new | v3 density, fitted | v3 density, new |
|---|---|---|---|---|---|
| PO pairs | 128.1 | 0.98 | 1.01 | 0.97 | 0.99 |
| FS pairs | 463.8 | 1.02 | 1.10 | 1.00 | 1.00 |
| deg2 pairs | 227.2 | 1.01 | 1.08 | 0.99 | 1.02 |
| deg3 pairs | 1369.8 | 1.02 | 1.01 | 1.00 | 1.00 |
| two-parent ratio | 0.26 | 0.96 | 0.89 | 0.89 | 0.94 |
| FS groups | 412.2 | 1.04 | 1.10 | 1.03 | 1.02 |
| related individuals | 3023 | 1.12 | 1.08 | 1.09 | 1.09 |
| RDR offspring | 946.0 | 1.03 | 1.09 | 1.02 | 1.01 |
| MZ pairs | 3.67 | (none) | 0.76 | 1.05 | 0.72 |
| same center PO / FS / deg2 / deg3 | 0.84 / 0.69 / 0.64 / 0.50 |  | 0.85 / 0.68 / 0.61 / 0.53 | 0.83 / 0.69 / 0.63 / 0.50 | 0.84 / 0.67 / 0.61 / 0.50 |
| FS born over 20 km apart | 0.14 |  | 0.15 | 0.12 | 0.12 |
| participants per center |  |  | within 10% but Wrexham (1.9x) | within 7% | within 6% but Wrexham (1.15x) |
<!-- /fit-table -->

(As before, the two-parent ratio of the "new" columns and of version 2 is the ratio of families
with two genotyped parents to families with one; the fitted column uses offspring.) The MZ pairs
are about 5 per cohort of 20,000, so their ratio moves by 0.3 between fits. Other figures on new
populations: participants with 0 / 1 / 2+ relatives 0.67 / 0.24 / 0.09 (UK Biobank 0.70 / 0.22 /
0.08), related individuals per related pair 1.50 (1.38), twins 2.34% of participants (2.27%),
women 52.7% (54.4%), full siblings per person born 1937-1970 2.36. Cost: 5.5 minutes and 11.1 GB
for the three replicates of 20,000 (12.5 minutes and 15.7 GB on the uniform map), because more
of the population is within reach.

**What is still off.**

* Birthplaces of relatives: parent-offspring pairs born within 20 km 0.74-0.78 (0.70) and over
  100 km 0.12-0.14 (0.17); third-degree relatives born 20-50 km apart 0.15-0.16 (0.07), and
  within 20 km 0.56 (0.65), the 20 km cells' artifact noted above.
* Random pairs born within 20 km 0.01 (0.04): cells of 20 km put few pairs that close.
* The share of participants with a relative by center now has UK Biobank's London pattern in
  part (Barts 0.21, Croydon 0.23, Wrexham 0.16 lowest; Newcastle 0.40, Bristol 0.42 highest;
  UK Biobank 16% at Barts to 40% at Stoke and Newcastle).
* Distant relatives: no excess, but fewer of them behind the closest relative. Measured like UK
  Biobank (exact segments of at least 4 cM through IBDkin, against UK Biobank's hap-IBD -> IBDkin
  run), the closest-relative curve matches within 3% (0.59 against 0.61 at 226.5 cM). v3 has
  0.71x / 0.67x / 0.49x UK Biobank's fourth- / fifth- / sixth-degree pairs. Nait Saada et al.'s
  23.4% at 226.5 cM is FastSMC's 10-generation totals, which run about threefold low; it is not UK
  Biobank's value. See
  [Distant relatives and population size](#distant-relatives-and-population-size).
* Women 52.7% (54.4%): the mates added are mostly men.

### Distant relatives and population size

The excess of distant relatives was put down to the population's small size (D-0130 asked for a
measurement, with no refit). It is not the cause. `validation/ukb_scale_check.py` builds
`simulation:ukb_like@3` with every setting fixed but the size: a cohort of `scale` x 20,000
drawn with the profile's yield, so the population is `scale` x 735,000 per generation and the
recruited fraction of each generation is the same at every scale. That is the comparison that
isolates size: rates of close relatives per participant depend on the fraction, not the size.
(A cohort of 20,000 from a larger population would lower the fraction too, and with it the
close relatives.) Exact IBD over segments of at least 2 cM, 2,000 sites, population seeds
101-103 (101-102 at 4x, 101 at 8x); means over replicates, with the replicate SD:

| scale | people per generation (in all) | cohort | closest relative at least 56.6 / 100 / 226.5 / 400 / 630 cM | PO / FS / deg2 / deg3 (ratio to UKB) | 226.5 cM on half / a quarter of the cohort | wall time, peak RSS |
|---|---|---|---|---|---|---|
| 0.25 | 0.18 M (2.0 M) | 5,044 | 0.98 / 0.88 / 0.618 +- 0.001 / 0.41 / 0.34 | 0.90 / 1.03 / 1.05 / 1.07 | 0.40 / 0.23 | 0.6 min, 2.1 GB |
| 0.5 | 0.37 M (4.0 M) | 10,070 | 0.98 / 0.86 / 0.609 +- 0.014 / 0.41 / 0.33 | 1.04 / 1.03 / 0.94 / 1.02 | 0.39 / 0.23 | 1.1 min, 3.8 GB |
| 1 (fitted) | 0.74 M (8.1 M) | 19,840 | 0.97 / 0.86 / 0.596 +- 0.008 / 0.39 / 0.32 | 0.94 / 0.95 / 0.95 / 0.97 | 0.38 / 0.22 | 2.0 min, 6.9 GB |
| 2 | 1.47 M (16.2 M) | 40,347 | 0.97 / 0.86 / 0.602 +- 0.002 / 0.40 / 0.33 | 0.97 / 1.00 / 0.96 / 1.02 | 0.39 / 0.23 | 9.3 min, 13.4 GB |
| 4 | 2.94 M (32.4 M) | 80,299 | 0.97 / 0.85 / 0.596 +- 0.000 / 0.40 / 0.33 | 0.99 / 0.96 / 0.98 / 0.99 | 0.38 / 0.22 | 14.2 min, 26.1 GB |
| 8 | 5.88 M (64.7 M) | 160,495 | 0.97 / 0.85 / 0.595 / 0.39 / 0.32 | 1.01 / 0.96 / 0.95 / 0.99 | 0.38 / 0.23 | 30.9 min, 52.1 GB |
| UK Biobank | | 487,661 | Nait Saada et al. (FastSMC, about threefold low): 0.646 at 56.6, 0.234 at 226.5; KING: 0.302 to third degree (about 630 cM); hap-IBD -> IBDkin (459,801): 0.968 / 0.880 / 0.606 / 0.396 / 0.299 | 1 | | |

(Times are one core, Xeon Platinum 8468 up to 2x and Xeon E5-2683 v4 at 4x and 8x, so the
step from 2x to 4x understates the slower core; peak RSS by `/usr/bin/time -v`. Most of the time
is the population build; family structure and IBD take about a quarter.)

* **Size barely moves the curve.** From 0.25x to 8x (a 32-fold range) the share at 226.5 cM goes
  from 0.62 to 0.60, and from the fitted size up it is flat (0.596, 0.602, 0.596, 0.595). A
  linear fit on log2(scale) gives -0.4 percentage points per doubling over all points and -0.1
  from 1x up. Reaching 23% would take some 90 doublings (all points) or more: no population size
  does it. Background IBD does fall as 1 / size (mean total IBD per cohort pair 0.124 cM at 1x,
  0.0155 cM at 8x), but it is not what puts a relative above 226.5 cM.
* **Close relatives stay matched** at every size (PO, FS, deg2, deg3 within 0.90-1.07 of UK
  Biobank's, in the noise of the fitted runs), as expected at a fixed fraction.
* **The recruited fraction is what moves it.** On a random half of each cohort (the same
  population at half the fraction) the share at 226.5 cM is 0.38-0.40, on a quarter 0.22-0.23,
  at every size. Each participant's closest relative above 226.5 cM is a genealogical relative
  (second cousins and closer) recruited with them; how many are recruited is set by the
  fraction, which the close-relative targets fix.
* **The 630 cM point matches** (0.32-0.33 against KING's 0.302), while the 226.5 cM target (0.234)
  is below it. Since a share at a lower threshold cannot be smaller than at a higher one, Nait
  Saada et al.'s totals run low (about threefold; see "Like for like" below), and the 23% is not
  a quantity the simulation's exact IBD should reproduce.

**Cost.** Time and memory grow about linearly with size: about 6.5 GB of peak memory per 735,000
people per generation, so the 9-hour, 128 GB job limit allows at most about 18x (13 million per
generation, about 360,000 participants) in one job. Since no size reaches 23% (and 23% is not UK
Biobank's value), there is no extrapolated size to cost.

**Recommendation.** Leave version 3 as it is; neither a larger version 4 nor a version 4 fitted to
Nait Saada et al.'s curve (D-0133). A larger population costs memory linearly and leaves the curve
where it is. The 226.5 cM target is not UK Biobank's truth; the like-for-like comparison below
shows the curve already matches.

**Nait Saada et al.'s curve is a FastSMC measurement.** Their Fig. 3a has these properties:
- It covers the 432,968 participants with birth coordinates, all ancestries, relatives kept.
- It plots each participant's largest total of FastSMC segments dated to the past 10 generations
  (minimum 1 cM).
- 226.5 cM is the expected sharing of second cousins.
Those totals run about threefold low for relatives. The figure has 9.9% at 630 cM against KING's
30.2% of participants with a relative of third degree or closer, and 1.3% at 3,000 cM, though
about 10% have a first-degree relative. The paper does not validate per-pair totals. Details:
thesisMgr `notes/nait_saada_distant_relatives.md` (task-20261210-231118).

**Like for like.** `validation/ukb_ibdkin_compare.py` runs both sides through IBDkin
(`--cutcm 4 4`, h2est's settings) and the same summary (`validation/ibdkin_summary/`):
- UK Biobank: h2est's full-EUR hap-IBD (4 cM) -> IBDkin run, 459,801 participants.
- v3: the exact segments of at least 4 cM written as hap-IBD files (`export/ibd.py`). Fitted
  size, seeds 101-103, mean ± SD.
- The total is kinship-equivalent, 4 x kinship x 3562 cM. Classes use KING's bounds
  2^-(k+1/2). Pairs are per 10,000 participants.

| quantity | UK Biobank | v3 | v3 / UKB |
|---|---|---|---|
| closest relative >= 56.6 / 100 / 226.5 cM | 0.968 / 0.880 / 0.606 | 0.970 / 0.854 / 0.591 ± 0.009 | 1.00 / 0.97 / 0.98 |
| closest relative >= 400 / 630 / 1000 cM | 0.396 / 0.299 / 0.172 | 0.390 / 0.320 / 0.184 | 0.98 / 1.07 / 1.07 |
| closest relative >= 1700 / 3000 cM | 0.127 / 0.102 | 0.123 / 0.102 | 0.97 / 1.00 |
| first / second / third-degree pairs | 591 / 231 / 1,217 | 563 / 215 / 1,319 | 0.95 / 0.93 / 1.08 |
| fourth-degree pairs | 1,902 | 1,350 ± 33 | 0.71 |
| fifth-degree pairs | 5,977 | 4,014 ± 22 | 0.67 |
| sixth-degree pairs | 15,710 | 7,671 ± 4 | 0.49 |
| participants with a fourth / fifth-degree relative | 0.278 / 0.593 | 0.221 / 0.509 | 0.80 / 0.86 |

* **No excess of distant relatives.** The closest-relative curve matches UK Biobank's within 3%
  from 56.6 to 3,000 cM. With a near-exact caller UK Biobank has 60.6% at 226.5 cM, not 23.4%.
* **Fewer distant pairs.** v3 has 0.71x / 0.67x / 0.49x UK Biobank's fourth- / fifth- /
  sixth-degree pairs per participant. The likely sources are genealogy deeper than the founders
  about 10 generations back, regional structure, and some hap-IBD false sharing near the 4 cM
  floor; this comparison does not separate them. Benchmarks of methods that use distant relatives
  will see somewhat fewer in v3 than in UK Biobank.
* The exact segments summarized without IBDkin give the same values to within 0.005.

### Cost of the stage engine at this scale

On a version-3 population of 3.5 million (one core): `Pedigree.inbreeding` of everyone 138 s; a
shared effect `by: kinship` 49 s, or 0.8 s with `inbreeding: false`; referral by `degree_2` 6 s
and by `degree_3` 11 s. At UK Biobank-like scale (6-12 million) these grow about linearly: use
`inbreeding: false` for kinship-shared effects in repeated fits.

### Smallest population

ukb_like needs about 20,000 people per generation (a cohort of about 540) for its match on
assessment center. At 10,000 per generation (cohort 272, seed 1, versions 4 and 5, with any
founders) a few centers' bins hold too few people at risk for the recruitment rate (one bin has
2 people where 10.4 are needed, another none), and sampling stops with "a rate of 0.02869 and
the match target cannot both be met ... (the largest feasible rate is 0.005515)". At 20,000
the tightest center bin allows a rate of 0.256, well above 0.0287. Smaller studies can sample
uniformly from the population instead.

## Founders: realistic founders (version 4)

Until version 3 the founders are independent: every site in linkage equilibrium, frequencies
uniform on 0.05-0.95. That gives a mean heterozygosity of 0.365, against 0.168 on UK Biobank's
array, and no LD, so IBD callers, phasing and LD-based methods look better than they would on real
data. Version 4 (D-0134) keeps everything else and sets the population's `founders: realistic`:
`founders.realistic`, `Copying` founders over a base whose root frequencies follow the array's
spectrum. The generic profiles keep independent founders by default (theory checks stay exact)
and take `founders="realistic"` as an option.

**The spectrum** (`founders.spectra`, dataset `ukb_array`, aggregates only). It is a histogram of
minor allele frequencies over the 716,197 autosomal sites of the UK Biobank array (UK BiLEVE and
UK Biobank Axiom arrays; Bycroft et al. 2018), as phased by Loh et al. (all 487,409 people;
plink2 `--freq`), with 0.01-wide bins above 5% and finer ones below. A site's root frequency
`p0` is drawn by bin, then uniformly within the bin, and either allele is the minor one with
probability 1/2. The array's numbers: mean `2pq` 0.168; 51% of sites with MAF below 5% and 16%
below 1%; 35 sites monomorphic. Derivation: `validation/array_spectrum.py freq`.

**The LD** (`validation/array_spectrum.py ld` and `fit`). On 5,000 random people,
chromosomes 2, 8, 15 and 22, sites with MAF of at least 1% (166 per cM), with the HapMap II
GRCh37 genetic map, r^2 with the sampling term removed:

| distance (cM) | 0-0.002 | 0.005-0.01 | 0.02-0.035 | 0.05-0.075 | 0.1-0.15 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|---|
| array mean r^2 | 0.082 | 0.070 | 0.050 | 0.028 | 0.014 | 0.0057 | 0.0029 | 0.0014 | 0.0004 |
| model | 0.083 | 0.078 | 0.066 | 0.049 | 0.029 | 0.010 | 0.0030 | 0.0005 | 0.0000 |

and a mean LD Score (1 cM window) of 4.32. `Copying`'s r^2 is `exp(-2 rho d) / (P - 1)`: the
short-range r^2 fixes the panel size, `P = 13`, and the LD Score then fixes the switch rate,
`rho = 417` per Morgan (r^2 falls by a factor e over 0.12 cM), so the model carries the array's
total LD. Its decay is a single exponential: about twice the array's r^2 at 0.02-0.3 cM, and too
little beyond 0.5 cM. LD shows at array density; on the default genome slot (10,000 sites, about
3 per cM) neighboring sites are nearly unlinked.

**Rare variants: the overlay** (D-0135). Copied alleles take the panels' frequencies, multiples
of 1/13, so on its own the panel fixes most alleles rarer than about 4%: only about 52% of the
array's sites would be polymorphic in the founders. `Copying(overlay_maf=...)` therefore draws
every site whose root minor allele frequency is below a cut independently, at the frequency of
the leaf the haplotype is copying at that site, instead of copying it; `REALISTIC` sets
`overlay_maf="auto"`, a cut of `1/(2P)` = 0.038, which puts about 45% of the array's sites in the
overlay. Overlay sites carry no LD. `p0` stays the model's root frequency (D-0099, D-0101), and
causal sites are drawn among polymorphic ones (D-0102). What it achieves
(`validation/realistic_founders_check.py`, all 716,197 array sites): with 150,000 founders, 89% of
sites are polymorphic (81% of copied sites, nearly all overlay sites) and the mean heterozygosity
is 0.156, against the array's 0.168; with 5,000 founders, 86% and 0.156. The price is LD: among
sites with MAF of at least 1% (5,000 founders, chromosomes 1, 7, 14 and 21), about a third are
overlay sites without LD, so the mean r^2 is about 0.030 at 0.002-0.005 cM (array 0.078) and 0.025
at 0.02-0.035 cM (array 0.050), and the mean LD Score is 2.1 (array 4.3); between copied sites the
LD is the fitted model's above. The overlay is a shortcut: ideally the simulator would support rare variants
fully, with realistic haplotype structure (for example a coalescent with recombination), rather
than drawing them without LD.

**The fit carries over.** The founders' genotypes do not enter the genealogy: pedigree, births,
places and recruitment draw from their own random streams. Three cohorts of about 20,000 (seeds
101-103, 2,000 sites) from versions 3 and 4 gave identical members, pairs and every row of the
family-structure table. The record `fits/ukb_like/4.json` is entered: version 3's knobs, targets
and method, with this check as its first result (`v4_equals_v3`), and version 3's results after
it.

**Cost** (Xeon, `/usr/bin/time -v`; `validation/realistic_founders_cost.py`). Founders alone at
UK-like size, 800,000 founders on 10,000 sites, drawn in full: independent 48 s and 2.1 GB,
realistic 42 s and 2.4 GB (before this version's change to `Copying`, 313 s). Drawn on demand
(`storage_options: {lazy_founders: true}`, the default on a mosaic population since the
genomes-on-demand default): realistic founders hold only the panels and switch
probabilities (26 MB at 10,000 sites, 25 MB at 716,197). Reading 20,000 haplotypes over 716,197
sites took 18 s and 0.3 GB. Whole cohorts at the array's density (716,197 sites, 8,000
participants, on demand, chromosome 22's dosages read): version 3 55 s and 2.7 GB, version 4 56 s
and 2.6 GB. Drawn in full, such a population's 294,000 realistic founders would need at least 53
GB of packed alleles (falconer's bench ran out of memory at 48 GB), which is why `Copying` is now
drawn on demand.

**Drawing on demand.** `Copying` draws its panels up front. Each founder haplotype then copies
them through a counter-based (SplitMix64) stream of its own, with three uniforms per site: one
decides a switch (probability `1 - exp(-expected switches in the gap)`, certain at a
chromosome's first site), one chooses the new panel row, and one draws the allele at an overlay
site. That is the Poisson copying
process exactly, since only a gap's last switch matters and its row is a fresh draw. Any
haplotype and range of sites can be drawn alone, looking back to the last switch before the range,
so lazy and full draws give the same alleles.

**Beyond the shortcut.** Founders from a model of population history (a coalescent or forward
simulation as a deep-time layer under the pedigree, with the full spectrum, rare variants on
real haplotype backgrounds and selection by annotation) are studied in
[deep_time_design.md](deep_time_design.md) (not implemented).

## Crossover mode (all versions)

Since 2026-12-14 (D-0158) every version draws its crossovers in the store's default keyed mode
(counter-based generator keyed by seed, child and parent; `docs/architecture/beta_design.md`,
section 4.4.2) instead of from the generation's random stream. The genealogy, recruitment and
fit are unchanged; a seed gives other genomes than before, and the counts reported below that
depend on realized genomes (relative pairs found by KING, for example) moved within sampling
noise. On this profile keyed mode is about 25-30% faster and uses about 40% less peak memory at
60,000 people (876 s and 19.7 GB before, 651 s and 11.7 GB after). Stream mode is
`storage_options: {crossover_draw: stream}`.

## Crossover interference (version 5)

Version 5 (`population:uk_1900_1970@5`, `ascertainment:ukb_like@5`, `simulation:ukb_like@5`;
D-0145) is version 4 with `interference_nu: 4`: the population family sets
`GenomeMap.with_interference(4)` on the genome slot's map, so every meiosis draws its crossovers
from the gamma-renewal chiasma model (`docs/architecture/beta_design.md`, section 4.4.1) instead
of Haldane's Poisson process. The UK-like profiles aim to reproduce UK Biobank's data as closely
as possible, and real meioses have interference: Haldane's model makes the spread of realized
relatedness about 10% too wide for full siblings through second cousins
(`docs/validation/ibd_by_relationship.md`), which matters for sibling and cousin regression.
Generic and simple profiles keep Haldane's meiosis, which keeps their theory checks exact.

**What is the same.** Meioses draw from their own random stream, so for a seed version 5 has
version 4's pedigree, sexes, birth years, twins, places and cohort: three cohorts of about 20,000
(seeds 101-103, 2,000 sites; `validation/ukb_like_interference.py`, job 62574786) gave identical
populations and cohort members. The fitted parameters are version 4's and the record
`fits/ukb_like/5.json` is entered from version 4's, with this check first (`v5_equals_v4`).

**What changes.** The genomes, and so whatever reads realized relatedness. KING classes do: per
10,000 participants, second-degree pairs are 206 (SD 4) against version 4's 215 and UK
Biobank's 227 (0.91x against 0.95x), third-degree pairs 1,343 against 1,333, and second plus
third degree 1,549 against 1,548. Pairs close to the second-degree bound cross it less often when
the spread is narrower; most of them are first cousins, which outnumber second-degree pairs.
`mpf_scale` was fitted to KING's second-degree pairs under Haldane's meiosis and is not refitted
here; a refit with interference would be a new version.

**Cost.** The gamma model draws a coin and a gamma spacing per chiasma (about 71 chiasmata per
meiosis on this map) on one thread, against a Poisson count per chromosome and one uniform per
crossover for Haldane: 9.6 s per 1.6 million meioses against 3.2 s on one core (8.7 s against
2.3 s on four; job 62574853). A cohort of 20,000 (10 generations of about 735,000, 2,000 sites,
two cores) took 141 s against 84 s to build, and the same 12 GB.

## Known deviations of the rounds model (versions 1-7)

Audit batch 5 found three defects in the rounds mating model that every released version
simulates; the code now corrects them as `Mating` revision 2 (names provisional), and the
family's `mating_revision` parameter keeps the released versions at revision 1 so that their
digests and populations do not change (checked bit for bit on pedigree-only builds of every
released population profile, and in studies with a given seed). A study whose seed is derived
(`seed: {project, replicate}`) gets a new seed once, because the completed spec now records the
revision and the seed is derived from its digest (accepted, D-0250). A spec completed, or a
population saved, before the field existed has no `revision`; it decodes to revision 1, the
behavior it was made with, while a new sheet or `Mating()` in code gets 2 (D-0250). By D-0242 no corrected rounds version is made: versions 1-7 stay
as released, with the deviations below, `mpf_scale` is not refitted, and version 8 moves to the
yearly mating model, which does not use rounds. Revision 2 is the default of `Mating` itself and
is available to user-built profiles through `mating_revision: 2`.

- **Matching rounds are not nested (#4).** Revision 1 draws every round's participants from all
  adults, so the number of mates $K$ does not follow the partner curve $q$: under `uk_1970`,
  $P(K \ge 2) = 0.198$ (intended 0.163), $P(K \ge 3) = 0.007$ (0.032) and nobody has four
  mates (0.0095). Revision 2 draws round $k$ from the people whose round $k - 1$ union was kept.
- **The age index is standardized over both sexes pooled (#19).** With a 3-year sex gap against
  a within-sex SD of about 9 years this attenuates the partners' age correlation slightly
  (about 0.897 for `age_assortment` 0.9). Revision 2 standardizes within each sex.
- **The offspring pmf splits children over three or more mates non-uniformly (#20).** Each
  probability of the `ukb_parents` and `uk_1970` tables moves by at most $2 \times 10^{-4}$.

Effect of revision 2, measured on pedigree-only builds of the released versions with
`mating_revision` 1 and 2 (the last mating step; information only, nothing is refitted):

| version, per generation | revision | $P(K \ge 2)$ | $P(K \ge 3)$ | $P(K \ge 4)$ | $E[K(K-1)]$ | half sibs per person | mates' birth-year correlation |
|---|---|---|---|---|---|---|---|
| 1 (`uk_1970`), 20,000, 4 seeds | 1 | 0.198 | 0.0070 | 0.0001 | 0.424 | 1.17 | 0.896 |
| | 2 | 0.163 | 0.0323 | 0.0095 | 0.512 | 1.42 | 0.899 |
| 2 (`mpf_scale` 0.25), 20,000, 4 seeds | 1 | 0.051 | 0.0004 | 0 | 0.103 | 0.36 | 0.895 |
| | 2 | 0.041 | 0.0081 | 0.0023 | 0.128 | 0.47 | 0.900 |
| 5 (map, `mpf_scale` 0.1), 800,000 | 1 | 0.0202 | 0.00007 | 0 | 0.041 | 0.159 | 0.890 |
| | 2 | 0.0163 | 0.0032 | 0.0008 | 0.050 | 0.194 | 0.893 |

The birth-year correlations of versions 1 and 2 average three of the four seeds. The intended values are $q$ itself and $E[K(K-1)] = 2\sum_k k\,q_k$ (0.512, 0.128 and 0.051).
Revision 2 changes the number of half siblings by about +20% to +30% at the same `mpf_scale`;
full siblings do not change. On the map, nesting needs at least two continuing unions per cell
and round, so in small cells the later rounds thin out: version 5 at 20,000 per generation
(median cell about 140 adults) realizes $E[K(K-1)] = 0.042$ under revision 2 (0.039 under
revision 1) and no change in half siblings beyond noise, against 0.050 at its fitted 800,000.

## Structured founders (opt-in, any version with a map)

Founders can come from a few regions of the map instead of one deme (D-0198 to D-0204; the
"good-enough" structure of 2026-12-18, D-0208). It is a free option of the population family,
`structured_founders`, off by default: with it off every registered version builds exactly as
before (same digests and specs), and no version sets it. Making it part of a version is a
decision for the user. The parts are documented in three places:

- `docs/architecture/regions.md`: the region map (`population.regions.RegionMap`) and how the
  map's cells are split into regions (Part B);
- `docs/architecture/structured_founders.md`: founder counts and placement by region, the
  minimal regional history and the founder sources (Part A);
- `docs/architecture/founder_ibd_analytic.md`: analytic founder IBD by region pair, region shares
  down the pedigree and IBD by birth cell (Part C).

**Glossary.**

- **Cell**: one deme of the map (`Structure.map`; 20 km squares).
- **Region**: a group of cells; one deme of the founders' history. K regions.
- **Region map**: each cell's region, with the regions' names, isolate flags, adjacency and
  populations (`RegionMap`).
- **Isolate**: a region cut out by a fixed rule (Orkney and Shetland; the Hebrides and the far
  northwest), not by the population split.
- **Hand-off**: the generation where the founders' history stops and the forward run-in starts,
  `generations` before today.
- **Regional history**: K regional demes sharing an effective-size curve, joined by migration,
  merging into the curve's deme `t_merge` generations above the hand-off (`RegionalHistory`).
- **Founder source**: what says which region each founder comes from and draws their genomes:
  msprime on the regional history (`MsprimeFounders`), or shortcut founders (`ShortcutFounders`,
  a slot that cannot build yet).

**The option.**

```yaml
structured_founders:
  regions: 6            # K: split the map's cells into K regions of about equal population;
                        # or a region map, RegionMap.to_dict() (one region per cell of the map)
  isolates: false       # with an int K: add the two isolates as regions of their own
  source: msprime       # or shortcut: accepted with any founders model and with a
                        # size_curve, refused at build until shortcut founders exist
  history:              # RegionalHistory keywords
    curve: uk_fitted@2  # default: the coalescent's (or size curve's) history, if it is a curve
    migration: 0.001
    layout: islands     # or stepping_stone (neighbors from the region map's adjacency)
    t_merge: 100
```

It needs a map; source `msprime` needs `founders: coalescent`. The founders, as many as before, are split among the
regions in proportion to their populations; each region's founders are placed on its cells in
proportion to the cells' sizes (the population's `deme_map`, K x cells). The family's
`coalescent` keywords other than the history (chromosomes, genetic map, DTWF window, library)
go to the regional history's `founders.Coalescent`, with `runin = generations` and the curve's
size kept at the hand-off. A panmictic run-in is refused with more than one region
(`founders.check_panmictic_runin`). With an int K the regions are made on the map's populated
cells at the build's size (`regions_for_structure`), so they follow `min_size`; the family's
`region_map(n)` and `founder_source(...)` return them. Usage:
`profiles.population("uk_1900_1970@7", structured_founders={"regions": 4})`; a pedigree-only
build (`skip="pedigree_only"`) reads the founders' regions without running msprime.
