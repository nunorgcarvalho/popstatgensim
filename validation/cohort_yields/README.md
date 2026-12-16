# Per-generation cohort yields (`simulation:ukb_like@6`)

2026-12-16. Local runs on one shared core (no Slurm, the user's gate of 2026-12-16). Outputs:
JSON in `/n/scratch/users/n/nur479/cohort_yields` (prunable), aggregates only.

## What and why

A simulation profile sized its population as `n_cohort / cohort_yield` per generation, which
assumes every generation has the same size. Under `population:uk_1900_1970@6`'s births-shaped tail
(D-0174) the cohort's main generation (-1, born about 1941-1970) is 1.15 times the latest, so
cohorts came out about 15-19% larger than asked. Profiles can now state per-generation yields
(`generation_yields`, see `docs/profiles/authoring.md`): `y_g` is the fraction of generation `g`
(0 the latest) in the cohort, and the latest generation's size is
`N_latest = n_cohort / sum_g s_g y_g`, with `s_g` from the population's trajectory.

## Method

`run.py` builds reduced populations: the last 8 generations of the profile's trajectory (relative
sizes at the profile's sizing of a 20,000 cohort), scaled so the latest generation has the size
asked for, independent founders, pedigree only (`@6`'s mating, ages and geography: those of `@5`).
UK Biobank's birth window (1937-1970) recruits from generations 0, -1 and -2 only, all inside the
6-generation tail. The ascertainment's universe is every individual of every generation; a person
is eligible by birth year alone, whatever their generation.

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/cohort_yields/run.py measure --tail ew_births
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/cohort_yields/run.py measure --tail flat
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/cohort_yields/run.py check --n-cohort 2500 --seeds 11 12 13 14 15 16
# the yearly model's provisional UK fit (arm A), its own yields:
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/cohort_yields/run.py measure --model yearly_A --seeds 1 2 3
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/cohort_yields/run.py check --model yearly_A \
    --yields '{"0": ..., "-1": ..., "-2": ...}' --seeds 11 12 13
```

## Results: the rounds model (`ukb_like@6`)

**Yields** at 73,530 in the latest generation (cohorts of about 2,375), 6 seeds x 2 draws; mean
and standard error over seeds:

| generation | born (mean, SD) | y_g, births tail (stored) | y_g, flat tail |
|---|---|---|---|
| 0 | 1985.0, 8.7 | 0.000746 (0.000026) | 0.000734 (0.000036) |
| -1 | 1955.5, 8.7 | 0.02390 (0.00009) | 0.02425 (0.00022) |
| -2 | 1926.0, 8.8 | 0.00375 (0.00012) | 0.00362 (0.00006) |
| cohort / latest | | 0.03230 (0.00012) | 0.02860 (0.00023) |

Earlier generations contribute nothing. The births tail's `y_g` predict 0.02840 under the flat
tail (-0.7%, about 1 SE): they transfer. Generation -1's yield is 1.5% higher under the flat
tail (1.5 SE), as expected from the design: participation matches UK Biobank's birth-year
deciles at a fixed overall rate among those reached, so a generation that is relatively smaller
gets slightly more of each birth year's places.

**Requested against realized** (cohort of 2,500 asked, seeds 11-16 not used in the measurement,
2 draws each; the latest generation sized from the stored `y_g`):

| tail | N_latest | realized (SE over seeds) | ratio |
|---|---|---|---|
| births (the profile's) | 77,400 | 2,538 (18) | 1.015 |
| flat | 88,042 | 2,533 (25) | 1.013 |

Version 5's single yield (0.0272) would have asked for 91,912 in the latest generation and
given about 2,970 under the births tail (+19%). The remaining 1.3-1.5% is about 2 SE of the
seed noise of the check combined with that of the measurement (0.35%); it may be noise or a
small size effect (the yields depend on the size, see below).

**Size dependence.** At 20,000 in the latest generation (one seed, one draw) the cohort over the
latest generation was 0.038 against 0.032 at 73,530: the yields are measured at the scale of the
reduced runs and should be rechecked for cohorts far from 2,500 (a 20,000 cohort needs about
620,000 in the latest generation, beyond the local budget).

**Split across generations and birth years.** Share of the cohort by generation (0 / -1 / -2),
realized against the share implied by UK Biobank's birth-year deciles (uniform within deciles)
and who is born in each year in the simulation:

| tail | realized | implied by UK Biobank's years |
|---|---|---|
| births | 0.023 / 0.852 / 0.125 | 0.030 / 0.843 / 0.127 |
| flat | 0.026 / 0.848 / 0.127 | 0.033 / 0.835 / 0.131 |

The cohort's birth-year deciles (births tail) are 1937.0, 1941.0, 1944.1, 1946.2, 1948.3, 1950.4,
1953.2, 1956.0, 1959.8, 1963.8, 1971.0 against UK Biobank's 1937, 1941, 1944, 1946, 1948, 1950,
1953, 1956, 1960, 1964, 1971 (flat: within 0.4 years too). Generation 0 supplies slightly less
than implied (2.3% against 3.0%); probably because its few eligible members (born 1966-1970)
have fewer recruited relatives to be referred through, not checked.
