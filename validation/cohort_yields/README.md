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

Runs after 2026-12-16 15:00 were small Slurm jobs (one core, `--nice=10000`, from pinned
detached worktrees), per the user's relaxation of the compute gate for this stream.

**Yields** (births tail, the profile's own; mean and standard error over 6 seeds, 2 draws each):

| latest generation | y_0 | y_-1 | y_-2 | cohort / latest |
|---|---|---|---|---|
| 20,000 | 0.00101 (0.00009) | 0.02845 (0.00027) | 0.00421 (0.00014) | 0.0383 (0.0004) |
| 73,530 | 0.000746 (0.000026) | 0.02390 (0.00009) | 0.00375 (0.00012) | 0.0323 (0.0001) |
| **300,000 (stored)** | **0.0008003 (0.000015)** | **0.02322 (0.00006)** | **0.003537 (0.00006)** | **0.03134 (0.00006)** |

Generations born about 1985 (0), 1955.5 (-1) and 1926 (-2), each with SD 8.7 years; earlier
generations contribute nothing (one generation -3 member in the 12 cohorts of
one check, under 0.01%). **The yields fall with the size**, roughly as an excess
proportional to 1/N (probably the density map's 50-person floor per cell, which gives small
populations relatively more people in sparse places; not checked). The stored yields are those
at 300,000 in the latest generation (cohorts of about 9,400), the largest measured; the large-N
limit is about 0.031.

**Transfer between trajectories.** Under a flat tail the yields are 0.000734 / 0.02425 / 0.00362
(sum 0.02860) at 73,530 and 0.000764 / 0.02313 / 0.003506 (sum 0.02740) at 300,000; the births
tail's yields predict the flat sum within -0.7% and +0.6% (about 1-2 SE). Generation -1's yield
is up to 1.5% higher under the flat tail at the smaller size, as expected from the design:
participation matches UK Biobank's birth-year deciles at a fixed overall rate among those
reached, so a generation that is relatively smaller gets slightly more of each birth year's
places. The effect on the cohort size is within the seed noise.

**Requested against realized** with the stored yields (seeds 11-16, not used in the measurement,
2 draws each; mean and SE over seeds):

| asked | births tail: N_latest, realized (SE), ratio | flat tail: N_latest, realized (SE), ratio |
|---|---|---|
| 10,000 | 319,048; 9,951 (33); 0.995 | 362,882; 9,981 (28); 0.998 |
| 5,000 | 159,524; 5,038 (21); 1.008 | 181,442; 5,045 (31); 1.009 |
| 2,500 | 79,764; 2,582 (23); 1.033 | 90,722; 2,617 (16); 1.047 |

The cohort comes out at the size asked within about 1% from 5,000 up, under both trajectories,
with the same yields; at 2,500 it is 3-5% large (the size effect above). With version 5's single
yield (0.0272) a 10,000 cohort under the births tail would have come out about 15% large.
Earlier, with the yields measured at 73,530, a 2,500 cohort came out at 1.015 (births) and 1.013
(flat), and a 10,000 cohort at 0.974 and 0.970.

**Split across generations and birth years.** Share of the cohort by generation (0 / -1 / -2),
realized (the 10,000 check) against the share implied by UK Biobank's birth-year deciles (uniform
within deciles) and who is born in each year in the simulation (the 300,000 measurement):

| tail | realized | implied by UK Biobank's years |
|---|---|---|
| births | 0.025 / 0.852 / 0.123 | 0.031 / 0.842 / 0.127 |
| flat | 0.028 / 0.843 / 0.130 | 0.034 / 0.833 / 0.133 |

The cohort's birth-year deciles (10,000 check, births tail) are 1937.0, 1941.1, 1944.1, 1946.2,
1948.3, 1950.4, 1953.2, 1956.1, 1959.8, 1963.9, 1971.0 against UK Biobank's 1937, 1941, 1944,
1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971 (flat tail and every other size: within 0.4
years too). Generation 0 supplies slightly less than implied (2.5% against 3.1%), probably
because its few eligible members (born 1966-1970) have fewer recruited relatives to be referred
through; not checked.

## Results: the yearly model (`uk_yearly_provisional`, arm A)

The provisional UK fit of the yearly mating model (`profiles.mating_fit.fitted_model(
"uk_yearly_provisional", arm="A")`) in the same reduced population (its per-generation
`overrides` under the births tail; its constant-size rules, `with_overrides=False`, under the
flat tail). It is not a simulation profile, so nothing reads yields from it yet; its yields are
reported here and proposed for its fitted profile (`profiles/data/mating_fits/`).

**It needs its own yields.** Its generations are born earlier and with a narrower spread than the
rounds model's: generation means 1982.1, 1952.1 and 1923.0, SD 6.0 (rounds: 1985.0, 1955.5,
1926.0, SD 8.7), so more of the cohort comes from generation -1. (Generation -1 at 1952.1 rather
than the fit's anchor of 1955.5 is the fit's own: the mating-fit comparison run shows the same.)

| latest generation | tail | y_0 | y_-1 | y_-2 | cohort / latest |
|---|---|---|---|---|---|
| 73,530 | births | 0.000347 (0.000030) | 0.02756 (0.00024) | 0.002563 (0.000079) | 0.03477 (0.00027) |
| 73,530 | flat | 0.000237 (0.000031) | 0.02778 (0.00031) | 0.002801 (0.000089) | 0.03083 (0.00028) |

The births tail's yields predict 0.03047 under the flat tail (-1.2%); generation 0 and -2's
yields differ more between the trajectories than the rounds model's, because the flat run uses
the constant-size rules, which move each generation's birth years by 0.2-0.7 years.

Requested against realized (2,500 asked, the births-tail yields above, seeds 11-16): births tail
N_latest 71,752, realized 2,535 (SE 18), ratio 1.014; flat tail N_latest 82,050, realized 2,547
(SE 5), ratio 1.019.

Split (0 / -1 / -2), births tail: realized 0.010 / 0.911 / 0.079 against 0.019 / 0.902 / 0.079
implied by UK Biobank's birth years. The cohort's birth-year deciles are 1937, 1941, 1944, 1946,
1948, 1949.9, 1952.5, 1955.5, 1959.1, 1963.2, 1970 against UK Biobank's 1937, 1941, 1944, 1946,
1948, 1950, 1953, 1956, 1960, 1964, 1971: the upper deciles are 0.5-1 year early, as in the
mating-fit runs (the yearly model draws whole birth years; the last decile is the window's end).
