# UK fit of the yearly mating model (PROVISIONAL)

2026-12-16. A first fit of `mating.YearlyMating` for the UK, to be
rerun after the dispersal refit. Everything is reproduced from `config.yaml` by one command:

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py all \
    --config validation/mating_fit_uk/config.yaml
```

Each stage also runs alone (`baseline`, `anchor`, `ways`, `multimate`, `cohort --arm A|B`,
`compare`, `costs`, `export`, `report`; `--resume` continues a stopped stage; `--set key=value`
overrides a config entry by dotted key, e.g. `--set compare.scale=1.0`). Outputs are JSON in
the config's `out` (aggregates only); `report` prints the tables and writes `report.md`; `export`
writes the fitted profile `profiles/data/mating_fits/uk_yearly_provisional.json`
(`profiles.mating_fit.fitted_model("uk_yearly_provisional", arm="A")`). All results here were
computed on one core (the user's compute gate of 2026-12-16: local runs only, no Slurm).

## Design

1. **Baseline** (`baseline`): one rule set at constant size, generic founders, 20,000 per
   generation, 8 generations, stability terms on; 9 fitted inputs (never-mated propensity peak
   and age, again-mating rate, parity factors 1-3, male age shift, fecundity spread, the
   midpoint of fertility's decline with age). Targets: `profiles/data/mating_targets/uk_1900_1940.yaml`
   (every entry with its source). Exact birth years in this stage, so parent ages are the
   mechanism's own (the stationary recording rule widens recorded parent-child gaps at a narrow
   spread). Separation fixed at about 10% by 10 years (ONS divorces of 1965 marriages).
2. **The UK population** (cohort stages): the last 8 generations of the run-in of
   `population:uk_1900_1970@6` (the size curve's census above the tail, then the 6 generations
   shaped by England and Wales births, D-0174, R = 30, D-0175), at the size of a 20,000 cohort
   (n / yield = 735,294 in the latest generation) times each stage's `scale`, with independent
   founders 8 generations before the latest. Geography, places and ascertainment are version
   5's (`@6` differs only in the size curve and coalescent founders, which the reduced run
   replaces). Pedigree classes through the third degree within the cohort need only the last six
   generations, so the 22 earlier run-in generations are left out. The yearly model's affinity
   adds a Gaussian kernel of 7 km on the mating deme's coordinates (mates mostly within the 20 km
   cell, as in the rounds model's within-deme mating; without it the cohort's full-sibling pairs
   halve). The founders' mean birth year is set (`anchor`) so that generation 7 (the cohort's
   main generation) is centered on 1955.5, the center of England and Wales births' 1941-1970
   generation.
3. **Three ways of meeting the tail's sizes** (`ways`): (a) the fertility level alone (the soft
   size regulation's solve), (b) the share who ever mate (per-generation offsets of the
   never-mated propensity peak, logit scale), (c) parity progression (per-generation offsets of
   the three parity factors, log scale). (b) and (c) are calibrated by a secant iteration per
   generation so that the solved fertility level stays at its value above the tail.
4. **Multi-partner fertility** (`multimate`): the cohort's rates along a re-mating path
   (separation and the again-mating rate times k) at about 1.6%, 5% and 10% of mothers with
   offspring by two or more mates. Half siblings are degree-2 pairs; UK Biobank's counts cannot
   separate them from other degree-2 pairs, so the data constrain only the total.
5. **Cohort fit** (`cohort`): UK Biobank's PO, FS, deg2 and deg3 per 10,000 (KING counts,
   compared on pedigree classes) within `ascertainment:ukb_like@5` cohorts, against two target
   sets: `targets:ukb_family_counts@1` as published (all KING pairs) and the corrected `@2`
   (pairs of the 188 participants with excess relatives, field 22021 = 10, removed: deg3 1370 to
   1257 per 10,000). Parameters: the share of each tail generation's size change carried by way
   (b) (its calibrated offsets times the share; the fertility level takes the rest; way (c) was
   left out to keep the design within one local core), the re-mating factor, and in
   arm B the founders' birth-year spread (range 8-12; arm A fixes it at 6). A central composite
   design at common seeds, a quadratic response surface per statistic, the cost minimized on the
   surface, then the minimizer evaluated at the fit's seeds and at fresh seeds.
6. **Comparison** (`compare`, `costs`): the rounds model (`@6`'s mating and birth-year model, same
   reduced population, same seeds) against both arms.

## Results (provisional, 2026-12-16)

The full tables are in `report.md` in the output directory (`report` rebuilds it). The cohort
comparisons are at scale 0.1: about 74,000 per generation and a cohort of about 2,500, so the
seed noise is large (about ±12 on PO and ±50 on deg3 per seed mean). The rates are per 10,000
pairs on pedigree classes. Stage D's rounds `ped_*` row at 20,000 is PO 124, FS 474, deg2 190,
deg3 1111.

**Baseline.** All 9 inputs are identified. Out of seed:
- offspring shares: childless 0.184, one 0.200, two 0.291, three 0.170, 4+ 0.155;
- mother's age at births 27.6 (SD 5.28); mates' age gap 2.65;
- multi-mate mothers 1.7%;
- checks: full siblings per child 2.09 (target 2.23); separated by year 15 0.105.

**Three ways** of meeting the tail's sizes, at 1.6% multi-mate mothers (PO / FS / deg2 / deg3):

| way | PO | FS | deg2 | deg3 |
|---|---|---|---|---|
| (a) fertility level | 165 | 403 | 218 | 1024 |
| (b) share who ever mate | 149 | 406 | 222 | 1240 |
| (c) parity progression | 139 | 411 | 234 | 858 |

Only (b) raises deg3. It keeps sibships in the shrinking generations, which gives more aunts
and uncles and so more cousins. It also swings childlessness to 0.36-0.38 in the shrinking
generations (ONS: 11-21%). Way (b) cannot absorb the +55% generation alone: its offset hits the
cap and the fertility level rises there.

**Re-mating** along the re-mating path, at constant size:

| re-mating factor | multi-mate mothers | separated by year 15 |
|---|---|---|
| x1 | 2.4% | 0.11 |
| x2 | 5.1% | 0.21 |
| x4 | 11.5% | 0.38 |

In the cohort, re-mating moves degree 2 from aunts and uncles to half siblings:

| fit | half siblings | aunt/uncle pairs |
|---|---|---|
| arm A, re-mating free | about 95 | 140 |
| arm A, capped at 5% | about 31 | 175 |

Grandparent pairs are absent (the birth window is 1937-1970).

**Cohort fits** (out of seed, 3 fresh seeds). Five variants per arm: the v1 and v2 target sets,
each with re-mating free and capped at 5% multi-mate mothers, plus v2 with the degree-2
birth-year gap bins:

| arm | variant | ever-mating share | re-mating | founders' SD | multi-mate | PO | FS | deg2 | deg3 |
|---|---|---|---|---|---|---|---|---|---|
| UK Biobank | v1 | | | | | 128 | 464 | 227 | 1370 |
| UK Biobank | v2 | | | | | 128 | 464 | 227 | 1257 |
| A | v1 free | 0.85 | x4 (bound) | 6 | 11.6% | 111 | 448 | 236 | 1305 |
| A | v2 free | 0.22 | x4 (bound) | 6 | 12.4% | 107 | 433 | 245 | 1193 |
| A | v1 cap 5% | 1.00 | x1.97 | 6 | 5.0% | 118 | 408 | 207 | 1284 |
| A | v2 cap 5% | 0.88 | x1.60 | 6 | 4.0% | 112 | 394 | 213 | 1269 |
| A | v2 + gaps | 0.19 | x4 (bound) | 6 | 12.2% | 90 | 420 | 230 | 1145 |
| B | v1 free | 0.45 | x4 (bound) | 9.4 | 11.3% | 107 | 472 | 197 | 1301 |
| B | v2 free | 0.15 | x4 (bound) | 9.1 | 11.6% | 107 | 474 | 214 | 1288 |
| B | v1 cap 5% | 1.00 | x1.30 | 8.0 (floor) | 2.8% | 112 | 442 | 190 | 1368 |
| B | v2 cap 5% | 0.99 | x1.00 | 8.0 (floor) | 2.0% | 103 | 426 | 176 | 1285 |
| B | v2 + gaps | 0.00 | x4 (bound) | 8.0 (floor) | 12.1% | 122 | 466 | 216 | 1222 |

**Degree-2 birth-year gaps.** Shares of degree-2 pairs by absolute birth-year gap:

| source | 0-9 years | 10-19 years | 20+ years | mean gap |
|---|---|---|---|---|
| UK Biobank (excess-relatives pairs removed, n = 10,612) | 0.31 | 0.43 | 0.26 | 14.3 |
| rounds | 0.17 | 0.30 | 0.53 | 18.7 |
| yearly arm A, re-mating free | 0.27 | 0.44 | 0.29 | 15.0 |
| yearly arm A, capped | 0.21-0.22 | 0.43-0.48 | 0.31-0.35 | 16.0 |
| yearly arm B, re-mating free | 0.24-0.26 | 0.36 | 0.38-0.40 | 16 |
| yearly arm B, capped | 0.13 | 0.40 | 0.46 | 18.5 |

**Rounds @6 against the yearly fits** (the v1 fit, 4 seeds, seed SD in brackets):

| model | PO | FS | deg2 | deg3 |
|---|---|---|---|---|
| rounds @6 | 130 (12) | 525 (26) | 189 (24) | 1210 (38) |
| yearly A | 110 (2) | 437 (36) | 231 (4) | 1339 (25) |
| yearly B | 106 (8) | 484 (29) | 214 (18) | 1395 (55) |

The cohort birth-year deciles match UK Biobank's within about one year for all three models.

**Cost on one core:**

| model | 20,000 per generation | 74,000 per generation |
|---|---|---|
| rounds | 0.9 s per generation | 1.0 s per generation |
| yearly | 4.0-4.2 s per generation | 27 s per generation (about n^1.5) |

Peak memory is under 0.5 GB at both scales.

At full size (735,294 in the latest generation), rounds takes 4.1 s per generation with a peak
of 1.4 GB. The yearly model did not finish locally: it was killed after about 33 minutes,
most likely for lack of memory in the shared 8 GB allocation. Measuring it needs a Slurm job.
