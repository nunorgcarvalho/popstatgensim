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

## Capped re-mating fit (provisional, 2026-12-16; `config_capped.yaml`)

User decisions of 2026-12-16: re-mating at the baseline (separation about 10% by year 10), arm A
(founders' birth-year SD 6), targets `ukb_family_counts@2` with `related`; only the way (b) share
and the fertility level move; the degree-2 gap bins are reported as a known mismatch; the longer
reproductive span is not adopted. Rerun (outputs in `/n/scratch/users/n/nur479/mating_fit_uk/v2`,
reusing v1's baseline, anchor and ways):

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py capped \
    --config validation/mating_fit_uk/config_capped.yaml
```

Stages: `sensitivity`, `fit3`, `verify3`, `childless`, `rounds_fs`, `spacing`, `spacing_fit`,
`spacing_baseline`, `export2`, `report2` (each also alone; `report2` writes `report.md` with every
table). `export2` writes `profiles/data/mating_fits/uk_yearly_capped_provisional.json` beside
`uk_yearly_provisional.json` (it refuses to overwrite that name). Scale 0.1 (about 73,500 in the
latest generation, a cohort of about 2,400); every point re-anchored so generation 7 is centered on
1955.5. Runs: local, then 1-core Slurm jobs from pinned worktrees (user, 2026-12-16).

**Hold (2026-12-16).** Fitting against UK Biobank through its ascertainment is on hold while the
history of UK Biobank's recruitment is researched. Everything marked *cohort level* below was
computed before the hold with the ascertainment as in `ukb_like@5/@6` and may change. The
*population level* results do not depend on the cohort draw.

### Population level

**Birth intervals at constant size** (`spacing_baseline`; 20,000 per generation, readings averaged
over adults' generations 4-6, seeds 101-103). Targets: Ni Bhrolchain (1987), Population Studies
41(1):103-125, Table 3, median intervals among mothers with the next birth within 10 years,
1951-1966: first to second 27.7-34.4 months, second to third 32.2-34.9 (targets 31 and 34, tolerance
3). Fitted inputs: a common log-scale shift of the three parity factors and of the pair-duration
boost (`fertility_by_pair_age`: 1 + boost exp(-years since the pair formed / 2)); `birth_gap` is an
integer and is fixed per run.

| point | B12 / B23 median (months) | childless / 1 / 2 / 3 / 4 / 5+ (variance) | mother's age at a birth (SD) | full-sibling gap mean (SD); 0-2 / 3-5 / 6-10 / 11+ | aunt/uncle to niece/nephew gap mean (SD); 0-9 share |
|---|---|---|---|---|---|
| baseline | 36.5 / 43.4 | 0.186 / 0.195 / 0.291 / 0.173 / 0.093 / 0.062 (2.26) | 27.6 (5.3) | 6.55 (4.35); 0.198 / 0.299 / 0.320 / 0.183 | 29.1 (9.5); 0.014 |
| birth_gap 0, parity x0.79, boost 0.8 to 0.11 (bound) | 30.1 / 35.1 | 0.196 / 0.215 / 0.274 / 0.153 / 0.085 / 0.077 (2.63) | 27.6 (5.1) | 5.84 (4.36); 0.272 / 0.283 / 0.291 / 0.154 | 29.0 (9.0); 0.012 |
| birth_gap 1, parity x2.23 (bound), boost 0.11 (bound) | 33.3 / 39.4 | 0.271 / 0.146 / 0.231 / 0.155 / 0.103 / 0.094 (3.07) | 28.9 (5.3) | 6.35 (4.19); 0.206 / 0.306 / 0.324 / 0.165 | 30.3 (9.2); 0.009 |

Seed SD of the medians: 0.1-0.7 months. With `birth_gap` 0 the published medians are met; the
price is a wider family-size distribution (variance 2.26 to 2.63). With `birth_gap` 1 (the
baseline's value) the second interval cannot come down to 34 months. Mother's ages and the
aunt/uncle gaps barely move. The population's full-sibling gaps stay too dispersed: the parity
factors also set progression, so they cannot shorten later intervals at a fixed family size. An
input that would is a fertility factor by years since the mother's last birth, tabulated like
`fertility_by_parity` (it generalizes `birth_gap`, which is that factor at 0 for the first
`birth_gap` years); in the kernel it is one table lookup next to the gap test, a small
input-level addition (not made).

**Childlessness by generation under the size tail** (whole generations; ONS, "Childbearing for
women born in different years, England and Wales: 2018", Figure 4, completed childlessness by year
of birth 1920-1973):

| way (b) share | gen 4 (born ~1867) | gen 5 (~1895) | gen 6 (~1926) | gen 7 (~1955) | gens 6, 7, women born 1920-1973 (ONS) |
|---|---|---|---|---|---|
| 0 | 0.192 | 0.280 | 0.209 | 0.250 | 0.158 (0.156), 0.250 (0.162) |
| 0.5 | 0.141 | 0.306 | 0.192 | 0.270 | |
| 1 (the delivered fit) | 0.111 | 0.353 | 0.181 | 0.298 | 0.139 (0.155), 0.298 (0.160) |

Generations 4-5 have no published value (missing sources: below). Generation 7 is above ONS at
every share: its fertility is cut by the shrinking generation 8, and both ways put part of the cut
into childlessness.

**Birth intervals by period** (later birth recorded in 1951-1966, at most 10 years; scale 0.1,
4 fresh seeds): delivered fit 38.0 / 43.0 months (B12 / B23), rounds model 30.0 / 22.4, published 31 / 34.

### Cohort level (pre-hold, ascertainment as in `ukb_like@5/@6`)

**Delivered fit**: way (b) share 1.0 (the upper bound), family_sd 0. Out of seed (seeds 601-604,
4 cohorts each; seed SD):

| point | PO | FS | deg2 | deg3 | related | deg2 gap 0-9 / 10-19 / 20+ | cost |
|---|---|---|---|---|---|---|---|
| UK Biobank @2 | 128.1 | 463.6 | 227.1 | 1256.6 | 3012.7 | 0.307 / 0.432 / 0.261 | |
| delivered | 145 (12) | 404 (26) | 268 (15) | 1143 (54) | 3018 (49) | 0.173 / 0.479 / 0.348 | 14.8 |
| family_sd 0.61 (recruitment sensitivity) | 169 (7) | 443 (22) | 253 (22) | 1124 (27) | 3078 | 0.197 / 0.470 / 0.333 | 17.7 |
| midpoint +1.5 years (span row) | 140 (12) | 386 (19) | 270 (9) | 1085 (58) | 2993 | 0.215 / 0.477 / 0.308 | 21.3 |
| rounds @6 | 126 | 550 | 177 | 1204 | 3131 | 0.163 / 0.272 / 0.565 | |

Degree 2 of the delivered fit: half siblings 13, aunt/uncle pairs 252, all with their most
recent common ancestors in generation 5. The midpoint row shows the exchange rate: +1.5 years of
span raises the close-in-age degree-2 share by 0.04 and costs about 18 FS and 57 deg3 per 10,000.

**Childless-constrained variants**: share 0 when generations 6 and 7 are targeted (PO 156, FS 411,
deg2 230, deg3 1008, related 2863; counts cost 23.5 against 14.8); share 1 (identical to the
delivered fit) when only generation 6 is.

**Full-sibling spacing** (cohort full-sibling pairs, whole-year gaps): UK Biobank (SibReg pairs,
both EUR, excess-relatives pairs removed, n 21,781) 4.73 mean, 0.290 / 0.397 / 0.242 / 0.070 in
0-2 / 3-5 / 6-10 / 11+ years; rounds 3.56, 0.505 / 0.312 / 0.170 / 0.013; delivered 5.88, 0.287 /
0.305 / 0.245 / 0.164. Side fits (variants, with the gap and the interval medians as targets
beside the counts; inputs changed in every generation): `birth_gap` 0 gives gap mean 4.77 and
intervals 28.5 / 34.4 months but 0.432 in 0-2 years (PO 149, FS 478, deg2 271, deg3 1245);
`birth_gap` 1 gives 5.71, 0.318 and 33.1 / 40.6 months (PO 133, FS 451, deg2 261, deg3 1274).

**Per-generation yields** (exported with each arm and variant; delivered fit): y_0 0.0000017,
y_-1 0.02346 (SE 0.00023), y_-2 0.00547 (0.00004), sum 0.0289. Generation means 1895.2 / 1926.2 /
1955.6 / 1986.1 (generations 5-8): the re-anchored founders' mean is in the exported values, so the
fitted profile run in this setup (founders 8 generations before the latest) puts generation 7 at
1955.5; the first provisional record was not re-anchored (about 1952).

**Sources.** Found: ONS completed family size and childlessness for women born 1920-1973; ONS
age-specific fertility 1938-1941 (births at 35+ 0.17, 40+ 0.047); Ni Bhrolchain (1987). Missing:
family-size distributions of women born or married 1870-1919 (1911 Census Fertility of Marriage;
Glass and Grebenik 1954) and age at last birth; see `historical_family_size.yaml`.

## Family Census check (2026-12-16; `famcensus` and `famcensus_report`)

A check, not a fit: the family sizes of ever-mated women in a UK fit, beside the 1946 Family
Census rows (Great Britain; transcriptions in `profiles/data/mating_targets/sources/`, described in
`docs/architecture/mating_targets_sources.md`). Population level only: whole generations, never a
recruited cohort, no ascertainment. The stage takes any fit record or arm and can be rerun after a
refit or a change of the baseline's birth spacing; nothing in it is fitted:

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py famcensus \
    --config validation/mating_fit_uk/config_capped.yaml [--fit <profile name | path to a profile .json | rounds>] [--arm A]
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py famcensus_report \
    --config validation/mating_fit_uk/config_capped.yaml
```

`famcensus` runs the UK population (`famcensus.scale`, `famcensus.seeds`; 0.0272 is about 20,000
in the latest generation, about 40 s per seed on one core, under 0.5 GB) and writes
`famcensus_<fit>_<arm>.json` (aggregates per seed; `--resume` skips finished seeds). `famcensus_report`
reads every such file in `out`, averages over seeds and writes `famcensus_report.md`: by year of
first marriage (Tables B, years pooled into 1900-09, 1910-14, ...), by age at first marriage within
the marriage groups of Tables C, and by generation. The rounds model has no mate-pair history, so it
appears only in the by-generation table (all women). The quantity options are
`offspring_distribution(; mated=ever | once_intact, first_union=[lo, hi], first_union_age=[lo, hi],
until=year)` (`docs/architecture/family_outcomes.md`). Caveats are printed with every table
(`famcensus.CAVEATS`).

The report for the delivered fit (arm A of `uk_yearly_capped_provisional`, 3 seeds at scale 0.0272,
and the rounds model) is `famcensus_report.md` here (a copy of the one in `out`; aggregates only;
regenerated by the two commands above).
