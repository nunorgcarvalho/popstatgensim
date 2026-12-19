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

## Full-size confirmation and seed spreads (2026-12-16 night; `confirm` and `confirm_report`)

Held items 1 and 2 of the mating-model row, released by the user on 2026-12-16 to run on the
merged speedup code (psgs branch `mating-overhaul-speed`: integration e3d1018, Phases 0, 1 and 2A,
merged into the mating overhaul). The delivered fit (arm A of `uk_yearly_capped_provisional`) and
the rounds model run in the same UK population at fresh seeds, read whole, nothing fitted:

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py confirm \
    --config validation/mating_fit_uk/config_capped.yaml --fit <uk_yearly_capped_provisional | rounds> \
    --set out=/n/scratch/users/n/nur479/mating_fit_uk/v3_confirm --set confirm.scale=<1.0 | 0.1> --set 'confirm.seeds=[...]'
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py confirm_report \
    --config validation/mating_fit_uk/config_capped.yaml --set out=/n/scratch/users/n/nur479/mating_fit_uk/v3_confirm
```

One JSON per seed in `out/confirm` (a finished seed is skipped, so seeds run as separate Slurm
jobs); `confirm_report` writes `confirm_summary.json` and `confirm_report.md` (a copy is here).
Runs: item 1 at scale 1.0 (735,294 in the latest generation), seeds 701-704 for both models;
item 2 at scale 0.1, seeds 701-716 for both models. One core per job, --nice=10000, from a pinned
detached worktree.

**The new code changes nothing in the yearly model's output or cost.** In one job on one core
(the pre-merge code 77ad179 against the merge, seed 1, delivered fit): identical pedigree and
birth years at scales 0.1 and 0.4 (and for the rounds model at 0.1); 94 s against 95 s at 0.1, 400 s
against 416 s at 0.4 (within node noise), peak 0.53 against 0.51 GB and 1.16 against 1.06 GB. The
speedups touch the genome, founders and IBD paths, not the pedigree-only yearly mating step.

**Cost** (seconds on one core; the full-size jobs ran on Xeon Platinum 8468 nodes except the first,
on a Broadwell E5-2683 v4):

| | rounds, scale 0.1 | rounds, full | yearly A, scale 0.1 | yearly A, full |
|---|---|---|---|---|
| run per generation | 0.8 | 2.7 | 20.8 | 171-179 (Platinum), 268 (Broadwell) |
| run, 8 generations | 6 | 22 | 166 | 1,366-1,433 (Platinum), 2,146 (Broadwell) |
| cohort draws (4 cohorts) | 8 | 87 | 11 | 100 |
| population readings | 44 | 470 | 47 | 453 |
| peak memory of the run | under 0.5 GB | 1.4 GB | 0.5 GB | 2.4 GB |
| peak memory with the readings | 2.8 GB | 20-23 GB | 2.8 GB | 18.6 GB |

At full size the run itself needs 2.4 GB; the population readings (relatives' birth-year gaps, kin
counts and the 1937-1970 window) take the peak to 18.6 GB (yearly) and about 20 GB (rounds). Slurm
MaxRSS per full-size job: 13.8-17.5 GB (yearly), 21.0 GB (rounds, 4 seeds in one process; the
peak grew by about 1 GB per seed, so give one seed per job at full size). Elapsed: 34-46 min per
yearly seed, 39 min for the four rounds seeds.

**Population level** (stands; mean and SD over seeds; full size, 4 seeds; scale 0.1 agrees within
its seed spread except where noted). Every quantity is stable across seeds (SD at most 0.002 on
shares, 0.06 years on generation means):

| quantity | yearly A | rounds |
|---|---|---|
| mean birth year, generations 6 / 7 / 8 | 1926.17 / 1955.54 / 1986.06 | 1926.00 / 1955.50 / 1985.00 |
| birth-year SD within a generation | 6.0 | 8.7 |
| childless, women of generations 4 / 5 / 6 / 7 | 0.111 / 0.359 / 0.181 / 0.302 | 0.158 / 0.280 / 0.183 / 0.242 |
| family-size variance, generations 6 / 7 | 2.52 / 2.49 | 3.21 / 2.33 |
| share with 5+ offspring, generation 6 | 0.081 | 0.092 |
| mother's age at a birth, generation 6 | 27.7 | 28.0 |
| childless, generation 6 women born in ONS years (ONS 0.155) | 0.139 | 0.183 |
| multi-mate mothers, generations 5-7 | 2.1-2.4% | 1.5-1.7% |
| birth intervals 1951-1966, B12 / B23 medians (Ni Bhrolchain: 31 / 34 months) | 38.0 / 43.0 months | 30.6 / 22.4 months |
| full-sibling birth-year gap, generation 7 (mean absolute, SD) | 6.54, 7.85 | 3.92, 4.93 |
| aunt/uncle to niece/nephew gap, generation 7 (mean, SD) | 29.4, 8.1 | 29.5, 7.3 |
| born 1937-1970: full siblings / degree 2 / first cousins per person | 2.13 / 0.54 / 8.25 | 2.29 / 0.97 / 6.59 |
| born 1937-1970: degree-2 gap shares 0-9 / 10-19 / 20+ | 0.153 / 0.554 / 0.293 | 0.139 / 0.319 / 0.542 |

The yearly model's readings at scale 0.1 match its full-size readings within the seed spread
(first cousins per person 8.12 against 8.25 is the largest difference, 1.6%). The rounds model's do
not: at scale 0.1 its childlessness (generation 4: 0.171 against 0.158), family-size variance and
full siblings per person (2.36 against 2.29) are higher than at full size, so rounds comparisons at
scale 0.1 overstate its full siblings (cohort FS 531 against 481 per 10,000). The Family Census rows by
generation are in `confirm_report.md`.

**Cohort level: provisional, current ukb_like recruitment, not used for tuning** (hold of
2026-12-16; `ascertainment:ukb_like@5` as released, 4 cohorts per population; per 10,000 pairs on
pedigree classes; SD over seed means):

| | PO | FS | deg2 | deg3 | related | deg2 gap 0-9 / 10-19 / 20+ | FS gap mean |
|---|---|---|---|---|---|---|---|
| yearly A, full size (4 seeds) | 144.0 (2.5) | 389.6 (6.4) | 252.5 (9.0) | 1151.2 (14.2) | 3016.6 (13.9) | 0.173 / 0.474 / 0.352 | 5.9 |
| yearly A, scale 0.1 (16 seeds) | 146.8 (13.9) | 398.2 (31.6) | 246.6 (25.4) | 1132.7 (47.5) | 3017.7 (84.9) | 0.194 / 0.443 / 0.363 | 5.9 |
| rounds, full size (4 seeds) | 126.8 (5.7) | 480.7 (9.1) | 175.7 (7.3) | 1153.0 (9.5) | 2982.9 (29.0) | 0.154 / 0.293 / 0.552 | 3.6 |
| rounds, scale 0.1 (16 seeds) | 127.4 (17.8) | 531.2 (28.1) | 192.8 (18.0) | 1213.2 (33.1) | 3126.7 (51.5) | 0.176 / 0.296 / 0.528 | 3.6 |

The delivered fit's earlier out-of-seed reading (4 seeds at scale 0.1: PO 145, FS 404, deg2 268,
deg3 1143, related 3018) is reproduced within seed noise. Yield: 0.0323 (full size, yearly),
0.0312 (rounds).

## Birth spacing by years since the last birth (2026-12-18; `spacing_factor`, PROVISIONAL)

D-0226 (read as D-0227). The yearly birth chance carries a factor $f(\tau)$ of $\tau$, the whole
calendar years since the mother's last birth: $f(1) = a$ (`fertility_year_after_birth`, in $[0, 1]$),
$f(\tau) = e^{-b(\tau - 2)}$ for $\tau \ge 2$ (`fertility_decay_after_birth`, $b \ge 0$), $f(2) = 1$.
It replaces the integer `birth_gap`: $a = 0, b = 0$ is the old `birth_gap` 1 and $a = 1, b = 0$ the
old `birth_gap` 0, bit for bit (`tests/mating/test_yearly.py`). Input names settled by the user on 2026-12-18.

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py spacing_factor \
    --config validation/mating_fit_uk/config_capped.yaml --set out=<dir>
# then spacing_factor_report and spacing_factor_export (same arguments)
```

`spacing_factor` (code in `spacing_factor.py`, settings in the config's `spacing_factor:`) fits
$a$, $b$ and the parity factors $h_1, h_2, h_3$ at constant size (20,000 per generation, 8
generations, generic founders, seeds 11 and 12) with the UK baseline's other inputs held, including
the young-pair boost. Targets: the five completed family-size shares of `uk_1900_1940` and the B12
and B23 medians and shares under 24 months of `uk_birth_intervals_1941_1971` (Ni Bhrolchain 1987,
Tables 3 and 5, 1951-1966; capped at ten years, whole-year convention). A second fit, `a0`, holds
$a = 0$. Then it reads each fit at seeds 101-103, takes the local Jacobian at the main fit
(standard errors, correlations, a linearized seed spread and the shift per unit of the log
young-pair boost) and evaluates a grid in $(a, b)$ with the parity factors held, profiled to first
order. `spacing_factor_report` writes `spacing_factor_report.md` (copied here; aggregates only).
`spacing_factor_export` writes provisional, unregistered profiles of arm A of
`uk_yearly_capped_provisional` with each fit's values substituted (`spacing_factor_profile_<fit>.json`).
Compute: about 20 minutes per fit and 27 minutes for readings and grid, one core, under 0.8 GB
(Slurm, because the shared local allocation gave one process about 20% of a core).

Results (means over adults' generations 4-6, seeds 101-103):

| | published | baseline ($a = b = 0$) | main fit | fit with $a = 0$ |
|---|---|---|---|---|
| $a$, $b$ | | 0, 0 | 0.234, 0.100 | 0 (held), 0.225 |
| $h_1$, $h_2$, $h_3$ | | 0.719, 0.361, 0.365 | 0.919, 0.424, 0.341 | 1.300, 0.553, 0.448 |
| B12 / B23 median (months) | 30.2 / 33.6 | 36.5 / 43.4 | 28.8 / 35.1 | 27.4 / 32.2 |
| B12 / B23 interquartile range (months) | 25.8 / 35.2 | 34.6 / 40.9 | 25.9 / 34.0 | 15.3 / 25.5 |
| B12 under 12 / 24 / 60 months | 0.032 / 0.331 / 0.860 | 0.027 / 0.214 / 0.752 | 0.095 / 0.362 / 0.842 | 0.026 / 0.342 / 0.905 |
| B23 under 12 / 24 / 60 months | 0.034 / 0.291 / 0.756 | 0.037 / 0.170 / 0.678 | 0.079 / 0.273 / 0.772 | 0.036 / 0.256 / 0.834 |
| childless | 0.192 | 0.186 | 0.185 | 0.185 |
| mean offspring (variance) | | 2.01 (2.26) | 2.00 (2.29) | 2.00 (2.31) |
| mother's age at a birth, mean / SD | 27.75 / 5.25 | 27.63 / 5.27 | 26.88 / 4.81 | 26.61 / 4.51 |
| full-sibling gap mean (years) | | 6.55 | 5.44 | 5.02 |
| aunt/uncle gap mean / SD (years) | | 29.09 / 9.51 | 28.22 / 8.27 | 27.98 / 7.58 |

Identifiability: $a$ and $b$ lie on a ridge (correlation $-0.90$; standard errors 0.18 and 0.07,
against a seed spread of the fit of 0.002 each). The grid's valley runs from about $(0.45, 0)$
through $(0.2, 0.1)$ to $(0, 0.2)$; the main fit is its lowest point (cost 2.2, against 2.8 for the
fit with $a = 0$ and 37 at $a = b = 0$). Along the valley the targets barely separate the two; the
checks do, in opposite directions. The share under 12 months favors $a$ near 0, but under the
whole-year convention half of all $\tau = 1$ intervals fall under 12 months, which real intervals
(at least about nine months) do not. The interquartile range (Table 4) favors the main fit. A unit
change of the log young-pair boost moves $a$ by $+0.011$ and $b$ by $-0.034$.

The Family Census check with the fitted spacing is `famcensus_report_spacing.md` (delivered arm A
and both fits, 3 seeds at scale 0.0272). Each generation's family sizes are unchanged (ever-mated
women of generation 6: mean 2.40, 2.39, 2.40; childless 8.3%, 7.8%, 7.4%). Shorter spacing shortens
the generation, so with the delivered anchor the generations land about 4-6 years earlier
(generation 6's mean year of first mate pair 1949.5, 1945.3, 1944.3), and the marriage-year
windows move with them. The anchor would have to be refitted before the spacing is adopted.

## The size tail's last step from ONS completed family size (2026-12-18; `last_step`, PROVISIONAL)

D-0230 (read as D-0231). The last step of the UK size tail, $N_{\text{last}} / N_{\text{previous}}$,
is set to $k_{\text{ONS}} / 2$, with $k_{\text{ONS}}$ the ONS completed family size of the women of
the 1955 generation. Source: ONS, "Childbearing for women born in different years, England and
Wales: 2018" (`cohortfertility2018final.xlsx`, the release behind `ONS_CHILDLESS`; Table 1, column
"Final", 1920-1973, stored as `ONS_COMPLETED_FAMILY_SIZE` in `run.py`, with Table 3's distribution
at 45 as `ONS_COMPLETED_DISTRIBUTION`). $k_{\text{ONS}}$ averages the series over the generation's
women's birth years with the childlessness reading's weights, in the delivered fit's run with the
current tail. The config entry `uk.last_step` sets the step; no profile or history changes.

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py last_step \
    --config validation/mating_fit_uk/config_capped.yaml --set out=<dir> \
    --set 'last_step.models=[{name: delivered, fit: uk_yearly_capped_provisional}, {name: spacing_main, fit: <dir>/spacing_factor_profile_main.json}]'
# then last_step_report (same arguments)
```

Each model runs the reduced UK population (scale 0.0272, seeds 1-3, whole generations, no
recruited cohort) under (i) the current tail, (ii) the new step and (iii) the new step with
generation 7's ever-mating override (way (b)) recalibrated by the delivered fit's rule (the solved
fertility level at the mean of the adults' generations 0-1). The report is `last_step_report.md`
(copied here).

$k_{\text{ONS}} = 2.026$ (by seed 2.020, 2.030, 2.026; 99.6% of the generation's women are born in
1920-1973), so the new step is $1.013$, against $0.868$ now. Generation 7 (born about 1955),
women born in ONS years:

| | current tail | new step | new step, override recalibrated | ONS |
|---|---|---|---|---|
| delivered: childless | 0.288 | 0.263 | 0.209 | 0.158 |
| delivered: mean (variance) | 1.73 (2.38) | 2.02 (2.92) | 2.02 (2.48) | 2.03 |
| delivered: 0 / 1 / 2 / 3 / 4+ | 0.29 / 0.18 / 0.25 / 0.15 / 0.13 | 0.26 / 0.14 / 0.24 / 0.16 / 0.20 | 0.21 / 0.18 / 0.28 / 0.17 / 0.17 | 0.16 / 0.13 / 0.41 / 0.20 / 0.11 |
| main spacing fit: childless | 0.283 | 0.258 | 0.203 | 0.137 |
| $a = 0$ fit: childless | 0.280 | 0.253 | 0.201 | 0.132 |

Generation 6 (born about 1926) is identical under the three tails for each model. The new step
corrects the mean but not childlessness: it stays 0.05 above ONS even with the override
recalibrated (offset $-0.92$ to $+0.24$), and the two-child share stays far below ONS. The ONS
column for the spacing fits differs because their generation 7 is born about 5 years earlier
(anchor, above).

## Spacing refit with the interquartile ranges and the mothers' age schedule (2026-12-18, PROVISIONAL)

The user's decision after the first spacing fit: keep both $a$ and $b$, and add the B12 and B23
interquartile ranges (Ni Bhrolchain 1987 Table 4, mean of the rows 1951-1966: 25.8 and 35.2
months; `birth_interval(iqr=true)`) as fit targets. The mothers' age schedule (the midpoint and
scale of fertility's decline with age, `fertility_by_age.midpoint` and `.scale`) is refitted
alongside so that the mother's age at a birth returns to its targets (27.75 / 5.25). Fit `age` of
`spacing_factor` (config `spacing_factor.fits`): $a$, $b$, $h_1$-$h_3$, midpoint and scale; 13
targets (the five family-size shares, the two age moments, the medians, interquartile ranges and
shares under 24 months). Two more fits drop one interval pair each (`age_no_u24`, `age_no_iqr`)
to show any trade-off between them. Fits run in parallel with `--set 'spacing_factor.only=[...]'`;
`--set spacing_factor.skip_fits=true` then reads them, takes the local Jacobian at each fit of
`analyze` and the $(a, b)$ surface around the first. Output in
`/n/scratch/users/n/nur479/mating_fit_uk/v5_spacing_age/`; the report is
`spacing_factor_report.md` here, the fit records and local analyses are in `records/`.

| | $a$ | $b$ | $h_1$ / $h_2$ / $h_3$ | midpoint / scale (years) | cost |
|---|---|---|---|---|---|
| first fit (`main`) | 0.234 | 0.100 | 0.919 / 0.424 / 0.341 | 35.8 / 2.5 (held) | 2.17 (9 targets) |
| `age` | 0.233 (SE 0.094) | 0.140 (SE 0.032) | 1.126 / 0.494 / 0.375 | 39.4 / 1.92 | 2.71 (13 targets) |

The numbers in this section are pre-merge (before integration 7eee7bb); for the merged rerun,
see the next subsection. Every fitted target of `age` is within its tolerance out of seed:
mother's age 27.63 / 5.29,
medians 28.7 / 35.5 months (published 30.2 / 33.6), interquartile ranges 25.9 / 35.0 (25.8 /
35.2), shares under 24 months 0.362 / 0.271 (0.331 / 0.291), family-size shares within 0.01.
With the interquartile ranges, $a$ and $b$ separate: their correlation is $+0.06$ (it was
$-0.90$ with the medians and shares alone), and the profiled surface has a single valley floor
near $(0.2, 0.15)$; $a = 0$ costs at least 9.0 there. Seed spread of the fit (linearized):
0.011 for $a$, 0.001 for $b$. One unit of the log young-pair boost moves $a$ by $-0.034$ and
$b$ by $-0.025$.

No trade-off between the interquartile ranges and the shares under 24 months: without the shares
as targets they stay where they were (0.364 / 0.267); without the interquartile ranges those get
worse (28.7 / 38.0 months) and the shares do not improve (0.372 / 0.271). What remains is between
the two birth orders: B12 has slightly too many short intervals and B23 slightly too few, since one
spacing factor serves both and only the parity factors separate them. The shares under 12 months
(0.094 / 0.079, published 0.032 / 0.034) are unreliable under the whole-year reading, which puts
half of every one-calendar-year interval under 12 months.

Side effects against the baseline ($a = b = 0$): full-sibling gap mean 6.55 to 5.78 years,
aunt/uncle gap SD 9.5 to 8.9, mother's age at first birth 24.4 to 25.1 and at last birth 31.0 to
30.3, births at 35+ 0.118 to 0.125, family-size variance 2.26 to 2.39.

### Rerun after merging integration 7eee7bb (2026-12-19)

The merge of integration 7eee7bb into `mating-spacing` changed the yearly model's output, through
two fixes:
- A pair's first year at risk of separation now takes the first entry of the separation schedule (audit #21).
- The relatedness term of the parents' kin is $1 - (1 + F)/4$ (audit #13).

Rounds output did not change: same digest of the pedigree and birth years at the same seed.

`age` and `drop` were refitted on the merged code. Each restarted from its pre-merge values
(`--set spacing_factor.start_dir=<earlier output>`). Output is in
`/n/scratch/users/n/nur479/mating_fit_uk/v6_merged/`.
- `spacing_factor_report.md` and `records/spacing_factor_{age,drop}.json` (with their
  `local_analysis`) are the merged run.
- `main` was not refitted. The `main` column of the report is its pre-merge values read on the
  merged code.
- `a0`, `age_no_*` and both rise-and-fall fits are pre-merge only. They are comparisons, not
  results.
- The pre-merge records and reports are kept in `records/pre_merge_7eee7bb/`.

Every change is well inside the standard errors:

| fit | $a$ | $b$ | parity | midpoint / scale | cost |
|---|---|---|---|---|---|
| `age`, pre-merge | 0.233 | 0.140 | 1.126 / 0.494 / 0.375 | 39.37 / 1.92 | 2.71 |
| `age`, merged | 0.218 (SE 0.081) | 0.139 (SE 0.056) | 1.156 / 0.498 / 0.382 | 39.39 / 1.84 | 2.28 |
| `drop`, pre-merge | 0.243 | 0.116 | $c$ 0.318, $s$ 3.26 | 37.87 / 1.80 | 4.93 |
| `drop`, merged | 0.240 (SE 0.099) | 0.111 (SE 0.042) | $c$ 0.326, $s$ 3.58 | 37.58 / 1.81 | 3.98 |

What the merged run shows:
- Out of seed, every fitted target of `age` is within $0.8$ tolerance.
- Every fitted target of `drop` is within one tolerance, except the mother's mean age at a birth
  (27.31, $z = -1.09$).
- The profiled $(a, b)$ surface still has one valley, now at $(0.2, 0.15)$ with cost 1.7.
  $a = 0$ costs at least 7.2.
- The local correlation of $a$ and $b$ at `age` is $-0.58$ (it was $+0.06$ pre-merge). This
  Jacobian is taken on two seeds, so the correlation is not precise.

## Family size by a curve over the number of earlier offspring (2026-12-18/19, PROVISIONAL)

The free parity factors $h_1$-$h_3$ can be replaced by a two-parameter curve over the number $k$
of earlier offspring. Each curve is a `shape` of `fertility_by_parity` (`profiles.mating_fit.shapes`;
the free table stays, and a profile's parametrization states which one it uses). The coefficient
names are proposals.
- **`parity_drop`** (`floor` $c$, `sharpness` $s$): $h_k = c + (1-c)/(1+e^{s(k-1.5)})$, divided by
  $h_0$, so the table starts at 1. The solved fertility level absorbs the constant.
- **`parity_rise_fall`** (`rise` $\alpha$, `fall` $\beta$): $h_k = (k+1)^{\alpha} e^{-\beta k}$.

Each curve is fitted in `spacing_factor`, with $a$, $b$ and the age schedule, to the 13 targets
of `age`.

**At constant size** (`spacing_factor_report.md`, merged run), the drop curve reproduces the
targets and the rise-and-fall curve does not:
- **Drop** (fit `drop`): cost 3.98 (free factors 2.28). Its table is
  $1 / 0.89 / 0.43 / 0.33$; it cannot put $h_1$ above $h_0$. Family-size variance is 2.52; the
  full-sibling count per child is 2.23 (a check; target 2.23).
- **Rise-and-fall** (fit `rise_fall`, pre-merge): cost 14.4, with $\alpha = 2.10$ and
  $\beta = 1.38$.
  - The share with two offspring is 0.236 (target 0.291, $z = -2.8$). The share with three is
    0.215 (target 0.167, $z = +2.4$).
  - One curve of this form cannot match $h_1$ and $h_2$ and still keep $h_3$ near 0.4:
    matching them forces $h_3 \approx 0.15$.
  - A second start (`rise_fall_b`: rise 3.3, fall 2.15) was stopped at cost 25.5.
- Figure: `/n/groups/price/nuno/mating_fit_uk_figures/parity_curves_1955.png`
  (`plot_parity_curves.py`).

**The generation born about 1955** (`curve_1955.py`; stage `curve_1955`, then `curve_1955_report`;
`curve_1955_report.md`; `records/curve_1955.json`):
- The setup is the UK run with the merged drop profile (arm A), the new last step 1.013, at scale
  0.0272.
- Adults' generation 7 gets its own `floor` and `sharpness` and an ever-mating shift (the logit of
  `propensity_first.peak`).
- They are fitted to ONS childlessness and the shares with 1 / 2 / 3 / 4+ offspring (tolerance
  0.01). The fit's rule is a penalty (tolerance 1%) that keeps the generation's solved fertility
  level at the mean of adults' generations 0-1.
- Starts: the baseline curve, and two near-step starts (`extra_starts`).
- Generation 6 (born about 1926) is identical between all fits at every seed.

| generation 7 | rule only | own curve, best start | ONS |
|---|---|---|---|
| floor / sharpness / shift | 0.327 / 3.58 / 0.31 | 0.295 / step (348) / 1.05 | |
| mean | 2.03 | 2.04 | 2.05 |
| childless | 0.202 | 0.174 | 0.149 |
| 1 / 2 / 3 / 4+ | 0.198 / 0.271 / 0.167 / 0.162 | 0.178 / 0.348 / 0.159 / 0.141 | 0.131 / 0.415 / 0.198 / 0.109 |
| cost | 0.001 (rule only) | 100.5 | |

The drop curve cannot reproduce the 1955 distribution:
- Its best fit is the step limit: $h_k = (1, 1, c, c, \dots)$, with sharpness at no bound.
- Even there, the share with two offspring stays 0.07 short of 0.415.
- One offspring and 4+ stay about 0.04 too high, and the rule is off by 3%.
- The pre-merge run gave the same picture (best cost 80, share with two 0.358).

**The same generation with its own free table** (2026-12-19). For comparison, generation 7 gets
its own $h_1$, $h_2$, $h_3$, with $h_3$ times 0.8 for each further offspring (`free_decay`, held at
the constant-size free fit's value), and the ever-mating shift. These are fitted to the same targets
and rule (`extra_starts` with `free_table: true`). Two starts:
- `free_step`, from the drop curve's step solution;
- `free_high_h1`, from $h = (1.6, 0.3, 0.35)$ with shift 0.45.

Costs are on the fit seed, with the mean over the read seeds in brackets. Shares are means over
seeds 1-3.

| generation 7 | drop curve, step | own free table (`free_step`) | ONS |
|---|---|---|---|
| fitted | $c$ 0.295, shift 1.05 | $h$ 1.64 / 0.286 / 0.224 (SE on log scale 0.07 / 0.08 / 0.09), shift 1.03 (SE 0.17) | |
| cost | 100.5 (107.5) | 16.0 (32.4) | |
| mean | 2.04 | 2.03 | 2.05 |
| childless | 0.174 | 0.177 | 0.149 |
| 1 / 2 / 3 / 4+ | 0.178 / 0.348 / 0.159 / 0.141 | 0.111 / 0.398 / 0.191 / 0.123 | 0.131 / 0.415 / 0.198 / 0.109 |

`free_high_h1` stopped at a worse point: cost 65.5, shift 0.36, childless 0.200. Generation 6 is
identical between all fits at every seed. The rule's seed noise is large: at seed 3 every fit is
about 6% off, so the read-seed costs carry several units from the rule alone.

The free table gets close, but it does not reach the two-offspring share (0.398 against 0.415).
It overshoots the one-offspring share (0.111 against 0.131). The parity table can reach either
share alone; the probes in `curve_1955_why.py` (records `curve_1955_why_*.json`) show it:
- $h_1$ at its bound 4 gives one offspring 0.049 and two 0.453;
- $h_2$ at its bound 0.05 gives two offspring 0.633.

The probes hold the shift and let the rule go. What the fit cannot do is match the ONS
childlessness together with the rule.
- Childlessness has two parts: women never in a union (0.105 at the free fit) and women in a union
  without a birth (0.080 of those in a union).
- The second part is set by the first-birth chance. Under the rule, that chance is the generation's
  fertility level (pinned to the earlier generations') times the age schedule and the fecundity
  spread, and $h_0 = 1$.
- This part stays between 0.078 and 0.087 in every fit that keeps the rule. It falls (0.039) only
  in a probe where the level is free to rise.
- So the ever-mating shift is the only lever on childlessness, and it trades against the rule and
  the mean.

Separation and the age schedule play a smaller part. Of the mothers who stop at one offspring at
the free fit:
- 62% are in a continuing union with a first birth before 35;
- 21% saw that union end;
- 17% had the first birth at 35 or later.

Only 3.6% of mothers see the union of their first birth end before a second birth. These come from
one start that reached cost 16, and the objective is noisy. A better joint optimum is not ruled
out.
