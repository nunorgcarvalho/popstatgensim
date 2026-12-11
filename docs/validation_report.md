# popstatgensim beta: validation report

What the beta simulator was checked against at realistic sizes, what agreed, and what did not.
Each study is a script in `validation/` that simulates, compares with a closed-form prediction or
the simulator's known truth, prints a table and exits non-zero on failure. Every row below states
what was simulated, what theory predicts, what was measured, and the standard error of the
difference (replicate SD / sqrt(replicates) unless noted). The verdicts:

- **agrees**: |measured - predicted| <= 4 SE (or within a small absolute floor);
- **bias as expected**: a documented bias with the predicted sign, at least 4 SE from zero;
- **bias (reported)**: a bias measured and reported, with no sign asserted;
- **disagrees**: none at the final sizes. Every disagreement found along the way is explained
  in "Findings" and was traced to the theory's assumptions or the estimator's use, never to the
  simulator.

Runs: branch `wt/worker-popstatgensim-20261130-042502` (from `beta` at `d903705`), Slurm
partition `short`, 4 cores and 32 GB per task, from frozen copies of the source
(`git archive HEAD src validation`). Commits used:
- `00bbf3f` for array 61306567;
- `db65dad` for 61307039 (PRS-CS);
- `52cbf17` for 61307178 (GREML).

The library source (`src/`) is identical in all three; only `validation/` changed.

| study | script | Slurm job | run time | checks | verdict |
|---|---|---|---|---|---|
| AM trajectory and equilibrium | `am_equilibrium.py` | 61306567_0 | 8m01s | 72 | all agree |
| relative covariances by class | `relative_covariances.py` | 61306567_1 | 2m18s | 52 | all agree |
| mate covariance (task item 4) | `mate_covariance.py` | 61306567_2 | 0m43s | 22 | answered: input sampling and mixing, not rank matching |
| vertical transmission | `vertical_transmission.py` | 61306567_6 | 2m16s | 41 | all agree |
| GREML: random mating, AM, stratification, RDR | `greml_bias.py` | 61307178_0 | 17m32s | 15 | agrees under random mating, for RDR and for deme-adjusted fits; stratification and AM biases measured |
| LD Score regression | `ldsc.py` | 61306567_4 | 6m07s | 14 | agrees with a 5 cM window; 1 cM window biased |
| PRS-CS vs marginal weights | `prscs.py` | 61307039_1 | 2m42s | 11 | agrees; relatedness to the GWAS sample raises accuracy |

Superseded runs: `greml_bias` in 61306567_3 (2m43s; 8 demes gave a noisy stratification
contrast, and the deme-adjusted row was compared with the wrong truth) and 61307039_0 (canceled
after the second issue was found); `prscs` in 61306567_5 (1m48s; its next-generation targets
were mostly children of the GWAS sample, see Findings).

Reproduce with `bash validation/run_slurm.sh [OUTDIR [script ...]]` and
`python validation/collect.py OUTDIR/results`; any script runs locally with
`PYTHONPATH=src python validation/<script>.py --size toy` (seconds) or `--size full`.

## Findings

1. **No simulator bug was found.** Every library layer exercised here (genome transmission,
   mating and assortment, the UK non-monogamy presets, the trait engine with transmission and
   parental effects, structure and migration, cohorts, GWAS, GRMs, LD Scores and blocks, and the
   Falconer wrappers) behaved as theory says at these sizes.
2. **Task item 4 (the mate covariance).** Explained by the predictor's inputs, not by the
   rank-matching mating model. See the section below.
3. **LD Score windows on `Copying` founders.** With regional switch-rate variation, low-rate
   regions carry LD beyond 1 cM. A 1 cM LD Score window truncates it, which biases h2 upward
   (fixed intercept +0.022, z = 2.9; free intercept +0.070 with intercept 0.86) and pushes the
   free gencov intercept down. A 5 cM window covers the LD and everything agrees. This is (b),
   the estimator's use, not the simulator: choose `window_cm` from the founders'
   `r2_decay_cm` and rate variation.
4. **PRS-CS in the next generation.** The first run's next-generation targets were mostly
   children of the GWAS sample, and their accuracy was higher than in the GWAS generation
   (r^2 with the genetic value +0.035, z = 4). That is (c), a theory assumption: a marginal
   score evaluated on a relative contains `(M/N) sum_i G_ci y_i`, about the parents'
   phenotypes, which predict the child's genetic value. With targets whose parents are outside
   the GWAS sample, accuracy is unchanged across the generation, as expected.
5. **GREML under assortative mating overstates heritability**, (c) a theory assumption: its
   model has independent per-SNP effects, and AM makes trait-increasing alleles covary.
   - After 10 generations at r = 0.5 it gives 0.655 against a true `Var(g)/Var(y)` of
     0.580 and a genic share of 0.420.
   - With one member per sibship it gives 0.755 against 0.580. So the bias is not the
     siblings' excess genetic correlation `(1 + rho_g)/2`; removing the siblings makes it
     larger.
   - The direction agrees with Border et al. (2022, Nat Commun), who report that marker-based
     heritability estimators are biased upward under AM.

   Under vertical transmission (notebook 02, one fit), GREML tracks `Corr(A, y)^2`, the
   genotype-correlated variance, rather than `h2`. Both are estimand questions; see section 5.
6. **Small, consistent deficits worth a later look.**
   - Under AM, 23 of the 26 relative-class correlations (of `y` and of `g`) sit 0 to
     0.007 below the path-tracing prediction (|z| <= 3, so each row agrees, but the sign is
     shared).
   - The infinitesimal AM trajectory runs about 1% above the simulated `V_A` at strong
     assortment (h2_0 = r = 0.6; z about -2). The exact equation with the measured drag term
     `sum beta^2 a_kk` closes that gap exactly, so it is the O(1/M_e) term the recursion drops.
   - The relative-class deficit is of the same size and plausibly has the same origin, but
     this was not established.

## 1. Assortative mating to equilibrium (`am_equilibrium.py`)

**Simulated.** `y = A + E` (additive on every site, genic calibration, plus noise) on an
unlinked genome of 2,000 sites; 20,000 individuals per generation; 25 generations of primary
phenotypic AM by rank matching (monogamous, two children per couple) from founders in
Hardy-Weinberg and linkage equilibrium; h2_0 in {0.3, 0.6} x requested r in {0.3, 0.6}; 6
replicates each.

**Theory.** `theory.am`: the infinitesimal recursion `V_A[t+1] = (V_A[t](1 + rho_g[t]) +
V_A0)/2` with `rho_g[t] = rho_y h2[t]`, run at the mean realized `rho_y`, and the equilibrium
equations at measured inputs (as `measure.compare_to_theory`):
- `eq:rhog-eq` from the measured `rho_y` and `h2_0`;
- the others from the measured `rho_g`;
- the exact forms from the measured drag `sum beta^2 a_kk` and the genic `V_A0`.

**Measured.** Covariance-free moments of every generation; equilibrium quantities averaged over
the last 5 generations.

Trajectory (`V_A` in units of the base phenotypic variance; prediction / simulation, z):

| h2_0, r (realized rho_y) | t=1 | t=3 | t=10 | t=25 | max abs z over 25 generations |
|---|---|---|---|---|---|
| 0.3, 0.3 (0.298) | 0.3127 / 0.3114 (-0.7) | 0.3250 / 0.3269 (0.7) | 0.3310 / 0.3330 (0.7) | 0.3312 / 0.3337 (0.9) | 3.75 |
| 0.3, 0.6 (0.600) | 0.3283 / 0.3271 (-1.0) | 0.3580 / 0.3597 (1.6) | 0.3805 / 0.3758 (-2.4) | 0.3820 / 0.3775 (-1.8) | 3.00 |
| 0.6, 0.3 (0.298) | 0.6540 / 0.6562 (0.9) | 0.7091 / 0.7091 (0.0) | 0.7439 / 0.7408 (-0.9) | 0.7454 / 0.7435 (-0.3) | 3.44 |
| 0.6, 0.6 (0.600) | 0.7106 / 0.7068 (-1.8) | 0.8558 / 0.8447 (-1.6) | 1.0332 / 1.0179 (-2.4) | 1.0685 / 1.0597 (-2.1) | 2.66 |

`rho_g` at t = 0, 1 and 24 and `h2` at t = 25 also agree in every configuration (|z| <= 3.3;
full table in the script's output).

Equilibrium (prediction / simulation, z):

| equation | h2_0=0.3, r=0.3 | 0.3, 0.6 | 0.6, 0.3 | 0.6, 0.6 |
|---|---|---|---|---|
| eq:rhog-eq (rho_g) | 0.0956 / 0.0975 (1.2) | 0.2122 / 0.2090 (-1.5) | 0.1936 / 0.1937 (0.2) | 0.4371 / 0.4357 (-1.1) |
| eq:VA-eq (V_A) | 0.3323 / 0.3330 (0.3) | 0.3810 / 0.3774 (-1.7) | 0.7438 / 0.7443 (0.2) | 1.0704 / 1.0627 (-1.7) |
| eq:VA-eq-exact (V_A) | 0.3324 / 0.3330 (1.0) | 0.3792 / 0.3774 (-1.6) | 0.7440 / 0.7443 (0.1) | 1.0627 / 1.0627 (0.0) |
| eq:hsq-eq (h2) | 0.3213 / 0.3220 (0.4) | 0.3526 / 0.3500 (-2.9) | 0.6505 / 0.6499 (-0.4) | 0.7283 / 0.7258 (-2.2) |
| eq:g-seg-var | 0.1503 / 0.1501 (-0.7) | 0.1492 / 0.1497 (0.9) | 0.3001 / 0.2993 (-0.6) | 0.2998 / 0.2998 (0.0) |
| eq:g-seg-var-exact | 0.1500 / 0.1501 (0.8) | 0.1500 / 0.1497 (-1.1) | 0.2999 / 0.2993 (-1.3) | 0.2998 / 0.2998 (0.0) |
| V_A / V_A0 vs 1/(1 - rho_g) | 1.108 / 1.110 (0.4) | 1.264 / 1.252 (-1.7) | 1.240 / 1.241 (0.2) | 1.772 / 1.760 (-1.7) |

**Verdict: agrees** (72 of 72). Where the approximate equations miss at all, it is at strong
assortment: `eq:VA-eq` and `eq:hsq-eq` are about 0.7% high, z -1.7 and -2.2. The exact form
with the measured drag term is exact there (1.0627 / 1.0627). The simulator reproduces the
O(1/M_e) linkage-disequilibrium drag that the infinitesimal approximation drops (`M_e` is about
670 here).

## 2. Relative covariances by class (`relative_covariances.py`)

**Simulated.** `y = A + E`, h2_0 = 0.5, unlinked genome of 1,000 sites, 20,000 individuals per
generation, 12 generations. Four regimes:
- random mating or AM (r = 0.5);
- each with either monogamous couples and Poisson family sizes, or the UK presets
  (`Partners.preset("uk_1970")`: about 16% of adults have a second partner with children and 3%
  a third, with `Offspring.preset("uk_1970")`).

The cohort is the last three generations; 6 replicates.

**Theory.** `theory.relatives.predicted_cov` (writeup `eq:path-product` with
`eq:proband-correction`) at the measured `V_A`, `V_Y` and pooled `rho_y`, `rho_g`, which were
`cohort.relative_covariance`'s defaults when this study ran (the mate row now uses the mates'
own generation; see section 3). Under random mating, the mate prediction is set to its
value 0. The measured-input formula is a ratio of two noise terms there; see section 3.

**Measured.** The correlation of each class among the cohort's pairs (double entry for
symmetric classes), for `y` and `g`.

Predicted / simulated correlation (z), AM regimes. All 26 random-mating rows agree with
|z| <= 1.7: parent-offspring 0.250 / 0.251, full siblings 0.249 / 0.251, half siblings
0.125 / 0.123, first cousins 0.062 / 0.062 for `y`, and twice that for `g`.

| class | AM monogamous: y | g | AM, UK presets: y | g |
|---|---|---|---|---|
| mates | 0.501 / 0.498 (-1.3) | 0.288 / 0.288 (0.0) | 0.500 / 0.499 (-0.3) | 0.288 / 0.288 (0.3) |
| parent-offspring | 0.437 / 0.435 (-1.1) | 0.644 / 0.643 (-1.4) | 0.436 / 0.435 (-0.4) | 0.644 / 0.643 (-1.2) |
| full siblings | 0.376 / 0.375 (-0.8) | 0.644 / 0.642 (-1.6) | 0.375 / 0.373 (-0.5) | 0.644 / 0.642 (-1.6) |
| half siblings | (none) | (none) | 0.250 / 0.246 (-1.6) | 0.430 / 0.427 (-1.1) |
| grandparent-grandchild | 0.282 / 0.280 (-0.9) | 0.415 / 0.413 (-1.3) | 0.281 / 0.281 (0.2) | 0.415 / 0.414 (-0.5) |
| avuncular | 0.242 / 0.241 (-1.0) | 0.415 / 0.412 (-1.0) | 0.241 / 0.238 (-1.8) | 0.415 / 0.408 (-3.0) |
| first cousins | 0.156 / 0.154 (-1.1) | 0.267 / 0.264 (-1.2) | 0.155 / 0.153 (-1.8) | 0.267 / 0.263 (-1.5) |

Pairs per replicate: 20,000-24,000 mates, 80,000 parent-offspring, 52,000-60,000 full
siblings, 35,000 half siblings (UK), 140,000-160,000 avuncular, 210,000-240,000 first cousins.

**Verdict: agrees** (52 of 52), including the half-sibling class that crosses two matings of
different rounds under non-monogamy (pooled `rho_y`). One pattern is worth flagging: the
simulated values sit below the prediction in 23 of the 26 AM rows, by 0.001-0.006. That is
about 1% relative and |z| <= 3 per row, so each row agrees, but the sign is shared. The
candidates are the finite-locus drag that section 1 shows in `V_A`, and the last few
generations of approach to equilibrium. Neither was isolated here.

## 3. The mate covariance (task item 4; `mate_covariance.py`)

**Question.** In a small AM run, `cohort.relative_covariance` predicted a phenotypic mate
covariance below the measured `rho_y V_Y`, with the realized mate genetic correlation above
`rho_y h2`. Is this the predictor's inputs (it takes `rho_y` and `rho_g` separately), the
non-equilibrium generations, or the rank-matching mating model?

**Algebra.** For mates the path formula is `V_A rho_g (rho_y/rho_g)^2 = V_A rho_y^2 / rho_g`
(one mating edge, two terminal-mating proband corrections). So
`predicted / measured = (V_A / V_Y) rho_y / rho_g = rho_y h2 / rho_g`: the mate row is a test
of `rho_g = rho_y h2` (`eq:rhog-t`) and nothing else.

**Simulated.** The small run, repeated 100 times: `y = A + E`, h2_0 = 0.5, r = 0.5, unlinked
500 sites, 4,000 per generation, three generations from random-mating founders, cohort = the last
two generations; monogamous, and with the UK presets.

**Rank matching (c).** Let `b = Cov(A, y)/Var(y)` in the mates' generation and `u = A - b y`.
Over mate pairs the following is an identity:

`Cov(A_m, A_f) = b^2 Cov(y_m, y_f) + b[Cov(y_m, u_f) + Cov(u_m, y_f)] + Cov(u_m, u_f)`

Theory keeps only the first term. Any mating rule that pairs on `y` alone leaves the other two
at zero in expectation, whatever its rank rule.

| over 100 replicates (mates' own generation) | monogamous | UK presets |
|---|---|---|
| `rho_g - rho_y h2` (replicate SD) | +0.0024 +/- 0.0018 (0.018) | -0.0006 +/- 0.0018 (0.018) |
| cross term, share of `Cov(A_m, A_f)` | +0.009 (z = 2.1) | +0.001 (z = 0.2) |
| `Cov(u_m, u_f)`, share | 0.000 (z = 0.1) | -0.003 (z = -0.9) |

A second batch of 100 replicates (seed 5000, run interactively) gave `rho_g - rho_y h2` =
-0.0011 +/- 0.0017 and a cross term of -0.0002 +/- 0.0008 for monogamy. **The rank-matching
model adds no genetic resemblance between mates beyond `rho_y h2`.** An early batch of 20
replicates suggested otherwise (z = 3.7); that was chance.

**Inputs (a) and generations (b).**

| | monogamous | UK presets |
|---|---|---|
| predicted / measured, default call (cohort `[-2, -1]`) | 1.041 +/- 0.006 | 1.048 +/- 0.006 |
| replicate SD of that ratio | 0.059 | 0.057 |
| replicates with predicted < measured | 23% | 21% |
| corr(ratio, pooled `rho_g`) across replicates | -0.78 | -0.75 |
| ratio with inputs from the mates' own generation | 0.996 +/- 0.007 | 1.006 +/- 0.007 |
| `V_A`(cohort) / `V_A`(mates) | 1.027 | 1.024 |
| pooled `rho_g` - mates' own `rho_g` | -0.006 | -0.003 |

**Answer.** The observation is a property of the predictor's inputs.
1. The mate prediction divides by the measured `rho_g`, so it carries that estimate's whole
   sampling error. With 2,000 mate pairs the SD of `rho_g - rho_y h2` is 0.018, about 6% of
   `rho_g`. That makes the predicted/measured ratio scatter with SD 0.06 from run to run, and the
   ratio is driven by `rho_g` (correlation -0.78). A run with `rho_g` above `rho_y h2` by chance,
   as in the reported run, gives a prediction below `rho_y V_Y`; about one run in five does.
2. On top of that, `relative_covariance` pools its inputs across generations. `rho_g` comes from
   every union that produced the cohort's generations (including the previous generation's
   matings, whose `rho_g` is lower), and `V_A` is taken over the whole cohort (higher than in the
   mates' generation while AM is building up). Both push the *mean* ratio *up* by about 4-5% in
   this non-equilibrium run. With inputs from the mates' own generation the mean ratio is 1.00.
3. Non-equilibrium matters only through (2). The identity `rho_g = rho_y h2` holds in every
   generation, not just at equilibrium.

**Adopted (after this study).** The mate row of `relative_covariance` now takes its inputs from
the mates' own generation and matings (`inputs["mates"]`); the other classes keep the
cohort-pooled inputs, and the printed table says which generations each input was measured on.
`mate_covariance.py` now reports the new default next to the pooled-input ratio of the table
above. The notebook `03_relatives_and_ibd` explains the row this way.

## 4. Vertical transmission (`vertical_transmission.py`)

**Simulated.** `y = A + VT + E`, `A` with variance 0.5, `E` with 0.5, unlinked 2,000 sites,
20,000 per generation, 8 generations of random mating from founders (who have `VT = 0`).
Two forms:
- `VT = 0.6 x` the parents' mean phenotype;
- `VT = 0.4 x` the mother's phenotype.

8 replicates.

**Theory.** Random mating and Mendelian segregation turn the structural equation into a linear
recursion in `V_t = Var(y_t)` and `C_t = Cov(A_t, y_t)`. For the parents' mean:
- `C' = V_A + b C/2`
- `V' = V_A + V_E + b^2 V/2 + b C`
- `Var(VT') = b^2 V/2`
- `Cov(A', VT') = b C/2`
- `Cov(y', y_mother) = (C + b V)/2`

For the mother only, `b^2 V/2` becomes `b^2 V` and the mother-offspring covariance is
`C/2 + b V`. Each generation's measured `V_A` and `V_E` feed the recursion. The founders'
realized `V_A` contains chance LD between causal sites, which free recombination halves every
generation; with the founders' value held fixed, the early generations missed by about 1%.
`V_t` and `C_t` are propagated by the recursion alone.

**Measured** (prediction / simulation, z) at t = 1, 2, 3 and 8, for `Var(y)`, `Cov(A, y)`,
`Var(VT)`, `Cov(A, VT)` and `Cov(y, y_mother)`: 40 rows. At the last generation:

| t = 8 (prediction / simulation, z) | parents' mean, b = 0.6 | mother only, b = 0.4 |
|---|---|---|
| Var(y) | 1.7422 / 1.7428 (0.1); fixed point V* = 1.744 | 1.4908 / 1.4902 (-0.1) |
| Cov(A, y) | 0.7134 / 0.7136 (0.1) | 0.6282 / 0.6285 (0.2) |
| Var(VT) | 0.3136 / 0.3135 (-0.1) | 0.2387 / 0.2400 (1.0) |
| Cov(A, VT) | 0.2140 / 0.2134 (-0.5) | 0.1259 / 0.1264 (0.3) |
| Cov(y, y_mother) | 0.8793 / 0.8775 (-0.3) | 0.9115 / 0.9129 (0.2) |

**Verdict: agrees** (41 of 41; |z| <= 3.7 across all 40 rows at t = 1, 2, 3, 8). Transmission builds up as its structural
equation implies, generation by generation, for both relations.

## 5. GREML (`greml_bias.py`)

**Simulated.** Every site causal, so a SNP GRM is the right kernel and only each scenario's bias
remains. 10,000 sites on 10 chromosomes of 1 Morgan; cohorts are a whole generation of 3,000;
20 replicates per scenario; Falconer's direct REML solver (in double precision when this study
ran; the wrapper's default is now Falconer's single precision, which agrees to about 1e-6
relative). Scenarios:
1. random mating, `y = A + E`, h2 = 0.5, one generation;
2. the same after 10 generations of AM at r = 0.5;
3. 20 island demes (founder F_ST = 0.05, migration 0.01), `y = A(0.4) + Group(by="deme",
   0.2) + E(0.4)`, two generations;
4. `y = A(0.4) + ParentalGenetic(0.1) + E(0.5)`, direct and parental effects correlated 0.5,
   random mating, fitted with the RDR matrices on members with parents.

**Truth.** `h2 = Var(g)/Var(y)` of the fitted individuals, and the genic share
`sum 2 p0 q0 b^2 / Var(y)`. With deme fixed effects the estimand is the within-deme heritability
`Var_within(A)/Var_within(y)`. For RDR it is `Var(A)`, `Var(P)` and `2 Cov(A, P)`.

| scenario and fit | truth | estimate | diff (SE) | z | verdict |
|---|---|---|---|---|---|
| 1. random mating, whole generation, vs h2 | 0.507 | 0.519 | +0.012 (0.007) | 1.7 | agrees |
| 1. vs genic share | 0.500 | 0.519 | +0.020 (0.009) | 2.2 | agrees |
| 1. one per sibship (n = 1,500), vs h2 | 0.506 | 0.530 | +0.023 (0.017) | 1.3 | agrees |
| 2. AM, whole generation, vs h2 | 0.580 | 0.655 | +0.075 (0.005) | 14.8 | bias (reported) |
| 2. AM, whole generation, vs genic share | 0.420 | 0.655 | +0.235 (0.007) | 31.6 | bias (reported) |
| 2. AM, one per sibship, vs h2 | 0.580 | 0.755 | +0.175 (0.017) | 10.6 | bias (reported) |
| 2. AM, one per sibship, vs genic share | 0.419 | 0.755 | +0.336 (0.019) | 17.3 | bias (reported) |
| 3. structure, no covariates, vs h2 | 0.411 | 0.573 | +0.162 (0.012) | 13.6 | bias as expected |
| 3. deme indicators vs within-deme h2 | 0.485 | 0.496 | +0.011 (0.007) | 1.4 | agrees |
| 3. deme indicators vs total h2 | 0.411 | 0.496 | +0.085 (0.010) | 8.7 | bias (reported; wrong target) |
| 3. 10 PCs vs within-deme h2 | 0.485 | 0.539 | +0.054 (0.007) | 7.5 | bias (reported) |
| 4. RDR `var[o]` | 0.397 | 0.399 | +0.003 (0.015) | 0.2 | agrees |
| 4. RDR `var[p]` | 0.101 | 0.097 | -0.004 (0.018) | -0.2 | agrees |
| 4. RDR `var[op]` | 0.143 | 0.157 | +0.015 (0.024) | 0.6 | agrees |

The deme environment explains 19% of the phenotypic variance in scenario 3. The mean GREML
standard error is 0.034 in scenario 1, close to the replicate SD of its estimates.

**Verdict.**
- **Agrees** under random mating (with or without siblings in the sample), for the RDR
  decomposition, and for the deme-adjusted fit against its estimand.
- Stratification with deme-level environment inflates the uncorrected estimate by 0.16, as
  expected. Deme indicators remove the bias exactly, in the sense that they recover the
  within-deme heritability, not the total. Ten PCs remove only part of it, since they span 10 of
  the 19 dimensions of deme structure.
- Under AM, GREML overstates both the total and the genic heritability, more so without
  siblings (Finding 5). That is the estimator's model meeting AM-induced LD, not a simulator
  error: the random-mating control with the same sizes and the same code agrees.

An earlier run (8 demes, 5 replicates) could not sign the stratification bias: the realized
deme-environment variance of 8 draws varies too much between replicates. It also compared the
deme-adjusted fit with within-deme `Var(A)` over *total* `Var(y)`, a script error since fixed.

## 6. LD Score regression (`ldsc.py`)

**Simulated.** Founders from `founders.Copying.for_targets(Independent, mean_ld_score=8,
r2_decay_cm=0.3, rate_variation=0.5)` on 50,000 sites over five chromosomes of 1 Morgan: a panel
of 10 haplotypes per region, and a lognormal switch-rate multiplier per 5 cM region, so LD Scores
vary along the genome. Two traits, each `Additive(0.4)` on every polymorphic site plus
`Noise(0.6)`, with genetic effects correlated 0.5. GWAS on 20,000 founders (no relatives, no
structure: the true intercept is 1); LD Scores from 1,000 other founders; 6 replicates.

**Theory.** `E[chi^2] = 1 + N h2 l / M` with `h2` the genic heritability (its estimand; the
realized h2 differs from it by chance LD between causal sites: 0.404 against 0.403 here). `rg`
is compared with the genic correlation. The gencov intercept with complete sample overlap equals
the phenotypic correlation.

| prediction / estimate (z) | 5 cM window (mean LD Score 7.7, SD 3.2) | 1 cM window (7.1, SD 2.4) |
|---|---|---|
| h2, intercept fixed at 1 | 0.403 / 0.397 (-0.8); jackknife SE 0.015 | 0.403 / 0.425 (+2.9) |
| h2, free intercept | 0.403 / 0.394 (-0.4); jackknife SE 0.037 | 0.403 / 0.472 (+2.8) |
| free intercept | 1 / 1.007 (0.1) | 1 / 0.863 (-2.1) |
| rg, disjoint halves, intercepts (1, 1, 0) | 0.500 / 0.499 (-0.1) | 0.500 / 0.501 (0.1) |
| rg, one sample, gencov intercept free | 0.500 / 0.550 (+1.5); jackknife SE 0.069 | 0.500 / 0.619 (+3.3) |
| gencov intercept vs phenotypic correlation | 0.198 / 0.125 (-2.1) | 0.198 / 0.041 (-4.0) |

**Verdict.** **Agrees** with a 5 cM window, for h2 under both intercept choices, the intercept
itself, and rg with disjoint samples. With complete overlap and the gencov intercept left free,
rg is 1.5 SE high and the gencov intercept 2.1 SE low. That is the same weak identification the
`ldsc_h2` docstring documents for free intercepts, and it is **inconclusive at this size**.
Fixing the gencov intercept at the phenotypic correlation, as the `ldsc_rg` docstring advises,
is the clean choice. With a 1 cM window, the window truncates the long-range LD of low-rate
regions and every intercept-dependent quantity is biased (Finding 3); rg from disjoint samples
with fixed intercepts is immune.

## 7. PRS-CS (`prscs.py`)

**Simulated.** `Copying` founders as in section 6 on 20,000 sites over 2 Morgans; `y = A + E`,
h2 = 0.5, 1,000 causal sites. The founders split at random into two mating demes without
migration for one generation of random mating. GWAS on 10,000 founders of deme 0; LD reference
of 1,000 founders of deme 1 (1 cM blocks). Targets of 2,000 each:
- founders of deme 1;
- children in deme 1, with no parent in the GWAS sample;
- children in deme 0, the GWAS sample's children.

PRS-CS-auto, 1,000 iterations; 5 replicates.

**Theory.** Shrinkage should beat unshrunk marginal weights. One generation of random mating
leaves accuracy unchanged for targets unrelated to the GWAS sample (recombination erodes LD at
1 cM by about 1%). The GWAS sample's own children should do better (Finding 4).

| r^2 with the true genetic value | PRS-CS | marginal weights |
|---|---|---|
| GWAS generation, held out | 0.557 | 0.466 |
| next generation, unrelated to the GWAS sample | 0.547 (vs same: -0.009, z = -1.1) | 0.453 (-0.014, z = -1.4) |
| next generation, children of the GWAS sample | 0.607 (vs unrelated: +0.060, z = 16) | 0.514 (+0.061, z = 12) |

PRS-CS beats marginal weights by 0.09-0.10 in r^2 (z = 12 and 16). In every target, r^2 with
the phenotype is h2 times r^2 with the genetic value (0.281 against 0.280). One PRS-CS fit
takes about 20 s on 4 threads.

**Verdict: agrees**; the related-target gain is the expected bias.

See also `docs/validation/ibd_by_relationship.md`: realized relatedness and IBD segment sharing by relationship type
(designed pedigrees) against Hill & Weir (2011) and published sharing rates, with the effect of crossover interference
and a check of the library's interference option (`GenomeMap.with_interference`, D-0145; script
`validation/ibd_by_relationship.py`).
