# Short-time-scale run-in pilot: 50 generations, geography and two mating regimes

Task task-20261211-025946 (D-0139), 2026-12-11. Measurement only: no change to the package.
Names follow D-0141: the **long time scale** is the coalescent history that would produce the
founders (not built here); the **short time scale** is popstatgensim's own generations.
Scripts: `validation/deep_time/runin_pilot.py` (the runs) and `runin_summary.py` (the tables).
Records (aggregate JSON) are in `/n/scratch/users/n/nur479/runin_pilot/{smoke,full,full_ten_places}`.
Everything below is aggregates.

## Setup

- **Population.** `simulation:ukb_like@4` as it stands: realistic founders (drawn on demand),
  the 20 km map of Britain, dispersal, family moves, partners matched by age, twins. The only
  change is the number of generations: 50 instead of 10. Genome `human_like(716,197)` (the
  array's density). Genome store: mosaic store, composition on demand, **stored crossover
  records** (child-keyed crossovers, D-0096, are not merged).
- **Sizes.** Smoke test at a cohort of 5,000 (183,824 per generation, 9.4 million people), then
  the pilot at 20,000 (735,296 per generation, **37.5 million people**). Tables are from the
  20,000 runs unless marked. One seed (101) for every run; 4 cores per job.
- **Trait.** `y = A + E`, 1,000 causal sites, `h2 = 0.5` in the founders.
- **Regimes.** Geography only is the profile's own mating (local mating demes, dispersal,
  age matching at `r = 0.9`, no trait). The trait regime is the same mating with the
  assortment index widened from age to age plus `y`: `Assortment(r=0.95, on={age: 0.858, y:
  0.513})`. The package matches mates on one index, so the trait cannot be added beside age as
  a second assortment; the realized mate correlations at the end are 0.46 on `y` and 0.76 on age
  (against 0.89 on age under the profile's mating). I aimed at about 0.25 on `y` and got more;
  the realized values are what the tables use.
- **Arms**, same seeds:
  - **A**: the trait regime in all 50 generations; the causal sites are carried from the
    founders on.
  - **B**: geography only for 38 generations, then the trait regime for 12. As the user
    specified (relayed 2026-12-11), nothing genetic is computed for the trait in the first 38
    generations: no causal site is decoded or carried and no trait is evaluated. Crossovers are
    still drawn and stored every generation, because without child-keyed crossovers they cannot
    be drawn later, and the IBD measures need them. At the switch the trait is evaluated on
    generation 38, which decodes its causal sites from founder mosaics.
- **The switch** needed no package change: `Population.run(k, mating=...)` replaces the mating
  model from that run on. What the package lacks is a way to say "no traits until generation
  k": the script switches trait evaluation off until the switch (`Population._evaluate`
  replaced for those generations), which is a test harness, not an interface.
- **Comparison runs.** The usual 10 generations with the same seed, under the profile's mating
  and under the trait regime. Their first 10 generations equal arm B's and arm A's, as
  expected (identical structure figures at generation 10).

## Cost

20,000 cohort; wall time on 4 cores; peak RSS from `ru_maxrss` after each stage (monotonic, so a
stage's figure includes the earlier ones) and `/usr/bin/time -v` for the whole job.

| stage | arm A | arm B |
|---|---|---|
| founders and generation 0 | 188 s | 97 s |
| pedigree (mating, ages, tables), 50 generations | 226 s | 245 s |
| drawing crossovers (meiosis minus splicing) | 195 s | 213 s |
| carrying causal sites (splicing + trait evaluation) | 91 s | 1,306 s |
| of which, the switch (decoding all of generation 38) | - | 1,282 s |
| the whole run, peak RSS | 520 s, 21.4 GB | 1,769 s, 45.7 GB |
| first 38 generations of arm B (no causal sites) | - | 339 s, 15.5 GB |
| cohort draw | 86 s | 123 s |
| composing the cohort's founder mosaics through 50 generations, peak RSS | 163 s, 43.2 GB | 272 s, 45.7 GB |
| decoding the cohort's dosages at all 716,197 sites (from chromosome 22) | 394 s | 408 s |
| founder segments per haplotype at the end, mean (95th percentile) | 1,761 (1,832) | 1,761 (1,833) |
| whole job, with every measurement below | 60 min, 61.0 GB | 93 min, 61.2 GB |

The smoke test (5,000) took 27 and 30 minutes and 16.9 and 17.3 GB for the whole jobs.

**Arm B as specified costs more than arm A, not less.** Skipping the causal sites for 38
generations saves about 90 s of founder decoding and about 70 s of splicing and evaluation, but
the switch must then give every member of generation 38 a genotype at the causal sites (mating
on the trait reads everyone's value). With stored records that means composing the whole of
generation 38 from founder mosaics, about 1,370 segments per haplotype: 1,282 s and 45.7 GB at
20,000, against 91 s for carrying the sites through all 50 generations in arm A. Net, arm B's
run is 1,250 s slower and its peak twice as high. Child-keyed crossovers would not change this:
the switch still needs every ancestor's crossovers. Carrying the causal sites through the
geography-only generations is the cheap option (they do not affect mating there, so the
regime's content is unchanged).

**Extrapolation to a cohort of 500,000** (18.4 million per generation, 919 million people over
50 generations; linear in size, as the scale check of D-0130 found; estimates, not runs):

| stage | arm A | arm B |
|---|---|---|
| pedigree | 1.6 h | 1.7 h |
| crossovers | 1.4 h | 1.5 h |
| causal sites | 0.6 h | 9 h (the switch alone) |
| run peak RSS | about 540 GB | about 1.15 TB |
| composing the cohort's mosaics | 1.1 h, about 1.1 TB | as A |
| decoding dosages at array density | 2.7 h | as A |

Time would fit a 9-hour job stage by stage (not arm B's switch). **Memory does not fit at any
stage past generation 0**: the 50-generation pedigree with stored records alone is about 25
times the 20,000 run's 21 GB. Within 128 GB, arm A runs to a cohort of about 60,000 (bound by
composing the cohort's mosaics, 43 GB at 20,000) and arm B to about 55,000. A 500,000 cohort
with a 50-generation short time scale needs a leaner store (records not kept for generations
whose descendants are not asked for, child-keyed crossovers, a smaller per-person table) or a
cohort-scaled-down population; that is design, not this pilot.

## 1. Where detectable IBD comes from

Every IBD segment of at least 2, 3 and 4 cM between cohort members (a random 8,000 of the
cohort, 32 million pairs; the 5,000 smoke test gives the same shares), by the generation of the
common ancestor. The ancestor is found by composing the cohort's mosaics a second time with the
haplotypes of generation G as labels, for G = 0, 1, 10, 20, 30, 40, 45, 48: two haplotypes share
a generation-G label over a stretch exactly when their lineages meet there at or after G. A
segment goes to the most recent G whose shared stretches cover at least half of it. Generation 0
is the founders; most of the cohort is in generation 49 (86%), the rest in 48 and 50.

Arm A (arm B within 1% in every cell):

| common ancestor's generation (0 = latest) | segments >= 2 cM per 1,000 pairs | >= 3 cM | >= 4 cM | share of >= 2 cM | share of >= 4 cM |
|---|---|---|---|---|---|
| -50 (the founders' meioses) | 1.64 | 0.62 | 0.23 | 0.019 | 0.007 |
| -49 to -41 | 16.0 | 6.6 | 2.8 | 0.181 | 0.080 |
| -40 to -31 | 20.4 | 10.2 | 5.1 | 0.231 | 0.149 |
| -30 to -21 | 21.6 | 13.2 | 8.1 | 0.244 | 0.235 |
| -20 to -11 | 19.1 | 14.2 | 10.6 | 0.216 | 0.308 |
| -10 to -6 | 6.6 | 5.7 | 4.9 | 0.075 | 0.144 |
| -5 to -3 | 2.5 | 2.3 | 2.2 | 0.028 | 0.064 |
| -2 to 0 | 0.49 | 0.48 | 0.47 | 0.006 | 0.014 |
| all | 88.4 | 53.4 | 34.4 | 1 | 1 |

The rate per generation follows the constant-size expectation closely: an ancestor `g`
generations back leaves segments longer than `L` cM at a rate proportional to
`g exp(-g L / 50)`. Fitted to the bins at depth 6 and beyond:

| L | depth 49 | 44 | 34.5 | 24.5 | 14.5 | 7 | 3 | share the shape puts before the founders |
|---|---|---|---|---|---|---|---|---|
| 2 cM, observed (fitted) | 1.64 (1.63) | 1.78 (1.79) | 2.04 (2.05) | 2.16 (2.18) | 1.91 (1.92) | 1.33 (1.25) | 0.83 (0.63) | **0.41** |
| 3 cM | 0.62 (0.61) | 0.74 (0.74) | 1.02 (1.03) | 1.32 (1.33) | 1.42 (1.44) | 1.15 (1.09) | 0.78 (0.59) | **0.20** |
| 4 cM | 0.23 (0.23) | 0.31 (0.31) | 0.51 (0.52) | 0.81 (0.82) | 1.06 (1.08) | 0.99 (0.95) | 0.73 (0.56) | **0.09** |

(per 1,000 pairs per generation of ancestor depth; the excess at depths 3-7 is close kin,
whom recruitment enriches.)

**Answer.** The claim holds for segments of 4 cM and longer and fails for 2 cM. At 2 cM the
rate per generation of ancestor depth is still near its peak at the founders: the per-generation
rate at depth 49 is 75% of the peak, and the fitted shape says that about 40% of the 2 cM
segments a constant-size population would have come from ancestors before generation -50 and
are cut off by the founders; at 3 cM 20%, at 4 cM 9%. The peaks sit where the review predicted
(about 25 generations for 2 cM, 15 for 4 cM), but the tail is long because the number of
segments from depth `g` falls only as `g exp(-g L / 50)`. So with a 50-generation short time
scale, the long time scale still supplies a large share of the 2-3 cM segments: the founders
would have to carry background relatedness from a matched effective size at the hand-off (the
review's section 3), and the 2-4 cM band in particular is the long time scale's to get right.
For scale: UK Biobank's between-center rate in the 2-4 cM band (chromosome 12 at 2 cM,
`notes/structure_targets_ukb.md`) is about 0.95 segments per pair genome-wide, against 0.054 in
the simulation (88.4 - 34.4 per 1,000 pairs); at 4 cM and above they are of the same order (UK
Biobank 4-10 cM about 0.045, simulation 0.034 for all >= 4 cM). Caller settings and false
positives inflate the real 2-4 cM figure, but not eighteenfold, so most real 2-4 cM sharing is
older than any short time scale of this length.

## 2. Whether fine-scale structure has settled

The yardstick the coordinator relayed: within-place over between-place IBD (segments per pair)
by length band, from the simulation's true segments, pairs of degree 3 or closer left out (by
pedigree kinship within 6 generations, as UK Biobank's KING pairs are), every 10 generations. In
a random sample of 8,000 born in that generation; places are the 100 km British National Grid
square of the birth cell (UK Biobank's birth squares) and the 20 km cell (the simulation's deme).
At the end also in the cohort, by assessment center (nearest of the 22 to the residence, as
recruitment uses) and by birth square.

| run | place | generation | 2-4 cM | 4-6 cM | 6-10 cM |
|---|---|---|---|---|---|
| arm A | 100 km square, random sample | 10 | 2.17 | 2.24 | 2.37 |
| arm A | | 20 | 1.27 | 1.36 | 1.52 |
| arm A | | 30 | 1.12 | 1.21 | 1.38 |
| arm A | | 40 | 1.08 | 1.16 | 1.34 |
| arm A | | 50 | 1.06 | 1.14 | 1.30 |
| arm B | 100 km square, random sample | 10 | 2.12 | 2.22 | 2.38 |
| arm B | | 20 | 1.28 | 1.36 | 1.50 |
| arm B | | 30 | 1.12 | 1.21 | 1.36 |
| arm B | | 40 | 1.08 | 1.15 | 1.34 |
| arm B | | 50 | 1.05 | 1.12 | 1.30 |
| arm A | 20 km cell, random sample | 10 / 20 / 30 / 40 / 50 | 6.23 / 2.15 / 1.49 / 1.33 / 1.25 | 6.74 / 2.57 / 1.92 / 1.69 / 1.57 | 7.38 / 3.47 / 2.72 / 2.56 / 2.38 |
| arm B | 20 km cell, random sample | 10 / 20 / 30 / 40 / 50 | 6.10 / 2.20 / 1.49 / 1.32 / 1.24 | 6.54 / 2.59 / 1.85 / 1.67 / 1.55 | 7.47 / 3.41 / 2.55 / 2.58 / 2.45 |
| arm A | assessment center, cohort | 50 | 1.08 | 1.18 | 1.42 |
| arm B | assessment center, cohort | 50 | 1.08 | 1.18 | 1.42 |
| arm A | 100 km square, cohort | 50 | 1.08 | 1.18 | 1.42 |
| arm B | 100 km square, cohort | 50 | 1.07 | 1.18 | 1.42 |
| usual 10 generations (profile's mating) | assessment center, cohort | 10 | 2.91 | 3.05 | 3.28 |
| usual 10 generations (profile's mating) | 100 km square, cohort | 10 | 2.98 | 3.11 | 3.35 |
| UK Biobank (UK ancestry) | assessment center | - | 1.06 | 1.40 | 1.75 |
| UK Biobank (UK ancestry) | 100 km birth square | - | 1.07 | 1.56 | 2.01 |

Also measured (random samples of 20,000 per generation; 2,000 marker sites with founder MAF of
at least 5%): Hudson F_ST between neighboring 20 km cells stays at 2.5-4.3e-3 from generation 10
on, without a trend; between 100 km regions it moves between 0.7e-3 and 2.6e-3 from one
checkpoint to the next (noisy: 2,000 markers in LD, equal weight to small remote regions). IBD
per pair against distance between birth cells (cM in segments >= 2 cM): the excess of pairs
within 50 km over pairs more than 400 km apart is 0.10-0.22 cM from generation 10 to 50, without a trend, in both
arms, while the background (>400 km) keeps rising, 0.09, 0.18, 0.26, 0.34, 0.39 cM at generations
10-50, because the founders are unrelated (the item-1 truncation).

F_ST between assessment centers in the cohort (one member of each pair of degree 3 or closer
dropped; 16,000 members): arm A 4.4e-5, arm B 7.9e-5, the usual 10 generations 2.9e-5 and
-1.4e-5; UK Biobank 8.3e-5. With 2,000 markers in LD and one replicate the simulation's values
carry an error of a few 1e-5, so they agree with UK Biobank in order of magnitude and no better
can be said.

**Answer.** The structure's shape has nearly settled by generation 50 but has not stopped
moving, and it does not reach UK Biobank's. The 2-4 cM ratio settles by about generation 30-40
and at 50 matches UK Biobank (1.06-1.08 against 1.06-1.07); the usual 10 generations are far off
there (2.9-3.0), which is the clearest gain of the longer short time scale. The 4-6 and 6-10 cM
ratios fall fast until generation 30 and then slowly (6-10 cM by square: 1.38, 1.34, 1.30 at 30,
40, 50), still drifting down at 50, and they end below UK Biobank's (centers 1.18 and 1.42 against
1.40 and 1.75; squares 1.14 and 1.30 in random samples against 1.56 and 2.01). So the simulated
geography mixes too much at the scale of recent centuries: dispersal and family moves fitted to
parent-offspring and sibling birthplace distances give too little local sharing of long segments
when run for 50 generations. That is a fit question for stage 2 (it may also reflect real
history: lower mobility before the 20th century than the 1900-1970 fit implies). F_ST between
neighboring cells reaches its level within 10 generations and stays there; it is not a sensitive
yardstick here.

## 3. Whether the two arms differ at the end

| quantity, last generation | arm A | arm B |
|---|---|---|
| genetic variance V_A | 0.900 | 0.892 |
| genic variance (current frequencies) | 0.525 | 0.553 |
| V_A / genic | 1.71 | 1.61 |
| h2 | 0.644 | 0.641 |
| mate correlation, y | 0.458 | 0.448 |
| mate correlation, genetic value | 0.423 | 0.411 |
| share of V_A from covariance between causal sites on different chromosomes | 0.393 | 0.359 |
| share of V_A from LD within chromosomes | 0.024 | 0.022 |
| mate correlation, age | 0.764 | 0.762 |

Trajectory of V_A (arm A from the start; arm B from the switch): arm A 0.573, 0.740, 0.834,
0.873, 0.892, 0.902 at generations 1, 5, 9, 13, 17, 21, then flat at 0.90; arm B 0.686, 0.814,
0.873, 0.892 at 3, 7, 11, 12 generations after the switch. Items 1 and 2 are the same in the
two arms to within 1% (item 1) and to within the noise of one replicate (item 2).

**Answer.** No difference that matters for IBD or geography, and a small one for the trait. Twelve
generations of the trait regime bring V_A, h2 and the mate correlations to within 1-2% of 50
generations' (arm A reached its plateau after about 17-20 generations; arm B is at arm A's
generation-17 level). The cross-chromosome share is 9% lower in arm B (0.359 against 0.393), and
its genic variance 5% higher, so V_A's composition is a little short of equilibrium; the genic
difference is larger than drift alone would give and is from one replicate per arm, not
investigated. For IBD and structure B is enough; for analyses that depend on the cross-chromosome
LD of assortative mating at equilibrium (for example the drag on V_A), B's 12 generations get
about 90% of it, and a few more trait-regime generations (say 18-20) would close it. Replicates
are needed before reading more into a 0.03 difference.

## 4. The distant-relative check

Cohort pairs per 10,000 members by degree, KING-style bins on kinship (degree d: kinship in
`[2^-(d+1.5), 2^-(d+0.5))`). Pedigree kinship through common ancestors within 10 or 12 generations
of the younger member; IBD kinship from the true segments of at least 2 cM (total length / 4L).

| degree | arm A pedigree, depth 10 | arm A pedigree, depth 12 | arm A IBD | arm B pedigree, depth 10 | arm B pedigree, depth 12 | arm B IBD | 10 generations, profile, pedigree | 10 generations, profile, IBD | 10 generations, trait, pedigree | 10 generations, trait, IBD |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 566 | 566 | 566 | 577 | 577 | 576 | 572 | 573 | 546 | 546 |
| 2 | 209 | 209 | 224 | 207 | 207 | 223 | 202 | 221 | 199 | 211 |
| 3 | 1416 | 1416 | 1403 | 1403 | 1403 | 1405 | 1415 | 1400 | 1345 | 1329 |
| 4 | 796 | 796 | 1397 | 889 | 889 | 1461 | 910 | 1472 | 808 | 1400 |
| 5 | 4854 | 4853 | 4083 | 4862 | 4862 | 4201 | 4773 | 4169 | 4998 | 4268 |
| 6 | 3188 | 3189 | 8044 | 3371 | 3374 | 7993 | 3615 | 7985 | 3337 | 7984 |

(Pedigree degrees 5 and 6 sit unevenly because second cousins' kinship, 1/64, falls in the degree-5
bin and half second cousins' in degree 6.)

**Answer.** Depth does not explain the gap. Going from 10 to 12 generations of pedigree changes
no count by more than 3 pairs per 10,000; the 50-generation cohorts' fourth- to sixth-degree
counts are within the spread between the two 10-generation runs (about 10%, which is run-to-run
variation); and the IBD-based counts, which include whatever background sharing the 40 extra
generations add, are the same in the 50- and 10-generation runs (degree 6: 8,044 and 7,993
against 7,985 and 7,984). Version 3's 0.5-0.7 times UK Biobank's fourth- to sixth-degree pairs is
not a missing-depth effect; per D-0133 it remains a measurement question.

## What the package lacks (reported, not designed)

1. **A trait-free phase.** No way to declare that traits start at generation k; arm B suppressed
   trait evaluation in the script. More useful than the interface would be the finding above:
   carrying the causal sites through geography-only generations is cheap, and deferring them
   costs a full decode at the switch.
2. **More than one assortment.** One rank-copula index per mating model: matching on age and on
   a trait at separate correlations is not possible, so the trait regime weakens age matching
   (0.89 to 0.76). Relevant to the mating-model rework.
3. **Memory at depth.** Stored records and per-person tables for 50 generations rule out a
   500,000 cohort in one job (see Cost).

## Not done

- One replicate per arm. Item 3's small differences need replicates.
- Pedigree kinship was not traced deeper than 12 generations (14 at the 5,000 smoke test, where
  10 and 14 also agree); IBD kinship covers all depths.
- F_ST error bars (block jackknife) were not computed.
