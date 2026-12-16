# Deep-time stage 2: one population-size curve for both time scales (`uk_fitted@2`)

Task task-20261215-040500, 2026-12-15 to 2026-12-16. Decisions: D-0169 (one effective-size curve
read by both time scales), D-0170 (one mating regime through the run-in), D-0174 (the last
generations follow England and Wales births), D-0175 (run-in R = 30). Names follow D-0141: the
**long time scale** is the coalescent history that produces the founders; the **short time
scale** is popstatgensim's own generations (the run-in). "IBD" means segments inherited from a
common ancestor; "background IBD" is IBD the founders already carry at the hand-off. Every number
below is an aggregate.

Scripts: `validation/deep_time/stage2/` (`analytic.py` stage A, `simulate.py` + `pipeline.sbatch`
+ `summarize.py` stage B, `stage_c.py` stage C, `stage_d.py` + `summarize_d.py` stage D,
`tail_shape.py` and the census data with `SOURCES.md`). Records (JSON) are in
`/n/scratch/users/n/nur479/deep_time_stage2/{A,B,C,D}` (prunable).

## What shipped

- `founders.histories`: curve histories (`History.handoff = "curve"`, `History.size_at`,
  `curve_graph`), `runin_census`, `runin_target_sizes` and `handoff_founders`, the births
  series `EW_BIRTHS_PER_GENERATION` / `ew_births_shape`, and the named history **`uk_fitted@2`**
  (provisional; knots `UK_FITTED_2_KNOTS`). `Coalescent` keeps a curve history's size at the
  hand-off (no `handoff_size` override).
- The public call for the run-in's sizes, used through the mating stream's interface
  (`Population(target_sizes=...)`, `SizeTrajectory`):

  ```python
  from popstatgensim.founders import histories as H
  traj = H.runin_target_sizes("uk_fitted@2", 30, n_per_generation=n_over_yield,
                              handoff_ratio=0.82, tail=6, tail_shape="ew_births")
  n_founders = H.handoff_founders("uk_fitted@2", 30, handoff_ratio=0.82)   # 641,656
  ```

  Generations ``g > R - K`` get ``round(n_per_generation * shape(R - g))``; earlier ones
  ``round(Ne(R - g) / 0.82)``.
- Profiles (drafts): `population:uk_1900_1970@6` and `simulation:ukb_like@6`: version 5 with
  `generations: 30`, `founders: coalescent` on `uk_fitted@2`, and the family parameter
  `size_curve: {history: uk_fitted@2, ne_over_n: 0.82, tail: 6, tail_shape: ew_births}`. Mating,
  geography, ages and the cohort yield are version 5's, not refit (see stage D). Versions 1-5
  are unchanged.
- Founders read from tree sequences use the tile store by default from 100,000 founders on
  (`founders.treeseq.TILE_STORE_MIN_FOUNDERS`; `founder_tiles: False` turns it off). See stage C.

## Stage A: the curve, fitted analytically

Expected IBD per pair by length from the pair-coalescence density of a candidate curve,
converted to hap-IBD calls with the caller factors measured in stage 1b (calls over true IBD:
1.81 / 1.20 / 1.13 at 2-4 / 4-6 / 6-10 cM), fitted to UK Biobank's calls per pair per 1000 cM:
0.287 (2-4 cM; chr12, 2 cM seed), 0.0098 (4-6 cM) and 0.0036 (6-10 cM; genome-wide, 4 cM seed).

- Three-knot log-linear curves with knots at different times (F1 10/30/80, F2 15/40/100, F3
  5/25/60 generations) each fit the three bands exactly, but with very different shapes, two
  with a bump at 20-40 generations. **The bands fix integrals of the curve, not its shape**: the
  fit is not identifiable in shape. The two-knot curve misfits (0.89 / 1.16 / 0.94 of real).
- **F4** (knots 20/60/120, monotone): exact fit. Ne 610,085 flat over the last 20 generations,
  526k at 30, 391k at 50, 337,516 at 60, 140k at 80, 58k at 100, 24,300 at 120, Tennessen et
  al.'s 9,279 at 204.6, their sizes above. A monotone-constrained family (M2) agrees within 2%.
  Ranges at loss +0.01: 545k-683k (recent), 269k-423k (at 60), 20k-30k (at 120).
- **Caller-factor alternative.** With the other caller-factor estimate (2.26 / 1.17 / 1.13) the
  fit moves to about 644k / 249k / 48k. The curve depends on how hap-IBD's calls relate to true
  IBD at 2-4 cM.
- F4 is `uk_fitted@2`.

## Stage B: the curve through the coalescent

msprime over the whole curve (DTWF for 205 generations), F4 with two seeds (F1-F3 and M2 one).
Simulated over real:

| target | F4 seed 1 | F4 seed 2 |
|---|---|---|
| hap-IBD calls 2-4 cM (chr12, 3,000 people) | 1.13 | 1.06 |
| 4-6 cM | 1.02 | 1.01 |
| 6-10 cM | 1.01 | 0.95 |
| singletons (GoNL, 0.343 per site) | 1.42 | 1.44 |
| doubletons (0.081) | 0.96 | 0.98 |
| r^2 at 0.5-0.75 cM on rule-selected sites (0.0017) | 0.56 | 0.59 |
| r^2 at 1-1.5 cM (0.0005) | 0.31 | 0.30 |
| LD Score (7.45, pooled GoNL) | 1.12 | 1.07 |

The IBD bands fit. **Two gaps do not respond to the curve**: the singleton excess (about 1.4
times real; every curve shape gives the same) and the long-range LD shortfall (r^2 at 0.3-0.6 of
real beyond 0.5 cM). No candidate curve moves either; they need something other than the size
history (open items).

## Stage C: forward, with genomes (R = 30, chromosomes 21 and 22)

Founders: 641,656 (F4's census at R = 30, Ne / 0.82), coalescent, cached per chromosome. The
run-in follows the curve with the births tail (D-0174), the geography, family and age model of
`ukb_like@5`, and trait-based assortative mating in every generation with causal sites carried
from the founders (D-0170; realized mate correlation on the trait 0.44). hap-IBD as in stage 1b
on the cohort's phased array-rule genotypes, 2 cM and 4 cM seeds. 20,000 cohort (22,551 drawn;
4,358 pairs of degree <= 3 left out of the rates and ratios), one seed, 137 cM.

| | 2-4 cM | 4-6 cM | 6-10 cM |
|---|---|---|---|
| hap-IBD calls / real (unrelated pairs) | 1.21 | 1.10 | 1.00 |
| place ratio by center, simulated (real) | 1.00 (1.06) | 1.09 (1.40) | 1.35 (1.75) |
| place ratio by 100 km birth square, simulated (real) | 1.01 (1.07) | 1.09 (1.56) | 1.35 (2.01) |
| exact run-in IBD only: by center / by square | 1.18 / 1.16 | 1.32 / 1.29 | 1.52 / 1.50 |

A place ratio is the within-place over the between-place rate of calls per pair. Each simulated
ratio rests on 125,000 to 375,000 calls (Poisson SE about 1%).

- The 4-10 cM fit survives the forward run with geography and assortative mating. The 2-4 cM
  excess (1.21; stage B on chr12 gave 1.06-1.13) is partly the chromosomes (the real 2-4 cM
  target is chr12's); one seed cannot separate the two.
- **Place structure is about half of real at 4-10 cM** (excess over 1: 0.09 vs 0.40-0.56 at
  4-6 cM, 0.35 vs 0.75-1.01 at 6-10 cM), as stage A's dilution estimate predicted (about 1.08
  and 1.29 at every R). The size curve and R do not set it; the dispersal model over-mixes. A
  dispersal refit is open (the user's card B).
- **Correction: the 5,000-cohort ratios are inflated.** The 5k smoke run gave 1.21 / 1.77 (by
  center) and 1.22 / 1.68 (by square) at 4-6 / 6-10 cM, apparently matching real at 6-10 cM.
  At a 5k cohort the population has 184,000 people per generation in the tail, so local
  populations are about four times smaller than at 20k and share more recent IBD. The 20k run is
  the reference; UK Biobank's scale (500k) lies further toward large populations.
- Cost: founders 8.4 h (chr22) and 7.7 h (chr21) on one core each, 6-7 GB (chr20 did not finish
  in 9 h); the 20k run 18.6 minutes on 8 cores, 17.7 GB. The founders' first trait evaluation
  decodes the causal sites' tiles through tskit for all 1.28M haplotypes; serially it took over
  70 minutes without finishing, with the tile store on 8 processes the whole build took 6
  minutes (2.7 minutes when the tile file is reused). Hence the new default.
- Assortative mating (D-0170) was expected to move the IBD and LD targets by under 1-2% (the
  run-in pilot's arms were within 1%); the 4-10 cM rates here match stage B within the seed
  noise.

## Stage D: the pedigree under the curve's tail (no genomes)

R = 30, tail K = 6, seed 1; the births-shaped tail (D-0174) against a flat tail; cohorts drawn
by `ukb_like@5`'s ascertainment, two draws each. Counts per 10,000 cohort members against
`targets:ukb_family_counts@1`:

| cohort | tail | PO | FS | deg2 | deg3 | deg2+3 | MZ | two-parent ratio | FS groups 3+ | related |
|---|---|---|---|---|---|---|---|---|---|---|
| target | | 128.1 | 463.8 | 227.2 | 1370 | 1597 | 3.67 | 0.257 | 22.4 | 3023 |
| 5k | births | 119 | 477 | 213 | 1180 | 1400 | 2.55 | 0.300 | 17.9 | 3040 |
| 5k | flat | 155 | 508 | 264 | 1470 | 1740 | 1.94 | 0.331 | 29.1 | 3510 |
| 20k | births | 128 | 481 | 194 | 1160 | 1350 | 3.29 | 0.235 | 20.4 | 3020 |
| 20k | flat | 139 | 458 | 208 | 1360 | 1560 | 1.98 | 0.243 | 19.1 | 3260 |
| 50k | births | 117 | 465 | 179 | 1130 | 1310 | 3.26 | 0.245 | 19.9 | 2930 |
| 50k | flat | 133 | 458 | 215 | 1370 | 1590 | 3.09 | 0.301 | 20.6 | 3260 |

Per member of a 3,000 sample of generation -1 (the cohort's main generation), births / flat
tail: full siblings about 2.6 / 2.4, half siblings 0.17 / 0.15, first cousins 8.1-8.3 / 9.8-9.9,
second cousins about 40 / 40.

**Ne/N in the tail and the deg2/deg3 shortfall.** Above the tail Ne/N is 0.81 in every run (the
0.82 assumed). Inside the births-shaped tail it swings with each size change, 0.48 to 1.09, and
the childless share with it, 0.11 to 0.28; a flat tail holds 0.82 and 0.20. Under the births tail
deg3 is 15-18% and deg2 6-21% below target at every cohort size, where the flat tail met deg3 at
20k and 50k. The two are probably one story: the grandparents' generation (births centered on
1896, 1.39 times the latest generation) is the largest, so the cohort has fewer first cousins
and degree-3 relatives; the parents' generation shrinks against it, which raises childlessness
(0.28) and gives larger sibships in generation -1. Mating was fit at constant size (version 5);
the refit under the tail is task 032502's, not this task's. The 0.82 hand-off ratio holds above
the tail only.

**The step at the join** (the tail's top against the curve's census, 744,006, going forward):
5.4-fold drop at 5k, 1.34-fold drop at 20k, 1.9-fold rise at 50k (births tail), 19-fold rise at
500k (by scaling). It shows only in the first tail generation (at 5k: Ne/N 3.4 and 72% childless
there; at 50k: Ne/N 0.39 and 8% childless). In the cohort it shows only for the flat tail at 5k
(PO, FS, deg2 and deg3 15-20% high).

**Realized yield** under the births tail: 0.031-0.032 (flat: 0.027-0.029), because the cohort's
main generation is 1.15 times the latest; `ukb_like@6` keeps version 5's 0.0272, so its cohorts
come out about 15% above the size asked until the yield is remeasured.

**Empty map cells** (by scaling every cohort size's cell set to every run-in generation, R = 20
and 30): none is ever empty. At a 500k cohort, above the tail (642k-744k people against 18.4M
at n/yield), the smallest cells hold 2 people, 78-89 cells fewer than 10 (0.07% of people) and
125-135 fewer than 20; at 5k and 50k no cell drops below 10.

## The run-in length: R = 30 (D-0175)

R = 30 was run; **R = 20 was not measured against it** (stage C ran one R to fit the budget).
The argument that R between 20 and 30 changes little today: place structure from unstructured
founders has a memory of about 10 generations (task-20261215-062658: 96% of the between-center
F_ST is resolved within 10 generations), and both lengths run at least the last 10 generations
forward with full geography. Generations 20-30 before today are either a panmictic coalescent
(R = 20) or forward geography whose structure has decayed by today (R = 30). Stage A's dilution
estimate gave the same place ratios at R = 20, 30 and 50. What R does change is the founder
count (744,006 at R = 20, 641,656 at 30) and the run-in's cost.

## Open items

1. Survivorship: the tail follows live births, not survivors to adulthood; survival rose over
   the period. Not corrected (no life tables sourced).
2. Realistic Ne/N in the tail (D-0174 option c) is future work; the census tail is joined to the
   curve's census with a step that depends on the cohort size.
3. The genome-wide 2 cM real IBD set (the 2-4 cM target is chr12 only).
4. The curve's shape is not identified by the IBD bands; the caller-factor alternative gives
   644k / 249k / 48k.
5. Singleton excess (about 1.4) and long-range LD shortfall (r^2 0.3-0.6 of real), which no size
   curve moves.
6. Place structure at about half of real: dispersal refit (card B, with the user).
7. deg2/deg3 under the births tail, and the cohort yield under it: task 032502's refit.
8. `ukb_like@6` / `uk_1900_1970@6` are drafts: release after 032502's refit and a fit record.
9. Replicate library (D-0171): one founder realization now serves every cohort size (the
   founders are the curve's census at the hand-off, 641,656); about 16 core-hours per two
   chromosomes per realization on one core, so a library of 10 for the whole genome needs a
   cheaper founder build or many jobs. chr20 did not finish in 9 h at 642k founders.
10. Stage C ran one seed on chromosomes 21 and 22 only.
