# Long time scale, stage 1b: choosing the history by fit

Task task-20261211-054724 (D-0142, D-0143, D-0151), 2026-12-11. Measurement and fit only: no
change to the package. Scripts: `validation/deep_time/stage1b/` (`ne_pedigree.py`,
`histories.py`, `simulate.py`, `analyze.py`, `dtwf_stats.py`, `gonl_sfs.py`, `kg_sfs.py`,
`summarize.py`). All jobs imported popstatgensim from a detached worktree pinned at bafef1c.
Raw JSON: `/n/scratch/users/n/nur479/deep_time_stage1b/` (prunable). Every number here is an
aggregate.

Words (D-0141): the **long time scale** is the coalescent history that produces the founders;
the **short time scale** (the **run-in**) is popstatgensim's own generations; the **hand-off**
is where one ends and the other starts. Times below are generations before today unless
marked "above the hand-off". The run-in is 50 generations (D-0151's working value).

## 1. popstatgensim's effective size

`ne_pedigree.py`: `simulation:ukb_like@5`, pedigree only (a token genome), two measures. (a)
Exact, one generation: the chance that two distinct genes of a generation copy the same parental
gene, from every parent's number of children (monozygotic co-twins counted as one copy); Ne =
1 / (2 rate). (b) Traced: 200,000 random genes of the last generation traced back through the
pedigree to the founders, a random parental gene at each step; hazard = pairs coalescing in a
generation over pairs not yet coalesced. (b) includes geography (nearby lineages meet sooner).

| cohort | per generation (N) | generations | one generation: Ne / N, median (range) | traced: Ne / N, pooled | peak memory | wall |
|---|---|---|---|---|---|---|
| 5,000 | 183,824 | 50 | 0.807 (0.793-0.815) | 0.820 | 7.1 GB | 3 min |
| 20,000 | 735,296 | 50 | 0.818 (0.813-0.821) | 0.815 | 27 GB | 13 min |
| 50,000 | 1,838,236 | 20 | 0.823 (0.818-0.825) | 0.828 | 28 GB | 13 min |

**Ne = 0.82 N**, flat across generations (no transient after the founders) and across cohort
sizes; the two measures agree, so geography does not change the random-pair rate within 50
generations. At a cohort of 20,000 that is about 600,000; at 500,000 (18.4 million per
generation) about 15 million. Recommended: **`handoff_ratio = 0.82`** (stage 1a's default is 1,
the census count).

## 2. Candidates

Each candidate is the whole history seen from today (`histories.py`): a panmictic deme of
popstatgensim's Ne for the 50 run-in generations (600,000, the 20,000-cohort scale; 581,000 in
the first round), then the long time scale, whose size just above the hand-off is that same Ne
(D-0142).

- **4A21 capped**: stdpopsim `AncientEurope_4A21`, `Bronze` deme, held at the hand-off size back
  to its creation at 140 generations (the growth to 592 million removed), then the published
  ancient demes. Its own mutation rate, 1.25e-8.
- **2T12 capped**: stdpopsim `OutOfAfrica_2T12` (Tennessen et al. 2012), `EUR`, held at the
  hand-off size back to 204.6 generations, then the published history. Mutation rate 2.36e-8.
- **2T12 growth re-anchored**: 2T12 with its recent exponential growth kept but ending at the
  hand-off size instead of 501,436.
- **UK-fitted**: 2T12's backbone with the recent epoch fitted to UK Biobank's IBD: the hand-off
  size held for a short **bridge** (1 or 10 generations; D-0142), then a drop to `n1`, declining
  backward exponentially to 2T12's 9,279 at 204.6 generations. Fitted: `n1` and the bridge.

Published models keep their own times (model time 0 = today), so the hand-off sits 50
generations into them.

## 3. Targets and how they are compared

- **(a) LD decay**: the UK Biobank array table (`docs/architecture/ukb_like_cohort.md`; 5,000
  people, chromosomes 2, 8, 15, 22, sites with MAF >= 1%, 166 per cM, r^2 minus 1/n_haps).
  Simulated: 5,000 people today, site rule `array/1` on their counts, then the same recipe.
- **(b) Frequency spectrum**: GoNL release 5.3, the public site list (AC/AN among the 499
  unrelated Dutch parents, about 13x sequencing, PASS SNVs): the sequenced sample, matched in
  size by the first 499 simulated people. 1000 Genomes GBR (91) is reported too but is low
  coverage and misses singletons (singleton share 0.229 on chr22), so it is not used for the fit.
- **(c) IBD per pair by length**: UK Biobank's hap-IBD calls (`notes/structure_targets_ukb.md`,
  UK ancestry, close relatives removed, artifact blocks masked): chr12 at 2 cM (2-4 cM 0.287
  segments per pair per 1000 cM, 4-6 0.0145, 6-10 0.0046) and the genome at 4 cM (4-6 0.0098,
  6-10 0.0036). **Simulated data go through the same caller**: hap-IBD with
  `min-seed = min-output` = 2 or 4 cM on the array-rule sites of 3,000 simulated people (chr12),
  perfectly phased.

**The caller must be modeled.** hap-IBD on simulated array data reports 1.5 to 1.8 times the
expected true count at 2-4 cM (the Palamara-style expectation computed from each history's
pair-coalescence density, column "analytic") and 1.1 to 1.3 times at 4-6 cM; at 10 cM and above
calls and expectation agree. So the real 0.287 is not a true-IBD rate: the "18x" of D-0151
compared calls with true segments. In true-IBD terms the UK-fitted history gives about 0.155,
2.6 times the 4A21 run's 0.059, not 18 times. (tskit's `ibd_segments`, stretches sharing one
common-ancestor node, depends on the sample size and was not used as the truth.)

A second caller effect: in the real data the 2 cM run finds about 45% more 4-6 cM segments than
the 4 cM run; in simulated data both runs give the same 4-6 cM count. Real 4-6 cM segments are
probably split by phasing errors, which a 4 cM seed misses and a 2 cM seed re-joins. So the 4-6
and 6-10 cM bands are compared with the 4 cM calls, and the 2-4 cM band carries a phasing
uncertainty that perfect simulated phasing cannot reproduce.

## 4. Fit table

chr12 (IBD) and chr22 (spectrum, LD) at the 20,000-cohort scale, seed 1; a second seed of the
UK-fitted rows differs by at most 0.016 in the 2-4 cM rate and 0.0001 in the others. LD Score is
from chr22 (chr12's map carries long-range LD around its centromere and reads 10-16 for every
history).

| history | singletons / doubletons / MAF < 1%, n = 499 | r^2 at 0.05-0.075 / 0.1-0.15 / 0.2-0.3 / 0.5-0.75 / 1-1.5 cM | LD Score | hap-IBD 2 cM: 2-4 cM | hap-IBD 4 cM: 4-6 / 6-10 cM | expected true 2-4 / 4-6 / 6-10 |
|---|---|---|---|---|---|---|
| **real** | **0.343 / 0.081 / 0.559** (GoNL chr22; chr12 0.366 / 0.077 / 0.572) | **0.028 / 0.014 / 0.0057 / 0.0014 / 0.0004** | **4.32** | **0.287** | **0.0098 / 0.0036** | |
| 4A21 capped | 0.519 / 0.124 / 0.814 | 0.016 / 0.0057 / 0.0020 / 0.0004 / 0.0001 | 4.05 | 0.089 | 0.0067 / 0.0032 | 0.059 / 0.0060 / 0.0031 |
| 2T12 capped | 0.587 / 0.065 / 0.744 | 0.044 / 0.019 / 0.0058 / 0.0007 / 0.0001 | 7.28 | 0.092 | 0.0068 / 0.0034 | 0.040 / 0.0060 / 0.0031 |
| 2T12 growth re-anchored | 0.532 / 0.084 / 0.729 | 0.043 / 0.020 / 0.0061 / 0.0008 / 0.0001 | 7.13 | 0.190 | 0.0077 / 0.0035 | 0.084 / 0.0066 / 0.0031 |
| UK-fitted, bridge 1, n1 150k | 0.486 / 0.094 / 0.702 | 0.039 / 0.021 / 0.0070 / 0.0009 / 0.0001 | 7.64 | 0.302 (seed 2: 0.286) | 0.0114 / 0.0036 | 0.157 / 0.0096 / 0.0032 |
| **UK-fitted, bridge 10, n1 115k** | 0.486 / 0.089 / 0.701 | 0.039 / 0.019 / 0.0067 / 0.0010 / 0.0001 | 7.20 | **0.280** (seed 2: 0.279) | **0.0104 / 0.0035** | 0.155 / 0.0087 / 0.0031 |

The scan behind the fit (chr12, hap-IBD 2 cM, 2-4 cM; target 0.287): bridge 1: n1 60k 0.444,
90k 0.354, 130k 0.306, 150k 0.302 / 0.286; bridge 10: n1 60k 0.403, 90k 0.312, 115k 0.280 /
0.279, 130k 0.277. The full table with every run is `fit_table.md` in the scratch directory.

## 5. Reading

**IBD (c)** decides it. Every history that keeps the hand-off size for long above the hand-off
(4A21 capped, 2T12 capped) gives a third of the real 2-4 cM calls, and re-anchoring Tennessen's
growth gives two thirds. Only a population much smaller than popstatgensim's a few generations
above the hand-off reaches the real rate: about 115,000 after a 10-generation bridge (or 150,000
after one generation), declining to Tennessen's 9,279 at 204.6 generations (about 6,000 years).
That also brings 4-6 cM to the real value (0.0104 against 0.0098) without hurting 6-10 cM, which
the run-in sets. In true-IBD terms 90% of the 2-4 cM segments, 43% of the 4-6 cM and 7% of the
6-10 cM segments then have their common ancestor above the hand-off.

**LD (a)** separates the backbones, not the recent epochs. At 0.1-0.75 cM the 2T12-based
histories are within 0.7-1.5 times the array (0.019-0.021 / 0.0058-0.0070 / 0.0007-0.0010
against 0.014 / 0.0057 / 0.0014); 4A21 has 2.5-3.5 times too little there. At the shortest
distances every 2T12 history has about 1.5 times the array's r^2 and an LD Score of 7.1-7.6
against 4.32, while 4A21 matches (4.05). Arrays pick tag SNPs, which lowers r^2 between close
sites; rule `array/1` does not (review 6.4), so the short range is expected to read high for a
correct history and is the weaker evidence. Beyond 1 cM all histories have a quarter of the
array's r^2 (0.0001 against 0.0004); UK Biobank's long-range LD likely comes from its structure
(places, ancestry groups), which a panmictic history does not have.

**Spectrum (b)** favors no candidate and points at the run-in. All histories have too many rare
variants in 499 people: singletons 0.44-0.59 against GoNL's 0.34-0.37. The founders themselves,
sampled at the hand-off at the 5,000-cohort scale (section 7), have 0.39; 50 generations of a
large panmictic run-in then add the excess (more recent mutations on long external branches).
GoNL's 13x calls also miss some singletons, so part of the gap is the target. The UK-fitted
history is among the closest (0.49), behind only the 40k variant that over-shoots the IBD.
Doubletons are right for the 2T12 backbone (0.089 against 0.077-0.081); 4A21 has 0.124.

**Scale.** The fitted `n1` barely depends on the cohort size: fitting the expected 2-4 cM count
with the run-in at 15 million instead of 600,000 moves `n1` by under 10%. What does depend on it
is the run-in: popstatgensim's own sharing at 4-10 cM is right at a cohort of 20,000 (Ne
600,000), about four times too high at 5,000 (Ne 150,000) and about ten times too low at
500,000 (Ne 15 million; expected true 6-10 cM 0.0003 against 0.0031). Real UK Biobank sharing at
6-10 cM implies an effective size of about 500,000 over the last 10-20 generations, far below a
census of 18 million. That is a property of the short time scale (stage 2), not of the history.

## 6. Recommended default history

**UK-fitted**: Tennessen et al.'s European line with a fitted recent epoch, as a one-deme demes
graph in hand-off time (`histories.uk_graph(n1=115_000, bridge=10)`):

| above the hand-off (generations) | size |
|---|---|
| 0-10 | the hand-off size (`handoff_size` = 0.82 x founders, D-0142) |
| 10 | 115,000, declining backward exponentially to |
| 154.6 | 9,279 (Tennessen's European size at 204.6 generations before today), declining to 1,032 at 870 |
| 870-1,990 | 1,861 (the out-of-Africa bottleneck) |
| 1,990-5,870 | 14,474 |
| above 5,870 | 7,310 |

Mutation rate 2.36e-8 (Tennessen's), map HapMap II GRCh37. The African deme and the
migration of 2T12 are dropped: the one-deme graph has the same pair-coalescence rates within
1% up to 150 generations, 3% at 500 and 9% at 1,000. Checked to build through
`founders.Coalescent(samples={"UK": n}, demography=uk_graph(...), handoff_size=0.82 n)`.

Notes for the user's decision:
- The fitted population just above the hand-off (115,000) is five times smaller than
  popstatgensim's Ne at a cohort of 20,000 and 130 times smaller at 500,000. D-0142's continuity
  is kept only as a 10-generation bridge. The data want the jump; the alternative, a run-in
  whose size follows the real growth, is a stage-2 question.
- The times are tied to a 50-generation run-in. If stage 2 changes the run-in length, the
  graph's times should shift with it (the history is fixed in time before today). A
  `time_offset` (or the run-in length) in `Coalescent` would make that automatic; that touches
  `founders/coalescent.py`, which the efficiency pass is editing, so it is left as a follow-up.
- The fit uses one real target band per chromosome (chr12 at 2 cM); a genome-wide 2 cM call set
  would firm it up (structure notes, "Open").

## 7. DTWF window and cost at the hand-off

Founders sampled at the hand-off as stage 1a draws them (`simulate.py --at-handoff`): chr22,
all 183,824 founders of a 5,000 cohort, hand-off size 150,736 (Ne), UK-fitted history (`n1`
90,000 in the scan), one core.

Spectrum (scan, `n1` 90,000; one job per window, nodes differ):

| recent model | singletons / doubletons, all 183,824 founders | singletons, first 499 | sites | simulate |
|---|---|---|---|---|
| Hudson only | 0.241 / 0.114 | 0.394 | 1,873,015 | 96 min |
| DTWF 10 generations | 0.275 / 0.104 | 0.385 | 1.94 M | 63 min |
| DTWF 25 | 0.275 / 0.104 | 0.392 | 1.93 M | 28 min |
| DTWF 50 | 0.275 / 0.104 | 0.385 | 1.94 M | 61 min |
| DTWF 100 | 0.275 / 0.104 | 0.392 | 1.94 M | 61 min |
| DTWF 200 | 0.275 / 0.104 | 0.392 | 1.94 M | 20 min |

Cost on one node, one after another (the recommended `n1` 115,000; `dtwf_timing.sbatch`):

| DTWF window (above the hand-off) | 25 | 100 | 155 | 200 |
|---|---|---|---|---|
| ancestry simulation, chr22 | 1,439 s | 2,152 s | 1,407 s | 1,147 s |

Every window from 10 generations on gives the same spectrum, including the founders' own
singletons; Hudson's coalescent alone gives 12% fewer singletons among the founders (the
large-sample bias stage 1a saw) and is the slowest. The cost is not monotone in the window: what
is slow is Hudson's coalescent with many lineages left inside the steep recent epoch (here 10 to
155 generations above the hand-off, where the size changes by a factor of 12). A window that
ends past that epoch is the cheapest. Peak memory 2.1-2.3 GB in every case.

## 8. Recommendations (for the user, through the coordinator)

1. **Default history: UK-fitted** (section 6): Tennessen's European backbone, hand-off size for
   10 generations, then 115,000 declining to 9,279 at 204.6 generations before today.
   4A21 is not adopted (too little LD at 0.1-0.75 cM, a third of the 2-4 cM sharing, an excess of
   doubletons).
2. **`handoff_ratio = 0.82`**: popstatgensim's measured Ne / N.
3. **DTWF window: 200 generations** above the hand-off, i.e. past the end of the fitted recent
   epoch (155 generations above it). Same spectrum as any window from 10 on, the cheapest
   measured (1,147 s for chr22 at 183,824 founders against 1,439 s for 25 and 2,152 s for
   100), and Hudson's large-sample bias is avoided. Rule if the history changes: the window
   should end after the last steep size change.
4. **Follow-ups, not decided here**: the spectrum excess (too many singletons today) and the
   scale dependence of 4-10 cM sharing both come from the run-in's size, a stage-2 question; a
   run-in time offset in `Coalescent` so the history stays fixed in time before today; a
   genome-wide 2 cM real call set to firm up the 2-4 cM target.
