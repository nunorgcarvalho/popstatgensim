# Coalescent founders: measured cost (stage 1a)

Measured, not fitted: these runs use the stdpopsim `AncientEurope_4A21` model as is, sample
the `Bronze` deme, and hand off at the founder count (`handoff_size = n`). Nothing here is
tuned to UK Biobank. Scripts: `coalescent_cost.py` (one chromosome) and
`coalescent_population.py` (a whole population: build, run, save, reload). Every number is an
aggregate. Raw JSON lives in `/n/scratch/users/n/nur479/deep_time_stage1a/` (prunable).

Setup: one core per job (`OMP_NUM_THREADS=1`), msprime 1.4.5, stdpopsim 0.3.0, the
`HapMapII_GRCh37` map, binary mutations at the model's rate, and the default recent epoch
(DTWF for 100 generations, then Hudson). "Peak" is the peak resident memory of the whole job
(`/usr/bin/time -v`), including the decode passes.

## Per chromosome

`n` is the number of founders (2n haplotypes). "Array" is site rule `array/1`; "sequence" keeps
every polymorphic site. Decode = decoding every selected site for all 2n haplotypes through
`TreeSequenceHaplotypes` into packed blocks.

| chr | n | simulate (s) | sites | ts (MB) | tszip (MB) | peak (GB) | array sites | array decode (s) | sequence decode (s) |
|---|---|---|---|---|---|---|---|---|---|
| 22 | 1,000 | 24 | 167k | 58 | 14 | 0.78 | 8,066 (shortfall 679) | 0.3 | 1.7 |
| 22 | 10,000 | 68 | 383k | 137 | 36 | 1.6 | 8,745 | 1.9 | 28 |
| 21 | 10,000 | 39 | 403k | 122 | 31 | 1.7 | 9,256 | 1.7 | 27 |
| 12 | 10,000 | 216 | 1.46M | 356 | 93 | 2.3 | 33,219 | 5.4 | 96 |
| 1 | 10,000 | 505 | 2.72M | 601 | 158 | 3.3 | 61,940 | 10 | 185 |
| 22 | 100,000 | 1,026 | 805k | 293 | 74 | 2.1 | 8,745 | 22 | 571 |
| 22 | 300,000 | 2,944 | 1.35M | 491 | 120 | 2.5 | 8,745 | 150 | 4,308 |

tszip compression takes 8 to 49 s per chromosome and loading a `.tsz` 1.2 to 3.6 s.

Site spectrum (aggregates):
- Array rule at n >= 10,000 fills every ukb_array MAF bin: the share with MAF < 1% is 0.158 and
  with MAF < 5% is 0.508, on every chromosome. At n = 1,000 the rarest bin cannot be filled
  (shortfall 679 of 8,745 on chr22, reported and not reallocated), as expected.
- Sequence sites: the share with MAF < 1% is 0.88, 0.94 and 0.96 at n = 10,000, 100,000 and
  300,000; the singleton share is 0.11, 0.22 and 0.34.

## Where the time goes

Simulation time grows with founders as about n^0.45 from 1,000 to 10,000, n^1.18 from
10,000 to 100,000 and n^0.96 from 100,000 to 300,000. Varying the recent epoch on chr22 at 100,000 founders (one seed each, so
the timings are indicative):

| recent epoch | simulate (s) | sites | sequence MAF < 1% | singleton share |
|---|---|---|---|---|
| Hudson only (no DTWF) | 1,342 | 791k | 0.942 | 0.189 |
| DTWF 20 generations | 493 | 804k | 0.941 | 0.215 |
| DTWF 100 generations (default) | 1,026 | 805k | 0.942 | 0.215 |

The cost comes from both ends. With Hudson alone, the many lineages in the recent past are
slow to coalesce. With DTWF, each generation costs time linear in the population size. A short
DTWF window is cheapest here. DTWF 20 and DTWF 100 give the same singleton share, while Hudson
alone gives fewer singletons: that is the known large-sample bias of the standard coalescent,
which is why DTWF is there. The window is a stage 1b choice, so the default stays at 100.

Across chromosomes at n = 10,000, simulation time grows faster than length (chr1 takes 7.4
times chr22 for 4.9 times the base pairs); storage grows about linearly in length.

Decode time for array sites was about 1.1e-8 to 1.25e-8 s per site per haplotype up to 200,000
haplotypes, but 2.9e-8 at 600,000 haplotypes. Dense sequence sites cost less per site. The
decode columns of the table above are these stage 1a figures.

**After the efficiency pass** (tile packing compiled, integration 0a97a71; same tiles bit for
bit). Measured on the cached chr22 genealogies, one core, Xeon E5-2683 v4:

| founders | full array pass, end to end (s) | per site per haplotype | tskit's share of the decode |
|---|---|---|---|
| 100,000 | 26.6 (decode alone 23.7) | 1.5e-8 | 92% |
| 300,000 | 74.8 | 1.4e-8 | 95% |

"End to end" is `block` over every array site for every haplotype (decode, then unpack), after
building the founders from the cache (22 s at 100,000 founders and 103 s at 300,000, mostly
loading the tree sequence). The tile packing itself went from 8.2e-9 to 4.5e-9 s per site per
haplotype at array spacing (6.9e-9 to 2.8e-9 at sequence density), measured at 300,000 founders.
What remains is tskit's `Variant.decode`. Array sites are common variants, whose mutations sit
above large subtrees, so they cost tskit more per site than the mostly rare sequence sites (about
2e-9 s per site per haplotype for those). Seeking between sparse sites is cheap: one `Variant`
per chromosome already advances in site order.

**Efficiency pass, round 2** (bit-identical; same-node A/B on one E5-2683 v4 core, ukb_like@5
with `founders: coalescent` on chr21 and chr22, array rule, 18,001 sites, both genealogies
cached; genotype digests identical in every run):

| run | 10,000 founders: build / first pass / total (s) | 100,000 founders: build / first pass / total (s) |
|---|---|---|
| integration d81021b | 11.9 / 5.9 / 21.9 | 44.8 / 37.9 / 88.6 |
| site counts vectorized, one variant lookup per run | 9.9 / 4.4 / 19.0 | 23.1 / 36.1 / 64.6 |
| plus tile store, first job (8 worker processes) | 17.7 / 0.5 / 21.5 | 43.3 / 2.2 / 51.5 |
| plus tile store, a later job (file reused) | 10.0 / 0.2 / 15.8 | 22.9 / 0.4 / 28.1 |

The site counts (`site_counts`) went through tskit's `sample_count_stat`, whose weight matrix
is built with a Python membership test per sample, quadratic in the samples: on chr22, 13.2 s
at 100,000 founders and 87.6 s at 300,000; now 2.2 s and 4.5 s. Over 22 chromosomes that is
about 4 minutes of every build at 100,000 founders and about 30 minutes at 300,000.

The tile store (`founder_tiles`, opt-in) writes the decoded tiles to a file once per
realization and site selection; a second pass in the same run was already free here, because
the 18 tiles (429 MB) fit the 1 GiB tile cache, but the whole array does not (about 18 GB at
100,000 founders). Each worker process starts in about 5 to 8 s (imports, loading its
chromosomes), so on two chromosomes 8 workers decode 1.8 times as fast as one core; over the
whole genome, with about 4 s of loading per chromosome at 100,000 founders, 8 workers should
bring a 36-minute decode pass to about 5 to 6 minutes (projected, not measured), and every
later pass or job reads the file instead.

Batch 2: the first chromosome's tree sequence was loaded twice when the founders were built
(once for the samples and demes, again for the counts); it is now loaded once. Building the
founders of chr21 and chr22 from the cache at 100,000 founders: 9.9 -> 7.7 s (Xeon 8468, same
node). What remains there is tskit: `general_stat` for the site counts (4.5 s) and tszip's
decompression and `load_tables` (about 2.6 s per chromosome).

## Scaling to 300,000 founders

Per chromosome, chr22 measured at 300,000 founders (table above): simulate 2,944 s, tree
sequence 491 MB, tszip 120 MB, peak 2.5 GB. The factors from 10,000 to 300,000 founders on
chr22 are: simulate 43.5, tree sequence 3.6, tszip 3.4, sites 3.5.

Whole genome (sum over chr1 to chr22 by a log-log fit in base pairs to chr1, 12, 21 and 22 at
10,000 founders, then scaled by the measured chr22 factor; this assumes every chromosome
scales in n like chr22):

| quantity | 10,000 founders | 300,000 founders (extrapolated) |
|---|---|---|
| simulate (one core per chromosome, summed) | about 4,800 s (1.3 core-hours) | about 58 core-hours |
| longest chromosome (chr1) | 505 s (measured) | about 6.1 h |
| tree sequences (raw) | about 7.3 GB | about 26 GB |
| tszip cache | about 1.9 GB | about 6.4 GB |
| peak memory per chromosome job | 1.6 to 3.3 GB (measured) | about 3 to 5 GB |
| array sites | about 716,000 | about 716,000 |
| array genotypes, packed (2n haplotypes) | about 1.8 GB | about 54 GB |
| one decode pass over all array sites | about 3 min | about 1.7 h (measured chr22 pass, scaled by sites) |

Reading:
- Each chromosome simulates once per realization and then comes from the cache. The cost is a
  one-off per realization, run as one Slurm job per chromosome.
- At 300,000 founders with the default recent epoch, chr1 is expected to take about 6 h, within
  the 9 h job limit but not by much. A 20-generation DTWF window was about 2 times faster on
  chr22 at 100,000 founders, with the same site spectrum (see "Where the time goes"). Choosing
  the window is a stage 1b question.
- The packed array genotypes at 300,000 founders (about 54 GB) do not fit the default 1 GiB
  founder cache. Lazy founders decode tiles on demand, and a full pass costs about 1.7 h of
  decode: 74.8 s for chr22's 8,745 array sites, scaled to about 716,000 sites. That was about
  3.4 h before the efficiency pass. Workloads that read every founder site several times, or
  several jobs on one realization, should use the tile store (`founder_tiles`: one decode, in
  parallel worker processes, into about 54 GB of disk) or raise `founder_cache_bytes`.

## Whole population at 10,000 founders

`coalescent_population.py`: chr21 and chr22, rule `array`, keyed crossovers, 3 generations.

| step | value |
|---|---|
| build (both chromosomes simulated, cache cold) | 123 s |
| array sites | 18,001 (no shortfall) |
| run, 3 generations | 0.19 s |
| save / size | 0.9 s / 71 MB (tree sequences included) |
| load | 7.4 s |
| reload: genotypes, values, continued run | identical |
| peak memory | 2.2 GB |
