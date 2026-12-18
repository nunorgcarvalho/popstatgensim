# Analytic founder IBD, region ancestry down the pedigree, and IBD by birth cell

**Status:** built (task-20261218-062455, 2026-12-18), Part C of the structured-founders
implementation (D-0198 to D-0207; thesisMgr `notes/uk_structured_founders_design.md`, sections 3-5
and 10). After the user's 2026-12-18 scale-back (a few regions, K about 4-8, with calibrated
shortcut founders on top of `@7`), the analytic founder IBD is the **calibration target** for
shortcut founders, the region shares give expected place statistics, and the cell statistics are a
check, not a fitting target. Nothing here is wired into a profile.

Code: `src/popstatgensim/analysis/` (`founder_ibd.py`, `region_ancestry.py`, `cell_ibd.py`);
tests: `tests/analysis/`.

## Glossary

| term | meaning |
|---|---|
| region | one deme of the founders' coalescent history (msprime), a group of map cells |
| region map | int array, one entry per map cell, the cell's region 0..K-1 (Part B produces it) |
| founder region label | the region of each founder (generation 0), one int per founder (Part A records it) |
| region share a_i(r) | expected fraction of person i's genome from founders of region r |
| b_rs(u, v) | expected IBD segments with length in [u, v) between one haplotype from region r and one from region s |
| coverage c_rs(u, v) | expected fraction of the genome covered by such segments |
| f_rs(t) | density of the coalescence time of two haplotypes sampled in r and s |
| run-in, R | popstatgensim's own generations after the founders; R of them |
| place | any grouping of people (region, assessment center, 20 km birth cell) |
| same-cell ratio, distance profile, self ratio | the 20 km real-target statistics (D-0206), defined in section 4 |

## Parameters

| parameter | where | meaning | default |
|---|---|---|---|
| `history` | `founder_ibd`, `coalescence_densities`, `deme_fst` | msprime `Demography`, demes graph or demes YAML path | required |
| `populations` | same | the demes haplotypes are sampled from, in order | every deme sampled at time 0 |
| `bands_cm` | `founder_ibd`, `band_ibd` | list of (lo, hi) cM, hi may be inf | 2-4, 4-6, 6-10, 10+ |
| `t_offset` | same | R: generations added to every coalescence time | 0 (the founders themselves) |
| `genome_cm` | same | chromosome length(s) in cM for finite-chromosome counts | None (per Morgan) |
| `t_max` | `coalescence_densities` | last generation integrated | 30 / (2 x shortest band start in Morgans) |
| `dt`, `dt_far`, `nodes` | same | step width to 200 generations, largest step beyond, Gauss-Legendre nodes per step | 1, 10, 4 |
| `founder_regions` | `region_shares` | labels (n_founders,) or proportions (n_founders, K) | required |
| `keep` | `region_shares` | rows whose shares are returned | all |
| `min_n` | `cell_statistics` | people a cell needs for a self ratio | 100 (as the real targets) |

## 1. Analytic founder IBD (`analysis.founder_ibd`)

For two haplotypes sampled in regions r and s at time 0 of the history, a segment whose
haplotypes coalesce t generations ago is ended by crossovers on either lineage, about 2t per
Morgan, so its length is about exponential with rate lambda = 2t (Palamara et al. 2012). Per
Morgan, the expected number of segments with length in [u, v) and their coverage are

    b_rs(u, v) = int f_rs(t) lambda (exp(-lambda u) - exp(-lambda v)) dt
    c_rs(u, v) = int f_rs(t) ((1 + lambda u) exp(-lambda u) - (1 + lambda v) exp(-lambda v)) dt,
    lambda = 2 (t + R).

`t_offset = R` gives the IBD between present-day descendants of the founders: their segments are
also cut by the run-in's meioses (taken as exactly R per lineage). On a chromosome of G Morgans
the count of segments at least x long is (1 + lambda (G - x)) exp(-lambda x) for x <= G, which
adds the two end segments; `genome_cm` uses it and sums over chromosomes.

f_rs comes from msprime's demography debugger: `coalescence_rate_trajectory` gives the rate r(t) of
the not-yet-coalesced pair and its survival p(t); f = r p, exact between steps for a piecewise
constant history, integrated inside each step with the step's exponential density. A pair of
diploid people has four haplotype pairs: `FounderIBD.per_person_pair = 4 b`. Expected IBD of
two people with region shares: `sum_rs a_i(r) a_j(s) 4 b_rs` (`FounderIBD.expected`,
`expected_pair_ibd`).

`deme_fst(history)` gives the mean pairwise coalescence times T_rs (msprime
`mean_coalescence_time`) and Hudson's F_ST_rs = 1 - (T_rr + T_ss) / (2 T_rs).

```python
from popstatgensim.analysis import founder_ibd as F
fi = F.founder_ibd(demography, bands_cm=[(2, 4), (4, 6), (6, 10), (10, float("inf"))],
                   t_offset=30, genome_cm=chrom_lengths_cm)
fi.segments            # (K, K, bands) per haplotype pair, summed over the genome
fi.per_person_pair     # x 4
fi.coverage            # (K, K, bands), fraction of the genome
fi.to_dict()           # every component, for saving
F.deme_fst(demography)["fst"]
```

Cost: one debugger call per region pair; about 0.4 s per pair at the default grid on a shared
node (K = 8, 36 pairs: about 30 s).

**What is approximate, and the check against tskit.** The exponential length given t ignores
recombinations whose detached lineage coalesces back into its own ancestor (full coalescent with
recombination; under SMC' too), which lengthens true segments. `tests/analysis/test_founder_ibd.py`
checks the formula against msprime (Hudson) segments on a two-deme island model (two diploid
demes of 2,000, migration 0.005, 3 Morgans, 30 haplotypes per deme, two replicates), counting
tskit's IBD segments after merging contiguous pieces of one pair with one MRCA node: tskit
reports one segment per edge, so without merging one ancestral segment comes in several pieces
and segments look about half as long as they are (measured: mean length x 2t is 0.5-0.7 unmerged,
1.2 merged under SMC and 1.5 under Hudson on a small one-deme history). Simulations are stopped at
500 generations (`end_time`), since segments of 2 cM or more are much younger.

Measured (six replicates; observed over expected segments, bands 2-4 / 4-6 / 6-10 / 10+ cM):

| model | within demes | between demes | segments (within; between) |
|---|---|---|---|
| Hudson | 0.95 / 0.95 / 1.05 / 0.91 | 1.04 / 1.04 / 1.14 / 1.16 | 2395, 505, 309, 164; 1202, 156, 63, 19 |
| SMC' | 1.03 / 1.04 / 1.04 / 0.84 | 1.07 / 0.90 / 1.05 / 0.91 | 2585, 550, 306, 150; 1240, 134, 58, 15 |

The departures are within the noise of these counts (a few hundred segments, correlated through
one genealogy per replicate). The test (two replicates, about 10 s) requires every ratio in
0.75-1.5 and the within/between contrast within 30%.

## 2. Region shares down the pedigree (`analysis.region_ancestry`)

A founder's share is its label (one-hot) or given proportions; a child's is the mean of its
parents'. This is exact (dyadic fractions; exact in float64 for fewer than 52 generations) and
reads only the pedigree, so it works on a pedigree-only run (`skip="pedigree_only"`).
`region_shares(mother, father, starts, founder_regions, K, keep=...)` frees generations no later
generation needs, so memory stays near a few generations plus the rows kept.
`region_shares_of(pop, ...)` reads a `Population`. `founder_labels_from_cells(founder_cell,
region_map)` gives the labels that Part A's placement implies (a founder's region is its cell's).

Place statistics never loop over pairs of people. With S_p = sum of a_i and Q_p = sum of
a_i a_i^T over the people of place p (`place_sums`):

- between places p != q: sum over pairs a_i^T B a_j = S_p^T B S_q;
- within place p: (S_p^T B S_p - trace(B Q_p)) / 2;
- left-out pairs (close relatives) are subtracted one by one.

`expected_place_pairs(sums, b)` returns these sums per band for every place pair, with B =
`FounderIBD.per_person_pair`; `place_pair_counts` the matching person-pair counts;
`within_between_ratio(E, N)` the within-place over between-place rate. `expected_place_fst(sums,
T, t_offset=R)` gives the founder-side F_ST between places from the mean coalescence times
(pairwise diversity proportional to sum a_i(r) a_j(s) (T_rs + R)). It leaves out coalescence inside
the run-in, so it is the structure the founders carry, not the full F_ST; the run-in's own drift
adds to it (`notes/structure_by_depth.md`).

## 3. Interfaces with Parts A and B

- **Region map** (Part B): `population.regions.RegionMap` (its `region` is cell -> region
  0..K-1); `founder_labels_from_cells` takes the map or its `region` array.
  Here cells are the grid's populated cells in row-major order (iy * nx + ix ascending), which is
  the order of `cell_ibd.cell_grid(...)` and of `Structure.map(..., drop_empty=True)` on the full
  grid. Part B's `population.regions.RegionMap` uses that order (confirmed 2026-12-18;
  `tests/analysis/test_cell_ibd.py` asserts `cell_grid` equals the map structure's demes).
- **Founder region labels** (Part A): an int per founder (generation 0, index order), or a
  (n_founders, K) proportion matrix; `founder_labels_from_cells` covers the case where only the
  founders' cells are known. Part A's founders come in region order with deme = region
  (`region_deme_map`, K x n_cells), so generation 0's `individuals.deme` are the labels.
- **History**: any msprime `Demography` (or demes graph) whose sampled demes, in order, are the K
  regions. Part A's `RegionalHistory.demography(R)` samples the K regions in order and plugs in
  directly.

## 3a. The fast-path script

`validation/deep_time/structured/fast_point.py` runs one point of the dispersal refit's fast path
and adds the region shares, the cell statistics of the exact run-in segments, the analytic
background (`--demes`, offset R) and their sum, and founder-side F_ST and background ratios by
each person's main region. Founder labels are the founders' demes when there are K of them
(Part A), else the founders' home cells at the first mating through the region map (today's
placeless founders), with Part B's partition `--regions K` (`population.regions.gb_regions`,
`--isolates` to add its two isolates) or a saved `--region-map` (a `RegionMap` JSON or a `.npy`
of labels). The smoke run below predates the merge and used a stub of northing bands in place of
Part B's partition (removed). Smoke run (R = 10, cohort 2,000, curve x 0.02, 4 northing bands, a 4-deme island history of 2,000 per deme with
migration 0.002; 57 s, 0.63 GB): founders 3,579-3,799 per region; a cohort member's main region
holds 0.47-0.61 of their ancestry after 10 generations; same-cell ratio of the background alone
1.22 / 1.30 / 1.34 / 1.38 at 2-4 / 4-6 / 6-10 / 10+ cM, and of background plus run-in 1.26 /
1.47 / 1.82 / 3.71. These are plumbing checks, not results.

## 4. IBD by birth cell (`analysis.cell_ibd`)

The simulated side of the 20 km real targets (D-0206; `validation/deep_time/structured_founders/
real/summarize_cells.py` on branch `wt/worker-popstatgensim-20261218-025430`, commit ca68b6a).
`cell_grid("gb_1975_20km")` lists the 789 populated cells; `cells_of(x, y, grid)` maps birth
coordinates to cells; `cell_pair_counts(...)` builds (bands, C, C) segment counts and (C, C) person
pairs, close pairs left out as in `fit_point.py`; `cell_statistics(seg, pairs, grid, names)`
gives, per band:

- `same_over_between`: within-cell rate over between-cell rate;
- `distance`: rate between cells a given distance apart (centers; 10 km bin k is
  (10(k-1), 10k] km) over the pooled between-cell rate, in the real bins (same, 0-20, ...,
  140-150, 150-300, 300-450, 450-600, >600 km, and 1-50, 50-100, 100-150 km);
- `cell_self`: per cell with at least `min_n` people, within-cell rate over its rate to all
  other cells, with the median and 10th-90th percentiles.

Segment sums may be counts or expectations, so the founder background from section 2, with cells
as places, goes through the same function, alone or added to exact run-in counts.

## 5. Checks

`tests/analysis/`:
- single deme: b equals the closed form 2a [1/(a + 2u)^2 - 1/(a + 2v)^2], a = 1/(2N), with and
  without `t_offset` (to 1e-6), and the coverage against direct integration;
- island model: T_rr = d 2N and T_rs - T_rr = 1/(2m) (m per destination deme) to 1%, F_ST from
  them; symmetry; the finite-chromosome form;
- msprime against tskit segments (marked `slow`): see the test's docstring;
- region shares against the direct recursion on random pedigrees (labels and proportions,
  parents from two generations back); place sums against all-pairs sums, with left-out pairs;
- cell statistics against brute force over people on a toy grid; the real grid's cells round-trip.

## References

- Palamara PF, Lencz T, Darvasi A, Pe'er I (2012). Length distributions of identity by descent
  reveal fine-scale demographic history. *AJHG* 91:809-822. doi:10.1016/j.ajhg.2012.08.030
  (paywalled: on the user's list in thesisMgr task-20261217-231030).
