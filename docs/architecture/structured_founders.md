# Structured founders: regions, the founder layer and a minimal regional history

Code: `src/popstatgensim/founders/regional.py`, `src/popstatgensim/founders/source.py`, and two
small changes to `founders/coalescent.py`. Tests: `tests/founders/test_regional.py`.
Decisions: D-0198 (no panmictic run-in with structured founders), D-0199 and D-0201 (regional
founders, option A), D-0204 (p0), D-0101 (p0 of copying founders). Design: thesisMgr
`notes/uk_structured_founders_design.md` (sections 3, 4 and 10). On 2026-12-18 the user scaled the
plan back to a "good-enough" structure: a few regions (K about 4-8) with calibrated **shortcut
founders**, on top of the `@7` run-in unchanged. This module is built for that.

## Glossary

- **Hand-off**: the generation where the long time scale (coalescent, or shortcut founders) stops
  and popstatgensim's forward generations (the **run-in**) start; `R` generations before today.
- **Cell**: one deme of the forward model's map (for `ukb_like`, the 789 cells of 20 km).
- **Region**: a group of cells; one deme of the regional history. K regions.
- **Region map**: `population.regions.RegionMap`, the region partition's class (re-exported as
  `founders.RegionMap`; one class since the merge of 2026-12-18): each cell's region id `0..K-1`
  (`region`), the regions' names, isolate flags, adjacency and populations
  (`docs/architecture/regions.md`).
- **Region weights / shares**: the region population vector `W_r` (the sum of its cells' sizes)
  and `s_r = W_r / sum W`.
- **Founder source**: an object that says which region each founder comes from and draws their
  genomes (`FounderSource`); msprime founders and shortcut founders are two kinds.
- **Shortcut founders**: founders built cheaply as mosaics or copies of shared ancestral labels,
  calibrated to analytic IBD targets: generator D, nested label panels
  (`docs/architecture/shortcut_founders.md`).
- **f_rs(t)**: the density of the coalescence time of two lineages sampled at the hand-off in
  regions r and s, t generations above it. The analytic target for shortcut founders.
- **IICR**: inverse instantaneous coalescence rate, `1 / (2 x rate)`, of two random lineages.
- **p0**: the reference allele frequency used to center and scale genotypes.

## Parameters

| name | where | meaning | default |
|---|---|---|---|
| `region`, `names`, `isolate` | `RegionMap` | each cell's region; region names; isolate flags | `from_labels`: isolates all False |
| `cell_sizes` | functions | each cell's population (the density map) | none |
| `weights` | `RegionalHistory`, `ShortcutFounders` | region populations `W_r` | none |
| `curve` | `RegionalHistory` | named size curve (`handoff="curve"`) split among regions | `uk_fitted@2` |
| `migration` | `RegionalHistory` | `m`: backward probability per generation a lineage leaves its region | 0.001 |
| `layout` | `RegionalHistory` | `islands` (destination by size) or `stepping_stone` (equally among neighbors) | `islands` |
| `adjacency` | `RegionalHistory` | symmetric 0/1 K x K neighbors (stepping-stone only) | none |
| `t_merge` | `RegionalHistory` | generations above the hand-off at which all regions merge into the curve's deme | 100 |
| `n_founders` | sources | founders in all, split by `founder_counts` | none |
| `runin` | `MsprimeFounders` | `R`, generations from the hand-off to today | none |
| `coalescent` | `MsprimeFounders` | further `founders.Coalescent` fields (chromosomes, map, DTWF window, library) | `{}` |
| `history`, `runin`, `base` | `ShortcutFounders` | the history the labels are calibrated to, the run-in, the sites' frequency model | none, 0, `Independent` |
| `params` | `ShortcutFounders` | further `founders.shortcut.Shortcut` fields (`edges`) | `{}` |

## The model

**Regional history.** Region r's effective size at time t (before today) below the merge is
`s_r Ne(t)`, with `Ne` the curve. Backward migration is `M[r, s]`: `m w_s / sum_{q != r} w_q`
(islands) or `m / deg(r)` for each neighbor (stepping-stone), from the hand-off to the merge. At
`R + t_merge` every region merges (backward) into the curve's own deme, which continues with the
curve's sizes. At the hand-off, two random lineages coalesce at the curve's rate exactly:
`sum_r s_r^2 / (2 s_r Ne) = 1 / (2 Ne)`. Between the hand-off and the merge, structure moves the
pooled IICR off the curve (Mazet et al. 2016); `RegionalHistory.pooled_coalescence` reports it
next to the curve, and above the merge the two agree. Nothing is fitted here: `m` and `t_merge`
(or the shortcut's own parameters) are calibrated later against IBD targets.

**Analytic targets.** `RegionalHistory.pair_coalescence(runin, steps)` returns the hazard, the
survival and the density `f_rs(t)` for every pair of regions, from msprime's demography debugger
(`coalescence_rate_trajectory`). `summary(runin)` records every derived component (shares, deme
names, migration matrix, merge time, region sizes at the hand-off) for a build record.

**Founder counts and placement.** `founder_counts(n, W)` gives region r `n W_r / sum W` founders,
rounded by largest remainder (every region needs at least one). Founders are listed region by
region. `region_deme_map(region_map, cell_sizes)` is the (K, n_cells) matrix whose row r holds the
sizes of r's cells, normalized: a `Population` given it as `deme_map` places each founder on a cell
of its region with probability proportional to the cell's size. `place_founders` draws the same
placement explicitly (`multinomial`) or without sampling noise (`proportional`). Within a region,
placement is uniform by size, so there is no structure inside a region at the hand-off; the run-in
builds it.

**p0.** For msprime founders, p0 is the realized frequency pooled over every founder of every
region (D-0204); founder counts follow region populations, so the pool is population-weighted.
Regional frequencies (`FounderDraw.regional_freq`) are diagnostics only. For copying-type
shortcut founders, p0 is the model frequency of the labels' alleles (D-0213, D-0101's rule).

**No panmictic run-in.** `check_panmictic_runin(founders, P)` raises when `P > 0` and the founders
are structured (a source or history with K > 1, or a `Coalescent` sampling several demes): one
generation of random mating across the map erases the link between ancestry and place (D-0198).
The UK-like profile calls it when `structured_founders` is set (`docs/architecture/ukb_like_cohort.md`,
"Structured founders").

## The interface others use

```python
from popstatgensim.founders import (RegionMap, RegionalHistory, MsprimeFounders,
                                    ShortcutFounders, FounderSource, FounderDraw,
                                    region_weights, founder_counts, region_deme_map,
                                    place_founders, check_panmictic_runin)

rm = regions_for_structure(S, k)          # population.regions; or RegionMap.from_labels(...)
hist = RegionalHistory.from_region_map(rm, cell_sizes, migration=1e-3, t_merge=100.0)
src = MsprimeFounders(history=hist, n_founders=n, runin=R, coalescent={...})

src.layout()            # FounderDraw: regions only, no genomes, no msprime run
src.draw(sites, rng)    # FounderDraw: founders, map, p0 (pooled realized), provenance
src.spec                # the founders.Coalescent, for a population spec's founders slot
src.deme_map(rm, cell_sizes)   # (K, n_cells) deme_map for Population(...)
check_panmictic_runin(src, panmictic_runin)
hist.pair_coalescence(R, steps)    # f_rs(t): rate, survival, density (K, K, T)
hist.pooled_coalescence(R, steps)  # pooled rate and IICR against the curve
```

`FounderDraw` fields: `region` (n,), `region_names`, `founders` (`Founders` or None), `map`,
`p0`, `provenance`, `extras` (for shortcut founders: the copied ancestral label as the IBD label).
The founders' `deme` is their region, in region order, so `deme_map` rows line up with it.

A shortcut implementation subclasses `FounderSource` (or fills `ShortcutFounders`): it gives
`region_weights()`, `region_names()`, `n_total` and `draw(map, rng)` returning a `FounderDraw` in
region order; `layout`, `counts`, `deme_map` and the refusal come for free.
`ShortcutFounders` is generator D (`docs/architecture/shortcut_founders.md`).

## Changes to `founders.Coalescent`

- `handoff_curve: bool = False`: with a demes graph, keep the graph's sizes at the hand-off (one
  curve for both time scales, D-0169) instead of holding the sampled demes at their founder count.
  `RegionalHistory.coalescent` sets it. Left at False it is dropped from the spec's dict and the
  recipe, so every existing recipe digest is unchanged.
- `layout` now works with several sampled demes: msprime lists sampled individuals deme by deme in
  the order of `samples`, so the founders' demes are known without running msprime (a test checks
  this against `make`). A pedigree-only population (`skip="pedigree_only"`) with regional msprime
  founders therefore no longer simulates the genomes just to drop them. Single-deme behavior is
  unchanged.

## Left out, and where it would plug in

Dropped with the 2026-12-18 scale-back; each is one more block in `RegionalHistory.graph`:

- **Matched window** (D-0201): for H generations above the hand-off, the K x K backward migration
  matrix `m_rs` of the run-in kernel aggregated to regions, instead of the single rate: migrations
  from `R` to `R + H` built from that matrix (demes `source = s`, `dest = r`, `rate = m_rs`), and
  the single-rate migrations moved above `R + H`.
- **Deep epoch with periphery terms** (D-0201): above `R + H`, isolate regions' sizes times a
  multiplier `c` (shares renormalized so the total stays on the curve) and their migration rates
  times a penalty.
- **Continental pulse** (D-0202): a continental deme split from the curve's deme (source size and
  split time set by a target F_ST), and one demes pulse per region with a proportion that falls
  from east to west.

## References

- Mazet et al. (2016), Heredity. On the importance of being structured: instantaneous
  coalescence rates and human evolution. In thesisMgr `corpus/literature/`.
