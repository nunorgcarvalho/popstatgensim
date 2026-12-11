# Coalescent founders: stage 1a of the long time scale

**Status:** built (task-20261211-054723, 2026-12-11); stage 1b's rulings wired in (stage 1c,
D-0152, section 7): a provisional fitted history, `uk_fitted@1`, is the default for ukb_like. The
design is
[deep_time_design.md](deep_time_design.md) (sections 5 and 8, stage 1) and its review
(thesisMgr `notes/deep_time_design_review.md`, sections 3, 4, 6, 8 and 9); rulings D-0141 to
D-0151. Choosing the history by fit (D-0143) is stage 1b.

Words: the **long time scale** is the coalescent history that produces the founders; the
**short time scale** is popstatgensim's own generations (D-0141). The **hand-off** is the
generation where the first ends and the second starts; the founders are the people there
(D-0148).

## 1. What a user writes

```python
import popstatgensim as psg
from popstatgensim.founders import Coalescent
from popstatgensim.study.genome import Sites

spec = Coalescent(
    samples={"Bronze": 10_000},          # founders per sampled deme of the history
    model="AncientEurope_4A21",          # stdpopsim model; or demography={demes graph}; or neither
    handoff_size=None,                   # size just above the hand-off (D-0142); None: the founders' number
    chromosomes=("21", "22"),
    genetic_map="HapMapII_GRCh37",       # the map of GenomeMap.human_like and the ukb_like fit
    recent_model=("dtwf", "auto"),       # DTWF past the last steep size change, then Hudson
    runin=None,                          # None: the history's time 0 is the hand-off
)
pop = psg.Population(genome=Sites(select="array"), founders=spec, traits=arch, seed=1)
```

`founders.TreeSequence(paths=(...), genetic_map=... or recombination_rate=...)` takes tree
sequences made elsewhere (SLiM for a study with selection, D-0149), one file per chromosome,
with 0/1 allele states.

In a profile: `founders: coalescent` with a `coalescent` parameter (the keywords above, plus
`deme` and `handoff_ratio`, the hand-off size as a multiple of the founders' number) in
`random_mating`, `assortative` and `uk_1900_1970`; the genome slot is then a site selection,
`genome={"kind": "sites", "select": "array"}`. For `uk_1900_1970` (ukb_like) the build fills
what the parameter leaves out (section 7):

```python
sim = profiles.simulation("ukb_like").modify(population={"founders": "coalescent",
                                                         "generations": 50})
pop = sim.population(20_000, seed=1, genome={"kind": "sites", "select": "array"})
# founders: Coalescent(samples={"UK": n}, model="uk_fitted@1", runin=50,
#                      handoff_size=0.82 * n, recent_model=("dtwf", "auto"))  -> window 200
```

## 2. The founder spec supplies the map

`FounderSpec.make(genome, rng) -> (GenomeMap, Founders)` is the entry point a population uses.
Specs that fill a map they are given (every frequency model, `Copying`, `FromArrays`) take the
`GenomeMap` and return it with `generate`'s founders (on demand when eligible, as before).
`Coalescent` and `TreeSequence` set `supplies_map`: their genome slot is a **site selection**
(`study.genome.Sites`, kind `sites`), and the map is built from their sites: base-pair positions
from the tree sequence, cM positions and chromosome lengths from the same genetic map the history
was simulated on (`RateMap.get_cumulative_mass`), so both time scales share one map. `generate`
itself kept its signature (the efficiency pass edits the frequency models in parallel); the
flip lives in `make`.

Site selection (`founders.sites`), all functions of the founders' realized frequencies and the
sites' positions only:

| `select` | keeps |
|---|---|
| `"sequence"` | every site polymorphic among the founders |
| `"maf>=x"` | sites with founder MAF at least `x` |
| `"array"` = `"array/1"` | the array rule, version 1 (below) |
| `"positions"` | the sites at `chrom` (index) and `pos_bp`; absent positions dropped and counted |

**Array rule, version 1** (defined once and versioned, review 6.4): per chromosome, the UK
Biobank array's per-bp density (716,197 sites over the 2,881,033,286 bp of the GRCh37
autosomes, about 248.6 per Mb) times the span of the chromosome's genetic map; that number
shared among the bins of the array's MAF histogram (`ukb_array`) by largest remainders; each
bin's share taken from the sites whose founder MAF falls in it, spread evenly by rank along the
chromosome. A bin with too few candidates keeps them all; the shortfall is reported, not moved
(small founder samples cannot fill the rarest bins). No tag-SNP preference in version 1.

The default selection is `"array"`. **Provisional**: the default is the user's call (study
decision 8).

## 3. The founder store

`founders.treeseq.TreeSequenceHaplotypes` implements `FounderHaplotypes` (`block`, `take`,
`allele_freq`). tskit decodes a site for every sample at once, so the read unit is a **tile** of
consecutive sites decoded for all founders and kept bit-packed (`(K, tile/8)` bytes; the tile is
4,096 sites up to 65,536 haplotypes and shrinks so a tile stays near 32 MiB), in a cache bounded
in bytes (`founder_cache_bytes`, default 1 GiB, least recently used tile evicted first). When the
whole packed matrix fits the bound, a run that reads every site keeps it after one pass, as the
on-demand founders' bulk keep does. Mosaic decoders read one tile per window (`decode_width`).
Each chromosome's tree sequence is loaded when a tile on it is decoded and dropped again beyond
a bound (4 GiB of tables), so a whole genome's genealogies need not be in memory at once.

**Tile store** (opt-in): `storage_options={"founder_tiles": True}` (or a directory, or
`{"dir": ..., "processes": P}`), or `TreeSequenceHaplotypes.use_tile_store(dir, processes=P)`,
decodes every tile once into one file, `<key>.npy` with shape `(tiles, K, tile/8)`, and reads
every tile from it (memory-mapped) after that. The key covers the chromosomes' recipe digests
(file SHA-256 for `TreeSequence`), the site ids, the samples and the tile width, so later passes,
later populations on the same realization and site selection, and later jobs reuse the file.
tskit's decode holds the GIL, so the decode runs in `P` worker processes (fresh interpreters,
`founders._tile_worker`, each on one thread; default every core of the job), writing their
tiles into a temporary file that is renamed when complete. A lock file makes concurrent jobs
that need the same file wait for the one decoding it. The default directory is
`$POPSTATGENSIM_TILE_CACHE`, else `tiles/` in the tree-sequence cache. The file holds the
decoded tiles byte for byte, so results are unchanged. It takes `K * M / 8` bytes of disk:
about 18 GB per realization for the whole array at 100,000 founders and 54 GB at 300,000.

Allele 1 is the derived state of the binary mutation model. Counts of allele 1 at every site
come from the genealogy (`TreeSequence.sample_count_stat`, no decoding) when the store is built;
`allele_freq` reads them.

**p0** (D-0144, D-0148): `Founders.freq` is the frequency realized in the founders, who are the
whole population at the hand-off.

## 4. The history

msprime 1.4: `sim_ancestry` on the genetic map's `RateMap` (its missing flanks carry no
ancestry and no sites), discrete genome, then `sim_mutations` with the binary model. stdpopsim
supplies models and maps only; nothing goes through its engine (whose mutation model is not
binary and whose HomSap contigs are GRCh38 while the default map is GRCh37: positions are the
map's). Each chromosome is its own history, seeded from the realization seed and the
chromosome's name, so adding a chromosome leaves the others (and their cache entries) as they
were. The sampled demes are held at `handoff_size` (constant, no growth) from the hand-off back
to their next event (D-0142); unset, at the founders' number (the census size of a population
the founders are the whole of). `model_edits` sets other demes' sizes and growth rates at time 0.

## 5. Realizations, recipe and cache

A **realization** is one simulated history, fixed by a seed. `library_size=None` (the default
here) draws a fresh one per population from the founders' stream; `library_size=L` gives the
spec a library of `L` realizations whose seeds depend on the history alone, and each population
uses the member drawn from its founders' stream; `realization=k` pins a member. The member used
is in `pop.log[0]["founders"]["provenance"]`. **The default policy is the user's decision**
(review 6.1, via M52-design); populations that share a member share their founders' genomes, and
a check whose variance comes from founder genotypes must say so.

**Recipe** (D-0098): a saved population stores the spec, the genome slot, the seed, the
realization (policy, member, seed), the msprime (and stdpopsim) versions and the digests of each
chromosome's recipe, and copies the tree sequences (tszip) into `founders_ts/` next to the save.
Loading reads them from there, else from the cache, else re-simulates, which is allowed only with
the versions that wrote the recipe (`FounderRecipeError` otherwise). The rebuilt map must equal
the saved one and the founders' fingerprint must match. `founders="alleles"` writes the
selected sites' alleles in full, as for any founders.

**Cache**: `$POPSTATGENSIM_TS_CACHE` (`off` disables it) or `~/.cache/popstatgensim/treeseq`,
files `<digest>.tsz` with the recipe as `<digest>.json`. The digest covers the recipe format, the
history (the spec without the replicate policy and without the list of chromosomes), the
chromosome, the seed and the versions.

**Redraws**: `redraw_founders` with tree-sequence founders draws another realization, with other
sites; the transmissions carry over on the same tick axis (keyed crossovers, or stream records
at tick resolution). Populations with de novo mutations cannot be redrawn this way (mutations are
kept by site).

## 6. Cost

See [validation/deep_time/coalescent_cost.md](../../validation/deep_time/coalescent_cost.md).

## 7. Stage 1c: the stage-1b rulings (D-0152)

**Named histories** (`founders.histories`). The package ships histories written in **time before
today**, each with its sampled deme, mutation rate, status and the run-in it was fitted with.
`Coalescent(model="uk_fitted@1", runin=R)` uses one; names carry a version and a released name
never changes, so a recipe that names it stays reproducible.

`uk_fitted@1` (**provisional**) is stage 1b's fit (`validation/deep_time/stage1b_fit.md`,
section 6; `histories.uk_graph(n1=115_000, bridge=10)`): Tennessen et al.'s European line, one
deme `UK`, mutation rate 2.36e-8.

| generations before today | size |
|---|---|
| hand-off to 60 | the hand-off size (`handoff_size`); with a 50-generation run-in, a 10-generation bridge |
| 60 | 115,000, declining backward exponentially to |
| 204.6 | 9,279, declining to 1,032 at 920 |
| 920-2,040 | 1,861 |
| 2,040-5,920 | 14,474 |
| above 5,920 | 7,310 |

It is valid for cohorts near 20,000 with a 50-generation run-in: its shape just above the
hand-off is what a run-in held at one size forces, and it was fitted at one cohort size. It is
the default until the short time scale gets a size trajectory (the user's decision, M52-design
option B). A run-in of 60 generations or more is refused (it would cut into the fitted epoch).

**Run-in time offset.** `Coalescent.runin = R` reads the history (a named history, a stdpopsim
model or a demes graph) in time before today and shifts it by `R` (`histories.shift_graph`):
every time less `R`; demes, epochs, migrations and pulses wholly below the hand-off are dropped;
an epoch spanning it is cut, with its size at the cut from its size function. The history then
stays fixed in time before today whatever the run-in's length. `runin=None` (the default) keeps
stage 1a's convention (the history's time 0 is the hand-off) and the recipes written before:
the digest leaves out an unset `runin`. A stdpopsim model with `runin=50` is stage 1b's "capped"
candidate (published times, the sampled deme held at the hand-off size up to its next event).

**DTWF window.** `recent_model=("dtwf", "auto")`, the new default, ends the window after the last
steep size change of the sampled demes above the hand-off (`histories.dtwf_window`), rounded up
to the next multiple of 50 generations. A change is steep when its log-ratio is at least 1% of
its age: an exponential epoch at a rate of 1% per generation or more, or a step by a factor `f`
at `t` generations above the hand-off with `ln f >= 0.01 t`. Stage 1b found the cost is driven by
Hudson's coalescent with many lineages inside a steep recent epoch, and the spectrum the same for
any window from 10 generations; for `uk_fitted@1` with a 50-generation run-in the last steep change
is the end of the fitted epoch (154.6 above the hand-off), so the window is 200 (the cheapest
measured). The slow out-of-Africa changes (0.3% per generation, steps far above the hand-off) do
not count. The window used is in the founders' provenance (`dtwf_window`). A number, as
before, fixes it.

**Hand-off ratio per profile version** (`profiles.measure`). The hand-off size is
`handoff_ratio x N`, with `handoff_ratio` the short time scale's `Ne / N`. It depends on the
mating model, so it is measured per version and recorded in the population version's `measured`
block (metadata outside the digest: released digests do not change):
`population:uk_1900_1970@5` (and so `simulation:ukb_like@5`) records 0.82 (stage 1b, section 1).
`profiles.measure.handoff_ratio(profile, n_cohort=..., generations=...)` re-measures it for a new
version: the population is run with a token genome and, per generation, the chance that two
distinct genes copy the same parental gene is counted exactly from every parent's number of
children (monozygotic co-twins copy one gene); the value is the median `Ne / N` over generations.
Stage 1c re-measured version 5 with it at a 5,000 cohort over 50 generations (section 8).

**Profile defaults.** With `founders: coalescent`, a population version's build fills what its
`coalescent` parameter leaves out: the family's default history (`coalescent_history`;
`uk_fitted@1` for `uk_1900_1970`) and its deme, the run-in (the version's `generations`) for a
history written in time before today, and the measured `handoff_ratio`. The build record's notes
say what was filled, that the history is provisional, and when the run-in differs from the one it
was fitted with. A version modified in a parameter that shapes the mating law (anything except
the founders, the meioses, the later move and the number of generations) does not lend its
measured ratio: the hand-off size is then the founders' number, and the notes say so. The
released versions keep `founders: realistic`; coalescent founders stay opt-in.

## 8. Stage 1c checks

- **Hand-off ratio.** `profiles.measure.handoff_ratio("simulation:ukb_like@5", n_cohort=5000,
  generations=50)` gives a median `Ne / N` of 0.806 (range 0.794-0.817 over the 50
  generations; 183,824 per generation, 2 min 49 s, 7.1 GB), stage 1b's 0.807 at that size. The
  recorded 0.82 is stage 1b's value across the three cohort sizes it measured (0.807, 0.818,
  0.823; traced lineages 0.815-0.828).
- **Short-range LD against sequence data** ([validation/deep_time/stage1c_ld_check.md](../../validation/deep_time/stage1c_ld_check.md)):
  GoNL's phased panel at the UK Biobank array's positions reproduces the array's LD (LD Score
  4.29 against 4.32), and under rule `array/1` reads 7.45, the simulation's level (7.2-7.4): the
  excess is the array's choice of tag sites, as stage 1b assumed. Checks on `array/1` sites should
  take LD Score targets from sequence data under the same rule. Beyond 0.5 cM the simulation has
  too little LD, which a sequenced Dutch sample shows as well as UK Biobank.

