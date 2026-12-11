# Coalescent founders: stage 1a of the long time scale

**Status:** built (task-20261211-054723, 2026-12-11), not fitted. The design is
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
    recent_model=("dtwf", 100.0),        # DTWF for the last 100 generations, then Hudson
)
pop = psg.Population(genome=Sites(select="array"), founders=spec, traits=arch, seed=1)
```

`founders.TreeSequence(paths=(...), genetic_map=... or recombination_rate=...)` takes tree
sequences made elsewhere (SLiM for a study with selection, D-0149), one file per chromosome,
with 0/1 allele states.

In a profile: `founders: coalescent` with a `coalescent` parameter (the keywords above, plus
`deme` and `handoff_ratio`, the hand-off size as a multiple of the founders' number) in
`random_mating`, `assortative` and `uk_1900_1970`; the genome slot is then a site selection,
`genome={"kind": "sites", "select": "array"}`.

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
