# popstatgensim beta: architecture

Status: living document, branch `beta`. Sections marked **[contract]** are binding interfaces that
parallel work is built against; change them only through the coordinator. Sections marked
**[sketch]** fix the direction and will be tightened before their implementation tasks are written.

## 1. What the package is for

A forward-time simulator of a population over a small number of generations (one to a few dozen),
built to answer statistical-genetics questions where family structure, mating, transmission and
population structure bias what estimators report. The things it must do well:

1. Scale. Cost per generation grows with the number of individuals and the number of crossovers,
   not with the number of variants. Target: 10^5 to 10^6 individuals, a human-sized genetic map,
   10^5 to 10^6 sites, on one node.
2. Trait architectures as structural equations. A trait is a sum of named components (direct
   genetic, parental genetic, phenotypic transmission, shared environment, structure-linked
   environment, noise, ...) whose parameters are fixed. Traits can feed each other and can drive
   mate choice. Variance components are *outcomes* the simulator reports, not quantities it forces.
3. Complete family bookkeeping. Every individual of every generation is in one pedigree, with the
   exact recombination record of every meiosis, so relative pairs of any type, true IBD sharing,
   transmitted and untransmitted alleles and local ancestry are all exact and cheap.
4. Population structure from broad to fine scale: diverged founder groups, admixture, demes with
   migration, spatial isolation by distance, and environment that tracks any of them.
5. Estimators as thin wrappers around Falconer, fed in memory, returning one structured result
   type that can be compared against the simulator's known truth and logged as JSON.

Not goals for the beta: non-diploid genomes, overlapping generations, selection as a
first-class model (fertility may depend on traits through the mating model, which is enough for
most uses). The alpha's behaviors are listed in `docs/archive/alpha_inventory.md`; anything dropped is named in
section 12.

## 2. The central idea: record transmissions, derive everything else

After t generations each haplotype is a mosaic of founder haplotypes with about
(chromosomes + crossovers × t) segments, whatever the number of variants. So the simulator stores

- the **founder haplotypes** once (the only place alleles live), and
- one **transmission record** per meiosis: the starting strand and the crossover positions.

Everything else is derived on demand and cached when useful:

- the **mosaic** of a haplotype (its list of founder segments) is the composition of transmission
  records down the pedigree;
- **genotypes** at any set of sites for any set of individuals are decoded from mosaics and founder
  alleles, in blocks;
- **true IBD** between two haplotypes is the overlap of segments that copy the same founder
  haplotype; **local ancestry** is the founder's group label along the mosaic; **untransmitted
  alleles** follow from the transmission record.

A dense store (alleles for every individual and site) implements the same interface. It is used for
genomes with free recombination between all sites (where a mosaic compresses nothing) and as the
test oracle: given the same transmission records the two stores must agree bit for bit.

## 3. Package layout

```
src/popstatgensim/
  core/         rng.py (named random streams), spec.py (frozen, JSON round-trip specs), errors.py
  genome/       map.py, founders.py, transmission.py, mosaic.py, store.py, kernels.py, ibd.py
  founders/     generators of founder haplotypes: independent sites, structured (Balding-Nichols
                hierarchy), copying model (LD), coalescent (msprime, optional), from files
  population/   individuals.py, pedigree.py, relatives.py, structure.py (demes, migration, space),
                ages.py (birth years)
  mating/       mate choice, assortment, fertility, presets
  traits/       architecture.py, components/, effects.py, engine.py, truth.py
  simulation/   population.py (the `Population` orchestrator), history and retention
  cohort/       cohort.py (who is sampled), sampling.py (designs), genotypes.py (GenotypeView),
                grm.py, gwas.py, ld.py, pca.py, sumstats.py, relatedness.py (evidence, truth)
  estimators/   result.py, registry.py, greml.py, ldsc.py, prscs.py, he.py (native)
  theory/       closed-form expectations (AM equilibrium, relative covariances)
  io/           save/load (arrays + JSON manifest), PLINK, GCTA
  export/       release-like exports: a cohort in a target layout's files, ids, codings and
                missingness (fake data, real formats), with the truth in a separate sidecar
  plotting/     optional, imports matplotlib lazily
```

Rules that hold everywhere:

- `import popstatgensim as psg` imports numpy and numba-compiled kernels lazily enough that the
  import stays under about a second; matplotlib, pandas, msprime/tskit and falconer are optional
  and imported inside the functions that need them.
- No module-level mutable state and no global RNG. Every random draw takes a
  `numpy.random.Generator` obtained from the population's named streams (section 4.1).
- Diploid only. Haplotype 0 of an individual is the maternal gamete, haplotype 1 the paternal one
  (founders: arbitrary).
- Individuals are identified by a **global index** `i` (int64): founders are `0..N0-1`, and each
  later generation is a contiguous block appended after the previous one. A haplotype's global id
  is `2*i + k`, `k ∈ {0, 1}`.
- Sites are identified by their index `0..M-1` in the `GenomeMap`, sorted by chromosome then
  position.
- Public arrays are C-contiguous numpy arrays with the dtypes stated here. Functions do not mutate
  their inputs.
- Specs (what the user configures) are frozen dataclasses that validate in `__post_init__` and
  round-trip through `to_dict()` / `from_dict()` with plain JSON types, so simmgr can drive a
  simulation from a manifest. Realized state (sampled effect sizes, the population itself) is
  separate from specs.

## 4. Core contracts **[contract]**

### 4.1 Random streams (`core/rng.py`)

```python
class Streams:
    def __init__(self, seed: int | None): ...
    @property
    def seed(self) -> int                       # the resolved integer seed (drawn if None was given)
    def get(self, name: str, *key: int) -> np.random.Generator
```

`get("meiosis", g)` returns a fresh `Generator` built from
`SeedSequence(seed, spawn_key=(crc32(name), *key))`. Streams with different names or keys are
independent, and a stream's values do not depend on what else was drawn. Consequence: changing the
trait model does not change the genomes of a simulation with the same seed. Calling `get` twice
with the same arguments returns generators that produce the same values; callers draw everything
they need from one call.

### 4.2 Genome map (`genome/map.py`)

```python
@dataclass(frozen=True)
class GenomeMap:
    chrom: np.ndarray        # (M,) int32, chromosome index 0..C-1, non-decreasing
    pos_bp: np.ndarray       # (M,) int64, increasing within a chromosome
    pos_cm: np.ndarray       # (M,) float64, non-decreasing within a chromosome, from its start
    chrom_cm: np.ndarray     # (C,) float64, map length of each chromosome (>= its last pos_cm)
    unlinked: bool = False   # True: every site assorts independently (free recombination)
    # optional sex-specific maps (section 4.2.1); None by default
    pos_cm_female, pos_cm_male: np.ndarray | None        # (M,) float64
    chrom_cm_female, chrom_cm_male: np.ndarray | None    # (C,) float64
    sex_ratio_fm: float | None                           # proportional shortcut

    n_sites, n_chrom                      # properties
    morgans: float                        # total map length (0.0 when unlinked)
    ticks: np.ndarray                     # (M,) uint32 site positions on the tick axis (below)
    chrom_ticks: np.ndarray               # (C+1,) uint32 chromosome boundaries on the tick axis
    ticks_per_morgan: float

    @classmethod
    def uniform(cls, n_sites, n_chrom=1, morgans=1.0, bp_per_cm=1e6) -> "GenomeMap"
    @classmethod
    def unlinked_sites(cls, n_sites) -> "GenomeMap"
    @classmethod
    def human_like(cls, n_sites, n_chrom=22) -> "GenomeMap"     # chromosome lengths in the human
                                                               # proportions, ~35.6 Morgans total
    @classmethod
    def from_arrays(cls, chrom, pos_bp, pos_cm=None, chrom_cm=None, *, pos_cm_female=None,
                    pos_cm_male=None, chrom_cm_female=None, chrom_cm_male=None,
                    sex_ratio_fm=None) -> "GenomeMap"
    @classmethod
    def from_genetic_maps(cls, average=None, female=None, male=None, *, n_sites=None,
                          sites=None) -> "GenomeMap"   # published maps as (pos_bp, cM) knots
    def subset(self, sites) -> "GenomeMap"      # same tick axis, fewer sites

    sex_specific: bool                          # sex-specific maps present
    def with_sex_ratio(self, ratio_fm=1.6) -> "GenomeMap"
    def with_sex_maps(self, pos_cm_female, pos_cm_male, chrom_cm_female=None,
                      chrom_cm_male=None) -> "GenomeMap"
    def with_sex_ratios(self, ratio_fm, tail_ratio_fm=None) -> "GenomeMap"   # ratio per interval
    def sex_ratios(self) -> tuple[np.ndarray, np.ndarray]                    # its inverse
    def sex_averaged(self) -> "GenomeMap"
    def sex_map(self, sex) -> tuple[np.ndarray, np.ndarray]   # (pos_cm, chrom_cm) of "female"/"male"
    def sex_morgans(self, sex) -> float
    def to_sex_cm(self, sex, chrom, pos_cm) -> np.ndarray     # sex-averaged -> sex-specific cM
```

**The tick axis.** All chromosomes are laid end to end on one integer axis of type `uint32`.
`ticks_per_morgan = floor((2**31) / max(morgans, tiny))` capped at `2**26`, so any genome fits and
one tick is about a base pair for a human-sized map. Chromosome `c` occupies
`[chrom_ticks[c], chrom_ticks[c+1])`. A site's tick is its chromosome's start plus
`round(pos_cm / 100 * ticks_per_morgan)`, clipped inside the chromosome. A crossover *at* tick `x`
means the gamete switches strand for all positions `>= x`. Integer positions make every comparison
exact and halve the storage of a float64 axis. For an unlinked map the tick axis is unused.

#### 4.2.1 Sex-specific maps

Female meioses recombine about 1.6 times as much as male ones genome-wide (Kong et al. 2010;
Bherer et al. 2017), and the female-to-male ratio varies along the genome (male crossovers
concentrate near telomeres). A map may therefore carry a female and a male map besides the
sex-averaged one. Without them (the default) nothing changes: every meiosis uses `pos_cm`, with
the same random numbers as before, bit for bit.

- **Which map.** A mother's meioses use the female map and a father's the male map. Mothers are
  female and fathers male in the individual table (section 4.7), so every meiosis, of sampled,
  unsampled and latent pedigree members alike, uses its parent's sex's map.
- **The shared axis.** `pos_cm`/`chrom_cm` stay the sex-averaged map and alone define the tick
  axis. Mosaics, IBD segments, `relatedness` outputs and every tick-to-cM conversion are
  therefore in sex-averaged cM, as real IBD callers report them.
- **One stored form.** The map stores `pos_cm_female`/`pos_cm_male` per site and
  `chrom_cm_female`/`chrom_cm_male` per chromosome, and the sex-averaged map is their mean
  (checked to 1e-9 relative). Inputs are converted to it:
  - (a) **separate female and male maps** (two files, or two columns, as published maps ship):
    `with_sex_maps`, `from_arrays(chrom, pos_bp, pos_cm_female=..., pos_cm_male=...)` (the
    average is then computed), `from_genetic_maps`, `io.load_genetic_maps`. Default lengths:
    each chromosome's sex-averaged tail split at the local ratio of its last interval of positive
    length.
  - (b) **the sex-averaged map plus a female-to-male ratio per site**: `with_sex_ratios(ratio_fm,
    tail_ratio_fm=None)`, or `from_arrays(..., sex_ratio_fm=<(M,) array>)`. The ratio is local,
    defined on rates interval by interval: entry `i` belongs to the interval from the previous
    site of its chromosome (or the chromosome's start) to site `i`, whose sex-averaged length
    `d` becomes `d * 2r/(1+r)` female and `d * 2/(1+r)` male cM, so the two maps average to the
    given one on every interval. `r` may be 0 or infinite (no recombination in one sex). An
    interval of length 0 in both maps has no ratio: `sex_ratios()` (the inverse, (a) to (b))
    returns NaN there, and `with_sex_ratios` accepts any value there, NaN included, and adds
    nothing. An interval of length 0 in the male map only has ratio `inf`, in the female map
    only `0`. Each chromosome's tail (last site to end) has its own ratio, by default that of
    its last interval of positive length (1 if none). (a) to (b) to (a) recovers the input.
  - (c) **one constant ratio**, the preset: `sex_ratio_fm = r` (`with_sex_ratio`): female
    positions `pos_cm * 2r/(1+r)`, male `pos_cm * 2/(1+r)`. The arrays are stored as for any map;
    `r` is also remembered, so draws skip the move between axes and `to_dict` stays a recipe.
- **Real maps.** `io.load_genetic_maps(directory, n_sites=...)` reads per-chromosome files of
  `pos` and `cM` columns, by default Bherer et al. (2017)'s `{female,male,sexavg}_chr{c}.txt`
  (on O2 under `/n/groups/price/nuno/resources/gmap/Bherer2017_b37`), through
  `GenomeMap.from_genetic_maps`: sites evenly spaced in bp, each sex's cM interpolated linearly in
  bp. HapMap II's sex-averaged files load with the same function.
- **Persistence.** `to_dict` (and the study's `GenomeSpec`) writes `sex_ratio_fm` or the four
  arrays only when present, so maps, specs and study digests without them are unchanged; saved
  populations keep them (`map.npz`).

### 4.3 Founder haplotypes (`genome/founders.py`)

```python
class FounderHaplotypes:
    """Alleles (0/1) of K = 2*N0 founder haplotypes at M sites. Row 2*i+k is haplotype k of founder i."""
    def __init__(self, alleles: np.ndarray, packed: bool | None = None)   # (K, M) uint8 of 0/1
    @classmethod
    def from_packed(cls, bits: np.ndarray, n_sites: int)                  # np.packbits along sites
    n_haplotypes, n_sites
    def block(self, start: int, stop: int) -> np.ndarray                  # (K, stop-start) uint8
    def take(self, sites: np.ndarray) -> np.ndarray                       # (K, len(sites)) uint8
    def allele_freq(self) -> np.ndarray                                   # (M,) float64
```

Stored bit-packed (one bit per allele) when `packed` is true or, by default, when `K*M` exceeds
2^28; otherwise as uint8. `block` and `take` always return unpacked uint8.

### 4.4 Transmission records (`genome/transmission.py`)

```python
@dataclass(frozen=True)
class Transmission:
    """Recombination outcome of n_gametes meioses on a linked map (CSR layout)."""
    start: np.ndarray        # (n_gametes,) uint8: parental haplotype (0/1) copied at tick 0
    offsets: np.ndarray      # (n_gametes+1,) int64
    switches: np.ndarray     # (offsets[-1],) uint32, strictly increasing within a gamete:
                             # ticks at which the copied strand switches

def draw_transmission(map: GenomeMap, n_gametes: int, rng) -> Transmission
```

Model (Haldane, the default): on each chromosome the number of crossovers is Poisson with mean
equal to its length in Morgans, positions uniform on the chromosome's ticks, independent of each
other: there is **no crossover interference**. Crossover interference is an option of the map
(`GenomeMap.interference_nu`, section 4.4.1 below); when it is unset (None, the default) the draws
are exactly these. At every chromosome boundary except the first
the strand switches with probability 1/2 (independent assortment), recorded as a switch at the
boundary tick. Coincident switches cancel in pairs, so the stored list is strictly increasing.
`start` is Bernoulli(1/2).

On a sex-specific map (section 4.2.1) the same model runs on the transmitting parent's map:
`draw_transmission(map, n, rng, parent_sex=None)` gives gamete `q` the female map when
`parent_sex[q] == 0` and the male map when it is 1, by default alternating female, male (the
record layout below). Its counts are Poisson with the sex-specific chromosome lengths; each
crossover's uniform is its fraction of the sex-specific chromosome length, moved onto the
sex-averaged axis by the piecewise-linear correspondence of the two maps at the sites and the
chromosome ends. So between adjacent sites the crossover probability is exactly the
sex-specific map's. The random-number calls and their order are those of the default draw; for
`sex_ratio_fm` the move is the identity and is skipped, and `sex_ratio_fm = 1` reproduces the
default draws exactly.

#### 4.4.1 Crossover interference (D-0145)

`GenomeMap.with_interference(nu)` sets `interference_nu = nu > 0`; meioses on that map draw
their crossovers from a **gamma-renewal chiasma model** (`kernels.gamma_crossovers`): on each
chromosome the chiasmata of the bivalent are a stationary renewal process with gamma(nu, rate
2 nu) spacings, so 2 per Morgan, the first at `U * Gamma(nu + 1, 2 nu)` (the forward recurrence
time); each chiasma involves the gamete's chromatid with probability 1/2 (no chromatid
interference) and is then a crossover. This is the chi-square model of Zhao, Speed and McPeek
(1995) for integer nu (nu = m + 1) and the gamma model of Broman and Weber (2000) and of Ped-sim
(Caballero et al. 2019) without the escape fraction p of the Housworth-Stahl variant. nu = 1 is
Haldane's model (drawn another way); larger nu spreads the crossovers more evenly. The mean
number of crossovers per chromosome is still its length in Morgans; their count is less variable
than Poisson. On a sex-specific map each meiosis runs the process on its parent's map (the same
nu for both sexes) and its uniforms are moved onto the sex-averaged axis as above. The counts and
uniforms go to the same placement kernels as Haldane's, so tick and site resolution, the boundary
switches and the record layout are unchanged. Random-number order: `start` for all gametes, then
per chunk the gamma model's draws (per gamete, then chromosome: a uniform and a gamma for the
first chiasma, then per chiasma a coin and a gamma) and the boundary bits. The draw consumes the
generator it is given in that fixed order. The child-keyed mode (4.4.2) draws the same model
per gamete with its own compiled generator.

**Map function.** With interference the recombination fraction between two points d Morgans
apart is (Mather's formula `r = (1 - p0(d))/2`, p0 the chance of no chiasma in the interval)

    r(d) = 1/2 [1 - Q(nu + 1, 2 nu d) + 2 d Q(nu, 2 nu d)],

Q the regularized upper incomplete gamma function (`genome.recombination_fraction(d, nu)`;
Haldane's `(1 - exp(-2d))/2` at nu = 1). For integer nu = m + 1 it equals the chi-square form
`1/2 [1 - exp(-2 nu d) sum_{k=0}^{m} (1 - k/nu) (2 nu d)^k / k!]`. r'(0) = 1 and r -> 1/2 as in
Haldane's, but r rises faster at intermediate distances (nu = 4: 0.196 at 20 cM against 0.165).
`mean_adjacent_recombination` (the store's resolution rule) uses the map's own map function.

**What assumes Haldane.** These results hold only with interference off; the profile
statement `genome.no_interference` says whether a study's map has it:

- the exact theory of `validation/ibd_by_relationship.py`: the variance of realized relatedness
  (Hill and Weir 2011, which integrates Haldane's two-locus covariance) and the expected number and
  length of IBD segments at a threshold (segments start at rate `m 2^-m` and end at rate `m` per
  Morgan, so lengths are exponential); with nu = 4 the SD of realized relatedness is about 10%
  smaller for full siblings through second cousins, and long segments are rarer (see
  `docs/validation/ibd_by_relationship.md`);
- `test_recombination_fraction_matches_haldane` and any check that compares a two-locus
  recombination rate or the decay of LD across generations with `(1 - exp(-2d))/2`;
- the UK-like profiles' KING classes, which read realized relatedness: version 5 (interference)
  and version 4 (Haldane) classify a few pairs differently at the class boundaries (see
  `docs/architecture/ukb_like_cohort.md`, version 5).

Means do not depend on it: the expected relatedness of any pair and the expected number of
crossovers are the same under both models.

For an unlinked map the record is instead a packed bit matrix:

```python
@dataclass(frozen=True)
class UnlinkedTransmission:
    strand_bits: np.ndarray   # (n_gametes, ceil(M/8)) uint8, np.packbits of the strand per site
def draw_unlinked_transmission(n_sites: int, n_gametes: int, rng) -> UnlinkedTransmission
```

Gamete `2*j` of a generation's record is the maternal gamete of offspring `j`, gamete `2*j+1` the
paternal one.

#### 4.4.2 Keyed crossovers (D-0096)

`MosaicStore(crossover_draw="keyed")` is the default store mode (D-0158; it was opt-in under
D-0096). A gamete's crossovers are a function of the seed, the child and the parent alone, so they
are drawn only when that child's genome, or a descendant's, is asked for. Through `Population`
the mode is `storage_options["crossover_draw"]`, written into the options at construction
(`"keyed"` unless given), so a population's spec, its saved files and its store
(`store.crossover_draw`) all record the mode used. The earlier mode, `"stream"` (all meioses
of a generation drawn from its stream and stored), stays available with
`storage_options={"crossover_draw": "stream"}`. Seeds therefore give other genomes than before
the change (same law; no backwards compatibility); populations saved in stream mode load as
stream. On a UK Biobank-like population keyed mode is about 25-30% faster and uses about 40% less
peak memory than stream (60k individuals: 876 s and 19.7 GB against 651 s and 11.7 GB).

- **The key.** `add_generation` draws two 64-bit words from the generation's meiosis stream
  (`streams.get("meiosis", g)`, so a function of the seed and the generation) and stores them in
  a `KeyedTransmission` in place of the records; no crossovers are drawn or kept.
- **The generator.** Gamete `q = 2 j + p` (offspring `j` of the generation, `p` 0 maternal, 1
  paternal) is drawn from numpy's Philox4x64-10 with that key and counter `(0, 0, j, p)`. The
  kernel reimplements Philox in Numba bit for bit (tested against `numpy.random.Philox.random_raw`),
  so each gamete's uniforms are those of `Generator(Philox(key, counter)).random()`; the uniforms
  start each meiosis from a fresh state, so any set of gametes, in any order or batch, gives each
  the same record. Identical twins take their co-twin's gamete ids.
- **The law.** Per gamete: a uniform for `start`; per chromosome, on a map without interference
  a Poisson count with mean the chromosome's length in Morgans (by inversion of one uniform) and
  that many uniform positions, with interference the gamma-renewal model of 4.4.1 in the same
  draw order (gamma variates by Marsaglia and Tsang, normals by the polar method), each on the
  parent's map on a sex-specific map; then one 64-bit word per 64 chromosome-boundary bits. The
  counts and uniforms go to the same placement kernels as the stream draw, so ticks, site
  resolution, boundary switches and the record layout are those of 4.4. Same law, other
  numbers: a seed gives other genomes than in stream mode (decision U6, D-0158).
- **On lookup.** Composition reads records through `_meiosis_records`, which draws the requested
  gametes; `meioses`, `crossovers` and `transmission` draw what they return. Nothing drawn is
  cached; kept mosaics (4.6) make repeated reads free.
- **Fallback.** When a whole generation's records are needed in `add_generation` (eager
  composition, the `"auto"` rule after a bulk read, or tracked sites, i.e. a trait engine
  evaluating everyone each generation, the case where genotypes can feed back into mating,
  for example assortment on a genetic trait), they are drawn there in full, with the same keyed
  records, and dropped after use. The mode used does not change (it stays keyed; it does not
  switch to stream), results are unchanged, and the mode saves nothing in that generation. The
  store warns once (`store.KeyedFullDraw`; the message says why and how to ask for stream) and
  lists such generations in `keyed_full_draws`.
- **Elsewhere.** `redraw_founders` passes the keyed records on undrawn; `save` writes the drawn
  records and the mode (`crossover_draw` in the store's options), so a loaded population has the
  same genomes and the same mode; files saved before keyed became the default load as stream.

### 4.5 Mosaics (`genome/mosaic.py`)

```python
@dataclass(frozen=True)
class Mosaic:
    """Founder-segment representation of n_haps haplotypes (CSR layout)."""
    offsets: np.ndarray      # (n_haps+1,) int64
    left: np.ndarray         # (S,) uint32: segment start tick; a haplotype's first segment starts at 0
    founder: np.ndarray      # (S,) int32: founder haplotype id copied on [left, next left)

    @classmethod
    def identity(cls, n_founder_haps: int) -> "Mosaic"        # haplotype h copies founder h everywhere
    def take(self, haps: np.ndarray) -> "Mosaic"

def compose(parents: Mosaic, parent_of_gamete: np.ndarray, t: Transmission) -> Mosaic
```

`compose` builds the offspring mosaic: gamete `q` copies, from individual
`p = parent_of_gamete[q]` (an index into `parents`, whose haplotypes are rows `2p` and `2p+1`),
strand `start[q]` up to its first switch, then the other strand, and so on. Adjacent segments with
the same founder are merged, so mosaics are minimal. Numba kernel, two passes (count, fill),
parallel over gametes.

### 4.6 The genome store (`genome/store.py`)

One object owns the genome of the whole population across generations.

```python
class GenomeStore(ABC):
    map: GenomeMap
    n_sites: int
    n_individuals: int                       # all generations so far
    generation_slices: list[slice]           # global index range of each generation

    def add_generation(self, mother: np.ndarray, father: np.ndarray, rng) -> None
        # mother, father: (n,) int64 global indices of existing individuals. Draws the transmission
        # records (2n gametes: maternal then paternal per offspring) and appends n individuals.
    def genotypes(self, individuals, sites=None) -> np.ndarray     # (n, m) uint8 dosage 0/1/2
    def haplotypes(self, individuals, sites=None) -> np.ndarray    # (n, 2, m) uint8
    def iter_genotypes(self, individuals, block_size=4096)         # yields (slice, (n, w) uint8)
    def allele_freq(self, individuals) -> np.ndarray               # (M,) float64
    def untransmitted(self, individuals, parent: str, sites=None) -> np.ndarray
    # per-meiosis truth (any non-founder, sampled or not):
    def meioses(self, individuals) -> Transmission | UnlinkedTransmission   # rows 2i maternal, 2i+1 paternal
    def transmitted_strands(self, individuals, sites=None) -> np.ndarray     # (n, 2, m) uint8: parent's hap 0/1 passed on
    def crossovers(self, individuals) -> dict   # individual, parent (0 mother, 1 father), chrom,
                                                # tick, pos_cm (sex-averaged), pos_cm_parent (parent's map)
        # (n, m) uint8: the allele of the parent ('mother'|'father') that was NOT passed on
    def retain(self, generations) -> None                          # drop what a backend can drop
    def has_genotypes(self, individuals) -> bool

    # exact ancestry queries; mosaic store always, dense store only with track_origin=True
    def origin(self, individuals, sites=None) -> np.ndarray        # (n, 2, m) int32 founder hap ids
    def ibd_sharing(self, i, j) -> ...                             # see genome/ibd.py (section 5)

def make_store(map, founders: FounderHaplotypes, kind="auto", **options) -> GenomeStore
```

`individuals` is an int64 array of global indices in any order; `sites` is `None` (all), a slice,
or a sorted int array. `kind="auto"` picks `MosaicStore` for a linked map and `DenseStore` for an
unlinked one.

- **`MosaicStore`** keeps the founder haplotypes and every generation's `Transmission` (the ground
  truth, a few dozen uint32 per gamete). Composed mosaics are a cache: kept for the most recent
  generations (`mosaic_cache=3` by default), rebuilt on demand for older ones by composing forward
  from the nearest cached generation, never lost. With `compose="auto"` (default) or
  `"on_demand"` a new generation is not composed when added: a request composes the individuals
  it asks for and their ancestors, oldest first, freeing each ancestor generation once used, and
  keeps the asked mosaics; `auto` composes a generation when added only if the one before it was
  read in bulk (`compose="eager"`: always). Results are identical in all modes.
  **Genomes on demand are the package default** (2026-12-11): `Population` draws frequency-model and
  `Copying` founders lazily (`storage_options["lazy_founders"]`, default True; False draws every
  founder allele up front) and the store composes with `compose="auto"`, so only the people and
  alleles that are read cost time or memory. Genotypes are bit-identical to
  `{"lazy_founders": False, "compose": "eager"}` (`tests/genome/test_genomes_on_demand_default.py`).
  At UK-like scale on demand uses 3 to 4.5 times less peak memory and is faster (G-6,
  `notes/genomes_on_demand_g6_validation.md` in thesisMgr); the dense store needs 49 GB for a 20k
  cohort. Dense is for an unlinked map (`storage="auto"` picks it) or when asked for; it keeps only
  the latest generations, and a cohort sampled from an older one is refused at sampling with a
  message suggesting the mosaic store or `keep_genotypes="all"`. Decoding is a numba kernel that, per block of
  sites, gathers founder alleles segment by segment; memory is O(n × block), never O(n × M).
- **`DenseStore`** keeps `(n, 2, M)` uint8 haplotypes per generation and applies the same records
  by segment copies (linked) or by strand bits (unlinked). `retain` actually frees old
  generations' arrays; by default it keeps the last 2 (parents are needed for parental-genotype
  components). With `track_origin=True` it also carries `(n, 2, M)` int32 founder ids.

**The invariant that tests the genome layer.** For a linked map, a `MosaicStore` and a `DenseStore`
built from the same founders and fed the same `Transmission` objects return identical
`haplotypes()` for every individual and site set. `add_generation` therefore accepts an optional
`transmission=` argument (bypassing the draw) for tests.

As implemented (wave 3a): `GenomeStore.reader(individuals)` returns a `GenotypeReader` that
resolves the individuals once (a mosaic store gathers or rebuilds their mosaics) and then decodes
any site selection with `.genotypes(sites)`, `.haplotypes(sites)`, `.origin(sites)`; the genotype
view and the trait engine decode through readers, so walking the genome block by block no longer
re-prepares the mosaics per block. `iter_genotypes(individuals, block_size, sites=None)` takes a
site selection and yields positions within it. `genome` exports `ibd`, `IBDSegments`,
`IBDSharing`. `GenomeMap.to_dict()` / `from_dict()` write a map made by `uniform`, `human_like`
or `unlinked_sites` as that call and any other map as its arrays.

**Site resolution (effectively unlinked linked maps).** A mosaic stores what happens between
sites. On a linked map whose adjacent sites are Morgans apart (for example
`GenomeMap.uniform(m, n_chrom=20, morgans=2.0 * m)`), every meiosis has more crossovers than
there are sites, and the composed mosaics gain about that many segments per haplotype each
generation, so a tick-exact store outgrows a dense genome many times over (a 20,000-site,
16,000-person benchmark ran out of 32 GB this way). `MosaicStore` therefore takes
`resolution="auto" | "tick" | "site"`; `"auto"`, the default, picks `"site"` when
`mean_adjacent_recombination(map)` (the map function's r between adjacent sites on a chromosome, 1/2
across chromosomes, averaged over the M-1 adjacent pairs) is at least
`SITE_RESOLUTION_THRESHOLD = 0.4`, and `"tick"` otherwise. Ordinary maps (human-like, a few
Morgans) are far below the threshold and unaffected. At site resolution:

- each record is kept as the strand copied at every site (packed bits, `M/8` bytes per gamete).
  The draw consumes exactly the random numbers of `draw_transmission` in the same order
  (`transmission.draw_site_strands`), so genotypes, haplotypes and `origin` are identical to a
  tick-resolution store's;
- each cached generation is a `(2n, M)` array of founder labels (uint16 when there are at most
  65,536 founder haplotypes, else int32), composed and decoded per site; uncached generations
  are rebuilt from the records as before;
- `transmission(g)` returns the site-resolution record: `start` is the strand at site 0 and a
  switch sits at `transmission.site_bounds(map)[x]` wherever the strand changes at site `x`;
- `mosaics()` and the IBD queries see segments whose boundaries are those same bounds: midway
  between adjacent sites (`ceil((t[x-1] + t[x]) / 2)`), or the chromosome's start tick for its
  first site. IBD is exact at the sites, and IBD lengths in cM are those of the sites' midpoint
  intervals, not of the true crossover positions.

The resolution in use is `MosaicStore.resolution`; `genome_resolution(store)` (`"tick"`,
`"site"` or `"dense"`) is recorded as `genome_resolution` in saved populations' manifests, in
bundle and export manifests and in simmgr population records, so downstream users of IBD
segment lengths can tell. A saved site-resolution population keeps its records as strand bits.
Independently of resolution, `draw_transmission` draws its uniforms in blocks of at most
`UNIFORM_BLOCK` (the same numbers as one draw), so the draw no longer holds one float64 per
crossover of a whole chunk of gametes.

### 4.7 Individuals and pedigree (`population/individuals.py`)

```python
class Individuals:
    """Append-only struct of arrays over all generations. Row i is global individual i."""
    n: int
    generation: np.ndarray   # (n,) int32, 0 for founders
    sex: np.ndarray          # (n,) int8: 0 female, 1 male
    mother: np.ndarray       # (n,) int64 global index, -1 for founders
    father: np.ndarray       # (n,) int64
    union: np.ndarray        # (n,) int64 index into `unions` of the mating that produced i, -1 founders
    deme: np.ndarray         # (n,) int32, 0 when there is no structure
    attrs: dict[str, np.ndarray]     # extra per-individual columns, e.g. "x", "y" coordinates

    def generation_slice(self, g: int) -> slice      # g may be negative (from the latest)
    def append(self, *, sex, mother, father, union, deme, attrs=None) -> slice
    def add_attr(self, name, values, generation=None) -> None

class Unions:
    """One row per mating (a mother, a father, the generation of their offspring)."""
    mother, father: np.ndarray       # (u,) int64
    generation: np.ndarray           # (u,) int32: generation index of the offspring
    n_offspring: np.ndarray          # (u,) int32; unions with 0 offspring are kept
    round: np.ndarray                # (u,) int32: matching round that formed the union (0 = first)
```

As implemented: each `Individuals.append` call adds exactly one generation (so parents always
belong to an earlier one); `Individuals` holds no reference to `Unions`, and
`Unions.validate(individuals)` cross-checks the two; `sibship_ids(g)`, `maternal_ids(g)` and
`paternal_ids(g)` return dense family labels **within generation g** (full siblings are keyed on
the (mother, father) pair), so anything that stores per-family state across generations must key
it on (generation, label). Specs are subclasses of `core.spec.Spec` (`class Additive(Component,
kind="additive")`), which makes them frozen, keyword-only, validated dataclasses.

Unions without offspring keep their row (step and half-sibling paths run through them), and the
matching round is recorded because mate correlations are not pooled across rounds. Full siblings
share a `union`; maternal half siblings share `mother` but not `union`. The pedigree
*is* `Individuals.mother` / `.father`; `population/pedigree.py` builds traversal structures on it.

### 4.8 Trait values (`traits/values.py`)

```python
class TraitValues:
    """Per-individual values of every (trait, component), all generations, global index."""
    def get(self, trait: str, component: str | None = None, individuals=None) -> np.ndarray
        # component None -> the trait's observed value y; values are float64, NaN where undefined
    def set_generation(self, trait, component, generation_slice, values) -> None
    def traits(self) -> list[str];  def components(self, trait) -> list[str]
```

### 4.9 De novo mutation (`genome/mutation.py`)

`Population(mutation_rate=nu)` flips each transmitted allele with probability `nu`, independently
over gametes and sites (the psgw Gamete formation box: `G' = (1 - D) G + D (1 - G)`,
`D ~ Bernoulli(nu)`); `nu` is a scalar or one rate per site. The default is 0.

```python
@dataclass(frozen=True)
class Mutations:            # one generation's de novo mutations (CSR, gametes as in Transmission)
    offsets: np.ndarray     # (n_gametes+1,) int64
    sites: np.ndarray       # (K,) uint32, strictly increasing within a gamete

def draw_mutations(n_sites, n_gametes, rate, rng) -> Mutations
GenomeStore.add_generation(mother, father, rng, transmission=None, clone=None, mutations=None)
GenomeStore.mutations(g) -> Mutations | None
```

- **Draw.** Geometric gaps over the flattened (gamete, site) grid, which is exactly a Bernoulli
  draw per cell at a cost proportional to the number of mutations (per-site rates: candidates
  at the largest rate, each kept with probability `rate[site] / max(rate)`). Stream
  `("mutation", g)`. A per-cell Bernoulli draw was measured and rejected: about 0.75 ns per
  cell whatever the rate, 30 s per generation at 20,000 individuals and 200,000 sites, against
  0.16 s for the whole generation without mutation; the geometric draw costs about 30 ns per
  mutation (0.2 ms at `nu = 1e-8`, 0.25 s at `1e-3` there).
- **Representation.** A `Mosaic` may carry an optional flip set (`flip_offsets`, `flip_sites`):
  the sites where a haplotype carries the other allele than its founder segment. `compose`
  carries a parent's flips with the strand copied at each site and XORs the gamete's own
  mutations (numba, count and fill passes like the segments); decoding reads the founder
  alleles as before and then corrects the flipped sites only. A `DenseStore` XORs the
  mutations into its arrays; tracked-site bits (`track_sites`) get the new mutations XORed in
  after the splice. Segments, `origin` and IBD are unchanged: they stay by descent from the
  founders, so a mutated site is still IBD with the segment it descends from, and the A16
  self-test "equal origin implies equal allele" fails, as it should.
- **Cost.** The flip set of a haplotype holds the derived alleles it carries, about
  `nu * M * t` after `t` generations (until XOR saturation), against about 36 segments per
  generation per haplotype on a human map: flips are negligible for `nu * M` well below 36 and
  dominate mosaic memory above it, where a `DenseStore` may be the better store.
  Measured with `benchmarks/bench_population.py --mutation-rate nu --read-latest` (one thread,
  human-like map, rate 0 as the baseline; "read" decodes the latest generation at every site):

  | n, M | `nu` | meiosis per generation | full read of latest | peak RSS |
  |---|---|---|---|---|
  | 20k, 200k (5 gens) | 0 | 0.111 s | 6.34 s | 1.96 GB |
  | | 1e-8 | 0.113 s | 6.56 s | 1.96 GB |
  | | 1e-5 | 0.122 s | 7.13 s | 1.96 GB |
  | | 1e-4 | 0.173 s | 7.75 s | 2.01 GB |
  | | 1e-3 | 0.671 s | 13.4 s | 2.48 GB |
  | 200k, 100k (3 gens) | 0 | 1.71 s | 88.3 s | 9.70 GB |
  | | 1e-5 | 1.70 s | 93.4 s | 9.72 GB |
  | | 1e-4 | 2.15 s | 90.6 s | 9.73 GB |
  | 20k, 20k unlinked, dense | 0 | 4.61 s | 0.52 s | 2.77 GB |
  | | 1e-3 | 4.66 s | 0.51 s | 2.82 GB |

  Trait evaluation (tracked causal sites) is unchanged at every rate.
- **Rate 0.** Nothing is drawn (the stream is never requested), nothing is stored, `compose` is
  called as before, and the spec and saved files leave the field out: results are bit-identical
  to the simulator without mutation.
- **Limits and interactions.** A site-resolution `MosaicStore` does not take mutations;
  `Population` with a positive rate uses tick resolution where `"auto"` would pick site
  resolution (genotypes are identical at either). `p0` stays the founder model's latent
  frequency (D-0099); under mutation the expected frequency moves toward 1/2 as
  `1/2 + (p0 - 1/2)(1 - 2 nu)^t`, so `p0` is the generation-0 expectation. Causal sites drawn
  among founder-polymorphic sites (D-0102/D-0103) are drawn from the founders, so a site that a
  mutation makes polymorphic later is not a candidate. `untransmitted` and
  `transmitted_strands` describe the parent's alleles and strands (before the flip).
- **Verifier.** `capabilities(spec)` derives `mutation` from `population.mutation_rate`, so
  `No-mutation` and `No-recent-mutation` hold by construction at rate 0 and are violated at a
  positive rate.

## 5. Genome analyses that come from the representation **[sketch]**

- `genome/ibd.py`: IBD segments between two haplotypes (merge two segment lists, keep runs with
  equal founder), `ibd_sharing(pairs)` giving IBD0/1/2 proportions and total cM for arrays of
  individual pairs, and `ibd_kinship(individuals)` for a (sparse) realized kinship matrix. Lengths
  are exact in cM. This is IBD since the founders; founder-level background relatedness is in the
  alleles, not in these numbers.
- Local ancestry: `origin` composed with the founders' `deme` labels.
- Trio quantities: `untransmitted`, parental genotype sums, for within-family designs.

## 6. Founders and population structure **[contract]**

### 6.1 Founder generators (`founders/`)

```python
@dataclass
class Founders:
    haplotypes: FounderHaplotypes     # (2*n, M)
    deme: np.ndarray                  # (n,) int32 leaf-group index, 0 when unstructured
    deme_names: list[str]
    freq: np.ndarray                  # (M,) float64 reference allele frequencies (see below)
    attrs: dict[str, np.ndarray]      # optional per-founder columns (1-D each): "x", "y", "ancestry_<deme>", ...
    site_attrs: dict[str, np.ndarray] # optional per-site columns of length M, e.g. Copying's "switch_rate"

class FounderSpec(Spec):
    def generate(self, map: GenomeMap, rng) -> Founders
```

`freq` is the **reference frequency** `p0` used for centering and for effect-size calibration: the
founder model's latent (root ancestral) frequency, not the realized founder frequency (D-0099,
D-0101). For `Structured` and admixed founders it is the root frequency, not the mix of leaf
frequencies; `Copying` uses the panel's model frequency; `FromArrays` and `Coalescent` have only the
realized frequency. The realized founder frequency stays available as `Founders.realized_freq`.

- `founders.Independent(n, afs=...)`: sites in linkage equilibrium. `afs` is `("uniform", lo, hi)`
  (default `("uniform", 0.05, 0.95)`, the alpha's), `("beta", a, b)`, `("neutral", maf_min)` (density
  ∝ 1/x folded to minor allele frequency above `maf_min`), or an explicit `(M,)` array.
- `founders.Structured(tree, afs=...)`: a tree of groups. Each node has an `fst` relative to its
  parent; node frequencies are Balding-Nichols draws,
  `p_child ~ Beta(p(1-F)/F, (1-p)(1-F)/F)`, from the root spectrum `afs` down; each leaf has `n`
  founders drawn at its frequencies. Leaves are demes, numbered in depth-first order (except
  `grid`, below). Helpers:
  `Structured.islands(k, n, fst)`, `Structured.grid(nx, ny, n, fst_by_level)` (a quadtree over the
  grid, so nearby demes share more ancestry: structure from broad to fine in one spec; any
  `nx`, `ny`, by splitting each cell range in halves), and
  `admixture=` giving per-founder ancestry proportions over leaves for admixed founders.
- `founders.Copying(base, panel_size=64, switches_per_morgan=50.0)`: linkage disequilibrium
  without a coalescent. For each deme of `base` a panel of `panel_size` haplotypes is drawn from
  that deme's frequencies; each founder haplotype is a random mosaic of its deme's panel with
  Poisson switches on the tick axis. Needs a linked map.
- `founders.Coalescent(...)` (msprime; optional) and `founders.FromArrays(haplotypes, deme=None)`.

**As implemented** (`founders/`):
- Expected Hudson F_ST between leaves a and b with lowest common ancestor c is
  `(D(c→a) + D(c→b)) / 2`, `D(c→a) = 1 − ∏(1 − F_v)` over the nodes below c on the path to a. On
  a grid, demes first separated at level s have `F_ST(s) = 1 − ∏_{l≥s} (1 − fst_by_level[l])`.
  A grid has `ceil(log2(max(nx, ny)))` levels; elongated grids split only the long dimension
  until cells are roughly square.
- Admixed founders form one extra deme, `"admixed"`, after the leaf demes; each allele is drawn
  from the ancestry-weighted frequency, so there is no admixture LD in founders.
- `Copying`: within a deme `E[r²](d) = exp(−2ρd) / (P − 1)` for panel size P and switch rate ρ
  per Morgan; mean LD Score `≈ 1 + δ (1 − e^{−2ρW}) / (ρ (P − 1))` for δ sites per Morgan and a
  ±W window. `rate_variation` draws a lognormal multiplier per `region_cm` region, which is what
  makes LD Scores vary along the genome. `Copying.for_targets(base, map, mean_ld_score=...,
  r2_decay_cm=...)` solves for the parameters. Limitation: founder allele frequencies are
  multiples of 1/P, so realistic LD needs small panels and loses rare variants (a miscopy
  parameter that redraws alleles from the deme frequency would decouple the two; not built).
- `Coalescent` is declared but not implemented.
- Allele draws (`Independent`, `Structured`): allele 1 is drawn when a 32-bit uniform is below
  `floor(p · 2³²)`. The uniforms come in *stream blocks* of `_block_width(2n)` sites (a power of
  two from 4,096 down to 8 as `n` grows), each drawn row-major with `random_raw`; that layout
  fixes which uniform decides which allele, so it does not change. The work is scheduled in
  tiles: a slab of rows across a group of consecutive stream blocks (`_TILE_SITES` sites). Each
  block's slab is a contiguous piece of its stream, and one Numba pass
  (`founders/kernels.py:draw_bits`) thresholds, bit-packs, counts and stores the tile. With
  PCG64 or PCG64DXSM (numpy's default), a tile spans several blocks by reading each through a
  copy of the generator advanced to the block's start; other bit generators draw one block at a
  time. The cost per allele no longer grows with `n`, and the uniforms held at a time are
  bounded by `_SLAB_DRAWS` (1 MB).

### 6.2 Structure after the founders (`population/structure.py`)

```python
class Structure(Spec):
    sizes: tuple[int, ...]            # offspring per deme per generation (constant population size)
    migration: array (D, D) | None    # migration[k, l] = P(an individual born in k mates in l); rows sum to 1
    coords: array (D, 2) | None       # deme positions, for Field components and plots
    names: tuple[str, ...] | None
    @classmethod panmictic(n) | islands(k, n, m) | grid(nx, ny, n, m)   # stepping stone, nearest-neighbor rate m
```

**Grid numbering, everywhere:** deme `k = iy * nx + ix` (row-major) with coordinates `(ix, iy)`,
for both `founders.Structured.grid` and `Structure.grid`, so founder deme k and structure deme k
are the same place. `Structure.grid` sends `m/4` to each existing nearest neighbor; the share of
a missing neighbor (edges, corners) stays home, which keeps the matrix symmetric and doubly
stochastic.

Each generation: adults are assigned a mating deme by one multinomial draw from their birth
deme's migration row; mating happens within mating demes; a child's `deme` is the deme its
parents mated in; each deme produces exactly `sizes[k]` offspring. A deme with fewer than one
female and one male produces offspring from the pooled population and this is reported. Without a
`Structure`, the population is one deme of the founder count. Structure can be replaced between
`run()` calls (merging, splitting and admixing populations are changes of `sizes` and `migration`).

## 7. Traits **[contract]**

### 7.1 Specification

```python
arch = psg.Architecture()
arch.trait("edu",
    psg.Additive(var=0.4, n_causal=2000),                       # default name "additive"
    psg.ParentalGenetic(var=0.05),                               # "parental_genetic"
    psg.Transmission(source="edu", coef=0.15),                   # "transmission": parents' mean phenotype
    psg.Group(by="sibship", var=0.10),                           # "group_sibship"
    psg.Group(by="deme", var=0.05),                              # "group_deme"
    psg.Noise(var=0.30),                                         # "noise"
)
arch.trait("income", psg.Additive(var=0.2), psg.Causal(source="edu", coef=0.3), psg.Noise(var=0.6))
arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
arch.correlate("edu.additive", "income.additive", r=0.3)
```

Every component is a `Spec` with a `name` (defaulted as shown, the lowercase kind; unique within the trait, and never a registered variable or function name, which `complete` refuses). A trait's
latent value is the sum of its components in declaration order; its observed value `y` is the
latent value passed through the trait's `link` (`None`, or `Threshold(prevalence)` giving 0/1 with
the threshold fixed in the first generation evaluated). **Declaration order is evaluation order**:
within a generation a component may read any trait or component declared before it; across
generations it may read anything.

| component | value for individual i | parameters |
|---|---|---|
| `Additive` | Σ_j b_j (x_ij − 2 p0_j) over its causal sites | effect-size options below |
| `Dominance` | Σ_j d_j (1[x_ij = 1] − 2 p0_j (1 − p0_j)) | effect-size options |
| `ParentalGenetic` | Σ_j η_j (x_mother,j + x_father,j − 4 p0_j); `parent="both"|"mother"|"father"` | effect-size options |
| `Transmission` | `coef` × value of `source` in relatives: `relation="parents"` (mean; `reduce="sum"` optional), `"mother"`, `"father"` | `source` = `"trait"` or `"trait.component"`, `coef` |
| `Causal` | `coef` × `source` of the same individual (an earlier trait or component) | `source`, `coef` |
| `Covariate` | `coef` × an individual attribute column (`"sex"`, `"deme"`, any `attrs` key), optionally standardized | `attr`, `coef` |
| `Group` | one N(0, `var`) draw per group label, shared by its members | `by` = `"sibship"`, `"mother"`, `"father"`, `"deme"`, or an attribute name; `var` |
| `Field` | a smooth random function of deme coordinates (or a per-individual coordinate attribute), variance `var`, correlation length `scale` | `var`, `scale`, `on` |
| `Interaction` | `coef` × product of two standardized earlier components | `a`, `b`, `coef` |
| `Noise` | independent N(0, `var`) | `var` |

Rules:
- Genetic values are centered on the reference frequencies `p0`, so trait means are 0 in
  expectation in the founders and are free to drift afterwards.
- Family groups (`"sibship"`, `"mother"`, `"father"`) exist within one generation and get fresh
  draws every generation, from the stream `("group", trait, component, g)`. Persistent groups
  (`"deme"`, or an attribute) keep their value: a label's draw is made the first time the label is
  seen and stored, so a deme keeps its environment across generations. Draws are keyed by label,
  so they do not depend on evaluation order. Individuals with no label (−1) get 0.
- A component that needs parents evaluates to 0 for individuals without them (founders) and the
  engine records that this happened. Results that should not depend on that start-up use later
  generations.
- `pin=True` on any component with a `var` rescales it to exactly that variance (after centering)
  in every generation. This is the alpha's `force_var`. It is off by default everywhere; the truth
  report lists pinned components.
- `Group(..., corr_with="trait.component", r=...)` loads the group effect on the group mean of an
  earlier component (gene-environment correlation); the loading is solved in the first generation
  evaluated and then frozen.

**Effect sizes** (shared by `Additive`, `Dominance`, `ParentalGenetic`):
`var`, `n_causal` (count, or fraction in (0, 1]; default all sites), `alpha` (frequency dependence,
`Var(b_j) ∝ [2 p0_j (1 − p0_j)]^alpha`; default −1, the alpha's standardized-scale model),
`dist` (`"normal"`, `"laplace"`, `"equal"`, `"equal_symmetric"`, or
`("mixture", weights, variances)`), `sites` (candidate sites: a boolean mask or index array, for
annotation-specific architectures), `maf_min` (causal sites need reference MAF above it; default
0), `effects` (explicit per-allele effects, bypassing the draw), and
`calibrate`: `"genic"` (default: scale so that Σ_j h p0_j (1 − p0_j) b_j² = `var`, with h = 2, or 4
for a two-parent sum; the variance under random mating and linkage equilibrium), `"realized"`
(variance of the component in the founders equals `var` exactly), or `"none"` (keep the draw:
Σ b² varies around its expectation).
`arch.correlate(a, b, r)` makes the two components share their causal sites and draws their
effects jointly with correlation `r` on the standardized scale; several pairwise calls build one
correlation matrix (checked positive semi-definite).

**As implemented** (`traits/`), where the text above left room:
- A correlated set shares one causal set. `n_causal`, `sites` and `maf_min` are unified field by
  field: a member at the default inherits another member's value, two different explicit values
  raise. `dist` must be the same and one of normal, laplace or a mixture (drawn as scale mixtures
  with one scale per site, so the correlation is exactly r); `alpha`, `var` and `calibrate` may
  differ. The correlation matrix is checked for positive semi-definiteness at construction, load
  and realize, not at each `correlate` call.
- References: a bare name is a trait's observed value; a component is `trait.component`. A
  `Transmission` may reference a trait declared later (it reads the previous generation).
- Founders get 0 for parental components and for family groups, recorded in
  `realized.diagnostics[g]`. A missing parent is left out of a parents' mean.
- `Group(corr_with=..., r=...)`: `u = λ(m_k − μ0) + τ z_k` with `r` the correlation between the
  group effect and the group mean of the reference; λ, τ, μ0 are frozen in the first generation
  where group means vary.
- `Interaction` and `Covariate(standardize=True)` freeze their mean and SD in the first
  generation with positive variance. Frozen parameters live in `realized.frozen` (plain JSON).
- `Dominance` uses genic weight `H(1−H)` with `H = 2 p0 (1 − p0)`. `Field` has correlation
  `exp(−d² / (2 scale²))` from 256 random Fourier features.
- `n_causal`: an int is a count, a float in (0, 1] a fraction of candidate sites; candidates
  need reference MAF > `maf_min`, so monomorphic sites are never causal.
- A thresholded trait stores its latent value as component `"liability"`.

### 7.2 Realization and evaluation (`traits/engine.py`)

```python
class Architecture:                       # the spec: traits, components, correlations; to_dict/from_dict
    def realize(self, map, founders: Founders, streams) -> RealizedArchitecture

class RealizedArchitecture:               # sampled parameters; the simulator's "truth" about effects
    def effects(self, trait, component) -> tuple[np.ndarray, np.ndarray]   # (sites int64, per-allele float64)
    def sites(self) -> np.ndarray                                          # union of all causal sites
    def evaluate(self, ctx: TraitContext, values: TraitValues) -> None     # fill one generation

class TraitContext:                       # built by Population for one generation
    generation: int
    individuals: np.ndarray               # (n,) global indices of this generation
    table: Individuals
    values: TraitValues
    streams: Streams
    p0: np.ndarray                        # (M,) reference frequencies
    def genotypes(self, sites) -> np.ndarray          # (n, m) uint8, decoded once and cached
    def parental_genotypes(self, sites, parent) -> np.ndarray   # (n, m); rows of founders are 0, with has_parents mask
    has_parents: np.ndarray               # (n,) bool
```

The engine decodes the union of causal sites once per generation (for the individuals and, when
needed, for their parents, whose genotypes are looked up by index rather than decoded twice).
Genetic values accumulate in float64 over blocks of sites.

### 7.3 Truth (`traits/truth.py`)

For a set of individuals: the covariance matrix of all components of a trait (and across traits),
the per-allele effects, the genic variance `Σ 2 p (1 − p) b²` at current frequencies and at `p0`,
and derived ratios (each variance share, `Var(A)/Var(y)`, the correlation between mates, between
any class of relatives). Returned as a plain `Truth` record with `to_dict()`.

As implemented, the common questions are one attribute away (pair keys in either order):
`g` is the genetic value of the individual's own genotype (D-0038): the components that are
functions of the own genotype only (`Additive`, `Dominance`, and a gene-by-gene `Interaction`),
plus `coef` × the same of every `Causal` source, recursively; parental genetic and transmission
components act through relatives, so they sit in `e = latent - g`. `g_add` is its additive part.
`t.h2[trait]` = Var(g_add)/Var(latent) (narrow sense), `t.H2` = Var(g)/Var(latent) (broad
sense), `t.var_A`, `t.var_g`, `t.var_D`; `t.h2_direct`; `t.var_A_direct`; `t.genic["trait.additive"]` at `p0` (and at
current frequencies with `current_freq=True`); `t.rg[a, b]` realized and `t.rg_genic`;
`t.share[...]` and `t.cov_share[..., ...]` as fractions of Var(latent), summing to 1 per trait;
`t.relatives[class][label]` given a pedigree; `t.pinned`. Variances use ddof 0.

## 8. Mating **[contract]**

```python
mating = psg.Mating(
    assortment=psg.Assortment(on="edu", r=0.4),     # or on={"edu": 1.0, "height": 0.5};
                                                    # female_on= / male_on= for cross-trait assortment;
                                                    # source may be "trait.component" (e.g. "edu.additive")
    partners=psg.Partners.monogamous(),             # or Partners(q=[1, .16, .03]) / Partners.from_pmf / Partners.preset("uk_1970")
    offspring=psg.Offspring.equal(),                # or .poisson(), .pmf(f), .preset("uk_1970"), fertility=("trait", coef)
    avoid_relatives=None,                           # or a degree: 1 = no parent-offspring or sibling pairs, 2 = also half sibs, ...
)
```

The algorithm is the alpha's, kept exactly (its decisions D-0005 and D-0006): mate values are a
standardized index of the chosen traits; pairs form in rounds; in each round females are ranked by
their index and males by `r × index + noise` with noise variance `1 − r²` (fresh noise per round),
and paired by rank; `Partners.q[k]` is the fraction re-entering round k+1, drawn from the people
whose previous union was kept so that the number of mates follows `q` (`Mating` revision 2; the
released `uk_1900_1970` versions keep revision 1, which drew every round from all adults and
standardized the index over both sexes pooled; audit batch 5 #4, #19); constraints (no repeat
pair, no cycle in the mate graph when `forbid_cycles`, no relatives closer than `avoid_relatives`)
are repaired by swapping within a window of neighbors, else the pair is dropped and reported.
Offspring counts are drawn per pair from the offspring model and repaired to the exact deme size;
`Offspring.equal()` under monogamy gives every pair the same count. Sex is assigned at birth,
exactly half male per deme (random, independent of parents). With a `Structure`, all of this runs
within each mating deme. The fitted UK presets (`"uk_1970"`: the partner survival curve and the
offspring pmf derived in `notebooks/archive/alpha/fit_uk_mating.ipynb`) ship with their derivation in the
docstring.

As implemented (`mating/`): `Mating` also has `forbid_cycles` (default true) and `repair_window`
(default 32 rank positions, fixed). `Offspring` kinds are `equal`, `poisson` and `pmf`; fertility
weights scale each pair's expected count before the draw; `pmf(f, retarget=True)` tilts `f` to the
mean the deme's quota forces so that the repair only absorbs noise. `avoid_relatives=d` forbids
pairs with pedigree kinship ≥ 2^-(d+1), measured against a base generation ceil(d/2) generations
above the adults. Round sizes are `q[k] × min(n_f, n_m)`, stochastically rounded, so small demes
are unbiased. `Assortment(standardize="population"|"deme")`; its docstring gives the realized
correlation for each when deme means differ. Demes that cannot form a pair are pooled (their
unions get `union_deme = -1`), every deme still produces exactly its quota, and the event is in
`diagnostics["pooled"]`. Streams: `("migration", g)`, `("mating", g, deme)`, `("sex", g, deme)`,
with deme key D for a pooled group; `ctx.generation` is the offspring generation's index.
`MatingResult` holds the union rows (`union_mother`, `union_father`, `union_round`,
`union_deme`), the per-offspring arrays (`mother`, `father`, `union`, `sex`, `deme`),
`diagnostics`, and `append_to(individuals, unions)`.

```python
class Mating(Spec):
    def pair(self, ctx: MatingContext) -> MatingResult
class MatingContext:      # parents' global indices, their sex and mating deme, values, pedigree access, streams, deme sizes
class MatingResult:       # union rows (mother, father, round), per-offspring (mother, father, union row, sex, deme), diagnostics
```

## 9. The `Population` orchestrator **[contract]**

```python
pop = psg.Population(
    genome=psg.GenomeMap.human_like(n_sites=200_000),
    founders=psg.founders.Structured.grid(8, 8, n=500, fst_by_level=[0.02, 0.005, 0.001]),
    traits=arch, mating=mating, structure=psg.Structure.grid(8, 8, n=500, m=0.05),
    seed=1, storage="auto",
)
pop.run(generations=6)                         # per-run overrides: pop.run(2, mating=..., structure=...)
cohort = pop.cohort(generations=[-2, -1])
```

State: `pop.map`, `pop.founders`, `pop.individuals`, `pop.unions`, `pop.genome` (a `GenomeStore`),
`pop.values` (`TraitValues`), `pop.architecture` (realized), `pop.streams`, `pop.pedigree` (lazy),
`pop.log` (per-generation diagnostics from mating and the trait engine, plus user recorders).
Construction creates generation 0 from the founders and evaluates the traits on it. Each `run`
step, in this order: (1) migration and mating read the parents' current trait values; (2)
`genome.add_generation`; (3) `individuals.append`, `unions.append`; (4) trait evaluation; (5)
recorders. Streams used: `("founders")`, `("effects")`, `("migration", g)`, `("mating", g)`,
`("sex", g)`, `("meiosis", g)`, `("trait", g)` plus per-component keys.
`pop.add_trait(...)` after the fact evaluates the new trait on every generation whose genotypes
are still available, oldest first. `Population.from_spec(dict)` / `pop.spec()` round-trip the full
configuration. `pop.save(path)` / `Population.load(path)` write explicit arrays and a JSON
manifest (section 3), never pickles.

As implemented (`simulation/population.py`):

- Signature: `Population(genome, founders, traits=None, mating=None, structure=None, seed=None,
  storage="auto", storage_options=None, deme_map=None, keep_genotypes=None)`; `founders` is a
  `FounderSpec` (or its dict) or drawn `Founders`; specs may be given as dicts. `pop.map` is the
  `GenomeMap` passed as `genome=`; `pop.genome` is the store (the constructor keeps `genome=`). `pop.run(generations, *, mating=None,
  structure=None, deme_map=None, recorders=None)` returns `pop`; a new mating model or structure
  stays in force for later runs. Recorders are `fn(pop, g)` (a callable, a list, or a dict by
  name), their results go to `pop.log[g]["recorders"]`, and they are not part of the spec.
- Founders get sexes exactly half male per founder deme (stream `("sex", 0, deme)`); founder
  attributes (`x`, `y`, `ancestry_<deme>`) become `Individuals.attrs`. Offspring get `x`, `y` from
  the coordinates of the structure that made them, and `ancestry_*` as their parents' mean
  (expected global ancestry).
- Order per generation: migration and mating; `genome.add_generation(mother, father,
  streams.get("meiosis", g))`; `MatingResult.append_to(individuals, unions)` plus offspring
  attributes; trait evaluation (`TraitContext(..., coords=)`, the coordinates of the structure in
  force when the generation was born); recorders. `pop.log[g]` holds `migration` (migrant counts per
  deme), `mating` (the `MatingResult` diagnostics), `traits` (the engine's diagnostics for `g`),
  `recorders`, `timing` per stage, `structure` and `deme_map`; `log[0]["inferred_structure"]` is
  the structure inferred from the founders (or None).
- Streams: `("founders")`, `("sex", 0, deme)`, `("migration", g)`, `("deme_map", g)`,
  `("mating", g, deme)`, `("sex", g, deme)`, `("meiosis", g)`, and the trait engine's
  per-component streams (`"effects:<t.c>"`, `"noise:<t.c>"`, `"group:<t.c>"`, ... in 7.2), which
  replace the single `("trait", g)` listed above.
- **Structured founders without a structure keep their demes** (coordinator ruling,
  task-20261130-065148): when the founders have several demes and `structure=None`, the
  population infers `Structure(sizes=<founders per deme>, migration=None, names=<founder deme
  names>, coords=<per-deme mean of the founders' x, y when every deme has them>)`, recorded in
  `log[0]["inferred_structure"]` (the spec keeps `structure: null`, so it is inferred again).
  Admixed founders are a deme like any other. Founders in one deme and no structure make one deme
  of constant size. Pooling is explicit: `structure=Structure.panmictic(n), deme_map=0`.
- **Deme numbering and names.** Demes carry over to a structure **by index only when the
  numbers of demes agree** (at construction: the founders' `deme_names`, including
  `Structured`'s extra `"admixed"` deme; later: the structure that made the latest generation)
  **and, where both sides carry names, the names agree in order** (founders always carry names;
  a structure does when `names` is set, as every preset sets it: `Structure.panmictic` and
  `islands` name demes `"deme<k>"`, `grid` `"x<ix>y<iy>"`, exactly as the founder generators; a
  structure without names reports `"deme<k>"` from `deme_names` but is not checked). A name
  mismatch is an error that prints both lists. Otherwise, or to override the name check,
  `deme_map=` is required (a clear error says so): an int array of new deme indices
  (merge, renumber, embed), an int (everyone to one deme), or a `(D_old, D_new)` row-stochastic
  array (split; each adult drawn independently, stream `("deme_map", g)`). The map renumbers the
  adults' birth demes for the first generation of the run (`MatingContext.from_tables(birth_deme=)`);
  children are born in the new numbering. Deme-indexed state follows the index: a persistent
  `Group(by="deme")` draw belongs to deme index k under any structure.
- `add_trait(name, *components, link=None, correlate=())` realizes the trait from its own streams
  (`RealizedArchitecture.add_trait`, which carries frozen parameters and group draws over and
  checks the existing effects are unchanged) and evaluates only it (`evaluate(..., traits=)`) on
  every generation with genotypes (and parents' genotypes if it has parental genetic
  components); skipped generations stay NaN and are listed in `log[-1]["added_traits"]`. Values
  equal those of declaring the trait at construction when it does not drive mating. Correlations
  may only join the new trait's own components.
- `pop.spec()` is plain JSON, the complete population spec of `study.PopulationSpec` (schema
  `psgs.population/1`, integration design section 2): the map, the founder spec, the initial
  architecture, mating, structure and `deme_map`, the resolved seed, storage, a `schedule` of the
  `run` calls (a phase's mating, structure or `deme_map` replaces the one in force) and the
  `added_traits` with the number of phases run before each; `Population.from_spec` replays it
  exactly. Founders given as
  arrays cannot be described (`SpecError`; use `founders.FromArrays`).
- Other state: `pop.seed`, `pop.n` (individuals over every generation) and `pop.n_latest` (the latest generation), `pop.generation`, `pop.n_generations`, `pop.p0`,
  `pop.coords(g)`, `pop.schedule`, `pop.added_traits`, `pop.founder_spec`; `pop.truth(individuals=None, trait=None,
  relatives=(), current_freq=False)`; `pop.cohort(generation=-1 | generations=[...] | idx=...)`.
- **Genotype retention is visible** (ruling): `keep_genotypes=None` is the store's default (mosaic:
  everything; dense: the latest 2 generations), an int keeps the latest that many, `"all"` keeps
  everything; it is in the spec and conflicts with `storage_options["keep_last"]` (dense) or
  `["mosaic_cache"]` (mosaic) given at the same time. A mosaic store keeps every transmission
  record, so every generation stays decodable; there an int sets `mosaic_cache` (how many recent
  generations' composed mosaics are cached). `pop.genotypes_available()` lists the decodable
  generations, and `pop.require_genotypes(individuals, what)` raises a `MissingDataError` naming
  the dropped generations and `keep_genotypes`; a cohort's `genotypes`/`view`,
  `truth(current_freq=True)` raise it, `Cohort.with_parents` and `add_trait` log it.
- Everything needed to resume is plain arrays (tables, founder haplotypes, transmission records,
  values, coordinates) and JSON (spec, history, log, `realized.frozen`); persistent group draws
  are recomputable from their streams.

**Persistence and export, as implemented** (`io/`). `pop.save(path)` writes the state, not a
replay (only the founders can be a recipe, see below): a directory with `manifest.json` (versions, seed, spec, encoded state, and the dtype, shape
and SHA-256 of every array), `log.json`, and `.npz` files for the map, the packed founders, the
tables, every generation's transmission records (plus packed haplotypes for the generations a
dense store still holds), trait values and the realized architecture. `Population.load(path)`
reads it back with no mating, no trait evaluation and no random draws; because streams are a pure
function of seed, name and key, a loaded population continues `run()` exactly as the original
would. Nothing is pickled.
**Founders as a recipe** (D-0098): `pop.save(path, founders="auto")` (default) does not write the
founder alleles when the founder spec is `Independent`, `Structured` or `Copying`; the manifest
holds the spec, seed, stream key, the recipe-format and founder-stream versions
(`founders.base.FOUNDER_STREAM_VERSION`, bumped whenever a spec would draw different alleles
from the same seed) and a fingerprint of a fixed sample of the alleles. `load` regenerates the
alleles (on demand when `storage_options` has `lazy_founders`, or `lazy_founders=` forces it),
checks the fingerprint, demes, frequencies and attributes, and raises `FounderRecipeError` on a
version it does not have or any mismatch; it never regenerates different alleles silently.
`founders="alleles"` writes the alleles in full (archives, other tools; always used for
`FromArrays` founders). A test fails if orchestrator state is added without updating
save/load. Exports share one ID scheme (`IID = <prefix><global index>`, FID by sibship):
`write_plink` (PLINK 1 `.bed/.bim/.fam`, streamed; by default a parent is named in the `.fam`
only if it is also exported, because PLINK otherwise treats everyone as a non-founder),
`write_pgen` (PLINK 2 `.pgen/.pvar/.psam` through the optional `pgenlib`, extra `export`; ALT = the
counted allele `A`, REF = `C`, so `--freq` and `--score` follow `A` while `--glm` needs `omit-ref` and
`--export A` needs `--export-allele <prefix>.counted.tsv`, the counted-allele file it also writes
(site id and `A`, no header; one per file set in a bundle too); exact invocations in
`io/plink2.py`), `write_phenotypes`, `write_covariates`, `write_grm`, and `export_bundle(cohort, path)` writing
genotypes per chromosome (`genotype_format="pgen"` by default, `"bed"` or `"both"`), `samples.tsv`, `phenotype.tsv`, `components.tsv`, `variants.tsv` (with
true per-allele effects), `ibd_pairs.tsv` (realized IBD, pedigree kinship and relationship
labels), `truth.json` and `bundle.json`.

**Release-like exports** (`export/`). `io` writes the simulator's own conventions; `export`
writes what a real data release looks like, so code meant for a biobank server can be tested on
simulated data first. `export_cohort(cohort, root, layout, seed=...)` runs the outputs of a
`Layout` (a JSON round-trippable spec: path templates, `IdScheme`, `VariantScheme`,
`Missingness`, `MissingCodes`) through writers, functions marked with `@writer(name, kind=...,
sex=..., chromosome=..., truth=...)` and found through the lazy `BUILTIN` table or a
`"module:function"` reference. Writers get an `ExportContext`: random UKB-style ids, withdrawn
placeholders, sexes with injected unknowns, pedigree-consistent synthetic birth years, variant
ids and random REF/ALT letters (ALT = the simulator's `A`), genotype blocks with missing calls
drawn per variant (identical in every genotype format), the pair and segment row helpers, and
named random streams, so an export is a pure function of cohort, layout and seed. Sex coding is
explicit per output (`PLINK_SEX` 1/2/0, `UKB_SEX` 1/0 with unknown as the missing value); an
unknown sex is never written as a valid code. Global indices, simulated effects and other truth
go to a sidecar directory outside the release tree (`<root>.truth`: `export.json`,
`samples.tsv`, `variants.tsv`, and truth tables of writers). Built in: `plink1`, `plink2`,
`table` (phenotype/covariate tables, e.g. a UKB-style CSV keyed by `eid`), `pedigree`,
`sample_list`, and the relatedness evidence: `king.kin0` (KING's moment estimators on the
released genotypes), `king.seg` and `king.segments` (KING `--ibdseg` tables from the exact
segments), `hapibd.ibd` and `ibd.segments` (segment files), with `relatives.truth` (true pair
types `u{u}v{v}a{a}` with labels, and the true pedigree) and an `evidence_profile.json` in the
sidecar recording each evidence file's thresholds and inclusion rule.

**Biobank presets** (`export/presets.py`, full notes in `docs/architecture/export_presets.md`).
`preset("ukb_like" | "aou_like" | "finngen_like" | "estonia_like", **options)` returns a `Layout`
built from public documentation of that biobank's release formats (`export_cohort` also takes the
name); `conventions(name)` lists every convention with its status (`public`, `h2est`, or
`placeholder` = unverified), and an export's manifest records them. `ukb_like` (PLINK 1 calls with
UK Biobank's file names and one shared `.fam`, an `eid` CSV in showcase column naming with sex
1/0, a sample-QC file, a KING relatedness file) and `aou_like` (OMOP `person` and `measurement`
CSVs with concept-id sex codings, PLINK 1 `chr:pos:ref:alt` genotypes, a pc_relate-style
relatedness table) are tested; `finngen_like` and `estonia_like` are stubs, nearly all placeholder.
Each preset has a reference year for age (UK Biobank-like 2010); `age_hook` is the extension point
for per-individual ages at measurement (`export/ages.py`), not implemented beyond the hook.

**Birth years and sampling designs.** `population.assign_birth_years(pop, BirthYearModel())`
draws birth years jointly over the pedigree (union centers, sex-specific parental intervals,
sibling spacing; calibrated so the realized gaps equal the model's) into the attribute
`birth_year`, which the exporter uses. `cohort.sample_cohort(pop, SamplingDesign)` recruits a
cohort by birth window and fraction, with optional enrichment of first-degree relatives; presets
`sparse_window`, `sparse_all_ages`, `dense`. `cohort.relatedness` gives the same evidence in
memory: all-pairs exact IBD segments, IBD1/IBD2 runs, pair summaries, KING statistics and true
pair types.
`BirthYearModel(method="forward")` is an additive option: years drawn generation by generation
(a child's deviation from its generation's mean is `s` times the sum of its parents' deviations
plus spacing noise), which flattens the regression of a child's gap on its parent's year from
slope about -0.55 (joint draw) to about -0.39 with the same calibrated gaps; `lineage_weight`
sets `s` (slope `s - 1`) at the price of wider gaps. Slope 0 for both parents needs partners
matched by age, i.e. years drawn while the pedigree is built:
`Population(birth_years=BirthYearModel(method="forward"))` (opt-in) draws the founders' years
at construction and each generation's as it is born, and mating reads the adults' age as the
named source `"age"` of `MatingContext.values_of` (`MatingContext(sources=...)`), so
`Mating(assortment=Assortment(r, on="age"))`, or a composite `on={"edu": 1, "age": 1}`, matches
partners by age. With mates' age deviations correlated `r` the gap slope is `s (1 + r) - 1` and
the within-generation variance is stationary only while `2 s^2 (1 + r) < 1`, so `s` is solved each
generation from the realized `r` (keeping the gap and sibling spreads at a stationary spread
`V`); a slope near 0 then comes with a wide spread, `V = (gap variance) / (2 |slope|)` (about
21 years SD at `r = 0.9`, slope about -0.04): exact slope 0 (a child is its parent plus an
independent gap) would add the gap variance every generation. The sexes' mean difference and
the mean gap are pinned and the sibling spread calibrated per generation; `pop.log[g]
["birth_years"]` records `r`, `s` and the spreads.
*Realism of age matching (20k individuals, 8 generations, checked 2026-12-02).* Two spreads come
out wide. (i) The within-generation spread is fixed by the slope `b` in any stationary pedigree of
discrete generations: `Var(gap) = 2 V |b|`, so `V = Var(gap) / (2 |b|)` (SD about 22 years at
`b = -0.04` with the default gap SD 6.1); it is the price of a slope near 0, not a parameter
choice. (ii) Couples' age differences have SD about `2 * sd_interval` whatever `r` (9.8 years at the
default, against 4-6 in real cohorts). The existing knobs trade it against the parent-child gap
spread `sqrt(sd_interval^2 + sd_spacing^2)`: `sd_interval=3.0`, `r=0.9` gives couples SD 5.8, gap
SD 4.5, sibling SD 4.95, slope -0.067, within-generation SD 12.8; `sd_interval=3.5` gives 6.8,
4.9, 4.95, -0.056, 15.0; `lineage_weight=0.5`, `r=0.9` gives 6.1, 4.7, 4.95, -0.062, 13.5. No
setting has both a realistic couple spread and the default gap spread, so there is no preset.
The clean fix would be a union-level interval term (a couple-shared offset of the children's
center, independent of the parents' years): in the slope-to-0 limit the interval variance splits
as `sd_interval^2 = u^2 + D^2 / 4` (`D` the couples' SD), so `u` about 4.3 years gives couples SD
5 with gap SD 6.1 and sibling SD 4.95.

*Couple term (built, opt-in).* `BirthYearModel(method="forward", couple_sd=u)` adds a noise `w ~
N(0, u^2)` shared by each couple to the children's center (carried into the children's deviations,
so descendants inherit it); `sd_interval` stays the total interval spread, and `u` is taken out of
what the lineage must explain. `BirthYearModel.realistic_couples()` is the preset (`u = 4.3`).
Realized (20k individuals, 10 generations, age-matched mating), off to on: `r=0.9` couple SD
9.74 to 4.01, gap SD 6.01 to 5.98, sibling SD 4.95 to 4.95, slope -0.041 to -0.236,
within-generation SD 21.6 to 8.8; `r=0.8` couple SD 9.74 to 5.38, gap SD 6.01 to 6.20, slope
-0.082 to -0.283, within-generation SD 15.3 to 8.4 (flat over the generations in every case).
The identity `Var(gap) = 2 V |slope|` with couple variance `2 (1 - r) V` forces the trade: a
couple SD of 5 and gap SD 6.1 imply `|slope| = 1.49 (1 - r)`, so a slope near 0 and a couple SD
of 5 together need `r` near 0.97. Under random mating (`assign_birth_years` after a run) a large
`u` is infeasible and the calibration does not converge.

## 10. Cohorts and analysis **[contract]**

```python
class Cohort:
    pop: Population;  idx: np.ndarray           # (n,) int64 global indices, in cohort order
    def phenotype(self, trait, component=None) -> np.ndarray
    def attr(self, name) -> np.ndarray
    genotypes: GenotypeView
    def subset(self, which) / sample(self, n, rng=None) / where(self, mask)
    def ascertain(self, prob, rng=None) -> "Cohort"        # prob: (n,) selection probabilities or a callable of the cohort
    def unrelated(self, max_kinship=0.05) -> "Cohort"      # by pedigree kinship
    def pairs(self, kind) -> np.ndarray                    # (n_pairs, 2) positions in the cohort; kinds as in population/relations.py
    def with_parents(self) -> tuple["Cohort", np.ndarray, np.ndarray]   # trio designs
    def truth(self, trait=None) -> Truth

pop.cohort(generation=-1) | pop.cohort(generations=[...]) | pop.cohort(idx=array)

class GenotypeView:
    n: int; m: int; individuals: np.ndarray; sites: np.ndarray; map: GenomeMap (subset to sites)
    freq: np.ndarray                                  # (m,) in-sample allele frequency, computed once by streaming
    def dosages(self, sites=None) -> np.ndarray       # (n, m') uint8, materialized
    def blocks(self, block_size=None, *, standardize=True, dtype=np.float32, by_chromosome=False)
        # yields (site_slice, (n, w) array); standardized = (x − 2p)/sqrt(2p(1−p)) with in-sample p,
        # monomorphic columns set to 0
    def matvec(self, v) / rmatvec(self, u)            # X v and Xᵀ u on the standardized matrix, streaming
    def subset(self, individuals=None, sites=None) -> "GenotypeView"
    def packed_bed(self) -> np.ndarray                # (m, ceil(n/4)) uint8, PLINK .bed 2-bit layout,
                                                      # allele "A" as A1; built by streaming
```

Analysis functions take a `GenotypeView` (or a cohort) and return plain records:

```python
grm(view, *, alpha=-1.0, loco=False, dtype=np.float64) -> GRM   # K = X Xᵀ / m (alpha = −1), (n, n)
gwas(view, y, *, covariates=None, design="population") -> SumStats   # designs: "population", "sib_difference", "trio"
ld_blocks(view, *, block_cm=1.0 | boundaries=...) -> LDBlocks            # dense within-block correlation matrices
pca(view, k=10, method="auto", backend="falconer") -> PCAResult
ibd_kinship(cohort) / pedigree_kinship(cohort) -> sparse matrix          # exact realized and expected relatedness

GRM:       K (n, n), n_sites, individuals, label
SumStats:  site (m,), chrom, pos_bp, beta, se, z, n (per site), freq, design, trait, a1/a2 conventions
LDScores:  site, l2 (m,) or (m, n_annot), annot_names, m_total, m_common (5-50% MAF count), window_cm, n_ref
LDBlocks:  site (m,), freq (m,) panel allele frequencies, blocks: list of (slice into site, (w, w) float32 r), n_ref
```

The records live in `cohort/records.py` with `subset`, `intersect(*records)` on the site index,
`save`/`load` (`.npz`), `GRM.to_gcta` / `from_gcta` and `SumStats.to_ldsc`.

Conventions: effect allele is allele 1 (the allele counted by the dosage), named `"A"`, with other
allele `"C"`, and site names `"s{index}"`, wherever a file format or Falconer needs strings.

As implemented (`cohort/cohort.py`): `Cohort(pop, idx)` requires distinct indices. Beyond the
list above: `n`, `generations`, `view(sites)`, `family(by="sibship"|"mother"|"father")` (dense
labels, -1 without both parents), `design(covariates, pcs=0)` (an array, or names: `"deme"` and
`"generation"` become indicators, other attributes and `"trait"`/`"trait.component"` numeric
columns; constant columns dropped), `rdr_grms()`. `sample(n, rng=None, *, seed=None)` /
`ascertain(prob, rng=None, *, seed=None)` default to the streams `("cohort:sample", n, k)` /
`("cohort:ascertain", n)`: reproducible, and repeated calls without `seed` or `rng` return the
same draw (stated in both docstrings); `seed=` gives `numpy.random.default_rng(seed)`. `unrelated(max_kinship=0.05, base_generation="auto")` is min-degree greedy on the sparse
pedigree kinship matrix, tracing kinship only `ceil((1 - log2 max_kinship) / 2)` generations above
the cohort (`None` for exact). `with_parents()` keeps members whose two parents still have
genotypes. `gwas(trait, component=None, design=..., covariates=None, pcs=0, sites=None)`:
`"sib_difference"` gets full-sibship labels from the pedigree, `"trio"` the members with parents
and their parents' views. `gwas` runs Falconer's kernel on
the packed genotypes (a trio analysis packs each distinct individual once; Falconer is required,
a missing install raises `OptionalDependencyError`); the numpy pass it agrees with to about 1e-13
lives in `tests/helpers/native_reference.py` as a reference. `ld_scores` is Falconer's, with its
(LDSC's) convention: sites without a score (monomorphic) are left out and `m_common` counts
MAF > 5% computed as Falconer does. `ibd_kinship()` needs a mosaic store;
`pedigree_kinship(base_generation=None)`. `cohort.grm.rdr_grms(view, mother, father)` builds
`R_oo`, `R_pp`, `R_op` (labels `o`, `p`, `op`) by streaming, with in-sample binomial
standardization (offspring `p_o`, parents `p_par = mean(g)/4`, `Z_p` of variance 2), each with
unit expected diagonal, so the components are `Var(g_o)`, `Var(g_par)` and `2 Cov(g_o, g_par)`.

**Falconer for the relationship matrices and PCA.** `grm` (with `loco=True`), `rdr_grms`,
`rdr_grms_from_sums` and `dgrm` always use Falconer's `grm.build`, `grm.rdr` and `grm.dgrm` on the
packed genotypes (`n_threads=` for its kernel and BLAS; no `backend=` argument, and a missing
Falconer raises `OptionalDependencyError`; the numpy implementations are test references in
`tests/helpers/native_reference.py`). `grm_partition` and `pca` still take
`backend="falconer"` (the default), `"native"` or `"auto"`. The matrices agree with the
numpy ones to single-precision rounding (a few 1e-7 for matrices of unit scale), and the exact
PCA to about 1e-14 (eigenvalues, vectors with signs, loadings, trace). Details worth knowing:
the psgs records keep dense `(n, n)` matrices, so each Falconer result (a packed float32 triangle)
is expanded to the requested `dtype` one matrix at a time; `dgrm` always passes `method`
explicitly (Falconer's own default is `"between_chroms"`, psgs's `"genome_wide"`), applies its closed form
to a precomputed `grm=` when one is given, and its `"between_chroms"` construction
does not grow with the number of chromosomes (one n x n x n product per chromosome in the numpy reference);
the randomized `pca` is Falconer's block Krylov method with a residual stop (`tol=1e-4`,
`max_iter=50`), which recovers the within-group components that the native range finder with four
power iterations leaves a few percent off (`oversample=` and `n_iter=` are native-only);
with `loco=True` Falconer lists only chromosomes
with a polymorphic site.

**PCA plots.** `cohort.plot_pca(color_by=None, *, pcs=(1, 2), ...)` (also `PCAResult.plot(color)`
and `plotting.plot_pca(pca, color)`) scatters principal-component scores with matplotlib and returns
the `Figure`. `color_by` is `"generation"` (ordered groups, sequential colors), `"subpopulation"`
(`"deme"`), `"family"` (a random few sibships in color, the rest grey), `"sex"`, any other attribute,
a trait or component (`"y"`, `"y.additive"`, continuous, colorbar) or an `(n,)` array; `pcs` is a
pair or a list of pairs (one panel each); axes carry the share of the genotype variance each
component explains. Plotting lives in `popstatgensim/plotting/` and imports matplotlib only when called.

As implemented (wave 3c, measurement and family tools; plain records with `to_dict()`, `table()`
and a readable `str()`):

- `cohort/measure.py`: `mate_correlations(pop, trait, generation=-1 | individuals=...,
  values=("y", "g"))` per matching round and pooled (from `Unions`, childless unions
  included); `segregation_variance` = `Var(g_o - (g_m + g_f)/2)`; `am_quantities` (the alpha's
  `measure_am_quantities`: `V_A = Var(g)`, `V_Y`, `h2`, `V_E = Var(y - g)`,
  `h2_cov_free`, `corr_g_e`, mate `rho_y`/`rho_g` of the mating that produced the generation,
  `var_seg`, parent moments, genic `V_A` at `p0` and at current frequencies, `M_e`,
  `sum_beta2_a` from the maternal-paternal allele covariance at the causal sites, drift against
  `p0`); `compare_to_theory(measured, base=...)` (seven `theory.am` equations, including the
  exact forms, at measured inputs); `compare_trajectory` (against `am_trajectory`); and
  `relative_covariance(cohort, trait, kinds, values=("y", "g"), theory=None)`: per class,
  pairs, simulated covariance and correlation (double-entry for symmetric classes) next to
  `theory.relatives.predicted_cov` at measured `V_A`, `V_Y`, `rho_y`, `rho_g` (class signatures
  in `CLASS_SIGNATURES`): pooled over the cohort for every class but mates, whose inputs come
  from the mates' own generation and matings (`inputs["mates"]`; pooled inputs biased that
  row's predicted-to-measured ratio to about 1.04, `docs/validation_report.md` section 3);
  `inputs["generations"]` and the printed header say which generations each input was measured
  on. Value labels are `"y"`, `"g"`, component names, or
  `"trait.component"`. Every genetic quantity is on the trait's own scale (fixed per-allele
  effects, centered on `p0`); standardized effects use `p0`.
- `cohort/impute.py`: `impute_parental(cohort, "sibs" | "freq" | "pcs" | "truth" | callable)` returns
  `ParentalImputation` (imputed `x_mother + x_father`, `(n, m)`) scored by `matrix_error`
  against the true parents where they still have genotypes. It also records, per member,
  `theta_perp` (how much the imputation knows about the parents beyond the member's own genotype;
  NaN when the method does not report it) and `source` (the method that imputed it).
  `Cohort.rdr_grms(imputed=imputation)` builds the RDR matrices from the imputed sums
  (`cohort.grm.rdr_grms_from_sums`) and, as Falconer's own RDR path does, leaves out the members
  with `theta_perp < min_theta_perp` (default 0.01 since D-0137, `None` keeps everyone; falconer's
  `rdr_information` decides, `fam_impute/methods/rdr.md` explains and calibrates it). The count
  left out, by method, goes to the log and to `imputation.diagnostics["rdr_filter"]`; members with
  no `theta_perp` are kept. `freq` and `pcs` have `theta_perp = 0`, so the rule leaves all of them
  out (RDR on frequency-imputed parents is not identified). `"truth"` is the stage-5 truth
  plug-in: the true parental sums of the members whose parents have genotypes (NaN rows for the
  others), `theta_perp = 1` (`TRUTH_THETA_PERP`; per parent `Omega~ = I - J/4`, `TRUTH_OMEGA`)
  and zero error, so any analysis that takes an imputation runs on the true parents through the
  same code.
  `greml` / `he` with `components="rdr"` take `imputed=` (and `min_theta_perp=`) and route through
  that same call (`estimators._cohort.rdr_matrices`), so a simulated analysis fits RDR exactly as a
  real-data one does; the result reports the probands left out (`messages[0]`,
  `diagnostics["rdr"]`). An `rdr` GRM record in a study takes `imputed` (a method name or
  `{method, ...options}`) and `min_theta_perp` the same way. Shared-module status for RDR:
  - *Shared (called, not reimplemented):* the matrices (`falconer.grm.rdr` on true parents or
    imputed sums), the information rule (`falconer.fam_impute.rdr_information`), the family
    imputers (`falconer:<key>`), the PCs (`falconer.pca`), the REML and HE fits
    (`falconer.greml.fit`, `falconer.he.fit`), and the RDR fit itself: `greml` / `he` with
    `components="rdr"` alone, and the `estimator.greml` / `estimator.he` quantities on an `rdr`
    record, go through `estimators.rdr`, a thin wrapper of `falconer.rdr.fit` (PCs passed apart
    from the other covariates, their variance returned to the totals; results add
    `v_direct`, `v_nondirect`, `h2_direct`, `h2_nondirect` and, with PCs, `pc_var`, `pc_var_raw`
    and, with both PC sets, `pc_direct`, `pc_parental`, `pc_cross`, `pc_total`, `pc_seg_*`;
    `cohort_truth` fills `v_direct`, `h2_direct` and, when nothing else is non-direct,
    `v_nondirect`, `h2_nondirect`, never the PC parts). Which PCs: `pc_set` (decision D-0083),
    default `"both"` (the parents' PCs as `pcs`, the probands' own as `direct_pcs`), or
    `"parental"` / `"proband"` alone; the parental PCs are `falconer.rdr.parental_pcs` of the true
    or imputed parental sums on one `falconer.pca` of the members used (`estimators._cohort.rdr_pcs`).
  - *Still duplicated in popstatgensim:* (1) the NumPy reference RDR matrices, now only in
    `tests/helpers/native_reference.py` as the independent check (no library fallback); (2) the number 0.01 (`RDR_MIN_THETA_PERP`, 0.02 before D-0137, a test keeps it equal
    to Falconer's); (3) the built-in imputers `sibs`, `freq` and `pcs` with their hand-set
    `theta_perp` (0 or unknown), which Falconer's `lin_eq2`, `uaf_pop` and `uaf_pc` cover with
    Falconer's own `theta_perp`; (4) the simulator-side truth of the RDR components
    (`cohort_truth`), which Falconer's benchmarks (`fam_impute/bench/vs_popstatgensim.py`,
    `pc_downstream.py`) re-derive from a simulated population rather than read.
  - *Proposal:* read the default threshold from Falconer when it is installed (one constant,
    popstatgensim keeps a literal only as the fallback); retire `freq`/`pcs` as separate code by
    routing them to `falconer:uaf_pop` / `falconer:uaf_pc` and keep `sibs` as the cheap native
    baseline; keep the native matrices as a tested reference only (no new features there); have
    Falconer's benchmarks take the RDR truth from popstatgensim instead of recomputing it. (The
    delegation of the fit to `falconer.rdr.fit` is done, above.)
- Effective sample sizes (N_eff; decision D-0084, the fam_impute note `neff_design.md` sections
  6 and 9, P-1). One implementation, `falconer.fam_impute.neff`: popstatgensim does no N_eff
  arithmetic, `estimators/_neff.py` only picks the inputs and names the outputs. Unit:
  trio-equivalents (a trio counts 1), with Tan et al.'s unrelated-GWAS unit as a secondary
  column; headline values at sibling residual correlation `r = 0`; genome-wide summaries are the
  median (leading) and the harmonic mean over sites.
  - GWAS (`cohort/gwas.py`): `gwas_arrays` returns `sigma2` (each site's residual variance) and,
    when Falconer's `fam_impute.neff` is installed (`neff=None`; `True` requires it, `False`
    skips it), per-site columns: `"population"` `neff_pop`; `"sib_difference"` `neff_dir`,
    `neff_dir_pred` (the sib-difference value), `neff_dir_tan`; `"trio"` `neff_dir`, `neff_ntc`
    (the parental effect is the average non-transmitted coefficient), `neff_pop` (direct +
    parental), `neff_dir_pred` (pooled Model 1 with every offspring's `theta_perp = 1`, i.e. `N`),
    `neff_dir_tan`. Realized columns use `neff_from_se` with the site's own `sigma2`, so they
    measure the design. `neff_summary` (one per trait) has the medians and harmonic means, the
    a-priori values, the realized/predicted ratio and a QC flag when it is off by more than 10%,
    and the log line; `gwas` writes that line to the `popstatgensim.cohort.gwas` logger, e.g.
    `gwas y (trio): N_eff (trio units) direct 88 [pred 90] NTC 89 population 82; per proband 0.977;
    median over 60 sites, harmonic mean direct 86; realized/predicted 0.977`. `TrioSumStats`
    carries the five columns and `neff_summary`. When Falconer's family GWAS reports these
    columns itself (NEFF-3), they are to be passed through.
  - RDR (`estimators.rdr`): `rdr(..., theta_perp=)` (per individual) adds
    `diagnostics["neff"]`, the N_eff of each component under the null (`v_p`, `v_o`, `c` =
    `var[op]`; two or three components), and one line in `messages`, e.g. `N_eff (trio units,
    null) v_p 367 v_o 458 c 394; N 609, Theta 367, per proband 0.603 (a priori from theta_perp)`.
    `greml` / `he` with `components="rdr"` pass the `theta_perp` of the members used: 1 each with
    true parents, the imputation's own with `imputed=` (`estimators._cohort.rdr_theta_perp`). A
    member without a `theta_perp` (`"sibs"`), or with a negative one, makes it unavailable, with
    the reason. Once `falconer.rdr.fit` reports its own N_eff (NEFF-4), `_neff._fitted` passes it
    through.
  - In measurement records (simmgr's `simmgr.neff/1` finds the block at `provenance.neff`).
    `estimator.greml` / `estimator.he` on an `rdr` record fit with the same `theta_perp`
    (`rdr_theta_perp` of the record's members and its imputation) and every row of the fit
    carries `diagnostics["neff"]` as `provenance["neff"]`. `estimator.gwas_neff` (record
    `sumstats`) gives one row per sumstats record and trait, `n_eff[dir](<trait>)` (`[pop]` for
    a population GWAS), valued at the median over sites of the realized direct (population)
    N_eff, with the whole `neff_summary` in `provenance["neff"]`. `SumStats.neff_summary` (set by
    `cohort.gwas` for the population and sib-difference designs; `TrioSumStats` has its own) is
    kept in the `.npz`. A summary is plain JSON: a number that is not finite (the ratio of a
    population GWAS, which has no a-priori value) is `null` (`_neff.json_safe`), also for the
    RDR block when it reaches a row.
- `cohort/grm.py`: `dgrm(view, method="genome_wide" | "between_chroms")`, the alpha's
  `get_DGRM`: the assortative-mating *disequilibrium* relationship matrix (not dominance), from
  the in-sample binomially standardized GRM.
- `traits.Truth` gains `effects_A[trait] = (sites, b)` (per-allele effects of `g`) and
  `p0`; `traits/pgs.py: simulate_pgs_weights(truth, trait, r2= | n=)` returns a
  `PolygenicScore` of noisy per-allele weights (Daetwyler, genic `h2`).
- `Cohort` forwards: `relative_covariance`, `mate_correlations`, `segregation_variance`,
  `am_quantities`, `impute_parental`, `dgrm`, `eo_am`.

## 11. Estimators **[contract]**

Falconer is used through an in-memory API added on our branch `psg-integration`
(`falconer.greml`, `falconer.he`, `falconer.ldsc`, `falconer.prscs`; see
`docs/psg_integration_survey.md` in that repository). It is an optional dependency, installed editable from the local checkout, imported
inside the wrapper functions. The wrappers own exactly three things: converting popstatgensim
records to the arrays and conventions each Falconer tool expects, converting Falconer's result into
an `EstimateResult`, and attaching the simulator's truth. They contain no numerics.

```python
class Estimate(NamedTuple):                       # Falconer's falconer.results.Estimate, field for field
    name: str; estimate: float; se: float         # name = estimate_name(param, label, traits)
    param: str; label: str | None; traits: tuple  # "h2", "snp", ()  ->  "h2[snp]"

estimate_name(param, label=None, traits=()) -> str  # param[label](t1,t2): label in brackets, traits
                                                  # in parentheses, each only when present

@dataclass
class EstimateResult:
    method: str                                   # "greml", "ldsc_h2", "ldsc_rg", "prscs", "he", ...
    params: dict[str, tuple[float, float]]        # display name -> (estimate, standard error; NaN if none);
                                                  # the constructor also takes a list of Estimate rows
    diagnostics: dict                             # convergence, likelihood, jackknife blocks, ...
    timing: dict[str, float]
    messages: list[str]                           # what the tool would have printed
    versions: dict[str, str]                      # popstatgensim, falconer (git describe), numpy
    truth: dict[str, float] | None                # same names as params, where the simulator knows them
    raw: object | None                            # the Falconer result record (not serialized)
    def table(self) -> list[Estimate]             # the rows, parts and all
    def get(self, param, label=None, traits=()) -> Estimate   # look up by parts (KeyError if absent)
    def to_dict(self) -> dict                     # flat and JSON-safe, for simmgr logs; labeled names
                                                  # also store their param, label and traits
    def compare(self) -> list[tuple[str, float, float, float, float]]   # name, estimate, se, truth, z
```

Names are Falconer's (`falconer.results`): a quantity (`var`, `h2`, `rg`, `phi`, ...), the
user-facing component it refers to in brackets, and the traits in parentheses: `var[snp]`,
`var_e`, `h2[o]`, `rg[snp](edu,income)`, `phi[chr1]`. A label is always bracketed, so any string
is a legal GRM, annotation or LD-panel label and none can collide with the plain names (`var_e`,
`rg_g`, `h2_liab`); code looks estimates up with `get(param, label, traits)` rather than by
building or parsing names. Wrappers take the rows straight from Falconer's `table()`.

```python
greml(y, grms, *, covariates=None, names=None, n_threads=None, **options) -> EstimateResult
    # y: (n,) or (n, T); grms: a GRM or a list of GRM records (aligned to y). Parameters: "var[<name>]",
    # "var_e", "h2[<name>]" (share of total), "h2", "beta[<covariate>]"; for T > 1 each with its
    # trait(s) in parentheses, plus "cov[<name>](t1,t2)" and "rg[<name>](t1,t2)", "rg_e", "rg_g".
greml(cohort, trait, components=("snp",), ...)    # convenience: builds the GRMs. Components: "snp",
    # "ibd" (realized, from the mosaic), "pedigree" (expected), and the family design "rdr"
    # (offspring, parental and cross GRMs, which needs parents in the population).
GremlSession(grm).fit(y)                          # one GRM, many phenotypes or replicates: one
                                                  # eigendecomposition, O(n²) per fit

ld_scores(view, *, window_cm=1.0, annot=None, n_threads=None) -> LDScores
ldsc_h2(sumstats, ld, *, intercept=None, n_blocks=200, ...) -> EstimateResult     # "h2", "intercept", "ratio", "h2[<annot>]", ...
ldsc_rg(sumstats_1, sumstats_2, ld, ...) -> EstimateResult                         # "rg", "gencov", "gencov_intercept", "h2_1", "h2_2"

prscs(sumstats, ld_blocks, *, phi=None, n_iter=1000, n_burnin=500, seed=None, n_threads=None) -> PolygenicScore
PolygenicScore:  site (m,), weights (m,) per allele, method, info
    def score(self, view_or_cohort) -> np.ndarray
    def evaluate(self, cohort, trait) -> EstimateResult   # "r2_phenotype", "r2_genetic" (against the true genetic value)

he(y, grms, *, covariates=None) -> EstimateResult         # Haseman-Elston regression (falconer.he.fit)
eo_am(cohort_or_view, weights, *, adjust_pcs=0, even_against_odd=True, trait=None) -> EstimateResult
    # wave 3c: even/odd-chromosome PGS correlation ("theta"); chromosome number = index + 1,
    # every site its own chromosome on an unlinked map; truth "theta" = Corr of g's parts
```

Conventions the wrappers enforce (each is tested against a direct computation):
- genotypes go to Falconer as PLINK-packed 2-bit arrays built by `GenotypeView.packed_bed()`
  (SNP-major, `(m, ceil(n/4))` uint8; the dosage counts allele `"A"`, written as A1);
- summary statistics, LD Scores and LD blocks from the same `GenotypeView` site order are aligned
  by construction, so the wrappers call Falconer's aligned-array entry points and never join on
  names; when two records cover different site sets they are intersected on the `site` index;
- LD Score windows are exact (`chunk=1`), `M` is the number of sites in the reference view, and
  `M_5_50` is passed when the user asks for the common-variant convention;
- GREML gets an intercept by default and GRMs as dense float arrays; indefinite components (the
  RDR cross term) are passed to a solver that supports them.

As implemented: `greml` defaults to Falconer's direct solver (exact traces, deterministic fits;
pass `solver="chol"` for large n) in Falconer's single precision, with `double=True` reachable:
on the package's test fits (one, two and the three RDR components) single and double precision
agree to 2e-6 relative in every estimate and standard error and to about 1e-5 in
log-likelihood; double is worth its cost for ill-conditioned covariances (h2 near 1,
near-duplicate individuals, nearly collinear GRMs) and for likelihood-ratio tests between close
nested fits. GRM labels and trait names go to Falconer (`grm_names=`, `traits=`) and come back
in the names (`var[<label>]`, `h2[<label>]`, `rg[<label>](t,u)`, ...); enrichment is reported
only for a `GRMSet` of a SNP partition given with SNP counts. `GremlSession` reports the
average-information standard errors `greml` does. `he` wraps `falconer.he.fit`, ported from this
package: an exact sandwich standard error by default (the block jackknife overestimated it by
about 28% in calibration and remains as `se="jackknife"`); GRMs are held in single precision, so
it matches a double-precision computation to about six digits. `ld_scores` makes one Falconer call
with the chromosome of every site, and the regressions pass `warn_small=False`. `prscs` uses the
median N when it varies across sites and offers `by_chromosome=True` (labels `chr<c>`: `phi[chr1]`);
`PolygenicScore.evaluate` works on arrays as well as cohorts.

Two caveats documented on the LDSC wrappers, both measured in tests. (1) A simulation without
structure, relatives or ascertainment has a true intercept of 1, so `intercept=1.0` is the right
choice there; the free fit is identified only through the variation of LD Scores along the genome
and is biased downward on small genomes. (2) When two GWAS share individuals, the genetic
covariance intercept is the phenotypic correlation times `N_s / sqrt(N1 N2)`, so fixing it at 0
is right only for disjoint samples.

`estimators/registry.py` holds `register(name, fn, requires=...)` and `available()`; an entry says
which records an estimator consumes (`"grm"`, `"sumstats"`, `"ld_scores"`, `"ld_blocks"`,
`"genotypes"`, `"phenotype"`), which is what lets later estimators (fine-mapping, colocalization,
TWAS, MAGMA) plug in without changing the data layer: section 10's four records are the
contracts Falconer's whole suite needs.

As implemented (wave 3a): `greml(cohort, trait, components=("snp",), covariates=None, pcs=0,
truth=None, ...)` and `he(cohort, trait, ...)` build the matrices from a cohort: `"snp"`
(`cohort.grm()`), `"ibd"` (`2 x` exact kinship since the founders), `"pedigree"` (`2 x`
pedigree kinship tracing `depth=` generations of ancestry above the cohort's earliest generation,
default 3, which captures every relationship of kinship >= 1/64; relatedness through older
ancestors is treated as zero, so the matrix stays sparse in deep pedigrees), `"rdr"` (labels `o`, `p`, `op`; restricted to members with parents, which
then applies to every matrix, with a message). `truth=None` fills only unambiguous truths, for a
trait without a link: one of snp/ibd/pedigree alone gives `var[<label>] = Var(g)` and
`h2[<label>] = h2 = Var(g)/Var(y)` (whatever else the trait has: the gap is the bias under
study); several give only `h2`; `rdr` alone gives `var[o] = Var(g)` and, when every parental
effect is a `ParentalGenetic` on both parents (no `Transmission`), `var[p] = Var(P)`,
`var[op] = 2 Cov(g, P)`, each also as `h2[<label>]`, and the totals of the RDR fit (`v_direct`,
and `v_nondirect` when nothing else is non-direct). `var_e` is never filled.
`truth=False` omits the truth; a dict is used as given. Rules in `estimators/_cohort.py`.

Public API (`popstatgensim/__init__.py`): names load lazily on first use (PEP 562), so
`import popstatgensim` takes milliseconds and imports neither numba nor any optional dependency;
the first use of a name imports its subpackage (all of them, numba kernels included, about half a
second with a warm cache). Root names: `Population`, `Cohort`, `GenomeMap`, `Structure`,
`Pedigree`, `Streams`, `Architecture`, `Trait`, `Threshold`, `Truth`, the ten trait components,
`Mating`, `Assortment`, `Partners`, `Offspring`, `EstimateResult`, the error classes, and the
subpackages `core`, `genome`, `founders`, `population`, `mating`, `traits`, `simulation`,
`cohort`, `estimators`, `theory`. The component `psg.Transmission` is the trait component; the
transmission record is `psg.genome.Transmission`.

## 12. Differences from the alpha

Deliberate changes (section numbers refer to `docs/archive/alpha_inventory.md`):

- **Variance forcing is opt-in.** The alpha rescaled noise, random effects and `var=` fixed effects
  to an exact variance every generation by default (1.6). In the beta every component is
  structural unless `pin=True`.
- **Genetic values are centered** on the reference frequencies (the alpha used raw dosages, 1.2).
- **Effect sizes** gain a frequency-dependence exponent, more distributions, annotation
  restriction, and joint draws across traits (the alpha only correlated direct with parental
  effects within one trait). The default (`alpha = -1`, genic calibration) matches the alpha's
  standardized-scale draw in expectation, but uses binomial reference variances `2 p0 (1 - p0)`
  rather than observed column SDs, and one per-allele effect vector for the whole population
  rather than one per subpopulation (2.11).
- **Group effects** replace kernel random effects. A label's draw is stored, which reproduces the
  alpha's stable subpopulation effect (its fixed-seed behavior, 1.5) by design rather than by
  reseeding. Dense N x N kernels (`K`, `Z A Z'`, the continuous similarity kernel) are dropped
  from the simulation loop; `Field` covers smooth structure-linked environment.
- **History is one table.** All generations live in one pedigree with complete transmission
  records. `keep_past_generations`, the `past` chain and `flatten_generations` disappear; a
  multi-generation analysis is a cohort over several generations. Mating relations are rows of
  `Unions`, not attributes of the parent generation.
- **Assortment** works on an index of several traits and across traits; relative avoidance is
  wired into the simulator (unreachable in the alpha, 2.4); the UK presets ship in the package.
- **Structure** is demes with migration inside one population. `SuperPopulation` (independent
  populations, split, join, admix by pooling) becomes changes of the structure between runs.
- **Linkage** is a genetic map in centimorgans with Poisson crossovers, not per-site switch
  probabilities; chromosomes are explicit, not inferred from a 0.5 sentinel.
- **Mutation** is the alpha's symmetric flip, now `Population(mutation_rate=...)` (section
  4.9; default 0, as in the alpha), carried exactly through mosaics and IBD.
- **Dropped:** genotype-level selection coefficients (fertility may depend on a trait);
  unrelated-offspring generations (`related_offspring=False`); non-diploid ploidy; pickling; the
  package's own REML and its C accelerator (Falconer's GREML replaces them).
