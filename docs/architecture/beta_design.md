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

Not goals for the beta: mutation, non-diploid genomes, overlapping generations, selection as a
first-class model (fertility may depend on traits through the mating model, which is enough for
most uses). The alpha's behaviours are listed in `alpha_inventory.md`; anything dropped is named in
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
  population/   individuals.py, pedigree.py, relatives.py, structure.py (demes, migration, space)
  mating/       mate choice, assortment, fertility, presets
  traits/       architecture.py, components/, effects.py, engine.py, truth.py
  simulation/   population.py (the `Population` orchestrator), history and retention
  cohort/       cohort.py (who is sampled), genotypes.py (GenotypeView), grm.py, gwas.py, ld.py,
                pca.py, sumstats.py
  estimators/   result.py, registry.py, greml.py, ldsc.py, prscs.py, he.py (native)
  theory/       closed-form expectations (AM equilibrium, relative covariances)
  io/           save/load (arrays + JSON manifest), PLINK, GCTA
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
    def from_arrays(cls, chrom, pos_bp, pos_cm, chrom_cm=None) -> "GenomeMap"
    def subset(self, sites) -> "GenomeMap"      # same tick axis, fewer sites
```

**The tick axis.** All chromosomes are laid end to end on one integer axis of type `uint32`.
`ticks_per_morgan = floor((2**31) / max(morgans, tiny))` capped at `2**26`, so any genome fits and
one tick is about a base pair for a human-sized map. Chromosome `c` occupies
`[chrom_ticks[c], chrom_ticks[c+1])`. A site's tick is its chromosome's start plus
`round(pos_cm / 100 * ticks_per_morgan)`, clipped inside the chromosome. A crossover *at* tick `x`
means the gamete switches strand for all positions `>= x`. Integer positions make every comparison
exact and halve the storage of a float64 axis. For an unlinked map the tick axis is unused.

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

Model: on each chromosome the number of crossovers is Poisson with mean equal to its length in
Morgans, positions uniform on the chromosome's ticks (no interference; sex-averaged map). At every
chromosome boundary except the first the strand switches with probability 1/2 (independent
assortment), recorded as a switch at the boundary tick. Coincident switches cancel in pairs, so the
stored list is strictly increasing. `start` is Bernoulli(1/2).

For an unlinked map the record is instead a packed bit matrix:

```python
@dataclass(frozen=True)
class UnlinkedTransmission:
    strand_bits: np.ndarray   # (n_gametes, ceil(M/8)) uint8, np.packbits of the strand per site
def draw_unlinked_transmission(n_sites: int, n_gametes: int, rng) -> UnlinkedTransmission
```

Gamete `2*j` of a generation's record is the maternal gamete of offspring `j`, gamete `2*j+1` the
paternal one.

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
  from the nearest cached generation, never lost. Decoding is a numba kernel that, per block of
  sites, gathers founder alleles segment by segment; memory is O(n × block), never O(n × M).
- **`DenseStore`** keeps `(n, 2, M)` uint8 haplotypes per generation and applies the same records
  by segment copies (linked) or by strand bits (unlinked). `retain` actually frees old
  generations' arrays; by default it keeps the last 2 (parents are needed for parental-genotype
  components). With `track_origin=True` it also carries `(n, 2, M)` int32 founder ids.

**The invariant that tests the genome layer.** For a linked map, a `MosaicStore` and a `DenseStore`
built from the same founders and fed the same `Transmission` objects return identical
`haplotypes()` for every individual and site set. `add_generation` therefore accepts an optional
`transmission=` argument (bypassing the draw) for tests.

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
    n_offspring: np.ndarray          # (u,) int32
```

Full siblings share a `union`; maternal half siblings share `mother` but not `union`. The pedigree
*is* `Individuals.mother` / `.father`; `population/pedigree.py` builds traversal structures on it.

### 4.8 Trait values (`traits/engine.py`, storage part)

```python
class TraitValues:
    """Per-individual values of every (trait, component), all generations, global index."""
    def get(self, trait: str, component: str | None = None, individuals=None) -> np.ndarray
        # component None -> the trait's observed value y; values are float64, NaN where undefined
    def set_generation(self, trait, component, generation_slice, values) -> None
    def traits(self) -> list[str];  def components(self, trait) -> list[str]
```

## 5. Genome analyses that come from the representation **[sketch]**

- `genome/ibd.py`: IBD segments between two haplotypes (merge two segment lists, keep runs with
  equal founder), `ibd_sharing(pairs)` giving IBD0/1/2 proportions and total cM for arrays of
  individual pairs, and `ibd_kinship(individuals)` for a (sparse) realized kinship matrix. Lengths
  are exact in cM. This is IBD since the founders; founder-level background relatedness is in the
  alleles, not in these numbers.
- Local ancestry: `origin` composed with the founders' `deme` labels.
- Trio quantities: `untransmitted`, parental genotype sums, for within-family designs.

## 6. Founders and population structure **[sketch]**

A founder generator returns `(FounderHaplotypes, labels)` given a `GenomeMap`, a count and an rng.

- `independent`: sites in linkage equilibrium, frequencies from a chosen spectrum (uniform on an
  interval, beta, or the neutral 1/x spectrum above a minimum MAF).
- `structured`: a tree of groups with an F_ST on every branch (Balding-Nichols at each level), so
  one spec covers two continents, regions within them and villages within regions. Admixed
  founders are drawn with individual ancestry proportions.
- `copying`: LD without a coalescent dependency. Founder haplotypes are random mosaics of a small
  panel of ancestral haplotypes, with a switch rate per Morgan, reusing the mosaic machinery. LD
  decays with genetic distance; the panel size sets its strength.
- `coalescent` (optional, msprime): realistic LD and frequency spectrum, with a demographic model.
- `from_plink` / arrays: real or externally simulated haplotypes.

Structure after the founders lives in `population/structure.py`: demes with sizes and optional
coordinates, a migration matrix or a dispersal kernel applied each generation, and mating
restricted within demes or by distance. Environment that tracks structure is a trait component
(section 7), not part of the structure model.

## 7. Traits **[sketch, to be finalized against the alpha inventory]**

An `Architecture` holds traits; a trait is an ordered set of named components plus an optional
link (identity, or liability threshold with a prevalence). Components:

| component | value for individual i | parameters fixed at |
|---|---|---|
| `Additive` | Σ_j β_j x_ij over its causal sites | founders |
| `Dominance` | Σ_j d_j 1[x_ij = 1] (centered) | founders |
| `ParentalGenetic` | Σ_j η_j (x_mother + x_father) or one parent | founders |
| `Transmission` | coefficient × a value of a relative (parents' mean, mother, father, spouse, sibling mean) of this or another trait | structural |
| `Causal` | coefficient × another trait or component of the same individual | structural |
| `Group` | a draw shared within a group: sibship, mother, household, deme, any attribute | structural |
| `Field` | a smooth function of position or a per-deme mean, optionally spatially correlated | structural |
| `Interaction` | product of two components (G×E, G×G at the component level) | structural |
| `Noise` | independent N(0, var) | structural |

- **Effect sizes** come from an `EffectSizes` spec: number or fraction of causal sites, frequency
  dependence `Var(β_j) ∝ [2p_j(1-p_j)]^α`, a distribution (normal, point-normal, mixture of
  normals, Laplace, equal), optional annotation enrichment, and joint draws across components for
  genetic correlation between traits and between direct and parental effects.
- **Calibration** happens once, on the founders: the user gives a component's variance and says
  whether that means the genic variance (linkage equilibrium, `Σ 2p(1-p)β²`) or the realized
  variance in the founders. After that the per-allele effects are frozen. Under assortative mating
  the genetic variance then grows by itself, which is the point. A component can opt in to
  `pin=True`, which rescales it to its target every generation (the alpha's `force_var`), and is
  flagged as non-structural in the truth report.
- **Evaluation**: each generation the engine sorts components by their within-generation
  dependencies and evaluates them through a `TraitContext` that exposes genotypes at requested
  sites (decoded once and cached), parents' and other relatives' values, individual columns and a
  named rng. Components that need parents are undefined (NaN → treated as 0 in the sum, and
  reported) for founders; the idiom is burn-in generations, which cohorts exclude by default.
- **Truth** (`traits/truth.py`): for any cohort, the realized covariance matrix of components, the
  true per-allele effects, and the standard derived quantities (genic and realized additive
  variance, direct and population effect variances, the correlation between mates, between
  relatives of each class). This is what estimator results are compared against.

## 8. Mating **[sketch, to be finalized against the alpha inventory]**

`MatingModel.pair(context, rng) -> (Unions rows, mother/father index per offspring)`. Composable
parts: who can mate with whom (deme, distance, relative exclusion), how pairs form (random, or
assortment on a weighted index of several traits with a target mate correlation, by noisy rank
matching), how many partners (rounds of re-pairing for non-monogamy), and how many offspring each
union gets (a pmf over family size, or fertility depending on a trait). The alpha's fitted UK
family-structure presets carry over.

## 9. The `Population` orchestrator **[sketch]**

```python
pop = psg.Population(
    genome=psg.GenomeMap.human_like(n_sites=200_000),
    founders=psg.founders.structured(n=20_000, groups=..., fst=...),
    traits=arch, mating=mating, structure=structure, seed=1,
)
pop.run(generations=6, burn_in=3)
cohort = pop.cohort(generations=[-2, -1])
```

Per generation: mating produces unions and parent indices; the genome store records transmissions;
structure assigns demes and positions; the trait engine evaluates every trait; recorders (small
user callables) log per-generation summaries. `Population` holds `individuals`, `unions`,
`genome`, `values`, `architecture` (realized), and `streams`. It can also be built declaratively:
`psg.Population.from_spec(dict)`.

## 10. Cohorts and analysis **[sketch]**

A `Cohort` is a set of global indices plus a reference to the population: a generation, several
generations, a random or ascertained sample (selection probability may depend on traits, which
models participation bias), unrelated individuals, or family designs (sibships, trios, relative
pairs of a named class). It provides phenotypes, covariates, the sub-pedigree, relative pairs, and
a `GenotypeView`: block iteration over raw or standardized genotypes, with optional
residualization on covariates, never materializing more than a block unless asked. GRMs (any
frequency weighting, any site subset, leave-one-chromosome-out), GWAS (population, sibling
difference, trio designs, all closed form on blocks), LD (windowed correlations, LD scores, block
LD matrices) and PCA (randomized or exact) are functions of a `GenotypeView`.

## 11. Estimators **[sketch, to be finalized against the Falconer survey]**

`psg.estimators.<name>(...)` are thin wrappers that take cohorts or the intermediate objects above
(`GRM`, `SumStats`, `LDScores`, `LDBlocks`), call an in-memory Python API added to Falconer on
our `psg-integration` branch, and return an `EstimateResult`: a table of named parameters with
estimates and standard errors, method diagnostics (convergence, likelihood, block jackknife),
timings, the versions used, `to_dict()` for JSON logs, and `compare(truth)`. A small registry
lets new estimators declare what inputs they need, so pipelines (`cohort → gwas → ldsc`) can be
assembled by name. First three: GREML (one or several GRMs, including the relatedness-disequilibrium
family designs), LD Score regression (heritability, intercept, genetic correlation, partitioned),
PRS-CS (weights → `PolygenicScore`, evaluated against true genetic values). Native and tiny:
Haseman-Elston regression.

## 12. Differences from the alpha **[to be completed from the inventory]**

- Per-generation variance forcing is opt-in (`pin=True`), not the default.
- Mutation is dropped.
- History is complete by default (all generations in one pedigree) instead of a `past` chain of
  population copies; `flatten_generations` becomes choosing a cohort.
- REML is Falconer's; the alpha's own REML and its C accelerator are removed.
- Persistence is explicit files, not pickles.
