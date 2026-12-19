# Shortcut founders: generator D (nested label panels)

Code: `src/popstatgensim/founders/shortcut.py` (calibration, labels, haplotypes, the `Shortcut`
founder spec), `src/popstatgensim/founders/_shortcut_kernels.py` (compiled, counter-based chunk
processes), `founders/source.py` (`ShortcutFounders`), `genome/store.py`
(`GenomeStore.ibd_mosaics`), `analysis/founder_ibd.py` (the pair-chain densities). Tests:
`tests/founders/test_shortcut.py`, `tests/profiles/test_structured_founders.py`. Validation gate:
`validation/shortcut_founders_gate.py`.

Design and prototype: [M52-peeling]'s stream, thesisMgr
`notes/fam_impute/ibd_bands_theory/deffreml.pdf` section 8 ("Background IBD before the hand-off",
subsection "Shortcut founders") and `checks/shortcut_proto.py`. Decisions: D-0208 (a few regions,
shortcut founders), D-0212 (generator D approved, with a validation gate against msprime),
D-0213 (p0 is the model frequency, D-0101's rule).

## Glossary

- **Hand-off**: the generation where the founders are drawn; the forward run-in of `R`
  generations follows it.
- **Background IBD**: IBD whose common ancestor is older than the founders. The pedigree cannot
  produce it; the founders must carry it.
- **Region**: one deme of the founders (`RegionalHistory`); K regions with population shares `s_r`.
- **Depth**: generations above the hand-off, `tau`.
- **Level**: one depth bin of generator D; level 0 is the founder haplotypes, level `J` the top.
- **Panel**: the haplotypes of one level (per region, or pooled over regions).
- **Chunk**: a stretch of a level-`(l-1)` haplotype that copies one level-`l` panel haplotype.
- **Label**: a founder haplotype's level-`J` ancestor at a position. Two founder haplotypes are
  IBD where their labels agree.
- **Label mosaic**: a founder haplotype's labels along the genome (pieces of constant label).
- **Pair chain**: the probabilities that a pair of lineages has not met yet and sits in regions
  `(r', s')`, for each starting pair `(r, s)`; exact for the model.
- **f_rs(tau)**: the coalescence density of a region-r and a region-s founder haplotype at depth
  `tau` (the analytic target).
- **p0**: the reference allele frequency used to center and scale genotypes.

## Parameters

| name | where | meaning | default |
|---|---|---|---|
| `history` | `Shortcut`, `ShortcutFounders` | `RegionalHistory`: regions, shares, curve, migration `m`, merge `t_merge` (islands layout only) | none |
| `n_founders` | both | founders in all, split by region population | none |
| `runin` | both | `R`, generations from the hand-off to today | 0 |
| `base` | both | frequency model giving each site's model frequency `p_k` (`Independent`, `Structured`; a `Copying`'s base) | `Independent` (uniform 0.05-0.95) |
| `edges` | `Shortcut` (`params` of the source) | depth bin edges `e_0 = 0 < ... < e_J = tau_max` | `FINE_18`: 18 bins to 300 |
| `tau_l` | derived | mean coalescence depth of bin `l` (share-weighted within-region density) | |
| `lam_l` | derived | chunk rate per Morgan, `tau_l - tau_{l-1}` | |
| `alpha_l` | fitted | probability a chunk copies its own region's panel (else a region drawn by share) | |
| `P_{l,r}` | fitted | panel size of region r at level l (one pooled `P_l` once `alpha` reaches 0) | |

## The model

Founder haplotypes are level 0. Each level-`(l-1)` haplotype is cut into chunks of length
Exp(`lam_l`) Morgans; each chunk copies one haplotype of the level-`l` panel:

$$\Pr(\text{chunk copies region } r' \mid r) = \alpha_l \mathbf 1\{r' = r\} + (1 - \alpha_l)\, s_{r'},$$

then uniformly one of region `r'`'s `P_{l,r'}` haplotypes. A founder haplotype's label is its
level-`J` ancestor. Chunk rates add along a path, so a pair whose lineages meet at level `l`
shares a segment of length Exp(`2 tau_l`), the coalescent's length at that depth; labels nest
like a genealogy, so IBD is transitive and every relatedness matrix built from it is a covariance
matrix.

With equal regions, `alpha + (1 - alpha)/K` is the prototype's `a` (own-region probability), so
the model is the prototype's. With unequal regions (the two Great Britain isolates hold about
0.2% of the population) each region has its own panel size.

## Calibration

`calibration_targets` takes the pair coalescence densities of the history at the hand-off from
`analysis.founder_ibd.coalescence_densities` (the single calibration target) and sums them over
each bin: `F_l(r, s)`. `calibrate_levels` walks the levels with the exact pair chain: at level
`l`, for a given `alpha`, the panel sizes solve the within-region targets `F_l(r, r)` (a K x K
non-negative least squares in `1/P`), and `alpha` is bisected so that the share-weighted
between-region probability matches its target. When the between target cannot be reached (the
regions are mixed; ratio at or below 1) the regions are pooled from then on. Panel sizes are
rounded to integers and the chain carries the rounded values. Every level's targets and the
model's values are kept (`levels[l]["F"]`, `["F_model"]`).

**Pair-chain densities.** msprime's demography debugger enumerates lineage configurations over
all demes (3^D states for two lineages in D demes): one trajectory takes about 30 s at nine demes,
against 0.04 s at five. `coalescence_densities(..., method="pair_chain")` computes the same
quantity on the D^2 ordered pairs of demes from the debugger's epochs (sizes, growth, migration,
population splits and mass migrations), holding sizes at each step's midpoint; seconds at any D.
The debugger's form holds each step's starting rate, which is about 1% off under the curve's
fastest growth and in the wide steps past 200 generations. The default stays `"debugger"`, so
Part C's numbers are unchanged; generator D and the gate use `"pair_chain"`.

## Laziness: counter-based chunk processes

For haplotype `i` of level `l - 1` on chromosome `c`, the chromosome is cut into blocks of
`W_l = ticks_per_morgan / lam_l` ticks (one breakpoint per block on average). Block `b` holds a
Poisson number of breakpoints at uniform positions, each with two uniforms that pick the copied
panel haplotype; the start of the chromosome uses block `-1`. All draws are a splitmix64 hash of
`(seed, l, i, c, b)`. So any piece of any label mosaic is drawn alone, in any order, with the same
result: the pointer at `x` is that of the last breakpoint at or before `x` (walking back through
blocks), and a piece `[s, e)` walks the blocks it spans. `NestedLabels.compose` takes query
intervals of founder haplotypes and returns their label pieces, level by level, in chunks of
queries on several threads; the result does not depend on the chunking.

## Alleles and p0

Each label carries an allele at every site, drawn independently at the site's model frequency
`p_k` (a uniform hashed from the allele seed, the site and the label). A founder's allele is its
label's. `p0` is `p_k`, the root frequency of `base` (D-0213); the realized pooled frequency is
`Founders.realized_freq`, a diagnostic. `ShortcutHaplotypes` draws alleles on read (`take`,
`block`): for a chromosome with more than `POINT_SITES_PER_MORGAN` (500) sites per Morgan it
composes each row's labels over the span of the sites asked for (about 0.7 ms per row and
Morgan, one thread); below that it walks the 18 levels at each (row, site) point
(`NestedLabels.ancestors_at`, about 1.5 us a point, on numba's threads). Both give the same
labels.

**Cohort reads.** The genome store does not read founder rows for shortcut founders: it decodes
the founder haplotype copied at each (haplotype, site) of the people read (`decode_origin`) and
draws only those alleles (`ShortcutHaplotypes.alleles_at_origin`: one point walk per distinct
(founder haplotype, site), deduplicated over relatives read together, then the label's allele).
Flips from mutations are applied after, as for other founders. Before this, each site window
composed the labels of every founder row it touched over the whole window: about 1.6 s per
person for 2,000 random sites at UK Biobank-like scale.

## Exact IBD: composition at query time

`GenomeStore.ibd_mosaics(individuals)` returns `mosaics(individuals)` unless the founders carry
labels (`founders.ibd_labels`). Then each founder piece `[left, next left)` of a cohort
haplotype is replaced by the label pieces of that founder haplotype over it
(`founders.shortcut.compose_mosaic`), and touching pieces with the same label are merged. In the
composed mosaic the "founder" id is the label, so cohort haplotypes `h, h'` are IBD at `x` exactly
when `lambda_{phi_h(x)}(x) = lambda_{phi_h'(x)}(x)`: pedigree IBD (the same founder haplotype)
plus the background the founders carry. `cohort.relatedness.ibd_segments_among`,
`ibd_band_kinship` and the store's `ibd_segments`, `ibd_sharing`, `ibd_kinship` read
`ibd_mosaics`; without labels they get the very same mosaic as before (bit-identical). So do
`cohort.famimpute`'s true IBD (`FamImputeInput.true_ibd`; its origin-based path maps the founder
haplotypes copied to their labels) and `io.bundle`'s `ibd_pairs`. No label piece crosses a
chromosome start: each chromosome has its own chunk processes.

IBD here means IBD since `R + tau_max` generations before today (the depth cut).

## The UK-like profile

`structured_founders: {regions, isolates, source: shortcut, history: {migration, t_merge,
curve}}` builds `ShortcutFounders` with a `RegionalHistory` on the region map, `runin` =
`generations`, and `base` from the profile's `founders` model (`independent` or `realistic`;
`coalescent` is refused: the shortcut draws its own founders). The curve defaults to the
size curve's history. The population's `founders` slot is the `Shortcut` spec. With the option
off nothing changes.

## Validation gate

`validation/shortcut_founders_gate.py` draws generator D and msprime on the same history
(`gb_regions(6)`: six regions plus the two isolates) and reports, against the analytic target,
IBD per band within and between regions, multi-way sharing at depth cuts, F_ST between regions
(analytic, msprime branch, D's model, labels and alleles) and the per-founder spread. Results:
the thesisMgr task's work log and the result post.

## Limits

- Islands layout only (stepping-stone would need its own copy matrix).
- Isolate panels fall to one haplotype at middle levels (about 60-150 generations), where the
  isolates' within-region target can exceed what a one-haplotype panel gives; their within-region
  IBD is then low (see the gate).
- Composition costs about 18 levels' pieces per label piece: about 3 minutes for 800 people on
  35.6 Morgans on one core.
