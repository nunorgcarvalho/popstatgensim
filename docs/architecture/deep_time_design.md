# Deep-time genotypes under the pedigree simulator: a feasibility study

**Status:** study (task-20261211-004940, 2026-12-11). Stage 1a (coalescent founders, the
tree-sequence founder store, site selection, recipe and cache) is built: see
[coalescent_founders.md](coalescent_founders.md). Otherwise nothing in the package
changes. Choices that belong to the user (science, defaults, costs) are marked **[user]**;
the rest are engineering calls this note proposes.

**Question.** Realistic founders today (D-0134, D-0135) are a shortcut: `Copying` with a
13-haplotype panel per deme for linkage disequilibrium (LD), the UK Biobank array's allele
frequency spectrum for the panel's frequencies, and an overlay that draws alleles rarer than
about 1/(2P) independently per haplotype. The user wants genotypes whose spectrum, rare
variants, LD and broad-scale structure come from a model of population history, with selection
driven by per-variant functional annotations, as a **deep-time layer** (thousands of
generations) under the existing **recent-pedigree layer** (families, assortative mating,
geography; popstatgensim, "psgs" below). The open concern is that population structure then
lives in two places, broad scale in the deep layer and fine scale (families, dynastic effects;
D-0131) in the recent one, and should still be one model.

Contents: [1](#1-summary) summary; [2](#2-what-the-current-founders-miss) what the current
founders miss; [3](#3-akbari-et-al-2026-what-they-simulated) Akbari et al. 2026;
[4](#4-options-for-the-deep-time-layer) options for the deep layer, with pilot timings;
[5](#5-hand-off-into-psgs) the hand-off into psgs; [6](#6-one-model-of-population-structure-across-the-two-layers)
cohesive structure; [7](#7-selection-and-functional-annotations) selection and annotations;
[8](#8-staged-recommendation) staged plan; [9](#9-decisions-for-the-user) decisions for the
user; [10](#10-pilot-details) pilot details.

## 1. Summary

- **A neutral coalescent deep layer is cheap and realistic.** msprime under stdpopsim's
  `AncientEurope_4A21` (the demography Akbari et al. also start from) simulates chromosome 22
  for 300,000 founders (600,000 haplotypes) in 47 minutes and 1.8 GB on one core: 825,000
  segregating sites, 95% of them with a minor allele frequency below 1%, in a 340 MB tree
  sequence. The whole genome, one job per chromosome, is about 80 CPU-hours (chromosome 1
  about 9 hours, at the job limit, so it would be split). Its LD comes from the history, not a
  fitted curve: against the UK Biobank array's decay it is within about a factor of 2 out to
  0.75 cM (as close as the fitted `Copying` model, with no fitting), with a heavier long-range
  tail.
- **Forward simulation with selection (SLiM) is affordable in pieces.** Through stdpopsim,
  with a gamma DFE on coding sequence and the last deme held at a fixed size as Akbari et al.
  do, 10 Mb takes 15 minutes and 4.8 GB unscaled (last deme 50,000, 1,000 samples), and 27
  minutes and 20 GB with a last deme of 500,000 and 300,000 founders sampled: about 130
  CPU-hours for the genome in 10 Mb pieces. Scaled by Q = 10, 10 Mb takes under a minute.
  Akbari et al. ran 10 Mb windows at their real population sizes with a full 50,000-generation
  burn-in and selection in noncoding sequence too: up to 12 hours and 3 GB per window and
  replicate.
- **The hand-off is natural for psgs.** psgs stores founder haplotypes once and describes
  everyone after them as mosaics of founder segments; a tree sequence is the same idea carried
  back in time. Founders become samples of the deep tree sequence, with sites given by
  position, a map built from the same genetic map, and the tree sequence itself as the founder
  store (a dense allele matrix does not fit at whole-genome sequence density). psgs's mosaics
  can be written back as tree-sequence edges, which joins the two layers into one genealogy.
- **Cohesive structure:** four options, from "founders are a panmictic sample" (today's
  situation, with better haplotypes) to "the deep layer's last epoch runs psgs's own geography
  and migration, so the boundary between layers is invisible" and "msprime simulates genomes
  down a neutral psgs pedigree". The user picks (section 6).
- **Selection:** either selection in the deep layer (SLiM, a distribution of fitness effects
  (DFE) per annotation class, effects from selection coefficients as in Akbari et al.), or
  effects drawn after the fact in psgs from annotation and frequency (the open
  task-20261207-142656), or a middle path that draws effects consistent with a selection model
  given each site's frequency. Only the first makes LD, background selection and the trait
  architecture all follow from the same selection.
- **Recommendation:** stage 1, a neutral msprime layer behind `founders.Coalescent` with a
  tree-sequence founder store (about 2-3 weeks of agent work); stage 2, structure across the
  boundary (option S3, matched migration); stage 3, annotations and selection, first after the
  fact, SLiM only if the science needs linked selection.

## 2. What the current founders miss

| property | realistic founders today (D-0135) | what a history model gives |
|---|---|---|
| spectrum | the array's MAF histogram, drawn per site | sequence-level spectrum, down to singletons |
| rare variants | below about 4% drawn independently per haplotype: no haplotype background, not shared by relatives beyond the founders | young alleles sitting on long shared haplotypes, carried by clusters of distant relatives, geographically clustered |
| LD | `exp(-2 rho d) / (P - 1)`: one exponential, twice the array's r^2 at 0.02-0.3 cM, too little beyond 0.5 cM | decay over many scales from the whole history (bottleneck, admixture, growth) |
| founder relatedness | none (panels are independent across demes; founders copy a panel) | background relatedness and distant cousins among founders, from the genealogy |
| broad structure | a Balding-Nichols tree of demes, or none | demes with a history: splits, admixture pulses, migration |
| selection | none in the founders; effects drawn per site afterwards | frequencies shaped by the same selection that sets effects (if simulated forward) |

The rare-variant row matters most for the methods the thesis touches: rare variants are
stratified more sharply than common ones (they are young and local), IBD-based phasing and
imputation (glaive, snipar) lean on long shared haplotypes, and rare-variant heritability and
burden tests need realistic carrier clustering.

## 3. Akbari et al. 2026: what they simulated

Akbari, A. et al. (2026) Ancient DNA reveals pervasive directional selection across West
Eurasia. *Nature*, doi:10.1038/s41586-026-10358-1. The paper is not in the corpus (only the
columns of its Tables S1 and S5, `corpus/docs/ancAM/`). Read from the main text and Methods
("Simulations of selection for a realistic model of history", Extended Data Figs 3 and 4) and
from the authors' public code, github.com/AnnabelPerry/slim-selection-simulations (commit
2a434e9, 2026-03-02), which implements Supplementary Section 2. The supplement PDF itself sits
behind the publisher's login and was not read; details below come from the code and the
Methods.

**Purpose.** Validate a test for directional selection on ancient DNA time series (about 16,000
ancient and 6,400 modern people): show that background, purifying and stabilizing selection
and population structure do not produce false signals, and estimate power.

**Software.** SLiM 4.0.1, Wright-Fisher, forward in time. No tree-sequence recording: samples
are written as VCF every 10 generations over the last 258 generations (100 individuals per
deme per time point) and 1,000 at the end.

**Demography.** "Inspired by" the semi-realistic model of Irving-Pease et al. 2024 (Nature),
which is stdpopsim's `AncientEurope_4A21` (Allentoft et al.). One ancestral population
(5,000) for a 50,000-generation burn-in (10 N); then, over 1,500 generations, out-of-Africa
splits into Northern Europe (NE, 15,000) and West Asia (WA, 15,000); WA into Caucasus
hunter-gatherers (3,000) and Anatolian farmers (5,000) at +700; NE into Western (2,000) and
Eastern (3,000) hunter-gatherers at +900; Neolithic farmers (50,000) = 0.75 Anatolian + 0.25
Western hunter-gatherer at +1,241; Yamnaya (20,000) = 0.5 Caucasus + 0.5 Eastern
hunter-gatherer at +1,323; Bronze Age (50,000) = 0.5 Neolithic + 0.5 Yamnaya at +1,334, held at
50,000 to the end (+1,500). Admixtures are single-generation pulses; there is no migration
between demes and no structure inside the final deme. (stdpopsim's version instead grows the
final deme exponentially to about 590 million today.)

**Genome.** Random 10 Mb windows (a window per replicate, chosen so that its exon share is
within 50% of its chromosome's), the Eagle GRCh37 (HapMap-based) recombination map, total
mutation rate 1.4e-8 per bp. Every base is in one of three classes from GENCODE v47lift37:
coding (31.8 Mb genome-wide), functional noncoding (129.7 Mb) and neutral (2.62 Gb).

**Selection and traits.** Coding: 40% neutral, 60% deleterious with a gamma DFE (mean -0.03,
shape 0.206). Noncoding: 60% neutral, 40% deleterious with an exponential DFE (mean -5e-4).
Neutral class: neutral. Each deleterious mutation also gets a trait effect by Eyre-Walker's
model, `beta = delta |4 N s|^tau (1 + epsilon)` with `tau = 0.5`, `N = 5000`,
`epsilon` normal with standard deviation 0.1, and a fair sign `delta`. The trait (heritability 0.5) is under Gaussian
stabilizing selection (fitness width 10 around an optimum; directional selection = a shift of
the optimum 200 generations before the end), or the deleterious effects act directly on fitness
(purifying selection), or both, plus single sweeps (soft and hard) at `s` up to about 0.02.
Four models (1, 2.1, 2.2, 3), each with 400 replicates with directional selection and 400
without; separate 200 kb, constant-size (20,000) runs for haplotype statistics.

**Cost.** Each replicate is one Slurm job: one core, 3 GB, a 12-hour limit; a model is 800
replicates of a 10 Mb window, so up to several thousand CPU-hours (run times are not reported). Nothing is whole-genome or at biobank sample
size.

**What we could reuse.**
- the demographic tree: already in stdpopsim (`AncientEurope_4A21`), runnable with msprime or
  SLiM; Akbari et al.'s cap of the last deme at 50,000 is what makes it forward-simulable;
- the three-class annotation of the whole genome and its per-class DFEs (a ready-made answer to
  "selection driven by annotations"; GRCh37, like psgs's ukb_like map);
- the Eyre-Walker map from selection coefficient to effect size, which has exactly the form of
  psgw's `eq:effect-size-function`, `beta_k = delta_k sqrt(f_beta(B_k))`: with
  `f_beta(B) = |4 N s(B)|^(2 tau)` the functional information `B` acts through the selection
  coefficient (their extra noise `1 + epsilon` is not a function of `B`; it would be dropped, or
  counted as part of the variant's functional information);
- the trait-under-stabilizing-selection setup (a fitness function of the phenotype).

The repository has no license file, so we would cite and re-implement, not copy their code
**[user: whether to ask the authors]**. Not reusable: their scale (10 Mb, 1,000 samples) and
their output (VCF without genealogy).

## 4. Options for the deep-time layer

Fidelity is judged on the spectrum, rare variants, LD, structure and selection; scale against
the target of about 300,000 founders (the UK-like population's 294,000) on the whole genome.

| option | spectrum, rare variants | LD | structure | selection | whole genome, 300k founders | cost (one replicate) | hand-off |
|---|---|---|---|---|---|---|---|
| (a) msprime / stdpopsim, neutral | exact under the model, to singletons | exact under the model | any demography: splits, pulses, migration, grids | none (sweeps only) | yes | chr22: 27 s at 1,000 founders to 47 min at 300,000, under 2 GB; genome at 300,000 about 80 CPU-h in 22 jobs | founders = present-day samples of a tree sequence |
| (b) SLiM, tree-sequence recording + recapitation | exact under the model, incl. selection's distortion | exact, incl. background selection | any; spatial too (slower) | any: DFE per annotation, traits, stabilizing | in pieces (10 Mb, 20 GB each) or scaled (Q); the final population must hold the founders | 10 Mb unscaled: 15 min and 4.8 GB (last deme 50,000); 27 min and 20 GB with a last deme of 500,000 and 300,000 founders; genome about 130 CPU-h | same; plus per-mutation `s` and effects in metadata |
| (c) hybrid: msprime neutral background, SLiM for selected regions or recent generations | as (a), and (b) where SLiM runs | as (a)/(b) | as (a) | in selected regions | yes (SLiM part small) | between (a) and (b) | as (a); sites from both merged by position |
| (d) psgs itself in deep time | no: fixed site grid, mutations only flip existing sites | grows, but slowly and without new variants | yes | could add | no | thousands of generations at psgs's per-generation cost, and mosaics saturate | none needed |
| (e) resampling real haplotypes (1000 Genomes, HGDP) | the panel's: nothing rarer than about 1/(2 x panel) | real, common variants | the panel's populations | whatever history did; no annotation control | yes | cheap | `Copying` over a real panel |

**(a) msprime / stdpopsim.** Hudson's coalescent with recombination on a real genetic map,
mutations overlaid (`sim_mutations`, binary model so every site is biallelic, as psgs needs).
Published human demographies come ready-made (`OutOfAfrica_3G09`, `OutOfAfrica_4J17`,
`AncientEurope_4A21`, ...); custom ones (a UK-specific recent epoch) take a few lines of
`msprime.Demography`. Ancestry cost grows sublinearly with the sample (chr22: 27 s, 75 s, 464 s
and 47 min at 1,000, 10,000, 100,000 and 300,000 founders) and superlinearly with sequence
length (chr1 took 12 times chr22 at 10,000 founders, about length^1.6); mutations are nearly
free. The SMC(k) approximation was not faster here (over ten minutes against 75 s at
10,000 founders on chr22). Large samples need the discrete-time Wright-Fisher model (`DTWF`) for the last few hundred
generations when the sample is large against the recent population size (Bhaskar et al. 2014;
Nelson et al. 2020); msprime switches models by time. Pilot timings in section 10.

**(b) SLiM.** Forward Wright-Fisher (or non-Wright-Fisher, spatial) with tree-sequence
recording: only the selected mutations are simulated forward; neutral mutations are overlaid
afterwards with msprime, and recapitation (pyslim) supplies the ancestry before the first
generation, which removes the neutral burn-in. stdpopsim's SLiM engine does all of this from
the same model and annotation objects as (a), with DFEs (`Gamma_K17`, `Mixed_K23`, ...) on
annotation intervals (`ensembl_havana_104_CDS`, exons). Cost grows with population size times
generations; the scaling factor Q divides sizes and times by Q and multiplies rates by Q (in
the pilot 19 times cheaper at Q = 10, 3.7 times at Q = 2), but biases strong and linked
selection (Dabi and Schrider studied how much), and caps the final sample at N/Q. The binding constraint for psgs: the final generation must hold
at least the 600,000 founder haplotypes (300,000 founders), so either the final epoch runs at
the real size (a few hundred thousand to a million) or the founders come from a smaller
population and are expanded neutrally (by msprime above, or by psgs below), which shapes their
relatedness.

**(c) Hybrid.** Two forms, both standard: (i) SLiM for the selected mutations, msprime for the
neutral ones on the same tree sequence (what stdpopsim's SLiM engine already does); (ii) SLiM for
the few regions where selection matters (the causal regions of a trait) and msprime for the
rest of the genome, joined by position. Form (ii) breaks the joint genealogy between regions
(different demographic realizations), which only matters for genome-wide relatedness; both
regions use the same demography, so their distributions agree.

**(d) psgs in deep time.** Not worthwhile. psgs's design (beta_design.md section 2) assumes few
generations: a haplotype's mosaic grows by about 36 segments per generation, and mutation only
flips sites already on the grid (section 4.9), so new variants (the source of the rare
spectrum) would need a site grid of every possible mutation. Thousands of generations of N in
the tens of thousands, with simplification, is what SLiM and msprime already do. psgs's real
role at the boundary is the reverse: its pedigree can be the recent part of the genealogy
(options S3 and S4 in section 6).

**(e) Real haplotypes.** A mosaic of 1000 Genomes EUR (about 1,000 haplotypes) or HGDP gives real
common-variant LD and real structure, cheaply (`Copying` over a given panel). But 600,000 founder
haplotypes copying 1,000 panel haplotypes means each panel haplotype is copied about 600 times:
massive spurious IBD and cryptic relatedness among founders, exactly what IBD callers and
family methods would pick up, and no variant rarer than the panel allows. It also ties results to
specific real people's genomes **[user: acceptable as simulation input?]**. Good as a
validation target (compare simulated LD and spectra to it), not as founders.

## 5. Hand-off into psgs

### 5.1 The interface

`founders.Coalescent` (declared in `founders/external.py`, not implemented) becomes the deep
layer's spec, beside a lower-level `founders.TreeSequence` for a tree sequence made elsewhere
(SLiM, a file):

```python
founders.Coalescent(
    model="AncientEurope_4A21",       # stdpopsim id, or a msprime.Demography given as a spec
    model_edits={...},                # e.g. cap the last deme, add a recent structured epoch
    samples={"Bronze": 300_000},      # founders per deep deme (or the S2/S3 mapping, section 6)
    genetic_map="DeCodeSexAveraged_GRCh38",  # the same map psgs's GenomeMap uses (5.4)
    chromosomes="autosomes",
    mutation_model="binary",
    recent_model=("dtwf", 200),       # DTWF for the last 200 generations, Hudson above
    reference_samples=...,            # optional, for p0 (section 5.3)
)
founders.TreeSequence(path_or_ts, samples=..., deme_of_population={...})
```

`generate(map, rng)` today takes the map as given and fills it. For tree-sequence founders the
sites come out of the simulation, so the order flips: the founder spec runs first and supplies
the map (`GenomeMap.from_arrays(chrom, pos_bp, pos_cm)` with `pos_cm` read off the same genetic
map). The genome slot of a profile then says which sites to keep **[user: default]**:

- `"sequence"`: every segregating site (millions per chromosome at this sample size);
- `"maf>=x"`: common sites only;
- `"array"`: an ascertained subset with the UK Biobank array's density and spectrum
  (`founders.spectra`), so analyses that assume array data keep about 700,000 sites, and rare
  variants stay available in the tree sequence for a later read;
- explicit positions.

Since backwards compatibility is not required, the `generate` contract can change to
`generate(genome, rng) -> (GenomeMap, Founders)` for every spec, with frequency models building
the map from the genome slot as today.

### 5.2 Recipe and laziness (D-0098)

msprime and SLiM are deterministic given their version, the model and the seed, so the recipe
form holds: a saved population stores the spec, the seed and the package versions, and a
reload re-runs the simulation. A whole-genome run takes minutes to hours, so the tree sequence
is also cached next to the save, content-addressed by the recipe's digest, and "write alleles
in full" becomes "write the tree sequence" (tskit's `.trees`, tszip-compressed; it is the
smallest full form there is). Version mismatches fail loudly as D-0098 says.

Laziness comes free: a tree sequence is a lazy founder store. `TreeSequenceHaplotypes`
implements `FounderHaplotypes` (`block(start, stop, rows)`, `take(sites, rows)`,
`allele_freq(sites)`) by decoding windows of sites from the tree sequence for all founders at
once into a bounded cache of packed blocks (5.5 explains why not per row), the role
`CopyingHaplotypes` and `LazyFounderHaplotypes` play for today's founders.

### 5.3 What p0 is for tree-sequence founders (D-0099, D-0101)

D-0101 currently says: FromArrays and Coalescent use the realized frequency. The user also
wants p0 to be a latent frequency of the founder model (D-0099). For a genealogy there are
three candidates **[user]**:

- **P1, realized:** the founders' pooled frequency (today's rule for `Coalescent`). Simple,
  exact, but not latent: a singleton among the founders has p0 = 1/(2 N0).
- **P2, population frequency at the hand-off:** the founders are a sample from a larger
  population; p0 is that population's frequency. In SLiM it is known exactly (the whole last
  generation). In msprime it is approximated by simulating a reference sample several times
  larger than the founders (`reference_samples`; cost grows sublinearly with sample size) and taking
  its frequency; the founders are a random part of it. This is the closest analog of
  "the founder model's latent frequency", pooled over demes.
- **P3, ancestral frequency:** the analog of D-0101's root frequency, read from a large sample
  of ancient nodes in the common ancestral deme at a chosen time (msprime can sample at any
  time). Problem: variants younger than that time have ancestral frequency 0 (or are absent),
  and most rare variants are young, so P3 would center most rare sites at 0. D-0101's rule
  assumed every site exists at the root, which a genealogy does not.

Proposal: P2, pooled over demes, with per-deme frequencies kept as diagnostics; P3 only for
sites older than the reference time if the user wants D-0101's structured semantics.

### 5.4 Map and coordinates

- **One recombination map for both layers.** The deep layer's map (bp to cM) and psgs's
  `GenomeMap` must be the same, or LD across the boundary is inconsistent. psgs's crossovers
  live on the tick axis (from cM); converting a psgs breakpoint back to bp (for writing mosaics
  as tree-sequence edges, 5.6) interpolates through the same map between sites.
- **Sex-specific maps** in psgs (section 4.2.1 of beta_design.md) should average to the deep
  layer's sex-averaged map.
- **Assembly [user: default].** psgs's ukb_like spectrum and LD fit used HapMap II on GRCh37,
  as Akbari et al. did; stdpopsim's human genome, annotations and DFEs are on GRCh38 (deCODE
  sex-averaged and per-population pyrho maps). Mixing them needs liftover. Proposal: GRCh38
  throughout for the deep layer, deCODE maps (which also have sex-specific versions for psgs).
- **Biallelic sites.** Use the binary mutation model (or discard multi-allelic sites, a few per
  thousand); psgs is 0/1. Allele 1 is the derived allele, which also fixes the coding of
  effects (5.6, 7).

### 5.5 Scale: a dense founder matrix does not fit

Whole genome at 300,000 founders (600,000 haplotypes): extrapolating the chr22 pilots
(chr22 is about 1.8% of the autosomes), about 46 million segregating sites. Bit-packed, that is
about 3.5 TB; the tree sequence holding the same information is about 19 GB (uncompressed
`.trees`; 340 MB for chr22). Even the array's 716,197 sites need 53 GB dense (ukb_like_cohort.md). So:

- the **tree sequence is the founder store**; nothing dense over all sites is ever built;
- reads go by window of sites. tskit decodes a site for all samples at once: on chr22 at
  300,000 founders, decoding every site took 729 s (about 0.9 ms per site for 600,000
  haplotypes) and decoding the same sites for 2,000 haplotypes took 710 s, no faster. So the
  read unit is a window decoded once for all founders into packed bits (600,000 rows x 4,096
  sites is 300 MB) and kept in a bounded cache; a full pass over the genome's sites costs about
  11 CPU-hours at this size, in parallel by chromosome, and about 6 minutes at array density;
- analyses that stream genotypes (PLINK export, GRMs, LD Scores) stream windows;
- for very rare sites a sparse carrier list would be smaller than bits, but the tree sequence
  already stores them sparsely (a mutation on one branch), so no separate sparse store is
  needed.

### 5.6 Writing the two layers back as one genealogy

psgs's mosaic says, for every haplotype after the founders, which founder haplotype it copies
on each segment: `(left tick, right tick) -> founder`. That is a tree-sequence edge
`(left bp, right bp, parent = founder's node, child = haplotype's node)`. Appending these edges
(and nodes for each psgs haplotype, at times 0..T counting back from the latest generation;
intermediate generations optional) to the deep tree sequence, and psgs's de novo mutations as
mutations above the psgs nodes, gives **one tree sequence for both layers**. Then:

- genotypes of any cohort at any site come from tskit;
- true IBD (`ibd_segments`) spans both layers: recent pedigree IBD and deep background IBD are
  the same computation, at any length threshold;
- branch-length statistics (expected GRMs, genetic relatedness at every time scale) are
  available;
- the export format for other tools (tsinfer, Relate, IBD callers' truth sets) is standard.

This is an export and analysis path, not a replacement for psgs's store: psgs keeps its mosaics
for simulation (mating needs genotypes during the run), and the joint tree sequence is built
when asked. It also makes the user's point literal: structure at every scale is one genealogy;
the layer boundary is only where the simulator changes.

## 6. One model of population structure across the two layers

The user's concern: broad structure (deep demes, admixture) comes from the deep layer, fine
structure (families, lineages that stay local, dynastic effects; D-0131) from psgs, and the two
should read as one model. In the thesis's own terms structure is family structure at every
scale, so the aim is one genealogy whose shape is continuous across the boundary: coalescence
rates, IBD sharing by distance and differentiation between places should not jump at the
founders' generation. Four options, from cheapest to most integrated **[user: which]**:

**S1. Panmictic hand-off.** The deep layer ends in one deme (Northwestern Europe); founders are a
random sample, placed on psgs's map as today (`ukb_like.founder_deme_map`). Broad structure
exists only between deep demes (not inside Britain); all within-Britain structure is built by
psgs in its ten or so generations, from founders with no geographic signal. Founders are
unrelated beyond background. Cheapest; discontinuous: at generation 0 there is no isolation by
distance, after a few generations there is some.

**S2. Deme-mapped hand-off.** The deep layer gets a recent structured epoch: at T_s generations
before the founders, the final deme splits into regions (a coarse grid over Britain, or
PoBI-like regions), with migration between them; psgs deme k draws its founders from deep
region r(k). Parameters (T_s, region sizes, migration) are fitted to targets such as F_ST
between British regions, PCs by birthplace, or IBD sharing by distance. Cohesion is only as
good as the fit: if psgs's dispersal differs from the deep migration, differentiation drifts
after the boundary.

**S3. Matched migration (S2 with a constraint).** The deep layer's last epoch runs psgs's own
geography: deep regions are psgs's cells (or blocks of them), sizes are psgs's deme sizes, and
the deep migration matrix is psgs's one-generation dispersal (adult moves plus family moves,
`Dispersal` as a deme-to-deme matrix), run in msprime's DTWF model for T_s generations; above
T_s it merges into the broad demography. Backwards in time this is the same process psgs runs
forwards (for its Wright-Fisher-like part), so the boundary is invisible to first order:
founders already carry the isolation by distance psgs would have built, and their distant
cousins live near each other. What it leaves out above the boundary: psgs's family-level
features (sibships, partner structure, assortative mating, twins), which matter little a dozen
generations back. Cost (pilot, chr22, 10,000 founders): 40 regions of 20,000 on a 5 x 8
stepping-stone grid for the last 100 generations, DTWF, took about 16 minutes and 2.1 GB, against 75 s without the
regions; F_ST was 0.00025 between neighbors and 0.0007 across the grid at a migration rate of
0.05, and 0.0012-0.0018 at 0.01 (fitting these to within-Britain targets is stage 2's job). At 100,000 founders the same
run had not finished after 80 minutes when this note was written (log `py_s3_40_n100k_*.out`).
Hundreds of demes would be slower still; coarse-graining the 531 cells to about 20-60 regions
keeps it tractable. This is the proposed default.

**S4. Genomes down a psgs pedigree.** psgs simulates a deep neutral pedigree (say 20-40
generations, with its geography and family structure), and msprime's fixed-pedigree model
(msprime 1.2+, as used for Quebec's 1.4-million-person genealogy by Anderson-Trocmé et al.
2023) simulates genomes through it, with the coalescent above its top. Then psgs continues
forwards from the pedigree's last generation with assortative mating and traits. Fine-scale
structure is then psgs's own all the way back to the top of that pedigree. Limits: the pedigree
part must not depend on genotypes (no assortative mating on genetic traits, no selection) since
msprime simulates genomes after the pedigree is fixed, and a UK-scale pedigree of 20-40
generations at 800,000 per generation is 16-32 million individuals (heavy, to be timed).

Two further remarks:

- **Population size at the boundary.** The deep layer's size at the hand-off sets the founders'
  background relatedness. stdpopsim's `AncientEurope_4A21` grows its last deme to hundreds of
  millions (no cryptic relatedness at all); Akbari et al. hold it at 50,000 (far too much for
  300,000 founders). A UK-specific recent demography (for example from IBD-based estimates of
  recent effective size) is a science choice **[user]**; S3 makes it psgs's own deme sizes.
- **Diagnostics of cohesion**, to be computed on both sides of the boundary in every option:
  the distribution of pairwise IBD segment lengths (it reads the coalescence rate by time), IBD
  sharing and F_ST against geographic distance, and PCs against birthplace. The joint tree
  sequence (5.6) makes all of these one computation across both layers.

Where fine-scale structure comes from (D-0131): from psgs's local mating, dispersal and family
moves in every option; S3 and S4 extend the same process back above the founders, so
ancestry_neutral.fine sampling statements read the same lineage structure whether the shared
ancestor is two or twenty generations back.

## 7. Selection and functional annotations

Three ways for annotation-dependent selection to enter **[user: which, science]**:

**Sel-A, after the fact in psgs** (the open task-20261207-142656). Sites carry an annotation in
`site_attrs`; effect magnitude is a declared function of annotation (and of p0 through the
alpha model), times a fair sign. Cheap, exact for theory checks, independent of the deep layer.
The spectrum and LD come from a neutral history, so the architecture matches the spectrum only
through alpha (a summary of selection), with no link between an allele's age, its haplotype
background or background selection and its effect.

**Sel-B, in the deep layer (SLiM).** Annotation classes carry DFEs (Akbari et al.'s
coding/noncoding/neutral, or stdpopsim's CDS with `Gamma_K17`); a selection coefficient `s`
per mutation; effects from `s` by Eyre-Walker's map, `beta = delta |4 N s|^tau (1 + epsilon)`,
which is `eq:effect-size-function` with the functional information acting through `s`.
Alternatively the trait itself is under stabilizing selection, and `s` follows from the effect
(`s` proportional to `-beta^2`, Simons et al. 2018), so that annotation sets `beta` and `beta`
sets the selection: the direction of the user's formula. Either way the frequencies, LD around
selected sites (background selection) and the effects come from one model, so the architecture is
consistent with the spectrum by construction; the effects and `s` travel in the tree sequence's
mutation metadata into `site_attrs` (`"s"`, `"beta"`, `"annotation"`), and a psgs trait spec
"effects given by the founders" reads them. Cost is that of (b).

**Sel-C, frequency-consistent after the fact.** Keep the neutral deep layer, and draw each
causal site's effect from its conditional distribution given its frequency under a selection
model (for example the stationary distribution of `beta` given frequency under stabilizing
selection, from Poisson random field theory). Consistent with the spectrum in distribution,
cheap, but no linked selection and the neutral spectrum is slightly wrong at selected sites
(they would be rarer under selection).

Which makes the trait architecture consistent with the spectrum: Sel-B exactly; Sel-C in
distribution; Sel-A only as far as alpha summarizes selection. psgs's recent layer (about ten
generations) needs no selection of its own for weak `s`.

The stub of task-20261207-142656 is useful under all three: the per-site annotation attribute,
an effect law that reads it, and the predicate that effects are a function of annotation and
sign only. Under Sel-B the declared function is Eyre-Walker's (or the stabilizing-selection
inverse), under Sel-A a user-chosen one.

## 8. Staged recommendation

| stage | what | effort (agent work) | compute per replicate | user decisions first |
|---|---|---|---|---|
| 1 | neutral deep layer: `founders.Coalescent` (msprime/stdpopsim), `founders.TreeSequence`, `TreeSequenceHaplotypes` store with block cache, genome slot site selection, recipe + cached `.trees`, p0 rule; S1 hand-off; validation against the array's spectrum and LD table | about 2-3 weeks | about 80 CPU-h at 300,000 founders (22 jobs under 9 h and a few GB each); about 2 CPU-h at 10,000 | p0 rule (5.3); assembly and map (5.4); demography (default model, size at the hand-off); default site selection |
| 2 | structure across the boundary: S3 (matched migration, coarse-grained regions, DTWF recent epoch) and the cohesion diagnostics; joint tree-sequence export (5.6) | about 2 weeks | chr22 with 40 regions at 10,000 founders took 16 min (12 times the unstructured run), so about 27 CPU-h for the genome at 10,000 founders; more than 5 times that at 100,000 (a chr22 run took over 80 min) | S1/S2/S3/S4; targets for the fit |
| 3a | annotations and Sel-A/Sel-C on top of stage 1 (completes task-20261207-142656 with real annotations) | about 1 week | none extra | annotation source and classes; effect law |
| 3b | Sel-B: SLiM deep layer with DFEs per annotation (stdpopsim SLiM engine), selected mutations forward, neutral overlay; final-epoch size large enough for the founders | about 3-4 weeks | about 130 CPU-h unscaled with coding selection only (10 Mb pieces, 20 GB each); more with noncoding selection and a trait under stabilizing selection | whether linked selection is needed; DFEs; Q; stabilizing vs direct selection |

Stage 1 replaces the D-0135 shortcut as the realistic-founder option once validated (the
current `realistic` stays for theory checks and speed; D-0134's split of profiles by purpose
stays). Stage 3b only if a question needs background selection or LD-architecture coupling
(for example rare-variant heritability under negative selection, or confounding by linked
selection); otherwise 3a is enough.

## 9. Decisions for the user

Science and defaults:
1. **p0 for tree-sequence founders**: P1 realized, P2 population frequency at the hand-off
   (proposed), or P3 ancestral (5.3). This revisits D-0101 for `Coalescent`.
2. **Structure across the layers**: S1, S2, S3 (proposed), S4 (section 6).
3. **Demography**: `AncientEurope_4A21` as is, capped (Akbari et al.), or with a UK-specific
   recent epoch; the population size at the hand-off.
4. **Selection route**: Sel-A, Sel-B, Sel-C (section 7); and for Sel-B, direct selection on
   annotated mutations or stabilizing selection on the trait.
5. **Annotations**: Akbari et al.'s three classes, stdpopsim's CDS/exons, or a richer set (for
   example baseline-LD); and whether to ask Akbari et al. about reusing their code (no license).
6. **Real haplotypes (option e)** as founders: proposed only as a validation target.

Defaults:
7. **Assembly and map**: GRCh38 with deCODE maps (proposed) or GRCh37 with HapMap II (today's
   ukb_like).
8. **Default sites**: `"array"` (about 700,000, proposed for cohort profiles) or `"sequence"`.
9. **Which profiles get deep-layer founders by default** (ukb_like only, as D-0134 did for
   realistic founders?).

Costs:
10. Stage 3b's compute (section 8) if chosen; everything in stages 1-2 fits the standing
    9-hour, 128 GB job limit per chromosome.

## 10. Pilot details

All pilots on O2, one core each, `/usr/bin/time -v`; msprime 1.4.5, tskit 1.0.4, stdpopsim
0.3.0, SLiM 4.3 (built from source; with SLiM 5.1 and pyslim 1.2.0 stdpopsim 0.3.0's
post-processing fails on the tree sequence's metadata, so SLiM ran with pyslim 1.0.4 in a
scratch environment). The scripts are in `validation/deep_time/` (they need msprime, tskit
and stdpopsim, and SLiM for `slim_pilot.py`; not package dependencies); logs and tree
sequences are in `/n/scratch/users/n/nur479/deep_time_pilot/` (scratch, prunable). Only
aggregates are reported.

**msprime, `AncientEurope_4A21` as published, present-day Bronze-age deme, HapMap II GRCh37
map, Hudson model** (`msp_pilot.py`):

| chromosome, founders | ancestry + mutations | peak RSS | sites | MAF < 1% | singletons | `.trees` | decode all sites, all haplotypes | same, 2,000 haplotypes |
|---|---|---|---|---|---|---|---|---|
| chr22, 1,000 | 27 s | 0.48 GB | 250,549 | 81% | 35% | 77 MB | 0.7 s | 1.6 s |
| chr22, 10,000 | 75 s | 0.84 GB | 470,740 | 90% | 21% | 149 MB | 5.5 s | 8.6 s |
| chr22, 100,000 | 464 s | 1.36 GB | 703,860 | 94% | 15% | 249 MB | 121 s | 108 s |
| chr22, 300,000 | 2,813 s | 1.81 GB | 824,798 | 95% | 14% | 340 MB | 729 s | 710 s |
| chr1, 10,000 | 899 s | 3.58 GB | 3,375,241 | 90% | | 649 MB | 33 s | 62 s |

Whole genome at 300,000 founders, extrapolated (length factor 56 for sites and storage,
length^1.6 for time): about 46 million sites, 19 GB of tree sequence, 80 CPU-hours of
simulation (chr1 about 9 hours), 11 CPU-hours per full decode.

**LD against the UK Biobank array** (`ld_check.py`; chr22, 1,000 founders, sites with
MAF of at least 1% thinned to 166 per cM as in ukb_like_cohort.md, r^2 minus 1/n):

| distance (cM) | 0-0.002 | 0.005-0.01 | 0.02-0.035 | 0.05-0.075 | 0.1-0.15 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1-1.5 |
|---|---|---|---|---|---|---|---|---|---|
| array (ukb_like_cohort.md) | 0.082 | 0.070 | 0.050 | 0.028 | 0.014 | 0.0057 | 0.0029 | 0.0014 | 0.0004 |
| msprime | 0.127 | 0.081 | 0.034 | 0.017 | 0.008 | 0.0042 | 0.0028 | 0.0021 | 0.0013 |
| `Copying`, P = 13 (D-0135) | 0.083 | 0.078 | 0.066 | 0.049 | 0.029 | 0.010 | 0.0030 | 0.0005 | 0.0000 |

Mean LD Score (1 cM window): 6.6 for msprime, 4.32 for the array. Against the array,
msprime's r^2 is 0.6-1.6 times as large out to 0.75 cM (higher at the shortest distances, lower
at 0.02-0.3 cM) and has a heavier tail beyond 0.5 cM; `Copying` with P = 13 was fitted to the
array and is 0.4-2 times as large over the same range, with no tail. Likely reasons for
msprime's differences, unchecked: sequence
sites are not the array's ascertained ones (arrays favor tag SNPs), and the model's 50/50
admixture 140 generations ago adds long-range LD. Fitting LD and the spectrum to UK data is
part of stage 1's validation.

**SLiM 4.3 through stdpopsim** (`slim_pilot.py`; Bronze-age deme held at a fixed size,
`Gamma_K17` on CDS of a chr22 window (165 kb of CDS in 10 Mb), deCODE GRCh38 map, burn-in
10 N, neutral mutations added by msprime, recapitation by stdpopsim):

| window | last deme | Q | founders sampled | wall time | peak RSS | sites | selected mutations segregating |
|---|---|---|---|---|---|---|---|
| 10 Mb | 50,000 | 10 | 1,000 | 46 s | 0.7 GB | 58,699 | 373 |
| 10 Mb | 50,000 | 5 | 1,000 | 67 s | 1.4 GB | 58,646 | 386 |
| 10 Mb | 50,000 | 2 | 1,000 | 243 s | 3.0 GB | 60,335 | 421 |
| 10 Mb | 50,000 | 1 | 1,000 | 890 s | 4.8 GB | 59,144 | 338 |
| 40 Mb | 50,000 | 10 | 1,000 | 99 s | 1.6 GB | 197,571 | 1,668 |
| 10 Mb | 500,000 | 5 | 50,000 | 94 s | 2.8 GB | 170,406 | 1,353 |
| 10 Mb | 500,000 | 1 | 300,000 | 1,641 s | 19.6 GB | 350,852 | 3,008 |

Only coding selection here; Akbari et al. also select in functional noncoding sequence (four
times as much sequence) and compute a trait every generation, which costs more.

**msprime with a structured recent epoch (option S3)** (`msp_structured.py`; 5 x 8
regions of 20,000, stepping-stone migration, the last 100 generations, then the Bronze-age deme;
chr22, 250 founders per region):

| founders | model, migration | time | peak RSS | sites | F_ST neighbors / far |
|---|---|---|---|---|---|
| 10,000 | DTWF then Hudson, m = 0.05 | 937 s | 2.1 GB | 1,268,708 | 0.00025 / 0.00073 |
| 10,000 | Hudson, m = 0.05 | 1,024 s | 2.1 GB | 1,263,890 | 0.00034 / 0.00048 |
| 10,000 | DTWF then Hudson, m = 0.01 | 944 s | 2.1 GB | 1,267,119 | 0.0012 / 0.0018 |
| 100,000 | DTWF then Hudson, m = 0.05 | over 80 min (unfinished at writing) | | | |
(The Bronze-age deme is held at the regions' total, 800,000, above the split, which is why
there are more sites than in the unstructured runs.)

