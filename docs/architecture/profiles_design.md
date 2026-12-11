# Simulation profiles: a population profile plus an ascertainment profile

Status: **design; the user's answers are D-0120 and D-0123 to D-0129. P1 (the core), P2 (the
UK Biobank-like profiles, authoring.md section 11; the old `ukb_like_*` API removed), P3 (the
generic profiles, authoring.md section 10) and P5 (fit records and the fit driver, authoring.md
section 12) are implemented** (`src/popstatgensim/profiles/`;
working reference: `docs/profiles/authoring.md`). As built, P2 differs from the plan below in two
points: the centers and their participant counts are parameters of `ascertainment:ukb_like@3`
rather than datasets, and the later move is keyed by the population's seed, so version 3's
members differ from before (versions 1 and 2, and every version's population, are
bit-identical).
P4 (the study-spec keys, the `profiles` command line and the generated catalog page; authoring.md
section 12) is implemented, with two differences from section 4.3: the schema stays
`psgs.study/1` (the keys are optional, so a spec without them completes to what it did, digest
included), and `population.profile` takes `n_per_generation` only (no `from_cohort`; the
`simulation:` key sizes a population from a cohort).
The sketches below keep their first names: read population `uk_like` as `uk_1900_1970` (D-0124),
ascertainment `ukb` as `ukb_like` (D-0125), and write every reference with its kind
(`simulation:ukb_like@3`, D-0125). Direction: D-0119
(2026-12-09). Builds on D-0088 (the stage language is the one way to say how a sample is drawn,
and the UK Biobank-like cohort is an ascertainment profile kept separate from the population
profile), D-0113 and D-0117 to D-0118 (UK Biobank-like versions 2 and 3), and the clean-break
policy of the beta. Thesis task: task-20261209-190716.

## 0. The design in one page

**Three kinds of profile.**

| term | what it is | example |
|---|---|---|
| **population profile** | a named, versioned recipe for a population: mating, family sizes, birth years, twins, map, moves, density, depth of pedigree. It is given a size and a seed, and it builds a `Population` | `uk_like@3`: Britain-like families of people born about 1900-1970 on a map of Britain |
| **ascertainment profile** | a named, versioned **ascertainment function**: code that takes a few named parameters and writes a design in the stage language (`cohort.ascertainment`). It also lists what it needs from a population, such as map positions or birth years | `ukb@3`: UK Biobank's recruitment (birth window, 22 assessment centers, participation by age and sex, family referral) |
| **simulation profile** | one population profile paired with one ascertainment profile, plus the **joint fit**: the knob values fitted together so the pair matches a real cohort, and the cohort's yield per person | `ukb_like@3` = `uk_like@3` + `ukb@3`, fitted to UK Biobank's relatives |

Throughout, `name@k` means version `k` of a profile.

**What the split buys.**
1. A cohort that matches a well-used biobank is one call: `simulation("ukb_like").cohort(n=20_000, seed=1)`.
2. Ascertainment can be studied cleanly. On one population, one drawn set of people, several
   ascertainment profiles can be swapped, including a null one (a uniform random sample). The
   engine fixes one random number per person and stage, so the comparisons are paired. The reverse
   also works: one ascertainment profile can be applied to several populations.
3. Each profile states what holds in it, such as random mating, panmictic structure, or
   inclusion independent of genotype. These statements come from the predicates of the checks
   framework, not from hand-written lists, so the verification system can choose scenarios that
   keep or break an assumption.

**What exists already.** Most of the parts. The stage language, its record and card, the fit
loop (`calibrate_design`), and the `Spec` machinery are all there. Version 3 of the UK
Biobank-like cohort is already split in practice: a population recipe (`UKB_LIKE_V3`) and a
design class (`UKBLikeDesign`) that compiles to stages. What is missing is the formal objects
(profiles, a registry, versions, targets as data, a stored fit record), a home for profiles in
the study spec, and moving one population process, the later move, out of the design and into
the population.

**Plan.** Seven implementation tasks, P0 to P6 (section 8), all popstatgensim. P0 is guidance
for the in-flight density-map task, and needs no task of its own. P1 to P4 are the core:
profile objects, migrating the UK Biobank-like cohort, the generic and null profiles, and the
study spec with a CLI. P5 (stored fit records) and P6 (sampling predicates) follow. An eighth
item, the ascertainment-comparison helper, waits for the user (Q6). Total: about 4-6 working
days of agent time.

**Open questions**: eight, in section 9, each with options and a recommendation.

---

## 1. Inventory: what exists today and where each piece falls

### 1.1 The UK Biobank-like cohort, piece by piece

Sources: `cohort/ukb_like.py`, `mating/presets.py`, `cohort/sampling.py` (`DESIGNS`),
`cohort/calibration.py`, `docs/architecture/ukb_like_cohort.md`.

"Pop" means the piece belongs to the population profile, "Asc" to the ascertainment profile,
and "Joint" to the simulation profile. "Fitted to" names the targets a knob was fitted to: a
**cohort target** is a statistic of UK Biobank participants; a **population target** is a
statistic of the general population, such as from ONS.

| piece | where it lives today | v1 | v2 | v3 | belongs to | fitted to |
|---|---|---|---|---|---|---|
| partner numbers (multi-partner fertility) | `UKB_LIKE*["partners"]`, `mpf_scale` | `uk_1970` | `ukb_parents`, scale 0.25 | `ukb_parents`, scale 0.1 | Pop | **cohort target** (KING second-degree pairs), outer grid: a joint fit |
| offspring numbers | `["offspring"]` | `uk_1970` | `ukb_parents` (ONS mothers' cohorts) | same | Pop | population target (input) |
| mate choice by age | `["age_assortment"]` = 0.9 | yes | yes | yes | Pop | not fitted (spouse age gap is a check) |
| birth years drawn during the run | `["birth_years"]` (`forward`, couple SD 4.3) | yes | yes | yes | Pop | population checks (ONS ages) |
| generations | `["generations"]` = 10 | yes | yes | yes | Pop | set so members have at least six generations above them |
| genome | default `GenomeMap.human_like(10_000)` | yes | yes | yes | Pop (free slot, but the map length affects KING classes, see 2.2) | none |
| founders | `Independent(n)`; v3 spreads them evenly over cells | yes | yes | yes | Pop (free slot) | none |
| twins (identical and fraternal rates) | `["twins"]` | none | none | `mz` 0.0063, `dz` 0.0127 | Pop | population target (2.27% report a multiple birth) |
| map (20 x 30 cells of 20 km, BNG km) | `["map"]` | none | none | yes | Pop | none (cell size chosen on inbreeding) |
| adults' dispersal kernel | `["dispersal"]` | none | none | 0.90 / 25.4 km / 0.03 | Pop | **cohort target** (UK Biobank parent-offspring birthplace bins): joint |
| family moves between births | `["family_moves"]` | none | none | 0.826 / 25.4 km / 0.122 | Pop | **cohort target** (full siblings born apart): joint |
| births per cell | `["births"]` = `fixed` | | | yes | Pop | tried three; kept `fixed` |
| **population density** (in flight, D-0118, task-20261209-190715) | to come | | | yes | **Pop** | population target (census grid) |
| **later move** (`Places.move`, `move_scale`) | in the design, `UKBLikeDesign.move` | none | none | 0.149, mean 80 km | **Pop** (where people live when recruited); today wrongly in the design | **cohort target** (parent-offspring same-center share): joint |
| birth window 1937-1970 | design | yes | yes | yes | Asc | input |
| assessment centers and the 40.2 km reach | design (`UKB_CENTERS`, `reach_km`) | none | none | yes | Asc | input |
| participation rate (`fraction`) | design | 0.026 | 0.0254 | 0.04703 | Asc | cohort targets (inner fit) |
| birth-year deciles, share female, participants per center (`match` terms) | design | none | deciles | all three | Asc | input (matched exactly) |
| referral of parents/children, siblings, twins, mates (`enrich_*`) | design | yes | yes | yes | Asc | cohort targets (inner fit) |
| shared effect by family and center (`family_sd`) | design | none | none | 0 (in, not fitted) | Asc | none |
| **yield** (members per person of a generation) | `["yield"]` | 0.040 | 0.0365 | 0.0189 | **Joint** (a property of the pair) | measured |
| targets (`UKB_FAMILY_COUNTS`, `UKB_TARGETS`, `UKB_GEO_TARGETS`, `UKB_FACTS`, `UKB_CENTER_PARTICIPANTS`) | Python constants in three modules | | | | data of the ascertainment profile `ukb` (cohort targets) and of the population profile (population targets) | |

Three things in this table shape the design.

- **Population knobs fitted to cohort targets.** The multi-partner scale, the two dispersal
  kernels and the later move are population processes, but the only data on them are UK
  Biobank aggregates, which are statistics of the sample. They were fitted in the outer loop,
  under the UK Biobank ascertainment. The simulation profile must own that joint fit (section
  2.3).
- **The later move sits on the wrong side.** It changes where a person lives at recruitment,
  which belongs to the population. Any other residence-based ascertainment would need to see the
  same residences. Today it is a field of the design, applied as a deterministic per-person
  shift (keyed by person index and the stream `"center"`). The migration moves it to the
  population and keeps the same random key, so the members drawn are bit-identical (section 5.3).
- **Yield belongs to neither side alone.** It turns a cohort size into a population size.

### 1.2 Other presets and designs in popstatgensim

| what | where | belongs to | profile it becomes |
|---|---|---|---|
| sampling presets `sparse_window`, `sparse_all_ages`, `dense` | `cohort/sampling.py` `DESIGNS` | Asc | generic ascertainment profiles `window` (birth window and fraction; the three become its named settings) |
| `Cohort.ascertain(prob)`, `unrelated`, `with_parents`, `generations` | `Cohort`, study spec | Asc (analysis steps, not recruitment) | stay as cohort operations; not profiles |
| mating presets `uk_1970`, `ukb_parents`, ONS tables | `mating/presets.py` | Pop building blocks | stay; population profiles refer to them |
| `BirthYearModel.realistic_couples` | `population/ages.py` | Pop building block | stays |
| `Structure.panmictic/islands/grid/map`, `Dispersal` | `population/structure.py` | Pop building blocks | stay |
| founder generators (`Independent`, `Structured`, `Copying`, ...) | `founders/` | Pop building blocks | stay; a profile's founders slot |
| `GenomeMap.human_like` | `genome/map.py` | Pop building block | stays |
| export layouts `ukb_like`, `aou_like`, `finngen_like`, `estonia_like` | `export/presets.py` | neither: how files look | a simulation profile may name a default layout (`ukb_like@3` -> layout `ukb_like`) |
| designed pedigrees (`psgs.pedigree/1`) | `simulation/designed.py` | neither (exact evaluation) | not profiles |

### 1.3 Outside popstatgensim

- **simmgr.** simmgr never reads a population or design directly. It hashes the **complete spec**
  that psgs writes, expands sheets over axes and replicates, and shares nodes by content
  (`population`, `traits`, `cohort`, ... ; integration design 6.1). So simmgr needs **no code
  change** for profiles. A sheet can make an axis of `population.profile.version` or of
  `cohorts[name=c].ascertain.profile`, and every cohort node under one population node shares
  that population. (The collision with the run-size setting, formerly also called "profile",
  is gone: it is now "scale", D-0123, task P8.)
- **falconer benchmarks.** `fam_impute/bench/vs_popstatgensim.py` keeps its own catalog `POPS`
  (`rm`, `bn05`, `mig05`, `am3`, `dense`, `bn05_sparse`, ...). Each entry mixes population
  settings (demes, F_ST, migration, assortative mating, offspring law) with ascertainment
  settings (sampled fraction per generation). These are natural first users of the generic
  profiles of section 6, but moving falconer's catalog is that project's call. This design only
  makes it possible. `bench/j0_headroom.py` calls `ukb_like_cohort` and is the one external
  caller that breaks (section 5.4).
- **psgw theory.** The authoritative document (`relative_covariance.tex`, v2) has population
  assumption boxes (`Random-mating`, `Primary-AM`, `Unrelated-mates`, `Large-Ne`,
  `Founder-equilibrium`, `Discrete-generations`, ...) and **no sampling boxes**. Ascertainment
  appears only informally, in `confounding.tex` (ascertainment as conditioning on a collider).
  The ten named sampling statements of `notes/ascertainment_design.md` (thesisMgr), section 3.1,
  are a proposal. Their ids were to be agreed with the psgw session (F-0), which the user
  deferred on 2026-12-08 together with the rest of the inference side (section 8.1 of that note).
- **Checks.** The predicates cover traits, effects, mating, structure, founders and genome
  (`checks/predicates.py`). None reads a cohort design yet.

---

## 2. The model

### 2.1 Population profile

A population profile is a **family** and its **versions**:

- **Family**: a `Spec` subclass with named, typed and validated parameters, and a builder
  `build(size, seed, **slots) -> PopulationSpec` that writes a complete `psgs.population/1`
  spec. This is the code part; it is what `ukb_like_population` does today.
- **Version**: the parameter values (a YAML file), plus metadata: what the profile **provides**,
  its targets, the scales it was fitted at, its status, and provenance. This is the data part.

```yaml
# profiles/data/population/uk_like/3.yaml (sketch)
profile: {kind: population, name: uk_like, version: 3, status: draft}
family: uk_like            # the Spec class that builds it
params:
  partners: ukb_parents
  offspring: ukb_parents
  mpf_scale: 0.1
  age_assortment: 0.9
  birth_years: {method: forward, couple_sd: 4.3}
  generations: 10
  twins: {mz: 0.0063, dz: 0.0127}
  map: {frame: bng_km, nx: 20, ny: 30, cell: 20.0, origin: [200.0, 120.0]}
  density: gb_census_<year>_20km     # named data grid (P0); uniform when absent
  dispersal: {stay: 0.90, scale: 25.4, long: 0.03}
  family_moves: {stay: 0.826, scale: 25.4, long: 0.122}
  births: fixed
  later_move: {prob: 0.149, mean_km: 80.0}   # moved here from the design (1.1)
slots:                      # free: changing them does not void the fit
  genome: {default: {kind: human_like, n_sites: 10000}, fit_relevant: [map_length]}
  founders: {default: {kind: independent}}
  traits: {default: null}
provides:                   # what an ascertainment profile can rely on
  birth_years: {range: [1890, 1990]}
  sex: true
  twins: true
  positions: {frame: bng_km, at: [birth, home, residence]}
  pedigree_depth: 6         # generations above the youngest eligible people
size: {unit: per_generation, fitted_at: [800000], valid: [200000, 2000000]}
targets: [ons_family_size@1, ukb_birthplace_po@1, ukb_birthplace_fs@1]
provenance: {fit: ukb_like@3, commit: <sha>, date: 2026-12-09}
```

Rules:
- **Sizes are inputs, not part of the identity.** A profile is a recipe at any size. It records
  the sizes it was fitted at and a validity range, because some outputs depend on size (distant
  relatives, inbreeding; `ukb_like_cohort.md` notes that a small population makes everyone a
  distant cousin). Building outside the range is allowed, and the build record says so.
- **Slots versus fitted parameters.** Changing a fitted parameter makes a **modified** profile
  (`uk_like@3+mods`): the overrides are listed in provenance, and the fit no longer vouches for
  it. Changing a slot (traits, founder allele frequencies, number of sites) is normal use. A slot
  can name an aspect that the fit depends on: KING classes depend on the genetic map's length,
  so `genome.map_length` is listed as fit-relevant, but the number of sites is not.
- **Building blocks stay where they are.** The profile refers to mating presets, structures and
  birth-year models. It does not copy them.

### 2.2 Ascertainment profile

Also a family plus versions:

- **Family (the ascertainment function)**: a `Spec` subclass whose fields are the design's named
  knobs, with `to_ascertainment(context) -> Ascertainment`. `UKBLikeDesign` is exactly this
  today. The function may read facts the population provides, such as the map frame, but never
  arrays of individuals.
- **Version**: knob values (from its reference fit), **requires**, targets, and provenance,
  including the population it was fitted on.

```yaml
# profiles/data/ascertainment/ukb/3.yaml (sketch)
profile: {kind: ascertainment, name: ukb, version: 3, status: draft}
family: ukb_centers
params:
  birth_window: [1937, 1970]
  reach_km: 40.2
  centers: ukb_assessment_centers@1        # named data (UK Biobank resource 11002)
  center_shares: ukb_center_participants@1 # Data-Field 54
  year_quantiles: ukb_birth_year_deciles@1
  female_share: 0.544
  fraction: 0.04703
  enrich_parent_offspring: 0.007482
  enrich_siblings: 0.0
  enrich_twins: 0.03261
  enrich_mates: 0.2803
  family_sd: 0.0
requires:
  birth_years: {covering: [1937, 1970]}
  sex: true
  positions: {frame: bng_km, at: residence}
  pedigree_depth: 4                        # degree-3 relatives and KING classes
  twins: optional                          # twin referral is inert without twins, and the record says so
fitted_on: uk_like@3
targets: [ukb_family_counts@1, ukb_geo@1]
```

- **Compatibility** is checked before drawing. Each `requires` entry is matched against the
  population's `provides`, or against the built population itself when no profile is known
  (an ad hoc population). A hard mismatch refuses, with the reason (for example, no positions,
  or a different map frame). A soft one is drawn and named in the record (for example, an
  optional feature missing).
- **Generic profiles take parameters at use.** `uniform(n=..., eligible=...)` has no fixed
  values. Section 6 lists the first ones.

### 2.3 Simulation profile and the joint fit

```yaml
# profiles/data/simulation/ukb_like/3.yaml (sketch)
profile: {kind: simulation, name: ukb_like, version: 3, status: draft}
population: uk_like@3
ascertainment: ukb@3
yield: 0.0189              # cohort members per person of a generation
export_layout: ukb_like    # default file layout (export/presets.py)
fit: fits/ukb_like/3.json  # the fit record (2.5)
overrides: {}              # knob values that differ from either profile's own, if refitted
```

**Which knobs are fitted jointly, and why.** A knob is fitted jointly when its only available
target is a cohort statistic, or when its effect on the cohort's statistics is confounded with
recruitment:

| knob | lives in | why it is joint |
|---|---|---|
| `fraction`, `enrich_*` (inner) | ascertainment | the targets are UK Biobank's counts of relatives per participant, which depend on the population's families (each recruit brings its relatives at the base rate) |
| `mpf_scale` (outer) | population | the only data on half siblings in this era are KING's second-degree pairs in UK Biobank. Geography concentrates relatives near participants, so the same scale gives different counts under v2 and v3 recruitment (0.25 against 0.1) |
| `dispersal`, `family_moves` (outer) | population | birthplace distances of UK Biobank pairs: a population property measured on the sample. Recruitment by reach favors pairs living close |
| `later_move` (outer) | population | the same-center share of parent-offspring pairs: only defined under the center design |
| `enrich_twins` (inner) | ascertainment | identical-twin pairs per participant |

The fit levels stay as they are: **inner** (design knobs on a fixed population, damped Newton
with common random numbers) and **outer** (population knobs, one population per point, design
refitted at each). The simulation profile records both, and writes each knob's value into the
profile it lives in, with provenance `fit: ukb_like@3`. So `uk_like@3` can be used alone, and
its record says which of its values were fitted under UK Biobank recruitment.

For clean ascertainment studies (section 3), how the population was fitted does not matter:
the population is held fixed and only the sample changes. So joint fitting is allowed and
recorded, not avoided.

**Applying an ascertainment profile to another population** has two meanings, and both are
useful:
- **transport** (default): the same mechanism with the same knob values. This asks what UK
  Biobank's recruitment process would draw from population X;
- **refit**: knobs refitted to the profile's targets on population X. This asks what a cohort
  with UK Biobank's observed numbers looks like if drawn from X. A refit is saved as a new
  simulation profile (`ukb_on_<X>@1`) whose `overrides` hold the refitted values.

Because `base: {rate}` is solved on each population's at-risk set, transported rates mean the
same share of the eligible people (Q4).

### 2.4 Registry, naming, versions

- **Reference**: `name@version` (`uk_like@3`), or a bare `name` for the registry's **default
  version** of that name. The default is a pointer in the registry, so switching UK Biobank-like
  from v2 to v3 (D-0113) becomes one edited line, with a decision behind it.
- **Status**: `draft` (may change in place: v3 today, until the density refit holds), then
  `released` (frozen: values, data and code behavior never change; any change is a new version),
  then `retired` (kept and buildable, not listed by default). Only a released version can be a
  default.
- **Identity**: `digest` = SHA-256 of the canonical version dict, with named data arrays
  (density grid, center table) included by their own SHA-256. The digest goes into every build
  record and into the complete spec's provenance.
- **Names** (Q2): population profiles name a place and era (`uk_like`); ascertainment profiles
  name the study (`ukb`); simulation profiles name the study as simulated (`ukb_like`).
- **Code behavior**: a family's builder or ascertainment function carries a behavior version,
  bumped when the same parameters would give different output (integration design 2.4). A
  released profile pins the behavior version it was fitted under, and is refused if the code's
  behavior version moved. The fix is a new profile version or a deliberate refit.

### 2.5 How a fit is stored

`profiles/data/fits/<simulation>/<version>.json`, written by the fit driver (P5):

| field | content |
|---|---|
| `profile`, `digest` | the simulation profile and the digests of both parts at fit time |
| `knobs` | per knob: owner (population or ascertainment), level (inner or outer), start, bounds, fitted value, rounding |
| `targets` | per target: name, value, source, level (cohort or population), use (fit or check), and any correction (the KING/pedigree ratio) |
| `method` | inner: Newton settings, seeds, iterations; outer: grid points and their results |
| `scale` | population size per generation, generations, sites |
| `result` | fit and verification tables (target, achieved, ratio, replicate SD), on the fitted population and on new population seeds |
| `cost` | wall time and peak memory per step (command-scoped, as logged) |
| `code` | git commit, behavior versions |

`ukb_like_cohort.md`'s result tables become generated from fit records (Q8 explains the scope).
The old fits are not re-run: their records are entered from the numbers already in that doc and
in task logs (P5).

### 2.6 Targets as data

Each target set is named and versioned (`ukb_family_counts@1`, `ukb_geo@1`,
`ons_family_size@1`). Each entry holds:
- the statistic's name, which refers to a registered statistic function (`cohort_stats`,
  `geography_stats`, `population_stats`);
- the value;
- the source citation;
- the level (cohort or population).

Only aggregates are stored, never individual-level data. A version of a profile lists the
target sets it answers to, and its card shows achieved against target.

### 2.7 Reproducibility

- `simulation(p).cohort(n, seed)` derives the population seed and the sampling seed from one
  seed (`core.rng` streams) and records both. Either can be given explicitly.
- A build record holds `{profile ref, digest, size, seeds, overrides, behavior versions}`. It is
  written next to the population (`pop.save()`) and the cohort's ascertainment record.
- In a study spec, completion expands the profile into the full spec (section 4.2), so a run
  never depends on the registry once completed. A later edit of a draft profile does not change
  old complete specs. This follows the precedent of `CohortSpec`, which expands a preset name
  so the digest "does not follow later edits of the preset".

---

## 3. Ascertainment studies

The user's 2026-12-08 scope ("I'm not interested in investigating the consequences of
ascertainment just yet") still stands for running studies. D-0119 makes clean studies a goal
of the architecture. This section states what the architecture must make easy. Whether to
build a comparison helper now is Q6.

### 3.1 One population, several ascertainments

One population node and k cohort nodes (simmgr shares the population by content). With
per-person fixed random numbers, two designs that share a stage name draw the same people at
that stage. So the differences between designs are **paired**, and their noise is far below
that of either cohort alone.

**The null ascertainment.** `uniform`: a uniform random sample of the same expected size from
an eligible set, with no other selection. The eligible set is a parameter. Two versions matter:
- **plain null**: everyone in the latest generations, or everyone alive in a calendar window;
- **matched null** (default when paired with a profile): the paired profile's own eligibility
  (birth window) at the same size. It separates "who is eligible" from "how they are
  recruited" (Q5).

**The ablation ladder.** For a stage design such as `ukb@3`, a ladder of nested designs adds one
stage or term at a time. The difference between rungs is that piece's effect:

| rung | design | adds |
|---|---|---|
| 0 | census of the eligible window | (reference: the population truth on the eligible people) |
| 1 | matched null | sampling at the same size |
| 2 | + birth-year deciles and share female | age- and sex-specific participation |
| 3 | + reach (within 40.2 km of a center) | geography of invitations |
| 4 | + participants per center | per-center rates |
| 5 | + referral of parents, children, siblings, twins | family participation |
| 6 | + mates | spouses taking part together (= `ukb@3`) |

The ladder is generated from the design: drop stages or terms in a stated order. It is not
written by hand, so it follows any ascertainment profile.

### 3.2 One ascertainment, several populations

Apply `ukb@3` (transported, 2.3) to `uk_like@3` and to **edits** of it, each changing one
population feature: no family moves; uniform density; random mating instead of age matching;
assortative mating on a trait; higher multi-partner fertility. Edits are modified profiles
(2.1) with their overrides recorded. The question answered is how much of a cohort's structure
comes from the population and how much from recruitment. Under refit (2.3), the question
becomes which populations can reproduce UK Biobank's numbers at all.

### 3.3 What to compare

All quantities are per participant or are distributions, so they do not depend on cohort size.
Most already exist (`family_structure`, `calibration.cohort_stats` and `geography_stats`, the
ascertainment card, `quantities`, the estimators).

| group | quantities | tells |
|---|---|---|
| relatives | pairs per 10,000 by KING class and by true relationship; sibling group sizes; families by number of genotyped parents; related individuals per related pair; participants with 0, 1 or 2+ relatives | the family structure family methods see (N_eff, imputation, pruning) |
| geography | same-center shares by relationship; birthplace distances by relationship; participants per center | how places concentrate relatives |
| composition | birth-year and sex distribution; share by deme or cell | who is in |
| genetic structure | allele frequencies in sample against population (and against the latent p0, D-0099); F_ST between centers; top PCs and their variance; family-scale against population-scale structure in the PCs | what sampling does to structure, in the PC world (no local ancestry) |
| traits | mean and variance of each trait, sample against population; correlations between relatives by type | selection on traits, if a profile selects on them |
| estimators | GREML, HE, RDR, LDSC, family GWAS estimates against the truth on the census cohort | bias attributable to ascertainment |
| sampling statements | which of the read-off statements hold (P6); measured versions from the card | the bridge to methods' assumptions |

**Uncertainty.** Repeat over sampling seeds on one population (paired differences), and over a
few population seeds for the population-level spread. Report both, because they answer
different questions.

---

## 4. Back end

### 4.1 Module layout

```
src/popstatgensim/profiles/
  __init__.py          public API (4.2)
  base.py              Profile, PopulationProfile, AscertainmentProfile, SimulationProfile,
                       Ref ("name@version"), status, digest
  registry.py          discovery of data/, defaults, list/show, compatibility check
  requirements.py      provides/requires vocabulary and the matcher
  targets.py           TargetSet, registered statistic functions
  build.py             build records; seeds; size from yield
  fit.py               the fit driver over calibrate_design (inner), secant steps (ascertainment or
                       post-build population knobs) and an outer grid; fit sheets; writes records
  ladder.py            ablation ladder from a stage design (3.1; only if Q6 says build)
  families/
    uk_like.py         population family (from ukb_like_population, ukb_like_structure, ukb_like_mating)
    generic.py         random_mating, demes, assortative (section 6)
    ukb_centers.py     ascertainment family (from UKBLikeDesign)
    window.py          the SamplingDesign family (v1/v2 UKB, sparse_window, dense)
    uniform.py         the null
    generations.py     sampled fraction per generation (falconer's benchmarks)
  data/
    population/<name>/<k>.yaml
    ascertainment/<name>/<k>.yaml
    simulation/<name>/<k>.yaml
    fits/<name>/<k>.json
    targets/<name>/<k>.yaml
    arrays/<name>.npz   (density grid, center coordinates), each with its provenance and sha256
    registry.yaml       defaults
```

Placement follows the repository's conventions: domain modules stay where they are, the new
package only assembles them, and data are separate from code. `cohort/ukb_like.py` and
`cohort/calibration.py`'s UK Biobank constants are removed (5.2).

### 4.2 Public API (sketch)

```python
import popstatgensim as psg
from popstatgensim import profiles

profiles.list()                                   # table: kind, name, versions, default, status
profiles.show("ukb_like@3")                       # the card: parts, targets, fit summary, statements

sim = profiles.simulation("ukb_like")             # default version
sc = sim.cohort(20_000, seed=1)                   # SampledCohort (population built and run)
pop = sim.population(20_000, seed=1)              # sized from the yield, not run on request

P = profiles.population("uk_like@3")
pop = P.build(n_per_generation=1_000_000, seed=1, traits=arch).run()
P2 = P.modify(family_moves=None)                  # a modified profile; overrides recorded

A = profiles.ascertainment("ukb@3")
A.check(pop)                                      # compatibility report (hard/soft)
sc = A.sample(pop, seed=2)                        # transport; same as sample_cohort(pop, A.design())
A.design()                                        # the Ascertainment (stage language)
U = profiles.ascertainment("uniform", n=20_000, eligible={"birth_year": [1937, 1970]})

profiles.fit("ukb_like@4", start="ukb_like@3", ...)   # P5; writes a fit record
```

`sample_cohort(pop, design)` keeps taking any design. A profile is one more thing it accepts
(`sample_cohort(pop, "ukb@3")`), through `as_ascertainment`.

### 4.3 Specs and serialization

- Profile versions are YAML (the user can read them); fit records are JSON. Both go through
  `Spec.from_dict` and `to_dict`.
- **Study spec** (new keys; schema `psgs.study/1` -> `/2`):

```yaml
population:
  profile: {ref: uk_like@3, n_per_generation: 1000000}   # or {ref: ..., from_cohort: 20000, simulation: ukb_like@3}
  traits: {...}                                          # slots stay ordinary fields
  seed: {project: 1, replicate: 0}
cohorts:
  ukb:  {ascertain: {profile: ukb@3}}
  null: {ascertain: {profile: uniform, n: 20000, eligible: {birth_year: [1937, 1970]}}}
# or one line for the pair:
simulation: {ref: ukb_like@3, n_cohort: 20000}           # expands to population + cohort "ukb_like"
```

  `study.complete` expands each reference into the full population spec and design dict, and
  keeps a `profile` provenance block (`ref`, `digest`, `overrides`). Node identity covers the
  expanded content; the reference is provenance only (2.7). Large arrays use the existing
  `$array` sidecar.
- **Population spec** gains nothing new except fields for what moves out of the design:
  `later_move` on `Structure`, and per-cell sizes from the density grid (already supported:
  `Structure.sizes` per deme).

### 4.4 Checks and predicates

Statements a profile satisfies or violates are **computed**, not typed: the integration design's
rule is that "the set in force at any claim is computed, never typed". Each profile's card runs
the predicates on its expanded spec:

- **Population side**, existing predicates: `mating.is_random` (false for `uk_like`: age
  matching), `mating.no_assortment`, `structure.panmictic` (false for v3), `founders.
  independent_alleles`, `genome.is_unlinked`, the capability-based ones (`No-mutation`, ...).
- **Ascertainment side**, new read-off predicates (P6), one per statement of
  `ascertainment_design.md` 3.1 that can be read off: `ascertainment.uniform`,
  `.relatedness` (a value: at random, enriched or depleted), `.ignorable_genotype`,
  `.no_selection_on_segregation`, `.no_structure.broad`, `.no_structure.fine` (D-0131 replaced
  `.independent` and `.ancestry_neutral`). They take provisional names until F-0 agrees ids with
  psgw (Q7).
- **Joint**: some statements are only decided by the pair. `ignorable_phenotype(trait)` holds
  for `ukb@3` alone (no trait terms), but fails jointly if the trait has a component that reads
  deme or position (a geographic environment) while inclusion reads residence. Joint predicates
  read the pair's expanded study spec.

A test asserts that each released profile's card matches the predicates. A verification plan
can then choose "a scenario that breaks `structure.panmictic`" by asking the registry, not by
writing a spec by hand.

### 4.5 What the version-3 design needs moved

`Places.move` (the later move) becomes a population step: `Population.positions(at=
"residence")`, using the same random key (person index, stream `"center"` renamed but keyed
identically), so members are bit-identical. `Places` keeps the points, `at`, and the nearest-
center lookup, which are ascertainment. `UKBLikeDesign.move` and `move_scale` leave the design.

---

## 5. Migration of `ukb_like_*` (clean break)

### 5.1 Mapping

| today | becomes |
|---|---|
| `ukb_like_cohort(n, version=k)` | `profiles.simulation("ukb_like@k").cohort(n)` |
| `ukb_like_population(n, version=k)` | `profiles.simulation("ukb_like@k").population(n)` |
| `UKB_LIKE`, `UKB_LIKE_V2`, `UKB_LIKE_V3`, `ukb_like_recipe` | `data/population/uk_like/{1,2,3}.yaml` + yields in `data/simulation/ukb_like/*.yaml` |
| `ukb_like_mating`, `ukb_like_birth_years`, `ukb_like_structure` | methods of the `uk_like` family |
| `UKBLikeDesign`, `ukb_like_design(3)` | family `ukb_centers`, version `ukb@3` |
| `DESIGNS["ukb_like_families"]`, `["ukb_like_families_v2"]` | `ukb@1`, `ukb@2` (family `window`) |
| `DESIGNS["sparse_window"]`, `["sparse_all_ages"]`, `["dense"]` | `window` settings: `sparse_window@1`, ... |
| `UKB_CENTERS`, `UKB_CENTER_PARTICIPANTS`, `UKB_REACH_KM` | named data of `ukb@3` |
| `UKB_FAMILY_COUNTS`, `UKB_TARGETS`, `UKB_GEO_TARGETS`, `UKB_FACTS` | target sets `ukb_family_counts@1`, `ukb_geo@1`, ... |
| `DEFAULT_VERSION = 2` | registry default `ukb_like -> ukb_like@2` (until D-0113's switch) |
| `validation/ukb_calibrate.py`, `ukb_family_structure.py`, `ukb_centers_check.py` | the fit driver and verification on profiles (P5) |

Version numbers carry over (`ukb_like@1..3` = v1..v3), so D-0113 and the docs still read
correctly (Q3).

### 5.2 What breaks

- Imports: `cohort.ukb_like_cohort`, `ukb_like_population`, and the other names in the table
  (unless kept as wrappers, Q3).
- Design preset names in `sample_cohort(pop, "ukb_like_families_v2")` and in study specs'
  `ascertain: ukb_like_families_v2` become `ukb@2`. **Old complete specs still run**: they hold
  the expanded stage-language dict, not the name.
- `UKBLikeDesign.move`, `move_scale` and `Places.move` leave the design. The positions at
  recruitment are computed by the population.
- `calibrate_design(pop, design, knobs, targets=UKB_TARGETS)` loses its UK Biobank default for
  `targets`; targets are always named.
- In psgs: `tests/cohort/test_{ukb_like_v3,family_structure,calibration,ascertainment*,
  shared_effects}.py`, `tests/mating/test_twins.py`, `tests/genome/test_compose_on_demand.py`,
  the three validation scripts, and `docs/architecture/{ukb_like_cohort,ascertainment}.md`.
- Elsewhere: falconer `fam_impute/bench/j0_headroom.py` (one call). simmgr, h2est and snipar
  have no callers.

### 5.3 What must not change

- Members drawn: for each of v1-v3, a fixed seed gives the same population and the same cohort
  before and after the migration. Tests compare digests of member index arrays. The v1
  exact-reproduction test (`test_family_structure.py`) keeps passing.
- Fitted values: copied, not refitted.

### 5.4 Order

P2 lands the profiles and removes the old API in one change, with all psgs callers updated.
The falconer caller gets a one-line follow-up task, assigned by the coordinator.

---

## 6. First catalog

| kind | name@version | from | note |
|---|---|---|---|
| population | `uk_like@1`, `@2`, `@3` | `UKB_LIKE*` | `@3` takes the density map (P0) |
| population | `random_mating@1` | generic | one deme, Poisson offspring; falconer's `rm` |
| population | `demes@1` | generic | k demes, F_ST, migration; falconer's `bn05`, `mig05` as settings |
| population | `assortative@1` | generic | primary assortment on a trait; falconer's `am3`, `am6` |
| ascertainment | `ukb@1`, `@2` | `DESIGNS` (family `window`) | |
| ascertainment | `ukb@3` | `UKBLikeDesign` (family `ukb_centers`) | |
| ascertainment | `uniform@1` | new | the null (3.1) |
| ascertainment | `window@1` | `DESIGNS` | `sparse_window`, `sparse_all_ages`, `dense` as named settings |
| ascertainment | `generations@1` | new | fraction sampled per generation (falconer's `fractions`) |
| simulation | `ukb_like@1`, `@2`, `@3` | today's versions | default `@2` until D-0113 |

Other cohorts (All of Us, FinnGen, Estonian Biobank) would come later, as new pairs. The export
layouts for them exist already.

---

## 7. Front end

The integration vision deferred front ends (dashboards, an HTML view) until the user asks. The
user's D-0119 request names front-end re-engineering. "Front end" here means the ways a person
starts a simulation:

**In scope now**
- The Python API of 4.2.
- The study-spec keys of 4.3. They are what simmgr sheets use, so simmgr gains profile axes with
  no code change.
- CLI: `python -m popstatgensim profiles list`, `profiles show REF` (the card as markdown),
  `profiles check POP_DIR ASC_REF` (compatibility). `complete` and `run` accept profile
  references.
- A generated catalog page, `docs/profiles/catalog.md`: every profile, its card, targets
  against achieved, and statements.

**Deferred** (unless the user asks): a profile browser in the simmgr dashboard or the psgw
reader; interactive fitting; plots of ladder comparisons.

---

## 8. Plan

Sizes: **S** = a few hours, under about 300 changed lines. **M** = about a day, 300-1,000
lines. **L** = more than a day. All popstatgensim unless noted. Model: Opus by default; Sonnet
where noted.

| id | task | size | depends on | model |
|---|---|---|---|---|
| **P0** | Guidance to the in-flight density-map task (below). No new task | none | | |
| **P1** | `profiles` core: base classes, `name@version` refs, status, digest, registry and defaults, requirements matcher, target sets, build records. No migration; tests on toy profiles | M | user review | Opus |
| **P2** | Migrate UK Biobank-like v1-v3: families `uk_like`, `window`, `ukb_centers`; data files; later move into the population; bit-identity tests; remove the old API; update psgs callers, validation scripts and docs | L (1.5-2 days) | P1; after the density task merges | Opus |
| **P3** | Generic profiles: `uniform`, `window`, `generations`, `random_mating`, `demes`, `assortative` | M | P1 | Sonnet |
| **P4** | Study spec `/2` keys and `complete` expansion with provenance; CLI `profiles list/show/check`; generated catalog page; an integration test of a simmgr sheet with a profile axis | M | P1-P3 | Opus |
| **P5** | Fit driver (inner and outer levels) that writes fit records; records for v1-v3 entered from the existing numbers (no re-runs); docs tables generated from records (scope per Q8) | M-L | P2 | Opus |
| **P6** | Read-off sampling predicates (provisional names), joint predicates, cards listing statements, a test that cards match predicates | M | P2, Q7 | Opus |
| P7 | Ablation ladder and paired comparison helper (3.1, 3.3) | M | P3; **only if Q6 says build** | Opus |
| P8 | Rename the size "profiles" (toy, full) to "scale" in psgs checks and simmgr sheets (done; D-0123) | S-M, two projects | Q1 (a) | Sonnet |
| ext | falconer: `j0_headroom.py` onto the profile API (one call) | S | P2 | Sonnet |

Order: P1, then P2 and P3 in parallel (both on P1), then P4, P5 and P6. About 4-6 working days
of agent time for P1-P6. The UK Biobank fits are not re-run, so no large compute is needed.

### 8.1 What the density-map task (task-20261209-190715) should do now

Sent to the coordinator during this task:
1. Keep density a population input only: per-cell `Structure.map(n=<sizes>)` and founder
   placement proportional to density. No new design knobs.
2. Ship the grid as named data with a population-side loader and a provenance dict (source,
   license, year, derivation, sha256). The recipe refers to it by name.
3. **Fix or mask a likely bug:** `Dispersal.matrix` weights the long-distance move by destination
   size, but not the local `exp(-d/scale)` kernel. Adults will then move into cells of size 0
   (sea, empty land) and stay childless there. The family moves use the same kernel.
4. Keep the British National Grid km frame, and record any change of extent in `map`.
5. Add no population processes to the design (the later move is already one there; P2 moves it).
6. Label each fitted knob as population or ascertainment, and name its targets, in the fit table.
   Report the new yield.
7. Any version number works (v3 in place while it is a draft, or v4).

---

## 9. Open questions for the user

**Q1. "Profile" already means run size (toy or full) in psgs checks and simmgr sheets. What
should change?**
- (a) Keep "profile" for the new idea, and rename the size setting to "scale" (`--scale toy`).
- (b) Call the new idea something else ("preset", "model") and leave sizes alone.
- (c) Keep both meanings and rely on context.

Recommendation: **(a)**. "Profile" is the user's own word for the new idea. The size setting is
internal and small to rename (task P8).

**Q2. Names of the first profiles.**
- (a) Population `uk_like`, ascertainment `ukb`, simulation `ukb_like`.
- (b) Population `britain_1900_1970` (place and era), ascertainment `ukb`, simulation
  `ukb_like`.
- (c) Other names.

Recommendation: **(a)**. Short names, consistent with today's code and the export layout
`ukb_like`; the era goes in the profile's description.

**Q3. Old entry points (`ukb_like_cohort`, `ukb_like_population`).**
- (a) Remove them (clean break); callers use `profiles.simulation("ukb_like").cohort(n)`.
- (b) Keep them as one-line wrappers over the profile, with no other UK Biobank-specific code
  outside `profiles`.

Recommendation: **(b)**. It is the most-used entry point and costs nothing as a wrapper. The
recipe dicts and design presets are removed either way. Version numbers carry over (v1-v3 become
`@1`-`@3`).

**Q4. When an ascertainment profile is applied to a population it was not fitted on, what should
happen by default?**
- (a) Transport: same mechanism, same knob values ("what UK Biobank's recruitment would draw
  from this population").
- (b) Refit to the profile's targets ("a cohort with UK Biobank's numbers drawn from this
  population"), which costs a fit.
- (c) Refuse unless the user chooses.

Recommendation: **(a)** by default, with (b) available. Transport is the clean comparison;
refit answers a different question and is slower.

**Q5. What is the default null ascertainment for comparisons?**
- (a) Matched null: the same eligibility (birth window) and size as the profile it is compared
  with, with nothing else.
- (b) Plain null: a uniform sample of everyone in the latest generations.
- (c) Both, always reported side by side.

Recommendation: **(a)**. It isolates "how people are recruited" from "who is eligible". The
plain null stays available.

**Q6. Build the ascertainment-comparison helper now (the ablation ladder and paired comparisons,
P7)? On 2026-12-08 the user deferred studying ascertainment's consequences; D-0119 names clean
studies as a goal.**
- (a) Build the architecture only (P1-P6). Defer P7 until the user wants to run a study.
- (b) Build P7 now as well, with no studies run.

Recommendation: **(a)**. P1-P6 already make the studies a few lines of code; the helper is
quick to add when needed.

**Q7. Sampling predicates (P6): ids for the read-off statements ("inclusion does not depend on
genotype", ...).**
- (a) Implement now, under the provisional names of `ascertainment_design.md` 3.1, and rename
  when psgw sampling boxes are agreed (F-0).
- (b) Wait for F-0 before implementing.
- (c) Agree the names with the user now, then implement.

Recommendation: **(a)**. The predicates are cheap and make profile cards informative. Renaming
later is mechanical.

**Q8. Fit records and the long UK Biobank-like document.**
- (a) Store fit records as data, and generate the result tables of `ukb_like_cohort.md` from
  them; the prose (why each choice was made) stays hand-written.
- (b) Store fit records, and keep the document fully hand-written.
- (c) No fit records; keep today's docs and constants.

Recommendation: **(a)**. Tables then cannot drift from the fitted values. The history of
earlier attempts stays in the prose.

---

## 10. What this design does not settle

- Whether population knobs should be refitted to population-level targets where public data
  exist (for example, ONS half-sibling counts, if a usable source turns up). Today's joint fits
  stand and are recorded.
- Inference-side use (methods declaring sampling assumptions, the benchmark matrix F-3):
  deferred by the user on 2026-12-08.
- Profiles for other biobanks, and real-data founders (paradigm A, D-0002/D-0003).
