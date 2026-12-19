# Writing profiles

How to add a population, ascertainment or simulation profile, or a target set, to
`popstatgensim.profiles`. The design and its reasons are in
`docs/architecture/profiles_design.md` (D-0119); this page is the working reference for the code
that exists: P1 (the core), the generic profiles (P3, section 10) and the UK Biobank-like ones
(P2, section 11).

## 1. The three kinds, and references

| kind | code part | data part | example reference |
|---|---|---|---|
| population | a `PopulationFamily` | `data/population/<name>/<k>.yaml` | `population:uk_1900_1970@3` |
| ascertainment | an `AscertainmentFamily` (the ascertainment function) | `data/ascertainment/<name>/<k>.yaml` | `ascertainment:ukb_like@3` |
| simulation | none (pairs the two) | `data/simulation/<name>/<k>.yaml` | `simulation:ukb_like@3` |
| target set | none (registered statistics) | `data/targets/<name>/<k>.yaml` | `targets:ukb_family_counts@1` |

Each kind is its own name space, so an ascertainment profile and a simulation profile can share a
name (D-0125: both are `ukb_like`). That is why **every written or logged reference names its
kind**. The accessors (`profiles.population(...)`, the `population:` field of a simulation
profile) imply the kind, so `"uk_1900_1970@3"` is read there, but it is always written back as
`population:uk_1900_1970@3`. Without `@k` a reference means the registry's default version.

Names are lowercase letters, digits and underscores. Versions are integers from 1.

## 2. A family

A family is a `Spec` subclass, registered by its `kind`, whose fields are the profile's
parameters (typed, coerced and validated like any spec).

```python
from popstatgensim.profiles import PopulationFamily, AscertainmentFamily

class UK1900(PopulationFamily, kind="uk_1900_1970"):
    behavior = 1                      # bump when the same parameters would give other output
    data_fields = ("density",)        # fields that name a dataset (section 5)

    mpf_scale: float
    density: str | None = None
    generations: int = 10

    def build(self, n_per_generation, slots, data) -> dict:
        """The psgs.population/1 spec as a dict, without `seed` (the profile sets it).
        `slots` has every slot of the version (given or default); `data["density"]` is the
        Dataset (`.load()`)."""
        ...

    def slot_aspect(self, slot, aspect, value):
        """Only if a version lists fit-relevant aspects of a slot (e.g. genome.map_length)."""
        ...

class UKBCenters(AscertainmentFamily, kind="ukb_centers"):
    behavior = 1
    fraction: float
    reach_km: float = 40.2

    def to_ascertainment(self, facts, data):
        """An Ascertainment (the stage language). `facts` is what the population provides
        (the `provides` vocabulary, section 4), possibly empty; never arrays of individuals."""
        ...
```

Put the module in `profiles/families/` and import it in `profiles/families/__init__.py`; the
registry imports that package before reading a population or ascertainment version. A family
defined elsewhere (a test, a user's own module) registers itself when its module is imported.

Population and ascertainment families have separate name spaces of kinds.

## 3. A version

```yaml
# data/population/uk_1900_1970/3.yaml
profile:
  kind: population
  name: uk_1900_1970
  version: 3
  status: draft                 # draft | released | retired
  description: Britain-like families born about 1900-1970 on a map of Britain
family: uk_1900_1970
behavior: 1                     # the family behavior it was made with (required once released)
params:                         # the fields this version fixes
  mpf_scale: 0.1
  density: gb_1975_20km
slots:                          # free inputs; changing them does not void the fit
  genome: {default: {kind: human_like, n_sites: 10000}, fit_relevant: [map_length]}
  traits: {default: null}
provides:                       # what an ascertainment can rely on (section 4)
  birth_years: {range: [1890, 1990]}
  sex: true
  twins: true
  positions: {frame: bng_km, at: [birth, home]}
  pedigree_depth: 6
size: {unit: per_generation, fitted_at: [800000], valid: [200000, 2000000]}
targets: [targets:ons_family_size@1]
provenance: {fit: simulation:ukb_like@3, commit: <sha>, date: 2026-12-09}
digest: <sha256>                # required once released (section 6)
```

An **ascertainment** version has `family`, `behavior`, `params`, `requires` (section 4),
`fitted_on` (a pinned population reference), `targets`, `provenance` and `digest`.

A **simulation** version:

```yaml
profile: {kind: simulation, name: ukb_like, version: 3, status: draft}
population: population:uk_1900_1970@3       # pinned
ascertainment: ascertainment:ukb_like@3     # pinned
cohort_yield: 0.0189        # cohort members per person of a generation
export_layout: ukb_like     # default file layout (export/presets.py)
fit: fits/ukb_like/3.json   # the fit record (P5)
overrides: {}               # {population: {...}, ascertainment: {...}} after a refit
targets: []
provenance: {}
```

The key is `cohort_yield` (the design's sketch says `yield`, a Python keyword).

**Per-generation yields.** One `cohort_yield` assumes every generation the cohort draws from has
the same size. A population with a size trajectory (version 6's size curve and its England and
Wales births tail, D-0174) states the yield of each generation instead, in place of
`cohort_yield` (give one or the other; versions 1-5 keep `cohort_yield`):

```yaml
generation_yields:
  values: {0: 0.0008003, -1: 0.02322, -2: 0.003537}   # y_g; 0 the latest, -1 the one before
  se: {0: 0.000015, -1: 0.000061, -2: 0.000055}       # standard errors (optional)
  measured: {n_per_generation: 300000, ...}            # the conditions they were measured under
```

`y_g` is the fraction of generation `g` that ends up in the cohort: cohort members born in
generation `g` over that generation's size, measured from simulated cohorts. Generations that
contribute nothing are left out. **The convention:** `n_per_generation` (the size a population is
built at, `size.fitted_at`, the build record's `n_per_generation`) is the size of the **latest**
generation; the other generations follow the population's trajectory, `s_g` = generation `g`'s
target size over the latest's (`PopulationProfile.relative_sizes(n)`, from the family's
`generation_sizes`). For `uk_1900_1970@6` the 6 tail generations scale with the latest and the
generations above the tail follow the size curve's census, which does not scale (the step at the
join, D-0174); the generations a UK Biobank-like cohort draws from (0, -1, -2) are all in the
tail, so their `s_g` do not depend on the size. The latest generation's size is

    N_latest = n_cohort / sum_g s_g y_g          (rounded up to an even number)

(`profiles.build.size_from_generation_yields`; solved by fixed-point iteration when `s_g` depends
on the size). With constant sizes (`s_g = 1`) this is `n_cohort / sum_g y_g`, the old formula.
`sim.cohort_yield` is then derived, `sum_g s_g y_g` (cohort over the latest generation, for the
profile's own trajectory), so readers of the single yield keep working; `sim.cohort_split()` is
the expected share of the cohort from each generation, shown in the profile's card and stored
in the build record's `size` (`generation_yields`, `relative_sizes`, `expected_split`). Only
`values` enters the digest. The fit driver records the yields it measures (knob
`generation_yields`, level `measured`) and writes them into a refit of a profile that has them.

**Fixed and free parameters.** A family field the version's `params` sets is *fixed*; any other
is *free*. `profile.modify(**changes)` (or keyword arguments to the accessors) sorts the changes:
a fixed field given a new value is an **override** (the profile is *modified*, label
`...@3+mods`, and the fit no longer vouches for it); a free one is a **use** parameter (ordinary
use: `profiles.ascertainment("uniform", fraction=0.1)`). Both are recorded in build records.
Free fields without a default must be given before the profile can be built or drawn.

**Slots** (population profiles) are inputs such as the genome, the founders or the traits. They
are given at build time, `P.build(n, seed, traits=arch)`, and are passed to the family's `build`.
A slot's `fit_relevant` aspects are compared with the default's (`slot_aspect`); a difference is
noted in the build record.

## 4. Provides, requires and the matcher

| feature | provides | requires |
|---|---|---|
| `birth_years` | `{range: [first, last]}` or `true` | `{covering: [first, last]}` or `true` |
| `sex` | `true` | `true` |
| `twins` | `true` / `false` | `true` |
| `positions` | `{frame: <name>, at: [birth, home, ...]}` | `{frame: <name>, at: <where or list>}` |
| `pedigree_depth` | generations above the youngest people | the depth needed |

Any requirement may be `optional`. `A.check(pop)` compares `requires` with the population's
profile's `provides` (kept in its build record), or with what can be read off a population built
without a profile (`profiles.observe`). Findings are:

- **hard** (the draw is refused with `IncompatibleError`): no birth years in the window, no
  positions, a different frame, positions not provided where needed, no twins when required,
  no sexes;
- **soft** (drawn, named in the build record): an optional feature missing, birth years covering
  only part of the window, a shallower pedigree, a frame that cannot be read off a built
  population;
- **ok**.

New features: `profiles.register_feature(Feature(...))`
(`profiles.requirements.Feature`).

## 5. Datasets

A family field listed in `data_fields` names a dataset; a family whose field selects data by
another value extends `dataset_refs` (the `founders` field: `realistic` names the spectrum
`ukb_array`). Datasets are the population grids of `population.maps` (`gb_1975_20km`), the
allele frequency spectra of `founders.spectra` (`ukb_array`), each with the sha256 of its
registry entry, and the files of a root's `arrays/`: `<name>.npz` with a sidecar `<name>.yaml` holding `sha256` (of the `.npz`
file's bytes) and `provenance` (source, license, year, derivation). `Dataset.load()` checks the
file against the sha256. A profile's digest includes the sha256 of each dataset it names.

## 6. Status, digests and release

- `draft`: may change in place. Its build records say so.
- `released`: frozen. Values, data and code behavior never change; any change is a new version.
  The version must pin `behavior` and record `digest`.
- `retired`: kept and buildable, not listed by default.

Only a released version can be a registry default.

`profile.digest` is the sha256 of the canonical content that determines output and compatibility:
the family, the behavior version, the parameters the version writes (plus overrides and use
parameters), the slots, `provides` or `requires`, the sha256 of each dataset, and for a
simulation profile the parts' digests, the yield and the export layout. It does not cover status,
description, targets, provenance or `fitted_on`. Defaults of fields the version does not write
are the family's, governed by its behavior version.

**To release** a version: load it as a draft, copy `profile.digest` into its `digest:` field, set
`behavior:` to the family's `behavior` and `status: released`. From then on the profile is
refused at use (build, design, sample) when its content no longer matches the recorded digest or
the family's behavior moved; `profiles.registry().validate()` lists such problems. The cure is a
new version or a deliberate refit, never an edit.

## 7. Target sets

```yaml
# data/targets/ukb_family_counts/1.yaml
profile: {kind: targets, name: ukb_family_counts, version: 1, status: released}
description: Relatives per participant (KING classes)
level: cohort                   # default level of the entries
source: <citation>              # default source of the entries
entries:
  - {name: first_degree_per_10k, statistic: cohort_stats, key: first_degree, value: 123.4,
     use: fit}
  - {name: same_center_po, statistic: geography_stats, key: po_same_center, value: 0.5,
     use: check, correction: {king_to_pedigree: 0.97}}
```

Only aggregates (a number, a list or a dict of numbers), never individual-level data. A statistic
is registered once, `@profiles.register_statistic("cohort_stats", "cohort")`, as
`f(subject, **options) -> float | dict`. `TargetSet.evaluate(cohort)` computes each statistic
once; `TargetSet.compare(achieved)` returns rows of target, achieved and ratio.

## 8. Registry and defaults

`profiles/data/registry.yaml`:

```yaml
defaults:
  simulation: {ukb_like: 3}
  population: {uk_1900_1970: 3}
  ascertainment: {ukb_like: 3}
```

`profiles.Registry(roots=[...])` adds roots of one's own after the package's; a version may be
defined in one root only, and a later root's defaults replace earlier ones.
`profiles.use_registry(reg)` makes a registry the default inside a `with` block.
`Registry.validate()` reads every document and checks defaults (exist, released), target sets
and `fitted_on` (exist), simulation parts (no hard finding), statistics (registered) and the
integrity of released versions. A test runs it on the package registry, so a broken data file
fails the suite.

## 9. Use, seeds and build records

```python
from popstatgensim import profiles

sim = profiles.simulation("ukb_like")         # default version
sc = sim.cohort(20_000, seed=1)               # population sized from the yield, run, sampled
pop = sim.population(20_000, seed=1)          # the population only (run=False: not run)
P = profiles.population("uk_1900_1970@3")
pop = P.build(1_000_000, seed=1, traits=arch) # P.spec(...) for the complete population spec
A = profiles.ascertainment("ukb_like@3")
A.check(pop); A.design(); A.sample(pop, seed=2)
sample_cohort(pop, "ascertainment:ukb_like@3")   # the same, through the cohort API
profiles.build_record(sc)                     # {"population": {...}, "cohort": {...}}
```

`sim.cohort(n, seed)` derives the population and sampling seeds from one seed
(`profiles.derive_seeds`: the streams `profiles:population` and `profiles:sampling`); either can
be given instead (`population_seed=`, `sampling_seed=`). The population has
`size_from_yield(n, cohort_yield)` people per generation (rounded up to an even number), or, with
per-generation yields, `size_from_generation_yields` people in the latest generation (above).

An ascertainment profile drawn from a population it was not fitted on is **transported**: the
same mechanism and knob values (D-0127). The cohort's build record says `mode: transport` and
from which population; `mode: fitted` when drawn from its own `fitted_on`, and `mode:
unfitted` for a generic profile that has no `fitted_on`. Refitting is the fit
driver's job (P5) and is saved as a new simulation profile.

A **build record** (`BuildRecord`, schema `psgs.profile_build/1`) holds the profile's label and
digest, its parts (simulation), status, size (and whether it is inside the valid range), seeds,
overrides and use parameters, slots given, behavior versions, the transport mode, what the
population provides, the compatibility report, and notes. A population keeps it in its saved
state (`pop.save()`); a sampled cohort in its ascertainment record (`SampledCohort.save`).

## 10. The generic profiles (P3)

Population profiles (`profiles/families/generic.py`; fixed: the number of generations; the rest
is given at use, so `profiles.population("demes", fst=0.05, migration=0.2)` is ordinary use, not a
modification). All draw birth years during the run, so they provide `birth_years: true` (range
not stated), `sex` and `pedigree_depth`; slots `genome` (default 2000 sites on two chromosomes of
one Morgan each; a dict or a `GenomeMap`) and `traits`.

| profile | free parameters | notes |
|---|---|---|
| `random_mating@1` | `generations` (5), `offspring_pmf` (Poisson), `keep_genotypes`, `track_origin`, `founders` (`independent`) | one panmictic population |
| `demes@1` | the above, `k` (2), `fst` (0.05), `migration` (0) | island model; `n_per_generation` is split evenly |
| `assortative@1` | the above, `trait` (`y`), `r` (0.3); `generations` 8 | default `traits` slot is one trait `y` |

Ascertainment profiles (`families/uniform.py`, `window.py`, `generations.py`):

| profile | what | requires |
|---|---|---|
| `uniform@1` | `n` or `fraction`, `eligible` (filters of `AtRisk`); the null | nothing |
| `window@1` | the fields of `SamplingDesign`: `birth_window`, `fraction`, `n`, `enrich*`, `year_quantiles` | birth years |
| `sparse_window@1`, `sparse_all_ages@1`, `dense@1` | the presets of `cohort.sampling.DESIGNS`, as fixed versions of `window` | birth years covering their window |
| `generations@1` | `fractions`, oldest first, for the last generations | pedigree depth 2 |

`profiles.matched_null(A, sc)` is the matched null (D-0128, the default comparison): a `uniform`
profile with the eligible set of the design `A` (read from its stages) and the size of the cohort
`sc` drawn from it (or `n=`/`fraction=`); `profiles.plain_null(n=..., generations=2)` is the plain
null. Draw the null from the same population as the design it is compared with. Its stage has its own
name, so its people are not paired with the design's (they are with another null of the same size).

**Founders.** All three take `founders`: `independent` (the default: sites in linkage
equilibrium at frequencies uniform on 0.05-0.95, so theory checks stay exact) or `realistic`
(`founders.realistic`, D-0134, D-0135: `Copying` with a panel of 13 haplotypes and 417 switches
per Morgan over the UK Biobank array's allele frequency spectrum, with sites of minor allele
frequency below 1/26 drawn without LD by the rare-variant overlay; for `demes`, over the islands'
Balding-Nichols tree with that spectrum at the root). `profiles.population("random_mating",
founders="realistic")` is ordinary use; the profile then names the spectrum as a dataset, so its
digest covers it. Realistic founders need a linked genome, and their LD shows only at a density
of tens of sites per cM or more (the array has about 200). The overlay keeps the rare sites
polymorphic (89% of the array's sites with 150,000 founders, heterozygosity 0.156), but they
carry no LD, which halves the mean LD Score among sites with MAF of at least 1%. They are drawn on demand, like independent
ones, by default (`storage_options: {lazy_founders: false}` draws every founder allele up front;
the genotypes are identical). The model, its
parameters and their sources are in
[../architecture/ukb_like_cohort.md](../architecture/ukb_like_cohort.md#founders-realistic-founders-version-4).

### Falconer's benchmark populations

`fam_impute/bench/vs_popstatgensim.py` keeps `POPS`; each entry is a population profile plus an
ascertainment profile (genome and trait are slots, built by the caller):

| `POPS` key | population profile | ascertainment profile |
|---|---|---|
| `rm` | `random_mating` | `generations(fractions=(0.2, 0.35, 0.6))` |
| `rm_unl` | `random_mating(track_origin=True, keep_genotypes="all")`, genome `unlinked_sites` | same |
| `bn005`, `bn05` | `demes(fst=0.005 / 0.05, migration=0)` | same |
| `mig05` | `demes(fst=0.05, migration=0.2)` | same |
| `am3`, `am6` | `assortative(r=0.3 / 0.6)` (8 generations) | same |
| `dense` | `random_mating(offspring_pmf=DISPERSED)` | `generations(fractions=(0.1, 0.5, 1.0))` |
| `bn05_sparse`, `mig05_sparse` | `demes` as above at 4 times the size | `generations(fractions=(0.03, 0.06, 0.12))` |

Falconer's "20 / 35 / 60%" are exact independent draws per generation, as `generations` does
(its own random numbers, not falconer's `rng`, so the people differ for the same seed).

## 11. The UK Biobank-like profiles (a worked example)

| reference | family (module `profiles/families/ukb_like.py` unless noted) | what |
|---|---|---|
| `population:uk_1900_1970@1..5` | `uk_1900_1970` | mating, birth years, generations; `@3` adds twins, the 1975 density map (`density: gb_1975_20km`, a dataset), dispersal, family moves and the later move; `@4` adds realistic founders; `@5` adds crossover interference (`interference_nu: 4`) |
| `ascertainment:ukb_like@1`, `@2` | `window` (section 10) | birth window, fraction, referral of first-degree relatives and mates (a `SamplingDesign`); `@2` adds birth-year deciles |
| `ascertainment:ukb_like@3`, `@4`, `@5` | `ukb_centers` | reach of the 22 assessment centers at `residence`, participation by center, birth year and sex, referral |
| `simulation:ukb_like@1..5` | (pairs) | the pairs, with the yields 0.040, 0.0365, 0.0272, 0.0272 and 0.0272 |
| `simulation:ukb_like@6` (draft) | (pair) | `population:uk_1900_1970@6` (size curve, births tail) with `ascertainment:ukb_like@5`; per-generation yields (`generation_yields`) |
| `targets:ukb_family_counts@1`, `ukb_geo@1`, `ukb_facts@1` | statistics `cohort_stats`, `geography_stats`, `population_stats`, `cohort_composition` (`cohort/calibration.py`) | UK Biobank's aggregates |

**Crossover mode (D-0158).** No profile sets the store's crossover mode, so every profile
(`uk_1900_1970`, `ukb_like@4` and `@5`, the generic and simple ones) uses the store's default,
keyed crossovers: each meiosis is drawn from a counter-based generator keyed by (seed, child,
parent), only when a genome is read. The stream mode stays available with
`storage_options: {crossover_draw: stream}` in the population spec. A seed gives other genomes
than before the change (same genealogy and law); the completed spec and saved populations record
the mode used. Where every genome is needed as it is made (traits evaluated each generation,
which can feed back into mating) the keyed records are drawn in full, with a `KeyedFullDraw`
warning, and nothing is saved over stream.

Versions 1 to 7 are released; the registry's defaults are version 7 (since 2026-12-18, D-0214; version 5 from 2026-12-11, version 4
before). Versions 6 and 7 were released unchanged (digests as drafted); 6 adds the fitted size
curve, 7 the dispersal history. **Version 5** (`population:uk_1900_1970@5`, `ascertainment:ukb_like@5`,
`simulation:ukb_like@5`) is version 4 with crossover interference in meiosis (D-0145): the
population family's field `interference_nu` (default None, Haldane's meiosis) is 4, and the
family sets it on the genome slot's map (`GenomeMap.with_interference`; a genome slot that sets
another value is refused). Meioses draw from their own random stream, so the genealogy,
recruitment and fit are version 4's; only the genomes differ. Studies pinned to version 4 keep
Haldane's meiosis. The population statement `genome.no_interference` is violated for version 5.
**Version 4** (`population:uk_1900_1970@4`, `ascertainment:ukb_like@4`, `simulation:ukb_like@4`)
is version 3 with realistic founders (`founders: realistic`, D-0134, D-0135). The family's field `founders` (default `independent`) is what
changes, and version 3's genealogy, recruitment and fit carry over unchanged (the founders'
genotypes do not enter the genealogy). Version 3's population **provides**
positions `at: [birth, home, residence]` in the frame `bng_km`, and its ascertainment
**requires** `at: residence`. `residence` is where a person lives after the population's
**later move** (`Structure.later_move`, a `population.LaterMove`): a population process,
so every ascertainment drawn from one population sees the same residences
(`Population.positions(idx, at="residence")`; the home when the structure has no later move).

The population family's slots are `genome` (fit-relevant aspect `map_length`), `traits`,
`storage`, `storage_options` and `keep_genotypes`. A null map for version 3 is
`profiles.population("uk_1900_1970@3", density=None, grid=UNIFORM_MAP)`
(`profiles.families.ukb_like.UNIFORM_MAP`): `density` is fixed, so the profile becomes modified;
`grid` is free, a use parameter. The family's parts are also available alone
(`.family.mating()`, `.family.birth_year_model()`, `.family.structure(n)`), and the
ascertainment family's knobs can be refitted with `calibration.calibrate_design(pop,
profiles.ascertainment("ukb_like@3").family, knobs, targets="targets:ukb_family_counts@1")`.

## 12. Statements and cards (P6)

What holds in a profile is **computed** from its specification, never typed (design section
4.4). `profiles.statements(ref)` returns `{predicate: Outcome}` for three sides:

- **population**: the structural predicates of `checks.predicates` (`mating.is_random`,
  `mating.no_assortment`, `mating.no_selection`, `structure.panmictic`,
  `structure.no_migration_between_differing_demes`, `founders.independent_alleles`,
  `genome.is_unlinked`, `genome.no_interference`), on the profile's complete spec at its fitted size (or 1,000 per
  generation) with default slots;
- **ascertainment** (the design alone, on any population): `ascertainment.uniform`,
  `.relatedness`, `.ignorable_genotype`, `.no_selection_on_segregation`, `.no_structure.broad`,
  `.no_structure.fine`;
- **joint** (a simulation profile: the design on its population): `joint.ignorable_genotype`,
  `.no_selection_on_segregation`, `.no_structure.broad`, `.no_structure.fine`,
  `.ignorable_phenotype` (per trait; `not_applicable` when the population has no traits).

Structure has two scales (D-0131). `no_structure.broad` is broken by sampling on deme, ancestry
label, region or place, or a trait that differs between demes (jointly: only when the population
is structured). `no_structure.fine` is broken by sampling that takes people of the same family
lineage more often than uniform sampling would: family referral, shared effects or whole units by
family, a kinship-proportional liability, and a place or a deme when the population keeps
relatives close together (short dispersal, families that move together, demes that do not mix).
On the design alone a place or deme read breaks both. `ascertainment.relatedness` is a **value outcome** (`Outcome.value`): `at_random` (verdict
`holds`), `enriched` or `depleted` (verdict `violated`; `mixed` if a design does both), against
uniform sampling of the same size from the same eligible population (the matched null, D-0128).
Family referral is relatedness *enriched* and fine structure violated. Pruning to unrelated people
(the cohort's `unrelated`) and keeping members whose parents have genotypes (the cohort's
`with_parents`) are analysis steps and no sampling statement reads them (so `with_parents` does not
break `uniform`); a stage that admits only unrelated people would read as *depleted*.

The sampling predicates live in `checks/sampling.py` and are registered named predicates, so they
also evaluate on a study spec (`{"named": "joint.no_structure.fine", "args": {"cohort": "ukb"}}`
reads `cohorts.ukb.ascertain` and `population`). **Their names are provisional** (D-0120): they
follow `ascertainment_design.md` 3.1 as revised by D-0131 and will be renamed when psgw's
sampling boxes are agreed.
A design-alone `violated` can turn into a joint `holds`: a deme term is harmless in a panmictic
population, a trait term in a trait with no genetic part. The module notes list the rules.

`profiles.card(ref)` is the markdown card: header (label, description, status, digest), parts
or family and parameters, targets, the fit (a hook until fit records exist: "No fit record
yet."), and one table per side (statement, verdict or value, why with the spec paths). A
target set's card lists its entries. Cards hold aggregates only. A free parameter without a default is filled from
the family's `card_use` to read the design (the null reads `fraction=0.01`), and the card says so.
A test checks that every registered profile's card shows the verdicts the predicates compute.

## 13. Profiles in a study spec, and on the command line (P4)

A study sheet names profiles with three keys (`profiles/study.py` has the full rules):

```yaml
population:
  profile: {ref: population:uk_1900_1970@3, n_per_generation: 1000000, params: {}}
  traits: {...}                       # slots stay ordinary fields
  seed: {project: 1, replicate: 0}
cohorts:
  ukb:  {ascertain: {profile: ascertainment:ukb_like@3}}
  null: {ascertain: {profile: ascertainment:uniform, n: 20000,
                     eligible: {birth_year: [1937, 1970]}}}
# or, for a pair:
simulation: {ref: simulation:ukb_like@3, n_cohort: 20000}   # population + cohort "ukb_like"
```

- Next to `population.profile` only `seed` and the profile's slots may be given; its parameters
  change through `params` (overrides make it `+mods`, free ones are use parameters).
- The other keys of `ascertain: {profile: ...}` are the profile's parameters. With a profile
  population, `requires` is matched against `provides` at completion (hard mismatches are refused)
  and the mode (`fitted`, `transport`, `unfitted`) is recorded.
- `simulation: {ref, n_cohort, cohort, population, ascertainment}` writes `population.profile`
  (sized from the yield) and the cohort `cohort` (default: the profile's name); `population` and
  `ascertainment` change the parts' parameters. The study's own seeds are used.
- `complete` pins each reference, writes the expansion (the population's fields, the cohort's
  `design`) and a `provenance` block beside each key, and keeps the keys, so simmgr can make axes
  of `population.profile.ref` or `cohorts.<name>.ascertain.profile`. A completed spec never needs
  the registry again; an edited request in a completed spec is refused. The reference is
  provenance, not identity: the population node, the seed and the cohort node are taken without
  it, so a study written out by hand with the same content shares their nodes.

Command line:

```
python -m popstatgensim profiles list [--kind KIND] [--all] [--json]
python -m popstatgensim profiles show simulation:ukb_like@3 [--json]
python -m popstatgensim profiles check POP_DIR_OR_REF ascertainment:ukb_like@3   # exit 1: hard
python -m popstatgensim profiles catalog -o docs/profiles/catalog.md
python -m popstatgensim profiles validate
python -m popstatgensim profiles fit SHEET_OR_REF [flags] -o record.json --save ROOT NAME@VERSION
python -m popstatgensim complete study.yaml --profiles-root ROOT   # also run and profiles
```

`--profiles-root DIR` (repeatable) adds a registry root to the package's, so a study sheet can name
a draft that `profiles fit --save` wrote there (section 14). The completed spec needs no registry.

The catalog page `docs/profiles/catalog.md` is generated (`profiles.catalog`); a test fails when
it is stale, so regenerate it after changing a profile. One function, `profiles.catalog.summary`,
renders a profile for `show` and the catalog; the profile card replaces it.

## 14. Fit records and the fit driver (P5)

A simulation profile's `fit:` names its **fit record**, a JSON file under the registry root
(`fits/<name>/<k>.json`, schema `psgs.profile_fit/1`, module `profiles.fit`); `fit` is not part of
the digest, so linking or correcting a record does not change a released profile.
`sim.fit_record()` reads it as a `FitRecord`, and `Registry.validate()` checks that it is for that
profile and that the parts' digests it vouches for are the profile's.

| key | content |
|---|---|
| `profile`, `digests` | the simulation profile; the digests of it and of both parts |
| `how`, `date` | `fit_driver` (written by `profiles.fit.fit`) or `entered` (from existing numbers) |
| `scale` | population size per generation, generations, sites, seeds |
| `knobs` | per knob: `name`, `owner` (`population`, `ascertainment`, `simulation`), `level` (`inner`, `outer`, `secant`, `measured`, `input`, `fixed`), `target`, `value`, and as known `start`, `bounds`, `previous`, `fitted_to`, `note` |
| `targets` | per target: `name`, `set` (the target set), `value`, `level`, `use`, `correction` |
| `method` | `inner` (Newton settings, seeds, iterations, corrections, history), `secant` (one-knob steps), `outer` (grids: `name`, `params`, `points` with `chosen`, `rule`) |
| `results` | named results (`fitted`, `new_3x20k`, ...): what was run (population, seeds, cohorts) and `rows` of `quantity`, `label`, `target`, `achieved`, `sd`, `ratio`, `unit`, `text` |
| `cost`, `code`, `provenance`, `notes` | wall time and peak memory per step; git commit and behavior versions; sources |

Only aggregates, never individual-level data: the constructor refuses anything but numbers,
strings, booleans and short lists or mappings of them.

**The fit driver** refits a simulation profile (D-0127: refit is explicit):

```python
from popstatgensim import profiles
from popstatgensim.profiles.fit import fit

rec = fit("simulation:ukb_like@3", n_per_generation=800_000, seed=11,
          knobs={"fraction": "deg2+3", "enrich_siblings": "FS",
                 "enrich_parent_offspring": "PO", "enrich_mates": "two_parent_ratio"},
          secant={"enrich_twins": "MZ"}, rounds=2, iters=8, seeds=(1, 2, 3, 4),
          outer={"mpf_scale": [0.1, 0.2]}, outer_targets=["deg2"])
rec.save_profile(root, "ukb_on_x", 1)   # a draft simulation profile with the refit as overrides
```

Each point of `outer` (population parameters; every combination) gets its own population; on it
the inner knobs are fitted (`calibration.calibrate_design`, KING/pedigree ratio of `deg2+3`
applied), then each `secant` knob, `rounds` times; verification cohorts on fresh sampling seeds
give the point's results, and the point closest to `outer_targets` (sum of squared log ratios)
is chosen.

**Knobs of either part.** A knob is a parameter of the ascertainment or the population part; a
dotted name (`later_move.prob`) is a key of a mapping parameter, the rest of the mapping kept.
Inner knobs are ascertainment fields. Population knobs go on the `outer` grid (a population per
value), unless the population family lists them in `post_build_fields`: parameters that change
no genealogy and so can change on a built population (`uk_1900_1970`'s `later_move`, where people
live when recruited). `PopulationProfile.modify_built(pop, **changes)` sets them on a built
population in place and updates its build record. The driver fits such a knob as a `secant` knob
on the point's population (version 3's step: `secant={"later_move.prob": "same_center_PO",
"enrich_twins": "MZ"}`), and outer points that differ only in post-build parameters share one
built population (`scale.populations_built` counts them). A new family declares its post-build
parameters and implements `apply_post_build(pop)`. The version-3 record itself stays `entered`
from the run that made it (D-0129: no re-runs).

**From the command line.** `profiles fit` runs the driver from a **fit sheet** or a reference and
flags (flags override the sheet; `profiles.fit.read_fit_sheet` has the rules). A fit sheet names
the simulation as a study sheet does (section 13), gives the population's slots, and the driver's
keywords under `fit`:

```yaml
simulation: {ref: simulation:ukb_like@3, n_cohort: 20000,   # or fit.n_per_generation
             population: {}, ascertainment: {}}             # parameter changes, as in a study
population: {genome: {kind: human_like, n_sites: 10000}}     # slots only
fit:
  seed: 11
  knobs: {fraction: deg2+3, enrich_siblings: FS, enrich_parent_offspring: PO,
          enrich_mates: two_parent_ratio}
  secant: {later_move.prob: same_center_PO, enrich_twins: MZ}
  outer: {mpf_scale: [0.1, 0.2]}
  outer_targets: [deg2]
  rounds: 2
  iters: 8
  seeds: [1, 2, 3, 4]
save: {root: my_profiles, name: ukb_on_x, version: 1}         # optional: a draft profile
out: fit_record.json                                         # optional
```

```
python -m popstatgensim profiles fit fit.yaml
python -m popstatgensim profiles fit simulation:ukb_like@1 --n-per-generation 200000 \
    --knob fraction=FS --outer "mpf_scale=[0.1, 0.2]" --outer-target deg2 -o rec.json \
    --save my_profiles ukb_on_x@1
python -m popstatgensim complete study.yaml --profiles-root my_profiles   # simulation: {ref: simulation:ukb_on_x@1, ...}
```

The saved draft's `overrides` hold the fitted values and the start's own parameter changes.

**Generated tables.** `profiles.fit_tables` renders markdown tables from records: a document marks
each with `<!-- fit-table {spec} -->` ... `<!-- /fit-table -->`, the spec (JSON) naming the
columns as `<simulation ref>/<result>[:field]` (`value`, `achieved`, `target`, `ratio`, or any
row field), or a knob or grid table by templates of fields (`"{value}[ ({previous})]"`).
`python -m popstatgensim.profiles.fit_tables PATH [--check]` regenerates them (or reports a
stale page); `docs/architecture/ukb_like_cohort.md` is checked by a test.
