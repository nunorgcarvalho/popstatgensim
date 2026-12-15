# Skipping modules: the pedigree-only fast path

A `Population` simulates everything jointly: founders, mating, meiosis, traits. A run that needs
only part of it (for example, many pedigrees inside an optimizer that fits family structure)
can skip modules with `skip=`:

```python
import popstatgensim as psg
from popstatgensim import profiles

pop = psg.Population(genome=None, founders=psg.founders.Independent(n=10_000),
                     mating=..., structure=..., birth_years=..., seed=1,
                     skip="pedigree_only").run(10)

sim = profiles.simulation("ukb_like")
pop = sim.population(20_000, seed=1, skip="pedigree_only")     # or population_profile.build(n, seed, skip=...)
sc = sim.cohort(20_000, seed=1, skip="pedigree_only")          # recruitment runs as usual
```

## The modules

| module   | skipping it leaves out | what is left |
|----------|------------------------|--------------|
| `genome` | founder alleles, the genome store, meiosis, de novo mutation | `pop.genome` is None; the founders have no sites (`founders.NoAlleles`); `pop.map` is the map given, or None. Implies `traits`. |
| `traits` | realizing and evaluating the trait architecture | `pop.values` holds no traits; the genome is kept. |

`skip="pedigree_only"` (the constant `simulation.population.PEDIGREE_ONLY`, `("genome",
"traits")`) keeps the pedigree modules: migration, mating (partners, offspring numbers,
assortment on age), twins, sexes, birth years, places (dispersal, family moves, the later
move), and the pedigree itself with its kinship (`pop.pedigree`). `pop.skip` is the resolved
set; a skipped module also skips the modules that need it. The names are checked: an unknown
module is an error that lists the known ones.

The switch is a set of modules, not a flag of one profile, so further modules can be added to
`MODULES` (with the modules that depend on them) as they become separable.

## The pedigree is the full run's

Every draw comes from a named stream (`core.Streams`). The pedigree's streams (`sex`,
`migration`, `deme_map`, `mating`, `family_moves`, `birth_years:run`) are separate from
`meiosis`, `mutation` and the trait streams, and skipping draws nothing in their place. The
founders' demes, names and attributes come from the founder spec's `layout(rng)`, which draws
the layout substream that `generate` draws first (`Independent`, `Structured`, `Copying`,
`FromArrays`, and a `Coalescent` sampled from one deme). So, with the same seed, a pedigree-only
run has the full run's parents, unions, sexes, demes, birth years and places, bit for bit
(`tests/simulation/test_skip_modules.py`).

The one exception is mating that reads a trait (`Assortment(on="y")` for a trait `y`): the
pedigree then depends on the traits, and skipping them is an error that names the skipped
module. Founders without a layout (a `TreeSequence`, or a `Coalescent` sampled from several
demes) are drawn in full and their alleles dropped: the pedigree is still the same, but the
founder cost is not saved.

## What raises

Anything that reads genotypes (`Cohort.genotypes`, `Cohort.view`, `add_trait`,
`truth(current_freq=True)`, `redraw_founders`) raises `MissingDataError` naming the skipped
module; `truth` and `add_trait` also raise when only `traits` is skipped. `save` refuses a
population that skipped modules; its spec rebuilds it (`pop.spec()` records `skip`, and
`Population.from_spec` replays it; specs without `skip` are unchanged).

`cohort.family_structure` on a pedigree-only population classifies pairs by the pedigree
(`classify="pedigree"`, its default without a mosaic store). A full run classifies by KING
kinship from exact IBD by default, so the two can differ by KING's misclassifications of
distant pairs; compare like with like when fitting.

## What it saves

The genome module was already mostly deferred: the mosaic store keys crossovers to the
generation and composes mosaics on demand, so in a run without traits meiosis costs about
0.1 s for 10 generations of 548,000, and the genome's cost lands when genotypes or IBD are read.
When traits are evaluated, every generation's crossovers are drawn in full during the run
(`KeyedFullDraw`), and that is what skipping saves.

`simulation:ukb_like` (version 5) at 548,000 per generation, 10 generations, one core
(`/usr/bin/time -v python bench.py <src> 548000 <mode> <what>`; Slurm, 2026-12-15; timings on
shared nodes vary by tens of percent, so pairs to compare ran on the same node):

| step | full | pedigree-only |
|------|------|---------------|
| population build (same node) | 27 s, 1.36 GB | 27 s, 1.19 GB |
| population build with one additive trait (1,000 causal sites on 10,000) | 142 s, 2.09 GB | 27 s, 1.19 GB (no trait) |
| build + recruitment (15,053 members) | 57 s, 1.84 GB | 63 s, 1.60 GB |
| build + recruitment + `family_structure` (full: KING from exact IBD, 100 s of it) | 164 s, 2.74 GB | 78 s, 2.36 GB |
| same, both classified by the pedigree | 74 s, 2.55 GB | 78 s, 2.36 GB |

So a population without traits costs about the same with or without the genome (about 12% less
memory), and the savings are in what follows: no trait evaluation (5x on the build with one
trait) and no IBD (2x on a run through `family_structure`). The tables of the last two rows are
identical (same pedigree, same classification). Classifying by KING from IBD instead of by the
pedigree changes some classes (second-degree pairs about 8% higher with KING at this size), so a
fit that targets KING-called counts needs that correction or a full run.
