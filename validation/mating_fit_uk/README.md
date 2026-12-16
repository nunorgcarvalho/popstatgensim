# UK fit of the yearly mating model (PROVISIONAL)

2026-12-16. A first fit of `mating.YearlyMating` for the UK, to be
rerun after the dispersal refit. Everything is reproduced from `config.yaml` by one command:

```
OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py all \
    --config validation/mating_fit_uk/config.yaml
```

Each stage also runs alone (`baseline`, `anchor`, `ways`, `multimate`, `cohort --arm A|B`,
`compare`, `costs`, `export`, `report`; `--resume` continues a stopped stage; `--set key=value`
overrides a config entry by dotted key, e.g. `--set compare.scale=1.0`). Outputs are JSON in
the config's `out` (aggregates only); `report` prints the tables and writes `report.md`; `export`
writes the fitted profile `profiles/data/mating_fits/uk_yearly_provisional.json`
(`profiles.mating_fit.fitted_model("uk_yearly_provisional", arm="A")`). All results here were
computed on one core (the user's compute gate of 2026-12-16: local runs only, no Slurm).

## Design

1. **Baseline** (`baseline`): one rule set at constant size, generic founders, 20,000 per
   generation, 8 generations, stability terms on; 9 fitted inputs (never-mated propensity peak
   and age, again-mating rate, parity factors 1-3, male age shift, fecundity spread, the
   midpoint of fertility's decline with age). Targets: `profiles/data/mating_targets/uk_1900_1940.yaml`
   (every entry with its source). Exact birth years in this stage, so parent ages are the
   mechanism's own (the stationary recording rule widens recorded parent-child gaps at a narrow
   spread). Separation fixed at about 10% by 10 years (ONS divorces of 1965 marriages).
2. **The UK population** (cohort stages): the last 8 generations of the run-in of
   `population:uk_1900_1970@6` (the size curve's census above the tail, then the 6 generations
   shaped by England and Wales births, D-0174, R = 30, D-0175), at the size of a 20,000 cohort
   (n / yield = 735,294 in the latest generation) times each stage's `scale`, with independent
   founders 8 generations before the latest. Geography, places and ascertainment are version
   5's (`@6` differs only in the size curve and coalescent founders, which the reduced run
   replaces). Pedigree classes through the third degree within the cohort need only the last six
   generations, so the 22 earlier run-in generations are left out. The yearly model's affinity
   adds a Gaussian kernel of 7 km on the mating deme's coordinates (mates mostly within the 20 km
   cell, as in the rounds model's within-deme mating; without it the cohort's full-sibling pairs
   halve). The founders' mean birth year is set (`anchor`) so that generation 7 (the cohort's
   main generation) is centered on 1955.5, the center of England and Wales births' 1941-1970
   generation.
3. **Three ways of meeting the tail's sizes** (`ways`): (a) the fertility level alone (the soft
   size regulation's solve), (b) the share who ever mate (per-generation offsets of the
   never-mated propensity peak, logit scale), (c) parity progression (per-generation offsets of
   the three parity factors, log scale). (b) and (c) are calibrated by a secant iteration per
   generation so that the solved fertility level stays at its value above the tail.
4. **Multi-partner fertility** (`multimate`): the cohort's rates along a re-mating path
   (separation and the again-mating rate times k) at about 1.6%, 5% and 10% of mothers with
   offspring by two or more mates. Half siblings are degree-2 pairs; UK Biobank's counts cannot
   separate them from other degree-2 pairs, so the data constrain only the total.
5. **Cohort fit** (`cohort`): UK Biobank's PO, FS, deg2 and deg3 per 10,000 (KING counts,
   compared on pedigree classes) within `ascertainment:ukb_like@5` cohorts, against two target
   sets: `targets:ukb_family_counts@1` as published (all KING pairs) and the corrected `@2`
   (pairs of the 188 participants with excess relatives, field 22021 = 10, removed: deg3 1370 to
   1257 per 10,000). Parameters: the share of each tail generation's size change carried by way
   (b) (its calibrated offsets times the share; the fertility level takes the rest; way (c) was
   left out to keep the design within one local core), the re-mating factor, and in
   arm B the founders' birth-year spread (range 8-12; arm A fixes it at 6). A central composite
   design at common seeds, a quadratic response surface per statistic, the cost minimized on the
   surface, then the minimizer evaluated at the fit's seeds and at fresh seeds.
6. **Comparison** (`compare`, `costs`): the rounds model (`@6`'s mating and birth-year model, same
   reduced population, same seeds) against both arms.

## Results

See `report.md` in the output directory and the task's final report.
