## 1. Where shared infrastructure lives **[contract]**

### 1.1 Decision

**psgs is the hub and the shared contracts are versioned plain-data formats. There is no shared
code package and no new repository.**

```
                 psgw (data only)                       simmgr (generic)
   translation YAML + driver beside the .tex      sheets, node graph, Slurm
            |  read by                               ^ implements the tool protocol
            v                                        |  (no import in either direction)
   popstatgensim.checks  ------------------------  popstatgensim.integration.simmgr
   plan model, scope, expressions, quantities,
   judge, texdoc sync, plan compiler, report
            |  writes
            v
   compiled plan (JSON)  ---- read by ---->  pathmgr.genetics.statements
   result records (JSON) <--- written by ---  (no psgs import)
```

Dependency rules:

| project | may import | must not import | speaks |
|---|---|---|---|
| psgs | numpy, numba; optional falconer, matplotlib, PyYAML | simmgr, pathMgr | complete spec, compiled plan, result record |
| simmgr | stdlib, numpy/scipy (resource model), PyYAML | psgs, pathMgr | complete spec (opaque JSON), artifact manifest, result record (opaque rows with conventional fields) |
| pathMgr | sympy, its own stack | psgs, simmgr | compiled plan, result record |
| psgw | none (data); its driver calls the psgs and pathMgr command lines | | translation YAML |

Why this and not the alternatives:

- **A shared core package** (a fifth repository holding the plan model, expressions, result
  records) would give the cleanest code reuse, at the price of a new project to version,
  register and keep in step, for about 1,500 lines. The only code pathMgr would reuse from it
  is the expression tree and the record types; the compiled plan carries expressions already
  parsed (a JSON tree), so pathMgr needs about 150 lines of its own reader. simmgr reuses none
  of it. Rejected for now. `popstatgensim.checks.core` (section 1.2) imports nothing from the
  rest of psgs, so lifting it into its own package later is mechanical if a third consumer of
  the code appears.
- **Each project with its own readers and no hub** would duplicate the LaTeX front end and the
  scope rules, the two places where two implementations would drift.
- **simmgr depending on psgs** contradicts the requirement that simmgr run any simulator-like
  tool. **pathMgr depending on psgs** would make a symbolic tool install a simulator to read a
  file.

How each project stays standalone:

- **psgs** runs a study spec, computes quantities and runs a check plan with its in-process
  executor. It needs neither simmgr (which only adds scale) nor psgw (a check plan can be
  written by hand or in Python) nor pathMgr.
- **simmgr** runs any tool that implements its protocol (section 6.2). psgs ships one
  implementation; simmgr ships a subprocess wrapper for tools that are command-line programs.
- **pathMgr** keeps its scope boundary: the statement evaluator lives in `pathmgr.genetics`,
  takes a compiled plan, adds no data input and nothing to `pathmgr.core`.
- **psgw** builds its PDF without any of this. The translation is additional files.

### 1.2 The new packages in psgs

```
src/popstatgensim/
  checks/
    core/         no imports from the rest of popstatgensim; stdlib + numpy only
      records.py      Estimate, Measurement, CheckResult, Verdict        (section 4.6)
      expr.py         expression tree, JSON form, safe text parser        (section 5.4)
      latex.py        LaTeX-subset front end over a symbol table          (section 5.4)
      plan.py         Plan, Assumption, Claim, Scenario, Symbol, scope    (sections 4, 5)
      judge.py        deviations, three-zone verdicts, regressions, sweeps (section 4)
      texdoc.py       reading a .tex for boxes, labels and quotes; sync   (section 5.3)
      compile.py      translation (as data) + .tex -> sync report, plan   (sections 5.3, 5.7)
    predicates.py   structural predicates over a complete spec            (section 4.2)
    translation.py  the thin layer outside core: reads the YAML files, passes compile the
                    functions it needs (study.complete and the predicate evaluators)
    engine.py       plan -> requirements -> executor -> judge             (section 4.1)
    executors.py    LocalExecutor; SimmgrExecutor (writes sheets, reads results)
    report/         compiled plan + result records -> HTML                (section 8)
  quantities/       variables, index sets, relations, statistics, registry (section 3)
  study/            StudySpec, CohortSpec, MeasurementSpec, run_study       (section 2)
  integration/
    simmgr.py       the simmgr tool protocol, implemented without importing simmgr
```

Command line (one entry point, `python -m popstatgensim`, subcommands): `complete` (spec in,
complete spec out), `run` (a study spec, writing artifacts and measurement records), `check
compile | plan | run | judge | sync | report`. Every subcommand reads and writes files, so the
psgw driver and simmgr call psgs without importing it.

### 1.3 The shared vocabulary

The user's rule is that psgw's symbols and terms are used for all downstream purposes. Concretely:

- The quantity API's public names are psgw v2's: values `y`, `g`, `e`; genotypes `G` (counts),
  `x` (centered), alleles with parent of origin `m`, `p`; site parameters `p`, `q`, `beta`;
  `V_A`, `V_E`, `V_Y`, `h2`; `rho_y`, `rho_g`; `Theta` (coefficient of kinship), `pi`
  (coefficient of relatedness), `f` (coefficient of inbreeding), `A` (genotypic similarity);
  `D_gametic`, `D_nongametic`, `gamma` (allelic marginal effect size); distances `d_mu`
  (mating), `d_lin` (lineal), `d_deg` (genetic degree); `T` (transmission indicator); `N_e`.
  A tilde in psgw is the suffix `_std` (`x_std`, `beta_std`); a hat meaning "expected given the
  pedigree" is the suffix `_hat` (`Theta_hat`, `f_hat`, `pi_hat`).
- Terms follow the document: *mates* (not spouses), *genetic value* (not breeding value),
  *genotypic similarity*, *full-relatives* and *half-relatives*, *lineal*, *IBD state*.
  psgs's relation `spouses` is renamed `mates`; the value label `A_total` becomes `g`; a new
  label `e` is `y - g`. By the user's ruling (D-0038), `g` is the genetic value of the
  individual's own genotype, whatever its form (additive, dominance, gene-by-gene
  interaction), and `e` is everything else, so an indirect genetic effect (a parent's genotype
  acting on the offspring's phenotype) is part of `e`. No aliases are kept (no backwards
  compatibility).
- Where psgs's convention differs from psgw's, the quantity API follows psgw and converts at
  the boundary, in one place. The known cases: psgw's `T = 1` means the parent's maternal
  allele was passed on, psgs's `strand = 0` means the same, so `T = 1 - strand`; psgw
  standardizes with `p_k` over all `M` variants, psgs's `GenotypeView` with the in-sample
  frequency over polymorphic sites (G1); psgw's kinship averages over variants, psgs's
  `ibd_sharing` weights by centimorgans.
- The machine-readable vocabulary is the symbol table of the translation (section 5.2). A
  test in the driver asserts that every symbol bound to a psgs name resolves in psgs's registry,
  so the two cannot drift apart silently.
