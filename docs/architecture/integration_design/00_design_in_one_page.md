## 0. The design in one page

1. **psgs is the hub; the contracts are plain data.** No new repository. psgs gains a generic,
   import-light package `popstatgensim.checks` that owns the check framework. The other projects
   meet psgs only through three versioned plain-data formats: the **complete spec** (JSON), the
   **compiled plan** (JSON), and the **result record** (JSON). simmgr imports nothing from psgs,
   pathMgr imports nothing from psgs, psgw holds only data and a short driver.
2. **A simulation follows a spec sheet.** One schema, the psgs **study spec**: a population
   (with its schedule of mating phases), cohorts sampled from it, and measurements requested on
   them. Expansion fills every default, resolves every seed, and returns a **complete spec** in
   which nothing is implicit. simmgr produces many complete specs from a template with axes and
   replicates, splits each into nodes, and identifies each node by the hash of its complete spec
   and its parents.
3. **Derived quantities are a small algebra, not a list of functions.** A quantity is a
   *statistic* of *variables* over an *index set* at a *generation*, returned with its sampling
   uncertainty. Variables, relations and statistics use psgw's notation and terms. Anything that
   does not fit is a registered function; an estimator is a registered function marked heavy.
4. **Checks are plan, execute, judge.** A check never simulates. It states what it needs
   (specs and quantities), an **executor** produces measurement records (in process, or through
   simmgr on Slurm), and a pure function judges the records. The three kinds the user asked
   for are a **structural** check (a predicate over the complete spec), a **derived** check (a
   measured deviation against a tolerance, with a three-zone verdict), and a **sensitivity**
   check (a sweep that reports where a downstream tolerance trips).
5. **Scope is data.** Assumptions enter and leave force at anchors in the document; the set in
   force at any claim is computed, never typed. Every claim is checked under named
   **scenarios** (spec sheets), and each scenario is tested structurally against the
   assumptions in force.
6. **The translation quotes the document.** The files beside the `.tex` anchor every entry to a
   box id, an equation label, or a quoted fragment, never to a line number. A sync tool reports
   stale anchors and untranslated boxes and equations, so the translation follows the `.tex`.
   Equations are entered as the document's own LaTeX; leaf terms are looked up in a symbol
   table that binds each to a quantity.
7. **simmgr's registry becomes a graph.** Nodes (population, traits, cohort, records, measure,
   estimate, export) and edges, content-addressed, with the Slurm packing layer operating on
   the ready frontier. Sharing a population or a sample between many estimators is a
   consequence of content addressing; fanning heavy nodes out one per job is a declared property
   of the node kind.
8. **pathMgr reads the same compiled plan** and returns the same result record with
   `method: symbolic`, or `not_applicable` with a reason.
9. **One report**, generated from the compiled plan and the result records, in document order.
