## 5. The psgw translation format **[contract]**

The translation is a check plan (section 4) written as YAML files beside the `.tex`, plus what
ties it to the document: a symbol table and anchors. The `.tex` is input only and is never
edited by any of this; anything found wrong in it is reported.

### 5.1 Files and location

By the user's ruling (D-0031) the files live inside popstatgenwriteups, beside the document:

```
writeups/statistical_genetics/relative_covariance/
  relative_covariance.tex          the document (read only)
  verification/
    document.yaml      the .tex and the macros file it names, conventions, tolerance policy,
                       relation sets
    symbols.yaml       the symbol table: psgw symbol -> quantity, per tool; the index literals
    assumptions.yaml   one entry per box, plus the assumptions the text relies on without a box
    claims.yaml        `claims:` (one entry per checkable result) and `definitions:` (labels)
    scenarios.yaml     the spec sheets, the figure pedigrees and the path models
    Makefile           sync, compile, toy, full, report (calls the psgs and pathMgr command lines)
    README.md
```

The files are read as YAML 1.2 would read them: only `true` and `false` are booleans. (PyYAML's
default, YAML 1.1, also reads `on`, `off`, `yes` and `no` as booleans, which silently turns a
sheet's `assortment: {on: y}` and a symbol's `on:` key into `True`; `checks/translation.py` reads
with a loader that does not.) Heavy generated files (measurement records, simulation artifacts) go to an output directory
outside the repository, by default under scratch. The report is different: with fixed seeds and
the same tool versions it is reproducible, so the generated report (the HTML page and
`results.json`) is committed beside the translation, with a provenance block, and regenerated
when the `.tex`, the translation or the tools change (D-0037). Another writeup gets its own
`verification/` folder; the format is not specific to this document.

In that repository agents work and commit on a dedicated branch (`verification`, from
`restructure`) in their own worktree; the `.tex` is never edited (D-0036).

### 5.2 The symbol table

One entry per symbol of the document, in psgw's own LaTeX with macros unexpanded:

```yaml
- tex: '\beta_{k}'
  id: beta
  indices: {k: site}
  psgs: beta
  pathmgr: {symbol: beta_k}

- tex: 'x^{(u)}_{ik}'
  id: x_allele
  indices: {u: origin, i: individual, k: site}
  psgs: 'x_{u}'                      # x_m or x_p

- tex: '\VAt'
  id: V_A
  psgs: 'var(g)'
  on: {generation: t}
  pathmgr: {symbol: V_A, generation: t}

- tex: '\VAo'
  id: V_A0
  psgs: 'sum(2*p*q*beta**2; over=sites)'      # convention V_A0: genic (D-0018)

- tex: '\rho_y'
  id: rho_y
  psgs: 'corr(y[i], y[j]; pairs=mates)'       # convention rho_y: measured (D-0009)
  on: {generation: t}
  spec: 'population.schedule[-1].mating.assortment.r'    # the nominal value, reported beside it

- tex: 'N_e'
  id: N_e
  psgs: 'N_e'
```

- `tex` is a template (or a list of alternative templates for one symbol): the letters named
  in `indices` are placeholders, so `\beta_{k}` also matches `\beta_l` and `\beta_{k'}`. Index
  types are `individual`, `site`, `origin`, `generation`, `relation`.
- `size_of: <index type>` marks a symbol that is the size of an index set (`- {tex: 'M', id: M,
  size_of: site}`), so that `\sum_{k=1}^{M}` is normalized to the whole set of sites (null bounds
  in the compiled tree, section 5.7) and no evaluator interprets numeric bounds over sites. A
  sum from 1 to any other symbol, over a site index, is an error.
- A `literals` block, beside the list of symbols, names the letters that stand for a fixed value
  of an index type rather than a placeholder: `literals: {origin: [m, p], individual: [m, p, o]}`
  (the parents of origin `m` and `p`, and the members of a mating triple). It is passed to
  `SymbolTable(literals=...)`, which then accepts `m` for an origin slot (`x^{(m)}_{ik}`) and
  `m(i)`, the mother of `i`, for an individual slot. The file is a mapping with the two keys
  `literals` and `symbols`; a bare list whose one entry is `{literals: {...}}` is read the same.
- Bindings are per tool. `psgs` is a variable or any quantity expression, arithmetic included
  (`psgs: 'var(g) / var(y)'`; section 3). `pathmgr` is a symbol or a node of its model. `spec`
  is a path in the complete spec, for symbols that are parameters of the simulation. A symbol
  with no binding for a tool cannot be evaluated by that tool, and a claim using it is
  `not_applicable` there, with that reason.
- `define:` gives a symbol that the document defines through other symbols:
  `define: '\frac{V_A}{V_Y}'` (the document's own LaTeX) or `define: {expr: 'rho_y / V_Y'}`
  over symbol ids. The compiler substitutes the definition's tree wherever the symbol occurs,
  for every tool at once; a cycle is a compile error; a symbol has bindings or `define`, not
  both. It is the form to prefer whenever the document contains the definition (`h^2`, the
  co-path coefficient, `\sigma_\beta^2` as a spec variance over `M`). In the compiled plan a
  definition is `{"define": {"tree": <expression tree>, "source": <the text as written>}}`,
  at the symbol's top level, or inside one tool's binding for a definition that holds for that
  tool only (section 7).
- A binding written with origin letters (`x_{u}`) is a template that the engine expands: an
  index of type `origin` is finite, so letters that `for` binds to `origins` are enumerated
  over `m` and `p`, each combination a label of the result, and a sum over origins is written
  out.
- `status: todo` with a `reason` marks a symbol that cannot be evaluated yet (a quantity psgs
  lacks). A claim using it is `not_run`, with a message naming the symbol, and the report's
  coverage counts it. `kind` (free text: individual value, site parameter, ...) and `ref` (ids
  in the psgw inventory) are documentary, copied into the compiled plan for the report's table
  of notation.
- Founder alleles need no variable of their own: in psgs an allele is the founder allele it
  descends from (no mutation is a capability), so the document's founder-allele symbols are
  bound to `x_{u}` and their residuals to `x_perp_{u}`, and the claims that use them rest on
  the founder alleles being uncorrelated (the inventory's I3).
- `id` is the shared vocabulary name (section 1.3). The driver's test that every `psgs`
  binding resolves in psgs's registry is what keeps the vocabulary shared in fact.
- The ten notation clashes of the psgw inventory (the several meanings of `\mathcal{M}`, `f`,
  `T`, `\mu`, the hat) are resolved here, because a template is matched in full: `f_i` and
  `f_g` are different entries.

### 5.3 Anchors and the sync tool

Every entry is tied to a place in the `.tex` by an **anchor**, never by a line number:

| anchor | resolves to |
|---|---|
| `box: Large-Ne` | the `\begin{assumption}{Large-Ne}` or `\begin{approximation}{...}` with that id |
| `label: eq:rhog-t` | the display carrying `\label{eq:rhog-t}` |
| `quote: '...'` | a fragment of the source that occurs exactly once (whitespace normalized), optionally `near:` a label: among several occurrences, the one closest to that label's display |
| `section: sec:am` | a section heading, by label or by title |
| `section_end: sec:base-model` | the end of that section: the start of the next heading of its level or higher (for `until:`, a temporary assumption scoped to a section) |

The **order of the document is derived**: `checks/core/texdoc.py` locates every anchor and
sorts by position (an offset into the source; lines are used only in messages). Comments and the
notes `\toagent`, `\toself`, `\todo` and `\question` are blanked before anything is searched.
A label anchor resolves to the innermost display around the label (an `equation`, `align`, a
`subequations` block, `$$ ... $$`, or a `figure` or `table` with its caption), a box anchor to its
`\begin`. The translation files may be kept in any order; the report and the scope
computation use the located order. Ends of scope are anchored the same way:

```yaml
- box: Random-mating
  ends: {revoked_at: {quote: 'We now explicitly revoke the \assumptionid{Random-mating} assumption.'}}
- box: No-mutation
  ends: {replaced_by: No-recent-mutation}
```

`python -m popstatgensim check sync verification/ --tex relative_covariance.tex` (add `--strict`
for coverage warnings to fail, `--json` for a machine-readable report) reports, each group in the
order of the document:

1. anchors that are missing or ambiguous (an entry gone stale);
2. boxes in the `.tex` with no entry (a new assumption not yet translated);
3. labeled displays that are neither a claim, nor listed as a definition, nor skipped;
4. a claim whose quoted LaTeX no longer occurs inside its anchored display (the equation
   changed);
5. symbols used by a claim that the symbol table does not have;
6. as a suggestion only: an `\assumptionid{X}` cited just before a claim that is missing from
   the claim's `rests_on`;
7. entries anchored inside a do-not-edit block, which the document marks as not necessarily
   accurate: they are treated as not in force.

As implemented (`checks/core/compile.py`), the kinds are `stale_anchor`, `untranslated_box`,
`unclassified_display`, `changed_equation`, `unknown_symbol`, `missing_rests_on`, `do_not_edit`,
and two more errors for what stops a compile: `unparsable_equation` (a side outside the LaTeX
subset, or an index that breaks the binding rules of section 5.7) and `bad_entry` (a malformed
entry: an unknown key, a missing field, a reference to an unknown assumption or scenario, a kind
that disagrees with the box). The pieces, precisely:

- *Labeled displays* (item 3) are the labels of math environments and floats, not of headings
  or list items. One is covered by a claim (any status, anchored by that label or by a quote
  inside it), by `definitions:` in `claims.yaml`, by a `status: skip` claim, or by being inside
  a box that has an entry. A label in a do-not-edit block is not counted.
- *Quoted LaTeX* (item 4) is compared after removing whitespace, spacing commands (`\,`, `\;`,
  `\quad`), alignment marks (`&`, `\\`), `\label`, `\nonumber` and sizing commands (`\big`,
  `\left`, ...); any other difference is a change. A claim anchored by a label is compared with
  the label's display, by a quote with the quoted fragment, by a box with its statement.
- *Item 6* looks at the `\assumptionid` and `\approximationid` citations after the previous
  display, heading or box and before the claim's display.
- The report also gives coverage counts (boxes translated, todo, skipped, untranslated; labeled
  displays by how they are covered).

Items 1, 4 and 5 (and the two additions) fail the command; 2 and 3 are coverage warnings
(failures with `--strict`); 6 and 7 are notes.
The tool ignores comments and `\toagent`, `\toself`, `\todo`, `\question` notes. Because it
takes the `.tex` path as an argument, it can be pointed at the user's working copy without
touching it.

**Following a document that changes.** The checks above compare the translation with the
`.tex` as it is. Two things need a memory of the `.tex` as it was, kept in a committed file
`verification/sync.lock` (for every anchor, a digest of its normalized source, and the order of
the anchors), written only by the deliberate command `check sync --accept`:

- `changed_statement`: the text of a box, or of a display listed as a definition, differs from
  the lock. Without this a reworded assumption would keep its old predicate and checks
  unnoticed, since an assumption entry does not quote its statement. A warning until accepted.
- `reordered`: two anchored items changed their relative order (an assumption now introduced
  after a claim that rests on it changes what is in force). A note.

And one heuristic note, `possible_scope_event`: a sentence that cites an assumption id next to
a word such as "revoke", "replace", "no longer", "breaks" or "relax", and that no entry's
`ends` or `partial_ends` is anchored to. After a large revision of the document, the lists of
`untranslated_box`, `unclassified_display`, `stale_anchor`, `changed_equation`,
`changed_statement` and `possible_scope_event` together are the work to do on the translation.

As implemented (`checks/core/synclock.py`, `compile.lock_anchors`): `verification/sync.lock` is JSON
(`psgs.sync_lock/1`), sorted and indented so that the same document and translation always give the
same bytes and a diff reads line by line: `anchors` maps each anchor's key (`box:Large-Ne`,
`label:eq:centered`, `quote:<first 37 characters>...#<hash>`) to `{digest, roles}`, and `order` lists
the keys in document order. A digest is the first 16 hex digits of SHA-256 of the anchor's source
text after the comments and notes are blanked, `\label` removed, and `squash` applied (whitespace,
spacing commands, alignment marks and sizing commands removed), so a reflow changes nothing and any
other edit does. Every anchor the translation writes is locked (an entry's, a claim's, a
definition's, an `ends`, `partial_ends` or `scope_as_of`); one that does not resolve is left out.
`check sync DIR` reads `DIR/sync.lock` when it exists (`--lock FILE` names another) and adds
`changed_statement` (a box, or a display listed as a definition; warning) and `reordered` (note: the
smallest set of anchors off a longest common order, with their old and new neighbors).
`check sync DIR --accept` writes the lock from the document as it is and does nothing else; nothing
else writes it. `possible_scope_event` (note, needs no lock) looks at sentences (ended by a full
stop, a blank line, or the start or end of a display, box, item or heading) that cite an
`\assumptionid` or `\approximationid` next to "revoke", "replace", "no longer", "break" or "relax"
(any inflection); it is silent when an `ends` or `partial_ends` anchor falls inside the sentence, when
the cited assumption has an end `replaced_by`, and inside a do-not-edit block.

Every entry has `status: active | todo | skip` (with a `reason`), so coverage is explicit and
the report can say how much of the document is translated. This is what keeps the translation
cheap to update when the `.tex` changes: run `make sync`, fix what it lists, run the toy
scale (seconds), then the full one.

### 5.4 How an equation in psgw notation is evaluated

A claim quotes the document's LaTeX:

```yaml
- label: eq:rhog-t
  relation: '='
  lhs: '\rhogt'
  rhs: '\rho_y\,\frac{\VAt}{\VYt}'
  for: {t: generations}
  scenarios: [am_from_rm]
  rests_on: [GE-indep-within, Constant-fitness, Primary-AM, I5]
  methods: [simulation, symbolic]
```

1. **Tokenize against the symbol table.** The string is scanned for the longest symbol
   template that matches at each position; everything else must be algebra. So a leaf is always
   a declared symbol, and an undeclared one is an error that names it.
2. **Parse the algebra.** The LaTeX subset is deliberately small: numbers; `+ - \cdot` and
   juxtaposition; `\frac`, `\tfrac`, `\dfrac`; `^` with a numeric or symbolic exponent;
   `\sqrt`; `\log_2`; sized delimiters (`\big(`, `\Big[`, `\left(`); spacing commands, which
   are dropped; `\sum_{k}`, `\sum_{k=1}^{M}` and `\sum_{k \neq l}` over a declared index; and
   the moment operators `\E[...]`, `\Var[...]`, `\Cov[...,...]`, `\Corr[...,...]`, with
   `\mid` for conditioning.
3. **Moment operators become statistics.** `\Var[\,g_i\,]` is `var(g)`; `\Cov[g_i, e_j]` with
   `for: {(i, j): full_siblings}` is `cov(g[i], e[j]; pairs=full_siblings)`. No letter
   implies a relation: a pair of mates is `for: {'(m, p)': mates}` (section 5.8).
   `\E[a \mid b] = c` becomes a conditional claim (section 4.3).
4. **The result is an expression tree** (`checks/core/expr.py`): numbers, symbols with their
   indices, operations, sums, statistics. It is stored in the compiled plan as JSON. psgs
   evaluates it on labeled arrays from the measurement records; pathMgr converts it to sympy.

A claim may also give the whole chain, `latex: 'D^{(t)}_{kk} = p_k q_k \qquad \text{for all } t'`,
with `sides: [i, j]` choosing two sides of a chain of more than two; text after a top-level
`\quad` or `\qquad` is kept as `options.qualifier`. `for` maps each index letter to what it
ranges over: `generations`, `sites`, `individuals`, `origins`, or the name of a relation set of
`document.yaml` for a single letter; a pair `"(i, j)"` takes a relation name (its individuals are
the two letters). Every index letter an expression uses must be bound by a sum or be a key of
`for` (section 5.7).

A **conditional claim** (a left side `\E[a \mid b]`) is judged by regressing `a` on the
unit-level factor of its right side, so the right side must factor into scalar quantities times
one unit-level expression: a product is split into its factors, a sum, a statistic or a symbol is
one factor, a statistic reduces its arguments (a scalar), and a symbol is unit-level when it fills
an individual slot with a free index letter. Compile writes the unit-level factor to
`options.regressor` and the product of the scalars to `options.scale` (a right side with no
unit-level factor has `regressor: null`); with more than one unit-level factor it fails and asks
the entry to give `regressor:` itself (the document's LaTeX or `{expr: ...}`).

A **predicted-zero check** (one side the number 0, in a claim or a derived check) takes
`tolerance.zero.abs` directly only when the other side's top-level statistic is `corr` or
`fraction` (or a registered function declared dimensionless, passed to the compiler); any other
gives a scale, `tolerance: {of: <expr>}`, and its band is `zero.abs` times that scale, written
into the compiled plan as `{rel: <zero.abs>, of: <expr>}`. Compile refuses a predicted-zero
check with neither, and refuses `{abs, of}` without `rel` anywhere (section 4.3).

**The escape hatch.** Where the LaTeX is not worth parsing (a table cell, a caption, a claim
spread over prose), the side is given as a quantity expression and the LaTeX is kept only as
the anchor:

```yaml
- quote: 'Standardized alleles always have a variance of $\Var[\tilde{x}_{ik}^{(u)}] = \tfrac12$.'
  relation: '='
  lhs: {expr: 'var(x_m / sqrt(2*p*q); by=site)'}
  rhs: {expr: '0.5'}
  aggregate: mean
```

The compiled plan does not distinguish the two routes: both are trees.

### 5.5 Assumption entries

```yaml
- box: Large-Ne
  kind: assumption
  justifies: [Random-mates-unrelated]
  checks:
    sensitivity:
      parameter: {population.founders.n: [250, 500, 1000, 2000, 5000, 20000]}
      driver: '1/(2*N_e)'
      replicates: 20
      targets: [Random-mates-unrelated.derived, eq:var-x]

- box: Random-mates-unrelated
  kind: approximation
  checks:
    derived:
      - lhs: {expr: 'mean(x_m * x_p; by=site)'}      # D_{k/k}
        rhs: {expr: '0'}
        tolerance: {rel: 0.01, of: 'p*q'}
        error_scale: 'p*q/(2*N_e)'
        aggregate: mean

- box: GE-indep-across
  checks:
    structural: {all: [{named: trait.no_indirect_effects, trait: y}, {named: mating.is_random, phase: all}]}
    derived:
      - lhs: {expr: 'corr(g[i], e[j]; pairs=close_family+unrelated)'}
        rhs: {expr: '0'}
        tolerance: {abs: 0.01}
  partial_ends:                          # the text says assortative mating breaks it, for these pairs
    - revoked_at: {quote: 'which breaks \assumptionid{GE-indep-across}'}
      pairs: [mates]

- implicit: I5
  quote: 'any other correlations between mates'' values emerge from their association with the phenotype'
  statement: 'Under primary assortative mating, all covariance between mates passes through the phenotype.'
  checks:
    derived:
      - lhs: {expr: 'rank_one_fit(values=[g, e, y]; pairs=mates)'}
        rhs: {expr: '1'}
```

A box's id, kind and statement come from the `.tex` through its anchor (an entry whose `kind`
disagrees with the box is an error); the entry adds only what the document does not contain: the
kind of check, the predicate, the quantities, the tolerance. An implicit assumption is anchored
by `implicit: <id>` with one of `quote` (optionally `near`), `label` or `section`. `status` is
`active`, `todo` or `skip` (with `reason`); a `todo` or `skip` entry keeps its anchor, so the sync
still finds it, but its checks are not compiled or evaluated. `ends` takes one of `revoked_at`
and `until` (each an anchor, so `{until: {section_end: sec:base-model}}`) or `replaced_by: <id>`,
and `conditional_ends` lists `{when: {<convention>: <value>}, ends: ...}` for the user's open
rulings (`ends` may be `never`). Where the text says what breaks an assumption and for which
pairs, `partial_ends` lists `{revoked_at | until: <anchor>, pairs: [<relation or relation set>],
when: {...}}`: the assumption stays in force, and from that anchor on it no longer holds for pairs
of those relations (`breaks: revokes` is exactly this, for `GE-indep-across`,
`GE-joint-indep-across` and `Env-indep` and the mates; `when: {breaks: revokes}` makes it follow the
convention). An assumption that "goes with" another is a plain `revoked_at` on the same anchor.
`provisional: <reason>` marks an entry that stands only until the user rules or writes more.
A partial end is refused unless a derived check of the entry is indexed by relation (`pairs=<set>`
in an expression, or a `pairs` key on the check) and the checks together cover every relation
named. `checks.structural` and `checks.path_model` may be a list of clauses `{pairs: all |
[relations], predicate: ...}`; a bare predicate is one clause over all pairs. A clause is dropped
at a position when its pairs lie entirely inside that position's `except_pairs`, so the verdict
that applies depends on where a claim stands (section 5.7). The `{expr: ...}` sides of a derived check are parsed to expression trees at compile.
`checks.structural` is a predicate over a simulation scenario's complete spec (section 4.2),
`checks.path_model` a predicate over a path-model spec or the string `assumed` (section 5.7).

### 5.6 Conventions: the user's rulings as data

`document.yaml` holds, in one place, every reading of the document that a check depends on:

```yaml
tex: ../relative_covariance.tex
conventions:
  p_k: reference_frequency        # V1
  constant_freq: realized         # V2
  V_A0: genic                     # V3, D-0018
  expectation: within_population  # V5
  M: all_sites                    # V6
  breaks: revokes                 # V11 (D-0034): revokes | in_force
  well_behaved_scope: document    # V10 (D-0033): document | section
  independence: first_moments     # V12
  rho_y: measured                 # V13, D-0009
tolerance: {z: 3, exact: {rel: 0.02}, approx: {rel: 0.05}, zero: {abs: 0.01}}
relation_sets: {}
```

Symbol bindings and scope rules read these values, so a ruling by the user changes one line and
a recompile, not the entries. Section 11 gives the default for each and what each alternative
does.

### 5.7 The compiled plan

`python -m popstatgensim check compile verification/ --tex ... -o plan.json` writes one
self-contained JSON file (`schema: psgs.plan/1`):

- the document (path, digest of the `.tex`, the psgw commit) and the conventions;
- every item in document order with its position, section, kind, quoted statement or equation;
- for every claim: both sides as expression trees, the symbols with their per-tool bindings,
  the set in force, `rests_on`, methods, tolerances;
- for every assumption: its interval of force, its checks, its expectations per scenario, and
  its structural verdict in every scenario (structural checks need no simulation, so they are
  evaluated at compile time);
- the scenarios: simulation scenarios already completed (section 2.3) for each scale, and the
  specs of the pedigree and path-model scenarios (section 4.5). A path-model scenario written
  in `scenarios.yaml` as a template over a relation (`pedigree: {relation: $R}`) is expanded
  here, one concrete scenario per relation of the claim's `for`, named `<template>@<relation>`,
  so no reader derives a scenario. The relation set may be bound either way a claim binds one:
  `R: <set>`, or the pair form `'(i, j)': <set>`; each relation's instance of the claim is
  evaluated on its own scenario and the result is labeled by relation.
- the symbols, **one entry per id**: `tex` is the list of the id's LaTeX templates, `indices`
  the type of every index letter its templates use (one type per letter), and the bindings and
  `on` belong to the id. Expression trees refer to symbols by id, so a reader keys the table by
  id. (A reader meeting an older plan with one entry per template merges entries of one id and
  fails only if their bindings differ.)

How it is built (`checks/core/compile.py`, `compile_plan(translation, tex, *, complete,
structural, path_model, commit)`): the translation arrives as plain data and the three things
that need the rest of psgs are **functions passed in** (`complete`: `study.complete`;
`structural` and `path_model`: predicate evaluators returning `{"verdict", "because"}`), so
`checks/core` stays standard library and numpy; `checks/translation.py` reads the YAML and
wires them. Compilation refuses to proceed while the sync report (section 5.3) has an error, and
the error says which entries. A template that no claim uses is dropped, one that a claim uses
without naming a relation set in `for` is an error, and a scenario name may not contain `@`.
A simulation scenario needs both scales, and may carry `generation_origin: {phase: k}` (the
document's `t = 0` is the generation that first mates under schedule phase `k`) or `{generation:
g}`, default `{generation: 0}`, written into the compiled scenario. **A scale may change sizes,
not structure**: the structural verdict of an assumption in a scenario must be equal in every
scale, and compilation fails naming the assumption and scenario otherwise. Besides the fields above the plan has, under
`document`, the `.tex` path, its digest, the commit, the sync counts and the coverage counts
(how much of the document is translated), and `scenario_templates` (each template with the
names it expanded to); and, among the items, one `{"kind": "definition", "label", "position",
"section", "quote", ...}` per label listed under `definitions:` (readers of the plan ignore
them; the report lists them). Item positions are offsets into the `.tex`.

Two parts of the compiled plan are stated exactly because other tools read them.

**Structural verdicts.** Every assumption item has
`"structural": {<scenario name>: {"verdict": ..., "because": [...]}}` for every scenario of
every kind, with `verdict` one of `holds`, `violated`, `by_construction`, `assumed` (path models
only, section 7) and `not_evaluated` (the assumption has no predicate for that kind of
scenario). A reader that finds no entry treats it as `not_evaluated`. Which predicate applies
depends on the scenario's kind: a simulation scenario gets `checks.structural` evaluated on each
scale's complete spec (the verdicts must agree, as stated above); a path-model scenario gets `checks.path_model`, a predicate over its spec
or the string `assumed`; a pedigree scenario has no predicate kind and is always
`not_evaluated`. An entry with `status: todo` or `skip`, or no predicate of the right kind, is
`not_evaluated` everywhere; a predicate that cannot be evaluated is a compile error naming the
assumption and the scenario. The verdict above, in the assumption item, is over the full domain
(every clause, the worst verdict, with the clause's `pairs` named in its reasons). Because a
partial end shrinks the domain, each `in_force` entry of a claim item also carries
`"structural": {scenario: {"verdict", "because"}}` for the scenarios the claim lists: the verdict
with the clauses dropped whose pairs lie entirely inside the entry's `except_pairs` (and
`not_evaluated` when none is left). Each `in_force` entry is `{"id", "status", "except_pairs"}`;
`except_pairs` is the union, set names expanded to relation names, of the partial ends located
before the item, empty meaning in force for all pairs, and a claim about pairs of a listed
relation does not rest on that assumption.

**Index sums.** An expression tree's sum node is
`{"type": "sum", "index", "over", "lower", "upper", "excluding", "body"}`. Binding is by name;
there is no separately declared bound variable. The compile step guarantees, and readers may
rely on:

1. an index value in the body equal to the sum's `index` is bound by the nearest enclosing sum
   with that index;
2. an index value is a variable if and only if it is bound by an enclosing sum or is a key of
   the claim's `for`; anything else is a literal (`0`, `eq`, `m`, `p`, a role). A letter that
   is neither is a compile error;
3. no shadowing: a sum is never nested in a sum over the same letter, and a sum index is never
   a key of `for`;
4. `excluding` names a letter that is free in the sum (bound outside it, or by `for`) and has
   the same index type;
5. inside a text index expression (`t+1`, `u(i)`) a bound letter is an identifier token
   (letters with trailing primes); for a sum index the only arithmetic is a generation offset;
6. `over` is the index type of the bound letter (`site`, `generation`, `individual`, `origin`,
   `relation`), taken from the template slot the letter fills (`\beta_l` against `\beta_{k}`,
   whose `k` is a site, makes `l` a site). It is optional in the tree format; the compile step
   always writes it;
7. `lower` and `upper` both null mean the whole index set of that type in the scenario;
   `\sum_{k=1}^{M}` is normalized to nulls, so no evaluator interprets numeric bounds for a
   sum over sites. Bounds that are not null occur only in sums over generations.

For example `\sum_{l \neq k} \beta_l D^{(t)}_{kl}` is

```json
{"type": "sum", "index": "l", "over": "site", "lower": null, "upper": null, "excluding": "k",
 "body": {"type": "op", "op": "mul", "args": [
   {"type": "sym", "name": "beta", "indices": {"k": "l"}},
   {"type": "sym", "name": "D_gametic", "indices": {"k": "k", "l": "l", "t": "t"}}]}}
```

psgs reduces the dimension named `l`, dropping the terms where `l` equals `k` first. pathMgr
expands the sum over its model's index set by substituting each element for the letter.

Everything downstream reads only this file: the psgs engine, the pathMgr evaluator and the
report. Neither pathMgr nor the report parses LaTeX or YAML or recomputes scope.

### 5.8 From a claim to quantity requests

A claim is two expression trees and a `for`. The engine turns it into requests by one rule,
according to which index letters each side still depends on once its moment operators and sums
are applied. The types come from `for`: **sampled units** are individuals and pairs;
**labels** are generations, relations, origins and sites.

**Reduction.**

- A moment operator (`\E`, `\Var`, `\Cov`, `\Corr`) reduces over the sampled units inside
  it: the individuals of the cohort, or the pairs of the relation that `for: {'(i, j)': R}`
  names, which becomes `pairs=R`. Sites inside it stay labels (`by=site`) and so do
  generations. When its argument involves no individual and no pair, only site-level symbols,
  it reduces over sites (the document's expectation over variants); a claim option `over:`
  overrides.
- A symbol whose template has two individual slots filled by the pair's letters is a pair
  variable and takes no role (`A`, `pi`, `d_deg`, `Theta_hat`). A symbol with one individual
  slot filled by `i` or `j` of a pair takes that role (`y[i]`, `y[j]`). The index expressions
  `m(i)` and `p(i)` become `[mother]` and `[father]`; `u(i)` with `u` an origin is the mother
  for `m` and the father for `p`.
- A factor that does not involve a sum's index moves outside the sum, so a double sum over
  sites whose body separates becomes a product of two single sums. A single sum over sites of
  an individual-and-site expression becomes `sum_sites(...)`; a sum of site-level symbols in a
  population claim is `sum(...; over=sites)`. A sum over two site indices that does not
  separate would cost the square of the number of sites and is refused, with a message saying
  to bind the whole term to a quantity (the reduced forms of section 3.6 exist for this).

**Three forms.**

| form | when | what is requested | how it is judged |
|---|---|---|---|
| population claim | after reduction neither side depends on a sampled unit | every statistic leaf; a site-level expression outside any statistic as `each(...; over=sites)` | section 4.3, on labeled values (`regression` across sites by default) |
| identity over units | both sides depend on a sampled unit and there is no moment operator ("for every individual", "for every pair of this relation") | `max(abs(lhs - rhs))` and `rms(rhs)` over the units, per label; for `≈`, `rms(lhs - rhs)` | the ratio against floating-point tolerance for `=` (an identity holds for every unit or it does not), against the `approx` tolerance for `≈`; no standard error; the worst replicate decides |
| conditional claim | the left side is `\E[a \mid b]` | `slope(a ~ U + ...)` and the regressors' spreads, over the index set that `for` names | section 4.3 |

- For a conditional claim the regressor `U` is the product of all right-side factors that vary
  over the units, sub-indices included; only factors constant over the units go to the scale.
  In `\E[x^{(u)}_{ik} x^{(v)}_{jk} \mid \Theta^{(uv)}_{ijk}] = p_k q_k \Theta^{(uv)}_{ijk}` the
  units are pairs, sites and origins, the regressor is `p*q*Theta_uv` and the scale is 1. A
  regressor that is constant over the units (the pedigree relatedness within one relation)
  leaves the slope undefined: the compiler refuses such a claim and asks for a relation set.
- **A relation set in a conditional claim is pooled.** The claim conditions on the regressor,
  not on the relation, so `for: {'(i, j)': close_family}` gives one regression over the pairs
  of all the set's relations (`pool=true` on the request), and a regressor that is constant
  within each relation, such as the genetic degree, is estimated from the differences between
  relations. The claim option `pool: false` asks instead for one fit per relation, which makes
  sense only for a regressor that varies within a relation (realized kinship, genotypic
  similarity). For population claims and identities a relation set keeps meaning one result
  per relation. A pooled fit weights each relation by its number of pairs; the result's table
  gives the pair count per relation so that a fit carried by one relation is visible.
- A claim whose sides differ (one depends on a sampled unit, the other is a population
  quantity) is a compile error that says to wrap the unit-level side in a moment operator. A
  plain number is not a population quantity: a unit-level side against a constant is an
  identity over units ("the kinship of every such pair is 3/16"). An identity that contains a
  moment operator or a population quantity inside a unit-level expression is refused.
- An identity `=` holds when `max|lhs - rhs|` is at most `1e-9` times `rms(rhs)` (in absolute
  terms when `rms(rhs)` is 0).
- **Conditional claims pool over all their units**, sites included. When the units are people
  or pairs at sites, a regressor may vary only across sites (`p_k q_k`) or only across pairs,
  and a fit made site by site is then undefined or uninformative. The request is one
  regression over the whole unit set, computed by accumulating moments while streaming the
  sites. Until the quantity API offers that, the engine may fit per site and combine the
  coefficients within each replicate, weighting each site by its number of units times the
  variance of the regressor there (which reproduces the pooled slope up to the per-site
  intercepts); the combined coefficients are judged once, never site by site, since thousands
  of labels judged separately can reach no verdict. A regressor made only of site-level
  symbols is fitted across sites, on the per-site means of the response. A regressor that
  reads both people and sites asks for both sets of requests, and the judge uses the
  within-site fit where the regressor has spread within sites and the across-site fit (site
  means on site means) where it has none, saying which. Origin labels (at most four)
  and generations stay labels.
- A conditional variance of a centered symbol is the conditional mean of its square:
  `\Var[a \mid b] = c` is lowered as `\E[a^2 \mid b] = c`; of a symbol that is not centered
  it is refused.
- Whatever the compile step knows about pedigree quantities being constant within a relation
  comes from the variable registry (the variables that need only the pedigree), not from a
  list of names; and the judge reports a regressor with no spread in the fitted index set as
  an error naming the request, whatever the compile step thought.
- **One implementation of this section.** The engine's lowering is the only code that decides
  regressor, scale and form; the compile step calls it to validate a claim, and stores nothing
  that the engine would recompute. A `regressor:` written in the entry is the exception: it is
  the stated escape for a right side with several unit-level factors, and it is honored.
- A symbol bound to a spec parameter that occurs inside a unit-level expression is replaced by
  its value **for each study, from that study's complete spec**, so that a sweep over the
  parameter changes the request.
- A claim over generations asks only for the generations it judges: with the `generations`
  option, those (and their shifts for `t+1`, `t-1`); without it, all of them.
- An identity over units is how the `self` method runs, and how exact pedigree claims run on
  the pairs of a relation. Its requests reduce inside the quantity engine, so no value of an
  individual or a pair is exported.

**Letters are bound, never implied.** An individual letter in a claim is one of: a unit letter
bound by `for` (`i: individuals`, or the two letters of a pair, whatever they are:
`'(m, p)': mates`, `'(m, o)': mother_offspring`); a relative of the unit declared in the
claim's `individuals` map (`individuals: {m: 'm(i)', p: 'p(i)'}` for the parents of a pair of
siblings); or an accessor written in the equation itself (`m(i)`, `u(i)`). A symbol with two
individual slots filled by two relatives is the pair variable of that pair
(`\widehat\Theta_{mp}` with the map above is `Theta_hat[mother(i), father(i)]`). An individual
letter that is none of these is a compile error; no letter means "mates" or anything else by
itself. A letter's meaning is fixed by the type of the slot it fills, so one letter may serve
in two roles without ambiguity: in `\widehat\Theta^{(mm)}_{ij} = \tfrac12(1 + \widehat{f}_m)`
with `individuals: {m: 'm(i)'}`, the `m` in the origin slots is the maternal origin and the `m`
in the individual slot is the mother. The equation is entered as the document writes it.

**Sites as units.** Sites are labels unless a moment operator reduces over them, which it does
when its argument involves no individual and no pair. They are then the claim's units, and
the forms apply unchanged: `\E[\beta_k^2 \mid p_k] = \sigma_\beta^2 [2 p_k q_k]^{-1}` with
`for: {k: sites}` is a conditional claim over sites, `slope(beta**2 ~ (2*p*q)**(-1);
over=sites)` with scale `\sigma_\beta^2`. The claim option `sites:` (`all`, `causal`, a named
mask) says which sites.

**Moments over an ensemble.** Some of the document's moments average neither over people nor
over sites but over redraws: over effect sizes with the genotypes held fixed
(`\E[V_A]`, `\Var[V_A \mid \bX]`, `\E[g_i g_j \mid \bX]`), or over founder alleles with the
transmissions held fixed (`\Cov[\cdot \mid \Tinfo]`). A claim says so with
`replicate_level: traits | founders | population` (default `population`, the ordinary
replicates):

- The claim's **outermost** moment operators are then moments over the draws of that level;
  operators inside them reduce over units as usual. The scenario supplies the draws through its
  replicate counts per level (`replicates: {population: 3, traits: 100}`), which the engine
  turns into studies that differ only in `draws.traits` or `draws.founders` (section 2.3). The
  counts may differ by scale (`replicates: {toy: {population: 2, traits: 10, founders: 2},
  full: {population: 6, traits: 100, founders: 5}}`). A draw study carries only the requests of
  the claims at its level; draw 0 is the population's own study.
- **A population-level argument** (`V_A`, itself a variance over individuals): each draw gives
  one number; the ensemble mean or variance (denominator one less than the number of draws) is
  computed by the judge over the draws of one population, and populations are the replicates.
  With a single population the standard error of an ensemble mean is the spread over its
  draws; an ensemble variance from one population has no standard error and is `inconclusive`
  unless the scenario has several populations.
- **A quantity against its own expectation** (`V_A ≈ \E[V_A]`): a leaf outside the ensemble
  operators that itself changes from draw to draw is read in every draw, and the claim says
  that a typical draw is close to the expectation. Its mean deviation over draws is zero by
  construction and is not what is judged. The judged number is the root mean square over the
  draws of the relative deviation (the coefficient of variation of the quantity), with standard
  error that number over the square root of twice the draws less one: the claim holds when it
  is credibly below the tolerance, and is violated when credibly above. A leaf that does not
  change with the draw (a spec parameter, a quantity of the genotypes at level `traits`) is
  read once per population. This form applies only when the claim compares a quantity with a
  moment of that same quantity. Any other leaf outside the operators that changes with the
  draw is replaced by its mean over the draws, and the result says so. A parameter of the
  distribution that is drawn from (the kurtosis of the effect sizes in the `Many-variants`
  justification) is neither: it is the distribution's own value, bound to the spec and read
  once, not the value realized in a draw.
- **A unit-level argument** (`\E[g_i g_j \mid \bX]`, one value per pair): the mean over draws
  for each pair cannot be formed, because unit-level values never leave a draw. It is not
  needed: the other side is fixed across the draws, a regression coefficient is linear in the
  response, so the claim is judged as a conditional claim **within each draw**, and the
  coefficients are averaged over the draws. The side carrying the operator supplies the
  response, the other side the regressor. The compiler checks that the regressor does not
  depend on what is redrawn (no effect size at level `traits`, no allele at level `founders`).
- An ensemble covariance or variance of unit-level arguments is taken as the ensemble mean of
  their product, which is right when the arguments are centered; symbols say so with
  `centered: true` in the symbol table (the document defines `x`, `g`, `e`, `y` centered), and
  the compiler refuses the form otherwise. So
  `\Theta^{(uv)}_{ijk} = \Cov[\mathring{x}^{(u)}_{ik}, \mathring{x}^{(v)}_{jk} \mid \Tinfo] / (p_k q_k)`
  regresses, within each founder draw, `x_u[i]*x_v[j]` on `p*q*Theta_uv` (slope 1).
- A line of a derivation whose only content is that an expectation is linear (a double sum
  over sites of `\E[\beta_k \beta_{k'} \mid \cdot]` that does not separate) is not given a
  quantity: its entry is `status: skip`, naming the lines before and after it that carry the
  checkable content.

**Where each leaf is measured.** In order of precedence: the claim's `on_symbol` map
(`on_symbol: {V_A: {generation: t}}`), the symbol's own `on` in the symbol table, the claim's
`on`. Operators and other leaves without an `on` of their own take the claim's, and
individual-level symbols inside an operator are measured on the operator's units. A generation
in any `on` may be an expression in the claim's generation letter (`t`, `t+1`, `t-1`), in
document time. So for a covariance between mother and offspring in terms of the parents'
variances: `for: {'(m, o)': mother_offspring, t: generations}`, `on: {generation: 't+1'}` for
the pair (a pair is dated by its younger member), while `V_A`, `V_Y` and `rho_y` keep the
symbol table's `on: {generation: t}`.
