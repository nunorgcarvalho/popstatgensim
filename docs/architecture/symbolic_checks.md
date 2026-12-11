# Symbolic checks of identity steps

Status: prototype of 2026-12-07, branch `symbolic-checks` (off `integration`). Round 2 (same
day) adopts the psgw markup settled with the user and the user's rulings (section 1.1). Round 3
reads the real extractor JSON (schema 1 and 2), checks the document from it, and writes a results
file for the web reader (section 7.4).
Code: `src/popstatgensim/checks/symbolic/`. Tests: `tests/checks/test_symbolic.py` (hand-encoded
steps), `tests/checks/test_symbolic_markup.py` (the markup, through extractor-shaped items) and
`tests/checks/test_symbolic_document.py` (the real JSON shape, the report, the results file and
the command line, on `tests/checks/fixtures/psgw_items_v2.json`).
Run `python -m popstatgensim.checks.symbolic.relative_covariance` for a printed report of the
worked cases, the failure demos and the warning demos.

## 1. Purpose

The categorized rewrite of `relative_covariance.tex` (psgw) separates *what* an item is (its
category) from *how* it follows. An item marked `identity` follows by algebra from the items it
depends on (`\dependson{...}`), and each line of a multi-line display carries a hidden
justification `\via{...}`. If its dependencies hold, an identity holds, so it needs no
simulation check of its own. This package confirms that claim symbolically: for each step it
checks that the step's two sides are equal given only what the step cites.

What it is for:

- confirming identity steps, so their measured checks can be dropped;
- catching wrong algebra and under-justified steps (a `\via` that omits something the step
  needs) with a readable residual;
- flagging over-citation ("cited but not needed"), the first signal of a restated assumption;
- checking items marked as restating earlier ones (section 8).

### 1.1 The settled markup and the user's rulings (2026-12-07)

The psgw session settled the markup with the user (psgw `tex/config.sty`):

- inline terms `\term{...}`, `\term*{...}`, `\term[id]{...}`;
- a hidden `\definition{<id>}{def, symbol, forms, kind, domain, aliases, related}` per defined
  term;
- a hidden `\claim{<id or label>}{category, dependson, follows, approximate, over, pairs, domain,
  independent, restates, note}` per typed item (`follows = identity`; `over` is `individuals`,
  `variants` or `draws`);
- `\stmt{<id>}{$...$}` marks an inline typed formula; `\via{...}` closes each display line
  (hidden); `\revokes{...}` (hidden); `\boxref{Id}` cites a box;
- boxes keep their names, with an optional category: `\begin{assumption}[S-eq]{Id}{Name}`
  (likewise `approximation`; starred versions for restated items).

The user's rulings, and what the checker does with them:

1. **`\dependson` need not list definitions** (for now). Definitions are always available to a
   check and reported when used without a citation (section 3.3).
2. **"Cited but not needed" warns.** A step that verifies but cites ids it did not need gets a
   warning naming them (section 4).
3. **`support` merges into `domain`**, written in LaTeX set notation (`domain = {\{0,1\}}`) on
   the `\definition` introducing a variable or on the box stating it (Biallelic). The checker
   reads `domain` and parses the set (section 3.3).
4. **The `.tex` stays as written; the checker parses function applications** `f_x(...)` itself
   (section 7.1).

The extractor (psgw `scripts/extract_items.py`) and its JSON do not exist yet, so the JSON key
names live in one module only, `adapter.py` (section 7).

## 2. Where it sits

`popstatgensim.checks.symbolic` is a subpackage of the checks framework, outside
`checks.core` (which stays standard library and numpy only). SymPy is a new **optional**
dependency, part of the verification engine's extra `checks` in `pyproject.toml`
(`pip install popstatgensim[checks]`);
importing the subpackage without SymPy raises an `ImportError` that says so. Nothing else in
psgs imports it. The tests skip without SymPy.

| Module | Role |
|---|---|
| `operators.py` | `E`, `Var`, `Cov`: unevaluated moment nodes with an averaging context |
| `vocabulary.py` | `Family`, `Vocabulary`: the document's symbols, indices and literals |
| `domains.py` | `Domain`: a variable's domain, parsed from LaTeX set notation |
| `premises.py` | `Rule`, `Independence`, `Premise`, `Registry` (premises by document id) |
| `normal.py` | the normalizer, residual simplification, the numeric spot check |
| `steps.py` | `Step`, `Line`, `Display`, the `Checker` and its results |
| `adapter.py` | the input layer: LaTeX (with function applications) and the extractor's JSON to steps and premises |
| `document.py` | a whole document: per-item report, results file, the command line (`__main__.py`) |
| `relative_covariance.py` | the hand-encoded premises and steps of Sections 1.1 to 1.2.2 |

## 3. Representation

### 3.1 Symbols

A **family** is one symbol of the notation with its index slots: `G^{(u)}_{ik}` is the family
`G_allele` with slots `u` (origin), `i` (individual), `k` (site). Family names are the ids of the
shared symbol vocabulary (the `id` of each entry of the LaTeX front end's symbol table), so a tree
parsed from the document's LaTeX lands on the same SymPy objects as a hand-encoded step. A family
becomes a SymPy `IndexedBase` (or a `Symbol` when it has no indices, or a `Function` for the
document's unknown maps `f_g`, `f_\beta`, `f^{(k)}_g`; a function family may have leading index
slots, as `f^{(k)}_g` has the site, and lists the LaTeX `heads` it is written with). Index letters are plain symbols; index
literals (`m`, `p` for the parents of origin) are their own symbols, distinct from the allele
frequency `p_k` although both print as `p`.

A family also records the **averaging contexts** in which it is random. The document averages
over different things in different places: `\E[G_{ik}]` averages over individuals, moments of
effect sizes average over variants, and some statements average over draws (the hidden `over` key
of a `\claim`: `individuals`, the default, `variants` or `draws`).
`\beta_k` is a constant for an expectation over individuals and random for one over variants.
Facts about a family (its domain, moments, independence) are **not** declared with it; they
come from the premises a step cites, so a check shows what it rests on.

### 3.2 Moments

`E(x, over)`, `Var(x, over)` and `Cov(x, y, over)` are unevaluated SymPy functions whose last
argument is the context (`individuals`, `variants` or `draws`). They print as `E[...]`, or
`E_variants[...]` outside the default context.

### 3.3 Premises

The `Registry` maps document ids (equation labels, box ids, claim ids, definition ids) to
**premises**, with aliases (a box id and its equation label, `Linearity` and `eq:linearity`; a
`subequations` label and its parts, `eq:centered`). A premise contributes any of:

- **Rewrite rules**: an equation oriented left to right, for every value of its generic index
  letters (which become wildcards). Definitions, structural equations and moment facts all take
  this form:

  | Premise | Rule |
  |---|---|
  | `eq:centered-allele` (definition) | $x^{(u)}_{ik} \to G^{(u)}_{ik} - p_k$ |
  | `eq:linearity` (structural) | $f^{(k)}_g(G^{(m)}_{ik}, G^{(p)}_{ik}) \to \beta_k G_{ik}$ |
  | `eq:allele-freq` (assumption, a moment fact) | $\mathrm{E}[G^{(u)}_{ik}] \to p_k$ |
  | `genotype-mean` (a result) | $\mathrm{E}[G_{ik}] \to 2 p_k$ |

- **Domains**: the set a family takes values in, as the document writes it in LaTeX
  (`domains.parse_domain` reads `\{0, 1\}`, `\{-1, 1\}`, intervals such as `(0, 1)` and
  `[0, \infty)`, `\mathbb{R}`, `\R`, `\mathbb{R}_{>0}`, `\mathbb{Z}_{>0}`; anything else is kept
  as `unknown` and does nothing). A **finite** domain reduces powers modulo the set's polynomial:
  `Biallelic` ($G^{(u)}_{ik} \in \{0, 1\}$) gives $(G^{(u)}_{ik})^n = G^{(u)}_{ik}$, and the
  definition of $\delta_k \in \{-1, 1\}$ gives $\delta_k^2 = 1$. Every domain tells the numeric
  spot check where to draw synthetic values. This replaces round 1's separate `support`.
- **Independences**: groups of families mutually independent in a context, so that an
  expectation of a product of functions of different groups factors. The new $\delta_k$
  assumption gives $\delta_k \perp \mathcal{B}_k$ over variants.

Each premise has a **kind**: `definition`, `structural`, `assumption` or `result`.
Definitions are always available, cited or not, because every item uses the definitions of the
symbols it contains (the user's ruling 1: `\dependson` need not list them); a check lists the
definitions it used without a citation. Every other kind is
used only when cited. Results are identities registered as premises so later steps can cite
them (the first line of `eq:genetic-value` cites `genotype-mean`).

The **strong form** of an assumption is what the premise encodes, as the document's logic does
(the $\delta_k$ independence, not its weak form $\mathrm{E}[\delta_k \mid \mathcal{B}_k] = 0$).
The measured checks test the weak form; the symbolic check shows what follows from the strong one.

### 3.4 Steps and displays

A `Step` is `lhs REL rhs` with the ids it cites, and two flags from the `\claim`: `approximate`
(the step is `not_checkable`, whatever its relation) and `restates` (the ids it restates, which
count as citations: a restated item must follow from what it restates). A `Display` is a multi-line chain: its first
side, then per line the relations that line introduces and its `\via` ids. Each relation becomes
a step citing its own line's ids (a line such as `g_i = A &= B \via{...}` holds two relations,
both covered by its `\via`); the display's dependencies are the union of its lines'. A `:=` in a
chain is a definition: listed, not checked (in `x_{ik} := x^{(m)}_{ik} + x^{(p)}_{ik} = G_{ik} -
2p_k`, only the second relation is a step).

## 4. What "verified" means

The checker normalizes `lhs - rhs` under the premises (the cited ones and every definition)
and simplifies the result. **Verified means the residual is exactly zero.**

The normalizer rewrites **top-down**. At each node it first tries the premises' rules on the node
itself, then normalizes the children, and only then decomposes a moment (`Var` into
expectations, an expectation of a product into a product over independent groups). Trying the
highest-level fact first is what lets a step use what it cites: with only `genotype-mean` cited,
$\mathrm{E}[\beta_k G_{ik}]$ must become $2\beta_k p_k$ before $G_{ik}$ is unfolded into
$G^{(m)}_{ik} + G^{(p)}_{ik}$, a form the cited fact no longer matches. For the same reason,
**definitions are lazy inside moments**: outside a moment they are applied at once; inside, a
defined symbol is unfolded only when no cited fact matches the moment as it stands. So
$\mathrm{Var}[\tilde x^{(u)}_{ik}]$ citing `centered-var` becomes
$\mathrm{Var}[x^{(u)}_{ik}] / (2 p_k q_k) = \tfrac12$, using the cited variance rather than the
allele frequency it rests on.

Built-in mathematics (never cited): linearity of `E` over sums, over sums across an index, and
over constant factors; `Var(cX + d) = c^2 Var(X)`; bilinearity of `Cov`;
`Var(X) = E[X^2] - E[X]^2`; `Cov(X, Y) = E[XY] - E[X]E[Y]`. A factor is a constant for a moment
when none of its leaves is random in that moment's context.

**Sums over variants** are SymPy `Sum`s over `k = 1..M`. Residual sums with the same limits are
merged and compared **term by term** (the summand of the difference must simplify to zero). That
is sufficient for equality and is what the identities here need; it does not prove identities
that hold only after summation (for example, by reindexing or cancellation across sites).

**Side conditions.** Simplification is generic: SymPy cancels $p_k q_k / (2 p_k q_k)$ to
$\tfrac12$ without asking that $p_k q_k \neq 0$. The document's domains ($p_k \in (0,1)$)
guarantee it; the first version does not track such conditions. Domains are used only by the
numeric spot check below.

**Results.** Each `StepResult` also lists the cited ids it used (in the step's own words,
aliases as cited), the definitions it used without a citation, the cited ids it did not need, and
cited ids the registry does not encode.

**Warnings** (the user's ruling 2). A result carries two kinds of warning, whatever its verdict:

- `cited but not needed: <id>`: over-citation. For a standalone step, an id of its citations no
  rewrite used. For a display, judged **per line**: a `\via` id that no relation of its line
  needed (a line such as `g_i = A &= B \via{...}` holds two relations, and an id needed by either
  is needed). A restated item whose restated ids all go unused is the signal section 8 is after.
- `cited but not encoded: <id>`: the registry has no premise of that id, so the check could not
  use it. A failure with such a citation is `not_checkable`, not `failed`.

Results serialize with `to_dict()` (keys `status`, `residual`, `used`, `implicit`, `unused`,
`missing`, `restates`, `warnings`, ...; LaTeX in the document's notation on request) and print
with `summary()`.

### Verdicts

| Verdict | When |
|---|---|
| `verified` | the residual is exactly zero |
| `failed` | the residual is not zero. It comes with the residual, the moments in it that no premise determines (the step needs a premise it does not cite, or does not follow), and, when it can be evaluated, a synthetic point where it is nonzero |
| `not_checkable` | a claim marked `approximate`; a relation outside algebra (`≈`, `<`, `≤`, a limit); a claim with no formula to check (a restated box stated in words); a side the input layer could not read; a residual SymPy could not reduce although it vanishes at random points; a rewriting that did not terminate; or a nonzero residual from a step that cites ids the registry does not encode |

The residual shown is the more compact of two normal forms: with every definition unfolded, and
with only the cited premises (which keeps defined symbols folded: $\sum_k (1 -
\sqrt{2 p_k q_k})\,\beta_k x_{ik}$ rather than the same thing in alleles). The fully unfolded
one is kept as well, and the unresolved moments are read from it.

## 5. Worked cases (Sections 1.1 to 1.2.2)

All verify. Ids in *italics* are provisional (no name in the document yet; listed in
`relative_covariance.PROVISIONAL_IDS`).

| Item | Cites | Definitions used without a citation |
|---|---|---|
| `genotype-mean`: $\mathrm{E}[G_{ik}] = 2p_k$ | `eq:genotype`, `eq:allele-freq` | |
| *`allele-var`*: $\mathrm{Var}[G^{(u)}_{ik}] = p_k q_k$ | `Biallelic`, `eq:allele-freq` | *`def:q`* |
| *`centered-mean`*: $\mathrm{E}[x^{(u)}_{ik}] = \mathrm{E}[x_{ik}] = 0$ | `eq:centered`, `eq:allele-freq` | |
| `eq:centered-genotype`: $x^{(m)}_{ik} + x^{(p)}_{ik} = G_{ik} - 2p_k$ | `eq:centered-allele`, `eq:genotype` | |
| *`centered-var`*: $\mathrm{Var}[x^{(u)}_{ik}] = p_k q_k$ | `eq:centered-allele`, *`allele-var`* | *`def:q`* |
| *`standardized-allele-var`*: $\mathrm{Var}[\tilde x^{(u)}_{ik}] = \tfrac12$ | `eq:standardized`, *`centered-var`* | *`def:q`* |
| `eq:genetic-value`, line 1 (two relations; function applications) | `eq:additive-pheno-g`, `Additivity`, `Linearity`, `genotype-mean` | `eq:genotype` |
| `eq:genetic-value`, line 2 | `eq:centered-genotype` | `eq:centered-allele`, `eq:genotype` |
| `eq:genetic-value`, line 3 | `eq:standardized`, `eq:standardized-effect` | *`def:q`*, `eq:centered-allele`, `eq:centered-genotype` |
| `Effects-first-moment-zero`: $\mathrm{E}[\beta_k] = 0$ over variants | *`Effects-sign`*, `eq:effect-size-function` | |
| *`effect-size-square`*: $\beta_k^2 = f^y_\beta(\mathcal{B}_k)$ | `eq:effect-size-function` | *`def:delta`* |

The `\via` lists of `eq:genetic-value` are the handoff's (notes, section 4); each is needed, so
no line warns.

Round 2 reaches the same verdicts **from the markup alone**: `test_symbolic_markup.py` writes
Sections 1.1 to 1.2.2 as extractor-shaped `\definition` and `\claim` items (LaTeX only, no
hand-built SymPy), builds the registry with `premises_from_extractor` (no warnings), and checks
every identity, line 1 of `eq:genetic-value` included.

## 6. Failure demos

| Demo | Verdict and residual |
|---|---|
| $\mathrm{Var}[\tilde x^{(u)}_{ik}] = 1$ (wrong constant) | `failed`, residual $-\tfrac12$ |
| $\sum_k \beta_k x_{ik} = \sum_k \tilde\beta_k x_{ik}$ (a wrong display line) | `failed`, residual $\sum_k (1 - \sqrt{2}\sqrt{p_k q_k})\,\beta_k x_{ik}$ |
| $\mathrm{Var}[x_{ik}] = 2p_kq_k$ from `eq:centered`, `Biallelic`, `eq:allele-freq` | `failed`, residual $2\,\mathrm{E}[G^{(m)}_{ik} G^{(p)}_{ik}] - 2p_k^2$; unresolved $\mathrm{E}[G^{(m)}_{ik} G^{(p)}_{ik}]$. This is the document's own remark that the step needs $\mathrm{Cov}[x^{(m)}_{ik}, x^{(p)}_{ik}] = 0$ |
| $\mathrm{Var}[G^{(u)}_{ik}] = p_k q_k$ without citing `Biallelic` | `failed`, residual $\mathrm{E}[(G^{(u)}_{ik})^2] - p_k$; unresolved $\mathrm{E}[(G^{(u)}_{ik})^2]$ |
| $\mathrm{Var}[x_{ik}] \approx 2p_kq_k$ (`eq:var-x`) | `not_checkable`: an approximation |

Warning demos (`relative_covariance.warning_demos`): $\mathrm{E}[G_{ik}] = 2p_k$ citing
`Biallelic` as well verifies with `cited but not needed: Biallelic`; citing an id the registry
lacks verifies with `cited but not encoded`.

## 7. Input layer

The worked cases are still hand-encoded in `relative_covariance.py` (they pin the expected
answers). The input layer, `adapter.py`, reads the same items from the document's LaTeX, through
the shapes the psgw extractor will emit. Only `adapter.py` knows the JSON key names; when the
extractor settles, only it changes.

### 7.1 LaTeX, with function applications

`adapter.LatexReader` turns the document's LaTeX into SymPy. It uses the existing LaTeX front end
(`checks.core.latex`, with its symbol and macro tables) for everything except **function
applications**, which the front end's subset does not include (the user's ruling 4: the `.tex`
stays as written). Per side of a chain, after macro expansion:

1. each application of a function family is found by the family's `heads` (`f_g`, `f_g^{(k)}`,
   `\fbeta`), with its leading index slots read from the head's scripts;
2. its arguments are split at top-level commas and parsed recursively, so nested applications and
   any expression the front end reads are allowed;
3. the application is replaced by a placeholder symbol that the front end parses like any other
   symbol, carrying the application's index letters (so `\sum_k` binds them), and mapped back
   to the SymPy application afterwards.

A side with no function head is parsed directly, so `\beta_k (G_{ik} - 2p_k)` stays a product.
`\via{}`, `\label{}` and `&` are stripped first. Anything the reader does not support
(conditional moments, sums excluding a term, index expressions such as `m(i)`, `corr`, a symbol
missing from the table) makes the step `not_checkable` with the reason.

### 7.2 Items to steps

`items_from_extractor` selects the claims to check: those with `follows = identity`, and those
with `restates` (section 8). Provisional shapes (one element of the extractor's JSON list):

```json
{"type": "claim", "id": "genotype-mean", "follows": "identity",
 "dependson": ["eq:genotype", "eq:allele-freq"], "tex": "\\E[G_{ik}] = 2 p_k"}
{"type": "claim", "id": "eq:genetic-value", "follows": "identity",
 "lines": [{"tex": "g_i = f_g(\\Ginfo_i) - \\E[f_g(\\Ginfo_i)] &= \\sum_{k=1}^{M} \\beta_k (G_{ik} - 2p_k)",
            "via": ["eq:additive-pheno-g", "Additivity", "Linearity", "genotype-mean"]},
           {"tex": "&= \\sum_{k=1}^{M} \\beta_k x_{ik}", "via": ["eq:centered-genotype"]}]}
```

`over` defaults to `individuals`. `approximate` and `restates` pass through to the step.
`dependson`, `restates` and `aliases` may be lists or comma-separated strings. `tex` may be a
list, for a display holding several equations side by side (ids get `#1`, `#2`, ...). A display
line after the first starts with its relation; an inline claim cites its `dependson`.

### 7.3 Items to premises

`premises_from_extractor(items, reader, registry)` fills the registry from the same items and
returns warnings for what it could not read (it never raises on a bad item).

```json
{"type": "definition", "id": "def:delta", "symbol": "\\delta_k", "kind": "input-parameter",
 "domain": "\\{-1, 1\\}"}
{"type": "claim", "id": "Biallelic", "category": "S-dom", "domain": "G^{(u)}_{ik} \\in \\{0, 1\\}"}
{"type": "claim", "id": "Effects-sign", "category": "S-law", "over": "variants",
 "independent": "\\delta_k ; \\Binfo_k", "tex": "\\E[\\delta_k] = 0"}
{"type": "claim", "id": "def:q", "tex": "q_k := 1 - p_k"}
```

- **Kind.** A `\definition` is a definition premise (it contributes its `domain`, for the family
  of its `symbol`). A claim with `follows = identity` is a `result`; otherwise the first letter
  of its `category` decides (`S` structural, `P` assumption, `R` result); with no category, a
  claim whose math is a definition (`:=`) is a definition, and any other an assumption.
- **Rules.** Each equation becomes a rewrite rule, oriented: a `:=` from its defined side; a
  moment fact from its moment (`\E[G^{(u)}_{ik}] = p_k` rewrites the moment); otherwise from the
  side that is a single symbol, function application or moment, left first. A chain containing a
  `:=` contributes only its definitions (what follows in the chain is an identity, checked, not
  assumed). An identity's sides each rewrite to its last side, so later steps can cite it. An
  `approximate` claim contributes no equations.
- **Domains.** On a claim, `domain` names its variable, `X \in S`, several separated by `;`. A
  bare set is accepted only on a `\definition`, whose `symbol` names the variable.
- **Independence.** `independent` lists groups separated by `;`, members of a group by `,`; the
  groups are mutually independent in the claim's `over` context.
- **Aliases.** `aliases` (a box id and its equation label) and `parts` (the items a
  `subequations` label stands for) register aliases, so a citation by either name resolves.

### 7.4 The real extractor JSON (round 3)

psgw's `scripts/extract_items.py` emits one JSON object per document: `schema_version` (1, or 2,
which only changes `categories` from `{code: family}` to `{code: {family, label}}`), `source`,
`categories`, `labels`, `items`, `definitions`, `terms`, `revokes`, `edges`, `warnings`.
`adapter.read_extracted` accepts both versions (and round 2's provisional list) and refuses
anything else with a reason. Item types are `box`, `display`, `subequations`, `inline` and
`hidden`; an item is **typed** when it carries a `\claim` key. What the checker does with them,
beyond section 7.3:

- **Kinds** come from the category's family (`structural`; `parameter`: an assumption;
  `result`; `other`: an assumption). Any item whose math is `lhs := rhs` **defines** `lhs`
  (implicit), whatever its category or `follows` (the psgw session's answer, round 4; an identity
  such as `eq:centered-genotype`, `x_{ik} := x^{(m)}_{ik} + x^{(p)}_{ik} = G_{ik} - 2p_k`, defines
  $x_{ik}$ and its `=` is still checked). An untyped item without `:=` gives nothing: it is not
  rewritten yet.
- **Refinements.** When several items define one symbol, a later one that depends on an earlier
  one (`dependson`, `via` or `restates`, transitively, aliases resolved) **refines** it:
  `Additive-phenotype` ($y_i := g_i + e_i$, depending on `eq:pheno-function`) refines
  `eq:pheno-function` ($y_i := f_y(\ldots) - \mathrm{E}[f_y(\ldots)]$). The refined definition
  stops being implicit; it keeps its rules, used when cited, under its category's kind.
  Definitions of one symbol that are not linked this way are a warned conflict.
- **Probabilities.** `\Pr(X = a) = c`, for a variable whose domain is a two-point set $\{a, b\}$
  (from a `\definition`), gives the moment fact $\mathrm{E}[X] \to ac + b(1 - c)$ in the item's
  `over` context (`Effects-sign`: $\Pr(\delta_k = 1) = \tfrac12$ with $\delta_k \in \{-1, 1\}$
  gives $\mathrm{E}_{\text{variants}}[\delta_k] = 0$). Other probability statements are not
  read.
- **A definition that names a moment** (`p_k := \E[G^{(u)}_{ik}]`, the flipped `eq:allele-freq`)
  rewrites the moment to its name, not the name to the moment, whose extra indices could not be
  bound.
- **Side-by-side equations** in one row (`a := b , \qquad c := d`, as in `eq:standardized`) are
  split at a top-level `\qquad`; a part that starts with text or holds no relation (`\qquad
  \text{for } u \in \{m, p\}`) is a qualifier and stays with its equation.
- **Boxes.** A display that is a box's statement (`statement_of`) is read through the box, so
  its label is an alias of the box. A statement written with `\perp` is read from `independent`,
  a list of statements each listing mutually independent members.
- **Bare forms.** A definition's `forms` (`g` for `g_i`) read as the family at its generic
  indices (`\E[g]` is `\E[g_i]`).
- **The symbol table** is built from the vocabulary's own templates (`Vocabulary.symbol_entries`)
  and the document's `macros.sty`, so no separate symbol file is needed for the families the
  vocabulary knows; `--symbols` adds more.

**Command line.** `python -m popstatgensim.checks.symbolic items.json` prints the report: per
typed item, its verdict (`verified`, `failed`, `not_checkable` for checked items; `premise`,
`unread`, `nothing` otherwise), what it contributes as a premise, its checks, the exact form of an
approximate claim (for information), its `dependson` ids that are not encoded, and its warnings;
then the definitions with a domain and a count of the untyped items. Options: `--macros` (default:
`tex/macros.sty` found upward from the `.tex` the JSON names), `--symbols`, `--json` (the full
report), `--results` (below), `--untyped-warnings`, `--no-probe`. The exit code is 1 when a step
fails.

**Results file** (request E2 of the reader design, `--results out.json`), plain JSON a reader
joins without importing psgs:

```json
{"schema": "psgs.symbolic_results/1", "source_digest": "sha256:<hex of the extractor's JSON>",
 "source": "relative_covariance.tex",
 "results": [{"id": "eq:genetic-value", "line": 1, "status": "verified", "reason": "",
              "residual_tex": null, "unresolved_tex": [], "used": ["eq:centered-genotype"],
              "unused": [], "missing": [], "restates": []}]}
```

One record per checked inline or hidden item (`line` null, also for a chain $a = b = c$; a
one-row box or display has `line` 0), and per checked row of a display (`line` the 0-based index into the extractor's `lines`, as in
its `via` edges; a row with two relations is one record, its worst status). `residual_tex` and
`unresolved_tex` are in the document's notation. `unused` is the over-citation (verified records
only).

**On the current document** (2026-12-07, after the rewrite of Section 1.2; extractor schema
2, no extractor warnings): 28 typed items, 10 of them identities or restated items. Nine verify:
`genotype-mean`, `allele-var`, `eq:centered-genotype`, `centered-mean`, `centered-allele-var`,
`standardized-allele-var`, the three lines of `eq:genetic-value`, `Effects-first-moment-zero`
(restating `Effects-sign` and `eq:effect-size-function`) and `effect-size-square`. One warning:
`centered-mean` cites `genotype-mean` without needing it. `Effects-env-constant` is
`not_checkable`: a restated box stated in words (what $\beta_k$ does not depend on), which needs a
dependency-structure check, not algebra. Not read as premises: `Env-indep` (index-aware) and
`Biallelic-architecture` ($f_g$ of a set). The exact forms of the three approximate mean claims
verify from their `dependson`.

### 7.5 Unmapped symbols and the macros file

A symbol the symbol table lacks makes its equation unreadable (`not_checkable` or `unread`), so
the report ends with **Unmapped symbols**: each one with the ids of the items that use it
(`DocumentReport.unmapped_symbols()`, also under `unmapped_symbols` in the JSON). A symbol
written with a macro of `tex/macros.sty` shows in its expanded form (`\dlin_{ij}` as
`d_{ij}^{(\mathcal{L})}`). If `macros.sty` is not found (the JSON sits outside the psgw tree
and `--macros` is not given), `load_document` emits a `MacrosNotFound` warning, the report says
so, and every symbol written with a macro (`\Ginfo_i`, `\Binfo_k`) is unmapped. Test:
`tests/checks/test_symbolic_unmapped.py` (fixtures `psgw_items_v3.json`, `psgw_macros_v3.sty`);
with `PSGW_ROOT` set it also checks the live document against its list of known gaps.

## 8. Restated assumptions

An item marked `restates = {...}` (a starred box) is checked like an identity: its statement must
verify under the premises of what it restates, which count as its citations. One stated in words
only is `not_checkable` ("no formula to check"). `Effects-first-moment-zero` is
already such a case (it verifies from the $\delta_k$ box and `eq:effect-size-function`). Detecting
restatements *automatically* would try each assumption against the premises before it and flag
those that verify. `Effects-env-constant` is not algebraic in this sense (it says what $\beta_k$
does not depend on, which follows from the domain restriction of `eq:additive-pheno-g` and
Linearity), so it needs a dependency-structure check rather than SymPy.

## 9. Out of scope in this version

- Inequalities, limits and approximations (`not_checkable`).
- Conditional moments ($\mathrm{E}[\delta_k \mid \mathcal{B}_k]$), so the weak forms are not
  checked symbolically.
- Index-aware facts: independence is declared between families, not between index values
  ($\delta_k \perp \mathcal{B}_l$ for $k \neq l$); sums excluding a term; double sums whose
  diagonal terms need separating (LD, $\sum_{k \neq l}$); generation offsets.
- Side conditions of simplification (section 4).
- Approximations (`approximate`) and the `pairs` and `\revokes` markup: read, not checked.
- Randomness of a family per context is still declared by hand in the vocabulary; it could come
  from the definitions' `kind` (section 10).
- Rewriting budgets: a premise cycle stops at 20,000 node visits or nesting 150 and is reported
  `not_checkable`; long Section 3 derivations may need the budgets raised.

## 10. Open items and requests

Settled since round 1: function applications (the checker parses them), `support` (now
`domain`), whether `\dependson` lists definitions (no), whether over-citation warns (yes).

For the psgw session (markup and extractor):

1. **Item shape.** Per claim the JSON needs `id`, `follows`, `dependson`, `over`, `approximate`,
   `restates`, `category`, `domain`, `independent`, and either `tex` (string, or list for several
   equations side by side) or `lines` (`tex` and `via` per line); per definition `id`, `symbol`,
   `kind`, `domain`. Also `aliases` (box id and equation label) and `parts` (subequations).
2. **A claim's `domain` names its variable** (`G^{(u)}_{ik} \in \{0,1\}`); a bare set only on a
   `\definition`. If the `\definition` of $G^{(u)}_{ik}$ also states `\{0,1\}`, citing Biallelic
   becomes redundant and would warn as over-cited; the domain should live in one place.
3. **`independent` format**: groups separated by `;`, members by `,`, in the claim's `over`.
4. **Machine-readable definitions of derived quantities** (`q_k := 1 - p_k`, $\delta_k$, the
   standardized variables): each needs its equation, for instance as a `\stmt` with `:=`, or
   the checker cannot unfold it.
5. **Ids** for the items this prototype names provisionally (`PROVISIONAL_IDS`: `def:q`,
   `def:delta`, `Effects-sign`, `allele-var`, `centered-mean`, `centered-var`,
   `standardized-allele-var`, `effect-size-square`).

6a. **Round 3, from the real JSON** (for the psgw session): $q_k := 1 - p_k$ and the domain
   $\delta_k \in \{-1, 1\}$ need machine-readable forms (section 7.4); `Biallelic-architecture`
   ($f_g$ of a set $\{G^{(m)}_{ik}, G^{(p)}_{ik}\}_{k=1}^M$) is a domain restriction of $f_g$ the
   checker cannot encode (it is not needed: `Additivity` states the form used); `Env-indep` is
   index-aware; the meaning of `independent`'s nested lists (statements of mutually independent
   members) should be confirmed; two `:=` define $y_i$ (`eq:pheno-function` and
   `eq:additive-pheno-y`).

Technical, on our side:

6. Randomness per context is hand-declared in the vocabulary; it could be read from the
   definitions' `kind` (input parameter, random variable, ...).
7. A function placeholder carries one index letter per index type (origin, individual, site);
   an application with two site indices would need more.
8. `LatexReader` uses `checks.core.latex._parse_side`, a private function of the front end; it
   should become public if this merges.
