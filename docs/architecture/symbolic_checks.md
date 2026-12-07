# Symbolic checks of identity steps (first version)

Status: design and prototype of 2026-12-07, branch `symbolic-checks` (off `integration`).
Code: `src/popstatgensim/checks/symbolic/`. Tests: `tests/checks/test_symbolic.py`.
Run `python -m popstatgensim.checks.symbolic.relative_covariance` for a printed report of the
worked cases and the failure demos.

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
- later, detecting restated assumptions (an item that follows from earlier ones; section 8).

The markup names (`\via`, `\dependson`, `\claim`, `\identity`) and the extractor's JSON are not
final; the user-facing psgw session is designing them. The input layer is therefore a thin
adapter (section 7), and the worked cases are hand-encoded.

## 2. Where it sits

`popstatgensim.checks.symbolic` is a subpackage of the checks framework, outside
`checks.core` (which stays standard library and numpy only). SymPy is a new **optional**
dependency, the extra `symbolic` in `pyproject.toml` (`pip install popstatgensim[symbolic]`);
importing the subpackage without SymPy raises an `ImportError` that says so. Nothing else in
psgs imports it. The tests skip without SymPy.

| Module | Role |
|---|---|
| `operators.py` | `E`, `Var`, `Cov`: unevaluated moment nodes with an averaging context |
| `vocabulary.py` | `Family`, `Vocabulary`: the document's symbols, indices and literals |
| `premises.py` | `Rule`, `Support`, `Independence`, `Premise`, `Registry` (premises by document id) |
| `normal.py` | the normalizer, residual simplification, the numeric spot check |
| `steps.py` | `Step`, `Line`, `Display`, the `Checker` and its results |
| `adapter.py` | expression trees and extractor items to steps (the thin input layer) |
| `relative_covariance.py` | the hand-encoded premises and steps of Sections 1.1 to 1.2.2 |

## 3. Representation

### 3.1 Symbols

A **family** is one symbol of the notation with its index slots: `G^{(u)}_{ik}` is the family
`G_allele` with slots `u` (origin), `i` (individual), `k` (site). Family names are the ids of the
shared symbol vocabulary (the `id` of each entry of the LaTeX front end's symbol table), so a tree
parsed from the document's LaTeX lands on the same SymPy objects as a hand-encoded step. A family
becomes a SymPy `IndexedBase` (or a `Symbol` when it has no indices, or a `Function` for the
document's unknown maps `f_g`, `f_\beta`, `f^{(k)}_g`). Index letters are plain symbols; index
literals (`m`, `p` for the parents of origin) are their own symbols, distinct from the allele
frequency `p_k` although both print as `p`.

A family also records the **averaging contexts** in which it is random. The document averages
over different things in different places: `\E[G_{ik}]` averages over individuals, while
moments of effect sizes average over variants (the hidden `over = variants` key of the rewrite).
`\beta_k` is a constant for an expectation over individuals and random for one over variants.
Facts about a family (its support, moments, independence) are **not** declared with it; they
come from the premises a step cites, so a check shows what it rests on.

### 3.2 Moments

`E(x, over)`, `Var(x, over)` and `Cov(x, y, over)` are unevaluated SymPy functions whose last
argument is the context (`individuals` or `variants`). They print as `E[...]`, or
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

- **Supports**: a family takes values in a finite set, so its powers reduce modulo the set's
  polynomial. `Biallelic` gives $(G^{(u)}_{ik})^n = G^{(u)}_{ik}$; the definition of
  $\delta_k \in \{-1, 1\}$ gives $\delta_k^2 = 1$.
- **Independences**: groups of families mutually independent in a context, so that an
  expectation of a product of functions of different groups factors. The new $\delta_k$
  assumption gives $\delta_k \perp \mathcal{B}_k$ over variants.

Each premise has a **kind**: `definition`, `structural`, `assumption` or `result`.
Definitions are always available, cited or not, because every item uses the definitions of the
symbols it contains (in the rewrite, an edge to a definition is a "uses" edge and needs no
`\dependson`); a check lists the definitions it used without a citation. Every other kind is
used only when cited. Results are identities registered as premises so later steps can cite
them (the first line of `eq:genetic-value` cites `genotype-mean`).

The **strong form** of an assumption is what the premise encodes, as the document's logic does
(the $\delta_k$ independence, not its weak form $\mathrm{E}[\delta_k \mid \mathcal{B}_k] = 0$).
The measured checks test the weak form; the symbolic check shows what follows from the strong one.

### 3.4 Steps and displays

A `Step` is `lhs REL rhs` with the ids it cites. A `Display` is a multi-line chain: its first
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
cited ids the registry does not encode. A display reports, per line, the `\via` ids no step of
that line needed.

### Verdicts

| Verdict | When |
|---|---|
| `verified` | the residual is exactly zero |
| `failed` | the residual is not zero. It comes with the residual, the moments in it that no premise determines (the step needs a premise it does not cite, or does not follow), and, when it can be evaluated, a synthetic point where it is nonzero |
| `not_checkable` | a relation outside algebra (`≈`, `<`, `≤`, a limit); a side the input layer could not read; a residual SymPy could not reduce although it vanishes at random points; a rewriting that did not terminate; or a nonzero residual from a step that cites ids the registry does not encode |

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
| `eq:genetic-value`, line 1 (two relations) | `eq:additive-pheno-g`, `Additivity`, `Linearity`, `genotype-mean` | `eq:genotype` |
| `eq:genetic-value`, line 2 | `eq:centered-genotype` | `eq:centered-allele`, `eq:genotype` |
| `eq:genetic-value`, line 3 | `eq:standardized`, `eq:standardized-effect` | *`def:q`*, `eq:centered-allele`, `eq:centered-genotype` |
| `Effects-first-moment-zero`: $\mathrm{E}[\beta_k] = 0$ over variants | *`Effects-sign`*, `eq:effect-size-function` | |
| *`effect-size-square`*: $\beta_k^2 = f^y_\beta(\mathcal{B}_k)$ | `eq:effect-size-function` | *`def:delta`* |

The `\via` lists of `eq:genetic-value` are the handoff's (notes, section 4); each is needed.

## 6. Failure demos

| Demo | Verdict and residual |
|---|---|
| $\mathrm{Var}[\tilde x^{(u)}_{ik}] = 1$ (wrong constant) | `failed`, residual $-\tfrac12$ |
| $\sum_k \beta_k x_{ik} = \sum_k \tilde\beta_k x_{ik}$ (a wrong display line) | `failed`, residual $\sum_k (1 - \sqrt{2}\sqrt{p_k q_k})\,\beta_k x_{ik}$ |
| $\mathrm{Var}[x_{ik}] = 2p_kq_k$ from `eq:centered`, `Biallelic`, `eq:allele-freq` | `failed`, residual $2\,\mathrm{E}[G^{(m)}_{ik} G^{(p)}_{ik}] - 2p_k^2$; unresolved $\mathrm{E}[G^{(m)}_{ik} G^{(p)}_{ik}]$. This is the document's own remark that the step needs $\mathrm{Cov}[x^{(m)}_{ik}, x^{(p)}_{ik}] = 0$ |
| $\mathrm{Var}[G^{(u)}_{ik}] = p_k q_k$ without citing `Biallelic` | `failed`, residual $\mathrm{E}[(G^{(u)}_{ik})^2] - p_k$; unresolved $\mathrm{E}[(G^{(u)}_{ik})^2]$ |
| $\mathrm{Var}[x_{ik}] \approx 2p_kq_k$ (`eq:var-x`) | `not_checkable`: an approximation |

## 7. Input layer

**Now:** steps and premises are hand-encoded in `relative_covariance.py`, keyed by document ids.

**Expression trees.** `adapter.ExprReader` converts a `checks.core.expr` tree to SymPy over the
vocabulary, so the existing LaTeX front end (`checks.core.latex`) can feed the checker the
document's own LaTeX. With the fixture symbol table (`tests/checks/fixtures/psgw_symbols.yaml`),
the inline claims of Section 1.2.1 and lines 2 and 3 of `eq:genetic-value` parse from their
`.tex` text and verify, and agree with the hand-encoded steps. Line 1 is `not_checkable`: the
LaTeX subset has no function applications, so `f_g(\Ginfo_i)` does not parse (section 10).
Anything the reader does not support (conditional moments, sums excluding a term, index
expressions such as `m(i)`, `corr`) makes the step `not_checkable` with the reason.

**Extractor items.** `adapter.items_from_extractor` reads a provisional item shape. Only this
function knows the JSON keys; when the extractor settles, only it changes.

```json
{"id": "genotype-mean", "follows": "identity",
 "dependson": ["eq:genotype", "eq:allele-freq"], "over": "individuals",
 "tex": "\\E[G_{ik}] = 2 p_k"}
{"id": "eq:genetic-value", "follows": "identity",
 "lines": [{"tex": "g_i = ... &= \\sum_{k=1}^{M} \\beta_k (G_{ik} - 2p_k)",
            "via": ["eq:additive-pheno-g", "Additivity", "Linearity", "genotype-mean"]},
           {"tex": "&= \\sum_{k=1}^{M} \\beta_k x_{ik}", "via": ["eq:centered-genotype"]}]}
```

A display line after the first starts with its relation; `\via{...}`, `\label{...}` and `&`
are stripped. Items whose `follows` is not `identity` are skipped.

**Premises from the document (next step).** The registry is the part that still needs hand
work. Most of it can come from the `.tex` itself: definitions (`:=`) and structural equations
are oriented equations whose generic indices are the symbol table's index letters, and moment
facts (`eq:allele-freq`) are equations whose left side is a moment, so the extractor's LaTeX of
each item, parsed by the same front end, gives its rules. What the LaTeX does not say has to be
a hidden key: a **support** (`support = {0, 1}` on `Biallelic`; `{-1, 1}` on the definition of
$\delta_k$), an **independence** (the groups and the context, on the $\delta_k$ box and on the
GE-independence boxes), and the averaging context `over`.

## 8. Restated assumptions (later)

An item the rewrite marks as restating earlier ones can be checked like an identity: its
statement must verify under the premises of what it restates. `Effects-first-moment-zero` is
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
- Rewriting budgets: a premise cycle stops at 20,000 node visits or nesting 150 and is reported
  `not_checkable`; long Section 3 derivations may need the budgets raised.

## 10. Open items and requests

For the psgw session (markup and extractor):

1. **Function applications in the LaTeX subset**, so `f_g(\Ginfo_i)`, `f^{(k)}_g(\cdot,\cdot)` and
   `\fbeta(\Binfo_k)` parse (a `functions:` section of the symbol table, or templates with an
   argument slot). Without it, line 1 of `eq:genetic-value` and the 1.2.2 items cannot be read from
   the `.tex`.
2. **Per item**, the JSON needs: `id`, `follows`, `dependson`, `over` (default individuals),
   and either `tex` (an inline claim) or `lines` (`tex` and `via` per line).
3. **Hidden keys for premises** the LaTeX cannot express: `support`, `independent` (groups and
   context). Possibly an orientation hint for equations that are not definitions.
4. **Ids** for the items this prototype names provisionally (`PROVISIONAL_IDS`: `def:q`,
   `def:delta`, `Effects-sign`, `allele-var`, `centered-mean`, `centered-var`,
   `standardized-allele-var`, `effect-size-square`).

For the user:

5. Whether `\dependson` must list definitions. The prototype says no: definitions are always
   available and reported when used uncited (`def:q` in `allele-var`).
6. Whether "cited but not needed" should be a warning in the document's build (it would flag
   over-citation, and is the first signal of a restated assumption).
