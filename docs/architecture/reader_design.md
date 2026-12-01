# The psgw web reader: design

Status: design only, nothing here is implemented. Written 2026-12-01 against
popstatgenwriteups (psgw) `restructure` at 862c66f (the document as of 4bfcd8a plus the merged
glossary and the one line that inputs it), psgw `verification` at 8c13326, and popstatgensim
(psgs) `integration` at 1e355c4.

This document lives in psgs because the reader's data comes from the verification system that
`integration_design.md` defines, and this design extends two of that document's contracts (the
result record of section 4.6 and the report of section 8). The reader's code does not live here;
section 2 says where it goes.

Words used throughout:

- **the document**: `relative_covariance.tex`, the LaTeX source the user writes. It is the only
  source of the article and is never edited for the reader.
- **the reader**: the web view this design describes.
- **the translation**: the YAML files in psgw `verification/` that restate the document's
  assumptions and results as checks (integration design, section 5).
- **the plan**: the translation compiled against the document (`psgs.plan/1`). Its `items` are the
  assumptions, claims and definitions, each tied to a place in the document by an anchor.
- **a record**: one judged check (`psgs.check_result/1`), written by psgs or by pathMgr.
- **the bundle**: one JSON file that psgs writes for the reader (section 8). It is the only
  verification input the reader takes.
- **the glossary**: `glossary.yaml` beside the document (task-20261201-153152, merged into
  `restructure` at 862c66f; 158 entries).
- **an item**: one entry of the plan (an assumption, a claim or a definition).
- **a card**: a panel in the reader's right column showing one object of the document.

---

## 0. The design in one page

**What it is.** A static website, generated from the document, that shows the document as the
author wrote it and adds three things on demand: previews of whatever a sentence refers to
(equations, assumption boxes, figures, citations), glossary cards for symbols and terms, and,
for every assumption, result and definition, what the verification system knows about it.

**The rule that governs everything.** The reader augments and never rewrites. The article column
contains the author's words, equations, boxes, figures and numbering, and nothing else. Whatever
the reader adds appears beside the text, when asked for, and consists only of (a) parts of the
document itself, (b) the glossary, which the author curates, (c) facts from verification
records, and (d) a short fixed list of interface words kept in one file.

**Architecture in five lines.**

1. The code lives in psgw, in a new top-level `reader/` directory on a new branch `reader` off
   `restructure`. It is generic over writeups and imports neither psgs nor pathMgr.
2. A Python converter written for this purpose turns the `.tex` into a tree in which every node
   knows its character range in the source. Math is typeset at build time by KaTeX, TikZ figures
   are compiled to SVG by the same LaTeX that builds the PDF, and equation numbers are checked
   against LaTeX's own `.aux` file.
3. psgs writes one file for the reader, the bundle (`psgs.reader_bundle/1`): the plan's items,
   their records, a status summary per item, and drawn figures. It is a fourth output of
   `check report`, so it is committed with the report (D-0037) and carries its provenance.
4. The reader locates each item in the converted document by its anchor (box id, label or
   quoted sentence), puts a small marker in the margin there, and shows the item's card on click.
5. The output is a folder of static files that opens from disk or from any static host. No
   server, no framework, no bundler.

**What the user sees** (section 5 and 7). Three columns: a compact outline, the article, and a
right column of cards. Hovering a reference previews its target; clicking pins a card. Symbols
inside formulas and terms in prose open glossary cards. A marker beside each checked statement
shows its status at a glance and opens a card that says which simulations and which symbolic
checks were run, what was compared with what, the numbers, a small plot, and which assumptions
the statement rests on. A list of "assumptions in force here" follows the reading position.

**Statements that have not been run** are a normal state, not an error: a hollow marker and a
card that says what will be run. Results from toy runs are never shown as verification.

**Order of work** (section 10). The user will critique a working view, so the plan is a fast
first version and then iteration. Version 1 is seven tasks, three of which start at once, and
ends in a build that has all three kinds of augmentation in plain form. Version 2 is the user's
critique plus the features held back (assumptions in force, the summary panel, the glossary
view, search, staleness).

**Decisions I need from the user** are in section 11 (six, each with a default so work can
start).

---

## 1. Purpose, principles and limits

### 1.1 Purpose

The reader exists to make the document easier to read and understand. Three difficulties of
reading it as a PDF motivate the three kinds of augmentation:

| difficulty in the PDF | what the reader adds |
|---|---|
| A sentence cites Equation (2.14) or [Random-mating] and the reader must leave the page to see it. | Hover previews and pinned cards that show the cited object itself. |
| Around 170 terms and symbols, some reusing a letter with a different meaning. | Glossary cards on the symbols and terms where they occur. |
| "Assumptions hold for all subsequent text except when withdrawn" asks the reader to keep a running list; and nothing in the PDF says whether a result has been checked. | The list of assumptions in force at the reading position, and a verification card for every assumption, result and definition. |

### 1.2 Principles

1. **The document is the page.** Nothing is inserted between the author's lines. Markers sit in
   the margin; cards sit in the right column; previews float and disappear.
2. **No invented text.** Every sentence on screen is the author's (document, glossary), a
   record's or the plan's (verification), or one of the fixed interface phrases of
   `reader/static/strings.js`. That file is the complete list of words the reader itself says,
   so the user can review the reader's whole voice in one place. The two voices look different:
   the document's typeface is used only for the document and the glossary; everything from
   records and from the translation (scenario descriptions, notes, reasons) is set in the
   interface's typeface, so that agent-written text is never mistaken for the author's.
3. **Fidelity is checked by a machine**, not assumed from a successful build (section 4.9).
4. **Fail loudly on what is not understood.** A LaTeX construct the converter does not know stops
   the build with a line number. Nothing is silently dropped.
5. **Missing verification is a first-class state** with its own marker and card.
6. **Quiet by default.** Color and decoration are spent only on the small status markers.
   Glossary underlines are faint. Every layer of augmentation can be switched off.
7. **Meaning stays with the tool that owns it.** psgs decides what a set of records says about
   an item (confirmed, inconclusive, discrepancy); the reader only draws it.

### 1.3 What the reader is not

- Not a replacement for the PDF or for the verification report. The report stays the complete
  account of a run; each card links to the item's entry there.
- Not an editor. Nothing is written back to the `.tex` or to the translation.
- Not a summary. It contains no overviews, excerpts chosen by the tool, or explanations.

### 1.4 What is kept and changed from `~/scratch/SPEC.md`

Kept as requirements: the `.tex` as sole source; no rewriting; outline, article and right
reference column; hover previews and a feed of pinned cards (reopening promotes and flashes, no
duplicates, title navigates to the source, no source footers, no category labels); direct
interaction with symbols inside math; contextual meaning of reused letters; full assumption
boxes; every item of its "Mathematical rendering quality" and "Review checklist" sections;
static hosting.

Changed: the glossary source is `glossary.yaml` with a documented schema, not a `glossary.tex`;
cards for equations and boxes gain a verification section; the printed equation number still
does not preview its own equation, and a status marker now sits beside it.

New: everything in sections 7 to 9.

Deferred: viewing other writeups (the code is generic from the start; only
`relative_covariance` is built and reviewed now).

---

## 2. Where things live

### 2.1 Repositories and branches

| what | repository | branch | why |
|---|---|---|---|
| reader code (`reader/`) | psgw | new `reader`, off `restructure` | Everything the reader reads is in psgw, it is generic over writeups, and psgw must stand alone. SPEC.md already asked for a separate branch off `restructure`. |
| the bundle exporter | psgs | `integration` (worktree branches) | It turns the plan and records into the reader's input, using the report's existing model. |
| symbolic detail in records | pathMgr | `integration` | Two optional fields (section 8.4). |
| this design | psgs | `docs/architecture/` | See the first paragraph. |

Until the user merges branches in psgw, the reader's three inputs sit on three branches: the
document on `restructure`, the glossary on its task branch, the translation and report on
`verification`. The build therefore takes each input as a path (section 3.1) and never assumes
they share a checkout. Nothing in this design merges, rebases or pushes a psgw branch.

Agents may commit on the `reader` branch only if the user extends D-0036 (which allows agent
commits on `verification`) to it; that is decision U1 in section 11.

### 2.2 Layout of `reader/`

```
reader/
  README.md                  how to build, check and open the reader
  Makefile                   doctor, build, check, shots, serve, clean
  package.json               katex (used by the build), playwright (screenshots, dev only)
  package-lock.json
  psgw_reader/
    __main__.py              python -m psgw_reader {doctor,build,check}
    tex/                     the converter: lexer, structure, numbering, ir
    mathrender.py            macros, tags, symbol wrapping, drives js/render_math.mjs
    figures.py               TikZ to SVG
    bib.py                   the reference list from the .bbl
    glossary.py              load and validate glossary.yaml; symbol and term matching
    verification.py          load the bundle; locate anchors; in-force computation
    emit.py                  the tree to HTML; data files
    templates/               the page skeleton
  js/render_math.mjs         KaTeX at build time (node)
  static/
    reader.css
    reader.js, outline.js, cards.js, popover.js, glossary.js, verify.js, state.js
    strings.js               every interface phrase
  shots/shots.mjs            screenshots and PDF crops for review
  tests/                     synthetic fixtures and tests
```

Python: the standard library, PyYAML and Jinja2 (both already in the shared environment). Node:
`katex` pinned to an exact version. No other runtime dependency.

Test fixtures are synthetic. No test stores a copy of the user's `.tex`; tests that need the
real document read it by path and are skipped when it is absent.

### 2.3 Output

`python -m psgw_reader build` writes a self-contained folder, by default outside the repository
(`/n/scratch/users/<u>/<user>/psgw_reader/<writeup id>/`, like the verification outputs):

```
<out>/
  index.html                 the article, with math already typeset
  assets/                    reader.css, the scripts, KaTeX's stylesheet and fonts
  figures/<label>.svg
  data/glossary.js           glossary cards
  data/verification.js       the per-item index (status, anchor, title)
  data/items/<slug>.js       one file per item: its records, loaded on first open
  build.json                 the build report: input digests, counts, every warning
```

Data files are JavaScript that registers its content (`reader.register("items/R53", {...})`),
loaded by adding a script element. That works from `file://` as well as from a web server, which
`fetch` does not, so the folder opens by double-click and also deploys unchanged to GitHub
Pages.

For the same reason the interface's scripts are classic scripts sharing one namespace object,
included in order by `index.html`. They are not ES modules: browsers refuse `import` between
files opened from `file://`.

---

## 3. The build pipeline

### 3.1 Inputs

| input | default location | required |
|---|---|---|
| the document | `writeups/<...>/<name>.tex` | yes |
| shared LaTeX configuration | `tex/config.sty`, `tex/macros.sty` (found through the document's `\input@path`) | yes |
| bibliography | `bib/references.bib` | if the document cites |
| TikZ figures | `figures/...` beside the document | if the document inputs them |
| the glossary | `glossary.yaml` beside the document; `--glossary PATH` | no |
| the bundle | `verification/report/reader.json` beside the document; `--bundle PATH` | no |

Without a glossary the reader has no glossary cards; without a bundle it has no verification
layer. Both absences are stated in `build.json` and the corresponding controls are not drawn.
This is also how another writeup with no translation is built.

### 3.2 Stages

```
 .tex ──┬─► [1 latex]   pdflatex + bibtex in a scratch directory ─► .aux  .bbl  (and the PDF)
        ├─► [2 convert] .tex ─► tree with source ranges, numbered, references resolved
        │                         └─ numbers checked against the .aux (4.9)
        ├─► [3 figures] each tikzpicture ─► standalone PDF ─► SVG   (cached by content)
 glossary ─► [4 glossary] validate; match symbols in math and terms in prose
 bundle ───► [5 verification] locate each item's anchor in the tree
        └─► [6 math]    every formula ─► KaTeX HTML (node), with tags and symbol wrappers
            [7 emit]    index.html, data files, assets, build.json
```

Stage 1 runs LaTeX with its output directory in scratch, so the tracked PDF and the working tree
are untouched (the glossary task does the same). On compute nodes `latexmk` needs the module
`perl` first on `PATH`; the stage calls `pdflatex` and `bibtex` directly, as the repository's
Makefile does, and so avoids the problem.

Stages 1 and 3 are cached under `<out>/.cache/` by the digest of their inputs. A build after a
prose edit converts, typesets math and emits, which is a matter of seconds.

### 3.3 Tools the build needs

Checked on the cluster on 2026-12-01: `pdflatex`, `bibtex` and `standalone.cls` (TinyTeX),
`pdftocairo` and `gs` (system), `node` 24 with `npm`, and a Chromium for Playwright in
`~/.cache/ms-playwright`. Absent: pandoc, LaTeXML, dvisvgm, inkscape. `python -m psgw_reader
doctor` prints this table for the machine it runs on and says which stages can run.

If node or the `katex` package is missing, `--math client` emits the formulas as TeX and loads a
pinned KaTeX from a CDN to typeset them in the browser. It is a fallback so that the build never
depends on node being installable; the default is build-time typesetting because it makes any
KaTeX error a build error and gives a page that does not move after it loads.

### 3.4 Commands

```
make -C reader doctor     which tools are present
make -C reader build      the site, into $(OUT)
make -C reader check      strict conversion and every fidelity check; no site written
make -C reader shots      screenshots and the PDF-against-web contact sheets (4.9)
make -C reader serve      python -m http.server on $(OUT), for viewing through VS Code's port forwarding
```

---

## 4. Converting the document

### 4.1 Why a converter written for this

Three reasons, in order of weight.

1. **Source positions.** Every item of the plan is tied to the document by an anchor that
   resolves to a character offset (a box, a label, or a quoted fragment of a sentence). Placing a
   marker beside a quoted sentence requires knowing which rendered text came from which
   characters. General converters (pandoc, LaTeXML) do not keep that mapping, and neither is
   installed on the cluster.
2. **The document uses a small, policed subset of LaTeX.** Its own style guide fixes the
   environments and macros in use. The complete inventory at 4bfcd8a is in 4.2: 18 environments
   and about 60 text-mode commands.
3. **Custom environments carry the meaning.** `assumption`, `approximation`, `floatcard`,
   `\assumptionid`, `\related`, `\justification`, `\add` and `\remove` would each need custom
   handling in any general tool.

The converter is strict: a command or environment outside its table is an error naming the line.
When the author starts using a new construct, the build says so and an agent extends the table.

psgs has a reader of the same `.tex` (`checks/core/texdoc.py`) that finds boxes, labels, headings
and quotes. The reader does not import it (psgw stands alone) and does not need to match its
offsets: items are located by anchor, not by offset (section 7.1). The two are compared by a test
when a bundle is present (4.9, check F6).

### 4.2 What the converter must handle

From the document at 4bfcd8a:

| group | constructs |
|---|---|
| structure | `\section` to `\subsubsection`, `\paragraph`, `\label`, `\setcounter{section}{-1}`, `\numberwithin{equation}{section}`, `\appendixsections`, `\maketitle`, `\title`, `\date`, `\clearpage` |
| text | paragraphs by blank line, `\textbf`, `\emph`, `\texttt`, `~`, `--`, quotes, `\%`, `\ `, `itemize` and `enumerate` with `[nosep]` |
| references | `\ref`, `\eqref`, `\citep`, `\citet`, `\assumptionid`, `\approximationid`, also inside math (`\text{... \eqref{...}}` under an `\underbrace`) |
| display math | `equation`, `align`, `subequations`, `$$ ... $$`, with `aligned`, `cases`, `\\[4pt]` inside |
| boxes | `assumption` and `approximation` with id and name, `\related`, `\justification`, `\bundles` |
| floats | `figure`, `table`, `sidewaysfigure`, `[H]`, `floatcard`, `\caption`, `\input{*.tikz}`, inline `tikzpicture`, `\resizebox` |
| tables | `tabular` and `longtable` with `l c r p{} >{} |` columns, `\hline`, `\endhead`, `\arraystretch`, `\tabcolsep`, `\footnotesize`, and macros defined in place (`\twoline`) |
| notes | `\todo`, `\question`, `\toself`, `\unsure`, `\comment` (rendered in the PDF); `\toagent` and `%` comments (not rendered) |
| tracked changes | `\add`, `\remove`, `added`, `removed`, and `\adds` (the green "term that assortative mating adds") |
| macros | everything in `macros.sty`; `\newcommand` and `\renewcommand` in the document body |

### 4.3 The tree

The converter's output is a tree of nodes; `document.json` is its serialized form, written to
the build directory for tests and for any later tool.

Every node has `type`, `src: [start, end]` (character offsets in the `.tex`), and children or
content. Node types: `section` (level, number, title, label), `paragraph`, `text`, `emph`,
`strong`, `code`, `math` (inline), `display` (environment, TeX, and for each numbered line its
number and labels), `box` (kind, id, name, body, related, justification), `list`, `item`,
`float` (kind, number, label, caption, body), `figure_body` (TikZ source or its SVG), `table`
(columns, rows, cells), `ref` (target, text), `cite` (keys), `note` (kind), `revision`
(add or remove), `bibliography`.

In LaTeX a display equation is inside its paragraph, and the sentence often continues after it
("where $g$ is ..."). HTML paragraphs cannot contain blocks, so a paragraph is emitted as
alternating text blocks and displays, with the continuation marked so that it is spaced as a
continuation and not as a new paragraph.

### 4.4 Numbering

The converter numbers sections, equations, figures and tables by the document's own rules
(section 0 first, equations within sections, letters inside `subequations` with the block's own
label on the parent number, appendices lettered with `A1`-style equation numbers). It then reads
the `.aux` from stage 1 and compares every label. Any difference is a build error: the PDF and
the reader may never disagree about a number.

Cross-references are resolved to their target node, so the emitted link carries the target's id
and type and needs no lookup at run time.

### 4.5 Math

- **Engine: KaTeX**, pinned, run at build time under node. It is what the verification report
  already uses, it is fast enough to typeset the document's roughly two thousand formulas in a
  build step, and its output is ordinary HTML in which a symbol can carry an attribute. The tree
  keeps the original TeX of every formula, so changing engine later touches one module.
- **Macros** come from `macros.sty` and `config.sty` by reading their `\newcommand` and
  `\DeclareMathOperator` lines, plus the document's in-body definitions, plus a short fixed table
  for what KaTeX lacks (the colors of `\add`, `\remove`, `\adds`).
- **Numbers** are written by the converter as explicit tags, so KaTeX's own counters are never
  used. An `equation` whose body is `aligned` gets one tag, centered on the block as in the PDF.
- **Alignment** is preserved because each display is typeset as one formula with its `aligned`
  or `align` structure intact; lines are never split into separate formulas.
- **Fitting.** A display wider than the article column first extends into the gutter, then is
  scaled down to no less than 80 percent, and only then scrolls sideways inside its own block.
  In a card the same steps apply with a floor of 70 percent.
- **Symbols** are wrapped before typesetting so that each carries its glossary entry (6.2).
- **A known risk to settle first:** the document has two `align` blocks with a number on each
  row (source lines 302 and 814). Task T1 confirms that the pinned KaTeX places a given tag on
  each row. If it does not, those blocks are emitted as an `aligned` formula with the row numbers
  set beside it by the page; the tree does not change.

### 4.6 Figures and tables

Each `tikzpicture` (inline or from `\input{figures/...}`) is compiled alone: a `standalone`
document with the writeup's own `config.sty` and `macros.sty`, `pdflatex`, then `pdftocairo
-svg`. The labels inside a figure are therefore typeset by LaTeX exactly as in the PDF.
`sidewaysfigure` is shown upright (the rotation exists to fit a page) at the full width of the
article plus gutter. A figure opens enlarged on click. In the dark theme figures keep a light
panel, which is the simplest way to keep generated colors correct.

`tabular` and `longtable` become HTML tables with typeset cells. `p{}` widths become relative
column widths, `|` and `\hline` become rules, and `\footnotesize` a size class.

The `floatcard` panel becomes a bordered figure with its caption inside, as in the PDF.

### 4.7 Citations

The reference list is read from the `.bbl` that stage 1 produces, so it has the same entries, in
the same order and with the same numbers as the PDF. `\citep` and `\citet` link to it and
preview the entry on hover.

### 4.8 Notes and tracked changes

The reader shows what the PDF shows. `\todo`, `\question` and `\toself` appear in their PDF
colors; `\add` in green; `\remove` struck in red; `added` and `removed` blocks with a colored
rule. `\toagent` and comments do not appear. Two switches in the view menu hide the author's
notes and collapse tracked changes to the accepted reading (additions as plain text, removals
gone). The defaults are decision U3.

Note that the verification translation reads the document with removals blanked and additions
unwrapped. An item is therefore never anchored inside a removal.

### 4.9 Fidelity checks

`make check` runs all of these, and `build` runs F1 to F5 and refuses to write a site if one
fails.

| id | check | failure means |
|---|---|---|
| F1 | Coverage: every character of the source belongs to exactly one node, or to a comment, a `\toagent` note, or the preamble. | Text was dropped or duplicated. |
| F2 | Strictness: no unknown command or environment. | The converter must be extended. |
| F3 | Every label's number equals the `.aux`. | Numbering rules diverged from LaTeX. |
| F4 | Every `\ref`, `\eqref`, `\cite`, `\assumptionid` resolves. | A dangling reference (also a LaTeX warning). |
| F5 | Every formula typesets in KaTeX with errors thrown, not rendered in red. | A macro or construct KaTeX lacks. |
| F6 | With a bundle whose document digest equals this document's: every item is located by its own anchor; the section it is found in has the number the bundle gives in `section`; and the located positions never decrease along the bundle's `order` (items that share a place are equal). The bundle carries no source offsets, so agreement is checked through section and order. | The two readers of the `.tex` disagree. |
| F7 | Wrapping symbols does not change layout: each formula's typeset width with and without wrappers agrees within half a pixel (headless browser). | A wrapper changed spacing. |
| F8 | Contact sheets: for every labeled display, the crop from the PDF beside the crop from the reader, in one image per section, reviewed by an Opus worker and then by the user. | A formula that typesets but looks wrong. |

F8 is the answer to SPEC.md's warning that a successful build proves nothing about how formulas
look. `pdftocairo -png` rasterizes the PDF pages; the `.aux` gives each label's page; Playwright
screenshots the same display in the reader.

---

## 5. The reading interface

### 5.1 Layout

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ Relative Covariance                                   search   glossary   verification  ⋯ │
├──────────────┬──────────────────────────────────────────────┬──┬─────────────────────────┤
│ 0 About      │                                              │  │ ┌─────────────────────┐ │
│ 1 Base model │   1.2.1 Centering and standardization        │  │ │ Equation (1.9)    × │ │
│  1.1 Causal  │                                              │  │ │   p_k := E[G_ik]    │ │
│ ▸1.2 Variab. │   We define the allele frequency of a        │  │ │ ● confirmed         │ │
│  1.3 Pedigr. │   variant p_k ∈ (0,1) to be ...              │  │ │   simulation · 2    │ │
│  ...         │                                              │  │ └─────────────────────┘ │
│ 2 Random mat.│        p_k := E[G_ik^(u)]             (1.9)  │● │ ┌─────────────────────┐ │
│ 3 Assortat.  │                                              │  │ │ allele frequency  × │ │
│ A Graphs     │   It follows that the expected genotype ...  │○ │ │   ...               │ │
│              │                                              │  │ └─────────────────────┘ │
│ In force: 14 │                                              │  │                         │
└──────────────┴──────────────────────────────────────────────┴──┴─────────────────────────┘
   outline            article (about 70 characters wide)     gutter      cards
```

- **Top bar**: one thin line. The document's title as the author wrote it, then four controls:
  search, glossary, verification summary, and a view menu. No tagline, subtitle or logo.
- **Outline** (left, fixed while scrolling): the section tree from the document. The current
  section is highlighted and kept in view; deeper levels of the current top-level section are
  open and the others closed. Clicking scrolls so that the heading clears the top bar. At its
  foot, the count of assumptions in force at the reading position (7.5).
- **Article**: the document, one page, at a comfortable measure. Because the document uses no
  paragraph indent and a 0.75 em paragraph skip, the reader does the same.
- **Gutter**: a narrow strip to the right of the article for status markers (7.2), and the room
  into which wide displays extend.
- **Cards** (right): pinned cards, newest on top, close to the right edge of the window.
- **Narrow windows**: below about 1200 px the card column becomes a drawer that slides over the
  page from the right; below about 800 px the outline becomes a button. On a touch screen there
  is no hover, and a tap pins the card.

### 5.2 Typography

The body face must sit well beside KaTeX's math, which is Computer Modern in character. There
are two candidates, shown to the user side by side in version 2 (task I5): (a)
Latin Modern or KaTeX's own text face, for a page that reads as the PDF does, and (b) a
contemporary serif with a matching x-height (for example STIX Two Text or Source Serif), with
math scaled to match. Version 1 uses (a). Sizes, spacing and compactness are tuned on real pages
of this document, not on a sample, and reviewed in the contact sheets.

Light and dark themes follow the system setting and can be switched. All colors are tokens on
the root element.

### 5.3 What can be pointed at

| in the article | hover shows | click pins a card with |
|---|---|---|
| an equation reference, `(2.14)` | the display | the display, and its verification (7.3) |
| a section or appendix reference | the heading and its place in the outline | nothing; click navigates |
| a figure or table reference | the figure or table with its caption | the same |
| an assumption or approximation id, `[Random-mating]` | the complete box | the box, its scope and its verification (7.4) |
| a citation, `[3]` | the reference entry | the same |
| a symbol inside any formula | name and short definition | the glossary entry (6.4) |
| a marked term in prose | short definition | the glossary entry |
| a status marker in the gutter | one line of status | the item's card, verification open |

The number printed beside a display is that display's anchor: it does not preview itself, and
clicking it copies a link to the display.

### 5.4 Previews and cards

- A preview appears after a short delay, near the pointer, and leaves when the pointer does. It
  shows the object itself, typeset as in the article, and nothing around it.
- Clicking pins a card at the top of the right column. If the object already has a card, that
  card moves to the top and flashes once; there are never two cards for one object.
- Everything inside a preview or a card is itself live: symbols, references and ids can be
  followed from card to card.
- A card's title is the object's own name ("Equation (2.14)", "[Random-mating] Random mating",
  "Figure 4", "coefficient of kinship"). Clicking the title scrolls the article to the object.
  There is no footer, no "source" button and no category label.
- Each card has a close control; the column has "clear all".
- After any jump, a small "back to where you were" control appears, and the browser's Back
  button does the same.
- Cards are compact: the object, then, for a checked item, one line of status that opens into
  detail. Long aligned equations are fitted as in 4.5.

Card bodies for equations, boxes, figures and tables are copies of the article's own typeset
elements, so a card can never differ from the article.

### 5.5 View menu and keys

Switches: glossary underlines (first per section, all, none), status markers (on, off), author's
notes, tracked changes, theme. The choices are remembered in the browser.

Keys: `/` search, `g` glossary, `v` verification summary, `Esc` closes a preview or the top card,
`[` and `]` previous and next section.

Search covers headings, labels, assumption ids, glossary terms and symbol names. Full-text
search is the browser's own, which works because the document is one page.

Every labeled object has a stable address (`#eq:leg-rule`, `#assumption.Random-mating`, the
document's own anchor names), and an address can also ask for the card to open.

### 5.6 The page contract

The converter (Python) and the interface (CSS and scripts) are written by different tasks at the
same time. This is the markup they agree on. The interface is developed against a hand-made
fixture page that obeys it, and the converter's output is tested against it.

| object | markup |
|---|---|
| section | `<section id="sec:am" data-type="section" data-number="3">` with an `h2` to `h5` whose first child is `<span class="secnum">3</span>`; an unlabeled section gets `id="sec-<number>"` |
| paragraph | `<p>`; the text after a display inside the same paragraph is `<p class="cont">` |
| inline math | `<span class="math" data-tex="...">` containing KaTeX's HTML |
| display | `<div class="display" id="eq:leg-rule" data-type="equation" data-number="3.4">`; each numbered line inside a multi-line display is `<span id="..." data-type="equation" data-number="...">` around its tag |
| symbol in math | KaTeX's span with `data-gloss="<entry id>"` (from `\htmlData`) |
| term in prose | `<span class="term" data-gloss="<entry id>">`, with `class="term home"` at the introducing occurrence |
| box | `<aside class="box assumption" id="assumption.Random-mating" data-type="box" data-box="Random-mating">` (or `approximation`), with `.box-head`, `.box-body`, `.box-related`, `.box-justification` |
| figure, table | `<figure id="fig:am-pair" data-type="figure" data-number="4">` with the SVG or `<table>` and a `<figcaption>` |
| reference | `<a class="ref" href="#eq:leg-rule" data-ref="eq:leg-rule" data-ref-type="equation">(3.4)</a>`; box citations use `data-ref-type="box"`, citations `data-ref-type="cite"` |
| note, revision | `<span class="note todo">` (`question`, `toself`); `<ins class="rev">`, `<del class="rev">`, and `div` forms for the block environments |
| verification anchor | for a quoted sentence, empty `<span class="vq" data-item="<item id>" data-edge="start">` and `"end"` at its two ends; boxes and displays need none (the item names their id) |
| reference list | `<ol class="bibliography">` with `<li id="cite:<key>">` |

Ids are the document's own names (`eq:...`, `fig:...`, `assumption.<Id>`), so an address copied
from the reader names the same thing as a `\ref` in the source. Scripts never parse TeX and never
compute a number; everything they need is in these attributes and in the data files.

---

## 6. The glossary

### 6.1 Data

`glossary.yaml` as task-20261201-153152 defines it (schema version 1, 158 entries in 8 kinds):
entries with `id`, `term`, `symbol`, `forms`, `kind`, `definition`, `draft`, `introduced_as`,
`domain`, `label`, `related`, `aliases`, `symbols_yaml`, `review`. The reader reads the YAML
directly (`scripts/make_glossary.py --json` gives the same data as JSON, which the reader does
not need). `review` notes are for the author and are not shown. Text fields use the small LaTeX
subset the schema already fixes, which the reader's math stage handles with no addition.

Entries marked `draft: true` (definitions composed by an agent, awaiting the author's review)
show a small "draft" mark in their card, as the appendix shows a dagger.

### 6.2 Matching symbols in formulas

At build time, for every formula in the document:

1. Parse the TeX into atoms: a base (a letter, a command such as `\Theta`, or an accented group
   such as `\widehat{f}`) with its subscripts and superscripts, and a parenthesized argument list
   where the document uses function notation (`m(i)`).
2. Compare each atom with the templates of the glossary: every entry's `symbol` and `forms`, in
   which index letters are placeholders. A placeholder matches any letter of its type and the
   literal individuals (`m`, `p`, `o`), so `x^{(u)}_{ik}` matches `x^{(m)}_{pl}`. Script order
   does not matter. Templates are matched whole, which is what keeps `f_g` (a function) apart
   from `f_i` (an inbreeding coefficient) and bold `\mathbf{e}` apart from `e_i`.
3. The most specific matching template wins. If two entries match equally and no entry limits
   itself to a part of the document (6.5, request G3), the atom is left alone and reported.
   The reader never guesses.
4. Wrap the matched atom, scripts included, in a KaTeX `\htmlData` group carrying the entry id.
   Only ordinary symbols are wrapped, never operators or relations, so spacing cannot change;
   check F7 measures that it did not.

`build.json` lists every atom that matched nothing and every ambiguity, as a work list for
whoever curates the glossary. Unmatched symbols are simply not interactive.

Symbols inside TikZ figures are paths in an SVG and are not interactive.

### 6.3 Terms in prose

Where the document introduces a term in bold or italics, that occurrence is the entry's home: it
keeps the author's styling and opens the card. Later occurrences are matched by `term` and
`aliases`, ignoring case, allowing a plural ending and treating hyphens and spaces alike.

By default only the first occurrence in each lowest-level section gets the faint dotted
underline and responds to the pointer; a term repeated five times in a paragraph is marked once.
The view menu offers "all" and "none". Math is never underlined.

### 6.4 The glossary card and the glossary view

A card shows, in this order and only when present: the symbol and the term as one title; the
definition; the domain; other forms; related entries (live); and, when the entry lists
`symbols_yaml` and a bundle is loaded, one line "in the simulations: `<binding>`" taken from the
translation's symbol table, which tells the author how the quantity is measured.

A named variable and its vocabulary definition are one entry in the YAML and therefore one card.

The title navigates to the introducing occurrence: the bold or italic span for a term, the
labeled display or section for a symbol.

The glossary view (top bar, or `g`) is the whole glossary in a panel over the page, grouped by
`kind` in the file's order, with a filter box. In the article, Appendix "Terminology and
notation" now reads `\input{glossary.tex}`, a file generated from the YAML. The converter treats
that one input specially: it renders the appendix tables from `glossary.yaml` itself, so the
appendix and the cards cannot differ and the converter need not parse generated LaTeX.

### 6.5 Requests for the glossary file

The reader works with schema version 1 as it stands. Three additions would remove guesswork; the
first is the only one worth doing now.

- **G1 (please add).** A top-level table of index letters, so the matcher does not hard-code
  them: `placeholders: {i: individual, j: individual, k: variant, l: variant, u: origin, v:
  origin, t: generation}` and `literals: {individual: [m, p, o], origin: [m, p]}`. The `index`
  kind already describes these in prose; this is the same fact as data, and mirrors `literals`
  in the translation's `symbols.yaml`.
- **G2 (optional, per entry).** `text_forms: [...]` for surface forms the plural rule misses,
  and `link_text: false` for an entry whose term is too common a word to mark in prose.
- **G3 (optional, per entry, only if the ambiguity report asks for it).** `where: {from:
  <label>, to: <label>}` for a symbol whose meaning holds in part of the document only.

---

## 7. Verification in the reader

### 7.1 Placing items

The bundle lists the plan's items in document order, each with an anchor:

| anchor | resolves to | items (in the plan of the stored toy run) |
|---|---|---|
| `box: <id>` | the assumption or approximation box | 40 |
| `label: <name>` | a display, a line of a display, a figure or a table | about 155 |
| `quote: <fragment>` | a stretch of prose, found by searching the source with whitespace normalized (with `near: <label>` when the fragment occurs more than once) | about 60 |

The reader locates anchors itself and does not use the plan's stored offsets, so a bundle
compiled against a slightly older document still places every item whose anchor survives. Items
that cannot be placed are listed in `build.json` and in the verification summary under "not
placed", never shown at a guessed position.

Several items can share a place (a table with a claim per cell, a display with claims on several
of its equalities; up to twelve at one position today). They share one marker and one card with
a row per item.

Implicit assumptions (`I1`, `I3`, ...: things the text relies on without a box, identified by
the translation) are anchored at a quoted sentence like prose claims.

### 7.2 Markers

A marker is a small glyph in the gutter, level with its item: beside the equation number for a
display, in the header line of a box, level with the first line of a quoted sentence. Shape
carries the state, so color is never the only signal.

| state (from the bundle) | shown as | said on hover |
|---|---|---|
| `confirmed` | filled circle | "Confirmed: simulation in 2 scenarios, symbolic" |
| `partly` | half-filled circle | "Confirmed in 1 of 3 checks; 2 inconclusive" |
| `inconclusive` | circle with a dot | "Inconclusive: more replicates needed" |
| `not_run` | hollow circle | "Not yet run" |
| `discrepancy` | filled triangle | "Discrepancy: fails although its assumptions hold" |
| `error` | cross | "A check failed to run" |
| `not_checkable` | short dash | "Cannot be checked yet" and the plan's reason |
| `definition` | small hollow diamond | "Definition" |
| `skipped` | no marker | (the item is covered by its parts) |
| assumptions | squares in place of circles, with the same fills | "Holds in 6 scenarios; violated as intended in 2" |
| any state, records from an older version of the item | the glyph, dimmed, with a small clock | "... (run before this statement last changed)" |

Hovering a marker of a quoted sentence tints that sentence, which is how the reader shows the
extent of a prose claim without styling the text at rest.

The shapes, fills and the toy style have a key: one small panel in the view menu, which the
top bar's "toy run" notice also opens.

With markers switched on, the outline shows a thin bar beside each section, divided by the
states of the items in it: a map of what is verified and what is not.

### 7.3 The card of a claim

From top to bottom:

1. **Title and status.** "Equation (3.4)", or "Statement in 1.2.1" for a prose claim; the marker
   and its hover line.
2. **The statement as written**: the display, or the quoted sentence.
3. **One block per check**, grouped by method. Each block is closed to one line and opens.

   *Simulation (psgs).* The scenario's name and its sizes (individuals, variants, generations,
   replicates); the scenario's description is agent-written and sits behind a closed "About
   this scenario (from the translation)". What was compared, in one sentence built from the
   record's fields and worded by the kind of check: for a regression across variants, "slope
   1.001 against 1 across 200 variants, tolerance 0.02" (from the row's `coefficient`); where
   the item has `measured_as`, a line "Measured: <left> against <right>" first, since the
   quantity checked is often not the two written sides (a statement `V_A ≈ E[V_A]` is checked
   as a coefficient of variation against zero); "left" and "right" only when the check is the
   two sides as written. The word is "tolerance", not "band". The record's figure, drawn by psgs and embedded as SVG (8.2): an interval
   against its band; a scatter of measured against predicted per variant with the fitted slope; a
   row per relation; a series over generations; a sweep. Below it, the table of rows, collapsed.

   *Symbolic (pathMgr).* The path model's description; the two sides reduced to the model's base
   symbols, typeset, and that they are identical; the record's own caution that this is algebra,
   not evidence from data. When pathMgr supplies it (8.4), the model's path diagram.

   *Exact, on a pedigree.* The figure pedigree's description and the two values.

   *By construction.* "True by construction in the simulator", and the translation's note.

4. **Rests on.** The assumptions the claim names (`rests_on`), each a live chip with its status
   in the scenario being shown. Below it, closed, "N assumptions in force at this point", with
   partial revocations spelled out ("Env-indep, except for mates").
5. **Diagnosis**, one fixed sentence chosen by the record's `diagnosis`: confirmed; held although
   an assumption it rests on did not; failed where an assumption failed; or failed although every
   assumption held.
6. **Details**, closed: tolerance rule, confidence, quantile and degrees of freedom, replicates
   and replicates needed, flags (`vacuous`, `attenuation_risk`, `single_replicate`,
   `equilibrium_trend`), messages, tool versions, plan digest, and a link to the item in the full
   verification report.
7. **Translation notes**, closed and labeled as written by an agent, not by the author: the
   entry's `note` and any `provisional` reading awaiting the user's ruling (decision U4).

**Not yet run.** The card has blocks 1, 2, 4 and 7 and, in place of 3, what the plan says will
run: "Simulation: random mating (`rm`), assortative mating (`am_from_rm`). Symbolic: mates at
t = 0." Everything in it comes from the plan, which exists as soon as the translation compiles.

**Cannot be checked yet.** The plan's `reason` for the `todo`, verbatim.

### 7.4 The card of an assumption or approximation

1. **The complete box**, as written, with its "Related" and "Justification".
2. **Scope.** In force from its box to the end of the document, or until the place where it is
   revoked or replaced (a live link to that sentence), with partial revocations ("for mates,
   from ...") and whether the reading is provisional. While the card is open, a thin rail in the
   article's left margin spans the stretch where the assumption is in force, dashed where it is
   partly revoked.
3. **Status by scenario**, a small table, simulations first; path models and pedigrees, where
   an assumption is simply taken as given, are folded into one closed line ("assumed in 12 path
   models and pedigrees"). For each simulation scenario, what the simulation's
   design guarantees (the structural verdict, with its reasons: "mates are chosen on a trait")
   and what was measured (the derived checks, each opening to numbers and figure as in 7.3).
   Violations the translation declares as intended (`expect`) are marked as such. A sensitivity
   sweep shows its figure and where the assumption stops holding.
4. **Needed by**: the claims whose `rests_on` names this assumption, as a count that opens into
   a live list. For an approximation, what justifies it and what it justifies.
5. **Details** and **translation notes** as for a claim.

The structural verdicts come from the plan, so this card is informative before anything has
run.

### 7.5 Assumptions in force here

The document's reading rule is that every assumption holds from where it is stated until it is
withdrawn or replaced. The plan records each assumption's start, end and partial ends as anchors.
The reader turns them into positions and keeps a list of the assumptions in force at the reading
position (the block at the top third of the window):

- the count sits at the foot of the outline and opens the list;
- each entry is a live assumption id with any partial revocation that applies at that point;
- entries appear and leave as the reader scrolls past a box or a revocation;
- implicit assumptions are a separate, closed group, labeled as identified by the translation.

For every claim, the list computed by position must equal the plan's own `in_force` for that
claim (allowing for the claims that carry `scope_as_of`). The build checks this and reports any
difference (task I1).

### 7.6 The verification summary

The top bar's "verification" opens a panel: which run this is (profile, date, document commit,
tool versions), counts by state, the items that need attention first (discrepancies, unexpected
violations, conflicts between design and measurement, errors), then items not yet run, not
checkable and not placed. Every row scrolls to its item. A link opens the full report.

### 7.7 Toy runs, pilots and staleness

- **Toy profile.** The translation's README says a toy run is a plumbing test whose verdicts say
  nothing about the document. A bundle built from a toy run says so (`run.evidential: false`),
  and the reader then draws every simulation-based state as an outline with the word "toy", puts
  a standing line in the top bar ("toy run: not evidence"), and counts nothing as confirmed.
  Symbolic, exact and by-construction results do not depend on the profile and are shown
  normally. The reader built for the user to read should use a full-profile bundle or, until one
  exists, a bundle with no simulation records at all (decision U5).
- **Pilot and partial runs.** A bundle may hold records for some checks and not others. The
  bundle lists the checks a complete run would contain (8.2, `expected`), so the reader can say
  "1 of 3 checks run".
- **Staleness.** Each item carries a digest of its compiled content, and each record the digest
  of the item it judged (8.3). A record whose digest differs from the current item's is shown
  dimmed and does not count toward the state.
- **A newer document than the bundle.** If the bundle's document digest differs from the
  document being built, the top bar says which commit the verification data describes; items are
  still placed by anchor.

---

## 8. The data contract: the reader bundle

### 8.1 Producer and location

`python -m popstatgensim check report PLAN [RESULTS ...] -o DIR` gains a fourth output,
`reader.json`, beside `index.html`, `report.md` and `results.json`. It is built from the same
`Model` as the report, is a pure function of the plan and the records, and is committed with a
full-profile report under `verification/report/` (D-0037). With no result files it describes a
plan that has not been run.

The reader takes this one file. It never reads `plan.json`, `results.jsonl`, the translation
YAML or `sync.lock`.

### 8.2 Shape (`psgs.reader_bundle/1`)

```
{
 "schema": "psgs.reader_bundle/1",
 "document":   {"tex", "digest", "commit", "coverage", "sync"},
 "run":        {"profiles": ["full"], "evidential": true, "tools": [...], "plan_digest": "...",
                "record_schemas": [...], "replicates": {...}, "seeds": [...]},
 "conventions": {...}, "tolerance": {...}, "notes": {item id: text},
 "scenarios":  {name: {"kind": "simulation" | "pedigree" | "path_model", "title": "Random mating", "description": "...",
                       "sizes": {"individuals", "sites", "generations", "replicates"} | null,
                       "digest": "...", "diagram": {"tikz": "..."} | null}},
 "symbols":    [{"id", "tex": [...], "indices": {...}, "bindings": {...}, "kind", "status"}],
 "items": [
   {"id": "claim:eq:leg-rule", "kind": "claim" | "assumption" | "definition", "label": "...",
    "slug": "...",                     # the report's item id, for linking into index.html
    "anchor": {"kind", "value", "near"}, "section": "...", "order": 123,
    "status": "active" | "todo" | "skip", "reason": null,
    "statement": "...",                # TeX: the box statement or the quoted text
    "note": "...", "provisional": "...",
    "digest": "...",                   # of the compiled item (8.3)

    # claims
    "claim_kind", "relation", "for": {...}, "scenarios": [...], "methods": [...],
    "rests_on": [...], "tolerance": {...}, "options": {...},
    "in_force": [{"id", "status", "except_pairs": [...]}],
    "measured_as": {"lhs": "...", "rhs": "..."} | null,   # quantity expressions as text

    # assumptions
    "assumption_kind": "assumption" | "approximation" | "implicit",
    "scope": {"start": anchor, "ends": {"kind", "at": anchor | null, "by": id | null},
              "partial_ends": [{"at": anchor, "pairs": [...]}], "conditional_ends": [...]},
    "justifies": [...], "expect": {scenario: verdict},
    "structural": {scenario: {"verdict", "because": [{"path", "reason", "pairs"}]}},

    "expected": [{"scenario", "method", "check"}],        # what a complete run contains
    "rollup":   {"state": "...", "preview_state": "..." | null, "evidence": ["simulation", ...],
                 "counts": {verdict: n}, "flags": [...], "stale": false | true | "unknown",
                 "by_scenario": {scenario: status}, "design_only": {scenario: verdict}},
    "records":  [ ... ]                                   # see below
   }, ...
 ],
 "attention": {...}                    # the report's lists, by item id
}
```

A record in the bundle is the `psgs.check_result/1` record with three changes that keep the
file small: `in_force` is dropped (the item has it), `figure` is replaced by `svg` (the figure as
the report draws it, a string, with at most 400 points in a scatter and a note of how many were
left out), and `table` is cut to 60 rows with `rows_total` beside it.

### 8.3 The summary state (`rollup`)

psgs computes it, so the report and the reader can never describe the same records differently.

For a claim, the first rule that applies:

| state | rule |
|---|---|
| `skipped` | the item's status is `skip` |
| `not_checkable` | the item's status is `todo`, or every record is `not_applicable` |
| `discrepancy` | a current record has diagnosis `discrepancy`, or is `violated` with no diagnosis and no `expected_violation` or `violation_study` flag |
| `error` | a current record is `error` |
| `not_run` | no current record is `holds`, `by_construction`, `violated` or `inconclusive` |
| `inconclusive` | no current record confirms, and at least one is `inconclusive` |
| `partly` | at least one current record confirms, and some expected check is inconclusive, not run or missing |
| `confirmed` | at least one current record confirms and every expected check is consistent |

A record *confirms* if it is `holds` or `by_construction` and is not flagged `vacuous`. It is
*consistent* if it confirms, or is `violated` with diagnosis `explained` (the claim failed where
an assumption it rests on failed), or is `not_applicable`. A record is *current* if its item
digest equals the item's.

`state` uses only records that are evidence: those of an evidential run, and those with no
profile (symbolic, exact). When the run is not evidential, `preview_state` is the same rule over
all records, for the toy display of 7.7.

For an assumption, `by_scenario` is the report's status per scenario where the item is judged in this
run (4.5), and `design_only` is the design's own verdict (`structural`: `holds`, `by_construction` or
`violated`) in every other scenario of the plan, kept apart so that a count over `by_scenario` and a
list of design verdicts cannot disagree without saying why. `state` is `attention`
(an unexpected violation, a conflict between design and measurement, or an error),
`inconclusive`, `not_run` (it has measured checks and none has run), or `as_expected`.

A definition's state is `definition`.

**Digests.** `items[].digest` is the SHA-256 of the canonical JSON of the compiled item without
its position. The judge writes it into each record as `provenance.item_digest`, and pathMgr
copies it from the plan item it evaluates. Records without the field (all records today) give
`stale: "unknown"` when the run's plan digest differs from the plan's, and `false` when it is
the same.

### 8.4 What is asked of each tool

| tool | change | needed for |
|---|---|---|
| psgs | `reader.json` from `check report`; `digest` per plan item; `provenance.item_digest` in records; `rollup`; `expected`; `measured_as` where the expression printer can produce it; a JSON Schema file for the bundle under `docs/` | the verification layer |
| pathMgr | copy `provenance.item_digest`; add `figure: {"kind": "symbolic", "data": {"lhs_tex", "rhs_tex"}}` (the two sides through SymPy's LaTeX printer) | staleness; typeset symbolic sides |
| pathMgr, later | the path diagram of each path-model scenario as TikZ, which the reader compiles with its figure stage | showing the model beside a symbolic check |
| glossary task | G1 of section 6.5 | symbol matching |

Each of these is optional for the reader in the sense that it degrades to plain text or to
"unknown" without it; none blocks the first critique build except `reader.json` itself.

### 8.5 As implemented (task T4)

`reader.json` is built by `checks/report/bundle.py` from the report's `Model`; the schema is
`docs/schemas/psgs.reader_bundle.1.schema.json` (tests validate with a small in-repo validator,
`tests/helpers/json_schema.py`, since `jsonschema` is not installed). Choices made where this design
was silent, each stated in the module's docstring:

- **Item digest.** SHA-256 of the item's canonical JSON without every offset into the `.tex`
  (`position`, `pos`, `start`, `scope_as_of`), so an edit elsewhere does not stale a statement it did
  not touch. `provenance.plan_digest` is written beside `item_digest` so that a record of the same
  plan is known to be current even when it predates item digests.
- **Evidence.** A record is evidence if the run is evidential (every profile `full`; a run with no
  profiled record counts as evidential), or it has no profile (symbolic, exact), or its method is
  `spec` or `self` (true by construction: a test of the simulator, not of sampling), or its verdict
  is `by_construction`. Everything else in a toy run is only in `preview_state`.
- **Current and stale.** A record is stale if its `item_digest` differs from the item's; it is then
  left out of `state`, `counts` and `by_scenario`, and the item's `stale` is `true`. A record with no
  digest and no matching plan digest counts and makes `stale` `"unknown"`.
- **Vacuous records** cannot fail and are no evidence (4.5): a claim with only vacuous records is
  `not_run`; a vacuous record does not confirm and is not consistent, so it leaves a claim `partly`.
- **Assumptions** with plan status `todo` or `skip` are `not_checkable` or `skipped`. An active
  assumption is `not_run` when no measured check ran (and one is expected, or nothing at all ran),
  so a bundle from a plan alone has every active item `not_run`.
- **`expected`** comes from the psgs engine's own enumeration of what it would judge (claims on
  simulation scenarios, derived and sensitivity checks of assumptions, structural verdicts, the
  no-trend checks of equilibrium claims) plus, from the plan alone, the pedigree and symbolic checks
  of each claim (a method meets the scenarios of its kind). `run.expected_from` says `engine` or, for
  a plan the engine cannot read, `plan` (claims only). Entries carry `key`, the record's
  `provenance.check`, when the plan fixes it.
- **Figures.** The report now also draws `scatter` figures (measured against predicted, line of
  equality, fitted line, slope); scatter, series and forest figures are cut to 400 evenly spaced
  points, and the record's `svg_points` says how many were drawn of how many. Tables are cut to 60
  rows (`rows_total`).
- **Scope anchors** (`scope.ends.at`, `partial_ends[].at`) are anchors like an item's, and may also be
  `section` (a heading) or `section_end` (where a section ends, for an assumption scoped by `until`).
- **Scenario titles.** `scenarios[].title` is the scenario's optional `title` in `scenarios.yaml`; without one it is derived from the name (separators to spaces, first letter capitalized: `am_from_rm` is "Am from rm"), so a translation that wants a nicer title adds the key.
- **Scatter axes.** A scatter is titled `predicted` (horizontal, the right side) and `measured` (vertical, the left side), with five tick labels on each axis.
- **Extras beyond 8.2**: `summary` (counts by state and by verdict), `outside` (records whose subject
  is not an item), `run.expected_from`, `run.records`, `scenarios[].sizes.profile`, `rollup.checks`
  (`expected` and `consistent` counts, for "Confirmed in 1 of 3 checks").

---

## 9. Keeping the reader in step with the document

1. **The site is a pure function of its inputs.** No HTML is edited by hand; `build.json`
   records the digest of every input and of the reader code.
2. **After any edit to the `.tex`: `make -C reader check`.** It converts strictly and reports new
   constructs (F2), numbering differences (F3), broken references (F4), formulas KaTeX cannot
   typeset (F5), glossary labels that no longer exist, symbols that newly match nothing, and
   verification items that can no longer be placed. This is the reader's counterpart of the
   translation's `make sync`, and an agent finishing a round of edits runs both.
3. **Anchors, not line numbers,** tie the glossary and the verification items to the text, as
   in the translation. An edit that does not touch an anchored statement moves nothing.
4. **A changed statement** changes its item's digest when the translation is next compiled, and
   its old records then show as stale until the check is rerun.
5. **The glossary** is validated on every build: ids unique, labels present in the document,
   `related` ids present, `symbols_yaml` ids present in the bundle when there is one.

---

## 10. Implementation tasks

The user has said they will give specific critiques once there is a working view. The plan is
therefore a first version built quickly, with all three kinds of augmentation present in plain
form, and a second round shaped by the critique. Models follow the user's allocation: Sonnet by
default, Opus where judgment about fidelity or design matters. Each task works in its own
worktree and quotes the output of its acceptance checks in its report. "The document" in a check
means `relative_covariance.tex` on `restructure` (862c66f), read by path.

### 10.1 Version 1: the first working view

```
 start ──┬── T1 converter and math (Opus) ───┬── T5 glossary layer ──────┐
         ├── T3 interface on a fixture (Opus)┤                           ├── T7 assembly ── critique
         ├── T4 bundle (Sonnet, psgs) ───────┴── T6 verification layer ──┘
         └── T2 figures, tables, citations (Sonnet; joins T1's tree when it exists)
```

T1, T3 and T4 start at once, and T2 can start on the figure stage. The page contract (5.6) is
what lets T1 and T3 run in parallel.

**T1. Converter and math** (Opus, large). Sections 3, 4.1 to 4.5, 4.8 and the converter's side
of 5.6. First step: the `reader` branch, the skeleton and `doctor` (pin `katex`; confirm node
runs it). Then the lexer, the tree with source ranges, the strict table of constructs,
numbering, reference resolution, notes and tracked changes, macros, tags, build-time KaTeX, and
an emitted `index.html` that obeys the page contract with a minimal stylesheet.
*Accept:* F1 to F5 hold on the document (F1 with its uncovered ranges listed by category; F3
against a fresh `.aux`); the two `align` blocks carry the PDF's numbers on the right rows, by the
primary route or the fallback of 4.5; unit tests on synthetic fixtures for every row of the table
in 4.2; a one-page description of the tree and of the commands in `reader/README.md`.

**T2. Figures, tables and citations** (Sonnet). Sections 4.6 and 4.7.
*Accept:* all eleven figures of the document give an SVG of sane size; all ten tables convert
with the row and column counts of their source; every citation resolves with the `.bbl`'s number;
the cache is hit on a second build.

**T3. The interface** (Opus). Sections 5.1 to 5.5 against a hand-made fixture page that obeys
5.6 and contains one of each object: layout, outline with current-section tracking, themes,
narrow-window behavior, display fitting, previews, the card column and its behaviors, back
navigation, the view menu, addresses. Also the first step of visual checking: Playwright taking
screenshots with the Chromium already cached on the cluster. Search waits for version 2.
*Accept:* a scripted Playwright run on the fixture covering each row of the table in 5.3 except
the marker row, and each behavior of 5.4 (promote and flash, no duplicate, title navigates,
close, clear all, back; the equation number does not preview itself); headings clear the top
bar; screenshots at 1600, 1200 and 800 px in both themes; `strings.js` holds every interface
phrase.

**T4. The bundle** (Sonnet; psgs). Section 8: `reader.json` from `check report`, item digests,
`provenance.item_digest` in the judge, `rollup`, `expected`, `measured_as` where the expression
printer allows, embedded SVG figures, and a JSON Schema file.
*Accept:* tests on synthetic plans and records for every row of the two state tables in 8.3,
including the stale and toy cases; a bundle from a stored toy run validates against the schema
and is byte identical when built twice; a bundle from a plan alone has every active item
`not_run`; the existing report tests pass.

**T5. The glossary layer** (Opus; after T1, with T3's cards). Sections 6.1 to 6.4 without the
glossary view: loading and validation, the symbol matcher and wrapping, term matching, glossary
previews and cards, the appendix rendered from the YAML, the report of unmatched and ambiguous
symbols.
*Accept:* F7 holds; every entry's `symbol` and `forms` matches at least one formula or is
reported; no ambiguity is resolved silently; a written spot check of the known reuses (`f_g`
against `f_i`; `e_i` against bold `e`; `p_k` against the paternal `p`; `m` as a mate and as the
maternal origin; `\mu` against the mating chain); screenshots of three cards.

**T6. The verification layer** (Opus; after T1 and T4, with T3's cards). Sections 7.1 to 7.4
and 7.7: anchor location, the gutter and shared markers, claim and assumption cards with their
blocks, the not-yet-run and cannot-be-checked forms, the toy display, lazy loading of item data.
*Accept:* with a bundle whose document digest matches, F6 holds and nothing is unplaced;
synthetic bundles exercising every state of 8.3 render the right marker and card (a screenshot
of each); a toy bundle shows nothing as confirmed; a plan-only bundle shows every card in its
not-yet-run form.

**T7. Assembly and review** (Opus). Build from the real inputs: the document, the merged
glossary and the newest bundle. For this critique build the bundle is the newest toy or pilot
run, shown in the toy style of 7.7, so that the user sees cards with numbers and plots (decision
U5). Go through the document section by section in screenshots against the checklist of SPEC.md
and the principles of 1.2, with F8 contact sheets for the labeled displays; fix what is found and
list what is not; finish `reader/README.md`.
*Accept:* `make check` passes; `build.json` has no unexplained warning; a written review per
section, including every display that differs from the PDF; the site at a stated path with the
exact command to view it. **This is the web view the user critiques.**

### 10.2 Version 2: after the critique

The user's points come first and are filed by the coordinator. The features held back, each
about one task:

| task | content | model | accept |
|---|---|---|---|
| I1 | Assumptions in force here, and the scope rail (7.5, 7.4) | Sonnet | The list by position equals the plan's `in_force` for every claim, with the differences due to `scope_as_of` listed; a scripted scroll through section 3 changes the list at the right boxes; screenshots of the rail for a partly revoked assumption. |
| I2 | Verification summary panel and outline bars (7.6, 7.2) | Sonnet | Counts equal the bundle's; every row navigates; screenshots. |
| I3 | Glossary view and search (6.4, 5.5) | Sonnet | Every entry appears once under its kind; search finds headings, labels, ids, terms and symbol names in a scripted run. |
| I4 | pathMgr fields (8.4): `item_digest`, typeset sides | Sonnet, pathMgr | The stored symbolic records regenerate with both; pathMgr's tests pass; the symbolic block of a card typesets the two sides. |
| I5 | Typography: the two options of 5.2, tuned on real pages | Opus | Screenshots of the same three pages in both, for the user to choose. |
| I6 | Glossary requests G1 to G3 as the ambiguity report requires | Sonnet, psgw | The matcher reads index letters from the file; the report's ambiguities are resolved by data, not code. |

Later, outside both versions: publishing to GitHub Pages; other writeups; path diagrams beside
symbolic checks; interactive figures drawn in the browser.

---

## 11. Decisions for the user

Each has a default so that work can start; none of the defaults is expensive to reverse.

| id | question | default if unanswered |
|---|---|---|
| U1 | May agents commit reader code on a new psgw branch `reader` (off `restructure`, never merged or pushed by agents, the `.tex` untouched), as D-0036 allows on `verification`? | Yes, on those terms. |
| U2 | If you remember particular things you liked in the lost earlier version, which were they? They become requirements. | None beyond SPEC.md. |
| U3 | Should the reader show your notes (`\todo`, `\question`, `\toself`) and tracked changes (`\add`, `\remove`) as the PDF does, with switches to hide them? | Yes: shown as in the PDF, both switchable. |
| U4 | Cards can show the translation's notes and provisional readings (written by agents, clearly labeled, closed by default) and the implicit assumptions the translation identified. Show them, or keep the reader to your text and the results only? | Show them, closed and labeled. |
| U5 | Only full-size runs count as verification. For the build you critique, cards would otherwise be nearly empty, so it will load the newest toy or pilot results, drawn in outline and marked "toy: not evidence". Is that acceptable, or should the critique build show only "not yet run"? | Toy results in the critique build, marked; never in a reader meant for reading. |
| U6 | The site is static and could be published (psgw is a public repository, so GitHub Pages would be public too). Keep it local for now? | Local only; publishing is a later, separate step. |

Two matters of taste are settled by looking, not by asking now: the body typeface (version 1
uses option (a) of 5.2, and task I5 shows both) and how densely terms are underlined (6.3).

---

## 12. What this design does not settle

- The exact visual language (sizes, colors, glyph drawings). The design fixes structure,
  behavior and vocabulary; the look is tuned in T3, T7 and at the critique.
- Whether KaTeX is good enough for every display in this document. F5 and F8 decide it on
  evidence in T1 and T7; the tree keeps the TeX so the engine can change.
- How the reader should treat a writeup whose LaTeX goes beyond the subset of 4.2. The converter
  will say so; extending it is routine until a writeup needs something structurally different.
- Interactive plots. The first version embeds the figures psgs already draws, which keeps one
  drawing of each result across the report and the reader.
