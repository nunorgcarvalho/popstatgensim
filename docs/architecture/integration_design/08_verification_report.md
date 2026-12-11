## 8. The verification report

`python -m popstatgensim check report plan.json results/*.jsonl -o report/` reads the compiled
plan and result records from any tool and writes `index.html` (one self-contained file),
`report.md` (the summary, for logs and messages), `results.json` (everything merged) and
`reader.json` (the bundle of the web reader: reader design, section 8; schema in
`docs/schemas/psgs.reader_bundle.1.schema.json`). For
the psgw document the page and `results.json` are committed beside the translation (D-0037),
with a provenance block: the commits of popstatgensim and pathMgr, the digest of the compiled
plan, the scale and the seeds.

- **Document order.** Items appear in the order of the `.tex`, under its section headings.
  Nothing in the report is written by hand: every sentence comes from a record, plus the
  `note:` fields of the translation.
- **Top of the report.** What was checked (the `.tex` digest and commit, tool versions,
  scale, replicate counts); coverage (boxes and labeled results translated, to do, skipped,
  with reasons); counts by verdict and method; then, listed by name: every `discrepancy`, every
  unexpected violation, every `inconclusive` result with the replicates it would need, and the
  conventions in use with the decisions still open.
- **An assumption card**: id, title and statement quoted from the document; its kind; where it
  is in force ("from 1.1; revoked at 3.1"); what it justifies; then one row per scenario with
  the structural verdict and its reason, the derived statistic in its tolerance band with a
  small figure, and for a sensitivity check the sweep curve with the tripping point and margin.
- **A claim card**: the equation as typeset in the document; one verdict per method
  (simulation, symbolic, pedigree) side by side; left side, right side, deviation, standard
  error and tolerance; the figure; the assumptions it rests on as chips colored by their
  status in that scenario; the diagnosis in one sentence.
- **Math** is the document's LaTeX rendered in the browser, with psgw's simple macros
  (`\VAt`, `\rhogt`, ...) read from `macros.sty`. **Figures** are drawn from the `figure` data
  of each record as inline SVG. Layout is one static template; the richer front end (and the
  psgw HTML view) is deferred, and will read the same `results.json`.
- **No individual-level data.** Measurement records hold only statistics over cohorts, pairs
  or sites; `quantities.evaluate` reduces before anything leaves it. The report, the records
  and anything quoted from them into logs are aggregate by construction.
