# Sidecar files for the simmgr dashboard

simmgr's dashboard describes a simmgr project from the outside with small JSON and YAML files that
simmgr defines and does not interpret (simmgr `docs/dashboard_design.md`, sections 8.1 to 8.4). The
check system writes two of them. Code: `popstatgensim/checks/sidecars.py` and the `check` commands in
`cli.py`. Nothing here imports simmgr, and simmgr imports nothing from here: the formats are plain
files, and the schema copies in `docs/schemas/` (`simmgr.labels.1.schema.json`,
`simmgr.panel.1.schema.json`) are checked by this repository's tests. simmgr's own schemas (`simmgr/schemas/`, with `simmgr.sidecars.validation_errors` and the readers
`load_labels`, `load_panels`, `load_card`) are the authority; the pilot's files were checked against them
(no problems reported, and `registry_labels` gives all 126 studies a scenario).

## Labels (`simmgr.labels/1`)

```
python -m popstatgensim check plan plan.json --profile full -o requirements.json --labels labels.jsonl
python -m popstatgensim check labels requirements.json -o labels.jsonl      # from a requirements file already written
```

One JSON line per study, in the requirements' order, matched by `spec_digest`. A study's digest is
the digest simmgr stores for its spec (checked on the pilot: all 126 digests are in its registry).

| label | value |
|---|---|
| `scenario` | the role's scenario |
| `replicate` | the role's replicate index |
| `sweep` | the sensitivity check's name, null for a study that is not a sweep value |
| `sweep_value` | the sweep's first parameter value (only for sweep studies) |
| `draw` | `base`, or the level that is redrawn (`traits`, `founders`) |
| `profile` | the requirements' profile (`toy`, `full`), so a toy run is not mistaken for a full one |
| `scenario_title` | the scenario's `title:` in `scenarios.yaml` (only with the plan, and only where it has one) |
| `sweep_title` | the `title:` of the sweep's `sensitivity` block (same conditions) |

The titles are for reading: the ids (`scenario`, `sweep`) are what a filter such as
`label.scenario=rm` matches, and they do not change. Pass the plan (`check plan` has it already;
`check labels requirements.json --plan plan.json`) to get the two title labels. The panel's tables
name a scenario with a title as "Title (id)".

A study that serves several roles gets a list for each label whose roles differ (the dashboard
shows it under each value); nulls are left out of such a list. A structured sweep value is written
as JSON text, since a list would mean several values.

## The verification panel (`simmgr.panel/1`)

```
python -m popstatgensim check panel plan.json [results/*.jsonl] -o panel.json \
    [--report-href DIR_OR_URL] [--reader-href URL] [--updated-at TIME]
```

Built from the same `Model` as the report and the reader bundle, so the three agree. With no result
files it describes a plan that has not been run. The same plan, records and `--updated-at` give the
same bytes.

- **Tiles**: claims confirmed, partly confirmed, inconclusive, not run; discrepancies; claims with
  errors; assumptions needing attention; results; profile. `status` is `done`, `pending` or
  `attention` where it means something, and absent where it does not.
- **Tables**: results by scenario (verdict counts; a scenario with a result that needs attention is
  marked); items by state; needs attention (discrepancies, unexpected violations, structure and
  measurement disagreeing, errors; up to 100 rows, the title says how many there are); the
  inconclusive results that need the most replicates (20 rows).
- **Links**: with `--report-href BASE` (where `check report` wrote its output), `BASE/index.html`
  and `BASE/reader.json`, and each item in the attention table links to `BASE/index.html#item-...`.
  `--reader-href` adds a link to the web reader. Addresses are written as given: the dashboard's
  server decides what a path means.

## A card and a projects file

The card (`simmgr.project_card/1`) and the projects file (`simmgr.dashboard_projects/1`) are simmgr's
own formats and are written by hand; nothing in psgs generates them. The pilot's live in
`/n/scratch/users/n/nur479/dash_sidecars/` (outside the pilot project, which is never written to):
`pilot/{labels.jsonl,panel.json,card.yaml,report/}` and `dashboard.yaml`.
