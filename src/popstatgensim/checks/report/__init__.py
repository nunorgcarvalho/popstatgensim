"""The verification report (integration design section 8).

``check report plan.json results/*.jsonl -o report/`` writes ``index.html`` (one self-contained
file), ``report.md`` (the summary), ``results.json`` (everything merged) and ``reader.json`` (the
bundle the web reader takes: reader design section 8, see `bundle`). The records may come
from any tool that writes ``psgs.check_result/1`` (this engine, pathMgr). The output is a pure
function of the plan, the records and the macro files: the same inputs give the same bytes, in
any order of the input files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .bundle import BUNDLE_SCHEMA, render_bundle
from .loading import collect_macros, load_records, parse_macros
from .markdown import render_markdown
from .model import Model
from .page import render_page

__all__ = ["build_report", "write_report", "load_records", "parse_macros", "RESULTS_SCHEMA", "BUNDLE_SCHEMA"]

RESULTS_SCHEMA = "psgs.report_results/1"


def build_report(plan: dict, records: list[dict], skipped: dict[str, int] | None = None,
                 macros: dict[str, str] | None = None, title: str = "Verification report") -> dict[str, str]:
    """``{"index.html", "report.md", "results.json", "reader.json"}`` as texts."""
    model = Model(plan, records, skipped)
    macros = macros if macros is not None else collect_macros(plan)
    merged = {"schema": RESULTS_SCHEMA, "summary": model.summary(),
              "results": sorted(records, key=model._doc_key)}
    return {
        "index.html": render_page(model, macros, title),
        "report.md": render_markdown(model, title),
        "results.json": json.dumps(merged, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        "reader.json": render_bundle(model),
    }


def write_report(plan: dict, result_paths: Iterable[str | Path], out_dir: str | Path,
                 macro_files: Iterable[str | Path] = (), title: str = "Verification report") -> dict[str, Any]:
    """Read the records, build the report and write it into ``out_dir``. Returns the paths written."""
    records, skipped = load_records(result_paths)
    macros = collect_macros(plan, macro_files)
    files = build_report(plan, records, skipped, macros, title)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    return {"dir": out, "files": sorted(files), "records": len(records), "skipped": skipped}
