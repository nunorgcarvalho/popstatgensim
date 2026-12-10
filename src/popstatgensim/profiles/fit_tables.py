"""Markdown tables generated from fit records (D-0120, design Q8).

A document marks each generated table with a specification in an HTML comment, and the table
follows it up to the closing marker::

    <!-- fit-table {"type": "results", "columns": [...], ...} -->
    | ... generated ... |
    <!-- /fit-table -->

`update` rewrites every marked table from the records (``check=True`` only reports whether the
document is current; a test runs that on ``docs/architecture/ukb_like_cohort.md``)::

    python -m popstatgensim.profiles.fit_tables docs/architecture/ukb_like_cohort.md [--check]

Specifications (JSON):

``{"type": "results", "label": "quantity", "rows": [...], "columns": [[header, source, fmt], ...]}``
    One row per quantity. ``source`` is ``"<simulation ref>/<result>"`` with an optional
    ``":<field>"``: ``value`` (achieved, with ``+- sd`` when recorded; the default), ``achieved``,
    ``sd``, ``target``, ``ratio`` (recorded, else achieved / target; two decimals) or any other
    field of the row (e.g. a count). ``rows`` lists quantities, or ``{"label": ..., "format":
    "{a} / {b}", "field": ..., "fmt": ...}`` to join several quantities in one cell (``field``
    overrides the column's for that row, except in target columns; ``fmt`` formats its
    numbers; ratios always have two decimals). Without ``rows``, the
    rows of the first column's result, in order. A row's ``text`` replaces its numbers.
``{"type": "knobs", "ref": ..., "names": [...], "columns": [[header, template], ...]}``
    One row per knob (``names`` chooses and orders them); templates read the knob's fields,
    e.g. ``"{value}[ ({previous})]"``: a part in brackets is dropped when a field it reads is
    missing.
``{"type": "grid", "ref": ..., "grid": <name>, "bold_chosen": true, "columns": [...]}``
    One row per point of an outer grid of the method; templates read the point's fields. A
    point with ``"chosen": true`` is set in bold when ``bold_chosen``.

Numbers print as recorded (the shortest repr), unless a ``fmt`` (Python format spec, e.g.
``".1f"`` or ``",d"``) is given; a row's ``unit`` (``"%"``) follows each number. A template's
placeholder may carry its own format: ``{po_le20:.2f}``. A placeholder of a missing field is
empty, and a cell whose placeholders are all missing is empty.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Mapping

from .refs import ProfileError

__all__ = ["render", "update", "main"]

_BLOCK = re.compile(r"(<!-- fit-table (\{.*?\}) -->\n)(.*?)(<!-- /fit-table -->)", re.S)
_FIELD = re.compile(r"\{([^{}:]+)(?::([^{}]*))?\}")


def _num(v, fmt: str | None = None, unit: str = "") -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (list, tuple)):
        return " / ".join(_num(x, fmt, unit) for x in v)
    if isinstance(v, (int, float)):
        if isinstance(v, float) and v != v:
            return "nan"
        if fmt:
            if "d" in fmt and isinstance(v, float):
                v = int(round(v))
            return format(v, fmt) + unit
        return repr(v) + unit if isinstance(v, float) else str(v) + unit
    return str(v)


_OPTIONAL = re.compile(r"\[([^\[\]]*)\]")


def _template(tpl: str, item: Mapping, fmt: str | None = None, unit: str = "") -> str:
    def opt(m):
        keys = [k for k, _ in _FIELD.findall(m.group(1))]
        return _template(m.group(1), item, fmt, unit) if all(
            item.get(k) is not None for k in keys) else ""

    tpl = _OPTIONAL.sub(opt, tpl)
    hits = []

    def sub(m):
        key, f = m.group(1), m.group(2)
        v = item.get(key)
        hits.append(v is not None)
        return _num(v, f or fmt, unit)

    out = _FIELD.sub(sub, tpl)
    return out if any(hits) or not hits else ""


class _Records:
    def __init__(self, registry=None):
        from .. import profiles

        self.reg = registry or profiles.registry()
        self.cache: dict = {}

    def record(self, ref: str):
        if ref not in self.cache:
            sim = self.reg.simulation(ref)
            rec = sim.fit_record()
            if rec is None:
                raise ProfileError(f"{ref} has no fit record")
            self.cache[ref] = rec
        return self.cache[ref]

    def rows(self, path: str) -> dict[str, dict]:
        ref, _, result = path.partition("/")
        return self.record(ref).rows(result)


def _split(source: str) -> tuple[str, str]:
    """``"simulation:ukb_like@2/new_4x20k:ratio"`` -> (path, field); the reference's own colon
    comes before the slash."""
    head, slash, tail = source.partition("/")
    if not slash:
        raise ProfileError(f"fit-table: source {source!r} is not '<ref>/<result>[:field]'")
    result, _, field = tail.partition(":")
    return f"{head}/{result}", field or "value"


def _cell(row: Mapping | None, field: str, fmt: str | None) -> str:
    if row is None:
        return ""
    if "text" in row and field in ("value", "achieved", "ratio"):
        return str(row["text"])
    unit = row.get("unit", "")
    if field == "value":
        s = _num(row.get("achieved"), fmt, unit)
        if row.get("sd") is not None and s:
            s += " +- " + _num(row["sd"], fmt, unit)
        return s
    if field == "ratio":
        r = row.get("ratio")
        if r is None and isinstance(row.get("achieved"), (int, float)) and row.get("target"):
            r = row["achieved"] / row["target"]
        return _num(r, ".2f")
    if field in ("achieved", "target", "sd"):
        return _num(row.get(field), fmt, unit)
    return _num(row.get(field), fmt)


def _row_cell(rows: Mapping[str, dict], spec, field: str, fmt: str | None) -> str:
    if isinstance(spec, str):
        return _cell(rows.get(spec), field, fmt)
    if field != "target":
        field = spec.get("field", field)
    fmt = spec.get("fmt", fmt)
    hits = []

    def sub(m):
        q, f = m.group(1), m.group(2)
        hits.append(q in rows)
        return _cell(rows.get(q), field, f or fmt)

    out = _FIELD.sub(sub, spec["format"])
    return out if any(hits) else ""


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines) + "\n"


def render(spec: Mapping, registry=None, *, records: _Records | None = None) -> str:
    """The markdown table of one specification (module notes)."""
    recs = records or _Records(registry)
    kind = spec.get("type", "results")
    cols = [list(c) + [None] * (3 - len(c)) for c in spec["columns"]]
    if kind == "results":
        sources = [(c[0], *_split(c[1]), c[2]) for c in cols]
        tables = [(h, recs.rows(p), f, fmt) for h, p, f, fmt in sources]
        rows_spec = spec.get("rows") or list(tables[0][1])
        body = []
        for rs in rows_spec:
            if isinstance(rs, str):
                first = next((t[1][rs] for t in tables if rs in t[1]), {"label": rs})
                label = first.get("label", rs)
            else:
                label = rs["label"]
            body.append([label] + [_row_cell(rows, rs, f, fmt) for _, rows, f, fmt in tables])
        return _table([spec.get("label", "quantity")] + [t[0] for t in tables], body)
    rec = recs.record(spec["ref"])
    if kind == "knobs":
        items = rec.knobs
        if spec.get("names"):
            by = {k["name"]: k for k in items}
            items = [by[n] for n in spec["names"]]
    elif kind == "grid":
        items = rec.grid(spec.get("grid"))["points"]
    else:
        raise ProfileError(f"fit-table: unknown type {kind!r}")
    body = []
    for it in items:
        cells = [_template(c[1], it, c[2]) for c in cols]
        if kind == "grid" and spec.get("bold_chosen") and it.get("chosen"):
            cells = [f"**{c}**" if c else c for c in cells]
        body.append(cells)
    return _table([c[0] for c in cols], body)


def update(path: str, registry=None, *, check: bool = False) -> bool:
    """Regenerate the marked tables of the document at ``path``; return True when it changed
    (with ``check``, only report it)."""
    with open(path) as f:
        text = f.read()
    recs = _Records(registry)

    def sub(m):
        try:
            spec = json.loads(m.group(2))
        except json.JSONDecodeError as e:
            raise ProfileError(f"{path}: fit-table specification is not JSON: {e}") from None
        return m.group(1) + render(spec, records=recs) + m.group(4)

    new = _BLOCK.sub(sub, text)
    if new != text and not check:
        with open(path, "w") as f:
            f.write(new)
    return new != text


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Regenerate the fit-record tables of documents.")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check", action="store_true", help="only report out-of-date documents")
    a = ap.parse_args(argv)
    stale = [p for p in a.paths if update(p, check=a.check)]
    for p in stale:
        print(f"{p}: {'out of date' if a.check else 'regenerated'}")
    return 1 if (a.check and stale) else 0


if __name__ == "__main__":
    sys.exit(main())
