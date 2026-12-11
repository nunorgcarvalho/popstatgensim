"""Check a whole document from the psgw extractor's JSON, and report per item.

:func:`load_document` reads the JSON (schema 1 or 2, see :mod:`.adapter`), the document's macros
and a symbol table; :func:`check_document` registers the premises every item states, checks
the items that follow by algebra (``follows = identity``, or ``restates``), and checks the
exact form of approximate claims for information. :class:`DocumentReport` prints the result
per typed item (the items the rewrite has given a ``\\claim``) and serializes it to JSON.

The command line entry is ``python -m popstatgensim.checks.symbolic <items.json>``.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .adapter import (Extracted, LatexReader, is_typed, items_from_extractor,
                      premises_from_extractor, read_extracted, symbol_table)
from .premises import Premise, Registry
from .steps import Checker, Display, DisplayResult, Step, StepResult
from .vocabulary import Vocabulary

__all__ = ["ItemReport", "DocumentReport", "find_macros", "load_document", "check_document",
           "RESULTS_SCHEMA", "results_file", "MacrosNotFound"]

#: The schema of the results file a reader joins on (``id``, and ``line`` for displays).
RESULTS_SCHEMA = "psgs.symbolic_results/1"

Result = StepResult | DisplayResult

_UNDECLARED = re.compile(r"undeclared-symbol: (.+?) is not in the symbol table")


class MacrosNotFound(UserWarning):
    """The document's ``tex/macros.sty`` was not found, so no macro (``\\Ginfo``, ``\\dlin``,
    ``\\bbeta``, ...) is expanded and every symbol written with one reads as undeclared."""


@dataclass
class ItemReport:
    """What the checker made of one item."""
    id: str
    type: str
    category: str | None
    line: int | None
    premise: Premise | None = None
    warnings: list[str] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    exact: list[Result] = field(default_factory=list)
    cites_missing: list[str] = field(default_factory=list)
    has_lines: bool = False

    @property
    def checked(self) -> bool:
        return bool(self.results)

    def status(self) -> str:
        """The item's verdict: its checks' worst status, else what it contributes."""
        if self.results:
            order = ("failed", "not_checkable", "verified")
            return min((r.status for r in self.results), key=order.index)
        if self.premise is None:
            return "unread" if self.warnings else "nothing"
        return "premise"

    def to_dict(self, vocab: Vocabulary | None = None) -> dict[str, Any]:
        latex = vocab.latex if vocab else None
        p = self.premise
        return {
            "id": self.id, "type": self.type, "category": self.category, "line": self.line,
            "status": self.status(),
            "premise": None if p is None else {
                "kind": p.kind, "rules": [_rule_text(r) for r in p.rules],
                "domains": [{"family": d.family, "set": d.tex} for d in p.domains],
                "independences": [{"groups": [sorted(g) for g in i.groups], "over": i.over}
                                  for i in p.independences]},
            "warnings": list(self.warnings),
            "checks": [r.to_dict(latex) for r in self.results],
            "exact_form": [r.to_dict(latex) for r in self.exact],
            "dependson_not_encoded": list(self.cites_missing),
        }

    def text(self) -> str:
        head = f"{self.id} ({self.type}, {self.category or 'untyped'}" + \
            (f", line {self.line})" if self.line else ")")
        out = [f"[{self.status()}] {head}"]
        p = self.premise
        if p is not None:
            parts = [f"{len(p.rules)} rule{'s' * (len(p.rules) != 1)}"] if p.rules else []
            parts += [f"domain {d.family} in {d.tex}" for d in p.domains]
            parts += [" independent of ".join("{" + ", ".join(sorted(g)) + "}"
                                              for g in i.groups) + f" over {i.over}"
                      for i in p.independences]
            out.append(f"    premise ({p.kind}): " + ("; ".join(parts) or "contributes nothing"))
            out += [f"      {_rule_text(r)}" for r in p.rules]
        for r in self.results:
            out.append("    " + r.summary().replace("\n", "\n    "))
        for r in self.exact:
            out.append("    exact form (for information): " +
                       r.summary().replace("\n", "\n    "))
        if self.cites_missing:
            out.append("    dependson not encoded: " + ", ".join(self.cites_missing))
        out += [f"    warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _rule_text(rule) -> str:
    return f"{rule.lhs} -> {rule.rhs}".replace("__", "")


@dataclass
class DocumentReport:
    """Per-item results for one extracted document."""
    source: str
    schema_version: int
    items: list[ItemReport]
    definitions: list[dict]
    untyped: dict[str, Any]
    extractor_warnings: list[str] = field(default_factory=list)
    vocab: Vocabulary | None = None
    macros_loaded: bool = True

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.items:
            out[r.status()] = out.get(r.status(), 0) + 1
        return out

    @property
    def failed(self) -> bool:
        return any(r.status() == "failed" for r in self.items)

    def unmapped_symbols(self) -> dict[str, list[str]]:
        """Every symbol the symbol table lacks, with the ids of the items that use it.

        A symbol written with a macro of the document's ``macros.sty`` appears here in its
        expanded form (``\\dlin_{ij}`` as ``d_{ij}^{(\\mathcal{L})}``); one written with a macro
        the file does not define appears as the bare control sequence. Typed and untyped items
        and the definitions are all scanned, so a symbol that only an untyped item uses shows
        too (the item id says which).
        """
        found: dict[str, list[str]] = {}

        def add(iid: str, text: str) -> None:
            for sym in _UNDECLARED.findall(text):
                ids = found.setdefault(sym, [])
                if iid not in ids:
                    ids.append(iid)

        for r in self.items:
            add(r.id, r.text())
        for d in self.definitions:
            add(d["id"], d.get("warning") or "")
        for w in self.untyped.get("unreadable", []):
            iid, _, message = w.partition(": ")
            add(iid, message)
        return dict(sorted(found.items()))

    def text(self, untyped_warnings: bool = False) -> str:
        n_checked = sum(r.checked for r in self.items)
        out = [f"Symbolic checks of {self.source or 'the document'} "
               f"(extractor schema {self.schema_version})",
               f"{len(self.items)} typed items; {n_checked} checked "
               "(identities and restated items); verdicts: " +
               ", ".join(f"{k} {v}" for k, v in sorted(self.counts().items())), ""]
        out += [r.text() + "\n" for r in self.items]
        defs = [d for d in self.definitions if d.get("status") != "nothing"]
        if defs:
            out.append("Definitions with a domain")
            out += [f"  [{d['status']}] {d['id']}: {d.get('symbol') or ''} in {d['domain']}" +
                    (f" -- {d['warning']}" if d.get("warning") else "") for d in defs]
            out.append("")
        u = self.untyped
        out.append(f"Untyped items (not yet rewritten): {u['items']}; {u['definitions']} read "
                   f"as definitions (:=), {len(u['unreadable'])} with a := the checker could "
                   "not read" + (":" if untyped_warnings and u["unreadable"] else "."))
        if untyped_warnings:
            out += [f"  {w}" for w in u["unreadable"]]
        if self.extractor_warnings:
            out += ["", "Extractor warnings:"] + [f"  {w}" for w in self.extractor_warnings]
        unmapped = self.unmapped_symbols()
        out += ["", f"Unmapped symbols (not in the symbol table): {len(unmapped)}" +
                (":" if unmapped else ".")]
        out += [f"  {sym}  used by {', '.join(ids)}" for sym, ids in unmapped.items()]
        if not self.macros_loaded:
            out += ["", "WARNING: no macros.sty was found, so no macro is expanded (pass --macros)."]
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "schema_version": self.schema_version,
                "counts": self.counts(), "macros_loaded": self.macros_loaded,
                "unmapped_symbols": self.unmapped_symbols(),
                "items": [r.to_dict(self.vocab) for r in self.items],
                "definitions": self.definitions, "untyped": self.untyped,
                "extractor_warnings": self.extractor_warnings}


def find_macros(json_path: str | Path, source: str = "") -> Path | None:
    """The document's ``tex/macros.sty``: looked for upward from the ``.tex`` the JSON names
    (relative to the JSON's folder, then to the working directory), then from the JSON."""
    json_path = Path(json_path).resolve()
    starts = []
    if source:
        for base in (json_path.parent, Path.cwd()):
            tex = (base / source).resolve()
            if tex.exists():
                starts.append(tex.parent)
    starts.append(json_path.parent)
    for start in starts:
        for folder in [start, *start.parents][:5]:
            cand = folder / "tex" / "macros.sty"
            if cand.exists():
                return cand
    return None


def load_document(json_path: str | Path, macros: str | Path | None = None,
                  symbols: str | Path | None = None, vocab: Vocabulary | None = None):
    """``(extracted, reader, vocab)`` for the extractor's JSON at ``json_path``.

    ``macros`` is the document's macros file (default: :func:`find_macros`); ``symbols`` an
    optional symbol-table YAML of the LaTeX front end, added to the vocabulary's own entries;
    ``vocab`` defaults to the hand-declared vocabulary of ``relative_covariance``.
    """
    from ..core.latex import MacroTable
    doc = read_extracted(json_path)
    if vocab is None:
        from .relative_covariance import vocabulary
        vocab = vocabulary()
    path = Path(macros) if macros else find_macros(json_path, doc.source)
    table_macros = MacroTable.from_sty(path.read_text()) if path else None
    if path is None:
        import warnings
        warnings.warn("no tex/macros.sty found upward from the .tex or the JSON, so no macro is "
                      "expanded and every symbol written with one is undeclared; pass macros=",
                      MacrosNotFound, stacklevel=2)
    extra: list[Mapping] = []
    if symbols:
        import yaml
        raw = yaml.safe_load(Path(symbols).read_text()) or []
        extra = [e for e in raw if "literals" not in e and e.get("id") not in vocab]
    table = symbol_table(vocab, table_macros, doc.definitions, extra)
    return doc, LatexReader(table, vocab), vocab


def check_document(doc: Extracted | Mapping | str | Path, reader: LatexReader,
                   vocab: Vocabulary | None = None, probe: bool = True,
                   exact_forms: bool = True) -> DocumentReport:
    """Register every item's premises, check the identities and restated items, and report
    per typed item (and, with ``exact_forms``, the exact form of each approximate claim)."""
    doc = read_extracted(doc)
    vocab = vocab or reader.vocab
    registry = Registry(vocab)
    warnings = premises_from_extractor(doc, reader, registry)
    by_item: dict[str, list[str]] = {}
    for w in warnings:
        iid, _, message = w.partition(": ")      # ids may hold a colon (eq:genotype)
        by_item.setdefault(iid, []).append(message.strip())
    checker = Checker(registry, probe=probe)

    reports: list[ItemReport] = []
    for item in doc.items:
        if not is_typed(item):
            continue
        iid = item["id"]
        rep = ItemReport(iid, item.get("type", "claim"), item.get("category"), item.get("line"),
                         registry.premises.get(iid), list(by_item.get(iid, [])),
                         has_lines=bool(item.get("lines")))
        steps = items_from_extractor([item], reader)
        rep.results = [checker.check(s) for s in steps]
        if exact_forms and item.get("approximate") and not rep.results:
            for s in items_from_extractor([item], reader, only_identities=False):
                if isinstance(s, Step):
                    s = dataclasses.replace(s, approximate=False)
                elif isinstance(s, Display):
                    s = dataclasses.replace(s, approximate=False)
                rep.exact.append(checker.check(s))
        cited = list(item.get("dependson") or []) + list(item.get("restates") or [])
        rep.cites_missing = [c for c in cited if c not in registry]
        reports.append(rep)

    definitions = []
    for d in doc.definitions:
        if not d.get("domain"):
            continue
        entry = {"id": d["id"], "symbol": d.get("symbol"), "domain": d["domain"]}
        if d["id"] in registry.premises:
            entry["status"] = "premise"
        else:
            entry["status"] = "unread"
            entry["warning"] = "; ".join(by_item.get(d["id"], [])) or "not read"
        definitions.append(entry)

    untyped_items = [i for i in doc.items if not is_typed(i)]
    untyped = {
        "items": len(untyped_items),
        "definitions": sum(1 for i in untyped_items if i["id"] in registry.premises),
        "unreadable": [f"{i['id']}: {w}" for i in untyped_items
                       for w in by_item.get(i["id"], [])],
    }
    return DocumentReport(doc.source, doc.schema_version, reports, definitions, untyped,
                          list(doc.warnings), vocab,
                          getattr(reader.table, "macros", None) is not None)


def _line_record(iid: str, line: int | None, results: list[StepResult],
                 unused: Iterable[str], vocab: Vocabulary) -> dict[str, Any]:
    order = ("failed", "not_checkable", "verified")
    worst = min(results, key=lambda r: order.index(r.status))
    bad = worst if worst.status != "verified" else None
    return {
        "id": iid, "line": line, "status": worst.status,
        "reason": bad.reason if bad else "",
        "residual_tex": vocab.latex(bad.residual) if bad is not None and
        bad.residual is not None else None,
        "unresolved_tex": [vocab.latex(u) for r in results for u in r.unresolved],
        "used": list(dict.fromkeys(u for r in results for u in r.used)),
        "unused": list(unused),
        "missing": list(dict.fromkeys(m for r in results for m in r.missing)),
        "restates": list(dict.fromkeys(x for r in results for x in r.step.restates)),
    }


def results_file(report: DocumentReport, source_digest: str) -> dict[str, Any]:
    """The results of the checked items in a form a reader can join without importing psgs
    (schema :data:`RESULTS_SCHEMA`): one record per checked inline or hidden item (``line``
    null, even for a chain ``a = b = c``) or per checked line of a display or box (``line``
    its 0-based index in the extractor's ``lines``),
    residuals and unresolved moments in the document's notation."""
    vocab = report.vocab
    records: list[dict[str, Any]] = []
    for item in report.items:
        for res in item.results:
            if isinstance(res, DisplayResult):
                unused_via = res.unused_via
                for n in sorted({r.step.line for r in res.steps}):
                    mine = [r for r in res.steps if r.step.line == n]
                    line = n - 1 if item.has_lines else None   # an inline chain: null
                    records.append(_line_record(item.id, line, mine,
                                                unused_via.get(n, ()), vocab))
            else:
                line = 0 if item.has_lines else None
                unused = res.unused if res.status == "verified" else ()
                records.append(_line_record(res.step.id if "#" in res.step.id else item.id,
                                            line, [res], unused, vocab))
    return {"schema": RESULTS_SCHEMA, "source_digest": source_digest,
            "source": report.source, "results": records}


def digest_of(path: str | Path) -> str:
    """``sha256:<hex>`` of a file's bytes."""
    import hashlib
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: Iterable[str] | None = None) -> int:
    """``python -m popstatgensim.checks.symbolic <items.json>``: print the report."""
    import argparse
    import json
    ap = argparse.ArgumentParser(
        prog="python -m popstatgensim.checks.symbolic",
        description="Check the identity steps of a psgw document symbolically, from the "
                    "extractor's JSON (scripts/extract_items.py, schema 1 or 2).")
    ap.add_argument("items", type=Path, help="the extractor's JSON")
    ap.add_argument("--macros", type=Path,
                    help="the document's macros.sty (default: tex/macros.sty found upward "
                         "from the .tex the JSON names)")
    ap.add_argument("--symbols", type=Path,
                    help="extra symbol-table YAML for the LaTeX front end (optional)")
    ap.add_argument("--json", type=Path, help="also write the full report as JSON here")
    ap.add_argument("--results", type=Path,
                    help=f"also write the results file ({RESULTS_SCHEMA}) a reader joins on id "
                         "and line")
    ap.add_argument("--untyped-warnings", action="store_true",
                    help="list the untyped items' unreadable definitions")
    ap.add_argument("--no-probe", action="store_true",
                    help="skip the numeric spot check of failed residuals")
    args = ap.parse_args(None if argv is None else list(argv))
    doc, reader, vocab = load_document(args.items, args.macros, args.symbols)
    report = check_document(doc, reader, vocab, probe=not args.no_probe)
    print(report.text(untyped_warnings=args.untyped_warnings))
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=1, default=str) + "\n")
    if args.results:
        out = results_file(report, digest_of(args.items))
        args.results.write_text(json.dumps(out, indent=1) + "\n")
    return 1 if report.failed else 0
