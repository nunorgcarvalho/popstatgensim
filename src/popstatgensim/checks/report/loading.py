"""Reading what a report needs: result records from any tool, and the document's TeX macros.

Records are read as plain dictionaries, never through `CheckResult.from_dict`: pathMgr and later
tools may carry fields this version does not know, and a report must show what it was given.
Lines of other schemas (measurement records, error lines) are counted and skipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

CHECK_RESULT_PREFIX = "psgs.check_result/"


def canonical(obj: Any) -> str:
    """The canonical JSON text of a value (sorted keys, no spaces): the identity of a record."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def expand_paths(paths: Iterable[str | Path]) -> list[Path]:
    """Files as given; a directory contributes its ``*.jsonl`` and ``*.json`` files, sorted."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.extend(sorted([*p.glob("*.jsonl"), *p.glob("*.json")]))
        else:
            out.append(p)
    return out


def _objects(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):                              # a JSON array of records
        return list(json.loads(text))
    if path.suffix == ".json" and stripped.startswith("{") and "\n{" not in stripped:
        return [json.loads(text)]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_records(paths: Iterable[str | Path]) -> tuple[list[dict], dict[str, int]]:
    """``(records, skipped)``: the check-result records of the files, and a count of what was left
    out (``other_schema``, ``unreadable``). Duplicates (identical records) are dropped; the order
    of the files and of the lines does not matter, the result is sorted."""
    seen: dict[str, dict] = {}
    skipped = {"other_schema": 0, "unreadable": 0}
    for path in expand_paths(paths):
        for obj in _objects(path):
            if not isinstance(obj, dict):
                skipped["unreadable"] += 1
                continue
            schema = obj.get("schema")
            if not (isinstance(schema, str) and schema.startswith(CHECK_RESULT_PREFIX)):
                skipped["other_schema"] += 1
                continue
            subj = obj.get("subject")
            if not (isinstance(subj, dict) and subj.get("id") and subj.get("type") in ("claim", "assumption")):
                skipped["unreadable"] += 1
                continue
            seen.setdefault(canonical(obj), obj)
    return [seen[k] for k in sorted(seen)], skipped


# -- TeX macros -------------------------------------------------------------------------------

def _group(s: str, i: int) -> tuple[str, int]:
    """The brace group starting at ``s[i] == '{'``: ``(inside, index after it)``."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces in a macro definition")


def _strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        k = 0
        while True:
            k = line.find("%", k)
            if k <= 0 or line[k - 1] != "\\":
                break
            k += 1
        out.append(line if k < 0 else line[:k])
    return "\n".join(out)


def parse_macros(src: str) -> dict[str, str]:
    """KaTeX macros from ``\\newcommand``, ``\\renewcommand``, ``\\providecommand`` and
    ``\\DeclareMathOperator`` lines of a ``.sty`` or ``.tex`` source. Only definitions KaTeX can
    use are returned: those whose body is plain math. Text commands (``\\textsuperscript``) are
    left to KaTeX's own support."""
    import re

    src = _strip_comments(src)
    macros: dict[str, str] = {}
    for m in re.finditer(r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator)(\*?)\s*", src):
        head = src[m.start():m.end()]
        try:
            i = m.end()
            if src[i] == "{":
                name, i = _group(src, i)
            else:
                nm = re.match(r"\\[A-Za-z]+|\\.", src[i:])
                if not nm:
                    continue
                name, i = nm.group(0), i + nm.end()
            name = name.strip()
            if not re.fullmatch(r"\\[A-Za-z]+", name):
                continue
            if "DeclareMathOperator" in head:
                body, _ = _group(src, i)
                macros[name] = ("\\operatorname*{%s}" if m.group(1) else "\\operatorname{%s}") % body
                continue
            n = 0
            while src[i].isspace():
                i += 1
            if src[i] == "[":
                j = src.index("]", i)
                n = int(src[i + 1:j])
                i = j + 1
                while src[i].isspace():
                    i += 1
                if src[i] == "[":                              # an optional-argument default
                    continue
            body, _ = _group(src, i)
            macros[name] = body.strip()
        except (ValueError, IndexError):
            continue
    return macros


def collect_macros(plan: dict, extra_files: Iterable[str | Path] = ()) -> dict[str, str]:
    """The macros of a report: those the plan carries (``macros`` or ``document.macros``, as source
    text, a list of source texts, or a name-to-body mapping), then those of ``extra_files``."""
    macros: dict[str, str] = {}

    def take(x: Any) -> None:
        if isinstance(x, str):
            macros.update(parse_macros(x))
        elif isinstance(x, dict):
            macros.update({str(k): str(v) for k, v in x.items()})
        elif isinstance(x, (list, tuple)):
            for y in x:
                take(y)

    take(plan.get("macros"))
    take((plan.get("document") or {}).get("macros"))
    for f in extra_files:
        take(Path(f).read_text(encoding="utf-8"))
    return macros
