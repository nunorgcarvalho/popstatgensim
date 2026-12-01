"""The code a check run used, as a content address of the package source.

A toy verification run that took long enough to outlive a commit mixed two versions of psgs: the
parent process imports lazily and pool workers start later, so one run read more than one source
tree. ``code_version()`` names the source this process imported (the package version and the first
digits of a sha256 over every ``.py`` file of the package, path and contents), computed once per
process; ``code_version(refresh=True)`` reads the tree as it is now. ``check run`` stamps it on every
measurement and result record (``provenance["code"]``) and refuses to judge a run whose tree
changed while it ran (`check_unchanged`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

__all__ = ["code_version", "source_digest", "check_unchanged", "CodeChanged"]

_ROOT = Path(__file__).resolve().parents[1]          # the popstatgensim package
_CACHED: str | None = None


class CodeChanged(RuntimeError):
    """The package source changed during a run: its records come from more than one tree."""


def source_digest(root: Path | str | None = None) -> str:
    """sha256 over the sorted relative paths and contents of the ``.py`` files under ``root``
    (default: the installed popstatgensim package)."""
    root = Path(root) if root is not None else _ROOT
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(root)).encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def code_version(refresh: bool = False) -> str:
    """``"<version>+src.<12 hex digits>"``: the package version and its source digest. Computed
    once per process (the source it imported) unless ``refresh``."""
    global _CACHED
    if refresh or _CACHED is None:
        from .. import __version__

        value = f"{__version__}+src.{source_digest()[:12]}"
        if _CACHED is None:
            _CACHED = value
        return value
    return _CACHED


def check_unchanged(start: str, records: Iterable[object] = ()) -> None:
    """Raise `CodeChanged` when the source tree now differs from ``start``, or when a record's
    ``provenance["code"]`` names another version (a worker that started after a change)."""
    end = code_version(refresh=True)
    seen = set()
    for r in records:
        prov = r.get("provenance") if isinstance(r, dict) else getattr(r, "provenance", None)
        code = (prov or {}).get("code")
        if code is not None:
            seen.add(code)
    other = sorted(seen - {start})
    if end != start or other:
        raise CodeChanged(
            f"the popstatgensim source changed during the run (at the start {start}, at the end "
            f"{end}" + (f", in records {', '.join(other)}" if other else "") + "): its records come "
            "from more than one version of the code; run again on a tree that does not change")
